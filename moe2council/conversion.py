"""Layout-aware Hugging Face MoE conversion on Transformers 4.44–4.47."""

from collections.abc import Mapping

import torch
from torch import nn

from .clusters import ExpertClusters, cluster_experts
from .execution import CouncilModel, CouncilMoEBlock
from .memory_paging import KVPageIndex
from .slab_allocator import ExpertWeightPool


def convert_model(
    model: nn.Module, *, device: str | torch.device | None = None,
    num_regions: int | None = None, num_nodes: int = 6,
    divergence_threshold: float = 0.35, context_decay: float = 0.9,
    collaboration_ratio: float = 0.8,
    clusters: Mapping[str, ExpertClusters] | None = None,
    dictionary_pages: Mapping[str, KVPageIndex] | None = None,
    expert_pool_slots: int | None = None,
) -> CouncilModel:
    """Convert in place, preserving native attention and shared-expert branches.

    Expert counts and matrix sizes come from actual modules. Default region count
    is min(3, expert_count) per layer. Supported layouts: Mixtral, Qwen2-MoE
    (including Qwen1.5-MoE), and unsharded greedy-router DeepSeek MoE modules.
    Device placement is optional. With a pool, routed expert masters stay on CPU
    and fixed slabs stage their weights on the execution device. Load on CPU first
    to avoid transiently placing all experts in VRAM. Dtype is preserved.
    """
    import transformers

    version = tuple(int(part) for part in transformers.__version__.split(".")[:2])
    if not (4, 44) <= version < (4, 48):
        raise ValueError("This adapter requires transformers>=4.44,<4.48")
    if any(isinstance(module, CouncilMoEBlock) for module in model.modules()):
        raise ValueError("Model is already council-converted")
    if getattr(model, "is_quantized", False) or getattr(model, "hf_device_map", None):
        raise ValueError("Use an unquantized model without device_map")
    family = getattr(getattr(model, "config", None), "model_type", None)
    if family not in ("mixtral", "qwen2_moe", "deepseek", "deepseek_v2", "deepseek_v3"):
        raise ValueError("Unsupported MoE model family; a forward-contract adapter is required")
    originals = {}
    for name, module in model.named_modules():
        experts, gate = getattr(module, "experts", None), getattr(module, "gate", None)
        if isinstance(experts, nn.ModuleList) and gate is not None and hasattr(gate, "weight"):
            if (not name or not experts or any(expert is None for expert in experts)
                    or gate.weight.ndim != 2 or gate.weight.shape[0] != len(experts)):
                raise ValueError("Expected unsharded expert modules and a matching 2D gate")
            originals[name] = module
    if not originals:
        raise ValueError("No supported MoE expert/gate layouts were found")
    if clusters is not None and set(clusters) != set(originals):
        raise ValueError("Explicit clusters must cover exactly the MoE module paths")
    if dictionary_pages is not None and not set(dictionary_pages) <= set(originals):
        raise ValueError("Dictionary page directories must name MoE module paths")
    if expert_pool_slots is not None and (type(expert_pool_slots) is not int or expert_pool_slots < 1):
        raise ValueError("expert_pool_slots must be a positive integer")
    parameters = list(model.parameters())
    if not parameters or any(p.is_meta for p in parameters):
        raise ValueError("Use a materialized model")
    if len({p.device for p in parameters}) != 1:
        raise ValueError("Conversion requires a single-device source model")
    target = torch.device(device) if device is not None else parameters[0].device
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Supported execution devices are CPU and CUDA")
    if target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use device='cpu'")

    replacements = {}
    for name, original in originals.items():
        if not original.gate.weight.is_floating_point():
            raise ValueError("The router requires floating-point weights")
        partition = clusters[name] if clusters is not None else cluster_experts(original.experts, num_regions)
        partition.validate(len(original.experts))
        if num_regions is not None and len(partition.groups) != num_regions:
            raise ValueError("Explicit partitions must match num_regions")
        pages = dictionary_pages.get(name) if dictionary_pages is not None else None
        if pages is not None and pages.region_pages.shape[0] != len(partition.groups):
            raise ValueError("Dictionary directories must match the layer's region count")
        replacements[name] = CouncilMoEBlock(
            original, partition, num_nodes=num_nodes,
            divergence_threshold=divergence_threshold, context_decay=context_decay,
            collaboration_ratio=collaboration_ratio,
            return_router_logits=family in ("mixtral", "qwen2_moe"), dictionary_pages=pages,
        )
    # Validate every layout/partition before allocating pools or replacing modules.
    pools = {}
    if expert_pool_slots is not None:
        for name, original in originals.items():
            pools[name] = ExpertWeightPool(original.experts, expert_pool_slots, device=target)
    for name, replacement in replacements.items():
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, replacement)
        if name in pools:
            pools[name].offload()
            replacement.expert_pool = pools[name]
    if device is not None:
        model.to(target)
    return CouncilModel(model).eval()
