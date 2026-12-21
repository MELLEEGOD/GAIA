"""Streaming Qwen safetensors loader for CPU INT4 expert masters and bounded GPU staging."""

import json
from pathlib import Path
import re

import torch
from torch import nn
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM
from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeRotaryEmbedding

from .clusters import cluster_experts
from .execution import CouncilModel, CouncilMoEBlock
from .int4 import Int4ExpertPool, Int4Matrix, Int4QwenExpert
from .static_execution import StaticQwenRunner
from .testbed import qwen_memory_plan


REAL_CHECKPOINT = "Qwen/Qwen1.5-MoE-A2.7B"
_EXPERT_WEIGHT = re.compile(
    r"^(model\.layers\.\d+\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)
_SHARED_WEIGHT = re.compile(r"^(model\.layers\.\d+\.mlp)\.shared_expert\.(gate_proj|up_proj|down_proj)\.weight$")


def _checkpoint_directory(checkpoint, cache_dir, local_files_only):
    path = Path(checkpoint)
    if path.is_dir():
        return path.resolve()
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(
        repo_id=str(checkpoint), cache_dir=str(cache_dir), local_files_only=local_files_only,
        allow_patterns=["config.json"],
    )).resolve()


def _shard_path(directory, filename):
    relative = Path(filename)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Checkpoint shard names must be relative paths without traversal")
    path = (directory / filename).resolve()
    roots = [directory]
    # HF snapshots legitimately link weights to their repository's content-addressed blobs.
    if directory.parent.name == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", directory.name):
        roots.append((directory.parent.parent / "blobs").resolve())
    if not any(path.is_relative_to(root) for root in roots) or not path.is_file():
        raise ValueError("Checkpoint shards must stay within the checkpoint or its HF blob store")
    return path


def _weight_map(directory):
    from safetensors import safe_open
    index = directory / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Invalid safetensors weight map")
        for filename in set(mapping.values()):
            _shard_path(directory, filename)
        return mapping
    path = _shard_path(directory, "model.safetensors")
    with safe_open(path, framework="pt", device="cpu") as shard:
        return {key: path.name for key in shard.keys()}


def load_int4_qwen(
    checkpoint=REAL_CHECKPOINT, *, device="cuda", max_seq_len=128,
    budget=None, cache_dir=".model-cache", local_files_only=False,
):
    """Read one checkpoint tensor at a time; quantize routed experts on CPU.

    Resident attention/embeddings remain FP16. Routed and shared experts are
    signed group-wise INT4 (not NF4/AWQ/GPTQ), unpacked into FP16 staging slots.
    No full floating-point checkpoint or complete INT4 checkpoint is placed on GPU.
    The original safetensors snapshot still needs disk space and packed CPU masters
    still need RAM. No pickle or remote model Python is accepted.
    """
    import transformers
    from safetensors import safe_open

    version = tuple(int(p) for p in transformers.__version__.split(".")[:2])
    if not (4, 44) <= version < (4, 52):
        raise ValueError("The Qwen loader requires transformers>=4.44,<4.52")
    if type(max_seq_len) is not int or not 2 <= max_seq_len <= 128:
        raise ValueError("The 6GB benchmark profile permits context lengths 2..128")
    target = torch.device(device)
    if target.type == "cuda" and (budget is None or not budget.active):
        raise ValueError("Activate a CudaBudget before loading GPU weights")
    if budget is not None:
        budget.require_device(target)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Use CPU or CUDA")
    directory = _checkpoint_directory(checkpoint, cache_dir, local_files_only)
    raw_config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if raw_config.get("model_type") != "qwen2_moe" or raw_config.get("quantization_config"):
        raise ValueError("Use an original floating-point Qwen2-MoE safetensors checkpoint")
    config = Qwen2MoeConfig.from_dict(raw_config)
    if config.hidden_act != "silu" or config.rope_scaling is not None:
        raise ValueError("The INT4 expert loader supports SiLU and default RoPE")
    if max_seq_len > config.max_position_embeddings:
        raise ValueError("Context exceeds the checkpoint's configured position limit")
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        base = Qwen2MoeForCausalLM(config)
    plan = qwen_memory_plan(base, max_seq_len=max_seq_len, shared_slab=True, offload_shared=True)
    plan.validate()
    if budget is not None:
        budget.validate_plan(plan)
    if not Path(checkpoint).is_dir():
        from huggingface_hub import snapshot_download
        directory = Path(snapshot_download(
            repo_id=str(checkpoint), revision=directory.name, cache_dir=str(cache_dir),
            local_files_only=local_files_only,
            allow_patterns=["config.json", "model*.safetensors", "model*.safetensors.index.json"],
        )).resolve()
    mapping = _weight_map(directory)
    shapes = {name: tuple(p.shape) for name, p in base.named_parameters(remove_duplicate=False)}
    missing = set(shapes) - set(mapping)
    if config.tie_word_embeddings:
        missing.discard("lm_head.weight")
    if missing or set(mapping) - set(shapes):
        raise ValueError(f"Checkpoint weight keys do not match Qwen: missing={sorted(missing)[:5]}, "
                         f"extra={sorted(set(mapping) - set(shapes))[:5]}")
    experts, shared = {}, {}
    for filename in sorted(set(mapping.values())):
        with safe_open(_shard_path(directory, filename), framework="pt", device="cpu") as shard:
            for name in sorted(key for key, file in mapping.items() if file == filename):
                if name not in shard.keys() or tuple(shard.get_slice(name).get_shape()) != shapes[name]:
                    raise ValueError(f"Checkpoint tensor shape/key mismatch: {name}")
                tensor = shard.get_tensor(name)
                if not tensor.is_floating_point():
                    raise ValueError("Original checkpoint tensors must be floating point")
                match = _EXPERT_WEIGHT.match(name)
                shared_match = _SHARED_WEIGHT.match(name)
                if match:
                    path, index, projection = match.groups()
                    experts.setdefault(path, {}).setdefault(int(index), {})[projection] = Int4Matrix.quantize(tensor)
                elif shared_match:
                    path, projection = shared_match.groups()
                    shared.setdefault(path, {})[projection] = Int4Matrix.quantize(tensor)
                else:
                    parent, _, leaf = name.rpartition(".")
                    module = base.get_submodule(parent)
                    # Own CPU storage: retaining mmap-backed tensors keeps shard files open on Windows.
                    module._parameters[leaf] = nn.Parameter(tensor.to(dtype=torch.float16, copy=True), requires_grad=False)
                del tensor
    # Rebuild nonpersistent RoPE buffers from config instead of copying meta tensors.
    for name, module in list(base.named_modules()):
        if isinstance(module, Qwen2MoeRotaryEmbedding):
            parent, _, leaf = name.rpartition(".")
            replacement = Qwen2MoeRotaryEmbedding(config=config, device="cpu")
            setattr(base.get_submodule(parent), leaf, replacement)
    for path, rows in experts.items():
        original = base.get_submodule(path)
        if set(rows) != set(range(len(original.experts))):
            raise ValueError("Checkpoint omitted a routed expert")
        original.experts = nn.ModuleList([
            Int4QwenExpert({name: rows[index][name] for name in ("gate_proj", "up_proj", "down_proj")})
            for index in range(len(original.experts))
        ])
        if path not in shared:
            raise ValueError("Checkpoint omitted a shared expert")
        original.shared_expert = Int4QwenExpert({
            name: shared[path][name] for name in ("gate_proj", "up_proj", "down_proj")
        })
    base.tie_weights()
    if any(t.is_meta for t in list(base.parameters()) + list(base.buffers())):
        raise ValueError("Checkpoint left unmaterialized tensors")
    replacements, pools = {}, {}
    for path in experts:
        original = base.get_submodule(path)
        replacement = CouncilMoEBlock(original, cluster_experts(original.experts))
        for attribute, expert in (("expert_pool", original.experts[0]),
                                  ("shared_expert_pool", original.shared_expert)):
            layout = {name: matrix.shape for name, matrix in expert.matrices.items()}
            key = tuple(layout.items())
            if key not in pools:
                pools[key] = Int4ExpertPool(layout, device=target)
            setattr(replacement, attribute, pools[key])
        replacements[path] = replacement
    for path, replacement in replacements.items():
        parent, _, leaf = path.rpartition(".")
        setattr(base.get_submodule(parent), leaf, replacement)
    base.to(device=target, dtype=torch.float16)
    converted = CouncilModel(base).eval()
    runner = StaticQwenRunner(converted, max_seq_len=max_seq_len, budget=budget)
    return runner, plan
