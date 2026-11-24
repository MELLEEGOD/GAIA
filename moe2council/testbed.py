"""The fixed 6GB-device synthetic profile and bounded CUDA benchmark checks."""

import gc
import math
import time

import torch
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

from .conversion import convert_model
from .static_execution import StaticQwenRunner
from .training_guardrails import expert_orthogonality_loss
from .vram_budget import MemoryPlan


def synthetic_qwen_config():
    return Qwen2MoeConfig(
        hidden_size=512, num_hidden_layers=6, num_experts=8,
        num_attention_heads=8, num_key_value_heads=2,
        intermediate_size=1536, moe_intermediate_size=256,
        shared_expert_intermediate_size=512, num_experts_per_tok=2,
        vocab_size=512, max_position_embeddings=128, eos_token_id=None,
        pad_token_id=0, attention_dropout=0., attn_implementation="sdpa",
    )


def qwen_memory_plan(model, *, max_seq_len=128, batch_size=1, dtype=torch.float16,
                     shared_slab=False, offload_shared=False):
    """Plan routed/optional shared CPU masters and per-layer or shared staging slots."""
    blocks = [m for m in model.modules() if isinstance(getattr(m, "experts", None), torch.nn.ModuleList)
              and hasattr(m, "gate")]
    experts = [block.experts[0] for block in blocks]
    expert_ids = {id(p) for block in blocks for p in block.experts.parameters()}
    if offload_shared:
        shared = [block.shared_expert for block in blocks if block.shared_expert is not None]
        experts += shared
        expert_ids.update(id(p) for expert in shared for p in expert.parameters())
    element_size = torch.empty((), dtype=dtype).element_size()
    resident = sum(p.numel() for p in model.parameters() if id(p) not in expert_ids) * element_size
    resident += sum(6 * (block.gate.weight.shape[1] + 1) * min(3, len(block.experts))
                    for block in blocks) * element_size
    layouts = [tuple((name, tuple(p.shape)) for name, p in expert.named_parameters()) for expert in experts]
    if shared_slab:
        layouts = set(layouts)
    slabs = sum(sum(math.prod(shape) for _, shape in layout) for layout in layouts) * element_size
    config = model.config
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    kv = 2 * config.num_hidden_layers * batch_size * config.num_key_value_heads * max_seq_len * head_dim * element_size
    inputs = (2 * batch_size + 1) * max_seq_len * 8
    return MemoryPlan(resident, slabs, kv, inputs)


def verify_native_gradients(model, *, device="cpu"):
    """Use the native causal training path; converted global-prompt routing stays inference-only."""
    model.to(device).train()
    try:
        ids = torch.arange(1, 9, device=device).remainder(model.config.vocab_size).unsqueeze(0)
        output = model(input_ids=ids, labels=ids, use_cache=False)
        block = next(m for m in model.modules() if hasattr(m, "experts") and hasattr(m, "gate"))
        penalty = expert_orthogonality_loss(block.experts, active_experts=[0, 1])
        loss = output.loss + 0.01 * penalty
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all().item() for g in gradients):
            raise RuntimeError("Native task/orthogonality gradient verification failed")
        return {"task_loss": float(output.loss.detach()), "orthogonality_loss": float(penalty.detach()),
                "finite_gradients": True}
    finally:
        model.zero_grad(set_to_none=True)
        model.eval().cpu()


def build_synthetic_runner(*, device="cuda", max_seq_len=128, budget=None, gradient_check=True):
    if not 2 <= max_seq_len <= 128:
        raise ValueError("The 6GB synthetic profile supports context lengths 2..128")
    torch.manual_seed(7)
    base = Qwen2MoeForCausalLM(synthetic_qwen_config()).half().eval()
    plan = qwen_memory_plan(base, max_seq_len=max_seq_len)
    plan.validate()
    if torch.device(device).type == "cuda":
        if budget is None or not budget.active:
            raise ValueError("Activate a CudaBudget before building the CUDA testbed")
        budget.require_device(device)
        budget.validate_plan(plan)
    gradients = verify_native_gradients(base, device=device) if gradient_check else None
    converted = convert_model(base, device=device, expert_pool_slots=1)
    return StaticQwenRunner(converted, max_seq_len=max_seq_len, budget=budget), plan, gradients


def benchmark_runner(runner, input_ids, *, max_new_tokens=8, iterations=5):
    if type(iterations) is not int or iterations < 2:
        raise ValueError("Use at least two measured requests for retention checks")
    is_cuda = runner.device.type == "cuda"
    if is_cuda and runner.budget is None:
        raise ValueError("CUDA benchmarks require an active memory budget")
    for _ in range(2):
        runner.run(input_ids, max_new_tokens=max_new_tokens)
    if is_cuda:
        torch.cuda.synchronize(runner.device)  # Benchmark observation, not request execution.
        torch.cuda.reset_peak_memory_stats(runner.device)
        baseline = runner.budget.check()
    else:
        baseline = None
    pools = list({id(pool): pool for block in runner.model.blocks.values()
                  for pool in (block.expert_pool, block.shared_expert_pool) if pool is not None}.values())
    pointers = [t.data_ptr() for t in runner.cache.key_cache + runner.cache.value_cache]
    pointers += [pool.slab.storage.data_ptr() for pool in pools]
    timings, snapshots = [], []
    for _ in range(iterations):
        start = time.perf_counter()
        tokens = runner.run(input_ids, max_new_tokens=max_new_tokens)
        timings.append(time.perf_counter() - start)
        del tokens
        gc.collect()
        if is_cuda:
            torch.cuda.synchronize(runner.device)
            stats = runner.budget.check()
            if stats["allocated_bytes"] != baseline["allocated_bytes"]:
                raise RuntimeError("Live CUDA memory was retained after a completed request")
            if stats["reserved_bytes"] != baseline["reserved_bytes"]:
                raise RuntimeError("CUDA allocator reservation grew after fixed-workload warmup")
            if stats["device_used_bytes"] > baseline["device_used_bytes"]:
                raise RuntimeError("Device-wide memory grew after warmup (driver/external activity or a leak)")
            snapshots.append(stats)
        current = [t.data_ptr() for t in runner.cache.key_cache + runner.cache.value_cache]
        current += [pool.slab.storage.data_ptr() for pool in pools]
        if current != pointers:
            raise RuntimeError("Static K/V or expert slab storage was replaced")
        if (any(block.state is not None for block in runner.model.blocks.values())
                or any(pool.slab.available != 1 for pool in pools)):
            raise RuntimeError("Routing state or an expert lease survived the request")
    return {
        "device": str(runner.device), "iterations": iterations,
        "latency_seconds": timings, "mean_latency_seconds": sum(timings) / len(timings),
        "static_storage_stable": True, "cuda_retention_check": "passed" if is_cuda else "not_run_cpu",
        "cuda_baseline": baseline, "cuda_samples": snapshots,
        "allocation_free_forward": False,
    }
