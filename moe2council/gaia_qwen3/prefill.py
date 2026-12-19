"""Bounded sm_75 prefill. Decode, probes and illuminated tails stay on their own paths."""
from functools import lru_cache
import os
from pathlib import Path
import sys

import torch

from .decode import native_weights

CHUNK = 512


@lru_cache(maxsize=1)
def load_prefill():
    from torch.utils.cpp_extension import load
    root = Path(__file__).parent / "csrc"
    return load(name="gaia_prefill_sm75", sources=[str(root / name) for name in
                ("prefill_runner.cpp", "prefill.cu", "prefill_w4a16_mma.cu")],
                extra_cflags=["/O2" if sys.platform == "win32" else "-O3"],
                extra_cuda_cflags=["-O3", "-arch=sm_75", "-Xptxas=-v,-warn-spills"])


def enabled(model, count):
    return (count >= 5 and os.getenv("GAIA_FAST_PREFILL") != "0"
            and model.model.layers[0].self_attn.q_proj.native
            and model.config.rms_norm_eps == 1e-6)


def chunks(count, fast):
    # Preserve a 1–4 row final projection on the decode kernel.
    if fast and 256 < count % CHUNK <= 260:
        return [CHUNK]*(count//CHUNK) + [256, count % 256]
    return CHUNK if fast else 256


def embeddings(net, rows):
    """Only the lookup differs for continuous Layer-0 rows."""
    return rows if rows.ndim == 3 else net.embed_tokens(rows)


def block(model, cache, ids):
    n = ids.size(1)
    pos = cache.step_positions(n)
    start = cache.get_seq_length()
    paged = hasattr(cache, "chart")
    if not hasattr(cache, "prefill_plan"):
        banks = [bank if paged else bank.storage()
                 for pair in zip(cache.keys, cache.values) for bank in pair]
        chart = cache.mapped if paged else None
        if chart is None:
            chart = cache.chart if paged else model.down_a
        cache.prefill_plan = load_prefill().Prefill(native_weights(model), banks, chart,
            model.factors, model.down_a, cache.layout.anchors if paged else 0,
            cache.layout.window if paged else 0, cache.capacity)
    fused = os.getenv("GAIA_FUSED_PREFILL_GEMM") != "0"
    masks = []
    for j, rows in enumerate(pos.split(256)):
        offset = start + j*256
        width = offset + len(rows)
        if paged:
            times = rows.new_full((min(width, cache.local.size(3)),), -1)
            times.index_copy_(0, cache.slots[offset:width], rows)
        else:
            times = cache.positions[:width]
        mask = (times <= rows[:, None]).repeat_interleave(4, dim=0)
        if fused:
            # Align the row stride and share one bounded bias tile across all layers and heads.
            width = mask.size(1)
            bias = torch.zeros((len(mask), (width+7)//8*8), device=ids.device, dtype=torch.half)
            mask = bias[:, :width].masked_fill_(~mask, -torch.inf).expand(1, 8, -1, -1)
        masks.append(mask)
    net = model.model
    # Preserve the server routing and EAGLE feature hooks on their original tensors.
    taps = {i: net.layers[i].input_layernorm for i in (1, 2, 18, 33)
            if net.layers[i].input_layernorm._forward_hooks or net.layers[i].input_layernorm._forward_pre_hooks}
    h = embeddings(net, ids)
    cos, sin = net.rotary_emb(h, pos[None])
    h = cache.prefill_plan.run(h[0], cos[0], sin[0], start, masks, model.host_ranks.tolist(),
                               taps, getattr(cache, "prefill_trace", None), fused,
                               [model.deep_a, model.deep_b] if model.deep_active else [])
    if paged:
        cache.length += n
    else:
        cache.lengths = [start+n]*len(cache.lengths)
        cache.update_calls += len(cache.lengths)*len(masks)
    return h[None]
