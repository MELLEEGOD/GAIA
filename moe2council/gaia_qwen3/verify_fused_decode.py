r"""After . .\.buildtools\activate.ps1 run python -m moe2council.gaia_qwen3.verify_fused_decode."""
import gc
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from . import Qwen3Backbone, Qwen3Kernel
from .int4 import Int4Linear, load_w4
from .verify import PROMPT
from ..gaia_slabs import SlabConfig
from ..gaia_slabs.verify_phase3a import LIMIT, N, NEEDLES, haystack
from ..gaia_spec.decoder import SpeculativeDecoder
from ..gaia_spec.verify_phase4a import prompt


def bandwidth():
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("w4", "fused_decode_ops", "attention"):
            source = Path(__file__).parent / "csrc" / (name+".cu")
            command = ["nvcc", "-arch=sm_75", "-O3", "-Xptxas=-v,-warn-spills",
                       "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
                       "-D__CUDA_NO_HALF2_OPERATORS__", "-c", str(source),
                       "-o", str(Path(tmp)/(name+".obj"))]
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            report = result.stdout + result.stderr
            spills = re.findall(r"(\d+) bytes spill (?:stores|loads)", report)
            regs = re.findall(r"Used (\d+) registers", report)
            print(name, "registers", regs, "spill stores/loads", spills)
            assert regs and len(spills) == 2*len(regs) and all(int(x)==0 for x in spills)
    model = Qwen3Backbone()
    layers = [p for p in model.model.layers[0].modules() if isinstance(p, Int4Linear)]
    assert len(layers) == 7 and all(p.native and not p.legacy for p in layers)
    sizes = [p.packed.nbytes+p.scales.nbytes for p in layers]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    stream = torch.cuda.Stream(priority=-1)
    stream.wait_stream(torch.cuda.current_stream())
    results = {}
    with torch.cuda.stream(stream):
        for m in (1, 4, 2, 3):
            inputs = [torch.randn(m, p.in_features, device="cuda", dtype=torch.half) for p in layers]
            errors, graphs = [], []
            for p, x in zip(layers, inputs):
                ref = (x.float() @ p.unpack().float().T).half()
                y = p(x)
                if m in (1, 4):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        for _ in range(16):
                            y = p(x)
                    graphs.append(graph)
                    graph.replay()
                torch.testing.assert_close(y, ref, rtol=.001, atol=.001)
                errors.append((y-ref).abs().max().item())
            print("M", m, "max abs", max(errors), errors)
            assert max(errors) <= .002
            if graphs:
                results[m] = measure(graphs, sizes, m)
    peak("W4")
    assert min(results[1][1]) >= 210 and results[1][0] >= 210, results[1]
    assert results[4][0] >= 245, results[4]


def measure(graphs, sizes, m):
    # Include activation preparation. For the new per-shape M=1 gate, use
    # >=2 GiB per sample even on K/V. For aggregate M=4 retain Phase 4A's
    # original 160 calls per projection per sample.
    samples = [[] for _ in graphs]
    events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
    # Warm up one whole round, then sample every projection in three rounds
    # to spread WDDM scheduling jitter over all seven shapes.
    for round_id in range(4):
        for graph, size, times in zip(graphs, sizes, samples):
            calls = 16 * ((2**31 + 16*size - 1)//(16*size)) if m == 1 else 160
            for _ in range(calls//16):
                graph.replay()
            events[0].record()
            for stop in events[1:]:
                for _ in range(calls//16):
                    graph.replay()
                stop.record()
            events[-1].synchronize()
            if round_id:
                times.extend(a.elapsed_time(b)/calls for a, b in zip(events, events[1:]))
    times = [statistics.median(row) for row in samples]
    rates = [size/ms/1e6 for size, ms in zip(sizes, times)]
    gb = sum(sizes)/sum(times)/1e6
    print("M", m, "GB/s", dict(zip(("q", "k", "v", "o", "gate", "up", "down"), rates)))
    print("M", m, "aggregate", gb, "GB/s", gb/3.36, "%")
    return gb, rates


def kernels():
    ops = load_w4()
    eps = 1e-6

    def rand(*size):
        return torch.randn(*size, device="cuda", dtype=torch.half)

    def norm(x, w):
        f = x.float()
        return (f*torch.rsqrt(f.square().mean(-1, keepdim=True)+eps)).half()*w

    def error(actual, ref):
        assert torch.isfinite(actual).all()
        diff = (actual.float()-ref.float()).abs().max().item()
        assert diff <= .002, diff
        return diff

    phase = torch.arange(32768, device="cuda")[:, None] * 1e6**(-torch.arange(64, device="cuda")/64)
    table = torch.cat((phase.cos(), phase.sin()), 1)
    for m in range(1, 5):
        h, d, w = rand(m, 2560), rand(m, 2560), rand(2560)
        residual, y = h+d, torch.empty_like(h)
        ops.fused_add_rms_norm(h, d, w, y, eps)
        assert torch.equal(h, residual)
        rms = error(y, norm(residual, w))
        g, u = rand(m, 9728), rand(m, 9728)
        expected = torch.nn.functional.silu(g)*u
        ops.fused_silu_mul(g, u)
        silu = error(g, expected)
        pos = torch.arange(32768-m, 32768, device="cuda")
        q, k, v = rand(m, 4096), rand(m, 1024), rand(m, 1024)
        qw, kw = rand(128), rand(128)
        keys = k.new_zeros((32768, 1024))
        values = torch.zeros_like(keys)
        cos, sin = (a.repeat(1, 2).half()[None] for a in table[pos].chunk(2, -1))
        qr, kr = apply_rotary_pos_emb(norm(q.view(m, 32, 128), qw)[None],
                                      norm(k.view(m, 8, 128), kw)[None], cos, sin, unsqueeze_dim=2)
        ops.fused_qk_norm_rope_kv(q, k, v, qw, kw, table, pos, keys, values, eps)
        rotary = max(error(q, qr.view_as(q)), error(keys[pos], kr.view_as(k)))
        assert torch.equal(values[pos], v) and not keys[:-m].any() and not values[:-m].any()
        print("M", m, "max abs add_rms", rms, "qk_rope_kv", rotary, "silu_mul", silu,
              "nonfinite 0")


def peak(label, arena=0):
    sizes = torch.cuda.max_memory_allocated()+arena, torch.cuda.max_memory_reserved()+arena
    print(label, "peak allocated/reserved GiB", [x/2**30 for x in sizes])
    assert max(sizes) <= LIMIT


def base(model, prompts, enabled):
    kernel = Qwen3Kernel(model)
    assert bool(kernel.native_decode) == enabled
    answers = []
    for ids in prompts:
        kernel.reset_session_state()
        cache = kernel.cache
        first = model(ids, cache, cache.step_positions(ids.size(1))).logits[0, -1].argmax()
        tokens = first.new_empty(97)
        tokens[0] = first
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated()
        start = time.perf_counter()
        for i in range(96):
            tokens[i+1:i+2].copy_(kernel.replay_decode(tokens[i:i+1].view(1, 1)))
        torch.cuda.synchronize()
        print("base", enabled, "tok/s", 96/(time.perf_counter()-start))
        assert torch.cuda.memory_allocated() == allocated
        answers.append(tokens.tolist())
    if enabled:
        # Replay an identical prefix with both ring placements, then detach.
        current = tokens[-1:].view(1, 1)
        pos = kernel.cache.lengths[0]

        def replay():
            kernel.cache.lengths = [pos]*36
            kernel.replay_decode(current)
            return kernel.last_decode_logits.clone()

        original = replay()
        for index, cols in ((30, 2560), (35, 9728)):
            model.attach_ring({index: (torch.randn(2, cols)*.02, torch.randn(2560, 2)*.02)})
            changed = replay()
            assert torch.isfinite(changed).all() and not torch.equal(changed, original)
        model.detach_ring()
        assert torch.equal(original, replay())
    peak("base")
    return answers


def identity():
    model = Qwen3Backbone()
    assert model.config.rope_scaling is None
    prompts = [prompt(model, PROMPT, thinking) for thinking in (False, True)]
    for enabled in (False, True):
        os.environ["GAIA_FUSED_DECODE"] = str(int(enabled))
        for layer in model.modules():
            if isinstance(layer, Int4Linear):
                layer.legacy = not enabled
        torch.cuda.reset_peak_memory_stats()
        outputs = base(model, prompts, enabled)
        if not enabled:
            references = outputs
        assert outputs == references
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        decoder = SpeculativeDecoder(model)
        assert all(bool(g.native_decode) == enabled for g in decoder.graphs.values())
        for thinking, (ids, reference) in enumerate(zip(prompts, references)):
            first = decoder.prefill(ids)
            start = time.perf_counter()
            tokens = decoder.decode(96)
            print("EAGLE-3", enabled, "thinking", bool(thinking), "tok/s",
                  len(tokens)/(time.perf_counter()-start))
            assert [first]+tokens == reference and len(reference)==97
            print("identical to unfused base", len(reference), "/ 97")
        peak("EAGLE-3")
        decoder.close()
        del decoder
        gc.collect()
        torch.cuda.empty_cache()


def eagle_niah():
    layout = SlabConfig(arena_bytes=576 << 20, window=1024, spotlight=2944,
                        refresh=8, fetch="mapped")
    torch.cuda.set_per_process_memory_fraction(
        (LIMIT-layout.arena_bytes)/torch.cuda.get_device_properties(0).total_memory)
    model = Qwen3Backbone()
    decoder = SpeculativeDecoder(model, N+128, slabs=layout)
    graphs = {m: g.graph for m, g in decoder.graphs.items()}
    assert all(g.native_decode for g in decoder.graphs.values())
    cache = decoder.cache
    assert cache.mapped is not None and cache.chart.dtype == cache.local.dtype == torch.half
    ids, offsets = haystack(model.tokenizer)
    try:
        for (depth, label, code), offset in zip(NEEDLES, offsets):
            suffix = (f"\nWhat is the secret passcode for Project {label}? "
                      "Reply with the passcode only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            question = model.tokenizer.encode(suffix, return_tensors="pt", add_special_tokens=False).cuda()
            # Re-seed the draft cache too, so no token from a previous question survives.
            first = decoder.prefill(torch.cat((ids, question), 1))
            assert (cache.predictor.selected == offset).any()
            tokens = decoder.decode(16)
            answer = model.tokenizer.decode([first]+tokens, skip_special_tokens=True).strip()
            print("EAGLE-3 mapped", depth, answer)
            assert answer == code and any(row[0] == 4 for row in decoder.history)
            assert all(decoder.graphs[m].graph is g for m, g in graphs.items())
        print("3/3 EAGLE-3 NIAH, zero recaptures, replays",
              {m: g.replays for m, g in decoder.graphs.items()})
        peak("mapped EAGLE-3", layout.arena_bytes)
    finally:
        decoder.close()


@torch.inference_mode()
def main():
    checks = {"bandwidth": bandwidth, "kernels": kernels, "identity": identity,
              "eagle_niah": eagle_niah}
    if len(sys.argv)==1:
        for name in checks:
            subprocess.run([sys.executable, "-u", "-m", __spec__.name, name], check=True)
        # Includes static, mapped NIAH, paged EAGLE, MagicPIG and the nested
        # Phase 3C suite (Phases 1, 2, 3A, 3B and 32K NIAH).
        subprocess.run([sys.executable, "-u", "-m", "moe2council.gaia_spec.verify_phase4a"],
                       check=True)
        print("All five fused decode gates passed")
        return
    assert os.getenv("GAIA_FUSED_DECODE") != "0" and os.getenv("GAIA_W4_TRITON") != "1"
    torch.cuda.set_per_process_memory_fraction(LIMIT/torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(73)
    checks[sys.argv[1]]()
    print(sys.argv[1], "PASS")


if __name__ == "__main__":
    main()
