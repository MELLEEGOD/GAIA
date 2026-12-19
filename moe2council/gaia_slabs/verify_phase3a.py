"""Run python -m moe2council.gaia_slabs.verify_phase3a after .buildtools/activate.ps1."""
import gc
import statistics
import time
from types import SimpleNamespace

import torch

from . import CpuFlashlightPredictor, NativeSlabStore, SlabConfig, load_native
from ..gaia_control.confidence import ExpertPatch
from ..gaia_qwen3 import Qwen3Backbone, Qwen3Engine

LIMIT = 9 << 29
N = 16384
NEEDLES = [(10, "Orchid", "M7Q9T2"), (50, "Falcon", "K4W8P6"), (90, "Cobalt", "R3Z5V1")]


def arena_gate():
    native = load_native()
    free = torch.cuda.mem_get_info()[0]
    arena = native.StaticSlabAllocator()
    print("1 GiB arena, device free delta", free-torch.cuda.mem_get_info()[0])
    a, b = arena.acquire(), arena.acquire()
    x, y = arena.view(a), arena.view(b)
    assert x.untyped_storage().nbytes() == 1 << 30
    assert y.data_ptr()-x.data_ptr() == x.nbytes == 4096
    x.fill_(1)
    y.fill_(2)
    arena.swap(a, b)
    assert arena.view(a).data_ptr() == y.data_ptr() and arena.view(b).data_ptr() == x.data_ptr()
    arena.release(b)
    assert arena.view(arena.acquire()).data_ptr() == x.data_ptr()
    del arena, x, y

    model = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=2, num_key_value_heads=2,
                            head_dim=128), host=torch.empty(2, 2, 1, 8), detach_ring=lambda: None)
    store = NativeSlabStore(model, 1024, SlabConfig(arena_bytes=2<<20, anchors=32,
                                                window=256, spotlight=128))
    store.pin("probe", 0, torch.ones(1, 8), torch.ones(8, 1))
    patch = ExpertPatch(("probe",), {})
    src = torch.randn_like(store.local)
    src.flatten()[0] = -0.
    store.local.copy_(src)
    for i, (k, v) in enumerate(store.local):
        store.arena.offload(store.chart, i, 0, k, v)
    store.length = src.size(3)
    store.evict_to_ram("r", patch)
    assert store.chart.is_pinned() and store.chart.is_contiguous()
    assert torch.equal(src.cpu().view(torch.int16), store.snapshots["r"].view(torch.int16))
    store.swap_out("r")
    store.chart.zero_()
    store.local.zero_()
    assert "r" not in store.snapshots and 0 in store.prefetch(patch, ring_id="r")
    err = (store.local-src).abs().max().item()
    assert err == 0 and torch.equal(store.local.view(torch.int16), src.view(torch.int16))
    store.cold["r"][0].close()
    print("Gates 1-2 PASS. FP16 HND -> mmap -> arena bit identical, max abs error", err)


def benchmark(cache):
    torch.cuda.synchronize()
    f = CpuFlashlightPredictor(cache)
    q = torch.randn((36, 8, 4, 128))
    assert cache.length >= N and f.index.device.type == "cpu"
    def once():
        return f.score_and_stage("benchmark", "ring", q, (0, N), cache)
    ids, stage, cold = once()
    assert f.index[:, :, :N].numel() == 36*8*N*128//4
    assert stage.is_pinned()
    page = cache.layout.page
    rows = (ids[..., None] + torch.arange(page)).flatten(2)
    for i in range(36):
        expected = torch.gather(cache.chart[i], 2, rows[i][None, :, :, None].expand(2, 8, -1, 128))
        assert torch.equal(expected.view(torch.int16), stage[i].view(torch.int16))
    times = [once()[2] for _ in range(5)]
    print("Gate 3 AVX2 36x8x16384, 4 queries/head, scan + gather ms", times,
          "median", statistics.median(times), "with index build", cold)
    f.close()


def haystack(tokenizer):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)
    prefix = encode("<|im_start|>system\nRead the archive carefully. Copy the requested passcode "
                    "exactly as written. Output only the passcode.<|im_end|>\n<|im_start|>user\n")
    filler = encode("".join(
        f"Entry {i}: The survey team recorded the weather at the station and filed the daily report.\n"
        for i in range(1000)))
    ids = (prefix + filler)[:N]
    assert len(ids) == N
    starts = []
    for depth, label, code in NEEDLES:
        record = encode(f"\nImportant: The secret passcode for Project {label} is {code}.\n")
        start = round(N*depth/100/32)*32
        assert len(record) <= 32
        ids[start:start+len(record)] = record
        starts.append(start)
    return torch.tensor([ids], device="cuda"), starts


def live():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = Qwen3Backbone()
    tokenizer = model.tokenizer
    layout = SlabConfig(arena_bytes=576<<20, window=1024, spotlight=2944)
    engine = Qwen3Engine(model, N+128, slabs=layout)
    kernel = engine.session_cache.acquire(None)
    cache = kernel.cache
    f = cache.predictor
    assert cache.chart.is_pinned() and cache.chart.dtype == torch.float16
    print("Weights", model.weight_bytes, "arena", layout.arena_bytes, "chart", cache.chart.nbytes,
          "anchors/window/spotlight", layout.anchors, layout.window, layout.spotlight)

    def forward(ids):
        return model(ids, cache, cache.step_positions(ids.size(1))).logits[0, -1]

    prompt, starts = haystack(tokenizer)
    t = time.perf_counter()
    logits = forward(prompt)
    assert torch.isfinite(logits).all() and cache.length == N
    print("16K shared prefix prefill seconds", time.perf_counter()-t)
    benchmark(cache)
    results = []
    for (depth, label, code), offset in zip(NEEDLES, starts):
        kernel.truncate(N)
        question = (f"\nWhat is the secret passcode for Project {label}? "
                    "Reply with the passcode only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        suffix = tokenizer.encode(question, add_special_tokens=False, return_tensors="pt").cuda()
        logits = forward(suffix)
        assert torch.isfinite(logits).all() and f.selected is not None
        assert layout.anchors <= offset < cache.length-layout.window
        hits = int((f.selected == offset).sum())
        tokens = [int(logits.argmax())]
        start = time.perf_counter()
        concurrent = published = 0
        finite = []
        for _ in range(24):
            if tokens[-1] in engine.config.eos_token_ids:
                break
            overlap = f.pending is not None and not f.pending.done()
            scans = len(f.scans)
            logits = forward(torch.tensor([[tokens[-1]]], device="cuda"))
            finite.append(torch.isfinite(logits).all())
            tokens.append(int(logits.argmax()))
            concurrent += int(overlap)
            published += len(f.scans)-scans
        speed = (len(tokens)-1)/(time.perf_counter()-start)
        assert torch.stack(finite).all()
        answer = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        passed = answer == code and hits > 0
        print(depth, "%", offset, "expected", code, "got", repr(answer), "PASS" if passed else "FAIL",
              "focus", f.focus, "head hits", hits, "decode tok/s", speed,
              "overlapping steps", concurrent, "refreshes", published)
        results.append((passed, concurrent, published))
    f.close()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    owned = tuple(x+layout.arena_bytes for x in peak)
    print("Peak bytes allocated/reserved torch", peak, "including native arena", owned)
    assert max(owned) <= LIMIT
    assert any(x[1] for x in results) and any(x[2] for x in results)
    assert all(x[0] for x in results)
    print("Gates 3-4 PASS")


@torch.inference_mode()
def main():
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    torch.manual_seed(73)
    arena_gate()
    gc.collect()
    live()


if __name__ == "__main__":
    main()
