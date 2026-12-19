"""Full native context including each question and generated passcode."""
import statistics
import time

import torch

from . import SlabConfig, load_native
from .verify_phase3a import NEEDLES, LIMIT
from ..gaia_qwen3 import Qwen3Backbone, Qwen3Engine
from ..gaia_qwen3.int4 import Int4Linear

N = 32768


def check_selector():
    """Exercise exact ties, bad EMA guesses, outlier retention and zero-miss reuse."""
    native = load_native()
    page, k, n = 32, 12, 32768
    chart = native.pinned(1, 1, n)
    stage = native.pinned(1, 1, k*page)
    chart.zero_()
    keys = chart[0, 0, 0]
    rng = torch.Generator().manual_seed(73)
    keys.copy_(torch.randint(-2, 2, keys.shape, generator=rng))
    keys[-page::2] = 100
    keys[-page+1::2] = -100
    q = torch.randint(-127, 128, (1, 1, 1, 128), generator=rng).float()
    q[..., 0] = 127
    index = torch.empty(1, 1, n, 32, dtype=torch.uint8)
    ids = torch.empty(1, 1, k, dtype=torch.int32)
    old = torch.full_like(ids, -1)
    slots = torch.empty(2*k, dtype=torch.long)
    ema = torch.full((1, 1, 1), 65000.)

    def scan(pins, retained):
        return native.score(chart, index, q, stage, ids, 0, n, 0, n, page, 1, -1,
                            [ema, old, slots], k, pins, retained)

    assert scan(0, 0) == 2*k
    scores = ((keys.float()+2).clamp(0, 3) @ q.flatten()).view(-1, page).amax(1)
    expected = scores.argsort(descending=True, stable=True)[:k]*page
    assert torch.equal(ids.flatten(), expected)
    q.zero_()
    assert scan(1, 0) == 2*k
    assert ids.flatten().tolist() == [n-page] + list(range(0, (k-1)*page, page))
    old.copy_(ids)
    ema.fill_(-65000)
    assert scan(1, 1) == 0 and torch.equal(ids, old)
    q.fill_(-1)
    assert 0 < scan(1, 1) < 2*k and ids[0, 0, 0] == n-page


@torch.inference_mode()
def main():
    layout = SlabConfig(arena_bytes=576 << 20, window=1024, spotlight=2944, refresh=2)
    torch.cuda.set_per_process_memory_fraction(
        (LIMIT-layout.arena_bytes)/torch.cuda.get_device_properties(0).total_memory)
    check_selector()
    model = Qwen3Backbone()
    assert model.config.rope_scaling is None
    assert all(l.native for l in model.modules() if isinstance(l, Int4Linear))
    engine = Qwen3Engine(model, N, slabs=layout)
    kernel = engine.session_cache.acquire(None)
    cache = kernel.cache
    f = cache.predictor
    assert cache.chart.dtype == cache.local.dtype == cache.spot.dtype == torch.half
    assert cache.chart.is_pinned()
    assert cache.local.size(3)+cache.spot.size(3) <= 4096

    def encode(text):
        return model.tokenizer.encode(text, add_special_tokens=False)

    def forward(ids):
        x = torch.tensor([ids], device="cuda")
        return model(x, cache, cache.step_positions(len(ids))).logits[0, -1]

    ids = encode("<|im_start|>system\nRead the archive carefully. Copy the requested passcode "
                 "exactly as written. Output only the passcode.<|im_end|>\n<|im_start|>user\n")
    ids += encode("".join(
        f"Entry {i}: The survey team recorded the weather at the station and filed the daily report.\n"
        for i in range(2000)))
    ids = ids[:N]
    assert len(ids) == N
    starts = []
    for depth, label, code in NEEDLES:
        record = encode(f"\nImportant: The secret passcode for Project {label} is {code}.\n")
        offset = round(N*depth/100/layout.page)*layout.page
        ids[offset:offset+len(record)] = record
        starts.append(offset)
    torch.cuda.synchronize()
    start = time.perf_counter()
    assert torch.isfinite(forward(ids)).all() and cache.length == N
    print("32768 prefill seconds", time.perf_counter()-start, "FP16 host bytes", cache.chart.nbytes)
    passed = steps = elapsed = 0
    warm = []
    for (depth, label, code), offset in zip(NEEDLES, starts):
        suffix = encode(f"\nWhat is the secret passcode for Project {label}? "
                        "Reply with the passcode only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        # Replace trailing filler, never extend RoPE or the native chart.
        kernel.truncate(N-len(suffix)-len(encode(code)))
        tokens = [int(forward(suffix).argmax())]
        pins = f.selected[..., :f.pins].clone()
        hits = int((f.selected == offset).sum())
        assert f.pins == 3 and hits and offset < cache.length-layout.window
        before = len(f.scans)
        start = time.perf_counter()
        while cache.length < N and tokens[-1] not in engine.config.eos_token_ids:
            tokens.append(int(forward(tokens[-1:]).argmax()))
        elapsed += time.perf_counter()-start
        steps += len(tokens)-1
        f.publish(wait=True)
        torch.cuda.synchronize()
        warm.extend(range(before, len(f.scans)))
        assert torch.equal(f.selected[..., :f.pins], pins)
        # Check physical slot placement after a mixture of hits and misses,
        # including the last layer beyond the 32-bit half-word offset.
        for layer in (0, cache.layers-1):
            rows = (f.selected[layer, :, :, None] + torch.arange(layout.page)).flatten(1)
            expected = torch.gather(cache.chart[layer], 2, rows[None, :, :, None].expand(2, 8, -1, 128))
            assert torch.equal(f.visible[layer].cpu().view(torch.int16), expected.view(torch.int16))
        answer = model.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        print(depth, offset, label, repr(answer), "expected", code, "heads", hits,
              "length", cache.length, "pins", f.pins)
        passed += answer == code and cache.length == N and tokens[-1] in engine.config.eos_token_ids
    f.close()
    for name, indexes in (("all", range(len(f.scans))), ("refresh", warm)):
        total, misses = map(sum, zip(*(f.transfers[i] for i in indexes)))
        full = total*layout.page*256
        sent = misses*(layout.page*256+8)
        print(name, "scan + gather ms", [round(f.scans[i], 2) for i in indexes],
              "median", statistics.median(f.scans[i] for i in indexes),
              "hit %", 100*(1-misses/total), "PCIe bytes", sent, "/", full,
              "saved %", 100*(1-sent/full))
        assert sent < full
    peak = tuple(n+layout.arena_bytes for n in
                 (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()))
    print("32K", passed, "/3", steps/elapsed, "tok/s", "peak including arena", peak)
    assert passed == 3 and max(peak) <= LIMIT


if __name__ == "__main__":
    main()
