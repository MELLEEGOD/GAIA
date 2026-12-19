"""Phase 6A. Run on an exclusive GPU after .buildtools/activate.ps1."""
from collections import Counter
from contextlib import ExitStack
import json
import os
import subprocess
import sys
from tempfile import TemporaryFile
from threading import Thread
from time import perf_counter
from unittest.mock import patch

import torch

from . import prefill
from .backbone import Qwen3Backbone
from ..gaia_slabs import paged, SlabConfig
from ..gaia_slabs.verify_phase3a import NEEDLES
from ..gaia_spec.decoder import SpeculativeDecoder

LENGTHS = (1024, 8192, 16384, 32768)
ARENA = 576 << 20
LIMIT = 9 << 29


def peak():
    values = [fn()+ARENA for fn in (torch.cuda.max_memory_allocated, torch.cuda.max_memory_reserved)]
    assert max(values) <= LIMIT
    return [round(n/2**30, 4) for n in values]


def measure(decoder, ids):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    first = decoder.prefill(ids)
    torch.cuda.synchronize()
    seconds = perf_counter()-start
    print("fast", os.getenv("GAIA_FAST_PREFILL"), "fused", os.getenv("GAIA_FUSED_PREFILL_GEMM"),
          ids.size(1), "seconds", round(seconds, 5),
          "tok/s", round(ids.size(1)/seconds, 2), "GiB", peak(), "first", first)
    return seconds


def profile(decoder, ids):
    # Partition a separate instrumented replay with ordered compute-stream events.
    marks = []
    def mark(name):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        marks.append((name, event))

    def timed(fn, name, after):
        def call(*args, **kwargs):
            mark(name)
            result = fn(*args, **kwargs)
            mark(after)
            return result
        return call

    predictor = decoder.cache.predictor
    with ExitStack() as stack:
        stack.enter_context(patch.object(decoder.cache, "prefill_trace", mark, create=True))
        for layer in decoder.model.model.layers:
            for module, name in ((layer.self_attn, "qkv"), (layer.self_attn, "o"),
                                 (layer.mlp, "gate_up"), (layer.mlp, "down")):
                for kind in name.split("_") if name != "qkv" else "qkv":
                    proj = getattr(module, kind+"_proj")
                    after = "rope_kv" if name == "qkv" else "other"
                    stack.enter_context(patch.object(proj, "forward", timed(proj.forward, name, after)))
        stack.enter_context(patch.object(paged, "scaled_dot_product_attention",
            timed(paged.scaled_dot_product_attention, "attention", "other")))
        stack.enter_context(patch.object(predictor, "publish", timed(predictor.publish, "index_stage", "other")))
        mark("other")
        measure(decoder, ids)
        mark("end")
        torch.cuda.synchronize()
    parts = Counter()
    for (name, a), (_, b) in zip(marks, marks[1:]):
        parts[name] += a.elapsed_time(b)
    print("stream ms", {k:round(v, 3) for k,v in parts.items()},
          "background packing ms", predictor.pack_ms,
          "scan ms", predictor.scans[-1:] if ids.size(1)>1152 else [])


def archive(tokenizer, n):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    ids = encode("<|im_start|>system\nRead the archive carefully. Copy the requested passcode "
                 "exactly as written. Output only the passcode.<|im_end|>\n<|im_start|>user\n")
    ids += encode("".join(
        f"Entry {i}: The survey team recorded the weather at the station and filed the daily report.\n"
        for i in range(2000)))
    ids = ids[:n]
    for depth, label, code in NEEDLES:
        record = encode(f"\nImportant: The secret passcode for Project {label} is {code}.\n")
        start = round(n*depth/3200)*32
        ids[start:start+len(record)] = record
    assert len(ids) == n
    return torch.tensor([ids], device="cuda")


def answers(decoder, n):
    # Leave space inside native context for the exact answer and EOS.
    tokenizer = decoder.model.tokenizer
    results = []
    for depth, label, code in NEEDLES:
        text = (f"\nWhat is the secret passcode for Project {label}? "
                "Reply with the passcode only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        question = tokenizer.encode(text, return_tensors="pt", add_special_tokens=False).cuda()
        count = len(tokenizer.encode(code, add_special_tokens=False))
        first = decoder.prefill(question, prefix=n-question.size(1)-count)
        result = [first]+decoder.decode(count)
        answer = tokenizer.decode(result, skip_special_tokens=True).strip()
        print(n, depth, label, answer, result)
        assert answer == code and result[-1] in decoder.eos and decoder.cache.length == n
        results.append(result)
    return results


def compare_chart(cache, n, reference, save):
    # Stream one head at a time. A second 4.5 GiB pinned chart would exhaust host RAM.
    reference.seek(0)
    error = torch.zeros((), device="cuda")
    buffer = torch.empty(n, 128, dtype=torch.half)
    for layer in cache.chart:
        for bank in layer:
            for head in bank:
                data = head[:n]
                if save:
                    reference.write(memoryview(data.numpy()).cast("B"))
                else:
                    assert reference.readinto(memoryview(buffer.numpy()).cast("B")) == buffer.nbytes
                    diff = (data.cuda(non_blocking=True)-buffer.cuda()).abs().amax()
                    torch.maximum(error, diff, out=error)
    if not save:
        # NaN and either infinity also fail, even when present on both sides.
        print("FP16 chart max abs", float(error))
        assert float(error) == 0


@torch.inference_mode()
def benchmark():
    torch.cuda.set_per_process_memory_fraction((LIMIT-ARENA)/torch.cuda.get_device_properties(0).total_memory)
    model = Qwen3Backbone()
    print(torch.cuda.get_device_name(), torch.__version__, model.config.intermediate_size)
    assert model.config.rope_scaling is None
    layout = SlabConfig(arena_bytes=ARENA, window=1024, spotlight=2944, fetch="mapped", refresh=8)
    decoder = SpeculativeDecoder(model, 32768, slabs=layout, speculative=False)
    cache = decoder.cache
    graph = decoder.graphs[1].graph
    assert cache.chart.dtype == cache.local.dtype == cache.spot.dtype == torch.half
    try:
        for n in LENGTHS:
            ids = archive(model.tokenizer, n)
            with TemporaryFile() as reference:
                for flag, fused in (("0", "0"), ("1", "0"), ("1", "1")):
                    os.environ["GAIA_FAST_PREFILL"] = flag
                    os.environ["GAIA_FUSED_PREFILL_GEMM"] = fused
                    if n == 1024:
                        decoder.prefill(ids)
                        if flag == "1" and fused=="0":
                            with patch.object(prefill, "CHUNK", 256):
                                print("256-row projection baseline")
                                measure(decoder, ids)
                            print("512-row projection batch")
                    elapsed = measure(decoder, ids)
                    logits = decoder.last_decode_logits.cpu()
                    assert torch.isfinite(logits).all() and cache.length == n
                    if flag == "0":
                        baseline, expected = elapsed, logits
                    else:
                        print("speedup", baseline/elapsed, "max abs logits", float((expected-logits).abs().max()))
                        assert hasattr(cache, "prefill_plan") and torch.equal(expected, logits)
                        assert elapsed < baseline
                    compare_chart(cache, n, reference, flag=="0")
                    if fused=="1" and n==32768:
                        print("Opt1 speed target", "PASS" if elapsed<15 and n/elapsed>=2185 else "FAIL")
                    if n != 8192:
                        greedy = answers(decoder, n) if n >= 16384 else [int(decoder.current)]+decoder.decode(12)
                        if flag == "0":
                            tokens = greedy
                        else:
                            assert greedy == tokens
                            print("greedy parity", n, "zero recaptures", greedy)
                    profile(decoder, ids)
                    assert decoder.graphs[1].graph is graph
        from ..gaia_spec.verify_phase4a import PROMPT, prompt
        for ids in (prompt(model, PROMPT), prompt(model, PROMPT, True), archive(model.tokenizer, 1024)):
            for fused in ("0", "1"):
                os.environ["GAIA_FUSED_PREFILL_GEMM"] = fused
                result = [decoder.prefill(ids)]+decoder.decode(96)
                if fused=="0":
                    expected = result
                else:
                    assert result == expected and decoder.graphs[1].graph is graph
                    print("greedy match", ids.size(1), len(result), "/", len(expected))
        print("Phase 6A speedup vs eager, parity and standalone VRAM PASS")
    finally:
        decoder.close()


def live():
    from ..gaia_server import live_server, verify_live_server as http

    os.environ["GAIA_FAST_PREFILL"] = "1"
    with live_server("127.0.0.1", 0, auto_sleep=False) as server:
        http.BASE = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        runtime = server.runtime

        def reset():
            with http.request("/v1/gaia/session/reset", {}) as response:
                assert json.load(response)["memory"]["total_tokens"] == 0

        def turn(history, limit):
            with http.request("/v1/chat/completions", dict(messages=history, temperature=0,
                              max_tokens=limit, use_eagle3="auto")) as response:
                data = json.load(response)
            timings = data["timings"]
            state = data["x_gaia_telemetry"]
            print("HTTP", os.environ["GAIA_FAST_PREFILL"], timings, state["memory"], state["vram"])
            assert state["vram"]["peak_reserved_gib"] <= 4.5
            assert state["memory"]["graph_recaptures"] == 0
            return data["choices"][0]["message"], runtime.context[1].copy(), timings

        try:
            timings = {}
            for flag in ("0", "1"):
                os.environ["GAIA_FAST_PREFILL"] = flag
                reset()
                server.owner.submit(runtime.invalidate).result()
                history, tokens, times = [], [], []
                for prompt, limit in (("2+2", 32), ("Print every integer from 1 to 300, one per line. "
                        "No ellipses, no skipping, no explanation.", 1024),
                        ("What is the sum of the last two integers? Reply with just the number.", 32)):
                    history.append(dict(role="user", content=prompt))
                    reply, ids, timing = turn(history, limit)
                    history.append(reply)
                    tokens.append(ids)
                    times.append(timing["ttft_ms"])
                detail = timing["ttft_breakdown_ms"]
                assert detail["cached_prefix_tokens"] and detail["prefilled_tokens"] >= 1000
                reset()
                history = [dict(role="system", content="Answer briefly and accurately."),
                           dict(role="user", content="What is 14 + 23? Reply only with the number.")]
                _, cold, _ = turn(history, 16)
                reset()
                _, reused, timing = turn(history, 16)
                assert cold == reused and timing["ttft_breakdown_ms"]["cached_prefix_tokens"]
                tokens.append(reused)
                times.append(timing["ttft_ms"])
                timings[flag] = times
                if flag == "0":
                    expected = tokens
                else:
                    assert expected == tokens
            print("HTTP Turn 1/2/3/reset ms", timings)
            assert all(timings["1"][i] < timings["0"][i] for i in (0, 2, 3))

            @torch.inference_mode()
            def paged_peaks():
                # HTTP reserves at least one completion row. Use the live owner
                # for a full 32768-row prefill without extending native RoPE.
                from ..gaia_sleep.experts import Activation
                runtime.select(True, False)
                graph = runtime.decoder.graphs[1].graph
                for n in LENGTHS:
                    ids = archive(runtime.model.tokenizer, n)
                    with Activation(runtime.model, ids) as capture:
                        measure(runtime.decoder, ids)
                    assert torch.isfinite(capture.vector()).all()
                    assert graph is runtime.decoder.graphs[1].graph
                    print("server paged", n, peak())

            reset()
            server.owner.submit(paged_peaks).result()
            print("Gates 3 and live VRAM PASS")
        finally:
            server.shutdown()
            thread.join()


def regression():
    # These two drivers include Phase 4A, Phase 5B, TTFT and both requested pytest files.
    for module in ("gaia_qwen3.verify_fused_decode", "gaia_server.verify_phase5c"):
        subprocess.run([sys.executable, "-u", "-m", "moe2council."+module], check=True,
                       env=dict(os.environ, GAIA_FAST_PREFILL="1"))
    print("Gate 5 PASS")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for gate in ("benchmark", "live", "regression"):
            subprocess.run([sys.executable, "-u", "-m", __spec__.name, gate], check=True)
    else:
        {"benchmark": benchmark, "live": live, "regression": regression}[sys.argv[1]]()
