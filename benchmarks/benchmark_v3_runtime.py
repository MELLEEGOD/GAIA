"""Measure v3 sampling, shared prefixes, bounded KV swaps and checkpoint parity on RTX 2060."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks.benchmark_adapter_bundles import factors
from benchmarks.benchmark_full_model_sessions import probe
from benchmarks.benchmark_streaming_sessions import memory, drift
from benchmarks.run_local_rtx2060 import latency
from examples.serve_council import load_model_and_tokenizer
from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest


def close_sessions(engine):
    for sid in tuple(engine._sessions):
        engine.close_session(sid)


def ordered(engine, operation):
    with engine._patch_lock, engine.compute_stream_context(), torch.inference_mode():
        return operation()


def turn(engine, ids, count, sid, **options):
    request = GenerationRequest(input_ids=ids, max_new_tokens=count, session_id=sid, eos_token_ids=(), **options)
    arrivals, tokens = [], []
    start = perf_counter()
    with closing(engine.generate_stream(request)) as stream:
        for token in stream:
            tokens.append(token)
            arrivals.append(perf_counter() - start)
    elapsed = perf_counter() - start
    if len(tokens) != count:
        raise AssertionError("Fixed-token benchmark lost output tokens")
    return dict(tokens=tokens, ttft_ms=arrivals[0] * 1000, cached_tokens=request.cached_tokens,
                tokens_per_second=count / elapsed,
                decode_tokens_per_second=(count - 1) / (arrivals[-1] - arrivals[0]),
                itl_ms=[(b - a) * 1000 for a, b in zip(arrivals, arrivals[1:])])


def decode(engine, count):
    ids = torch.tensor([[1, 4, 5]], device=engine.device)
    result = {}
    try:
        for mode, options in (("greedy", {}), ("sampled", dict(temperature=.7, top_p=.9, top_k=40, seed=17))):
            result[mode] = turn(engine, ids, count, "decode", **options)
            engine.close_session("decode")
    finally:
        close_sessions(engine)
    return result


def prefix_timing(engine):
    prefix = tuple([1, 4] * 128)
    ids = torch.tensor([list(prefix) + [5]], device=engine.device)
    manager = engine.session_cache
    ordered(engine, lambda: [manager._drop_prefix() for _ in range(len(manager.prefixes))])
    try:
        fresh = turn(engine, ids, 4, "fresh", shared_prefix=prefix)
        engine.close_session("fresh")
        hit = turn(engine, ids, 4, "hit", shared_prefix=prefix)
        delta = torch.tensor([[hit["tokens"][-1], 6]], device=engine.device)
        reused = turn(engine, delta, 4, "hit")
        if fresh["tokens"] != hit["tokens"] or fresh["cached_tokens"] or hit["cached_tokens"] != len(prefix) or reused["cached_tokens"] <= len(prefix):
            raise AssertionError("Shared/system or retained-session prefix was not reused exactly")
        return dict(fresh=fresh, prefix_hit=hit, reused=reused, exact_token_parity=True, prefix_tokens=len(prefix))
    finally:
        close_sessions(engine)


def snapshot(kernel):
    length = kernel.cache.get_seq_length()
    # Contiguous per-head copies avoid transient GPU packing allocations.
    return dict(banks=[kernel.cache.bank_view(layer, kind)[head, :length].cpu().clone()
                       for layer in range(len(kernel.cache.keys)) for kind in (0, 1) for head in range(kernel.cache.heads)],
                context=kernel.context.storage().view(1, kernel.cache.capacity, -1)[:, :length].cpu().clone(),
                logits=kernel.last_decode_logits.cpu().clone(), length=length, updates=kernel.cache.update_calls,
                native=kernel.cache._native.state(), handoffs=list(kernel.handoffs))


def swaps(engine):
    manager = engine.session_cache
    start_offloads, start_reloads = manager.offloads, manager.reloads
    start_offload_seconds, start_reload_seconds = manager.offload_seconds, manager.reload_seconds
    states, rows = {}, []
    try:
        for index, sid in enumerate(("swap-a", "swap-b", "swap-c")):
            turn(engine, torch.tensor([[1, index + 3, 5]], device=engine.device), 16, sid)
            states[sid] = ordered(engine, lambda sid=sid: snapshot(engine._sessions[sid]["kernel"]))
        slot = manager.slots[0]
        identity = ordered(engine, lambda: (slot.pointers(), id(slot._intent_decode_graph[0])))
        for sid in ("swap-a", "swap-b", "swap-c", "swap-a", "swap-c", "swap-b"):
            before = memory()
            start = perf_counter()
            def activate():
                kernel = manager.acquire(sid)
                engine._sessions[sid]["kernel"] = kernel
                return kernel
            kernel = ordered(engine, activate)
            elapsed = (perf_counter() - start) * 1000
            raw = drift(before, memory())
            actual = ordered(engine, lambda: snapshot(kernel))
            expected = states[sid]
            if any(not torch.equal(a, b) for a, b in zip(actual["banks"], expected["banks"])) or any(
                    not torch.equal(actual[key], expected[key]) for key in ("context", "logits")) or any(
                    actual[key] != expected[key] for key in ("length", "updates", "native", "handoffs")):
                raise AssertionError("KV reload changed tensor bits or decode metadata")
            if ordered(engine, lambda: (kernel.pointers(), id(kernel._intent_decode_graph[0]))) != identity:
                raise AssertionError("Session swap replaced GPU storage or recaptured the graph")
            # This is a fresh forward using restored KV, not a comparison of saved logit copies.
            repeated = probe(engine, sid, 0)
            if not torch.equal(repeated, expected["logits"]):
                raise AssertionError("Actual graph replay after KV reload changed full logits")
            rows.append(dict(session=sid, round_trip_ms=elapsed, drift_bytes=raw, exact_state=True,
                             actual_graph_logits_exact=True, same_gpu_slot_and_graph=True))
        return dict(rows=rows, session_count=3, offloads=manager.offloads - start_offloads,
                    reloads=manager.reloads - start_reloads,
                    mean_offload_ms=1000 * (manager.offload_seconds - start_offload_seconds) / (manager.offloads - start_offloads),
                    mean_reload_ms=1000 * (manager.reload_seconds - start_reload_seconds) / (manager.reloads - start_reloads))
    finally:
        close_sessions(engine)


def checkpoint(engine, path, variants):
    ids = torch.tensor([[1, 4, 5]], device=engine.device)
    try:
        expected = turn(engine, ids, 8, "checkpoint-before")
        logits = ordered(engine, lambda: engine._sessions["checkpoint-before"]["kernel"].last_decode_logits.cpu().clone())
        catalog = engine.list_intents()
        start = perf_counter()
        engine.save_checkpoint(path)
        save_ms = (perf_counter() - start) * 1000
        engine.patch_bundle(0, variants[1], wait=True)
        before = memory()
        start = perf_counter()
        engine.load_checkpoint(path)
        load_ms = (perf_counter() - start) * 1000
        raw = drift(before, memory())
        restored = turn(engine, ids, 8, "checkpoint-after")
        actual = ordered(engine, lambda: engine._sessions["checkpoint-after"]["kernel"].last_decode_logits.cpu().clone())
        if expected["tokens"] != restored["tokens"] or not torch.equal(logits, actual) or catalog != engine.list_intents():
            raise AssertionError("Checkpoint round trip changed logits, tokens or catalog")
        return dict(save_ms=save_ms, load_ms=load_ms, round_trip_ms=save_ms + load_ms,
                    exact_logits=True, exact_tokens=True, exact_catalog=True, load_drift_bytes=raw, bytes=path.stat().st_size)
    finally:
        close_sessions(engine)


def trial(engine, args, path, variants):
    rows = {}
    for name, operation in (("decode", lambda: decode(engine, args.tokens)),
                            ("ttft", lambda: prefix_timing(engine)),
                            ("swaps", lambda: swaps(engine)),
                            ("checkpoint", lambda: checkpoint(engine, path, variants))):
        before = memory()
        row = operation()
        row["drift_after_close"] = drift(before, memory())
        rows[name] = row
    return rows


def summarize(trials):
    modes = {}
    for mode in ("greedy", "sampled"):
        rows = [case["decode"][mode] for case in trials]
        modes[mode] = dict(tokens_per_second=median(row["tokens_per_second"] for row in rows),
                           decode_tokens_per_second=median(row["decode_tokens_per_second"] for row in rows),
                           itl_ms=latency([value for row in rows for value in row["itl_ms"]]),
                           deterministic=all(row["tokens"] == rows[0]["tokens"] for row in rows))
    return dict(decode=modes,
                ttft_ms={mode: median(case["ttft"][mode]["ttft_ms"] for case in trials) for mode in ("fresh", "prefix_hit", "reused")},
                swap_round_trip_ms=latency([row["round_trip_ms"] for case in trials for row in case["swaps"]["rows"]]),
                offload_ms=median(case["swaps"]["mean_offload_ms"] for case in trials),
                reload_ms=median(case["swaps"]["mean_reload_ms"] for case in trials),
                checkpoint_ms={name: median(case["checkpoint"][name] for case in trials) for name in ("save_ms", "load_ms", "round_trip_ms")})


def passes(report):
    def zero(values):
        return set(values) == {"allocated", "reserved", "device_used"} and all(value == 0 for value in values.values())
    return (len(report["trials"]) >= 2 and report["gpu_slots"] == 1
            and set(report["summary"]["decode"]) == {"greedy", "sampled"}
            and report["host_bytes"] <= report["max_host_bytes"]
            and report["tracked_owned_peak_bytes"] <= report["device_capacity_bytes"]
            and all(mode["deterministic"] for mode in report["summary"]["decode"].values())
            and report["summary"]["ttft_ms"]["prefix_hit"] < report["summary"]["ttft_ms"]["fresh"]
            and zero(report["drift_after_teardown"])
            and all(all(zero(row["drift_after_close"]) for row in case.values())
                    and case["ttft"]["exact_token_parity"] and case["swaps"]["session_count"] >= 3
                    and case["swaps"]["reloads"] >= 3 and len(case["swaps"]["rows"]) >= 6
                    and all(row["exact_state"] and row["actual_graph_logits_exact"] and row["same_gpu_slot_and_graph"] and zero(row["drift_bytes"])
                            for row in case["swaps"]["rows"])
                    and all(case["checkpoint"][key] for key in ("exact_logits", "exact_tokens", "exact_catalog"))
                    and zero(case["checkpoint"]["load_drift_bytes"]) for case in report["trials"]))


def markdown(report):
    summary = report["summary"]
    lines = ["# v3 runtime qualification", "", f"Status: **{report['status']}**; model: `{report['model']}`.", "",
             "| Decode | End-to-end tok/s | Steady tok/s | p99 ITL ms |", "| --- | ---: | ---: | ---: |"]
    for mode, row in summary["decode"].items():
        lines.append(f"| {mode} | {row['tokens_per_second']:.3f} | {row['decode_tokens_per_second']:.3f} | {row['itl_ms']['p99']:.3f} |")
    lines.extend(("", f"Warmed-slot TTFT ms: {summary['ttft_ms']}.",
                  f"Mean offload / reload ms: {summary['offload_ms']:.3f} / {summary['reload_ms']:.3f}; swap latency ms: {summary['swap_round_trip_ms']}.",
                  f"Checkpoint ms: {summary['checkpoint_ms']}.",
                  f"GPU slots: {report['gpu_slots']}; host arena: {report['host_bytes']} / {report['max_host_bytes']} bytes.",
                  f"Tracked owned GPU peak: {report['tracked_owned_peak_bytes']} / {report['device_capacity_bytes']} bytes.",
                  f"Raw teardown drift: {report['drift_after_teardown']}.", "",
                  "Sampling: temperature 0.7, top_p 0.9, top_k 40, seed 17. Public-generator token arrival times include sampling and host polling.",
                  "TTFT compares fresh split-prefix prefill, exact 256-token shared-prefix restore, and retained-session deltas with the same warmed GPU slot. Model loading and cold graph capture are excluded from that comparison.",
                  "Swap timing includes host scratch preservation, outgoing offload, GPU scrubbing and incoming restore; full KV/context bits and independent actual graph logits are checked outside timing.",
                  "Primary drift uses raw allocated/reserved/device-used immediately after operations and close. Model, native allocator, GPU slot, graph and bounded host arena remain the common resident workspace; no empty_cache or post-GC substitution.",
                  "The owned GPU budget is peak Torch reserved plus native pool. WDDM device-used saturation cannot exclude paging.", ""))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if not 2 <= args.tokens <= 128 or args.trials < 2:
        parser.error("Use 2..128 tokens and at least two trials")
    if not torch.cuda.is_available() or "RTX 2060" not in torch.cuda.get_device_name():
        raise RuntimeError("This qualification requires the local RTX 2060")
    torch.set_num_threads(1)
    model, tokenizer, _ = load_model_and_tokenizer(argparse.Namespace(mock=args.tiny, model=args.model, device="cuda"))
    engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(capacity=512, regions=1, device="cuda", backend="native",
        rank=4, target_layers=(-2, -1), trigger_mode="always"))
    if engine.backend != "native":
        raise AssertionError("Native backend unexpectedly fell back")
    output = args.output_dir or Path(tempfile.mkdtemp(prefix="v3_runtime_", dir=ROOT / "benchmarks"))
    output.mkdir(parents=True, exist_ok=True)
    variants = [factors(model, 4, variant) for variant in (False, True)]
    engine.patch_bundle(0, variants[0], wait=True)
    engine.register_intent_text("counting", ["Count integers in order"], ring_id=0)
    path = output / "roundtrip.json"
    warmup = trial(engine, args, path, variants)
    before = memory()
    torch.cuda.reset_peak_memory_stats()
    cases = []
    for number in range(args.trials):
        cases.append(trial(engine, args, path, variants))
        print(f"v3 trial {number + 1}: decode={cases[-1]['decode']['greedy']['tokens_per_second']:.2f} tok/s; "
              f"fresh/hit TTFT={cases[-1]['ttft']['fresh']['ttft_ms']:.2f}/{cases[-1]['ttft']['prefix_hit']['ttft_ms']:.2f} ms", flush=True)
    close_sessions(engine)
    for ring in tuple(engine._ring_pages):
        engine.evict_ring(ring)
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), model="random tiny Qwen" if args.tiny else args.model,
                  gpu=torch.cuda.get_device_name(), trials=cases, summary=summarize(cases),
                  cold_slot_ttft_ms=warmup["decode"]["greedy"]["ttft_ms"],
                  gpu_slots=len(engine.session_cache.slots), host_bytes=engine.session_cache.pool.reserved_bytes,
                  host_frames=engine.session_cache.pool.frames, host_frame_bytes=engine.session_cache.pool.frame_bytes,
                  max_host_bytes=engine.config.max_host_bytes, pinned=engine.session_cache.pool.pinned,
                  memory_before=before, memory_after_close=memory(), drift_after_teardown=drift(before, memory()),
                  tracked_owned_peak_bytes=torch.cuda.max_memory_reserved() + engine.allocator.pool_bytes,
                  device_capacity_bytes=torch.cuda.get_device_properties(engine.device).total_memory)
    report["status"] = "PASS" if passes(report) else "FAIL"
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (output / "summary.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report), flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
