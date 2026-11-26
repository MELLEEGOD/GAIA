"""RTX bundle qualification: alternating graph/NREM trials, live logit proof, raw close drift."""

import argparse
from concurrent.futures import Future
import gc
import json
from pathlib import Path
from statistics import median
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks.benchmark_streaming_sessions import memory, drift
from benchmarks.run_local_rtx2060 import latency
from core.wake_sleep import NREMKnowledgeSeedingWorker
from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest
from moe2council.native_slab import load_native


def factors(model, rank, alternate=False, layers=(-2, -1)):
    patches = []
    for layer in layers:
        projection = model.model.layers[layer].mlp.down_proj
        a = torch.linspace(-1, 1, rank * projection.in_features).view(rank, -1) / projection.in_features ** .5
        b = torch.linspace(-.1, .1, rank * projection.out_features).view(-1, rank) / rank
        patches.append(dict(target_layer=layer, rank=rank,
                            a=a * (1.5 if alternate else 1), b=-b if alternate else b))
    return patches


@torch.inference_mode()
def trial(engine, ids, count, patched, variants, worker):
    engine.patch_bundle(0, variants[0], version=1, wait=True)
    before = memory()
    kernel = engine.create_kernel()
    kernel.allow_reentry = True
    engine._sessions["trial"] = dict(kernel=kernel, rings={0}, ring_id=0, active=True)
    with kernel:
        engine.allocator.run_on_compute_stream(kernel.prepare_decode_graphs)
    graph_id = id(kernel._intent_decode_graph[0])
    samples = torch.empty((count - 1, len(kernel.adapters)), device=ids.device, dtype=torch.float16)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(count - 1)]
    original = kernel.replay_decode
    index = 0

    def replay(current):
        nonlocal index
        token = original(current)
        for column, page in enumerate(kernel._intent_decode_pages):
            samples[index, column].copy_(page[-1])
        events[index].record()
        index += 1
        return token

    kernel.replay_decode = replay
    arrivals, tokens, jobs = [], [], []
    stream = engine.generate_stream(GenerationRequest(
        input_ids=ids, max_new_tokens=count, session_id="trial", intent_label="active"))
    version, variant = 1, 0
    try:
        torch.cuda.synchronize()
        start = perf_counter()
        for token in stream:
            tokens.append(token)
            arrivals.append(perf_counter() - start)
            if patched and len(tokens) % 8 == 0 and len(tokens) <= count - 16:
                version += 1
                variant = 1 - variant
                job = Future()

                def publish(job=job, variant=variant, version=version):
                    try:
                        job.set_result(engine.patch_bundle(0, variants[variant], version=version, wait=True))
                    except BaseException as error:
                        job.set_exception(error)
                        raise

                worker.submit(publish)
                jobs.append(job)
        elapsed = perf_counter() - start
        if not all(job.done() for job in jobs):
            raise AssertionError("NREM publication missed the drain-free decode tail")
        for job in jobs:
            job.result(timeout=20)
        observed = samples.cpu().tolist()
        if len(tokens) != count or index != count - 1 or observed[-1] != [version] * len(kernel.adapters):
            raise AssertionError("Decode did not consume the last complete bundle")
        if any(len(set(row)) != 1 for row in observed):
            raise AssertionError("Decode observed a partial multi-layer publication")
        if patched and len({row[0] for row in observed}) < 3:
            raise AssertionError("Too few distinct live NREM versions consumed")
        timed_logits = engine.allocator.run_on_compute_stream(lambda: kernel.last_decode_logits.cpu())

        def probe():
            for adapter, target in zip(kernel.adapters, kernel._intent_decode_pages):
                target.copy_(engine._ring_pages[0][adapter.offset:adapter.offset + adapter.numel_required])
            kernel._intent_decode_graph[0].replay()
            return kernel._intent_decode_logits.cpu()

        # Replay the actual timed final input/position, then change only its bundle.
        repeated = engine.allocator.run_on_compute_stream(probe)
        torch.testing.assert_close(timed_logits, repeated, rtol=0, atol=0)
        engine.patch_bundle(0, variants[1 - variant], version=version + 1, wait=True)
        alternative = engine.allocator.run_on_compute_stream(probe)
        effect = (alternative.float() - timed_logits.float()).norm().item()
        if effect <= 0 or not torch.isfinite(alternative).all() or id(kernel._intent_decode_graph[0]) != graph_id:
            raise AssertionError("The same live graph must consume changed adapter weights")
        gpu_ms = [left.elapsed_time(right) for left, right in zip(events, events[1:])]
        client_ms = [(right - left) * 1000 for left, right in zip(arrivals, arrivals[1:])]
        result = dict(mode="nrem" if patched else "graph", returned_tokens=len(tokens),
                      tokens_per_second=count / elapsed, ttft_ms=arrivals[0] * 1000,
                      latency_ms=latency(gpu_ms), client_latency_ms=latency(client_ms),
                      inter_token_ms=client_ms, versions=observed, publications=len(jobs),
                      same_graph=True, final_logits_repeat_exact=True, alternative_logits_delta_l2=effect)
    finally:
        stream.close()
        for job in jobs:
            job.result(timeout=20)
        del kernel.replay_decode
        engine.close_session("trial")
        del kernel, samples, events, original
    after = memory()
    result["drift_after_close"] = drift(before, after)
    result["strict_zero_drift"] = all(value == 0 for value in result["drift_after_close"].values())
    return result


def summarize(rows):
    result = {}
    for mode in ("graph", "nrem"):
        selected = [row for row in rows if row["mode"] == mode]
        result[mode] = dict(tokens_per_second=median(row["tokens_per_second"] for row in selected),
                            ttft_ms=median(row["ttft_ms"] for row in selected),
                            p99_ms=median(row["latency_ms"]["p99"] for row in selected),
                            strict_zero_drift=all(row["strict_zero_drift"] for row in selected))
    for metric, name in (("tokens_per_second", "throughput"), ("p99_ms", "p99")):
        result[name + "_change_pct"] = 100 * (result["nrem"][metric] / result["graph"][metric] - 1)
    # Report overlap instead of declaring a small noisy difference a speedup.
    for name, getter in (("throughput", lambda row: row["tokens_per_second"]),
                         ("p99", lambda row: row["latency_ms"]["p99"])):
        ranges = [[getter(row) for row in rows if row["mode"] == mode] for mode in ("graph", "nrem")]
        result[name + "_ranges_overlap"] = max(min(values) for values in ranges) <= min(max(values) for values in ranges)
    result["passed"] = (all(row["strict_zero_drift"] and row["same_graph"] and row["final_logits_repeat_exact"]
                            and row["alternative_logits_delta_l2"] > 0 for row in rows)
                        and result["throughput_ranges_overlap"] and result["p99_ranges_overlap"])
    return result


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--all-layers", action="store_true", help="Qualify the full model depth in one adapter slab")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.tokens < 40 or args.trials < 2 or args.trials % 2 or any(rank not in (1, 4, 8, 16) for rank in args.ranks):
        parser.error("Use >=40 tokens, an even trial count >=2, and ranks 1/4/8/16")
    if not torch.cuda.is_available():
        raise RuntimeError("Native CUDA is required")
    if args.tiny:
        from tests.test_adapter_bundles import full_depth_qwen
        from examples.serve_council import make_tiny_qwen
        model = full_depth_qwen("cuda") if args.all_layers else make_tiny_qwen("cuda")
        ids = torch.tensor([[1, 4, 5]], device="cuda")
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model, cache_dir=ROOT / ".model-cache/hub", local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(args.model, cache_dir=ROOT / ".model-cache/hub", local_files_only=True,
                                                   torch_dtype=torch.float16, device_map="cuda", attn_implementation="sdpa").eval()
        ids = tokenizer.encode("Explain why the sky is blue.", return_tensors="pt").cuda()
    output = args.output_dir or Path(tempfile.mkdtemp(prefix="bundle_sessions_", dir=ROOT / "benchmarks"))
    output.mkdir(parents=True, exist_ok=True)
    layers = tuple(range(len(model.model.layers))) if args.all_layers else (-2, -1)
    report = dict(model="random tiny Qwen" if args.tiny else args.model, gpu=torch.cuda.get_device_name(), ranks={}, layers=list(layers),
                  scope="Client streaming and CUDA-event ITL; model load and graph capture excluded from TTFT/timing. Selected MLP layers in layers field. NREM worker validates/stages/publishes bundles; the generation thread only enqueues jobs.",
                  performance_gate="Measured graph/NREM trial ranges must overlap for throughput and p99; overlap is not proof of equal population means.")
    allocator = load_native().StaticSlabAllocator(page_bytes=64 * 1024 * 1024)
    with NREMKnowledgeSeedingWorker() as worker:
        for rank in args.ranks:
            engine = CouncilEngine(model, config=CouncilEngineConfig(
                capacity=ids.shape[1] + args.tokens + 16, regions=1, target_layers=layers, rank=rank,
                device="cuda", backend="native", trigger_mode="always"), allocator=allocator)
            engine.register_intent("active", 0, [1., 0.])
            variants = [factors(model, rank, alternate, layers) for alternate in (False, True)]
            rows = []
            try:
                for patched in (False, True):
                    trial(engine, ids, args.tokens, patched, variants, worker)
                for number in range(args.trials):
                    for patched in ((False, True) if number % 2 == 0 else (True, False)):
                        row = trial(engine, ids, args.tokens, patched, variants, worker)
                        rows.append(dict(trial=number + 1, **row))
                        print(f"rank={rank} {row['mode']}: {row['tokens_per_second']:.2f} tok/s; "
                              f"p99={row['latency_ms']['p99']:.3f} ms; drift={row['drift_after_close']}", flush=True)
                report["ranks"][str(rank)] = dict(runs=rows, summary=summarize(rows))
            finally:
                for session in tuple(engine._sessions):
                    engine.close_session(session)
                for ring in tuple(engine._ring_pages):
                    engine.evict_ring(ring)
                del engine
                gc.collect()
    report["status"] = "PASS" if all(row["summary"]["passed"] for row in report["ranks"].values()) else "FAIL"
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({rank: row["summary"] for rank, row in report["ranks"].items()}, indent=2), flush=True)
    print(f"{report['status']}: {output}", flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
