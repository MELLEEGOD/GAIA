"""Local RTX 2060 measurements; activate .buildtools/activate.ps1 first."""

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
from statistics import median, quantiles
import subprocess
import sys
import tempfile
from threading import Event
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]


def latency(samples):
    percentiles = quantiles(samples, n=100, method="inclusive")
    return dict(p50=median(samples), p90=percentiles[89], p95=percentiles[94],
                p99=percentiles[98], max=max(samples))


def p99_stability(windows):
    p99s = [window["latency_ms"]["p99"] for window in windows]
    if len(p99s) < 2 or any(not math.isfinite(value) or value <= 0 for value in p99s):
        raise ValueError("Stability requires at least two finite positive window p99 values")
    midpoint = len(p99s) // 2
    half_to_half = median(p99s[midpoint:]) / median(p99s[:midpoint])
    last_to_first = p99s[-1] / p99s[0]
    worst_to_median = max(p99s) / median(p99s)
    drift_check = "half_to_half_p99" if len(p99s) >= 4 else "last_to_first_p99"
    return dict(half_to_half_p99=half_to_half, last_to_first_p99=last_to_first,
                worst_window_to_median_p99=worst_to_median, p99_drift_check=drift_check,
                stable_p99=worst_to_median <= 1.5 and (half_to_half if len(p99s) >= 4 else last_to_first) <= 1.25)


def serving_passes(report, case, novel):
    checks = [case["stable_p99"], case["zero_end_drift"],
              all(value == 0 for value in case["drift_bytes"].values()),
              report["all_pages_reacquired_after_teardown"],
              case["physical_pages_touched"] == case["rings"]]
    if novel:
        cache = case["intent_match_cache"]
        checks.extend((case["novel_intents"], not case["intent_cache_enabled"],
                       cache["hits"] == cache["retained"] == 0,
                       case["requests"] == case["capacity_evictions"] > 0,
                       all(row["intent_prototypes"] == case["rings"] for row in case["windows"])))
    else:
        checks.append(case["verified_patches"] > 0)
    return all(checks)


def serving(args):
    from examples import benchmark_sustained_rings as benchmark

    original_run_case, original_latency, original_argv = benchmark.run_case, benchmark.latency, sys.argv

    def measured_case(*positional, **keywords):
        case = original_run_case(*positional, **keywords)
        case.update(p99_stability(case["windows"]))
        return case

    benchmark.latency = latency
    benchmark.run_case = measured_case
    sys.argv = ["benchmark_sustained_rings", "--rings", "8", "16", "--completion-mode", "poll",
                "--windows", str(args.windows), "--window-seconds", str(args.window_seconds),
                "--output", str(args.output)]
    if args.worker == "cold":
        sys.argv.extend(("--no-nrem", "--no-intent-cache", "--novel-intents"))
    try:
        benchmark.main()
    finally:
        benchmark.run_case, benchmark.latency, sys.argv = original_run_case, original_latency, original_argv
    report = json.loads(args.output.read_text(encoding="utf-8"))
    report["criteria"].update(half_to_half_p99_limit=1.25,
                              drift_check="half_to_half_p99 with >=4 windows; last_to_first_p99 otherwise",
                              half_split="first len(windows)//2 windows versus all remaining windows")
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def decode_schedule(trials):
    baseline = [(trial, "eager") for trial in range(trials)]
    return baseline + [(trial, mode) for trial in range(trials)
                       for mode in (("graph", "nrem") if trial % 2 == 0 else ("nrem", "graph"))]


def check_patch_effect(weight_delta_l2, projection_delta_l2, logits_delta_l2):
    values = dict(effective_weight_delta_l2=weight_delta_l2, projection_output_delta_l2=projection_delta_l2,
                  logits_delta_l2=logits_delta_l2)
    if not all(math.isfinite(value) and value > 0 for value in values.values()):
        raise AssertionError(f"Live graph hot-patch must change effective weights, projection output and logits: {values}")
    return values


def check_final_patch_parity(actual, references, token, published_marker, observed_marker):
    import torch

    if published_marker != observed_marker:
        raise AssertionError("The last published patch was not consumed by the final timed token")
    parity = int(published_marker - 1) % 2
    expected, opposite = references[parity], references[1 - parity]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    separation = (expected.float() - opposite.float()).norm().item()
    if not math.isfinite(separation) or separation <= 0:
        raise AssertionError("Factor parity references must produce distinct final logits")
    if token != expected.argmax(-1).item():
        raise AssertionError("The final timed token does not match its published-factor parity")
    return dict(matched=True, last_published_patch_parity=parity, final_token_patch_parity=parity,
                expected_logits_l2_error=(actual.float() - expected.float()).norm().item(),
                opposite_logits_l2_error=separation, final_token_matches_expected_argmax=True,
                last_published_patch_consumed=True,
                reference_scope="untimed same-graph replay, identical final input/position/KV history; final-layer MLP only")


def verify_graph_patch_effect(model, ids, allocator, page_id, page, factors):
    import torch
    from moe2council import LiveAdaptedQwenKernel, NREMHotPatchBridge

    bridge = NREMHotPatchBridge(allocator, device=page.device)
    payload_size = factors[0].numel() + factors[1].numel() + 1
    bridge.rollback(page_id, payload_size, expected_ring_id=0, wait=True)
    kernel = allocator.run_on_compute_stream(lambda: LiveAdaptedQwenKernel(
        model, capacity=ids.shape[1] + 8, regions=1, page=page, trigger_mode="always"))
    captured = {}

    def remember(name):
        def hook(module, inputs, output):
            if torch.cuda.is_current_stream_capturing():
                captured[name] = output
        return hook

    with kernel:
        with kernel.adapter.register_forward_hook(remember("projection")), model.lm_head.register_forward_hook(remember("logits")):
            allocator.run_on_compute_stream(kernel.prepare_decode_graphs)
        graph = kernel.decode_graphs[0][0]

        def probe():
            kernel._graph_input.copy_(ids[:, -1:])
            kernel._graph_pos.zero_()
            graph.replay()
            return {name: tensor.float().cpu() for name, tensor in captured.items()}

        before = allocator.run_on_compute_stream(probe)
        repeated = allocator.run_on_compute_stream(probe)
        for name in ("projection", "logits"):
            torch.testing.assert_close(before[name], repeated[name], rtol=0, atol=0)
        bridge.submit_rank_one_patch(page_id, *factors, expected_ring_id=0, wait=True)
        after = allocator.run_on_compute_stream(probe)
        payload = allocator.run_on_compute_stream(lambda: page[:payload_size].float().cpu())
        width = factors[0].numel()
        torch.testing.assert_close(payload[:-1], torch.cat([factor.reshape(-1).half().float() for factor in factors]), rtol=0, atol=0)
        if payload[-1].item() != 1 or graph is not kernel.decode_graphs[0][0]:
            raise AssertionError("Patch marker or captured graph identity changed unexpectedly")
        effect = check_patch_effect(
            (payload[:width].norm() * payload[width:-1].norm()).item(),
            (after["projection"] - before["projection"]).norm().item(),
            (after["logits"] - before["logits"]).norm().item())
    return dict(effect, same_graph_replayed=True, fixed_input_and_position=True,
                repeated_unpatched_output_identical=True, marker_after_patch=payload[-1].item(),
                timing_scope="untimed verification before warmup; effective weight delta is ||a||2 * ||b||2")


def decode_trial(model, ids, allocator, page_id, page, factors, worker, mode, args):
    import torch
    from moe2council import LiveAdaptedQwenKernel, NREMHotPatchBridge
    from moe2council.generation_kernel import greedy_generate

    bridge = NREMHotPatchBridge(allocator, device=page.device)
    factor_pairs = (factors, (factors[0] * 1.5, -factors[1]))
    bridge.submit_rank_one_patch(page_id, *factors, expected_ring_id=0, wait=True)
    kernel = allocator.run_on_compute_stream(lambda: LiveAdaptedQwenKernel(
        model, capacity=ids.shape[1] + args.tokens, regions=1, page=page, trigger_mode="always"))
    count, submitted = 0, 0
    events = [torch.cuda.Event(enable_timing=True) for _ in range(args.tokens)]
    markers = torch.empty(args.tokens, device=page.device, dtype=torch.float16)
    errors = []
    captured = []
    final_patch_verification = None
    patch_cutoff = args.tokens - min(8, max(2, args.tokens // 4))
    publication_ready = Event()
    publication_ready.set()
    skipped_publications = 0

    def publish(parity):
        try:
            with torch.inference_mode():
                bridge.submit_rank_one_patch(page_id, *factor_pairs[parity], expected_ring_id=0)
        except Exception as error:
            errors.append(str(error))
        finally:
            publication_ready.set()

    def observe():
        nonlocal count
        markers[count].copy_(page[factors[0].numel() + factors[1].numel()])
        events[count].record()
        count += 1

    with kernel:
        if mode != "eager":
            def remember_logits(module, inputs, output):
                if torch.cuda.is_current_stream_capturing():
                    captured.append(output)

            with model.lm_head.register_forward_hook(remember_logits):
                allocator.run_on_compute_stream(kernel.prepare_decode_graphs)
        replay = kernel.replay_decode

        def forward(**kwargs):
            def submit():
                output = model(**kwargs)
                observe()
                return output
            return allocator.run_on_compute_stream(submit)

        def step(current):
            nonlocal submitted, skipped_publications

            def submit():
                token = replay(current)
                observe()
                return token

            token = allocator.run_on_compute_stream(submit)
            if mode == "nrem" and count % 2 == 0 and count <= patch_cutoff:
                if publication_ready.is_set():
                    publication_ready.clear()
                    submitted += 1
                    worker.submit(lambda parity=submitted % 2: publish(parity), label="local_live_rank_one")
                else:
                    skipped_publications += 1
            return token

        if mode != "eager":
            kernel.replay_decode = step
        stream = allocator.run_on_compute_stream(torch.cuda.current_stream)
        stream.synchronize()
        started = perf_counter()
        with torch.cuda.stream(stream):
            tokens = greedy_generate(forward, ids, kernel, max_new_tokens=args.tokens, eos_token_ids=())
        stream.synchronize()
        elapsed = perf_counter() - started
        worker.submit_and_wait(lambda: None, timeout=30)
        stream.synchronize()
        marker_values = markers[:count].tolist()
        final_marker = allocator.run_on_compute_stream(lambda: page[factors[0].numel() + factors[1].numel()].item())
        metrics = allocator.run_on_compute_stream(kernel.verify)
        gaps = [before.elapsed_time(after) for before, after in zip(events, events[1:])]
        decode_seconds = events[0].elapsed_time(events[-1]) / 1000
        if mode == "nrem":
            if len(captured) != 1:
                raise AssertionError("Expected one live logits buffer from the timed graph")
            actual = allocator.run_on_compute_stream(lambda: captured[0].float().cpu())
            if final_marker != marker_values[-1]:
                raise AssertionError(f"Late patch publication: submitted={submitted}, final published={final_marker}, "
                                     f"final timed token observed={marker_values[-1]}")
            parity = submitted % 2
            payload_size = factors[0].numel() + factors[1].numel()
            payload = allocator.run_on_compute_stream(lambda: page[:payload_size].float().cpu())
            expected_payload = torch.cat([factor.reshape(-1).half().float() for factor in factor_pairs[parity]])
            torch.testing.assert_close(payload, expected_payload, rtol=0, atol=0)
            references = []
            for pair in factor_pairs:
                bridge.submit_rank_one_patch(page_id, *pair, expected_ring_id=0, version=final_marker, wait=True)

                def replay_reference():
                    kernel.decode_graphs[0][0].replay()
                    return captured[0].float().cpu()

                references.append(allocator.run_on_compute_stream(replay_reference))
            final_patch_verification = check_final_patch_parity(actual, references, tokens[-1], final_marker, marker_values[-1])
            bridge.submit_rank_one_patch(page_id, *factor_pairs[parity], expected_ring_id=0,
                                         version=final_marker, wait=True)
    if errors:
        raise RuntimeError(f"NREM patch failures: {errors}")
    observed = sorted(set(marker_values) - {1.0})
    return dict(mode=mode, returned_tokens=len(tokens), expected_tokens=args.tokens,
                missing_tokens=args.tokens - len(tokens), observed_token_events=count,
                token_ids=tokens, elapsed_seconds=elapsed, tokens_per_second=len(tokens) / elapsed,
                decode_tokens_per_second=(count - 1) / decode_seconds,
                decode_inter_token_ms=gaps, latency_ms=latency(gaps),
                deadline_ms=args.stall_ms, deadline_misses=sum(value > args.stall_ms for value in gaps),
                patches_submitted=submitted, patches_observed_during_decode=len(observed),
                marker_samples=marker_values, final_marker=final_marker,
                patch_parity_samples=[int(version - 1) % 2 for version in marker_values],
                last_published_patch_parity=submitted % 2, patch_cutoff_token=patch_cutoff,
                skipped_publication_opportunities=skipped_publications,
                publication_policy="at most one pending worker publication; no timed wait; stop before final decode tail",
                final_patch_verification=final_patch_verification,
                publication_ordered=marker_values == sorted(marker_values),
                all_patches_published=final_marker == submitted + 1,
                static_storage_stable=metrics["static_storage_stable"])


def decode(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core.wake_sleep import NREMKnowledgeSeedingWorker
    from moe2council.native_slab import load_native

    with torch.inference_mode():
        tokenizer = AutoTokenizer.from_pretrained(args.model, cache_dir=ROOT / ".model-cache/hub", local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, cache_dir=ROOT / ".model-cache/hub", local_files_only=True,
            torch_dtype=torch.float16, device_map="cuda", low_cpu_mem_usage=True,
            attn_implementation="sdpa").eval()
        ids = tokenizer.apply_chat_template([dict(role="user", content="Explain why the sky is blue in two sentences.")],
                                           add_generation_prompt=True, return_tensors="pt").cuda()
        projection = model.model.layers[-1].mlp.down_proj
        factors = (torch.ones(projection.in_features) / projection.in_features,
                   torch.linspace(-.01, .01, projection.out_features))
        allocator = load_native().StaticSlabAllocator(page_bytes=64 * 1024 * 1024)
        page_id, page = allocator.acquire_slab(0)
        patch_effect = verify_graph_patch_effect(model, ids, allocator, page_id, page, factors)
        gc.collect()
        runs = []
        with NREMKnowledgeSeedingWorker(name="local_rtx2060") as worker:
            for mode in ("eager", "graph", "nrem"):
                decode_trial(model, ids, allocator, page_id, page, factors, worker, mode, args)
                gc.collect()
                torch.cuda.empty_cache()
            schedule = decode_schedule(args.trials)
            for trial, mode in schedule:
                run = decode_trial(model, ids, allocator, page_id, page, factors, worker, mode, args)
                runs.append(dict(trial=trial + 1, **run))
                print(f"{mode}: {run['tokens_per_second']:.2f} tok/s; p99 {run['latency_ms']['p99']:.3f} ms; "
                      f"deadline misses {run['deadline_misses']}; patches {run['patches_observed_during_decode']}", flush=True)
                gc.collect()
        allocator.release_slab(page_id)
        summary = decode_summary(runs)
        result = dict(model=args.model, gpu=torch.cuda.get_device_name(), runs=runs, summary=summary,
                      patch_effect_verification=patch_effect,
                      warmup_modes=["eager", "graph", "nrem"],
                      measured_schedule=[dict(trial=trial + 1, mode=mode) for trial, mode in schedule],
                      ab_order_balanced=args.trials % 2 == 0,
                      comparison_note="Warmed adjacent graph/NREM pairs reverse order each pair; small rate differences are not evidence of a speedup.",
                      adapter="nonzero final-layer down_proj rank-one; NREM alternates A=(a,b), B=(1.5*a,-b); static modes hold A",
                      final_token_verification="Stop asynchronous submissions before a drain-free decode tail; reject late patches; verify actual timed final logits against both factor parities outside timing",
                      token_policy="fixed token count, EOS disabled; no video frame-rate claim",
                      scope="steady decode CUDA-event intervals; end-to-end tok/s includes prefill, excludes capture/load",
                      status="PASS" if all(row["passed"] for row in summary.values()) else "FAIL")
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


def decode_summary(runs):
    result = {}
    reference = runs[0]["token_ids"]
    for mode in ("eager", "graph", "nrem"):
        selected = [run for run in runs if run["mode"] == mode]
        checks = [all((mode == "nrem" or run["token_ids"] == reference) and run["missing_tokens"] == 0
                      and run["observed_token_events"] == run["expected_tokens"]
                      and run["publication_ordered"] and run["static_storage_stable"] for run in selected)]
        if mode == "nrem":
            checks.append(all(run["patches_observed_during_decode"] >= 3 and run["all_patches_published"]
                              and run["deadline_misses"] == 0
                              and set(run["patch_parity_samples"]) == {0, 1}
                              and run["final_patch_verification"]["matched"]
                              and run["final_patch_verification"]["last_published_patch_consumed"] for run in selected))
        result[mode] = dict(median_tokens_per_second=median(run["tokens_per_second"] for run in selected),
                            median_decode_tokens_per_second=median(run["decode_tokens_per_second"] for run in selected),
                            latency_ms=latency([value for run in selected for value in run["decode_inter_token_ms"]]),
                            deadline_misses=sum(run["deadline_misses"] for run in selected),
                            missing_tokens=sum(run["missing_tokens"] for run in selected), passed=all(checks))
    result["nrem"]["p99_change_pct"] = 100 * (result["nrem"]["latency_ms"]["p99"] / result["graph"]["latency_ms"]["p99"] - 1)
    return result


def markdown(report):
    lines = ["# Local RTX 2060 benchmark", "", "| Workload | Rate | Median ms | p90 ms | p99 ms | Check |",
             "| --- | ---: | ---: | ---: | ---: | --- |"]
    memory_rows = []
    for name, section in report["results"].items():
        if "error" in section:
            lines.append(f"| {name} | — | — | — | — | ERROR |")
            continue
        if name == "decode":
            for mode, row in section["summary"].items():
                timing = row["latency_ms"]
                lines.append(f"| {mode} decode | {row['median_tokens_per_second']:.2f} tok/s | "
                             f"{timing['p50']:.3f} | {timing['p90']:.3f} | {timing['p99']:.3f} | "
                             f"{'PASS' if row['passed'] else 'FAIL'} |")
        else:
            for case in section["cases"]:
                timing = case["latency_ms"]
                passed = serving_passes(section, case, name == "cold")
                lines.append(f"| {name} {case['rings']} rings | {case['requests_per_second']:.2f} req/s | "
                             f"{timing['p50']:.3f} | {timing['p90']:.3f} | {timing['p99']:.3f} | {'PASS' if passed else 'FAIL'} |")
                memory_rows.append(f"| {name}/{case['rings']} | {case['start_memory_bytes']} | "
                                   f"{case['end_memory_bytes']} | {case['drift_bytes']} |")
    lines.extend(("", "## VRAM bytes", "", "| Workload | Start | End | Drift |", "| --- | --- | --- | --- |", *memory_rows))
    if "summary" in report["results"].get("decode", {}):
        nrem = report["results"]["decode"]["summary"]["nrem"]
        lines.extend(("", f"NREM: {nrem['deadline_misses']} deadline misses; {nrem['missing_tokens']} missing tokens; "
                      f"p99 change vs graph control {nrem['p99_change_pct']:+.2f}%."))
    lines.extend(("", "Serving is the existing real-slab projection stress workload, not full-model request throughput.",
                  "Decode intervals use CUDA events. Zero stalls means zero observed token gaps over the configured deadline,",
                  "not proof of literally zero synchronization or video frame drops. Inspect raw samples and NREM p99 change.", ""))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--windows", type=int, default=12)
    parser.add_argument("--window-seconds", type=float, default=5)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--stall-ms", type=float, default=100, help="Report decode gaps exceeding this explicit deadline")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--worker", choices=("serving", "cold", "decode"), help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if (args.windows < 2 or args.window_seconds < 1 or not math.isfinite(args.window_seconds)
            or args.tokens < 8 or args.trials < 1 or args.stall_ms <= 0 or not math.isfinite(args.stall_ms)):
        parser.error("Need >=2 windows, >=1 second/window, >=8 tokens, >=1 trial, positive finite deadline")
    if args.worker:
        sys.path.insert(0, str(ROOT))
        import torch
        if not torch.cuda.is_available() or "RTX 2060" not in torch.cuda.get_device_name(0):
            raise RuntimeError("This benchmark requires the local RTX 2060")
        if args.worker == "decode":
            decode(args)
        else:
            serving(args)
        return 0
    output = args.output_dir.resolve() if args.output_dir else Path(tempfile.mkdtemp(prefix="local_rtx2060_", dir=ROOT / "benchmarks"))
    if args.output_dir:
        output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", TORCH_CUDA_ARCH_LIST="7.5",
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               TORCH_EXTENSIONS_DIR=str(ROOT / "benchmarks/native_test_extensions"),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), gpu="NVIDIA GeForce RTX 2060",
                  settings=vars(args).copy(), results={}, commands={})
    report["settings"]["output_dir"] = str(output)
    report["settings"]["output"] = None
    for name in ("serving", "cold", "decode"):
        raw = output / f"{name}.json"
        invocation = [sys.executable, str(Path(__file__).resolve()), "--worker", name, "--output", str(raw),
                      "--windows", str(args.windows), "--window-seconds", str(args.window_seconds),
                      "--tokens", str(args.tokens), "--trials", str(args.trials),
                      "--stall-ms", str(args.stall_ms), "--model", args.model]
        report["commands"][name] = invocation
        print(f"Running {name}: {output / (name + '.log')}", flush=True)
        try:
            with (output / f"{name}.log").open("w", encoding="utf-8") as log:
                completed = subprocess.run(invocation, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode:
                raise RuntimeError(f"Exit {completed.returncode}; inspect {name}.log")
            section = json.loads(raw.read_text(encoding="utf-8"))
            if name != "decode":
                section["status"] = "PASS" if all(serving_passes(section, case, name == "cold") for case in section["cases"]) else "FAIL"
            report["results"][name] = section
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            report["results"][name] = dict(status="ERROR", error=str(error))
        (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        (output / "summary.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report), flush=True)
    print(f"Evidence: {output}", flush=True)
    return 0 if all(section["status"] == "PASS" for section in report["results"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
