"""Sequential local hardware signoff; activate the project toolchain first."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.atomic_io import atomic_write


BENCHMARKS = ROOT / "benchmarks"


def unittest_counts(output):
    summaries = list(re.finditer(r"^Ran (\d+) tests? in [^\r\n]+\r?\n\s*\r?\n(OK|FAILED)(?: \(([^\r\n]*)\))?", output, re.MULTILINE))
    if not summaries:
        raise ValueError("No complete unittest discovery summary; inspect tests.log")
    summary = summaries[-1]
    counts = dict(total=int(summary[1]), failures=0, errors=0, skipped=0, expected_failures=0, unexpected_successes=0)
    for key, value in re.findall(r"([a-z ]+)=(\d+)", summary[3] or ""):
        key = key.strip().replace(" ", "_")
        if key in counts:
            counts[key] = int(value)
    counts["passed"] = max(0, counts["total"] - sum(counts[key] for key in
                           ("failures", "errors", "skipped", "expected_failures", "unexpected_successes")))
    counts["successful"] = summary[2] == "OK" and counts["total"] > 0
    counts["pass_count_basis"] = "unittest summary totals; subtest failures may count separately"
    return counts


def pytest_counts(output):
    summaries = re.findall(r"^=+ (.+) in [^\r\n]+ =+$", output, re.MULTILINE)
    if not summaries:
        raise ValueError("Missing pytest summary")
    counts = {key: int(value) for value, key in re.findall(r"(\d+) (passed|skipped|failed|error|errors)", summaries[-1])}
    counts["successful"] = counts.get("passed", 0) > 0 and not any(counts.get(key, 0) for key in ("failed", "error", "errors"))
    return counts


def zero_drift(values):
    return set(values) == {"allocated", "reserved", "device_used"} and all(value == 0 for value in values.values())


def benchmark_passes(name, data):
    if name == 'formal_mock':
        from benchmarks.eval_formal_suite import CONFIGURATIONS
        return (data['status'] == 'MOCK' and data['mock'] is True
                and set(data['configurations']) == set(CONFIGURATIONS)
                and all(row['summary']['pass_at_1'] == 1. and row['peak_vram_bytes'] is None
                        for row in data['configurations'].values()))
    if name == 'v4_engine':
        from benchmarks.benchmark_v4_engine import passes
        return data['status'] == 'PASS' and data['profile'] != 'tiny_smoke' and passes(data)
    if name == "v3_runtime":
        from benchmarks.benchmark_v3_runtime import passes
        return data["status"] == "PASS" and passes(data)
    if name == "streaming":
        sessions = data["sessions"]
        if set(data["summary"]) != {"batch", "stream"}:
            raise ValueError("Missing streaming timing summary")
        return (data["status"] == "PASS" and data["batch_stream_token_parity"] is True
                and {session["mode"] for session in sessions} == {"batch", "stream"}
                and len(sessions) == 2
                and all(len(session["turns"]) == 3 and session["strict_zero_drift"] is True
                        and zero_drift(session["drift_after_close"]) for session in sessions))
    if name in ("bundles", "full_model", "full_depth"):
        expected = {"16"} if name == "full_depth" else {"1", "4", "8"} if name == "bundles" else {"4", "8"}
        if name == 'full_depth' and data.get('layers') != list(range(28)):
            return False
        if data["status"] != "PASS" or set(data["ranks"]) != expected:
            return False
        for rank in data["ranks"].values():
            if not rank["summary"]["passed"]:
                return False
            cases = rank["runs"] if name != "full_model" else rank["trials"]
            if not cases or not all(case["strict_zero_drift"] and zero_drift(case["drift_after_close"]) for case in cases):
                return False
            if name != "full_model":
                if {case["mode"] for case in cases} != {"graph", "nrem"}:
                    return False
                if not all(case["same_graph"] and case["final_logits_repeat_exact"] and case["alternative_logits_delta_l2"] > 0 for case in cases):
                    return False
            else:
                for case in cases:
                    if not (case["under_device_ceiling"] and case["tracked_owned_peak_bytes"] <= case["device_capacity_bytes"] and len(case["turns"]) == 6 and case['gpu_slots'] == 1):
                        return False
                    for row in case["turns"]:
                        if not (row["same_kernel_graph_and_storage"] and row["prefix_preserved"] and row["final_logits_repeat_exact"]
                                and row["alternative_logits_delta_l2"] > 0 and row['independent_host_state'] and row["consumed_markers"] == [row["published_version"]] * 2
                                and (row["turn"] == 1 or row["cached_tokens"] > 0)):
                            return False
        return True
    results = data["results"]
    if set(results) != {"serving", "cold", "decode"}:
        raise ValueError("Missing local benchmark suites")
    for suite in ("serving", "cold"):
        if results[suite]["status"] != "PASS" or sorted(case["rings"] for case in results[suite]["cases"]) != [8, 16]:
            return False
        if not all(zero_drift(case["drift_bytes"]) and case["stable_p99"] is True for case in results[suite]["cases"]):
            return False
    return results["decode"]["status"] == "PASS"


def compact_attempt(stage):
    """Keep retry provenance and failures, without nesting old benchmark datasets."""
    result = {key: stage[key] for key in ('status', 'returncode', 'seconds', 'command', 'log', 'artifact', 'error',
        'retry_reason', 'counts', 'data_sha256', 'failure_metrics') if key in stage}
    if 'data' in stage:
        data = stage['data']
        result['data_sha256'] = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        failures = {}
        def walk(value, path='data'):
            if len(failures) >= 32:
                return
            if isinstance(value, dict):
                for key, item in value.items():
                    label = path + '.' + key
                    if key in ('passed', 'strict_zero_drift', 'stable_p99', 'under_device_ceiling') and item is False:
                        failures[label] = item
                        for metric in ('throughput_change_pct', 'p99_change_pct'):
                            if metric in value:
                                failures[path + '.' + metric] = value[metric]
                    elif key == 'status' and item in ('FAIL', 'ERROR'):
                        failures[label] = item
                    elif 'drift' in key and isinstance(item, dict) and set(item) == {'allocated', 'reserved', 'device_used'} and any(item.values()):
                        failures[label] = item
                    else:
                        walk(item, label)
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    walk(item, path + f'[{index}]')
        walk(data)
        result['failure_metrics'] = failures
    return result


def retained_attempts(previous):
    result = {}
    for name, stage in previous.get('stages', {}).items():
        records = []
        def collect(attempt):
            for older in attempt.get('previous_attempts', []):
                collect(older)
            compact = compact_attempt(attempt)
            if compact not in records:
                records.append(compact)
        for attempt in stage.get('previous_attempts', []):
            collect(attempt)
        if stage.get('status') in ('FAIL', 'ERROR'):
            collect(stage)
        if records:
            result[name] = records
    return result


def markdown(report):
    lines = ["# Local hardware signoff", "", f"Status: **{report['status']}**; profile: **{report['profile']}**.",
             "Quick is a smoke check, not a replacement for sustained qualification.", "",
             "| Stage | Status | Exit code | Seconds |", "| --- | --- | ---: | ---: |"]
    for name, stage in report["stages"].items():
        lines.append(f"| {name} | {stage['status']} | {stage['returncode']} | {stage['seconds']:.2f} |")
    for name, stage in report["stages"].items():
        for attempt in stage.get("previous_attempts", []):
            lines.extend(("", f"Prior {name} attempt: **{attempt['status']}**, exit {attempt['returncode']}; "
                          f"{attempt.get('retry_reason', 'see retained failure metrics')}. Compact metadata, hashes and failing metrics remain in JSON."))
    tests = report["stages"].get("tests", {}).get("counts")
    if tests:
        lines.extend(("", "## Unittest discovery", "", ", ".join(f"{key}: {tests[key]}" for key in
                      ("total", "passed", "failures", "errors", "skipped", "expected_failures", "unexpected_successes"))))
    streaming = report["stages"].get("streaming", {}).get("data")
    if streaming:
        lines.extend(("", "## Streaming", "", "| Mode | Client TTFT ms | Median ITL ms | tok/s |", "| --- | ---: | ---: | ---: |"))
        for mode, row in streaming["summary"].items():
            interval = "n/a" if row["median_itl_ms"] is None else f"{row['median_itl_ms']:.3f}"
            lines.append(f"| {mode} | {row['ttft_ms']:.3f} | {interval} | {row['tokens_per_second']:.3f} |")
        for session in streaming["sessions"]:
            lines.append(f"\n{session['mode']} strict immediate post-close drift bytes: {session['drift_after_close']}.")
    local = report["stages"].get("local", {}).get("data")
    if local:
        lines.extend(("", "## Serving and cold admission", "", "| Case | req/s | p50 ms | p90 ms | p99 ms | Drift bytes |", "| --- | ---: | ---: | ---: | ---: | --- |"))
        for suite in ("serving", "cold"):
            for case in local["results"][suite].get("cases", []):
                timing = case["latency_ms"]
                lines.append(f"| {suite}/{case['rings']} | {case['requests_per_second']:.3f} | {timing['p50']:.3f} | {timing['p90']:.3f} | {timing['p99']:.3f} | {case['drift_bytes']} |")
        decode = local["results"].get("decode", {}).get("summary", {})
        if decode:
            lines.extend(("", "## Decode", "", "| Mode | tok/s | p99 ms |", "| --- | ---: | ---: |"))
            for mode, row in decode.items():
                lines.append(f"| {mode} | {row['median_tokens_per_second']:.3f} | {row['latency_ms']['p99']:.3f} |")
    control = report.get("decoder_control")
    if control:
        lines.extend(("", "## Original-decoder control", "", control["scope"], ""))
        for mode in ("graph", "nrem"):
            row = control["data"]["summary"][mode]
            lines.append(f"{mode}: {row['median_tokens_per_second']:.3f} end-to-end tok/s; {row['median_decode_tokens_per_second']:.3f} steady tok/s; p99 {row['latency_ms']['p99']:.3f} ms.")
    for name, stage in report["stages"].items():
        if "counts" in stage and name != "tests":
            lines.extend(("", f"{name} test counts: {stage['counts']}."))
    bundles = report["stages"].get("bundles", {}).get("data")
    if bundles:
        lines.extend(("", "## Live two-layer bundles", "", "| Rank | Graph/NREM tok/s | Graph/NREM p99 ms |", "| --- | ---: | ---: |"))
        for rank, data in bundles["ranks"].items():
            graph, nrem = (data["summary"][mode] for mode in ("graph", "nrem"))
            lines.append(f"| {rank} | {graph['tokens_per_second']:.3f} / {nrem['tokens_per_second']:.3f} | {graph['p99_ms']:.3f} / {nrem['p99_ms']:.3f} |")
    full_model = report["stages"].get("full_model", {}).get("data")
    full_depth = report['stages'].get('full_depth', {}).get('data')
    if full_depth:
        summary = full_depth['ranks']['16']['summary']
        lines.extend(('', '## Full 28-layer rank-16 bundles', '',
            f"Graph/NREM: {summary['graph']['tokens_per_second']:.3f} / {summary['nrem']['tokens_per_second']:.3f} tok/s. "
            'Every measured close retains the raw three-counter zero-drift gate.'))
    if full_model:
        lines.extend(("", "## Interleaved HTTP/SSE sessions", "", "| Rank | Fresh/reused TTFT ms | Server token p50/p99 ms | Client chunk p99 ms | tok/s |", "| --- | ---: | ---: | ---: | ---: |"))
        details = []
        for rank, data in full_model["ranks"].items():
            row = data["summary"]
            timing = row["server_token_latency_ms"]
            lines.append(f"| {rank} | {row['fresh_session_ttft_ms']:.3f} / {row['reused_session_ttft_ms']:.3f} | {timing['p50']:.3f} / {timing['p99']:.3f} | {row['client_chunk_latency_ms']['p99']:.3f} | {row['median_turn_tokens_per_second']:.3f} |")
            for trial in data["trials"]:
                details.append(f"Rank {rank}: drift {trial['drift_after_close']}; owned peak {trial['tracked_owned_peak_bytes']} / {trial['device_capacity_bytes']} bytes; device-used saturated: {trial['device_used_saturated']}.")
        lines.extend(("", *details))
    v3 = report["stages"].get("v3_runtime", {}).get("data")
    if v3:
        from benchmarks.benchmark_v3_runtime import markdown as v3_markdown
        lines.extend(("", v3_markdown(v3)))
    v4 = report['stages'].get('v4_engine', {}).get('data')
    if v4:
        from benchmarks.benchmark_v4_engine import markdown as v4_markdown
        lines.extend(('', v4_markdown(v4)))
    lines.extend(("", "## Evidence and limits", "", f"Per-run evidence: `{report['run_directory']}`.",
                  "CPU pytest, native pytest/unittest, and isolated real-weight tests are included; skips are reported.",
                  "WDDM device-used saturation cannot exclude paging; full-model owned peak budgets are reported separately.",
                  "Batch TTFT means complete-result visibility; batch per-token ITL is not observable.",
                  "Serving rates are slab-projection requests, not concurrent full-model requests.",
                  "Strict memory checks use raw post-close drift, never the post-GC diagnostic.", ""))
    for note in report.get("qualification_notes", []):
        lines.extend((note, ""))
    resumed = report["stages"].get("local", {}).get("data", {}).get("qualification_resume")
    if resumed:
        lines.extend((f"Local worker scope: {resumed['scope']}. Serving/decode source: "
                      f"`{resumed['serving_and_decode_source']}`; cold source: `{resumed['cold_source']}`.", ""))
    for name, stage in report["stages"].items():
        if "error" in stage:
            lines.append(f"- {name}: {stage['error']}")
    if local:
        for suite, section in local["results"].items():
            if section.get("status") != "PASS":
                artifact = Path(report["stages"]["local"]["artifact"])
                lines.append(f"- local/{suite}: {section.get('status', 'ERROR')}; "
                             f"{section.get('error', 'benchmark criteria failed')}; log `{artifact.parent / (suite + '.log')}`.")
    return "\n".join(lines)


def atomic_text(path, value):
    atomic_write(path, value.encode("utf-8"))


def save_report(report, run_directory, output_directory=None):
    serialized = json.dumps(report, separators=(',', ':'), allow_nan=False) + "\n"
    rendered = markdown(report)
    for directory in (run_directory, BENCHMARKS if output_directory is None else output_directory):
        atomic_text(directory / "final_hardware_signoff.json", serialized)
        atomic_text(directory / "final_hardware_signoff.md", rendered)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Shorten measurements, not checks; keep full unittest discovery")
    parser.add_argument("--output-dir", type=Path, default=BENCHMARKS,
                        help="Summary destination; use a separate directory to preserve historical qualification")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        previous = json.loads((args.output_dir / 'final_hardware_signoff.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        previous = {}
    attempts = retained_attempts(previous)
    run_directory = Path(tempfile.mkdtemp(prefix="hardware_signoff_", dir=BENCHMARKS))
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               MOE2COUNCIL_TEST_NATIVE="1", CUDA_VISIBLE_DEVICES="0", TORCH_CUDA_ARCH_LIST="7.5",
               TORCH_EXTENSIONS_DIR=str(BENCHMARKS / "native_test_extensions"),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    env.pop("MOE2COUNCIL_TEST_REAL_WEIGHTS", None)
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), profile="quick_smoke" if args.quick else "sustained",
                  status="RUNNING", run_directory=str(run_directory), stages={})
    if previous.get('milestone_retry_records'):
        report['milestone_retry_records'] = previous['milestone_retry_records']
    streaming_dir, local_dir = run_directory / "streaming", run_directory / "local"
    commands = [
        ("tests", [sys.executable, "-m", "unittest", "discover", "tests"], None),
        ("streaming", [sys.executable, "benchmarks/benchmark_streaming_sessions.py", "--output-dir", str(streaming_dir)]
         + (["--tokens", "8", "--trials", "2"] if args.quick else []), streaming_dir / "summary.json"),
        ("local", [sys.executable, "benchmarks/run_local_rtx2060.py", "--output-dir", str(local_dir)]
         + (["--windows", "2", "--window-seconds", "1", "--trials", "2"] if args.quick else []), local_dir / "summary.json"),
    ]
    commands = [
        ("cpu_pytest", [sys.executable, "-m", "pytest", "tests"], None),
        ("native_pytest", [sys.executable, "-m", "pytest", "tests"], None),
        *commands,
        *[("real_" + name, [sys.executable, "-m", "pytest", path], None) for name, path in (
            ("intent", "tests/test_intent_decode.py::IntentGraphParityTest::test_real_qwen_intent_logits"),
            ("bundles", "tests/test_adapter_bundles.py::NativeAdapterBundleTest::test_real_live_multi_layer_rank_four_and_eight"),
            ("full_depth", "tests/test_adapter_bundles.py::NativeAdapterBundleTest::test_real_full_depth_rank_sixteen"),
            ("router", "tests/test_router_confusion.py::RealRouterTest::test_real_cached_embeddings_held_out_four_domains"),
            ("cli", "tests/test_serve_council_demo.py::ServeCouncilDemoTest::test_real_cuda_native_streaming_two_turns"),
            ("http", "tests/test_http_server.py::RealWeightHTTPTest::test_real_json_sse_abort_and_zero_drift"),
            ("sampling", "tests/test_sampling.py::NativeSamplingTest::test_real_sampling_graphs_and_zero_drift"),
            ("text_intents", "tests/test_text_intents.py::NativeTextRoutingTest::test_real_plain_http_routing_without_extra_vram"),
            ("checkpoints", "tests/test_checkpoints.py::NativeCheckpointRestartTest::test_real_rank_four_eight_native_process_restart"),
            ("session_cache", "tests/test_session_cache.py::RealSessionCacheTest::test_real_qwen_swaps_prefixes_logits_and_zero_drift"),
            ('int8', 'tests/test_int8_offload.py::NativeInt8OffloadTest::test_real_qwen_int8_fidelity_memory_and_swap_latency'),
            ('structured', 'tests/test_structured_output.py::NativeStructuredTest::test_real_schema_json_object_graphs_logprobs_and_zero_drift'),
            ('tools', 'tests/test_tool_calls.py::RealToolCallingTest::test_real_qwen_tool_json_sse_and_zero_drift'),
            ('lookup', 'tests/test_speculative.py::RealLookupTest::test_real_copy_speedup_parity_graphs_and_zero_drift'),
            ('feedback', 'tests/test_nrem_updates.py::RealFeedbackTest::test_real_rank_four_feedback_and_exact_rollback_zero_drift'),
            ('full_depth_feedback', 'tests/test_nrem_updates.py::RealFeedbackTest::test_real_full_depth_rank_sixteen_feedback_and_rollback'))],
        ("cli_help", [sys.executable, "-m", "examples.serve_council", "--help"], None),
        ("http_help", [sys.executable, "-m", "moe2council.http_server", "--help"], None),
        ("forge_help", [sys.executable, "-m", "moe2council.adapter_forge", "--help"], None),
        ('formal_mock', [sys.executable, 'benchmarks/eval_formal_suite.py', '--mock', '--output-dir', str(run_directory / 'formal_mock')],
         run_directory / 'formal_mock' / 'formal_comparison_report.json'),
        ('full_depth', [sys.executable, 'benchmarks/benchmark_adapter_bundles.py', '--all-layers', '--ranks', '16',
                        '--output-dir', str(run_directory / 'full_depth')]
         + (['--tokens', '40', '--trials', '2'] if args.quick else []), run_directory / 'full_depth' / 'summary.json'),
        *[(name, [sys.executable, "benchmarks/" + script, "--output-dir", str(run_directory / name)]
           + (options if args.quick else []), run_directory / name / "summary.json") for name, script, options in (
               ("bundles", "benchmark_adapter_bundles.py", ["--tokens", "40", "--trials", "2"]),
               ("full_model", "benchmark_full_model_sessions.py", ["--tokens", "32", "--trials", "1"]),
               ("v3_runtime", "benchmark_v3_runtime.py", ["--tokens", "16", "--trials", "2"]),
               ('v4_engine', 'benchmark_v4_engine.py', ['--tokens', '32', '--trials', '2']))],
    ]
    save_report(report, run_directory, args.output_dir)
    for name, command, artifact in commands:
        log_path = run_directory / f"{name}.log"
        stage = dict(command=command, log=str(log_path), status="ERROR", returncode=None, seconds=0)
        if name in attempts:
            stage['previous_attempts'] = attempts[name]
        report["stages"][name] = stage
        print(f"Running {name}; log: {log_path}", flush=True)
        started = perf_counter()
        try:
            with log_path.open("w", encoding="utf-8") as log:
                stage_env = env.copy()
                if name == "cpu_pytest":
                    stage_env.pop("MOE2COUNCIL_TEST_NATIVE", None)
                    stage_env.update(CUDA_VISIBLE_DEVICES="", PYTORCH_NVML_BASED_CUDA_CHECK="1")
                if name.startswith("real_"):
                    stage_env["MOE2COUNCIL_TEST_REAL_WEIGHTS"] = "1"
                completed = subprocess.run(command, cwd=ROOT, env=stage_env, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
            stage["returncode"] = completed.returncode
            if name == "tests":
                stage["counts"] = unittest_counts(log_path.read_text(encoding="utf-8", errors="replace"))
                passed = stage["counts"]["successful"] and completed.returncode == 0
            elif artifact is None:
                output = log_path.read_text(encoding="utf-8", errors="replace")
                if name.endswith("help"):
                    passed = completed.returncode == 0 and "usage:" in output.lower()
                else:
                    stage["counts"] = pytest_counts(output)
                    passed = stage["counts"]["successful"] and completed.returncode == 0
            else:
                stage["artifact"] = str(artifact)
                data = json.loads(artifact.read_text(encoding="utf-8"))
                passed = benchmark_passes(name, data) and completed.returncode == 0
                stage["data"] = data
            stage["status"] = "PASS" if passed else "FAIL"
        except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
            stage["error"] = str(error)
        stage["seconds"] = perf_counter() - started
        save_report(report, run_directory, args.output_dir)
    report["status"] = "PASS" if all(stage["status"] == "PASS" for stage in report["stages"].values()) else "FAIL"
    save_report(report, run_directory, args.output_dir)
    print(markdown(report), flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
