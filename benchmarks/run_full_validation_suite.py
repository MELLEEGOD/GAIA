"""Sequential local hardware signoff; activate the project toolchain first."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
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


def zero_drift(values):
    return set(values) == {"allocated", "reserved", "device_used"} and all(value == 0 for value in values.values())


def benchmark_passes(name, data):
    if name == "streaming":
        sessions = data["sessions"]
        if set(data["summary"]) != {"batch", "stream"}:
            raise ValueError("Missing streaming timing summary")
        return (data["status"] == "PASS" and data["batch_stream_token_parity"] is True
                and {session["mode"] for session in sessions} == {"batch", "stream"}
                and len(sessions) == 2
                and all(len(session["turns"]) == 3 and session["strict_zero_drift"] is True
                        and zero_drift(session["drift_after_close"]) for session in sessions))
    results = data["results"]
    if set(results) != {"serving", "cold", "decode"}:
        raise ValueError("Missing local benchmark suites")
    for suite in ("serving", "cold"):
        if results[suite]["status"] != "PASS" or sorted(case["rings"] for case in results[suite]["cases"]) != [8, 16]:
            return False
        if not all(zero_drift(case["drift_bytes"]) and case["stable_p99"] is True for case in results[suite]["cases"]):
            return False
    return results["decode"]["status"] == "PASS"


def markdown(report):
    lines = ["# Local hardware signoff", "", f"Status: **{report['status']}**; profile: **{report['profile']}**.",
             "Quick is a smoke check, not a replacement for sustained qualification.", "",
             "| Stage | Status | Exit code | Seconds |", "| --- | --- | ---: | ---: |"]
    for name, stage in report["stages"].items():
        lines.append(f"| {name} | {stage['status']} | {stage['returncode']} | {stage['seconds']:.2f} |")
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
    lines.extend(("", "## Evidence and limits", "", f"Per-run evidence: `{report['run_directory']}`.",
                  "Unittest discovery only; skips are reported and pytest-only test functions are not executed.",
                  "Batch TTFT means complete-result visibility; batch per-token ITL is not observable.",
                  "Serving rates are slab-projection requests, not concurrent full-model requests.",
                  "Strict memory checks use raw post-close drift, never the post-GC diagnostic.", ""))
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
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=path.name, suffix=".tmp", delete=False) as temporary:
        temporary.write(value)
        temporary_path = Path(temporary.name)
    temporary_path.replace(path)


def save_report(report, run_directory):
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    rendered = markdown(report)
    for directory in (run_directory, BENCHMARKS):
        atomic_text(directory / "final_hardware_signoff.json", serialized)
        atomic_text(directory / "final_hardware_signoff.md", rendered)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Shorten measurements, not checks; keep full unittest discovery")
    args = parser.parse_args(argv)
    run_directory = Path(tempfile.mkdtemp(prefix="hardware_signoff_", dir=BENCHMARKS))
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               MOE2COUNCIL_TEST_NATIVE="1", CUDA_VISIBLE_DEVICES="0", TORCH_CUDA_ARCH_LIST="7.5",
               TORCH_EXTENSIONS_DIR=str(BENCHMARKS / "native_test_extensions"),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), profile="quick_smoke" if args.quick else "sustained",
                  status="RUNNING", run_directory=str(run_directory), stages={})
    streaming_dir, local_dir = run_directory / "streaming", run_directory / "local"
    commands = [
        ("tests", [sys.executable, "-m", "unittest", "discover", "tests"], None),
        ("streaming", [sys.executable, "benchmarks/benchmark_streaming_sessions.py", "--output-dir", str(streaming_dir)]
         + (["--tokens", "8", "--trials", "2"] if args.quick else []), streaming_dir / "summary.json"),
        ("local", [sys.executable, "benchmarks/run_local_rtx2060.py", "--output-dir", str(local_dir)]
         + (["--windows", "2", "--window-seconds", "1", "--trials", "2"] if args.quick else []), local_dir / "summary.json"),
    ]
    save_report(report, run_directory)
    for name, command, artifact in commands:
        log_path = run_directory / f"{name}.log"
        stage = dict(command=command, log=str(log_path), status="ERROR", returncode=None, seconds=0)
        report["stages"][name] = stage
        print(f"Running {name}; log: {log_path}", flush=True)
        started = perf_counter()
        try:
            with log_path.open("w", encoding="utf-8") as log:
                completed = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
            stage["returncode"] = completed.returncode
            if name == "tests":
                stage["counts"] = unittest_counts(log_path.read_text(encoding="utf-8", errors="replace"))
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
        save_report(report, run_directory)
    report["status"] = "PASS" if all(stage["status"] == "PASS" for stage in report["stages"].values()) else "FAIL"
    save_report(report, run_directory)
    print(markdown(report), flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
