"""Run from a Kaggle terminal: python benchmarks/run_kaggle_t4.py.

Requires a Linux T4 session, CUDA PyTorch, nvcc, a C++ compiler and ninja.
See benchmarks/kaggle_t4.md for notebook setup and output interpretation.
"""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SUITES = (
    ("8_rings_nrem_on", 8, True, False),
    ("16_rings_nrem_on", 16, True, False),
    ("16_rings_nrem_off", 16, False, False),
    ("16_rings_cold_admission", 16, False, True),
)
PREFLIGHT = """
import shutil
import torch
from torch.utils.cpp_extension import CUDA_HOME
assert torch.cuda.is_available(), 'Enable the Kaggle GPU accelerator and CUDA PyTorch'
assert torch.cuda.get_device_capability(0) == (7, 5), 'Expected T4 SM 7.5'
assert 'T4' in torch.cuda.get_device_name(0), 'Expected an NVIDIA T4'
assert CUDA_HOME is not None, 'CUDA toolkit / nvcc is required'
assert shutil.which('ninja'), 'Install ninja: python -m pip install ninja'
assert shutil.which('c++'), 'A C++ compiler is required'
print(torch.cuda.get_device_name(0), 'CUDA', torch.version.cuda, flush=True)
"""


def command(rings, nrem, novel, output, windows, seconds):
    args = [sys.executable, "-m", "examples.benchmark_sustained_rings",
            "--rings", str(rings), "--windows", str(windows),
            "--window-seconds", str(seconds), "--completion-mode", "poll",
            "--output", str(output)]
    if not nrem:
        args.append("--no-nrem")
    if novel:
        args.extend(("--no-intent-cache", "--novel-intents"))
    return args


def summarize(report, rings, nrem, novel):
    case, = report["cases"]
    if (case["rings"] != rings or report["nrem_enabled"] is not nrem
            or case["novel_intents"] is not novel or case["completion_mode"] != "poll"):
        raise ValueError("Benchmark result does not match requested suite")
    drift = case["drift_bytes"]
    if set(drift) != {"allocated", "reserved", "device_used"}:
        raise ValueError("Missing VRAM drift metrics")
    metrics = dict(requests_per_second=case["requests_per_second"],
                   pooled_p99_ms=case["latency_ms"]["p99"],
                   worst_window_p99_ms=max(row["latency_ms"]["p99"] for row in case["windows"]),
                   drift_bytes=drift, stable_p99=case["stable_p99"],
                   zero_end_drift=case["zero_end_drift"],
                   all_pages_reacquired=report["all_pages_reacquired_after_teardown"])
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
           for value in (metrics["requests_per_second"], metrics["pooled_p99_ms"],
                         metrics["worst_window_p99_ms"])):
        raise ValueError("Invalid throughput or latency metrics")
    checks = [metrics["stable_p99"] is True, metrics["zero_end_drift"] is True,
              all(value == 0 for value in drift.values()), metrics["all_pages_reacquired"] is True,
              case["physical_pages_touched"] == rings,
              case["verified_patches"] > 0 if nrem else case["verified_patches"] == 0]
    if novel:
        cache = case["intent_match_cache"]
        checks.extend((case["intent_cache_enabled"] is False, cache["hits"] == 0,
                       cache["retained"] == 0, case["requests"] > 0,
                       case["capacity_evictions"] == case["requests"],
                       all(size == rings for size in (case["start_intent_prototypes"],
                           case["end_intent_prototypes"],
                           *(row["intent_prototypes"] for row in case["windows"])))))
    return dict(metrics, status="PASS" if all(checks) else "FAIL")


def markdown(summary):
    lines = ["# Kaggle T4 benchmark summary", "",
             "CUDA_VISIBLE_DEVICES=0; TORCH_CUDA_ARCH_LIST=7.5; completion=poll.", "",
             "| Suite | req/s | Pooled p99 ms | Worst window p99 ms | VRAM drift bytes (allocated/reserved/device) | Stability |",
             "| --- | ---: | ---: | ---: | --- | --- |"]
    for run in summary["runs"]:
        if "requests_per_second" not in run:
            lines.append(f"| {run['suite']} | — | — | — | — | ERROR |")
        else:
            drift = "/".join(str(run["drift_bytes"][key]) for key in ("allocated", "reserved", "device_used"))
            lines.append(f"| {run['suite']} | {run['requests_per_second']:.2f} | "
                         f"{run['pooled_p99_ms']:.3f} | {run['worst_window_p99_ms']:.3f} | "
                         f"{drift} | {run['status']} |")
    lines.extend(("", "PASS requires latency stability, zero VRAM drift, lease recovery and suite invariants.",
                  "Raw reports, logs, commands and errors are recorded alongside summary.json.", ""))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="New directory; existing paths are never overwritten")
    parser.add_argument("--windows", type=int, default=12)
    parser.add_argument("--window-seconds", type=float, default=5.0)
    args = parser.parse_args(argv)
    if args.windows < 2 or not math.isfinite(args.window_seconds) or args.window_seconds < 1:
        parser.error("Use at least two windows of at least one second each")
    if not sys.platform.startswith("linux"):
        parser.error("This runner requires Linux and a T4 GPU")
    if args.output_dir is None:
        output = Path(tempfile.mkdtemp(prefix="kaggle_t4_", dir=ROOT / "benchmarks"))
    else:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", TORCH_CUDA_ARCH_LIST="7.5",
               PYTHONUNBUFFERED="1")
    summary = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                   environment={key: env[key] for key in ("CUDA_VISIBLE_DEVICES", "TORCH_CUDA_ARCH_LIST")},
                   windows=args.windows, window_seconds=args.window_seconds, runs=[])
    with (output / "preflight.log").open("w", encoding="utf-8") as log:
        preflight = subprocess.run([sys.executable, "-c", PREFLIGHT], cwd=ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
    for name, rings, nrem, novel in SUITES:
        raw = output / f"{name}.json"
        invocation = command(rings, nrem, novel, raw, args.windows, args.window_seconds)
        row = dict(suite=name, command=invocation, raw_report=raw.name, log=f"{name}.log")
        summary["runs"].append(row)
        try:
            if preflight.returncode:
                raise RuntimeError("T4 preflight failed; see preflight.log")
            print(f"Running {name}; log: {output / row['log']}", flush=True)
            with (output / row["log"]).open("w", encoding="utf-8") as log:
                result = subprocess.run(invocation, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"Benchmark exited with code {result.returncode}; see {row['log']}")
            row.update(summarize(json.loads(raw.read_text(encoding="utf-8")), rings, nrem, novel))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            row.update(status="ERROR", error=str(error))
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (output / "summary.md").write_text(markdown(summary), encoding="utf-8")
    print(markdown(summary), flush=True)
    print(f"Results: {output}", flush=True)
    return 0 if all(row["status"] == "PASS" for row in summary["runs"]) else 1


if __name__ == "__main__":
    sys.exit(main())
