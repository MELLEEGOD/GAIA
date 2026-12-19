"""Offline release checks. Run with the activated GAIA environment."""
import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
sys.path.insert(0, str(DOCS))
import build_paper as paper

ENV = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
           PYTHONIOENCODING="utf-8", GAIA_FAST_PREFILL="1", GAIA_FUSED_PREFILL_GEMM="1")
SUITES = ("spec", "phase4b", "harness", "cache", "gui")
PYTHON = sys.executable
LOCAL_PYTHON = ROOT / ".venv/Scripts/python.exe"
if importlib.util.find_spec("pytest") is None and LOCAL_PYTHON.is_file():
    PYTHON = str(LOCAL_PYTHON)
# Select the live branches explicitly to avoid recursively repeating earlier phases.
CHAIN = (
    ("qwen3.verify_fused_decode", ""),
    ("qwen3.verify_phase6a_prefill", "benchmark"),
    ("qwen3.verify_phase6a_prefill", "live"),
    ("server.verify_ttft", ""),
    ("server.verify_phase5b", ""),
    ("server.verify_phase5c", "--serving"),
    ("mcp.verify_phase6b", "--serving"),
    ("ingest.verify_phase6c", "--live-only"),
    ("server.verify_phase6d", "--live-only"),
    ("sidecar.verify_phase6e", "cpu"),
    ("sidecar.verify_phase6e", "cuda_transient"),
    ("inputs.verify_phase7", "--inputs-only"),
    ("memory.verify_phase8", "--memory-only"),
    ("harness.verify_phase9a", "--harness-only"),
    ("cache.verify_phase9b", "--cache-only"),
    ("gui.verify_phase9c", "--gui-only"),
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def peak(output):
    # Native drivers use either state dictionaries or allocated/reserved pairs.
    values = re.findall(r"""['"]peak_reserved_gib['"]:\s*([\d.]+)""", output)
    values += re.findall(r"(?:GiB(?: including arena| with arena)?|server paged \d+)"
                         r"\s*[\[(]?[\d.]+,?\s+([\d.]+)", output)
    return max(map(float, values), default=None)


def check_metrics():
    excerpts = json.loads((DOCS / "release_evidence.json").read_bytes())
    logs = {}
    matched = 0
    for name, lines in excerpts.items():
        path = ROOT / "local_outputs" / name
        if path.exists():
            raw = set(path.read_text("utf-8", errors="replace").splitlines())
            for line in lines:
                require(line in raw, f"{name} no longer matches: {line[:100]}")
            matched += 1
        logs[Path(name).stem] = "\n".join(lines)
    print(f"Evidence: {matched}/{len(logs)} local files matched, "
          f"{len(logs)-matched} using packaged excerpts only")
    rows = []

    def add(stage, result, key, marker, select=""):
        data = "\n".join(line for line in logs[key].splitlines() if select in line)
        require(marker in data and peak(data) is not None, f"Missing {stage} evidence")
        rows.append(f"| {stage} | {result} | {peak(data)} |")

    add("1-4A mapped EAGLE-3", "3/3 needle retrieval", "opt1_final_decode", "3/3 EAGLE-3 NIAH")
    add("4B warm start", "Retention passed", "4b_live", "'retention': True")
    add("5B persistence", "5/5 HTTP recall after restart", "5b_full", "5/5 HTTP recall after restart")
    add("5C constraints", "6/6 JSON + 4/4 required tools", "5c_full", "6/6 JSON + 4/4 required tools")
    sweep = re.findall(r"^\| ([\d,]+) \|[^|]+\|[^|]+\| ([\d.]+) / ([\d.,]+) \| [\d.]+ / ([\d.]+)",
                       logs["6a_opt1_results"], re.M)
    require(len(sweep) == 4 and "Opt1 speed target FAIL" in logs["opt1_benchmark"], "Opt1 sweep")
    for tokens, seconds, rate, gib in sweep:
        rows.append(f"| 6A Opt1, {tokens} tokens | {seconds} s at {rate} tok/s | {gib} |")
    add("6B MCP", "0 recaptures", "6b_live", "zero recaptures")
    add("6C ingestion", "3/3 restart recall", "6c_live", "restart 3/3 PASS")
    add("6D Radix", "FP16 max error 0.0", "6d_live_final", "FP16 max error 0.0")
    for label, mode in (("CPU sidecars", "cpu"), ("transient CUDA", "cuda_transient")):
        add("6E "+label, "Voice and vision gates passed", "6e_full", "gate 3 PASS", "PASS "+mode)
    require("timeseries held-out 12 /12" in logs["7_gates"], "Time series score")
    add("7 InputRings", "12/12 each, bytes and time series", "7_gates", "bytes held-out 12 /12")
    add("8 Deep NREM", "Preemption and restart passed", "8_memory", "preemption, recall, clean replacement and restart")
    add("9A Wake", "Rule recalled after flush", "p9live", "Post-flush 'Remove the leading dot slash'")
    add("9B AstralCache", "0 incorrect among 78 offline hits", "9b-live", "incorrect/hits 0 78")
    hits = [v for group in re.findall(r"all hits ms (\[.*\])", logs["9b-live"])
            for v in ast.literal_eval(group)]
    gui = re.search(r"Held-out ([\d.]+) mean coordinate L1 [\d.]+ (\[.*\])", logs["9c_live"])
    score = float(gui[1])
    predictions = ast.literal_eval(gui[2])
    labels = ("CLICK", "SCROLL_DOWN", "TYPE", "DONE") * 3
    errors = [(a, b[0]) for a, b in zip(labels, predictions, strict=True) if a != b[0]]
    require(set(errors) == {("CLICK", "DONE"), ("DONE", "CLICK")} and
            (len(labels)-len(errors))/len(labels) == score, "GUI confusion split")
    add("9C GUI", f"{score:.2%} held-out action accuracy", "9c_live", "transfer calibration and accuracy preserved")
    claims = [f"{float(seconds):.2f} s against a target of <15 s",
              f"{float(gib):.3f} GiB to {peak(logs['8_memory']):.3f} GiB",
              f"{max(hits):.2f} ms (SSE)", "<= 4.50 GiB", "0 CUDA-graph recaptures"]
    for path in (ROOT / "README.md", paper.SOURCE):
        body = path.read_text("utf-8")
        for claim in rows + claims:
            require(claim in body, f"{path.name} missing or inconsistent: {claim}")
        other = body
        for claim in rows + claims + [f"{score:.2%}", "100%"]:
            other = other.replace(claim, "")
        extra = re.findall(r"\b[\d.,]+(?:%| (?:GiB|MiB|ms|s|tok/s)\b)", other)
        require(not extra, f"{path.name} unverified metrics: {extra}")
    print(f"Verified {len(rows)} benchmark rows and {len(claims)} shared claims in both documents")


def check_pdf():
    data = paper.PDF.read_bytes()
    require(data == paper.build(), "PDF differs from source, rebuild with python docs/build_paper.py")
    pages = data.count(b"/Type /Page ")
    require(pages >= 6 and data.count(b"/MediaBox [0 0 595 842]") == pages, "Invalid A4 pages")
    streams = re.findall(rb"\nstream\n(.*?)endstream", data, re.S)
    require(len(streams) == pages, "Missing page streams")
    for i, stream in enumerate(streams, 1):
        lines = re.findall(rb" Td \((.*)\) Tj ET", stream)
        require(len(b"".join(lines)) > 500, f"Empty page {i}")
    print(f"{pages} A4 pages, {len(data)} bytes, deterministic rebuild matches")


def check_ui():
    html = (ROOT / "moe2council/gaia_server/static/index.html").read_text("utf-8")
    scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", html, re.I | re.S)
    require(scripts and not re.search(r"https?://|<script[^>]+\bsrc=", html, re.I), "Expected offline UI")
    for script in scripts:
        require(script.strip(), "Empty script")
        subprocess.run(["node", "--check"], input=script.encode(), check=True, cwd=ROOT)


def run_live(module, arg):
    command = [PYTHON, "-u", "-m", "moe2council.gaia_"+module]
    if arg:
        command.append(arg)
    with subprocess.Popen(command, cwd=ROOT, env=ENV, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, encoding="utf-8", errors="replace") as process:
        lines = []
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line)
    output = "".join(lines)
    reserved = peak(output)
    ok = process.returncode == 0 and reserved is not None and reserved <= 4.50
    return ok, reserved, "Opt1 speed target PASS" in output and "Opt1 speed target FAIL" not in output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--fast", action="store_true")
    modes.add_argument("--full", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    results = []
    if args.fast:
        def tests():
            subprocess.run([PYTHON, "-m", "pytest", "-q",
                            *(f"tests/test_gaia_{s}.py" for s in SUITES)], cwd=ROOT, env=ENV, check=True)

        for name, check in (("pytest", tests), ("offline JS", check_ui),
                            ("metrics", check_metrics), ("PDF", check_pdf)):
            try:
                check()
                results.append((name, True, None))
            except Exception as exc:
                print(f"{name}: {exc}")
                results.append((name, False, None))
    else:
        for module, arg in CHAIN:
            name = (module+" "+arg).strip()
            print("Running", name, flush=True)
            ok, reserved, speed_passed = run_live(module, arg)
            results.append((name, ok, reserved))
            if arg == "benchmark":
                results.append(("Opt1 speed target", ok and speed_passed, None))
    print(f"\n{'Check':46} Result  Peak reserved GiB")
    for name, ok, value in results:
        print(f"{name:46} {'PASS' if ok else 'FAIL'}    {value if value is not None else '-'}")
    return int(not all(ok for _, ok, _ in results))


if __name__ == "__main__":
    sys.exit(main())
