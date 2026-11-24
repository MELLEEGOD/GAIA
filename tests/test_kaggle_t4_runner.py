"""GPU-free contract checks for the Kaggle suite runner."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "kaggle_t4_runner", Path(__file__).resolve().parents[1] / "benchmarks/run_kaggle_t4.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def report(rings=16, nrem=False, novel=True):
    return dict(nrem_enabled=nrem, all_pages_reacquired_after_teardown=True, cases=[dict(
        rings=rings, novel_intents=novel, completion_mode="poll", requests_per_second=42.0,
        latency_ms=dict(p99=3.0), windows=[dict(latency_ms=dict(p99=value), intent_prototypes=rings)
                                       for value in (2.0, 4.0)],
        drift_bytes=dict(allocated=0, reserved=0, device_used=0), stable_p99=True,
        zero_end_drift=True, physical_pages_touched=rings, verified_patches=int(nrem),
        intent_cache_enabled=not novel, intent_match_cache=dict(hits=0, retained=0),
        requests=100, capacity_evictions=100, start_intent_prototypes=rings,
        end_intent_prototypes=rings)])


class KaggleRunnerTest(unittest.TestCase):
    def test_commands_enforce_suite_flags(self):
        for _, rings, nrem, novel in runner.SUITES:
            args = runner.command(rings, nrem, novel, Path("raw.json"), 12, 5)
            self.assertEqual(args[args.index("--rings") + 1], str(rings))
            self.assertEqual(args[args.index("--completion-mode") + 1], "poll")
            self.assertEqual("--no-nrem" in args, not nrem)
            self.assertEqual("--novel-intents" in args, novel)
            self.assertEqual("--no-intent-cache" in args, novel)
        self.assertEqual(len(runner.SUITES), 4)

    def test_summary_uses_pooled_and_worst_window_metrics(self):
        result = runner.summarize(report(), 16, False, True)
        self.assertEqual(result["pooled_p99_ms"], 3.0)
        self.assertEqual(result["worst_window_p99_ms"], 4.0)
        self.assertEqual(result["status"], "PASS")

    def test_failures_cannot_be_reported_as_pass(self):
        original = report()
        mutations = (
            lambda data: data.update(all_pages_reacquired_after_teardown=False),
            lambda data: data["cases"][0].update(stable_p99=False),
            lambda data: data["cases"][0]["drift_bytes"].update(device_used=1),
            lambda data: data["cases"][0]["intent_match_cache"].update(hits=1),
            lambda data: data["cases"][0]["intent_match_cache"].update(retained=1),
            lambda data: data["cases"][0].update(capacity_evictions=99),
            lambda data: data["cases"][0]["windows"][0].update(intent_prototypes=17),
        )
        for mutate in mutations:
            data = deepcopy(original)
            mutate(data)
            self.assertEqual(runner.summarize(data, 16, False, True)["status"], "FAIL")
        with self.assertRaises(ValueError):
            runner.summarize(original, 8, False, True)
        original["cases"][0]["requests_per_second"] = float("nan")
        with self.assertRaises(ValueError):
            runner.summarize(original, 16, False, True)

    def run_fake_suite(self, output, failure=None):
        calls = []

        def execute(args, **kwargs):
            calls.append((args, kwargs))
            if "--output" in args:
                name, rings, nrem, novel = runner.SUITES[len(calls) - 2]
                if name == failure:
                    return subprocess.CompletedProcess(args, 7)
                Path(args[args.index("--output") + 1]).write_text(
                    json.dumps(report(rings, nrem, novel)), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0)

        with patch.object(runner.sys, "platform", "linux"), patch.object(
                runner.subprocess, "run", side_effect=execute), patch("builtins.print"):
            code = runner.main(["--output-dir", str(output)])
        return code, calls

    def test_orchestration_reports_all_runs_and_preserves_failures(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            output = Path(temporary) / "results"
            code, calls = self.run_fake_suite(output, "16_rings_nrem_on")
            self.assertEqual(code, 1)
            self.assertEqual(len(calls), 5)
            for _, kwargs in calls:
                self.assertEqual(kwargs["cwd"], runner.ROOT)
                self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "0")
                self.assertEqual(kwargs["env"]["TORCH_CUDA_ARCH_LIST"], "7.5")
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual([row["status"] for row in summary["runs"]],
                             ["PASS", "ERROR", "PASS", "PASS"])
            self.assertIn("code 7", summary["runs"][1]["error"])
            self.assertIn("| 16_rings_nrem_on | —", (output / "summary.md").read_text(encoding="utf-8"))
            with self.assertRaises(FileExistsError):
                self.run_fake_suite(output)

    def test_all_pass_and_preflight_failure(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            code, _ = self.run_fake_suite(Path(temporary) / "pass")
            self.assertEqual(code, 0)
            output = Path(temporary) / "failed"
            with patch.object(runner.sys, "platform", "linux"), patch.object(
                    runner.subprocess, "run", return_value=subprocess.CompletedProcess([], 1)) as run, patch("builtins.print"):
                self.assertEqual(runner.main(["--output-dir", str(output)]), 1)
            self.assertEqual(run.call_count, 1)
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual([row["status"] for row in summary["runs"]], ["ERROR"] * 4)


if __name__ == "__main__":
    unittest.main()
