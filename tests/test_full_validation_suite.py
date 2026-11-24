"""Hardware signoff must preserve failures, skipped counts and raw memory drift."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import run_full_validation_suite as driver


def streaming_report():
    row = dict(ttft_ms=10, median_itl_ms=2, tokens_per_second=20)
    sessions = [dict(mode=mode, turns=[{}, {}, {}], strict_zero_drift=True,
                     drift_after_close=dict(allocated=0, reserved=0, device_used=0)) for mode in ("batch", "stream")]
    return dict(status="PASS", batch_stream_token_parity=True, sessions=sessions, summary=dict(batch=row, stream=row))


def local_report():
    cases = [dict(rings=rings, requests_per_second=100, stable_p99=True,
                  latency_ms=dict(p50=1, p90=2, p99=3), drift_bytes=dict(allocated=0, reserved=0, device_used=0))
             for rings in (8, 16)]
    return dict(results=dict(serving=dict(status="PASS", cases=cases), cold=dict(status="PASS", cases=deepcopy(cases)),
                             decode=dict(status="PASS", summary={})))


class FullValidationDriverTest(unittest.TestCase):
    def test_parse_last_summary_and_all_failure_categories(self):
        output = "Ran 1 test in 0.1s\n\nOK\nRan 12 tests in 0.8s\n\nFAILED (failures=1, errors=2, skipped=3, expected failures=1, unexpected successes=1)\n"
        counts = driver.unittest_counts(output)
        self.assertEqual(counts["total"], 12)
        self.assertEqual(counts["passed"], 4)
        self.assertEqual(counts["skipped"], 3)
        self.assertEqual(counts["unexpected_successes"], 1)
        self.assertFalse(counts["successful"])

    def test_missing_and_zero_test_summaries_cannot_pass(self):
        with self.assertRaises(ValueError):
            driver.unittest_counts("Import failed")
        self.assertFalse(driver.unittest_counts("Ran 0 tests in 0.0s\n\nOK\n")["successful"])
        self.assertTrue(driver.unittest_counts("Ran 2 tests in 1.0s\n\nOK (skipped=1)\n")["successful"])

    def test_raw_drift_cannot_be_hidden_by_post_gc_or_child_pass(self):
        data = streaming_report()
        self.assertTrue(driver.benchmark_passes("streaming", data))
        data["sessions"][0]["drift_after_close"]["allocated"] = 1
        data["sessions"][0]["diagnostic_drift_after_gc"] = dict(allocated=0, reserved=0, device_used=0)
        self.assertFalse(driver.benchmark_passes("streaming", data))
        self.assertFalse(driver.zero_drift({}))
        local = local_report()
        self.assertTrue(driver.benchmark_passes("local", local))
        local["results"]["serving"]["cases"].pop()
        self.assertFalse(driver.benchmark_passes("local", local))
        with self.assertRaises(ValueError):
            driver.benchmark_passes("local", dict(results={}))

    def test_quick_runs_full_discovery_and_continues_after_failure(self):
        calls = []

        def execute(command, **kwargs):
            calls.append((command, kwargs))
            if "unittest" in command:
                kwargs["stdout"].write("Ran 3 tests in 0.1s\n\nFAILED (failures=1, skipped=1)\n")
                return subprocess.CompletedProcess(command, 1)
            destination = Path(command[command.index("--output-dir") + 1])
            destination.mkdir()
            data = streaming_report() if "streaming_sessions" in command[1] else local_report()
            (destination / "summary.json").write_text(json.dumps(data), encoding="utf-8")
            return subprocess.CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            with patch.object(driver, "BENCHMARKS", Path(temporary)), patch.object(driver.subprocess, "run", side_effect=execute), patch("builtins.print"):
                self.assertEqual(driver.main(["--quick"]), 1)
            result = json.loads((Path(temporary) / "final_hardware_signoff.json").read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "FAIL")
            self.assertEqual(result["stages"]["tests"]["counts"]["passed"], 1)
            self.assertEqual(result["stages"]["streaming"]["status"], "PASS")
            self.assertEqual(result["stages"]["local"]["status"], "PASS")
            self.assertEqual(calls[0][0][-3:], ["unittest", "discover", "tests"])
            self.assertEqual(len(calls), 3)
            for _, kwargs in calls:
                self.assertEqual(kwargs["env"]["MOE2COUNCIL_TEST_NATIVE"], "1")
                self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "0")
            self.assertIn("--windows", calls[2][0])
            self.assertIn("--tokens", calls[1][0])
            self.assertTrue((Path(temporary) / "final_hardware_signoff.md").exists())
            result["stages"]["local"]["data"]["results"]["decode"] = dict(status="ERROR", error="late patch")
            rendered = driver.markdown(result)
            self.assertIn("local/decode: ERROR", rendered)
            self.assertIn("late patch", rendered)


if __name__ == "__main__":
    unittest.main()
