"""Hardware signoff must preserve failures, skipped counts and raw memory drift."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import run_full_validation_suite as driver
from tests.test_full_model_sessions_benchmark import case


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


def bundle_report():
    rows = [dict(mode=mode, strict_zero_drift=True, drift_after_close=dict(allocated=0, reserved=0, device_used=0),
                 same_graph=True, final_logits_repeat_exact=True, alternative_logits_delta_l2=1.) for mode in ("graph", "nrem")]
    timing = dict(tokens_per_second=60., p99_ms=17.)
    return dict(status="PASS", ranks={str(rank): dict(runs=deepcopy(rows), summary=dict(passed=True, graph=timing, nrem=timing)) for rank in (1, 4, 8)})


def full_depth_report():
    data = bundle_report()
    data['layers'] = list(range(28))
    data['ranks'] = {'16': data['ranks']['4']}
    return data


def formal_mock_report():
    from benchmarks.eval_formal_suite import CONFIGURATIONS
    return dict(status='MOCK', mock=True, configurations={name: dict(summary=dict(pass_at_1=1.), peak_vram_bytes=None) for name in CONFIGURATIONS})


def http_report():
    timing = dict(fresh_session_ttft_ms=100., reused_session_ttft_ms=20., server_token_latency_ms=dict(p50=16., p99=20.),
                  client_chunk_latency_ms=dict(p99=40.), median_turn_tokens_per_second=55., passed=True)
    trial = dict(case(), device_used_saturated=True)
    return dict(status="PASS", ranks={str(rank): dict(trials=[deepcopy(trial)], summary=timing) for rank in (4, 8)})


def v3_report():
    from benchmarks.benchmark_v3_runtime import summarize
    zero = dict(allocated=0, reserved=0, device_used=0)
    timing = dict(tokens=[1, 2, 3], tokens_per_second=60., decode_tokens_per_second=60., itl_ms=[16., 16.])
    case = dict(decode=dict(greedy=timing, sampled=timing, drift_after_close=zero),
                ttft=dict(fresh=dict(ttft_ms=100.), prefix_hit=dict(ttft_ms=10.), reused=dict(ttft_ms=8.),
                          exact_token_parity=True, drift_after_close=zero),
                swaps=dict(session_count=3, reloads=6, mean_offload_ms=2., mean_reload_ms=3., drift_after_close=zero,
                           rows=[dict(round_trip_ms=5., exact_state=True, actual_graph_logits_exact=True,
                                      same_gpu_slot_and_graph=True, drift_bytes=zero) for _ in range(6)]),
                checkpoint=dict(save_ms=10., load_ms=20., round_trip_ms=30., exact_logits=True, exact_tokens=True,
                                exact_catalog=True, load_drift_bytes=zero, drift_after_close=zero))
    cases = [deepcopy(case), deepcopy(case)]
    return dict(status="PASS", model="test", trials=cases, summary=summarize(cases), gpu_slots=1,
                host_bytes=1024, max_host_bytes=2048, tracked_owned_peak_bytes=100, device_capacity_bytes=200,
                drift_after_teardown=zero)


class FullValidationDriverTest(unittest.TestCase):
    def test_retry_compaction_preserves_raw_failures_without_old_datasets(self):
        data = local_report()
        data['results']['cold']['cases'][0]['drift_bytes']['device_used'] = 1
        stage = dict(status='FAIL', returncode=1, data=data, log='original.log')
        compact = driver.compact_attempt(stage)
        self.assertNotIn('data', compact)
        self.assertEqual(len(compact['data_sha256']), 64)
        self.assertIn(dict(allocated=0, reserved=0, device_used=1), compact['failure_metrics'].values())
        self.assertLess(len(json.dumps(compact)), 2000)
        previous = dict(stages={'local': dict(stage, previous_attempts=[deepcopy(stage)])})
        records = driver.retained_attempts(previous)['local']
        self.assertEqual(records, [compact])
        self.assertEqual(data['results']['cold']['cases'][0]['drift_bytes']['device_used'], 1)

    def test_script_import_resolves_benchmarks_outside_repository(self):
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        script = ("import importlib.util,runpy,sys; "
                  f"runpy.run_path({str(Path(driver.__file__).resolve())!r}); "
                  "assert importlib.util.find_spec('benchmarks.benchmark_v3_runtime') is not None; "
                  "assert 'torch' not in sys.modules")
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-c", script], cwd=directory, env=environment,
                                    capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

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

    def test_pytest_summary_and_live_artifact_gates(self):
        self.assertTrue(driver.pytest_counts("========== 2 passed, 1 skipped in 1.2s ==========\n")["successful"])
        self.assertFalse(driver.pytest_counts("========== 1 failed, 2 passed in 1.2s ==========\n")["successful"])
        with self.assertRaises(ValueError):
            driver.pytest_counts("interrupted")
        for name, fixture in (("bundles", bundle_report), ("full_model", http_report)):
            data = fixture()
            self.assertTrue(driver.benchmark_passes(name, data))
            field = "runs" if name == "bundles" else "trials"
            data["ranks"]["4"][field][0]["drift_after_close"]["reserved"] = 1
            self.assertFalse(driver.benchmark_passes(name, data))
        data = http_report()
        data["ranks"]["8"]["trials"][0]["turns"][1]["consumed_markers"] = [3., 2.]
        self.assertFalse(driver.benchmark_passes("full_model", data))

    def test_full_depth_and_formal_smoke_gates_reject_incomplete_evidence(self):
        data = full_depth_report()
        self.assertTrue(driver.benchmark_passes('full_depth', data))
        data['layers'].pop()
        self.assertFalse(driver.benchmark_passes('full_depth', data))
        data = full_depth_report()
        data['ranks']['16']['runs'][0]['drift_after_close']['device_used'] = -1
        self.assertFalse(driver.benchmark_passes('full_depth', data))
        data = formal_mock_report()
        self.assertTrue(driver.benchmark_passes('formal_mock', data))
        data['configurations']['vanilla_hf']['peak_vram_bytes'] = 0
        self.assertFalse(driver.benchmark_passes('formal_mock', data))

    def test_v3_rechecks_raw_drift_caps_and_independent_logits(self):
        for change in (lambda data: data["trials"][0]["swaps"]["rows"][0]["drift_bytes"].update(reserved=1),
                       lambda data: data.update(host_bytes=2049),
                       lambda data: data["trials"][0]["checkpoint"].update(exact_logits=False),
                       lambda data: data["trials"][0]["swaps"]["rows"][0].update(actual_graph_logits_exact=False),
                       lambda data: data["summary"]["ttft_ms"].update(prefix_hit=101.)):
            data = v3_report()
            self.assertTrue(driver.benchmark_passes("v3_runtime", data))
            change(data)
            self.assertFalse(driver.benchmark_passes("v3_runtime", data))

    def test_quick_runs_full_discovery_and_continues_after_failure(self):
        calls = []

        def execute(command, **kwargs):
            calls.append((command, kwargs))
            if "unittest" in command:
                kwargs["stdout"].write("Ran 3 tests in 0.1s\n\nFAILED (failures=1, skipped=1)\n")
                return subprocess.CompletedProcess(command, 1)
            if "--help" in command:
                kwargs["stdout"].write("usage: server")
                return subprocess.CompletedProcess(command, 0)
            if "pytest" in command:
                kwargs["stdout"].write("================ 2 passed, 1 skipped in 1.0s ================\n")
                return subprocess.CompletedProcess(command, 0)
            destination = Path(command[command.index("--output-dir") + 1])
            destination.mkdir()
            if 'eval_formal_suite' in command[1]:
                (destination / 'formal_comparison_report.json').write_text(json.dumps(formal_mock_report()))
                return subprocess.CompletedProcess(command, 0)
            if "streaming_sessions" in command[1]:
                data = streaming_report()
            elif "adapter_bundles" in command[1]:
                data = full_depth_report() if '--all-layers' in command else bundle_report()
            elif "full_model_sessions" in command[1]:
                data = http_report()
            elif "v3_runtime" in command[1]:
                data = v3_report()
            elif 'v4_engine' in command[1]:
                from tests.test_v4_benchmark import report
                data = report()
            else:
                data = local_report()
            (destination / "summary.json").write_text(json.dumps(data), encoding="utf-8")
            return subprocess.CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            historical = Path(temporary) / 'final_hardware_signoff.json'
            historical.write_text('{"historical":true}', encoding='utf-8')
            destination = Path(temporary) / 'new_qualification'
            with patch.object(driver, "BENCHMARKS", Path(temporary)), patch.object(driver.subprocess, "run", side_effect=execute), patch("builtins.print"):
                self.assertEqual(driver.main(["--quick", "--output-dir", str(destination)]), 1)
            self.assertEqual(historical.read_text(encoding='utf-8'), '{"historical":true}')
            result = json.loads((destination / "final_hardware_signoff.json").read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "FAIL")
            self.assertEqual(result["stages"]["tests"]["counts"]["passed"], 1)
            self.assertEqual(result["stages"]["streaming"]["status"], "PASS")
            self.assertEqual(result["stages"]["local"]["status"], "PASS")
            self.assertEqual(len(calls), 30)
            cpu = calls[0][1]["env"]
            self.assertEqual(cpu["CUDA_VISIBLE_DEVICES"], "")
            self.assertNotIn("MOE2COUNCIL_TEST_NATIVE", cpu)
            for command, kwargs in calls[1:]:
                self.assertEqual(kwargs["env"]["MOE2COUNCIL_TEST_NATIVE"], "1")
                self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "0")
                self.assertEqual(kwargs["env"].get("MOE2COUNCIL_TEST_REAL_WEIGHTS"), "1" if "::test_real" in " ".join(command) else None)
            self.assertIn("--windows", calls[4][0])
            self.assertIn("--tokens", calls[3][0])
            self.assertTrue((destination / "final_hardware_signoff.md").exists())
            self.assertFalse((Path(temporary) / "final_hardware_signoff.md").exists())
            result["stages"]["local"]["data"]["results"]["decode"] = dict(status="ERROR", error="late patch")
            rendered = driver.markdown(result)
            self.assertIn("local/decode: ERROR", rendered)
            self.assertIn("late patch", rendered)
            result["stages"]["local"]["previous_attempts"] = [dict(status="FAIL", returncode=1, retry_reason="eight-ring cold p99 instability")]
            self.assertIn("eight-ring cold p99 instability", driver.markdown(result))


if __name__ == "__main__":
    unittest.main()
