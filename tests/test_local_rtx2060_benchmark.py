"""Offline checks for local benchmark measurements and pass/fail reporting."""

from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

spec = importlib.util.spec_from_file_location(
    "local_benchmark", Path(__file__).resolve().parents[1] / "benchmarks/run_local_rtx2060.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def serving_case(novel=False):
    return dict(rings=8, requests_per_second=200, latency_ms=benchmark.latency([1, 2, 3]),
                stable_p99=True, zero_end_drift=True, drift_bytes=dict(allocated=0, reserved=0, device_used=0),
                physical_pages_touched=8, verified_patches=0 if novel else 2, novel_intents=novel,
                intent_cache_enabled=not novel, intent_match_cache=dict(hits=0, retained=0),
                requests=100, capacity_evictions=100, windows=[dict(intent_prototypes=8)],
                start_memory_bytes={}, end_memory_bytes={})


def decode_runs():
    return [dict(mode=mode, token_ids=[1, 2, 3], missing_tokens=0, expected_tokens=3,
                 observed_token_events=3, publication_ordered=True, static_storage_stable=True,
                 patches_observed_during_decode=4 if mode == "nrem" else 0, all_patches_published=True,
                 patch_parity_samples=[0, 1, 0],
                 final_patch_verification=dict(matched=True, last_published_patch_consumed=True),
                 deadline_misses=0, tokens_per_second=20, decode_tokens_per_second=25,
                 decode_inter_token_ms=[2, 3]) for mode in ("eager", "graph", "nrem")]


class LocalBenchmarkTest(unittest.TestCase):
    def stability(self, values):
        return benchmark.p99_stability([dict(latency_ms=dict(p99=value)) for value in values])

    def test_sustained_half_medians_reject_the_recorded_endpoint_false_failure(self):
        result = self.stability([1.1670569953275844, 1.3220000037108548, 2.5037450017407537,
                                 1.9333989985170774, 2.2406069916905835, 2.1899149926321115,
                                 1.146660991216777, 1.7991850021644495, 2.489053006283939,
                                 1.2068610024289228, 1.273839006171329, 1.938546001620125])
        self.assertTrue(result["stable_p99"])
        self.assertEqual(result["p99_drift_check"], "half_to_half_p99")
        self.assertGreater(result["last_to_first_p99"], 1.25)
        self.assertLess(result["half_to_half_p99"], 1)
        self.assertLess(result["worst_window_to_median_p99"], 1.5)

    def test_half_drift_limit_and_worst_window_limit_are_still_enforced(self):
        self.assertTrue(self.stability([1, 1, 1.25, 1.25])["stable_p99"])
        self.assertFalse(self.stability([1, 1, 1.2501, 1.2501])["stable_p99"])
        drift = self.stability([1, 1, 1, 1, 1.4, 1.4, 1.4, 1])
        self.assertEqual(drift["last_to_first_p99"], 1)
        self.assertFalse(drift["stable_p99"])
        outlier = self.stability([1, 1, 1, 4, 1, 1, 1, 1])
        self.assertEqual(outlier["half_to_half_p99"], 1)
        self.assertFalse(outlier["stable_p99"])

    def test_short_runs_use_raw_endpoints_and_odd_runs_use_all_windows(self):
        for values in ([1, 1.26], [1, 1, 1.3]):
            result = self.stability(values)
            self.assertEqual(result["p99_drift_check"], "last_to_first_p99")
            self.assertFalse(result["stable_p99"])
        self.assertTrue(self.stability([1, 1.25])["stable_p99"])
        self.assertEqual(self.stability([1, 1, 1.2, 1.2, 1.2])["half_to_half_p99"], 1.2)

    def test_stability_cannot_accept_missing_or_nonpositive_samples(self):
        for values in ([], [1], [0, 1], [-1, 1], [1, float("nan")], [1, float("inf")]):
            with self.assertRaises(ValueError):
                self.stability(values)

    def test_serving_worker_exports_new_criterion_and_both_ratios(self):
        from types import SimpleNamespace
        from examples import benchmark_sustained_rings as sustained

        original_latency, original_argv = sustained.latency, sys.argv
        windows = [dict(latency_ms=dict(p99=value)) for value in (1, 2, 2, 2, 1.5, 1.5, 1.5, 1.66)]
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            output = Path(temporary) / "serving.json"

            def main():
                report = dict(criteria=dict(worst_window_to_median_p99_limit=1.5, last_to_first_p99_limit=1.25),
                              cases=[sustained.run_case(None)])
                output.write_text(json.dumps(report), encoding="utf-8")

            with (patch.object(sustained, "run_case", return_value=dict(windows=windows, stable_p99=False)) as run_case,
                  patch.object(sustained, "main", side_effect=main)):
                benchmark.serving(SimpleNamespace(worker="serving", windows=8, window_seconds=5, output=output))
                self.assertIs(sustained.run_case, run_case)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertTrue(result["cases"][0]["stable_p99"])
            self.assertGreater(result["cases"][0]["last_to_first_p99"], 1.25)
            self.assertEqual(result["cases"][0]["half_to_half_p99"], .75)
            self.assertEqual(result["criteria"]["half_to_half_p99_limit"], 1.25)
            self.assertIs(sustained.latency, original_latency)
            self.assertIs(sys.argv, original_argv)

    def test_final_patch_logits_match_parity_and_reject_wrong_or_late_patch(self):
        references = (torch.tensor([[[1., 2., 3.]]]), torch.tensor([[[3., 2., 1.]]]))
        for marker, parity in ((4, 1), (5, 0)):
            result = benchmark.check_final_patch_parity(references[parity], references,
                                                        references[parity].argmax(-1).item(), marker, marker)
            self.assertEqual(result["last_published_patch_parity"], parity)
            self.assertEqual(result["expected_logits_l2_error"], 0)
            with self.assertRaises(AssertionError):
                benchmark.check_final_patch_parity(references[1 - parity], references, 0, marker, marker)
        with self.assertRaisesRegex(AssertionError, "not consumed"):
            benchmark.check_final_patch_parity(references[0], references, 2, 5, 4)
        with self.assertRaisesRegex(AssertionError, "distinct"):
            benchmark.check_final_patch_parity(references[0], (references[0], references[0]), 2, 5, 5)
        with self.assertRaisesRegex(AssertionError, "final timed token"):
            benchmark.check_final_patch_parity(references[0], references, 0, 5, 5)

    def test_warmed_ab_schedule_is_adjacent_and_order_balanced(self):
        schedule = benchmark.decode_schedule(4)
        self.assertEqual(schedule[:4], [(trial, "eager") for trial in range(4)])
        self.assertEqual(schedule[4:], [(0, "graph"), (0, "nrem"), (1, "nrem"), (1, "graph"),
                                       (2, "graph"), (2, "nrem"), (3, "nrem"), (3, "graph")])

    def test_noop_and_nonfinite_patch_effects_are_rejected(self):
        self.assertEqual(benchmark.check_patch_effect(1, 2, 3)["logits_delta_l2"], 3)
        for index in range(3):
            for value in (0, -1, float("nan"), float("inf")):
                deltas = [1, 2, 3]
                deltas[index] = value
                with self.assertRaises(AssertionError):
                    benchmark.check_patch_effect(*deltas)

    def test_latency_contains_true_p90_not_p95(self):
        result = benchmark.latency(list(range(101)))
        self.assertEqual(result["p50"], 50)
        self.assertEqual(result["p90"], 90)
        self.assertEqual(result["p99"], 99)

    def test_strict_drift_and_cold_admission_checks(self):
        report = dict(all_pages_reacquired_after_teardown=True)
        for novel in (False, True):
            case = serving_case(novel)
            self.assertTrue(benchmark.serving_passes(report, case, novel))
            case["drift_bytes"]["device_used"] = 1
            self.assertFalse(benchmark.serving_passes(report, case, novel))
        cold = serving_case(True)
        cold["intent_match_cache"]["hits"] = 1
        self.assertFalse(benchmark.serving_passes(report, cold, True))

    def test_nrem_missing_tokens_deadline_and_overlap_cannot_pass(self):
        runs = decode_runs()
        self.assertTrue(benchmark.decode_summary(runs)["nrem"]["passed"])
        for key, value in (("missing_tokens", 1), ("deadline_misses", 1),
                           ("patches_observed_during_decode", 2), ("all_patches_published", False),
                           ("patch_parity_samples", [0, 0, 0]),
                           ("final_patch_verification", dict(matched=False, last_published_patch_consumed=True))):
            modified = deepcopy(runs)
            modified[-1][key] = value
            self.assertFalse(benchmark.decode_summary(modified)["nrem"]["passed"])
        changed_tokens = deepcopy(runs)
        changed_tokens[-1]["token_ids"] = [4, 5, 6]
        self.assertTrue(benchmark.decode_summary(changed_tokens)["nrem"]["passed"])
        changed_tokens[1]["token_ids"] = [4, 5, 6]
        self.assertFalse(benchmark.decode_summary(changed_tokens)["graph"]["passed"])

    def test_orchestration_continues_after_error_and_forces_local_environment(self):
        calls = []

        def execute(args, **kwargs):
            calls.append((args, kwargs))
            mode = args[args.index("--worker") + 1]
            if mode == "cold":
                return subprocess.CompletedProcess(args, 7)
            report = (dict(summary=benchmark.decode_summary(decode_runs()), status="PASS") if mode == "decode"
                      else dict(cases=[serving_case()], all_pages_reacquired_after_teardown=True))
            Path(args[args.index("--output") + 1]).write_text(json.dumps(report), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0)

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            output = Path(temporary) / "results"
            with patch.object(benchmark.subprocess, "run", side_effect=execute), patch("builtins.print"):
                self.assertEqual(benchmark.main(["--output-dir", str(output)]), 1)
            self.assertEqual(len(calls), 3)
            for _, kwargs in calls:
                self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "0")
                self.assertEqual(kwargs["env"]["TORCH_CUDA_ARCH_LIST"], "7.5")
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["results"]["cold"]["status"], "ERROR")
            self.assertIn("| nrem decode |", (output / "summary.md").read_text(encoding="utf-8"))
            with self.assertRaises(FileExistsError):
                benchmark.main(["--output-dir", str(output)])


@unittest.skipUnless(torch.cuda.is_available() and os.getenv("MOE2COUNCIL_TEST_NATIVE") == "1",
                     "Enable native tests with CUDA and MOE2COUNCIL_TEST_NATIVE=1")
class NativeBenchmarkProofTest(unittest.TestCase):
    @torch.inference_mode()
    def test_same_qwen_graph_changes_logits_and_rejects_zero_patch(self):
        from moe2council.native_slab import load_native
        from tests.test_live_lora_and_nrem import tiny_qwen

        model = tiny_qwen("cuda")
        ids = torch.tensor([[1, 4, 5]], device="cuda")
        torch.cuda.synchronize()
        allocator = load_native().StaticSlabAllocator(page_bytes=64 * 1024 * 1024)
        page_id, page = allocator.acquire_slab(0)
        projection = model.model.layers[-1].mlp.down_proj
        factors = (torch.ones(projection.in_features) / projection.in_features,
                   torch.linspace(-.1, .1, projection.out_features))
        try:
            proof = benchmark.verify_graph_patch_effect(model, ids, allocator, page_id, page, factors)
            self.assertGreater(proof["logits_delta_l2"], 0)
            self.assertGreater(proof["projection_output_delta_l2"], 0)
            self.assertTrue(proof["same_graph_replayed"])
            self.assertTrue(proof["repeated_unpatched_output_identical"])
            with self.assertRaisesRegex(AssertionError, "must change"):
                benchmark.verify_graph_patch_effect(model, ids, allocator, page_id, page,
                                                    (factors[0], torch.zeros_like(factors[1])))
        finally:
            torch.cuda.synchronize()
            allocator.release_slab(page_id)


if __name__ == "__main__":
    unittest.main()
