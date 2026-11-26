"""Artifact gates must reject a raw one-byte leak or an unconsumed layer update."""

import copy
from contextlib import redirect_stderr
from io import StringIO
import unittest

from benchmarks.benchmark_full_model_sessions import main, summarize


def case():
    rows = [dict(turn=turn, ttft_ms=20., tokens_per_second=50.,
                 server_token_intervals_ms=[15., 16., 17.], client_chunk_intervals_ms=[30., 32., 34.],
                 same_kernel_graph_and_storage=True, prefix_preserved=True, final_logits_repeat_exact=True, independent_host_state=True,
                 alternative_logits_delta_l2=1., published_version=3, consumed_markers=[3., 3.], cached_tokens=10)
            for turn in (1, 1, 2, 2, 3, 3)]
    return dict(turns=rows, strict_zero_drift=True, gpu_slots=1, drift_after_close=dict(allocated=0, reserved=0, device_used=0),
                under_device_ceiling=True, tracked_owned_peak_bytes=5_500_000_000, device_capacity_bytes=6_442_123_264)


class FullModelBenchmarkTest(unittest.TestCase):
    def test_gate_checks_raw_memory_budget_markers_and_prefixes(self):
        baseline = case()
        self.assertTrue(summarize([baseline])["passed"])
        mutations = [lambda row: row["drift_after_close"].update(allocated=1),
                     lambda row: row.update(tracked_owned_peak_bytes=7_000_000_000),
                     lambda row: row["turns"][0].update(consumed_markers=[3., 2.]),
                     lambda row: row["turns"][2].update(cached_tokens=0),
                     lambda row: row["turns"][0].update(final_logits_repeat_exact=False),
                     lambda row: row.update(gpu_slots=2),
                     lambda row: row['turns'][0].update(independent_host_state=False)]
        for mutation in mutations:
            changed = copy.deepcopy(baseline)
            mutation(changed)
            self.assertFalse(summarize([changed])["passed"])

    def test_invalid_limits_fail_before_cuda_or_loading(self):
        for args in (["--tokens", "0"], ["--trials", "0"], ["--ranks", "1"]):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                main(args)
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
