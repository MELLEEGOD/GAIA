"""Client-visible streaming timing and strict memory-reporting checks."""

import unittest

from benchmarks.benchmark_streaming_sessions import arrivals_metrics, drift


class StreamingMetricsTest(unittest.TestCase):
    def test_stream_arrivals_are_observed_not_amortized(self):
        row = arrivals_metrics([.1, .12, .15], .16, 3, True)
        self.assertEqual(row["ttft_ms"], 100)
        self.assertAlmostEqual(row["median_itl_ms"], 25)
        self.assertAlmostEqual(row["tokens_per_second"], 18.75)

    def test_batch_cannot_claim_observed_inter_token_latency(self):
        row = arrivals_metrics([.16], .16, 3, False)
        self.assertEqual(row["ttft_ms"], 160)
        self.assertIsNone(row["median_itl_ms"])
        self.assertIsNone(row["inter_token_ms"])

    def test_raw_memory_growth_is_never_rounded_away(self):
        before = dict(allocated=10, reserved=20, device_used=30)
        after = dict(allocated=11, reserved=20, device_used=30)
        self.assertEqual(drift(before, after), dict(allocated=1, reserved=0, device_used=0))
        self.assertFalse(all(value == 0 for value in drift(before, after).values()))


if __name__ == "__main__":
    unittest.main()
