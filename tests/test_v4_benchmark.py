"""Artifact qualification rejects forged parity, invalid JSON and raw leaks."""

from copy import deepcopy
from contextlib import redirect_stderr
from io import StringIO
import unittest

from benchmarks.benchmark_v4_engine import main, passes, summarize


def report():
    zero = dict(allocated=0, reserved=0, device_used=0)
    lookup = [dict(prompt=index, speculative=enabled, tokens=[1, 2, 3, 4], tokens_per_second=100 if enabled else 60,
        exact_tokens=True, same_graph_and_storage=True,
        counters=dict(drafted=4 if enabled else 0, accepted=4 if enabled else 0,
                      target_steps=1 if enabled else 0, generated=4 if enabled else 0))
              for index in (0, 1) for enabled in (False, True)]
    case = dict(offload=dict(rows=[dict(dtype=name, swap_ms=ms) for name, ms in (('fp16', 8), ('int8', 2))],
        frame_ratio=1.8, arena_ratio=2, fp16_exact=True, logit_cosine=.9999, kv_cosine=.9999, max_logit_error=.2, drift_after_close=zero),
        structured=dict(rows=[dict(mode='raw', tokens_per_second=60),
            dict(mode='schema', tokens_per_second=40, valid=True, text='{"status":"ok","count":3}')], drift_after_close=zero),
        lookup=dict(rows=lookup, drift_after_close=zero),
        feedback=dict(update=dict(elapsed_ms=5, effective_delta_norm=.047), rollback=dict(elapsed_ms=2),
            restored_logits_exact=True, restored_tokens_exact=True, same_graph_and_storage=True,
            logits_delta_l2=.5, drift_after_close=zero))
    cases = [deepcopy(case), deepcopy(case)]
    return dict(status='PASS', profile='sustained', model='test', trials=cases, summary=summarize(cases),
        gpu_slots=1, tracked_owned_peak_bytes=100, device_capacity_bytes=200, drift_after_teardown=zero)


class V4BenchmarkTest(unittest.TestCase):
    def test_gate_rejects_actual_failures_and_stale_summaries(self):
        baseline = report()
        self.assertTrue(passes(baseline))
        changes = [lambda r: r['trials'][0]['offload']['drift_after_close'].update(device_used=1),
            lambda r: r['trials'][0]['offload'].update(logit_cosine=.9),
            lambda r: r['trials'][0]['structured']['rows'][1].update(text='{"status":"wrong","count":3}'),
            lambda r: r['trials'][0]['lookup']['rows'][0].update(tokens=[9]),
            lambda r: r['trials'][0]['feedback'].update(restored_logits_exact=False),
            lambda r: r['trials'][0]['feedback']['update'].update(effective_delta_norm=.1),
            lambda r: r.update(gpu_slots=2), lambda r: r.update(tracked_owned_peak_bytes=201),
            lambda r: r['summary'].update(lookup_speedup=10)]
        for change in changes:
            candidate = deepcopy(baseline)
            change(candidate)
            self.assertFalse(passes(candidate))

    def test_invalid_limits_fail_before_cuda(self):
        for args in (['--tokens', '0'], ['--trials', '1'], ['--trials', '3']):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                main(args)
            self.assertEqual(error.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
