"""Evaluator math, process timeout, offline reports and opt-in native inference."""

import argparse
from contextlib import closing, ExitStack
from copy import deepcopy
from decimal import Decimal
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from benchmarks import eval_formal_suite as suite
from benchmarks.formal_fixtures import CASES, STATUS_SCHEMA


class FormalEvaluatorTest(unittest.TestCase):
    def test_gsm8k_strict_last_answer_and_numeric_forms(self):
        for text, expected in [('work 20, final #### 1,234.50', Decimal('1234.5')),
                               ('The answer is -2.5e2', Decimal('-250')), ('#### nope', None), ('nothing', None)]:
            self.assertEqual(suite.numeric_answer(text), expected)
        self.assertTrue(suite.score_case('gsm8k', 'reason 10 #### 7.0', CASES['gsm8k'][0])['passed'])
        self.assertFalse(suite.score_case('gsm8k', '7 then #### 8', CASES['gsm8k'][0])['passed'])

    def test_humaneval_fences_completion_failure_and_timeout(self):
        case = CASES['humaneval'][0]
        for text in ['```python\ndef add(a, b):\n    return a + b\n```', '    return a + b\n']:
            self.assertTrue(suite.evaluate_python(text, case)['passed'])
        self.assertFalse(suite.evaluate_python('def add(a, b):\n    return a - b', case)['passed'])
        self.assertFalse(suite.evaluate_python('def add(a, b):\n    return 0\nimport sys\nsys.exit(0)', case)['passed'])
        result = suite.evaluate_python('def add(a, b):\n    while True: pass', case, timeout=.2)
        self.assertEqual(result, dict(passed=False, timed_out=True))

    def test_all_instruction_verifiers_and_wrong_values(self):
        rules = [('{"x":1}', dict(type='json'), True), ('{"x":NaN}', dict(type='json'), False),
            ('{"status":"ok","count":3}', dict(type='schema', schema=STATUS_SCHEMA), True),
            ('{"status":"ok","count":true}', dict(type='schema', schema=STATUS_SCHEMA), False),
            ('one two', dict(type='words', exact=2), True), ('one two', dict(type='words', min=3), False),
            ('One sentence. Two sentences!', dict(type='sentences', exact=2), True),
            ('- one\n- two', dict(type='bullets', exact=2), True), ('- one\nplain', dict(type='bullets', exact=1), False),
            ('Hello World', dict(type='keywords', values=['world']), True),
            ('cityscape', dict(type='forbidden', values=['city']), True),
            ('a city', dict(type='forbidden', values=['city']), False),
            ('## Intro\nHi\n## End\nBye', dict(type='sections', values=['Intro', 'End']), True),
            ('## End\n## Intro', dict(type='sections', values=['Intro', 'End']), False)]
        for text, rule, expected in rules:
            with self.subTest(rule=rule):
                self.assertEqual(suite.verify_instruction(text, rule), expected)
        self.assertFalse(suite.score_case('ifeval', '{"status":"ok","count":8}', CASES['ifeval'][0])['passed'])
        with self.assertRaises(ValueError):
            suite.verify_instruction('x', dict(type='unknown'))

    def test_tools_schema_function_and_argument_scoring_are_independent(self):
        case = CASES['tools'][0]
        valid = suite.score_case('tools', case['mock_response'], case)
        self.assertTrue(valid['passed'])
        wrong_city = suite.score_case('tools', '{"name":"weather","arguments":{"city":"Rome"}}', case)
        self.assertTrue(wrong_city['schema_valid'])
        self.assertTrue(wrong_city['function_correct'])
        self.assertFalse(wrong_city['arguments_correct'])
        self.assertEqual(wrong_city['argument_values_correct'], 0)
        for text in ['not JSON', '{"name":"other","arguments":{}}', '{"name":"weather","arguments":{"city":true}}']:
            self.assertFalse(suite.score_case('tools', text, case)['passed'])

    def test_summary_scoring_percentiles_routing_and_timing(self):
        case = CASES['gsm8k'][0]
        rows = [suite.row_result('gsm8k', case, '#### 7', arrivals=[.1, .12, .14], prefix_ttft=10, routed=1),
                suite.row_result('gsm8k', case, '#### 8', arrivals=[.2, .24], prefix_ttft=20, routed=0)]
        result = suite.summarize(rows)
        self.assertEqual(result['pass_at_1'], .5)
        self.assertEqual(result['routing_accuracy'], .5)
        self.assertAlmostEqual(result['fresh_ttft_ms'], 150)
        self.assertAlmostEqual(result['steady_tokens_per_second'], 37.5)
        self.assertAlmostEqual(result['p99_itl_ms'], 39.6)
        self.assertEqual(result['routing_confusion'], {'1': {'1': 1, '0': 1}})
        self.assertAlmostEqual(result['suites']['gsm8k']['steady_tokens_per_second'], 37.5)
        routed = [dict(rows[0], routing_abstained=False), dict(rows[1], routing_abstained=True)]
        self.assertEqual(suite.summarize(routed)['abstention_rate'], .5)

    def test_mock_report_end_to_end_is_offline_and_does_not_invent_gpu_metrics(self):
        with tempfile.TemporaryDirectory() as directory, patch('transformers.AutoModelForCausalLM.from_pretrained', side_effect=AssertionError('No downloads')):
            self.assertEqual(suite.main(['--mock', '--output-dir', directory]), 0)
            report = json.loads((Path(directory) / 'formal_comparison_report.json').read_text())
            self.assertEqual(report['status'], 'MOCK')
            self.assertEqual(report['suite_sizes'], dict(gsm8k=2, humaneval=2, ifeval=4, tools=2))
            for result in report['configurations'].values():
                self.assertEqual(result['summary']['pass_at_1'], 1.)
                self.assertIsNone(result['summary']['steady_tokens_per_second'])
                self.assertIsNone(result['peak_vram_bytes'])
                self.assertIsNone(result['post_close_drift_bytes'])
            self.assertIn('synthetic mini-slices', (Path(directory) / 'formal_comparison_report.md').read_text())

    def test_local_jsonl_conversion_limits_and_empty_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'gsm8k.jsonl'
            path.write_text('\n'.join(json.dumps(dict(question='1+1?', answer='2')) for _ in range(3)))
            cases = suite.load_cases(['gsm8k'], directory, limit=2)
            self.assertEqual(len(cases['gsm8k']), 2)
            self.assertIn('####', cases['gsm8k'][0]['prompt'])
            path.write_text('')
            with self.assertRaises(ValueError):
                suite.load_cases(['gsm8k'], directory)
        with self.assertRaises(ValueError):
            suite.load_cases(['gsm8k'], limit=0)

    def test_hardware_runner_preserves_calibrated_checkpoint_thresholds(self):
        from benchmarks.formal_inference import make_engine
        model = argparse.Namespace(model=argparse.Namespace(layers=[None]))
        config = argparse.Namespace(min_similarity=.67, min_margin=.08)
        engine = argparse.Namespace(backend='native', config=config, load_checkpoint=lambda path: None)
        state = dict(layout=dict(adapters=[dict(layer=0)], rank=16, scaling=1., trigger_mode='always'),
                     routing=dict(regions=1))
        with patch('benchmarks.formal_inference.read_checkpoint', return_value=dict(state=state, sha256='fixture')), \
             patch('benchmarks.formal_inference.CouncilEngine', return_value=engine):
            make_engine(model, None, 'gaia_council', argparse.Namespace(checkpoint=Path('fixture')), 32)
        self.assertEqual((config.min_similarity, config.min_margin), (.67, .08))

    def test_schema_prefix_probe_keeps_completion_budget_and_closes_after_first_token(self):
        from benchmarks.formal_inference import configuration_pass
        from examples.serve_council import make_tiny_qwen, MockByteTokenizer
        from moe2council import CouncilEngine, CouncilEngineConfig
        torch.set_num_threads(1)
        model, tokenizer = make_tiny_qwen('cpu', vocab_size=256), MockByteTokenizer()
        engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(device='cpu', backend='torch',
            capacity=128, regions=1, min_similarity=.1, min_margin=.01))
        engine.allocator = argparse.Namespace(pool_bytes=0)
        original, budgets, counts = engine.generate_stream, [], []
        def stream(request):
            budgets.append(request.max_new_tokens)
            count = 0
            try:
                with closing(original(request)) as tokens:
                    for token in tokens:
                        count += 1
                        yield token
            finally:
                counts.append(count)
        engine.generate_stream = stream
        case = dict(id='local/schema-probe', ring=0, prompt='Return JSON.', expected={'x': 0},
            schema=dict(type='object', properties=dict(x=dict(type='integer')), required=['x'], additionalProperties=False))
        args = argparse.Namespace(seed=42, model='local-fixture', checkpoint=None, max_tokens=32, code_timeout=2.)
        with ExitStack() as stack:
            stack.enter_context(patch('benchmarks.formal_inference.AutoModelForCausalLM.from_pretrained', return_value=model))
            stack.enter_context(patch('benchmarks.formal_inference.AutoTokenizer.from_pretrained', return_value=tokenizer))
            stack.enter_context(patch('benchmarks.formal_inference.make_engine', return_value=(engine, None)))
            stack.enter_context(patch('benchmarks.formal_inference.memory', return_value=dict(allocated=0, reserved=0, device_used=0)))
            for name in ('synchronize', 'reset_peak_memory_stats', 'empty_cache'):
                stack.enter_context(patch.object(torch.cuda, name))
            for name in ('max_memory_reserved', 'max_memory_allocated'):
                stack.enter_context(patch.object(torch.cuda, name, return_value=0))
            stack.enter_context(patch.object(torch.cuda, 'get_device_properties', return_value=argparse.Namespace(total_memory=6_000_000_000)))
            result = configuration_pass('gaia_council', {'tools': [case]}, args)
        self.assertEqual(budgets, [32] * 6)
        self.assertEqual([counts[index] for index in (1, 2, 4, 5)], [1, 1, 1, 1])
        self.assertTrue(result['cases'][0]['scores']['schema_valid'])
        self.assertIsNotNone(result['summary']['prefix_ttft_ms'])
        self.assertGreaterEqual(engine.session_cache.hits, 3)
        self.assertFalse(engine._sessions)


@unittest.skipUnless(torch.cuda.is_available() and os.getenv('MOE2COUNCIL_TEST_NATIVE') == '1', 'Native CUDA opt-in')
class NativeFormalInferenceTest(unittest.TestCase):
    def test_hf_overrides_cached_generation_defaults(self):
        from benchmarks.formal_inference import configuration_pass
        from examples.serve_council import make_tiny_qwen, MockByteTokenizer
        recorded = []
        limits = []

        def model_factory(*args, **kwargs):
            model = make_tiny_qwen('cuda', vocab_size=256)
            model.generation_config.repetition_penalty = 1.1
            original = model.generate

            def generate(*args, **kwargs):
                recorded.append({key: kwargs[key] for key in ('do_sample', 'repetition_penalty', 'top_p', 'top_k')})
                limits.append(kwargs['max_new_tokens'])
                return original(*args, **kwargs)

            model.generate = generate
            return model

        args = argparse.Namespace(seed=123, model='local-test-double', checkpoint=None, max_tokens=2, code_timeout=2.)
        with patch('benchmarks.formal_inference.AutoModelForCausalLM.from_pretrained', side_effect=model_factory), \
             patch('benchmarks.formal_inference.AutoTokenizer.from_pretrained', return_value=MockByteTokenizer()):
            configuration_pass('vanilla_hf', {'gsm8k': [CASES['gsm8k'][0]]}, args)
        self.assertTrue(recorded)
        self.assertTrue(all(row == dict(do_sample=False, repetition_penalty=1., top_p=1., top_k=0) for row in recorded))
        self.assertEqual(limits, [2, 1, 1, 2, 1, 1])

    def test_real_inference_metrics_and_teardown_on_tiny_model(self):
        from benchmarks.formal_inference import real_run
        from examples.serve_council import make_tiny_qwen, MockByteTokenizer
        tokenizer = MockByteTokenizer()
        args = argparse.Namespace(seed=123, model='local-test-double', checkpoint=None, max_tokens=4, code_timeout=2.)
        with patch('benchmarks.formal_inference.AutoModelForCausalLM.from_pretrained', side_effect=lambda *a, **k: make_tiny_qwen('cuda', vocab_size=256)), \
             patch('benchmarks.formal_inference.AutoTokenizer.from_pretrained', return_value=tokenizer):
            result = real_run('gaia_base', {'gsm8k': [CASES['gsm8k'][0]]}, args)
        self.assertTrue(result['under_device_ceiling'])
        self.assertEqual(result['gpu_slots'], 1)
        self.assertGreater(result['summary']['steady_tokens_per_second'], 0)
        self.assertTrue(result['zero_drift'], result)


if __name__ == '__main__':
    unittest.main()
