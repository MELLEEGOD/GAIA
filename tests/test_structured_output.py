"""Byte-level grammar proofs, independent of GPU/model predictions."""

import json
import random
import gc
import os
import math
from pathlib import Path
import unittest

import torch

from moe2council.structured_output import JSONConstraint, Schema, TokenVocabulary, conforms, response_schema
from examples.serve_council import MockByteTokenizer as ByteTokenizer


class JSONGrammarTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab = TokenVocabulary(ByteTokenizer(), 256)

    def accepts(self, value, schema):
        grammar = JSONConstraint(schema, self.vocab, 2048)
        try:
            for token in value:
                grammar.advance(token)
        except RuntimeError:
            return False
        return grammar.complete

    def test_nested_types_optional_required_enum_and_escaped_keys(self):
        schema = dict(type='object', properties={
            'count': dict(type='integer'), 'optional': dict(type='string'),
            'values': dict(type='array', items=dict(type=['number', 'boolean', 'null'])),
            'a"b': dict(type='string', enum=['α', 'quoted"', '😀'])},
            required=['count', 'values', 'a"b'], additionalProperties=False)
        for value in (dict(count=-3, values=[1.5, True, None], **{'a"b': '😀'}),
                      dict(count=0, optional='x', values=[], **{'a"b': 'α'})):
            data = json.dumps(value, ensure_ascii=False).encode()
            self.assertTrue(self.accepts(data, schema), data)
            self.assertTrue(conforms(json.loads(data), schema))
        for data in (b'{"count":1}', b'{"count":true,"values":[],"a\\"b":"x"}',
                     b'{"count":1,"extra":0,"values":[],"a\\"b":"quoted\\\""}'):
            self.assertFalse(self.accepts(data, schema), data)

    def test_json_object_number_utf8_escape_and_syntax_boundaries(self):
        for data in (b'{}', b'{"x":-1.25e+3,"s":"\\u1234\\n"}', '{"雪":["😀",null,{}]}'.encode()):
            self.assertTrue(self.accepts(data, dict(type='object')), data)
        for data in (b'[]', b'{"a":01}', b'{"a":1.}', b'{"a":1e999}', b'{"a":NaN}',
                     b'{"a":true,}', b'{"a":"\n"}', b'{"a":"\xc0\x80"}', b'{"a":"\xed\xa0\x80"}'):
            self.assertFalse(self.accepts(data, dict(type='object')), data)

    def test_every_random_budgeted_completion_is_valid_and_conforming(self):
        schemas = [dict(type='object'), dict(type='array', items=dict(type='string')),
            dict(type='object', properties={'ok': dict(type='boolean'), 'n': dict(type='integer'),
                's': dict(type='string', enum=['yes', 'no'])}, required=['ok', 's'], additionalProperties=False)]
        for schema in schemas:
            minimum = len(JSONConstraint(schema, self.vocab, 2048).plan(
                JSONConstraint(schema, self.vocab, 2048).state))
            for seed in range(20):
                budget = minimum + seed
                grammar, result, rng = JSONConstraint(schema, self.vocab, budget), [], random.Random(seed)
                for step in range(budget):
                    token = rng.choice(grammar.allowed(budget - step))
                    result.append(token)
                    grammar.advance(token)
                    if grammar.complete:
                        break
                self.assertTrue(grammar.complete, bytes(result))
                parsed = json.loads(bytes(result))
                self.assertTrue(conforms(parsed, schema), bytes(result))
        with self.assertRaisesRegex(ValueError, 'too small'):
            JSONConstraint(dict(type='object'), self.vocab, 1)

    def test_strict_schema_rejection_and_response_format(self):
        for schema in (dict(type='unsupported'), dict(type='object', required=['x'], additionalProperties=False),
                       dict(type='string', minLength=1), dict(type='integer', enum=['x']),
                       dict(type='object', required=[False]), dict(type='number', enum=[float('inf')]),
                       dict(type='string', enum=None), dict(type='object', enum=[{1: 2}])):
            with self.subTest(schema=schema), self.assertRaises(ValueError):
                Schema(schema)
        self.assertEqual(response_schema(dict(type='json_object')), dict(type='object'))
        self.assertIsNone(response_schema(dict(type='text')))
        self.assertFalse(conforms(True, dict(enum=[1])))


FORMAT = dict(type='json_schema', json_schema=dict(name='answer', strict=True, schema=dict(type='object',
    properties={'ok': dict(type='boolean'), 'count': dict(type='integer'),
                'label': dict(type='string', enum=['yes', 'no']), 'values': dict(type='array', items=dict(type='number'))},
    required=['ok', 'count', 'label', 'values'], additionalProperties=False)))


class StructuredEngineTest(unittest.TestCase):
    def setUp(self):
        from transformers import Qwen2ForCausalLM
        from examples.serve_council import make_tiny_qwen
        from moe2council import CouncilEngine, CouncilEngineConfig
        torch.set_num_threads(1)
        torch.manual_seed(17)
        config = make_tiny_qwen().config
        config.vocab_size = 256
        model = Qwen2ForCausalLM(config).half().eval()
        self.engine = CouncilEngine(model, ByteTokenizer(), CouncilEngineConfig(capacity=512, regions=1,
            device='cpu', backend='torch', trigger_mode='always'))

    def tearDown(self):
        for sid in tuple(self.engine._sessions):
            self.engine.close_session(sid)
        for ring in tuple(self.engine._ring_pages):
            self.engine.evict_ring(ring)
        del self.engine
        gc.collect()

    def test_batch_and_stream_json_object_schema_seed_and_budget(self):
        from moe2council import GenerationRequest
        for fmt in (dict(type='json_object'), FORMAT):
            for seed in (1, 2, 3):
                options = dict(input_ids=torch.tensor([[65, 66]]), max_new_tokens=96, temperature=.7,
                    top_p=.9, seed=seed, response_format=fmt, logprobs=True, top_logprobs=3)
                result = self.engine.generate(GenerationRequest(**options, session_id='batch'))
                request = GenerationRequest(**options, session_id='stream')
                actual = list(self.engine.generate_stream(request))
                self.assertEqual(actual, result.tokens)
                self.assertEqual(result.logprobs, request.logprob_records)
                self.assertEqual(len(result.logprobs), len(result.tokens))
                self.assertTrue(conforms(json.loads(result.text), response_schema(fmt)))
                obj = json.loads(result.text)
                self.assertIsInstance(obj, dict)
                if fmt == FORMAT:
                    self.assertEqual(set(obj), {'ok', 'count', 'label', 'values'})
                    self.assertIs(type(obj['ok']), bool)
                    self.assertIs(type(obj['count']), int)
                    self.assertIn(obj['label'], ('yes', 'no'))
                    self.assertIsInstance(obj['values'], list)
                    self.assertTrue(all(type(item) in (int, float) and math.isfinite(item) for item in obj['values']))
                self.assertEqual(result.finish_reason, 'stop')
                self.engine.close_session('batch')
                self.engine.close_session('stream')

    def test_frequency_penalty_replayed_last_token_matches_full_context(self):
        from moe2council import GenerationRequest
        first = self.engine.generate(GenerationRequest(input_ids=torch.tensor([[65, 66]]), max_new_tokens=3, session_id='a'))
        self.assertEqual(self.engine._sessions['a']['token_history'], [65, 66] + first.tokens[:-1])
        options = dict(max_new_tokens=4, frequency_penalty=1.5, presence_penalty=.4)
        turn = self.engine.generate(GenerationRequest(input_ids=torch.tensor([[first.tokens[-1], 67]]), session_id='a', **options))
        full = self.engine.generate(GenerationRequest(input_ids=torch.tensor([[65, 66] + first.tokens + [67]]), session_id='b', **options))
        self.assertEqual(turn.tokens, full.tokens)

    def test_extreme_finite_sampling_keeps_constrained_probabilities_valid(self):
        from moe2council import GenerationRequest
        for params in (dict(temperature=1e300), dict(temperature=.7, top_p=1e-300)):
            result = self.engine.generate(GenerationRequest(input_ids=torch.tensor([[65]]), max_new_tokens=24,
                response_format=dict(type='json_object'), logprobs=True, top_logprobs=3, **params))
            self.assertIsInstance(json.loads(result.text), dict)
            self.assertTrue(all(math.isfinite(row['logprob']) for row in result.logprobs))

    def test_schema_and_impossible_budget_rejected_before_slot_allocation(self):
        from moe2council import GenerationRequest
        for options in (dict(response_format=FORMAT, max_new_tokens=1),
                        dict(response_format=FORMAT, stop='x'),
                        dict(response_format=dict(type='json_schema', json_schema=dict(name='x', strict=True, schema=dict(type='string', pattern='x'))))):
            with self.assertRaises(ValueError):
                self.engine.generate(GenerationRequest(input_ids=torch.tensor([[65]]), **options))
        self.assertEqual(self.engine.session_cache.slots, [])

    def test_localhost_schema_and_streaming_logprobs(self):
        from http.client import HTTPConnection
        from threading import Thread
        from moe2council.http_server import CouncilHTTPServer
        server = CouncilHTTPServer(('127.0.0.1', 0), self.engine, model_id='bytes')
        thread = Thread(target=server.serve_forever, kwargs=dict(poll_interval=.01))
        thread.start()
        try:
            body = dict(model='bytes', messages=[dict(role='user', content='Return JSON')], max_tokens=96,
                response_format=FORMAT, logprobs=True, top_logprobs=2, seed=123, temperature=.7)
            results = []
            for stream in (False, True):
                connection = HTTPConnection(*server.server_address, timeout=30)
                try:
                    connection.request('POST', '/v1/chat/completions', json.dumps(dict(body, stream=stream)), {'Content-Type': 'application/json'})
                    response = connection.getresponse()
                    data = response.read()
                    self.assertEqual(response.status, 200, data)
                    if not stream:
                        choice = json.loads(data)['choices'][0]
                        results.append((choice['message']['content'], choice['logprobs']['content']))
                    else:
                        frames = [json.loads(line[6:]) for line in data.decode().splitlines() if line.startswith('data: ') and line != 'data: [DONE]']
                        choices = [choice for frame in frames for choice in frame['choices']]
                        text = ''.join(choice['delta'].get('content', '') for choice in choices)
                        records = [row for choice in choices if choice.get('logprobs') for row in choice['logprobs']['content']]
                        results.append((text, records))
                        self.assertEqual(choices[-1]['finish_reason'], 'stop')
                finally:
                    connection.close()
            self.assertEqual(results[0], results[1])
            self.assertTrue(conforms(json.loads(results[0][0]), FORMAT['json_schema']['schema']))
        finally:
            server.shutdown()
            thread.join(10)
            server.server_close()


@unittest.skipUnless(torch.cuda.is_available() and os.getenv('MOE2COUNCIL_TEST_NATIVE') == '1', 'Native CUDA opt-in')
class NativeStructuredTest(unittest.TestCase):
    def check_model(self, real=False, sampling_options=None):
        from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest
        from benchmarks.benchmark_streaming_sessions import memory, drift
        from transformers import Qwen2ForCausalLM
        from examples.serve_council import make_tiny_qwen
        torch.set_num_threads(1)
        if real:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            root = Path(__file__).resolve().parents[1]
            model_id = 'Qwen/Qwen2.5-1.5B-Instruct'
            tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=root / '.model-cache/hub', local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir=root / '.model-cache/hub',
                local_files_only=True, torch_dtype=torch.float16, device_map='cuda', attn_implementation='sdpa').eval()
        else:
            config = make_tiny_qwen().config
            config.vocab_size = 256
            model, tokenizer = Qwen2ForCausalLM(config).to(device='cuda', dtype=torch.float16).eval(), ByteTokenizer()
        engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(device='cuda', backend='native',
            capacity=512, regions=1, trigger_mode='always'))
        ids = tokenizer.encode('Return a JSON object with ok, count, label and values.', return_tensors='pt').to('cuda')
        slot = None
        try:
            engine.generate(GenerationRequest(input_ids=ids, max_new_tokens=2, session_id='warm'))
            slot = engine.session_cache.slots[0]
            with engine.compute_stream_context():
                pointers, graph = slot.pointers(), id(slot._intent_decode_graph[0])
            engine.close_session('warm')
            formats = (FORMAT, dict(type='json_object'))
            def cycle():
                results = []
                for index, fmt in enumerate(formats):
                    options = dict(temperature=.7, top_p=.9, top_k=40, seed=13 + index,
                        frequency_penalty=.2, presence_penalty=.1, logprobs=True, top_logprobs=3)
                    options.update(sampling_options or {})
                    request = GenerationRequest(input_ids=ids, max_new_tokens=64, session_id='json', response_format=fmt,
                                                **options)
                    result = engine.generate(request)
                    self.assertTrue(conforms(json.loads(result.text), response_schema(fmt)), result.text)
                    self.assertEqual(result.finish_reason, 'stop')
                    self.assertEqual(len(result.tokens), len(result.logprobs))
                    self.assertTrue(all(math.isfinite(row['logprob']) and len(row['top_logprobs']) <= 3 for row in result.logprobs))
                    with engine.compute_stream_context():
                        self.assertEqual(slot.pointers(), pointers)
                        self.assertEqual(id(slot._intent_decode_graph[0]), graph)
                    results.append(result.tokens)
                    engine.close_session('json')
                return results
            expected = cycle()
            self.assertEqual(cycle(), expected)
            before = memory()
            for _ in range(2):
                self.assertEqual(cycle(), expected)
                self.assertEqual(drift(before, memory()), dict(allocated=0, reserved=0, device_used=0))
        finally:
            for sid in tuple(engine._sessions):
                engine.close_session(sid)
            for ring in tuple(engine._ring_pages):
                engine.evict_ring(ring)
            del slot, engine, model, ids
            gc.collect()
            torch.cuda.synchronize()

    def test_tiny_native_schema_logprobs_and_zero_drift(self):
        self.check_model()

    def test_tiny_native_extreme_sampling_masks_and_zero_drift(self):
        self.check_model(sampling_options=dict(temperature=1e300, top_p=1e-300))

    @unittest.skipUnless(os.getenv('MOE2COUNCIL_TEST_REAL_WEIGHTS') == '1', 'Cached real-weight opt-in')
    def test_real_schema_json_object_graphs_logprobs_and_zero_drift(self):
        self.check_model(True)


if __name__ == '__main__':
    unittest.main()
