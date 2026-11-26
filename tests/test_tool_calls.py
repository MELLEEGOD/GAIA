"""OpenAI tool loops, incremental framing and constrained function arguments."""

from http.client import HTTPConnection
import gc
import json
import os
from pathlib import Path
from threading import Thread
import unittest
from unittest.mock import patch

import torch

from examples.serve_council import make_tiny_qwen, MockByteTokenizer
from moe2council import CouncilEngine, CouncilEngineConfig
from moe2council.http_server import CouncilHTTPServer
from moe2council.structured_output import conforms
from moe2council.tool_calls import ToolPlan, ToolCallStream


TOOLS = [dict(type='function', function=dict(name='echo', parameters=dict(type='object',
    properties={'x': dict(type='integer')}, required=['x'], additionalProperties=False))),
    dict(type='function', function=dict(name='label', parameters=dict(type='object',
    properties={'s': dict(type='string', enum=['yes', 'no'])}, required=['s'], additionalProperties=False)))]


def assemble(events):
    calls = {}
    for event in events:
        for delta in event.get('tool_calls', []):
            call = calls.setdefault(delta['index'], dict(id='', type='', function=dict(name='', arguments='')))
            for key in ('id', 'type'):
                if key in delta:
                    call[key] += delta[key]
            for key, value in delta.get('function', {}).items():
                call['function'][key] += value
    return list(calls.values())


class ToolParserTest(unittest.TestCase):
    def test_every_split_tags_escaped_delimiters_multiple_calls_and_stable_ids(self):
        text = 'Checking. <tool_call>{"name":"echo","arguments":{"x":3}}</tool_call>\n<tool_call>{"arguments":{"s":"yes"},"name":"label"}</tool_call>'
        for split in range(len(text) + 1):
            parser = ToolCallStream(ToolPlan(TOOLS))
            events = parser.feed(text[:split]) + parser.feed(text[split:]) + parser.finish()
            self.assertEqual(assemble(events), parser.calls)
            self.assertEqual(parser.content, 'Checking. \n')
            self.assertEqual([json.loads(call['function']['arguments']) for call in parser.calls], [{'x': 3}, {'s': 'yes'}])
            self.assertTrue(all(call['id'].startswith('call_') for call in parser.calls))
            self.assertEqual(len({call['id'] for call in parser.calls}), 2)
        tools = [dict(type='function', function=dict(name='text', parameters=dict(type='object',
            properties={'s': dict(type='string')}, required=['s'], additionalProperties=False)))]
        parser = ToolCallStream(ToolPlan(tools))
        payload = '<tool_call>' + json.dumps(dict(name='text', arguments=dict(s='literal </tool_call> and {"α"}'))) + '</tool_call>'
        events = []
        for char in payload:
            events.extend(parser.feed(char))
        events.extend(parser.finish())
        self.assertEqual(assemble(events), parser.calls)
        self.assertEqual(json.loads(parser.calls[0]['function']['arguments'])['s'], 'literal </tool_call> and {"α"}')

    def test_force_choice_schema_and_invalid_model_payloads(self):
        plan = ToolPlan(TOOLS, 'required')
        schema = plan.response_format()['json_schema']['schema']
        self.assertTrue(conforms(dict(name='echo', arguments={'x': 3}), schema))
        self.assertFalse(conforms(dict(name='echo', arguments={'s': 'yes'}), schema))
        for payload in ('{"name":"missing","arguments":{}}', '{"name":"echo","arguments":{"x":true}}',
                        '{"name":"echo","arguments":{"x":1,"x":2}}', '{"name":"echo","arguments":{}'):
            parser = ToolCallStream(plan)
            with self.subTest(payload=payload), self.assertRaises(RuntimeError):
                parser.feed(payload)
                parser.finish()

    def test_history_normalizes_arguments_for_qwen_and_rejects_unanswered_ids(self):
        plan = ToolPlan(TOOLS)
        call = dict(id='call_a', type='function', function=dict(name='echo', arguments='{"x":3}'))
        history = [dict(role='user', content='Echo 3'), dict(role='assistant', content=None, tool_calls=[call]),
                   dict(role='tool', tool_call_id='call_a', content='3')]
        normalized = plan.messages(history)
        self.assertEqual(normalized[1]['tool_calls'][0]['function']['arguments'], {'x': 3})
        self.assertEqual(call['function']['arguments'], '{"x":3}')
        for messages in (history[:-1], [dict(role='tool', tool_call_id='unknown', content='x')],
                         history + [dict(role='tool', tool_call_id='call_a', content='duplicate')]):
            with self.assertRaises(ValueError):
                plan.messages(messages)


class ToolHTTPTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.engine = CouncilEngine(make_tiny_qwen(vocab_size=256), MockByteTokenizer(), CouncilEngineConfig(
            device='cpu', backend='torch', capacity=2048, regions=1, trigger_mode='always'))
        self.server = CouncilHTTPServer(('127.0.0.1', 0), self.engine, model_id='tools')
        self.thread = Thread(target=self.server.serve_forever, kwargs=dict(poll_interval=.01))
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.thread.join(10)
        self.server.server_close()
        for ring in tuple(self.engine._ring_pages):
            self.engine.evict_ring(ring)
        del self.engine
        gc.collect()

    def post(self, body, stream=False):
        connection = HTTPConnection(*self.server.server_address, timeout=60)
        try:
            connection.request('POST', '/v1/chat/completions', json.dumps(dict(body, stream=stream)), {'Content-Type': 'application/json'})
            response = connection.getresponse()
            data = response.read()
            if stream and response.status == 200:
                rows = [json.loads(line[6:]) for line in data.decode().splitlines() if line.startswith('data: ') and line != 'data: [DONE]']
                return response.status, rows
            return response.status, json.loads(data)
        finally:
            connection.close()

    def body(self, **options):
        return dict(model='tools', messages=[dict(role='user', content='Echo an integer')], tools=TOOLS,
                    max_tokens=96, **options)

    def test_named_and_required_calls_with_real_mock_generation(self):
        for choice in ('required', dict(type='function', function=dict(name='label'))):
            status, result = self.post(self.body(tool_choice=choice))
            self.assertEqual(status, 200, result)
            row = result['choices'][0]
            self.assertEqual(row['finish_reason'], 'tool_calls')
            self.assertIsNone(row['message']['content'])
            call = row['message']['tool_calls'][0]
            self.assertTrue(call['id'].startswith('call_'))
            name = call['function']['name']
            if isinstance(choice, dict):
                self.assertEqual(name, 'label')
            self.assertTrue(conforms(json.loads(call['function']['arguments']), ToolPlan(TOOLS).schemas[name]))

    def test_forced_streaming_deltas_assemble_with_incremental_arguments(self):
        status, rows = self.post(self.body(tool_choice=dict(type='function', function=dict(name='echo')),
            stream_options=dict(include_usage=True)), True)
        self.assertEqual(status, 200, rows)
        choices = [choice for row in rows for choice in row['choices']]
        calls = assemble([choice['delta'] for choice in choices])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]['function']['name'], 'echo')
        self.assertIs(type(json.loads(calls[0]['function']['arguments'])['x']), int)
        pieces = [delta['function']['arguments'] for choice in choices for delta in choice['delta'].get('tool_calls', [])
                  if delta.get('function', {}).get('arguments')]
        self.assertGreater(len(pieces), 1)
        self.assertEqual(choices[-1]['finish_reason'], 'tool_calls')
        self.assertEqual(rows[-1]['choices'], [])

    def test_auto_none_and_multiturn_tool_response_followup(self):
        scripted = '<tool_call>{"name":"echo","arguments":{"x":3}}</tool_call>'
        def generate(request):
            request.finish_reason = 'stop'
            yield from scripted.encode()
        with patch.object(self.engine, 'generate_stream', side_effect=generate):
            status, result = self.post(self.body(tool_choice='auto'))
            self.assertEqual(status, 200, result)
            call = result['choices'][0]['message']['tool_calls'][0]
            status, plain = self.post(self.body(tool_choice='none'))
            self.assertEqual(status, 200, plain)
            self.assertNotIn('tool_calls', plain['choices'][0]['message'])
            status, rows = self.post(self.body(tool_choice='auto'), True)
            self.assertEqual(status, 200, rows)
            streamed = assemble([choice['delta'] for row in rows for choice in row['choices']])
            self.assertEqual(len(streamed), 1)
            self.assertEqual(json.loads(streamed[0]['function']['arguments']), {'x': 3})
        history = self.body()['messages'] + [result['choices'][0]['message'],
            dict(role='tool', tool_call_id=call['id'], content='3'), dict(role='user', content='What was the result?')]
        def followup(request):
            prompt = self.engine.tokenizer.decode(request.input_ids[0])
            self.assertIn('<tool_response>3</tool_response>', prompt)
            self.assertIn('"arguments":{"x":3}', prompt)
            request.finish_reason = 'stop'
            yield from b'The result was 3.'
        body = self.body(tool_choice='auto')
        body['messages'] = history
        with patch.object(self.engine, 'generate_stream', side_effect=followup):
            status, result = self.post(body)
            self.assertEqual(status, 200, result)
            self.assertEqual(result['choices'][0]['message']['content'], 'The result was 3.')

    def test_invalid_schema_choice_and_tool_response_are_rejected(self):
        bad = dict(type='function', function=dict(name='bad', parameters=dict(type='object', properties={'x': {'pattern': 'x'}})))
        for update in (dict(tools=[bad]), dict(tool_choice='unknown'), dict(tool_choice=dict(type='function', function=dict(name='unknown'))),
                       dict(messages=[dict(role='tool', content='x', tool_call_id='unknown')]),
                       dict(messages=[dict(role='tool', content='x', tool_call_id=[])])):
            body = self.body()
            body.update(update)
            self.assertEqual(self.post(body)[0], 400)

    def test_speculative_http_controls_and_tool_schema(self):
        body = self.body(tool_choice='required', speculative_lookup=True, speculative_k=4)
        status, result = self.post(body)
        self.assertEqual(status, 200, result)
        self.assertEqual(result['choices'][0]['finish_reason'], 'tool_calls')
        self.assertGreater(self.engine.speculative_stats['target_steps'], 0)
        nested = self.body(tool_choice='required', extra_body=dict(speculative_lookup=True, speculative_k=2))
        self.assertEqual(self.post(nested)[0], 200)
        for options in (dict(speculative_lookup='true'), dict(speculative_k=0)):
            body.update(options)
            self.assertEqual(self.post(body)[0], 400)


@unittest.skipUnless(torch.cuda.is_available() and os.getenv('MOE2COUNCIL_TEST_NATIVE') == '1'
                     and os.getenv('MOE2COUNCIL_TEST_REAL_WEIGHTS') == '1', 'Cached real-weight native CUDA opt-in')
class RealToolCallingTest(unittest.TestCase):
    def test_real_qwen_tool_json_sse_and_zero_drift(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from benchmarks.benchmark_streaming_sessions import memory, drift
        torch.set_num_threads(1)
        root = Path(__file__).resolve().parents[1]
        model_id = 'Qwen/Qwen2.5-1.5B-Instruct'
        tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=root / '.model-cache/hub', local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir=root / '.model-cache/hub',
            local_files_only=True, torch_dtype=torch.float16, device_map='cuda', attn_implementation='sdpa').eval()
        engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(device='cuda', backend='native', capacity=512,
            regions=1, rank=4, target_layers=(-2, -1), trigger_mode='always'))
        helper = ToolHTTPTest()
        helper.engine = engine
        helper.server = CouncilHTTPServer(('127.0.0.1', 0), engine, model_id='tools')
        thread = Thread(target=helper.server.serve_forever, kwargs=dict(poll_interval=.01))
        thread.start()
        slot = None
        try:
            body = helper.body(tool_choice=dict(type='function', function=dict(name='echo')))
            body['messages'] = [dict(role='user', content='Call echo with x=3.')]
            body['max_tokens'] = 64
            def cycle():
                for stream in (False, True):
                    status, result = helper.post(body, stream)
                    self.assertEqual(status, 200, result)
                    if stream:
                        choices = [choice for row in result for choice in row['choices']]
                        calls = assemble([choice['delta'] for choice in choices])
                        self.assertEqual(choices[-1]['finish_reason'], 'tool_calls')
                    else:
                        calls = result['choices'][0]['message']['tool_calls']
                        self.assertEqual(result['choices'][0]['finish_reason'], 'tool_calls')
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0]['function']['name'], 'echo')
                    self.assertEqual(json.loads(calls[0]['function']['arguments']), {'x': 3})
                    self.assertTrue(calls[0]['id'].startswith('call_'))
                    self.assertTrue(helper.server.generation_lock.acquire(timeout=30))
                    helper.server.generation_lock.release()
            cycle()
            cycle()
            slot = engine.session_cache.slots[0]
            with engine.compute_stream_context():
                pointers, graph = slot.pointers(), id(slot._intent_decode_graph[0])
            before = memory()
            for _ in range(2):
                cycle()
                self.assertEqual(drift(before, memory()), dict(allocated=0, reserved=0, device_used=0))
                with engine.compute_stream_context():
                    self.assertEqual(slot.pointers(), pointers)
                    self.assertEqual(id(slot._intent_decode_graph[0]), graph)
            self.assertEqual(len(engine.session_cache.slots), 1)
        finally:
            helper.server.shutdown()
            thread.join(10)
            helper.server.server_close()
            for ring in tuple(engine._ring_pages):
                engine.evict_ring(ring)
            del slot, helper, engine, model
            gc.collect()
            torch.cuda.synchronize()
