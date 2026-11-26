"""Multi-prototype routing, held-out confusion, fallback, restart and zero VRAM use."""

import gc
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from core.neural_os_control import IntentMatcher
from examples.serve_council import make_tiny_qwen, MockTokenizer
from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest
from moe2council.text_intents import evaluate_router_confusion, intent_tokens, intent_idf, encode_intent_text
from tests.router_fixtures import SEEDS, HELD_OUT


class SemanticMockTokenizer(MockTokenizer):
    """Four orthogonal semantic token clusters; an explicit embedding test double."""
    def encode(self, text, return_tensors=None):
        import re
        vocabulary = {word: ring + 1 for ring, texts in SEEDS.items() for text in texts for word in text.lower().split()}
        vocabulary.update(multiply=2, product=2, rolling=2, sixes=2, tables=3, serialize=4,
                          instruments=1, songs=1, destinations=1, vegetable=1)
        tokens = [vocabulary[word] for word in re.findall(r'\w+', text.lower()) if word in vocabulary]
        return torch.tensor([tokens or [5]], dtype=torch.long)


class RouterTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        model = make_tiny_qwen('cpu')
        with torch.no_grad():
            model.get_input_embeddings().weight.zero_()
            model.get_input_embeddings().weight[1:6, :5] = torch.eye(5)
        self.engine = CouncilEngine(model, SemanticMockTokenizer(), CouncilEngineConfig(device='cpu', backend='torch',
            regions=1, min_similarity=.1, min_margin=.01, auto_intent=True))

    def tearDown(self):
        for sid in tuple(self.engine._sessions):
            self.engine.close_session(sid)
        for ring in tuple(self.engine._ring_pages):
            self.engine.evict_ring(ring)

    def register(self):
        self.engine.register_intents([dict(label=str(ring), ring_id=ring, seed_texts=texts) for ring, texts in SEEDS.items()])

    def test_held_out_mock_four_domain_accuracy(self):
        self.register()
        report = evaluate_router_confusion(self.engine, HELD_OUT)
        self.assertGreaterEqual(report['accuracy'], .95, report)
        self.assertEqual(report['total'], 32)

    def test_max_cosine_does_not_average_diverse_modes_or_same_ring_runner_up(self):
        matcher = IntentMatcher()
        matcher.register_prototypes(1, [[1., 0.], [0., 1.]])
        matcher.register_prototype(2, [1., 1.])
        self.assertEqual(matcher.match([1., 0.]), (1, 1.))
        self.assertEqual(matcher.ranked_matches([1., 0.])[0], (1, 1.))
        self.assertEqual(len(matcher.ranked_matches([1., 0.])), 2)
        matcher.register_prototypes(1, [[-1., 0.], [0., -1.]])
        self.assertEqual(matcher.match([1., 0.])[0], 2)
        with torch.no_grad():
            weight = self.engine.model.get_input_embeddings().weight
            weight[2] = -weight[1]
        self.engine.register_intent_text('opposite modes', ['music', 'math'], ring_id=1)
        for seed in ('music', 'math'):
            vector = encode_intent_text(self.engine.model, self.engine.tokenizer, seed)
            self.assertEqual(self.engine.intent_matcher.match(vector), (1, 1.))

    def test_abstention_uses_base_without_allocating_dynamic_rings(self):
        engine = self.engine
        self.assertEqual(engine.intent_matcher.ranked_matches([1., 0., 0.]), [])
        self.assertEqual(engine.match_text_intent([1., 0., 0.]), (0, 0.))
        self.assertTrue(engine.intent_decision([1., 0., 0.])['abstained'])
        engine.register_intent('base', 0, [0., 0., 1.])
        self.assertFalse(engine.intent_decision([0., 0., 1.])['abstained'])
        engine.register_intents([dict(label='one', ring_id=1, prototypes=[[1., 0., 0.], [0., 1., 0.]]),
                                 dict(label='two', ring_id=2, embedding=[.99, .01, 0.])])
        cursor = engine.control_plane._next_dynamic_ring_id
        engine.config.min_margin = .1
        self.assertEqual(engine.match_text_intent([1., 0., 0.])[0], 0)
        self.assertTrue(engine.intent_decision([1., 0., 0.])['abstained'])
        engine.config.min_margin = 0.
        self.assertEqual(engine.match_text_intent([0., 1., 0.])[0], 1)
        self.assertEqual(engine.match_text_intent([0., 0., 1.])[0], 0)
        result = engine.generate(GenerationRequest(input_ids=torch.tensor([[1]]), query_embedding=[0., 0., 1.], max_new_tokens=1))
        self.assertEqual(result.routed_ring, 0)
        self.assertFalse(result.is_new_ring)
        self.assertEqual(engine.control_plane._next_dynamic_ring_id, cursor)

    def test_checkpoint_preserves_subprototypes_idf_and_abstention(self):
        self.register()
        before = evaluate_router_confusion(self.engine, HELD_OUT)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'router.json'
            self.engine.save_checkpoint(path)
            self.engine.intent_matcher.register_prototype(1, [0.] * 16)
            self.engine.config.min_margin = 1.
            self.engine.load_checkpoint(path)
        self.assertEqual(evaluate_router_confusion(self.engine, HELD_OUT), before)
        self.assertEqual(len(self.engine.list_intents()[0]['prototypes']), 4)

    def test_filtering_and_idf_downweight_common_tokens(self):
        tokenizer = MockTokenizer()
        self.assertEqual(intent_tokens(tokenizer, 'Please, the tok_1 and tok_2!'), [1, 2])
        weights = intent_idf(tokenizer, ['tok_1 tok_2', 'tok_1 tok_3', 'tok_1 tok_4'])
        self.assertGreater(weights[2], weights[1])

    def test_class_specific_idf_preserves_repeated_domain_cues(self):
        tokenizer = MockTokenizer()
        texts = ['tok_1 tok_2', 'tok_1 tok_2', 'tok_1 tok_3', 'tok_1 tok_3']
        ordinary = intent_idf(tokenizer, texts)
        weighted = intent_idf(tokenizer, texts, ['code', 'code', 'math', 'math'])
        self.assertGreater(weighted[2] / ordinary[2], weighted[1] / ordinary[1])
        with self.assertRaises(ValueError):
            intent_idf(tokenizer, texts, ['code'])

    def test_http_subprototypes_and_invalid_final_entry(self):
        import json
        from http.client import HTTPConnection
        from threading import Thread
        from moe2council.http_server import CouncilHTTPServer
        server = CouncilHTTPServer(('127.0.0.1', 0), self.engine)
        thread = Thread(target=server.serve_forever, kwargs=dict(poll_interval=.01), daemon=True)
        thread.start()
        connection = HTTPConnection(*server.server_address, timeout=20)
        try:
            connection.request('POST', '/v1/council/intents', json.dumps(dict(label='modes', ring_id=1,
                prototypes=[[1., 0.], [0., 1.]])), {'Content-Type': 'application/json'})
            response = connection.getresponse()
            self.assertEqual(response.status, 201, response.read())
            self.assertEqual(len(self.engine.list_intents()[0]['prototypes']), 2)
            before = self.engine.list_intents()
            connection.request('POST', '/v1/council/intents', json.dumps(dict(intents=[
                dict(label='new', ring_id=2, prototypes=[[1., 0.]]),
                dict(label='bad', ring_id=3, prototypes=['12'])])), {'Content-Type': 'application/json'})
            response = connection.getresponse()
            self.assertEqual(response.status, 400, response.read())
            self.assertEqual(self.engine.list_intents(), before)
        finally:
            connection.close()
            server.shutdown()
            thread.join(20)
            server.server_close()

    def test_legacy_checkpoint_single_prototype_loads(self):
        from moe2council import checkpoints
        self.register()
        state = checkpoints.snapshot_state(self.engine)
        for row in state['prototypes']:
            row.pop('embeddings')
        for key in ('min_margin', 'min_similarity', 'intent_idf'):
            state['routing'].pop(key)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'old.json'
            checkpoints.write_checkpoint(path, state)
            self.engine.load_checkpoint(path)
        self.assertIsNone(self.engine.config.min_margin)
        self.assertTrue(all(len(values) == 1 for values in self.engine.intent_matcher.subprototype_snapshot().values()))


@unittest.skipUnless(os.getenv('MOE2COUNCIL_TEST_REAL_WEIGHTS') == '1', 'Cached embeddings opt-in')
class RealRouterTest(unittest.TestCase):
    def test_real_cached_embeddings_held_out_four_domains(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        cache = Path(__file__).resolve().parents[1] / '.model-cache/hub'
        name = 'Qwen/Qwen2.5-1.5B-Instruct'
        tokenizer = AutoTokenizer.from_pretrained(name, cache_dir=cache, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(name, cache_dir=cache, local_files_only=True,
            torch_dtype=torch.float16, device_map='cuda' if torch.cuda.is_available() else 'cpu').eval()
        device = str(model.device)
        engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(device=device, backend='torch', regions=1,
            min_similarity=.1, min_margin=.01))
        try:
            engine.register_intents([dict(label=str(ring), ring_id=ring, seed_texts=texts) for ring, texts in SEEDS.items()])
            if model.device.type == 'cuda':
                from benchmarks.benchmark_streaming_sessions import memory, drift
                evaluate_router_confusion(engine, HELD_OUT)
                gc.collect()
                before = memory()
                torch.cuda.reset_peak_memory_stats()
            report = evaluate_router_confusion(engine, HELD_OUT)
            print('ROUTER_CONFUSION', report, flush=True)
            self.assertGreaterEqual(report['accuracy'], .95, report)
            if model.device.type == 'cuda':
                self.assertEqual(torch.cuda.max_memory_allocated(), before['allocated'])
                self.assertEqual(drift(before, memory()), dict(allocated=0, reserved=0, device_used=0))
        finally:
            for ring in tuple(engine._ring_pages):
                engine.evict_ring(ring)


if __name__ == '__main__':
    unittest.main()
