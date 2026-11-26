"""Target-verified lookup, including rejection and cleanup of private future KV."""

import gc
import json
import os
from pathlib import Path
import statistics
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from examples.serve_council import make_tiny_qwen, MockByteTokenizer
from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest
from moe2council.speculative import lookup_draft, block_limit


class LookupTest(unittest.TestCase):
    device = 'cpu'
    backend = 'torch'

    def setUp(self):
        torch.set_num_threads(1)
        self.engine = CouncilEngine(make_tiny_qwen(self.device, vocab_size=256), MockByteTokenizer(),
            CouncilEngineConfig(device=self.device, backend=self.backend, capacity=256, regions=2, page_size=16,
                                slab_page_bytes=65536, rank=4, target_layers=(-2, -1), trigger_mode='always'))

    def tearDown(self):
        for sid in tuple(self.engine._sessions):
            self.engine.close_session(sid)
        for ring in tuple(self.engine._ring_pages):
            self.engine.evict_ring(ring)
        del self.engine
        gc.collect()

    def test_lookup_prefers_full_continuation_and_validates_options(self):
        self.assertEqual(lookup_draft([1, 2, 3, 4, 5, 6, 1, 2], 4), [3, 4, 5, 6])
        self.assertEqual(lookup_draft([1, 2, 3], 4), [])
        kernel = SimpleNamespace(cache=SimpleNamespace(get_seq_length=lambda: 10), page_size=16,
                                 adapters=[SimpleNamespace(trigger=12, trigger_mode='ge')])
        self.assertEqual(block_limit(kernel, 4), 2)
        kernel.adapters[0].trigger, kernel.adapters[0].trigger_mode = 10, 'exact'
        self.assertEqual(block_limit(kernel, 4), 1)
        for options in (dict(speculative_lookup=1), dict(speculative_k=True), dict(speculative_k=9)):
            with self.assertRaises(ValueError):
                self.engine.generate(GenerationRequest(input_ids=torch.tensor([[1, 2]]), **options))
        self.assertFalse(self.engine._sessions)

    def test_greedy_seeded_sampling_penalties_and_logprobs_match(self):
        ids = torch.tensor([[1] * 16])
        for options in ({}, dict(logit_bias={1: 100}), dict(logit_bias={1: 100}, speculative_k=2),
                dict(logit_bias={1: 100}, speculative_k=8), dict(temperature=.8, top_k=4, seed=41,
                repetition_penalty=1.05, presence_penalty=.2, frequency_penalty=.1, logprobs=True, top_logprobs=3)):
            reference = self.engine.generate(GenerationRequest(input_ids=ids, max_new_tokens=24, **options))
            result = self.engine.generate(GenerationRequest(input_ids=ids, max_new_tokens=24,
                speculative_lookup=True, **options))
            self.assertEqual(reference.tokens, result.tokens)
            if reference.logprobs is not None:
                for left, right in zip(reference.logprobs, result.logprobs):
                    self.assertAlmostEqual(left['logprob'], right['logprob'], delta=.002 if self.device == 'cuda' else .00001)
        self.assertGreater(self.engine.speculative_stats['accepted'], 0)
        self.assertLess(self.engine.speculative_stats['target_steps'], self.engine.speculative_stats['generated'])

    def test_cancel_and_publication_discard_future_rows(self):
        request = GenerationRequest(input_ids=torch.tensor([[1] * 16]), max_new_tokens=24,
            session_id='cancel', speculative_lookup=True, logit_bias={1: 100})
        stream = self.engine.generate_stream(request)
        self.assertEqual(next(stream), 1)
        self.assertEqual(next(stream), 1)
        kernel = self.engine._sessions['cancel']['kernel']
        self.assertGreater(kernel.cache.get_seq_length(), 17)
        # Simulate the revision change made by an atomic publication between SSE deliveries.
        self.engine._weights_revision += 1
        self.assertEqual(next(stream), 1)
        stream.close()
        self.assertEqual(kernel.cache.get_seq_length(), 18)
        for layer in range(len(kernel.cache.keys)):
            self.assertFalse(kernel.cache.bank_view(layer, 0)[:, 18:].any())
        self.assertEqual(len(self.engine._sessions['cancel']['token_history']), 18)
        following = self.engine.generate(GenerationRequest(input_ids=torch.tensor([[1, 2]]), max_new_tokens=4,
            session_id='cancel', speculative_lookup=True))
        full = self.engine.generate(GenerationRequest(input_ids=torch.tensor([[1] * 19 + [2]]), max_new_tokens=4))
        self.assertEqual(following.tokens, full.tokens)

    def test_eos_and_schema_end_leave_no_future_kv(self):
        fmt = dict(type='json_schema', json_schema=dict(name='ok', strict=True,
            schema=dict(type='object', properties={'x': dict(type='integer', enum=[1])},
                        required=['x'], additionalProperties=False)))
        result = self.engine.generate(GenerationRequest(input_ids=torch.tensor([[1] * 16]), max_new_tokens=32,
            speculative_lookup=True, response_format=fmt))
        self.assertEqual(json.loads(result.text), {'x': 1})
        request = GenerationRequest(input_ids=torch.tensor([[1] * 16]), max_new_tokens=24,
            session_id='eos', speculative_lookup=True, logit_bias={1: 100}, eos_token_ids=[1])
        self.assertEqual(self.engine.generate(request).tokens, [1])
        self.assertEqual(self.engine._sessions['eos']['kernel'].cache.get_seq_length(), 16)

    def test_seeded_target_draws_with_accepted_and_rejected_drafts(self):
        for seed in (7, 42, 101):
            options = dict(input_ids=torch.tensor([[1, 2] * 8]), max_new_tokens=48,
                           temperature=1., top_k=2, logit_bias={1: 10, 2: 10}, seed=seed)
            expected = self.engine.generate(GenerationRequest(**options)).tokens
            actual = self.engine.generate(GenerationRequest(**options, speculative_lookup=True)).tokens
            self.assertEqual(actual, expected)
        stats = self.engine.speculative_stats
        self.assertGreater(stats['accepted'], 0)
        self.assertGreater(stats['drafted'], stats['accepted'])

    def test_failed_forward_clears_partially_written_layers(self):
        options = dict(input_ids=torch.tensor([[1] * 16]), max_new_tokens=4, speculative_lookup=True)
        self.engine.generate(GenerationRequest(**options))
        layer = self.engine.model.model.layers[1]
        with patch.object(layer, 'forward', side_effect=RuntimeError('injected target failure')):
            with self.assertRaisesRegex(RuntimeError, 'injected target failure'):
                self.engine.generate(GenerationRequest(**options, session_id='broken'))
        kernel = self.engine._sessions['broken']['kernel']
        self.assertEqual(set(kernel.cache.lengths), {0})
        with self.engine.compute_stream_context():
            for index in range(len(kernel.cache.keys)):
                self.assertFalse(kernel.cache.bank_view(index, 0).any())


@unittest.skipUnless(torch.cuda.is_available() and os.getenv('MOE2COUNCIL_TEST_NATIVE') == '1', 'Native CUDA opt-in')
class NativeLookupTest(LookupTest):
    device = 'cuda'
    backend = 'native'

    def test_warmed_speculation_and_cancellation_have_exact_zero_drift(self):
        from benchmarks.benchmark_streaming_sessions import memory, drift
        def cycle():
            options = dict(input_ids=torch.tensor([[1] * 16]), max_new_tokens=24,
                           logit_bias={1: 100}, speculative_lookup=True, session_id='cycle')
            result = self.engine.generate(GenerationRequest(**options))
            kernel = self.engine._sessions['cycle']['kernel']
            with self.engine.compute_stream_context():
                graph, pointers = id(kernel._intent_decode_graph[0]), kernel.pointers()
            self.engine.close_session('cycle')
            stream = self.engine.generate_stream(GenerationRequest(**options))
            next(stream)
            next(stream)
            stream.close()
            self.engine.close_session('cycle')
            return result.tokens, graph, pointers
        expected = cycle()
        self.assertEqual(cycle(), expected)
        before = memory()
        for _ in range(2):
            self.assertEqual(cycle(), expected)
            self.assertEqual(drift(before, memory()), dict(allocated=0, reserved=0, device_used=0))


@unittest.skipUnless(torch.cuda.is_available() and os.getenv('MOE2COUNCIL_TEST_NATIVE') == '1'
                     and os.getenv('MOE2COUNCIL_TEST_REAL_WEIGHTS') == '1', 'Cached real-weight native opt-in')
class RealLookupTest(unittest.TestCase):
    def test_real_copy_speedup_parity_graphs_and_zero_drift(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from benchmarks.benchmark_streaming_sessions import memory, drift
        torch.set_num_threads(1)
        cache = Path(__file__).resolve().parents[1] / '.model-cache/hub'
        name = 'Qwen/Qwen2.5-1.5B-Instruct'
        tokenizer = AutoTokenizer.from_pretrained(name, cache_dir=cache, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(name, cache_dir=cache, local_files_only=True,
            torch_dtype=torch.float16, device_map='cuda', attn_implementation='sdpa').eval()
        engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(device='cuda', backend='native',
            capacity=512, regions=1, rank=4, target_layers=(-2, -1), trigger_mode='always'))
        torch.cuda.reset_peak_memory_stats()
        prompts = [
            'Copy the following text exactly, without adding anything:\n' + 'alpha beta gamma delta epsilon zeta eta theta\n' * 20,
            'Copy this Python source verbatim. Preserve every repeated line. Do not shorten, explain, or add markdown:\n' +
            "print('hello world')\n" * 40,
        ]
        inputs = [tokenizer.apply_chat_template([dict(role='user', content=p)], add_generation_prompt=True,
                    return_tensors='pt') for p in prompts]
        records, expected = [], {}
        def run(index, enabled):
            stats_before = dict(engine.speculative_stats)
            started = time.perf_counter()
            result = engine.generate(GenerationRequest(input_ids=inputs[index], max_new_tokens=96,
                speculative_lookup=enabled, session_id='copy'))
            elapsed = time.perf_counter() - started
            slot = engine._sessions['copy']['kernel']
            with engine.compute_stream_context():
                identity = (slot.pointers(), id(slot._intent_decode_graph[0]))
            engine.close_session('copy')
            if index in expected:
                self.assertEqual(result.tokens, expected[index])
            else:
                expected[index] = result.tokens
                print('COPY_CONTROL', index, tokenizer.decode(result.tokens), flush=True)
            return dict(prompt=index, speculative=enabled, seconds=elapsed, tok_s=96 / elapsed,
                counters={k: engine.speculative_stats[k] - stats_before[k] for k in stats_before}), identity
        try:
            identity = None
            for _ in range(2):
                for index in range(2):
                    for enabled in (False, True):
                        _, identity = run(index, enabled)
            before = memory()
            for order in ((False, True), (True, False)):
                for index in range(2):
                    for enabled in order:
                        record, actual_identity = run(index, enabled)
                        records.append(record)
                        self.assertEqual(actual_identity, identity)
                        self.assertEqual(drift(before, memory()), dict(allocated=0, reserved=0, device_used=0))
            standard = statistics.median(row['tok_s'] for row in records if not row['speculative'])
            lookup = statistics.median(row['tok_s'] for row in records if row['speculative'])
            owned_peak = torch.cuda.max_memory_reserved() + engine.allocator.pool_bytes
            print('REAL_LOOKUP', json.dumps(dict(records=records, speedup=lookup / standard,
                  tracked_owned_peak_bytes=owned_peak)), flush=True)
            self.assertLessEqual(owned_peak, torch.cuda.get_device_properties('cuda').total_memory)
            self.assertGreater(lookup / standard, 1.05)
        finally:
            for sid in tuple(engine._sessions):
                engine.close_session(sid)
            for ring in tuple(engine._ring_pages):
                engine.evict_ring(ring)
            del engine
            gc.collect()


if __name__ == '__main__':
    unittest.main()
