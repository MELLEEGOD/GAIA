"""Bounded feedback, publication concurrency, host history and exact rollback."""

import gc
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import time
from tempfile import TemporaryDirectory
from threading import Event
from threading import Thread
import unittest
from unittest.mock import patch

import torch

from examples.serve_council import make_tiny_qwen, MockByteTokenizer
from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest
from moe2council.nrem_updates import effective_norm, factors, MAX_UPDATE_NORM


def wait_job(engine, receipt):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        job = next(row for row in engine.nrem_status()['jobs'] if row['id'] == receipt['id'])
        if job['status'] in ('published', 'failed'):
            return job
        time.sleep(.01)
    raise AssertionError('Feedback job did not finish')


class FeedbackTest(unittest.TestCase):
    device = 'cpu'
    backend = 'torch'
    def setUp(self):
        torch.set_num_threads(1)
        self.engine = self.make_engine(4)

    def make_engine(self, rank):
        return CouncilEngine(make_tiny_qwen(self.device, vocab_size=256), MockByteTokenizer(),
            CouncilEngineConfig(device=self.device, backend=self.backend, capacity=256, regions=1, rank=rank,
                                target_layers=(-2, -1), trigger_mode='always'))

    def cleanup(self, engine):
        engine.close_nrem_updates()
        for sid in tuple(engine._sessions):
            engine.close_session(sid)
        for ring in tuple(engine._ring_pages):
            engine.evict_ring(ring)

    def tearDown(self):
        self.cleanup(self.engine)
        del self.engine
        gc.collect()

    def test_feedback_actual_half_norm_and_exact_rollback_ranks(self):
        for rank in (1, 4, 8, 16):
            engine = self.engine if rank == 4 else self.make_engine(rank)
            try:
                baseline = engine.adapter_history.get(0)['id']
                original = engine.adapter_history.get(0)['payload'].clone()
                result = wait_job(engine, engine.submit_feedback('Echo blue sky', 'The sky is blue', 0))
                self.assertEqual(result['status'], 'published', result)
                self.assertLess(result['surrogate_loss_after'], result['surrogate_loss_before'])
                actual = factors(engine.adapter_history.get(0)['payload'], engine._adapter_layouts, rank)
                norm = sum(effective_norm(row['a'], row['b']) ** 2 for row in actual) ** .5
                self.assertGreater(norm, 0)
                self.assertLessEqual(norm, MAX_UPDATE_NORM)
                self.assertAlmostEqual(norm, result['effective_delta_norm'], places=7)
                old_weights = [row['b'].double() @ row['a'].double() for row in actual]
                second = wait_job(engine, engine.submit_feedback('Echo blue sky', 'The sky is clear', 0))
                self.assertEqual(second['status'], 'published', second)
                updated = factors(engine.adapter_history.get(0)['payload'], engine._adapter_layouts, rank)
                delta = sum(float((row['b'].double() @ row['a'].double() - old).square().sum())
                            for row, old in zip(updated, old_weights)) ** .5
                self.assertLessEqual(delta, MAX_UPDATE_NORM)
                self.assertAlmostEqual(delta, second['effective_delta_norm'], places=7)
                rollback = wait_job(engine, engine.submit_rollback(0, baseline))
                self.assertEqual(rollback['status'], 'published', rollback)
                restored = engine.adapter_history.get(0)['payload']
                for layout in engine._adapter_layouts.values():
                    offset, end = layout['offset'], layout['offset'] + layout['numel'] - 1
                    self.assertTrue(torch.equal(original[offset:end], restored[offset:end]))
                self.assertGreater(rollback['version'], result['version'])
            finally:
                if engine is not self.engine:
                    self.cleanup(engine)
                    del engine
                    gc.collect()

    def test_full_depth_rank_sixteen_feedback_and_exact_restore(self):
        from tests.test_adapter_bundles import full_depth_qwen
        from examples.serve_council import MockTokenizer
        engine = CouncilEngine(full_depth_qwen(self.device), MockTokenizer(), CouncilEngineConfig(
            device=self.device, backend=self.backend, capacity=32, regions=1, rank=16,
            target_layers=tuple(range(28)), trigger_mode='always'))

        def logits():
            try:
                engine.generate(GenerationRequest(input_ids=torch.tensor([[1, 2]]), max_new_tokens=2, session_id='depth'))
                with engine.compute_stream_context():
                    return engine._sessions['depth']['kernel'].last_decode_logits.cpu().clone()
            finally:
                engine.close_session('depth')

        try:
            baseline = engine.adapter_history.get(0)['id']
            original = logits()
            update = wait_job(engine, engine.submit_feedback('Echo blue sky', 'The sky is blue', 0))
            self.assertEqual(update['status'], 'published', update)
            self.assertLessEqual(update['effective_delta_norm'], MAX_UPDATE_NORM)
            self.assertGreater(float((logits().float() - original.float()).norm()), 0)
            rollback = wait_job(engine, engine.submit_rollback(0, baseline))
            self.assertEqual(rollback['status'], 'published', rollback)
            torch.testing.assert_close(logits(), original, rtol=0, atol=0)
        finally:
            self.cleanup(engine)

    def test_manual_history_is_bounded_and_eviction_invalidates_ids(self):
        engine = self.engine
        initial = engine.adapter_history.get(0)['id']
        payload = factors(engine.adapter_history.get(0)['payload'], engine._adapter_layouts, 4)
        for _ in range(12):
            engine.patch_bundle(0, payload, wait=True)
        history = engine.nrem_status()['history']
        self.assertEqual(len(history['versions']), 8)
        self.assertLessEqual(history['bytes'], history['max_bytes'])
        with self.assertRaises(ValueError):
            engine.submit_rollback(0, initial)
        engine.evict_ring(0)
        self.assertFalse(engine.nrem_status()['history']['versions'])
        engine.acquire_ring(0)
        self.assertGreater(engine.adapter_history.get(0)['id'], initial)

    def test_feedback_after_global_history_eviction_uses_live_weights(self):
        engine = self.engine
        initial = engine.adapter_history.get(0)['id']
        # Model the same eviction the 32 MiB global cap causes with four 9 MiB rings.
        engine.adapter_history.drop(0)
        with self.assertRaises(ValueError):
            engine.submit_rollback(0, initial)
        result = wait_job(engine, engine.submit_feedback('hello', 'world', 0))
        self.assertEqual(result['status'], 'published', result)
        self.assertGreater(result['effective_delta_norm'], 0)
        self.assertLessEqual(result['effective_delta_norm'], MAX_UPDATE_NORM)

    def test_zero_a_nonzero_b_uses_effective_matrix_bound(self):
        engine = self.engine
        patches = [dict(row, b=torch.full_like(row['b'], .5)) for row in
                   factors(engine.adapter_history.get(0)['payload'], engine._adapter_layouts, 4)]
        engine.patch_bundle(0, patches, wait=True)
        result = wait_job(engine, engine.submit_feedback('hello', 'world', 0))
        self.assertEqual(result['status'], 'published', result)
        current = factors(engine.adapter_history.get(0)['payload'], engine._adapter_layouts, 4)
        norm = sum(effective_norm(row['a'], row['b']) ** 2 for row in current) ** .5
        self.assertGreater(norm, 0)
        self.assertLessEqual(norm, MAX_UPDATE_NORM)

    def test_stale_training_rejects_before_any_layer_mutation(self):
        import moe2council.nrem_updates as updates
        entered, release = Event(), Event()
        original = updates.learn_update
        def delayed(*args):
            entered.set()
            if not release.wait(10):
                raise RuntimeError('Timed out waiting for test release')
            return original(*args)
        engine = self.engine
        with patch.object(updates, 'learn_update', side_effect=delayed):
            receipt = engine.submit_feedback('hello', 'world', 0)
            self.assertTrue(entered.wait(10))
            patches = factors(engine.adapter_history.get(0)['payload'], engine._adapter_layouts, 4)
            engine.patch_bundle(0, patches, wait=True)
            expected = engine._ring_pages[0].clone()
            release.set()
            result = wait_job(engine, receipt)
        self.assertEqual(result['status'], 'failed', result)
        self.assertIn('state changed', result['error'])
        self.assertTrue(torch.equal(engine._ring_pages[0], expected))

    def test_queue_bounds_and_invalid_feedback(self):
        initial = self.engine.adapter_history.get(0)['id']
        self.engine.config.scaling = 0
        try:
            with self.assertRaises(ValueError):
                self.engine.submit_feedback('hello', 'world', 0)
            self.assertEqual(wait_job(self.engine, self.engine.submit_rollback(0, initial))['status'], 'published')
        finally:
            self.engine.config.scaling = 1.
        for values in (('', 'x', 0), ('x', 'x', True), ('x', 'x', 999), ('x' * 4097, 'x', 0)):
            with self.assertRaises(ValueError):
                self.engine.submit_feedback(*values)
        entered, release = Event(), Event()
        import moe2council.nrem_updates as updates
        original = updates.learn_update
        def delayed(*args):
            entered.set()
            release.wait(10)
            return original(*args)
        with patch.object(updates, 'learn_update', side_effect=delayed):
            receipts = [self.engine.submit_feedback('hello', 'world', 0)]
            self.assertTrue(entered.wait(10))
            receipts.extend(self.engine.submit_feedback('hello', 'world', 0) for _ in range(7))
            with self.assertRaises(BufferError):
                self.engine.submit_feedback('hello', 'world', 0)
            release.set()
            for receipt in receipts:
                self.assertEqual(wait_job(self.engine, receipt)['status'], 'published')

    def test_checkpoint_replaces_history_and_rejects_inflight_training(self):
        import moe2council.nrem_updates as updates
        entered, release = Event(), Event()
        original = updates.learn_update
        def delayed(*args):
            entered.set()
            release.wait(10)
            return original(*args)
        engine = self.engine
        initial = engine.adapter_history.get(0)['id']
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'feedback.council'
            engine.save_checkpoint(path)
            with patch.object(updates, 'learn_update', side_effect=delayed):
                receipt = engine.submit_feedback('hello', 'world', 0)
                self.assertTrue(entered.wait(10))
                engine.load_checkpoint(path)
                release.set()
                result = wait_job(engine, receipt)
            self.assertEqual(result['status'], 'failed', result)
        with self.assertRaises(ValueError):
            engine.submit_rollback(0, initial)

    def test_localhost_feedback_rollback_status_and_validation(self):
        from moe2council.http_server import CouncilHTTPServer
        server = CouncilHTTPServer(('127.0.0.1', 0), self.engine)
        thread = Thread(target=server.serve_forever, kwargs=dict(poll_interval=.01))
        thread.start()
        def post(path, body):
            connection = HTTPConnection(*server.server_address, timeout=30)
            try:
                connection.request('POST', path, json.dumps(body), {'Content-Type': 'application/json'})
                response = connection.getresponse()
                return response.status, json.loads(response.read())
            finally:
                connection.close()
        try:
            initial = self.engine.adapter_history.get(0)['id']
            status, receipt = post('/v1/council/nrem/feedback', dict(prompt='hello', target_text='world', ring_id=0))
            self.assertEqual(status, 202, receipt)
            self.assertEqual(wait_job(self.engine, receipt)['status'], 'published')
            status, receipt = post('/v1/council/nrem/rollback', dict(ring_id=0, version=initial))
            self.assertEqual(status, 202, receipt)
            self.assertEqual(wait_job(self.engine, receipt)['status'], 'published')
            self.assertIn('history', server.status()['nrem'])
            for path, body in (('/feedback', dict(prompt='', target_text='x', ring_id=0)),
                               ('/rollback', dict(ring_id=0, version=True))):
                self.assertEqual(post('/v1/council/nrem' + path, body)[0], 400)
        finally:
            server.shutdown()
            thread.join(10)
            server.server_close()
        restarted = wait_job(self.engine, self.engine.submit_feedback('hello', 'world', 0))
        self.assertEqual(restarted['status'], 'published', restarted)


@unittest.skipUnless(torch.cuda.is_available() and os.getenv('MOE2COUNCIL_TEST_NATIVE') == '1', 'Native CUDA opt-in')
class NativeFeedbackTest(FeedbackTest):
    device = 'cuda'
    backend = 'native'

    @torch.inference_mode()
    def check_logits(self, engine, ids):
        from benchmarks.benchmark_streaming_sessions import memory, drift
        def probe():
            result = engine.generate(GenerationRequest(input_ids=ids, max_new_tokens=4, session_id='probe'))
            kernel = engine._sessions['probe']['kernel']
            with engine.compute_stream_context():
                logits = kernel.last_decode_logits.cpu().clone()
                identity = (kernel.pointers(), id(kernel._intent_decode_graph[0]))
            engine.close_session('probe')
            return logits, result.tokens, identity
        def cycle():
            baseline = engine.adapter_history.get(0)['id']
            before, tokens, identity = probe()
            update = wait_job(engine, engine.submit_feedback('The sky is blue', 'A bright blue sky', 0))
            self.assertEqual(update['status'], 'published', update)
            changed, _, current_identity = probe()
            self.assertEqual(identity, current_identity)
            self.assertGreater(float((before.float() - changed.float()).norm()), 0)
            rollback = wait_job(engine, engine.submit_rollback(0, baseline))
            self.assertEqual(rollback['status'], 'published', rollback)
            restored, actual_tokens, current_identity = probe()
            self.assertEqual(identity, current_identity)
            self.assertTrue(torch.equal(restored, before))
            self.assertEqual(actual_tokens, tokens)
            return dict(update=update, rollback=rollback, logits_delta_l2=float((before.float() - changed.float()).norm()))
        cycle()
        cycle()
        before = memory()
        for _ in range(2):
            result = cycle()
            self.assertEqual(drift(before, memory()), dict(allocated=0, reserved=0, device_used=0))
        print('NREM_FEEDBACK', json.dumps(result), flush=True)

    def test_feedback_changed_and_exact_restored_logits_zero_drift(self):
        self.check_logits(self.engine, torch.tensor([[65, 66, 67]]))

    def test_live_feedback_invalidates_unconsumed_lookup_rows(self):
        engine = self.engine
        request = GenerationRequest(input_ids=torch.tensor([[1] * 16]), max_new_tokens=24,
            speculative_lookup=True, session_id='live', logit_bias={1: 100})
        stream = engine.generate_stream(request)
        try:
            self.assertEqual([next(stream), next(stream)], [1, 1])
            result = wait_job(engine, engine.submit_feedback('hello', 'world', 0))
            self.assertEqual(result['status'], 'published', result)
            self.assertEqual(next(stream), 1)
            kernel = engine._sessions['live']['kernel']
            with engine.compute_stream_context(), torch.inference_mode():
                actual = kernel.last_decode_logits.cpu().clone()
                kernel._graph_input.fill_(1)
                kernel._graph_pos.fill_(17)
                for adapter, target in zip(kernel.adapters, kernel._intent_decode_pages):
                    target.copy_(engine._ring_pages[0][adapter.offset:adapter.offset + adapter.numel_required])
                kernel._intent_decode_graph[0].replay()
                reference = kernel._intent_decode_logits.cpu().clone()
            torch.testing.assert_close(actual, reference, rtol=.002, atol=.002)
        finally:
            stream.close()
        self.assertEqual(engine._sessions['live']['kernel'].cache.get_seq_length(), 18)


@unittest.skipUnless(torch.cuda.is_available() and os.getenv('MOE2COUNCIL_TEST_NATIVE') == '1'
                     and os.getenv('MOE2COUNCIL_TEST_REAL_WEIGHTS') == '1', 'Cached real-weight native opt-in')
class RealFeedbackTest(unittest.TestCase):
    def test_real_rank_four_feedback_and_exact_rollback_zero_drift(self):
        self.check_feedback(4, (-2, -1))

    def test_real_full_depth_rank_sixteen_feedback_and_rollback(self):
        self.check_feedback(16, tuple(range(28)))

    def check_feedback(self, rank, layers):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(1)
        cache = Path(__file__).resolve().parents[1] / '.model-cache/hub'
        name = 'Qwen/Qwen2.5-1.5B-Instruct'
        tokenizer = AutoTokenizer.from_pretrained(name, cache_dir=cache, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(name, cache_dir=cache, local_files_only=True,
            torch_dtype=torch.float16, device_map='cuda', attn_implementation='sdpa').eval()
        engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(device='cuda', backend='native',
            capacity=256, regions=1, rank=rank, target_layers=layers, trigger_mode='always'))
        try:
            NativeFeedbackTest().check_logits(engine, tokenizer.encode('The sky is', return_tensors='pt'))
        finally:
            engine.close_nrem_updates()
            for sid in tuple(engine._sessions):
                engine.close_session(sid)
            for ring in tuple(engine._ring_pages):
                engine.evict_ring(ring)
            del engine
            gc.collect()


if __name__ == '__main__':
    unittest.main()
