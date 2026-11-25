"""Session swaps preserve real model state while fixed GPU slots remain reusable."""

import gc
import os
from pathlib import Path
import tempfile
import statistics
import time
import unittest

import torch

from examples.serve_council import MockTokenizer
from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest
from tests.test_live_lora_and_nrem import tiny_qwen


class SessionCacheTest(unittest.TestCase):
    device = "cpu"
    backend = "torch"

    def setUp(self):
        torch.set_num_threads(1)
        self.engine = CouncilEngine(tiny_qwen(self.device), MockTokenizer(), CouncilEngineConfig(
            capacity=64, page_size=4, regions=2, device=self.device, backend=self.backend,
            rank=4, target_layers=(-2, -1), trigger_mode="always"))

    def ordered(self, operation):
        with self.engine._patch_lock, self.engine.compute_stream_context(), torch.inference_mode():
            return operation()

    def tearDown(self):
        for sid in tuple(self.engine._sessions):
            self.engine.close_session(sid)
        for ring in tuple(self.engine._ring_pages):
            self.engine.evict_ring(ring)
        del self.engine
        gc.collect()

    def request(self, sid, tokens=(1, 4, 5), **kwargs):
        return self.engine.generate(GenerationRequest(input_ids=torch.tensor([tokens], device=self.device),
            session_id=sid, max_new_tokens=3, **kwargs))

    def state(self, kernel):
        return dict(kv=[kernel.cache.bank_view(layer, kind).cpu().clone()
                        for layer in range(len(kernel.cache.keys)) for kind in (0, 1)],
                    context=kernel.context.storage().cpu().clone(),
                    logits=kernel.last_decode_logits.cpu().clone(), length=kernel.cache.get_seq_length(),
                    handoffs=list(kernel.handoffs), updates=kernel.cache.update_calls,
                    native=kernel.cache._native.state() if kernel.cache._native is not None else None)

    def assert_state(self, expected, actual):
        for a, b in zip(expected.pop("kv"), actual.pop("kv")):
            self.assertTrue(torch.equal(a, b))
        for key in ("context", "logits"):
            self.assertTrue(torch.equal(expected.pop(key), actual.pop(key)), key)
        self.assertEqual(expected, actual)

    def test_three_session_swap_restores_all_state_and_replays_logits(self):
        states = {}
        for sid in ("a", "b", "c"):
            self.request(sid)
            states[sid] = self.ordered(lambda: self.state(self.engine._sessions[sid]["kernel"]))
        manager = self.engine.session_cache
        self.assertEqual(len(manager.slots), 1)
        slot = manager.slots[0]
        pointers = self.ordered(slot.pointers)
        graphs = [id(graph) for graph, _ in slot.decode_graphs] if slot.decode_graphs else []
        for sid in ("a", "b", "c", "a"):
            def check():
                kernel = manager.acquire(sid)
                self.engine._sessions[sid]["kernel"] = kernel
                expected = dict(states[sid], kv=list(states[sid]["kv"]))
                self.assert_state(expected, self.state(kernel))
                if kernel.decode_graphs:
                    # Replay the actual last forward, independently of restored logits.
                    kernel._intent_decode_graph[0].replay()
                    self.assertTrue(torch.equal(kernel._intent_decode_logits.cpu(), states[sid]["logits"]))
                self.assertEqual(kernel.pointers(), pointers)
                self.assertEqual([id(graph) for graph, _ in kernel.decode_graphs] if kernel.decode_graphs else [], graphs)
            self.ordered(check)
        self.assertEqual(manager.reloads, 4)
        self.assertLessEqual(manager.pool.reserved_bytes, self.engine.config.max_host_bytes)
        self.assertEqual(manager.pool.pinned, self.device == "cuda")

    def test_prefix_hits_exact_split_prefill_state_and_invalidates_weights(self):
        first = self.request("a", shared_prefix=(1, 4))
        state = self.ordered(lambda: self.state(self.engine._sessions["a"]["kernel"]))
        second_request = GenerationRequest(input_ids=torch.tensor([[1, 4, 5]], device=self.device),
                                           max_new_tokens=3, session_id="b", shared_prefix=(1, 4))
        second = self.engine.generate(second_request)
        self.assertEqual(first.tokens, second.tokens)
        self.assertEqual(second_request.cached_tokens, 2)
        self.ordered(lambda: self.assert_state(state, self.state(self.engine._sessions["b"]["kernel"])))
        self.assertEqual(self.engine.session_cache.hits, 1)
        base = self.engine.model.model.layers[-1].mlp.down_proj
        self.engine.patch_adapter(0, torch.full((4, base.in_features), .02),
                                  torch.full((base.out_features, 4), .03), version=1, wait=True)
        self.request("c", shared_prefix=(1, 4))
        self.assertEqual(self.engine.session_cache.misses, 2)
        self.engine.patch_adapter(0, torch.full((4, base.in_features), .01),
                                  torch.full((base.out_features, 4), .03), version=1, wait=True)
        self.request("d", shared_prefix=(1, 4))
        self.assertEqual(self.engine.session_cache.misses, 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            self.engine.save_checkpoint(path)
            self.engine.load_checkpoint(path)
        self.request("e", shared_prefix=(1, 4))
        self.assertEqual(self.engine.session_cache.misses, 4)

    def test_caps_evict_oldest_and_require_full_prompt(self):
        self.engine.config.max_offloaded_sessions = 1
        self.request("a")
        self.request("b")
        self.request("c")
        self.assertNotIn("a", self.engine._sessions)
        self.assertEqual(list(self.engine.session_cache.offloaded), ["b"])
        with self.assertRaisesRegex(ValueError, "resend the full prompt"):
            self.request("a")
        self.engine.close_session("a")
        self.request("a")
        self.assertEqual(len(self.engine.session_cache.slots), 1)

    def test_prompt_cache_key_namespaces_and_prioritizes_exact_prefixes(self):
        self.request('a', shared_prefix=(1, 4), prompt_cache_key='tenant-a')
        self.request('b', shared_prefix=(1, 4), prompt_cache_key='tenant-b')
        self.assertEqual(self.engine.session_cache.hits, 0)
        self.request('c', shared_prefix=(1, 4), prompt_cache_key='tenant-a')
        self.assertEqual(self.engine.session_cache.hits, 1)
        self.request('d', shared_prefix=(1, 4))
        manager = self.engine.session_cache
        self.ordered(manager._drop_prefix)
        self.assertTrue(all(key[-1] is not None for key in manager.prefixes))
        with self.assertRaisesRegex(ValueError, 'prompt_cache_key'):
            self.request('bad', prompt_cache_key=[])

    def test_free_slot_reacquires_evicted_base_pages_without_recapture(self):
        self.request("a")
        slot = self.engine._sessions["a"]["kernel"]
        graphs = slot.decode_graphs
        self.engine.close_session("a")
        self.engine.evict_ring(1)
        self.assertNotIn(1, self.engine._ring_pages)
        self.request("b")
        self.assertIn(1, self.engine._ring_pages)
        self.assertIs(self.engine._sessions["b"]["kernel"], slot)
        self.assertIs(slot.decode_graphs, graphs)

    def test_lru_keeps_the_incoming_requests_selected_adapter(self):
        self.engine.config.max_offloaded_sessions = 0
        self.engine.config.max_host_bytes = 0
        self.engine.acquire_ring(2)
        self.engine.intent_matcher.register_prototype(2, [1., 0.])
        base = self.engine.model.model.layers[-1].mlp.down_proj
        self.engine.patch_adapter(2, torch.full((4, base.in_features), .02),
                                  torch.full((base.out_features, 4), .03), version=7, wait=True)
        first = self.request("old", query_embedding=[1., 0.])
        expected = self.ordered(lambda: self.engine._ring_pages[2].cpu().clone())
        logits = self.ordered(lambda: self.engine._sessions["old"]["kernel"].last_decode_logits.cpu().clone())
        second = self.request("new", query_embedding=[1., 0.])
        self.assertNotIn("old", self.engine._sessions)
        self.assertEqual(second.routed_ring, 2)
        self.assertEqual(first.tokens, second.tokens)
        self.assertTrue(self.ordered(lambda: torch.equal(expected, self.engine._ring_pages[2].cpu())))
        self.assertTrue(self.ordered(lambda: torch.equal(logits, self.engine._sessions["new"]["kernel"].last_decode_logits.cpu())))

    def test_no_host_budget_and_bad_prefix_are_safe(self):
        self.engine.config.max_host_bytes = 0
        with self.assertRaisesRegex(ValueError, "proper token prefix"):
            self.request("bad", shared_prefix=(9,))
        self.assertEqual(self.engine.session_cache.slots, [])
        self.request("a", shared_prefix=(1, 4))
        self.request("b", shared_prefix=(1, 4))
        self.assertEqual(self.engine.session_cache.pool.reserved_bytes, 0)
        self.assertNotIn("a", self.engine._sessions)
        self.engine.close_session("b")
        self.assertTrue(self.ordered(lambda: all(torch.count_nonzero(bank.storage()) == 0
                        for bank in (*self.engine.session_cache.slots[0].cache.keys,
                                     *self.engine.session_cache.slots[0].cache.values))))

    def test_full_host_pool_swaps_without_losing_incoming_state(self):
        self.request("a")
        pool = self.engine.session_cache.pool
        # Exactly one data frame plus scratch: exercise the full-pool swap.
        pool.free = pool.free[:1]
        self.engine.config.max_offloaded_sessions = 1
        self.request("b")
        expected = self.engine.session_cache.offloaded["a"]
        self.assertEqual(expected.length, 5)
        self.request("a", tokens=(6,))
        self.assertEqual(self.engine._sessions["a"]["kernel"].cache.get_seq_length(), 8)
        self.assertEqual(list(self.engine.session_cache.offloaded), ["b"])

    def test_trigger_changes_reuse_graph_and_match_eager(self):
        self.engine.config.trigger_mode = "exact"
        base = self.engine.model.model.layers[-1].mlp.down_proj
        self.engine.patch_adapter(0, torch.full((4, base.in_features), .05),
                                  torch.full((base.out_features, 4), .04), wait=True)
        for trigger in (None, 1, 3, None):
            result = self.request("trigger", trigger=trigger)
            kernel = self.engine._sessions["trigger"]["kernel"]
            graphs = kernel.decode_graphs
            self.engine.close_session("trigger")
            def reference():
                from moe2council.generation_kernel import greedy_generate
                ref = self.engine.create_kernel(trigger)
                with ref:
                    return greedy_generate(self.engine.model, torch.tensor([[1, 4, 5]], device=self.device),
                                           kernel=ref, max_new_tokens=3)
            self.assertEqual(result.tokens, self.ordered(reference))
            self.assertIs(kernel.decode_graphs, graphs)


@unittest.skipUnless(torch.cuda.is_available() and os.getenv("MOE2COUNCIL_TEST_NATIVE") == "1", "Native CUDA opt-in")
class NativeSessionCacheTest(SessionCacheTest):
    device = "cuda"
    backend = "native"

    def test_warmed_three_session_cycles_have_exact_zero_drift(self):
        from benchmarks.benchmark_streaming_sessions import memory, drift
        def cycle():
            for sid in ("a", "b", "c", "a", "c", "b"):
                self.request(sid, shared_prefix=(1, 4) if sid not in self.engine._sessions else ())
            for sid in tuple(self.engine._sessions):
                self.engine.close_session(sid)
            manager = self.engine.session_cache
            evictions = manager.evictions
            for index in range(10):
                prefix = (1, index + 2)
                self.engine.close_session(f"lru-{index}")
                self.request(f"lru-{index}", tokens=(*prefix, 5), shared_prefix=prefix)
            self.assertGreater(manager.evictions, evictions)
            self.assertNotIn("lru-0", self.engine._sessions)
            self.assertFalse(any(key[0] == (1, 2) for key in manager.prefixes))
            self.assertLessEqual(len(manager.offloaded), self.engine.config.max_offloaded_sessions)
            self.assertLessEqual(len(manager.prefixes), 8)
            self.assertLessEqual(manager.pool.reserved_bytes, self.engine.config.max_host_bytes)
            request = GenerationRequest(input_ids=torch.tensor([[1, 11, 5]], device=self.device),
                                        max_new_tokens=3, session_id="lru-hit", shared_prefix=(1, 11))
            self.engine.generate(request)
            self.assertEqual(request.cached_tokens, 2)
            for sid in tuple(self.engine._sessions):
                self.engine.close_session(sid)
        cycle()
        before = memory()
        cycle()
        self.assertEqual(drift(before, memory()), dict(allocated=0, reserved=0, device_used=0))


@unittest.skipUnless(torch.cuda.is_available() and os.getenv("MOE2COUNCIL_TEST_NATIVE") == "1"
                     and os.getenv("MOE2COUNCIL_TEST_REAL_WEIGHTS") == "1", "Cached real-weight CUDA opt-in")
class RealSessionCacheTest(unittest.TestCase):
    def test_real_qwen_swaps_prefixes_logits_and_zero_drift(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        cache = Path(__file__).resolve().parents[1] / ".model-cache/hub"
        model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir=cache, local_files_only=True,
            torch_dtype=torch.float16, device_map="cuda", attn_implementation="sdpa").eval()
        helper = NativeSessionCacheTest()
        helper.engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(
            capacity=512, page_size=16, regions=1, device="cuda", backend="native",
            rank=4, target_layers=(-2, -1), trigger_mode="always"))
        try:
            helper.test_three_session_swap_restores_all_state_and_replays_logits()
            for sid in tuple(helper.engine._sessions):
                helper.engine.close_session(sid)
            helper.test_prefix_hits_exact_split_prefill_state_and_invalidates_weights()
            for sid in tuple(helper.engine._sessions):
                helper.engine.close_session(sid)
            helper.test_warmed_three_session_cycles_have_exact_zero_drift()
            from tests.test_http_server import HTTPServerTest
            http = HTTPServerTest()
            http.engine, http.model = helper.engine, model
            http.start_server()
            try:
                http.test_shared_system_prefix_across_three_sessions_and_borrowed_engine_restart()
            finally:
                http.server.shutdown()
                http.thread.join(10)
                http.server.server_close()
            timings = {"miss": [], "hit": []}
            prefix = tuple([1, 4] * 128)
            ids = torch.tensor([list(prefix) + [5]], device="cuda")
            for _ in range(4):
                helper.ordered(lambda: [helper.engine.session_cache._drop_prefix()
                                       for _ in range(len(helper.engine.session_cache.prefixes))])
                for mode in ("miss", "hit"):
                    request = GenerationRequest(input_ids=ids, max_new_tokens=3,
                                                session_id="timing", shared_prefix=prefix)
                    start = time.perf_counter()
                    stream = helper.engine.generate_stream(request)
                    next(stream)
                    timings[mode].append((time.perf_counter() - start) * 1000)
                    list(stream)
                    helper.engine.close_session("timing")
                    self.assertEqual(request.cached_tokens, 256 if mode == "hit" else 0)
            medians = {mode: statistics.median(values) for mode, values in timings.items()}
            print("Qwen 256-token system prefix, warmed slot TTFT ms:", medians, flush=True)
            self.assertLess(medians["hit"], medians["miss"])
        finally:
            helper.tearDown()


if __name__ == "__main__":
    unittest.main()
