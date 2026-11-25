"""Unified serving contracts; native integration requires MOE2COUNCIL_TEST_NATIVE=1."""

import math
from concurrent.futures import ThreadPoolExecutor
import os
from threading import Event
import unittest
from unittest.mock import patch

import torch

from core.wake_sleep import NREMKnowledgeSeedingWorker
from moe2council import (CouncilEngine, CouncilEngineConfig, CouncilServingRuntime,
                        GenerationRequest, GenerationResult, LiveRankOneProjection)
from moe2council.generation_kernel import greedy_generate
from moe2council.native_slab import load_native
from tests.test_live_lora_and_nrem import tiny_qwen


class EngineContracts:
    device = "cpu"
    backend = "torch"
    allocator = None

    def setUp(self):
        self.model = tiny_qwen(self.device)
        self.config = CouncilEngineConfig(capacity=16, page_size=2, regions=2,
                                          backend=self.backend, device=self.device,
                                          max_new_tokens=3, trigger_mode="always")
        self.engine = CouncilEngine(self.model, config=self.config, allocator=self.allocator)
        self.ids = torch.tensor([[1, 4, 5]], device=self.device)
        self.assertEqual(self.engine.backend, self.backend)
        if self.device == "cuda":
            torch.cuda.synchronize()

    @torch.inference_mode()
    def tearDown(self):
        for session_id in tuple(self.engine._sessions):
            self.engine.close_session(session_id)
        if self.device == "cuda":
            torch.cuda.synchronize()
        for ring in tuple(self.engine._ring_pages):
            self.engine.evict_ring(ring)
        del self.engine
        import gc
        gc.collect()

    def ordered(self, operation):
        return self.allocator.run_on_compute_stream(operation) if self.allocator is not None else operation()

    def factors(self, layer=-1, projection="down_proj"):
        base = getattr(self.model.model.layers[layer].mlp, projection)
        return torch.full((base.in_features,), .125), torch.full((base.out_features,), .25)

    @torch.inference_mode()
    def test_exports_and_unpatched_generation_match_qwen(self):
        self.assertIs(CouncilServingRuntime, CouncilEngine)
        expected = greedy_generate(self.model, self.ids, max_new_tokens=3)
        result = self.ordered(lambda: self.engine.generate(GenerationRequest(input_ids=self.ids)))
        self.assertIsInstance(result, GenerationResult)
        self.assertEqual(result.tokens, expected)
        self.assertNotIn("verification_error", result.metrics)
        self.assertTrue(result.metrics["static_storage_stable"])
        self.assertIsNone(self.engine._active_kernel)
        self.assertFalse(self.engine.control_plane._request_active)

    @torch.inference_mode()
    def test_resident_threshold_and_novel_intent_genesis(self):
        self.engine.intent_matcher.register_prototype(0, [1., 0.])
        with patch.object(self.engine, "acquire_ring", wraps=self.engine.acquire_ring) as acquire:
            resident = self.ordered(lambda: self.engine.generate(GenerationRequest(
                input_ids=self.ids, query_embedding=[.85, math.sqrt(1 - .85 ** 2)])))
            self.assertFalse(resident.is_new_ring)
            self.assertEqual(resident.routed_ring, 0)
            self.assertGreaterEqual(resident.intent_similarity, .85)
            acquire.assert_not_called()
            novel = self.ordered(lambda: self.engine.generate(GenerationRequest(
                input_ids=self.ids, query_embedding=[0., 1.], intent_label="novel")))
            self.assertTrue(novel.is_new_ring)
            self.assertGreaterEqual(novel.routed_ring, self.config.regions)
            self.assertLess(novel.intent_similarity, .85)
            acquire.assert_called_once_with(novel.routed_ring)
            self.assertEqual(len(novel.tokens), 3)

    @torch.inference_mode()
    def test_intent_switches_select_slab_each_turn_including_ring_zero(self):
        self.engine.register_intent("zero", 0, [1., 0.])
        self.engine.register_intent("one", 1, [0., 1.])
        self.engine.patch_adapter(0, *self.factors(), wait=True)
        a, b = self.factors()
        self.engine.patch_adapter(1, -a, b, wait=True)
        for streaming in (False, True):
            try:
                for label, ring in (("one", 1), ("zero", 0), (None, None)):
                    request = GenerationRequest(input_ids=self.ids[:, :1], max_new_tokens=2,
                                                session_id="intent", intent_label=label, stream=streaming)
                    result = self.engine.generate(request)
                    if streaming:
                        list(result)
                    kernel = self.engine._sessions["intent"]["kernel"]
                    self.assertEqual(kernel.intent_ring, ring)
                    page_ring = 0 if ring is None else ring
                    self.assertEqual(kernel.adapter.page.data_ptr(), self.engine._ring_pages[page_ring].data_ptr())
                    if ring is not None:
                        self.assertEqual(kernel.active_ring, ring)
                        self.assertEqual(kernel.handoffs[-1]["active_ring"], ring)
                        if ring == 0:
                            self.assertEqual(kernel.handoffs[-1]["previous_ring"], 1)
                        if not streaming:
                            self.assertEqual(result.routed_ring, ring)
                            self.assertEqual(result.active_ring, ring)
                del kernel
            finally:
                self.engine.close_session("intent")

    @torch.inference_mode()
    def test_unknown_intent_label_leaves_session_and_hooks_untouched(self):
        for streaming in (False, True):
            with self.assertRaisesRegex(ValueError, "Unknown intent"):
                result = self.engine.generate(GenerationRequest(
                    input_ids=self.ids, intent_label="missing", stream=streaming))
                if streaming:
                    list(result)
            self.assertEqual(self.engine._sessions, {})
            self.assertFalse(self.engine.control_plane._request_active)
            self.assertFalse(self.engine._generation_lock.locked())

    @torch.inference_mode()
    def test_intent_projection_matches_direct_eager_reference(self):
        self.engine.register_intent("one", 1, [0., 1.])
        self.engine.patch_adapter(1, *self.factors(), wait=True)
        original = self.model.model.layers[-1].mlp.down_proj
        reference = LiveRankOneProjection(original, self.engine._ring_pages[1], trigger_mode="always")
        self.model.model.layers[-1].mlp.down_proj = reference
        try:
            expected = greedy_generate(self.model, self.ids, max_new_tokens=3)
        finally:
            self.model.model.layers[-1].mlp.down_proj = original
        actual = self.ordered(lambda: self.engine.generate(GenerationRequest(
            input_ids=self.ids, intent_label="one")))
        self.assertEqual(actual.tokens, expected)
        self.assertEqual(actual.metrics["routing_policy"], "intent_selection")

    @torch.inference_mode()
    def test_patch_marker_rollback_and_ring_isolation(self):
        neighbor = self.ordered(lambda: self.engine._ring_pages[1].clone())
        self.engine.patch_adapter(0, *self.factors(), version=7, wait=True)
        self.assertEqual(self.ordered(lambda: self.engine.get_marker(0)), 7)
        torch.testing.assert_close(self.ordered(lambda: self.engine._ring_pages[1].clone()), neighbor)
        self.engine.rollback_adapter(0, wait=True)
        self.assertEqual(self.ordered(lambda: self.engine.get_marker(0)), 0)
        layout = self.engine._adapter_layouts[(-1, "down_proj")]
        self.assertEqual(self.ordered(lambda: self.engine._ring_pages[0][:layout["numel"]].count_nonzero().item()), 0)

    @torch.inference_mode()
    def test_automatic_versions_advance(self):
        for expected in (1, 2, 3):
            self.engine.patch_adapter(0, *self.factors(), wait=True)
            self.assertEqual(self.ordered(lambda: self.engine.get_marker(0)), expected)

    @torch.inference_mode()
    def test_recycling_clears_factors_and_marker(self):
        self.engine.patch_adapter(0, *self.factors(), version=9, wait=True)
        old_page = self.engine._ring_pages[0]
        self.ordered(lambda: self.engine.recycle_ring(0))
        self.assertEqual(self.ordered(lambda: old_page[:49].count_nonzero().item()), 0)
        self.assertEqual(self.ordered(lambda: self.engine._ring_pages[0][:49].count_nonzero().item()), 0)
        self.assertEqual(self.ordered(lambda: self.engine.get_marker(0)), 0)
        if self.allocator is not None:
            entry = self.engine.control_plane.slab_entry(0)
            self.assertEqual(self.engine.hot_patch_bridge.get_version(entry.page_id), 0)

    def test_invalid_request_restores_lifecycle_and_modules(self):
        original = self.model.model.layers[-1].mlp.down_proj
        with self.assertRaises(ValueError):
            self.engine.generate(GenerationRequest())
        with self.assertRaises(ValueError):
            self.engine.generate(GenerationRequest(prompt="No tokenizer"))
        with self.assertRaises(ValueError):
            self.ordered(lambda: self.engine.generate(GenerationRequest(
                input_ids=torch.empty((1, 0), dtype=torch.long, device=self.device))))
        self.assertIs(self.model.model.layers[-1].mlp.down_proj, original)
        self.assertEqual(len(self.model.model.embed_tokens._forward_hooks), 0)
        self.assertFalse(self.engine.control_plane._request_active)

    def test_explicit_token_limits_and_empty_eos_override(self):
        for streaming in (False, True):
            for count in (0, -1, True, 1.5):
                with self.subTest(streaming=streaming, count=count), self.assertRaises(ValueError):
                    request = GenerationRequest(input_ids=self.ids, max_new_tokens=count, stream=streaming)
                    result = self.engine.generate(request)
                    if streaming:
                        list(result)
            self.assertEqual(self.engine._sessions, {})
            self.assertFalse(self.engine.control_plane._request_active)
        self.config.eos_token_ids = (1,)
        prepared = self.engine._prepare_request(GenerationRequest(input_ids=self.ids, eos_token_ids=[]))
        self.assertEqual(prepared[2], [])

    def test_multi_turn_handoffs_keep_ring_zero_and_are_not_replayed(self):
        for streaming in (False, True):
            self.engine.ring_graph._handoff_history.clear()
            previous_handoffs = 0
            try:
                for turn in range(2):
                    request = GenerationRequest(input_ids=self.ids, max_new_tokens=2,
                                                session_id="handoffs", stream=streaming)
                    result = self.engine.generate(request)
                    if streaming:
                        list(result)
                    kernel = self.engine._sessions["handoffs"]["kernel"]
                    self.assertEqual(self.engine.ring_graph.handoff_count, len(kernel.handoffs) - previous_handoffs)
                    previous_handoffs = len(kernel.handoffs)
                sources = [record.source_ring for record in self.engine.ring_graph.handoff_history]
                self.assertIn(0, sources)
                del kernel
            finally:
                self.engine.close_session("handoffs")

    def test_unknown_adapter_is_rejected_without_mutation(self):
        before = self.ordered(lambda: self.engine._ring_pages[0].clone())
        with self.assertRaises(KeyError):
            self.engine.patch_adapter(0, *self.factors(), target_proj="missing")
        torch.testing.assert_close(self.ordered(lambda: self.engine._ring_pages[0].clone()), before)

    def test_invalid_patch_preserves_weights_and_automatic_version(self):
        a, b = self.factors()
        self.engine.patch_adapter(0, a, b, wait=True)
        before = self.ordered(lambda: self.engine._ring_pages[0].clone())
        cases = [(a[:-1], b, 9), (a, b[:-1], 9),
                 (a.reshape(2, -1), b, 9), (a, b, float("nan")),
                 (a, b, float("inf")), (a, b, 1e10)]
        for value in (float("nan"), float("inf"), 1e10):
            cases.append((torch.full_like(a, value), b, 9))
            cases.append((a, torch.full_like(b, value), 9))
        for bad_a, bad_b, version in cases:
            with self.subTest(version=version, shape=bad_a.shape):
                with self.assertRaises(ValueError):
                    self.engine.patch_adapter(0, bad_a, bad_b, version=version, wait=True)
                torch.testing.assert_close(self.ordered(lambda: self.engine._ring_pages[0].clone()), before)
        with self.assertRaises(RuntimeError):
            self.engine.patch_adapter(999, a, b, version=9)
        self.assertNotIn((999, -1, "down_proj"), self.engine._adapter_versions)
        self.engine.patch_adapter(0, a, b, wait=True)
        self.assertEqual(self.ordered(lambda: self.engine.get_marker(0)), 2)

    def test_overlapping_requests_rejected_and_repeated_sessions_recover(self):
        stream = self.engine.generate_stream(GenerationRequest(
            input_ids=self.ids, session_id="owner", max_new_tokens=3))
        next(stream)
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                with self.assertRaisesRegex(RuntimeError, "active generation"):
                    executor.submit(self.engine.generate, GenerationRequest(input_ids=self.ids)).result(timeout=10)
                with self.assertRaisesRegex(RuntimeError, "consuming thread"):
                    executor.submit(self.engine.close_session, "owner").result(timeout=10)
            with self.assertRaisesRegex(RuntimeError, "active generation"):
                next(self.engine.generate_stream(GenerationRequest(input_ids=self.ids)))
        finally:
            self.engine.close_session("owner")
        for index in range(3):
            name = f"repeat-{index}"
            self.engine.generate(GenerationRequest(input_ids=self.ids, session_id=name))
            self.engine.close_session(name)
            self.engine.close_session(name)
        self.assertEqual(self.engine._sessions, {})
        self.assertFalse(self.engine._generation_lock.locked())

    def test_midstream_exception_then_close_has_zero_allocated_drift(self):
        import gc
        self.engine.generate(GenerationRequest(input_ids=self.ids, max_new_tokens=1))
        gc.collect()
        if self.device == "cuda":
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()

        def abort(*args, **kwargs):
            yield 1
            raise RuntimeError("injected decode failure")

        original = self.model.model.layers[-1].mlp.down_proj
        with patch("moe2council.council_runtime.greedy_generate_stream", side_effect=abort):
            stream = self.engine.generate_stream(GenerationRequest(input_ids=self.ids, session_id="abort"))
            self.assertEqual(next(stream), 1)
            with self.assertRaisesRegex(RuntimeError, "injected decode failure"):
                next(stream)
        self.engine.close_session("abort")
        self.assertIs(self.model.model.layers[-1].mlp.down_proj, original)
        self.assertFalse(self.engine._generation_lock.locked())
        self.assertFalse(self.engine.control_plane._request_active)
        if self.device == "cuda":
            torch.cuda.synchronize()
            self.assertEqual(torch.cuda.memory_allocated() - before, 0)

    @torch.inference_mode()
    def test_generate_stream_matches_greedy_generate(self):
        expected = self.ordered(lambda: self.engine.generate(GenerationRequest(input_ids=self.ids, max_new_tokens=4))).tokens
        # 1. Via generate_stream directly
        stream_iter = self.engine.generate_stream(GenerationRequest(input_ids=self.ids, max_new_tokens=4))
        streamed_tokens = list(stream_iter)
        self.assertEqual(streamed_tokens, expected)
        # 2. Via generate(stream=True)
        stream_iter2 = self.engine.generate(GenerationRequest(input_ids=self.ids, max_new_tokens=4, stream=True))
        self.assertEqual(list(stream_iter2), expected)
        # Verify engine state is clean
        self.assertIsNone(self.engine._active_kernel)
        self.assertFalse(self.engine.control_plane._request_active)

    @torch.inference_mode()
    def test_multi_turn_session_advances_cache_position_and_reuses_ring(self):
        session_id = "test_multi_turn_persists"
        # Turn 1: 3 prompt tokens + step 1 decode token evaluated = 4 cached positions
        turn1_req = GenerationRequest(input_ids=self.ids, max_new_tokens=2, session_id=session_id)
        res1 = self.engine.generate(turn1_req)
        self.assertEqual(len(res1.tokens), 2)
        self.assertIn(session_id, self.engine._sessions)
        session = self.engine._sessions[session_id]
        kernel1 = session["kernel"]
        ring1 = session["ring_id"]
        # Capacity is 16; evaluated positions after turn 1 is 3 (prompt) + 1 (first gen input) = 4
        self.assertEqual(kernel1.cache.get_seq_length(), 4)

        # Turn 2: 2 prompt tokens + step 1 decode token evaluated = 4 + 2 + 1 = 7 cached positions
        turn2_prompt = torch.tensor([[2, 3]], device=self.device)
        turn2_req = GenerationRequest(input_ids=turn2_prompt, max_new_tokens=2, session_id=session_id)
        res2 = self.engine.generate(turn2_req)
        self.assertEqual(len(res2.tokens), 2)

        # Verify kernel and ring were reused without re-allocation
        self.assertIs(self.engine._sessions[session_id]["kernel"], kernel1)
        self.assertEqual(self.engine._sessions[session_id]["ring_id"], ring1)
        self.assertEqual(kernel1.cache.get_seq_length(), 7)

        # Verify control plane and active kernel state are clean
        self.assertIsNone(self.engine._active_kernel)
        self.assertFalse(self.engine.control_plane._request_active)

    @torch.inference_mode()
    def test_generate_stream_early_break_cleans_up_lifecycle(self):
        req = GenerationRequest(input_ids=self.ids, max_new_tokens=4)
        tokens = []
        for token in self.engine.generate_stream(req):
            tokens.append(token)
            if len(tokens) == 1:
                break

        self.assertEqual(len(tokens), 1)
        # Verify active kernel and control plane request are reset
        self.assertIsNone(self.engine._active_kernel)
        self.assertFalse(self.engine.control_plane._request_active)

        # Verify subsequent request executes without error or deadlocks
        next_res = self.engine.generate(GenerationRequest(input_ids=self.ids, max_new_tokens=2))
        self.assertEqual(len(next_res.tokens), 2)
        self.assertIsNone(self.engine._active_kernel)
        self.assertFalse(self.engine.control_plane._request_active)

    @torch.inference_mode()
    def test_close_session_closes_retained_partially_consumed_stream(self):
        self.engine.generate(GenerationRequest(input_ids=self.ids, max_new_tokens=1))
        import gc
        gc.collect()
        if self.device == "cuda":
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
        stream = self.engine.generate_stream(GenerationRequest(
            input_ids=self.ids, max_new_tokens=4, session_id="cancel"))
        self.assertEqual(self.engine._sessions, {})
        next(stream)
        self.engine.close_session("cancel")
        self.assertEqual(list(stream), [])
        self.assertFalse(self.engine.control_plane._request_active)
        self.assertIsNone(self.engine._active_kernel)
        self.assertEqual(len(self.model.model.embed_tokens._forward_hooks), 0)
        if self.device == "cuda":
            torch.cuda.synchronize()
            self.assertEqual(torch.cuda.memory_allocated() - baseline, 0)
        self.engine.close_session("cancel")

    @torch.inference_mode()
    def test_close_session_cleans_vram_and_recycles_ring(self):
        # Warm up model-level static buffers (e.g. rotary embeddings) so baseline VRAM is established
        self.engine.generate(GenerationRequest(input_ids=self.ids, max_new_tokens=1))
        import gc
        gc.collect()

        session_id = "test_close_session_lifecycle"
        if self.device == "cuda":
            torch.cuda.synchronize()
            allocated_before = torch.cuda.memory_allocated(self.device)

        req = GenerationRequest(input_ids=self.ids, max_new_tokens=2, session_id=session_id)
        self.engine.generate(req)
        self.assertIn(session_id, self.engine._sessions)

        self.engine.close_session(session_id)
        self.assertNotIn(session_id, self.engine._sessions)

        if self.device == "cuda":
            torch.cuda.synchronize()
            allocated_after = torch.cuda.memory_allocated(self.device)
            self.assertEqual(allocated_after - allocated_before, 0,
                             f"Immediate post-close VRAM drift must be 0, got {allocated_after - allocated_before}")

        # Verify new request with same session_id starts fresh
        req2 = GenerationRequest(input_ids=self.ids, max_new_tokens=2, session_id=session_id)
        self.engine.generate(req2)
        self.assertIn(session_id, self.engine._sessions)
        new_kernel = self.engine._sessions[session_id]["kernel"]
        self.assertEqual(new_kernel.cache.get_seq_length(), 4)
        self.engine.close_session(session_id)


class ReferenceCouncilEngineTest(EngineContracts, unittest.TestCase):
    def test_cross_thread_eviction_scrubs_inference_mode_pages(self):
        with torch.inference_mode():
            page = self.engine.acquire_ring(10)
            page[:self.engine._total_adapter_numel].fill_(1)
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(self.engine.evict_ring, 10).result(timeout=10)
        self.assertNotIn(10, self.engine._ring_pages)
        self.assertEqual(page[:self.engine._total_adapter_numel].count_nonzero().item(), 0)

    @torch.inference_mode()
    def test_multi_layer_projection_layouts_are_independent(self):
        config = CouncilEngineConfig(capacity=16, regions=2, backend="torch", device="cpu",
                                     target_layers=(0, 1), target_projs=("down_proj", "gate_proj", "up_proj"),
                                     trigger_mode="always")
        engine = CouncilEngine(self.model, config=config)
        for index, ((layer, projection), layout) in enumerate(engine._adapter_layouts.items(), 1):
            engine.patch_adapter(0, *self.factors(layer, projection), target_layer=layer,
                                 target_proj=projection, version=index, wait=True)
            self.assertEqual(engine.get_marker(0, projection, layer), index)
        originals = [getattr(layer.mlp, name) for layer in self.model.model.layers
                     for name in config.target_projs]
        with engine.create_kernel() as kernel:
            self.assertEqual(len(kernel.adapters), 6)
            spans = []
            for key, layout in engine._adapter_layouts.items():
                adapter = kernel.get_adapter(*key)
                self.assertIsInstance(adapter, LiveRankOneProjection)
                self.assertEqual(adapter.page.data_ptr(), engine._ring_pages[0][layout["offset"]:].data_ptr())
                spans.append((layout["offset"], layout["offset"] + layout["numel"]))
            self.assertTrue(all(left[1] <= right[0] for left, right in zip(spans, spans[1:])))
        self.assertEqual([getattr(layer.mlp, name) for layer in self.model.model.layers
                          for name in config.target_projs], originals)


@unittest.skipUnless(torch.cuda.is_available() and os.getenv("MOE2COUNCIL_TEST_NATIVE") == "1",
                     "Enable native tests with CUDA and MOE2COUNCIL_TEST_NATIVE=1")
class NativeCouncilEngineTest(EngineContracts, unittest.TestCase):
    device = "cuda"
    backend = "native"

    @classmethod
    def setUpClass(cls):
        cls.allocator = load_native().StaticSlabAllocator(page_bytes=64 * 1024 * 1024)

    @classmethod
    def tearDownClass(cls):
        import gc
        cls.allocator = None
        gc.collect()

    @torch.inference_mode()
    def test_multi_intent_session_has_zero_drift_in_all_memory_counters(self):
        from benchmarks.benchmark_streaming_sessions import memory, drift
        self.engine.register_intent("zero", 0, [1., 0.])
        self.engine.register_intent("one", 1, [0., 1.])

        def session():
            try:
                for label in ("zero", "one", "zero"):
                    list(self.engine.generate_stream(GenerationRequest(
                        input_ids=self.ids[:, :1], max_new_tokens=2, session_id="memory", intent_label=label)))
            finally:
                self.engine.close_session("memory")

        session()
        before = memory()
        session()
        self.assertEqual(drift(before, memory()), dict(allocated=0, reserved=0, device_used=0))

    def test_slab_exhaustion_preserves_catalog_and_recovers(self):
        rings = list(range(100, 100 + self.allocator.page_count - self.config.regions))
        try:
            for ring in rings:
                self.engine.acquire_ring(ring)
            next_id = self.engine.control_plane._next_dynamic_ring_id
            with self.assertRaisesRegex(RuntimeError, "exhausted"):
                self.engine.control_plane.route_intent([1., 0.])
            self.assertEqual(self.engine.control_plane._next_dynamic_ring_id, next_id)
            self.assertIsNone(self.engine.control_plane.slab_entry(next_id))
            self.engine.evict_ring(rings.pop())
            ring, _, novel = self.engine.control_plane.route_intent([1., 0.])
            self.assertTrue(novel)
            self.assertEqual(ring, next_id)
            self.engine.evict_ring(ring)
        finally:
            for ring in rings:
                self.engine.evict_ring(ring)

    def test_background_patch_completes_while_stream_is_suspended(self):
        with NREMKnowledgeSeedingWorker(name="stream_patch") as worker:
            self.engine.hot_patch_bridge.worker = worker
            stream = self.engine.generate_stream(GenerationRequest(
                input_ids=self.ids, session_id="patch", max_new_tokens=3))
            next(stream)
            try:
                self.engine.patch_adapter(0, *self.factors(), version=4, wait=False)
                worker.submit_and_wait(lambda: None, timeout=10)
                self.assertEqual(self.ordered(lambda: self.engine.get_marker(0)), 4)
                self.assertEqual(len(list(stream)), 2)
            finally:
                self.engine.close_session("patch")
                self.engine.hot_patch_bridge.worker = None

    @torch.inference_mode()
    def test_native_default_generate_uses_graphs_without_silent_fallback(self):
        result = self.engine.generate(GenerationRequest(input_ids=self.ids))
        self.assertNotIn("verification_error", result.metrics)
        self.assertEqual(result.metrics["kv_engine"], "compiled_append_and_graph_index_copy")

    @torch.inference_mode()
    def test_native_multi_projection_patch_and_rollback_preserve_other_slices(self):
        for ring in tuple(self.engine._ring_pages):
            self.engine.evict_ring(ring)
        config = CouncilEngineConfig(capacity=16, regions=2, backend="native", device="cuda",
                                     target_layers=(0, 1), target_projs=("down_proj", "gate_proj", "up_proj"),
                                     trigger_mode="always")
        self.engine = CouncilEngine(self.model, config=config, allocator=self.allocator)
        self.engine.patch_adapter(0, *self.factors(0, "down_proj"), target_layer=0, version=3, wait=True)
        original = self.ordered(lambda: self.engine._ring_pages[0][:49].clone())
        self.engine.patch_adapter(0, *self.factors(1, "gate_proj"), target_layer=1,
                                  target_proj="gate_proj", version=8, wait=True)
        self.assertEqual(self.ordered(lambda: self.engine.get_marker(0, "gate_proj", 1)), 8)
        torch.testing.assert_close(self.ordered(lambda: self.engine._ring_pages[0][:49].clone()), original)
        self.engine.rollback_adapter(0, target_layer=1, target_proj="gate_proj", wait=True)
        torch.testing.assert_close(self.ordered(lambda: self.engine._ring_pages[0][:49].clone()), original)

    @torch.inference_mode()
    def test_multi_layer_projection_graph_capture_and_replay(self):
        for ring in tuple(self.engine._ring_pages):
            self.engine.evict_ring(ring)
        config = CouncilEngineConfig(capacity=16, page_size=2, regions=2, backend="native", device="cuda",
                                     target_layers=(0, 1), target_projs=("down_proj", "gate_proj", "up_proj"),
                                     trigger_mode="always")
        self.engine = CouncilEngine(self.model, config=config, allocator=self.allocator)
        expected = greedy_generate(self.model, self.ids, max_new_tokens=4)
        torch.cuda.synchronize()

        def run():
            with self.engine.create_kernel() as kernel:
                kernel.prepare_decode_graphs()
                self.assertEqual(len(kernel.adapters), 6)
                self.assertEqual(len(kernel.decode_graphs), 2)
                self.assertEqual(greedy_generate(self.model, self.ids, kernel, max_new_tokens=4), expected)
                self.assertEqual(kernel.verify()["live_adapters_count"], 6)

        self.ordered(run)

    @torch.inference_mode()
    def test_nonblocking_nrem_patch_is_visible_to_existing_graph_during_decode(self):
        entered, release = Event(), Event()
        a, b = self.factors()

        def block():
            entered.set()
            if not release.wait(10):
                raise TimeoutError("Worker gate was not released")

        with NREMKnowledgeSeedingWorker(name="council_runtime_test") as worker:
            self.engine.hot_patch_bridge.worker = worker
            kernel = self.ordered(self.engine.create_kernel)
            with kernel:
                self.ordered(kernel.prepare_decode_graphs)
                worker.submit(block)
                self.assertTrue(entered.wait(5))
                try:
                    self.engine.patch_adapter(0, a, b, version=4, wait=False)
                    self.assertEqual(self.ordered(lambda: self.engine.get_marker(0)), 0)
                    self.ordered(lambda: self.model(input_ids=self.ids, past_key_values=kernel.cache,
                                                   cache_position=kernel.cache.step_positions(3), use_cache=True))
                finally:
                    release.set()
                worker.submit_and_wait(lambda: None, timeout=10)
                self.assertEqual(self.ordered(lambda: self.engine.get_marker(0)), 4)
                self.assertEqual(kernel.adapter.page.data_ptr(), self.engine._ring_pages[0].data_ptr())
                token = self.ordered(lambda: kernel.replay_decode(self.ids[:, :1]))
                self.assertEqual(token.numel(), 1)
                self.assertEqual(self.ordered(kernel.verify)["kv_engine"], "compiled_append_and_graph_index_copy")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
