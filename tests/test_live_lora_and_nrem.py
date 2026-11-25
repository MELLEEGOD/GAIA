"""Live rank-one contracts and opt-in native RTX integration, without downloads."""

from concurrent.futures import ThreadPoolExecutor
import os
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from core.wake_sleep import NREMKnowledgeSeedingWorker
from moe2council import (LiveAdaptedQwenKernel, LiveRankOneProjection,
                        NREMHotPatchBridge, format_rank_one_payload)
from moe2council.generation_kernel import greedy_generate
from moe2council.native_slab import load_native


def tiny_qwen(device="cpu"):
    torch.manual_seed(91)
    config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                         max_position_embeddings=64, eos_token_id=None, pad_token_id=0,
                         attention_dropout=0., use_sliding_window=False, attn_implementation="sdpa")
    return Qwen2ForCausalLM(config).to(device=device, dtype=torch.float16).eval()


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        self.base = nn.Linear(3, 2)
        self.hidden = torch.tensor([[[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]]])
        self.a = torch.tensor([[1., -1., 2.]])
        self.b = torch.tensor([2., -3.])
        self.page = format_rank_one_payload(self.a, self.b, version=4, dtype=torch.float32)
        self.kernel = SimpleNamespace(position=10, cache=SimpleNamespace(_graph_position=None))

    def test_passthrough_without_page_trigger_or_position_and_disabled(self):
        adapters = (LiveRankOneProjection(self.base),
                    LiveRankOneProjection(self.base, self.page, kernel=self.kernel),
                    LiveRankOneProjection(self.base, self.page, trigger=10),
                    LiveRankOneProjection(self.base, self.page, trigger_mode="disabled"))
        for adapter in adapters:
            torch.testing.assert_close(adapter(self.hidden), self.base(self.hidden))

    def test_rank_one_adjustment_and_scaling(self):
        adapter = LiveRankOneProjection(self.base, self.page, trigger_mode="always", scaling=.25)
        expected = self.base(self.hidden) + .25 * (self.hidden @ self.a.T) * self.b
        torch.testing.assert_close(adapter(self.hidden), expected)
        self.assertEqual(adapter.a.data_ptr(), self.page.data_ptr())
        self.assertEqual(adapter.b.untyped_storage().data_ptr(), self.page.untyped_storage().data_ptr())

    def test_prefill_position_modes_gate_each_token(self):
        for mode, mask in (("exact", [False, True, False]), ("ge", [False, True, True]),
                           ("le", [True, True, False])):
            adapter = LiveRankOneProjection(self.base, self.page, self.kernel, 11, trigger_mode=mode)
            delta = (self.hidden @ self.a.T) * self.b
            expected = self.base(self.hidden) + delta * torch.tensor(mask).view(1, 3, 1)
            torch.testing.assert_close(adapter(self.hidden), expected)

    def test_graph_position_tensor_takes_precedence_and_changes_in_place(self):
        position = torch.tensor([9])
        self.kernel.cache._graph_position = position
        hidden = self.hidden[:, :1]
        for mode, active in (("exact", (False, True, False)), ("ge", (False, True, True)),
                             ("le", (True, True, False))):
            adapter = LiveRankOneProjection(self.base, self.page, self.kernel, 10, trigger_mode=mode)
            for value, enabled in zip((9, 10, 11), active):
                position.fill_(value)
                expected = self.base(hidden) + ((hidden @ self.a.T) * self.b if enabled else 0)
                torch.testing.assert_close(adapter(hidden), expected)

    def test_marker_factor_loading_and_reset_preserve_storage(self):
        adapter = LiveRankOneProjection(self.base, SimpleNamespace(tensor_view=self.page), trigger_mode="always")
        address = adapter.page.data_ptr()
        self.assertEqual(adapter.get_marker(), 4)
        self.assertTrue(adapter.is_patched)
        adapter.update_marker(7)
        self.assertEqual(adapter.marker, 7)
        adapter.load_factors(self.a * 2, self.b * 3, marker=8)
        torch.testing.assert_close(adapter(self.hidden), self.base(self.hidden) +
                                   (self.hidden @ (self.a * 2).T) * (self.b * 3))
        adapter.reset_weights()
        self.assertFalse(adapter.is_patched)
        self.assertEqual(adapter.page.data_ptr(), address)
        torch.testing.assert_close(adapter(self.hidden), self.base(self.hidden))

    def test_markerless_page_and_missing_page_validation(self):
        adapter = LiveRankOneProjection(self.base, self.page[:-1], trigger_mode="always")
        self.assertEqual(adapter.get_marker(), 0)
        self.assertFalse(adapter.is_patched)
        with self.assertRaises(ValueError):
            adapter.set_page(torch.zeros(4))
        with self.assertRaises(TypeError):
            adapter.set_page(object())
        with self.assertRaises(RuntimeError):
            LiveRankOneProjection(self.base).load_factors(self.a, self.b)

    def test_multi_ring_switching_for_sequence_and_mapping(self):
        other = format_rank_one_payload(self.a * 2, self.b, version=5, dtype=torch.float32)
        for pages, first, second in (([self.page, other], 0, 1), ({3: self.page, 7: other}, 3, 7)):
            adapter = LiveRankOneProjection(self.base, pages=pages, trigger_mode="always")
            before = adapter(self.hidden)
            adapter.set_ring(second)
            self.assertEqual(adapter.marker, 5)
            torch.testing.assert_close(adapter(self.hidden) - self.base(self.hidden),
                                       2 * (before - self.base(self.hidden)))
            adapter.set_ring(first)
            torch.testing.assert_close(adapter(self.hidden), before)


class PayloadAndBridgeTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b = torch.tensor([[1., 2., 3.]]), torch.tensor([4., 5.])
        self.allocator = SimpleNamespace(atomic_hot_patch_slab=Mock())
        self.bridge = NREMHotPatchBridge(self.allocator, device="cpu")

    def test_payload_layout_dtype_contiguity_and_optional_marker(self):
        payload = format_rank_one_payload(self.a, self.b, version=7)
        self.assertEqual(payload.tolist(), [1, 2, 3, 4, 5, 7])
        self.assertEqual(payload.dtype, torch.float16)
        self.assertTrue(payload.is_contiguous())
        without = format_rank_one_payload(self.a, self.b, version=None, dtype=torch.float32)
        self.assertEqual(without.tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(without.dtype, torch.float32)

    def test_noncontiguous_factors_are_packed_and_invalid_factors_rejected(self):
        source = torch.arange(12.).reshape(3, 4).T
        payload = format_rank_one_payload(source, self.b)
        self.assertTrue(payload.is_contiguous())
        torch.testing.assert_close(payload[:12].float(), source.reshape(-1))
        for value in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                format_rank_one_payload(torch.tensor([value]), self.b)
        with self.assertRaises(ValueError):
            format_rank_one_payload(torch.zeros(1, 1, 1), self.b)

    def test_monotonic_versions_are_independent_and_thread_safe(self):
        with ThreadPoolExecutor(max_workers=4) as executor:
            versions = list(executor.map(lambda _: self.bridge.next_version(2), range(40)))
        self.assertEqual(sorted(versions), list(range(1, 41)))
        self.assertEqual(self.bridge.get_version(2), 40)
        self.assertEqual(self.bridge.get_version(3), 0)
        self.assertEqual(self.bridge.stage_rank_one(self.a, self.b, page_id=3)[-1].item(), 1)
        self.assertEqual(self.bridge.stage_rank_one(self.a, self.b, page_id=3)[-1].item(), 2)

    def test_submission_forwards_ownership_and_rollback_clears_payload(self):
        with self.bridge:
            self.bridge.submit_rank_one_patch(2, self.a, self.b, expected_ring_id=12)
            self.bridge.submit_rank_one_patch(2, self.a, self.b, expected_ring_id=12)
            args, kwargs = self.allocator.atomic_hot_patch_slab.call_args
            self.assertEqual(args[0], 2)
            self.assertEqual(args[1][-1].item(), 2)
            self.assertEqual(kwargs, dict(copy_bytes=None, expected_ring_id=12))
            self.bridge.rollback(2, 6, expected_ring_id=12, wait=True)
            self.assertEqual(self.bridge.get_version(2), 0)
            self.assertEqual(self.allocator.atomic_hot_patch_slab.call_args.args[1].count_nonzero(), 0)
            self.bridge.submit_rank_one_patch(2, self.a, self.b)
            self.assertEqual(self.bridge.get_version(2), 1)

    def test_worker_submission_returns_before_queued_work_and_wait_mode_propagates_errors(self):
        entered, release = Event(), Event()

        def block():
            entered.set()
            if not release.wait(10):
                raise TimeoutError("Test did not release worker")

        with NREMKnowledgeSeedingWorker(name="live_test") as worker:
            worker.submit(block)
            self.assertTrue(entered.wait(5))
            bridge = NREMHotPatchBridge(self.allocator, worker, device="cpu")
            try:
                bridge.submit_rank_one_patch(2, self.a, self.b)
                self.allocator.atomic_hot_patch_slab.assert_not_called()
            finally:
                release.set()
            worker.submit_and_wait(lambda: None, timeout=10)
            self.allocator.atomic_hot_patch_slab.assert_called_once()
            self.allocator.atomic_hot_patch_slab.side_effect = ValueError("ownership lost")
            with self.assertRaisesRegex(ValueError, "ownership lost"):
                bridge.submit_rank_one_patch(2, self.a, self.b, wait=True, timeout=10)


class QwenAttachmentTest(unittest.TestCase):
    @torch.inference_mode()
    def test_adapted_qwen_logits_match_independent_projection_hook(self):
        model = tiny_qwen()
        original = model.model.layers[-1].mlp.down_proj
        ids = torch.tensor([[1, 4, 5]])
        baseline = model(ids).logits
        a = torch.arange(1, original.in_features + 1, dtype=torch.float16) / 32
        b = torch.linspace(-2, 2, original.out_features, dtype=torch.float16)
        page = format_rank_one_payload(a, b)

        def reference(module, inputs, output):
            return output + (inputs[0] @ a.view(-1, 1)) * b

        hook = original.register_forward_hook(reference)
        try:
            expected = model(ids).logits
        finally:
            hook.remove()
        self.assertGreater((expected - baseline).abs().max().item(), .001)
        with LiveAdaptedQwenKernel(model, capacity=8, backend="torch", page=page,
                                   trigger_mode="always") as kernel:
            actual = model(ids, past_key_values=kernel.cache,
                           cache_position=kernel.cache.step_positions(3), use_cache=True).logits
            torch.testing.assert_close(actual, expected, atol=.002, rtol=.002)
            self.assertEqual(kernel.marker, 1)
        torch.testing.assert_close(model(ids).logits, baseline)

    @torch.inference_mode()
    def test_zero_adapter_matches_stock_and_restores_on_normal_exit(self):
        model = tiny_qwen()
        original = model.model.layers[-1].mlp.down_proj
        keys = [layer.self_attn.k_proj for layer in model.model.layers]
        ids = torch.tensor([[1, 4, 5]])
        expected = greedy_generate(model, ids, max_new_tokens=3)
        page = torch.zeros(original.in_features + original.out_features + 1, dtype=torch.float16)
        kernel = LiveAdaptedQwenKernel(model, capacity=8, page_size=2, backend="torch", page=page, trigger_mode="always")
        self.assertIs(model.model.layers[-1].mlp.down_proj, original)
        with kernel:
            self.assertIs(model.model.layers[-1].mlp.down_proj, kernel.adapter)
            self.assertEqual(kernel.adapters, [kernel.adapter])
            self.assertEqual(greedy_generate(model, ids, kernel, max_new_tokens=3), expected)
            self.assertEqual(kernel.verify()["live_adapters_count"], 1)
        self.assertIs(model.model.layers[-1].mlp.down_proj, original)
        self.assertEqual([layer.self_attn.k_proj for layer in model.model.layers], keys)
        self.assertEqual(len(model.model.embed_tokens._forward_hooks), 0)

    def test_multiple_layers_and_exception_restoration(self):
        model = tiny_qwen()
        originals = [layer.mlp.down_proj for layer in model.model.layers]
        pages = [torch.zeros(49, dtype=torch.float16) for _ in originals]
        kernel = LiveAdaptedQwenKernel(model, capacity=4, backend="torch", adapters=[
            dict(target_layer=index, page=page, trigger_mode="always") for index, page in enumerate(pages)])
        with self.assertRaisesRegex(RuntimeError, "deliberate"):
            with kernel:
                self.assertEqual(len(kernel.adapters), 2)
                for layer, adapter in zip(model.model.layers, kernel.adapters):
                    self.assertIs(layer.mlp.down_proj, adapter)
                raise RuntimeError("deliberate")
        self.assertEqual([layer.mlp.down_proj for layer in model.model.layers], originals)
        self.assertEqual(len(model.model.embed_tokens._forward_hooks), 0)

    def test_graph_preparation_rejects_reference_and_inactive_context(self):
        model = tiny_qwen()
        kernel = LiveAdaptedQwenKernel(model, capacity=4, backend="torch", trigger=1)
        with self.assertRaises(ValueError):
            kernel.prepare_decode_graphs()
        with kernel, self.assertRaises(ValueError):
            kernel.prepare_decode_graphs()


@unittest.skipUnless(torch.cuda.is_available() and os.getenv("MOE2COUNCIL_TEST_NATIVE") == "1",
                     "Enable native tests with CUDA and MOE2COUNCIL_TEST_NATIVE=1")
class NativeLiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.allocator = load_native().StaticSlabAllocator(page_bytes=1_000_000_000)

    def setUp(self):
        self.page_id, self.page = self.allocator.acquire_slab(11)
        self.neighbor_id, self.neighbor = self.allocator.acquire_slab(12)
        self.bridge = NREMHotPatchBridge(self.allocator, device=self.page.device)

    def tearDown(self):
        torch.cuda.synchronize()
        self.allocator.release_slab(self.page_id)
        self.allocator.release_slab(self.neighbor_id)
        self.page = self.neighbor = self.bridge = None
        torch.cuda.synchronize()

    @classmethod
    def tearDownClass(cls):
        import gc
        cls.allocator = None
        gc.collect()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def test_background_patch_stream_isolation_marker_rollback_and_neighbor(self):
        a, b = torch.tensor([[1., 2., 3.]]), torch.tensor([4., 5.])
        address = self.page.data_ptr()
        self.allocator.run_on_compute_stream(lambda: self.neighbor[:6].fill_(9))
        compute = self.allocator.run_on_compute_stream(torch.cuda.current_stream)
        caller = torch.cuda.current_stream()
        self.assertNotEqual(self.bridge.producer_stream.cuda_stream, compute.cuda_stream)
        self.assertNotEqual(self.bridge.producer_stream.cuda_stream, caller.cuda_stream)
        with NREMKnowledgeSeedingWorker(name="native_live_test") as worker:
            self.bridge.worker = worker
            for version in (1, 2):
                with patch.object(torch.cuda, "synchronize", side_effect=AssertionError("Global sync in patch submission")):
                    self.bridge.submit_rank_one_patch(self.page_id, a, b, expected_ring_id=11, wait=True)
                actual = self.allocator.run_on_compute_stream(lambda: self.page[:6].cpu())
                self.assertEqual(actual.tolist(), [1, 2, 3, 4, 5, version])
                self.assertEqual(self.bridge.get_version(self.page_id), version)
            self.bridge.rollback(self.page_id, 6, expected_ring_id=11, wait=True)
        cleared, neighbor = self.allocator.run_on_compute_stream(lambda: (self.page[:6].cpu(), self.neighbor[:6].cpu()))
        self.assertEqual(cleared.count_nonzero().item(), 0)
        self.assertEqual(neighbor.tolist(), [9] * 6)
        self.assertEqual(self.page.data_ptr(), address)
        self.assertEqual(self.bridge.get_version(self.page_id), 0)

    @torch.inference_mode()
    def test_stale_lease_patch_is_rejected(self):
        payload = self.bridge.stage_rank_one(torch.ones(3), torch.ones(2))
        with self.assertRaisesRegex(ValueError, "no longer owned"):
            self.bridge.stage_and_patch_async(self.page_id, payload, expected_ring_id=999)

    @torch.inference_mode()
    def test_captured_projection_observes_live_patch_position_and_rollback(self):
        base = nn.Linear(3, 2, bias=False, device="cuda", dtype=torch.float16)
        base.weight.zero_()
        hidden = torch.ones(1, 1, 3, device="cuda", dtype=torch.float16)
        position = torch.tensor([1], device="cuda")
        owner = SimpleNamespace(cache=SimpleNamespace(_graph_position=position), position=0)
        adapter = LiveRankOneProjection(base, self.page, owner, 2)
        torch.cuda.synchronize()

        def capture():
            for _ in range(2):
                adapter(hidden)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                output = adapter(hidden)
            return graph, output

        graph, output = self.allocator.run_on_compute_stream(capture)
        self.bridge.submit_rank_one_patch(self.page_id, torch.ones(3), torch.tensor([2., 3.]), expected_ring_id=11)

        def replay(value):
            position.fill_(value)
            graph.replay()
            return output.cpu()

        self.assertEqual(self.allocator.run_on_compute_stream(lambda: replay(1)).tolist(), [[[0, 0]]])
        self.assertEqual(self.allocator.run_on_compute_stream(lambda: replay(2)).tolist(), [[[6, 9]]])
        self.assertEqual(adapter.get_marker(), 1)
        self.bridge.rollback(self.page_id, 6, expected_ring_id=11)
        self.assertEqual(self.allocator.run_on_compute_stream(lambda: replay(2)).tolist(), [[[0, 0]]])

    @torch.inference_mode()
    def test_qwen_graph_capture_prepares_each_ring_and_restores(self):
        model = tiny_qwen("cuda")
        ids = torch.tensor([[1, 4, 5]], device="cuda")
        expected = greedy_generate(model, ids, max_new_tokens=4)
        original = model.model.layers[-1].mlp.down_proj
        torch.cuda.synchronize()

        def run():
            kernel = LiveAdaptedQwenKernel(model, capacity=12, page_size=2, regions=2,
                                           pages=[self.page, self.neighbor], trigger=3)
            with kernel:
                kernel.prepare_decode_graphs()
                self.assertEqual(len(kernel.decode_graphs), 2)
                self.assertIsNone(kernel.cache._graph_position)
                self.assertEqual(kernel.cache.get_seq_length(), 0)
                self.assertEqual(kernel.adapter.page.data_ptr(), self.page.data_ptr())
                actual = greedy_generate(model, ids, kernel, max_new_tokens=4)
                self.assertEqual(actual, expected)
                self.assertEqual(kernel.verify()["live_adapters_count"], 1)
            self.assertIs(model.model.layers[-1].mlp.down_proj, original)
            self.assertEqual(len(model.model.embed_tokens._forward_hooks), 0)

        self.allocator.run_on_compute_stream(run)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
