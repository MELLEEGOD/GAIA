"""Rank-r layout, atomic validation, and live graph bundle publication."""

import gc
import os
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest

import torch
from transformers import AutoModelForCausalLM

from core.wake_sleep import NREMKnowledgeSeedingWorker
from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest, LiveRankOneProjection
from moe2council.native_slab import load_native
from tests.test_live_lora_and_nrem import tiny_qwen


def full_depth_qwen(device="cpu"):
    from transformers import Qwen2ForCausalLM
    config = tiny_qwen().config
    config.num_hidden_layers = 28
    torch.manual_seed(91)
    return Qwen2ForCausalLM(config).to(device=device, dtype=torch.float16).eval()


def bundle(model, rank, layers=(-2, -1)):
    return [dict(target_layer=layer, rank=rank, scaling=.5,
                 a=torch.linspace(-.2, .2, rank * model.model.layers[layer].mlp.down_proj.in_features).view(rank, -1),
                 b=torch.linspace(-.2, .2, rank * model.model.layers[layer].mlp.down_proj.out_features).view(-1, rank))
            for layer in layers]


class AdapterBundleTest(unittest.TestCase):
    @torch.inference_mode()
    def test_full_depth_rank_sixteen_checkpoint_and_atomic_rejection(self):
        import tempfile
        from moe2council import checkpoints
        model = full_depth_qwen()
        engine = CouncilEngine(model, config=CouncilEngineConfig(
            capacity=32, regions=1, target_layers=tuple(range(28)), rank=16,
            backend="torch", device="cpu", trigger_mode="always"))
        patches = bundle(model, 16, range(28))
        engine.patch_bundle(0, patches, version=3, wait=True)
        self.assertLess(engine._total_adapter_numel * 2, 64 * 1024 * 1024)
        # Qwen2.5-1.5B's actual dimensions also fit one page, including markers.
        self.assertEqual(28 * (16 * (8960 + 1536) + 1) * 2, 9404472)
        before = engine._ring_pages[0].clone()
        with self.assertRaises(ValueError):
            engine.patch_bundle(0, patches[:-1] + [dict(patches[-1], a=torch.ones(1))], version=9)
        self.assertTrue(torch.equal(before, engine._ring_pages[0]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "full.json"
            engine.save_checkpoint(path)
            engine.patch_bundle(0, [dict(patch, b=-patch['b']) for patch in patches], wait=True)
            engine.load_checkpoint(path)
            self.assertTrue(torch.equal(before, engine._ring_pages[0]))
            checkpoints.validate_state(engine, checkpoints.snapshot_state(engine))

    def engine(self, rank, worker=None):
        model = tiny_qwen()
        engine = CouncilEngine(model, config=CouncilEngineConfig(
            capacity=32, regions=2, target_layers=(-2, -1), rank=rank,
            backend="torch", device="cpu", trigger_mode="always"), worker=worker)
        return model, engine

    def test_invalid_layouts_are_rejected_before_leasing_pages(self):
        for options in (dict(rank=0), dict(rank=True), dict(target_layers=()),
                        dict(target_layers=(8,)), dict(target_layers=(-1, 1)),
                        dict(target_projs=("down_proj", "down_proj"))):
            with self.subTest(options=options), self.assertRaises(ValueError):
                CouncilEngine(tiny_qwen(), config=CouncilEngineConfig(device="cpu", backend="torch", **options))
        with self.assertRaisesRegex(ValueError, "physical slab"):
            CouncilEngine(tiny_qwen(), config=CouncilEngineConfig(device="cpu", backend="torch"),
                          allocator=SimpleNamespace(page_bytes=2))

    @torch.inference_mode()
    def test_matrix_projection_scaling_and_rollback_for_each_rank(self):
        for rank in (1, 4, 8, 16):
            model, engine = self.engine(rank)
            patches = bundle(model, rank)
            engine.patch_bundle(0, patches, version=3, wait=True)
            with engine.create_kernel() as kernel:
                for patch in patches:
                    adapter = kernel.get_adapter(patch["target_layer"])
                    hidden = torch.ones(1, 2, adapter.in_features, dtype=torch.float16)
                    a, b = patch["a"].half(), (patch["b"] * .5).half()
                    expected = adapter.base(hidden) + (hidden @ a.T) @ b.T
                    torch.testing.assert_close(adapter(hidden), expected, atol=.001, rtol=.001)
                    self.assertEqual(engine.get_marker(0, target_layer=patch["target_layer"]), 3)
            before = engine._ring_pages[0][:engine._adapter_layouts[(-1, "down_proj")]["offset"]].clone()
            engine.rollback_adapter(0, target_layer=-1, wait=True)
            self.assertEqual(engine.get_marker(0, target_layer=-1), 0)
            torch.testing.assert_close(engine._ring_pages[0][:before.numel()], before, rtol=0, atol=0)

    def test_bad_last_layer_never_mutates_any_weights_or_versions(self):
        model, engine = self.engine(4)
        patches = bundle(model, 4)
        engine.patch_bundle(0, patches, version=2, wait=True)
        before = engine._ring_pages[0].clone()
        versions = dict(engine._adapter_versions)
        for bad in (torch.ones(1, 1), torch.full_like(patches[-1]["a"], float("nan")),
                    torch.full_like(patches[-1]["a"], float("inf")),
                    torch.full_like(patches[-1]["a"], 1e10)):
            invalid = [patches[0], dict(patches[1], a=bad)]
            with self.assertRaises(ValueError):
                engine.patch_bundle(0, invalid, version=9)
            torch.testing.assert_close(engine._ring_pages[0], before, rtol=0, atol=0)
            self.assertEqual(engine._adapter_versions, versions)
        for version in (float("nan"), float("inf"), 1e10):
            with self.assertRaises(ValueError):
                engine.patch_bundle(0, patches, version=version)
        for change in (dict(rank=8), dict(scaling=float("nan")), dict(scaling=1e10)):
            with self.assertRaises(ValueError):
                engine.patch_bundle(0, [patches[0], dict(patches[1], **change)])
        with self.assertRaises(ValueError):
            engine.patch_bundle(0, [patches[0], patches[0]])
        engine._adapter_layouts[(-1, "down_proj")]["offset"] = before.numel()
        with self.assertRaises(ValueError):
            engine.patch_bundle(0, patches)
        torch.testing.assert_close(engine._ring_pages[0], before, rtol=0, atol=0)
        self.assertEqual(engine._adapter_versions, versions)

    def test_background_publication_owns_factors_and_versions_follow_completion(self):
        with NREMKnowledgeSeedingWorker() as worker:
            model, engine = self.engine(8, worker)
            release, entered = Event(), Event()

            def gate():
                entered.set()
                if not release.wait(10):
                    raise TimeoutError("Test worker was not released")

            worker.submit(gate)
            self.assertTrue(entered.wait(5))
            patches = bundle(model, 8)
            expected = patches[0]["a"].half().clone()
            try:
                future = engine.patch_bundle(0, patches)
                self.assertFalse(future.done())
                self.assertEqual(engine._adapter_versions, {})
                cancelled = engine.patch_bundle(0, patches)
                self.assertTrue(cancelled.cancel())
                patches[0]["a"].zero_()
            finally:
                release.set()
            future.result(timeout=10)
            worker.submit_and_wait(lambda: None, timeout=10)
            torch.testing.assert_close(engine._ring_pages[0][:expected.numel()].view_as(expected), expected)
            self.assertEqual(engine.get_marker(0, target_layer=-2), 1)
            self.assertEqual(engine.get_marker(0, target_layer=-1), 1)


@unittest.skipUnless(torch.cuda.is_available() and os.getenv("MOE2COUNCIL_TEST_NATIVE") == "1",
                     "Enable native CUDA tests")
class NativeAdapterBundleTest(unittest.TestCase):
    @torch.inference_mode()
    def check_model(self, model, rank, layers=(-2, -1), exact=False):
        allocator = load_native().StaticSlabAllocator(page_bytes=64 * 1024 * 1024)
        with NREMKnowledgeSeedingWorker() as worker:
            engine = CouncilEngine(model, config=CouncilEngineConfig(
                capacity=32, regions=1, target_layers=layers, rank=rank,
                backend="native", device="cuda", trigger_mode="always"), allocator=allocator, worker=worker)
            engine.register_intent("active", 0, [1., 0.])
            ids = torch.tensor([[1, 4, 5]], device="cuda")
            expected = model(input_ids=ids, use_cache=True, num_logits_to_keep=1)
            past = expected.past_key_values
            token = expected.logits[:, -1].argmax(-1).view(1, 1)
            unpatched = model(input_ids=token, past_key_values=past, use_cache=True, num_logits_to_keep=1).logits[:, -1].cpu()
            torch.cuda.synchronize()
            stream = engine.generate_stream(GenerationRequest(
                input_ids=ids, max_new_tokens=2, session_id="bundle", intent_label="active"))
            self.assertEqual(next(stream), token.item())
            patches = bundle(model, rank, layers)
            future = engine.patch_bundle(0, patches, version=4)
            future.result(timeout=10)
            kernel = engine._sessions["bundle"]["kernel"]
            graph = kernel._intent_decode_graph[0]
            originals = [(model.model.layers[p["target_layer"]].mlp,
                          model.model.layers[p["target_layer"]].mlp.down_proj) for p in patches]
            # The stream currently owns the modules; compute the independent stock
            # reference after the intercepted token has been produced and hooks removed.
            actual_token = next(stream)
            actual_logits = allocator.run_on_compute_stream(lambda: kernel.last_decode_logits.cpu())
            stream.close()
            try:
                self.assertIs(kernel._intent_decode_graph[0], graph)
                for patch in patches:
                    self.assertEqual(allocator.run_on_compute_stream(
                        lambda patch=patch: engine.get_marker(0, target_layer=patch["target_layer"])), 4)
                for patch in patches:
                    parent = model.model.layers[patch["target_layer"]].mlp
                    parent.down_proj = LiveRankOneProjection(
                        parent.down_proj, engine._ring_pages[0], rank=rank,
                        offset=engine._adapter_layouts[(patch["target_layer"], "down_proj")]["offset"],
                        trigger_mode="always")
                reference = model(input_ids=token, past_key_values=past, use_cache=True, num_logits_to_keep=1)
                torch.testing.assert_close(actual_logits, reference.logits[:, -1].cpu(),
                                           atol=0 if exact else .02, rtol=0 if exact else .02)
                self.assertGreater((actual_logits.float() - unpatched.float()).norm().item(), 0)
                self.assertEqual(actual_token, reference.logits[:, -1].argmax(-1).item())
            finally:
                for parent, adapter in originals:
                    parent.down_proj = adapter.base
                del kernel
                engine.close_session("bundle")
                for ring in tuple(engine._ring_pages):
                    engine.evict_ring(ring)
                del engine
                gc.collect()

    def test_live_multi_layer_rank_four_and_eight(self):
        for rank in (4, 8):
            self.check_model(tiny_qwen("cuda"), rank)

    def test_full_depth_rank_sixteen(self):
        self.check_model(full_depth_qwen("cuda"), 16, tuple(range(28)), exact=True)

    @unittest.skipUnless(os.getenv("MOE2COUNCIL_TEST_REAL_WEIGHTS") == "1", "Opt in to cached Qwen weights")
    def test_real_full_depth_rank_sixteen(self):
        model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-1.5B-Instruct", cache_dir=Path(__file__).resolve().parents[1] / ".model-cache/hub",
            local_files_only=True, torch_dtype=torch.float16, device_map="cuda", attn_implementation="sdpa").eval()
        self.check_model(model, 16, tuple(range(28)), exact=True)

    @unittest.skipUnless(os.getenv("MOE2COUNCIL_TEST_REAL_WEIGHTS") == "1", "Opt in to cached Qwen weights")
    def test_real_live_multi_layer_rank_four_and_eight(self):
        model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-1.5B-Instruct", cache_dir=Path(__file__).resolve().parents[1] / ".model-cache/hub",
            local_files_only=True, torch_dtype=torch.float16, device_map="cuda", attn_implementation="sdpa").eval()
        for rank in (4, 8):
            self.check_model(model, rank)


if __name__ == "__main__":
    unittest.main()
