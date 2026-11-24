"""Offline correctness and failure checks for the 6GB testbed; CUDA tests are explicit."""

from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

from moe2council import convert_model
from moe2council.int4 import Int4ExpertPool, Int4Matrix, Int4QwenExpert
from moe2council.loading import _shard_path, load_int4_qwen
from moe2council.static_execution import StaticQwenRunner
from moe2council.testbed import benchmark_runner, qwen_memory_plan, synthetic_qwen_config
from moe2council.vram_budget import CudaBudget, MemoryPlan, VramBudgetExceeded


def small_qwen():
    return Qwen2MoeForCausalLM(Qwen2MoeConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, moe_intermediate_size=12,
        shared_expert_intermediate_size=24, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, num_experts=4, num_experts_per_tok=2,
        max_position_embeddings=32, eos_token_id=None, pad_token_id=0,
        attention_dropout=0., attn_implementation="sdpa",
    )).half().eval()


class Int4Test(unittest.TestCase):
    def test_true_nibbles_partial_group_samples_and_bounded_error(self):
        torch.manual_seed(8)
        weight = torch.randn(3, 5)
        packed = Int4Matrix.quantize(weight, group_size=8)
        self.assertEqual(packed.packed.dtype, torch.uint8)
        self.assertEqual(packed.packed.numel(), 8)  # 16 padded INT4 values in 8 bytes.
        destination = torch.empty_like(weight)
        pointer = destination.data_ptr()
        packed.dequantize_into(destination)
        self.assertEqual(destination.data_ptr(), pointer)
        indices = torch.arange(weight.numel())
        torch.testing.assert_close(destination.flatten(), packed.sample(indices))
        errors = (destination.flatten() - weight.flatten()).abs()
        self.assertTrue((errors <= packed.scales[indices // 8] / 2 + 1e-6).all())
        zero = Int4Matrix.quantize(torch.zeros(3, 5))
        self.assertEqual(zero.sample(indices).count_nonzero().item(), 0)
        with self.assertRaises(ValueError):
            Int4Matrix.quantize(torch.full((2, 2), float("nan")))

    def test_packed_pool_matches_decoded_mlp_and_releases_on_error(self):
        shapes = {"gate_proj": (12, 8), "up_proj": (12, 8), "down_proj": (8, 12)}
        expert = Int4QwenExpert({n: Int4Matrix.quantize(torch.randn(s)) for n, s in shapes.items()}).eval()
        pool = Int4ExpertPool(shapes, device="cpu")
        decoded = {name: matrix.dequantize_into(torch.empty(matrix.shape, dtype=torch.float16))
                   for name, matrix in expert.matrices.items()}
        inputs = torch.randn(1, 8, dtype=torch.float16)
        with torch.no_grad():
            torch.testing.assert_close(pool.run(expert, inputs), expert.forward_staged(inputs, decoded))
            with patch.object(expert, "forward_staged", side_effect=RuntimeError("test")):
                with self.assertRaisesRegex(RuntimeError, "test"):
                    pool.run(expert, inputs)
        self.assertEqual(pool.slab.available, 1)
        self.assertTrue(all(matrix.packed.device.type == "cpu" for matrix in expert.matrices.values()))


class BudgetTest(unittest.TestCase):
    def test_policy_cannot_expand_past_five_decimal_gb(self):
        with self.assertRaises(ValueError):
            CudaBudget(limit_bytes=5_000_000_001)
        with self.assertRaises(VramBudgetExceeded):
            MemoryPlan(4_500_000_000, 0, 0, 0).validate()
        with self.assertRaises(VramBudgetExceeded):
            MemoryPlan(4_000_000_000, 0, 0, 0).validate(external_bytes=600_000_000)
        with self.assertRaises(RuntimeError):
            CudaBudget("cpu").activate()

    def test_allocator_cap_and_device_wide_overage(self):
        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.cuda, "is_available", return_value=True))
            memory = stack.enter_context(patch.object(torch.cuda, "mem_get_info", return_value=(5_700_000_000, 6_000_000_000)))
            for name in ("memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved"):
                stack.enter_context(patch.object(torch.cuda, name, return_value=0))
            if hasattr(torch.cuda, "get_per_process_memory_fraction"):
                stack.enter_context(patch.object(torch.cuda, "get_per_process_memory_fraction", return_value=1.0))
            cap = stack.enter_context(patch.object(torch.cuda, "set_per_process_memory_fraction"))
            budget = CudaBudget("cuda:0").activate()
            self.assertLessEqual(cap.call_args.args[0], (5_000_000_000 - 300_000_000 - 512_000_000) / 6_000_000_000)
            with self.assertRaises(ValueError):
                budget.require_device("cuda:1")
            memory.return_value = (900_000_000, 6_000_000_000)
            with self.assertRaises(VramBudgetExceeded):
                budget.check()

    def test_requested_synthetic_profile_and_real_layout_preflight(self):
        config = synthetic_qwen_config()
        self.assertEqual((config.hidden_size, config.num_hidden_layers, config.num_experts), (512, 6, 8))
        # Dimensions verified against the public checkpoint config/index; no real weights needed.
        real = Qwen2MoeConfig(
            hidden_size=2048, num_hidden_layers=24, num_experts=60, num_experts_per_tok=4,
            num_attention_heads=16, num_key_value_heads=16, intermediate_size=5632,
            moe_intermediate_size=1408, shared_expert_intermediate_size=5632,
            vocab_size=151936, tie_word_embeddings=False,
        )
        with torch.device("meta"):
            model = Qwen2MoeForCausalLM(real)
        plan = qwen_memory_plan(model, shared_slab=True, offload_shared=True)
        self.assertLess(plan.total, 2_700_000_000)
        self.assertEqual(plan.expert_slabs, 3 * 2048 * (1408 + 5632) * 2)
        self.assertGreater(sum(p.numel() for p in model.parameters()) / 2, 5_000_000_000)
        plan.validate(external_bytes=1_500_000_000)


class StaticRunnerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = convert_model(small_qwen(), device="cpu", expert_pool_slots=1, divergence_threshold=2.)
        self.runner = StaticQwenRunner(self.model, max_seq_len=12)

    def test_static_matches_hf_greedy_and_reuses_storage(self):
        ids = torch.tensor([[1, 4, 7]])
        expected = self.model.generate(input_ids=ids, max_new_tokens=3, do_sample=False)
        actual = self.runner.run(ids, max_new_tokens=3)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(self.runner.cache.get_seq_length(), 0)
        self.assertEqual(self.runner.tokens.count_nonzero().item(), 0)
        report = benchmark_runner(self.runner, ids, max_new_tokens=2, iterations=2)
        self.assertTrue(report["static_storage_stable"])
        self.assertEqual(report["cuda_retention_check"], "not_run_cpu")

    def test_left_padding_static_positions_and_masks_match_hf(self):
        runner = StaticQwenRunner(self.model, max_seq_len=12, batch_size=2)
        ids = torch.tensor([[0, 1, 4], [1, 3, 7]])
        mask = ids.ne(0).long()
        expected = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=2, do_sample=False)
        actual = runner.run(ids, attention_mask=mask, max_new_tokens=2)
        self.assertTrue(torch.equal(actual, expected))

    def test_capacity_and_exceptions_clear_owned_cache_and_leases(self):
        ids = torch.tensor([[1, 4, 7]])
        with self.assertRaises(ValueError):
            self.runner.run(ids, max_new_tokens=10)
        with self.assertRaises(ValueError):
            self.runner.run(ids, attention_mask=torch.tensor([[1, 1, 0]]))
        hook = self.model.model.register_forward_hook(lambda *args: (_ for _ in ()).throw(RuntimeError("test")))
        try:
            with self.assertRaisesRegex(RuntimeError, "test"):
                self.runner.run(ids, max_new_tokens=2)
        finally:
            hook.remove()
        self.assertEqual(self.runner.cache.get_seq_length(), 0)
        self.assertTrue(all(t.count_nonzero() == 0 for t in self.runner.cache.key_cache))
        self.assertTrue(all(b.state is None and b.expert_pool.slab.available == 1 for b in self.model.blocks.values()))
        self.runner.run(ids, max_new_tokens=2)

    def test_static_cache_tracks_zero_keys_and_enforces_write_capacity(self):
        cache = self.runner.cache
        positions = cache.begin_write(2)
        keys = torch.zeros(1, cache.num_key_value_heads, 2, cache.head_dim, dtype=cache.dtype)
        for layer in range(self.model.config.num_hidden_layers):
            cache.update(keys, keys, layer, {"cache_position": positions})
        self.assertEqual(cache.get_seq_length(), 2)
        with self.assertRaises(ValueError):
            cache.begin_write(11)
        cache.reset()
        self.assertEqual(cache.get_seq_length(), 0)


class StreamingLoaderTest(unittest.TestCase):
    def test_local_sharded_checkpoint_quantizes_and_shares_one_pool(self):
        with tempfile.TemporaryDirectory() as folder:
            small_qwen().save_pretrained(folder, safe_serialization=True, max_shard_size="12KB")
            runner, plan = load_int4_qwen(folder, device="cpu", max_seq_len=12)
            blocks = list(runner.model.blocks.values())
            self.assertIs(blocks[0].expert_pool, blocks[1].expert_pool)
            self.assertIs(blocks[0].shared_expert_pool, blocks[1].shared_expert_pool)
            self.assertIsInstance(blocks[0].shared_expert, Int4QwenExpert)
            self.assertIsInstance(blocks[0].experts[0], Int4QwenExpert)
            self.assertEqual(blocks[0].experts[0].matrices["gate_proj"].scales.dtype, torch.float32)
            self.assertGreater(plan.resident_weights, 0)
            result = runner.run(torch.tensor([[1, 4, 7]]), max_new_tokens=2)
            self.assertEqual(result.shape, (1, 5))
            self.assertTrue(all(b.expert_pool.slab.available == 1 for b in blocks))
            self.assertTrue(all(b.shared_expert_pool.slab.available == 1 for b in blocks))
            report = benchmark_runner(runner, torch.tensor([[1, 4]]), max_new_tokens=2, iterations=2)
            self.assertTrue(report["static_storage_stable"])

    def test_path_escape_and_ungoverned_cuda_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            with self.assertRaises(ValueError):
                _shard_path(root, "../outside.safetensors")
        with self.assertRaises(ValueError):
            load_int4_qwen("never-download", device="cuda")

    def test_hf_snapshot_blob_links_are_allowed_but_external_links_are_not(self):
        with tempfile.TemporaryDirectory() as folder:
            repository = Path(folder).resolve()
            snapshot = repository / "snapshots" / ("a" * 40)
            blobs = repository / "blobs"
            snapshot.mkdir(parents=True)
            blobs.mkdir()
            blob = blobs / "content-hash"
            blob.write_bytes(b"test")
            link = snapshot / "model.safetensors"
            try:
                link.symlink_to(blob)
            except OSError:
                self.skipTest("Creating symlinks is not permitted on this host")
            self.assertEqual(_shard_path(snapshot, link.name), blob)
            outside = repository / "outside"
            outside.write_bytes(b"test")
            denied = snapshot / "outside.safetensors"
            denied.symlink_to(outside)
            with self.assertRaises(ValueError):
                _shard_path(snapshot, denied.name)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA hardware unavailable")
    def test_cuda_int4_retention_and_shared_staging(self):
        budget = CudaBudget().activate()
        with tempfile.TemporaryDirectory() as folder:
            small_qwen().save_pretrained(folder, safe_serialization=True)
            runner, _ = load_int4_qwen(folder, max_seq_len=12, budget=budget)
            report = benchmark_runner(runner, torch.tensor([[1, 4]]), max_new_tokens=2, iterations=3)
            self.assertEqual(report["cuda_retention_check"], "passed")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
