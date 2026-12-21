"""Systems invariants: gradients, page isolation, storage reuse, and HF contracts."""

from copy import deepcopy
from types import SimpleNamespace
import threading
import unittest

import torch
from torch import nn
from torch.nn import functional as F
from transformers import MixtralConfig, MixtralForCausalLM, Qwen2MoeConfig, Qwen2MoeForCausalLM

from moe2council import (
    ExpertClusters, KVAlignmentAdapter, KVPageIndex, RoutingInterrupted,
    SlabExhausted, TensorSlab, cluster_experts, convert_model,
    expert_orthogonality_loss, squared_cosine_penalty,
)


def tiny_mixtral(hidden=16, experts=6):
    return MixtralForCausalLM(MixtralConfig(
        vocab_size=32, hidden_size=hidden, intermediate_size=hidden * 2,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        num_local_experts=experts, num_experts_per_tok=min(2, experts),
        max_position_embeddings=64, eos_token_id=None, pad_token_id=0,
        attn_implementation="eager",
    )).eval()


class GuardrailsTest(unittest.TestCase):
    def test_known_angles_and_zero_vectors(self):
        x = torch.tensor([1., 0.], requires_grad=True)
        y = torch.tensor([0., 1.], requires_grad=True)
        self.assertEqual(squared_cosine_penalty([x, y]).item(), 0)
        self.assertEqual(squared_cosine_penalty([x, -x]).item(), 1)
        zero = torch.zeros(2, requires_grad=True)
        loss = squared_cosine_penalty([x, zero])
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertTrue(torch.isfinite(zero.grad).all())
        self.assertEqual(squared_cosine_penalty([x]).item(), 0)

    def test_chunked_exact_loss_and_gradients(self):
        torch.manual_seed(2)
        vectors = [torch.randn(3, 7, requires_grad=True) for _ in range(3)]
        expected = torch.stack([
            F.cosine_similarity(vectors[i].flatten(), vectors[j].flatten(), dim=0).square()
            for i in range(3) for j in range(i + 1, 3)
        ]).mean()
        actual = squared_cosine_penalty(vectors, chunk_size=4)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() for v in vectors))

    def test_active_weights_and_activation_gradients(self):
        experts = nn.ModuleList([nn.Linear(3, 3, bias=False) for _ in range(3)])
        activations = {i: torch.randn(3, requires_grad=True) for i in (0, 2)}
        loss = expert_orthogonality_loss(experts, active_experts=[0, 2], activations=activations)
        loss.backward()
        self.assertIsNone(experts[1].weight.grad)
        self.assertTrue(all(experts[i].weight.grad is not None for i in (0, 2)))
        self.assertTrue(all(a.grad is not None for a in activations.values()))
        self.assertEqual(expert_orthogonality_loss(experts, active_experts=[]).item(), 0)
        with self.assertRaises(ValueError):
            expert_orthogonality_loss(experts, active_experts=[0, 0])
        with self.assertRaises(ValueError):
            squared_cosine_penalty([torch.ones(2), torch.ones(3)])


class PagingTest(unittest.TestCase):
    def setUp(self):
        self.pages = KVPageIndex(torch.tensor([
            [True, False, True], [False, True, True], [False, False, False],
        ]), page_size=2)

    def test_union_partial_page_and_immutable_bank(self):
        active = torch.tensor([True, True, False])
        self.assertEqual(self.pages.indices(active, 5).tolist(), [0, 1, 2, 3, 4])
        keys = torch.arange(10.).view(1, 5, 2)
        before = keys.clone()
        view = self.pages.read(keys, keys, torch.tensor([True, False, False]))
        self.assertEqual(view.positions.tolist(), [0, 1, 4])
        view.keys.zero_()
        torch.testing.assert_close(keys, before)
        with self.assertRaises(ValueError):
            self.pages.indices(active, 7)

    def test_attention_matches_only_allowed_pages_and_supports_gqa(self):
        pages = KVPageIndex(torch.tensor([[True, False], [False, True]]), 2)
        keys = torch.randn(1, 2, 4, 3, requires_grad=True)
        values = torch.randn(1, 2, 4, 3, requires_grad=True)
        query = torch.randn(2, 4, 1, 3, requires_grad=True)
        active = torch.eye(2, dtype=torch.bool)
        actual = pages.attention(query, keys, values, active)
        expected = torch.stack([
            F.scaled_dot_product_attention(
                query[row], keys[0, :, row*2:row*2+2].repeat_interleave(2, 0),
                values[0, :, row*2:row*2+2].repeat_interleave(2, 0),
            ) for row in range(2)
        ])
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        self.assertIsNotNone(keys.grad)
        self.assertIsNotNone(query.grad)

    def test_empty_and_padded_dictionary_reads_are_zero(self):
        keys = torch.ones(1, 1, 5, 2)
        query = torch.ones(1, 1, 1, 2)
        empty = self.pages.attention(query, keys, keys, torch.tensor([[False, False, True]]))
        self.assertEqual(empty.count_nonzero().item(), 0)
        padded = self.pages.attention(
            query, keys, keys, torch.tensor([[True, False, False]]),
            key_valid=torch.zeros(1, 5, dtype=torch.bool),
        )
        self.assertEqual(padded.count_nonzero().item(), 0)


class SlabTest(unittest.TestCase):
    def test_reuse_capacity_bounds_and_stale_leases(self):
        pool = TensorSlab(1, 12)
        pointer = pool.storage.data_ptr()
        with pool.acquire() as lease:
            tensor = lease.copy_from(torch.arange(6.).view(2, 3), offset=2)
            self.assertEqual(tensor.untyped_storage().data_ptr(), pointer)
            with self.assertRaises(SlabExhausted):
                pool.acquire()
            with self.assertRaises(ValueError):
                lease.view((20,))
        self.assertEqual(pool.available, 1)
        with self.assertRaises(RuntimeError):
            lease.view((1,))
        with pool.acquire() as reused:
            reused.copy_from(torch.full((3,), 7.))
            self.assertEqual(pool.storage.data_ptr(), pointer)
            with self.assertRaises(RuntimeError):
                lease.release()
        self.assertEqual(pool.available, 1)

    def test_exception_returns_slot(self):
        pool = TensorSlab(1, 4)
        with self.assertRaisesRegex(RuntimeError, "test"):
            with pool.acquire():
                raise RuntimeError("test")
        self.assertEqual(pool.available, 1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA hardware unavailable")
    def test_cuda_cross_stream_reuse(self):
        pool = TensorSlab(1, 1024, device="cuda")
        first, second = torch.cuda.Stream(), torch.cuda.Stream()
        with torch.cuda.stream(first):
            with pool.acquire() as lease:
                lease.view((1024,)).fill_(3)
        with torch.cuda.stream(second):
            with pool.acquire() as lease:
                snapshot = lease.view((1024,)).clone()
        second.synchronize()  # Test observation only; allocator never host-synchronizes.
        torch.testing.assert_close(snapshot.cpu(), torch.full((1024,), 3.))


class AdapterTest(unittest.TestCase):
    def test_identity_bypass_no_mutation_budget_and_gradients(self):
        adapter = KVAlignmentAdapter(hidden_size=4096, num_kv_heads=2, head_dim=8)
        self.assertLess(adapter.flop_ratio, 0.001)
        keys = torch.randn(1, 2, 3, 8, requires_grad=True)
        values = torch.randn_like(keys, requires_grad=True)
        bypassed = adapter(keys, values)
        self.assertIs(bypassed[0], keys)
        outgoing = keys.detach().clone()
        k, v = adapter(keys, values, shared_projections=False)
        torch.testing.assert_close(k, keys)
        self.assertNotEqual(k.data_ptr(), keys.data_ptr())
        (k.sum() + v.sum()).backward()
        self.assertIsNotNone(adapter.key_up.weight.grad)
        with torch.no_grad():
            adapter.key_up.weight.fill_(0.1)
        aligned, _ = adapter(keys, values, shared_projections=False)
        self.assertFalse(torch.equal(aligned, keys))
        torch.testing.assert_close(keys.detach(), outgoing)
        with self.assertRaises(ValueError):
            KVAlignmentAdapter(hidden_size=16, num_kv_heads=2, head_dim=8)


class ModelSystemsTest(unittest.TestCase):
    def test_dynamic_shapes_cpu_placement_and_small_expert_counts(self):
        for hidden, experts in ((8, 2), (24, 4), (32, 8)):
            with self.subTest(hidden=hidden, experts=experts):
                converted = convert_model(tiny_mixtral(hidden, experts), device="cpu")
                block = next(iter(converted.blocks.values()))
                self.assertEqual(len(block.experts), experts)
                self.assertEqual(block.council.nodes[0].in_features, hidden)
                self.assertEqual(len(block.clusters.groups), min(3, experts))
                output = converted(input_ids=torch.tensor([[1, 4]]))
                self.assertEqual(output.logits.shape, (1, 2, 32))
        self.assertEqual(len(cluster_experts(nn.ModuleList([nn.Linear(2, 3)] * 2)).groups), 2)

    def test_pooled_dispatch_matches_resident_dispatch_and_reuses_storage(self):
        torch.manual_seed(4)
        base = tiny_mixtral()
        resident = convert_model(deepcopy(base), device="cpu", divergence_threshold=2.)
        pooled = convert_model(base, device="cpu", expert_pool_slots=1, divergence_threshold=2.)
        pooled.load_state_dict(resident.state_dict())
        block = next(iter(pooled.blocks.values()))
        pointer = block.expert_pool.slab.storage.data_ptr()
        inputs = torch.tensor([[1, 4, 7]])
        torch.testing.assert_close(pooled(input_ids=inputs).logits, resident(input_ids=inputs).logits)
        self.assertTrue(torch.equal(
            pooled.generate(input_ids=inputs, max_new_tokens=2, do_sample=False),
            resident.generate(input_ids=inputs, max_new_tokens=2, do_sample=False),
        ))
        self.assertEqual(block.expert_pool.slab.storage.data_ptr(), pointer)
        self.assertEqual(block.expert_pool.slab.available, 1)
        self.assertFalse(any("slab" in key for key in pooled.state_dict()))
        with self.assertRaises(RuntimeError):
            pooled.to("cpu")

    def test_local_normalization_survives_large_inactive_logits(self):
        path = "model.layers.0.block_sparse_moe"
        converted = convert_model(
            tiny_mixtral(), clusters={path: ExpertClusters(((0, 1), (2, 3), (4, 5)))},
            divergence_threshold=2.,
        )
        block = converted.blocks[path]
        with torch.no_grad():
            for node in block.council.nodes:
                node.weight.zero_()
                node.bias.copy_(torch.tensor([20., -20., -20.]))
            block.gate.weight.fill_(1000.)
            block.gate.weight[0].zero_()
            block.gate.weight[1].fill_(0.1)
            block.token_mask = torch.ones(1, 1, dtype=torch.bool)
            _, logits = block(torch.ones(1, 1, 16))
            torch.testing.assert_close(logits.softmax(-1)[0, :2], torch.tensor([0., 1.6]).softmax(-1))
        block.reset()

    def test_native_attention_and_one_global_cache_survive_conversion(self):
        base = tiny_mixtral()
        attention = base.model.layers[0].self_attn
        converted = convert_model(base, expert_pool_slots=1, device="cpu")
        self.assertIs(attention, converted.model.model.layers[0].self_attn)
        cache_ids, lengths = [], []

        def observe(module, args, kwargs, output):
            # Newer Mixtral attention updates the input cache in place and omits it from the output.
            cache = output[2] if len(output) == 3 else kwargs["past_key_value"]
            if cache is not None:
                cache_ids.append(id(cache))
                lengths.append(cache.get_seq_length())

        hook = attention.register_forward_hook(observe, with_kwargs=True)
        try:
            converted.generate(input_ids=torch.tensor([[1, 4, 7]]), max_new_tokens=3, do_sample=False)
        finally:
            hook.remove()
        self.assertEqual(lengths, [3, 4, 5])
        self.assertEqual(len(set(cache_ids)), 1)

    def test_active_region_dictionary_access(self):
        path = "model.layers.0.block_sparse_moe"
        pages = KVPageIndex(torch.eye(3, dtype=torch.bool), 2)
        converted = convert_model(
            tiny_mixtral(), dictionary_pages={path: pages}, divergence_threshold=2.,
        )
        block = converted.blocks[path]
        with torch.no_grad():
            for node in block.council.nodes:
                node.weight.zero_()
                node.bias.copy_(torch.tensor([20., -20., -20.]))
        bank = torch.tensor([1., 3., 100., 200., 300., 400.]).view(1, 1, 6, 1)
        reads = []
        hook = block.register_forward_hook(lambda module, args, output: reads.append(
            module.attend_dictionary(torch.zeros(1, 1, 1, 1), bank, bank)
        ))
        try:
            converted(input_ids=torch.tensor([[1, 4]]))
        finally:
            hook.remove()
        torch.testing.assert_close(reads[0], torch.full((1, 1, 1, 1), 2.))
        with self.assertRaises(RuntimeError):
            block.attend_dictionary(torch.zeros(1, 1, 1, 1), bank, bank)

    def test_qwen_shared_expert_and_generation(self):
        config = Qwen2MoeConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, moe_intermediate_size=8,
            shared_expert_intermediate_size=24, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, num_experts=4,
            num_experts_per_tok=1, norm_topk_prob=False, eos_token_id=None,
            pad_token_id=0, attn_implementation="eager",
        )
        base = Qwen2MoeForCausalLM(config).eval()
        shared = base.model.layers[0].mlp.shared_expert
        converted = convert_model(base, device="cpu", expert_pool_slots=1)
        block = next(iter(converted.blocks.values()))
        self.assertIs(block.shared_expert, shared)
        with torch.no_grad():
            for expert in block.experts:
                for weight in expert.parameters():
                    weight.zero_()
            token = torch.randn(1, 1, 16)
            block.token_mask = torch.ones(1, 1, dtype=torch.bool)
            expected = shared(token) * block.shared_expert_gate(token).sigmoid()
            actual, _ = block(token)
            torch.testing.assert_close(actual, expected)
        block.reset()
        result = converted.generate(input_ids=torch.tensor([[1, 4]]), max_new_tokens=2, do_sample=False)
        self.assertEqual(result.shape, (1, 4))

    def test_deepseek_style_tensor_return_and_shared_experts(self):
        class SyntheticDeepseek(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(model_type="deepseek")
                self.embedding = nn.Embedding(32, 12)
                self.moe = nn.Module()
                self.moe.experts = nn.ModuleList([nn.Linear(12, 12, bias=False) for _ in range(5)])
                self.moe.gate = nn.Linear(12, 5, bias=False)
                self.moe.gate.top_k = 2
                self.moe.gate.scoring_func = "sigmoid"
                self.moe.gate.norm_topk_prob = False
                self.moe.gate.routed_scaling_factor = 2.
                self.moe.shared_experts = nn.Linear(12, 12, bias=False)

            def forward(self, input_ids, attention_mask=None):
                return self.moe(self.embedding(input_ids))

        base = SyntheticDeepseek().eval()
        with torch.no_grad():
            base.moe.gate.weight.zero_()
            for expert in base.moe.experts:
                expert.weight.copy_(torch.eye(12))
            base.moe.shared_experts.weight.copy_(torch.eye(12))
        converted = convert_model(
            base, device="cpu", expert_pool_slots=1,
            clusters={"moe": ExpertClusters(((0, 1), (2, 3), (4,)))},
        )
        block = converted.blocks["moe"]
        with torch.no_grad():
            for node in block.council.nodes:
                node.weight.zero_()
                node.bias.copy_(torch.tensor([20., -20., -20.]))
        result = converted(input_ids=torch.tensor([[1, 4]]))
        self.assertEqual(result.shape, (1, 2, 12))
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(result, 3 * base.embedding(torch.tensor([[1, 4]])))

    def test_interrupt_is_nonblocking_and_releases_pooled_weights(self):
        converted = convert_model(tiny_mixtral(), expert_pool_slots=1, device="cpu")
        block = next(iter(converted.blocks.values()))
        entered, resume = threading.Event(), threading.Event()
        errors = []

        def pause(module, args):
            if not entered.is_set():
                entered.set()
                if not resume.wait(timeout=5):
                    raise RuntimeError("Test worker was not resumed")

        hooks = [expert.register_forward_pre_hook(pause) for expert in block.experts]

        def worker():
            try:
                converted(input_ids=torch.tensor([[1, 4, 7]]))
            except Exception as error:
                errors.append(error)

        thread = threading.Thread(target=worker)
        thread.start()
        try:
            self.assertTrue(entered.wait(timeout=5))
            converted.interrupt()
            with self.assertRaises(RuntimeError):
                converted(input_ids=torch.tensor([[1, 4]]))
        finally:
            resume.set()
            thread.join(timeout=5)
            for hook in hooks:
                hook.remove()
        self.assertFalse(thread.is_alive())
        self.assertTrue(any(isinstance(error, RoutingInterrupted) for error in errors))
        self.assertIsNone(block.state)
        self.assertEqual(block.expert_pool.slab.available, 1)
        converted(input_ids=torch.tensor([[1, 4]]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA hardware unavailable")
    def test_cuda_offload_runs_without_gpu_expert_masters(self):
        converted = convert_model(tiny_mixtral().half(), device="cuda", expert_pool_slots=1)
        block = next(iter(converted.blocks.values()))
        self.assertEqual(block.gate.weight.device.type, "cuda")
        self.assertTrue(all(p.device.type == "cpu" and p.is_pinned() for p in block.experts.parameters()))
        result = converted(input_ids=torch.tensor([[1, 4]], device="cuda"))
        self.assertTrue(torch.isfinite(result.logits).all())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
