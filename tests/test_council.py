"""Behavioral checks for routing invariants and the real HF integration."""

import unittest

import torch
from torch import nn
from transformers import MixtralConfig, MixtralForCausalLM

from moe2council import (
    CouncilMoEBlock, CouncilRing, ExpertClusters, RegionBridge,
    RoutingState, ScopeTracker, cluster_experts, convert_model,
)


def tiny_model():
    return MixtralForCausalLM(MixtralConfig(
        vocab_size=32, hidden_size=16, intermediate_size=24,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        num_local_experts=6, num_experts_per_tok=2,
        max_position_embeddings=64, bos_token_id=1, eos_token_id=None,
        pad_token_id=0, attn_implementation="eager",
    )).eval()


class ComponentsTest(unittest.TestCase):
    def test_weight_clustering_is_deterministic_and_nonempty(self):
        experts = nn.ModuleList([nn.Linear(4, 4, bias=False) for _ in range(6)])
        with torch.no_grad():
            for expert, value in zip(experts, [0, 0, 1, 1, 3, 3]):
                expert.weight.fill_(value)
        groups = cluster_experts(experts)
        self.assertEqual(groups, cluster_experts(experts))
        self.assertEqual({frozenset(g) for g in groups.groups},
                         {frozenset((0, 1)), frozenset((2, 3)), frozenset((4, 5))})
        with torch.no_grad():
            for expert in experts:
                expert.weight.zero_()
        cluster_experts(experts).validate(6)
        with self.assertRaises(ValueError):
            cluster_experts(experts, num_regions=7)
        with self.assertRaises(ValueError):
            ExpertClusters(((0, 1), (1, 2))).validate(3)

    def test_council_probability_contract(self):
        council = CouncilRing(8)
        probabilities = council(torch.randn(2, 8))
        self.assertEqual(probabilities.shape, (2, 3))
        torch.testing.assert_close(probabilities.sum(dim=-1), torch.ones(2))
        self.assertEqual(len(council.nodes), 6)

    def test_bridge_selects_and_fuses_only_collaborating_regions(self):
        bridge = RegionBridge(0.8)
        probabilities = torch.tensor([[0.9, 0.08, 0.02], [0.45, 0.4, 0.15]])
        active = bridge.select(probabilities)
        self.assertEqual(active.tolist(), [[True, False, False], [True, True, False]])
        values = torch.tensor([[[2.0], [8.0], [1000.0]], [[2.0], [8.0], [1000.0]]])
        expected = torch.tensor([[2.0], [(2 * 0.45 + 8 * 0.4) / 0.85]])
        torch.testing.assert_close(bridge(values, probabilities, active), expected)

    def test_scope_shift_is_per_row_and_padding_is_ignored(self):
        context = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        state = RoutingState(context.clone(), context.clone(), torch.ones(2, 3) / 3,
                             torch.ones(2, 3, dtype=torch.bool), torch.ones(2, dtype=torch.long))
        tracker = ScopeTracker(divergence_threshold=0.5, context_decay=0)
        changed = tracker.observe(state, -context, torch.tensor([True, False]))
        self.assertEqual(changed.tolist(), [True, False])
        torch.testing.assert_close(state.context[1], context[1])
        self.assertFalse(tracker.observe(state, context, torch.tensor([True, True])).any())


class IntegrationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.model = tiny_model()
        self.path = "model.layers.0.block_sparse_moe"
        self.partition = ExpertClusters(((0, 1), (2, 3), (4, 5)))
        self.converted = convert_model(
            self.model, clusters={self.path: self.partition},
            divergence_threshold=2.0,
        )
        self.block = self.converted.blocks[self.path]

    def force_first_region(self):
        with torch.no_grad():
            for node in self.block.council.nodes:
                node.weight.zero_()
                node.bias.copy_(torch.tensor([20.0, -20.0, -20.0]))

    def test_dispatch_stays_inside_selected_region(self):
        self.force_first_region()
        called = []
        hooks = [expert.register_forward_hook(
            lambda module, args, output, index=index: called.append(index)
        ) for index, expert in enumerate(self.block.experts)]
        try:
            output = self.converted(input_ids=torch.tensor([[1, 4, 7]]), output_router_logits=True)
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(set(called), {0, 1})
        self.assertTrue(torch.isfinite(output.logits).all())
        self.assertEqual(output.router_logits[0].shape, (3, 6))
        self.assertTrue((output.router_logits[0].softmax(-1)[:, 2:] < 1e-30).all())

    def test_actual_block_retains_and_changes_each_rows_region(self):
        self.block.scope = ScopeTracker(divergence_threshold=0.5, context_decay=0)
        with torch.no_grad():
            for node in self.block.council.nodes:
                node.weight.zero_()
                node.bias.zero_()
                node.weight[:, 0] = torch.tensor([10.0, -10.0, 0.0])
            token = torch.zeros(2, 1, 16)
            token[:, :, 0] = 1
            self.block.token_mask = torch.ones(2, 1, dtype=torch.bool)
            self.block(token)
            self.block(token)
            self.assertEqual(self.block.state.evaluations.tolist(), [1, 1])
            token[0, :, 0] = -1
            self.block(token)
            self.assertEqual(self.block.state.evaluations.tolist(), [2, 1])
            self.assertEqual(self.block.state.active_regions.tolist(),
                             [[False, True, False], [True, False, False]])
        self.block.reset()

    def test_block_fuses_regional_expert_outputs(self):
        probabilities = torch.tensor([0.45, 0.4, 0.15])
        with torch.no_grad():
            for node in self.block.council.nodes:
                node.weight.zero_()
                node.bias.copy_(probabilities.log())
            token = torch.randn(1, 1, 16)
            logits = self.block.gate(token[:, 0]).float()
            expected = torch.zeros(1, 16)
            for region in (0, 1):
                group = self.partition.groups[region]
                weights = logits[:, list(group)].softmax(-1)
                for slot, index in enumerate(group):
                    expected += self.block.experts[index](token[:, 0]) * weights[:, slot:slot+1] * probabilities[region] / 0.85
            self.block.token_mask = torch.ones(1, 1, dtype=torch.bool)
            actual, dispatch_logits = self.block(token)
            torch.testing.assert_close(actual[:, 0], expected)
            torch.testing.assert_close(dispatch_logits.softmax(-1).sum(-1), torch.ones(1))
            self.assertTrue((dispatch_logits.softmax(-1)[:, 4:] < 1e-30).all())
        self.block.reset()

    def test_generate_keeps_state_and_cleans_up(self):
        snapshots = []
        hook = self.block.register_forward_hook(
            lambda block, args, output: snapshots.append(block.state.evaluations.clone())
        )
        try:
            result = self.converted.generate(
                input_ids=torch.tensor([[1, 4, 7], [0, 1, 8]]),
                attention_mask=torch.tensor([[1, 1, 1], [0, 1, 1]]),
                max_new_tokens=3, do_sample=False,
            )
        finally:
            hook.remove()
        self.assertEqual(result.shape, (2, 6))
        self.assertEqual(len(snapshots), 3)
        self.assertTrue(all(s.tolist() == [1, 1] for s in snapshots))
        self.assertIsNone(self.block.state)
        self.assertIsNone(self.block.token_mask)

    def test_new_requests_are_independent_and_padding_does_not_seed_context(self):
        ids = torch.tensor([[1, 4, 7]])
        first = self.converted(input_ids=ids).logits
        self.converted(input_ids=torch.tensor([[1, 8, 2]]))
        again = self.converted(input_ids=ids).logits
        torch.testing.assert_close(first, again)
        padded = self.converted(
            input_ids=torch.tensor([[0, 0, 1, 4, 7]]),
            attention_mask=torch.tensor([[0, 0, 1, 1, 1]]),
        ).logits[:, -3:]
        torch.testing.assert_close(first, padded, atol=1e-6, rtol=1e-5)

    def test_errors_clear_state_and_unsupported_modes_are_rejected(self):
        with self.assertRaises(ValueError):
            self.converted(input_ids=torch.tensor([[1, 4]]), attention_mask=torch.zeros(1, 2))
        self.assertIsNone(self.block.state)
        self.assertIsNone(self.block.token_mask)
        self.assertEqual(len(self.model._forward_pre_hooks), 0)
        self.converted(input_ids=torch.tensor([[1, 4]]))
        for options in ({"num_beams": 2}, {"use_cache": False}, {"num_return_sequences": 2},
                        {"assistant_early_exit": 1}, {"prompt_lookup_num_tokens": 2},
                        {"dola_layers": "low"}):
            with self.assertRaises(ValueError):
                self.converted.generate(input_ids=torch.tensor([[1, 4]]), **options)
        with self.converted._request():
            with self.assertRaises(RuntimeError):
                self.converted(input_ids=torch.tensor([[1, 4]]))
        with self.assertRaises(ValueError):
            convert_model(self.model)

    def test_failed_conversion_does_not_replace_any_blocks(self):
        original = tiny_model()
        block = original.get_submodule(self.path)
        with self.assertRaises(ValueError):
            convert_model(original, clusters={self.path: ExpertClusters(((0, 1), (2, 3), (4,)))})
        self.assertIs(original.get_submodule(self.path), block)
        self.assertNotIsInstance(block, CouncilMoEBlock)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
