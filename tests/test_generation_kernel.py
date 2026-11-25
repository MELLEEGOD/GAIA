"""FP16 projection, real Qwen interception, regional KV lifetime and restoration."""

import os
import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from moe2council.generation_kernel import RegionalQwenKernel, RegionalKVCache, greedy_generate
from moe2council.native_slab import RingPageManager


def tiny_model(device="cpu", dtype=torch.float16):
    torch.manual_seed(91)
    config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                         max_position_embeddings=64, eos_token_id=None, pad_token_id=0,
                         attention_dropout=0., use_sliding_window=False, attn_implementation="sdpa")
    return Qwen2ForCausalLM(config).to(device=device, dtype=dtype).eval()


class Contracts:
    device = "cpu"
    backend = "torch"

    @torch.inference_mode()
    def test_multihead_strided_kv_and_layer_outputs_match_stock(self):
        torch.manual_seed(19)
        config = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                            max_position_embeddings=64, attention_dropout=0.,
                            use_sliding_window=False, attn_implementation="sdpa")
        model = Qwen2ForCausalLM(config).to(device=self.device, dtype=torch.float16).eval()
        cache = RegionalKVCache(config, 12, 2, device=self.device, dtype=torch.float16,
                                backend=self.backend)
        # Distinct heads and non-unit feature strides catch flattened/transposed copies.
        key = torch.arange(160, device=self.device, dtype=torch.float16).view(1, 5, 2, 16)
        key = key.transpose(1, 2)[..., ::2]
        value = (key + 11).transpose(1, 2).contiguous().transpose(1, 2)
        for start, end in ((0, 3), (3, 5)):
            k, v = cache.update(key[:, :, start:end], value[:, :, start:end], 0,
                                {"cache_position": cache.positions[start:end]})
            torch.testing.assert_close(k, key[:, :, :end], atol=0, rtol=0)
            torch.testing.assert_close(v, value[:, :, :end], atol=0, rtol=0)
        ids = torch.tensor([[1, 4, 5, 7, 9]], device=self.device)
        baseline, past = [], None
        inputs = [ids, ids[:, :1], ids[:, 1:2], ids[:, 2:3]]
        for current in inputs:
            output = model(current, past_key_values=past, use_cache=True, output_hidden_states=True)
            past = output.past_key_values
            baseline.append(output)
        with RegionalQwenKernel(model, capacity=12, page_size=2, backend=self.backend) as kernel:
            for current, expected in zip(inputs, baseline):
                output = model(current, past_key_values=kernel.cache, use_cache=True,
                               cache_position=kernel.cache.step_positions(current.shape[1]),
                               output_hidden_states=True)
                for actual, reference in zip(output.hidden_states, expected.hidden_states):
                    self.assertEqual(actual.dtype, torch.float16)
                    torch.testing.assert_close(actual, reference, atol=.002, rtol=.002)
                torch.testing.assert_close(output.logits, expected.logits, atol=.002, rtol=.002)
            kernel.verify()

    def test_half_projection_rows_and_precision_validation(self):
        slab = RingPageManager(2, 5, 7, device=self.device, backend=self.backend, dtype=torch.float16)
        self.assertEqual(slab.pointer(1) - slab.pointer(0), 5 * 7 * 2)
        weights = torch.randn(5, 7, device=self.device, dtype=torch.float16)
        hidden = torch.randn(3, 7, device=self.device, dtype=torch.float16)
        slab.copy(1, weights)
        slab.activate(1)
        torch.testing.assert_close(slab.forward(hidden), hidden @ weights.T, atol=.002, rtol=.002)
        self.assertEqual(slab.forward(hidden).dtype, torch.float16)
        slab.zero(0)
        slab.write_rows(0, 2, weights[:2])
        torch.testing.assert_close(slab.view(0)[2:4], weights[:2])
        self.assertEqual(slab.view(0)[:2].count_nonzero().item(), 0)
        with self.assertRaises(ValueError):
            slab.forward(hidden.float())
        with self.assertRaises(ValueError):
            slab.write_rows(0, 4, weights[:2])
        with self.assertRaises(ValueError):
            slab.write_rows(0, 0, slab.view(0))

    @torch.inference_mode()
    def test_kv_history_spans_pages_and_aliases_native_bank(self):
        model = tiny_model(self.device)
        cache = RegionalKVCache(model.config, 6, 2, device=self.device,
                                dtype=torch.float16, backend=self.backend)
        key = torch.arange(40, device=self.device, dtype=torch.float16).view(1, 1, 5, 8)
        value = key + 3
        cache.update(key[:, :, :3], value[:, :, :3], 0,
                     {"cache_position": torch.arange(3, device=self.device)})
        k, v = cache.update(key[:, :, 3:], value[:, :, 3:], 0,
                            {"cache_position": torch.arange(3, 5, device=self.device)})
        torch.testing.assert_close(k, key)
        torch.testing.assert_close(v, value)
        self.assertEqual(k.untyped_storage().data_ptr(), cache.keys[0].pointer(0))
        self.assertEqual(cache.get_seq_length(), 5)
        with self.assertRaises(ValueError):
            cache.update(key[:, :, :1], value[:, :, :1], 0,
                         {"cache_position": torch.tensor([0], device=self.device)})
        with self.assertRaises(ValueError):
            cache.update(key[:, :, :2], value[:, :, :2], 0)
        self.assertEqual(cache.get_seq_length(), 5)

    @torch.inference_mode()
    def test_prefill_decode_matches_qwen_and_restores_modules(self):
        model = tiny_model(self.device)
        ids = torch.tensor([[1, 4, 5, 7, 9]], device=self.device)
        expected = model.generate(input_ids=ids, max_new_tokens=6, do_sample=False)[:, ids.shape[1]:]
        baseline_logits = model(input_ids=ids).logits
        original = model.model.layers[0].self_attn.k_proj
        handoffs = []
        kernel = RegionalQwenKernel(model, capacity=16, page_size=2, regions=3,
                                    backend=self.backend, on_handoff=handoffs.append)
        with kernel:
            # Check real pretrained projection substitution before decode.
            generated = greedy_generate(model, ids, kernel, max_new_tokens=6)
            metrics = kernel.verify()
            self.assertEqual(metrics["processed_input_tokens"], 10)
            self.assertEqual(metrics["kv_update_calls"], 2 * 6)
            self.assertEqual(metrics["slab_dtype"], "torch.float16")
            self.assertGreater(metrics["projection_kernel_calls"], 0)
            self.assertEqual([m["active_ring"] for m in handoffs], [0, 1, 2, 0, 1])
            self.assertEqual([m["token_position"] for m in handoffs], [0, 2, 4, 6, 8])
            torch.testing.assert_close(kernel.context.storage().view(-1, 16)[:5],
                                       model.model.embed_tokens.weight[ids[0]])
        self.assertIs(model.model.layers[0].self_attn.k_proj, original)
        self.assertEqual(generated, expected[0].tolist())
        torch.testing.assert_close(model(input_ids=ids).logits, baseline_logits)
        with self.assertRaises(RuntimeError):
            kernel.__enter__()

    def test_exception_restores_original_projection_and_hook(self):
        model = tiny_model(self.device)
        original = model.model.layers[0].self_attn.k_proj
        kernel = RegionalQwenKernel(model, capacity=4, backend=self.backend)
        with self.assertRaisesRegex(RuntimeError, "test"):
            with kernel:
                raise RuntimeError("test")
        self.assertIs(model.model.layers[0].self_attn.k_proj, original)
        self.assertEqual(len(model.model.embed_tokens._forward_hooks), 0)


class ReferenceGenerationTest(Contracts, unittest.TestCase):
    pass


@unittest.skipUnless(torch.cuda.is_available() and os.getenv("MOE2COUNCIL_TEST_NATIVE") == "1",
                     "Enable native tests with CUDA and MOE2COUNCIL_TEST_NATIVE=1")
class NativeGenerationTest(Contracts, unittest.TestCase):
    device = "cuda"
    backend = "native"

    @torch.inference_mode()
    def test_graph_decode_matches_eager_across_regional_handoffs(self):
        config = tiny_model(self.device).config
        config.num_key_value_heads = 2
        model = Qwen2ForCausalLM(config).to(device=self.device, dtype=torch.float16).eval()
        ids = torch.tensor([[1, 4, 5, 7, 9]], device=self.device)
        expected = greedy_generate(model, ids, max_new_tokens=8)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), RegionalQwenKernel(model, capacity=16, page_size=2) as kernel:
            kernel.prepare_decode_graphs()
            self.assertEqual(kernel.cache.get_seq_length(), 0)
            actual = greedy_generate(model, ids, kernel, max_new_tokens=8)
            metrics = kernel.verify()
            torch.cuda.synchronize()
            self.assertEqual(actual, expected)
            self.assertEqual(metrics["kv_update_calls"], 16)
            self.assertEqual(metrics["projection_kernel_calls"], 32)
            self.assertEqual([h["active_ring"] for h in kernel.handoffs], [0, 1, 2, 0, 1, 2])
            processed = torch.cat((ids, torch.tensor([expected[:-1]], device=self.device)), dim=1)
            torch.testing.assert_close(kernel.context.storage()[:, :12],
                                       model.model.embed_tokens.weight[processed], atol=0, rtol=0)
        with torch.cuda.stream(stream), RegionalQwenKernel(model, capacity=16, page_size=2) as kernel:
            kernel.prepare_decode_graphs()
            eos = expected[2]
            actual = greedy_generate(model, ids, kernel, max_new_tokens=8, eos_token_ids=(eos,))
            self.assertEqual(actual, expected[:expected.index(eos) + 1])
            self.assertEqual(kernel.cache.get_seq_length(), ids.shape[1] + len(actual) - 1)
            kernel.verify()


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
