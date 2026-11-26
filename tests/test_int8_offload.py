"""Host compression preserves the FP16 attention tier and bounded memory ownership."""

import gc
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
import unittest

import torch

from examples.serve_council import MockTokenizer, make_tiny_qwen
from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest
from moe2council.session_cache import HostStatePool


class Int8OffloadTest(unittest.TestCase):
    def test_real_geometry_frame_reduction_includes_scales_context_and_logits(self):
        kernel = SimpleNamespace(cache=SimpleNamespace(keys=[None] * 28, heads=2, capacity=512, head_dim=128),
            model=SimpleNamespace(config=SimpleNamespace(hidden_size=1536, vocab_size=151936)),
            context=SimpleNamespace(dtype=torch.float16, device=torch.device('cpu')),
            last_decode_logits=torch.empty(1, dtype=torch.float16))
        fp16 = HostStatePool(kernel, 0, 2)
        int8 = HostStatePool(kernel, 0, 2, 'int8')
        self.assertGreaterEqual(fp16.frame_bytes / int8.frame_bytes, 1.7)
        self.assertEqual(int8.fp16_frame_bytes, fp16.frame_bytes)
        self.assertEqual(int8.reserved_bytes, 0)

    def test_cpu_quantization_zero_subnormals_extremes_and_prefix_storage(self):
        torch.set_num_threads(1)
        engine = CouncilEngine(make_tiny_qwen(), MockTokenizer(), CouncilEngineConfig(
            device='cpu', backend='torch', capacity=64, regions=1, kv_offload_dtype='int8'))
        try:
            for index, sid in enumerate(('a', 'b', 'c', 'a', 'b', 'c')):
                engine.generate(GenerationRequest(input_ids=torch.tensor([[1, 4, 5]]), max_new_tokens=3,
                    session_id=sid, shared_prefix=(1, 4) if sid not in engine._sessions else (), prompt_cache_key='tenant'))
            pool = engine.session_cache.pool
            values = torch.zeros((pool.heads, pool.capacity, pool.dim), dtype=torch.float16)
            values[:, 1, :4] = torch.tensor([-65504., 65504., -1., 1.], dtype=torch.float16)
            values[:, 2] = 2**-24
            pool.quantize(values, 3)
            restored = torch.ones_like(values)
            pool.dequantize(restored, 3)
            self.assertTrue(torch.isfinite(restored).all())
            self.assertEqual(restored[:, 0].abs().max().item(), 0)
            self.assertTrue(torch.equal(restored[:, 3:], torch.ones_like(restored[:, 3:])))
            error = (restored[:, :3].float() - values[:, :3].float()).abs()
            self.assertTrue((error <= pool.scales[:, :3, None].float() * .501 + 16).all())
            status = engine.session_cache.status()
            self.assertEqual(status['kv_offload_dtype'], 'int8')
            self.assertGreater(status['host_saved_bytes'], 0)
            self.assertGreaterEqual(status['prefix_hits'], 2)
            self.assertEqual(len(engine.session_cache.slots), 1)
            self.assertLessEqual(status['host_bytes'], status['max_host_bytes'])
        finally:
            for sid in tuple(engine._sessions):
                engine.close_session(sid)
            for ring in tuple(engine._ring_pages):
                engine.evict_ring(ring)


@unittest.skipUnless(torch.cuda.is_available() and os.getenv('MOE2COUNCIL_TEST_NATIVE') == '1', 'Native CUDA opt-in')
class NativeInt8OffloadTest(unittest.TestCase):
    def check_codec(self, real=False):
        from benchmarks.benchmark_full_model_sessions import probe
        from benchmarks.benchmark_streaming_sessions import memory, drift
        torch.set_num_threads(1)
        if real:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            root = Path(__file__).resolve().parents[1]
            model_id = 'Qwen/Qwen2.5-1.5B-Instruct'
            tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=root / '.model-cache/hub', local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir=root / '.model-cache/hub',
                local_files_only=True, torch_dtype=torch.float16, device_map='cuda', attn_implementation='sdpa').eval()
        else:
            from transformers import Qwen2Config, Qwen2ForCausalLM
            torch.manual_seed(42)
            config = Qwen2Config(vocab_size=32, hidden_size=256, intermediate_size=512,
                num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=2,
                max_position_embeddings=64, eos_token_id=None, pad_token_id=0, attention_dropout=0.,
                use_sliding_window=False, attn_implementation='sdpa')
            model, tokenizer = Qwen2ForCausalLM(config).to(device='cuda', dtype=torch.float16).eval(), MockTokenizer()
        engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(device='cuda', backend='native',
            capacity=512 if real else 64, regions=1, max_offloaded_sessions=2, kv_offload_dtype='int8'))
        pools = []
        kernel = fp16 = int8 = ids = None
        torch.cuda.reset_peak_memory_stats()
        try:
            ids = (tokenizer.apply_chat_template([dict(role='system', content='You are a precise assistant.'),
                dict(role='user', content='Read this passage and summarize it: ' +
                    'The council stores session state in bounded memory and restores context before decoding. ' * 12)],
                add_generation_prompt=True, return_tensors='pt').to('cuda') if real
                else torch.tensor([[1, 4] * 8 + [5]], device='cuda'))
            engine.generate(GenerationRequest(input_ids=ids, max_new_tokens=4, session_id='source'))
            kernel = engine._sessions['source']['kernel']
            expected = probe(engine, 'source', 0).clone()
            with engine.compute_stream_context():
                fp16 = HostStatePool(kernel, engine.config.max_host_bytes, 2)
                int8 = engine.session_cache.pool
                pools = [fp16, int8]
                original = fp16.snapshot(kernel)
                fp16.restore(kernel, original)
            self.assertTrue(torch.equal(probe(engine, 'source', 0), expected), 'FP16 replay control')
            with engine.compute_stream_context():
                expected_kv = [kernel.cache.bank_view(layer, kind)[:, :kernel.cache.get_seq_length()].cpu().clone()
                               for layer in range(len(kernel.cache.keys)) for kind in (0, 1)]
                compressed = int8.snapshot(kernel)
                int8.restore(kernel, compressed)
                actual_kv = [kernel.cache.bank_view(layer, kind)[:, :kernel.cache.get_seq_length()].cpu().clone()
                             for layer in range(len(kernel.cache.keys)) for kind in (0, 1)]
            actual = probe(engine, 'source', 0)
            cosine = torch.nn.functional.cosine_similarity(expected.float(), actual.float()).item()
            max_error = (expected.float() - actual.float()).abs().max().item()
            kv_error = max((a.float() - b.float()).abs().max().item() for a, b in zip(expected_kv, actual_kv))
            kv_cosine = min(torch.nn.functional.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0).item()
                            for a, b in zip(expected_kv, actual_kv))
            print('Reload fidelity:', dict(logit_cosine=cosine, max_logit_error=max_error, kv_error=kv_error, kv_cosine=kv_cosine), flush=True)
            self.assertGreaterEqual(cosine, .999)
            self.assertLessEqual(max_error, .25)
            timings = {dtype: [] for dtype in ('fp16', 'int8')}
            def cycle(record=False):
                for name, pool in zip(timings, pools):
                    with engine.compute_stream_context():
                        fp16.restore(kernel, original)
                        start = perf_counter()
                        state = pool.snapshot(kernel)
                        pool.restore(kernel, state)
                        elapsed = (perf_counter() - start) * 1000
                        pool.release(state.slot)
                        if record:
                            timings[name].append(elapsed)
            cycle()
            cycle()
            before = memory()
            for _ in range(4):
                cycle(True)
                self.assertEqual(drift(before, memory()), dict(allocated=0, reserved=0, device_used=0))
            with engine.compute_stream_context():
                pointer = kernel.pointers()
            graphs = [id(graph) for graph, _ in kernel.decode_graphs]
            with engine.compute_stream_context():
                fp16.release(original.slot)
                int8.release(compressed.slot)
            # Exercise the production manager's eviction and prefix paths after direct codec proof.
            for round_ in range(3):
                for sid in ('a', 'b', 'c', 'a', 'c', 'b'):
                    retained = sid in engine._sessions
                    engine.generate(GenerationRequest(input_ids=torch.tensor([[5]], device='cuda') if retained else ids,
                        max_new_tokens=4, session_id=sid,
                        shared_prefix=() if retained else tuple(ids[0, :-1].tolist()), prompt_cache_key='codec'))
                for sid in tuple(engine._sessions):
                    engine.close_session(sid)
                if round_ == 0:
                    before = memory()
                else:
                    self.assertEqual(drift(before, memory()), dict(allocated=0, reserved=0, device_used=0))
            with engine.compute_stream_context():
                self.assertEqual(kernel.pointers(), pointer)
            self.assertEqual([id(graph) for graph, _ in kernel.decode_graphs], graphs)
            result = dict(frame_ratio=fp16.frame_bytes / int8.frame_bytes,
                arena_ratio=fp16.reserved_bytes / int8.reserved_bytes, cosine=cosine, max_logit_error=max_error,
                swap_ms={name: median(values) for name, values in timings.items()},
                tracked_owned_peak_bytes=torch.cuda.max_memory_reserved() + engine.allocator.pool_bytes)
            self.assertLessEqual(result['tracked_owned_peak_bytes'], torch.cuda.get_device_properties('cuda').total_memory)
            print('INT8 offload qualification:', json.dumps(result), flush=True)
            self.assertGreaterEqual(result['frame_ratio'], 1.7)
            if real:
                self.assertGreaterEqual(result['arena_ratio'], 1.7)
                self.assertLessEqual(result['swap_ms']['int8'], result['swap_ms']['fp16'] * 1.3)
        finally:
            for sid in tuple(engine._sessions):
                engine.close_session(sid)
            for ring in tuple(engine._ring_pages):
                engine.evict_ring(ring)
            pools.clear()
            del kernel, fp16, int8, engine, model, ids
            gc.collect()
            torch.cuda.synchronize()

    def test_tiny_native_codec_swaps_prefixes_and_zero_drift(self):
        self.check_codec()

    def test_native_codec_extremes_rounding_and_validation(self):
        from moe2council.native_slab import load_native
        codec = load_native()
        bank = torch.tensor([[[0., 2**-24, -65504., 65504.], [1., -1., 2., -2.]]], dtype=torch.float16, device='cuda')
        original = bank.cpu()
        packed = torch.empty((1, 2, 6), dtype=torch.uint8, device='cuda')
        codec.kv_host_quantize(bank, packed, 2)
        codec.kv_host_restore(packed, bank, 2)
        actual = bank.cpu()
        self.assertTrue(torch.isfinite(actual).all())
        scale = (original.float().abs().amax(-1) / 127).clamp_min(2**-24).half().float()
        expected = ((original.float() / scale[..., None]).round().clamp(-127, 127) * scale[..., None]).clamp(-65504, 65504).half()
        self.assertTrue(torch.equal(actual, expected))
        for length in (-1, 3):
            with self.assertRaises(RuntimeError):
                codec.kv_host_quantize(bank, packed, length)
        with self.assertRaises(RuntimeError):
            codec.kv_host_quantize(bank, torch.empty(13, dtype=torch.uint8, device='cuda')[1:].view(1, 2, 6), 2)

    @unittest.skipUnless(os.getenv('MOE2COUNCIL_TEST_REAL_WEIGHTS') == '1', 'Cached real-weight opt-in')
    def test_real_qwen_int8_fidelity_memory_and_swap_latency(self):
        self.check_codec(True)


if __name__ == '__main__':
    unittest.main()
