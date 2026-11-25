"""Teacher-forced intent transitions must preserve complete FP16 logits and graph identity."""

import gc
import os
from pathlib import Path
import unittest

import torch
from transformers import AutoModelForCausalLM

from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest, LiveRankOneProjection
from moe2council.native_slab import load_native
from tests.test_live_lora_and_nrem import tiny_qwen


@unittest.skipUnless(torch.cuda.is_available() and os.getenv("MOE2COUNCIL_TEST_NATIVE") == "1",
                     "Enable native CUDA tests")
class IntentGraphParityTest(unittest.TestCase):
    @torch.inference_mode()
    def check_model(self, model):
        allocator = load_native().StaticSlabAllocator(page_bytes=64 * 1024 * 1024)
        engine = CouncilEngine(model, config=CouncilEngineConfig(
            capacity=32, regions=2, page_size=2, device="cuda", backend="native",
            trigger_mode="always"), allocator=allocator)
        original = model.model.layers[-1].mlp.down_proj
        a = torch.linspace(-.1, .1, original.in_features)
        b = torch.linspace(-.1, .1, original.out_features)
        engine.patch_adapter(0, a, b, wait=True)
        engine.patch_adapter(1, -a, b, wait=True)
        ids = torch.tensor([[4]], device="cuda")
        torch.cuda.synchronize()

        # Stock eager Qwen is independent of the intercepted context/KV implementation.
        expected, past = [], None
        for ring in (0, 1, 0, 1):
            model.model.layers[-1].mlp.down_proj = LiveRankOneProjection(
                original, engine._ring_pages[ring], trigger_mode="always")
            for _ in range(2):
                output = model(input_ids=ids, past_key_values=past, use_cache=True,
                               num_logits_to_keep=1)
                past = output.past_key_values
                expected.append(output.logits[:, -1].cpu())
        model.model.layers[-1].mlp.down_proj = original
        del output, past

        def run():
            with engine.create_kernel() as kernel:
                engine._sessions["parity"] = {"kernel": kernel, "rings": {0, 1, 2}}
                kernel.prepare_decode_graphs()
                graph = kernel._intent_decode_graph[0]
                buffers = [p.data_ptr() for p in kernel._intent_decode_pages]
                # Admission after capture must not require another graph or device buffer.
                engine.acquire_ring(2)
                engine.patch_adapter(2, -a, b, wait=True)
                index = 0
                for ring in (0, 1, 0, 2):
                    kernel.select_intent(ring)
                    for step in range(2):
                        if step == 0:
                            output = model(input_ids=ids, past_key_values=kernel.cache,
                                           cache_position=kernel.cache.step_positions(1),
                                           use_cache=True, num_logits_to_keep=1)
                            logits = output.logits[:, -1]
                            token = logits.argmax(-1)
                        else:
                            del token
                            before = torch.cuda.memory_allocated()
                            token = kernel.replay_decode(ids)
                            self.assertEqual(torch.cuda.memory_allocated(), before)
                            logits = kernel.last_decode_logits
                        torch.testing.assert_close(logits.cpu(), expected[index], atol=.02, rtol=.02)
                        self.assertEqual(token.item(), expected[index].argmax(-1).item())
                        index += 1
                    self.assertIs(kernel._intent_decode_graph[0], graph)
                    self.assertEqual([p.data_ptr() for p in kernel._intent_decode_pages], buffers)
                kernel.verify()
                self.assertEqual([h["active_ring"] for h in kernel.handoffs], [0, 1, 0, 2])
                self.assertEqual(kernel.handoffs[1]["previous_ring"], 0)

        try:
            allocator.run_on_compute_stream(run)
            engine.close_session("parity")
            engine.register_intent("zero", 0, [1., 0.])
            engine.register_intent("one", 1, [0., 1.])

            def session():
                try:
                    for label in ("zero", "one", "zero"):
                        list(engine.generate_stream(GenerationRequest(
                            input_ids=ids, max_new_tokens=2, session_id="memory", intent_label=label)))
                finally:
                    engine.close_session("memory")

            from benchmarks.benchmark_streaming_sessions import memory, drift
            session()
            before = memory()
            session()
            self.assertEqual(drift(before, memory()), dict(allocated=0, reserved=0, device_used=0))
        finally:
            model.model.layers[-1].mlp.down_proj = original
            engine.close_session("parity")
            for ring in tuple(engine._ring_pages):
                engine.evict_ring(ring)
            del engine
            gc.collect()

    def test_tiny_qwen_intent_logits(self):
        self.check_model(tiny_qwen("cuda"))

    @unittest.skipUnless(os.getenv("MOE2COUNCIL_TEST_REAL_WEIGHTS") == "1", "Opt in to cached real Qwen weights")
    def test_real_qwen_intent_logits(self):
        model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-1.5B-Instruct", cache_dir=Path(__file__).resolve().parents[1] / ".model-cache/hub",
            local_files_only=True, torch_dtype=torch.float16, device_map="cuda",
            attn_implementation="sdpa").eval()
        self.check_model(model)


if __name__ == "__main__":
    unittest.main()
