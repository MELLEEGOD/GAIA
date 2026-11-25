"""Text intent pooling uses only the existing model table and CPU temporaries."""

import unittest
import gc
from http.client import HTTPConnection
import json
import os
from pathlib import Path
from threading import Thread

import torch

from examples.serve_council import MockTokenizer, make_tiny_qwen
from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest
from moe2council.http_server import CouncilHTTPServer
from moe2council.text_intents import encode_intent_seeds, encode_intent_text


class TextEncoderTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model, self.tokenizer = make_tiny_qwen("cpu"), MockTokenizer()

    def test_normalized_mean_includes_repeated_tokens(self):
        ids = torch.tensor([1, 2, 1, 3])
        expected = self.model.get_input_embeddings().weight.detach()[ids].float().mean(0)
        expected /= expected.norm()
        actual = encode_intent_text(self.model, self.tokenizer, "tok_1 tok_2 tok_1 tok_3")
        torch.testing.assert_close(torch.tensor(actual), expected)
        self.assertAlmostEqual(torch.tensor(actual).norm().item(), 1., places=6)
        self.assertEqual(actual, encode_intent_text(self.model, self.tokenizer, "tok_1 tok_2 tok_1 tok_3"))

    def test_seed_texts_have_equal_weight_and_validation_is_strict(self):
        texts = ["tok_1 tok_2 tok_1", "tok_3"]
        expected = torch.tensor([encode_intent_text(self.model, self.tokenizer, text) for text in texts]).mean(0)
        expected /= expected.norm()
        torch.testing.assert_close(torch.tensor(encode_intent_seeds(self.model, self.tokenizer, texts)), expected)
        for value in ([], [""], ["valid", None], 123):
            with self.subTest(value=value), self.assertRaises(ValueError):
                encode_intent_seeds(self.model, self.tokenizer, value)
        with self.assertRaises(ValueError):
            encode_intent_text(self.model, None, "hello")
        with torch.no_grad():
            self.model.get_input_embeddings().weight.zero_()
        with self.assertRaises(ValueError):
            encode_intent_text(self.model, self.tokenizer, "tok_1")


class TextRoutingTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.engine = CouncilEngine(make_tiny_qwen("cpu"), MockTokenizer(), CouncilEngineConfig(
            capacity=64, regions=1, device="cpu", backend="torch", auto_intent=True))

    def tearDown(self):
        for session in tuple(self.engine._sessions):
            self.engine.close_session(session)
        for ring in tuple(self.engine._ring_pages):
            self.engine.evict_ring(ring)

    def test_text_registration_auto_routing_priority_and_dynamic_genesis(self):
        self.assertEqual(self.engine.register_intent_text("one", ["tok_1"], ring_id=0), 0)
        self.assertEqual(self.engine.register_intent_text("two", "tok_2", ring_id=2), 2)
        result = self.engine.generate(GenerationRequest(prompt="tok_2", max_new_tokens=2, session_id="auto"))
        self.assertEqual(result.routed_ring, 2)
        self.assertEqual(self.engine._sessions["auto"]["kernel"].intent_ring, 2)
        self.engine.close_session("auto")
        self.assertIn(2, self.engine._ring_pages)
        self.assertIn(2, self.engine.intent_matcher.prototype_snapshot())
        explicit = self.engine.generate(GenerationRequest(prompt="tok_2", max_new_tokens=2, intent_label="one", session_id="explicit"))
        self.assertEqual(explicit.routed_ring, 0)
        novel = self.engine.generate(GenerationRequest(prompt="tok_3", max_new_tokens=2, session_id="novel"))
        self.assertTrue(novel.is_new_ring)
        self.assertEqual(novel.routed_ring, 3)
        self.engine.close_session("novel")
        self.assertNotIn(3, self.engine.intent_matcher.prototype_snapshot())
        self.engine.evict_ring(2)
        self.assertNotIn("two", self.engine._intent_labels)

    def test_bad_final_prototype_does_not_mutate_catalog_and_snapshots_are_owned(self):
        self.engine.register_intent_text("one", "tok_1", ring_id=0)
        before, pages = self.engine.list_intents(), set(self.engine._ring_pages)
        with self.assertRaises(ValueError):
            self.engine.register_intents([dict(label="new", seed_texts=["tok_2"], ring_id=9),
                                          dict(label="bad", embedding=[1., 0.], ring_id=10)])
        with self.assertRaises(ValueError):
            self.engine.register_intents([dict(label="large", seed_texts=["tok_2"], ring_id=2**31)])
        self.assertEqual(self.engine.list_intents(), before)
        self.assertEqual(set(self.engine._ring_pages), pages)
        before[0]["seed_texts"].append("changed")
        before[0]["embedding"][0] = 123
        self.assertEqual(self.engine.list_intents()[0]["seed_texts"], ["tok_1"])
        self.assertNotEqual(self.engine.list_intents()[0]["embedding"][0], 123)


@unittest.skipUnless(torch.cuda.is_available() and os.getenv("MOE2COUNCIL_TEST_NATIVE") == "1", "Native CUDA opt-in")
class NativeTextRoutingTest(unittest.TestCase):
    @torch.inference_mode()
    def check_model(self, model, tokenizer, seed, novel):
        from benchmarks.benchmark_streaming_sessions import memory, drift
        engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(capacity=128, regions=1,
            device="cuda", backend="native", rank=4, target_layers=(-2, -1), trigger_mode="always", auto_intent=True))
        self.assertEqual(engine.backend, "native")
        engine.register_intent_text("known", [seed], ring_id=0)
        patches = [dict(target_layer=layer, a=torch.linspace(-.02, .02, 4 * layout["in_features"]).view(4, -1),
                        b=torch.linspace(-.02, .02, 4 * layout["out_features"]).view(-1, 4))
                   for (layer, _), layout in engine._adapter_layouts.items()]
        engine.patch_bundle(0, patches, version=7, wait=True)
        engine.get_marker(0)
        encode_intent_text(model, tokenizer, seed)
        torch.cuda.synchronize()
        before = memory()
        torch.cuda.reset_peak_memory_stats()
        encode_intent_text(model, tokenizer, seed)
        self.assertEqual(torch.cuda.max_memory_allocated(), before["allocated"])
        self.assertEqual(drift(before, memory()), dict(allocated=0, reserved=0, device_used=0))
        self.assertLess(engine.intent_matcher.match(encode_intent_text(model, tokenizer, novel))[1], .85)
        server = CouncilHTTPServer(("127.0.0.1", 0), engine, model_id="text-test")
        thread = Thread(target=server.serve_forever, kwargs=dict(poll_interval=.01), daemon=True)
        thread.start()

        def request(text, session, intent=None):
            connection = HTTPConnection(*server.server_address, timeout=120)
            try:
                body = dict(model="text-test", messages=[dict(role="user", content=text)], max_tokens=4)
                headers = {"Content-Type": "application/json", "X-Council-Session": session}
                if intent is not None:
                    headers["X-Council-Intent"] = intent
                connection.request("POST", "/v1/chat/completions", json.dumps(body), headers)
                response = connection.getresponse()
                data = json.loads(response.read())
                self.assertEqual(response.status, 200, data)
                return data
            finally:
                connection.close()

        def snapshot(session):
            kernel = engine._sessions[session]["kernel"]
            return kernel.intent_ring, engine.allocator.run_on_compute_stream(lambda: kernel.last_decode_logits.cpu())

        def cycle():
            try:
                automatic = request(seed, "auto")
                ring, logits = server.inference_worker.submit(snapshot, "auto").result(30)
                self.assertEqual(ring, 0)
                server.inference_worker.submit(server.close_session, "auto").result(30)
                explicit = request(seed, "explicit", "known")
                ring, reference = server.inference_worker.submit(snapshot, "explicit").result(30)
                self.assertEqual(ring, 0)
                self.assertEqual(automatic["choices"], explicit["choices"])
                torch.testing.assert_close(logits, reference, rtol=0, atol=0)
                for layer in (-2, -1):
                    self.assertEqual(engine.get_marker(0, target_layer=layer), 7)
                server.inference_worker.submit(server.close_session, "explicit").result(30)
                request(novel, "novel")
                ring, _ = server.inference_worker.submit(snapshot, "novel").result(30)
                self.assertNotEqual(ring, 0)
            finally:
                for session in tuple(engine._sessions):
                    server.inference_worker.submit(server.close_session, session).result(30)

        try:
            cycle()
            before = memory()
            cycle()
            self.assertEqual(drift(before, memory()), dict(allocated=0, reserved=0, device_used=0))
        finally:
            server.shutdown()
            thread.join(30)
            server.server_close()
            for ring in tuple(engine._ring_pages):
                engine.evict_ring(ring)
            del engine
            gc.collect()

    def test_tiny_plain_http_routing_without_extra_vram(self):
        self.check_model(make_tiny_qwen("cuda"), MockTokenizer(), "tok_1", "tok_3")

    @unittest.skipUnless(os.getenv("MOE2COUNCIL_TEST_REAL_WEIGHTS") == "1", "Cached real-weight opt-in")
    def test_real_plain_http_routing_without_extra_vram(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        cache = Path(__file__).resolve().parents[1] / ".model-cache/hub"
        model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir=cache, local_files_only=True,
            torch_dtype=torch.float16, device_map="cuda", attn_implementation="sdpa").eval()
        self.check_model(model, tokenizer, "Write Python code to sort numbers.", "Describe a delicious tomato pasta recipe.")


if __name__ == "__main__":
    unittest.main()
