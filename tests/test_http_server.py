"""Real localhost HTTP/SSE contracts; real weights and CUDA remain explicit opt-ins."""

import gc
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import os
import tempfile
from pathlib import Path
from threading import Event, Thread
import time
import unittest
from unittest.mock import patch

import torch

from examples.serve_council import MockTokenizer, make_tiny_qwen
from moe2council import CouncilEngine, CouncilEngineConfig
from moe2council.http_server import CouncilHTTPServer


class HTTPServerTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model = make_tiny_qwen("cpu")
        self.engine = CouncilEngine(self.model, MockTokenizer(), CouncilEngineConfig(
            capacity=128, regions=2, device="cpu", backend="torch", rank=4,
            target_layers=(-2, -1), trigger_mode="always"))
        self.start_server()

    def start_server(self, **options):
        self.server = CouncilHTTPServer(("127.0.0.1", 0), self.engine, model_id="test-qwen", **options)
        self.thread = Thread(target=self.server.serve_forever, kwargs=dict(poll_interval=.01), daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.thread.join(10)
        self.server.server_close()
        self.assertFalse(self.thread.is_alive())
        self.assertEqual(self.engine._sessions, {})
        for ring in tuple(self.engine._ring_pages):
            self.engine.evict_ring(ring)
        gc.collect()

    def connect(self):
        return HTTPConnection(*self.server.server_address, timeout=30)

    def request(self, method, path, body=None, headers=None):
        connection = self.connect()
        try:
            connection.request(method, path, None if body is None else json.dumps(body),
                               dict({"Content-Type": "application/json"}, **(headers or {})))
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), json.loads(response.read())
        finally:
            connection.close()

    def completion(self, **kwargs):
        return dict(model="test-qwen", messages=[dict(role="user", content="Say hello")], max_tokens=3, **kwargs)

    def idle(self):
        self.assertTrue(self.server.generation_lock.acquire(timeout=10))
        self.server.generation_lock.release()

    def test_health_models_status_and_json_completion(self):
        status, _, health = self.request("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(health, dict(status="ready", backend="torch", device="cpu"))
        self.assertEqual(self.request("GET", "/v1/models")[2]["data"][0]["id"], "test-qwen")
        status, _, result = self.request("POST", "/v1/chat/completions", self.completion())
        self.assertEqual(status, 200)
        self.assertEqual(result["object"], "chat.completion")
        self.assertTrue(result["choices"][0]["message"]["content"])
        self.assertEqual(result["usage"]["completion_tokens"], 3)
        self.idle()
        telemetry = self.request("GET", "/v1/council/status")[2]
        self.assertEqual(telemetry["active_sessions"], [])
        self.assertEqual(telemetry["resident_rings"], [0, 1])
        self.assertEqual(telemetry["vram_bytes"], dict(allocated=0, reserved=0, device_used=0))

    def test_prompt_cache_key_namespaces_and_compression_metrics(self):
        messages = [dict(role='system', content='Keep this prefix'), dict(role='user', content='Hello')]
        for key in ('a', 'b', 'a'):
            status, _, result = self.request('POST', '/v1/chat/completions', dict(
                model='test-qwen', messages=messages, max_tokens=2, prompt_cache_key=key))
            self.assertEqual(status, 200)
        self.idle()
        cache = self.server.status()['session_cache']
        self.assertEqual(cache['prefix_hits'], 1)
        self.assertEqual(cache['prefix_misses'], 2)
        connection = self.connect()
        try:
            connection.request('GET', '/metrics')
            text = connection.getresponse().read().decode()
            self.assertIn('council_host_compression_ratio 1.0', text)
            self.assertIn('council_host_saved_bytes 0', text)
        finally:
            connection.close()
        self.assertEqual(self.request('POST', '/v1/chat/completions', self.completion(prompt_cache_key=42))[0], 400)

    def test_sse_matches_batch_and_ends_done_with_usage(self):
        expected = self.request("POST", "/v1/chat/completions", self.completion())[2]
        self.idle()
        connection = self.connect()
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(self.completion(
                stream=True, stream_options=dict(include_usage=True))), {"Content-Type": "application/json"})
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertIn("text/event-stream", response.getheader("Content-Type"))
            frames = [line[6:] for line in response.read().decode().splitlines() if line.startswith("data: ")]
            self.assertEqual(frames[-1], "[DONE]")
            rows = [json.loads(frame) for frame in frames[:-1]]
            self.assertEqual(rows[0]["choices"][0]["delta"]["role"], "assistant")
            text = "".join(choice["delta"].get("content", "") for row in rows for choice in row["choices"])
            self.assertEqual(text, expected["choices"][0]["message"]["content"])
            self.assertEqual(rows[-1]["usage"]["completion_tokens"], 3)
            self.assertEqual(rows[-2]["choices"][0]["finish_reason"], "length")
        finally:
            connection.close()
        self.idle()
        self.assertEqual(self.engine._sessions, {})

    def test_seeded_sampling_stop_holdback_usage_and_validation(self):
        params = dict(temperature=.7, top_p=.9, top_k=10, repetition_penalty=1.1, seed=17)
        body = dict(self.completion(**params), max_tokens=10)
        expected = self.request("POST", "/v1/chat/completions", body)[2]
        self.idle()
        stop = expected["choices"][0]["message"]["content"][:9]
        stopped = dict(body, stop=[stop], stream=True, stream_options=dict(include_usage=True))
        connection = self.connect()
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(stopped), {"Content-Type": "application/json"})
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            frames = [line[6:] for line in response.read().decode().splitlines() if line.startswith("data: ")]
            self.assertEqual(frames[-1], "[DONE]")
            rows = [json.loads(frame) for frame in frames[:-1]]
            self.assertEqual(rows[-1]["choices"], [])
            self.assertEqual(rows[-2]["choices"][0]["finish_reason"], "stop")
            self.assertGreater(rows[-1]["usage"]["completion_tokens"], 0)
            self.assertEqual("".join(c["delta"].get("content", "") for row in rows for c in row["choices"]), "")
        finally:
            connection.close()
        self.idle()
        batch = self.request("POST", "/v1/chat/completions", dict(body, stop=stop))[2]
        self.assertEqual(batch["choices"][0]["message"]["content"], "")
        self.assertEqual(batch["choices"][0]["finish_reason"], "stop")
        self.idle()
        for change in (dict(top_p=0), dict(top_k=-1), dict(seed=True), dict(repetition_penalty=float("inf")),
                       dict(stop=[""]), dict(stop=123), dict(max_completion_tokens=0), dict(stream_options=dict(include_usage=1))):
            with self.subTest(change=change):
                self.assertEqual(self.request("POST", "/v1/chat/completions", dict(body, **change))[0], 400)
        self.assertEqual(self.engine._sessions, {})

    def test_live_text_vector_intents_and_automatic_prompt_routing(self):
        from moe2council.text_intents import encode_intent_text
        self.engine.config.auto_intent = True
        prototypes = [dict(label="one", ring_id=0, seed_texts=["tok_1"]),
                      dict(label="two", ring_id=1, seed_texts=["tok_2"]),
                      dict(label="three", ring_id=2, embedding=encode_intent_text(self.model, self.engine.tokenizer, "tok_3"))]
        status, _, registered = self.request("POST", "/v1/council/intents", dict(intents=prototypes))
        self.assertEqual(status, 201)
        self.assertEqual([row["ring_id"] for row in registered["data"]], [0, 1, 2])
        listed = self.request("GET", "/v1/council/intents")[2]["data"]
        self.assertEqual({row["label"] for row in listed}, {"one", "two", "three"})
        body = dict(self.completion(), messages=[dict(role="system", content="tok_1"), dict(role="user", content="tok_2")])
        self.assertEqual(self.request("POST", "/v1/chat/completions", body, {"X-Council-Session": "automatic"})[0], 200)
        self.idle()
        self.assertEqual(self.engine._sessions["automatic"]["kernel"].intent_ring, 1)
        headers = {"X-Council-Session": "explicit", "X-Council-Intent": "one"}
        self.assertEqual(self.request("POST", "/v1/chat/completions", dict(body, extra_body=dict(intent="two")), headers)[0], 200)
        self.idle()
        self.assertEqual(self.engine._sessions["explicit"]["kernel"].intent_ring, 0)
        body["messages"][-1]["content"] = "tok_4"
        self.assertEqual(self.request("POST", "/v1/chat/completions", body, {"X-Council-Session": "novel"})[0], 200)
        self.idle()
        self.assertEqual(self.engine._sessions["novel"]["kernel"].intent_ring, 3)
        before = self.request("GET", "/v1/council/intents")[2]
        invalid = dict(intents=[dict(label="new", seed_texts=["tok_7"], ring_id=9), dict(label="bad", seed_texts=[""])])
        self.assertEqual(self.request("POST", "/v1/council/intents", invalid)[0], 400)
        self.assertEqual(self.request("GET", "/v1/council/intents")[2], before)
        self.assertNotIn(9, self.engine._ring_pages)

    def test_checkpoint_controls_require_sandbox_and_restore_live_state(self):
        self.assertEqual(self.request("POST", "/v1/council/checkpoints/save", dict(path="state.json"))[0], 403)
        self.server.shutdown()
        self.thread.join(10)
        self.server.server_close()
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix="tmp_http_checkpoint_") as temporary:
            self.start_server(checkpoint_dir=temporary)
            status, _, saved = self.request("POST", "/v1/council/checkpoints/save", dict(path="state.json"))
            self.assertEqual(status, 200)
            self.assertEqual(saved["path"], "state.json")
            adapters = [dict(layer=layer, rank=4, a=[[.1] * 32] * 4, b=[[.2] * 4] * 16) for layer in (-2, -1)]
            self.assertEqual(self.request("POST", "/v1/council/hot-patch", dict(ring_id=0, adapters=adapters, version=7))[0], 202)
            self.engine.hot_patch_bridge.worker.submit_and_wait(lambda: None, timeout=10)
            self.assertEqual(self.engine.get_marker(0), 7)
            self.assertEqual(self.request("POST", "/v1/council/checkpoints/load", dict(path="state.json"))[0], 200)
            self.assertEqual(self.engine.get_marker(0), 0)
            epoch = self.engine._publication_epoch
            document = json.loads((Path(temporary) / "state.json").read_text(encoding="utf-8"))
            document["sha256"] = "0" * 64
            (Path(temporary) / "bad.json").write_text(json.dumps(document), encoding="utf-8")
            self.assertEqual(self.request("POST", "/v1/council/checkpoints/load", dict(path="bad.json"))[0], 400)
            self.assertEqual(self.engine._publication_epoch, epoch)
            self.assertEqual(self.engine.get_marker(0), 0)
            self.assertEqual(self.request("POST", "/v1/council/checkpoints/load", dict(path="missing.json"))[0], 404)
            self.assertEqual(self.request("POST", "/v1/council/checkpoints/save", dict(path="../escape.json"))[0], 400)

    def test_persistent_prefix_reuse_reset_and_label_zero(self):
        self.engine.register_intent("zero", 0, [1., 0.])
        headers = {"X-Council-Session": "conversation", "X-Council-Intent": "zero"}
        body = self.completion()
        first = self.request("POST", "/v1/chat/completions", body, headers)[2]
        self.idle()
        kernel = self.engine._sessions["conversation"]["kernel"]
        length = kernel.cache.get_seq_length()
        second = dict(body, messages=body["messages"] + [first["choices"][0]["message"],
                                                        dict(role="user", content="Continue")])
        result = self.request("POST", "/v1/chat/completions", second, headers)[2]
        self.idle()
        self.assertIs(self.engine._sessions["conversation"]["kernel"], kernel)
        self.assertEqual(result["usage"]["prompt_tokens_details"]["cached_tokens"], length)
        self.assertGreater(kernel.cache.get_seq_length(), length)
        self.assertEqual(kernel.intent_ring, 0)
        self.request("POST", "/v1/chat/completions", self.completion(), headers)
        self.idle()
        self.assertIs(self.engine._sessions["conversation"]["kernel"], kernel)
        self.assertEqual(kernel.cache.get_seq_length(), length)

    def test_shared_system_prefix_across_three_sessions_and_borrowed_engine_restart(self):
        hits_before = self.engine.session_cache.hits
        body = dict(self.completion(), messages=[dict(role="system", content="Be brief and precise"),
                                                dict(role="user", content="Say hello")])
        responses = []
        for sid in ("a", "b", "c"):
            status, _, response = self.request("POST", "/v1/chat/completions", body,
                                               {"X-Council-Session": sid})
            self.assertEqual(status, 200)
            responses.append(response)
            self.idle()
        self.assertEqual(responses[0]["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertGreater(responses[1]["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual([row["choices"][0]["message"] for row in responses], [responses[0]["choices"][0]["message"]] * 3)
        telemetry = self.request("GET", "/v1/council/status")[2]["session_cache"]
        self.assertEqual(telemetry["gpu_slots"], 1)
        self.assertEqual(telemetry["offloaded_sessions"], 2)
        self.assertEqual(telemetry["prefix_hits"], hits_before + 2)
        self.server.shutdown()
        self.thread.join(10)
        self.server.server_close()
        self.start_server()
        self.assertEqual(self.request("POST", "/v1/chat/completions", body)[0], 200)

    def test_async_bundle_endpoint_between_turns_and_invalid_rejection(self):
        headers = {"X-Council-Session": "patch-turns"}
        first = self.request("POST", "/v1/chat/completions", self.completion(), headers)[2]
        self.idle()
        adapters = [dict(layer=layer, rank=4, a=[[.1] * 32] * 4, b=[[.2] * 4] * 16) for layer in (-2, -1)]
        status, _, job = self.request("POST", "/v1/council/hot-patch",
                                      dict(ring_id=0, adapters=adapters, version=7))
        self.assertEqual(status, 202)
        self.engine.hot_patch_bridge.worker.submit_and_wait(lambda: None, timeout=10)
        telemetry = self.request("GET", "/v1/council/status")[2]
        self.assertEqual(telemetry["recent_hot_patches"][-1]["id"], job["id"])
        self.assertEqual(telemetry["recent_hot_patches"][-1]["status"], "published")
        self.assertEqual([row["marker"] for row in telemetry["adapter_versions"]], [7, 7])
        before = self.engine._ring_pages[0].clone()
        invalid = [adapters[0], dict(adapters[1], a=[[float("nan")]])]
        self.assertEqual(self.request("POST", "/v1/council/hot-patch", dict(ring_id=0, adapters=invalid))[0], 400)
        torch.testing.assert_close(self.engine._ring_pages[0], before, rtol=0, atol=0)
        body = dict(self.completion(), messages=self.completion()["messages"] + [first["choices"][0]["message"],
                                                                               dict(role="user", content="Continue")])
        self.assertEqual(self.request("POST", "/v1/chat/completions", body, headers)[0], 200)

    def test_overlapping_socket_requests_get_429_retry_after(self):
        self.server.max_queue = 0
        original = self.engine.generate_stream
        entered, release = Event(), Event()

        def slow(request):
            iterator = original(request)
            try:
                yield next(iterator)
                entered.set()
                if not release.wait(10):
                    raise TimeoutError("Test stream was not released")
                yield from iterator
            finally:
                iterator.close()

        connection = self.connect()
        with patch.object(self.engine, "generate_stream", slow):
            try:
                connection.request("POST", "/v1/chat/completions", json.dumps(self.completion(stream=True)),
                                   {"Content-Type": "application/json"})
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertTrue(entered.wait(5))
                status, headers, _ = self.request("POST", "/v1/chat/completions", self.completion())
                self.assertEqual(status, 429)
                self.assertEqual(headers["Retry-After"], "1")
            finally:
                release.set()
                connection.close()
            self.idle()

    def wait_queue(self, depth):
        deadline = time.monotonic() + 5
        while len(self.server.queue) != depth and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual(len(self.server.queue), depth)

    def test_fifo_queued_requests_complete_and_full_queue_rejects(self):
        self.server.max_queue = 2
        original = self.engine.generate_stream
        entered, release = Event(), Event()
        order = []

        def gated(request):
            order.append(request.session_id)
            if request.session_id == "first":
                entered.set()
                if not release.wait(10):
                    raise TimeoutError("Test generation was not released")
            yield from original(request)

        def request(sid):
            return self.request("POST", "/v1/chat/completions", self.completion(), {"X-Council-Session": sid})

        with patch.object(self.engine, "generate_stream", gated), ThreadPoolExecutor(max_workers=3) as clients:
            first = clients.submit(request, "first")
            try:
                self.assertTrue(entered.wait(5))
                second = clients.submit(request, "second")
                self.wait_queue(1)
                third = clients.submit(request, "third")
                self.wait_queue(2)
                status, headers, error = request("fourth")
                self.assertEqual(status, 429)
                self.assertEqual(headers["Retry-After"], "1")
                self.assertIn("full", error["error"]["message"])
            finally:
                release.set()
            self.assertEqual([job.result(10)[0] for job in (first, second, third)], [200, 200, 200])
        self.assertEqual(order, ["first", "second", "third"])
        self.wait_queue(0)

    def test_queued_timeout_and_disconnect_remove_jobs_before_inference(self):
        self.server.queue_timeout = .15
        self.server.generation_lock.acquire()
        try:
            status, headers, error = self.request("POST", "/v1/chat/completions", self.completion())
            self.assertEqual(status, 429)
            self.assertEqual(headers["Retry-After"], "1")
            self.assertIn("timeout", error["error"]["message"])
            self.wait_queue(0)
            self.server.queue_timeout = 10
            connection = self.connect()
            connection.request("POST", "/v1/chat/completions", json.dumps(self.completion()),
                               {"Content-Type": "application/json", "X-Council-Session": "abandoned"})
            self.wait_queue(1)
            connection.close()
            self.wait_queue(0)
            self.assertNotIn("abandoned", self.engine._sessions)
        finally:
            self.server.finish_generation()
        self.assertEqual(self.request("POST", "/v1/chat/completions", self.completion())[0], 200)

    def test_batch_disconnect_cancels_before_full_generation(self):
        original = self.engine.generate_stream
        entered, closed = Event(), Event()
        count = []

        def slow(request):
            iterator = original(request)
            try:
                for token in iterator:
                    count.append(token)
                    entered.set()
                    yield token
                    time.sleep(.01)
            finally:
                iterator.close()
                closed.set()

        with patch.object(self.engine, "generate_stream", slow):
            connection = self.connect()
            connection.request("POST", "/v1/chat/completions", json.dumps(dict(self.completion(), max_tokens=64)),
                               {"Content-Type": "application/json", "X-Council-Session": "batch-abort"})
            self.assertTrue(entered.wait(5))
            connection.close()
            self.assertTrue(closed.wait(5))
            self.idle()
        self.assertLess(len(count), 64)
        self.assertNotIn("batch-abort", self.engine._sessions)

    def test_metrics_prometheus_and_self_contained_dashboard(self):
        self.assertEqual(self.request("POST", "/v1/chat/completions", self.completion())[0], 200)
        self.idle()
        connection = self.connect()
        try:
            connection.request("GET", "/metrics")
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertIn("version=0.0.4", response.getheader("Content-Type"))
            text = response.read().decode()
        finally:
            connection.close()

        samples = {}
        for line in text.splitlines():
            if not line.startswith("#"):
                self.assertRegex(line, r"^[a-zA-Z_:][a-zA-Z0-9_:]* [-+0-9.eE]+$")
                name, value = line.split()
                self.assertNotIn(name, samples)
                samples[name] = float(value)
        self.assertEqual(samples["council_requests_completed_total"], 1)
        self.assertEqual(samples["council_generated_tokens_total"], 3)
        self.assertEqual(samples["council_ttft_seconds_count"], 1)
        self.assertEqual(samples["council_itl_seconds_count"], 2)
        self.assertGreater(samples["council_decode_tokens_per_second"], 0)
        self.assertEqual(samples["council_queue_depth"], 0)
        self.assertEqual(samples["council_vram_device_used_bytes"], 0)
        connection = self.connect()
        try:
            connection.request("GET", "/dashboard")
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertIn("text/html", response.getheader("Content-Type"))
            html = response.read().decode()
            for endpoint in ("/metrics", "/v1/council/status", "/v1/council/intents"):
                self.assertIn(endpoint, html)
            self.assertNotRegex(html, r"https?://|<script[^>]+src=|innerHTML")
        finally:
            connection.close()

    def test_queue_limits_validate_before_opening_server(self):
        for options in (dict(max_queue=-1), dict(max_queue=True), dict(queue_timeout=0),
                        dict(queue_timeout=float("nan")), dict(queue_timeout=True)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                CouncilHTTPServer(("127.0.0.1", 0), self.engine, **options)

    def test_inference_resource_failure_is_503_and_releases_queue(self):
        with patch.object(self.engine, "generate_stream", side_effect=BufferError("No adapter page available")):
            status, _, error = self.request("POST", "/v1/chat/completions", self.completion())
            self.assertEqual(status, 503)
            self.assertIn("adapter page", error["error"]["message"])
            self.idle()
        with tempfile.TemporaryDirectory() as directory:
            self.server.checkpoint_dir = Path(directory)
            with patch.object(self.engine, "load_checkpoint", side_effect=RuntimeError("CouncilEngine has an active generation")):
                status, headers, _ = self.request("POST", "/v1/council/checkpoints/load", dict(path="state.json"))
                self.assertEqual(status, 503)
                self.assertNotIn("Retry-After", headers)
        self.server.checkpoint_dir = None
        self.assertEqual(self.request("POST", "/v1/chat/completions", self.completion())[0], 200)

    def test_abort_closes_retained_generator_and_session(self):
        original = self.engine.generate_stream
        closed = Event()

        def slow(request):
            iterator = original(request)
            try:
                for token in iterator:
                    yield token
                    time.sleep(.01)
            finally:
                iterator.close()
                closed.set()

        connection = self.connect()
        with patch.object(self.engine, "generate_stream", slow):
            try:
                body = dict(self.completion(stream=True), max_tokens=64)
                connection.request("POST", "/v1/chat/completions", json.dumps(body),
                                   {"Content-Type": "application/json", "X-Council-Session": "abort"})
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertTrue(response.readline().startswith(b"data: "))
                response.close()
            finally:
                connection.close()
            self.assertTrue(closed.wait(5))
            self.idle()
        self.assertNotIn("abort", self.engine._sessions)
        self.assertIsNone(self.engine._active_kernel)
        self.assertFalse(self.engine._generation_lock.locked())
        self.assertEqual(len(self.model.model.embed_tokens._forward_hooks), 0)

    def test_invalid_requests_do_not_open_sessions(self):
        cases = [dict(messages=[]), dict(messages=[dict(role="user", content=[])]),
                 dict(max_tokens=0), dict(max_tokens=True), dict(stream="yes"),
                 dict(temperature=-1), dict(intent="unknown")]
        for change in cases:
            with self.subTest(change=change):
                self.assertEqual(self.request("POST", "/v1/chat/completions", dict(self.completion(), **change))[0], 400)
                self.idle()
                self.assertEqual(self.engine._sessions, {})
        self.assertEqual(self.request("GET", "/missing")[0], 404)

    def test_shutdown_finishes_active_sse_and_releases_sessions(self):
        original = self.engine.generate_stream

        def slow(request):
            iterator = original(request)
            try:
                for token in iterator:
                    yield token
                    time.sleep(.01)
            finally:
                iterator.close()

        connection = self.connect()
        with patch.object(self.engine, "generate_stream", slow):
            try:
                connection.request("POST", "/v1/chat/completions", json.dumps(dict(self.completion(stream=True), max_tokens=64)),
                                   {"Content-Type": "application/json", "X-Council-Session": "shutdown"})
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.server.shutdown()
                self.thread.join(10)
                self.server.server_close()
                self.assertIn("[DONE]", response.read().decode())
            finally:
                connection.close()
        self.assertEqual(self.engine._sessions, {})
        self.assertIsNone(self.engine._active_kernel)
        self.assertFalse(self.server.worker._thread.is_alive())


@unittest.skipUnless(os.getenv("MOE2COUNCIL_TEST_REAL_WEIGHTS") == "1"
                     and os.getenv("MOE2COUNCIL_TEST_NATIVE") == "1" and torch.cuda.is_available(),
                     "Opt in to native cached real-weight HTTP tests")
class RealWeightHTTPTest(unittest.TestCase):
    @torch.inference_mode()
    def test_real_json_sse_abort_and_zero_drift(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from benchmarks.benchmark_streaming_sessions import memory, drift
        model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        cache = Path(__file__).resolve().parents[1] / ".model-cache/hub"
        tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir=cache, local_files_only=True,
                                                   torch_dtype=torch.float16, device_map="cuda", attn_implementation="sdpa").eval()
        engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(
            capacity=128, regions=1, device="cuda", backend="native", rank=4,
            target_layers=(-2, -1), trigger_mode="always"))
        self.assertEqual(engine.backend, "native")
        server = CouncilHTTPServer(("127.0.0.1", 0), engine, model_id=model_id)
        thread = Thread(target=server.serve_forever, kwargs=dict(poll_interval=.01), daemon=True)
        thread.start()
        body = dict(model=model_id, messages=[dict(role="user", content="Say hello briefly")], max_tokens=8)

        def request(streaming, abort=False, session=None, messages=None):
            connection = HTTPConnection(*server.server_address, timeout=120)
            data = None
            try:
                payload = dict(body, stream=streaming)
                if messages is not None:
                    payload["messages"] = messages
                connection.request("POST", "/v1/chat/completions", json.dumps(payload),
                                   {"Content-Type": "application/json",
                                    **({"X-Council-Session": "abort" if abort else session} if abort or session else {})})
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                if abort:
                    self.assertTrue(response.readline().startswith(b"data: "))
                    response.close()
                else:
                    result = response.read().decode()
                    self.assertIn("[DONE]" if streaming else "chat.completion", result)
                    if not streaming:
                        data = json.loads(result)
            finally:
                connection.close()
            self.assertTrue(server.generation_lock.acquire(timeout=30))
            server.generation_lock.release()
            if session is None:
                self.assertEqual(engine._sessions, {})
            return data

        try:
            first = request(False, session="dialogue")
            kernel_id = id(engine._sessions["dialogue"]["kernel"])
            second = request(False, session="dialogue", messages=body["messages"] + [first["choices"][0]["message"],
                                                                                   dict(role="user", content="Continue")])
            self.assertGreater(second["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
            self.assertEqual(id(engine._sessions["dialogue"]["kernel"]), kernel_id)
            server.inference_worker.submit(server.close_session, "dialogue").result(timeout=30)
            for streaming, abort in ((False, False), (True, False), (True, True)):
                request(streaming, abort)
                before = memory()
                request(streaming, abort)
                self.assertEqual(drift(before, memory()), dict(allocated=0, reserved=0, device_used=0))
        finally:
            server.shutdown()
            thread.join(10)
            server.server_close()
            for ring in tuple(engine._ring_pages):
                engine.evict_ring(ring)
            del server, engine
            gc.collect()


if __name__ == "__main__":
    unittest.main()
