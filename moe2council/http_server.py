"""Local OpenAI-compatible chat serving using only stdlib HTTP/SSE."""

from __future__ import annotations

import argparse
import codecs
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import chain
import json
import logging
import math
from pathlib import Path
import socket
import select
from threading import Condition, Event, Lock
import time
from typing import Any
from uuid import uuid4

import torch
from transformers import TextStreamer

from core.wake_sleep import NREMKnowledgeSeedingWorker
from .sampling import SamplingConfig, StopBuffer, stopped_text, validate_stop
from .http_observability import DASHBOARD, ServerMetrics
from .council_runtime import CouncilEngine, CouncilEngineConfig, GenerationRequest
from .tool_calls import ToolPlan, ToolCallStream
from .speculative import lookup_status

logger = logging.getLogger(__name__)
MAX_BODY_BYTES = 8 * 1024 * 1024


class QueueRejected(RuntimeError):
    """Only admission failures map to HTTP 429."""


class CouncilHTTPServer(ThreadingHTTPServer):
    """Own HTTP workers and session lifetimes; the injected model/engine stays caller-owned."""

    daemon_threads = False

    def __init__(self, address, engine: CouncilEngine, *, model_id="local-qwen", checkpoint_dir=None,
                 max_queue=8, queue_timeout=30.0):
        if engine.tokenizer is None:
            raise ValueError("HTTP serving requires a tokenizer")
        self.engine, self.model_id = engine, model_id
        self.checkpoint_dir = Path(checkpoint_dir).resolve() if checkpoint_dir is not None else None
        if self.checkpoint_dir is not None:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.generation_lock = Lock()
        if type(max_queue) is not int or max_queue < 0:
            raise ValueError("max_queue must be a nonnegative integer")
        if isinstance(queue_timeout, bool) or not isinstance(queue_timeout, (int, float)) or not math.isfinite(queue_timeout) or queue_timeout <= 0:
            raise ValueError("queue_timeout must be finite and positive")
        self.max_queue, self.queue_timeout = max_queue, float(queue_timeout)
        self.queue_changed = Condition()
        self.queue = deque()
        self.metrics = ServerMetrics()
        self.closing = Event()
        self._close_lock = Lock()
        self._closed = False
        self._prefixes: dict[str, list[int]] = {}
        self._jobs = deque(maxlen=128)
        self.inference_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="council_inference")
        self._owns_worker = engine.hot_patch_bridge.worker is None
        self.worker = engine.hot_patch_bridge.worker or NREMKnowledgeSeedingWorker(name="http_nrem")
        engine.hot_patch_bridge.worker = self.worker
        try:
            super().__init__(address, CouncilRequestHandler)
        except BaseException:
            self.inference_worker.shutdown(wait=True)
            if self._owns_worker:
                self.worker.shutdown(wait=True)
                engine.hot_patch_bridge.worker = None
            raise

    def close_session(self, session_id):
        self.engine.close_session(session_id)
        self._prefixes.pop(session_id, None)

    def shutdown(self):
        self.closing.set()
        with self.queue_changed:
            self.queue_changed.notify_all()
        super().shutdown()

    def admit(self, disconnected):
        """Reserve the single inference worker in FIFO order, checking abandoned sockets."""
        ticket, deadline = object(), time.monotonic() + self.queue_timeout
        with self.queue_changed:
            if self.closing.is_set():
                raise RuntimeError("Server is shutting down")
            if disconnected():
                self.metrics.increment("requests_cancelled")
                raise ConnectionAbortedError("Client disconnected")
            if not self.queue and self.generation_lock.acquire(blocking=False):
                return
            if len(self.queue) >= self.max_queue:
                self.metrics.increment("requests_rejected")
                raise QueueRejected("Request queue is full")
            self.queue.append(ticket)
            try:
                while True:
                    if disconnected():
                        self.metrics.increment("requests_cancelled")
                        raise ConnectionAbortedError("Queued client disconnected")
                    if self.closing.is_set():
                        raise RuntimeError("Server is shutting down")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self.metrics.increment("requests_rejected")
                        raise QueueRejected("Request queue timeout")
                    if self.queue[0] is ticket and self.generation_lock.acquire(blocking=False):
                        self.queue.popleft()
                        return
                    self.queue_changed.wait(min(.025, remaining))
            finally:
                if ticket in self.queue:
                    self.queue.remove(ticket)
                self.queue_changed.notify_all()

    def finish_generation(self):
        with self.queue_changed:
            self.generation_lock.release()
            self.queue_changed.notify_all()

    def server_close(self):
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self.closing.set()
            super().server_close()
            self.inference_worker.shutdown(wait=True)
            self.engine.close_nrem_updates()
            if self._owns_worker:
                self.worker.shutdown(wait=True)
                self.engine.hot_patch_bridge.worker = None
            self._jobs.clear()
            for session in tuple(self.engine._sessions):
                self.close_session(session)

    def status(self):
        engine = self.engine
        counters = dict(allocated=0, reserved=0, device_used=0)
        if engine.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(engine.device)
            counters = dict(allocated=torch.cuda.memory_allocated(engine.device),
                            reserved=torch.cuda.memory_reserved(engine.device), device_used=total - free)
        with engine._patch_lock:
            rings = list(engine._ring_pages)
            versions = [dict(ring_id=ring, layer=layer, projection=projection, version=version,
                             marker=engine.get_marker(ring, projection, layer))
                        for (ring, layer, projection), version in engine._adapter_versions.items()
                        if ring in engine._ring_pages]
        jobs = [dict(job) for job in list(self._jobs)]
        page_bytes = getattr(engine.allocator, "page_bytes", 0)
        return dict(backend=engine.backend, device=str(engine.device), model=self.model_id,
                    active_sessions=list(engine._sessions), generating=self.generation_lock.locked(),
                    session_rings={key: value.get("ring_id") for key, value in engine._sessions.items()},
                    session_cache=engine.session_cache.status(),
                    speculative=lookup_status(engine.speculative_stats),
                    queue=dict(depth=len(self.queue), max_queue=self.max_queue, timeout_seconds=self.queue_timeout),
                    resident_rings=rings, leased_rings=engine.control_plane._slab_registry.live_ring_ids(),
                    slab_utilization=dict(leased_pages=len(engine.control_plane._slab_registry),
                                          page_bytes=page_bytes, leased_bytes=len(engine.control_plane._slab_registry) * page_bytes,
                                          pool_bytes=getattr(engine.allocator, "pool_bytes", 0),
                                          adapter_bytes=len(rings) * engine._total_adapter_numel * 2),
                    adapter_versions=versions, recent_hot_patches=jobs, nrem=engine.nrem_status(), vram_bytes=counters)


class CouncilRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "moe2council"
    sys_version = ""

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def log_message(self, message, *args):
        logger.info(message, *args)

    def _json(self, status, data, *, retry=False):
        payload = json.dumps(data, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        if retry:
            self.send_header("Retry-After", "1")
        self.end_headers()
        self.close_connection = True
        self.wfile.write(payload)

    def _error(self, status, message):
        error_type = "rate_limit_error" if status == 429 else "invalid_request_error" if status < 500 else "server_error"
        self._json(status, {"error": {"message": message, "type": error_type, "param": None, "code": None}},
                   retry=status == 429)

    def _text(self, content_type, text):
        payload = text.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        self.wfile.write(payload)

    def _disconnected(self):
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            return bool(readable) and not self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def _body(self, max_bytes=MAX_BODY_BYTES):
        if self.headers.get("Transfer-Encoding") is not None:
            raise ValueError("Chunked request bodies are not supported")
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= max_bytes:
            raise ValueError(f"Use a JSON body between 1 byte and {max_bytes >> 20} MiB")
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ValueError("Incomplete request body")

        def invalid_constant(value):
            raise ValueError(f"Non-finite JSON number: {value}")

        body = json.loads(raw, parse_constant=invalid_constant)
        if not isinstance(body, dict):
            raise ValueError("Use a JSON object")
        return body

    def do_GET(self):
        try:
            if self.path == "/healthz":
                self._json(503 if self.server.closing.is_set() else 200,
                           dict(status="stopping" if self.server.closing.is_set() else "ready",
                                backend=self.server.engine.backend, device=str(self.server.engine.device)))
            elif self.path == "/v1/models":
                self._json(200, dict(object="list", data=[dict(id=self.server.model_id, object="model",
                                                              created=0, owned_by="local")]))
            elif self.path == "/v1/council/intents":
                self._json(200, dict(object="list", data=self.server.engine.list_intents()))
            elif self.path == "/v1/council/status":
                self._json(200, self.server.status())
            elif self.path == "/metrics":
                self._text("text/plain; version=0.0.4; charset=utf-8",
                           self.server.metrics.render(self.server.status(), len(self.server.queue), self.server.engine._patch_count))
            elif self.path == "/dashboard":
                self._text("text/html; charset=utf-8", DASHBOARD)
            else:
                self._error(404, "Unknown endpoint")
        except (BrokenPipeError, ConnectionError, socket.timeout):
            self.close_connection = True

    def do_POST(self):
        try:
            body = self._body()
            if self.server.closing.is_set():
                self._error(503, "Server is shutting down")
            elif self.path == "/v1/chat/completions":
                self._chat(body)
            elif self.path in ("/v1/council/checkpoints/save", "/v1/council/checkpoints/load"):
                if self.server.checkpoint_dir is None:
                    self._error(403, "Configure --checkpoint-dir to enable checkpoint controls")
                    return
                arguments = dict(directory=self.server.checkpoint_dir)
                if self.path.endswith("/save"):
                    result = self.server.engine.save_checkpoint(body.get("path"), ring_id=body.get("ring_id"), **arguments)
                else:
                    result = self.server.engine.load_checkpoint(body.get("path"), **arguments)
                self._json(200, result)
            elif self.path == "/v1/council/intents":
                rows = self.server.engine.register_intents(body.get("intents", [body]))
                self._json(201, dict(object="list", data=rows))
            elif self.path == '/v1/council/nrem/feedback':
                self._json(202, self.server.engine.submit_feedback(body.get('prompt'), body.get('target_text'), body.get('ring_id')))
            elif self.path == '/v1/council/nrem/rollback':
                self._json(202, self.server.engine.submit_rollback(body.get('ring_id'), body.get('version')))
            elif self.path == "/v1/council/hot-patch":
                ring = body.get("ring_id")
                if type(ring) is not int or ring < 0:
                    raise ValueError("Use a nonnegative integer ring_id")
                patches = body.get("adapters", [body])
                if not isinstance(patches, list) or not patches or any(not isinstance(patch, dict) for patch in patches):
                    raise ValueError("Use a nonempty list of adapter objects")
                patches = [dict(patch, target_layer=patch.get("target_layer", patch.get("layer", -1))) for patch in patches]
                future = self.server.engine.patch_bundle(ring, patches, version=body.get("version"))
                job_id = uuid4().hex
                job = dict(id=job_id, ring_id=ring, status="queued")
                self.server._jobs.append(job)

                def completed(done):
                    if done.cancelled():
                        job.update(status="cancelled")
                    else:
                        error = done.exception()
                        job.update(status="failed" if error is not None else "published",
                                   **({"error": str(error)} if error is not None else {}))

                # Retain CPU status, not a completed Future's CUDA event or error traceback.
                future.add_done_callback(completed)
                self._json(202, dict(id=job_id, status="queued", ring_id=ring, marker_status="pending",
                                     requested_version=body.get("version")))
            else:
                self._error(404, "Unknown endpoint")
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            self._error(400, str(error))
        except (BrokenPipeError, ConnectionError, socket.timeout):
            self.close_connection = True
        except FileNotFoundError:
            self._error(404, "Checkpoint file or directory was not found")
        except PermissionError:
            self._error(403, "Checkpoint filesystem permission denied")
        except OSError as error:
            self._error(503, str(error))
        except QueueRejected as error:
            self._error(429, str(error))
        except (RuntimeError, BufferError) as error:
            self._error(503, str(error))

    def _chat(self, body):
        engine = self.server.engine
        plan = ToolPlan(body.get('tools'), body.get('tool_choice'))
        messages = plan.messages(body.get('messages'))
        count = body.get("max_completion_tokens", body.get("max_tokens", engine.config.max_new_tokens))
        if type(count) is not int or count < 1 or type(body.get("stream", False)) is not bool:
            raise ValueError("Use a positive integer max_tokens and boolean stream")
        if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
            raise ValueError("Only n=1 is supported")
        sampling = SamplingConfig(**{name: body[name] for name in SamplingConfig.__dataclass_fields__ if name in body})
        if any(token >= engine.model.config.vocab_size for token in sampling.logit_bias or {}):
            raise ValueError('logit_bias token ID is outside the model vocabulary')
        from .structured_output import Schema, response_schema
        schema = response_schema(body.get('response_format'))
        if schema is not None:
            Schema(schema)
            if body.get('stop'):
                raise ValueError('stop cannot truncate structured output')
        validate_stop(body.get("stop"))
        cache_key = body.get("prompt_cache_key")
        if cache_key is not None and (not isinstance(cache_key, str) or not 1 <= len(cache_key) <= 128):
            raise ValueError("prompt_cache_key must be a nonempty string of at most 128 characters")
        if "stream_options" in body and not isinstance(body["stream_options"], dict):
            raise ValueError("stream_options must be an object")
        if type(body.get("stream_options", {}).get("include_usage", False)) is not bool:
            raise ValueError("include_usage must be boolean")
        if body.get("model", self.server.model_id) != self.server.model_id:
            self._error(404, "Unknown model")
            return
        extra = body.get("extra_body", {})
        if not isinstance(extra, dict):
            raise ValueError("extra_body must be an object")
        if hasattr(engine.model, "sampling_defaults"):
            thinking = body.get("enable_thinking", extra.get("enable_thinking", False))
            body = {**engine.model.sampling_defaults(thinking), **body, "enable_thinking": thinking}
        lookup_args = {name: body.get(name, extra.get(name)) for name in ('speculative_lookup', 'speculative_k')}
        engine._lookup_options(GenerationRequest(**lookup_args))
        intent = self.headers.get("X-Council-Intent", body.get("intent", extra.get("intent")))
        intent_args = {}
        if isinstance(intent, str):
            intent_args["intent_label"] = intent
        elif isinstance(intent, list):
            intent_args["query_embedding"] = intent
        elif isinstance(intent, dict):
            label, embedding = intent.get("label"), intent.get("embedding")
            if not isinstance(label, str) or not label or not isinstance(embedding, list):
                raise ValueError("Intent objects require a label and embedding list")
            intent_args = dict(intent_label=label, query_embedding=embedding)
        elif intent is not None:
            raise ValueError("Intent must be a label, embedding list, or label/embedding object")
        if intent is None and engine.config.auto_intent:
            intent_args["intent_text"] = next((message["content"] for message in reversed(messages)
                                                if message["role"] == "user"), messages[-1]["content"])
        persistent = self.headers.get("X-Council-Session")
        if persistent is not None and (not persistent or len(persistent) > 128):
            raise ValueError("Use a nonempty session ID of at most 128 characters")
        received = time.perf_counter()
        self.server.metrics.increment("requests")
        self.server.admit(self._disconnected)
        try:
            future = self.server.inference_worker.submit(self._generate_chat, body, messages, count, intent_args, persistent, received, plan, lookup_args)
        except BaseException:
            self.server.finish_generation()
            raise
        future.result()

    def _generate_chat(self, body, messages, count, intent_args, persistent, received, plan, lookup_args):
        # A stable inference thread also owns reusable CUDA/cuBLAS workspaces.
        engine = self.server.engine
        session_id = persistent or "http-" + uuid4().hex
        iterator, succeeded = None, False
        started_sse = False
        outcome = "requests_failed"
        token_times = []
        try:
            def template(rows, generation):
                options = dict(add_generation_prompt=generation, return_tensors='pt')
                if hasattr(engine.model, "sampling_defaults"):
                    options["enable_thinking"] = body["enable_thinking"]
                if plan.active:
                    options['tools'] = plan.tools
                return engine.tokenizer.apply_chat_template(rows, **options)
            full_ids = template(messages, True)
            if plan.forced:
                suffix = engine.tokenizer.encode('<tool_call>\n', return_tensors='pt', add_special_tokens=False)
                full_ids = torch.cat((full_ids, suffix), dim=1)
            full = full_ids[0].tolist()
            previous = self.server._prefixes.get(session_id, [])
            if session_id not in engine._sessions or full[:len(previous)] != previous or len(full) <= len(previous):
                self.server.close_session(session_id)
                previous = []
            delta = full_ids[:, len(previous):]
            shared = []
            if not previous:
                leading = []
                for message in messages:
                    if message["role"] not in ("system", "developer"):
                        break
                    leading.append(message)
                if leading:
                    candidate = template(leading, False)[0].tolist()
                    if len(candidate) < len(full) and full[:len(candidate)] == candidate:
                        shared = candidate
            request = GenerationRequest(input_ids=delta, max_new_tokens=count, session_id=session_id,
                                        **intent_args, **{name: body[name] for name in SamplingConfig.__dataclass_fields__ if name in body},
                                        stop=body.get("stop"), shared_prefix=shared,
                                        response_format=plan.response_format() if plan.forced else body.get('response_format'),
                                        prompt_cache_key=body.get("prompt_cache_key"), **lookup_args)
            completion_id, created = "chatcmpl-" + uuid4().hex, int(time.time())
            tokens = []
            # With constrained content, auto may return JSON; required/named tools own their argument constraint.
            from .structured_output import TokenVocabulary, response_schema
            call_stream = ToolCallStream(plan) if plan.active and (plan.forced or response_schema(body.get('response_format')) is None) else None
            if call_stream is not None and engine._token_vocabulary is None:
                engine._token_vocabulary = TokenVocabulary(engine.tokenizer, engine.model.config.vocab_size)
            if call_stream is not None and not engine._token_vocabulary.exact_bytes:
                raise ValueError('Tool chat requires a byte-level tokenizer')

            def envelope(choices, **kwargs):
                return dict(id=completion_id, object="chat.completion.chunk" if body.get("stream") else "chat.completion",
                            created=created, model=self.server.model_id, choices=choices, **kwargs)

            def usage():
                return dict(prompt_tokens=len(full), completion_tokens=len(tokens), total_tokens=len(full) + len(tokens),
                            prompt_tokens_details=dict(cached_tokens=request.cached_tokens))

            source = engine.generate_stream(request)

            def observed_tokens():
                try:
                    while True:
                        if self.server.closing.is_set():
                            raise RuntimeError("Server is shutting down")
                        if self._disconnected():
                            raise ConnectionAbortedError("Client disconnected")
                        try:
                            token = next(source)
                        except StopIteration:
                            return
                        if self._disconnected():
                            raise ConnectionAbortedError("Client disconnected")
                        now = time.perf_counter()
                        self.server.metrics.observe("itl_seconds" if token_times else "ttft_seconds",
                                                   now - (token_times[-1] if token_times else received))
                        token_times.append(now)
                        self.server.metrics.increment("generated_tokens")
                        yield token
                finally:
                    source.close()

            iterator = observed_tokens()

            if body.get("stream"):
                first = next(iterator)  # Report validation/capacity errors before sending SSE headers.
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                started_sse = True

                def chunk(delta, finish=None, records=None):
                    choice = dict(index=0, delta=delta, finish_reason=finish)
                    if request.logprobs:
                        choice['logprobs'] = dict(content=records, refusal=None) if records is not None else None
                    self._sse(envelope([choice]))

                chunk(dict(role="assistant", content=""))
                text_chunks = []
                stop_buffer = StopBuffer(validate_stop(body.get("stop")))
                decoder = TextStreamer(engine.tokenizer, skip_prompt=False, skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)
                decoder.on_finalized_text = lambda text, stream_end=False: text_chunks.append(text)
                byte_decoder = codecs.getincrementaldecoder('utf-8')(errors='replace') if call_stream else None

                def emit_actions(actions, records=None):
                    for action in actions:
                        if 'content' in action:
                            visible = stop_buffer.feed(action['content'])
                            action = dict(content=visible) if visible else {}
                        if action or records is not None:
                            chunk(action, records=records)
                            records = None
                    if records is not None:
                        chunk({}, records=records)

                for token in chain((first,), iterator):
                    if self.server.closing.is_set():
                        raise RuntimeError("Server is shutting down")
                    tokens.append(token)
                    if call_stream:
                        text = byte_decoder.decode(engine._token_vocabulary.pieces[token] or b'')
                        emit_actions(call_stream.feed(text), [request.logprob_records[-1]] if request.logprobs else None)
                        if not text:
                            self.wfile.write(b': keep-alive\n\n')
                            self.wfile.flush()
                        continue
                    decoder.put(torch.tensor([token]))
                    if not any(text_chunks):
                        # SSE comments detect disconnects even while a word/UTF-8 sequence is buffered.
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                    visible = ''.join(stop_buffer.feed(text) for text in text_chunks)
                    if visible or request.logprobs:
                        chunk(dict(content=visible) if visible else {},
                              records=[request.logprob_records[-1]] if request.logprobs else None)
                    text_chunks.clear()
                if call_stream:
                    emit_actions(call_stream.feed(byte_decoder.decode(b'', final=True)))
                    emit_actions(call_stream.finish())
                else:
                    decoder.end()
                for text in text_chunks:
                    visible = stop_buffer.feed(text)
                    if visible:
                        chunk(dict(content=visible))
                remaining = stop_buffer.finish()
                if remaining:
                    chunk(dict(content=remaining))
                if not persistent:
                    self.server.close_session(session_id)
                chunk({}, 'tool_calls' if call_stream and call_stream.calls else request.finish_reason or ("length" if len(tokens) == count else "stop"))
                options = body.get("stream_options") or {}
                if isinstance(options, dict) and options.get("include_usage"):
                    self._sse(envelope([], usage=usage()))
                self._sse("[DONE]")
            else:
                tokens = list(iterator)
                text = stopped_text(engine.tokenizer, tokens, validate_stop(request.stop))[0] if request.stop else engine.tokenizer.decode(
                    tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                calls = []
                if call_stream:
                    raw = engine.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    call_stream.feed(raw)
                    call_stream.finish()
                    visible = call_stream.content
                    if request.stop:
                        held = StopBuffer(validate_stop(request.stop))
                        visible = held.feed(visible) + held.finish()
                    text, calls = visible or None, call_stream.calls
                if not persistent:
                    self.server.close_session(session_id)
                message = dict(role='assistant', content=text)
                if calls:
                    message['tool_calls'] = calls
                choice = dict(index=0, message=message, finish_reason='tool_calls' if calls else request.finish_reason)
                if request.logprobs:
                    choice['logprobs'] = dict(content=request.logprob_records, refusal=None)
                self._json(200, envelope([choice], usage=usage()))
            succeeded = True
            outcome = "requests_completed"
            if persistent is not None:
                self.server._prefixes[session_id] = full + tokens[:-1]
            for stale in tuple(self.server._prefixes):
                if stale not in engine._sessions:
                    self.server._prefixes.pop(stale, None)
        except (BrokenPipeError, ConnectionError, socket.timeout):
            outcome = "requests_cancelled"
        except (ValueError, TypeError, KeyError, OverflowError, RuntimeError, BufferError) as error:
            if started_sse:
                try:
                    self._sse(dict(error=dict(message=str(error), type="server_error")))
                    self._sse("[DONE]")
                except (BrokenPipeError, ConnectionError, socket.timeout):
                    pass
            else:
                status = 400 if isinstance(error, (ValueError, TypeError, KeyError, OverflowError)) else 503
                self._error(status, str(error))
        finally:
            if iterator is not None:
                iterator.close()
            if not persistent or not succeeded:
                self.server.close_session(session_id)
            self.server.metrics.increment(outcome)
            if len(token_times) > 1:
                self.server.metrics.decoded(len(token_times) - 1, token_times[-1] - token_times[0])
            self.server.finish_generation()

    def _sse(self, value: Any):
        data = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)
        self.wfile.write(("data: " + data + "\n\n").encode("utf-8"))
        self.wfile.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--state-dir", type=Path, default=Path("local_state"))
    parser.add_argument("--fresh-state", action="store_true")
    parser.add_argument("--auto-sleep", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--idle-nrem-sec", type=float, default=300)
    parser.add_argument("--idle-rem-sec", type=float, default=900)
    parser.add_argument("--nrem-mode", choices=("gd_only", "hypernet_only", "hypernet_warmstart"),
                        default="gd_only")
    parser.add_argument("--workspace-root", type=Path, help="Enable GAIA agent reads and repo ingestion under this directory")
    parser.add_argument("--semantic-cache-max-entries", type=int, default=4096)
    parser.add_argument("--semantic-cache-error-budget", type=float, default=.045)
    parser.add_argument("--semantic-cache-probe-rate", type=float, default=.02)
    parser.add_argument("--radix-ram-mb", type=int, default=512, help="GAIA FP16 prefix pool in MiB")
    parser.add_argument("--sidecar-device", choices=("cpu", "cuda_transient"), default="cpu")
    parser.add_argument("--sidecar-models-dir")
    parser.add_argument("--mcp-config", type=Path, help="Trusted local MCP server allowlist for GAIA")
    parser.add_argument("--gaia", action="store_true", help="Serve the local GAIA Qwen3 console")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--backend", choices=("torch", "native"), default="native")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--auto-intent", action="store_true", help="Route the latest user text using the model embedding table")
    parser.add_argument("--min-similarity", type=float, help="Abstain to Ring 0 below this cosine similarity")
    parser.add_argument("--min-margin", type=float, help="Abstain to Ring 0 when the top two rings are too close")
    parser.add_argument("--max-active-sessions", type=int, default=1)
    parser.add_argument("--max-offloaded-sessions", type=int, default=8)
    parser.add_argument("--max-host-bytes", type=int, default=256 * 1024 * 1024)
    parser.add_argument("--kv-offload-dtype", choices=("fp16", "int8"), default="fp16")
    parser.add_argument("--speculative-lookup", action="store_true", help="Verify prompt-lookup drafts in the existing KV slot")
    parser.add_argument("--speculative-k", type=int, default=4)
    parser.add_argument("--max-queue", type=int, default=8)
    parser.add_argument("--queue-timeout", type=float, default=30.0)
    parser.add_argument("--checkpoint-dir", type=Path, help="Sandbox directory for HTTP checkpoint controls")
    parser.add_argument("--checkpoint", type=Path, help="Preload an adapter or council checkpoint before listening")
    parser.add_argument("--rank", type=int, choices=(1, 4, 8, 16), help="Defaults to checkpoint rank or 1")
    parser.add_argument("--target-layers", type=int, nargs="+", help="Defaults to checkpoint layers or the final layer")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("Port must be between 0 and 65535")
    if args.max_queue < 0 or not math.isfinite(args.queue_timeout) or args.queue_timeout <= 0:
        parser.error("Use a nonnegative max-queue and finite positive queue-timeout")
    if args.gaia:
        from .gaia_server import serve
        return serve(args.host, args.port, workspace_root=args.workspace_root, mcp_config=args.mcp_config,
                     radix_ram_mb=args.radix_ram_mb,
                     semantic_cache_max_entries=args.semantic_cache_max_entries,
                     semantic_cache_error_budget=args.semantic_cache_error_budget,
                     semantic_cache_probe_rate=args.semantic_cache_probe_rate,
                     sidecar_device=args.sidecar_device, sidecar_models_dir=args.sidecar_models_dir,
                     state_dir=args.state_dir, fresh_state=args.fresh_state,
                     auto_sleep=args.auto_sleep, idle_nrem_sec=args.idle_nrem_sec,
                     idle_rem_sec=args.idle_rem_sec, nrem_mode=args.nrem_mode)
    preload, layout = args.checkpoint, None
    if preload is not None:
        from .checkpoints import checkpoint_path, read_checkpoint
        if args.checkpoint_dir is not None:
            args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            if preload.is_absolute():
                preload = preload.resolve().relative_to(args.checkpoint_dir.resolve())
        layout = read_checkpoint(checkpoint_path(preload, args.checkpoint_dir))['state']['layout']
    args.rank = args.rank if args.rank is not None else layout['rank'] if layout else 1
    if args.target_layers is None:
        args.target_layers = [row['layer'] for row in layout['adapters']] if layout else [-1]
        if layout and args.target_layers == [layout['model']['num_hidden_layers'] - 1]:
            args.target_layers = [-1]
    from examples.serve_council import load_model_and_tokenizer
    if args.mock:
        torch.set_num_threads(1)
    if args.mock:
        from examples.serve_council import make_tiny_qwen, MockByteTokenizer
        model, tokenizer = make_tiny_qwen(args.device, vocab_size=256), MockByteTokenizer()
    else:
        model, tokenizer, _ = load_model_and_tokenizer(args)
    eos = getattr(model.generation_config, "eos_token_id", None)
    if eos is None:
        eos = getattr(tokenizer, "eos_token_id", None)
    engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(
        capacity=512, regions=1, rank=args.rank, auto_intent=args.auto_intent, target_layers=args.target_layers,
        scaling=layout['scaling'] if layout else 1.,
        min_similarity=args.min_similarity, min_margin=args.min_margin,
        max_active_sessions=args.max_active_sessions, max_offloaded_sessions=args.max_offloaded_sessions,
        max_host_bytes=args.max_host_bytes,
        kv_offload_dtype=args.kv_offload_dtype,
        speculative_lookup=args.speculative_lookup, speculative_k=args.speculative_k,
        device=args.device, backend=args.backend, trigger_mode="always",
        eos_token_ids=() if eos is None else tuple(eos) if isinstance(eos, list) else (eos,)))
    if preload is not None:
        engine.load_checkpoint(preload, directory=args.checkpoint_dir)
    for name in ('min_similarity', 'min_margin'):
        if getattr(args, name) is not None:
            setattr(engine.config, name, getattr(args, name))
    with CouncilHTTPServer((args.host, args.port), engine, model_id="mock-qwen" if args.mock else args.model,
                           checkpoint_dir=args.checkpoint_dir, max_queue=args.max_queue,
                           queue_timeout=args.queue_timeout) as server:
        print(f"Listening on http://{server.server_address[0]}:{server.server_address[1]}", flush=True)
        try:
            server.serve_forever(poll_interval=.1)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
