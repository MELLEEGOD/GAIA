"""Local GAIA HTTP console."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import json
import math
from tempfile import TemporaryDirectory
from http.server import ThreadingHTTPServer
from pathlib import Path
from queue import Queue, Empty, Full
from threading import Event, Lock, Thread
from time import time, perf_counter
import traceback
from uuid import uuid4

from ..http_server import CouncilRequestHandler
from ..gaia_ingest import pipeline
from ..gaia_mcp.client import Registry
from ..gaia_mcp.server import post as mcp_post
from ..structured_output import Schema, response_schema
from ..tool_calls import ToolPlan
from . import agent
from .tools_protocol import Hermes
from .runtime import Runtime, ARENA, LIMIT
from ..gaia_sidecar.manager import SidecarManager
from ..gaia_sidecar import media
from .state import single_writer


class Handler(CouncilRequestHandler):
    disable_nagle_algorithm = True
    streaming = False

    def parse_request(self):
        if not super().parse_request():
            return False
        # Loopback binding alone does not prevent DNS rebinding to the file tools.
        host = self.headers.get("Host", "").lower()
        if host.split(":")[0] not in ("localhost", "127.0.0.1"):
            self._error(403, "Use the local console host")
            return False
        return True

    def begin(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.streaming = self.close_connection = True

    def do_GET(self):
        server = self.server
        if self.path == "/":
            self._text("text/html; charset=utf-8",
                       Path(__file__).with_name("static").joinpath("index.html").read_text("utf-8"))
        elif self.path == "/v1/models":
            self._json(200, dict(object="list", data=[
                dict(id="gaia", object="model", created=0, owned_by="local")]))
        elif self.path == "/v1/gaia/ingest/sources":
            self._json(200, server.owner.submit(pipeline.sources, server.runtime).result())
        elif self.path == "/v1/gaia/mcp/servers":
            self._json(200, dict(servers=server.mcp.status))
        elif self.path == "/v1/gaia/sessions":
            self._json(200, server.owner.submit(server.runtime.sessions.listing).result())
        elif self.path == "/v1/gaia/gui/status":
            self._json(200, server.runtime.state["gui"])
        elif self.path == "/v1/gaia/cache/stats":
            self._json(200, server.owner.submit(server.runtime.semantic.stats).result())
        elif self.path == "/v1/gaia/radix/stats":
            self._json(200, server.owner.submit(server.runtime.radix.stats).result())
        elif self.path == "/v1/gaia/sidecar/status":
            self._json(200, server.sidecar.status())
        elif self.path == "/v1/gaia/inputs/rings":
            self._json(200, dict(rings=server.runtime.state["input_rings"]))
        elif self.path == "/v1/gaia/state":
            self._json(200, server.runtime.state)
        elif self.path == "/v1/gaia/harness/status":
            self._json(200, server.owner.submit(server.runtime.harness.status).result())
        elif self.path == "/v1/gaia/memory/admission":
            self._json(200, server.runtime.memory.admission)
        elif self.path == "/v1/gaia/memory/deep_nrem":
            self._json(200, server.runtime.memory.deep)
        elif self.path == "/v1/gaia/telemetry":
            self.begin()
            q = Queue(64)
            with server.lock:
                server.listeners.add(q)
                q.put(("telemetry", server.runtime.state))
            try:
                while True:
                    try:
                        event, data = q.get(timeout=8)
                    except Empty:
                        self.wfile.write(b": keepalive\n\n")
                        continue
                    self.wfile.write(f"event: {event}\n".encode())
                    self._sse(data)
            except OSError:
                pass
            finally:
                with server.lock:
                    server.listeners.remove(q)
        else:
            self._error(404, "Unknown route")

    def do_POST(self):
        server = self.server
        with server.lock:
            server.busy += 1
            server.interrupted.set()
        try:
            self.post()
        finally:
            with server.lock:
                server.busy -= 1
                server.last = perf_counter()
                if not server.busy and not server.stop.is_set():
                    server.interrupted.clear()

    do_DELETE = do_POST

    def post(self):
        s = self.server
        r = s.runtime
        try:
            origin = self.headers.get("Origin")
            if origin and origin != "http://"+self.headers.get("Host", ""):
                return self._error(403, "Use the local console origin")
            if self.command == "POST" and self.path in ("/v1/gaia/cache/config", "/v1/gaia/cache/invalidate"):
                body = self._body(65536) if self.headers.get("Content-Length", "0") != "0" else {}
                if self.path.endswith("/config"):
                    result = s.owner.submit(r.semantic.configure, **body)
                else:
                    if body.keys() - {"scope"}:
                        raise ValueError("Expected scope filter")
                    result = s.owner.submit(r.semantic.invalidate, body.get("scope"))
                return self._json(200, result.result())
            if self.command == "POST" and self.path.startswith("/v1/gaia/gui/"):
                op = self.path.removeprefix("/v1/gaia/gui/")
                if op not in ("step", "calibrate", "reset"):
                    return self._error(404, "Unknown GUI route")
                body = self._body((24 if op == "calibrate" else 12) << 20)
                return self._json(200, s.owner.submit(getattr(r.gui, op), body).result())
            sessions = "/v1/gaia/sessions"
            inputs = "/v1/gaia/inputs/"
            if self.command == "POST" and self.path.startswith("/v1/gaia/harness/"):
                from ..gaia_harness.handoff import submit
                action = self.path.rsplit("/", 1)[1]
                body = self._body(65536) if self.headers.get("Content-Length", "0") != "0" else {}
                if action == "evolve":
                    task = body.get("task")
                    if not isinstance(task, str) or not 1 <= len(task) <= 2048:
                        raise ValueError("Expected a short task")
                    return self.chat(dict(messages=[dict(role="user", content=task)], harness_adapt=True,
                        k=body.get("k", 1), max_steps=body.get("max_steps", 1), max_tokens=256,
                        tool_choice=body.get("tool_choice")), evolve=True)
                if action == "handoff":
                    result = s.owner.submit(submit, r)
                elif action == "rollback":
                    from ..gaia_harness.handoff import rollback
                    result = s.owner.submit(rollback, r, body.get("version_id", "base"))
                else:
                    return self._error(404, "Unknown harness route")
                return self._json(200, result.result())
            if self.command == "POST" and self.path.startswith("/v1/gaia/memory/"):
                from ..gaia_memory import portable
                action = self.path.rsplit("/", 1)[1]
                body = self._body(64 << 20) if self.headers.get("Content-Length", "0") != "0" else {}
                if action == "revoke":
                    result = s.owner.submit(r.memory.revoke, body.get("trace_id"))
                elif action == "export":
                    result = s.owner.submit(portable.live_export, r)
                elif action == "rehydrate":
                    result = s.owner.submit(portable.restore, r, body.get("archive", body))
                else:
                    return self._error(404, "Unknown memory route")
                self._json(200, result.result())
            elif self.command == "DELETE" and self.path.startswith(inputs+"rings/"):
                key = self.path[len(inputs+"rings/"):]
                self._json(200, s.owner.submit(r.inputs.remove, key).result())
            elif self.command == "DELETE" and self.path.startswith(sessions+"/"):
                self._json(200, s.owner.submit(r.sessions.close, self.path[len(sessions)+1:]).result())
            elif self.command == "DELETE":
                prefix = "/v1/gaia/ingest/sources/"
                if not self.path.startswith(prefix):
                    return self._error(404, "Unknown source")
                self._json(200, s.owner.submit(pipeline.remove, r, self.path[len(prefix):]).result())
            elif self.path in (inputs+"spinup", inputs+"calibrate"):
                spin = self.path == inputs+"spinup"
                body = self._body(4096 if spin else 8 << 20)
                self._json(200, s.owner.submit(r.inputs.spinup if spin else r.inputs.train, body).result())
            elif self.path == sessions or (self.path.startswith(sessions+"/") and self.path.endswith("/fork")):
                body = self._body() if self.headers.get("Content-Length", "0") != "0" else {}
                source = None if self.path == sessions else self.path[len(sessions)+1:-5]
                if source == "":
                    raise ValueError("Expected session_id")
                self._json(200, s.owner.submit(r.sessions.create, body, source).result())
            elif self.path in ("/v1/gaia/ingest/upload", "/v1/gaia/ingest/repo", "/v1/gaia/ingest/consolidate"):
                kind = self.path.rsplit("/", 1)[1]
                body = self._body()
                self._json(200, s.owner.submit(pipeline.ingest, r,
                    "document" if kind == "upload" else kind, body, s.workspace).result())
            elif self.path == "/mcp":
                mcp_post(self)
            elif self.path == "/v1/gaia/mcp/refresh":
                if self.headers.get("Content-Length", "0") != "0":
                    self._body()
                self._json(200, dict(servers=s.owner.submit(s.mcp.refresh).result()))
            elif self.path in ("/v1/audio/transcriptions", "/v1/gaia/vision/analyze"):
                audio = self.path == "/v1/audio/transcriptions"
                prompt = ""
                if audio and self.headers.get_content_type() == "multipart/form-data":
                    data, mime = media.multipart(self)
                elif self.headers.get_content_type() == "application/json":
                    body = self._body((14 if audio else 11) << 20)
                    data, mime = media.unpack(body.get("audio_base64" if audio else "image_base64"),
                                              audio, body.get("mime_type"))
                    prompt = body.get("prompt", "")
                else:
                    raise ValueError("Unsupported media request type")
                self._json(200, self.encode_media("voice" if audio else "vision", data, mime, prompt))
            elif self.path == "/v1/chat/completions":
                self.chat(self._body(25 << 20))
            elif self.path == "/v1/gaia/session/reset":
                # Closing with unread POST bytes can reset the connection on Windows.
                if self.headers.get("Content-Length", "0") != "0":
                    body = self._body()
                else:
                    body = {}
                self._json(200, s.owner.submit(r.reset, body.get("session_id", "default")).result())
            elif self.path in ("/v1/gaia/sleep/nrem", "/v1/gaia/sleep/rem"):
                body = self._body() if self.headers.get("Content-Length", "0") != "0" else {}
                topic = body.get("topic")
                if topic is not None and (not isinstance(topic, str) or not 1 <= len(topic) <= 64):
                    raise ValueError("Expected a short topic")
                kind = self.path.rsplit("/", 1)[1]
                r.request_sleep(kind, topic, body.get("mode", "gd_only"))
                s.owner.submit(r.boundary)
                self._json(202, dict(status="queued"))
            else:
                self._error(404, "Unknown route")
        except (ConnectionError, TimeoutError):
            pass
        except Exception as exc:
            invalid = isinstance(exc, ValueError)
            if not invalid:
                traceback.print_exc()
            message = str(exc) if invalid else "GAIA operation failed. Check server log."
            if self.streaming:
                self._sse(dict(error=dict(message=message)))
                self._sse("[DONE]")
            else:
                self._error(400 if invalid else 500, message)

    def encode_media(self, *args):
        return self.server.owner.submit(self.server.sidecar.run, *args).result()

    def chat(self, body, evolve=False):
        started = perf_counter()
        messages = media.normalize(body, self.encode_media)
        normalized = messages[-1]["content"] if messages and isinstance(messages, list) and (
            isinstance(body["messages"][-1].get("content"), list) or "audio_base64" in body
            or "audio_base64" in body["messages"][-1]) else None
        if type(body.get("harness_adapt", False)) is not bool:
            raise ValueError("Expected boolean harness_adapt")
        local = body.get("agent_mode", False) or body.get("harness_adapt", False)
        steps = body.get("max_steps", 4)
        if type(local) is not bool or local and (type(steps) is not int or not 1 <= steps <= 6):
            raise ValueError("Expected agent_mode boolean and max_steps from 1 to 6")
        if local and "tools" in body:
            raise ValueError("Agent mode uses the server registry only")
        plan = ToolPlan() if local else ToolPlan(body.get("tools"), body.get("tool_choice"))
        schema = response_schema(body.get("response_format"))
        if schema is not None:
            Schema(schema)
        messages = plan.messages(messages)
        if any(m["role"] == "developer" for m in messages):
            raise ValueError("Use system for Qwen instructions")
        if messages[-1]["role"] not in ("user", "tool") or not messages[-1]["content"].strip():
            raise ValueError("Expected a final user prompt or tool result")
        structured = local or plan.tools or schema is not None or any(
            m["role"] == "tool" for m in messages)
        if not structured:
            messages = [dict(role=m["role"], content=m["content"]) for m in messages]
        stream = body.get("stream", False)
        thinking = body.get("enable_thinking", False)
        eagle = body.get("use_eagle3", "auto")
        temp = body.get("temperature", 0)
        limit = body.get("max_completion_tokens", body.get("max_tokens", 512))
        if (type(stream) is not bool or type(thinking) is not bool or
                (eagle != "auto" and type(eagle) is not bool) or
                type(temp) not in (int, float) or not 0 <= temp <= 2 or
                type(limit) is not int or not 1 <= limit <= 32768 or body.get("n", 1) != 1):
            raise ValueError("Invalid sampling, streaming or GAIA options")
        base = dict(id="chatcmpl-"+uuid4().hex, created=int(time()), model=body.get("model", "gaia"))
        message = dict(role="assistant")

        def frame(delta, finish=None, **extra):
            return dict(base, object="chat.completion.chunk", **extra,
                        choices=[dict(index=0, delta=delta, finish_reason=finish)])

        def chunk(delta, finish=None, **extra):
            self._sse(frame(delta, finish, **extra))

        reply, reasoning = [], []

        def emit(delta):
            if "reasoning_content" in delta:
                reasoning.append(delta["reasoning_content"])
            if "content" in delta:
                reply.append(delta["content"])
            if stream:
                if not self.streaming:
                    self.begin()
                    chunk(message)
                chunk(delta)
            else:
                for key, text in delta.items():
                    if key == "tool_calls":
                        continue
                    message[key] = message.get(key, "")+text

        def complete(runtime, messages, docs):
            if "input_ring_payload" in body:
                if docs != [] or structured:
                    raise ValueError("Use input rings with plain chat")
                soft, event = runtime.inputs.project(body["input_ring_payload"])
                runtime.broadcast("input_ring", event)
                if stream:
                    self.begin()
                    chunk(message)
                    self.wfile.write(b"event: input_ring\n")
                    self._sse(event)
                extra, finish = runtime.generate(messages, limit, thinking, eagle, temp, emit,
                                                 started, stream, soft=soft)
                extra["x_gaia_telemetry"]["input_ring"] = event
                return extra, finish
            if docs != []:
                if structured:
                    raise ValueError("Use document rings with plain chat")
                return pipeline.grounded(runtime, docs, messages, limit,
                                         thinking, eagle, temp, emit, started, stream)
            if not structured:
                return runtime.generate(messages, limit, thinking, eagle, temp, emit, started, stream)

            def generate(rows, selection, output):
                protocol = Hermes(runtime.model, selection, schema, thinking, limit, output)
                extra, finish = runtime.generate(rows, limit, thinking, eagle, temp, output,
                                                 started, stream, protocol)
                return extra, finish, protocol.parser.calls

            if local:
                registry = self.server.mcp
                selection = ToolPlan(agent.TOOLS + registry.tools(), body.get("tool_choice"))
                from ..gaia_harness.loop import adapt
                return adapt(runtime, generate, messages, selection, steps, self.server.workspace,
                             emit, registry, body, evolve)
            extra, finish, calls = generate(messages, plan, emit)
            if calls and finish == "tool_calls":
                message["tool_calls"] = calls
                message.setdefault("content", None)
            return extra, finish

        def run():
            runtime = self.server.runtime
            tab = runtime.sessions.activate(body.get("session_id", "default"))
            rows = messages
            if tab.session_id != "default" and rows[0]["role"] != "system":
                if len(rows) == 1 and rows[0]["role"] == "user":
                    rows = tab.messages + rows
                elif tab.messages and tab.messages[0]["role"] == "system":
                    rows = tab.messages[:1] + rows
            docs = body.get("active_doc_rings", tab.docs if tab.session_id != "default" else [])
            previous = tab.docs
            tab.docs = docs
            try:
                isolated = structured or docs or normalized or "input_ring_payload" in body
                cache = runtime.semantic
                proposal = cache.request(runtime, body, rows, docs, structured or normalized is not None,
                                         limit, thinking, temp)
                if proposal.status == "hit":
                    entry = proposal.entry
                    reply.append(entry.answer)
                    message["content"] = entry.answer
                    if entry.reasoning:
                        message["reasoning_content"] = entry.reasoning
                    finish = "stop"
                    timings = {"cache_status": "semantic_hit", "tok/s": 0, "decode_tok_s": 0,
                               "ttft_ms": (perf_counter()-started)*1000, "gpu_tokens": 0}
                    extra = dict(timings=timings, x_gaia_telemetry=runtime.state,
                                 usage=dict(prompt_tokens=0, completion_tokens=0, total_tokens=0))
                    if entry.citations:
                        extra["citations"] = entry.citations
                else:
                    with runtime.memory.isolated() if isolated else nullcontext():
                        extra, finish = complete(runtime, rows.copy(), docs)
                    if proposal.status == "miss":
                        cache.learn(proposal, "".join(reply), extra["usage"]["completion_tokens"],
                                    "".join(reasoning), extra.get("citations"), finish == "stop")
                    extra["timings"]["cache_status"] = "semantic_"+proposal.status
                extra["timings"].update(semantic_lookup_ms=proposal.lookup_ms, shapley_score=proposal.score,
                                        reuse_confidence=proposal.confidence)
                if messages[-1]["role"] == "user" and not normalized and "input_ring_payload" not in body:
                    runtime.memory.observe(messages[-1]["content"], tab.session_id,
                                           1. if proposal.status == "hit" else runtime.prefill_probability, docs)
                answer = dict(message, content="".join(reply))
                tab.messages = rows + [answer]
                tab.last_active = time()
                tab.thinking = thinking
                tab.token_count = extra["usage"]["total_tokens"]
                return extra, finish
            except Exception:
                tab.docs = previous
                raise
            finally:
                tab.ring_id = runtime.control.ring_id
                tab.confidence = runtime.control.confidence
                runtime.boundary()

        extra, finish = self.server.owner.submit(run).result()
        if evolve:
            return self._json(200, extra["harness"])
        if normalized is not None:
            extra["x_gaia_media_context"] = normalized
        if stream:
            if extra["timings"]["cache_status"] == "semantic_hit":
                # All frames are ready. Leave socket I/O to the HTTP thread.
                frames = [frame(dict(role="assistant"))]
                if "reasoning_content" in message:
                    frames.append(frame(dict(reasoning_content=message["reasoning_content"])))
                frames.extend([frame(dict(content=message["content"])), frame({}, finish, **extra)])
                self.begin()
                return self._sse("".join(json.dumps(f, allow_nan=False)+"\n\ndata: " for f in frames)+"[DONE]")
            if not self.streaming:
                emit({})
            chunk({}, finish, **extra)
            self._sse("[DONE]")
        else:
            message.setdefault("content", "")
            self._json(200, dict(base, object="chat.completion", **extra,
                choices=[dict(index=0, message=message, finish_reason=finish)]))


@contextmanager
def live_server(host, port, *, state_dir=None, fresh_state=False, auto_sleep=True,
                idle_nrem_sec=300, idle_rem_sec=900, nrem_mode="gd_only", workspace_root=None, mcp_config=None,
                radix_ram_mb=512, sidecar_device="cpu", sidecar_models_dir=None,
                semantic_cache_max_entries=4096, semantic_cache_error_budget=.045, semantic_cache_probe_rate=.02):
    if not all(math.isfinite(t) and t > 0 for t in (idle_nrem_sec, idle_rem_sec)):
        raise ValueError("Expected finite positive idle thresholds")
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("GAIA shares one local conversation. Use a loopback host.")
    directory = TemporaryDirectory() if state_dir is None else nullcontext(state_dir)
    with (directory as root, single_writer(root),
          ThreadingHTTPServer((host, port), Handler) as server, ThreadPoolExecutor(1) as owner):
        server.workspace = Path(workspace_root).resolve(strict=True) if workspace_root is not None else None
        if server.workspace and not server.workspace.is_dir():
            raise ValueError("Expected a workspace directory")
        server.owner = owner
        server.lock = Lock()
        server.listeners = set()

        def broadcast(event, data):
            with server.lock:
                for q in server.listeners:
                    try:
                        q.put_nowait((event, data))
                    except Full:
                        pass

        server.runtime = owner.submit(Runtime, broadcast, root, fresh_state, radix_ram_mb).result()
        from ..gaia_cache.astral import AstralCache, identity
        runtime = server.runtime
        def cache_event(event, payload):
            broadcast(event, dict(payload, regime=runtime.state["regime"]))

        runtime.semantic = owner.submit(AstralCache, root, runtime.model.tokenizer, cache_event,
                                        semantic_cache_max_entries, semantic_cache_error_budget,
                                        semantic_cache_probe_rate, fresh_state, identity(runtime)).result()
        runtime.memory.store.on_commit = lambda: runtime.semantic.sync(runtime)
        server.sidecar = SidecarManager(sidecar_device, sidecar_models_dir, broadcast=broadcast,
                                        arena=ARENA, limit=LIMIT)
        server.runtime.sidecar_peaks = server.sidecar.peaks
        server.stop, server.interrupted = Event(), Event()
        server.busy = 0
        server.last = perf_counter()

        def idle():
            with server.lock:
                elapsed = perf_counter() - server.last
            server.runtime.idle(elapsed, idle_nrem_sec, idle_rem_sec, nrem_mode, server.interrupted)

        def monitor():
            interval = min(1., max(.02, min(idle_nrem_sec, idle_rem_sec)/4))
            while not server.stop.wait(.025 if server.runtime.memory.deep["queue"] else interval):
                if not server.interrupted.is_set() and perf_counter()-server.last >= min(idle_nrem_sec, idle_rem_sec):
                    owner.submit(idle).result()

        timer = Thread(target=monitor, daemon=True)
        server.mcp = Registry(mcp_config)
        if auto_sleep:
            timer.start()
        try:
            owner.submit(server.mcp.refresh).result()
            print(f"GAIA listening on http://{host}:{server.server_port}/", flush=True)
            yield server
        finally:
            server.stop.set()
            server.interrupted.set()
            if auto_sleep:
                timer.join()
            owner.submit(server.mcp.close).result()
            try:
                owner.submit(runtime.semantic.save).result()
            finally:
                owner.submit(server.runtime.close).result()


def serve(host, port, **options):
    with live_server(host, port, **options) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

