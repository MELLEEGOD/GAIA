"""Expose published snapshots and serialize mutations on the runtime owner."""
import json
from time import perf_counter

from ..structured_output import conforms
from . import protocol as rpc


def tool(name, description, required=(), **properties):
    return dict(name=name, description=description, inputSchema=dict(
        type="object", properties=properties, required=list(required), additionalProperties=False))


TOOLS = [
    tool("gaia_gui_step", "Predict one GUI action without executing it.",
         ["session_id", "goal", "image_base64"], session_id=dict(type="string"),
         goal=dict(type="string"), image_base64=dict(type="string"), step_budget=dict(type="integer"),
         min_confidence=dict(type="number")),
    tool("gaia_list_ingested", "List document and repository rings."),
    tool("gaia_ingest_repo", "Index a folder under the configured workspace.", ["path"],
         path=dict(type="string"), ring_name=dict(type="string"), consolidate=dict(type="boolean"),
         chunk_tokens=dict(type="integer"), nrem_mode=dict(type="string")),
    tool("gaia_get_state", "Read live GAIA telemetry and adapters."),
    tool("gaia_inspect_rings", "Read rings, backlinks and weighted edges."),
    tool("gaia_trigger_nrem", "Queue one NREM consolidation.",
         mode=dict(type="string", enum=["gd_only", "hypernet_only", "hypernet_warmstart"])),
    tool("gaia_trigger_rem", "Queue one REM dream and guarded prune tick."),
    tool("gaia_ask", "Ask local Qwen3-4B in the shared GAIA session.", ["prompt"],
         prompt=dict(type="string"), enable_thinking=dict(type="boolean"), use_eagle3=dict(type="boolean")),
]
SCHEMAS = {item["name"]: item["inputSchema"] for item in TOOLS}
RESOURCES = [dict(uri="gaia://"+name, name=name, mimeType="application/json")
             for name in ("state", "ringgraph")]
CACHE = dict(ttlMs=60000, cacheScope="private")


def graph(server):
    def snapshot():
        rings = server.runtime.rings
        nodes = [dict(id=key, **ring.model_dump(exclude={"source"}),
                      backlinks=[src for src, other in rings.items() if key in other.outgoing])
                 for key, ring in rings.items()]
        edges = [dict(source=src, target=dst, **edge.model_dump())
                 for src, ring in rings.items() for dst, edge in ring.outgoing.items()]
        return dict(nodes=nodes, edges=edges)

    return server.owner.submit(snapshot).result(timeout=30)


def ask(runtime, args):
    text = []

    def emit(delta):
        text.append(delta.get("content", ""))

    try:
        info, finish = runtime.generate([dict(role="user", content=args["prompt"])], 512,
            args.get("enable_thinking", False), args.get("use_eagle3", "auto"), 0, emit, perf_counter())
        return dict(text="".join(text), timings=info["timings"], usage=info["usage"], finish_reason=finish)
    finally:
        runtime.boundary()


def call(server, name, args):
    if name not in SCHEMAS or not conforms(args, SCHEMAS[name]):
        raise ValueError("Unknown tool or invalid arguments")
    runtime = server.runtime
    if name in ("gaia_list_ingested", "gaia_ingest_repo"):
        from ..gaia_ingest.pipeline import ingest, sources
        if name == "gaia_list_ingested":
            return server.owner.submit(sources, runtime).result()
        return server.owner.submit(ingest, runtime, "repo", args, server.workspace).result()
    if name == "gaia_gui_step":
        return server.owner.submit(runtime.gui.step, args).result()
    if name == "gaia_get_state":
        return runtime.state
    if name == "gaia_inspect_rings":
        return graph(server)
    if name == "gaia_ask":
        if not args["prompt"].strip() or len(args["prompt"]) > 32768:
            raise ValueError("Expected a nonempty prompt up to 32768 characters")
        future = server.owner.submit(ask, runtime, args)
        try:
            return future.result(timeout=180)
        except TimeoutError:
            future.cancel()
            raise
    runtime.request_sleep(name.rsplit("_", 1)[1], None, args.get("mode", "gd_only"))
    server.owner.submit(runtime.boundary)
    return dict(status="queued")


def dispatch(server, body, headers):
    uid = body.get("id")
    try:
        legacy = rpc.validate(body, headers)
    except rpc.UnsupportedVersion as exc:
        reply = rpc.error(uid, -32022, "Unsupported protocol version")
        reply["error"]["data"] = dict(supported=rpc.VERSIONS, requested=str(exc))
        return 400, reply
    except ValueError as exc:
        return 400, rpc.error(uid if type(uid) in (str, int) else None, -32600, str(exc))
    method, params = body["method"], body.get("params", {})
    try:
        if method == "notifications/initialized":
            return 202, None
        if method == "initialize":
            result = dict(protocolVersion=rpc.LEGACY, capabilities=rpc.CAPABILITIES, serverInfo=rpc.INFO)
        elif method == "server/discover":
            result = dict(supportedVersions=rpc.VERSIONS, capabilities=rpc.CAPABILITIES,
                          serverInfo=rpc.INFO, **CACHE)
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = dict(tools=TOOLS, **CACHE)
        elif method == "resources/list":
            result = dict(resources=RESOURCES, **CACHE)
        elif method == "resources/read":
            uri = params["uri"]
            state = server.runtime.state
            if uri not in ("gaia://state", "gaia://ringgraph"):
                return 200, rpc.error(uid, -32002, "Unknown resource")
            data = state if uri == "gaia://state" else graph(server)
            result = dict(contents=[dict(uri=uri, mimeType="application/json", text=json.dumps(data))],
                          ttlMs=0, cacheScope="private")
        elif method == "tools/call":
            data = call(server, params["name"], params.get("arguments", {}))
            result = dict(content=[dict(type="text", text=json.dumps(data))], structuredContent=data, isError=False)
        else:
            return 200, rpc.error(uid, -32601, "Method not found")
        return 200, rpc.complete(uid, result, legacy)
    except ValueError as exc:
        return 200, rpc.error(uid, -32602, str(exc))
    except Exception:
        return 200, rpc.error(uid, -32603, "GAIA operation failed")


def post(handler):
    try:
        body = handler._body()
    except (ValueError, RecursionError):
        return handler._json(400, rpc.error(None, -32700, "Invalid JSON body"))
    status, response = dispatch(handler.server, body, handler.headers)
    if response is None:
        handler.send_response(status)
        handler.send_header("Content-Length", "0")
        handler.end_headers()
    else:
        handler._json(status, response)
