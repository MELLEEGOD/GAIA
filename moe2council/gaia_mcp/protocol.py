"""Stateless JSON-RPC envelopes shared by GAIA and the stdio bridge."""
from uuid import uuid4

VERSION = "2026-07-28"
LEGACY = "2025-11-25"
VERSIONS = [VERSION, LEGACY]
PREFIX = "io.modelcontextprotocol/"
INFO = dict(name="gaia", version="6B")
CAPABILITIES = dict(tools={}, resources={})
TARGET = {"tools/call": "name", "resources/read": "uri"}


def request(method, **params):
    params["_meta"] = {PREFIX+"protocolVersion": VERSION,
                       PREFIX+"clientCapabilities": {}, PREFIX+"clientInfo": INFO}
    return dict(jsonrpc="2.0", id=uuid4().hex, method=method, params=params)


def headers(body, legacy=False):
    method = body["method"]
    result = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
              "MCP-Protocol-Version": LEGACY if legacy else VERSION, "Mcp-Method": method}
    if method in TARGET:
        result["Mcp-Name"] = body["params"][TARGET[method]]
    return result


def error(uid, code, message):
    return dict(jsonrpc="2.0", id=uid, error=dict(code=code, message=message))


def complete(uid, result, legacy):
    if not legacy:
        result = dict(result, resultType="complete", _meta={PREFIX+"serverInfo": INFO})
    return dict(jsonrpc="2.0", id=uid, result=result)


def validate(body, http):
    method = body.get("method")
    params = body.get("params", {})
    if (body.get("jsonrpc") != "2.0" or not isinstance(method, str) or not method
            or not isinstance(params, dict) or
            (method != "notifications/initialized" and type(body.get("id")) not in (str, int))):
        raise ValueError("Invalid JSON-RPC request")
    meta = params.get("_meta", {})
    if not isinstance(meta, dict):
        raise ValueError("Invalid metadata")
    version = meta.get(PREFIX+"protocolVersion")
    handshake = method in ("initialize", "notifications/initialized")
    legacy = handshake or (http.get("MCP-Protocol-Version") == LEGACY and version is None)
    target = params.get(TARGET[method]) if method in TARGET else None
    if method in TARGET and (not isinstance(target, str) or not target):
        raise ValueError("Missing tool name or resource URI")
    for key, expected in (("Mcp-Method", method), ("Mcp-Name", target),
                          ("MCP-Protocol-Version", LEGACY if legacy else version)):
        values = http.get_all(key, [])
        required = not legacy and key != "MCP-Protocol-Version" and expected is not None
        if (values or required) and values != [expected]:
            raise ValueError("Missing or mismatched "+key)
    if not legacy and isinstance(version, str) and version != VERSION:
        raise UnsupportedVersion(version)
    if not legacy and (version != VERSION or not isinstance(meta.get(PREFIX+"clientInfo"), dict)
                       or not isinstance(meta.get(PREFIX+"clientCapabilities"), dict)):
        raise ValueError("Expected MCP 2026-07-28 request metadata")
    return legacy


class UnsupportedVersion(ValueError):
    pass
