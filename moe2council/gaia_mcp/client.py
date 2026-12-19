"""Local-only MCP peers. All registry changes and calls run on GAIA's owner."""
from concurrent.futures import Future
from contextlib import suppress
from http.client import HTTPConnection
import json
from pathlib import Path
import subprocess
from threading import Thread
from time import monotonic
from urllib.parse import urlsplit

from ..structured_output import conforms
from ..tool_calls import MAX_CALL_BYTES as LIMIT, NAME, ToolPlan, strict_json
from . import protocol as rpc

def endpoint(url):
    target = urlsplit(url)
    if (target.scheme != "http" or target.hostname not in ("localhost", "127.0.0.1")
            or target.username is not None or target.fragment or target.port == 0):
        raise ValueError("Expected a loopback HTTP MCP URL")
    return target.port or 80, (target.path or "/") + ("?"+target.query if target.query else "")


def http_post(target, body, timeout, legacy=False):
    port, path = target
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", path, json.dumps(body, allow_nan=False), rpc.headers(body, legacy))
        with conn.getresponse() as response:
            if response.status == 202 and "id" not in body:
                return None
            if response.getheader("Content-Type", "").split(";")[0] == "text/event-stream":
                remaining = LIMIT
                while remaining:
                    line = response.readline(remaining)
                    if not line:
                        break
                    remaining -= len(line)
                    if line.startswith(b"data:"):
                        event = strict_json(line[5:].decode())
                        if event.get("id") == body.get("id"):
                            return event
                raise ValueError("Missing MCP response")
            raw = response.read(LIMIT+1)
            if len(raw) > LIMIT:
                raise ValueError("Oversized MCP response")
            return strict_json(raw.decode())
    finally:
        conn.close()


class Peer:
    def __init__(self, name, config):
        if not NAME.fullmatch(name) or "__" in name or not isinstance(config, dict):
            raise ValueError("Invalid MCP server")
        self.name = name
        self.timeout = config.get("timeout", 10)
        if type(self.timeout) not in (float, int) or not 0 < self.timeout <= 180:
            raise ValueError("Expected MCP timeout in seconds (0, 180]")
        self.transport = config.get("transport", "http" if "url" in config else "stdio")
        self.process = None
        self.tools = []
        self.expires = 0
        self.error = None
        if self.transport == "http":
            self.target = endpoint(config["url"])
        elif self.transport == "stdio":
            args = config.get("args", [])
            command = config.get("command")
            if (not isinstance(command, str) or not command or not isinstance(args, list)
                    or not all(isinstance(arg, str) for arg in args)):
                raise ValueError("Invalid MCP command or args")
            self.argv = [command, *args]
        else:
            raise ValueError("Invalid MCP transport")

    def close(self, *, abort=False):
        proc, self.process = self.process, None
        if proc is not None:
            if not abort:
                with suppress(OSError):
                    proc.stdin.close()
                with suppress(subprocess.TimeoutExpired):
                    proc.wait(.5)
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            with suppress(OSError):
                proc.stdin.close()
            proc.stdout.close()

    def exchange(self, method, **params):
        body = rpc.request(method, **params)
        if self.transport == "stdio":
            if self.process is None or self.process.poll() is not None:
                self.close()
                self.process = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                stderr=subprocess.DEVNULL)
            proc = self.process
        future = Future()

        def send():
            try:
                if self.transport == "http":
                    reply = http_post(self.target, body, self.timeout)
                else:
                    proc.stdin.write(json.dumps(body, allow_nan=False).encode()+b"\n")
                    proc.stdin.flush()
                    while True:
                        raw = proc.stdout.readline(LIMIT+1)
                        if not raw.endswith(b"\n") or len(raw) > LIMIT:
                            raise ValueError("Invalid MCP line")
                        reply = strict_json(raw.decode())
                        if "id" in reply or "method" not in reply:
                            break
                future.set_result(reply)
            except Exception as exc:
                future.set_exception(exc)

        Thread(target=send, daemon=True).start()
        try:
            reply = future.result(self.timeout)
            if reply.get("id") != body["id"] or reply.get("jsonrpc") != "2.0" or "error" in reply:
                raise ValueError("MCP request failed")
            result = reply["result"]
            if result.get("resultType") != "complete":
                raise ValueError("Expected complete MCP result")
            return result
        except Exception:
            self.close(abort=True)
            raise

    def discover(self):
        if monotonic() < self.expires:
            return
        self.tools = []
        try:
            info = self.exchange("server/discover")
            if rpc.VERSION not in info["supportedVersions"] or "tools" not in info["capabilities"]:
                raise ValueError("Unsupported MCP peer")
            listing = self.exchange("tools/list")
            tools = []
            for item in listing["tools"]:
                name = item["name"]
                if not NAME.fullmatch(name) or not isinstance(item["inputSchema"], dict):
                    raise ValueError("Invalid MCP tool")
                tools.append(dict(type="function", function=dict(name=f"mcp__{self.name}__{name}",
                    description=item.get("description", ""), parameters=item["inputSchema"])))
            ttl = listing.get("ttlMs", 0)
            if type(ttl) is not int or ttl < 0 or listing.get("cacheScope", "private") not in ("private", "public"):
                raise ValueError("Invalid MCP cache TTL")
            self.tools = ToolPlan(tools).tools
            self.expires = monotonic()+ttl/1000
            self.error = None
        except Exception as exc:
            self.tools = []
            self.error = type(exc).__name__
            self.close()


class Registry:
    def __init__(self, path):
        self.path = path
        self.peers = {}
        self.status = []

    def close(self):
        for peer in self.peers.values():
            peer.close()

    def refresh(self):
        if self.path is not None:
            try:
                configs = strict_json(Path(self.path).read_text("utf-8-sig"))["mcpServers"]
                peers = {key: Peer(key, value) for key, value in configs.items()}
            except (OSError, KeyError, TypeError, AttributeError, ValueError) as exc:
                raise ValueError("Invalid MCP configuration") from exc
            self.close()
            self.peers = peers
            self.tools()
        return self.status

    def tools(self):
        tools, status = [], []
        for peer in self.peers.values():
            peer.discover()
            tools.extend(peer.tools)
            status.append(dict(name=peer.name, transport=peer.transport, error=peer.error,
                               tools=[t["function"]["name"] for t in peer.tools]))
        self.status = status
        return tools

    def execute(self, name, args):
        if not isinstance(name, str) or not name.startswith("mcp__") or "__" not in name[5:]:
            return dict(error="Tool not allowed")
        _, server, remote = name.split("__", 2)
        peer = self.peers.get(server)
        tool = peer and next((t["function"] for t in peer.tools if t["function"]["name"] == name), None)
        if not tool:
            return dict(error="Tool not allowed")
        if not conforms(args, tool["parameters"]):
            return dict(error="Invalid tool arguments")
        try:
            result = peer.exchange("tools/call", name=remote, arguments=args)
            data = result.get("structuredContent")
            if data is None:
                data = "\n".join(c["text"] for c in result["content"] if c["type"] == "text")
            if len(json.dumps(data, allow_nan=False)) > 8192:
                return dict(error="MCP result too large")
            return {"error" if result.get("isError") else "result": data}
        except TimeoutError:
            return dict(error="MCP tool timed out")
        except Exception:
            return dict(error="MCP tool failed")
