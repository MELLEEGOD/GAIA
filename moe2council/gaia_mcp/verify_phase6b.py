"""Run on an exclusive GPU with .buildtools/activate.ps1 dot-sourced."""
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from unittest.mock import patch
from urllib.error import HTTPError


def mock(body, name, answer):
    params = body["params"]
    meta = params["_meta"]
    assert meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
    assert "io.modelcontextprotocol/clientCapabilities" in meta and meta["io.modelcontextprotocol/clientInfo"]
    if body["method"] == "server/discover":
        result = dict(supportedVersions=["2026-07-28"], capabilities=dict(tools={}))
    elif body["method"] == "tools/list":
        schema = dict(type="object", properties=dict(city=dict(type="string", enum=["Paris", "slow"])),
                      required=["city"], additionalProperties=False)
        result = dict(tools=[dict(name=name, description="Return the "+name+" code for a city.",
                                  inputSchema=schema)], ttlMs=600000, cacheScope="private")
    else:
        assert body["method"] == "tools/call" and params["name"] == name
        if params["arguments"] == {"city": "slow"}:
            sleep(5)
        else:
            assert params["arguments"] == {"city": "Paris"}
        result = dict(content=[dict(type="text", text=answer)])
    result.update(resultType="complete", _meta={"io.modelcontextprotocol/serverInfo": dict(name=name, version="1")})
    return dict(jsonrpc="2.0", id=body["id"], result=result)


if __name__ == "__main__" and "--mock" in sys.argv:
    for line in sys.stdin:
        print(json.dumps(mock(json.loads(line), "south", "COBALT")), flush=True)
    sys.exit()


from .. import http_server
from ..gaia_server import live_server, verify_live_server as api
from ..gaia_server.verify_phase5c import chat
from . import protocol as rpc
from .client import Peer


class MockHTTP(BaseHTTPRequestHandler):
    lists = 0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.headers["Mcp-Method"] == body["method"]
        assert self.headers["MCP-Protocol-Version"] == rpc.VERSION
        if body["method"] == "tools/call":
            assert self.headers["Mcp-Name"] == "north"
        if body["method"] == "tools/list":
            MockHTTP.lists += 1
        data = json.dumps(mock(body, "north", "AMBER")).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except OSError:
            pass


def compliance(port):
    def post(body, headers):
        conn = HTTPConnection("127.0.0.1", port, timeout=180)
        try:
            conn.request("POST", "/mcp", json.dumps(body), headers)
            response = conn.getresponse()
            return response.status, json.loads(response.read() or b"null")
        finally:
            conn.close()

    def check(method, **params):
        body = rpc.request(method, **params)
        status, reply = post(body, rpc.headers(body))
        assert status == 200 and reply["id"] == body["id"], reply
        result = reply["result"]
        assert result["resultType"] == "complete" and result["_meta"][rpc.PREFIX+"serverInfo"]
        return result

    assert check("server/discover")["supportedVersions"] == [rpc.VERSION, rpc.LEGACY]
    for kind, count in (("tools", 8), ("resources", 2)):
        listing = check(kind+"/list")
        assert len(listing[kind]) == count and listing["ttlMs"] > 0 and listing["cacheScope"] == "private"
    for uri, name in (("state", "gaia_get_state"), ("ringgraph", "gaia_inspect_rings")):
        data = json.loads(check("resources/read", uri="gaia://"+uri)["contents"][0]["text"])
        assert data["nodes"] and "edges" in data and check("tools/call", name=name)["structuredContent"] == data
    answer = check("tools/call", name="gaia_ask", arguments=dict(
        prompt="What is 6 times 7? Answer only with the number.", enable_thinking=False, use_eagle3=True))
    print("gaia_ask", answer["structuredContent"])
    assert "42" in answer["structuredContent"]["text"] and answer["structuredContent"]["timings"]
    body = rpc.request("tools/call", name="gaia_get_state")
    for key in ("Mcp-Name", "Mcp-Method"):
        for wrong in (None, "other"):
            headers = rpc.headers(body)
            if wrong:
                headers[key] = wrong
            else:
                del headers[key]
            status, reply = post(body, headers)
            assert status == 400 and reply["error"]["code"] == -32600
    init = dict(jsonrpc="2.0", id=1, method="initialize", params=dict(protocolVersion=rpc.LEGACY))
    assert post(init, {})[1]["result"]["protocolVersion"] == rpc.LEGACY
    assert post(dict(jsonrpc="2.0", method="notifications/initialized"), {}) == (202, None)
    bridge = Peer("bridge", dict(command=sys.executable, timeout=90,
        args=["-m", "moe2council.gaia_mcp.stdio_server", "--url", api.BASE+"/mcp"]))
    try:
        assert rpc.VERSION in bridge.exchange("server/discover")["supportedVersions"]
        assert {t["name"] for t in bridge.exchange("tools/list")["tools"]} == {
            "gaia_get_state", "gaia_inspect_rings", "gaia_trigger_nrem", "gaia_trigger_rem",
            "gaia_ask", "gaia_list_ingested", "gaia_ingest_repo", "gaia_gui_step"}
    finally:
        bridge.close()
    print("Gate 1 PASS")


def verify(host, port, **options):
    with live_server(host, port, **options) as server:
        api.BASE = f"http://127.0.0.1:{server.server_port}"
        Thread(target=server.serve_forever, daemon=True).start()
        registry = server.mcp
        try:
            compliance(server.server_port)
            with api.request("/v1/gaia/mcp/servers") as response:
                status = json.load(response)["servers"]
                print(status)
                assert len(status) == 2 and all(p["tools"] for p in status)
            with api.request("/v1/gaia/telemetry") as events:
                assert events.readline().startswith(b"event: telemetry")
                msg, finish = chat("Use both tools one at a time. First call mcp__web__north for Paris. "
                    "Then call mcp__pipe__south for Paris. Finally print both returned codes.",
                    agent_mode=True, max_steps=2)
                assert finish == "stop" and all(word in msg["content"] for word in ("AMBER", "COBALT"))
                for peer in ("web", "pipe"):
                    for phase in ("running", "complete"):
                        for line in events:
                            if line == b"event: tool\n":
                                break
                            assert not line.startswith(b":")
                        event = json.loads(events.readline()[6:])
                        print(event)
                        assert event["source"] == "mcp" and event["mcp_server"] == peer
                        assert event["status"] == phase and event["arguments"] == {"city": "Paris"}
            assert MockHTTP.lists == 1
            print("Gate 2 PASS")
            try:
                chat("Run unknown tool", agent_mode=True,
                     tool_choice=dict(type="function", function=dict(name="mcp__evil__north")))
                raise AssertionError("Unlisted tool accepted")
            except HTTPError as exc:
                assert exc.code == 400
            child = registry.peers["pipe"].process
            for name in ("mcp__web__north", "mcp__pipe__south"):
                for args in ({"city": "London"}, {"city": "Paris", "extra": True}, {}):
                    assert "Invalid" in registry.execute(name, args)["error"]
                start = monotonic()
                assert "timed out" in registry.execute(name, {"city": "slow"})["error"]
                assert monotonic()-start < 3
            assert child.poll() is not None
            with api.request("/v1/gaia/mcp/refresh", {}) as response:
                assert json.load(response)["servers"] == status and MockHTTP.lists == 2
            child = registry.peers["pipe"].process
            state = api.state()
            assert state["memory"]["graph_recaptures"] == 0
            peak = state["vram"]
            assert max(peak["peak_allocated_gib"], peak["peak_reserved_gib"]) <= 4.5
        finally:
            server.shutdown()
    assert child.poll() is not None
    print("Gate 3 PASS")
    print("Gate 4 PASS zero recaptures", peak)


def main():
    with TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), MockHTTP) as mock_server:
        Thread(target=mock_server.serve_forever, daemon=True).start()
        config = Path(directory)/"mcp.json"
        config.write_text(json.dumps(dict(mcpServers=dict(
            web=dict(url=f"http://127.0.0.1:{mock_server.server_port}/mcp", timeout=1),
            pipe=dict(command=sys.executable, args=["-I", "-S", __file__, "--mock"], timeout=1)))))
        try:
            with patch("moe2council.gaia_server.serve", verify):
                http_server.main(["--gaia", "--port", "0", "--state-dir", directory, "--no-auto-sleep",
                                  "--mcp-config", str(config)])
        finally:
            mock_server.shutdown()


if __name__ == "__main__":
    if "--serving" in sys.argv:
        main()
    else:
        for module, args in ((__spec__.name, ["--serving"]), ("moe2council.gaia_server.verify_phase5c", [])):
            subprocess.run([sys.executable, "-u", "-m", module, *args], check=True)
        print("Gate 5 PASS")
