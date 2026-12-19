"""Run with .buildtools/activate.ps1 dot-sourced, on an exclusive GPU."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
from unittest.mock import patch
from urllib.error import HTTPError

from . import agent, live_server, verify_live_server as api
from ..structured_output import conforms

CHAT = "/v1/chat/completions"
CALC = dict(type="function", function=dict(name="calc_python"))
PROMPT = "Call calc_python once with the expression 17*19. Then give only the numeric result."


def chat(prompt, stream=False, history=None, **options):
    body = dict(messages=history or [dict(role="user", content=prompt)], stream=stream,
                max_tokens=768, **options)
    with api.request(CHAT, body) as response:
        if not stream:
            data = json.load(response)
            choice = data["choices"][0]
            msg = choice["message"]
        else:
            msg = {}
            for line in response:
                if not line.strip():
                    continue
                if line.strip() == b"data: [DONE]":
                    break
                data = json.loads(line.removeprefix(b"data: "))
                assert "error" not in data, data
                choice = data["choices"][0]
                for k, v in choice["delta"].items():
                    if k != "tool_calls":
                        msg[k] = msg.get(k, "") + v
                        continue
                    delta, = v
                    assert delta.pop("index") == 0
                    if "id" in delta:
                        msg[k] = [delta]
                    else:
                        msg[k][0]["function"]["arguments"] += delta["function"]["arguments"]
            else:
                raise AssertionError("Missing SSE terminator")
    assert data["x_gaia_telemetry"]["memory"]["graph_recaptures"] == 0
    print(stream, choice["finish_reason"], str(msg)[-220:], flush=True)
    return msg, choice["finish_reason"]


def sandbox(root):
    def check(name, **args):
        return json.loads(agent.execute(name, args, root, api.state()))

    assert check("read_file", path="note.txt")["result"] == "cobalt"
    assert check("search_files", query="cobalt")["result"] == [["note.txt", "cobalt"]]
    assert check("gaia_inspect_memory")["result"]["nodes"]
    for path in ("../../Windows/win.ini", r"..\..\Windows\win.ini", str(root/"note.txt"), "NUL", "note.txt:stream"):
        assert "error" in check("read_file", path=path)
    assert "error" in check("shell")
    assert "error" in check("calc_python", expression=42)
    assert "error" in check("calc_python", expression="__import__('os')")
    original = subprocess.run

    def stall(cmd, **kwargs):
        assert kwargs["timeout"] == 3
        return original([sys.executable, "-I", "-S", "-c", "import time; time.sleep(10)"], **kwargs)

    with patch.object(agent.subprocess, "run", stall):
        start = perf_counter()
        assert "timed out" in check("calc_python", expression="1")["error"]
        assert 2.9 <= perf_counter()-start < 6
    for n in (0, 7, True):
        try:
            chat(PROMPT, agent_mode=True, max_steps=n)
        except HTTPError as exc:
            assert exc.code == 400
        else:
            raise AssertionError("Invalid step cap accepted")


def verify(server, root):
    runtime = server.runtime
    graphs = tuple(g.graph for g in runtime.decoder.graphs.values())
    for thinking in (False, True):
        for stream in (False, True):
            msg, finish = chat(PROMPT, stream, enable_thinking=thinking,
                               tools=agent.TOOLS[:1], tool_choice="required")
            assert finish == "tool_calls" and bool(msg.get("reasoning_content")) == thinking
            assert "<think>" not in str(msg) and "</think>" not in str(msg)
            call, = msg["tool_calls"]
            assert call["id"].startswith("call_") and call["type"] == "function"
            fn = call["function"]
            assert fn["name"] == "calc_python" and conforms(json.loads(fn["arguments"]), agent.SCHEMAS[fn["name"]])
    history = [dict(role="user", content=PROMPT), msg,
               dict(role="tool", tool_call_id=call["id"], content="323")]
    assert "323" in chat("", history=history, tools=agent.TOOLS, tool_choice="none")[0]["content"]
    msg, finish = chat(PROMPT, True, tools=agent.TOOLS[:1], tool_choice="auto")
    assert finish == "tool_calls" and msg["tool_calls"][0]["function"]["name"] == "calc_python"
    token = runtime.model.tokenizer.convert_tokens_to_ids("<tool_response>")
    original = runtime.decoder.prefill

    def fabricate(*args, **kwargs):
        original(*args, **kwargs)
        return token

    with patch.object(runtime.decoder, "prefill", fabricate):
        msg, finish = chat("Test", True, tools=agent.TOOLS)
        assert finish == "stop" and not msg.get("content") and not msg.get("tool_calls")
    print("Gate 1 PASS")
    item = dict(type="object", properties=dict(color=dict(enum=["red", "blue"]), count=dict(type="integer")),
                required=["color", "count"], additionalProperties=False)
    nested = dict(type="object", properties=dict(items=dict(type="array", items=item),
                  ok=dict(type="boolean"), note=dict(type="null"), price=dict(type="number")),
                  required=["items", "ok", "note", "price"], additionalProperties=False)
    for i, schema in enumerate((None, item, nested, item, nested)):
        fmt = dict(type="json_object") if schema is None else dict(
            type="json_schema", json_schema=dict(name="order", schema=schema))
        msg, finish = chat('Output JSON only. One red item, count 7, ok true, note null, price 1.5.',
                           bool(i%2), response_format=fmt, temperature=.4 if i == 3 else 0)
        assert finish == "stop" and conforms(json.loads(msg["content"]), schema or dict(type="object"))
    msg, finish = chat("Reply with just the integer 12345.", response_format=dict(
        type="json_schema", json_schema=dict(name="integer", schema=dict(type="integer"))))
    assert finish == "stop" and json.loads(msg["content"]) == 12345
    print("Gate 2 PASS 6/6 JSON + 4/4 required tools")
    sandbox(root)
    with api.request("/v1/gaia/telemetry") as events:
        assert events.readline().startswith(b"event: telemetry")
        msg, finish = chat(PROMPT, True, agent_mode=True, max_steps=1, tool_choice=CALC)
        assert "323" in msg["content"] and finish == "stop"
        for status in ("running", "complete"):
            for line in events:
                if line == b"event: tool\n":
                    break
                assert line != b": keepalive\n", "Missing tool telemetry"
            data = json.loads(events.readline()[6:])
            print(data)
            assert data["step"] == 1 and data["tool_name"] == "calc_python" and data["status"] == status
        assert "323" in data["result_preview"]
    print("Gate 3 PASS")
    assert graphs == tuple(g.graph for g in runtime.decoder.graphs.values())
    vram = api.state()["vram"]
    assert max(vram["peak_allocated_gib"], vram["peak_reserved_gib"]) <= 4.5
    print("Gate 4 PASS", vram)


def main():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root/"note.txt").write_text("cobalt")
        with live_server("127.0.0.1", 0, workspace_root=root, auto_sleep=False) as server:
            api.BASE = f"http://127.0.0.1:{server.server_port}"
            Thread(target=server.serve_forever, daemon=True).start()
            try:
                verify(server, root)
            finally:
                server.shutdown()


if __name__ == "__main__":
    if "--serving" in sys.argv:
        main()
    else:
        subprocess.run([sys.executable, "-u", "-m", __spec__.name, "--serving"], check=True)
        # Phase 5B includes live_server, TTFT, spec and Phase 4B tests.
        subprocess.run([sys.executable, "-u", "-m", "moe2council.gaia_server.verify_phase5b"], check=True)
