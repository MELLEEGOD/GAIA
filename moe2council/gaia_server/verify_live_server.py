"""Run against a freshly started --gaia server on loopback."""
import json
from queue import Queue
import re
import subprocess
import sys
from threading import Thread
from time import perf_counter
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:8080"
events = Queue()
ticks = []


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    return urlopen(Request(BASE+path, data, {"Content-Type": "application/json"}), timeout=180)


def state():
    with request("/v1/gaia/state") as response:
        return json.load(response)


def listen():
    with request("/v1/gaia/telemetry") as response:
        while True:
            line = response.readline()
            if line.startswith(b":"):
                assert response.readline() == b"\n"
                continue
            assert line.startswith(b"event: ")
            data = response.readline()
            assert data.startswith(b"data: ") and response.readline() == b"\n"
            event, payload = line[7:].strip().decode(), json.loads(data[6:])
            if event == "tick":
                ticks.append((perf_counter(), payload))
            else:
                events.put((event, payload))


def chat(prompt, stream=True, thinking=False, limit=128, eagle="auto", history=None):
    messages = history if history is not None else []
    messages.append(dict(role="user", content=prompt))
    start = perf_counter()
    with request("/v1/chat/completions", dict(model="gaia", messages=messages,
                 stream=stream, max_tokens=limit, enable_thinking=thinking,
                 use_eagle3=eagle)) as response:
        if stream:
            assert response.headers.get_content_type() == "text/event-stream"
            message = {}
            first = None
            count = 0
            while True:
                line = response.readline()
                assert line.startswith(b"data: ") and response.readline() == b"\n"
                if line == b"data: [DONE]\n":
                    end = perf_counter()
                    break
                data = json.loads(line[6:])
                assert data["object"] == "chat.completion.chunk", data
                choice = data["choices"][0]
                for key, value in choice["delta"].items():
                    if key != "role" and value:
                        first = first or perf_counter()
                        count += 1
                    message[key] = message.get(key, "")+value
            assert choice["finish_reason"] in ("stop", "length") and first
            # Handoff time after the first delta can dwarf a short decode.
            if count >= 64 and end-first > .5:
                live = [s for t, s in ticks if first <= t < end]
                assert len(live) >= 2, live
                for sample in live:
                    assert {"ts_ms", "tok_s", "vram_alloc_gib", "vram_res_gib",
                            "eagle_alpha", "eagle_active", "active_ring", "regime",
                            "c_primary", "c_scouts", "kl_div"} <= sample.keys()
                    assert sample["tok_s"] > 0 and sample["vram_alloc_gib"] <= sample["vram_res_gib"] <= 4.5
                print("Live ticks", len(live), "Hz", round((len(live)-1)*1000 /
                      (live[-1]["ts_ms"]-live[0]["ts_ms"]), 1))
            print("wire TTFT ms", round(1000*(first-start), 1),
                  "delta/s", round((count-1)/(end-first), 2))
        else:
            data = json.load(response)
            assert data["object"] == "chat.completion"
            message = data["choices"][0]["message"]
    answer = message["content"].strip()
    assert answer and "<think>" not in answer and "</think>" not in answer
    assert bool(message.get("reasoning_content")) == thinking
    s = data["x_gaia_telemetry"]
    print(stream, thinking, data["timings"], s["domain"], s["regime"], repr(answer[:150]))
    messages.append(dict(role="assistant", content=answer))
    return answer, s


def sleep(kind, **body):
    with request("/v1/gaia/sleep/"+kind, body) as response:
        assert response.status == 202
    while True:
        event, s = events.get(timeout=180)
        if event == "sleep":
            print(s["sleep"], s["last_nrem"])
            assert s["sleep"]["status"] != "failed"
            if s["sleep"]["status"] == "complete":
                return s


def main():
    Thread(target=listen, daemon=True).start()
    assert events.get(timeout=15)[0] == "telemetry"
    chat("What is 14 + 23? Reply only with the number.")
    for thinking in (False, True):
        for stream in (True, False):
            answer, s = chat("Solve for x: 2x + 5 = 15. Show your steps briefly.",
                             stream, thinking, 1536)
            assert re.search(r"x\s*=\s*5\b", answer) and s["eagle3"]["active"]
    print("Gate 1 PASS")
    assert ticks, "No streaming telemetry"
    history = []
    turns = [("What is 14 + 23? Reply only with the number.", "math"),
             ("Solve for x: 3x + 4 = 19. Reply only with x = the number.", "math"),
             ("Write a Python function that adds two numbers. Only code.", "math"),
             ("Write a Python function called square that returns its argument squared. Only code.", "code"),
             ("Which network protocol is reliable, TCP or UDP? Reply with one acronym.", "code"),
             ("What does RAM stand for?", "systems")]
    for prompt, domain in turns:
        _, s = chat(prompt, history=history)
        assert state()["domain"] == domain
    stages, regimes = [], set()
    while not events.empty():
        event, s = events.get()
        regimes.add(s["regime"])
        if event == "handoff":
            assert s["from_ring"] != s["to_ring"] and 0 < s["edge_weight"] <= 1
            stages.append(s["stage"])
    assert {"STAY_PUT", "TARGETED_ALIEN"} <= regimes
    assert stages == ["evicted", "cushion", "hot_attach", "unload"]*2, stages
    print("Gate 2 PASS", stages)
    with request("/") as response:
        page = response.read()
        assert response.status == 200 and b"Run NREM Sleep" in page
        assert page.count(b"<canvas") >= 2 and b"requestAnimationFrame" in page
        assert not re.search(rb"https?://|(?:src|href)=[\"']//", page, re.I)
    history = history[:4]
    for prompt, _ in turns[2:4]:
        chat(prompt, history=history)
    s = sleep("rem")
    assert s["sleep"].get("pair") and len(s["edges"]) >= 4
    chat("Remember that the color assigned to station Zorvex is blue. Reply OK.")
    s = sleep("nrem", topic="the color assigned to station Zorvex")
    assert s["last_nrem"]["retention"] and s["ring_id"] in s["adapters"]
    assert not s["memory"]["total_tokens"]
    assert any(n["distilled"] and n["backlinks"] for n in s["nodes"])
    print("Gate 3 PASS")
    with request("/v1/gaia/session/reset", {}) as response:
        assert json.load(response)["memory"]["total_tokens"] == 0
    notes = "Weather data was recorded by observers at the station every morning. "*390
    for eagle in ("auto", True):
        _, s = chat(notes+" Ignore the notes. List integers from 1 through 100 separated by commas.",
                    limit=96, eagle=eagle)
        assert s["memory"]["tier"] == "Zero-Copy Paged" and s["memory"]["spotlight_hit_rate"] is not None
        assert s["eagle3"]["active"] == (eagle is True)
    allocations = []
    for _ in range(3):
        _, s = chat("What is 6 times 7?", eagle=False)
        assert not s["eagle3"]["active"]
        with request("/v1/gaia/session/reset", {}) as response:
            assert json.load(response)["memory"]["total_tokens"] == 0
        answer, s = chat("4+4=", thinking=True, limit=2048)
        assert s["memory"]["tier"] == "Static" and s["eagle3"]["active"]
        assert re.search(r"\b8\b", answer), answer
        allocations.append(s["vram"]["allocated_gib"])
    print("Off -> Auto allocations GiB", allocations)
    assert allocations[-1] <= allocations[0] + 1/1024
    vram = state()["vram"]
    print("Peak GiB including arena", vram)
    assert max(vram["peak_allocated_gib"], vram["peak_reserved_gib"]) <= 4.5
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_gaia_spec.py",
                    "tests/test_gaia_control.py", "tests/test_gaia_control_plane.py",
                    "tests/test_gaia_sleep.py", "tests/test_http_server.py"], check=True)
    print("Gate 4 PASS")


if __name__ == "__main__":
    main()


