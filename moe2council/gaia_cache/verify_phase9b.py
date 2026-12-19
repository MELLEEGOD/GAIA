"""Exclusive GPU gates. Dot-source .buildtools/activate.ps1 and run as a module."""
from collections import defaultdict
from http.client import HTTPConnection
from itertools import permutations
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter

from .astral import AstralCache, Trust, shapley
from .encoder import Encoder
from .index import Entry, Scope

CHAT = "/v1/chat/completions"
CACHE = "/v1/gaia/cache/"


def brute(weights, labels):
    total = sum(weights)

    def utility(group):
        # Singleton payoff plus twice each unordered same-answer pair product / W.
        return (sum(.5*weights[i]*(1+weights[i]/total) for i in group)
                + sum(2*weights[i]*weights[j]/total for i in group for j in group
                      if i < j and labels[i] == labels[j]))

    result = [0.]*len(weights)
    for order in permutations(range(len(weights))):
        prior = 0.
        for j, i in enumerate(order):
            now = utility(order[:j+1])
            result[i] += (now-prior)/math.factorial(len(weights))
            prior = now
    return result


def offline(root):
    worst = 0.
    for n in range(1, 8):
        weights = [.99, .86, .85, .84, .3, .2, .1][:n]
        labels = "abbbcca"[:n]
        scores, _, _ = shapley(weights, labels)
        worst = max(worst, max(abs(a-b) for a, b in zip(scores, brute(weights, labels))))
        if n == 4:
            assert scores.index(max(scores)) == 1
    assert worst < 1e-9
    cache = AstralCache(root, encoder=Encoder(detect=False), probe_rate=0, capacity=128)
    baseline = defaultdict(Trust)
    hits = bad = naive = 0
    for i in range(160):
        scope = Scope(str(i), None, "", "base", False, "")
        answer = f"team {i}"
        question, paraphrase, distractor = [
            (f"Who does Employee{i} report to?", f"Who is Employee{i}'s manager?",
             f"Who does Employee{i} not report to?"),
            (f"What is the capital city of Country{i}?", f"Name the capital of Country{i}.",
             f"What is the former capital city of Country{i}?"),
            (f"How do I restart server {i}?", f"How can I reboot server {i}?",
             f"How do I stop server {i}?"),
            (f"What colour is badge {i}?", f"Tell me what color is badge {i}.",
             f"What colour was badge {i}?")
        ][i % 4]
        prompts = [(question, answer), (paraphrase, answer),
                   (question.replace(str(i), str(i+1)), "other"), (distractor, "unknown")]
        for j, (prompt, truth) in enumerate(prompts):
            p = cache.lookup(scope, prompt)
            if p.entry:
                # The first paraphrase has identical candidates in both policies.
                local = baseline[scope, p.entry.prompt]
                correct = p.entry.answer == truth
                naive += int(j == 1 and p.eligible and local.estimate(p.condition)[1] >= .955 and correct)
                local.feedback(p.condition, correct)
            if p.status == "hit":
                hits += 1
                bad += int(not correct)
                assert bad <= hits*.045 and j == 1
            else:
                cache.learn(p, truth, 3)
    assert hits-bad > naive and len(cache.index.rows) == 128
    print("Gate 1 PASS max Shapley error", worst, "collective winner; valid hits/160",
          hits-bad, "naive", naive, "incorrect/hits", bad, hits, "budget .045")
    assert cache.invalidate({"system_prompt_hash": "159"})["removed"] > 0


def chat(text, stream=False, limit=16, **options):
    from ..gaia_server import verify_live_server as api
    rows = options.pop("messages", [dict(role="user", content=text)])
    # A fresh direct loopback connection avoids OS proxy discovery on Windows.
    body = json.dumps(dict(messages=rows, stream=stream, max_tokens=limit, **options))
    start = perf_counter()
    connection = HTTPConnection(api.BASE.removeprefix("http://"), timeout=180)
    connection.request("POST", CHAT, body, {"Content-Type": "application/json"})
    with connection.getresponse() as response:
        assert response.status == 200, response.read()
        if stream:
            answer = ""
            for line in response:
                if line == b"data: [DONE]\n":
                    break
                if line.startswith(b"data: "):
                    result = json.loads(line[6:])
                    answer += result["choices"][0]["delta"].get("content", "")
            else:
                raise AssertionError("Missing SSE terminator")
        else:
            result = json.load(response)
            answer = result["choices"][0]["message"].get("content") or ""
    elapsed = 1000*(perf_counter()-start)
    status = result["timings"]["cache_status"]
    assert result["x_gaia_telemetry"]["memory"]["graph_recaptures"] == 0
    if status == "semantic_hit":
        assert result["usage"]["completion_tokens"] == result["timings"]["gpu_tokens"] == 0
        assert result["timings"]["reuse_confidence"] > .955
        assert result["timings"]["semantic_lookup_ms"] < 20
        assert result["timings"]["ttft_ms"] < 20
    return answer.strip(), status, elapsed


def memory_check(r):
    import torch
    from ..gaia_server.runtime import ARENA

    def usage():
        return tuple((f()+ARENA)/2**20 for f in (torch.cuda.memory_allocated, torch.cuda.memory_reserved))

    before = usage()
    with TemporaryDirectory() as directory:
        cache = AstralCache(directory, r.model.tokenizer)
        scope = Scope("", None, "", "base", False, "")
        samples = []
        for i in range(256):
            text = f"What is the capital of country {i}?"
            start = perf_counter()
            vector = cache.encoder.encode(text)
            samples.append((perf_counter()-start)*1000)
            cache.index.put(Entry(scope, text, str(i), 1), vector)
            cache.lookup(scope, text)
        cache.save()
    after = usage()
    print("Cache allocated/reserved MiB before/after", before, after,
          "encoder mean/p95 ms", sum(samples)/len(samples), sorted(samples)[243])
    assert before == after and sorted(samples)[243] < 5


def speed():
    from ..gaia_memory.verify_phase8 import request
    from ..gaia_sidecar.verify_phase6e import pictures, message, b64, clip
    from ..gaia_server import verify_live_server as api
    Thread(target=api.listen, daemon=True).start()
    assert api.events.get(timeout=10)[0] == "telemetry"
    seed = "Reply with only the word blue."
    for i in range(95):
        answer, status, _ = chat(seed if i % 2 == 0 else "Please reply with only the word blue.")
        if status == "semantic_hit":
            break
    assert status == "semantic_hit", request(CACHE+"stats")
    request(CACHE+"invalidate", {})
    answer, status, miss = chat("Reply with only the word green.")
    assert answer and status == "semantic_miss"
    for stream, prefix in [(False, "Please "), (True, "Could you ")]:
        samples = []
        for _ in range(7):
            text, status, hit = chat(prefix+"reply with only the word green.", stream)
            assert text == answer and status == "semantic_hit"
            samples.append(hit)
        median = sorted(samples)[3]
        print("Live SSE", stream, "miss/median hit ms", miss, median, "speedup", miss/median,
              "all hits ms", samples)
        assert median < 20
    request(CACHE+"config", {"probe_rate": 1})
    assert chat("Reply with only the word green.")[1] == "semantic_miss"
    assert request(CACHE+"stats")["probes"] == 1
    request(CACHE+"config", {"probe_rate": 0})
    request(CACHE+"config", {"enabled": False})
    assert chat(seed)[1] == "semantic_bypass"
    request(CACHE+"config", {"enabled": True, "error_budget": .045})
    image = "data:image/png;base64,"+b64(pictures()[0][1])
    request("/v1/gaia/inputs/spinup", dict(ring_id="signal", modality="bytes", num_tokens=8))
    for options in [dict(agent_mode=True, max_steps=1), dict(semantic_cache=False), dict(temperature=.3),
                    dict(messages=[message(image)]), dict(audio_base64=b64(clip())),
                    dict(input_ring_payload=dict(ring_id="signal", data=[1, 2, 3])),
                    dict(tools=[dict(type="function", function=dict(name="ping", parameters=dict(
                        type="object", properties={})) )])]:
        print("Checking bypass", list(options))
        assert chat("Reply with only the word green.", limit=64, **options)[1] == "semantic_bypass"
    events = set()
    while not api.events.empty():
        kind, payload = api.events.get()
        if kind == "cache":
            assert {"lookup_ms", "shapley_score", "confidence", "error_rate"} <= payload.keys()
            events.add(payload["status"])
    assert events == {"hit", "bypass", "invalidated", "miss"}
    print("Gate 2 PASS", request(CACHE+"stats"))


def document_changes():
    from urllib.request import Request, urlopen
    from ..gaia_server import verify_live_server as api
    from ..gaia_memory.verify_phase8 import request
    from base64 import b64encode

    def upload(color):
        return request("/v1/gaia/ingest/upload", dict(name="cache.txt", base64=b64encode(
            f"The badge color is {color}.".encode()).decode()))["ring_id"]

    key = upload("green")
    question = "What is the badge color? Reply briefly."
    for color in ("green", "blue"):
        if color == "blue":
            assert upload(color) == key and not request(CACHE+"stats")["entry_count"]
        answer, status, _ = chat(question, limit=96, active_doc_rings=[key])
        assert status == "semantic_miss" and color in answer.lower(), answer
        assert request(CACHE+"stats")["entry_count"] == 1
    with urlopen(Request(api.BASE+"/v1/gaia/ingest/sources/"+key, method="DELETE")) as response:
        assert not json.load(response)["sources"]
    assert not request(CACHE+"stats")["entry_count"]
    print("Document modification and deletion invalidated answers")


def stage(name, root):
    from ..gaia_server import live_server, verify_live_server as api
    from ..gaia_inputs.verify_phase7 import graphs
    from ..gaia_memory.verify_phase8 import request, finished
    with live_server("127.0.0.1", 0, state_dir=root, idle_nrem_sec=1, idle_rem_sec=900,
                     semantic_cache_probe_rate=0) as server:
        api.BASE = f"http://127.0.0.1:{server.server_port}"
        Thread(target=server.serve_forever, daemon=True).start()
        r = server.runtime
        before = graphs(r.decoder)
        try:
            question = "Who does Owen report to?"
            if name == "seed":
                server.owner.submit(memory_check, r).result()
                speed()
                document_changes()
                chat("Mira reports to Owen. Owen reports to Jade.", limit=2)
                jade = finished()
                request("/v1/gaia/session/reset", {})
                assert chat(question)[:2] == ("Jade", "semantic_miss")
                assert chat("Who is Owen's manager?")[:2] == ("Jade", "semantic_hit")
                print("Jade seeded and reused")
                old = request(CACHE+"stats")
                chat("Correction: Owen reports to Ruby.", limit=2)
                new = request(CACHE+"stats")
                assert not new["entry_count"] and new["invalidations"] > old["invalidations"]
                assert finished()["version"] != jade["version"]
                request("/v1/gaia/session/reset", {})
                result = chat("Who is Owen's manager?")
                print("After supersession", result)
                assert result[:2] == ("Ruby", "semantic_miss")
                (root/"expected.json").write_text(json.dumps(request(CACHE+"stats")))
            else:
                expected = json.loads((root/"expected.json").read_text())
                stats = request(CACHE+"stats")
                assert stats["entry_count"] == expected["entry_count"] > 0
                assert stats["trust_buckets"] == expected["trust_buckets"]
                assert chat(question)[:2] == ("Ruby", "semantic_hit")
                info = request("/v1/gaia/memory/admission")
                tid = next(t["id"] for t in info["traces"] if t["value"] == "Ruby")
                request("/v1/gaia/memory/revoke", dict(trace_id=tid))
                assert not request(CACHE+"stats")["entry_count"]
                print("Gate 3 PASS Jade -> Ruby; index and trust restored; revoked")
            peak = api.state()["vram"]
            print(name, "peak", peak, "recaptures", r.recaptures)
            assert graphs(r.decoder) == before and r.recaptures == 0
            assert max(peak["peak_allocated_gib"], peak["peak_reserved_gib"]) <= 4.5
        finally:
            server.shutdown()


def main():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if len(sys.argv) == 3 and sys.argv[1] in ("seed", "restart"):
        stage(sys.argv[1], Path(sys.argv[2]))
        return

    def run(module, *args):
        subprocess.run([sys.executable, "-u", "-m", module, *args], check=True)

    if "--regressions-only" not in sys.argv:
        with TemporaryDirectory() as directory:
            offline(Path(directory))
        if "--offline-only" in sys.argv:
            return
        with TemporaryDirectory() as directory:
            for name in ("seed", "restart"):
                run(__spec__.name, name, directory)
        print("Gate 4 PASS")
    if "--cache-only" not in sys.argv:
        # 9A chains 8, 7, 6E/D/C/B, 5C/B, TTFT, spec and Phase 4B.
        run("moe2council.gaia_harness.verify_phase9a")
        print("Gate 5 PASS")


if __name__ == "__main__":
    main()
