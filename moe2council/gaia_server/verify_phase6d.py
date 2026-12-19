"""Run with the project CUDA environment active and an exclusive GPU."""
import json
import subprocess
import sys
from threading import Thread
from urllib.request import Request, urlopen

import torch

from . import live_server, verify_live_server as api
from .radix_cache import RadixPrefixCache


def tree():
    cache = RadixPrefixCache(1)
    # Exactly eight slots, including two permanently pinned rows.
    src = [torch.randn(1, 8, 65536, dtype=torch.half)]
    dst = [torch.zeros_like(src[0])]
    a, b = [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 7, 8]
    key = ("ring", 1, False)
    cache.insert("a", key, a, src, pin=2)
    cache.insert("b", key, b, src)
    assert cache.refs["a"].parent is cache.refs["b"].parent
    assert cache.refs["a"].parent.ref_count == 2 and cache.used == 8
    assert cache.restore(key, a, dst) == 5
    assert cache.restore(key, a[:3]+[0], dst) == 3
    assert cache.restore(("ring", 2, False), a, dst) == 0
    assert cache.restore(("ring", 1, True), a, dst) == 0
    assert torch.equal(dst[0][:, :5], src[0][:, :5])
    assert cache.insert("blocked", key, [9], src) == 0
    cache.release("a")
    cache.release("b")
    cache.insert("c", key, [9, 10], src)
    assert cache.evictions == 1 and cache.restore(key, b, dst) == 4
    assert cache.restore(key, a+[0], dst) == 6
    cache.release("c")
    cache.insert("d", key, list(range(20, 28)), src)
    assert cache.restore(key, a, dst) == 2
    cache.release("d")
    while cache._evict(None):
        pass
    assert cache.used == 2 and not cache.refs and len(cache.nodes) == 1
    assert sum(n for _, n in cache.free) == 6
    assert sum(t.nbytes for t in cache.pool) == 1 << 20
    print("6D gate 1 PASS", cache.stats())


def request(path, data=None):
    with api.request("/v1/gaia/"+path, data) as res:
        return json.load(res)


@torch.inference_mode()
def roundtrip(r):
    ids = r.cached_token_ids
    banks = r.banks()
    n = len(ids)
    original = [t[:, :n].cpu().clone() for t in banks[:2*r.store.layers]]
    for t in banks:
        t[:, :n].zero_()
    assert r.radix.restore(r.cached_generation, ids+[0], banks) == n
    for t, before in zip(banks, original):
        after = t[:, :n].cpu()
        assert torch.equal(before.view(torch.int16), after.view(torch.int16))
    return max(float((t[:, :n].cpu()-b).abs().max()) for t, b in zip(banks, original))


def verify(server):
    r = server.runtime
    graphs = tuple(g.graph for g in r.decoder.graphs.values())
    system = "Answer arithmetic questions briefly. " + "The sky is blue. "*210
    def create(title):
        return request("sessions", dict(title=title, system_prompt=system))["session_id"]

    def chat(sid, rows):
        if isinstance(rows, str):
            rows = [dict(role="user", content=rows)]
        with api.request("/v1/chat/completions", dict(session_id=sid, messages=rows,
                         max_tokens=24, temperature=0)) as res:
            data = json.load(res)
        timing = data["timings"]
        assert timing["session_id"] == timing["ttft_breakdown_ms"]["session_id"] == sid
        assert data["x_gaia_telemetry"]["memory"]["graph_recaptures"] == 0
        return timing, r.context[1].copy()

    a, b = create("A"), create("B")
    chat(a, "What is 14 + 23? Reply only with the number.")
    error = server.owner.submit(roundtrip, r).result()
    cached_b = chat(b, "What is 7 times 8? Reply only with the number.")
    chat(a, "Add 5 to the result. Reply only with the number.")
    fork = request("sessions/"+a+"/fork", dict(turn_index=0, title="C"))
    c = fork["session_id"]
    assert fork["turn_count"] == 1 and c in r.radix.refs
    cached_c = chat(c, "Subtract 3 from the result. Reply only with the number.")
    tabs = {t["session_id"]: t for t in request("sessions")["sessions"]}
    assert tabs[a]["turn_count"] == tabs[c]["turn_count"] == 2
    assert tabs[b]["turn_count"] == 1 and tabs[c]["messages"][:-2] == fork["messages"]
    for sid, (cached, tokens) in ((b, cached_b), (c, cached_c)):
        baseline = create("baseline")
        request("session/reset", dict(session_id=baseline))
        fresh, expected = chat(baseline, tabs[sid]["messages"][:-1])
        assert fresh["ttft_breakdown_ms"]["cached_prefix_tokens"] == 0
        assert tokens == expected and cached["radix_hit_tokens"] >= 1000, (tokens, expected, cached)
        print(tabs[sid]["title"], "fresh", fresh["ttft_ms"], "cached", cached["ttft_ms"],
              "speedup", round(fresh["ttft_ms"]/cached["ttft_ms"], 2),
              "hit", cached["radix_hit_tokens"], "exact IDs", tokens)
        with urlopen(Request(api.BASE+"/v1/gaia/sessions/"+baseline, method="DELETE")) as res:
            assert res.status == 200
    assert graphs == tuple(g.graph for g in r.decoder.graphs.values())
    print("6D gate 2 PASS zero recaptures")
    for sid in (a, b, c):
        with urlopen(Request(api.BASE+"/v1/gaia/sessions/"+sid, method="DELETE")) as res:
            assert json.load(res)["closed"] and sid not in r.radix.refs
    assert len(request("sessions")["sessions"]) == 1
    chat("default", "Blue sky. "*240+" What is 1+1?")
    stats = request("radix/stats")
    peak = api.state()["vram"]
    assert stats["evictions"] and stats["pool_used_mb"] <= stats["pool_budget_mb"]
    assert error == 0 and max(peak["peak_allocated_gib"], peak["peak_reserved_gib"]) <= 4.5
    print("6D gate 3 PASS FP16 max error", error, peak, stats)
    with api.request("/") as res:
        html = res.read().decode()
    assert "http://" not in html and "https://" not in html
    assert all(t in html for t in ("Branch from here", "+ New Tab", "Radix Cache"))
    subprocess.run(["node", "--check"], input=html.split("<script>")[1].split("</script>")[0].encode(), check=True)
    print("6D gate 4 PASS")


if __name__ == "__main__":
    if "--live-only" in sys.argv:
        tree()
        with live_server("127.0.0.1", 0, auto_sleep=False, radix_ram_mb=208) as server:
            api.BASE = f"http://127.0.0.1:{server.server_port}"
            Thread(target=server.serve_forever, daemon=True).start()
            try:
                verify(server)
            finally:
                server.shutdown()
    else:
        subprocess.run([sys.executable, "-u", "-m", __spec__.name, "--live-only"], check=True)
        # 6C runs 6B, 5C, 5B, TTFT and both spec/4B pytest modules.
        subprocess.run([sys.executable, "-u", "-m", "moe2council.gaia_ingest.verify_phase6c"], check=True)
        print("6D gate 5 PASS")
