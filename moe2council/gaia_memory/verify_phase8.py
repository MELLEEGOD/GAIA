"""Exclusive offline gates. Dot-source .buildtools/activate.ps1 and run as a module."""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter, sleep

from .admission import EPHEMERAL, FAST, DEEP
from .portable import read

MEM = "/v1/gaia/memory/"
GAIA = "/v1/gaia/"


def request(route, body=None):
    from ..gaia_server import verify_live_server as api
    with api.request(route, body) as res:
        return json.load(res)


def chat(prompt, sid="default", limit=8):
    result = request("/v1/chat/completions", dict(messages=[dict(role="user", content=prompt)],
                     session_id=sid, max_tokens=limit, temperature=0))
    assert result["x_gaia_telemetry"]["memory"]["graph_recaptures"] == 0
    return result["choices"][0]["message"]["content"].strip()


def wait_for(condition):
    start = perf_counter()
    while perf_counter()-start < 180:
        data = request(MEM+"deep_nrem")
        assert not data["error"], data
        if condition(data):
            return data
        sleep(.03)
    raise TimeoutError(data)


def finished():
    data = wait_for(lambda d: d["active_ring"] and not d["queue"])
    print("Training", data, flush=True)
    assert data["loss_curve"][-1] < data["loss_curve"][0]
    return data


def recall(value):
    for question, expected in (("Who does Mira report to?", "Owen"),
                               ("Who does Owen report to?", value),
                               ("Who is Mira's manager's manager?", value)):
        assert request(GAIA+"session/reset", {})["memory"]["total_tokens"] == 0
        answer = chat(question)
        print("Flushed", question, repr(answer), flush=True)
        assert answer == expected and (value == "Jade" or "Jade" not in answer)


def slot(r):
    import torch
    from types import SimpleNamespace
    from ..gaia_qwen3.decode import prepare_decode
    from ..gaia_sleep.experts import chat as encode
    with torch.inference_mode():
        m, d = r.model, r.decoder
        ids = encode(m.tokenizer, "Who does Owen report to?")
        pair = m.deep_a.cpu(), m.deep_b.cpu()
        assert all(t.dtype == torch.half and len(t) == 36 and all(x.any() for x in t) for t in pair)
        ptrs = m.deep_a.data_ptr(), m.deep_b.data_ptr()
        # Replay the same IDs and positions through the original host plan,
        # without binding a deep slot. This comparison creates no CUDA graph.
        base = SimpleNamespace(**{k: getattr(m, k) for k in
                                 ("model", "down_a", "factors", "ring_ranks", "config")})

        def sample(weights):
            m.set_deep(weights)
            d.prefill(ids)
            logits = [d.last_decode_logits.clone()]
            for n in (4, 1):
                d.step(remaining=n)
                assert d.history[-1][0] == n
                logits.append(d.graphs[n].logits.clone())
                if weights is None:
                    graph = d.graphs[n]
                    run = prepare_decode(base, d.cache, graph.ids, graph.pos, draft=d.draft)
                    assert torch.equal(logits[-1], run()[0][0])
            return torch.cat([x.flatten() for x in logits])

        inactive = sample(None)
        active = sample(pair)
        assert not torch.equal(active, inactive)
        assert torch.equal(inactive, sample(None))
        assert torch.equal(active, sample(pair))
        assert ptrs == (m.deep_a.data_ptr(), m.deep_b.data_ptr())
        print("36 layers, slot MiB", sum(x.nbytes for x in pair)/2**20, "zeroed max drift 0.0")
        r.invalidate()
        r.clear_kv()


def seed(server):
    from ..gaia_server import verify_live_server as api
    Thread(target=api.listen, daemon=True).start()
    assert api.events.get(timeout=10)[0] == "telemetry"
    request(GAIA+"ingest/upload", dict(name="sample.txt", base64=base64.b64encode(
        b"The local manual uses version seven.").decode()))
    request(GAIA+"inputs/spinup", dict(ring_id="signal", modality="bytes", num_tokens=8))
    request(GAIA+"inputs/calibrate", dict(ring_id="signal", steps=1,
            examples=[dict(data=[1, 2, 3], prompt="Classify this.", target_text="A")]))
    other = request(GAIA+"sessions", {})["session_id"]
    chat("Hello!", limit=2)
    chat("The badge color is gold.", limit=2)
    info = request(MEM+"admission")
    assert [d["tier"] for d in info["recent"]] == [EPHEMERAL, FAST], info
    tid = info["traces"][0]["id"]
    assert tid in request(MEM+"revoke", dict(trace_id=tid))["revoked"]
    chat("Mira reports to Owen.", limit=2)
    chat("Mira reports to Owen. Owen reports to Jade.", other, 2)
    info = request(MEM+"admission")
    print("Automatic decisions", info["recent"], flush=True)
    assert info["recent"][-1]["salience"]["cross_session"]
    assert info["recent"][-1]["tier"] == DEEP and all(d["score_ms"] < 1 for d in info["recent"])
    r = server.runtime
    wait_for(lambda d: d["step"] >= 1 and not d["active_ring"])
    # Wait for the next checkpointed layer computation, not just a queued job.
    start = perf_counter()
    while r.model.deep_training is None and perf_counter()-start < 10:
        sleep(.002)
    assert r.model.deep_training is not None
    start = perf_counter()
    print("Preempting chat", chat("Hello!", limit=3), "seconds", perf_counter()-start)
    def checkpoint():
        from .deep_nrem import DeepJob
        memory = r.memory
        memory.pending.result(timeout=30)
        resumed = DeepJob(r.model, memory.queue, memory.version, memory.directory)
        assert resumed.info() == memory.job.info() and resumed.state["state"]
        assert resumed.a.equal(memory.job.a) and resumed.b.equal(memory.job.b)
        memory.job = resumed
    server.owner.submit(checkpoint).result()
    result = finished()
    assert result["preemptions"] >= 1
    server.owner.submit(slot, r).result()
    recall("Jade")
    chat("Correction: Owen reports to Ruby.", limit=2)
    info = request(MEM+"admission")
    assert len(info["superseded"]) == 1 and info["recent"][-1]["salience"]["contradictions"] == 1
    assert not request(MEM+"deep_nrem")["active_ring"]
    print("Gate 1 PASS", info["tier_counts"], "superseded", info["superseded"], "revoked", info["revoked"])
    assert finished()["version"] != result["version"]
    recall("Ruby")
    events = set()
    while not api.events.empty():
        events.add(api.events.get()[0])
    assert {"deep_nrem", "admission"} <= events


def stage(name, root):
    from ..gaia_server import live_server, verify_live_server as api
    from ..gaia_inputs.verify_phase7 import graphs
    with live_server("127.0.0.1", 0, state_dir=root/("B" if name == "transfer" else "A"),
                     idle_nrem_sec=1., idle_rem_sec=900) as server:
        api.BASE = f"http://127.0.0.1:{server.server_port}"
        Thread(target=server.serve_forever, daemon=True).start()
        r = server.runtime
        before = graphs(r.decoder)
        try:
            if name == "seed":
                seed(server)
            else:
                if name == "restart":
                    assert request(MEM+"deep_nrem")["active_ring"]
                else:
                    source = read(root/"memory.zip")
                    assert request(MEM+"rehydrate", dict(archive=source))["queued"] == 2
                    finished()
                recall("Ruby")
                data = request(MEM+"export", {})
                assert len(data["traces"]) == 2 and "Jade" not in json.dumps(data)
                assert not any(x in json.dumps(data) for x in (".fp16", ".safetensors", "centroid", "generation"))
                assert data["nodes"]["signal"]["input"]["datasets"][0]["examples"][0]["raw_payload"] == [1,2,3]
                assert request(GAIA+"ingest/sources")["sources"][0]["chunks"] == 1
                if name == "restart":
                    (root/"memory.json").write_text(json.dumps(data))
                    print("Gate 2 PASS preemption, recall, clean replacement and restart")
                else:
                    for doc in (source, data):
                        for n in doc["nodes"].values():
                            n.pop("decay_score")
                    assert data == source, (data, source)
                    print("Gate 3 PASS topology, manifests, calibration data and post-flush recall")
            assert before == graphs(r.decoder) and r.recaptures == 0
            peak = api.state()["vram"]
            print(name, "0 graph recaptures", peak, flush=True)
            assert max(peak["peak_allocated_gib"], peak["peak_reserved_gib"]) <= 4.5
            (root/(name+".json")).write_text(json.dumps(peak))
        finally:
            server.shutdown()


def main():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if len(sys.argv) == 3:
        stage(sys.argv[1], Path(sys.argv[2]))
        return

    def run(module, *args):
        subprocess.run([sys.executable, "-u", "-m", module, *args], check=True)

    if "--regressions-only" not in sys.argv:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            stages = ("seed", "restart", "transfer")
            for name in stages:
                if name == "transfer":
                    tool = "moe2council.gaia_memory.portable"
                    run(tool, "export", "--state-dir", root/"A", "--out", root/"memory.zip")
                    assert read(root/"memory.zip") == read(root/"memory.json")
                    run(tool, "rehydrate", "--archive", root/"memory.zip", "--state-dir", root/"queued")
                    assert read(root/"queued"/"rehydrate.json") == read(root/"memory.json")
                    assert len((root/"queued"/"canonical_memory.jsonl").read_bytes().splitlines()) == 2
                    assert not any(p.suffix in (".fp16", ".safetensors") for p in (root/"queued").rglob("*"))
                    assert not (root/"B").exists()
                run(__spec__.name, name, root)
            peaks = [read(root/(name+".json")) for name in stages]
            print("Gate 4 PASS peak allocated/reserved GiB with arena",
                  *(max(p[k] for p in peaks) for k in ("peak_allocated_gib", "peak_reserved_gib")))
    if "--memory-only" not in sys.argv:
        # The Phase 7 driver chains 6E/D/C/B, 5C/B, TTFT, spec and Phase 4B.
        run("moe2council.gaia_inputs.verify_phase7")
        print("Gate 5 PASS")


if __name__ == "__main__":
    main()

