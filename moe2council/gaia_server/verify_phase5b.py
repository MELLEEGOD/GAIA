"""Exclusive GPU gates. Run with .buildtools/activate.ps1 and HF_HUB_OFFLINE=1."""
import json
from pathlib import Path
import subprocess
import sys
import weakref
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter

import torch

from . import live_server, verify_live_server as api
from ..gaia_sleep.experts import Activation, chat
from ..gaia_sleep.verify_phase3b import forward
from ..gaia_sleep.verify_phase3c import FACTS, ANCHORS


def topology(r):
    c = r.control
    for expert in c.metadata.experts[1:]:
        c.graph.record(c.user_id, expert.domain, expert.signature_vec)
    for source in ("math", "systems"):
        for _ in range(2):
            c.graph.record(c.user_id, "code", r.rings["code"].centroid, source)


@torch.inference_mode()
def seed(r, root):
    topology(r)
    text = "<|im_start|>system\nRemember these independent assignments.\n" + "".join(
        f"{topic} is {value}.\n" for topic, value in FACTS.items())
    ids = r.model.tokenizer.encode(text+"<|im_end|>\n", return_tensors="pt").cuda()
    forward(r.store, ids)
    result = r.sleep.consolidate_facts(list(FACTS), ANCHORS)
    print("teacher", result.questions, result.answers)
    assert result.answers == list(FACTS.values()) and not r.store.length
    s = r.store
    n = 8192
    s.chart[:, :, :, :n].uniform_(-1, 1)
    s._spill("code", s.chart[:, :, :, :n])
    s.evicted["code"] = r.control.confidence.patch
    r.commit()
    r.publish()
    (root/"expected.json").write_text(json.dumps([r.control.graph.model_dump(), result.questions]))


def reset():
    with api.request("/v1/gaia/session/reset", {}) as response:
        assert not json.load(response)["memory"]["total_tokens"]


def restore(server, root):
    r = server.runtime
    graph, questions = json.loads((root/"expected.json").read_text())
    assert r.control.graph.model_dump() == graph and r.rings[r.control.ring_id].distilled
    assert api.state()["adapters"] == [r.control.ring_id] and not r.store.length
    slot = server.owner.submit(prefetch, r).result()
    for question, answer in zip(questions, FACTS.values()):
        reset()
        assert slot() is None and not r.store.snapshots and not r.store.cold
        assert api.chat(question, stream=False, limit=6)[0] == answer
    print("Gate 1 PASS exact graph and 5/5 HTTP recall after restart")


@torch.inference_mode()
def prefetch(r):
    p, s = r.backlink, r.store
    p.future.result(timeout=90)
    file, n = s.cold["code"]
    direct = s.chart[:, :, :, :n]
    start = perf_counter()
    s.read_swap(file, direct)
    cold = 1000*(perf_counter()-start)
    ptr = p.slot.data_ptr()
    for _ in range(3):
        start = perf_counter()
        assert p.promote("code")
        hot = 1000*(perf_counter()-start)
        view = s.snapshots["code"]
        assert view.is_pinned() and view.data_ptr() == ptr and view.dtype == torch.half
        assert torch.equal(direct.view(torch.int16), view.view(torch.int16))
        assert hot < cold/5
        del view
        p.release()
        p.schedule(["code"])
        p.future.result(timeout=90)
    print("Gate 2 PASS", n, "FP16 tokens, direct mmap ms", cold, "promotion ms", hot,
          "max abs error 0.0, one pinned slot", p.slot.nbytes)
    return weakref.ref(p.slot)


def prefix(r):
    for system in ([dict(role="system", content="Answer briefly and accurately.")], []):
        def turn():
            messages = system + [dict(role="user", content="What is 14 + 23? Reply only with the number.")]
            with api.request("/v1/chat/completions", dict(messages=messages, max_tokens=16)) as response:
                data = json.load(response)
            assert data["x_gaia_telemetry"]["memory"]["graph_recaptures"] == 0
            return r.context[1].copy(), data["timings"]

        reset()
        fresh, first = turn()
        assert not first["ttft_breakdown_ms"]["cached_prefix_tokens"]
        reset()
        reused, second = turn()
        print("Turn 1", fresh, reused, second)
        assert fresh == reused and second["ttft_breakdown_ms"]["cached_prefix_tokens"] > 0
    print("Gate 4 PASS")


def handoff(server):
    r = server.runtime
    prompt = "Write a Python function called square that returns its argument squared. Only code."

    @torch.inference_mode()
    def stage_target():
        ids = chat(r.model.tokenizer, prompt)
        with Activation(r.model, ids) as capture:
            r.store.readout(ids)
        r.rings["code"].centroid = (capture.vector() - r.control.telemetry.center).tolist()
        r.store._spill("code", r.store.chart[:, :, :, :8192])
        r.store.evicted["code"] = r.control.confidence.patch
        r.commit()
        r.backlink.future.result(timeout=90)

    reset()
    server.owner.submit(stage_target).result()
    api.chat("Write a Python function that adds two numbers. Only code.", stream=False, limit=16)
    _, state = api.chat(prompt, stream=False, limit=16)
    assert state["ring_id"] == "code" and state["handoff"]
    assert r.store.snapshots["code"].data_ptr() == r.backlink.slot.data_ptr()
    print("Gate 2 live HTTP handoff consumed staged pointer")


def idle(server):
    server.owner.submit(topology, server.runtime).result()
    Thread(target=api.listen, daemon=True).start()
    assert api.events.get(timeout=10)[0] == "telemetry"

    def wait(kind, status):
        while True:
            event, data = api.events.get(timeout=60)
            if event != "sleep":
                continue
            info = data["sleep"]
            print(info)
            assert info["status"] != "failed" and info["source"] == data["source"] == "auto_idle"
            if (info["kind"], info["status"]) == (kind, status):
                return info

    prompt = "Remember that the color assigned to station Zorvex is blue. Reply OK."
    api.chat(prompt, stream=False, limit=8)
    wait("nrem", "teacher")
    api.chat(prompt, stream=False, limit=8)
    wait("nrem", "preempted")
    wait("nrem", "complete")
    assert wait("rem", "complete")["pair"]
    assert api.state()["sleep"]["source"] == "auto_idle"
    print("Gate 3 PASS")


def stage(name, root):
    options = dict(auto_sleep=name == "idle", idle_nrem_sec=.4, idle_rem_sec=1.5)
    with live_server("127.0.0.1", 0, state_dir=root/name if name in ("idle", "live") else root,
                     **options) as server:
        api.BASE = f"http://127.0.0.1:{server.server_port}"
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            if name == "seed":
                server.owner.submit(seed, server.runtime, root).result()
            elif name == "restore":
                restore(server, root)
                prefix(server.runtime)
                handoff(server)
            elif name == "idle":
                idle(server)
            elif name == "live":
                api.main()
            vram = api.state()["vram"]
            print(name, vram)
            assert max(vram["peak_allocated_gib"], vram["peak_reserved_gib"]) <= 4.5
            (root/(name+".json")).write_text(json.dumps(vram))
        finally:
            server.shutdown()


def main():
    if len(sys.argv) > 1:
        stage(sys.argv[1], Path(sys.argv[2]))
        return
    with TemporaryDirectory() as directory:
        stages = ("seed", "restore", "idle", "live")
        for name in stages:
            subprocess.run([sys.executable, "-u", "-m", __spec__.name, name, directory], check=True)
        peaks = [json.loads((Path(directory)/(name+".json")).read_text()) for name in stages]
        subprocess.run([sys.executable, "-u", "-m", "moe2council.gaia_server.verify_ttft"], check=True)
        subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_gaia_spec.py",
                        "tests/test_gaia_phase4b.py"], check=True)
        print("Gate 5 PASS peak allocated/reserved GiB",
              *(max(p[k] for p in peaks) for k in ("peak_allocated_gib", "peak_reserved_gib")))


if __name__ == "__main__":
    main()
