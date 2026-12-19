"""Offline Phase 7 gates. Run after dot-sourcing .buildtools/activate.ps1."""
import json
import math
import os
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch

from ..gaia_server import live_server, verify_live_server as api
from .rings import FORMATS

ROOT = "/v1/gaia/inputs/"
CHAT = "/v1/chat/completions"
PROMPT = "Classify this signal. Reply with A or B only."


def request(path, body=None):
    with api.request(path, body) as response:
        return json.load(response)


def reject(path, body):
    try:
        request(path, body)
    except HTTPError as exc:
        assert exc.code == 400 and json.load(exc)["error"]
        return
    raise AssertionError("Invalid input accepted")


def sample(mode, i):
    rng = random.Random(i)
    if mode == "timeseries":
        sign = 1 if i%2 else -1
        return [round(sign+math.sin(j*.08+i)*.4+rng.uniform(-.2, .2), 4) for j in range(256)]
    if mode == "bytes":
        return [i%2*253]*8 + [rng.randrange(256) for _ in range(24)]
    return [[[rng.randrange(256) for _ in range(3)] for _ in range(32)] for _ in range(32)]


def body(mode, i, **options):
    return dict(messages=[dict(role="user", content=PROMPT)], temperature=0,
                input_ring_payload=dict(ring_id=mode, data=sample(mode, i)), **options)


def graphs(d):
    return (d.graphs[1].graph, d.graphs[4].graph, d.native.passes[False][0])


def peak(stage):
    state = api.state()
    v = state["vram"]
    values = v["peak_allocated_gib"], v["peak_reserved_gib"]
    print(stage, "cumulative allocated/reserved GiB including arena", values)
    assert max(values) <= 4.5 and state["memory"]["graph_recaptures"] == 0


@torch.inference_mode()
def bridge(r):
    d = r.decoder
    before = graphs(d)
    for n in (4, 37, 515):
        ids = torch.arange(n, device="cuda")[None]+500
        x = r.model.model.embed_tokens(ids)
        d.prefill(ids)
        original = d.last_decode_logits.clone()
        def banks():
            for i in range(r.store.layers):
                for j in range(2):
                    yield d.cache.bank_view(i, j)[:, :n]
            yield from d.draft.kv[:, :, :n-1]
        snapshot = [t.cpu() for t in banks()]
        d.prefill_embeds(x)
        logits = (original.float()-d.last_decode_logits.float()).abs().max().item()
        kv = max((a.float()-b.cpu().float()).abs().max().item()
                 for a, b in zip(snapshot, banks(), strict=True))
        assert logits == kv == 0 and all(t.dtype == torch.half for t in banks())
        print("parity rows", n, "max abs logits / KV", logits, kv)
    soft, _ = r.inputs.project(body("timeseries", 50)["input_ring_payload"])
    x[:, 3:3+len(soft)] = soft
    d.prefill_embeds(x)
    d.step(remaining=1)
    d.step(remaining=4)
    assert [entry[0] for entry in d.history] == [1, 4]
    assert graphs(d) == before and r.recaptures == 0
    r.reset()
    print("7 gate 1 PASS M=1 and EAGLE-3, 0 recaptures")


def modalities(server):
    r = server.runtime
    rings = request(ROOT+"rings")["rings"]
    assert len(rings) == 3
    for info in rings:
        mode = info["modality"]
        data = sample(mode, 21)
        soft, event = server.owner.submit(r.inputs.project, dict(ring_id=mode, data=data)).result()
        text = bytes(data).hex() if mode == "bytes" else json.dumps(data, separators=(",", ":"))
        count = len(r.model.tokenizer.encode(text, add_special_tokens=False))
        assert soft.shape == (16, 2560) and soft.dtype == torch.float16 and soft.isfinite().all()
        assert count > len(soft) and info["size_bytes"] < 10 << 20
        print(mode, "serialized tokens", count, "BPE/K", count/16, event, info["size_bytes"])
        with api.request(CHAT, body(mode, 21, max_tokens=3, stream=True)) as stream:
            frames = stream.read().decode().split("\n\n")
        item = next(v for v in frames if v.startswith("event: input_ring\n"))
        assert json.loads(item.split("data: ", 1)[1])["ring_id"] == mode and "data: [DONE]" in frames
    for mode, cases in {
        "bytes": [[-1], [True], "001", "zz", [0]*8193],
        "timeseries": [[[1], [2, 3]], [False], [1e12], [0]*4097, [[0]*9]],
        "vision_patches": [[[[1, 0]]], [[[0, 0, 0]]*257], [[[0, 0, 0]]]*257, [[[0, 0, 256]]]]
    }.items():
        for bad in [None, {}, []]+cases:
            req = body(mode, 1, max_tokens=1)
            req["input_ring_payload"]["data"] = bad
            reject(CHAT, req)
    for bad in (7, 33, True):
        reject(ROOT+"spinup", dict(ring_id="bad", modality="bytes", num_tokens=bad))
    reject(ROOT+"spinup", dict(ring_id="../escape", modality="bytes"))
    reject(ROOT+"calibrate", dict(ring_id="bytes", steps=61, examples=[]))
    reject(ROOT+"calibrate", dict(ring_id="bytes", examples=[{}]*33))
    single = request(CHAT, body("bytes", 20, max_tokens=4, use_eagle3=False))
    assert single["x_gaia_telemetry"]["memory"]["graph_recaptures"] == 0
    assert not single["x_gaia_telemetry"]["eagle3"]["active"]
    assert r.decoder.history and all(entry[0] == 1 for entry in r.decoder.history)
    # Repeated mixed turns reuse only the text before the injected span.
    req = body("timeseries", 60, max_tokens=1)
    request(CHAT, req)
    req["input_ring_payload"]["data"] = sample("timeseries", 61)
    hit = request(CHAT, req)["timings"]["radix_hit_tokens"]
    assert hit > 3 and hit == len(r.cached_token_ids)
    assert all(min(node.tokens) >= 0 for node in r.radix.nodes)
    del req["input_ring_payload"]
    cached = request(CHAT, req)["choices"]
    request("/v1/gaia/session/reset", {})
    assert cached == request(CHAT, req)["choices"]
    print("7 gate 2 PASS malformed payloads rejected, mixed Radix prefix", hit)


def accuracy(mode):
    predictions = []
    for i in range(100, 112):
        result = request(CHAT, body(mode, i, max_tokens=1))
        predictions.append(result["choices"][0]["message"]["content"].strip())
        assert result["x_gaia_telemetry"]["memory"]["graph_recaptures"] == 0
    correct = sum(p == "AB"[i%2] for i, p in enumerate(predictions))
    print(mode, "held-out", correct, "/12", predictions)
    return correct


def run(server, restart):
    r = server.runtime
    before = graphs(r.decoder)
    if not restart:
        for mode in FORMATS:
            request(ROOT+"spinup", dict(ring_id=mode, modality=mode, num_tokens=16,
                                         target_ring=api.state()["ring_id"]))
        peak("spinup")
        server.owner.submit(bridge, r).result()
        modalities(server)
        peak("live soft chat")
    for mode in ("timeseries", "bytes"):
        if not restart:
            baseline = accuracy(mode)
            examples = [dict(data=sample(mode, i), prompt=PROMPT, target_text="AB"[i%2])
                        for i in range(16)]
            started = perf_counter()
            metrics = request(ROOT+"calibrate", dict(ring_id=mode, examples=examples, steps=20))
            print(mode, "HTTP seconds", perf_counter()-started, metrics)
            assert metrics["loss_end"] < metrics["loss_start"] and metrics["steps"] == 20
            peak("calibrate")
            assert all(p.grad is None and not p.requires_grad for p in r.model.parameters())
        info = next(v for v in request(ROOT+"rings")["rings"] if v["ring_id"] == mode)
        assert info["calibration_steps"] == 20 and info["calibration"]["loss_end"] < info["calibration"]["loss_start"]
        assert len(info["backlinks"]) == 1
        assert any(e["source"] == mode and e["target"] in info["backlinks"] and e["weight"] == 1
                   for e in api.state()["edges"])
        score = accuracy(mode)
        assert score == 12 and (restart or score > baseline)
    assert graphs(r.decoder) == before
    peak("restart" if restart else "calibrated chat")
    if restart:
        with urlopen(Request(api.BASE+ROOT+"rings/vision_patches", method="DELETE")) as res:
            assert json.load(res)["deleted"]
        assert len(request(ROOT+"rings")["rings"]) == 2
        reject(CHAT, body("vision_patches", 0, max_tokens=1))
        # Switch once with an ordinary long prompt. Mixed paged prefill must
        # reuse that decoder, including the spotlight probe and mapped chart.
        del before
        # Isolate the prefix measurement from the previous classifier's
        # confidence window. A routing handoff invalidates the whole prefix.
        request("/v1/gaia/session/reset", {})
        req = body("bytes", 105, max_tokens=4)
        req["messages"].insert(0, dict(role="system", content="Blue sky. "*900))
        payload = req.pop("input_ring_payload")
        seed = request(CHAT, req)
        assert r.paged and not seed["x_gaia_telemetry"]["handoff"]
        graph, recaptures = r.decoder.graphs[1].graph, r.recaptures
        req["input_ring_payload"] = payload
        result = request(CHAT, req)
        assert r.decoder.graphs[1].graph == graph and r.recaptures == recaptures
        print("paged prefix", result["timings"]["radix_hit_tokens"])
        assert result["timings"]["radix_hit_tokens"] > 2400, result["timings"]
        vram = api.state()["vram"]
        print("paged mixed, 0 extra recaptures", vram)
        assert max(vram["peak_allocated_gib"], vram["peak_reserved_gib"]) <= 4.5
        print("7 gates 3 and 4 PASS restart, backlinks, deletion, VRAM")


def main():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      GAIA_FAST_PREFILL="1", GAIA_FUSED_PREFILL_GEMM="1")
    if len(sys.argv) == 3:
        with live_server("127.0.0.1", 0, state_dir=sys.argv[2], auto_sleep=False) as server:
            api.BASE = f"http://127.0.0.1:{server.server_port}"
            Thread(target=server.serve_forever, daemon=True).start()
            try:
                run(server, sys.argv[1] == "restart")
            finally:
                server.shutdown()
        return
    with TemporaryDirectory() as root:
        for stage in ("train", "restart"):
            subprocess.run([sys.executable, "-u", "-m", __spec__.name, stage, root], check=True)
    if "--inputs-only" not in sys.argv:
        # Phase 6E chains 6D, 6C, 6B, 5C, 5B, TTFT and both pytest modules.
        subprocess.run([sys.executable, "-u", "-m", "moe2council.gaia_sidecar.verify_phase6e"], check=True)
        print("7 gate 5 PASS")


if __name__ == "__main__":
    main()
