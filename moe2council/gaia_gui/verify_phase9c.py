"""Exclusive offline gates. Dot-source .buildtools/activate.ps1, then run as a module."""
import base64
import json
import os
from pathlib import Path
from statistics import mean, median
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
from urllib.error import HTTPError
import zlib

ROOT = "/v1/gaia/gui/"
CLASSES = ("CLICK", "SCROLL_DOWN", "TYPE", "DONE")
TRAIN = [(66, 66), (210, 66), (66, 210), (210, 210), (138, 114), (138, 186)]
TEST = [(72, 78), (198, 198), (143, 124)]


def png(pixels):
    def chunk(tag, data):
        return struct.pack(">I", len(data))+tag+data+struct.pack(">I", zlib.crc32(tag+data))
    header = struct.pack(">IIBBBBB", 288, 288, 8, 2, 0, 0, 0)
    lines = b"".join(b"\0"+row for row in pixels)
    raw = (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR", header)+chunk(b"IDAT", zlib.compress(lines))
           + chunk(b"IEND", b""))
    return base64.b64encode(raw).decode()


def example(action, x, y):
    pixels = [bytearray([248, 248, 248]*288) for _ in range(288)]

    def rect(a, b, w, h, color):
        for row in pixels[b:b+h]:
            row[3*a:3*(a+w)] = bytes(color)*w

    goal = "Submit the form if needed."
    if action in ("CLICK", "ALL"):
        rect(x-30, y-14, 60, 28, (10, 70, 220))
        rect(x-15, y-2, 30, 4, (250, 250, 250))
    if action in ("TYPE", "ALL"):
        goal = "Fill the input field with the word violet."
        if action == "ALL":
            y += 48
        rect(x-52, y-14, 104, 28, (150, 45, 120))
        rect(x-49, y-11, 98, 22, (255, 255, 255))
        rect(x-43, y-7, 2, 14, (30, 20, 30))
    if action in ("SCROLL_DOWN", "ALL"):
        goal = "Reach the bottom of the page."
        rect(264, 16, 12, 252, (220, 220, 220))
        rect(264, y//2, 12, 50, (30, 40, 65))
        for j in range(4):
            rect(25, 144+26*j, 110+j*9, 5, (100, 105, 125))
    if action == "DONE":
        rect(x-20, y-20, 40, 40, (15, 168, 93))
        for j in range(21):
            rect(x-10+j, y+5-abs(j-6), 3, 3, (255, 255, 255))
    return dict(goal=goal, image_base64=png(pixels), action=action, coords=[x/288, y/288])


def dataset(points):
    return [example(a, x, y) for x, y in points for a in CLASSES]


def body(row, sid):
    return dict(goal=row["goal"], session_id=sid, image_base64=row["image_base64"])


def pruning():
    import torch
    from .pruner import prune, screenshot
    for item in dataset(TEST):
        patches = prune(screenshot(item["image_base64"]))
        assert len(patches.boxes) <= 24
        if item["action"] in ("CLICK", "TYPE"):
            assert (patches.boxes[:, :2]-torch.tensor(item["coords"])).norm(dim=1).min() < .12
    assert len(prune(torch.ones(3, 80, 128)*255).boxes) == 0
    patches = prune(screenshot(example("ALL", 90, 66)["image_base64"]))
    for x, y in ((90, 66), (40, 114), (270, 80)):
        assert (patches.boxes[:, :2]-torch.tensor([x/288, y/288])).norm(dim=1).min() < .11
    ratio = 1-len(patches.boxes)/patches.total
    assert ratio >= .60
    print("Mixed UI retained button, field and scrollbar", len(patches.boxes), patches.total, ratio)


def bridge(r):
    import torch
    from ..gaia_inputs.verify_phase7 import graphs
    d = r.decoder
    before = graphs(d)
    with torch.inference_mode():
        for n in (4, 43, 515):
            ids = torch.arange(500, 500+n, device="cuda")[None]
            x = r.model.model.embed_tokens(ids)
            reference = []
            handle = r.model.model.norm.register_forward_hook(
                lambda _m, _i, out: reference.append(out.clone()))
            try:
                d.prefill(ids)
            finally:
                handle.remove()
            logits = d.last_decode_logits.clone()
            cache = d.cache
            banks = [cache.bank_view(i, k)[:, :n] for i in range(r.store.layers) for k in (0, 1)]
            banks.extend(d.draft.kv[:, :, :n-1])
            assert all(t.dtype == torch.float16 for t in banks)
            saved = [t.cpu() for t in banks]
            # Ask the ID path for two logits to independently observe both normalized rows.
            cache.lengths = [0]*r.store.layers
            rows = []
            handle = r.model.model.norm.register_forward_hook(lambda _m, _i, out: rows.append(out.clone()))
            try:
                r.model(ids, cache, cache.step_positions(n), 2)
            finally:
                handle.remove()
            states = d.prefill_embeds(x, return_last_hidden_positions=[-2, -1])
            err = max((states-torch.cat(rows, 1)[0]).abs().max().item(),
                      (states[-1]-reference[-1][0, -1]).abs().max().item(),
                      (logits-d.last_decode_logits).abs().max().item())
            assert err <= 1e-4 and states.isfinite().all() and logits.isfinite().all()
            assert all(torch.equal(t.cpu(), s) for t, s in zip(banks, saved))
            print("ID vs embedding max hidden/logit error", n, err, "FP16 KV exact")
        d.step(remaining=1)
        d.step(remaining=4)
        assert [h[0] for h in d.history] == [1, 4] and before == graphs(d)
        r.reset()
    print("Gate 1 PASS")


def json_baseline(r, item):
    import torch
    from copy import deepcopy
    from .agent import borrowed
    from .heads import ACTIONS, prompt
    from .pruner import prune, screenshot
    from ..gaia_server.constrained import grammar, restrict
    schema = dict(type="object", additionalProperties=False, required=["action", "x", "y"],
                  properties=dict(action=dict(type="string", enum=list(ACTIONS)),
                                  x=dict(type="number"), y=dict(type="number")))
    d, model = r.decoder, r.model
    tok = model.tokenizer
    rule = grammar(model, schema, 48)
    tokens = []

    def mask(logits):
        return restrict(logits, rule.allowed(48-len(tokens)))

    with torch.inference_mode(), borrowed(d, 256, r.paged):
        start = perf_counter()
        patches = prune(screenshot(item["image_base64"]))
        module = deepcopy(r.gui.module).cuda()
        ids = prompt(tok, item["goal"])
        # Same screenshot and goal, replacing the two learned queries by a JSON request.
        rows = module.rows(model, ids, patches)[:-2]
        cue = tok.encode('\nPredict the GUI action and normalized x,y. Return JSON only.<|im_end|>\n'
                         '<|im_start|>assistant\n<think>\n\n</think>\n\n', add_special_tokens=False)
        x = torch.cat((rows, model.model.embed_tokens(torch.tensor(cue, device="cuda"))))
        token = d.prefill_embeds(x[None], mask=mask)
        while True:
            tokens.append(token)
            rule.advance(token)
            if rule.complete:
                break
            assert len(tokens) < 48
            token = d.step(remaining=1, mask=mask)[0]
        result = json.loads(tok.decode(tokens))
        elapsed = (perf_counter()-start)*1000
        assert result.keys() == {"action", "x", "y"}
        print("Autoregressive JSON", result, len(tokens), elapsed)
        return elapsed


def score(rows):
    from ..gaia_memory.verify_phase8 import request
    predictions = []
    for i, item in enumerate(rows):
        predictions.append(request(ROOT+"step", body(item, "test-"+str(i))))
    correct = mean(p["action"] == row["action"] for row, p in zip(rows, predictions))
    error = mean(abs(a-b) for row, p in zip(rows, predictions) if row["action"] in ("CLICK", "TYPE")
                 for a, b in zip(row["coords"], p["coords"]))
    print("Held-out", correct, "mean coordinate L1", error,
          [(p["action"], [round(c, 3) for c in p["coords"]], p["type_text"]) for p in predictions])
    return [correct, error], predictions



def check_endpoints(item):
    from ..gaia_server import verify_live_server as api
    from ..gaia_mcp import protocol as rpc
    from ..gaia_memory.verify_phase8 import request
    from ..gaia_sidecar.verify_phase6e import pictures, b64
    from urllib.request import urlopen, Request

    for value in ("https://invalid/shot.png", "http://localhost", "data:image/jpeg;base64,AAAA",
                  "data:image/bmp;base64,"+item["image_base64"], "a"*11200000):
        try:
            request(ROOT+"step", dict(body(item, "bad"), image_base64=value))
        except HTTPError as exc:
            assert exc.code == 400
        else:
            raise AssertionError("Accepted malformed image")
    with api.request("/v1/gaia/telemetry") as stream:
        assert stream.readline().startswith(b"event: telemetry")
        stream.readline()
        stream.readline()
        args = dict(body(item, "mcp"), image_base64=b64(pictures()[1][1]))
        call = rpc.request("tools/call", name="gaia_gui_step", arguments=args)
        with urlopen(Request(api.BASE+"/mcp", json.dumps(call).encode(), rpc.headers(call))) as res:
            result = json.load(res)["result"]
        assert result["resultType"] == "complete" and result["structuredContent"]["history_steps"] == 1
        assert stream.readline().startswith(b"event: gui_step")
        event = json.loads(stream.readline().split(b"data: ", 1)[1])["gui_step"]
        assert event["session_id"] == "mcp" and "type_text" not in event
    assert request(ROOT+"reset", {"session_id": "mcp"})["history_steps"] == 0
    assert not request(ROOT+"status")["history_steps"]


def verify_reuse(server, item):
    """Observe actual target calls and verify restoration of an existing chat prefix."""
    from ..gaia_memory.verify_phase8 import request
    from .heads import cue
    import torch

    r = server.runtime
    d = r.decoder
    calls = []
    banks = []

    def observe(model, args):
        x, cache = args[:2]
        calls.append((x.ndim, x.size(1), cache.get_seq_length()))

    @torch.inference_mode()
    def setup():
        d.prefill(torch.arange(400, 431, device="cuda")[None])
        for i in range(r.store.layers):
            for k in (0, 1):
                banks.append(d.cache.bank_view(i, k)[:, :31])
        banks.extend(d.draft.kv[:, :, :30])
        return r.model.register_forward_pre_hook(observe), [t.cpu() for t in banks]

    handle, saved = server.owner.submit(setup).result()
    try:
        result = request(ROOT+"step", body(item, "reuse"))
        n = result["kv_reused_tokens"]
        assert result["action"] == "TYPE" and n > 0 and result["type_text"]
        assert calls == [(3, n, 0), (2, len(cue(r.model.tokenizer)), n)], calls
        assert d.cache.get_seq_length() == 31
        assert all(torch.equal(t.cpu(), s) for t, s in zip(banks, saved))
        print("TYPE target calls (rank, width, prefix)", calls, "payload", repr(result["type_text"]),
              "chat prefix restored exactly")
    finally:
        handle.remove()
        server.owner.submit(r.reset).result()


def run(server, root, stage):
    import torch
    from ..gaia_server import verify_live_server as api
    from ..gaia_memory.verify_phase8 import request
    from ..gaia_inputs.verify_phase7 import graphs
    r = server.runtime
    before = graphs(r.decoder)
    rows = dataset(TEST)
    saved = root/"result.json"

    def peak(label):
        v = api.state()["vram"]
        values = [v["peak_allocated_gib"], v["peak_reserved_gib"]]
        print(label, "peak incl. arena GiB", values, "recaptures", r.recaptures)
        assert max(values) <= 4.5 and graphs(r.decoder) == before and r.recaptures == 0

    if stage == "train":
        pruning()
        server.owner.submit(bridge, r).result()
        check_endpoints(rows[0])
        cache = request("/v1/gaia/cache/stats")
        baseline, _ = score(rows)
        assert cache == request("/v1/gaia/cache/stats")
        started = perf_counter()
        metrics = request(ROOT+"calibrate", dict(examples=dataset(TRAIN), steps=40))
        print("Calibration HTTP wall seconds", perf_counter()-started, metrics)
        assert metrics["loss_end"] < metrics["loss_start"]
        assert all(p.grad is None and not p.requires_grad for p in r.model.parameters())
        peak("Calibration")
    status = request(ROOT+"status")
    assert status["calibrated"] and not status["history_steps"]
    after, predictions = score(rows)
    peak("Held-out incl. TYPE")
    if stage != "train":
        expected = json.loads(saved.read_bytes())
        assert after == expected["after"] and status["calibration"] == expected["metrics"]
        print(stage, "calibration and accuracy preserved")
        return
    assert after[0] > baseline[0] and after[1] < baseline[1]
    saved.write_text(json.dumps(dict(after=after, metrics=status["calibration"])))
    direct, autoregressive = [], []
    for a in CLASSES:
        hits = [(item, p) for item, p in zip(rows, predictions) if item["action"] == p["action"] == a]
        assert hits, a
        if a == "TYPE":
            verify_reuse(server, hits[0][0])
            for _, p in hits:
                assert p["decode_tokens"] > 0 and p["kv_reused_tokens"] > 0 and p["type_text"]
        else:
            for item, p in hits:
                assert p["decode_tokens"] == p["kv_reused_tokens"] == 0
                direct.append(p["timings"]["total_ms"])
                autoregressive.append(server.owner.submit(json_baseline, r, item).result())
    speedup = median(autoregressive)/median(direct)
    print("Median direct / JSON ms", median(direct), median(autoregressive), "speedup", speedup)
    assert speedup > 1
    fallback = request(ROOT+"step", dict(body(rows[0], "low"), min_confidence=1., step_budget=4))
    assert fallback["action"] == "TYPE" and fallback["kv_reused_tokens"] and fallback["decode_tokens"] <= 4
    print("Gate 2 live checks PASS")
    trajectory = []
    for i in range(33):
        step = request(ROOT+"step", body(rows[i % len(rows)], "rollout"))
        assert step["history_steps"] == i+1 and step["total_context_tokens"] <= 4096
        assert step["timings"]["cache_status"] == "semantic_bypass"
        trajectory.append(step)
    history = r.gui.sessions["rollout"]
    assert all(t.shape == (1, 2560) and t.dtype == torch.half and t.device.type == "cpu" for t in history)
    assert len(history) == 33 and history.maxlen == 33
    print("Trajectory first and last", trajectory[0], trajectory[-1])
    print("Rollout accuracy", mean(p["action"] == rows[i % len(rows)]["action"]
                                   for i, p in enumerate(trajectory)))
    peak("33 steps")
    print("Gate 4 PASS")


def main():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      GAIA_FAST_PREFILL="1", GAIA_FUSED_PREFILL_GEMM="1")
    if len(sys.argv) == 3:
        from ..gaia_server import live_server, verify_live_server as api
        stage, root = sys.argv[1], Path(sys.argv[2])
        with live_server("127.0.0.1", 0, state_dir=root/("B" if stage == "transfer" else "A"),
                         auto_sleep=False) as server:
            api.BASE = f"http://127.0.0.1:{server.server_port}"
            Thread(target=server.serve_forever, daemon=True).start()
            try:
                run(server, root, stage)
            except HTTPError as exc:
                print(exc.read())
                raise
            finally:
                server.shutdown()
        return

    def launch(module, *args):
        subprocess.run([sys.executable, "-u", "-m", module, *args], check=True)

    if "--regressions-only" not in sys.argv:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            launch(__spec__.name, "train", root)
            launch(__spec__.name, "restart", root)
            print("Gate 2 restart PASS")
            tool = "moe2council.gaia_memory.portable"
            launch(tool, "export", "--state-dir", root/"A", "--out", root/"gui.zip")
            launch(tool, "rehydrate", "--archive", root/"gui.zip", "--state-dir", root/"B")
            launch(__spec__.name, "transfer", root)
            assert (root/"A/gui_agent/state.json").read_bytes() == (root/"B/gui_agent/state.json").read_bytes()
            print("Gate 3 PASS")
    if "--gui-only" not in sys.argv:
        # Existing recursive suite covers 9A through 5B, TTFT and both pytest modules.
        launch("moe2council.gaia_cache.verify_phase9b")
        print("Gate 5 PASS")


if __name__ == "__main__":
    main()

