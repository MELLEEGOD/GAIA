"""Exclusive GPU test. Stop the ordinary server before running this module."""
import mmap
from threading import Thread

import torch

from . import live_server
from .runtime import CAPACITY
from . import verify_live_server as http


def history(tok, prompt, limit):
    notes = "The weather station filed its daily report. " * 4200
    ids = tok.encode(notes, add_special_tokens=False)
    system = dict(role="system", content="")
    messages = [system, dict(role="user", content=prompt)]
    for _ in range(3):
        size = len(tok.apply_chat_template(messages, add_generation_prompt=True,
                                           enable_thinking=False))
        if size + limit == CAPACITY:
            return [system]
        n = len(tok.encode(system["content"], add_special_tokens=False)) + CAPACITY-limit-size
        system["content"] = tok.decode(ids[:n])
    raise AssertionError("Could not pack chat template")


def identical(a, b):
    assert a.dtype == b.dtype == torch.float16
    assert torch.equal(a.cpu().view(torch.int16), b.view(torch.int16))


@torch.inference_mode()
def audit(r, previous):
    d, cache = r.decoder, r.store
    assert d.cache is cache and cache.length == CAPACITY-1, cache.length
    # The wire counts the sampled token. Commit that pending input to test
    # physical slot 32767 without emitting another token to the client.
    d.step(remaining=1)
    assert cache.length == CAPACITY
    f = cache.predictor
    f.publish(wait=True)
    cache.stream.synchronize()
    assert cache.chart.is_pinned() and cache.mapped.dtype == cache.stage.dtype == torch.half
    if d.draft:
        assert d.draft.kv.dtype == torch.half
        assert any(m == 4 for m, *_ in d.history)
    assert torch.equal(f.resident, f.wanted)
    cfg = cache.layout
    slots = torch.arange(cfg.anchors+cfg.window)
    slots[cfg.anchors:] += ((CAPACITY-1-slots[cfg.anchors:])//cfg.window)*cfg.window
    for i, bank in enumerate(cache.chart):
        identical(cache.local[i], bank.index_select(2, slots))
        rows = (f.selected[i, :, :, None]+torch.arange(cfg.page)).flatten(1)
        identical(f.visible[i], bank.gather(2, rows[None, :, :, None].expand(2, 8, -1, 128)))
    if previous != r.control.ring_id:
        file, n = cache.cold[previous]
        assert n > 32000
        with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mm:
            assert len(mm) == n*cache.layers*cache.heads*512
            for i, bank in enumerate(cache.chart):
                src = bank[:, :, :n]
                identical(torch.frombuffer(mm, dtype=torch.half, count=src.numel(),
                                           offset=i*src.nbytes).view_as(src), src)
            print("bit-identical mmap", n, "tokens", len(mm), "bytes")
    r.publish()
    print("FP16 local + spotlight vs chart PASS", cache.length, r.state["vram"])


def stress(server):
    r = server.runtime
    Thread(target=http.listen, daemon=True).start()
    assert http.events.get(timeout=20)[0] == "telemetry"

    def full(prompt, eagle, limit, domain=None):
        before = http.state()["ring_id"]
        messages = history(r.model.tokenizer, prompt, limit)
        print("32K request", eagle, limit, prompt)
        answer, s = http.chat(prompt, limit=limit, eagle=eagle, history=messages)
        assert s["memory"]["tier"] == "Zero-Copy Paged"
        assert s["eagle3"]["active"] == (eagle is True)
        if domain:
            assert s["domain"] == domain and s["ring_id"] != before
            assert s["handoff"] == ["evicted", "cushion", "hot_attach", "unload"]
        server.owner.submit(audit, r, before).result()
        return answer

    def nrem():
        s = http.sleep("nrem", topic="the color assigned to station Zorvex")
        assert s["last_nrem"]["retention"] and not s["memory"]["total_tokens"]
        assert s["ring_id"] in s["adapters"]

    code = "Write a Python function called square that returns its argument squared. Only code."
    prime = "Write a Python function that adds two numbers. Only code."
    fact = "Remember that the color assigned to station Zorvex is blue. Reply OK."
    full("List all the numbers from 1 to 100 separated by commas.", "auto", 64)
    http.chat(prime)
    full(code, True, 10, "code")
    http.chat("Which network protocol is reliable, TCP or UDP? Reply with one acronym.")
    full("What does RAM stand for?", False, 4, "systems")
    http.chat(prime)
    full(code, True, 10, "code")
    assert http.sleep("rem")["sleep"]["pair"]
    full(fact, "auto", 2)
    nrem()
    # The preceding fact was already the first off-domain observation.
    _, s = http.chat("What is 14 + 23? Reply only with the number.")
    assert s["domain"] == "math" and s["handoff"]
    assert "5" in full("Solve for x: 3x + 4 = 19. Reply only with x = the number.", True, 5)
    http.chat(prime)
    full(code, False, 10, "code")
    assert http.sleep("rem")["sleep"]["pair"]
    full(fact, "auto", 2)
    nrem()
    assert "8" in http.chat("4+4=", thinking=True, limit=2048)[0]
    peak = http.state()["vram"]
    assert max(peak["peak_allocated_gib"], peak["peak_reserved_gib"]) <= 4.5
    print("32K stress PASS", peak)


if __name__ == "__main__":
    with live_server("127.0.0.1", 8080) as live:
        worker = Thread(target=live.serve_forever)
        worker.start()
        try:
            stress(live)
        finally:
            live.shutdown()
            worker.join()

