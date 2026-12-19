"""RTX 2060 integration gates. Run after dot-sourcing .buildtools/activate.ps1."""
from contextlib import contextmanager
from pathlib import Path
import re
import tempfile

import torch
from safetensors.torch import load_file

from ..gaia_control.confidence import ExpertPatch, Regime
from ..gaia_control.interfaces import LocalCouncil
from ..gaia_control.orchestrator import ControlledBackbone, Orchestrator
from ..gaia_control.ring_graph import RingGraph
from ..gaia_qwen3 import Qwen3Engine
from ..gaia_slabs import SlabConfig
from ..generation_kernel import greedy_generate_stream
from .experts import chat, forge, install
from .nrem import NREM
from .rem import tick
from .telemetry import LiveTelemetry

LIMIT = 9 << 29
ARENA = 576 << 20
ROOT = Path("local_checkpoints/gaia_phase3b")


@contextmanager
def measure(label, peaks):
    torch.cuda.reset_peak_memory_stats()
    yield
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    owned = tuple(n + ARENA for n in peak)
    print(label, "allocated/reserved bytes including native arena", owned)
    peaks.append(owned)
    assert max(owned) <= LIMIT


def forward(cache, ids):
    logits = cache.model(ids, cache, cache.step_positions(ids.size(1))).logits[0, -1]
    assert torch.isfinite(logits).all()
    return logits


def handoff(control):
    m, cache = control.model, control.store
    turns = [
        ("What is 14 + 23? Reply only with the number.", "37", None),
        ("Solve for x: 3x + 4 = 19. Reply only with x = the number.", r"x\s*=\s*5", None),
        ("Write a Python function that adds two numbers. Only code.", r"return .+\+.+", "code"),
        ("Write a Python function called square that returns its argument squared. Only code.",
         r"return .+\*.+", "code"),
        ("Which network protocol is reliable, TCP or UDP? Reply with one acronym.", "TCP", "systems"),
        ("What does RAM stand for?", "Random Access Memory", "systems"),
        ("Name the capital of Italy.", "Rome", "unknown"),
        ("Name the capital of France.", "Paris", "unknown")]
    counts, events = [], []

    def trace(stage):
        nonlocal prefix, address
        events.append(stage)
        if stage == "evicted":
            assert cache.snapshots[old_ring].size(3) == start
        elif stage == "cushion":
            assert cache.length == start + ids.size(1) + 1
            address = cache.local.data_ptr()
            prefix = cache.local[:, :, :, :cache.length].clone()
        else:
            assert m.council.resident is m.council.pending is None
            assert address == cache.local.data_ptr()
            assert torch.equal(prefix.view(torch.int16),
                               cache.local[:, :, :, :cache.length].view(torch.int16))
            assert all(m.factors[i].any() for i in (32, 33, 34))

    def observe(module, args, kwargs):
        counts.append(kwargs["input_ids"].size(1))

    prefix = address = None
    with m.register_forward_pre_hook(observe, with_kwargs=True):
        for i, (prompt, expected, domain) in enumerate(turns):
            start, old_ring = cache.length, control.ring_id
            ids = chat(m.tokenizer, prompt)
            if start:
                sep = m.tokenizer.encode("<|im_end|>\n", return_tensors="pt").cuda()
                ids = torch.cat((sep, ids), 1)
            counts.clear()
            tokens = control.generate(ids, max_tokens=80, trace=trace)
            d = control.decision
            answer = m.tokenizer.decode(tokens, skip_special_tokens=True).strip()
            print(prompt, d, repr(answer))
            assert tokens[-1] in control.engine.config.eos_token_ids and re.search(expected, answer)
            assert counts == [ids.size(1)] + [1]*(len(tokens)-1)
            assert cache.length == start + ids.size(1) + len(tokens)-1
            if domain is None:
                assert d.regime == Regime.STAY_PUT
            elif domain == "unknown":
                assert d.regime == Regime.UNKNOWN_ALIEN
            else:
                assert d.regime == Regime.TARGETED_ALIEN and d.bias == domain
            switched = i in (3, 5, 7)
            assert d.confirmed == switched == (control.ring_id != old_ring)
            if switched:
                assert control.manifest.context_window_mapping["history"] == [0, start]
                if domain != "unknown":
                    assert control.confidence.patch.primary == (domain,)
    assert events == ["evicted", "cushion", "complete"] * 3
    print("Gate 1 PASS", events, "one prefill per turn")


def consolidate(worker):
    c, m, cache = worker.control, worker.model, worker.cache

    def encode(text):
        return m.tokenizer.encode(text, return_tensors="pt").cuda()

    target = int(encode(" violet").item())
    query = encode("The assigned color for station Zorvex-731 is")
    fact = encode("Memorize this exact new assignment. The assigned color for station "
                  "Zorvex-731 is violet.\nRepeat exactly.\n")
    m.detach_ring()
    base = forward(cache, query).float().log_softmax(-1)[target].item()
    c.kernel.reset_session_state()
    m.attach_ring(cache.prefetch(c.confidence.patch))
    forward(cache, fact)
    n = cache.length
    assert cache.chart.dtype == cache.local.dtype == cache.spot.dtype == torch.float16
    worker.submit(query)
    result = worker.finish()
    ring = c.graph.users[c.user_id][c.ring_id]
    assert result.final < result.initial and ring.distilled and cache.length == 0
    assert not cache.local.any() and not cache.chart[:, :, :, :n].any()
    assert not any(p.requires_grad or p.grad is not None for p in m.parameters())
    assert result.factors[0].any() and result.factors[1].any()
    assert torch.equal(result.factors, m.factors[-1].cpu())
    # Reload the compact artifact into a completely detached ring.
    m.detach_ring()
    m.attach_ring(c.factors(c.ring_id, c.confidence.patch))
    logits = forward(cache, query)
    retained = logits.float().log_softmax(-1)[target].item()
    print("Gate 2 L_NREM", result.initial, "->", result.final,
          "violet log-p k=0", base, "post-flush", retained, "distilled", ring.distilled)
    assert retained > base and int(logits.argmax()) == target
    print("Gate 2 PASS")


def race(worker):
    c, m, cache = worker.control, worker.model, worker.cache
    fact = m.tokenizer.encode("<|im_start|>system\nThe assigned starting number is 7. "
                              "The ending number is 22.<|im_end|>\n", return_tensors="pt").cuda()
    forward(cache, fact)
    prompt = chat(m.tokenizer, "Count from the assigned starting number to the ending number "
                  "in order, separated by commas. No other text.")
    worker.threshold = (cache.length + prompt.size(1)) / cache.capacity
    worker.boundary(prompt)
    assert worker.pending is None
    tokens, patched = [], []
    revision = m.revision
    addr = m.factors.data_ptr()
    assert cache.stream == m.stream and worker.transfer.cuda_stream != m.stream.cuda_stream
    for token in greedy_generate_stream(m, prompt, c.kernel, max_new_tokens=80,
                                        eos_token_ids=c.engine.config.eos_token_ids):
        tokens.append(token)
        assert torch.isfinite(c.kernel.last_decode_logits).all()
        worker.boundary(prompt)
        if m.revision != revision:
            assert m.revision == revision + 1 and addr == m.factors.data_ptr()
            assert torch.equal(m.factors[-1], worker.stage)
            patched.append(len(tokens))
            revision = m.revision
    result = worker.finish()
    answer = m.tokenizer.decode(tokens, skip_special_tokens=True)
    print("Gate 3 patched after", patched, "tokens. Stage bytes", worker.stage.nbytes, repr(answer))
    assert worker.stage.nbytes <= 1 << 28 and result.final < result.initial
    assert len(patched) == 1 and 1 <= patched[0] < len(tokens)-1
    assert tokens[-1] in c.engine.config.eos_token_ids
    assert [int(i) for i in answer.split(",")] == list(range(7, 23))
    assert cache.length == 0 and not cache.local.any()
    print("Gate 3 PASS")


def dream(worker):
    c, m, cache = worker.control, worker.model, worker.cache
    graph, user = c.graph, c.user_id
    for key, e in zip("ABC", c.metadata.experts):
        graph.record(user, key, e.signature_vec)
    rings = graph.users[user]
    for a, b in ("AB", "BA", "BC", "CB"):
        graph.record(user, b, rings[b].centroid, a)
    assert "C" not in rings["A"].outgoing and "A" not in rings["C"].outgoing
    graph.macro_step(user, "A", 0)
    graph.macro_step(user, "C", 0)
    forward(cache, chat(m.tokenizer, "Explain how caching works."))
    for key in ("A", "C"):
        cache.evict_to_ram(key, c.confidence.patch)
        cache.swap_out(key)
    m.attach_ring(c.factors(c.ring_id, c.confidence.patch))
    saved = m.factors.clone()
    old = cache.local[:, :, :, :cache.length].clone()
    pair, text, path, fit = tick(worker)
    assert torch.equal(old, cache.local[:, :, :, :cache.length])
    assert torch.equal(saved, m.factors) and m.council.resident is None
    assert pair == ("A", "C") and rings["A"].outgoing["C"].weight > 0
    assert path.exists() and fit.final < fit.initial and load_file(path)["B"].any()
    print("Dream", repr(text), "A -> C", rings["A"].outgoing["C"].weight,
          "bridge", path, "loss", fit.initial, fit.final)
    rings["A"].distilled = True
    for _ in range(5):
        graph.macro_step(user, "B", 0)
    assert rings["A"].decay_score == rings["C"].decay_score == 0
    stale, keep = cache.cold["A"][0], cache.cold["C"][0]
    assert worker.prune() == {"A"} and stale.closed and "A" not in cache.cold
    assert "A" not in cache.evicted and "A" not in rings and "A" not in rings["B"].outgoing
    assert "C" in rings and not rings["C"].distilled and not keep.closed
    cache.prefetch(c.confidence.patch, ring_id="C")
    assert torch.equal(old.view(torch.int16),
                       cache.local[:, :, :, :cache.length].view(torch.int16))
    print("Gate 4 PASS. A removed and swap closed. Undistilled C restored bit-exactly.")
    cache.discard("C")


def main():
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    torch.cuda.set_per_process_memory_fraction((LIMIT-ARENA)/torch.cuda.get_device_properties(0).total_memory)
    peaks = []
    with measure("Backbone and forge", peaks):
        model = ControlledBackbone(None)
        engine = Qwen3Engine(model, 4096, slabs=SlabConfig(arena_bytes=ARENA))
        kernel = engine.session_cache.acquire(None)
        cache = kernel.cache
        forged = forge(cache, ROOT)
        metadata, center = install(cache, ROOT)
        assert metadata == forged
        model.council = LocalCouncil(metadata)
    with torch.inference_mode():
        def session(user, ring="math"):
            kernel.reset_session_state()
            for key in list(cache.evicted):
                cache.discard(key)
            graph = RingGraph()
            primary = metadata.experts[1 if ring == "B" else 0]
            graph.record(user, ring, primary.signature_vec)
            patch = ExpertPatch((primary.expert_id,), {e.domain: (e.expert_id,)
                                for e in metadata.experts if e != primary})
            return Orchestrator(engine, kernel, graph, cache, user, ring, metadata, patch, None,
                                telemetry=LiveTelemetry(metadata, center))

        try:
            with measure("Live handoff", peaks):
                handoff(session("live"))
            with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
                for user, gate in (("nrem", consolidate), ("race", race), ("rem", dream)):
                    with measure(user, peaks):
                        worker = NREM(session(user, "B" if user == "rem" else "math"),
                                      ROOT if user == "rem" else scratch)
                        try:
                            gate(worker)
                        finally:
                            worker.close()
        finally:
            cache.predictor.close()
            model.council.close()
    print("Gate 5 peak allocated/reserved GiB", [max(v)/2**30 for v in zip(*peaks)])
    print("Phase 3B GPU gates PASS. Run the Phase 1, 2 and 3A regressions separately.")


if __name__ == "__main__":
    main()
