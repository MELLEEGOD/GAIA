from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import torch

from moe2council.gaia_control.confidence import Confidence, ExpertPatch, Regime
from moe2council.gaia_control.ring_graph import RingGraph
from moe2council.gaia_sleep.experts import ridge
from moe2council.gaia_sleep.nrem import NREM, fit
from moe2council.gaia_sleep.rem import dream_pair


def test_live_kl_and_abstention():
    c = Confidence(ExpertPatch(("a",), {"code": ("b",)}), None)
    normal = {"a": .8, "b": .2}
    assert c.observe(normal, [1., 1e-30]).kl == 0
    alien = c.observe({"a": .1, "b": .2}, [0., 1.])
    assert alien.regime == Regime.UNKNOWN_ALIEN and alien.kl > 60
    assert not alien.confirmed
    assert c.observe({"a": .1, "b": .95}, [0., 1.]).confirmed


def test_ridge_predicts_domain_deltas():
    x = torch.eye(8, 32)
    delta = x.roll(9, 1)
    a, b = ridge(x, delta)
    assert a.shape == b.T.shape == (8, 32)
    assert torch.allclose(x @ a.float().T @ b.float().T, delta, atol=.05)


def test_priority_and_prune_preserve():
    graph = RingGraph()
    for key in "ABCD":
        graph.record("u", key, [1.])
    for key in "ACD":
        graph.record("u", "B", [1.], key)
    rings = graph.users["u"]
    graph.macro_step("u", "D", 0)
    assert "D" in dream_pair(rings)
    assert dream_pair(rings, dict(A="math", B="code", C="math", D="math")) is None
    for key in "AC":
        graph.record("u", "D", [1.], key)
    assert dream_pair(rings) == ("A", "C")
    graph.record("u", "C", [1.], "A")
    assert dream_pair(rings) is None
    rings["A"].distilled = rings["B"].distilled = True

    def unavailable(key):
        raise OSError("busy")

    with pytest.raises(OSError):
        graph.prune_stale_rings("u", 1, preserve=("B",), discard=unavailable)
    assert "A" in rings
    discarded = []
    assert graph.prune_stale_rings("u", 1, preserve=("B",), discard=discarded.append) == {"A"}
    assert discarded == ["A"] and set(rings) == set("BCD")


def test_stale_job_cannot_publish():
    job = NREM.__new__(NREM)
    job.pending = Future()
    job.pending.set_result(object())
    job.published = False
    job.cache = SimpleNamespace(check_stream=lambda: None, length=42)
    job.control = SimpleNamespace(ring_id="new")
    job.ring = "old"
    with pytest.raises(RuntimeError, match="Stale"):
        job.publish()
    assert job.cache.length == 42 and not job.published and job.pending is None


def test_automatic_no_gain_keeps_raw_context_until_next_turn():
    job = NREM.__new__(NREM)
    job.pending = Future()
    job.pending.set_result(None)
    job.published = False
    job.cache = SimpleNamespace(check_stream=lambda: None, length=42)
    assert not job.publish() and job.pending is not None
    assert job.finish() is None and job.pending is None and job.cache.length == 42


def test_no_improvement_rejects_flush():
    model = torch.nn.Module()
    model.factors = torch.zeros(1, 2, 8, 8)
    model.model = SimpleNamespace(norm=torch.nn.Identity())
    model.lm_head = torch.nn.Identity()
    states = (torch.zeros(1, 8, dtype=torch.float16),) * 3
    with pytest.raises(RuntimeError, match="Keeping raw KV"):
        fit(model, states, torch.zeros(1, 8), steps=2)
