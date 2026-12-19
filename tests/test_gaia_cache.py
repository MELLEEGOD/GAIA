from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest

from moe2council.gaia_cache.astral import AstralCache, scope_for
from moe2council.gaia_cache.encoder import Encoder, compatible
from moe2council.gaia_cache.index import Entry, Index, Scope

BASE = Scope("system", None, "docs", "base", False, "prior")


def test_scope_and_lru():
    runtime = SimpleNamespace(memory=SimpleNamespace(active=None), harness=SimpleNamespace(active=[]),
                              rings={"doc": SimpleNamespace(source={"adapter": "v1"})})
    rows = [dict(role="system", content="help"), dict(role="user", content="ask")]
    scope = scope_for(runtime, rows, ["doc"], False)
    cache = Index(2)
    first = Entry(scope, "ask", "old", 1)
    cache.put(first, {"x": 1})
    for field in vars(scope):
        other = replace(scope, **{field: True if field == "enable_thinking" else "changed"})
        assert cache.nearest(other, {"x": 1}) == []
    assert scope_for(runtime, rows[:-1]+[dict(role="user", content="other")], ["doc"], False) == scope
    runtime.rings["doc"].source["adapter"] = "v2"
    assert scope_for(runtime, rows, ["doc"], False) != scope
    cache.put(Entry(BASE, "b", "b", 1), {"b": 1})
    cache.touch(first)
    cache.put(Entry(BASE, "c", "c", 1), {"c": 1})
    assert not cache.nearest(BASE, {"b": 1})
    assert cache.nearest(scope, {"x": 1}) == [(1., first)]
    assert cache.clear({"system_prompt_hash": "system"}) == 1
    assert cache.clear({}) == 1 and not cache.postings


def test_concurrent_index():
    cache = Index(16)

    def step(i):
        cache.put(Entry(BASE, str(i), "a", 1), {"x": 1})
        for _, entry in cache.nearest(BASE, {"x": 1}):
            cache.touch(entry)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(step, range(200)))
    assert len(cache.rows) == len(cache.postings[BASE]["x"]) == 16


def test_negative_feedback_and_restart(tmp_path):
    cache = AstralCache(tmp_path, encoder=Encoder(detect=False), probe_rate=1)
    prompt = "What is the capital of France?"
    cache.learn(cache.lookup(BASE, prompt), "Paris", 2)
    p = cache.lookup(BASE, prompt)
    for _ in range(85):
        cache.trust.feedback(p.condition, True)
    cache.counts["verified"] = 85
    assert not cache.lookup(BASE, prompt, limit=1).eligible
    p = cache.lookup(BASE, "Name the capital of France.")
    assert p.status == "miss" and p.probe
    cache.learn(p, "Different", 3)
    assert cache.stats()["probe_errors"] == 1
    restored = AstralCache(tmp_path, encoder=Encoder(detect=False), probe_rate=0)
    assert restored.stats()["error_rate"] == 1/86
    assert restored.lookup(BASE, prompt).status == "miss"
    assert restored.lookup(BASE, prompt).entry.answer == "Different"
    with pytest.raises(ValueError):
        restored.configure(error_budget=float("nan"))
    with pytest.raises(ValueError):
        restored.invalidate({"unknown": "all"})
    assert not compatible("What is 1?", "What is 2?")
    assert not compatible("Who owns X?", "Who does not own X?")
    assert not compatible("Compare A and B", "Compare B and A")
    assert not AstralCache(tmp_path, identity="changed").stats()["entry_count"]


def test_bypasses(tmp_path):
    cache = AstralCache(tmp_path, encoder=Encoder(detect=False))
    rows = [dict(role="user", content="Hi")]
    for body in [dict(tools=[]), dict(semantic_cache=False), dict(input_ring_payload={}),
                 dict(messages=[dict(content=[dict(image_url={})])]), dict(audio_base64="abc")]:
        assert cache.request(None, body, rows, [], False, 5, False, 0).status == "bypass"
    assert cache.request(None, {}, rows, [], True, 5, False, 0).status == "bypass"
    assert cache.request(None, {}, rows, [], False, 5, False, .21).status == "bypass"
    assert not cache.stats()["entry_count"]
