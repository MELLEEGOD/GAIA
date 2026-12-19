import json
from uuid import uuid4

import pytest
import torch

from moe2council.gaia_control.confidence import Confidence, ExpertPatch, Regime
from moe2council.gaia_control.protocols import ExpertMetadata, HandoffManifest
from moe2council.gaia_control.ring_graph import RingGraph


def catalog():
    return ExpertMetadata(schema_version="1.0", experts=[dict(
        expert_id="a", domain="math", signature_vec=[1., 0.], rank=1,
        size_bytes=10240, tags=["test"], version="1")])


def test_wire_roundtrip():
    metadata = catalog()
    manifest = HandoffManifest(schema_version="1.0", handoff_uuid=str(uuid4()),
        timestamp=42., user_id="u", source_ring_id="r", target_ring_id="s",
        context_window_mapping={"prompt": [1, 20]}, parent_summary_embedding=[1., 0.],
        council_prob_vectors={"incoming": [.2, .8]}, novelty_score=.9,
        backlinks=["r"], expert_metadata=metadata, project_file_refs=["notes.md"])
    for obj in metadata, manifest:
        assert type(obj).from_json(obj.to_json()) == obj
        assert json.loads(obj.to_json()) == obj.model_dump()
        for change in [{"schema_version": "2"}, {"extra": 1}]:
            with pytest.raises(ValueError):
                type(obj).from_json(json.dumps(obj.model_dump() | change))
        with pytest.raises(ValueError):
            type(obj).from_json(obj.to_json().replace("{", '{"schema_version":"1.0",', 1))
    for key, value in [("handoff_uuid", "bad"), ("timestamp", float("inf")),
                       ("context_window_mapping", {"bad": [2, 1]}),
                       ("council_prob_vectors", {"bad": [.1]})]:
        with pytest.raises(ValueError):
            HandoffManifest.from_json(json.dumps(manifest.model_dump() | {key: value}))
    with pytest.raises(ValueError):
        ExpertMetadata.from_json("{}")


@pytest.mark.parametrize("field,value", [("rank", True), ("rank", "1"), ("size_bytes", 0),
    ("signature_vec", [float("nan")]), ("signature_vec", [object()]),
    ("signature_vec", [torch.tensor(1.)]), ("tags", [42])])
def test_wire_bad_expert(field, value):
    data = catalog().model_dump()
    data["experts"][0][field] = value
    with pytest.raises(ValueError):
        ExpertMetadata.model_validate(data)


def test_graph(tmp_path):
    g = RingGraph()
    a = g.route("u", [1., 0.])
    assert g.route("u", [.85, (1-.85**2)**.5]) == a
    b = g.route("u", [.84, (1-.84**2)**.5], a, now=1)
    assert b != a
    other = g.route("v", [1., 0.])
    assert other != a
    assert not g.get_prefetch_candidates(a, user_id="u")
    g.route("u", [.84, (1-.84**2)**.5], a, now=2)
    assert g.get_prefetch_candidates(a, user_id="u") == [b]
    weight = g.users["u"][a].outgoing[b].weight
    assert not g.get_prefetch_candidates(a, weight, user_id="u")
    assert not g.get_prefetch_candidates(b, user_id="u")
    g.macro_step("u", a, 0)
    g.macro_step("u", b, 0)
    assert g.users["u"][a].decay_score == 1.5
    assert g.users["u"][b].decay_score == 2
    g.macro_step("u", a, 0)
    g.macro_step("u", b, 1.)
    assert g.users["u"][a].decay_score == 3.5 - 1.5**2
    for _ in range(2):
        g.macro_step("u", a, 1.)
    assert g.users["u"][b].decay_score == 0
    assert not g.prune_stale_rings("u", 1)
    g.users["u"][b].distilled = True
    g.save(tmp_path / "graph.json")
    restored = RingGraph.load(tmp_path / "graph.json")
    assert restored == g
    assert not restored.prune_stale_rings("u", 0)
    assert restored.prune_stale_rings("u", 1) == {b}
    assert not restored.get_prefetch_candidates(a, user_id="u")
    assert restored.users["v"][other].decay_score == 0


def test_confidence():
    c = Confidence(ExpertPatch(("a",), {"math": ("b", "c"), "code": ("d",)}), [.95, .05])
    normal = dict(a=.9, b=.1, c=.2, d=.1)
    alien = dict(a=.01, b=.2, c=.92, d=.1)
    first = c.observe(alien, [.01, .99])
    assert first.regime == Regime.TARGETED_ALIEN and first.bias == "math"
    assert not first.confirmed
    assert c.observe(normal, [.9, .1]).regime == Regime.STAY_PUT
    assert c.anchor != [.95, .05]
    assert not c.observe(alien, [.01, .99]).confirmed
    assert c.observe(alien, [.01, .99]).confirmed
    c.observe(normal, [.9, .1])
    low = dict.fromkeys(normal, .01)
    assert not c.observe(low, c.anchor).confirmed
    assert not c.observe(low, c.anchor).confirmed
    result = c.observe(low, [.01, .99])
    assert result.regime == Regime.UNKNOWN_ALIEN and result.confirmed and result.bias is None
