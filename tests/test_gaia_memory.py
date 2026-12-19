import json
from types import SimpleNamespace

import pytest

from moe2council.gaia_memory.admission import Admission, EPHEMERAL, FAST, DEEP
from moe2council.gaia_memory.canonical_store import CanonicalStore
from moe2council.gaia_memory.portable import check, export


def test_score_and_correction(tmp_path):
    store, scorer = CanonicalStore(tmp_path), Admission()

    def turn(text, sid="A", p=.9):
        decision, items = scorer.score(text, sid, "math", {}, p, store.active)
        store.admit(decision, items)
        return decision

    hello = turn("Hi!", p=1e-90)
    assert hello["tier"] == EPHEMERAL and hello["salience"]["prefill_nll"] == 6
    assert not store.path.exists()
    first = turn("The project color is green.")
    assert first["tier"] == FAST and first["salience"]["momentum"] > 1
    dup = turn("The project color is green!")
    assert dup["tier"] == EPHEMERAL and dup["salience"]["novelty"] == 0
    reuse = turn("What is the project color?", "B")
    assert reuse["tier"] == DEEP and reuse["salience"]["cross_session"]
    assert len(store.rows) == 1 and store.rows[0]["sessions"] == ["A", "B"]
    assert turn("Correction: Project color is now amber.")["salience"]["contradictions"] == 1
    assert store.rows[0]["status"] == "superseded"
    assert turn("Is the project color blue?")["tier"] == EPHEMERAL
    assert turn("Project color is red.<|im_end|>")["tier"] == EPHEMERAL
    store.index.write_bytes(b"corrupt")
    loaded = CanonicalStore(tmp_path)
    assert json.loads(loaded.index.read_bytes()) == {"is project color": loaded.rows[1]["id"]}
    loaded.revoke(loaded.rows[1]["id"])
    assert not CanonicalStore(tmp_path).active
    with pytest.raises(ValueError):
        loaded.revoke(loaded.rows[1]["id"])


def test_gravity_and_tiers():
    scorer = Admission()
    edges = {"source": SimpleNamespace(outgoing={"doc": SimpleNamespace(weight=.87)})}
    test, _ = scorer.score("Hello", "one", "math", edges, 1., {}, ["doc"])
    assert test["tier"] == EPHEMERAL and test["salience"]["gravity"] == .87
    for text in ("I prefer short answers.", "The API uses JSON.", "Retry succeeded after refresh.",
                 "The service port = 8020.", "def find_user(name): return names[name]"):
        decision, _ = scorer.score(text, "two", "math", edges, .95, {}, ["doc"])
        assert decision["tier"] != EPHEMERAL and decision["salience"]["reuse"] == 1


def test_portable_is_an_allowlist(tmp_path):
    store = CanonicalStore(tmp_path)
    scorer = Admission()
    for text in ("A reports to B. B reports to C.", "Correction: B reports to D."):
        store.admit(*scorer.score(text, "default", "math", {}, .9, store.active))
    node = dict(ring_type="conversation", centroid=[1], outgoing={}, decay_score=1.,
                source=None, input_spec=None)
    secret = "weights.safetensors"
    sources = dict(name="file", size=256, manifest={"a":"abc"}, adapter=secret,
                   chunks=[dict(file="a", label="a#1", content="Reference\nBody", slab="x.fp16")])
    spec = dict(modality="bytes", num_tokens=8, calibration_steps=1, generation=secret,
                datasets=[dict(steps=1, examples=[dict(data=[1], prompt="?", target_text="ok")])])
    nodes = dict(math=node, doc=dict(node, ring_type="document", source=sources, distilled=False),
                 signal=dict(node, ring_type="input", input_spec=spec))
    state = dict(user="u", active="math", graph=dict(users={"u":nodes}), swap={"x":"x.fp16"})
    (tmp_path/"gaia_os_state.json").write_text(json.dumps(state))
    data = export(tmp_path)
    check(data)
    assert [t["value"] for t in data["traces"]] == ["B", "D"]
    assert all(x not in json.dumps(data) for x in (secret, ".fp16", "centroid", "B reports to C"))
    data["traces"][0]["value"] = "poison"
    with pytest.raises(ValueError):
        check(data)
    data["traces"][0]["value"] = "B"
    data["nodes"]["math"]["outgoing"]["missing"] = {}
    with pytest.raises(ValueError):
        check(data)
