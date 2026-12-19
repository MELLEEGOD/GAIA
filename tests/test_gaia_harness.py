"""CPU tests exercise the real workspace subprocess, memory ledger and admission scorer."""
import json
from types import SimpleNamespace as NS

from moe2council.gaia_harness.handoff import retire, rollback, submit
from moe2council.gaia_harness.loop import adapt, contrast
from moe2council.gaia_harness.store import Store, positive
from moe2council.gaia_memory.admission import Admission, DEEP
from moe2council.gaia_memory.canonical_store import CanonicalStore
from moe2council.gaia_server.agent import TOOLS
from moe2council.tool_calls import ToolPlan


def test_failure_probes_and_handoff(tmp_path):
    workspace = tmp_path/"workspace"
    workspace.mkdir()
    (workspace/"note.txt").write_text("violet")
    events = []
    ledger = CanonicalStore(tmp_path)
    memory = NS(store=ledger, scorer=Admission(), changed=lambda: None,
                snapshot=lambda event: None, active=None, revoke=ledger.revoke)
    runtime = NS(harness=Store(tmp_path, str.encode), memory=memory,
                 model=NS(tokenizer=NS(apply_chat_template=lambda *a, **kw: [1])),
                 prefill_probability=.5, state={}, control=NS(ring_id="test"), rings={},
                 paged=False, broadcast=lambda name, data: events.append((name, data)))
    path = "./note.txt"

    def generate(rows, selection, output):
        extra = dict(usage={})
        if rows[-1]["role"] == "tool":
            output(dict(content=rows[-1]["content"]))
            return extra, "stop", []
        call = dict(id="1", type="function", function=dict(name="read_file",
                    arguments=json.dumps(dict(path=path))))
        return extra, "tool_calls", [call]

    def turn(**body):
        return adapt(runtime, generate, [dict(role="user", content="read_file")],
                     ToolPlan(TOOLS), 1, workspace, lambda delta: None, None, body, False)[0]

    path = "../note.txt"
    assert turn()["harness"]["composed_diff"] == {}
    assert not runtime.harness.history
    path = "./note.txt"
    result = turn()["harness"]
    assert len(result["probes"]) == 1
    assert positive(result["probes"][0]["contrast"])
    assert "harness" not in turn()
    assert submit(runtime)["queued"] and not submit(runtime)["queued"]
    assert len(CanonicalStore(tmp_path).selected(DEEP)) == 1
    retire(runtime, ledger.selected(DEEP))
    assert runtime.harness.status()["wake_tokens"]
    rollback(runtime, "base")
    assert not ledger.active
    result = turn(harness_adapt=True, k=2)["harness"]
    assert len(result["probes"]) == 2
    assert submit(runtime)["queued"]
    trace, = ledger.selected(DEEP)
    trace["consolidation"] = "published"
    retire(runtime, [trace])
    assert Store(tmp_path, str.encode).status()["wake_tokens"] == 0
    assert events[-1][1]["stage"] == "retired"


def test_different_file_does_not_count():
    def trace(name, error):
        return dict(calls=[dict(tool="read_file", arguments=dict(path=name), error=error)],
                    steps=1, tool_errors=int(bool(error)), schema_compliant=True,
                    artifact="complete", finish="stop")

    assert not positive(contrast(trace("./a", "error"), trace("b", None), "read_file"))
