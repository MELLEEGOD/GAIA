"""Run with .buildtools/activate.ps1 dot-sourced and exclusive GPU access."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.error import HTTPError

from . import sandbox
from .store import BASE, Store


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError(args)


def gate1(root):
    h = Store(root, str.encode)
    diff = dict.fromkeys(BASE, "test")
    diff.update(plugins="identity(value)", scripts="relative_path(value)")
    evidence = dict(tool_errors_before=1, tool_errors_after=0, schema_compliant=True,
                    successful_calls=1, resolved=True, same_operation=True)
    reject(h.commit, "task", "read_file", "rule", diff, {})
    assert not h.history
    for key in ("plugins", "scripts"):
        for code in ("os.system(value)", "__import__('socket')", "open('../file')",
                     "identity(value.__class__)", "relative_path('../file')"):
            reject(h.prepare, {key: code})
    assert sandbox.run(diff["scripts"], "./file", root) == "file"
    reject(sandbox.run, diff["scripts"], "file", None)
    p = h.commit("task", "read_file", "rule", diff, evidence)
    assert set(h.status()["components"]) == set(BASE) and len(BASE) == 8
    reject(h.prepare, dict(system_prompt="a"*230, guardrails="b"*20))
    h.commit("task2", "read_file", "rule", dict(skills="skill"), evidence)
    h = Store(root, str.encode)
    assert h.rollback(p["version_id"])["wake_temporary"] == 1
    assert h.rollback()["wake_tokens"] == 0 and len(h.history) == 2
    reject(h.rollback, p["version_id"])
    print("Gate 1 PASS components, budget, sandbox, evidence and rollback")


def live(root, transfer):
    from ..gaia_memory.verify_phase8 import request, finished, chat
    from ..gaia_inputs.verify_phase7 import graphs
    from ..gaia_server import live_server, verify_live_server as api
    path = "/v1/gaia/harness/"
    workspace = root/"workspace"
    workspace.mkdir(exist_ok=True)
    (workspace/"note.txt").write_text("The code is violet.")
    with live_server("127.0.0.1", 0, state_dir=root/("B" if transfer else "A"),
                     workspace_root=workspace, idle_nrem_sec=1, auto_sleep=True) as server:
        api.BASE = f"http://127.0.0.1:{server.server_port}"
        Thread(target=server.serve_forever, daemon=True).start()
        r = server.runtime
        before = graphs(r.decoder)

        def check_peak(label):
            peak = api.state()["vram"]
            print(label, peak, "recaptures", r.recaptures, flush=True)
            assert max(peak["peak_allocated_gib"], peak["peak_reserved_gib"]) <= 4.50
            assert r.recaptures == 0 and before == graphs(r.decoder)

        try:
            if not transfer:
                Thread(target=api.listen, daemon=True).start()
                assert api.events.get(timeout=10)[0] == "telemetry"
                task = 'Call read_file exactly once with path "./note.txt" including the leading ./ characters. Then give only the file contents.'
                body = dict(task=task, k=2, tool_choice=dict(type="function", function=dict(name="read_file")))
                result = request(path+"evolve", body)
                print(json.dumps(result), flush=True)
                assert result["reference"]["tool_errors"] and result["composed_diff"]
                assert any(x.get("contrast", {}).get("resolved") for x in result["probes"])
                status = request(path+"status")
                assert status["lessons"] == 1 and 0 < status["wake_tokens"] <= 256
                check_peak("Gate 2 PASS")
                receipt = request(path+"handoff", {})
                print("Handoff", receipt)
                assert len(receipt["queued"]) == 1
                assert request(path+"status")["pending"][0]["status"] == "handed_off"
            finished()
            assert all(len(x) == 36 and all(layer.any() for layer in x) for x in r.memory.pair)
            h = request(path+"status")
            assert h["version_id"] == "base" and h["wake_tokens"] == 0
            assert h["base_persistent"] == h["lessons"] == 1
            if not transfer:
                assert h["last_retirement"] == dict(retired=[result["version_id"]],
                                                    reclaimed_tokens=status["wake_tokens"])
                print("Auto-retirement", h["last_retirement"])
                stages = []
                while "retired" not in stages:
                    name, event = api.events.get(timeout=10)
                    if name == "harness":
                        assert {"tool_errors_before", "tool_errors_after", "wake_tokens"} <= event.keys()
                        stages.append(event["stage"])
                assert stages == ["propose", "probe", "probe", "compose", "retired"], stages
                print("SSE", stages)
                receipt = request(path+"handoff", {})
                assert receipt["retired"] == [result["version_id"]] and not receipt["queued"]
            trace, = r.memory.store.selected("tier2_deep_nrem")
            assert trace["source_type"] == "wake_harness" and trace["consolidation"] == "published"
            assert request("/v1/gaia/session/reset", {})["memory"]["total_tokens"] == 0
            reply = chat("What is read_file workflow protocol?", limit=24)
            print("Post-flush", repr(reply))
            assert reply == trace["value"]
            check_peak("Transfer" if transfer else "Deep NREM and serving")
        except HTTPError as exc:
            print(exc.read())
            raise
        finally:
            server.shutdown()


def main():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if len(sys.argv) == 3:
        live(Path(sys.argv[2]), sys.argv[1] == "transfer")
        return

    def run(module, *args):
        subprocess.run([sys.executable, "-u", "-m", module, *args], check=True)

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        gate1(root/"store")
        if "--store-only" in sys.argv:
            return
        run(__spec__.name, "seed", root)
        tool = "moe2council.gaia_memory.portable"
        run(tool, "export", "--state-dir", root/"A", "--out", root/"sleep.zip")
        run(tool, "rehydrate", "--archive", root/"sleep.zip", "--state-dir", root/"B")
        run(__spec__.name, "transfer", root)
        from .store import portable
        assert portable(root/"A") == portable(root/"B")
        print("Gates 3 and 4 PASS")
    if "--harness-only" not in sys.argv:
        run("moe2council.gaia_memory.verify_phase8")
        print("Gate 5 PASS")


if __name__ == "__main__":
    main()
