"""Offline exclusive GPU gates. Dot-source .buildtools/activate.ps1 first."""
import base64
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zlib

import torch

from . import extractor as ex
from ..gaia_mcp import protocol as rpc
from ..gaia_server import live_server, verify_live_server as api

ROUTE = "/v1/gaia/ingest/"
FACTS = [("Astervale", "cobalt"), ("Norbridge", "papaya"), ("Vellumgate", "orchid")]


def pdf(compress):
    data = b"BT /F1 12 Tf 50 700 Td (The Vellumgate passphrase is orchid.) Tj ET"
    if compress:
        data = zlib.compress(data)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d %s >>\nstream\n%s\nendstream" %
        (len(data), b"/Filter /FlateDecode" if compress else b"", data),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out = b"%PDF-1.4\n"
    entries = b"0000000000 65535 f \n"
    for i, obj in enumerate(objects, 1):
        entries += b"%010d 00000 n \n" % len(out)
        out += b"%d 0 obj\n%s\nendobj\n" % (i, obj)
    return out+b"xref\n0 6\n"+entries+b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % len(out)


def request(path, body=None):
    try:
        with api.request(ROUTE+path, body) as res:
            return json.load(res)
    except HTTPError as exc:
        raise AssertionError(exc.read()) from exc


def mcp(name, **args):
    body = rpc.request("tools/call", name=name, arguments=args)
    with urlopen(Request(api.BASE+"/mcp", json.dumps(body).encode(), rpc.headers(body)), timeout=180) as res:
        result = json.load(res)["result"]
        assert result["resultType"] == "complete" and rpc.VERSION == "2026-07-28"
        return result["structuredContent"]


def seed(server, repo):
    r = server.runtime
    (repo/"guide.md").write_text("# Routing\nThe Astervale passphrase is cobalt.\n"+"Local notes. "*110)
    (repo/"config.py").write_text('NORBRIDGE_PASSPHRASE = "papaya"')
    (repo/".git").mkdir()
    (repo/".git/private.txt").write_text("ignored")
    (repo/"fake.py").write_bytes(b"\x00\xfe")
    (repo/".env").write_text("ignored")
    for flag in (True, False):
        assert "orchid" in ex.pdf(pdf(flag)) and "orchid" in ex.pdf_streams(pdf(flag))
    files = ex.extract(ex.repo(repo, "."), True)
    assert sorted(files) == ["config.py", "guide.md"]
    for name, text in [(n, v[1]) for n, v in files.items()]+[("facts.pdf", ex.pdf(pdf(False)))]:
        def split():
            return list(ex.chunks(r.model.tokenizer, name, text, 256))
        assert split() == split() and all(c["tokens"] <= 256 for c in split())
    for route, body in [("repo", {"path": ".."}), ("repo", {"path": str(repo.parent)}),
                        ("upload", dict(name="huge.md", base64=base64.b64encode(b"a"*(ex.FILE+1)).decode()))]:
        try:
            api.request(ROUTE+route, body)
        except HTTPError as exc:
            assert exc.code == 400 and json.load(exc)["error"]
        else:
            raise AssertionError("Unsafe ingestion accepted")
    original = r.store._spill
    checks = []

    def checked(key, tensor):
        original(key, tensor)
        dst = torch.empty_like(tensor)
        r.store.read_swap(r.store.cold[key][0], dst)
        assert tensor.dtype == torch.float16 and torch.equal(tensor.view(torch.int16), dst.view(torch.int16))
        checks.append(tensor.size(3))

    opts = dict(consolidate=True, nrem_mode="hypernet_only", chunk_tokens=256)
    with patch.object(r.store, "_spill", checked), api.request("/v1/gaia/telemetry") as events:
        assert events.readline().startswith(b"event: telemetry")
        a = request("repo", dict(opts, path=".", ring_name="manual"))
        b = request("upload", dict(opts, name="facts.pdf", base64=base64.b64encode(pdf(True)).decode()))
        assert a["K"] >= 2 and a["files"] == 2 and a["consolidated"] and b["consolidated"]
        print("Ingestion", a, b, flush=True)
        assert mcp("gaia_ingest_repo", path=".", ring_name="manual", **opts)["deduplicated"]
        assert len(checks) == a["chunks"]+b["chunks"]
        stages = []
        for _ in range(100):
            line = events.readline()
            if line == b"event: ingest\n":
                data = json.loads(events.readline()[5:])
                assert 0 <= data["progress"] <= 100 and data["emit_ms"] >= 0
                stages.append(data["stage"])
                if stages.count("ready") == 2:
                    break
        assert set(stages) == {"extract", "chunk", "prefill", "consolidate", "ready"}
        print("Gate 1 PASS, FP16 bit checks", checks, "SSE", stages)


def verify(root, restart):
    repo = root/"repo"
    repo.mkdir(exist_ok=True)
    with live_server("127.0.0.1", 0, workspace_root=repo, state_dir=root/"state", auto_sleep=False) as server:
        api.BASE = f"http://127.0.0.1:{server.server_port}"
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            if not restart:
                seed(server, repo)
            listing = request("sources")
            assert len(listing["sources"]) == 2 and mcp("gaia_list_ingested") == listing
            keys = [s["ring_id"] for s in listing["sources"]]
            for key in keys:
                ring = server.runtime.rings[key]
                assert ring.distilled and ring.outgoing and server.runtime.sleep.path(ring.source["adapter"]).exists()
            for (name, answer), label in zip(FACTS, ("guide.md#1", "config.py#1", "facts.pdf#1")):
                question = f"What is the {name} passphrase?"
                with api.request("/v1/chat/completions", dict(messages=[dict(role="user", content=question)],
                        active_doc_rings=keys, max_tokens=72)) as res:
                    data = json.load(res)
                text = data["choices"][0]["message"]["content"]
                prefix = data["timings"]["ttft_breakdown_ms"]["cached_prefix_tokens"]
                print(name, text, data["citations"], "prefix", prefix, flush=True)
                assert answer in text.lower() and prefix > 0 and data["citations"][0] == label
            print("Gate 2", "restart" if restart else "initial", "3/3 PASS")
            if restart:
                doc = next(s["ring_id"] for s in listing["sources"] if s["ring_type"] == "document")
                for mode in ("gd_only", "hypernet_warmstart"):
                    result = request("consolidate", dict(ring_id=doc, nrem_mode=mode))
                    assert result["consolidated"] and result["steps"] and result["mode"] == mode
                    print(mode, result["steps"], "steps", result["consolidation_ms"], "ms")
            state = api.state()
            assert state["memory"]["graph_recaptures"] == 0
            v = state["vram"]
            assert max(v["peak_allocated_gib"], v["peak_reserved_gib"]) <= 4.5
            print("Gate 3 PASS", v, "recaptures 0")
            with api.request("/") as res:
                ui = res.read().decode()
            assert "Drop PDF" in ui and "https://" not in ui and "http://" not in ui
            subprocess.run(["node", "--check"], input=ui.split("<script>")[1].split("</script>")[0].encode(), check=True)
            print("Gate 4 PASS")
            if restart:
                for key in keys:
                    with urlopen(Request(api.BASE+ROUTE+"sources/"+key, method="DELETE")) as res:
                        assert res.status == 200
                assert not request("sources")["sources"]
                assert not list((root/"state/swap").glob("*.fp16"))
                assert not list((root/"state/adapters").glob("*.safetensors"))
        finally:
            server.shutdown()


if __name__ == "__main__":
    if len(sys.argv) == 3:
        verify(Path(sys.argv[2]), sys.argv[1] == "restart")
    else:
        with TemporaryDirectory() as directory:
            for phase in ("initial", "restart"):
                subprocess.run([sys.executable, "-u", "-m", __spec__.name, phase, directory], check=True)
        if "--live-only" not in sys.argv:
            # 6B chains 5C -> 5B -> TTFT and both pytest modules.
            subprocess.run([sys.executable, "-u", "-m", "moe2council.gaia_mcp.verify_phase6b"], check=True)
            print("Gate 5 PASS")
