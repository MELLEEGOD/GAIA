"""Portable JSON or single-member ZIP. Offline restore queues local reconstruction."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

from core.atomic_io import atomic_write
from .canonical_store import CanonicalStore, validate

LIMIT = 64 << 20


def select(data, *names):
    return {name: data[name] for name in names}


def live_export(runtime):
    runtime.commit()
    return export(runtime.disk.path.parent)


def export(directory):
    root = Path(directory)
    state = json.loads((root/"gaia_os_state.json").read_bytes())
    ledger = CanonicalStore(root)
    nodes = {}
    for key, ring in state["graph"]["users"][state["user"]].items():
        node = nodes[key] = select(ring, "ring_type", "outgoing", "decay_score")
        if ring["source"]:
            src = ring["source"]
            node["source"] = dict(select(src, "name", "size", "manifest"),
                                  chunks=[select(c, "file", "label", "content") for c in src["chunks"]],
                                  mode=src["stats"].get("mode") if ring["distilled"] else None)
        if ring["input_spec"]:
            spec = ring["input_spec"]
            if spec["calibration_steps"] and "datasets" not in spec:
                raise ValueError(f"{key} predates calibration history. Recalibrate from original examples.")
            node["input"] = dict(select(spec, "modality", "num_tokens"), datasets=[
                dict(steps=d["steps"], examples=[dict(raw_payload=x["data"], prompt=x["prompt"],
                                                     target=x["target_text"]) for x in d["examples"]])
                for d in spec.get("datasets", [])])
    from ..gaia_harness.store import portable
    gui = root/"gui_agent"/"state.json"
    extra = {"gui": json.loads(gui.read_bytes())} if gui.exists() else {}
    return dict(**extra, harness=portable(root), format="gaia-memory-1", user=state["user"], active=state["active"], nodes=nodes,
                traces=[dict(t, consolidation="queued") for t in ledger.active.values()])


def check(data):
    from ..gaia_control.ring_graph import Edge
    try:
        if (not isinstance(data, dict) or data.get("format") != "gaia-memory-1"
                or not isinstance(data["user"], str) or not data["user"].strip()
                or not isinstance(data["nodes"], dict) or not isinstance(data["traces"], list)
                or len(json.dumps(data, allow_nan=False)) > LIMIT):
            raise ValueError("Invalid GAIA archive")
        validate(data["traces"], portable=True)
        if "gui" in data:
            from ..gaia_gui.calibrator import unpack
            unpack(data["gui"])
        if data.get("harness"):
            from ..gaia_harness.store import check_archive
            check_archive(data["harness"])
        nodes = data["nodes"]
        for key in [data["active"], *(t["ring_id"] for t in data["traces"])]:
            if nodes[key]["ring_type"] != "conversation":
                raise ValueError("Invalid conversation ring")
        inputs = 0
        for key, node in nodes.items():
            if not key.strip() or len(key) > 240 or node["outgoing"].keys()-nodes.keys():
                raise ValueError("Invalid topology")
            for edge in node["outgoing"].values():
                Edge.model_validate(edge)
            kind = node["ring_type"]
            if kind in ("repo", "document"):
                src = node["source"]
                if (not 128 <= src["size"] <= 512 or not src["name"] or not src["chunks"]
                        or not isinstance(src["manifest"], dict)
                        or src["mode"] not in (None, "gd_only", "hypernet_warmstart", "hypernet_only")):
                    raise ValueError("Invalid source")
                for part in src["chunks"]:
                    if (part["file"] not in src["manifest"] or not part["label"]
                            or "<|" in part["content"] or "\n" not in part["content"]):
                        raise ValueError("Invalid chunk")
            elif kind == "input":
                inputs += 1
                if inputs > 32 or not isinstance(node["input"]["datasets"], list):
                    raise ValueError("Invalid calibration data")
            elif kind not in ("conversation", "deep_nrem"):
                raise ValueError("Invalid ring type")
            if (kind == "deep_nrem") != (key == "memory:deep"):
                raise ValueError("Invalid deep ring")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Incomplete GAIA archive") from exc


def document(r, src):
    from ..gaia_ingest import pipeline
    import torch
    with torch.inference_mode(), pipeline.attached(r, None, ingesting=True):
        fresh = dict(select(src, "name", "size", "manifest"), adapter=uuid4().hex,
                     chunks=[], tokens=0, stats={})
        pooled = torch.zeros_like(r.control.telemetry.center)
        for part in src["chunks"]:
            chunk = select(part, "file", "label", "content")
            n = len(pipeline.prefix_ids(r.model.tokenizer, chunk))
            fresh["tokens"] += n
            if not 1 <= n <= 512 or fresh["tokens"] > r.store.capacity:
                raise ValueError("Document exceeds local token budget")
            chunk.update(tokens=n, terms=pipeline.ex.words(chunk["content"]))
            pooled += pipeline.spill(r, chunk)-r.control.telemetry.center
            fresh["chunks"].append(chunk)
        if src["mode"]:
            fresh["stats"] = pipeline.consolidate(r, fresh, src["mode"])
        return fresh, (pooled/len(fresh["chunks"])).tolist()


def restore(r, data, *, staged=False):
    from ..gaia_control.ring_graph import Ring, RingGraph
    from ..gaia_inputs.registry import identifier
    from ..gaia_server.sessions import Sessions
    check(data)
    if ((r.memory.store.rows and (not staged or r.memory.store.rows != data["traces"]))
            or r.gui.metrics or r.gui.sessions or len(r.rings) != 1 or len(r.sessions.tabs) != 1
            or r.sessions.active.messages or r.job or r.state["adapters"]):
        raise ValueError("Rehydrate requires a fresh server")
    c = r.control
    domains = {e.domain: e.signature_vec for e in c.metadata.experts}
    default = domains[c.metadata.experts[0].domain]
    rings, modules = {}, {}
    try:
        for key, node in data["nodes"].items():
            ring = rings[key] = Ring(centroid=domains.get(key, default),
                                     **select(node, "ring_type", "outgoing", "decay_score"))
            if ring.ring_type in ("repo", "document"):
                ring.source, ring.centroid = document(r, node["source"])
                ring.distilled = bool(node["source"]["mode"])
            elif ring.ring_type == "input":
                item = node["input"]
                module, spec = r.inputs.initialize(item["modality"], item["num_tokens"])
                for batch in item["datasets"]:
                    examples = [dict(data=x["raw_payload"], prompt=x["prompt"], target_text=x["target"])
                                for x in batch["examples"]]
                    r.inputs.fit(module, spec, examples, batch["steps"])
                modules[identifier(key)] = module
                ring.input_spec = r.disk.stage_input(module, spec)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed calibration or document data") from exc
    # Only publish the topology after every referenced local artifact is durable.
    if "gui" in data:
        r.gui.restore(data["gui"])
    user = data["user"]
    c.graph = RingGraph(users={user: rings})
    c.user_id, c.ring_id = user, data["active"]
    r.rings = c.graph.users[user]
    r.inputs.modules = modules
    r.sessions = Sessions(r)
    if data.get("harness"):
        r.harness.restore(data["harness"])
    r.memory.store.rows = [dict(t, consolidation="queued") for t in data["traces"]]
    r.memory.store.save()
    r.memory.sync()
    r.invalidate()
    r.commit()
    r.publish()
    r.memory.snapshot("deep_nrem")
    r.memory.snapshot("admission")
    return dict(queued=len(data["traces"]), rings=len(rings))


def read(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            if archive.namelist() != ["memory.json"] or archive.getinfo("memory.json").file_size > LIMIT:
                raise ValueError("Expected one bounded memory.json")
            return json.loads(archive.read("memory.json"))
    if path.stat().st_size > LIMIT:
        raise ValueError("Oversized memory archive")
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, flag in (("export", "--out"), ("rehydrate", "--archive")):
        p = commands.add_parser(action)
        p.add_argument("--state-dir", type=Path, required=True)
        p.add_argument(flag, type=Path, required=True)
    args = parser.parse_args()
    from ..gaia_server.state import single_writer
    root = args.state_dir
    with single_writer(root):
        if args.action == "export":
            data = export(root)
            check(data)
            payload = json.dumps(data, allow_nan=False).encode()
            if args.out.suffix.lower() == ".zip":
                buf = BytesIO()
                with ZipFile(buf, "w", ZIP_DEFLATED) as archive:
                    archive.writestr("memory.json", payload)
                payload = buf.getvalue()
            if args.out.resolve().is_relative_to(root.resolve()) and args.out.exists():
                raise ValueError("Cannot overwrite an existing state file")
            atomic_write(args.out, payload)
        else:
            data = read(args.archive)
            check(data)
            if any(p.name != ".gaia.lock" for p in root.iterdir()):
                raise ValueError("Use an empty state directory")
            for row in data["traces"]:
                row["consolidation"] = "queued"
            atomic_write(root/"rehydrate.json", json.dumps(data, allow_nan=False).encode())
            store = CanonicalStore(root)
            store.rows = data["traces"]
            store.save()
        print(args.action, len(data["traces"]), "active traces,", len(data["nodes"]), "rings")


if __name__ == "__main__":
    main()

