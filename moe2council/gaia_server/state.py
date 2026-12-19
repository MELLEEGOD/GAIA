"""Commit immutable slab references only after the corresponding files are durable."""
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
from uuid import uuid4

from safetensors.torch import load, save

from core.atomic_io import atomic_write
from ..gaia_control.confidence import ExpertPatch
from ..gaia_control.ring_graph import RingGraph


@contextmanager
def single_writer(directory):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".gaia.lock").open("a+b") as file:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class State:
    def __init__(self, directory, fresh):
        self.path = Path(directory) / "gaia_os_state.json"
        self.swap = self.path.parent / "swap"
        self.inputs = self.path.parent / "input_rings"
        self.swap.mkdir(parents=True, exist_ok=True)
        self.data = None
        self.hypernet = os.getenv("GAIA_HYPERNET", "local_checkpoints/gaia_phase4b.safetensors")
        if not fresh and self.path.exists():
            self.data = json.loads(self.path.read_bytes())
            self.hypernet = os.getenv("GAIA_HYPERNET", self.data["hypernet"])

    def restore(self, store):
        d = self.data
        graph = RingGraph.model_validate(d["graph"])
        user, active = d["user"], d["active"]
        rings = graph.users[user]
        if active not in rings or not rings[active].reasoning:
            raise ValueError("Missing active ring")
        for ring in rings.values():
            if not ring.source:
                continue
            for chunk in ring.source["chunks"]:
                n = chunk["tokens"]
                if type(n) is not int or not 0 < n <= 512:
                    raise ValueError("Invalid document chunk length")
                self.document_file(chunk["slab"], n*store.layers*store.heads*512)
                if "features" in chunk:
                    self.document_file(chunk["features"], n*store.model.config.hidden_size*2)
        for ring, item in d["swap"].items():
            name, n = item["file"], item["length"]
            if (ring not in rings or not re.fullmatch(r"[0-9a-f]{32}\.fp16", name)
                    or type(n) is not int or not 0 < n <= store.capacity
                    or (self.swap/name).stat().st_size != n*store.layers*store.heads*512):
                raise ValueError("Invalid GAIA swap manifest")
            store.evicted[ring] = ExpertPatch.from_dict(item["patch"])
            store.cold[ring] = (self.swap/name).open("rb"), n
        self.data = None
        return graph, user, active, ExpertPatch.from_dict(d["patch"])

    def document_file(self, name, size):
        if (not re.fullmatch(r"[0-9a-f]{32}\.fp16", name)
                or (self.swap/name).stat().st_size != size):
            raise ValueError("Invalid document slab")
        return self.swap/name

    def stage_input(self, module, spec):
        # Publish a new immutable generation before the graph references it.
        self.inputs.mkdir(exist_ok=True)
        key = uuid4().hex
        atomic_write(self.inputs/(key+".safetensors"), save(module.state_dict()))
        atomic_write(self.inputs/(key+".json"), json.dumps(spec, allow_nan=False).encode())
        return dict(spec, generation=key)

    def load_input(self, spec):
        meta = spec.copy()
        key = meta.pop("generation")
        if not re.fullmatch("[0-9a-f]{32}", key):
            raise ValueError("Invalid input generation")
        path = self.inputs/(key+".safetensors")
        if (path.stat().st_size > 10 << 20 or
                json.loads((self.inputs/(key+".json")).read_bytes()) != meta):
            raise ValueError("Invalid input manifest")
        return load(path.read_bytes())

    def save(self, c):
        s = c.store
        swap = {k: dict(file=Path(f.name).name, length=n, patch=asdict(s.evicted[k]))
                for k, (f, n) in s.cold.items()}
        data = dict(graph=c.graph.model_dump(), user=c.user_id, active=c.ring_id,
                    patch=asdict(c.confidence.patch), hypernet=str(Path(self.hypernet).resolve()),
                    swap=swap)
        atomic_write(self.path, json.dumps(data, allow_nan=False).encode())
        live = {r.input_spec["generation"] for rings in c.graph.users.values()
                for r in rings.values() if r.input_spec}
        for path in self.inputs.glob("*"):
            if path.stem not in live and re.fullmatch(r"[0-9a-f]{32}\.(json|safetensors)", path.name):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass  # Retry after the next durable commit.
        keep = {item["file"] for item in swap.values()}
        for ring in c.graph.users[c.user_id].values():
            if ring.source:
                for chunk in ring.source["chunks"]:
                    keep.update((chunk["slab"], chunk.get("features")))
        for path in self.swap.glob("*.fp16"):
            if path.name not in keep and re.fullmatch(r"[0-9a-f]{32}\.fp16", path.name):
                try:
                    path.unlink(missing_ok=True)
                except PermissionError:
                    pass  # A cancelled Windows mapping can remain open until the next layer.
