"""Single-writer input nodes. Only the selected projector visits the GPU."""
from copy import deepcopy
import re
from time import perf_counter, time

import torch

from ..gaia_control.ring_graph import Ring, Edge
from .calibrator import calibrate
from .rings import PROJECTORS, FORMATS, parse


def identifier(key):
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", key):
        raise ValueError("Expected a short alphanumeric ring_id with optional hyphens or underscores")
    return key


class Registry:
    def __init__(self, runtime):
        self.runtime = r = runtime
        self.modules = {}
        self.last = {}
        for key, node in r.rings.items():
            if node.ring_type == "input":
                spec = node.input_spec
                module = self.build(spec["modality"], spec["num_tokens"], 1.)
                module.load_state_dict(r.disk.load_input(spec))
                self.modules[identifier(key)] = module

    @staticmethod
    def build(modality, k, norm):
        if not isinstance(modality, str) or modality not in PROJECTORS:
            raise ValueError("Expected timeseries, bytes or vision_patches")
        # Do not perturb sampling or sleep RNG state when loading a projector.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            return PROJECTORS[modality](k, norm).eval()

    def lookup(self, key):
        if identifier(key) not in self.modules:
            raise ValueError("Unknown input ring")
        return self.runtime.rings[key]

    def describe(self, key):
        node = self.lookup(key)
        return dict(ring_id=key, ring_type="input",
                    **{k: v for k, v in node.input_spec.items() if k not in ("generation", "datasets")},
                    backlinks={k: edge.weight for k, edge in node.outgoing.items()},
                    last=self.last.get(key))

    def listing(self):
        return [self.describe(key) for key in self.modules]

    def replace(self, key, node, module):
        r = self.runtime
        old = r.rings.get(key)
        if node is None:
            del r.rings[key]
        else:
            node.input_spec = r.disk.stage_input(module, node.input_spec)
            r.rings[key] = node
        try:
            r.disk.save(r.control)
        except Exception:
            if old is None:
                del r.rings[key]
            else:
                r.rings[key] = old
            raise
        if node is None:
            del self.modules[key]
        else:
            self.modules[key] = module
        self.last.pop(key, None)
        r.publish()

    def spinup(self, body):
        if body.keys() - {"ring_id", "modality", "num_tokens", "target_ring"}:
            raise ValueError("Unexpected spinup fields")
        key = identifier(body.get("ring_id"))
        r = self.runtime
        if (key in r.rings or key in {e.domain for e in r.control.metadata.experts}
                or re.fullmatch(r"(document|repo)-[0-9a-f]{24}", key) or len(self.modules) >= 32):
            raise ValueError("Duplicate ring_id or input ring limit reached")
        target = body.get("target_ring", r.control.ring_id)
        if not isinstance(target, str) or target not in r.rings or not r.rings[target].reasoning:
            raise ValueError("Expected a reasoning target_ring")
        mode, k = body.get("modality"), body.get("num_tokens", 16)
        module, spec = self.initialize(mode, k)
        node = Ring(centroid=r.rings[target].centroid, ring_type="input", input_spec=spec,
                    outgoing={target: Edge(visits=1, last=time(), weight=1.)})
        self.replace(key, node, module)
        return self.describe(key)

    def initialize(self, mode, k):
        weights = self.runtime.model.model.embed_tokens.weight
        norm = weights[::128].float().norm(dim=1).median().item()
        module = self.build(mode, k, norm)
        count = sum(p.numel() for p in module.parameters())
        spec = dict(modality=mode, format_signature=FORMATS[mode], num_tokens=k,
                    parameter_count=count, size_bytes=sum(p.nbytes for p in module.state_dict().values()),
                    calibration_steps=0, calibration=None)
        return module, spec

    def remove(self, key):
        self.lookup(key)
        self.replace(key, None, None)
        return dict(ring_id=key, deleted=True)

    def train(self, body):
        if body.keys() - {"ring_id", "examples", "steps"}:
            raise ValueError("Unexpected calibration fields")
        key = body.get("ring_id")
        node = self.lookup(key).model_copy(deep=True)
        spec = node.input_spec
        del spec["generation"]
        module = deepcopy(self.modules[key])
        result = self.fit(module, spec, body.get("examples"), body.get("steps", 20))
        self.replace(key, node, module)
        return dict(result, ring_id=key, vram_peak_gib=self.runtime.state["vram"]["peak_reserved_gib"])

    def fit(self, module, spec, examples, steps):
        with self.runtime.memory.isolated():
            result = calibrate(self.runtime.model, module, spec["modality"], examples, steps)
        spec["calibration_steps"] += result["steps"]
        spec["calibration"] = result
        spec.setdefault("datasets", []).append(dict(steps=result["steps"], examples=examples))
        return result

    @torch.no_grad()
    def project(self, payload):
        if not isinstance(payload, dict) or payload.keys() != {"ring_id", "data"}:
            raise ValueError("Expected input_ring_payload with ring_id and data")
        key = payload["ring_id"]
        spec = self.lookup(key).input_spec
        mode = spec["modality"]
        x, units = parse(mode, payload["data"])
        started = perf_counter()
        soft = deepcopy(self.modules[key]).cuda()(x.cuda())
        if not soft.isfinite().all():
            raise ValueError("Nonfinite projector output")
        event = dict(ring_id=key, modality=mode, raw_units=units, soft_tokens=len(soft),
                     compression_ratio=units/len(soft), project_ms=(perf_counter()-started)*1000)
        self.last[key] = event
        return soft, event
