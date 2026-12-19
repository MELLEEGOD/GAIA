"""Local implementations keep immutable master copies on pinned host memory."""
from abc import ABC, abstractmethod
from concurrent.futures import Future, ThreadPoolExecutor
import math
from typing import Sequence

import torch

from .confidence import ExpertPatch
from .protocols import HandoffManifest


class SlabStore(ABC):
    @abstractmethod
    def pin(self, expert_id, layer, a, b): ...

    @abstractmethod
    def evict_to_ram(self, ring_id, patch): ...

    @abstractmethod
    def swap_out(self, ring_id): ...

    @abstractmethod
    def prefetch(self, patch) -> dict[int, tuple[torch.Tensor, torch.Tensor]]: ...


class CouncilClient(ABC):
    @abstractmethod
    def select_completion(self, manifest: HandoffManifest,
                          alien_embedding: Sequence[float]) -> Future[ExpertPatch]: ...

    @abstractmethod
    def unload_council(self): ...


class FlashlightPredictor(ABC):
    @abstractmethod
    def score_and_stage(self, user_id, ring_id, intent, candidates, store: SlabStore): ...


class LocalSlabStore(SlabStore):
    """One model/catalog per store. GPU factors are read-only replicas."""
    def __init__(self, model):
        self.model = model
        self.host = {}
        self.evicted = {}
        self.scout_gain = 1.

    def pin(self, expert_id, layer, a, b):
        layers, _, ranks, width = self.model.host.shape
        if (expert_id in self.host or not 0 <= layer < layers or a.ndim != 2
                or not 0 < len(a) <= ranks or a.size(1) != width or b.shape != a.T.shape):
            raise ValueError("Invalid expert")
        factors = [t.detach().to("cpu", torch.float16, copy=True).pin_memory() for t in (a, b)]
        if not all(torch.isfinite(t).all() for t in factors):
            raise ValueError("Nonfinite residual")
        self.host[expert_id] = (layer, *factors)

    def evict_to_ram(self, ring_id, patch):
        self.evicted[ring_id] = patch
        self.model.detach_ring()

    def swap_out(self, ring_id):
        return self.evicted.pop(ring_id)

    def prefetch(self, patch):
        # Phase 1 replaces the entire residual bank even on hot attach.
        layers = {}
        for key in patch.ids:
            layer, a, b = self.host[key]
            if self.scout_gain != 1. and key not in patch.primary:
                b = b * self.scout_gain
            layers.setdefault(layer, []).append((a, b))
        result = {}
        for layer, pairs in layers.items():
            if sum(len(a) for a, _ in pairs) > self.model.host.size(2):
                raise ValueError("Layer exceeds fixed rank budget")
            left, right = zip(*pairs)
            result[layer] = torch.cat(left), torch.cat(right, dim=1)
        return result


class LocalCouncil(CouncilClient):
    """One dense cosine projection for domain governance and expert selection."""
    def __init__(self, metadata, device="cuda"):
        self.metadata = metadata
        matrix = torch.tensor([e.signature_vec for e in metadata.experts], dtype=torch.float32)
        self.host = torch.nn.functional.normalize(matrix).pin_memory()
        self.device = device
        self.resident = None
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.stream = torch.cuda.Stream(device=device)
        self.pending = None

    def select_completion(self, manifest, alien_embedding):
        if self.pending is not None:
            raise RuntimeError("Assembly already in flight")
        if manifest.expert_metadata != self.metadata:
            raise ValueError("Stale Council catalog")
        core = manifest.council_prob_vectors.get("core", [])
        if len(core) != len(self.metadata.experts) or core.count(1.) != 1:
            raise ValueError("Expected one core selection in catalog order")
        if len(alien_embedding) != self.host.size(1) or not 0 < math.hypot(*alien_embedding) < math.inf:
            raise ValueError("Invalid intent vector")
        if torch.cuda.memory_reserved(self.device) + self.host.nbytes > 4.5 * 2**30:
            raise MemoryError("Council would exceed local VRAM budget")
        self.pending = self.worker.submit(self._assemble, manifest, list(alien_embedding))
        return self.pending

    @torch.inference_mode()
    def _assemble(self, manifest, embedding):
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            self.resident = self.host.to(self.device, non_blocking=True)
            query = torch.tensor(embedding, device=self.device, dtype=self.host.dtype)
            scores = (self.resident @ (query / query.norm())).tolist()
        experts = manifest.expert_metadata.experts
        groups = {}
        for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
            e = experts[i]
            groups.setdefault(e.domain, []).append(e.expert_id)
        # The core casts a prior vote. Strong contradictory evidence can move
        # it to a scout slot, but it must remain in the complete ring.
        core = manifest.council_prob_vectors["core"]
        index = core.index(1.0)
        winner = max(range(len(scores)), key=lambda i: scores[i] + 0.25 * core[i])
        selected = experts[index]
        ranked = groups[selected.domain]
        ranked.remove(selected.expert_id)
        ranked.insert(0, selected.expert_id)
        primary = groups.pop(experts[winner].domain)
        return ExpertPatch(tuple(primary[:2]), {d: tuple(ids[:1]) for d, ids in groups.items()})

    def unload_council(self):
        # The pinned master is immutable. Wait even if generation failed mid-cushion.
        if self.pending is not None:
            try:
                self.pending.result()
            finally:
                self.pending = None
                self.resident = None

    def close(self):
        self.worker.shutdown()
        self.unload_council()
