"""Single-writer, cross-chat graph. Share one instance across local sessions."""
import math
from pathlib import Path
import time
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveInt

from core.atomic_io import atomic_write
from .protocols import Name, Vector


def cosine(a, b):
    x, y = math.hypot(*a), math.hypot(*b)
    if len(a) != len(b) or not x or not y or not math.isfinite(x + y):
        raise ValueError("Invalid embedding pair")
    return sum((i / x) * (j / y) for i, j in zip(a, b))


class Edge(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    visits: PositiveInt
    last: float
    weight: float = Field(ge=0, le=1)


class Ring(BaseModel):
    model_config = Edge.model_config
    centroid: Vector
    ring_type: str = "conversation"
    source: dict | None = None
    input_spec: dict | None = None
    distilled: bool = False
    decay_score: NonNegativeFloat = 0.0
    outgoing: dict[Name, Edge] = {}

    @property
    def reasoning(self):
        return not self.source and self.ring_type not in ("input", "deep_nrem")


class RingGraph(BaseModel):
    model_config = Edge.model_config
    users: dict[Name, dict[Name, Ring]] = {}

    def save(self, path):
        atomic_write(path, self.model_dump_json().encode())

    @classmethod
    def load(cls, path):
        return cls.model_validate_json(Path(path).read_bytes())

    def match(self, user_id, intent):
        cosine(intent, intent)
        score, key = max(((cosine(intent, ring.centroid), key)
                          for key, ring in self.users.get(user_id, {}).items() if ring.reasoning),
                         default=(-1, None))
        return key if score >= 0.85 else None

    def route(self, user_id, intent, previous=None, *, now=None):
        target = self.match(user_id, intent) or str(uuid4())
        self.record(user_id, target, intent, previous, now=now)
        return target

    def record(self, user_id, target, intent, previous=None, *, now=None):
        rings = self.users.setdefault(user_id, {})
        if previous is not None and previous not in rings:
            raise KeyError(previous)
        if target not in rings:
            rings[target] = Ring(centroid=intent)
        if previous is None or previous == target:
            return
        now = time.time() if now is None else now
        edges = rings[previous].outgoing
        old = edges.get(target)
        visits = old.visits + 1 if old else 1
        # Repeated transitions saturate. Proximity falls off over one hour.
        proximity = math.exp(-max(0, now - old.last) / 3600) if old else 0
        weight = 0.65 * (1 - 0.5 ** visits) + 0.35 * proximity
        edges[target] = Edge(visits=visits, last=now, weight=weight)

    def get_prefetch_candidates(self, ring_id, threshold=0.7, *, user_id):
        edges = self.users[user_id][ring_id].outgoing
        return sorted((key for key in edges if edges[key].weight > threshold),
                      key=lambda key: -edges[key].weight)

    def macro_step(self, user_id, active, novelty, severe_threshold=0.9):
        rings = self.users[user_id]
        if active not in rings or not 0 <= novelty <= 1:
            raise ValueError("Invalid macro step")
        # Square an amplified step since squaring 0.5 would slow eviction.
        decay_step = 0.5 + novelty if novelty > severe_threshold else 0.5
        penalty = decay_step ** 2 if novelty > severe_threshold else decay_step
        for key, ring in rings.items():
            ring.decay_score = max(0.0, ring.decay_score + (2 if key == active else -penalty))

    def prune_stale_rings(self, user_id, decay_threshold, *, preserve=(), discard=None):
        rings = self.users.get(user_id, {})
        stale = {k for k, r in rings.items() if k not in preserve and
                 r.reasoning and r.distilled is True and r.decay_score < decay_threshold}
        for key in stale:
            if discard is not None:
                discard(key)
            del rings[key]
            for ring in rings.values():
                ring.outgoing.pop(key, None)
        return stale
