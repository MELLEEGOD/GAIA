"""GAIA Neural OS — Python control plane (core/neural_os_control.py).

Responsibilities
----------------
* ``HandoffManifest``      — immutable descriptor for a ring-to-ring token hand-off.
* ``ObsidianRingGraph``    — runtime graph of active rings with routing metadata,
                             JSON serialisation/deserialisation, and disk I/O.
* ``AsymmetricDecaySchedule`` — the Asymmetrical Dynamic Decay Function (ADDF)
                             that controls how ring weights decay at different
                             rates depending on recency and relevance direction.
* ``NoveltyTrigger``       — threshold-based novelty detector that fires when
                             the cosine distance from the current context to the
                             graph anchor exceeds a region-specific threshold.
* ``GAIAControlPlane``     — top-level orchestrator that wires the graph, the
                             decay schedule, and the novelty trigger together and
                             exposes a single ``route()`` entry-point for the
                             existing ``CouncilModel`` to call.

Design constraints
------------------
* Does NOT import, modify, replace, or stub any ``.cu``, ``.cpp``, or ``.h`` file.
* Does NOT monkey-patch ``moe2council.native_slab`` or any other existing module.
* Interfaces with the native backend exclusively through the documented Python
  wrappers: ``moe2council.native_slab.RingPageManager``,
  ``moe2council.slab_allocator.TensorSlab / SlabLease``,
  and the ``RegionalCache`` / ``PageManager`` pybind11 handles that
  ``moe2council.native_slab.load_native()`` exposes.
* All public methods are thread-safe (guarded by ``threading.RLock``).
* Serialisation uses stdlib ``json``; numpy / torch tensors are converted to
  plain Python scalars/lists so that snapshots can be loaded without a GPU.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Final, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Sentinel ring index meaning "no ring yet assigned".
RING_NONE: Final[int] = -1

#: Default novelty threshold (cosine distance) before a re-route is triggered.
DEFAULT_NOVELTY_THRESHOLD: Final[float] = 0.35

#: Default fast-decay exponent applied to stale (non-active) ring weights.
DEFAULT_FAST_DECAY: Final[float] = 0.85

#: Default slow-decay exponent applied to recently active ring weights.
DEFAULT_SLOW_DECAY: Final[float] = 0.97

#: Maximum number of hand-off records stored in a single graph snapshot.
MAX_HANDOFF_HISTORY: Final[int] = 4096

# ---------------------------------------------------------------------------
# HandoffManifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HandoffManifest:
    """Immutable descriptor for a single ring-to-ring token hand-off event.

    A hand-off occurs when the ``RegionalCache`` transitions from one ring
    (page-aligned region) to the next during a forward pass.  The C++ side
    records the token position and ring indices inside ``RegionalCache.handoffs()``;
    this dataclass is the Python-side representation that the control plane
    attaches additional routing metadata to.

    Parameters
    ----------
    handoff_id:
        Unique UUID string assigned at creation time.
    token_position:
        Absolute token index (0-based) at which the hand-off occurred.
    source_ring:
        Index of the ring that was active *before* the hand-off.
        ``RING_NONE`` (-1) for the very first transition of a request.
    target_ring:
        Index of the ring that became active *after* the hand-off.
    page_index:
        Page index inside the slab at the hand-off boundary.
    region_probabilities:
        Softmax probability vector over regions at hand-off time, as a
        plain Python ``list[float]`` so that it survives JSON round-trips.
    novelty_score:
        Cosine distance from the context anchor at hand-off time (0–2).
    timestamp:
        Wall-clock time (``time.monotonic()``) at hand-off creation.
    metadata:
        Arbitrary string→string annotations (model name, request ID, …).
    """

    handoff_id: str
    token_position: int
    source_ring: int
    target_ring: int
    page_index: int
    region_probabilities: Tuple[float, ...]
    novelty_score: float
    timestamp: float
    metadata: Dict[str, str] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Factories
    # ------------------------------------------------------------------

    @classmethod
    def from_cache_transition(
        cls,
        transition: Sequence[int],
        region_probabilities: Sequence[float],
        novelty_score: float,
        metadata: Optional[Dict[str, str]] = None,
    ) -> "HandoffManifest":
        """Create a manifest from a ``RegionalCache.handoffs()`` tuple.

        The C++ ``handoffs()`` method returns a list of 4-element arrays::

            [token_position, source_ring, target_ring, page_index]

        Parameters
        ----------
        transition:
            A 4-element sequence ``[token_position, source_ring, target_ring, page_index]``
            exactly as returned by ``RegionalCache.handoffs()``.
        region_probabilities:
            Routing probability vector from the council at hand-off time.
        novelty_score:
            Cosine distance from context anchor.
        metadata:
            Optional string annotations.
        """
        if len(transition) != 4:
            raise ValueError(
                f"transition must have exactly 4 elements "
                f"[token_pos, src_ring, tgt_ring, page], got {len(transition)}"
            )
        token_position, source_ring, target_ring, page_index = (int(x) for x in transition)
        probs = tuple(float(p) for p in region_probabilities)
        return cls(
            handoff_id=str(uuid.uuid4()),
            token_position=token_position,
            source_ring=source_ring,
            target_ring=target_ring,
            page_index=page_index,
            region_probabilities=probs,
            novelty_score=float(novelty_score),
            timestamp=time.monotonic(),
            metadata=dict(metadata) if metadata else {},
        )

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a JSON-compatible dictionary."""
        d = asdict(self)
        d["region_probabilities"] = list(d["region_probabilities"])
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "HandoffManifest":
        """Deserialise from a dictionary produced by ``to_dict()``."""
        required = {
            "handoff_id", "token_position", "source_ring", "target_ring",
            "page_index", "region_probabilities", "novelty_score", "timestamp",
        }
        missing = required - d.keys()
        if missing:
            raise ValueError(f"HandoffManifest dict is missing keys: {missing}")
        return cls(
            handoff_id=str(d["handoff_id"]),
            token_position=int(d["token_position"]),
            source_ring=int(d["source_ring"]),
            target_ring=int(d["target_ring"]),
            page_index=int(d["page_index"]),
            region_probabilities=tuple(float(p) for p in d["region_probabilities"]),
            novelty_score=float(d["novelty_score"]),
            timestamp=float(d["timestamp"]),
            metadata=dict(d.get("metadata") or {}),
        )


# ---------------------------------------------------------------------------
# AsymmetricDecaySchedule — Asymmetric Dynamic Decay Function (ADDF)
# ---------------------------------------------------------------------------


class AsymmetricDecaySchedule:
    """Asymmetrical Dynamic Decay Function (ADDF) for ring weight management.

    Ring weights represent the probability mass assigned to each routing
    region by the council.  Between hand-offs, stale rings should decay
    faster than recently active ones — but the asymmetry must respect the
    novelty gradient: a ring that is *diverging* from the anchor decays
    faster than one that is *converging*.

    The update rule at each time-step *t* for ring *r* is::

        w_r(t+1) = w_r(t) * decay_r(t)

    where::

        decay_r(t) = slow_decay        if r == active_ring
                   = fast_decay        if r != active_ring AND novelty_r < novelty_threshold
                   = fast_decay ** 2   if r != active_ring AND novelty_r >= novelty_threshold

    After each update the weight vector is re-normalised to sum to 1.

    Parameters
    ----------
    num_rings:
        Number of routing regions / rings.
    fast_decay:
        Multiplicative decay for stale rings in [0, 1).
    slow_decay:
        Multiplicative decay for the active ring in [0, 1).
    novelty_threshold:
        Cosine-distance threshold above which the accelerated decay applies.
    """

    def __init__(
        self,
        num_rings: int,
        fast_decay: float = DEFAULT_FAST_DECAY,
        slow_decay: float = DEFAULT_SLOW_DECAY,
        novelty_threshold: float = DEFAULT_NOVELTY_THRESHOLD,
    ) -> None:
        if num_rings < 1:
            raise ValueError("num_rings must be a positive integer")
        if not 0.0 < fast_decay < 1.0:
            raise ValueError("fast_decay must be in (0, 1)")
        if not 0.0 < slow_decay < 1.0:
            raise ValueError("slow_decay must be in (0, 1)")
        if fast_decay > slow_decay:
            raise ValueError("fast_decay must be <= slow_decay")
        if not 0.0 < novelty_threshold <= 2.0:
            raise ValueError("novelty_threshold must be in (0, 2]")

        self.num_rings = num_rings
        self.fast_decay = fast_decay
        self.slow_decay = slow_decay
        self.novelty_threshold = novelty_threshold

        # Internal state: uniform initialisation.
        self._weights: List[float] = [1.0 / num_rings] * num_rings
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def weights(self) -> List[float]:
        """Return a snapshot copy of the current weight vector."""
        with self._lock:
            return list(self._weights)

    # ------------------------------------------------------------------
    # Core update
    # ------------------------------------------------------------------

    def step(
        self,
        active_ring: int,
        novelty_scores: Sequence[float],
    ) -> List[float]:
        """Apply one ADDF step and return the updated weight vector.

        Parameters
        ----------
        active_ring:
            Index of the ring that is currently active (slow-decay ring).
            Use ``RING_NONE`` (-1) to skip the asymmetric branch and apply
            uniform fast decay to all rings (useful for the very first step).
        novelty_scores:
            Per-ring cosine distances from the routing anchor.  Must have
            length ``num_rings``.

        Returns
        -------
        list[float]
            Updated, normalised weight vector (copy).
        """
        if len(novelty_scores) != self.num_rings:
            raise ValueError(
                f"novelty_scores must have length {self.num_rings}, "
                f"got {len(novelty_scores)}"
            )
        if active_ring != RING_NONE and not (0 <= active_ring < self.num_rings):
            raise ValueError(
                f"active_ring {active_ring} is out of range [0, {self.num_rings})"
            )

        with self._lock:
            new_weights = []
            for r, (w, novelty) in enumerate(zip(self._weights, novelty_scores)):
                if r == active_ring:
                    new_weights.append(w * self.slow_decay)
                elif novelty >= self.novelty_threshold:
                    # Diverging stale ring — double-decay.
                    new_weights.append(w * (self.fast_decay ** 2))
                else:
                    new_weights.append(w * self.fast_decay)

            # Re-normalise to maintain a valid probability distribution.
            total = sum(new_weights)
            if total <= 0.0:
                # Numerical underflow guard: reset to uniform.
                logger.warning(
                    "ADDF weight sum underflowed to %.3e; resetting to uniform.", total
                )
                new_weights = [1.0 / self.num_rings] * self.num_rings
            else:
                new_weights = [w / total for w in new_weights]

            self._weights = new_weights
            return list(new_weights)

    def reset(self) -> None:
        """Reset weights to the uniform distribution."""
        with self._lock:
            self._weights = [1.0 / self.num_rings] * self.num_rings

    def inject(self, weights: Sequence[float]) -> None:
        """Overwrite the weight vector (e.g., from a deserialised snapshot).

        Parameters
        ----------
        weights:
            A non-negative sequence of length ``num_rings`` that will be
            normalised to sum to 1.
        """
        if len(weights) != self.num_rings:
            raise ValueError(
                f"weights must have length {self.num_rings}, got {len(weights)}"
            )
        floats = [float(w) for w in weights]
        if any(w < 0 or not math.isfinite(w) for w in floats):
            raise ValueError("All injected weights must be finite and non-negative")
        total = sum(floats)
        if total <= 0.0:
            raise ValueError("At least one weight must be positive")
        with self._lock:
            self._weights = [w / total for w in floats]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_rings": self.num_rings,
            "fast_decay": self.fast_decay,
            "slow_decay": self.slow_decay,
            "novelty_threshold": self.novelty_threshold,
            "weights": self.weights,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AsymmetricDecaySchedule":
        schedule = cls(
            num_rings=int(d["num_rings"]),
            fast_decay=float(d["fast_decay"]),
            slow_decay=float(d["slow_decay"]),
            novelty_threshold=float(d["novelty_threshold"]),
        )
        if "weights" in d:
            schedule.inject(d["weights"])
        return schedule


# ---------------------------------------------------------------------------
# NoveltyTrigger
# ---------------------------------------------------------------------------


class NoveltyTrigger:
    """Threshold-based novelty detector for routing context changes.

    The trigger compares the current hidden-state context (a plain Python
    ``list[float]`` representation of the mean-pooled hidden vector) against
    an *anchor* that was set at the last council decision point.  It fires
    (returns ``True``) when the cosine distance exceeds the region-specific
    threshold.

    This mirrors the ``ScopeTracker`` logic in ``moe2council.execution`` but
    operates on Python-side state (no GPU tensors) so that the control plane
    can make routing decisions without requiring CUDA at the Python level.

    Parameters
    ----------
    num_rings:
        Number of routing regions.
    base_threshold:
        Global default cosine-distance threshold.
    per_ring_thresholds:
        Optional per-ring override thresholds.  If provided, must have length
        ``num_rings``.  ``None`` entries fall back to ``base_threshold``.
    """

    def __init__(
        self,
        num_rings: int,
        base_threshold: float = DEFAULT_NOVELTY_THRESHOLD,
        per_ring_thresholds: Optional[Sequence[Optional[float]]] = None,
    ) -> None:
        if num_rings < 1:
            raise ValueError("num_rings must be a positive integer")
        if not 0.0 < base_threshold <= 2.0:
            raise ValueError("base_threshold must be in (0, 2]")

        self.num_rings = num_rings
        self.base_threshold = base_threshold

        if per_ring_thresholds is None:
            self._thresholds: List[float] = [base_threshold] * num_rings
        else:
            if len(per_ring_thresholds) != num_rings:
                raise ValueError(
                    f"per_ring_thresholds must have length {num_rings}, "
                    f"got {len(per_ring_thresholds)}"
                )
            resolved = []
            for t in per_ring_thresholds:
                if t is None:
                    resolved.append(base_threshold)
                else:
                    ft = float(t)
                    if not 0.0 < ft <= 2.0:
                        raise ValueError("Each per-ring threshold must be in (0, 2]")
                    resolved.append(ft)
            self._thresholds = resolved

        # Anchor and current context are plain float lists (dimension = hidden_size).
        self._anchor: Optional[List[float]] = None
        self._context: Optional[List[float]] = None
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Anchor management
    # ------------------------------------------------------------------

    def set_anchor(self, context: Sequence[float]) -> None:
        """Fix the routing anchor to the current context vector."""
        with self._lock:
            self._anchor = [float(x) for x in context]
            self._context = list(self._anchor)

    def update_context(
        self, hidden: Sequence[float], decay: float = 0.9
    ) -> None:
        """EMA-update the running context (mirrors ``ScopeTracker.observe``).

        Parameters
        ----------
        hidden:
            New hidden-state vector as a Python float list.
        decay:
            Exponential moving average coefficient (``context_decay`` in the
            execution module).
        """
        if not 0.0 <= decay < 1.0:
            raise ValueError("decay must be in [0, 1)")
        with self._lock:
            if self._context is None:
                self._context = [float(x) for x in hidden]
                self._anchor = list(self._context)
                return
            if len(hidden) != len(self._context):
                raise ValueError(
                    f"hidden dimension mismatch: expected {len(self._context)}, "
                    f"got {len(hidden)}"
                )
            self._context = [
                decay * c + (1.0 - decay) * float(h)
                for c, h in zip(self._context, hidden)
            ]

    # ------------------------------------------------------------------
    # Novelty computation
    # ------------------------------------------------------------------

    @staticmethod
    def _cosine_distance(a: List[float], b: List[float]) -> float:
        """Cosine distance in [0, 2] between two equal-length float lists."""
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a < 1e-8 or norm_b < 1e-8:
            return 0.0  # Zero vectors have no directional change.
        return 1.0 - dot / (norm_a * norm_b)

    def novelty_scores(self) -> List[float]:
        """Return per-ring cosine-distance scores (same scalar for all rings,
        derived from the global context–anchor distance).

        Individual ring differentiation is applied by the ADDF and the
        threshold comparison below.
        """
        with self._lock:
            if self._context is None or self._anchor is None:
                return [0.0] * self.num_rings
            dist = self._cosine_distance(self._context, self._anchor)
            return [dist] * self.num_rings

    def check(self, ring: int) -> Tuple[bool, float]:
        """Return ``(fired, novelty_score)`` for a specific ring.

        The trigger fires when the cosine distance from the context to the
        anchor exceeds the per-ring threshold.
        """
        if not 0 <= ring < self.num_rings:
            raise ValueError(f"ring {ring} is out of range [0, {self.num_rings})")
        with self._lock:
            scores = self.novelty_scores()
            score = scores[ring]
            fired = score > self._thresholds[ring]
            return fired, score

    def check_any(self) -> Tuple[bool, List[float]]:
        """Return ``(any_fired, scores_per_ring)``."""
        with self._lock:
            scores = self.novelty_scores()
            any_fired = any(s > t for s, t in zip(scores, self._thresholds))
            return any_fired, scores

    def reset(self) -> None:
        """Clear context and anchor (call at the start of a new request)."""
        with self._lock:
            self._anchor = None
            self._context = None

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "num_rings": self.num_rings,
                "base_threshold": self.base_threshold,
                "thresholds": list(self._thresholds),
                "anchor": list(self._anchor) if self._anchor else None,
                "context": list(self._context) if self._context else None,
            }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "NoveltyTrigger":
        trigger = cls(
            num_rings=int(d["num_rings"]),
            base_threshold=float(d["base_threshold"]),
            per_ring_thresholds=d.get("thresholds"),
        )
        with trigger._lock:
            if d.get("anchor") is not None:
                trigger._anchor = [float(x) for x in d["anchor"]]
            if d.get("context") is not None:
                trigger._context = [float(x) for x in d["context"]]
        return trigger


# ---------------------------------------------------------------------------
# ObsidianRingGraph
# ---------------------------------------------------------------------------


class ObsidianRingGraph:
    """Runtime graph of active routing rings with full serialisation support.

    The graph stores:

    * **Ring metadata** — per-ring name, description, and current weight from
      the ``AsymmetricDecaySchedule``.
    * **Hand-off history** — a bounded deque of ``HandoffManifest`` records
      that document every ring-to-ring transition during inference.
    * **Graph-level metadata** — arbitrary string annotations (model family,
      request ID, session UUID, …).

    JSON serialisation
    ------------------
    ``save(path)`` / ``load(path)`` persist the entire graph state as a single
    JSON file.  The format is intentionally human-readable and version-stamped
    so that future readers can detect schema mismatches::

        {
          "_schema_version": 1,
          "graph_id": "<uuid>",
          "num_rings": 3,
          "ring_names": ["alpha", "beta", "gamma"],
          "ring_descriptions": {"alpha": "…", …},
          "decay_schedule": { … },
          "novelty_trigger": { … },
          "handoff_history": [ { … }, … ],
          "metadata": { … }
        }

    Parameters
    ----------
    num_rings:
        Number of routing regions, must match the ``CouncilRing`` / cluster count.
    ring_names:
        Optional display names for each ring.  Defaults to ``["ring_0", …]``.
    fast_decay, slow_decay, novelty_threshold:
        Forwarded to ``AsymmetricDecaySchedule`` and ``NoveltyTrigger``.
    max_handoff_history:
        Maximum number of hand-off records retained in memory.
    metadata:
        Arbitrary string annotations attached to the graph.
    """

    _SCHEMA_VERSION: Final[int] = 1

    def __init__(
        self,
        num_rings: int,
        ring_names: Optional[Sequence[str]] = None,
        ring_descriptions: Optional[Dict[str, str]] = None,
        fast_decay: float = DEFAULT_FAST_DECAY,
        slow_decay: float = DEFAULT_SLOW_DECAY,
        novelty_threshold: float = DEFAULT_NOVELTY_THRESHOLD,
        max_handoff_history: int = MAX_HANDOFF_HISTORY,
        metadata: Optional[Dict[str, str]] = None,
    ) -> None:
        if num_rings < 1:
            raise ValueError("num_rings must be a positive integer")
        if max_handoff_history < 1:
            raise ValueError("max_handoff_history must be a positive integer")

        self.num_rings = num_rings
        self.graph_id: str = str(uuid.uuid4())
        self.max_handoff_history = max_handoff_history
        self.metadata: Dict[str, str] = dict(metadata) if metadata else {}

        # Ring naming.
        if ring_names is None:
            self.ring_names: List[str] = [f"ring_{r}" for r in range(num_rings)]
        else:
            if len(ring_names) != num_rings:
                raise ValueError(
                    f"ring_names must have length {num_rings}, got {len(ring_names)}"
                )
            self.ring_names = [str(n) for n in ring_names]

        self.ring_descriptions: Dict[str, str] = {}
        if ring_descriptions:
            for name, desc in ring_descriptions.items():
                if name in self.ring_names:
                    self.ring_descriptions[name] = str(desc)

        # Sub-components.
        self.decay_schedule = AsymmetricDecaySchedule(
            num_rings=num_rings,
            fast_decay=fast_decay,
            slow_decay=slow_decay,
            novelty_threshold=novelty_threshold,
        )
        self.novelty_trigger = NoveltyTrigger(
            num_rings=num_rings,
            base_threshold=novelty_threshold,
        )

        # Hand-off history (bounded list, oldest entries dropped from the front).
        self._handoff_history: List[HandoffManifest] = []
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Ring accessors
    # ------------------------------------------------------------------

    @property
    def weights(self) -> List[float]:
        """Current ADDF weight vector (snapshot copy)."""
        return self.decay_schedule.weights

    def ring_name(self, ring: int) -> str:
        if not 0 <= ring < self.num_rings:
            raise ValueError(f"ring {ring} is out of range [0, {self.num_rings})")
        return self.ring_names[ring]

    def ring_index(self, name: str) -> int:
        try:
            return self.ring_names.index(name)
        except ValueError:
            raise KeyError(f"No ring named {name!r}") from None

    # ------------------------------------------------------------------
    # Hand-off recording
    # ------------------------------------------------------------------

    def record_handoff(self, manifest: HandoffManifest) -> None:
        """Append a hand-off manifest and enforce the history bound.

        Thread-safe.  Drops the oldest record when the history is full.
        """
        with self._lock:
            self._handoff_history.append(manifest)
            while len(self._handoff_history) > self.max_handoff_history:
                self._handoff_history.pop(0)

    def record_transition(
        self,
        transition: Sequence[int],
        region_probabilities: Sequence[float],
        novelty_score: float,
        metadata: Optional[Dict[str, str]] = None,
    ) -> HandoffManifest:
        """Convenience wrapper: build a ``HandoffManifest`` and record it.

        Parameters
        ----------
        transition:
            4-element sequence from ``RegionalCache.handoffs()``.
        region_probabilities:
            Council probability vector at the hand-off token.
        novelty_score:
            Cosine distance from the context anchor.
        metadata:
            Optional annotations.

        Returns
        -------
        HandoffManifest
            The newly created manifest.
        """
        manifest = HandoffManifest.from_cache_transition(
            transition, region_probabilities, novelty_score, metadata
        )
        self.record_handoff(manifest)
        return manifest

    @property
    def handoff_history(self) -> List[HandoffManifest]:
        """Return a snapshot copy of the hand-off history (oldest first)."""
        with self._lock:
            return list(self._handoff_history)

    @property
    def handoff_count(self) -> int:
        with self._lock:
            return len(self._handoff_history)

    # ------------------------------------------------------------------
    # ADDF step
    # ------------------------------------------------------------------

    def step_decay(self, active_ring: int) -> List[float]:
        """Run one ADDF step given the currently active ring.

        Reads novelty scores from the internal ``NoveltyTrigger`` so that the
        asymmetric branch uses the live context distance.

        Returns
        -------
        list[float]
            Updated weight vector.
        """
        scores = self.novelty_trigger.novelty_scores()
        return self.decay_schedule.step(active_ring, scores)

    # ------------------------------------------------------------------
    # Serialisation — to / from dict
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the entire graph to a JSON-compatible dictionary."""
        with self._lock:
            return {
                "_schema_version": self._SCHEMA_VERSION,
                "graph_id": self.graph_id,
                "num_rings": self.num_rings,
                "ring_names": list(self.ring_names),
                "ring_descriptions": dict(self.ring_descriptions),
                "decay_schedule": self.decay_schedule.to_dict(),
                "novelty_trigger": self.novelty_trigger.to_dict(),
                "handoff_history": [h.to_dict() for h in self._handoff_history],
                "max_handoff_history": self.max_handoff_history,
                "metadata": dict(self.metadata),
            }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ObsidianRingGraph":
        """Reconstruct a graph from a dictionary produced by ``to_dict()``."""
        schema = d.get("_schema_version")
        if schema != cls._SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported ObsidianRingGraph schema version: {schema!r} "
                f"(expected {cls._SCHEMA_VERSION})"
            )
        required = {"num_rings", "ring_names", "decay_schedule", "novelty_trigger"}
        missing = required - d.keys()
        if missing:
            raise ValueError(f"ObsidianRingGraph dict missing keys: {missing}")

        decay = AsymmetricDecaySchedule.from_dict(d["decay_schedule"])
        trigger = NoveltyTrigger.from_dict(d["novelty_trigger"])

        graph = cls.__new__(cls)
        graph.num_rings = int(d["num_rings"])
        graph.graph_id = str(d.get("graph_id", uuid.uuid4()))
        graph.ring_names = [str(n) for n in d["ring_names"]]
        graph.ring_descriptions = dict(d.get("ring_descriptions") or {})
        graph.max_handoff_history = int(d.get("max_handoff_history", MAX_HANDOFF_HISTORY))
        graph.metadata = dict(d.get("metadata") or {})
        graph.decay_schedule = decay
        graph.novelty_trigger = trigger
        graph._lock = threading.RLock()

        raw_history = d.get("handoff_history") or []
        graph._handoff_history = [HandoffManifest.from_dict(h) for h in raw_history]

        return graph

    # ------------------------------------------------------------------
    # Disk I/O
    # ------------------------------------------------------------------

    def save(self, path: str | Path, *, indent: int = 2, atomic: bool = True) -> Path:
        """Serialise the graph to a JSON file.

        Parameters
        ----------
        path:
            Destination file path.  Parent directories are created automatically.
        indent:
            JSON indentation level.
        atomic:
            If ``True`` (default), write to a sibling ``.tmp`` file first and
            rename atomically, so a crash during write never leaves a corrupt file.

        Returns
        -------
        Path
            The resolved path of the written file.
        """
        path = Path(path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

        if atomic:
            tmp_path = path.with_suffix(path.suffix + ".tmp")
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, path)
        else:
            path.write_text(payload, encoding="utf-8")

        logger.info("ObsidianRingGraph saved → %s  (%d handoffs)", path, self.handoff_count)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ObsidianRingGraph":
        """Deserialise a graph from a JSON file produced by ``save()``.

        Parameters
        ----------
        path:
            Source file path.

        Returns
        -------
        ObsidianRingGraph
            Fully reconstructed graph.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        ValueError
            If the file is not valid JSON or has an incompatible schema.
        """
        path = Path(path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Graph file not found: {path}")

        raw = path.read_text(encoding="utf-8")
        try:
            d = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in graph file {path}: {exc}") from exc

        graph = cls.from_dict(d)
        logger.info(
            "ObsidianRingGraph loaded ← %s  (graph_id=%s, %d handoffs)",
            path, graph.graph_id, graph.handoff_count,
        )
        return graph

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset decay weights, novelty trigger, and hand-off history for a new request."""
        with self._lock:
            self.decay_schedule.reset()
            self.novelty_trigger.reset()
            self._handoff_history.clear()

    def summary(self) -> str:
        """Return a compact human-readable summary string."""
        weights = self.weights
        pairs = ", ".join(
            f"{name}={w:.4f}"
            for name, w in zip(self.ring_names, weights)
        )
        fired, scores = self.novelty_trigger.check_any()
        avg_novelty = sum(scores) / len(scores) if scores else 0.0
        return (
            f"ObsidianRingGraph(id={self.graph_id[:8]}…, "
            f"rings={self.num_rings}, "
            f"handoffs={self.handoff_count}, "
            f"weights=[{pairs}], "
            f"novelty_fired={fired}, "
            f"avg_novelty={avg_novelty:.4f})"
        )

    def __repr__(self) -> str:
        return self.summary()


# ---------------------------------------------------------------------------
# GAIAControlPlane
# ---------------------------------------------------------------------------


class GAIAControlPlane:
    """Top-level GAIA orchestrator — Python control plane for the Neural OS kernel.

    The control plane bridges the high-level GAIA routing logic with the
    lower-level ``moe2council`` inference stack.  It owns:

    * An ``ObsidianRingGraph`` that tracks decay weights, novelty, and history.
    * A snapshot-and-restore interface so that long-running sessions can be
      checkpointed to disk and resumed without losing graph state.
    * A ``route()`` entry-point that processes ``RegionalCache.handoffs()``
      transitions and updates the graph after each forward pass.

    The control plane does **not** hold references to PyTorch tensors, CUDA
    streams, or native extension objects; it operates exclusively on Python
    scalars and lists so that it remains importable without a GPU.

    Parameters
    ----------
    ring_graph:
        An already-constructed ``ObsidianRingGraph``.
    context_decay:
        EMA coefficient forwarded to ``NoveltyTrigger.update_context()``.
        Should match the ``context_decay`` used in ``CouncilMoEBlock``.
    checkpoint_dir:
        If provided, automatic checkpoints are saved here whenever ``route()``
        crosses a multiple of ``checkpoint_interval`` hand-offs.
    checkpoint_interval:
        Number of hand-offs between automatic checkpoints.
    """

    def __init__(
        self,
        ring_graph: ObsidianRingGraph,
        context_decay: float = 0.9,
        checkpoint_dir: Optional[str | Path] = None,
        checkpoint_interval: int = 256,
    ) -> None:
        if not isinstance(ring_graph, ObsidianRingGraph):
            raise TypeError("ring_graph must be an ObsidianRingGraph")
        if not 0.0 <= context_decay < 1.0:
            raise ValueError("context_decay must be in [0, 1)")
        if checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be a positive integer")

        self.graph = ring_graph
        self.context_decay = context_decay
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.checkpoint_interval = checkpoint_interval

        self._lock = threading.RLock()
        self._request_active = False
        self._last_checkpoint_count = 0

        logger.info(
            "GAIAControlPlane initialised: %d rings, graph_id=%s",
            ring_graph.num_rings,
            ring_graph.graph_id,
        )

    # ------------------------------------------------------------------
    # Request lifecycle
    # ------------------------------------------------------------------

    def begin_request(
        self,
        initial_context: Optional[Sequence[float]] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> None:
        """Prepare the control plane for a new inference request.

        Resets decay weights and the novelty trigger.  Optionally seeds the
        context anchor from a precomputed hidden-state mean.

        Parameters
        ----------
        initial_context:
            If provided, sets the novelty anchor immediately (useful when
            the prompt hidden states are known before the first forward pass).
        metadata:
            Key-value annotations merged into the graph metadata.
        """
        with self._lock:
            if self._request_active:
                raise RuntimeError(
                    "A request is already active on this GAIAControlPlane. "
                    "Call end_request() before beginning a new one."
                )
            self.graph.reset()
            if initial_context is not None:
                self.graph.novelty_trigger.set_anchor(initial_context)
            if metadata:
                self.graph.metadata.update({str(k): str(v) for k, v in metadata.items()})
            self._request_active = True
            logger.debug("GAIAControlPlane: request started (graph_id=%s)", self.graph.graph_id)

    def end_request(self) -> None:
        """Mark the current request as complete and optionally checkpoint."""
        with self._lock:
            self._request_active = False
            self._maybe_checkpoint()
            logger.debug(
                "GAIAControlPlane: request ended (%d handoffs total)",
                self.graph.handoff_count,
            )

    # ------------------------------------------------------------------
    # Core routing integration
    # ------------------------------------------------------------------

    def route(
        self,
        transitions: Sequence[Sequence[int]],
        region_probabilities: Sequence[float],
        hidden_context: Optional[Sequence[float]] = None,
        step_metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Process ``RegionalCache.handoffs()`` transitions after a forward pass.

        This is the primary integration point.  After each ``CouncilModel``
        forward/generate call, the caller should:

        1. Read ``regional_cache.handoffs()`` from the native C++ object.
        2. Read ``council_probabilities`` from the last ``CouncilRing.forward()``
           output (a plain Python list of floats).
        3. Optionally read the mean-pooled hidden state as a Python float list.
        4. Call ``control_plane.route(transitions, probabilities, hidden)``.

        Parameters
        ----------
        transitions:
            List of 4-element sequences from ``RegionalCache.handoffs()``.
            Each element is ``[token_position, source_ring, target_ring, page_index]``.
        region_probabilities:
            Council probability vector (length = ``num_rings``).
        hidden_context:
            Optional mean-pooled hidden state for novelty tracking.
        step_metadata:
            Annotations attached to every ``HandoffManifest`` created this step.

        Returns
        -------
        dict
            Routing report with keys:
            ``"active_ring"``, ``"weights"``, ``"novelty_fired"``,
            ``"novelty_scores"``, ``"new_handoffs"``, ``"total_handoffs"``.
        """
        with self._lock:
            if not self._request_active:
                raise RuntimeError(
                    "Call begin_request() before route()"
                )

            # 1. Update the novelty trigger with the current hidden context.
            if hidden_context is not None:
                self.graph.novelty_trigger.update_context(
                    hidden_context, decay=self.context_decay
                )

            # 2. Record each transition and step the ADDF.
            new_manifests: List[HandoffManifest] = []
            active_ring: int = RING_NONE

            for transition in transitions:
                _, _, target_ring, _ = (int(x) for x in transition)
                active_ring = target_ring

                # Novelty at the moment of this transition.
                _, novelty_score = self.graph.novelty_trigger.check(
                    min(target_ring, self.graph.num_rings - 1)
                )

                manifest = self.graph.record_transition(
                    transition=transition,
                    region_probabilities=region_probabilities,
                    novelty_score=novelty_score,
                    metadata=step_metadata,
                )
                new_manifests.append(manifest)

            # 3. ADDF step (once per route call, using the last active ring).
            # Dynamic adapter rings have telemetry IDs but no static ADDF slot.
            decay_ring = active_ring if active_ring < self.graph.num_rings else RING_NONE
            weights = self.graph.step_decay(decay_ring)

            # 4. Novelty check on the global context.
            novelty_fired, novelty_scores = self.graph.novelty_trigger.check_any()

            # 5. Auto-checkpoint if threshold crossed.
            self._maybe_checkpoint()

            report = {
                "active_ring": active_ring,
                "weights": weights,
                "novelty_fired": novelty_fired,
                "novelty_scores": novelty_scores,
                "new_handoffs": len(new_manifests),
                "total_handoffs": self.graph.handoff_count,
            }
            logger.debug("GAIAControlPlane.route: %s", report)
            return report

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def checkpoint(self, label: str = "") -> Optional[Path]:
        """Save a named checkpoint to ``checkpoint_dir``.

        Parameters
        ----------
        label:
            Optional suffix added to the filename.

        Returns
        -------
        Path or None
            The written file path, or ``None`` if ``checkpoint_dir`` is not set.
        """
        if self.checkpoint_dir is None:
            return None
        ts = int(time.time())
        name = f"gaia_graph_{ts}_{self.graph.graph_id[:8]}"
        if label:
            name = f"{name}_{label}"
        path = self.checkpoint_dir / f"{name}.json"
        return self.graph.save(path)

    def _maybe_checkpoint(self) -> None:
        """Auto-checkpoint if the hand-off count crossed a new interval multiple."""
        if self.checkpoint_dir is None:
            return
        count = self.graph.handoff_count
        interval = self.checkpoint_interval
        if count > 0 and (count // interval) > (self._last_checkpoint_count // interval):
            self._last_checkpoint_count = count
            try:
                self.checkpoint(label="auto")
            except Exception:
                logger.warning("Auto-checkpoint failed", exc_info=True)

    # ------------------------------------------------------------------
    # Snapshot restore
    # ------------------------------------------------------------------

    def save_snapshot(self, path: str | Path) -> Path:
        """Persist the full graph state to disk.

        Wraps ``ObsidianRingGraph.save()`` with control-plane metadata.
        """
        with self._lock:
            self.graph.metadata["control_plane_context_decay"] = str(self.context_decay)
            self.graph.metadata["control_plane_checkpoint_interval"] = str(
                self.checkpoint_interval
            )
        return self.graph.save(path)

    @classmethod
    def load_snapshot(
        cls,
        path: str | Path,
        checkpoint_dir: Optional[str | Path] = None,
    ) -> "GAIAControlPlane":
        """Restore a control plane from a previously saved snapshot.

        Parameters
        ----------
        path:
            Path to the JSON snapshot file.
        checkpoint_dir:
            Override the checkpoint directory (uses the snapshot's metadata
            value if not provided).

        Returns
        -------
        GAIAControlPlane
        """
        graph = ObsidianRingGraph.load(path)
        context_decay = float(graph.metadata.get("control_plane_context_decay", 0.9))
        checkpoint_interval = int(
            graph.metadata.get("control_plane_checkpoint_interval", 256)
        )
        return cls(
            ring_graph=graph,
            context_decay=context_decay,
            checkpoint_dir=checkpoint_dir,
            checkpoint_interval=checkpoint_interval,
        )

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"GAIAControlPlane(graph={self.graph.graph_id[:8]}…, "
            f"active={self._request_active}, "
            f"handoffs={self.graph.handoff_count})"
        )


# ===========================================================================
# SLAB-BACKED INTEGRATION — E2E wiring with the native StaticSlabAllocator
# ===========================================================================
#
# Design constraints (unchanged from the module docstring):
#   * Does NOT modify any .cu / .cpp / .h file.
#   * Calls the native extension only through the documented Python wrappers
#     exposed by  moe2council.native_slab.load_native().
#   * GPU tensor references are confined to SlabBackedGAIAControlPlane;
#     the base GAIAControlPlane and all JSON serialisation remain GPU-free.
#
# Integration points
# ------------------
# 1. ``SlabBackedGAIAControlPlane.__init__`` — instantiates the
#    ``StaticSlabAllocator`` with the 2 GB FP16 pool.
# 2. ``acquire_ring_slab(ring_id)`` — Dynamic Ring Genesis: when the
#    Predetermined Council detects intent similarity < 85 % it calls this
#    to bind a physical VRAM page and zero-copy FP16 tensor view.
# 3. ``evict_ring_slab(ring_id)`` — ADDF Eviction: when the decay schedule
#    drops a ring's weight below ``eviction_threshold`` this physically
#    frees the VRAM page via ``release_slab``.
# 4. ``route()`` override — after each ADDF step it checks every ring weight
#    and evicts rings that have crossed the threshold.


# ---------------------------------------------------------------------------
# Constants for the slab integration
# ---------------------------------------------------------------------------

#: Default ring-weight threshold below which ADDF eviction fires.
DEFAULT_EVICTION_THRESHOLD: Final[float] = 0.01

#: The decimal 2 GB FP16 pool contains 29 full 64 MiB pages.
#: 64 * 1024 * 1024 bytes = 33_554_432 fp16 elements per page.
DEFAULT_SLAB_PAGE_BYTES: Final[int] = 64 * 1024 * 1024

#: Intent-match threshold (0–1) below which a new Dynamic Ring is spawned.
#: 0.85 = 85 %.
INTENT_MATCH_THRESHOLD: Final[float] = 0.85


# ---------------------------------------------------------------------------
# SlabRegistry — bookkeeping for acquired VRAM pages
# ---------------------------------------------------------------------------


@dataclass
class _SlabEntry:
    """One ring's live VRAM slab lease.

    ``page_id`` is the integer index returned by ``acquire_slab``.
    ``tensor_view`` is the zero-copy FP16 view into the pool.
    Both expire after ``release_slab`` is called.
    """

    page_id: int
    tensor_view: Any  # torch.Tensor at runtime; kept as Any so the class is
    #                   importable without torch when CUDA is absent.


class SlabRegistry:
    """Thread-safe mapping from ring_id → SlabEntry.

    The registry does NOT own the native allocator; it only tracks which
    ring IDs have live page leases so that the control plane can release
    them deterministically.
    """

    def __init__(self) -> None:
        self._entries: Dict[int, _SlabEntry] = {}
        self._lock = threading.RLock()

    def register(self, ring_id: int, page_id: int, tensor_view: Any) -> None:
        with self._lock:
            if ring_id in self._entries:
                raise RuntimeError(
                    f"Ring {ring_id} already has a live slab lease (page_id="
                    f"{self._entries[ring_id].page_id}).  Evict it first."
                )
            self._entries[ring_id] = _SlabEntry(page_id=page_id, tensor_view=tensor_view)

    def get(self, ring_id: int) -> Optional[_SlabEntry]:
        with self._lock:
            return self._entries.get(ring_id)

    def pop(self, ring_id: int) -> Optional[_SlabEntry]:
        with self._lock:
            return self._entries.pop(ring_id, None)

    def live_ring_ids(self) -> List[int]:
        with self._lock:
            return list(self._entries.keys())

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __contains__(self, ring_id: int) -> bool:
        with self._lock:
            return ring_id in self._entries


# ---------------------------------------------------------------------------
# IntentMatcher — 85 % threshold Predetermined Council simulation
# ---------------------------------------------------------------------------


class IntentMatcher:
    """Cosine-similarity based intent classifier for the Predetermined Council.

    The Council maintains a list of *prototype embeddings* (one per known
    intent / routing region).  For each incoming query embedding it finds
    the best matching prototype.  If the best similarity is below
    ``match_threshold`` (default 0.85), the Council declares the intent
    "unknown" and triggers Dynamic Ring Genesis.

    Parameters
    ----------
    match_threshold:
        Similarity in [0, 1] below which a new ring is spawned.
    cache_size:
        Maximum number of exact query vectors cached per prototype set. Zero
        scores all prototypes on every lookup.
    """

    def __init__(self, match_threshold: float = INTENT_MATCH_THRESHOLD, *, cache_size: int = 256) -> None:
        if not 0.0 < match_threshold <= 1.0:
            raise ValueError("match_threshold must be in (0, 1]")
        if cache_size < 0:
            raise ValueError("cache_size must be nonnegative")
        self.match_threshold = match_threshold
        self._prototypes: Dict[int, np.ndarray] = {}
        self._subprototypes: Dict[int, np.ndarray] = {}
        self._ring_ids: tuple[int, ...] = ()
        self._matrix = np.empty((0, 0), dtype=np.float64)
        self._lock = threading.RLock()
        self._cached_match = lru_cache(maxsize=cache_size)(self._match_prototypes)
        self._cache_hits = self._cache_misses = 0

    # ------------------------------------------------------------------

    def _rebuild_catalog(self) -> None:
        self._ring_ids = tuple(ring for ring, vectors in self._subprototypes.items() for _ in vectors)
        if self._ring_ids:
            self._matrix = np.concatenate(list(self._subprototypes.values()), axis=0)
        else:
            self._matrix = np.empty((0, 0), dtype=np.float64)
        stats = self._cached_match.cache_info()
        self._cache_hits += stats.hits
        self._cache_misses += stats.misses
        self._cached_match.cache_clear()

    def _validate_embedding(self, vector: Sequence[float]) -> None:
        if not vector:
            raise ValueError("Use a nonempty finite intent embedding")
        if self._ring_ids and len(vector) != self._matrix.shape[1]:
            raise ValueError("Intent embedding dimension does not match the routing catalog")
        for x in vector:
            if not math.isfinite(x):
                raise ValueError("Use a nonempty finite intent embedding")

    def register_prototype(self, ring_id: int, embedding: Sequence[float]) -> None:
        """Register (or update) the prototype embedding for a ring."""
        self.register_prototypes(ring_id, [list(embedding)])

    def register_prototypes(self, ring_id, embeddings):
        """Keep distinct sub-centroids; matching takes the maximum per ring."""
        if not embeddings:
            raise ValueError("Use at least one intent prototype")
        with self._lock:
            vectors = []
            for values in embeddings:
                self._validate_embedding(values)
                vector = np.asarray(values, dtype=np.float64)
                if vector.ndim != 1 or vectors and vector.size != vectors[0].size:
                    raise ValueError("Intent prototype dimensions disagree")
                norm = float(np.linalg.norm(vector))
                if not math.isfinite(norm):
                    raise ValueError("Intent prototype norm must be finite")
                vectors.append(vector / norm if norm >= 1e-8 else np.zeros_like(vector))
            centroid = np.mean(vectors, axis=0)
            norm = float(np.linalg.norm(centroid))
            self._prototypes[ring_id] = centroid / norm if norm >= 1e-8 else np.zeros_like(centroid)
            self._subprototypes[ring_id] = np.array(vectors)
            self._rebuild_catalog()

    def remove_prototype(self, ring_id: int) -> None:
        """Remove an evicted ring and invalidate matches into its old catalog."""
        with self._lock:
            if self._prototypes.pop(ring_id, None) is not None:
                self._subprototypes.pop(ring_id, None)
                self._rebuild_catalog()

    def match(
        self, query: Sequence[float]
    ) -> Tuple[Optional[int], float]:
        """Return ``(best_ring_id, best_similarity)``.

        Returns ``(None, 0.0)`` when no prototypes are registered yet.
        If ``best_similarity < match_threshold`` the caller should spawn a
        new Dynamic Ring.
        """
        if isinstance(query, tuple):
            query_key = query
        elif isinstance(query, list):
            query_key = tuple(query)
        else:
            query_key = tuple(float(x) for x in query)

        with self._lock:
            return self._cached_match(query_key)

    def _match_prototypes(self, query: Sequence[float]) -> Tuple[Optional[int], float]:
        self._validate_embedding(query)
        if not self._ring_ids:
            return None, 0.0
        vector = np.asarray(query, dtype=np.float64)
        norm = float(np.linalg.norm(vector))
        if norm < 1e-8:
            return self._ring_ids[0], 0.0
        scores = self._matrix @ (vector / norm)
        best = int(scores.argmax())
        return self._ring_ids[best], max(-1.0, min(1.0, float(scores[best])))

    def prototype_snapshot(self) -> Dict[int, List[float]]:
        """Copy normalized prototypes for telemetry and state persistence."""
        with self._lock:
            return {ring: vector.tolist() for ring, vector in self._prototypes.items()}

    def subprototype_snapshot(self):
        with self._lock:
            return {ring: vectors.tolist() for ring, vectors in self._subprototypes.items()}

    def ranked_matches(self, query):
        with self._lock:
            self._validate_embedding(query)
            if not self._ring_ids:
                return []
            vector = np.asarray(query, dtype=np.float64)
            norm = float(np.linalg.norm(vector))
            scores = self._matrix @ (vector / norm) if norm >= 1e-8 else np.zeros(len(self._ring_ids))
            best = {}
            for ring, score in zip(self._ring_ids, scores):
                best[ring] = max(best.get(ring, -1.), max(-1., min(1., float(score))))
            return sorted(best.items(), key=lambda row: (-row[1], row[0]))

    def replace_prototypes(self, prototypes: Dict[int, Sequence[float]], subprototypes=None) -> None:
        """Atomically restore normalized prototype bits without renormalizing them."""
        prepared, dimensions = {}, set()
        for ring, values in prototypes.items():
            vector = np.asarray(values, dtype=np.float64).copy()
            if type(ring) is not int or not 0 <= ring < 2**31 or vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
                raise ValueError("Invalid normalized intent catalog")
            norm = float(np.linalg.norm(vector))
            if not math.isfinite(norm) or norm != 0 and abs(norm - 1) > 1e-6:
                raise ValueError("Intent catalog vectors must be normalized")
            prepared[ring] = vector
            dimensions.add(vector.size)
        if len(dimensions) > 1:
            raise ValueError("Intent catalog dimensions disagree")
        subprototypes = subprototypes if subprototypes is not None else {ring: [v.tolist()] for ring, v in prepared.items()}
        if set(subprototypes) != set(prepared):
            raise ValueError("Intent subprototype rings disagree")
        subprepared = {}
        for ring, values in subprototypes.items():
            vectors = np.asarray(values, dtype=np.float64).copy()
            if (vectors.ndim != 2 or vectors.shape[0] < 1 or vectors.shape[1] != prepared[ring].size
                    or not np.isfinite(vectors).all()):
                raise ValueError("Invalid intent subprototypes")
            norms = np.linalg.norm(vectors, axis=1)
            if np.any((norms != 0) & (np.abs(norms - 1) > 1e-6)):
                raise ValueError("Intent subprototypes must be normalized")
            subprepared[ring] = vectors
        with self._lock:
            self._prototypes = prepared
            self._subprototypes = subprepared
            self._rebuild_catalog()

    def prototype_count(self) -> int:
        with self._lock:
            return len(self._prototypes)

    def cache_stats(self) -> tuple[int, int, int]:
        """Return lifetime hits, lifetime misses, and current retained results."""
        with self._lock:
            stats = self._cached_match.cache_info()
            return self._cache_hits + stats.hits, self._cache_misses + stats.misses, stats.currsize


# ---------------------------------------------------------------------------
# SlabBackedGAIAControlPlane
# ---------------------------------------------------------------------------


class SlabBackedGAIAControlPlane(GAIAControlPlane):
    """``GAIAControlPlane`` with native VRAM slab allocation wired in.

    This subclass extends ``GAIAControlPlane`` with three CUDA-side concerns:

    1. **Pool allocation** — a ``StaticSlabAllocator`` is constructed on
       ``__init__``, pre-allocating the 2 GB FP16 pool.

    2. **Dynamic Ring Genesis** — ``acquire_ring_slab(ring_id)`` binds a
       physical VRAM page to a new Dynamic Ring when the Predetermined
       Council's intent matcher fires below the 85 % threshold.

    3. **ADDF Eviction** — after each ``route()`` ADDF step, rings whose
       normalised weight has dropped below ``eviction_threshold`` are
       physically evicted via ``release_slab``.

    GPU-free fallback
    -----------------
    When CUDA is unavailable (e.g. in pure-Python CI), pass
    ``slab_allocator=None`` to disable all VRAM operations.  Routing and
    JSON serialisation remain fully functional.

    Parameters
    ----------
    ring_graph:
        Existing ``ObsidianRingGraph``.
    slab_allocator:
        A ``StaticSlabAllocator`` returned by
        ``moe2council.native_slab.load_native().StaticSlabAllocator(page_bytes=…)``.
        Pass ``None`` to run in CPU-only mode (all slab calls are no-ops).
    eviction_threshold:
        ADDF weight below which a ring's slab is released.
    intent_matcher:
        Optional ``IntentMatcher`` for the Predetermined Council.  If not
        provided, intent routing is entirely managed by the caller.
    context_decay, checkpoint_dir, checkpoint_interval:
        Forwarded to ``GAIAControlPlane.__init__``.
    """

    def __init__(
        self,
        ring_graph: ObsidianRingGraph,
        slab_allocator: Any = None,          # StaticSlabAllocator | None
        eviction_threshold: float = DEFAULT_EVICTION_THRESHOLD,
        intent_matcher: Optional[IntentMatcher] = None,
        context_decay: float = 0.9,
        checkpoint_dir: Optional[str | Path] = None,
        checkpoint_interval: int = 256,
    ) -> None:
        super().__init__(
            ring_graph=ring_graph,
            context_decay=context_decay,
            checkpoint_dir=checkpoint_dir,
            checkpoint_interval=checkpoint_interval,
        )

        if eviction_threshold < 0.0 or not math.isfinite(eviction_threshold):
            raise ValueError("eviction_threshold must be a finite non-negative float")

        self._allocator = slab_allocator   # None → CPU-only mode
        self.eviction_threshold = eviction_threshold
        self.intent_matcher = intent_matcher or IntentMatcher()
        self._slab_registry = SlabRegistry()

        # Assign next available ring_id counter for Dynamic Ring Genesis.
        # Starts above the static ring count so IDs never collide.
        self._next_dynamic_ring_id: int = ring_graph.num_rings
        self._dynamic_ring_lock = threading.RLock()

        # Statistics (read-only from tests).
        self.slab_acquires: int = 0
        self.slab_evictions: int = 0

        logger.info(
            "SlabBackedGAIAControlPlane ready: allocator=%s, "
            "eviction_threshold=%.4f, pool_bytes=%s",
            "CUDA" if slab_allocator else "CPU-only",
            eviction_threshold,
            getattr(slab_allocator, "pool_bytes", "N/A"),
        )

    # ------------------------------------------------------------------
    # Dynamic Ring Genesis
    # ------------------------------------------------------------------

    def acquire_ring_slab(self, ring_id: int) -> Optional[Tuple[int, Any]]:
        """Bind a VRAM page to *ring_id*.

        Called by the Predetermined Council when intent similarity < 85 %.

        Parameters
        ----------
        ring_id:
            Logical ring identifier.  Must be non-negative and not currently
            holding a live slab lease.

        Returns
        -------
        (page_id, tensor_view) or None
            In CPU-only mode returns ``None``.  Otherwise returns the
            ``(int, torch.Tensor)`` tuple from ``StaticSlabAllocator.acquire_slab``.

        Raises
        ------
        RuntimeError
            If the pool is exhausted or the ring already holds a lease.
        """
        if self._allocator is None:
            logger.debug(
                "acquire_ring_slab(ring_id=%d): CPU-only mode — no VRAM allocation.", ring_id
            )
            return None

        # Check existing registration fast before acquiring physical slab
        if ring_id in self._slab_registry:
            raise RuntimeError(f"Ring {ring_id} already has a live slab lease")

        # Acquire slab from native allocator without holding _dynamic_ring_lock
        page_id, tensor_view = self._allocator.acquire_slab(ring_id)
        try:
            with self._dynamic_ring_lock:
                if ring_id in self._slab_registry:
                    raise RuntimeError(f"Ring {ring_id} already has a live slab lease")
                self._slab_registry.register(ring_id, page_id, tensor_view)
                self.slab_acquires += 1
        except Exception:
            self._allocator.release_slab(page_id)
            raise

        if logger.isEnabledFor(logging.INFO):
            logger.info(
                "Dynamic Ring Genesis: ring_id=%d → page_id=%d  (numel=%d, dtype=fp16)",
                ring_id, page_id, tensor_view.numel(),
            )
        return page_id, tensor_view

    # ------------------------------------------------------------------
    # ADDF Eviction
    # ------------------------------------------------------------------

    def evict_ring_slab(self, ring_id: int) -> bool:
        """Physically release the VRAM slab owned by *ring_id*.

        Parameters
        ----------
        ring_id:
            Ring whose page lease to release.

        Returns
        -------
        bool
            ``True`` if a slab was released; ``False`` if the ring had no
            live lease (CPU-only mode or ring was never allocated).
        """
        with self._dynamic_ring_lock:
            entry = self._slab_registry.get(ring_id)
            if entry is None:
                return False
            self._slab_registry.pop(ring_id)
            self.intent_matcher.remove_prototype(ring_id)
            self.slab_evictions += 1

        # Release physical slab in allocator outside _dynamic_ring_lock
        if self._allocator is not None:
            self._allocator.release_slab(entry.page_id)

        if logger.isEnabledFor(logging.INFO):
            logger.info(
                "ADDF Eviction: ring_id=%d  page_id=%d released.", ring_id, entry.page_id
            )
        return True

    def _evict_zero_score_rings(self, weights: List[float]) -> None:
        """Evict all rings whose ADDF weight has dropped to or below the threshold.

        Called internally after each ADDF step inside ``route()``.
        """
        for ring_id, w in enumerate(weights):
            if w <= self.eviction_threshold and ring_id in self._slab_registry:
                logger.debug(
                    "ADDF weight %.6f <= threshold %.6f for ring %d — triggering eviction.",
                    w, self.eviction_threshold, ring_id,
                )
                self.evict_ring_slab(ring_id)

    # ------------------------------------------------------------------
    # Predetermined Council — intent routing
    # ------------------------------------------------------------------

    def route_intent(
        self,
        query_embedding: Sequence[float],
        *,
        intent_label: Optional[str] = None,
    ) -> Tuple[int, float, bool]:
        """Route an intent query through the Predetermined Council.

        Compares *query_embedding* against the active ring prototypes.
        If the best cosine similarity is below 85 %, spawns a new Dynamic
        Ring and allocates a VRAM slab for it.

        Parameters
        ----------
        query_embedding:
            Float vector representing the intent (e.g. mean-pooled hidden
            state from the prompt encoder).
        intent_label:
            Optional human-readable label attached to the new ring.

        Returns
        -------
        (ring_id, similarity, is_new_ring)
            ``is_new_ring`` is ``True`` when a Dynamic Ring was spawned.
        """
        # Fast path for sustained serving: check IntentMatcher without acquiring _dynamic_ring_lock
        best_ring, best_sim = self.intent_matcher.match(query_embedding)
        if best_ring is not None and best_sim >= self.intent_matcher.match_threshold:
            return best_ring, best_sim, False

        with self._dynamic_ring_lock:
            # Re-check under lock in case another thread already admitted this intent
            best_ring, best_sim = self.intent_matcher.match(query_embedding)
            if best_ring is None or best_sim < self.intent_matcher.match_threshold:
                new_ring_id = self._next_dynamic_ring_id
                if new_ring_id >= 2**31:
                    raise BufferError("The signed 32-bit ring ID space is exhausted")
                self.acquire_ring_slab(new_ring_id)
                self.intent_matcher.register_prototype(new_ring_id, query_embedding)
                self._next_dynamic_ring_id += 1
                if logger.isEnabledFor(logging.INFO):
                    logger.info("Dynamic Ring Genesis: ring_id=%d intent=%r", new_ring_id, intent_label)
                return new_ring_id, best_sim, True

        logger.debug(
            "Intent matched ring_id=%d (sim=%.4f >= %.4f).",
            best_ring, best_sim, self.intent_matcher.match_threshold,
        )
        return best_ring, best_sim, False

    # ------------------------------------------------------------------
    # route() — ADDF + eviction
    # ------------------------------------------------------------------

    def route(
        self,
        transitions: Sequence[Sequence[int]],
        region_probabilities: Sequence[float],
        hidden_context: Optional[Sequence[float]] = None,
        step_metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Extend base ``route()`` with post-step ADDF eviction.

        After every ADDF step, rings whose weight has fallen below
        ``eviction_threshold`` have their VRAM slab physically released.

        Returns
        -------
        dict
            Base routing report extended with:
            * ``"evicted_rings"`` — list of ring IDs evicted this step.
            * ``"live_slab_count"`` — number of rings with active VRAM leases.
        """
        # Delegate to the base implementation (which also calls step_decay).
        report = super().route(
            transitions=transitions,
            region_probabilities=region_probabilities,
            hidden_context=hidden_context,
            step_metadata=step_metadata,
        )

        # Evict rings whose ADDF weight has decayed below threshold.
        weights = report["weights"]
        evicted: List[int] = []
        for ring_id, w in enumerate(weights):
            if w <= self.eviction_threshold and ring_id in self._slab_registry:
                if self.evict_ring_slab(ring_id):
                    evicted.append(ring_id)

        # Also evict dynamically allocated rings beyond the base ring count.
        dynamic_ids = [
            rid for rid in self._slab_registry.live_ring_ids()
            if rid >= self.graph.num_rings
        ]
        for ring_id in dynamic_ids:
            # Weight for dynamic rings is not tracked by the ADDF (which only
            # covers the static ring_count), so they persist until explicit
            # eviction or end-of-request.
            pass  # Lifetime managed by evict_ring_slab / end_request.

        report["evicted_rings"] = evicted
        report["live_slab_count"] = len(self._slab_registry)
        return report

    # ------------------------------------------------------------------
    # Request lifecycle extensions
    # ------------------------------------------------------------------

    def end_request(self) -> None:
        """Mark request complete, evict all dynamic ring slabs, and checkpoint."""
        # Evict all dynamic rings (IDs >= num_rings) at request boundary.
        with self._dynamic_ring_lock:
            dynamic_ids = [
                rid for rid in self._slab_registry.live_ring_ids()
                if rid >= self.graph.num_rings
            ]
            for ring_id in dynamic_ids:
                self.evict_ring_slab(ring_id)

        super().end_request()

    # ------------------------------------------------------------------
    # Slab accessor (for NREM hot-patch)
    # ------------------------------------------------------------------

    def slab_entry(self, ring_id: int) -> Optional[_SlabEntry]:
        """Return the live ``_SlabEntry`` for *ring_id*, or ``None``."""
        return self._slab_registry.get(ring_id)

    @property
    def allocator(self) -> Any:
        """The underlying ``StaticSlabAllocator`` (may be ``None`` in CPU mode)."""
        return self._allocator

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"SlabBackedGAIAControlPlane(graph={self.graph.graph_id[:8]}…, "
            f"active={self._request_active}, "
            f"handoffs={self.graph.handoff_count}, "
            f"live_slabs={len(self._slab_registry)}, "
            f"acquires={self.slab_acquires}, "
            f"evictions={self.slab_evictions})"
        )
