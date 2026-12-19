"""Prompt-scoped selection and bounded residency for pinned expert sheets."""

from dataclasses import dataclass
import math

from .expert_sheet import SheetSlicePlan
from .modular_ring import ActiveRing


@dataclass
class CachedRingEntry:
    ring: ActiveRing
    decay_score: float
    hits: int
    last_step: int


class DecayedRingCache:
    """Use and close on the ring's owning stream, between generation sessions."""

    def __init__(self, sheet, *, device="cuda", max_resident_rings=3, init_score=1.,
                 fixed_slots=(), decay_gamma=.85, hit_boost=1., max_score=5., min_alive_score=.15):
        if type(max_resident_rings) is not int or max_resident_rings < 1:
            raise ValueError("Ring cache capacity must be positive")
        if not (0 <= decay_gamma <= 1 and 0 <= min_alive_score <= init_score <= max_score and init_score > 0
                and hit_boost >= 0 and math.isfinite(max_score) and math.isfinite(hit_boost)):
            raise ValueError("Invalid ring decay parameters")
        self.sheet, self.device = sheet, device
        self.max_resident_rings = max_resident_rings
        self.init_score, self.decay_gamma, self.hit_boost = init_score, decay_gamma, hit_boost
        self.max_score, self.min_alive_score = max_score, min_alive_score
        # Captured kernels may outlive a logical cache entry. Reserve one
        # permanent DMA destination per supported width in that mode.
        self.fixed = {k: ActiveRing(sheet, slots=k, device=device) for k in fixed_slots}
        self.entries = {}
        self.stats = dict(hits=0, misses=0, evictions=0, decayed_reaps=0)
        self.step = 0
        self.active_key = None
        self._kernel = None

    def _plans(self, plan_spec):
        kind, selection = plan_spec
        if kind == "columns":
            key = kind, tuple(selection)
            plans = tuple(SheetSlicePlan.column(self.sheet.spec, expert) for expert in key[1])
            if not plans:
                return key, plans
        elif kind == "stitched":
            # Public selection is layer-major. A slice plan describes one slot.
            key = kind, tuple(tuple(row) for row in selection)
            if len(key[1]) != self.sheet.spec.layers or not key[1] or len({len(row) for row in key[1]}) != 1:
                raise ValueError("Select an equal number of slots in every layer")
            plans = tuple(SheetSlicePlan.stitched(self.sheet.spec, slot) for slot in zip(*key[1]))
        else:
            raise ValueError("Use columns or stitched ring selection")
        if not plans:
            raise ValueError("Select at least one stitched slot")
        if any(len(set(row)) != len(row) for row in zip(*(plan.selection for plan in plans))):
            raise ValueError("Select distinct experts in each layer")
        return key, plans

    def _remove(self, key):
        entry = self.entries[key]
        self._kernel.release_modular_ring(entry.ring)
        if not self.fixed:
            entry.ring.close()
        del self.entries[key]
        if key == self.active_key:
            self.active_key = None

    def _tick_decay(self, active_key):
        self.step += 1
        for key, entry in tuple(self.entries.items()):
            entry.decay_score *= self.decay_gamma
            if key == active_key:
                entry.decay_score = min(self.max_score, entry.decay_score + self.hit_boost)
                entry.hits += 1
                entry.last_step = self.step
            elif entry.decay_score < self.min_alive_score:
                self._remove(key)
                self.stats["decayed_reaps"] += 1

    def attach_for_prompt(self, kernel, plan_spec):
        key, plans = self._plans(plan_spec)
        if self.fixed and plans and len(plans) not in self.fixed:
            raise ValueError("Unsupported fixed ring width")
        if self._kernel is not None and self._kernel is not kernel:
            raise ValueError("Use one kernel per ring cache")
        if kernel.cache.get_seq_length():
            raise RuntimeError("Reset the previous prompt before selecting a ring")
        self._kernel = kernel
        self._tick_decay(key)
        if not plans:
            if self.active_key is not None:
                kernel.detach_modular_ring()
                self.active_key = None
            return None
        if key in self.entries:
            self.stats["hits"] += 1
            ring = self.entries[key].ring
            ring.materialize_ring(plans)
            if key != self.active_key:
                kernel.attach_modular_ring(ring)
        else:
            ring = self.fixed.get(len(plans))
            if ring is not None:
                for previous, entry in tuple(self.entries.items()):
                    if entry.ring is ring:
                        self._remove(previous)
                        self.stats["evictions"] += 1
            if len(self.entries) >= self.max_resident_rings:
                victim = min(self.entries, key=lambda k: (self.entries[k].decay_score, self.entries[k].last_step))
                self._remove(victim)
                self.stats["evictions"] += 1
            if ring is None:
                ring = ActiveRing(self.sheet, slots=len(plans), device=self.device)
            try:
                ring.materialize_ring(plans)
                kernel.attach_modular_ring(ring)
            except BaseException:
                if not self.fixed:
                    ring.close()
                raise
            self.entries[key] = CachedRingEntry(ring, self.init_score, 1, self.step)
            self.stats["misses"] += 1
        self.active_key = key
        return ring

    def snapshot_counters(self):
        return dict(self.stats)

    def close_all(self):
        for key in tuple(self.entries):
            self._remove(key)
        for ring in self.fixed.values():
            ring.close()
        self._kernel = None
