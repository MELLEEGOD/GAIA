"""tests/test_e2e_integration.py — End-to-End integration tests.

Simulates the Predetermined Council receiving conversational intents and
exercises the full GAIA pipeline:

  intent embedding → IntentMatcher (85 % threshold) → Dynamic Ring Genesis
                   → acquire_slab() → route() ADDF → evict_ring_slab()
                   → NREM hot-patch via make_hot_patch_task()

All tests run **without** real CUDA.  A ``FakeAllocator`` mirrors the
``StaticSlabAllocator`` contract from ``csrc/bindings.cpp`` deterministically.
Real-CUDA paths are gated behind ``MOE2COUNCIL_TEST_NATIVE=1`` and
``torch.cuda.is_available()``.
"""

from __future__ import annotations

import math
import os
import threading
import time
from typing import Any, List, Tuple
from unittest.mock import MagicMock

import pytest

from core.neural_os_control import (
    DEFAULT_EVICTION_THRESHOLD,
    DEFAULT_SLAB_PAGE_BYTES,
    INTENT_MATCH_THRESHOLD,
    IntentMatcher,
    ObsidianRingGraph,
    SlabBackedGAIAControlPlane,
    _SlabEntry,
)
from core.wake_sleep import NREMKnowledgeSeedingWorker, make_hot_patch_task

# ---------------------------------------------------------------------------
# FakeAllocator — deterministic CPU-only stand-in for StaticSlabAllocator
# ---------------------------------------------------------------------------


class FakeAllocator:
    """CPU-side fake that mirrors the ``StaticSlabAllocator`` bindings contract.

    * ``acquire_slab(ring_id)`` → ``(page_id, mock_tensor_view)``
    * ``release_slab(page_id)`` — asserts page was acquired
    * ``atomic_hot_patch_slab(page_id, staging, copy_bytes=None)`` — records call
      and returns immediately (simulating async CUDA queue behaviour)
    """

    _PAGE_BYTES = 64 * 1024 * 1024  # 64 MB per page (32 concurrent rings in 2 GB pool)

    def __init__(self) -> None:
        self._next_page: int = 0
        self._free: List[int] = []
        self._owners: dict[int, int] = {}  # page_id → ring_id
        self._page_views: dict[int, MagicMock] = {}

        # Inspection lists (checked by tests)
        self.acquire_calls: List[Tuple[int, int]] = []   # (ring_id, page_id)
        self.release_calls: List[int] = []               # page_ids
        self.patch_calls: List[Tuple[int, Any]] = []     # (page_id, staging)

        self._lock = threading.Lock()

    # --- Pool metadata (mirrors StaticSlabAllocator attributes) -----------

    @property
    def pool_bytes(self) -> int:
        return self._PAGE_BYTES * 32  # 2 GB pool (32 × 64 MB pages)

    @property
    def page_bytes(self) -> int:
        return self._PAGE_BYTES

    @property
    def page_count(self) -> int:
        return 32

    # --- Core API ---------------------------------------------------------

    def acquire_slab(self, ring_id: int) -> Tuple[int, MagicMock]:
        with self._lock:
            if self._free:
                page_id = self._free.pop(0)
            else:
                page_id = self._next_page
                self._next_page += 1
            self._owners[page_id] = ring_id
            self.acquire_calls.append((ring_id, page_id))

            # Build a mock tensor view that satisfies the NREM code paths.
            view = MagicMock(name=f"slab_view[page={page_id}]")
            view.numel.return_value = self._PAGE_BYTES // 2  # fp16 element count
            view.device = "cuda:0"
            self._page_views[page_id] = view
            return page_id, view

    def release_slab(self, page_id: int) -> None:
        with self._lock:
            if page_id not in self._owners:
                raise AssertionError(
                    f"FakeAllocator.release_slab: page {page_id} was not acquired"
                )
            del self._owners[page_id]
            self._free.append(page_id)
            self.release_calls.append(page_id)

    def atomic_hot_patch_slab(
        self,
        page_id: int,
        staging: Any,
        copy_bytes: int | None = None,
        expected_ring_id: int | None = None,
    ) -> None:
        """Record the call and return immediately (non-blocking, like CUDA queue)."""
        with self._lock:
            if expected_ring_id is not None and self._owners.get(page_id) != expected_ring_id:
                raise ValueError("Slab page is no longer owned by the patch target ring")
            self.patch_calls.append((page_id, staging))


# ---------------------------------------------------------------------------
# Shared intent vectors
# ---------------------------------------------------------------------------

# 4 orthogonal unit vectors → pairwise cosine similarity = 0.0 (< 85 %)
# 5th intent is very close to the 1st → cosine similarity ≈ 0.9995 (≥ 85 %)
INTENTS: List[Tuple[str, List[float]]] = [
    ("factual_query",    [1.0, 0.0, 0.0, 0.0]),
    ("creative_writing", [0.0, 1.0, 0.0, 0.0]),
    ("code_generation",  [0.0, 0.0, 1.0, 0.0]),
    ("emotional_support",[0.0, 0.0, 0.0, 1.0]),
    # ~2° offset from factual_query — well above 85 % threshold
    ("factual_query_2",  [0.9995, 0.0316, 0.0, 0.0]),
]


# ---------------------------------------------------------------------------
# Helper: build a fresh plane with a fake allocator
# ---------------------------------------------------------------------------


def _make_plane(
    num_rings: int = 3,
    eviction_threshold: float = DEFAULT_EVICTION_THRESHOLD,
) -> Tuple[SlabBackedGAIAControlPlane, FakeAllocator]:
    graph = ObsidianRingGraph(num_rings=num_rings)
    allocator = FakeAllocator()
    plane = SlabBackedGAIAControlPlane(
        ring_graph=graph,
        slab_allocator=allocator,
        eviction_threshold=eviction_threshold,
    )
    return plane, allocator


# ===========================================================================
# TestIntentMatcherRouting — 85 % threshold rule
# ===========================================================================


class TestIntentMatcherRouting:
    """Verify that the IntentMatcher correctly routes/spawns rings."""

    @pytest.mark.parametrize("cache_size", [0, 256])
    def test_repeated_intent_rechecks_changed_prototypes(self, cache_size: int) -> None:
        matcher = IntentMatcher(cache_size=cache_size)
        query = [1.0, 0.0]
        assert matcher.match(query) == (None, 0.0)
        matcher.register_prototype(7, query)
        assert matcher.match(query) == matcher.match(tuple(query)) == (7, 1.0)
        matcher.register_prototype(8, [2.0, 0.0])
        assert matcher.match(query) == (7, 1.0)
        matcher.register_prototype(7, [0.0, 1.0])
        assert matcher.match(query) == (8, 1.0)

    def test_evicted_intent_cannot_route_to_recycled_page(self) -> None:
        plane, _ = _make_plane()
        retired, _, _ = plane.route_intent(INTENTS[0][1])
        assert plane.route_intent(INTENTS[0][1])[0] == retired
        assert plane.evict_ring_slab(retired)
        assert plane.intent_matcher.prototype_count() == 0
        current, _, is_new = plane.route_intent(INTENTS[0][1])
        assert is_new and current != retired
        assert plane.intent_matcher.prototype_count() == 1

    def test_four_orthogonal_intents_spawn_four_new_rings(self) -> None:
        """Each orthogonal intent should trigger Dynamic Ring Genesis."""
        plane, allocator = _make_plane()
        spawned_rings = []

        for label, emb in INTENTS[:4]:
            ring_id, sim, is_new = plane.route_intent(emb, intent_label=label)
            if is_new:
                spawned_rings.append(ring_id)

        assert len(spawned_rings) == 4, (
            f"Expected 4 new rings for 4 orthogonal intents; got {len(spawned_rings)}"
        )
        assert len(allocator.acquire_calls) == 4, (
            f"Expected 4 slab acquisitions; got {len(allocator.acquire_calls)}"
        )

    def test_fifth_similar_intent_reuses_existing_ring(self) -> None:
        """5th intent (≈ factual_query) must match and NOT spawn a new ring."""
        plane, allocator = _make_plane()

        # Establish 4 rings.
        ring_ids: List[int] = []
        for label, emb in INTENTS[:4]:
            ring_id, _, _ = plane.route_intent(emb, intent_label=label)
            ring_ids.append(ring_id)

        # 5th intent is very close to the 1st.
        ring_id5, sim5, is_new5 = plane.route_intent(INTENTS[4][1])

        assert not is_new5, (
            f"5th intent (sim={sim5:.4f}) should reuse an existing ring, "
            "but is_new_ring=True"
        )
        assert sim5 >= INTENT_MATCH_THRESHOLD, (
            f"Expected similarity >= {INTENT_MATCH_THRESHOLD}, got {sim5:.4f}"
        )
        assert ring_id5 == ring_ids[0], (
            f"5th intent should match factual_query ring (id={ring_ids[0]}), "
            f"got ring_id={ring_id5}"
        )
        # No additional slab should have been allocated.
        assert len(allocator.acquire_calls) == 4, (
            f"Expected 4 slab acquisitions total; got {len(allocator.acquire_calls)}"
        )

    def test_acquire_slab_returns_valid_page_and_view(self) -> None:
        """Dynamic Ring Genesis must register a _SlabEntry with page_id and tensor."""
        plane, allocator = _make_plane()
        ring_id, _, is_new = plane.route_intent(INTENTS[0][1])
        assert is_new

        entry = plane.slab_entry(ring_id)
        assert entry is not None, "slab_entry() returned None after acquire"
        assert isinstance(entry, _SlabEntry)
        assert entry.page_id >= 0
        # _SlabEntry has page_id and tensor_view; ring_id is tracked by the registry key
        assert entry.tensor_view is not None

    def test_duplicate_intent_does_not_double_allocate(self) -> None:
        """Routing the same embedding twice should reuse the ring on the 2nd call."""
        plane, allocator = _make_plane()
        emb = INTENTS[0][1]

        _, _, is_new_1st = plane.route_intent(emb, intent_label="first")
        _, _, is_new_2nd = plane.route_intent(emb, intent_label="second")

        assert is_new_1st is True
        assert is_new_2nd is False
        assert len(allocator.acquire_calls) == 1


# ===========================================================================
# TestSlabLifecycle — acquire / evict mechanics
# ===========================================================================


class TestSlabLifecycle:
    def test_manual_acquire_and_evict(self) -> None:
        """acquire_ring_slab / evict_ring_slab must call allocator correctly."""
        plane, allocator = _make_plane()

        result = plane.acquire_ring_slab(0)
        assert result is not None
        page_id, _view = result
        assert len(allocator.acquire_calls) == 1
        assert allocator.acquire_calls[0] == (0, page_id)

        evicted = plane.evict_ring_slab(0)
        assert evicted is True
        assert len(allocator.release_calls) == 1
        assert allocator.release_calls[0] == page_id

    def test_evict_nonexistent_ring_returns_false(self) -> None:
        plane, allocator = _make_plane()
        result = plane.evict_ring_slab(999)
        assert result is False
        assert len(allocator.release_calls) == 0

    def test_double_evict_returns_false_second_time(self) -> None:
        plane, allocator = _make_plane()
        plane.acquire_ring_slab(1)
        assert plane.evict_ring_slab(1) is True
        assert plane.evict_ring_slab(1) is False   # already gone

    def test_slab_acquires_counter_increments(self) -> None:
        plane, allocator = _make_plane()
        plane.acquire_ring_slab(0)
        plane.acquire_ring_slab(1)
        assert plane.slab_acquires == 2

    def test_slab_evictions_counter_increments(self) -> None:
        plane, allocator = _make_plane()
        plane.acquire_ring_slab(0)
        plane.evict_ring_slab(0)
        assert plane.slab_evictions == 1

    def test_end_request_evicts_all_dynamic_slabs(self) -> None:
        """Dynamic rings (id >= num_rings) must be released on end_request()."""
        plane, allocator = _make_plane(num_rings=3)

        # Register 3 dynamic rings via intent routing.
        for label, emb in INTENTS[:3]:
            plane.route_intent(emb, intent_label=label)

        assert len(allocator.acquire_calls) == 3

        plane.begin_request()
        plane.end_request()

        # All dynamic slabs must be released.
        assert len(allocator.release_calls) == 3, (
            f"Expected 3 releases after end_request(); got {len(allocator.release_calls)}"
        )


# ===========================================================================
# TestADDFEviction — decay-triggered VRAM release
# ===========================================================================


class TestADDFEviction:
    def test_low_weight_ring_triggers_release_slab(self) -> None:
        """Ring whose ADDF weight falls below eviction_threshold triggers release."""
        plane, allocator = _make_plane(num_rings=3, eviction_threshold=0.5)

        # Manually assign slab to ring 0.
        plane.acquire_ring_slab(0)
        assert len(allocator.acquire_calls) == 1

        # Inject weights: ring 0 is below threshold (0.1 < 0.5).
        plane.graph.decay_schedule.inject([0.1, 0.6, 0.3])

        plane.begin_request()
        report = plane.route(
            transitions=[[0, 0, 1, 0]],
            region_probabilities=[0.4, 0.4, 0.2],
        )
        plane.end_request()

        evicted = report.get("evicted_rings", [])
        assert 0 in evicted or plane.slab_evictions >= 1, (
            f"Expected ring 0 to be evicted (weight=0.1 < 0.5); "
            f"evicted_rings={evicted}, slab_evictions={plane.slab_evictions}"
        )
        assert len(allocator.release_calls) >= 1

    def test_high_weight_ring_not_evicted(self) -> None:
        """Ring with weight above threshold must keep its slab."""
        plane, allocator = _make_plane(num_rings=3, eviction_threshold=0.05)

        plane.acquire_ring_slab(1)
        # Ring 1 weight = 0.6 — well above 0.05.
        plane.graph.decay_schedule.inject([0.2, 0.6, 0.2])

        plane.begin_request()
        report = plane.route(
            transitions=[[0, 1, 2, 0]],
            region_probabilities=[0.3, 0.5, 0.2],
        )
        plane.end_request()

        evicted = report.get("evicted_rings", [])
        assert 1 not in evicted, f"Ring 1 should NOT have been evicted; got {evicted}"
        assert len(allocator.release_calls) == 0

    def test_route_report_contains_evicted_rings_key(self) -> None:
        plane, allocator = _make_plane(num_rings=3)
        plane.begin_request()
        report = plane.route(
            transitions=[[0, 0, 1, 0]],
            region_probabilities=[0.33, 0.34, 0.33],
        )
        plane.end_request()
        assert "evicted_rings" in report
        assert "live_slab_count" in report


# ===========================================================================
# TestNREMHotPatch — make_hot_patch_task + NREMKnowledgeSeedingWorker
# ===========================================================================


class TestNREMHotPatch:
    def test_make_hot_patch_task_records_correct_page_id(self) -> None:
        """make_hot_patch_task should call allocator with the correct page_id."""
        plane, allocator = _make_plane()

        ring_id, _, _ = plane.route_intent(INTENTS[0][1], intent_label="factual")
        entry = plane.slab_entry(ring_id)
        assert entry is not None

        lora_delta = [0.05] * 64
        task = make_hot_patch_task(plane, ring_id, lora_delta, label="test_patch")

        with NREMKnowledgeSeedingWorker(name="patch_worker") as worker:
            worker.submit_and_wait(task, timeout=5.0)

        assert len(allocator.patch_calls) == 1, (
            f"Expected 1 patch call; got {len(allocator.patch_calls)}"
        )
        called_page_id, _staging = allocator.patch_calls[0]
        assert called_page_id == entry.page_id, (
            f"patch called with page_id={called_page_id}, expected {entry.page_id}"
        )

    def test_hot_patch_skipped_when_no_slab_entry(self) -> None:
        """make_hot_patch_task must silently skip when ring has no live slab."""
        plane, allocator = _make_plane()

        # ring_id=999 was never acquired — slab_entry returns None.
        task = make_hot_patch_task(plane, 999, [0.1, 0.2, 0.3])

        with NREMKnowledgeSeedingWorker(name="skip_worker") as worker:
            worker.submit_and_wait(task, timeout=5.0)

        assert len(allocator.patch_calls) == 0

    def test_hot_patch_skipped_when_allocator_is_none(self) -> None:
        """When slab_allocator=None (CPU mode) the task must be a no-op."""
        graph = ObsidianRingGraph(num_rings=3)
        plane = SlabBackedGAIAControlPlane(ring_graph=graph, slab_allocator=None)

        # Inject a fake entry directly so slab_entry() returns something.
        # (In CPU mode acquire_ring_slab is a no-op, so we do it via dict access.)
        # In CPU mode, route_intent still spawns a ring but stores no entry.
        ring_id, _, _ = plane.route_intent(INTENTS[0][1])
        # slab_entry returns None in CPU mode — the task should still not crash.
        task = make_hot_patch_task(plane, ring_id, [0.1] * 32)

        with NREMKnowledgeSeedingWorker(name="cpu_worker") as worker:
            worker.submit_and_wait(task, timeout=5.0)
        # No assertion needed — just must not raise.


# ===========================================================================
# TestNonBlocking — submit() must not block the main thread
# ===========================================================================


class TestNonBlocking:
    def test_submit_returns_before_task_completes(self) -> None:
        """NREMKnowledgeSeedingWorker.submit() must be fire-and-forget."""
        task_started = threading.Event()
        task_done = threading.Event()

        # A task that takes a measurable amount of time (50 ms).
        def _slow_task() -> None:
            task_started.set()
            time.sleep(0.05)
            task_done.set()

        with NREMKnowledgeSeedingWorker(name="nb_worker") as worker:
            t0 = time.monotonic()
            worker.submit(_slow_task, label="slow_task")
            elapsed = time.monotonic() - t0

            # submit() should return in well under 50 ms.
            assert elapsed < 0.04, (
                f"submit() blocked for {elapsed * 1000:.1f} ms "
                "(expected near-zero return time)"
            )

            # Wait for the task to actually finish.
            assert task_done.wait(timeout=5.0), "Slow task never completed"

    def test_hot_patch_submit_does_not_block_main_thread(self) -> None:
        """The hot-patch submit path must not block the main thread."""
        plane, allocator = _make_plane()
        ring_id, _, _ = plane.route_intent(INTENTS[1][1], intent_label="creative")

        # Sentinel events.
        patch_queued = threading.Event()

        # Override atomic_hot_patch_slab to signal when called.
        original_patch = allocator.atomic_hot_patch_slab

        def _signalling_patch(page_id, staging, **kwargs):
            original_patch(page_id, staging, **kwargs)
            patch_queued.set()

        allocator.atomic_hot_patch_slab = _signalling_patch

        task = make_hot_patch_task(plane, ring_id, [0.3] * 128, label="nb_patch")

        with NREMKnowledgeSeedingWorker(name="nb_patch_worker") as worker:
            t0 = time.monotonic()
            worker.submit(task, label="hot_patch")
            elapsed = time.monotonic() - t0

            # Main thread should not have waited.
            assert elapsed < 0.3, (
                f"submit(hot_patch) blocked for {elapsed * 1000:.1f} ms"
            )

            # Confirm the patch was actually queued by the worker.
            assert patch_queued.wait(timeout=5.0), "Hot-patch callback never fired"

        assert len(allocator.patch_calls) == 1


# ===========================================================================
# TestFullE2ELifecycle — 5 intents through the entire GAIA pipeline
# ===========================================================================


class TestFullE2ELifecycle:
    """Full lifecycle: 5 conversational intents, routing, ADDF, NREM hot-patch."""

    def test_five_intents_predetermined_council(self) -> None:
        """Simulate the Predetermined Council receiving 5 distinct intents.

        Assertions
        ----------
        1. First 4 intents (orthogonal) each create a new Dynamic Ring.
        2. 5th intent (similar to 1st) reuses the factual_query ring.
        3. Slab acquire count == 4 (one per unique orthogonal intent).
        4. The returned ring_id for the 5th intent matches the 1st.
        """
        plane, allocator = _make_plane(num_rings=3, eviction_threshold=0.001)

        results: List[dict] = []
        for label, emb in INTENTS:
            ring_id, sim, is_new = plane.route_intent(emb, intent_label=label)
            results.append({"label": label, "ring_id": ring_id, "sim": sim, "is_new": is_new})

        # First 4 must all be new rings.
        for r in results[:4]:
            assert r["is_new"], (
                f"Intent '{r['label']}' (sim={r['sim']:.4f}) should have spawned a "
                f"new ring but is_new=False"
            )

        # 5th must reuse the factual_query ring.
        r5 = results[4]
        assert not r5["is_new"], (
            f"5th intent '{r5['label']}' (sim={r5['sim']:.4f}) should reuse "
            "factual_query ring"
        )
        assert r5["ring_id"] == results[0]["ring_id"], (
            f"5th intent ring_id={r5['ring_id']} != factual_query ring_id={results[0]['ring_id']}"
        )

        # Exactly 4 slab acquisitions.
        assert len(allocator.acquire_calls) == 4, (
            f"Expected 4 slab acquisitions; got {len(allocator.acquire_calls)}: "
            f"{allocator.acquire_calls}"
        )

    def test_full_request_lifecycle_with_nrem_patch(self) -> None:
        """Full lifecycle: route_intent × 5 → begin_request → route × 3
        → end_request → NREM hot-patch.

        No assertion should block; the NREM worker resolves asynchronously.
        """
        plane, allocator = _make_plane(num_rings=3, eviction_threshold=0.001)

        # Phase 1: Register intent prototypes (outside a request).
        ring_ids: List[int] = []
        for label, emb in INTENTS:
            ring_id, _, _ = plane.route_intent(emb, intent_label=label)
            if ring_id not in ring_ids:
                ring_ids.append(ring_id)

        assert len(ring_ids) == 4   # 5 intents → 4 unique rings

        # Phase 2: Inference request.
        plane.begin_request(initial_context=[1.0, 0.0, 0.0, 0.0])
        for step in range(3):
            report = plane.route(
                transitions=[[step * 10, step % 3, (step + 1) % 3, step]],
                region_probabilities=[
                    math.cos(step * 0.5) ** 2,
                    math.sin(step * 0.5) ** 2,
                    0.0 if step < 2 else 1.0 - math.cos(step * 0.5) ** 2 - math.sin(step * 0.5) ** 2,
                ],
                hidden_context=[math.cos(step * 0.5), math.sin(step * 0.5), 0.0, 0.0],
            )
        # Phase 3: NREM hot-patch on the first ring.
        # Dynamic ring slabs are evicted on end_request(), so the hot-patch
        # must be queued here (slab still live); end_request() follows after.
        target_ring = ring_ids[0]
        patch_done = threading.Event()

        original_patch = allocator.atomic_hot_patch_slab

        def _tracked_patch(page_id, staging, **kwargs):
            original_patch(page_id, staging, **kwargs)
            patch_done.set()

        allocator.atomic_hot_patch_slab = _tracked_patch

        lora_delta = [0.01 * i for i in range(256)]
        task = make_hot_patch_task(plane, target_ring, lora_delta, label="e2e_patch")

        # Verify the slab is live before submitting.
        entry_before = plane.slab_entry(target_ring)
        assert entry_before is not None, (
            f"ring {target_ring} has no live slab before hot-patch submit"
        )

        with NREMKnowledgeSeedingWorker(name="e2e_worker") as worker:
            t0 = time.monotonic()
            worker.submit(task, label="e2e_hot_patch")
            submit_elapsed = time.monotonic() - t0

            # submit() must be non-blocking.
            assert submit_elapsed < 0.3, (
                f"worker.submit() blocked for {submit_elapsed * 1000:.1f} ms"
            )

            # Hot-patch must actually execute within 5 seconds.
            assert patch_done.wait(timeout=5.0), "NREM hot-patch never executed"

        # Exactly one patch recorded (from the e2e task only).
        assert len(allocator.patch_calls) == 1
        called_page_id, _ = allocator.patch_calls[0]
        assert called_page_id == entry_before.page_id

        # Now close the request (evicts dynamic slabs).
        plane.end_request()

        print(
            f"\n[E2E] acquires={plane.slab_acquires}, "
            f"evictions={plane.slab_evictions}, "
            f"submit_elapsed={submit_elapsed * 1000:.2f} ms"
        )


# ===========================================================================
# CUDA-gated real allocator tests
# ===========================================================================

try:
    import torch as _torch

    _CUDA_AVAILABLE = _torch.cuda.is_available()
except ImportError:
    _CUDA_AVAILABLE = False

_NATIVE_TEST = os.getenv("MOE2COUNCIL_TEST_NATIVE") == "1"

_cuda_e2e_skip = pytest.mark.skipif(
    not (_NATIVE_TEST and _CUDA_AVAILABLE),
    reason=(
        "Requires CUDA and MOE2COUNCIL_TEST_NATIVE=1. "
        "Set that env-var to run real CUDA hot-patch timing tests."
    ),
)


@_cuda_e2e_skip
def test_e2e_cuda_hot_patch_non_blocking() -> None:
    """Real CUDA E2E: hot-patch does not block; CUDA events handle staging copy.

    The CUDA async memcpy must complete in well under 500 ms even for a
    full-page (64 MB) transfer because we are only measuring the Python-side
    scheduling overhead (queuing the kernel), not the DMA duration.
    """
    import torch

    from moe2council.native_slab import load_native

    ext = load_native()
    allocator = ext.StaticSlabAllocator(page_bytes=DEFAULT_SLAB_PAGE_BYTES)

    graph = ObsidianRingGraph(num_rings=3)
    plane = SlabBackedGAIAControlPlane(ring_graph=graph, slab_allocator=allocator)

    ring_id, _, is_new = plane.route_intent([1.0, 0.0, 0.0, 0.0])
    assert is_new, "First intent should spawn a new ring"

    entry = plane.slab_entry(ring_id)
    assert entry is not None

    # Build a small staging tensor (64 FP16 elements) on CUDA.
    staging = torch.full((64,), 0.5, dtype=torch.float16, device="cuda").contiguous()

    t0 = time.monotonic()
    allocator.atomic_hot_patch_slab(entry.page_id, staging)
    elapsed = time.monotonic() - t0

    assert elapsed < 0.5, (
        f"atomic_hot_patch_slab blocked for {elapsed:.3f}s "
        "(expected <0.5s -- should only queue CUDA ops, not await DMA)"
    )

    plane.evict_ring_slab(ring_id)
    assert plane.slab_evictions == 1


@_cuda_e2e_skip
def test_e2e_cuda_full_5intent_lifecycle() -> None:
    """Native CUDA E2E: full 5-intent lifecycle against the real StaticSlabAllocator.

    Lifecycle steps tested
    ----------------------
    1. Route 4 orthogonal intents -> assert 4 real CUDA slab pages are acquired.
    2. Route 5th intent (cosine similarity >= 0.85 to intent 1) -> assert slab
       count stays at 4 (ring reuse, no 5th allocation).
    3. ADDF eviction on a decayed ring -> assert release_slab frees the page
       back to the pool (live slab count decreases by 1).
    4. Dispatch an async NREM atomic_hot_patch_slab via NREMKnowledgeSeedingWorker
       -> assert the main thread remains non-blocking (submit returns before
       the DMA completes).
    """
    import torch

    from moe2council.native_slab import load_native

    # -----------------------------------------------------------------------
    # Setup: decimal 2 GB CUDA pool with 64 MiB pages.
    # -----------------------------------------------------------------------
    ext = load_native()
    allocator = ext.StaticSlabAllocator(page_bytes=DEFAULT_SLAB_PAGE_BYTES)

    assert allocator.page_bytes == DEFAULT_SLAB_PAGE_BYTES, (
        f"Expected page_bytes={DEFAULT_SLAB_PAGE_BYTES}, got {allocator.page_bytes}"
    )
    assert allocator.page_count == allocator.pool_bytes // DEFAULT_SLAB_PAGE_BYTES == 29

    graph = ObsidianRingGraph(num_rings=3)
    # Use a low eviction threshold so we can trigger it with injected weights.
    plane = SlabBackedGAIAControlPlane(
        ring_graph=graph,
        slab_allocator=allocator,
        eviction_threshold=0.001,
    )

    # -----------------------------------------------------------------------
    # Step 1: Route 4 orthogonal intents -> 4 new CUDA slab pages must be
    #         acquired from the real allocator.
    # -----------------------------------------------------------------------
    ring_ids: List[int] = []
    for label, emb in INTENTS[:4]:
        ring_id, sim, is_new = plane.route_intent(emb, intent_label=label)
        assert is_new, (
            f"Intent '{label}' (sim={sim:.4f}) should have spawned a new ring"
        )
        ring_ids.append(ring_id)

    assert plane.slab_acquires == 4, (
        f"Expected 4 real CUDA slab acquisitions after 4 orthogonal intents; "
        f"got {plane.slab_acquires}"
    )
    assert len(plane._slab_registry) == 4, (
        f"Expected 4 live slab entries; got {len(plane._slab_registry)}"
    )

    # Verify every acquired page has a real CUDA tensor view.
    expected_numel = DEFAULT_SLAB_PAGE_BYTES // 2  # fp16 = 2 bytes per element
    for ring_id in ring_ids:
        entry = plane.slab_entry(ring_id)
        assert entry is not None, f"ring {ring_id} has no slab entry"
        assert entry.page_id >= 0, (
            f"ring {ring_id} has invalid page_id {entry.page_id}"
        )
        assert entry.tensor_view is not None, f"ring {ring_id} has no tensor_view"
        assert str(entry.tensor_view.device).startswith("cuda"), (
            f"ring {ring_id} tensor_view device={entry.tensor_view.device} is not CUDA"
        )
        assert entry.tensor_view.numel() == expected_numel, (
            f"ring {ring_id} tensor_view has {entry.tensor_view.numel()} elements; "
            f"expected {expected_numel} (64 MB / 2 bytes per fp16 element)"
        )

    # -----------------------------------------------------------------------
    # Step 2: Route 5th intent (cosine sim >= 0.85 to intent 1).
    #         Must reuse the existing ring -- no 5th allocation.
    # -----------------------------------------------------------------------
    label5, emb5 = INTENTS[4]
    ring_id5, sim5, is_new5 = plane.route_intent(emb5, intent_label=label5)

    assert not is_new5, (
        f"5th intent '{label5}' (sim={sim5:.4f}) should reuse an existing ring, "
        "but is_new_ring=True was returned"
    )
    assert sim5 >= INTENT_MATCH_THRESHOLD, (
        f"Expected cosine similarity >= {INTENT_MATCH_THRESHOLD} for 5th intent; "
        f"got {sim5:.4f}"
    )
    assert ring_id5 == ring_ids[0], (
        f"5th intent should match factual_query ring (id={ring_ids[0]}), "
        f"got ring_id={ring_id5}"
    )
    # Slab count must still be 4 -- no extra page allocated.
    assert plane.slab_acquires == 4, (
        f"5th intent must NOT trigger a slab allocation; "
        f"slab_acquires={plane.slab_acquires} (expected 4)"
    )
    assert len(plane._slab_registry) == 4, (
        f"5th intent must NOT grow the slab registry; "
        f"got {len(plane._slab_registry)} (expected 4)"
    )

    # -----------------------------------------------------------------------
    # Step 3: ADDF eviction on a decayed ring.
    #         Acquire a static ring slab so the base-ring eviction path fires,
    #         inject a weight below threshold, then call route() to trigger it.
    # -----------------------------------------------------------------------
    plane.acquire_ring_slab(0)  # static ring 0 -- now 5 live slabs total

    # Inject weights: static ring 0 is starved (below threshold 0.001).
    plane.begin_request(initial_context=[1.0, 0.0, 0.0, 0.0])
    plane.graph.decay_schedule.inject([0.0001, 0.5, 0.4999])
    report = plane.route(
        transitions=[[0, 0, 1, 0]],
        region_probabilities=[0.0001, 0.5, 0.4999],
    )
    # end_request() also evicts all dynamic rings.
    plane.end_request()

    evicted_rings = report.get("evicted_rings", [])
    assert 0 in evicted_rings, (
        f"Static ring 0 (weight~=0.0001 < threshold 0.001) should have been evicted; "
        f"evicted_rings={evicted_rings}"
    )
    assert plane.slab_evictions >= 1, (
        f"Expected >=1 eviction after ADDF weight decay; got {plane.slab_evictions}"
    )
    # After end_request() all dynamic + evicted static slabs are gone.
    assert len(plane._slab_registry) == 0, (
        f"After end_request() all slabs must be released; "
        f"live_slab_count={len(plane._slab_registry)}"
    )

    # -----------------------------------------------------------------------
    # Step 4: Async NREM atomic_hot_patch_slab via NREMKnowledgeSeedingWorker.
    #         The main thread must NOT block waiting for the DMA to complete.
    # -----------------------------------------------------------------------
    # Re-acquire a slab so there is a live entry to patch.
    ring_id_patch, _, _ = plane.route_intent(
        [1.0, 0.0, 0.0, 0.0], intent_label="factual_repatch"
    )
    entry_patch = plane.slab_entry(ring_id_patch)
    assert entry_patch is not None, (
        "Expected a live slab entry for the repatch ring"
    )

    # 64-element FP16 staging tensor on CUDA.
    staging_patch = torch.full(
        (64,), 0.42, dtype=torch.float16, device="cuda"
    ).contiguous()
    lora_delta = staging_patch.tolist()

    task = make_hot_patch_task(
        plane, ring_id_patch, lora_delta, label="cuda_e2e_nrem_patch"
    )

    with NREMKnowledgeSeedingWorker(name="cuda_e2e_nrem_worker") as worker:
        t0 = time.monotonic()
        worker.submit(task, label="cuda_e2e_hot_patch")
        submit_elapsed = time.monotonic() - t0

        # submit() must return well before the DMA / memcpy completes.
        assert submit_elapsed < 0.5, (
            f"NREMKnowledgeSeedingWorker.submit() blocked for "
            f"{submit_elapsed * 1000:.1f} ms "
            "(expected near-zero return time -- fire-and-forget)"
        )

        worker.submit_and_wait(lambda: None, timeout=10)
        actual = allocator.run_on_compute_stream(lambda: entry_patch.tensor_view[:64].cpu())
        torch.testing.assert_close(actual, staging_patch.cpu(), rtol=0, atol=0)

    print(
        f"\n[CUDA E2E] page_bytes={DEFAULT_SLAB_PAGE_BYTES // (1024 * 1024)} MB, "
        f"acquires={plane.slab_acquires}, evictions={plane.slab_evictions}, "
        f"submit_elapsed={submit_elapsed * 1000:.2f} ms"
    )
