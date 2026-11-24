"""Tests for the GAIA control plane (core/neural_os_control.py).

These tests are intentionally GPU-free — the control plane operates on
plain Python scalars and stdlib json, so they run in any environment
without requiring CUDA, PyTorch, or the compiled C++ extensions.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path

import pytest

from core.neural_os_control import (
    DEFAULT_FAST_DECAY,
    DEFAULT_NOVELTY_THRESHOLD,
    DEFAULT_SLOW_DECAY,
    RING_NONE,
    AsymmetricDecaySchedule,
    GAIAControlPlane,
    HandoffManifest,
    NoveltyTrigger,
    ObsidianRingGraph,
)


# ===========================================================================
# HandoffManifest
# ===========================================================================


class TestHandoffManifest:
    def _make(self, **kwargs):
        defaults = dict(
            handoff_id=str(uuid.uuid4()),
            token_position=10,
            source_ring=0,
            target_ring=1,
            page_index=2,
            region_probabilities=(0.6, 0.3, 0.1),
            novelty_score=0.42,
            timestamp=time.monotonic(),
            metadata={},
        )
        defaults.update(kwargs)
        return HandoffManifest(**defaults)

    def test_basic_construction(self):
        m = self._make()
        assert m.token_position == 10
        assert m.target_ring == 1
        assert len(m.region_probabilities) == 3

    def test_immutable(self):
        m = self._make()
        with pytest.raises((AttributeError, TypeError)):
            m.token_position = 99  # type: ignore[misc]

    def test_from_cache_transition(self):
        transition = [42, 0, 2, 5]
        m = HandoffManifest.from_cache_transition(
            transition,
            region_probabilities=[0.5, 0.3, 0.2],
            novelty_score=0.25,
        )
        assert m.token_position == 42
        assert m.source_ring == 0
        assert m.target_ring == 2
        assert m.page_index == 5
        assert math.isclose(m.novelty_score, 0.25)

    def test_from_cache_transition_bad_length(self):
        with pytest.raises(ValueError, match="4 elements"):
            HandoffManifest.from_cache_transition([1, 2, 3], [0.5, 0.5], 0.1)

    def test_round_trip(self):
        m = self._make(metadata={"req": "abc"})
        d = m.to_dict()
        m2 = HandoffManifest.from_dict(d)
        assert m2.handoff_id == m.handoff_id
        assert m2.token_position == m.token_position
        assert m2.region_probabilities == m.region_probabilities
        assert m2.metadata == m.metadata

    def test_from_dict_missing_key(self):
        d = {"token_position": 1}  # missing many keys
        with pytest.raises(ValueError, match="missing keys"):
            HandoffManifest.from_dict(d)


# ===========================================================================
# AsymmetricDecaySchedule
# ===========================================================================


class TestAsymmetricDecaySchedule:
    def test_uniform_init(self):
        s = AsymmetricDecaySchedule(num_rings=3)
        weights = s.weights
        assert len(weights) == 3
        assert math.isclose(sum(weights), 1.0, abs_tol=1e-9)
        assert all(math.isclose(w, 1 / 3, abs_tol=1e-9) for w in weights)

    def test_step_active_ring_decays_slower(self):
        s = AsymmetricDecaySchedule(num_rings=3, fast_decay=0.7, slow_decay=0.95)
        s.inject([0.5, 0.3, 0.2])
        before = s.weights[:]

        # ring 0 is active, low novelty for all rings
        after = s.step(active_ring=0, novelty_scores=[0.1, 0.1, 0.1])
        assert len(after) == 3
        assert math.isclose(sum(after), 1.0, abs_tol=1e-9)

        # ring 0 (active) should have a higher relative share than ring 1 / 2
        # after normalisation, its unnormalised value is before[0]*0.95 vs before[1]*0.7
        raw_0 = before[0] * 0.95
        raw_1 = before[1] * 0.7
        raw_2 = before[2] * 0.7
        total = raw_0 + raw_1 + raw_2
        assert math.isclose(after[0], raw_0 / total, abs_tol=1e-9)
        assert math.isclose(after[1], raw_1 / total, abs_tol=1e-9)

    def test_double_decay_above_threshold(self):
        threshold = 0.3
        s = AsymmetricDecaySchedule(
            num_rings=2, fast_decay=0.8, slow_decay=0.95, novelty_threshold=threshold
        )
        s.inject([0.5, 0.5])
        before = s.weights[:]

        # ring 0 active, ring 1 has novelty above threshold → double-decay
        after = s.step(active_ring=0, novelty_scores=[0.1, 0.5])
        raw_0 = before[0] * 0.95
        raw_1 = before[1] * (0.8 ** 2)
        total = raw_0 + raw_1
        assert math.isclose(after[0], raw_0 / total, abs_tol=1e-9)
        assert math.isclose(after[1], raw_1 / total, abs_tol=1e-9)

    def test_ring_none_no_error(self):
        s = AsymmetricDecaySchedule(num_rings=2)
        # With RING_NONE, all rings are "not active" → fast_decay for all
        after = s.step(active_ring=RING_NONE, novelty_scores=[0.1, 0.1])
        assert math.isclose(sum(after), 1.0, abs_tol=1e-9)

    def test_inject_normalises(self):
        s = AsymmetricDecaySchedule(num_rings=3)
        s.inject([2.0, 2.0, 2.0])
        weights = s.weights
        assert all(math.isclose(w, 1 / 3, abs_tol=1e-9) for w in weights)

    def test_inject_negative_raises(self):
        s = AsymmetricDecaySchedule(num_rings=2)
        with pytest.raises(ValueError, match="finite and non-negative"):
            s.inject([-0.1, 0.5])

    def test_reset(self):
        s = AsymmetricDecaySchedule(num_rings=4)
        s.inject([0.1, 0.2, 0.3, 0.4])
        s.reset()
        weights = s.weights
        assert all(math.isclose(w, 0.25, abs_tol=1e-9) for w in weights)

    def test_serialisation_round_trip(self):
        s = AsymmetricDecaySchedule(num_rings=3, fast_decay=0.80, slow_decay=0.98)
        s.inject([0.1, 0.5, 0.4])
        d = s.to_dict()
        s2 = AsymmetricDecaySchedule.from_dict(d)
        assert s2.num_rings == 3
        for a, b in zip(s.weights, s2.weights):
            assert math.isclose(a, b, abs_tol=1e-9)

    def test_bad_num_rings(self):
        with pytest.raises(ValueError):
            AsymmetricDecaySchedule(num_rings=0)

    def test_fast_gt_slow_raises(self):
        with pytest.raises(ValueError, match="fast_decay must be <="):
            AsymmetricDecaySchedule(num_rings=2, fast_decay=0.95, slow_decay=0.80)


# ===========================================================================
# NoveltyTrigger
# ===========================================================================


class TestNoveltyTrigger:
    def test_no_anchor_returns_zero(self):
        t = NoveltyTrigger(num_rings=3)
        scores = t.novelty_scores()
        assert scores == [0.0, 0.0, 0.0]

    def test_identical_context_no_novelty(self):
        t = NoveltyTrigger(num_rings=2, base_threshold=0.3)
        ctx = [1.0, 0.0, 0.0]
        t.set_anchor(ctx)
        fired, score = t.check(0)
        assert not fired
        assert math.isclose(score, 0.0, abs_tol=1e-9)

    def test_orthogonal_context_fires(self):
        t = NoveltyTrigger(num_rings=2, base_threshold=0.3)
        t.set_anchor([1.0, 0.0])
        # Update to orthogonal vector → cosine distance = 1.0 > 0.3
        for _ in range(50):
            t.update_context([0.0, 1.0], decay=0.0)
        fired, score = t.check(0)
        assert fired
        assert math.isclose(score, 1.0, abs_tol=1e-6)

    def test_check_any(self):
        t = NoveltyTrigger(num_rings=3, base_threshold=0.3)
        t.set_anchor([1.0, 0.0])
        t.update_context([0.0, 1.0], decay=0.0)
        any_fired, scores = t.check_any()
        assert any_fired
        assert len(scores) == 3

    def test_reset_clears_state(self):
        t = NoveltyTrigger(num_rings=2)
        t.set_anchor([1.0, 0.0])
        t.reset()
        scores = t.novelty_scores()
        assert scores == [0.0, 0.0]

    def test_serialisation_round_trip(self):
        t = NoveltyTrigger(num_rings=3, base_threshold=0.4)
        t.set_anchor([1.0, 0.5, -0.5])
        d = t.to_dict()
        t2 = NoveltyTrigger.from_dict(d)
        assert t2.base_threshold == t.base_threshold
        assert t2.num_rings == t.num_rings

    def test_dimension_mismatch_raises(self):
        t = NoveltyTrigger(num_rings=2)
        t.set_anchor([1.0, 0.0])
        with pytest.raises(ValueError, match="dimension mismatch"):
            t.update_context([1.0, 0.0, 0.0])  # wrong length


# ===========================================================================
# ObsidianRingGraph
# ===========================================================================


class TestObsidianRingGraph:
    def _graph(self, num_rings=3):
        return ObsidianRingGraph(
            num_rings=num_rings,
            ring_names=["alpha", "beta", "gamma"][:num_rings],
        )

    def test_construction(self):
        g = self._graph()
        assert g.num_rings == 3
        assert g.ring_names == ["alpha", "beta", "gamma"]
        assert math.isclose(sum(g.weights), 1.0, abs_tol=1e-9)

    def test_ring_name_and_index(self):
        g = self._graph()
        assert g.ring_name(1) == "beta"
        assert g.ring_index("gamma") == 2
        with pytest.raises(KeyError):
            g.ring_index("nonexistent")

    def test_record_transition(self):
        g = self._graph()
        m = g.record_transition(
            transition=[10, 0, 1, 2],
            region_probabilities=[0.6, 0.3, 0.1],
            novelty_score=0.2,
        )
        assert g.handoff_count == 1
        assert m.target_ring == 1

    def test_max_history_enforced(self):
        g = ObsidianRingGraph(num_rings=2, max_handoff_history=3)
        for i in range(5):
            g.record_transition([i, 0, 1, 0], [0.5, 0.5], 0.1)
        assert g.handoff_count == 3

    def test_step_decay(self):
        g = self._graph()
        weights_before = g.weights[:]
        new_weights = g.step_decay(active_ring=0)
        assert len(new_weights) == 3
        assert math.isclose(sum(new_weights), 1.0, abs_tol=1e-9)

    def test_summary_string(self):
        g = self._graph()
        s = g.summary()
        assert "ObsidianRingGraph" in s
        assert "rings=3" in s

    def test_reset_clears_history(self):
        g = self._graph()
        g.record_transition([1, 0, 1, 0], [0.5, 0.3, 0.2], 0.1)
        g.reset()
        assert g.handoff_count == 0

    def test_json_round_trip(self):
        g = self._graph()
        g.record_transition([5, 0, 2, 1], [0.5, 0.2, 0.3], 0.15)
        d = g.to_dict()
        g2 = ObsidianRingGraph.from_dict(d)
        assert g2.num_rings == g.num_rings
        assert g2.ring_names == g.ring_names
        assert g2.handoff_count == 1
        assert g2.handoff_history[0].token_position == 5

    def test_schema_version_mismatch(self):
        g = self._graph()
        d = g.to_dict()
        d["_schema_version"] = 999
        with pytest.raises(ValueError, match="schema version"):
            ObsidianRingGraph.from_dict(d)

    def test_save_and_load(self, tmp_path):
        g = self._graph()
        g.record_transition([3, 0, 1, 0], [0.6, 0.3, 0.1], 0.3, metadata={"req": "x"})
        path = g.save(tmp_path / "graph.json")
        g2 = ObsidianRingGraph.load(path)
        assert g2.graph_id == g.graph_id
        assert g2.handoff_count == 1
        assert g2.handoff_history[0].metadata["req"] == "x"

    def test_load_nonexistent(self):
        with pytest.raises(FileNotFoundError):
            ObsidianRingGraph.load("/nonexistent/path/graph.json")

    def test_atomic_save(self, tmp_path):
        g = self._graph()
        path = g.save(tmp_path / "atomic.json", atomic=True)
        assert path.exists()
        # Temp file should not remain.
        assert not path.with_suffix(".json.tmp").exists()


# ===========================================================================
# GAIAControlPlane
# ===========================================================================


class TestGAIAControlPlane:
    def _make_plane(self, **kwargs):
        graph = ObsidianRingGraph(num_rings=3)
        return GAIAControlPlane(graph, **kwargs)

    def test_route_requires_begin_request(self):
        plane = self._make_plane()
        with pytest.raises(RuntimeError, match="begin_request"):
            plane.route([[1, 0, 1, 0]], [0.5, 0.3, 0.2])

    def test_begin_and_route(self):
        plane = self._make_plane()
        plane.begin_request()
        report = plane.route(
            transitions=[[10, 0, 1, 2]],
            region_probabilities=[0.5, 0.3, 0.2],
            hidden_context=[1.0, 0.0, 0.0],
        )
        assert report["active_ring"] == 1
        assert len(report["weights"]) == 3
        assert report["new_handoffs"] == 1
        plane.end_request()

    def test_multiple_transitions_in_one_route(self):
        plane = self._make_plane()
        plane.begin_request()
        report = plane.route(
            transitions=[[5, 0, 1, 0], [10, 1, 2, 1], [15, 2, 0, 2]],
            region_probabilities=[0.4, 0.4, 0.2],
        )
        assert report["new_handoffs"] == 3
        assert report["total_handoffs"] == 3
        assert report["active_ring"] == 0  # last transition's target_ring
        plane.end_request()

    def test_double_begin_raises(self):
        plane = self._make_plane()
        plane.begin_request()
        with pytest.raises(RuntimeError, match="already active"):
            plane.begin_request()
        plane.end_request()

    def test_snapshot_round_trip(self, tmp_path):
        graph = ObsidianRingGraph(num_rings=3)
        plane = GAIAControlPlane(graph, checkpoint_dir=tmp_path)
        plane.begin_request()
        plane.route([[3, 0, 2, 1]], [0.4, 0.3, 0.3])
        plane.end_request()

        snap = tmp_path / "snap.json"
        plane.save_snapshot(snap)

        plane2 = GAIAControlPlane.load_snapshot(snap)
        assert plane2.graph.graph_id == graph.graph_id

    def test_checkpoint_on_interval(self, tmp_path):
        graph = ObsidianRingGraph(num_rings=2, max_handoff_history=10000)
        plane = GAIAControlPlane(
            graph, checkpoint_dir=tmp_path, checkpoint_interval=5
        )
        plane.begin_request()
        for i in range(6):
            plane.route([[i, 0, 1, 0]], [0.5, 0.5])
        plane.end_request()

        # At least one auto-checkpoint file should exist.
        checkpoints = list(tmp_path.glob("gaia_graph_*_auto.json"))
        assert len(checkpoints) >= 1

    def test_route_accumulates_handoffs(self):
        plane = self._make_plane()
        plane.begin_request()
        for i in range(10):
            plane.route([[i, 0, 1, 0]], [0.5, 0.3, 0.2])
        assert plane.graph.handoff_count == 10
        plane.end_request()


# ===========================================================================
# Thread safety smoke test
# ===========================================================================


class TestThreadSafety:
    """Smoke test: concurrent route() calls must not corrupt state."""

    def test_concurrent_route_calls(self):
        """Single plane, one request, many threads each calling route() once."""
        graph = ObsidianRingGraph(num_rings=3, max_handoff_history=10000)
        plane = GAIAControlPlane(graph)
        plane.begin_request()

        errors = []
        num_threads = 20

        def _worker(idx):
            try:
                plane.route(
                    transitions=[[idx, 0, 1, 0]],
                    region_probabilities=[0.4, 0.4, 0.2],
                )
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        plane.end_request()
        assert not errors, f"Thread errors: {errors}"
        assert plane.graph.handoff_count == num_threads
