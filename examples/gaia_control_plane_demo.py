"""examples/gaia_control_plane_demo.py

Standalone walkthrough of the GAIA Python control plane.

No GPU, no CUDA extensions, and no Hugging Face model required.
Run from the repository root::

    python examples/gaia_control_plane_demo.py

What it demonstrates
--------------------
1. Building an ObsidianRingGraph with named rings.
2. Registering hand-off transitions (simulating what RegionalCache.handoffs()
   would return after a real forward pass).
3. Running the Asymmetric Dynamic Decay Function (ADDF) step by step.
4. Checking novelty triggers.
5. Saving / loading the graph to / from disk.
6. Using the GAIAControlPlane with begin_request / route / end_request.
7. Launching a WakeSleepScheduler with NREM seeding tasks.
"""

from __future__ import annotations

import logging
import math
import tempfile
import time
from pathlib import Path

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger("gaia_demo")

# ---------------------------------------------------------------------------
# 1. Import the GAIA control plane
# ---------------------------------------------------------------------------

from core.neural_os_control import (
    AsymmetricDecaySchedule,
    GAIAControlPlane,
    HandoffManifest,
    NoveltyTrigger,
    ObsidianRingGraph,
)
from core.wake_sleep import (
    NREMKnowledgeSeedingWorker,
    WakeSleepScheduler,
    make_checkpoint_task,
    make_history_export_task,
    make_weight_annealing_task,
)


# ---------------------------------------------------------------------------
# 2. Build the ObsidianRingGraph
# ---------------------------------------------------------------------------

logger.info("=== Building ObsidianRingGraph ===")

graph = ObsidianRingGraph(
    num_rings=3,
    ring_names=["obsidian", "chrysalis", "nebula"],
    ring_descriptions={
        "obsidian":  "Dense factual recall region — high cosine similarity to training corpus",
        "chrysalis": "Transformation region — novelty integration and schema adaptation",
        "nebula":    "Speculative region — low-confidence, high-divergence routing",
    },
    fast_decay=0.82,
    slow_decay=0.96,
    novelty_threshold=0.30,
    metadata={"session": "demo", "model_family": "mixtral"},
)

logger.info("Graph ID : %s", graph.graph_id)
logger.info("Weights  : %s", [f"{w:.4f}" for w in graph.weights])


# ---------------------------------------------------------------------------
# 3. Simulate hand-offs from RegionalCache.handoffs()
# ---------------------------------------------------------------------------

logger.info("\n=== Simulating hand-off transitions ===")

# In production these tuples come from regional_cache.handoffs()
# Format: [token_position, source_ring, target_ring, page_index]
simulated_transitions = [
    [0,  -1, 0, 0],  # first transition; source_ring = RING_NONE (-1)
    [32,  0, 1, 1],
    [64,  1, 2, 2],
    [96,  2, 1, 3],
    [128, 1, 0, 4],
]

# Simulate probability vectors from CouncilRing.forward()
simulated_probabilities = [
    [0.65, 0.25, 0.10],
    [0.40, 0.50, 0.10],
    [0.20, 0.35, 0.45],
    [0.30, 0.55, 0.15],
    [0.60, 0.30, 0.10],
]

for transition, probs in zip(simulated_transitions, simulated_probabilities):
    token_pos, src, tgt, page = transition
    _, novelty = graph.novelty_trigger.check(tgt)
    manifest = graph.record_transition(transition, probs, novelty)
    weights = graph.step_decay(active_ring=tgt)
    logger.info(
        "token=%3d  %d→%d  page=%d  novelty=%.4f  weights=%s",
        token_pos, src, tgt, page, novelty,
        [f"{w:.4f}" for w in weights],
    )

logger.info("Total hand-offs recorded: %d", graph.handoff_count)
logger.info(graph.summary())


# ---------------------------------------------------------------------------
# 4. Novelty trigger demo
# ---------------------------------------------------------------------------

logger.info("\n=== Novelty trigger demo ===")

# Seed the novelty trigger with an anchor context.
anchor = [1.0, 0.0, 0.0, 0.0]
graph.novelty_trigger.set_anchor(anchor)

# Gradually shift the context toward an orthogonal vector.
shifted = [0.0, 1.0, 0.0, 0.0]
for step in range(5):
    blend = step / 4.0
    ctx = [a * (1 - blend) + s * blend for a, s in zip(anchor, shifted)]
    graph.novelty_trigger.update_context(ctx, decay=0.5)
    fired, scores = graph.novelty_trigger.check_any()
    avg = sum(scores) / len(scores)
    logger.info("step=%d  avg_novelty=%.4f  fired=%s", step, avg, fired)


# ---------------------------------------------------------------------------
# 5. JSON serialisation round-trip
# ---------------------------------------------------------------------------

logger.info("\n=== JSON serialisation ===")

with tempfile.TemporaryDirectory() as tmpdir:
    save_path = Path(tmpdir) / "obsidian_ring_graph.json"
    graph.save(save_path)
    logger.info("Saved → %s", save_path)

    restored = ObsidianRingGraph.load(save_path)
    assert restored.graph_id == graph.graph_id
    assert restored.handoff_count == graph.handoff_count
    for a, b in zip(restored.weights, graph.weights):
        assert math.isclose(a, b, abs_tol=1e-9), f"Weight mismatch: {a} != {b}"
    logger.info("Loaded ← %s  (graph_id=%s, handoffs=%d)", save_path, restored.graph_id, restored.handoff_count)
    logger.info("Round-trip OK ✓")


# ---------------------------------------------------------------------------
# 6. GAIAControlPlane full request lifecycle
# ---------------------------------------------------------------------------

logger.info("\n=== GAIAControlPlane request lifecycle ===")

fresh_graph = ObsidianRingGraph(
    num_rings=3,
    ring_names=["obsidian", "chrysalis", "nebula"],
    novelty_threshold=0.30,
)

with tempfile.TemporaryDirectory() as tmpdir:
    plane = GAIAControlPlane(
        ring_graph=fresh_graph,
        context_decay=0.9,
        checkpoint_dir=tmpdir,
        checkpoint_interval=4,
    )

    # --- Request 1 ---
    plane.begin_request(
        initial_context=[1.0, 0.0, 0.0, 0.0],
        metadata={"request_id": "req_001"},
    )

    for i, (trans, probs) in enumerate(zip(simulated_transitions, simulated_probabilities)):
        report = plane.route(
            transitions=[trans],
            region_probabilities=probs,
            hidden_context=[math.cos(i * 0.3), math.sin(i * 0.3), 0.0, 0.0],
        )
        logger.info(
            "route step %d: active_ring=%d  novelty_fired=%s  handoffs=%d",
            i, report["active_ring"], report["novelty_fired"], report["total_handoffs"],
        )

    plane.end_request()

    # Save a named snapshot.
    snap_path = Path(tmpdir) / "snapshot.json"
    plane.save_snapshot(snap_path)
    logger.info("Snapshot saved → %s", snap_path)

    # Restore and verify.
    plane2 = GAIAControlPlane.load_snapshot(snap_path)
    logger.info(
        "Snapshot restored: graph_id=%s, handoffs=%d",
        plane2.graph.graph_id, plane2.graph.handoff_count,
    )
    assert plane2.graph.graph_id == fresh_graph.graph_id


# ---------------------------------------------------------------------------
# 7. NREM Wake-Sleep workers
# ---------------------------------------------------------------------------

logger.info("\n=== NREM Wake-Sleep workers ===")

results = []

with tempfile.TemporaryDirectory() as tmpdir:
    nrem_graph = ObsidianRingGraph(num_rings=3)
    nrem_plane = GAIAControlPlane(
        ring_graph=nrem_graph,
        checkpoint_dir=tmpdir,
    )

    # Seed some history.
    nrem_plane.begin_request()
    for i in range(8):
        nrem_plane.route([[i, 0, i % 3, 0]], [0.4, 0.4, 0.2])
    nrem_plane.end_request()

    with WakeSleepScheduler(interval=1.0, num_workers=2) as scheduler:
        # Register periodic tasks.
        scheduler.register(
            make_checkpoint_task(nrem_plane, label="periodic"),
            label="checkpoint",
            every_n_cycles=1,
        )
        scheduler.register(
            make_weight_annealing_task(nrem_plane, annealing_factor=0.99),
            label="anneal",
            every_n_cycles=1,
        )
        scheduler.register(
            make_history_export_task(
                nrem_plane, Path(tmpdir) / "history_export.json"
            ),
            label="history_export",
            every_n_cycles=2,
        )

        # Submit a one-shot task.
        def _custom_task():
            results.append("custom_nrem_task_ran")
            logger.info("Custom NREM seeding task executed.")

        scheduler.dispatch(_custom_task, label="custom_one_shot")

        logger.info("WakeSleepScheduler: %s", scheduler)

        # Let one cycle elapse.
        time.sleep(1.5)

        logger.info("WakeSleepScheduler status after 1.5s: pending=%d", scheduler.total_pending)

    # Verify at least the custom task ran.
    assert "custom_nrem_task_ran" in results, "Custom NREM task did not execute"

    logger.info("NREM demo complete ✓")


# ---------------------------------------------------------------------------
# 8. Summary
# ---------------------------------------------------------------------------

logger.info("\n=== Demo complete ===")
logger.info("All GAIA control-plane components verified without GPU or native extensions.")
