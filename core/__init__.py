"""GAIA Neural OS — Python control plane for the moe2council kernel.

This package owns the high-level routing logic, state serialisation, and
background wake-sleep workers.  The native C++/CUDA slabs and kernels that
live under ``moe2council/csrc/`` are treated as an immutable backend and are
accessed exclusively through the existing Python wrappers in
``moe2council.native_slab`` and ``moe2council.slab_allocator``.
"""

from .neural_os_control import (
    HandoffManifest,
    ObsidianRingGraph,
    AsymmetricDecaySchedule,
    NoveltyTrigger,
    GAIAControlPlane,
    # Slab-integration layer (Session 2)
    _SlabEntry,
    SlabRegistry,
    IntentMatcher,
    SlabBackedGAIAControlPlane,
    DEFAULT_EVICTION_THRESHOLD,
    DEFAULT_SLAB_PAGE_BYTES,
    INTENT_MATCH_THRESHOLD,
)
from .wake_sleep import (
    NREMKnowledgeSeedingWorker,
    WakeSleepScheduler,
    make_checkpoint_task,
    make_history_export_task,
    make_weight_annealing_task,
    make_hot_patch_task,
)

__all__ = [
    # Core control plane
    "HandoffManifest",
    "ObsidianRingGraph",
    "AsymmetricDecaySchedule",
    "NoveltyTrigger",
    "GAIAControlPlane",
    # Slab integration
    "_SlabEntry",
    "SlabRegistry",
    "IntentMatcher",
    "SlabBackedGAIAControlPlane",
    "DEFAULT_EVICTION_THRESHOLD",
    "DEFAULT_SLAB_PAGE_BYTES",
    "INTENT_MATCH_THRESHOLD",
    # Wake-sleep workers
    "NREMKnowledgeSeedingWorker",
    "WakeSleepScheduler",
    "make_checkpoint_task",
    "make_history_export_task",
    "make_weight_annealing_task",
    "make_hot_patch_task",
]
