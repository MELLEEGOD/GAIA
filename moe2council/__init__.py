"""Stateful council-gated routing for a small Hugging Face Mixtral prototype."""

from .bridge import RegionBridge
from .clusters import ExpertClusters, cluster_experts
from .conversion import convert_model
from .council import CouncilRing
from .council_runtime import (
    CouncilEngine,
    CouncilEngineConfig,
    CouncilServingRuntime,
    GenerationRequest,
    GenerationResult,
)
from .execution import CouncilModel, CouncilMoEBlock, RoutingInterrupted, RoutingState, ScopeTracker
from .generation_kernel import (
    LiveAdaptedQwenKernel,
    LiveRankOneProjection,
    RegionalQwenKernel,
    greedy_generate,
    greedy_generate_stream,
)
from .kv_adapter import KVAlignmentAdapter
from .manifests import ManifestRegistry, RingManifest, TensorSignature
from .memory_paging import KVPageIndex, KVPageView
from .native_slab import (
    NREMHotPatchBridge,
    RingPageManager,
    StaticSlabAllocator,
    format_rank_one_payload,
    load_native,
)
from .sampling import SamplingConfig
from .rings import MetaRing, ObservationRing
from .slab_allocator import ExpertWeightPool, SlabExhausted, TensorSlab
from .training_guardrails import expert_orthogonality_loss, squared_cosine_penalty
from core.neural_os_control import IntentMatcher, SlabBackedGAIAControlPlane

__all__ = [
    "CouncilModel", "CouncilMoEBlock", "CouncilRing", "ExpertClusters",
    "RegionBridge", "RoutingState", "ScopeTracker", "cluster_experts", "convert_model",
    "ExpertWeightPool", "KVAlignmentAdapter", "KVPageIndex", "KVPageView",
    "RoutingInterrupted", "SlabExhausted", "TensorSlab",
    "RingPageManager", "StaticSlabAllocator", "NREMHotPatchBridge",
    "format_rank_one_payload", "load_native",
    "RegionalQwenKernel", "LiveRankOneProjection", "LiveAdaptedQwenKernel", "greedy_generate", "greedy_generate_stream",
    "CouncilEngine", "CouncilServingRuntime", "CouncilEngineConfig", "GenerationRequest", "GenerationResult",
    "IntentMatcher", "SlabBackedGAIAControlPlane", "SamplingConfig",
    "ManifestRegistry", "RingManifest", "TensorSignature",
    "MetaRing", "ObservationRing",
    "expert_orthogonality_loss", "squared_cosine_penalty",
]

