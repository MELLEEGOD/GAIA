"""Unified Council Serving Engine for moe2council.

Connects the neural OS control plane (SlabBackedGAIAControlPlane, IntentMatcher),
native fixed-slab memory management (StaticSlabAllocator), mid-generation rank-1
weight adaptation on live CUDA graphs (LiveAdaptedQwenKernel, LiveRankOneProjection),
and non-blocking background knowledge seeding (NREMHotPatchBridge).
"""

from __future__ import annotations

from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import gc
import logging
import math
import weakref
from threading import Lock, RLock, get_ident
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn

from core.neural_os_control import (
    DEFAULT_SLAB_PAGE_BYTES,
    IntentMatcher,
    ObsidianRingGraph,
    SlabBackedGAIAControlPlane,
)
from .sampling import SamplingConfig, stopped_text, validate_stop
from .text_intents import encode_intent_text, encode_intent_tokens, intent_idf
from .generation_kernel import (
    LiveAdaptedQwenKernel,
    LiveRankOneProjection,
    greedy_generate,
    greedy_generate_stream,
)
from .native_slab import (
    NREMHotPatchBridge,
    StaticSlabAllocator,
    format_rank_one_payload,
    load_native,
)

logger = logging.getLogger(__name__)


@dataclass
class CouncilEngineConfig:
    """Configuration for the unified CouncilEngine serving runtime."""

    capacity: int = 512
    page_size: int = 16
    regions: int = 3
    backend: str = "native"
    slab_page_bytes: int = DEFAULT_SLAB_PAGE_BYTES
    eviction_threshold: float = 0.05
    target_layers: Sequence[int] = (-1,)
    target_projs: Sequence[str] = ("down_proj",)
    target_submodule: Optional[str] = None
    trigger_mode: str = "exact"
    scaling: float = 1.0
    rank: int = 1
    device: Optional[str] = None
    max_new_tokens: int = 64
    eos_token_ids: Sequence[int] = ()
    auto_intent: bool = False
    min_similarity: Optional[float] = None
    min_margin: Optional[float] = None
    max_active_sessions: int = 1
    max_offloaded_sessions: int = 8
    max_host_bytes: int = 256 * 1024 * 1024
    kv_offload_dtype: str = "fp16"
    speculative_lookup: bool = False
    speculative_k: int = 4


@dataclass
class GenerationRequest:
    """Request payload submitted to CouncilEngine."""

    prompt: Optional[str] = None
    input_ids: Optional[torch.Tensor] = None
    query_embedding: Optional[Sequence[float]] = None
    intent_label: Optional[str] = None
    max_new_tokens: Optional[int] = None
    trigger: Optional[int] = None
    eos_token_ids: Optional[Sequence[int]] = None
    stream: bool = False
    session_id: Optional[str] = None
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    seed: Optional[int] = None
    logit_bias: Optional[dict] = None
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    logprobs: bool = False
    top_logprobs: int = 0
    response_format: Optional[dict] = None
    logprob_records: List[dict] = field(default_factory=list, init=False)
    _constraint: Any = field(default=None, init=False, repr=False)
    stop: Optional[Union[str, Sequence[str]]] = None
    intent_text: Optional[str] = None
    finish_reason: Optional[str] = field(default=None, init=False)
    shared_prefix: Sequence[int] = ()
    prompt_cache_key: Optional[str] = None
    speculative_lookup: Optional[bool] = None
    speculative_k: Optional[int] = None
    cached_tokens: int = field(default=0, init=False)


@dataclass
class GenerationResult:
    """Response returned by CouncilEngine."""

    tokens: List[int]
    text: Optional[str] = None
    active_ring: int = 0
    routed_ring: Optional[int] = None
    intent_similarity: float = 0.0
    is_new_ring: bool = False
    handoffs: List[Dict[str, Any]] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    finish_reason: str = "length"
    logprobs: Optional[List[dict]] = None


class CouncilEngine:
    """Unified council serving runtime connecting all moe2council subsystems.

    Subsystems unified:
    1. Control Plane & Routing: IntentMatcher and SlabBackedGAIAControlPlane with
       ObsidianRingGraph routing and dynamic ring genesis.
    2. Slab Memory: Fixed 2 GB pool partitioned into uniform pages via StaticSlabAllocator.
    3. CUDA Graph Generation: LiveAdaptedQwenKernel and LiveRankOneProjection with
       device-native position gating and stable memory addresses.
    4. Non-Blocking Adaptation: NREMHotPatchBridge managing isolated producer stream
       updates, monotonic version tracking, and stream-ordered asynchronous transfers.
    5. Clean Eviction & Recycling: Scrubbing and zeroing of adapter weight slices and
       version markers whenever a ring slab is evicted or recycled.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Optional[Any] = None,
        config: Optional[CouncilEngineConfig] = None,
        *,
        allocator: Optional[Any] = None,
        worker: Optional[Any] = None,
        control_plane: Optional[SlabBackedGAIAControlPlane] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or CouncilEngineConfig()
        for name, maximum, minimum in (("min_similarity", 1., -1.), ("min_margin", 2., 0.)):
            value = getattr(self.config, name)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= maximum):
                raise ValueError(f"Invalid router {name}")
        if type(self.config.rank) is not int or self.config.rank < 1:
            raise ValueError("Adapter rank must be a positive integer")
        if not math.isfinite(self.config.scaling):
            raise ValueError("Adapter scaling must be finite")
        self._patch_lock = RLock()
        self._request_ring = None
        self._publication_epoch = 0
        self._weights_revision = 0
        from .speculative import validate_lookup
        validate_lookup(self.config.speculative_lookup, self.config.speculative_k)
        self.speculative_stats = dict(drafted=0, accepted=0, target_steps=0, generated=0)
        self._patch_count = 0
        self._token_vocabulary = None
        if self.config.kv_offload_dtype not in ("fp16", "int8"):
            raise ValueError("kv_offload_dtype must be fp16 or int8")
        for name in ("max_active_sessions", "max_offloaded_sessions", "max_host_bytes"):
            value = getattr(self.config, name)
            if type(value) is not int or value < (1 if name == "max_active_sessions" else 0):
                raise ValueError(f"Invalid {name}")

        # Device determination
        if self.config.device is not None:
            self.device = torch.device(self.config.device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda", torch.cuda.current_device())
        else:
            self.device = torch.device("cpu")

        # Fallback backend if running on CPU or native is not compiled
        self.backend = self.config.backend
        if self.device.type != "cuda":
            self.backend = "torch"
        elif self.backend == "native":
            try:
                load_native()
            except Exception as e:
                logger.warning(
                    "Native slab extension not available; falling back to torch backend: %s", e
                )
                self.backend = "torch"

        # Initialize or inherit StaticSlabAllocator
        self.allocator = allocator
        if self.allocator is None and self.device.type == "cuda" and self.backend == "native":
            try:
                self.allocator = StaticSlabAllocator(self.config.slab_page_bytes)
            except Exception as e:
                logger.warning("Could not instantiate native StaticSlabAllocator: %s", e)
                self.allocator = None

        # Control plane & intent routing
        if control_plane is not None:
            self.control_plane = control_plane
            self.ring_graph = control_plane.graph
            self.intent_matcher = getattr(control_plane, "intent_matcher", IntentMatcher())
        else:
            self.ring_graph = ObsidianRingGraph(num_rings=self.config.regions)
            self.intent_matcher = IntentMatcher()
            self.control_plane = SlabBackedGAIAControlPlane(
                ring_graph=self.ring_graph,
                slab_allocator=self.allocator,
                eviction_threshold=self.config.eviction_threshold,
                intent_matcher=self.intent_matcher,
            )

        # Non-blocking NREM Hot-Patch Bridge
        self.hot_patch_bridge = NREMHotPatchBridge(
            allocator=self.allocator if self.allocator is not None else self.control_plane,
            worker=worker,
            device=self.device,
        )

        # Inspect model dimensions and calculate adapter slice layout
        self._adapter_layouts: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self._total_adapter_numel = self._calculate_adapter_layout()
        page_bytes = getattr(self.allocator, "page_bytes", None)
        if page_bytes is not None and self._total_adapter_numel * 2 > page_bytes:
            raise ValueError("Adapter layout exceeds the physical slab page")

        # Ring slab memory views: {ring_id -> tensor_view}
        self._ring_pages: Dict[int, torch.Tensor] = {}

        # Per-adapter monotonic version tracking: (ring_id, target_layer, target_proj) -> float
        self._adapter_versions: Dict[Tuple[int, int, str], float] = {}
        from .nrem_updates import AdapterHistory
        self.adapter_history = AdapterHistory(self._adapter_layouts)
        self._nrem_updates = None

        # Multi-turn persistent sessions: session_id -> {"kernel": kernel, "ring_id": ring_id, "active": True}
        self._sessions: Dict[str, Dict[str, Any]] = {}
        from .session_cache import SessionCacheManager
        self.session_cache = SessionCacheManager(self)
        self._intent_labels: Dict[str, int] = {}
        self._intent_seed_texts: Dict[str, List[str]] = {}
        self._intent_idf = {}
        self._generation_lock = Lock()

        # Acquire initial slab leases for all base rings (0 .. regions - 1)
        self._initialize_base_rings()

        # Wrap control_plane.evict_ring_slab so that any eviction cleanly resets
        # adapter factor slices and version markers before releasing the slab lease
        self._install_clean_eviction_hook()

        # Active kernel reference when inside a session
        self._active_kernel: Optional[LiveAdaptedQwenKernel] = None
        self.modular_ring = None

    def enable_modular_ring(self, sheet, slots=2):
        """Opt in before serving; existing LoRA checkpoints keep their own layout."""
        from .modular_ring import ActiveRing
        with self._generation_context(), self._patch_lock, self.compute_stream_context():
            if self.session_cache.slots or self.modular_ring is not None:
                raise RuntimeError("Enable modular rings before the first session")
            weight = self.model.model.embed_tokens.weight
            if (sheet.spec.layers != len(self.model.model.layers) or sheet.spec.hidden_size != weight.shape[1]
                    or weight.dtype != torch.float16):
                raise ValueError("Sheet must match all layers of an FP16 common model")
            self.modular_ring = ActiveRing(sheet, slots, device=weight.device)
        return self.modular_ring

    def materialize_ring(self, plans):
        """Council publication boundary; no routing or transfers occur in decode."""
        with self._generation_context(), self._patch_lock, self.compute_stream_context():
            if self.modular_ring is None:
                raise RuntimeError("Enable a modular ring first")
            result = self.modular_ring.materialize_ring(plans)
            if not result["cache_hit"]:
                self._weights_revision += 1
            return result

    def _resolve_submodule(self, layer: nn.Module, proj_name: str) -> nn.Module:
        if self.config.target_submodule is not None:
            return getattr(layer, self.config.target_submodule)
        if hasattr(layer, "mlp") and hasattr(layer.mlp, proj_name):
            return layer.mlp
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, proj_name):
            return layer.self_attn
        if hasattr(layer, proj_name):
            return layer
        raise AttributeError(f"Could not locate projection {proj_name!r} on layer {layer}")

    def _calculate_adapter_layout(self) -> int:
        """Calculate non-overlapping offsets for multi-layer, multi-projection adapters."""
        offset, seen = 0, set()
        layers = self.model.model.layers
        if not self.config.target_layers or not self.config.target_projs:
            raise ValueError("Configure at least one adapter layer and projection")
        for layer_idx in self.config.target_layers:
            if type(layer_idx) is not int or not -len(layers) <= layer_idx < len(layers):
                raise ValueError("Adapter target layer is out of range")
            layer = layers[layer_idx]
            for proj_name in self.config.target_projs:
                key = (layer_idx % len(layers), proj_name)
                if key in seen:
                    raise ValueError("Adapter targets must refer to distinct projections")
                seen.add(key)
                parent = self._resolve_submodule(layer, proj_name)
                orig = getattr(parent, proj_name)
                in_feat = orig.in_features if hasattr(orig, "in_features") else orig.weight.shape[1]
                out_feat = orig.out_features if hasattr(orig, "out_features") else orig.weight.shape[0]
                numel = self.config.rank * (in_feat + out_feat) + 1
                self._adapter_layouts[(layer_idx, proj_name)] = {
                    "offset": offset,
                    "in_features": in_feat,
                    "out_features": out_feat,
                    "numel": numel,
                }
                offset += numel
        return offset

    def _initialize_base_rings(self) -> None:
        """Acquire slab leases for all static base rings."""
        for ring_id in range(self.config.regions):
            self.acquire_ring(ring_id)

    def acquire_ring(self, ring_id: int) -> Optional[torch.Tensor]:
        """Bind a physical slab page to ring_id and register its tensor view."""
        with self._patch_lock, self.control_plane._dynamic_ring_lock:
            entry = self.control_plane.slab_entry(ring_id)
            if entry is not None:
                view = entry.tensor_view
            else:
                result = self.control_plane.acquire_ring_slab(ring_id)
                if result is not None:
                    _, view = result
                elif self.device.type == "cpu" or self.allocator is None:
                    view = torch.zeros(max(self._total_adapter_numel, 1024), dtype=torch.float16, device=self.device)
                else:
                    return None
            if view.numel() < self._total_adapter_numel:
                self.control_plane.evict_ring_slab(ring_id)
                raise ValueError("Adapter layout exceeds the physical slab page")
            fresh = ring_id not in self._ring_pages
            self._ring_pages[ring_id] = view
            if fresh:
                with self.compute_stream_context():
                    payload = self.adapter_history.prepare(view[:self._total_adapter_numel])
                self.adapter_history.record(ring_id, payload, 'initial')
            self._weights_revision += 1
            self.control_plane._next_dynamic_ring_id = max(self.control_plane._next_dynamic_ring_id, ring_id + 1)
            return view

    def _install_clean_eviction_hook(self) -> None:
        """Hook into control_plane.evict_ring_slab to ensure clean factor and marker zeroing."""
        orig_evict = self.control_plane.evict_ring_slab

        def _clean_evict_wrapper(ring_id: int, *, force=False) -> bool:
            with self._patch_lock:
                # Routing owns the selected page even before an incoming session is published.
                if self._request_ring is not None and ring_id == self._request_ring:
                    return False
                if not force and ring_id in self._intent_labels.values():
                    return False
                if self._sessions and (ring_id < self.config.regions or any(
                        ring_id in session.get("rings", set()) for session in self._sessions.values())):
                    return False
                self._clean_ring_adapters_and_markers(ring_id)
                released = orig_evict(ring_id)
                if force:
                    self.intent_matcher.remove_prototype(ring_id)
                    for label in [label for label, ring in self._intent_labels.items() if ring == ring_id]:
                        self._intent_labels.pop(label)
                        self._intent_seed_texts.pop(label, None)
                return released

        self.control_plane.evict_ring_slab = _clean_evict_wrapper

    def _clean_ring_adapters_and_markers(self, ring_id: int) -> None:
        """Zero out all adapter factor slices and reset version markers for ring_id."""
        page_tensor = self._ring_pages.get(ring_id)
        if page_tensor is not None:
            self._weights_revision += 1
            @torch.inference_mode()
            def _zero_all():
                for layout in self._adapter_layouts.values():
                    off = layout["offset"]
                    num = layout["numel"]
                    if page_tensor.numel() >= off + num:
                        page_tensor[off : off + num].zero_()

            if (
                self.device.type == "cuda"
                and self.allocator is not None
                and hasattr(self.allocator, "run_on_compute_stream")
            ):
                self.allocator.run_on_compute_stream(_zero_all)
            else:
                _zero_all()

        # Reset per-adapter monotonic versions
        for (layer_idx, proj_name) in self._adapter_layouts.keys():
            self._adapter_versions[(ring_id, layer_idx, proj_name)] = 0.0

        # Reset version marker in hot patch bridge
        entry = self.control_plane.slab_entry(ring_id)
        if entry is not None:
            self.hot_patch_bridge.set_version(entry.page_id, 0.0)

        # Remove from local ring pages dict
        self._ring_pages.pop(ring_id, None)
        self.adapter_history.drop(ring_id)
        self.intent_matcher.remove_prototype(ring_id)

    def evict_ring(self, ring_id: int) -> bool:
        """Explicitly evict ring_id, zeroing its weights and resetting its version marker."""
        return self.control_plane.evict_ring_slab(ring_id, force=True)

    def recycle_ring(self, ring_id: int) -> Optional[torch.Tensor]:
        """Recycle ring_id: evict old lease (cleanly zeroing) and acquire a fresh slab lease."""
        self.evict_ring(ring_id)
        return self.acquire_ring(ring_id)

    def patch_bundle(self, ring_id: int, patches: Sequence[Dict[str, Any]], *,
                     version: Optional[float] = None, wait: bool = False,
                     timeout: Optional[float] = None, _feedback=None) -> Any:
        """Validate every adapter before publishing the bundle as one slab transfer.

        A is [rank, in], B is [out, rank]; rank-one vectors remain supported.
        Per-patch scaling is folded into B before FP16 validation. The configured
        engine scaling still applies to the resulting projection.
        """
        if not patches:
            raise ValueError("Use a nonempty adapter bundle")
        with self._patch_lock:
            page = self._ring_pages.get(ring_id)
            if page is None:
                raise RuntimeError(f"Ring {ring_id} has no live slab entry")
            if self._total_adapter_numel > page.numel():
                raise ValueError("Adapter bundle exceeds slab bounds")
            entry = self.control_plane.slab_entry(ring_id)
            epoch = self._publication_epoch
        prepared, seen = [], set()
        for patch in patches:
            key = (patch.get("target_layer", -1), patch.get("target_proj", "down_proj"))
            if key in seen:
                raise ValueError("Duplicate adapter in bundle")
            seen.add(key)
            layout = self._adapter_layouts.get(key)
            if layout is None:
                raise KeyError(f"No adapter layout configured for layer={key[0]}, proj={key[1]!r}")
            rank = self.config.rank
            if patch.get("rank", rank) != rank:
                raise ValueError("Patch rank must match the configured slab layout")
            a, b = torch.as_tensor(patch["a"]), torch.as_tensor(patch["b"])
            a_shapes = ((rank, layout["in_features"]),)
            b_shapes = ((layout["out_features"], rank),)
            if rank == 1:
                a_shapes += ((layout["in_features"],),)
                b_shapes += ((layout["out_features"],),)
            if tuple(a.shape) not in a_shapes or tuple(b.shape) not in b_shapes:
                raise ValueError("Adapter factors must match the configured rank and projection dimensions")
            scaling = float(patch.get("scaling", 1.0))
            if not math.isfinite(scaling):
                raise ValueError("Adapter scaling must be finite")
            # Own the validated CPU payload so queued work cannot see caller mutations.
            payload = format_rank_one_payload(a.detach(), b.detach().float() * scaling,
                                              version=1.0 if version is None else version,
                                              device="cpu").clone()
            off, num = layout["offset"], layout["numel"]
            if off < 0 or off + num > page.numel() or payload.numel() != num:
                raise ValueError("Adapter payload exceeds slab bounds")
            prepared.append((key, off, num, payload))

        @torch.inference_mode()
        def publish():
            with self._patch_lock:
                if self._publication_epoch != epoch:
                    raise RuntimeError("Council state changed before NREM publication")
                if _feedback is not None and _feedback['expected_revision'] != (self._publication_epoch, self._weights_revision):
                    raise RuntimeError('Adapter state changed while computing feedback; resubmit the episode')
                if self._ring_pages.get(ring_id) is not page:
                    raise RuntimeError("Adapter slab lease changed before publication")
                next_version = (max(self._adapter_versions.get((ring_id, *key), 0.0)
                                    for key, _, _, _ in prepared) + 1.0) if version is None else float(version)
                marker = torch.tensor(next_version, dtype=torch.float16)
                if not marker.isfinite():
                    raise ValueError("Adapter version must be finite in FP16")
                producer = self.hot_patch_bridge.producer_stream
                consumer = torch.cuda.current_stream(self.device) if producer is not None else None
                stream_context = torch.cuda.stream(producer) if producer is not None else nullcontext()
                complete = seen == set(self._adapter_layouts)
                with stream_context:
                    if producer is not None and not complete:
                        with self.compute_stream_context():
                            compute = (torch.cuda.current_stream(self.device)
                                       if self.backend == "native" else consumer)
                            producer.wait_stream(compute)
                    staging = (torch.empty(self._total_adapter_numel, dtype=page.dtype, device="cpu")
                               if complete else page[:self._total_adapter_numel].clone())
                    for _, off, num, payload in prepared:
                        payload = payload.clone()
                        payload[-1] = marker
                        staging[off:off + num].copy_(payload.to(staging.device))
                    history_payload = self.adapter_history.prepare(staging)
                    if complete and producer is not None:
                        staging = staging.pin_memory().to(self.device, non_blocking=True)
                    if entry is not None:
                        event = self.hot_patch_bridge.stage_and_patch_async(
                            entry.page_id, staging, expected_ring_id=ring_id, producer_stream=producer)
                        self.hot_patch_bridge.set_version(entry.page_id, next_version)
                    else:
                        page[:self._total_adapter_numel].copy_(staging)
                        event = None
                        if producer is not None:
                            event = torch.cuda.Event()
                            event.record(producer)
                if producer is not None and entry is None:
                    torch.cuda.current_stream(self.device).wait_event(event)
                for key, _, _, _ in prepared:
                    self._adapter_versions[(ring_id, *key)] = next_version
                self._weights_revision += 1
                self._patch_count += 1
                history_id = self.adapter_history.record(ring_id, history_payload, _feedback['source'] if _feedback else 'manual')
                if _feedback is not None:
                    _feedback['version'] = history_id
                return event

        worker = self.hot_patch_bridge.worker
        if worker is not None:
            if wait:
                return worker.submit_and_wait(publish, timeout=30.0 if timeout is None else timeout)
            future = Future()

            def background():
                if not future.set_running_or_notify_cancel():
                    return
                try:
                    future.set_result(publish())
                except BaseException as error:
                    future.set_exception(error)
                    raise

            worker.submit(background)
            return future
        event = publish()
        if wait and event is not None:
            event.synchronize()
        return event

    def submit_feedback(self, prompt, target_text, ring_id):
        return self._update_controller().submit(ring_id, prompt=prompt, target_text=target_text)

    def submit_rollback(self, ring_id, version):
        if type(version) is not int or version < 1:
            raise ValueError('version must be an available history ID')
        return self._update_controller().submit(ring_id, version=version)

    def _update_controller(self):
        from .nrem_updates import NREMUpdateController
        with self._patch_lock:
            if self._nrem_updates is None or self._nrem_updates.closed:
                self._nrem_updates = NREMUpdateController(self)
            return self._nrem_updates

    def nrem_status(self):
        with self._patch_lock:
            return dict(history=self.adapter_history.status(),
                        jobs=self._nrem_updates.status() if self._nrem_updates is not None else [])

    def close_nrem_updates(self):
        with self._patch_lock:
            controller = self._nrem_updates
        if controller is not None:
            controller.close()

    def patch_adapter(self, ring_id: int, a: torch.Tensor, b: torch.Tensor, *,
                      target_proj: str = "down_proj", target_layer: int = -1,
                      scaling: float = 1.0, version: Optional[float] = None,
                      wait: bool = False, timeout: Optional[float] = None) -> Any:
        """Publish one adapter through the same atomic bundle path."""
        return self.patch_bundle(ring_id, [dict(a=a, b=b, target_proj=target_proj,
                                              target_layer=target_layer, scaling=scaling)],
                                 version=version, wait=wait, timeout=timeout)

    def rollback_adapter(self, ring_id: int, *, target_proj: str = "down_proj", target_layer: int = -1,
                         wait: bool = False, timeout: Optional[float] = None) -> Any:
        """Clear an adapter and its marker without disturbing neighboring slices."""
        layout = self._adapter_layouts.get((target_layer, target_proj))
        if layout is None:
            raise KeyError(f"No adapter layout for layer={target_layer}, proj={target_proj!r}")
        return self.patch_adapter(ring_id, torch.zeros(self.config.rank, layout["in_features"]),
                                  torch.zeros(layout["out_features"], self.config.rank),
                                  target_layer=target_layer, target_proj=target_proj,
                                  version=0.0, wait=wait, timeout=timeout)

    def get_marker(self, ring_id: int, target_proj: str = "down_proj", target_layer: int = -1) -> float:
        """Read the live patch marker value from slab memory for the specified adapter."""
        layout = self._adapter_layouts.get((target_layer, target_proj))
        if layout is None or ring_id not in self._ring_pages:
            return 0.0
        page = self._ring_pages[ring_id]
        marker_offset = layout["offset"] + layout["numel"] - 1
        if page.numel() > marker_offset:
            with self.compute_stream_context():
                return float(page[marker_offset].item())
        return 0.0

    def create_kernel(self, trigger: Optional[int] = None) -> LiveAdaptedQwenKernel:
        """Create a LiveAdaptedQwenKernel instance configured with all target adapters."""
        def _make_kernel():
            kernel = LiveAdaptedQwenKernel(
                self.model,
                capacity=self.config.capacity,
                page_size=self.config.page_size,
                regions=self.config.regions,
                backend=self.backend,
                target_layers=self.config.target_layers,
                target_projs=self.config.target_projs,
                target_submodule=self.config.target_submodule,
                pages=self._ring_pages,
                trigger=trigger,
                trigger_mode=self.config.trigger_mode,
                scaling=self.config.scaling,
                rank=self.config.rank,
            )
            if self.modular_ring is not None:
                kernel.attach_modular_ring(self.modular_ring)
            return kernel

        if (
            self.device.type == "cuda"
            and self.backend == "native"
            and self.allocator is not None
            and hasattr(self.allocator, "run_on_compute_stream")
        ):
            return self.allocator.run_on_compute_stream(_make_kernel)
        return _make_kernel()

    def register_intent(self, label: str, ring_id: int, embedding: Sequence[float]) -> None:
        """Register a label and prototype for an existing adapter ring."""
        if not isinstance(label, str) or not label:
            raise ValueError("Use a nonempty intent label")
        if ring_id not in self._ring_pages:
            raise ValueError(f"No adapter slab for intent ring {ring_id}")
        with self._patch_lock:
            self.intent_matcher.register_prototype(ring_id, embedding)
            self._intent_labels[label] = ring_id
            self._intent_seed_texts.pop(label, None)

    def register_intent_text(self, label, seed_texts, *, ring_id=None):
        """Register a natural-language prototype, optionally selecting its ring."""
        return self.register_intents([dict(label=label, seed_texts=seed_texts, ring_id=ring_id)])[0]["ring_id"]

    def register_intents(self, prototypes):
        """Register a batch of text or vector prototypes after validating every entry."""
        if not isinstance(prototypes, (list, tuple)) or not prototypes:
            raise ValueError("Use a nonempty list of intent prototypes")
        prepared, labels, dimensions = [], set(), set()
        for prototype in prototypes:
            if not isinstance(prototype, dict):
                raise ValueError("Each intent prototype must be an object")
            label, ring = prototype.get("label"), prototype.get("ring_id")
            if not isinstance(label, str) or not label or label in labels:
                raise ValueError("Use distinct nonempty intent labels")
            if ring is not None and (type(ring) is not int or not 0 <= ring < 2**31):
                raise ValueError("ring_id must be a nonnegative signed 32-bit integer")
            labels.add(label)
            seeds = prototype.get("seed_texts")
            if sum(prototype.get(key) is not None for key in ("seed_texts", "embedding", "prototypes")) != 1:
                raise ValueError("Supply exactly one of seed_texts, embedding or prototypes")
            if seeds is not None:
                if not isinstance(seeds, (str, list, tuple)) or not seeds:
                    raise ValueError("Use a nonempty list of seed texts")
                seeds = [seeds] if isinstance(seeds, str) else list(seeds)
                vectors = [encode_intent_text(self.model, self.tokenizer, text) for text in seeds]
            else:
                embeddings = prototype.get("prototypes", [prototype.get("embedding")])
                if not isinstance(embeddings, (list, tuple)) or not embeddings:
                    raise ValueError("prototypes must be a nonempty list of vectors")
                if any(not isinstance(embedding, (list, tuple)) for embedding in embeddings):
                    raise ValueError("embedding must be a nonempty numeric vector")
                try:
                    vectors = [[float(value) for value in embedding] for embedding in embeddings]
                except (TypeError, ValueError, OverflowError):
                    raise ValueError("embedding must be a nonempty finite numeric vector") from None
            for vector in vectors:
                if not vector or any(not math.isfinite(value) for value in vector):
                    raise ValueError("embedding must be a nonempty finite numeric vector")
                dimensions.add(len(vector))
            prepared.append((label, ring, vectors, seeds))
        with self._patch_lock:
            existing = self.intent_matcher.prototype_snapshot()
            dimensions.update(len(vector) for vector in existing.values())
            if len(dimensions) != 1:
                raise ValueError("Intent embedding dimension does not match the routing catalog")
            seed_catalog = dict(self._intent_seed_texts)
            for label, _, _, seeds in prepared:
                seed_catalog.pop(label, None)
                if seeds is not None:
                    seed_catalog[label] = seeds
            weights = intent_idf(self.tokenizer, [text for texts in seed_catalog.values() for text in texts],
                                 [label for label, texts in seed_catalog.items() for text in texts])
            text_vectors = {label: [encode_intent_text(self.model, self.tokenizer, text, weights) for text in texts]
                            for label, texts in seed_catalog.items()}
            registered = []
            for label, ring, vectors, seeds in prepared:
                vectors = text_vectors.get(label, vectors)
                if ring is None:
                    ring = self._intent_labels.get(label)
                if ring is None:
                    ring, _, _ = self.control_plane.route_intent(vectors[0], intent_label=label)
                if ring not in self._ring_pages and self.acquire_ring(ring) is None:
                    raise BufferError("No slab available for intent registration")
                self.register_intent(label, ring, vectors[0])
                self.intent_matcher.register_prototypes(ring, vectors)
                if seeds is not None:
                    self._intent_seed_texts[label] = seeds
                registered.append(dict(label=label, ring_id=ring))
            for label, vectors in text_vectors.items():
                self.intent_matcher.register_prototypes(self._intent_labels[label], vectors)
            self._intent_idf = weights
            return registered

    def match_text_intent(self, vector):
        decision = self.intent_decision(vector)
        return decision['ring_id'], decision['similarity']

    def intent_decision(self, vector):
        """Report threshold abstention separately from an accepted base prototype."""
        ranked = self.intent_matcher.ranked_matches(vector)
        if not ranked:
            return dict(ring_id=0, similarity=0., abstained=True)
        ring, score = ranked[0]
        minimum = self.config.min_similarity if self.config.min_similarity is not None else self.intent_matcher.match_threshold
        margin = self.config.min_margin or 0.
        if score < minimum or len(ranked) > 1 and score - ranked[1][1] < margin:
            return dict(ring_id=0, similarity=score, abstained=True)
        return dict(ring_id=ring, similarity=score, abstained=False)

    def list_intents(self):
        with self._patch_lock:
            prototypes = self.intent_matcher.prototype_snapshot()
            subprototypes = self.intent_matcher.subprototype_snapshot()
            rows = [dict(label=label, ring_id=ring, embedding=prototypes.get(ring),
                         prototypes=subprototypes.get(ring),
                         seed_texts=list(self._intent_seed_texts[label]) if label in self._intent_seed_texts else None,
                         resident=ring in self._ring_pages)
                    for label, ring in sorted(self._intent_labels.items())]
            named = set(self._intent_labels.values())
            rows.extend(dict(label=None, ring_id=ring, embedding=vector, seed_texts=None,
                             resident=ring in self._ring_pages) for ring, vector in prototypes.items() if ring not in named)
            return rows

    def _request_kernel(self, request):
        routed_ring, similarity, is_new_ring = None, 0.0, False
        query = request.query_embedding
        if query is None and request.intent_label is None and (self.config.auto_intent or request.intent_text is not None):
            text = request.intent_text if request.intent_text is not None else request.prompt
            query = (encode_intent_text(self.model, self.tokenizer, text, self._intent_idf) if text is not None
                     else encode_intent_tokens(self.model, request.input_ids.detach().cpu().reshape(-1).tolist(), self._intent_idf))
        if query is not None:
            if request.intent_label is None and (self.config.min_margin is not None or self.config.min_similarity is not None):
                routed_ring, similarity = self.match_text_intent(query)
            else:
                routed_ring, similarity, is_new_ring = self.control_plane.route_intent(
                    query, intent_label=request.intent_label)
            if routed_ring not in self._ring_pages:
                self.acquire_ring(routed_ring)
            if request.intent_label is not None:
                self._intent_labels[request.intent_label] = routed_ring
        elif request.intent_label is not None:
            try:
                routed_ring = self._intent_labels[request.intent_label]
            except KeyError:
                raise ValueError(f"Unknown intent label {request.intent_label!r}") from None
            if routed_ring not in self._ring_pages:
                raise ValueError(f"Intent {request.intent_label!r} has no resident adapter slab")
            similarity = 1.0

        if routed_ring is None:
            for ring in range(self.config.regions):
                if ring not in self._ring_pages:
                    if self.acquire_ring(ring) is None:
                        raise BufferError("No adapter page available for base routing")
        session = self._sessions.get(request.session_id) if request.session_id is not None else None
        with self._patch_lock, self.compute_stream_context():
            self._request_ring = routed_ring
            legacy = session is not None and session.get("kernel") is not None and not self.session_cache.owns(session["kernel"])
            kernel = session["kernel"] if legacy else self.session_cache.acquire(request.session_id)
            kernel.select_intent(routed_ring)
            if request.trigger is not None:
                for adapter in kernel.adapters:
                    adapter.set_trigger(request.trigger)
        if request.session_id is not None:
            if session is None:
                kernel.allow_reentry = True
                session = {"kernel": kernel, "active": True, "rings": set(), "token_history": []}
                self._sessions[request.session_id] = session
            session["kernel"] = kernel
            session["ring_id"] = routed_ring
            if routed_ring is not None:
                session["rings"].add(routed_ring)
        return kernel, routed_ring, similarity, is_new_ring

    def compute_stream_context(self):
        """Context manager for running operations on the compute stream with lock safety."""
        if (
            self.device.type == "cuda"
            and self.backend == "native"
            and self.allocator is not None
            and hasattr(self.allocator, "compute_stream_context")
        ):
            return self.allocator.compute_stream_context()
        return self._patch_lock

    @contextmanager
    def _checkpoint_context(self):
        with self._generation_context(), self._patch_lock, self.control_plane._dynamic_ring_lock, self.compute_stream_context():
            yield

    def save_checkpoint(self, path, *, ring_id=None, directory=None):
        """Save committed adapter/catalog state with atomic file replacement."""
        from .checkpoints import save_engine_checkpoint
        return save_engine_checkpoint(self, path, ring_id=ring_id, directory=directory)

    def load_checkpoint(self, path, *, directory=None):
        """Validate the complete checkpoint before changing live state."""
        from .checkpoints import load_engine_checkpoint
        return load_engine_checkpoint(self, path, directory=directory)

    @contextmanager
    def _generation_context(self):
        # Model-wide replacement hooks cannot belong to overlapping requests.
        if not self._generation_lock.acquire(blocking=False):
            raise RuntimeError("CouncilEngine already has an active generation; close or finish its stream first")
        try:
            yield
        finally:
            with self._patch_lock:
                self._request_ring = None
            self._generation_lock.release()

    def close_session(self, session_id: str) -> None:
        """Close and clean up a persistent multi-turn session and its resources."""
        session = self._sessions.get(session_id)
        if session is not None and session.get("stream") is not None:
            if session["stream_thread"] != get_ident():
                raise RuntimeError("Close an active stream on its consuming thread")
            session["stream"].close()
        session = self._sessions.pop(session_id, None)
        if session is None:
            with self.compute_stream_context():
                self.session_cache.release(session_id)
            return
        kernel = session.get("kernel")
        ring_id = session.get("ring_id")
        managed = kernel is None or self.session_cache.owns(kernel)
        if managed:
            with self._patch_lock, self.compute_stream_context():
                self.session_cache.release(session_id)
            kernel = None
        if kernel is not None:
            if getattr(kernel, "_hook", None) is not None:
                try:
                    kernel.__exit__(None, None, None)
                except Exception:
                    pass

            # Break cyclic references on kernel and adapters
            if hasattr(kernel, "live_replacements") and isinstance(kernel.live_replacements, list):
                for target, name, original, adapter in kernel.live_replacements:
                    if hasattr(adapter, "kernel"):
                        adapter.kernel = None
                    if hasattr(adapter, "base"):
                        adapter.base = None
                    if hasattr(adapter, "a"):
                        adapter.a = None
                    if hasattr(adapter, "b"):
                        adapter.b = None
                    if hasattr(adapter, "pages"):
                        adapter.pages = None
                    if hasattr(adapter, "_page_tensor"):
                        adapter._page_tensor = None
                    if hasattr(adapter, "marker_tensor"):
                        adapter.marker_tensor = None
                kernel.live_replacements.clear()
            if hasattr(kernel, "modular_replacements"):
                kernel.modular_replacements.clear()

            if hasattr(kernel, "replacements") and isinstance(kernel.replacements, list):
                for attention, name, original, replacement in kernel.replacements:
                    if hasattr(replacement, "owner"):
                        replacement.owner = None
                    if hasattr(replacement, "manager"):
                        replacement.manager = None
                kernel.replacements.clear()

            if hasattr(kernel, "_adapters_by_key") and isinstance(kernel._adapters_by_key, dict):
                kernel._adapters_by_key.clear()

            if hasattr(kernel, "_original_modules") and isinstance(kernel._original_modules, (dict, list)):
                kernel._original_modules.clear()

            if hasattr(kernel, "adapters") and isinstance(kernel.adapters, list):
                try:
                    kernel.adapters.clear()
                except Exception:
                    pass

            kernel.adapter = None
            kernel.decode_graphs = None
            kernel._intent_decode_graph = None
            kernel._intent_decode_pages = []
            kernel._decode_logits = []
            kernel._intent_decode_logits = None
            kernel.last_decode_logits = None
            kernel.cache = None
            kernel._pointers = None
            kernel._managers = None
            kernel._graph_input = None
            kernel._graph_pos = None
            kernel.model = None

        for ring_id in session.get("rings", {ring_id}):
            if (ring_id is None or ring_id < self.config.regions
                    or any(ring_id in other.get("rings", set()) for other in self._sessions.values())):
                continue
            try:
                self.control_plane.evict_ring_slab(ring_id)
            except Exception:
                pass

        if not managed:
            gc.collect()

    def _prepare_request(self, request):
        self._lookup_options(request)
        sampling = SamplingConfig.from_request(request)
        if any(token >= self.model.config.vocab_size for token in sampling.logit_bias or {}):
            raise ValueError('logit_bias token ID is outside the model vocabulary')
        stops = validate_stop(request.stop)
        if stops and self.tokenizer is None:
            raise ValueError("Tokenizer required for text stop sequences")
        request.finish_reason = None
        if request.trigger is not None and (type(request.trigger) is not int or not -(2**63) <= request.trigger < 2**63):
            raise ValueError("Use a signed 64-bit integer trigger")
        if request.input_ids is not None:
            input_ids = request.input_ids
        elif request.prompt is not None:
            if self.tokenizer is None:
                raise ValueError("Tokenizer required when request specifies prompt string")
            input_ids = self.tokenizer.encode(request.prompt, return_tensors="pt")
        else:
            raise ValueError("GenerationRequest must supply either input_ids or prompt")

        max_new_tokens = self.config.max_new_tokens if request.max_new_tokens is None else request.max_new_tokens
        eos = self.config.eos_token_ids if request.eos_token_ids is None else request.eos_token_ids

        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("Use a positive integer token count")
        if (input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1
                or input_ids.dtype != torch.long):
            raise ValueError("Use a nonempty single prompt of integer token IDs")
        prefix = request.shared_prefix
        if request.prompt_cache_key is not None and (not isinstance(request.prompt_cache_key, str)
                or not 1 <= len(request.prompt_cache_key) <= 128):
            raise ValueError("prompt_cache_key must be a nonempty string of at most 128 characters")
        if not isinstance(prefix, (list, tuple)) or any(type(token) is not int for token in prefix):
            raise ValueError("Use integer shared prefix tokens")
        if prefix and (len(prefix) >= input_ids.shape[1] or input_ids[0, :len(prefix)].tolist() != list(prefix)):
            raise ValueError("Shared prefix must be a proper token prefix of the input")
        session = self._sessions.get(request.session_id)
        length = (session["kernel"].cache.get_seq_length() if session and session.get("kernel") is not None
                  else self.session_cache.offloaded[request.session_id].length if request.session_id in self.session_cache.offloaded else 0)
        if length + input_ids.shape[1] + max_new_tokens > math.ceil(self.config.capacity / self.config.page_size) * self.config.page_size:
            raise ValueError("Prompt plus generation exceeds the cache capacity")
        if prefix and length:
            raise ValueError("Shared prefixes require a fresh session")
        from .structured_output import JSONConstraint, TokenVocabulary, response_schema
        schema = response_schema(request.response_format)
        request._constraint = None
        request.logprob_records.clear()
        if schema is not None or request.logprobs:
            if self.tokenizer is None:
                raise ValueError('Tokenizer required for structured outputs or logprobs')
            if self._token_vocabulary is None:
                self._token_vocabulary = TokenVocabulary(self.tokenizer, self.model.config.vocab_size)
            if schema is not None:
                if request.stop:
                    raise ValueError('stop cannot truncate structured output; omit stop for JSON response formats')
                request._constraint = JSONConstraint(schema, self._token_vocabulary, max_new_tokens)
        request.cached_tokens = 0
        return input_ids.to(self.device), max_new_tokens, eos

    def _lookup_options(self, request):
        from .speculative import validate_lookup
        enabled = self.config.speculative_lookup if request.speculative_lookup is None else request.speculative_lookup
        k = self.config.speculative_k if request.speculative_k is None else request.speculative_k
        validate_lookup(enabled, k)
        return dict(speculative_lookup=enabled, speculative_k=k, speculative_stats=self.speculative_stats,
                    revision=lambda: self._weights_revision)

    def generate_stream(self, request: GenerationRequest) -> Iterator[int]:
        """Execute a streaming council generation request yielding token IDs."""
        def _stream_generator():
            with self._generation_context():
                input_ids, max_new_tokens, eos = self._prepare_request(request)

                is_persistent = request.session_id is not None
                kernel, _, _, _ = self._request_kernel(request)
                full_input_ids = input_ids
                try:
                    with self._patch_lock, self.compute_stream_context():
                        input_ids = self.session_cache.prepare_prefix(kernel, request, input_ids)
                except BaseException:
                    self.close_session(request.session_id)
                    raise

                if is_persistent:
                    self._sessions[request.session_id]["stream"] = stream_ref()
                    self._sessions[request.session_id]["stream_thread"] = get_ident()
                history = self._sessions[request.session_id].get("token_history", []) if is_persistent else []
                sampling_history = history + full_input_ids[0, :full_input_ids.shape[1] - input_ids.shape[1]].tolist()
                handoff_start = 0 if request.shared_prefix else len(kernel.handoffs)
                self.control_plane.begin_request()
                self._active_kernel = kernel
                generated = []
                tokens = None
                try:
                    with kernel:
                        with self.compute_stream_context():
                            if self.device.type == "cuda" and self.backend == "native":
                                if kernel.decode_graphs is None and kernel.cache.get_seq_length() == 0:
                                    kernel.prepare_decode_graphs()

                        tokens = greedy_generate_stream(
                            self.model, input_ids, kernel=kernel,
                            max_new_tokens=max_new_tokens, eos_token_ids=eos, sampling=SamplingConfig.from_request(request), sampling_history=sampling_history,
                            constraint=request._constraint, vocabulary=self._token_vocabulary, logprob_records=request.logprob_records,
                            **self._lookup_options(request),
                        )
                        request.finish_reason = "length"
                        while True:
                            with self.compute_stream_context():
                                try:
                                    token = next(tokens)
                                except StopIteration:
                                    break
                            generated.append(token)
                            stop_hit = bool(request.stop) and stopped_text(self.tokenizer, generated, validate_stop(request.stop))[1]
                            if token in eos or stop_hit or request._constraint is not None and request._constraint.complete:
                                request.finish_reason = "stop"
                            yield token
                            if stop_hit:
                                with self.compute_stream_context():
                                    tokens.close()
                                break

                        with self.compute_stream_context():
                            kernel.verify()
                        if kernel.handoffs[handoff_start:]:
                            transitions = [
                                [h.get("token_position", 0), -1 if h.get("previous_ring") is None else h["previous_ring"], h.get("active_ring", 0), h.get("context_page", 0)]
                                for h in kernel.handoffs[handoff_start:]
                            ]
                            region_probs = [1.0 / self.config.regions] * self.config.regions
                            self.control_plane.route(transitions, region_probabilities=region_probs)
                finally:
                    if tokens is not None:
                        with self.compute_stream_context():
                            tokens.close()
                    self._active_kernel = None
                    self.control_plane.end_request()
                    if is_persistent and request.session_id in self._sessions:
                        self._sessions[request.session_id].pop("stream", None)
                        if generated:
                            self._sessions[request.session_id]["token_history"] = history + full_input_ids[0].tolist() + generated[:-1]
                    if not is_persistent:
                        with self.compute_stream_context():
                            self.session_cache.release(None)

        stream = _stream_generator()
        stream_ref = weakref.ref(stream)
        return stream

    @torch.inference_mode()
    def generate(self, request: GenerationRequest) -> Union[GenerationResult, Iterator[int]]:
        """Execute a full council generation request with live adapter graph replay."""
        if request.stream:
            return self.generate_stream(request)
        with self._generation_context():
            return self._generate(request)

    def _generate(self, request: GenerationRequest) -> GenerationResult:
        input_ids, max_new_tokens, eos = self._prepare_request(request)

        # Begin control plane request session
        self.control_plane.begin_request()
        tokens: List[int] = []
        active_ring = 0
        routed_ring, similarity, is_new_ring = None, 0.0, False
        handoffs: List[Dict[str, Any]] = []
        metrics: Dict[str, Any] = {}

        try:
            # 2. Session retrieval or Intent routing through Predetermined Council
            is_persistent = request.session_id is not None
            kernel, routed_ring, similarity, is_new_ring = self._request_kernel(request)
            full_input_ids = input_ids
            try:
                with self._patch_lock, self.compute_stream_context():
                    input_ids = self.session_cache.prepare_prefix(kernel, request, input_ids)
            except BaseException:
                self.close_session(request.session_id)
                raise

            handoff_start = 0 if request.shared_prefix else len(kernel.handoffs)

            history = self._sessions[request.session_id].get("token_history", []) if is_persistent else []
            sampling_history = history + full_input_ids[0, :full_input_ids.shape[1] - input_ids.shape[1]].tolist()

            # 3. Create kernel & execute generation
            def _run_generation():
                self._active_kernel = kernel
                with kernel:
                    if self.device.type == "cuda" and self.backend == "native":
                        if kernel.decode_graphs is None and kernel.cache.get_seq_length() == 0:
                            kernel.prepare_decode_graphs()

                    if request.stop:
                        gen_tokens = []
                        iterator = greedy_generate_stream(self.model, input_ids, kernel=kernel,
                            max_new_tokens=max_new_tokens, eos_token_ids=eos, sampling=SamplingConfig.from_request(request), sampling_history=sampling_history,
                            constraint=request._constraint, vocabulary=self._token_vocabulary, logprob_records=request.logprob_records,
                            **self._lookup_options(request))
                        try:
                            for token in iterator:
                                gen_tokens.append(token)
                                if stopped_text(self.tokenizer, gen_tokens, validate_stop(request.stop))[1]:
                                    break
                        finally:
                            iterator.close()
                    else:
                        gen_tokens = greedy_generate(
                            self.model,
                            input_ids,
                            kernel=kernel,
                            max_new_tokens=max_new_tokens,
                            eos_token_ids=eos,
                            sampling=SamplingConfig.from_request(request),
                            sampling_history=sampling_history,
                            constraint=request._constraint, vocabulary=self._token_vocabulary, logprob_records=request.logprob_records,
                            **self._lookup_options(request),
                        )
                    try:
                        ver_metrics = kernel.verify()
                    except Exception as e:
                        ver_metrics = {"verification_error": str(e)}

                    return gen_tokens, ver_metrics, list(kernel.handoffs[handoff_start:]), kernel.active_ring

            try:
                if (
                    self.device.type == "cuda"
                    and self.backend == "native"
                    and self.allocator is not None
                    and hasattr(self.allocator, "run_on_compute_stream")
                ):
                    tokens, metrics, handoffs, act_ring = self.allocator.run_on_compute_stream(_run_generation)
                else:
                    with self.compute_stream_context():
                        tokens, metrics, handoffs, act_ring = _run_generation()

                active_ring = act_ring if act_ring is not None else (routed_ring or 0)
                if is_persistent:
                    self._sessions[request.session_id]["token_history"] = history + full_input_ids[0].tolist() + tokens[:-1]
            finally:
                self._active_kernel = None

            # 4. Route handoffs through ADDF and execute post-step eviction
            if handoffs:
                transitions = [
                    [h.get("token_position", 0), -1 if h.get("previous_ring") is None else h["previous_ring"], h.get("active_ring", 0), h.get("context_page", 0)]
                    for h in handoffs
                ]
                region_probs = [1.0 / self.config.regions] * self.config.regions
                self.control_plane.route(transitions, region_probabilities=region_probs)
        finally:
            self.control_plane.end_request()
            if request.session_id is None:
                with self.compute_stream_context():
                    self.session_cache.release(None)

        # 5. Decode text if tokenizer is present
        text = None
        if self.tokenizer is not None and tokens:
            text = self.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        stop_hit = False
        if self.tokenizer is not None and request.stop:
            text, stop_hit = stopped_text(self.tokenizer, tokens, validate_stop(request.stop))
        request.finish_reason = "stop" if (stop_hit or tokens and tokens[-1] in eos
            or request._constraint is not None and request._constraint.complete) else "length"
        return GenerationResult(
            tokens=tokens,
            finish_reason=request.finish_reason,
            text=text,
            active_ring=active_ring,
            routed_ring=routed_ring,
            intent_similarity=similarity,
            is_new_ring=is_new_ring,
            handoffs=handoffs,
            metrics=metrics,
            logprobs=request.logprob_records if request.logprobs else None,
        )


# Backward-compatible alias
CouncilServingRuntime = CouncilEngine
