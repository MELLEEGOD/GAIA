"""Inference-only, single-request Qwen2 interception with regional native pages.

Regions own ordered token pages, round-robin. They retain identical pretrained
K/V projection weights, preserving dense Qwen semantics. All earlier KV pages
remain visible to causal attention across handoffs; no cache is reset or mirrored.
"""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
from weakref import WeakKeyDictionary

import torch
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import Cache

from .sampling import SamplingConfig, TokenSampler
from .native_slab import RingPageManager, format_rank_one_payload, load_native


class _NativeStorageView:
    """Inspection adapter; writes and routing stay in the compiled owner."""

    def __init__(self, tensor):
        self.tensor = tensor
        self.dtype, self.device = tensor.dtype, tensor.device

    def storage(self):
        return self.tensor

    def pointer(self, page=0):
        if page != 0:
            raise ValueError("Inspect the bank base with page=0")
        return self.tensor.data_ptr()


@dataclass(frozen=True)
class HandoffManifest:
    token_position: int
    previous_ring: int | None
    active_ring: int
    context_page: int
    reason: str = "token_page_boundary"


def chunks(start, length, page_size):
    """Yield (physical page, row offset, input offset, count) in timeline order."""
    consumed = 0
    while consumed < length:
        position = start + consumed
        count = min(length - consumed, page_size - position % page_size)
        yield position // page_size, position % page_size, consumed, count
        consumed += count


class RegionalKVCache(Cache):
    """KV storage is the native slab itself, returned to attention through views.

    Native banks use [KV heads, capacity, head_dim]; reference banks use
    token-major pages. Both expose [1, KV heads, history, head_dim] to attention.
    Only newly produced K/V features are copied into their permanent locations.
    """

    def __init__(self, config, capacity, page_size, *, device, dtype, backend, regions=3):
        super().__init__()
        self.page_size = page_size
        self.pages = math.ceil(capacity / page_size)
        self.capacity = self.pages * page_size
        self.heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self._native = None
        self._graph_position = None
        if backend == "native":
            with torch.cuda.device(device):
                self._native = load_native().RegionalCache(
                    config.num_hidden_layers, self.heads, self.head_dim, config.hidden_size,
                    self.pages, page_size, regions, dtype == torch.float16)
            self.keys = [_NativeStorageView(self._native.bank(i, 0)) for i in range(config.num_hidden_layers)]
            self.values = [_NativeStorageView(self._native.bank(i, 1)) for i in range(config.num_hidden_layers)]
            self.positions = self._native.position_table()
            self.lengths = [0] * config.num_hidden_layers
            self.update_calls = 0
            return
        self.positions = torch.arange(self.capacity, device=device)
        width = self.heads * self.head_dim
        self.keys = [RingPageManager(self.pages, page_size, width, device=device, dtype=dtype,
                                    backend=backend) for _ in range(config.num_hidden_layers)]
        self.values = [RingPageManager(self.pages, page_size, width, device=device, dtype=dtype,
                                      backend=backend) for _ in self.keys]
        self.lengths = [0] * len(self.keys)
        self.update_calls = 0

    def get_seq_length(self, layer_idx=0):
        return self.lengths[layer_idx]

    def get_max_cache_shape(self):
        return self.capacity

    def bank_view(self, layer, kind):
        bank = (self.keys if kind == 0 else self.values)[layer].storage()
        return bank if self._native is not None else bank.view(self.capacity, self.heads, self.head_dim).transpose(0, 1)

    def restore_state(self, length, updates, projections, native_state=None):
        if not 0 <= length <= self.capacity or updates < 0 or projections < 0:
            raise ValueError("Invalid cache state")
        if self._native is not None:
            self._native.restore_state(native_state)
        self.lengths = [length] * len(self.keys)
        self.update_calls = updates

    def clear(self):
        if self._native is not None:
            self._native.clear()
        else:
            for bank in (*self.keys, *self.values):
                bank.storage().zero_()
        self.lengths = [0] * len(self.keys)
        self.update_calls = 0

    def step_positions(self, length):
        """Borrow read-only sequential positions once per model forward."""
        start = self.get_seq_length()
        if len(set(self.lengths)) != 1 or length < 1 or start + length > self.capacity:
            raise ValueError("Invalid sequential cache step")
        return self.positions[start:start + length]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if not 0 <= layer_idx < len(self.keys):
            raise ValueError("Invalid KV layer index")
        if self._native is not None:
            if self._graph_position is not None:
                return tuple(self._native.graph_update(layer_idx, key_states, value_states,
                                                       self._graph_position))
            positions = (cache_kwargs or {}).get("cache_position")
            try:
                result = self._native.update(layer_idx, key_states, value_states, positions)
            except RuntimeError as error:
                raise ValueError(str(error)) from error
            self.lengths[layer_idx] += key_states.shape[2]
            self.update_calls += 1
            return tuple(result)
        manager = self.keys[layer_idx]
        if (key_states.ndim != 4 or key_states.shape != value_states.shape
                or key_states.shape[:2] != (1, self.heads) or key_states.shape[-1] != self.head_dim
                or key_states.shape[2] < 1 or any(t.dtype != manager.dtype or t.device != manager.device
                                                or t.requires_grad for t in (key_states, value_states))):
            raise ValueError("Use matching single-batch inference KV states on the slab device/dtype")
        start, length = self.lengths[layer_idx], key_states.shape[2]
        if start + length > self.capacity:
            raise ValueError("Regional KV capacity exceeded")
        positions = (cache_kwargs or {}).get("cache_position")
        expected = self.positions[start:start + length]
        if positions is not None and positions.data_ptr() != expected.data_ptr() and (
                positions.shape != expected.shape or positions.dtype != expected.dtype
                or positions.device != expected.device or not torch.equal(positions, expected)):
            raise ValueError("Regional cache supports sequential append positions only")
        for source, bank in ((key_states, self.keys[layer_idx]), (value_states, self.values[layer_idx])):
            # Repack heads to token-major order without changing scalar precision.
            packed = source[0].transpose(0, 1).reshape(length, -1).contiguous()
            for page, offset, local, count in chunks(start, length, self.page_size):
                bank.activate(page)
                bank.write_rows(page, offset, packed[local:local + count])
        self.lengths[layer_idx] += length
        self.update_calls += 1

        def history(bank):
            return bank.storage().view(self.capacity, self.heads, self.head_dim)[
                :start + length].transpose(0, 1).unsqueeze(0)

        return history(self.keys[layer_idx]), history(self.values[layer_idx])

    def reorder_cache(self, beam_idx):
        raise NotImplementedError("Regional generation supports single-batch greedy decoding only")


class SlabLinear(nn.Module):
    """Pretrained K/V projection, computed by the native kernel on FP16 inputs."""

    def __init__(self, linear, owner):
        super().__init__()
        self.owner = owner
        self.manager = RingPageManager(owner.regions, linear.out_features, linear.in_features,
                                       device=linear.weight.device, dtype=linear.weight.dtype,
                                       backend=owner.backend)
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)
        for ring in range(owner.regions):
            self.manager.copy(ring, linear.weight.detach().contiguous())

    def forward(self, hidden):
        if self.owner.cache._native is not None:
            return self.owner.cache._native.project(self.manager._native, hidden, self.bias)
        if hidden.ndim != 3 or hidden.shape[0] != 1 or not hidden.is_contiguous():
            raise ValueError("Native Qwen interception requires contiguous single-batch hidden states")
        self.owner.projection_calls += 1
        return self.manager.routed_linear(hidden, self.bias, self.owner.position, self.owner.page_size)


class LiveRankOneProjection(nn.Module):
    """Live rank-r LoRA projection; the historical rank-one class name stays compatible.

    Wraps a base linear projection (e.g. an MLP down_proj) and applies rank-1 weight
    corrections:
        delta = (hidden @ a^T) @ b^T
    Factors `a` [rank, in_features] and `b` [out_features, rank] are fixed-address
    views into slab page memory (e.g. allocated via StaticSlabAllocator).

    Key architectural capabilities:
    - Fixed memory addresses: CUDA graphs captured with this module remain valid across
      mid-generation weight hot-patches via StaticSlabAllocator.atomic_hot_patch_slab.
    - Position-based gating: Pure device tensor comparison (torch.where) during CUDA
      graph replay avoids CPU-side branching and preserves graph execution.
    - Live patch marker tracking: Tracks the patch version marker stored at
      page[in_features + out_features] for stream telemetry and verification.
    """

    def __init__(
        self,
        base: nn.Module,
        page: Optional[Union[torch.Tensor, Any]] = None,
        kernel: Optional[Any] = None,
        trigger: Optional[Union[int, torch.Tensor]] = None,
        *,
        trigger_mode: str = "exact",
        marker_index: Optional[int] = None,
        offset: int = 0,
        scaling: float = 1.0,
        pages: Optional[Union[Dict[int, Any], Sequence[Any]]] = None,
        rank: int = 1,
    ):
        super().__init__()
        self.base = base
        self.kernel = kernel
        self.trigger = trigger
        self._trigger_value = None
        self._trigger_enabled = None
        self.trigger_mode = trigger_mode
        self.offset = offset
        self.scaling = scaling
        if type(rank) is not int or rank < 1:
            raise ValueError("Adapter rank must be a positive integer")
        self.rank = rank

        self.in_features = getattr(base, "in_features", None)
        self.out_features = getattr(base, "out_features", None)
        if self.in_features is None or self.out_features is None:
            weight = getattr(base, "weight", None)
            if weight is not None:
                self.out_features, self.in_features = weight.shape
            else:
                raise ValueError("Base module must expose in_features and out_features")

        self.marker_index = rank * (self.in_features + self.out_features) if marker_index is None else marker_index
        self.pages = pages
        self._page_tensor: Optional[torch.Tensor] = None
        self.a: Optional[torch.Tensor] = None
        self.b: Optional[torch.Tensor] = None
        self.marker_tensor: Optional[torch.Tensor] = None

        if page is not None:
            self.set_page(page)
        elif pages is not None:
            first = pages[0] if isinstance(pages, (list, tuple)) else next(iter(pages.values()))
            self.set_page(first)

    @property
    def numel_required(self) -> int:
        """Total slab elements required for rank-1 factors a, b, and the version marker."""
        return self.rank * (self.in_features + self.out_features) + 1

    def set_page(self, page: Union[torch.Tensor, Any]):
        """Bind a live fixed-slab page memory buffer to this projection."""
        tensor = getattr(page, "tensor_view", page)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Expected a torch.Tensor or object with tensor_view, got {type(page)}")

        if self.offset > 0:
            if tensor.numel() <= self.offset:
                raise ValueError(f"Offset {self.offset} exceeds tensor size {tensor.numel()}")
            tensor = tensor[self.offset:]

        min_elements = self.rank * (self.in_features + self.out_features)
        if tensor.numel() < min_elements:
            raise ValueError(
                f"Page slab tensor must contain at least {min_elements} elements, got {tensor.numel()}"
            )

        self._page_tensor = tensor
        split = self.rank * self.in_features
        self.a = tensor[:split].view(self.rank, self.in_features)
        self.b = tensor[split:min_elements]
        if self.rank != 1:
            self.b = self.b.view(self.out_features, self.rank)

        if tensor.numel() > self.marker_index:
            self.marker_tensor = tensor[self.marker_index:self.marker_index + 1]
        else:
            self.marker_tensor = None

    def set_ring(self, ring_id: int):
        """Switch active slab page when multi-ring pages are provided."""
        if self.pages is not None:
            if isinstance(self.pages, dict) and ring_id in self.pages:
                self.set_page(self.pages[ring_id])
            elif isinstance(self.pages, (list, tuple)) and 0 <= ring_id < len(self.pages):
                self.set_page(self.pages[ring_id])

    @property
    def page(self) -> Optional[torch.Tensor]:
        return self._page_tensor

    def get_marker(self) -> float:
        """Read the live patch marker value from slab memory."""
        if self._page_tensor is not None and self._page_tensor.numel() > self.marker_index:
            return float(self._page_tensor[self.marker_index].item())
        return 0.0

    @property
    def marker(self) -> float:
        return self.get_marker()

    @property
    def is_patched(self) -> bool:
        """Check whether a non-zero patch marker is currently set in slab memory."""
        return self.get_marker() != 0.0

    def update_marker(self, value: float):
        """Set the patch marker in slab memory."""
        if self._page_tensor is not None and self._page_tensor.numel() > self.marker_index:
            self._page_tensor[self.marker_index].fill_(value)

    def reset_weights(self):
        """Clear rank-1 factors and marker in the bound slab page."""
        if self._page_tensor is not None:
            limit = min(self.marker_index + 1, self._page_tensor.numel())
            self._page_tensor[:limit].zero_()

    def load_factors(self, a: torch.Tensor, b: torch.Tensor, marker: Optional[float] = None):
        """Copy factors a and b directly into the bound slab page."""
        if self._page_tensor is None or self.a is None or self.b is None:
            raise RuntimeError("Cannot load factors: No slab page bound to LiveRankOneProjection")
        a_view, b_view = a.reshape_as(self.a), b.reshape_as(self.b)
        payload = format_rank_one_payload(a_view, b_view, version=marker,
                                          device=self.page.device, dtype=self.page.dtype)
        split = self.a.numel()
        self.a.copy_(payload[:split].view_as(self.a))
        self.b.copy_(payload[split:split + self.b.numel()].view_as(self.b))
        if marker is not None and self.marker_tensor is not None:
            self.marker_tensor.fill_(marker)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        base_out = self.base(hidden)
        if self._page_tensor is None or self.trigger_mode == "disabled":
            return base_out

        position = None
        if self.kernel is not None:
            cache = getattr(self.kernel, "cache", None)
            if cache is not None:
                position = getattr(cache, "_graph_position", None)
            if position is None:
                position = getattr(self.kernel, "position", None)

        dynamic = self._trigger_value is not None
        if self.trigger_mode != "always" and (position is None or self.trigger is None and not dynamic):
            return base_out

        low_rank = F.linear(hidden, self.a)
        delta = low_rank * self.b if self.rank == 1 else F.linear(low_rank, self.b)
        if self.scaling != 1.0:
            delta = delta * self.scaling

        if self.trigger_mode == "always":
            return base_out + delta

        if dynamic:
            if not isinstance(position, torch.Tensor):
                position = torch.arange(position, position + hidden.shape[1], device=hidden.device).view(1, -1, 1)
            position = position.view(1, -1, 1)
            trigger = self._trigger_value
            cond = position >= trigger if self.trigger_mode == "ge" else position <= trigger if self.trigger_mode == "le" else position == trigger
            return torch.where(cond & self._trigger_enabled, base_out + delta, base_out)

        if isinstance(position, torch.Tensor):
            if self.trigger_mode == "exact":
                cond = (position == self.trigger)
            elif self.trigger_mode == "ge":
                cond = (position >= self.trigger)
            elif self.trigger_mode == "le":
                cond = (position <= self.trigger)
            else:
                cond = (position == self.trigger)
            return torch.where(cond, base_out + delta, base_out)
        else:
            if hidden.shape[1] > 1 and isinstance(self.trigger, int):
                token_positions = torch.arange(
                    position, position + hidden.shape[1], device=hidden.device
                )
                if self.trigger_mode == "exact":
                    cond = (token_positions == self.trigger).view(1, -1, 1)
                elif self.trigger_mode == "ge":
                    cond = (token_positions >= self.trigger).view(1, -1, 1)
                elif self.trigger_mode == "le":
                    cond = (token_positions <= self.trigger).view(1, -1, 1)
                else:
                    cond = (token_positions == self.trigger).view(1, -1, 1)
                return torch.where(cond, base_out + delta, base_out)
            else:
                if self.trigger_mode == "exact":
                    active = (position == self.trigger)
                elif self.trigger_mode == "ge":
                    active = (position >= self.trigger)
                elif self.trigger_mode == "le":
                    active = (position <= self.trigger)
                else:
                    active = (position == self.trigger)
                return (base_out + delta) if active else base_out

    def enable_dynamic_trigger(self):
        if self.trigger_mode in ("always", "disabled"):
            return
        self._trigger_value = torch.zeros((), device=self.page.device, dtype=torch.long)
        self._trigger_enabled = torch.zeros((), device=self.page.device, dtype=torch.bool)
        self.set_trigger(self.trigger)

    def set_trigger(self, trigger):
        self.trigger = trigger
        if self._trigger_value is not None:
            self._trigger_value.fill_(0 if trigger is None else trigger)
            self._trigger_enabled.fill_(trigger is not None)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"trigger={self.trigger}, trigger_mode={self.trigger_mode!r}, "
            f"has_page={self._page_tensor is not None}, marker={self.get_marker()}"
        )


class RegionalQwenKernel:
    """Temporarily bind embeddings, pretrained K/V projections and real KV updates.

    Own one model/request on its construction stream. Do not run other requests,
    mutate weights, train, or save the intercepted model inside this context.
    Original modules and embedding behavior are restored on exit, including errors.
    """

    def __init__(self, model, *, capacity, page_size=16, regions=3, backend="native", on_handoff=None):
        if any(type(n) is not int or n < 1 for n in (capacity, page_size, regions)):
            raise ValueError("Use positive capacity, page size and region count")
        if (model.config.model_type != "qwen2" or model.training
                or getattr(model.config, "sliding_window", None) is not None
                and getattr(model.config, "use_sliding_window", False)):
            raise ValueError("Use an eval-mode Qwen2/2.5 dense model without sliding-window attention")
        weight = model.model.embed_tokens.weight
        if weight.dtype not in (torch.float16, torch.float32):
            raise ValueError("Model must use FP16 or FP32")
        self.model, self.backend = model, backend
        self.page_size, self.regions = page_size, regions
        self.position, self.active_ring = 0, None
        self.handoffs, self.projection_calls = [], 0
        self.on_handoff = on_handoff
        self.cache = RegionalKVCache(model.config, capacity, page_size, device=weight.device,
                                     dtype=weight.dtype, backend=backend, regions=regions)
        if self.cache._native is not None:
            self.context = _NativeStorageView(self.cache._native.context_storage())
        else:
            self.context = RingPageManager(math.ceil(capacity / page_size), page_size, weight.shape[1],
                                           device=weight.device, dtype=weight.dtype, backend=backend)
        self.replacements = []
        self.live_replacements = []
        self.modular_replacements = []
        self._modular_ring = None
        self._modular_graphs = WeakKeyDictionary()
        self.current_ring = None
        # Prepare everything before altering the model, so allocation failure is atomic.
        for layer in model.model.layers:
            attention = layer.self_attn
            for name in ("k_proj", "v_proj"):
                original = getattr(attention, name)
                if not isinstance(original, nn.Linear) or original.weight.dtype != weight.dtype:
                    raise ValueError("Expected native Qwen Linear projections matching embedding precision")
                self.replacements.append((attention, name, original, SlabLinear(original, self)))
        self._hook = None
        self._used = False
        self.allow_reentry = False
        self.decode_graphs = None
        self.intent_ring = None
        self._intent_decode_graph = None
        self._intent_decode_pages = []
        self._decode_logits = []
        self._intent_decode_logits = None
        self.last_decode_logits = None
        self._logit_buffer = None
        self._lookup_graphs = {}
        self.last_was_graph = False
        self._managed_staging = False
        self._graph_input = self._graph_pos = None
        self._pointers = self.pointers()

    def managers(self):
        return [self.context, *self.cache.keys, *self.cache.values,
                *(replacement.manager for _, _, _, replacement in self.replacements)]

    def pointers(self):
        return [manager.pointer(0) for manager in self.managers()]

    def attach_live_rank_one(
        self,
        target_module: nn.Module,
        attr_name: str = "down_proj",
        page: Optional[Union[torch.Tensor, Any]] = None,
        trigger: Optional[Union[int, torch.Tensor]] = None,
        *,
        trigger_mode: str = "exact",
        marker_index: Optional[int] = None,
        offset: int = 0,
        scaling: float = 1.0,
        pages: Optional[Union[Dict[int, Any], Sequence[Any]]] = None,
        rank: int = 1,
    ) -> LiveRankOneProjection:
        """Attach a LiveRankOneProjection adapter to target_module.<attr_name>.

        Substitutes the original projection with LiveRankOneProjection while this
        kernel context is active, cleanly capturing/replaying CUDA graphs with the live
        adapter and restoring the original module on exit.
        """
        original = getattr(target_module, attr_name)
        if isinstance(original, LiveRankOneProjection):
            if page is not None:
                original.set_page(page)
            if pages is not None:
                original.pages = pages
            if trigger is not None:
                original.trigger = trigger
            original.trigger_mode = trigger_mode
            return original

        adapter = LiveRankOneProjection(
            original,
            page=page,
            kernel=self,
            trigger=trigger,
            trigger_mode=trigger_mode,
            marker_index=marker_index,
            offset=offset,
            scaling=scaling,
            pages=pages,
            rank=rank,
        )
        self.live_replacements.append((target_module, attr_name, original, adapter))
        if self._used and self._hook is not None:
            setattr(target_module, attr_name, adapter)
        return adapter

    def _embed(self, module, args, output):
        if output.shape[0] != 1 or output.ndim != 3:
            raise ValueError("Use a single unpadded prompt")
        if self.cache._graph_position is not None:
            return self.cache._native.graph_context(output, self.cache._graph_position)
        self.position = self.cache.get_seq_length()
        if self.intent_ring is not None:
            self._record_handoff(self.position, self.intent_ring, "intent_selection")
            for _, _, _, adapter in self.live_replacements:
                adapter.set_ring(self.intent_ring)
        else:
            for page, _, local, _ in chunks(self.position, output.shape[1], self.page_size):
                self._record_handoff(self.position + local, page % self.regions, "token_page_boundary")
        if self.cache._native is not None:
            return self.cache._native.append_context(output, self.position)
        length = output.shape[1]
        if self.position + length > self.context.shape[0] * self.page_size:
            raise ValueError("Context page capacity exceeded")
        flat = output.view(length, -1)
        for page, offset, local, count in chunks(self.position, length, self.page_size):
            self.context.activate(page)
            self.context.write_rows(page, offset, flat[local:local + count])
        # Decoder layers consume the actual native context slab view.
        return self.context.storage().view(1, -1, flat.shape[-1])[
            :, self.position:self.position + length]

    def select_intent(self, ring_id):
        """Select adapter ownership independently of the chronological KV pages."""
        if ring_id is not None:
            for _, _, _, adapter in self.live_replacements:
                if adapter.pages is None or ring_id not in adapter.pages:
                    raise ValueError(f"No adapter slab for intent ring {ring_id}")
        self.intent_ring = ring_id
        for _, _, _, adapter in self.live_replacements:
            adapter.set_ring(0 if ring_id is None else ring_id)

    def _record_handoff(self, position, ring, reason):
        if self.active_ring != ring:
            manifest = asdict(HandoffManifest(position, self.active_ring, ring,
                                             position // self.page_size, reason))
            self.handoffs.append(manifest)
            self.active_ring = ring
            if self.on_handoff is not None:
                self.on_handoff(manifest)

    def __enter__(self):
        if self._used and not self.allow_reentry:
            raise RuntimeError("Create one RegionalQwenKernel per request")
        if self._hook is not None:
            return self
        self._used = True
        for attention, name, _, replacement in self.replacements:
            setattr(attention, name, replacement)
        for target, name, _, replacement in self.live_replacements:
            setattr(target, name, replacement)
        for layer, _, replacement in self.modular_replacements:
            layer.mlp = replacement
        self._hook = self.model.model.embed_tokens.register_forward_hook(self._embed)
        return self

    def __exit__(self, *exc):
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
        for attention, name, original, _ in self.replacements:
            setattr(attention, name, original)
        for target, name, original, _ in self.live_replacements:
            setattr(target, name, original)
        for layer, original, _ in self.modular_replacements:
            layer.mlp = original

    def attach_modular_ring(self, ring):
        """Bind ring weights at a prompt boundary, restoring its fixed-address graphs."""
        from .modular_ring import ModularFFN
        ring._check()
        if ring is self._modular_ring:
            return
        weight = self.model.model.embed_tokens.weight
        if (ring.spec.layers != len(self.model.model.layers)
                or ring.spec.hidden_size != weight.shape[1] or ring.storage.device != weight.device
                or weight.dtype != torch.float16):
            raise ValueError("Attach a compatible FP16 modular ring")
        if self.cache.get_seq_length():
            raise RuntimeError("Reset the previous prompt before switching rings")
        anchors = [(layer, anchor) for layer, anchor, _ in self.modular_replacements]
        if not anchors:
            anchors = [(layer, layer.mlp) for layer in self.model.model.layers]
        replacements = [(layer, anchor, ModularFFN(anchor, ring, index))
                        for index, (layer, anchor) in enumerate(anchors)]
        self._bind_modular_ring(ring, replacements)

    _graph_fields = ("decode_graphs", "_decode_logits", "_graph_input", "_graph_pos",
                     "_intent_decode_graph", "_intent_decode_pages", "_intent_decode_logits",
                     "_lookup_graphs", "_managed_staging")

    def _bind_modular_ring(self, ring, replacements):
        if self._modular_ring is not None and self.decode_graphs is not None:
            self._modular_graphs[self._modular_ring] = tuple(getattr(self, name) for name in self._graph_fields)
        state = self._modular_graphs.pop(ring, None) if ring is not None else None
        if state is None:
            state = (None, [], None, None, None, [], None, {}, False)
        for name, value in zip(self._graph_fields, state):
            setattr(self, name, value)
        self.last_decode_logits = None
        self.last_was_graph = False
        if self._hook is not None:
            for layer, anchor, _ in self.modular_replacements:
                layer.mlp = anchor
            for layer, _, replacement in replacements:
                layer.mlp = replacement
        self.modular_replacements = replacements
        self._modular_ring = ring

    def release_modular_ring(self, ring):
        ring._check()
        if ring.compute_stream is not None:
            ring.compute_stream.synchronize()
        if ring is self._modular_ring:
            self._bind_modular_ring(None, [])
        self._modular_graphs.pop(ring, None)

    def detach_modular_ring(self):
        """Return to the backbone while retaining the resident ring's capture."""
        if self.cache.get_seq_length():
            raise RuntimeError("Reset the previous prompt before detaching the ring")
        if self._modular_ring is not None:
            self._bind_modular_ring(None, [])

    @torch.inference_mode()
    def prepare_decode_graphs(self, *, staged=False):
        """Capture one fixed-address decode graph per regional weight page.

        Full-capacity KV views use an explicit causal mask. Position IDs and KV
        writes remain dynamic device inputs; RoPE and residuals stay in Qwen.
        """
        if (self.backend != "native" or self.cache.get_seq_length() != 0 or self._hook is None
                or self.model.config._attn_implementation != "sdpa"):
            raise ValueError("Prepare native SDPA graphs inside a fresh kernel context")
        if self._modular_ring is not None and self.decode_graphs is not None:
            return
        device = self.context.device
        stream = torch.cuda.current_stream(device)
        if stream.cuda_stream == 0:
            raise ValueError("Construct and use graph kernels inside a non-default CUDA stream")
        self._graph_input = torch.zeros((1, 1), device=device, dtype=torch.long)
        self._graph_pos = torch.zeros(1, device=device, dtype=torch.long)
        self.decode_graphs = []
        native = self.cache._native
        before = native.projection_count()

        def forward():
            mask = (self.cache.positions > self._graph_pos).to(self.context.dtype)
            mask = mask.view(1, 1, 1, -1) * torch.finfo(self.context.dtype).min
            self.last_decode_logits = self.model(
                input_ids=self._graph_input, cache_position=self._graph_pos,
                attention_mask=mask, past_key_values=self.cache,
                use_cache=True, num_logits_to_keep=1).logits[:, -1]
            return self.last_decode_logits.argmax(-1)

        self.cache._graph_position = self._graph_pos
        try:
            with torch.cuda.stream(stream):
                for ring in range(0 if staged else self.regions):
                    self.current_ring = ring
                    for _, _, _, adapter in self.live_replacements:
                        adapter.set_ring(ring)
                    native.graph_ring(ring)
                    for _ in range(2):
                        forward()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        token = forward()
                    self.decode_graphs.append((graph, token))
                    self._decode_logits.append(self.last_decode_logits)
                # One fixed staging address supports even rings admitted after capture.
                # Refresh it on the compute stream before every replay to see live NREM.
                if self.live_replacements and all(adapter.pages is not None
                                                 for _, _, _, adapter in self.live_replacements):
                    self._intent_decode_pages = []
                    for _, _, _, adapter in self.live_replacements:
                        page = torch.zeros_like(adapter.page[:adapter.numel_required])
                        self._intent_decode_pages.append(page)
                        offset = adapter.offset
                        adapter.offset = 0
                        adapter.set_page(page)
                        adapter.offset = offset
                    native.graph_ring(0)
                    for _ in range(2):
                        forward()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        token = forward()
                    self._intent_decode_graph = (graph, token)
                    self._intent_decode_logits = self.last_decode_logits
                    if staged:
                        self._managed_staging = True
                        self.decode_graphs = [self._intent_decode_graph] * self.regions
                        self._decode_logits = [self._intent_decode_logits] * self.regions
            torch.cuda.synchronize(device)
        except Exception:
            self.decode_graphs = None
            self._decode_logits.clear()
            self.last_decode_logits = None
            raise
        finally:
            self.current_ring = None
            for _, _, _, adapter in self.live_replacements:
                adapter.set_ring(0 if self.intent_ring is None else self.intent_ring)
            self.cache._graph_position = None
            native.graph_restore(before)
            native.graph_ring(0)

    @torch.inference_mode()
    def prepare_lookup_graph(self, count):
        """Capture an opt-in verification shape using the same KV and graph pool."""
        if (count in self._lookup_graphs or count < 2 or not self._managed_staging
                or count > self.page_size or self.cache.get_seq_length() > self.cache.capacity - count):
            return
        native = self.cache._native
        state = native.state()
        length = self.cache.get_seq_length()
        saved_logits = self.last_decode_logits.cpu().clone() if self.last_decode_logits is not None else None
        was_graph = self.last_was_graph
        inputs = torch.zeros((1, count), device=self.context.device, dtype=torch.long)
        positions = self.cache.positions[-count:].clone()
        logits = torch.empty((1, count, self.model.config.vocab_size),
                             device=self.context.device, dtype=self.model.lm_head.weight.dtype)
        def forward():
            mask = (self.cache.positions.view(1, -1) > positions.view(-1, 1)).to(self.context.dtype)
            mask = mask.view(1, 1, count, -1) * torch.finfo(self.context.dtype).min
            result = self.model(input_ids=inputs, cache_position=positions, attention_mask=mask,
                past_key_values=self.cache, use_cache=True, num_logits_to_keep=count)
            logits.copy_(result.logits)
        self.cache._graph_position = positions
        try:
            for (_, _, _, adapter), page in zip(self.live_replacements, self._intent_decode_pages):
                offset = adapter.offset
                adapter.offset = 0
                adapter.set_page(page)
                adapter.offset = offset
            native.graph_ring(0)
            for _ in range(2):
                forward()
            graph = torch.cuda.CUDAGraph()
            # All graph I/O stays live; only sequential temporary workspaces share the pool.
            with torch.cuda.graph(graph, pool=self._intent_decode_graph[0].pool(),
                                  stream=torch.cuda.current_stream(self.context.device)):
                forward()
            self._lookup_graphs[count] = (graph, inputs, positions, logits)
        finally:
            self.cache._graph_position = None
            self.truncate(length)
            native.restore_state(state)
            for adapter in self.adapters:
                adapter.set_ring(0 if self.intent_ring is None else self.intent_ring)
            if saved_logits is not None:
                self.retain_logits(saved_logits)
            self.last_was_graph = was_graph

    def replay_lookup(self, current):
        count = current.shape[1]
        graph, inputs, positions, logits = self._lookup_graphs[count]
        start = self.cache.get_seq_length()
        if start + count > self.cache.capacity or start // self.page_size != (start + count - 1) // self.page_size:
            raise ValueError('Lookup graph must remain within one token page')
        ring = (start // self.page_size) % self.regions if self.intent_ring is None else self.intent_ring
        self._record_handoff(start, ring, 'token_page_boundary' if self.intent_ring is None else 'intent_selection')
        for (_, _, _, adapter), target in zip(self.live_replacements, self._intent_decode_pages):
            source = getattr(adapter.pages[ring], 'tensor_view', adapter.pages[ring])
            target.copy_(source[adapter.offset:adapter.offset + adapter.numel_required])
        inputs.copy_(current)
        positions.copy_(self.cache.positions[start:start + count])
        graph.replay()
        self.cache._native.graph_commit(start, count)
        self.cache.lengths = [start + count] * len(self.cache.lengths)
        self.cache.update_calls += len(self.cache.lengths)
        return logits

    def replay_decode(self, current):
        position = self.cache.get_seq_length()
        if position >= self.cache.capacity:
            raise ValueError("Regional KV capacity exceeded")
        self._graph_input.copy_(current)
        self._graph_pos.fill_(position)
        ring = (position // self.page_size) % self.regions
        if self.intent_ring is None and not self._managed_staging:
            self._record_handoff(position, ring, "token_page_boundary")
            graph, token = self.decode_graphs[ring]
            self.last_decode_logits = self._decode_logits[ring]
        else:
            selected = ring if self.intent_ring is None else self.intent_ring
            self._record_handoff(position, selected, "token_page_boundary" if self.intent_ring is None else "intent_selection")
            for (_, _, _, adapter), target in zip(self.live_replacements, self._intent_decode_pages):
                source = getattr(adapter.pages[selected], "tensor_view", adapter.pages[selected])
                target.copy_(source[adapter.offset:adapter.offset + adapter.numel_required])
            graph, token = self._intent_decode_graph
            self.last_decode_logits = self._intent_decode_logits
        graph.replay()
        self.last_was_graph = True
        self.cache._native.graph_commit(position)
        self.cache.lengths = [position + 1] * len(self.cache.lengths)
        self.cache.update_calls += len(self.cache.lengths)
        return token

    @torch.inference_mode()
    def retain_logits(self, logits):
        """Retain one row without keeping an eager batched output allocation alive."""
        target = self._intent_decode_logits if self._intent_decode_logits is not None else self._logit_buffer
        if target is not None:
            target.copy_(logits)
            self.last_decode_logits = target
        else:
            self.last_decode_logits = logits
        self.last_was_graph = False

    @torch.inference_mode()
    def truncate(self, length):
        """Discard unaccepted target rows in the existing slot on its owner stream."""
        if type(length) is not int or not 0 <= length <= min(self.cache.lengths):
            raise ValueError('Invalid cache rewind')
        if self.cache._native is not None:
            self.cache._native.truncate(length)
        else:
            for layer in range(len(self.cache.keys)):
                for kind in (0, 1):
                    self.cache.bank_view(layer, kind)[:, length:].zero_()
            self.context.storage().view(-1, self.model.config.hidden_size)[length:].zero_()
        self.cache.lengths = [length] * len(self.cache.lengths)
        self.position = max(0, length - 1)
        self.handoffs[:] = [row for row in self.handoffs if row['token_position'] < length]
        self.active_ring = self.handoffs[-1]['active_ring'] if self.handoffs else None

    @torch.inference_mode()
    def reset_session_state(self):
        self.cache.clear()
        self.context.storage().zero_()
        self.position, self.active_ring, self.intent_ring = 0, None, None
        self.handoffs.clear()
        self.projection_calls = 0
        self.last_decode_logits = None
        self.last_was_graph = False
        for tensor in (self._graph_input, self._graph_pos, self._intent_decode_logits, self._logit_buffer):
            if tensor is not None:
                tensor.zero_()
        for _, inputs, positions, logits in self._lookup_graphs.values():
            inputs.zero_()
            positions.zero_()
            logits.zero_()
        if self.decode_graphs is not None:
            for _, token in self.decode_graphs:
                token.zero_()
        for adapter in self.adapters:
            adapter.set_trigger(None)

    def verify(self):
        stream = getattr(self.context, "_stream", None)
        stream_ctx = (
            torch.cuda.stream(stream)
            if isinstance(stream, torch.cuda.Stream) and stream.device.type == "cuda"
            else nullcontext()
        )
        with stream_ctx:
            if self.cache._native is not None:
                self.projection_calls = self.cache._native.projection_count()
            if self.pointers() != self._pointers or len(set(self.cache.lengths)) != 1:
                raise RuntimeError("Slab storage moved or layer KV lengths diverged")
            if not self.projection_calls or not self.cache.update_calls:
                raise RuntimeError("Native projection or KV interception did not execute")
            for _, _, _, adapter in self.live_replacements:
                if adapter.page is not None and not adapter.page.is_contiguous():
                    raise RuntimeError("Live rank-one adapter slab storage became non-contiguous")
            if self.cache._native is not None:
                if self.cache._native.update_count() != self.cache.update_calls:
                    raise RuntimeError("Compiled KV update count disagrees with the cache")
            return dict(backend=self.backend, projection_kernel_calls=self.projection_calls, kv_update_calls=self.cache.update_calls,
                        processed_input_tokens=self.cache.get_seq_length(), static_storage_stable=True,
                        slab_dtype=str(self.context.dtype), routing_policy=("intent_selection" if self.intent_ring is not None else "round_robin_token_pages"),
                        projection_engine="aten_linear_cublas_fused_bias" if self.backend == "native" else "torch_linear",
                        kv_engine=("compiled_append_and_graph_index_copy" if self.decode_graphs is not None
                                   else "compiled_strided_append" if self.backend == "native" else "reference"),
                        regions=self.regions, page_size=self.page_size,
                        live_adapters_count=len(self.live_replacements),
                        slab_bytes=sum(m.storage().numel() * m.storage().element_size() for m in self.managers()))


class LiveAdaptedQwenKernel(RegionalQwenKernel):
    """RegionalQwenKernel with preconfigured multi-layer, multi-projection LiveRankOneProjection adaptation.

    Attaches LiveRankOneProjection to target layer projections (supporting multiple layers,
    multiple projections per layer such as down_proj, gate_proj, up_proj, and attention projections)
    and seamlessly captures and replays CUDA graphs with the live adapters active.
    """

    def __init__(
        self,
        model,
        *,
        capacity: int,
        page_size: int = 16,
        regions: int = 3,
        backend: str = "native",
        on_handoff: Optional[Callable] = None,
        target_layer: int = -1,
        target_layers: Optional[Sequence[int]] = None,
        target_proj: Union[str, Sequence[str]] = "down_proj",
        target_projs: Optional[Sequence[str]] = None,
        target_submodule: Optional[str] = None,
        page: Optional[Union[torch.Tensor, Any]] = None,
        pages: Optional[Union[Dict[int, Any], Sequence[Any]]] = None,
        trigger: Optional[Union[int, torch.Tensor]] = None,
        trigger_mode: str = "exact",
        scaling: float = 1.0,
        marker_index: Optional[int] = None,
        adapters: Optional[Sequence[Dict[str, Any]]] = None,
        rank: int = 1,
    ):
        super().__init__(
            model,
            capacity=capacity,
            page_size=page_size,
            regions=regions,
            backend=backend,
            on_handoff=on_handoff,
        )
        self.adapter: Optional[LiveRankOneProjection] = None
        self._adapters_by_key: Dict[Tuple[int, str], LiveRankOneProjection] = {}

        def _resolve_submodule(layer, proj_name, submodule=None):
            if submodule is not None:
                return getattr(layer, submodule)
            if hasattr(layer, "mlp") and hasattr(layer.mlp, proj_name):
                return layer.mlp
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, proj_name):
                return layer.self_attn
            if hasattr(layer, proj_name):
                return layer
            raise AttributeError(f"Could not locate projection {proj_name!r} on layer")

        if adapters is not None:
            for spec in adapters:
                layer_idx = spec.get("target_layer", target_layer)
                proj_name = spec.get("target_proj", target_proj)
                if isinstance(proj_name, (list, tuple)):
                    proj_name = proj_name[0]
                layer = model.model.layers[layer_idx]
                parent = _resolve_submodule(layer, proj_name, spec.get("target_submodule", target_submodule))
                ad = self.attach_live_rank_one(
                    parent,
                    proj_name,
                    page=spec.get("page", page),
                    pages=spec.get("pages", pages),
                    trigger=spec.get("trigger", trigger),
                    trigger_mode=spec.get("trigger_mode", trigger_mode),
                    marker_index=spec.get("marker_index", marker_index),
                    offset=spec.get("offset", 0),
                    rank=spec.get("rank", rank),
                    scaling=spec.get("scaling", scaling),
                )
                self._adapters_by_key[(layer_idx, proj_name)] = ad
            if self.live_replacements:
                self.adapter = self.live_replacements[0][3]
        elif page is not None or pages is not None or trigger is not None:
            resolved_layers = list(target_layers) if target_layers is not None else [target_layer]
            if target_projs is not None:
                resolved_projs = list(target_projs)
            elif isinstance(target_proj, (list, tuple)):
                resolved_projs = list(target_proj)
            else:
                resolved_projs = [target_proj]

            total_elements = len(resolved_layers) * len(resolved_projs)
            auto_offset = total_elements > 1
            running_offset = 0

            for layer_idx in resolved_layers:
                layer = model.model.layers[layer_idx]
                for proj_name in resolved_projs:
                    parent = _resolve_submodule(layer, proj_name, target_submodule)
                    orig = getattr(parent, proj_name)
                    in_feat = getattr(orig, "in_features", orig.weight.shape[1] if hasattr(orig, "weight") else 0)
                    out_feat = getattr(orig, "out_features", orig.weight.shape[0] if hasattr(orig, "weight") else 0)
                    needed = rank * (in_feat + out_feat) + 1

                    cur_offset = running_offset if auto_offset else 0
                    ad = self.attach_live_rank_one(
                        parent,
                        proj_name,
                        page=page,
                        pages=pages,
                        trigger=trigger,
                        trigger_mode=trigger_mode,
                        marker_index=marker_index,
                        offset=cur_offset,
                        rank=rank,
                        scaling=scaling,
                    )
                    self._adapters_by_key[(layer_idx, proj_name)] = ad
                    if auto_offset:
                        running_offset += needed

            if self.live_replacements:
                self.adapter = self.live_replacements[0][3]

    def get_adapter(self, layer_idx: int = -1, proj_name: str = "down_proj") -> Optional[LiveRankOneProjection]:
        """Look up an attached adapter by layer index and projection name."""
        return self._adapters_by_key.get((layer_idx, proj_name))

    def get_marker(self, layer_idx: int = -1, proj_name: str = "down_proj") -> float:
        """Get the live patch marker for a specific adapter."""
        ad = self.get_adapter(layer_idx, proj_name)
        return ad.get_marker() if ad is not None else 0.0

    @property
    def adapters(self) -> List[LiveRankOneProjection]:
        return [adapter for _, _, _, adapter in self.live_replacements]

    @property
    def marker(self) -> float:
        return self.adapter.get_marker() if self.adapter is not None else 0.0


@torch.inference_mode()
def greedy_generate(model, input_ids, kernel=None, *, max_new_tokens=64, eos_token_ids=(), sampling=None, sampling_history=(),
                    constraint=None, vocabulary=None, logprob_records=None, speculative_lookup=False,
                    speculative_k=4, speculative_stats=None, revision=lambda: 0):
    """Full prefill followed by one-token autoregressive forwards using slab KV."""
    if (input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1
            or input_ids.dtype != torch.long or type(max_new_tokens) is not int or max_new_tokens < 1):
        raise ValueError("Use a nonempty single prompt and positive token count")
    start_pos = kernel.cache.get_seq_length() if kernel is not None else 0
    if kernel is not None and start_pos + input_ids.shape[1] + max_new_tokens > kernel.cache.capacity:
        raise ValueError("Prompt plus generation exceeds the cache capacity")
    sampling = sampling or SamplingConfig()
    if constraint is not None or sampling.logprobs or speculative_lookup:
        return list(greedy_generate_stream(model, input_ids, kernel=kernel, max_new_tokens=max_new_tokens,
            eos_token_ids=eos_token_ids, sampling=sampling, sampling_history=sampling_history,
            constraint=constraint, vocabulary=vocabulary, logprob_records=logprob_records,
            speculative_lookup=speculative_lookup, speculative_k=speculative_k,
            speculative_stats=speculative_stats, revision=revision))
    sampler = TokenSampler(sampling, input_ids, model.config.vocab_size, sampling_history) if sampling.needs_sampler else None
    tokens, current = [], input_ids
    past = None
    graph_decode = kernel is not None and kernel.decode_graphs is not None
    pending = torch.empty(max_new_tokens, device=input_ids.device, dtype=torch.long) if graph_decode else None
    checked = 0
    for step in range(max_new_tokens):
        if kernel is not None and kernel.decode_graphs is not None and step > 0:
            token = kernel.replay_decode(current)
            if sampler is not None:
                token = sampler(kernel.last_decode_logits)
        else:
            kwargs = (dict(past_key_values=kernel.cache,
                           cache_position=kernel.cache.step_positions(current.shape[1]))
                      if kernel is not None else dict(past_key_values=past))
            output = model(input_ids=current, use_cache=True, return_dict=True,
                           num_logits_to_keep=1, **kwargs)
            if kernel is None:
                past = output.past_key_values
            else:
                kernel.retain_logits(output.logits[:, -1])
            token = output.logits[:, -1].argmax(-1) if sampler is None else sampler(output.logits[:, -1])
            del output
        if graph_decode:
            pending[step:step + 1].copy_(token)
            # EOS must leave persistent KV aligned with the returned tokens.
            # Fixed-count runs retain grouped host transfers.
            if eos_token_ids or (step + 1) % 8 == 0 or step + 1 == max_new_tokens:
                for value in pending[checked:step + 1].tolist():
                    tokens.append(value)
                    if value in eos_token_ids:
                        return tokens
                checked = step + 1
        else:
            value = token.item()
            tokens.append(value)
            if value in eos_token_ids:
                break
        current = token.view(1, 1)
    return tokens


@torch.inference_mode()
def greedy_generate_stream(model, input_ids, kernel=None, *, max_new_tokens=64, eos_token_ids=(), sampling=None, sampling_history=(),
                           constraint=None, vocabulary=None, logprob_records=None, speculative_lookup=False,
                           speculative_k=4, speculative_stats=None, revision=lambda: 0):
    """Streaming full prefill followed by one-token autoregressive forwards yielding token IDs."""
    if (input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1
            or input_ids.dtype != torch.long or type(max_new_tokens) is not int or max_new_tokens < 1):
        raise ValueError("Use a nonempty single prompt and positive token count")
    start_pos = kernel.cache.get_seq_length() if kernel is not None else 0
    if kernel is not None and start_pos + input_ids.shape[1] + max_new_tokens > kernel.cache.capacity:
        raise ValueError("Prompt plus generation exceeds the cache capacity")
    if speculative_lookup:
        from .speculative import lookup_generate_stream
        yield from lookup_generate_stream(model, input_ids, kernel, max_new_tokens=max_new_tokens,
            eos_token_ids=eos_token_ids, sampling=sampling, sampling_history=sampling_history,
            constraint=constraint, vocabulary=vocabulary, logprob_records=logprob_records,
            k=speculative_k, stats=speculative_stats, revision=revision)
        return
    sampling = sampling or SamplingConfig()
    sampler = (TokenSampler(sampling, input_ids, model.config.vocab_size, sampling_history,
        constraint=constraint, vocabulary=vocabulary, records=logprob_records)
        if sampling.needs_sampler or constraint is not None else None)
    current = input_ids
    past = None
    for step in range(max_new_tokens):
        if kernel is not None and kernel.decode_graphs is not None and step > 0:
            token = kernel.replay_decode(current)
            if sampler is not None:
                token = sampler(kernel.last_decode_logits, remaining=max_new_tokens - step)
        else:
            kwargs = (dict(past_key_values=kernel.cache,
                           cache_position=kernel.cache.step_positions(current.shape[1]))
                      if kernel is not None else dict(past_key_values=past))
            output = model(input_ids=current, use_cache=True, return_dict=True,
                           num_logits_to_keep=1, **kwargs)
            if kernel is None:
                past = output.past_key_values
            else:
                kernel.retain_logits(output.logits[:, -1])
            token = output.logits[:, -1].argmax(-1) if sampler is None else sampler(output.logits[:, -1], remaining=max_new_tokens - step)
            del output
        value = int(token.item())
        if sampler is not None:
            sampler.finish_step(value)
        yield value
        if (constraint is None and value in eos_token_ids) or constraint is not None and constraint.complete:
            break
        current = token.view(1, 1)
