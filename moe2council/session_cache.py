"""Bounded host snapshots for reusable fixed-address inference slots."""

from dataclasses import dataclass, replace
from collections import OrderedDict
import time

import torch


PREFIX_ENTRIES = 8


@dataclass
class HostSnapshot:
    slot: int
    length: int
    updates: int
    projections: int
    position: int
    active_ring: int | None
    handoffs: tuple
    triggers: tuple
    has_logits: bool
    graph_input: int | None
    graph_position: int | None
    last_was_graph: bool
    native_state: tuple | None
    intent_ring: int | None


class HostStatePool:
    """One bounded byte arena, including a dedicated scratch frame for safe swaps.

    CUDA copies use contiguous per-head rows to avoid temporary GPU packing tensors.
    Frame zero preserves an incoming state while its old frame is reused for the
    outgoing session. Snapshot tensors never allocate outside this arena.
    """

    @torch.inference_mode()
    def __init__(self, kernel, max_bytes, max_offloaded, dtype="fp16"):
        cache = kernel.cache
        self.layers, self.heads, self.capacity, self.dim = len(cache.keys), cache.heads, cache.capacity, cache.head_dim
        self.hidden = kernel.model.config.hidden_size
        self.vocab = kernel.model.config.vocab_size
        self.dtype = kernel.context.dtype
        logits = kernel.last_decode_logits
        if logits is None:
            logits = kernel._intent_decode_logits
        self.logit_dtype = logits.dtype if logits is not None else kernel.model.lm_head.weight.dtype
        item_bytes = torch.empty((), device="cpu", dtype=self.dtype).element_size()
        logit_bytes = torch.empty((), device="cpu", dtype=self.logit_dtype).element_size()
        self.quantized = dtype == "int8"
        if self.quantized and self.dtype != torch.float16:
            raise ValueError("INT8 host offload requires FP16 attention storage")
        self.kv_dtype = torch.uint8 if self.quantized else self.dtype
        elements = self.layers * 2 * self.heads * self.capacity * self.dim
        kv_bytes = self.layers * 2 * self.heads * self.capacity * (self.dim + 2) if self.quantized else elements * item_bytes
        self.context_offset = ((kv_bytes + item_bytes - 1) // item_bytes) * item_bytes
        context_bytes = self.capacity * self.hidden * item_bytes
        self.logit_offset = ((self.context_offset + context_bytes + logit_bytes - 1) // logit_bytes) * logit_bytes
        self.frame_bytes = ((self.logit_offset + self.vocab * logit_bytes + 7) // 8) * 8
        fp16_offset = ((elements * item_bytes + context_bytes + logit_bytes - 1) // logit_bytes) * logit_bytes
        self.fp16_frame_bytes = ((fp16_offset + self.vocab * logit_bytes + 7) // 8) * 8
        # Account for the pinned allocator's power-of-two size classes in the cap.
        ceiling = 1 << (max_bytes.bit_length() - 1) if max_bytes else 0
        self.frames = min(max_offloaded + PREFIX_ENTRIES + 1, ceiling // self.frame_bytes)
        if self.frames < 2:
            self.frames = 0
        requested = self.frames * self.frame_bytes
        self.reserved_bytes = 1 << (requested - 1).bit_length() if requested else 0
        self.pinned = kernel.context.device.type == "cuda"
        self.arena = torch.zeros(self.reserved_bytes, dtype=torch.uint8, device="cpu", pin_memory=self.pinned)
        self.free = list(range(self.frames - 1, 0, -1))
        self.views = []
        for index in range(self.frames):
            frame = self.arena[index * self.frame_bytes:(index + 1) * self.frame_bytes]
            kv = frame[:kv_bytes].view(self.kv_dtype).view(self.layers, 2, self.heads, self.capacity,
                                                        self.dim + 2 if self.quantized else self.dim)
            context = frame[self.context_offset:self.context_offset + context_bytes].view(self.dtype).view(1, self.capacity, self.hidden)
            logits = frame[self.logit_offset:self.logit_offset + self.vocab * logit_bytes].view(self.logit_dtype).view(1, self.vocab)
            self.views.append((kv, context, logits))
        self.codec = None
        if self.quantized and self.frames:
            if self.pinned and cache._native is not None:
                from .native_slab import load_native
                self.codec = load_native()
            if self.dim % 2:
                raise ValueError("INT8 offload requires an even head dimension for aligned FP16 scales")
            self.packed = torch.empty((self.layers * 2 * self.heads if self.codec else self.heads, self.capacity, self.dim + 2),
                                      dtype=torch.uint8, device=kernel.context.device)
            self.scales = self.packed[:, :, self.dim:].view(torch.float16).squeeze(-1)

    @torch.inference_mode()
    def quantize(self, bank, length):
        rows = bank[:, :length].float()
        scale = (rows.abs().amax(-1) / 127).clamp_min(2**-24).half()
        self.scales[:, :length].copy_(scale)
        self.packed[:, :length, :self.dim].view(torch.int8).copy_(
            (rows / scale.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8))

    @torch.inference_mode()
    def dequantize(self, bank, length):
        values = self.packed[:, :length, :self.dim].view(torch.int8).float() * self.scales[:, :length].float().unsqueeze(-1)
        bank[:, :length].copy_(values.clamp(-65504, 65504))

    @torch.inference_mode()
    def release(self, slot):
        if slot == 0 or slot in self.free:
            raise RuntimeError("Invalid host frame release")
        self.arena[slot * self.frame_bytes:(slot + 1) * self.frame_bytes].zero_()
        self.free.append(slot)

    @torch.inference_mode()
    def scratch_copy(self, snapshot):
        self.arena[:self.frame_bytes].copy_(self.arena[snapshot.slot * self.frame_bytes:(snapshot.slot + 1) * self.frame_bytes])
        return replace(snapshot, slot=0)

    @torch.inference_mode()
    def clear_scratch(self):
        self.arena[:self.frame_bytes].zero_()

    @staticmethod
    def synchronize(kernel):
        if kernel.context.device.type == "cuda":
            torch.cuda.current_stream(kernel.context.device).synchronize()

    @torch.inference_mode()
    def snapshot(self, kernel):
        if not self.free:
            raise BufferError("Host snapshot pool is full")
        slot = self.free.pop()
        try:
            cache = kernel.cache
            length = cache.get_seq_length()
            kv, context, logits = self.views[slot]
            if self.codec:
                bank = cache._native.kv_storage().view(self.layers * 2 * self.heads, self.capacity, self.dim)
                self.codec.kv_host_quantize(bank, self.packed, length)
                size = self.layers * 2 * self.heads * length * (self.dim + 2)
                kv.view(-1)[:size].copy_(self.packed.view(-1)[:size], non_blocking=True)
            else:
                for layer in range(self.layers):
                    for kind in (0, 1):
                        bank = cache.bank_view(layer, kind)
                        if self.quantized:
                            self.quantize(bank, length)
                        for head in range(self.heads):
                            source = self.packed if self.quantized else bank
                            kv[layer, kind, head, :length].copy_(source[head, :length], non_blocking=self.pinned)
            source = kernel.context.storage().view(1, self.capacity, self.hidden)
            context[:, :length].copy_(source[:, :length], non_blocking=self.pinned)
            has_logits = kernel.last_decode_logits is not None
            if has_logits:
                if kernel.last_decode_logits.dtype != self.logit_dtype:
                    raise ValueError("Logit precision changed within a host snapshot pool")
                logits.copy_(kernel.last_decode_logits, non_blocking=self.pinned)
            self.synchronize(kernel)
            graph_input = int(kernel._graph_input.item()) if kernel._graph_input is not None else None
            graph_position = int(kernel._graph_pos.item()) if kernel._graph_pos is not None else None
            projections = cache._native.projection_count() if cache._native is not None else kernel.projection_calls
            return HostSnapshot(slot, length, cache.update_calls, projections, kernel.position, kernel.active_ring,
                                tuple(dict(row) for row in kernel.handoffs), tuple(adapter.trigger for adapter in kernel.adapters),
                                has_logits, graph_input, graph_position, getattr(kernel, "last_was_graph", False),
                                cache._native.state() if cache._native is not None else None, kernel.intent_ring)
        except BaseException:
            self.synchronize(kernel)
            self.release(slot)
            raise

    @torch.inference_mode()
    def restore(self, kernel, snapshot):
        kernel.reset_session_state()
        cache = kernel.cache
        length = snapshot.length
        kv, context, logits = self.views[snapshot.slot]
        if self.codec:
            size = self.layers * 2 * self.heads * length * (self.dim + 2)
            self.packed.view(-1)[:size].copy_(kv.view(-1)[:size], non_blocking=True)
            bank = cache._native.kv_storage().view(self.layers * 2 * self.heads, self.capacity, self.dim)
            self.codec.kv_host_restore(self.packed, bank, length)
        else:
            for layer in range(self.layers):
                for kind in (0, 1):
                    bank = cache.bank_view(layer, kind)
                    for head in range(self.heads):
                        target = self.packed if self.quantized else bank
                        target[head, :length].copy_(kv[layer, kind, head, :length], non_blocking=self.pinned)
                    if self.quantized:
                        self.dequantize(bank, length)
        target = kernel.context.storage().view(1, self.capacity, self.hidden)
        target[:, :length].copy_(context[:, :length], non_blocking=self.pinned)
        cache.restore_state(length, snapshot.updates, snapshot.projections, snapshot.native_state)
        kernel.projection_calls = snapshot.projections
        kernel.position, kernel.active_ring = snapshot.position, snapshot.active_ring
        kernel.select_intent(snapshot.intent_ring)
        kernel.handoffs = [dict(row) for row in snapshot.handoffs]
        for adapter, trigger in zip(kernel.adapters, snapshot.triggers):
            adapter.set_trigger(trigger)
        if snapshot.has_logits:
            target = kernel._intent_decode_logits if kernel._intent_decode_logits is not None else kernel._logit_buffer
            if target is not None:
                target.copy_(logits, non_blocking=self.pinned)
                kernel.last_decode_logits = target
            else:
                kernel.last_decode_logits = logits.clone()
        if snapshot.graph_input is not None:
            kernel._graph_input.fill_(snapshot.graph_input)
            kernel._graph_pos.fill_(snapshot.graph_position)
        kernel.last_was_graph = snapshot.last_was_graph
        # The arena can be scrubbed/reused as soon as restore returns.
        self.synchronize(kernel)


class SessionCacheManager:
    """Own reusable inference slots and bounded, least-recently-used host states.

    The engine's generation lock serializes all operations. Offloaded sessions
    contain CPU metadata only; a dedicated host scratch frame makes swaps safe
    even when every other host frame is occupied.
    """

    def __init__(self, engine):
        self.engine = engine
        self.slots = []
        self.active = OrderedDict()
        self.offloaded = OrderedDict()
        self.prefixes = OrderedDict()
        self.evicted = OrderedDict()
        self.pool = None
        self.revision = None
        self.hits = self.misses = self.evictions = 0
        self.offloads = self.reloads = 0
        self.offload_seconds = self.reload_seconds = 0.0

    def owns(self, kernel):
        return any(slot is kernel for slot in self.slots)

    def _forget(self, sid):
        self.engine.close_session(sid)
        self.evicted[sid] = None
        if len(self.evicted) > 256:
            self.evicted.popitem(last=False)
        self.evictions += 1

    def _drop_prefix(self):
        # Explicit cache namespaces get admission priority over anonymous prefixes.
        key = next((key for key in self.prefixes if key[-1] is None), next(iter(self.prefixes)))
        snapshot = self.prefixes.pop(key)
        self.pool.release(snapshot.slot)

    def _drop_session(self):
        sid, snapshot = self.offloaded.popitem(last=False)
        self.pool.release(snapshot.slot)
        self._forget(sid)

    def _offload(self, sid, kernel):
        limit = self.engine.config.max_offloaded_sessions
        if not limit or not self.pool.frames:
            self._forget(sid)
            return
        while len(self.offloaded) >= limit:
            self._drop_session()
        while not self.pool.free:
            if self.prefixes:
                self._drop_prefix()
            elif self.offloaded:
                self._drop_session()
            else:
                self._forget(sid)
                return
        started = time.perf_counter()
        self.offloaded[sid] = self.pool.snapshot(kernel)
        self.offloads += 1
        self.offload_seconds += time.perf_counter() - started
        self.engine._sessions[sid]["kernel"] = None

    @torch.inference_mode()
    def acquire(self, sid):
        if sid in self.evicted:
            raise ValueError("Session was evicted; close it and resend the full prompt")
        if sid in self.active:
            kernel = self.active.pop(sid)
            self.active[sid] = kernel
            return kernel
        incoming = self.offloaded.pop(sid, None)
        if incoming is not None:
            original_slot = incoming.slot
            incoming = self.pool.scratch_copy(incoming)
            self.pool.release(original_slot)
        used = {id(kernel) for kernel in self.active.values()}
        kernel = next((slot for slot in self.slots if id(slot) not in used), None)
        if kernel is None and len(self.slots) < self.engine.config.max_active_sessions:
            kernel = self.engine.create_kernel()
            kernel.allow_reentry = True
            for adapter in kernel.adapters:
                adapter.enable_dynamic_trigger()
            with kernel:
                if self.engine.backend == "native":
                    kernel.prepare_decode_graphs(staged=True)
                else:
                    kernel._logit_buffer = torch.empty((1, kernel.model.config.vocab_size),
                        dtype=kernel.model.lm_head.weight.dtype, device=self.engine.device)
            kernel.reset_session_state()
            if self.pool is None:
                self.pool = HostStatePool(kernel, self.engine.config.max_host_bytes,
                                          self.engine.config.max_offloaded_sessions, self.engine.config.kv_offload_dtype)
            self.slots.append(kernel)
        elif kernel is None:
            outgoing, kernel = self.active.popitem(last=False)
            self._offload(outgoing, kernel)
        if incoming is None:
            kernel.reset_session_state()
        else:
            started = time.perf_counter()
            self.pool.restore(kernel, incoming)
            self.pool.clear_scratch()
            self.reloads += 1
            self.reload_seconds += time.perf_counter() - started
        self.active[sid] = kernel
        return kernel

    @torch.inference_mode()
    def release(self, sid):
        self.evicted.pop(sid, None)
        kernel = self.active.pop(sid, None)
        if kernel is not None:
            kernel.reset_session_state()
        snapshot = self.offloaded.pop(sid, None)
        if snapshot is not None:
            self.pool.release(snapshot.slot)

    @torch.inference_mode()
    def prepare_prefix(self, kernel, request, input_ids):
        request.cached_tokens = kernel.cache.get_seq_length()
        prefix = request.shared_prefix
        if not prefix:
            return input_ids
        if kernel.cache.get_seq_length():
            raise ValueError("Shared prefixes require a fresh session")
        revision = (self.engine._publication_epoch, self.engine._weights_revision)
        if revision != self.revision:
            while self.prefixes:
                self._drop_prefix()
            self.revision = revision
        key = (tuple(prefix), kernel.intent_ring, tuple(adapter.trigger for adapter in kernel.adapters), revision, request.prompt_cache_key)
        snapshot = self.prefixes.pop(key, None)
        if snapshot is not None:
            self.pool.restore(kernel, snapshot)
            self.prefixes[key] = snapshot
            request.cached_tokens = len(prefix)
            self.hits += 1
        else:
            self.misses += 1
            with kernel:
                output = kernel.model(input_ids=input_ids[:, :len(prefix)], use_cache=True,
                                      past_key_values=kernel.cache,
                                      cache_position=kernel.cache.step_positions(len(prefix)), num_logits_to_keep=1)
                kernel.retain_logits(output.logits[:, -1])
            while len(self.prefixes) >= PREFIX_ENTRIES:
                self._drop_prefix()
            if self.pool.frames:
                while not self.pool.free and self.prefixes:
                    self._drop_prefix()
                if self.pool.free:
                    self.prefixes[key] = self.pool.snapshot(kernel)
        return input_ids[:, len(prefix):]

    def status(self):
        return dict(active_sessions=len(self.active), offloaded_sessions=len(self.offloaded),
                    gpu_slots=len(self.slots), max_active_sessions=self.engine.config.max_active_sessions,
                    max_offloaded_sessions=self.engine.config.max_offloaded_sessions,
                    host_bytes=self.pool.reserved_bytes if self.pool else 0,
                    max_host_bytes=self.engine.config.max_host_bytes,
                    host_frames=self.pool.frames if self.pool else 0,
                    kv_offload_dtype=self.engine.config.kv_offload_dtype,
                    host_frame_bytes=self.pool.frame_bytes if self.pool else 0,
                    host_compression_ratio=self.pool.fp16_frame_bytes / self.pool.frame_bytes if self.pool else 1.0,
                    host_saved_bytes=(self.pool.fp16_frame_bytes - self.pool.frame_bytes) * self.pool.frames if self.pool else 0,
                    pinned=self.pool.pinned if self.pool else False,
                    prefix_entries=len(self.prefixes), prefix_hits=self.hits, prefix_misses=self.misses,
                    evictions=self.evictions, offloads=self.offloads, reloads=self.reloads,
                    offload_seconds=self.offload_seconds, reload_seconds=self.reload_seconds)
