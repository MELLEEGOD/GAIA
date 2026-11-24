"""Fixed tensor storage with fail-fast leases and stream-ordered CUDA reuse."""

from collections.abc import Sequence
import math
import threading

import torch
from torch import nn
from torch.func import functional_call


class SlabExhausted(RuntimeError):
    pass


class TensorSlab:
    """Pre-warmed contiguous [slots, slot_numel] storage, on CPU or CUDA.

    A lease belongs to its acquiring CUDA stream. Consume all views on that stream
    before release; escaped tensor views must not be used after release. Reuse
    waits via CUDA events, never host synchronization. Only weight storage is
    allocation-free after initialization; normal operator workspaces still allocate.
    """

    def __init__(self, slots: int, slot_numel: int, *, device="cpu", dtype=torch.float32):
        if any(type(n) is not int or n < 1 for n in (slots, slot_numel)):
            raise ValueError("slots and slot_numel must be positive integers")
        if not dtype.is_floating_point:
            raise ValueError("Weight slabs require a floating-point dtype")
        self.storage = torch.zeros((slots, slot_numel), device=device, dtype=dtype)
        self._lock = threading.Lock()
        self._free = list(reversed(range(slots)))
        self._generations = [0] * slots
        self._leased = [False] * slots
        self._events = [None] * slots
        if self.storage.is_cuda:
            # Record initialization too, so the first lease on another stream is safe.
            for slot in range(slots):
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(self.storage.device))
                self._events[slot] = event

    @property
    def available(self) -> int:
        return len(self._free)

    def acquire(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Tensor slab metadata is busy")
        try:
            if not self._free:
                raise SlabExhausted("All preallocated weight slots are leased")
            slot = self._free.pop()
            self._generations[slot] += 1
            stream = torch.cuda.current_stream(self.storage.device) if self.storage.is_cuda else None
            if stream is not None:
                stream.wait_event(self._events[slot])
            self._leased[slot] = True
            return SlabLease(self, slot, self._generations[slot], stream)
        finally:
            self._lock.release()

    def _validate(self, lease):
        if (lease.pool is not self or not self._leased[lease.slot]
                or lease.generation != self._generations[lease.slot]):
            raise RuntimeError("This tensor slab lease has already been released")

    def release(self, lease) -> None:
        # Release must complete even when another thread is acquiring a slot.
        with self._lock:
            self._validate(lease)
            if lease.stream is not None:
                self._events[lease.slot].record(lease.stream)
            self._leased[lease.slot] = False
            self._free.append(lease.slot)


class SlabLease:
    def __init__(self, pool, slot, generation, stream):
        self.pool, self.slot, self.generation, self.stream = pool, slot, generation, stream

    def view(self, shape: Sequence[int], offset: int = 0) -> torch.Tensor:
        self.pool._validate(self)
        if self.stream is not None and torch.cuda.current_stream(self.pool.storage.device) != self.stream:
            raise RuntimeError("Use this lease on its acquiring CUDA stream")
        if (any(type(n) is not int or n < 1 for n in shape)
                or type(offset) is not int or offset < 0
                or offset + math.prod(shape) > self.pool.storage.shape[1]):
            raise ValueError("Requested view exceeds the fixed slab slot")
        return self.pool.storage[self.slot, offset:offset + math.prod(shape)].view(tuple(shape))

    def copy_from(self, source: torch.Tensor, offset: int = 0) -> torch.Tensor:
        if source.dtype != self.pool.storage.dtype or not source.is_contiguous():
            raise ValueError("Source must be contiguous and match the slab dtype")
        destination = self.view(source.shape, offset)
        with torch.no_grad():
            destination.copy_(source, non_blocking=True)
        return destination

    def release(self):
        self.pool.release(self)

    def __enter__(self):
        self.pool._validate(self)
        return self

    def __exit__(self, *exc):
        self.release()


class ExpertWeightPool:
    """Stage CPU expert masters through fixed slots, using existing expert modules.

    Prepare before mutating a model, then call offload() at conversion commit.
    Shared experts and attention remain resident. No expert instances or CUDA
    weight tensors are created by run(); transfers trade throughput for VRAM.
    """

    def __init__(self, experts: Sequence[nn.Module], slots: int, *, device):
        if not experts:
            raise ValueError("Provide experts for the weight pool")
        parameters = [dict(expert.named_parameters()) for expert in experts]
        first = parameters[0]
        if not first or any(tuple((n, p.shape, p.dtype) for n, p in row.items())
                            != tuple((n, p.shape, p.dtype) for n, p in first.items())
                            for row in parameters):
            raise ValueError("Pooled experts must have identical parameter layouts")
        dtype = next(iter(first.values())).dtype
        if any(p.is_meta or p.numel() == 0 or p.dtype != dtype or not p.is_contiguous()
               for row in parameters for p in row.values()):
            raise ValueError("Pool parameters must be materialized contiguous tensors of one dtype")
        if any(list(expert.buffers()) for expert in experts):
            raise ValueError("Buffered experts need a dedicated staging adapter")
        self.slab = TensorSlab(slots, sum(p.numel() for p in first.values()), device=device, dtype=dtype)
        self._prepared = []
        for row in parameters:
            for parameter in row.values():
                master = parameter.detach().to("cpu")
                if self.slab.storage.is_cuda:
                    master = master.pin_memory()
                self._prepared.append((parameter, master))

    def offload(self) -> None:
        for parameter, master in self._prepared:
            parameter.data = master
        self._prepared.clear()

    def run(self, expert: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() or expert.training:
            raise RuntimeError("Expert staging supports inference only")
        if inputs.device != self.slab.storage.device or inputs.dtype != self.slab.storage.dtype:
            raise ValueError("Expert inputs must match the slab device and dtype")
        with self.slab.acquire() as lease:
            staged = {}
            offset = 0
            for name, parameter in expert.named_parameters():
                staged[name] = lease.copy_from(parameter, offset)
                offset += parameter.numel()
            return functional_call(expert, staged, (inputs,), strict=True)
