"""True signed INT4 CPU expert storage with bounded FP16 staging (not NF4 GEMM)."""

import math
import time

import torch
from torch import nn
from torch.nn import functional as F

from .slab_allocator import TensorSlab


class Int4Matrix(nn.Module):
    """Symmetric group-wise [-7, 7] integers, two per byte, plus FP32 scales."""

    def __init__(self, packed, scales, shape, group_size):
        super().__init__()
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.shape, self.group_size = tuple(shape), group_size

    @classmethod
    def quantize(cls, weight, group_size=64):
        if (weight.device.type != "cpu" or weight.ndim != 2 or not weight.is_floating_point()
                or not weight.is_contiguous() or weight.numel() == 0):
            raise ValueError("Quantization requires a nonempty contiguous CPU floating matrix")
        if type(group_size) is not int or group_size < 2 or group_size % 2:
            raise ValueError("INT4 group size must be a positive even integer >= 2")
        flat = weight.detach().flatten()
        groups = math.ceil(flat.numel() / group_size)
        packed = torch.empty(groups * group_size // 2, dtype=torch.uint8)
        scales = torch.empty(groups, dtype=torch.float32)
        for group in range(0, groups, 1024):
            count = min(1024, groups - group)
            start, end = group * group_size, min((group + count) * group_size, flat.numel())
            block = torch.zeros(count * group_size, dtype=torch.float32)
            block[:end-start].copy_(flat[start:end])
            block = block.view(count, group_size)
            if not torch.isfinite(block).all():
                raise ValueError("Cannot quantize nonfinite expert weights")
            scale = (block.abs().amax(-1) / 7).clamp_min(torch.finfo(torch.float32).tiny)
            encoded = (block / scale[:, None]).round().clamp(-7, 7).to(torch.int8).flatten()
            encoded = encoded.to(torch.uint8) & 15
            offset = group * group_size // 2
            packed[offset:offset + encoded.numel()//2].copy_(encoded[::2] | (encoded[1::2] << 4))
            scales[group:group+count].copy_(scale)
        return cls(packed, scales, weight.shape, group_size)

    def sample(self, indices):
        if self.packed.device.type != "cpu" or indices.device.type != "cpu":
            raise ValueError("INT4 masters and sample indices must remain on CPU")
        encoded = (self.packed[indices // 2] >> ((indices % 2) * 4)) & 15
        signed = encoded.to(torch.int16)
        signed = torch.where(signed >= 8, signed - 16, signed)
        return signed.float() * self.scales[indices // self.group_size]

    def dequantize_into(self, destination, *, check_interrupt=None):
        if (destination.device.type != "cpu" or destination.shape != self.shape
                or not destination.is_contiguous() or not destination.is_floating_point()):
            raise ValueError("Use a matching contiguous CPU floating destination")
        flat = destination.view(-1)
        chunk = max(self.group_size, (65536 // self.group_size) * self.group_size)
        for start in range(0, flat.numel(), chunk):
            if check_interrupt is not None:
                check_interrupt()
            end = min(start + chunk, flat.numel())
            indices = torch.arange(start, end)
            flat[start:end].copy_(self.sample(indices))
        return destination


class Int4QwenExpert(nn.Module):
    """Qwen's gated SiLU MLP, with CPU packed matrices instead of Parameters."""

    def __init__(self, matrices):
        super().__init__()
        if set(matrices) != {"gate_proj", "up_proj", "down_proj"}:
            raise ValueError("A Qwen expert requires gate/up/down projections")
        self.matrices = nn.ModuleDict(matrices)

    def forward(self, inputs, weights=None):
        if weights is None:
            raise RuntimeError("Packed INT4 experts require their fixed staging pool")
        return self.forward_staged(inputs, weights)

    def forward_staged(self, inputs, weights):
        return F.linear(F.silu(F.linear(inputs, weights["gate_proj"]))
                        * F.linear(inputs, weights["up_proj"]), weights["down_proj"])


class Int4ExpertPool:
    """CPU-decode INT4 masters into fixed pinned host and FP16 device slabs.

    This intentionally benchmarks offload/staging, not native INT4 GPU arithmetic.
    Host staging waits cooperatively before reusing a pinned buffer still consumed
    by a CUDA transfer. Merely waiting on the GPU stream would not protect CPU writes.
    """

    def __init__(self, shapes, *, device, dtype=torch.float16):
        self.shapes = dict(shapes)
        size = sum(math.prod(shape) for shape in self.shapes.values())
        self.slab = TensorSlab(1, size, device=device, dtype=dtype)
        self.host = torch.zeros(size, dtype=dtype, pin_memory=self.slab.storage.is_cuda)
        self._ready = None
        if self.slab.storage.is_cuda:
            self._ready = torch.cuda.Event()
            self._ready.record(torch.cuda.current_stream(self.slab.storage.device))
        self.interrupt_event = None

    def _check_interrupt(self):
        if self.interrupt_event is not None and self.interrupt_event.is_set():
            from .execution import RoutingInterrupted
            raise RoutingInterrupted("INT4 staging interrupted")

    def run(self, expert, inputs):
        if torch.is_grad_enabled() or expert.training:
            raise RuntimeError("INT4 staging is inference-only")
        if inputs.device != self.slab.storage.device or inputs.dtype != self.slab.storage.dtype:
            raise ValueError("Inputs must match the fixed staging slab")
        if {name: matrix.shape for name, matrix in expert.matrices.items()} != self.shapes:
            raise ValueError("Expert matrix layout does not match this pool")
        with self.slab.acquire() as lease:
            try:
                if self._ready is not None:
                    while not self._ready.query():
                        self._check_interrupt()
                        time.sleep(0.001)
                weights, offset = {}, 0
                for name, matrix in expert.matrices.items():
                    self._check_interrupt()
                    count = math.prod(matrix.shape)
                    host = self.host[offset:offset+count].view(matrix.shape)
                    matrix.dequantize_into(host, check_interrupt=self._check_interrupt)
                    weights[name] = lease.copy_from(host, offset)
                    offset += count
                return expert(inputs, weights)
            finally:
                if self._ready is not None:
                    self._ready.record(lease.stream)
