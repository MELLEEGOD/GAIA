"""Symmetric group-64 INT4. Two halves of each group share a byte."""
from functools import lru_cache
import os
from pathlib import Path
import sys

import torch
from torch import nn
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

if triton is None:
    def _triton_jit(kernel):
        return kernel
else:
    _triton_jit = triton.jit

_constexpr = tl.constexpr if tl is not None else None


@lru_cache(maxsize=1)
def load_w4():
    from torch.utils.cpp_extension import load
    root = Path(__file__).parent / "csrc"
    sources = ("bindings.cpp", "w4.cu", "decode_runner.cpp", "fused_decode_ops.cu", "attention.cu")
    return load(name="gaia_w4_sm75", sources=[str(root / f) for f in sources],
                extra_cflags=["/O2" if sys.platform == "win32" else "-O3"],
                extra_cuda_cflags=["-O3", "-arch=sm_75", "-Xptxas=-v,-warn-spills"])


@_triton_jit
def _expand(W, S, Out, BLOCK: _constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    w = tl.load(W + i).to(tl.int32)
    s = tl.load(S + i // 32).to(tl.float32)
    j = i // 32 * 64 + i % 32
    tl.store(Out + j, ((w & 15) - 8) * s)
    tl.store(Out + j + 32, ((w >> 4) - 8) * s)


@_triton_jit
def _gemv(X, W, S, Out, N: _constexpr, BLOCK: _constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    valid = i < N // 2
    w = tl.load(W + row * (N // 2) + i, valid, 0).to(tl.int32)
    s = tl.load(S + row * (N // 64) + i // 32, valid, 0.).to(tl.float32)
    j = i // 32 * 64 + i % 32
    lo = (((w & 15) - 8) * s).to(tl.float16)
    hi = (((w >> 4) - 8) * s).to(tl.float16)
    a = tl.load(X + j, valid, 0.).to(tl.float32)
    b = tl.load(X + j + 32, valid, 0.).to(tl.float32)
    tl.store(Out + row, tl.sum(a * lo + b * hi, 0))


class Int4Linear(nn.Module):
    matching = False

    def __init__(self, matrix):
        super().__init__()
        self.out_features, self.in_features = matrix.shape
        if self.in_features % 64 or matrix.numel() % 2048:
            raise ValueError("Expected complete Qwen3 projection tiles")
        packed = torch.empty(matrix.numel() // 2, device="cuda", dtype=torch.uint8)
        scales = torch.empty(matrix.numel() // 64, device="cuda", dtype=torch.float16)
        for offset, block in enumerate(matrix.flatten().split(2**21)):
            x = block.cuda().float().view(-1, 64)
            scale = (x.abs().amax(1) / 7).clamp_min_(2**-24).half()
            q = ((x / scale[:, None]).round_().clamp_(-7, 7) + 8).byte()
            low, high = q.chunk(2, dim=1)
            start = offset * 2**21
            packed[start//2:(start+block.numel())//2].copy_((low | (high << 4)).flatten())
            scales[start//64:(start+block.numel())//64].copy_(scale)
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.native = (torch.cuda.get_device_capability() == (7, 5)
                       and os.getenv("GAIA_W4_TRITON") != "1")
        if self.native:
            self.legacy = os.getenv("GAIA_FUSED_DECODE") == "0"
            self.workspace = scales.new_empty(4, self.in_features)
            self.project = load_w4().project
            # One compute stream per backbone. Borrowed until this projection's
            # next call, like the graph logits. Build all ordinary views here.
            scratch = scales.new_empty((4, self.out_features))
            self.outputs = {(m, self.in_features): scratch[:m] for m in range(1, 5)}
            self.outputs.update({(1, *shape): t[None] for shape, t in list(self.outputs.items())})
            self.outputs[(self.in_features,)] = scratch[0]

    def unpack(self):
        if triton is None:
            raise RuntimeError("triton is required for GPU INT4 kernels")
        out = self.scales.new_empty(self.out_features, self.in_features)
        _expand[(self.packed.numel() // 1024,)](self.packed, self.scales, out, 1024)
        return out

    def forward(self, x):
        if (self.native and x.dtype == torch.float16 and x.is_contiguous()
                and x.numel() <= 4*self.in_features and x.data_ptr() % 16 == 0):
            out = self.outputs.get(x.shape)
            if out is not None:
                self.project(x, self.packed, self.scales, out, self.matching, self.legacy,
                             self.workspace)
                return out
        if x.numel() != self.in_features:
            return nn.functional.linear(x, self.unpack())
        if triton is None:
            raise RuntimeError("triton is required for GPU INT4 kernels")
        out = x.new_empty(*x.shape[:-1], self.out_features)
        _gemv[(self.out_features,)](x.contiguous(), self.packed, self.scales, out,
                                    self.in_features, triton.next_power_of_2(self.in_features // 2))
        return out
