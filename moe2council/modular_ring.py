"""Fixed-address residual ring with stream-ordered, decode-boundary publication."""

from contextlib import nullcontext
from threading import get_ident

import torch
from torch import nn
from torch.nn import functional as F

from .expert_sheet import ExpertSheet, SheetSlicePlan


class ActiveRing:
    """K expert columns plus a [layer, K] mask; all addresses survive ring swaps.

    Construct, publish and consume on one owning compute stream/thread. Publication
    waits for previous compute before overwriting, then fences subsequent compute.
    The copy stream owns all DMA; graph replay never reads the host sheet.
    """

    def __init__(self, sheet, slots=2, *, device="cpu"):
        if type(slots) is not int or slots < 1:
            raise ValueError("Use a positive active slot count")
        self.sheet, self.spec, self.slots = sheet, sheet.spec, slots
        self.device = torch.device(device)
        if self.device.type == "cuda" and not sheet.storage.is_pinned():
            raise ValueError("CUDA materialization requires a pinned host sheet")
        self.storage = torch.zeros((slots, self.spec.layers * self.spec.cell_bytes), dtype=torch.uint8, device=device)
        self.slot_table = torch.zeros((self.spec.layers, slots), dtype=torch.float16, device=device)
        self._thread = get_ident()
        self.compute_stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        self.copy_stream = torch.cuda.Stream(device=self.device) if self.compute_stream is not None else None
        self._published = torch.cuda.Event() if self.compute_stream is not None else None
        self._consumed = torch.cuda.Event() if self.compute_stream is not None else None
        self._signatures = [None] * slots
        self.active = ()
        self.closed = False
        self.dma_bytes = self.dma_copies = 0
        # Build weight views once, outside capture/replay.
        self.cells = [[ExpertSheet.views(self.storage[k, l * self.spec.cell_bytes:(l + 1) * self.spec.cell_bytes], self.spec)
                       for k in range(slots)] for l in range(self.spec.layers)]

    def _check(self):
        if self.closed:
            raise RuntimeError("Ring is closed")
        if get_ident() != self._thread or (self.compute_stream is not None
                and torch.cuda.current_stream(self.device) != self.compute_stream):
            raise RuntimeError("Use ring on its owning compute stream/thread")

    def materialize_ring(self, plans):
        self._check()
        if isinstance(plans, SheetSlicePlan):
            plans = (plans,)
        plans = tuple(plans)
        if len(plans) > self.slots:
            raise ValueError("Ring exceeds active slot capacity")
        # Rebuild descriptors: callers cannot forge offsets or cross sheet layouts.
        for plan in plans:
            if plan.spec != self.spec or plan != SheetSlicePlan.stitched(self.spec, plan.selection):
                raise ValueError("Invalid or incompatible sheet slice plan")
        # All cell views share this Torch mutation counter. Raw NumPy/.data
        # writes are outside the sheet mutation contract, as with model weights.
        revision = self.sheet.storage._version
        signatures = [(plan.selection, revision) for plan in plans]
        changed = [k for k, signature in enumerate(signatures) if signature != self._signatures[k]]
        mask_changed = self.active != tuple(plan.selection for plan in plans)
        self.dma_bytes = self.dma_copies = 0
        if not changed and not mask_changed:
            return dict(dma_bytes=0, dma_copies=0, cache_hit=True)
        if self.copy_stream is not None:
            self._consumed.record(self.compute_stream)
            self.copy_stream.wait_event(self._consumed)
        context = torch.cuda.stream(self.copy_stream) if self.copy_stream is not None else nullcontext()
        with torch.no_grad(), context:
            for k in changed:
                for offset, dest, count in plans[k].spans:
                    self.storage[k, dest:dest + count].copy_(self.sheet.storage[offset:offset + count], non_blocking=True)
                    self.dma_bytes += count
                    self.dma_copies += 1
            # Device fills avoid a mutable host-mask lifetime and an extra DMA.
            self.slot_table.zero_()
            self.slot_table[:, :len(plans)].fill_(1)
            if self.copy_stream is not None:
                self._published.record(self.copy_stream)
        if self.compute_stream is not None:
            self.compute_stream.wait_event(self._published)
        for k, signature in enumerate(signatures):
            self._signatures[k] = signature
        self.active = tuple(plan.selection for plan in plans)
        return dict(dma_bytes=self.dma_bytes, dma_copies=self.dma_copies, cache_hit=False)

    def close(self):
        if self.closed:
            return
        self._check()
        if self.compute_stream is not None:
            self.compute_stream.synchronize()
            self.copy_stream.synchronize()
        self.cells.clear()
        self.storage = self.slot_table = self.sheet = None
        self.compute_stream = self.copy_stream = self._published = self._consumed = None
        self.closed = True


class ModularFFN(nn.Module):
    """Anchor plus static K gated SwiGLU residuals, using only resident tensors."""

    def __init__(self, anchor, ring, layer):
        super().__init__()
        self.anchor = anchor
        self.cells = ring.cells[layer]
        self.mask = ring.slot_table[layer]
        self.gate_scale = ring.spec.hidden_size ** -.5

    def forward(self, x):
        output = self.anchor(x)
        # Slot count is fixed at construction; tracing always emits every slot.
        for k, cell in enumerate(self.cells):
            hidden = F.silu(F.linear(x, cell["gate_proj"])) * F.linear(x, cell["up_proj"])
            residual = F.linear(hidden, cell["down_proj"])
            gate = torch.sigmoid(F.linear(x, cell["router"].unsqueeze(0)) * self.gate_scale)
            output = output + residual * gate * self.mask[k]
        return output
