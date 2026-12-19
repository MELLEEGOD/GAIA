"""One active FP16 conversation. Ring snapshots are immutable HND prefixes."""
from dataclasses import dataclass
import mmap
from pathlib import Path
from uuid import uuid4

from core.atomic_io import atomic_write_chunks
import tempfile

import torch

from ..gaia_control.interfaces import LocalSlabStore
from .native import load_native


@dataclass(frozen=True)
class SlabConfig:
    arena_bytes: int = 1 << 30
    anchors: int = 128
    window: int = 1408
    spotlight: int = 2560
    page: int = 32
    refresh: int = 4
    threads: int = 6
    swap_dir: str | None = None
    fetch: str = "dma"
    magicpig: bool = False

    def __post_init__(self):
        if self.fetch not in ("dma", "mapped") or type(self.magicpig) is not bool:
            raise ValueError("Select dma or mapped fetch and a boolean MagicPIG option")
        if any(type(n) is not int or n < 1 for n in (
                self.arena_bytes, self.anchors, self.window, self.spotlight,
                self.page, self.refresh, self.threads)):
            raise ValueError("Positive integer slab parameters required")
        if (self.threads > 64 or self.window < 256 or self.arena_bytes % (256*self.page)
                or any(n % self.page for n in (self.anchors, self.window, self.spotlight))):
            raise ValueError("Use aligned FP16 pages, window >= 256 and at most 64 threads")


class NativeSlabStore(LocalSlabStore):
    """Phase 2 residual catalog plus an independently addressable FP16 KV tier."""
    def __init__(self, model, capacity, layout=SlabConfig()):
        super().__init__(model)
        c = model.config
        if c.head_dim != 128 or not 0 < capacity <= 32768:
            raise ValueError("Expected Qwen3 FP16 context up to 32768")
        self.stream = torch.cuda.current_stream()
        self.layers, self.heads = c.num_hidden_layers, c.num_key_value_heads
        self.layout, self.capacity = layout, capacity
        self.length = 0
        self.snapshots, self.cold = {}, {}
        local = layout.anchors + layout.window
        required = 512*self.layers*self.heads*(local + layout.spotlight)
        if required > layout.arena_bytes:
            raise MemoryError("The three zones exceed the static arena")
        native = load_native()
        if torch.cuda.memory_reserved() + layout.arena_bytes + (512 << 20) > 4.5 * 2**30:
            raise MemoryError("Arena leaves insufficient workspace under 4.5 GiB")
        self.arena = native.StaticSlabAllocator(layout.arena_bytes, 256*layout.page)

        def zone(tokens):
            shape = (self.layers, 2, self.heads, tokens, 128)
            return self.arena.reserve(2*self.layers*self.heads*tokens//layout.page).view(shape)

        self.local, self.spot = zone(local), zone(layout.spotlight)
        mapped = layout.fetch == "mapped"
        self.chart = native.pinned(self.layers, self.heads, capacity, mapped)
        self.mapped = native.device_view(self.chart) if mapped else None
        self.stage = native.pinned(self.layers, self.heads, layout.spotlight)

    def check_stream(self):
        if torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Use the KV store on its owning compute stream")

    def discard(self, ring_id):
        """Release all saved copies of one ring, including delete-on-close mmap."""
        self.check_stream()
        if ring_id in self.cold:
            self.cold[ring_id][0].close()
            del self.cold[ring_id]
        self.snapshots.pop(ring_id, None)
        self.evicted.pop(ring_id, None)

    def evict_to_ram(self, ring_id, patch, *, length=None):
        self.check_stream()
        self.stream.synchronize()
        n = self.length if length is None else length
        if not 0 <= n <= self.length:
            raise ValueError("Invalid evicted prefix")
        # A long mapped prefix already lives in pinned RAM. Spill it directly
        # before the next turn can overwrite the chart.
        if self.mapped is not None and n > self.local.size(3) + self.spot.size(3):
            self._spill(ring_id, self.chart[:, :, :, :n])
            super().evict_to_ram(ring_id, patch)
            self.snapshots.pop(ring_id, None)
            return
        snapshot = None
        if n:
            snapshot = load_native().pinned(self.layers, self.heads, n)
            snapshot.copy_(self.chart[:, :, :, :n])
        super().evict_to_ram(ring_id, patch)
        self.snapshots[ring_id] = snapshot
        if ring_id in self.cold:
            self.cold.pop(ring_id)[0].close()

    def swap_out(self, ring_id):
        """Keep the file private and delete on close, including on Windows."""
        if ring_id in self.cold:
            return self.evicted[ring_id]
        snap = self.snapshots[ring_id]
        if snap is not None:
            self._spill(ring_id, snap)
            del self.snapshots[ring_id]
        return self.evicted[ring_id]

    def _spill(self, ring_id, snap):
        if self.layout.swap_dir:
            path = Path(self.layout.swap_dir) / (uuid4().hex + ".fp16")
            atomic_write_chunks(path, (memoryview(head.numpy()).cast("B")
                for layer in snap for bank in layer for head in bank))
            if ring_id in self.cold:
                self.cold[ring_id][0].close()
            self.cold[ring_id] = path.open("rb"), snap.size(3)
            return
        f = tempfile.TemporaryFile()
        try:
            f.truncate(snap.nbytes)
            with mmap.mmap(f.fileno(), snap.nbytes) as mm:
                torch.frombuffer(mm, dtype=torch.float16).view_as(snap).copy_(snap)
                mm.flush()
        except BaseException:
            f.close()
            raise
        if ring_id in self.cold:
            self.cold[ring_id][0].close()
        self.cold[ring_id] = f, snap.size(3)

    def read_swap(self, file, dst):
        with mmap.mmap(file.fileno(), dst.nbytes, access=mmap.ACCESS_COPY) as mm:
            dst.copy_(torch.frombuffer(mm, dtype=torch.float16).view_as(dst))

    def prefetch(self, patch, *, ring_id=None):
        """Ordinary Phase 2 publication preserves live history. Explicit restore
        replaces the prefix between turns, after draining prediction work.
        """
        factors = super().prefetch(patch)
        if ring_id is not None:
            self.check_stream()
            if self.evicted[ring_id] != patch:
                raise ValueError("Ring patch mismatch")
            self.rewind(0)  # Drain any scanner before replacing its source.
            self.stream.synchronize()
            if ring_id in self.cold and ring_id not in self.snapshots:
                f, n = self.cold[ring_id]
                self.read_swap(f, self.chart[:, :, :, :n])
            else:
                snap = self.snapshots[ring_id]
                n = 0 if snap is None else snap.size(3)
                if n:
                    self.chart[:, :, :, :n].copy_(snap)
            self.rewind(n)
        return factors

    def rewind(self, n):
        self.check_stream()
        self.length = n
        if not n:
            return
        self.stream.synchronize()
        # Reconstruct physical circular order from logical HND positions.
        a, w = self.layout.anchors, self.layout.window
        rows = torch.arange(min(n, a+w))
        rows[a:] += ((n-1-rows[a:])//w)*w
        staging = torch.empty_like(self.local, device="cpu", pin_memory=True)
        torch.index_select(self.chart, 3, rows, out=staging[:, :, :, :len(rows)])
        self.arena.upload(self.local, staging)
