"""Fixed ring pages. Native CUDA is opt-in and compiled lazily on first use."""

from functools import lru_cache
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch


@lru_cache(maxsize=1)
def load_native():
    from torch.utils.cpp_extension import CUDA_HOME, load
    if not torch.cuda.is_available() or CUDA_HOME is None:
        raise RuntimeError("Native slabs require CUDA PyTorch, a GPU, nvcc and a C++ compiler")
    sources = Path(__file__).parent / "csrc"
    return load(name="moe2council_slab", sources=[str(sources / name) for name in
                ("bindings.cpp", "slab_allocator.cu", "slab_allocator.cpp",
                 "slab_allocator_kernel.cu")], verbose=False)


class RingPageManager:
    """Inference-only FP16/FP32 matrices [out, in] in one contiguous slab.

    All calls and consumption of returned views must use the construction stream.
    Views/pointers are borrowed: retain this manager and never mutate them outside
    its lock. Switching pages changes an index, never copies weights.
    """

    def __init__(self, pages, out_features, in_features, *, device="cuda", backend="native", dtype=torch.float32):
        if any(type(n) is not int or n < 1 for n in (pages, out_features, in_features)):
            raise ValueError("Page count and matrix dimensions must be positive integers")
        if backend not in ("native", "torch"):
            raise ValueError("backend must be native or torch")
        if dtype not in (torch.float16, torch.float32):
            raise ValueError("Slab dtype must be float16 or float32")
        self.dtype = dtype
        self.device = torch.device(device)
        if self.device.type == "cuda":
            self.device = torch.device("cuda", self.device.index if self.device.index is not None
                                       else torch.cuda.current_device())
        self.shape = (pages, out_features, in_features)
        self.backend = backend
        self._lock = threading.RLock()
        self._stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        self._native = None
        if backend == "native":
            if self.device.type != "cuda":
                raise ValueError("Native slabs require a CUDA device")
            with torch.cuda.device(self.device):
                self._native = load_native().PageManager(pages, out_features, in_features, dtype == torch.float16)
        else:
            self._storage = torch.zeros(self.shape, device=self.device, dtype=dtype)
        self._active = 0

    def _check(self, page=None, check_stream=True):
        if page is not None and (type(page) is not int or not 0 <= page < self.shape[0]):
            raise ValueError("Page index out of bounds")
        if check_stream and self._stream is not None and torch.cuda.current_stream(self.device) != self._stream:
            raise RuntimeError("Use the page manager on its construction stream")

    def activate(self, page):
        with self._lock:
            self._check(page)
            if self._native is not None:
                self._native.activate(page)
            self._active = page

    def view(self, page=None, check_stream=True):
        with self._lock:
            page = self._active if page is None else page
            self._check(page, check_stream=check_stream)
            return self._native.view(page) if self._native is not None else self._storage[page]

    def pointer(self, page=None):
        with self._lock:
            page = self._active if page is None else page
            self._check(page, check_stream=False)
            tensor = self._native.view(page) if self._native is not None else self._storage[page]
            return tensor.data_ptr()

    def _matrix(self, value):
        if (value.shape != self.shape[1:] or value.dtype != self.dtype
                or value.device != self.device or not value.is_contiguous() or value.requires_grad):
            raise ValueError("Use contiguous inference matrices matching the slab dtype/device")

    def storage(self, check_stream=False):
        """Borrow the contiguous full slab, retaining its storage lifetime."""
        with self._lock:
            self._check(check_stream=check_stream)
            return self._native.storage() if self._native is not None else self._storage

    def write_rows(self, page, offset, values):
        """Stream-ordered append into a page, used for context and KV tokens."""
        with self._lock, torch.no_grad():
            self._check(page)
            if (values.ndim != 2 or values.shape[1] != self.shape[2] or values.shape[0] < 1
                    or type(offset) is not int or offset < 0
                    or offset + values.shape[0] > self.shape[1]
                    or values.dtype != self.dtype or values.device != self.device
                    or not values.is_contiguous() or values.requires_grad):
                raise ValueError("Invalid page write shape, offset, dtype, device or layout")
            if values.untyped_storage().data_ptr() == self.storage().untyped_storage().data_ptr():
                raise ValueError("Write source must not alias the slab")
            if self._native is not None:
                self._native.write_rows(page, offset, values)
            else:
                self.view(page)[offset:offset + values.shape[0]].copy_(values)

    def copy(self, page, weights):
        with self._lock, torch.no_grad():
            self._check(page)
            self._matrix(weights)
            # Overlapping copies have undefined CUDA memcpy semantics.
            if weights.untyped_storage().data_ptr() == self.view(page).untyped_storage().data_ptr():
                raise ValueError("Copy source must not alias the slab")
            if self._native is not None:
                self._native.copy(page, weights)
            else:
                self.view(page).copy_(weights)

    def zero(self, page):
        with self._lock, torch.no_grad():
            self._check(page)
            if self._native is not None:
                self._native.zero(page)
            else:
                self.view(page).zero_()

    def inject(self, delta):
        """Apply a simulated LoRA delta in place without replacing page storage."""
        with self._lock, torch.no_grad():
            self._check()
            self._matrix(delta)
            self.view().add_(delta)

    def forward(self, hidden):
        with self._lock, torch.no_grad():
            self._check()
            if (hidden.ndim != 2 or min(hidden.shape) < 1 or hidden.shape[1] != self.shape[2]
                    or hidden.dtype != self.dtype or hidden.device != self.device
                    or not hidden.is_contiguous() or hidden.requires_grad):
                raise ValueError("Use nonempty contiguous inference hidden states matching slab dtype/device")
            if self._native is not None:
                return self._native.forward(hidden)
            return hidden @ self.view().T

    def routed_linear(self, hidden, bias, position, page_size):
        """Compiled pointer selection plus cuBLAS projection with fused bias."""
        if self._native is not None:
            return self._native.routed_linear(hidden, bias, position, page_size)
        self.activate((position // page_size) % self.shape[0])
        return torch.nn.functional.linear(hidden, self.view(), bias)


class _StaticSlabAllocatorMeta(type):
    def __instancecheck__(cls, instance):
        try:
            return isinstance(instance, load_native().StaticSlabAllocator)
        except Exception:
            return False


class StaticSlabAllocator(metaclass=_StaticSlabAllocatorMeta):
    """Python wrapper and factory for the native C++/CUDA StaticSlabAllocator.

    Allocates a 2 GB pinned VRAM pool partitioned into uniform FP16 pages and
    exposes atomic, non-blocking mid-generation hot-patching on asynchronous streams.
    """

    def __new__(cls, page_bytes: int):
        return load_native().StaticSlabAllocator(page_bytes)


def format_rank_one_payload(
    a: torch.Tensor,
    b: torch.Tensor,
    version: Optional[float] = 1.0,
    *,
    dtype: torch.dtype = torch.float16,
    device: Optional[Union[torch.device, str]] = None,
) -> torch.Tensor:
    """Pack rank-one factors a (1, in_features) and b (out_features) with an optional version marker.

    Returns a contiguous 1D CUDA/host tensor:
        [a_0, ..., a_{in-1}, b_0, ..., b_{out-1}, version]
    satisfying the StaticSlabAllocator.atomic_hot_patch_slab memory contract.
    """
    if a.ndim > 2 or b.ndim > 2:
        raise ValueError("Rank-1 factors a and b must have at most 2 dimensions")
    target_device = device if device is not None else a.device
    a_flat = a.reshape(-1).to(device=target_device, dtype=dtype)
    b_flat = b.reshape(-1).to(device=target_device, dtype=dtype)
    if not a_flat.isfinite().all() or not b_flat.isfinite().all():
        raise ValueError("Rank-one payload factors must contain only finite numbers")
    if version is not None:
        marker = torch.tensor([float(version)], dtype=dtype, device=target_device)
        if not marker.isfinite().all():
            raise ValueError("Rank-one version marker must be finite in the payload dtype")
        payload = torch.cat((a_flat, b_flat, marker))
    else:
        payload = torch.cat((a_flat, b_flat))
    return payload.contiguous()


class NREMHotPatchBridge:
    """Bridge connecting background NREM workers to live StaticSlabAllocator hot-patching.

    Provides non-blocking, stream-ordered staging and hot-patching:
    - Background NREM worker formats delta weights on an isolated producer stream.
    - atomic_hot_patch_slab queues async transfers on the allocator's transfer stream,
      ensuring compute_stream waits before reading without host blocking.
    - Monotonically advances and tracks version markers across slab pages.
    """

    def __init__(
        self,
        allocator: Any,
        worker: Optional[Any] = None,
        *,
        device: Optional[Union[torch.device, str, int]] = None,
    ):
        self.raw_allocator = allocator
        self.allocator = getattr(allocator, "allocator", allocator)
        self.worker = worker

        if device is not None:
            self.device = torch.device(device)
        elif hasattr(self.allocator, "device"):
            alloc_dev = self.allocator.device
            dev_idx = alloc_dev() if callable(alloc_dev) else alloc_dev
            self.device = torch.device("cuda", dev_idx) if isinstance(dev_idx, int) else torch.device(dev_idx)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda", torch.cuda.current_device())
        else:
            self.device = torch.device("cpu")

        self.producer_stream = (
            torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        )
        self._versions: Dict[int, float] = {}
        self._lock = threading.RLock()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def next_version(self, page_id: int) -> float:
        """Advance and return the next monotonic version marker for page_id."""
        with self._lock:
            cur = self._versions.get(page_id, 0.0)
            nxt = cur + 1.0
            self._versions[page_id] = nxt
            return nxt

    def get_version(self, page_id: int) -> float:
        with self._lock:
            return self._versions.get(page_id, 0.0)

    def set_version(self, page_id: int, version: float):
        with self._lock:
            self._versions[page_id] = float(version)

    def stage_rank_one(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        page_id: Optional[int] = None,
        version: Optional[float] = None,
    ) -> torch.Tensor:
        """Format and stage a rank-one payload on the producer stream."""
        if version is None and page_id is not None:
            version = self.next_version(page_id)
        elif version is None:
            version = 1.0

        stream_ctx = (
            torch.cuda.stream(self.producer_stream)
            if self.producer_stream is not None
            else threading.Lock()
        )
        with stream_ctx:
            payload = format_rank_one_payload(a, b, version=version, device=self.device)
            return payload

    def stage_and_patch_async(
        self,
        target_page_id: int,
        staging: torch.Tensor,
        *,
        expected_ring_id: Optional[int] = None,
        copy_bytes: Optional[int] = None,
        producer_stream: Optional[torch.cuda.Stream] = None,
    ) -> Optional[torch.cuda.Event]:
        """Submit an atomic hot patch asynchronously from the producer stream."""
        stream = producer_stream or self.producer_stream
        if self.device.type == "cuda" and stream is not None:
            with torch.cuda.stream(stream):
                if staging.device != self.device:
                    staging = staging.to(self.device)
                if not staging.is_contiguous():
                    staging = staging.contiguous()

                self.allocator.atomic_hot_patch_slab(
                    target_page_id,
                    staging,
                    copy_bytes=copy_bytes,
                    expected_ring_id=expected_ring_id,
                )
                done_event = torch.cuda.Event()
                done_event.record(stream)
                return done_event
        else:
            if hasattr(self.allocator, "atomic_hot_patch_slab"):
                self.allocator.atomic_hot_patch_slab(
                    target_page_id,
                    staging,
                    copy_bytes=copy_bytes,
                    expected_ring_id=expected_ring_id,
                )
            return None

    def submit_rank_one_patch(
        self,
        target_page_id: int,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        expected_ring_id: Optional[int] = None,
        version: Optional[float] = None,
        wait: bool = False,
        timeout: Optional[float] = None,
    ) -> Any:
        """Stage and submit a rank-one patch, optionally dispatched through the NREM worker."""
        if version is None:
            version = self.next_version(target_page_id)
        else:
            self.set_version(target_page_id, version)

        def _task():
            staging = self.stage_rank_one(a, b, page_id=target_page_id, version=version)
            return self.stage_and_patch_async(
                target_page_id,
                staging,
                expected_ring_id=expected_ring_id,
            )

        if self.worker is not None:
            if wait:
                return self.worker.submit_and_wait(_task, timeout=timeout or 30.0)
            return self.worker.submit(_task)
        else:
            event = _task()
            if wait and event is not None:
                event.synchronize()
            return event

    def rollback(
        self,
        target_page_id: int,
        payload_numel: int,
        *,
        expected_ring_id: Optional[int] = None,
        wait: bool = False,
        timeout: Optional[float] = None,
    ) -> Any:
        """Roll back live slab weights to zero (unpatched) with version marker 0."""
        self.set_version(target_page_id, 0.0)

        def _task():
            stream_ctx = (
                torch.cuda.stream(self.producer_stream)
                if self.producer_stream is not None
                else threading.Lock()
            )
            with stream_ctx:
                zeros = torch.zeros(payload_numel, dtype=torch.float16, device=self.device)
                return self.stage_and_patch_async(
                    target_page_id,
                    zeros,
                    expected_ring_id=expected_ring_id,
                )

        if self.worker is not None:
            if wait:
                return self.worker.submit_and_wait(_task, timeout=timeout or 30.0)
            return self.worker.submit(_task)
        else:
            event = _task()
            if wait and event is not None:
                event.synchronize()
            return event

    @staticmethod
    def read_live_marker(tensor_view: torch.Tensor, marker_offset: int) -> float:
        """Read the version marker float from a live slab view."""
        if tensor_view.numel() > marker_offset:
            return float(tensor_view[marker_offset].item())
        return 0.0

