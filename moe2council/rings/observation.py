"""Bounded asynchronous ingestion; 30–60 FPS is a target, not a latency guarantee."""

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
import threading

import torch

from ..manifests import ManifestRegistry, TensorSignature


class ObservationRing(ABC):
    """Subclasses consume owned feature snapshots on a single ordered worker.

    Ingest never waits for processing. A full queue raises BufferError rather
    than accumulating stale frames. CUDA producers must finish their writes on
    the calling stream before ingest; an event orders worker reads after them.
    Close from the owner thread; context-manager exit drains all accepted work.
    """

    def __init__(self, *, fps=60, capacity=4, registry=None):
        if not 30 <= fps <= 60 or type(capacity) is not int or capacity < 1:
            raise ValueError("Use fps in [30, 60] and positive queue capacity")
        self.fps = fps
        self.registry = registry if registry is not None else ManifestRegistry()
        self._slots = threading.BoundedSemaphore(capacity)
        self._lock = threading.Lock()
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="observation")

    def ingest(self, features, modality):
        TensorSignature.from_tensor(features, modality)
        if modality not in ("visual", "audio"):
            raise ValueError("Observation rings accept visual or audio features")
        with self._lock:
            if self._closed:
                raise RuntimeError("Observation ring is closed")
            if not self._slots.acquire(blocking=False):
                raise BufferError("Observation queue is full")
            try:
                # Snapshot protects against producer buffer reuse on the same stream.
                snapshot = features.detach().clone()
                event = None
                if snapshot.is_cuda:
                    event = torch.cuda.Event()
                    event.record(torch.cuda.current_stream(snapshot.device))
                future = self._executor.submit(self._consume, snapshot, modality, event)
                # Cancelled work never enters _consume to return its slot.
                future.add_done_callback(lambda task: self._slots.release() if task.cancelled() else None)
                return future
            except BaseException:
                self._slots.release()
                raise

    def _consume(self, features, modality, event):
        try:
            if event is not None:
                with torch.cuda.device(features.device):
                    stream = torch.cuda.current_stream(features.device)
                    stream.wait_event(event)
                    features.record_stream(stream)
                    return self.process(features, self.registry.resolve(features, modality))
            return self.process(features, self.registry.resolve(features, modality))
        finally:
            self._slots.release()

    @abstractmethod
    def process(self, features, manifest):
        """Return a result (or raise); failures propagate through the Future."""

    def close(self):
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
