"""Single-owner metadata. Only immutable files and one pinned buffer cross threads."""
from concurrent.futures import ThreadPoolExecutor
import logging
import mmap
import os
from pathlib import Path
from threading import Event

import torch

from .native import load_native


def background_priority():
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.SetThreadPriority(kernel.GetCurrentThread(), 0x10000)  # THREAD_MODE_BACKGROUND_BEGIN


class BacklinkPrefetch:
    def __init__(self, store):
        self.store = store
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="backlink", initializer=background_priority)
        self.slot = self.key = self.future = self.active = None
        self.cancel = Event()

    @torch.inference_mode()
    def _load(self, path, n, cancel):
        with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mm:
            if cancel.is_set():
                return
            s = self.store
            if self.slot is None or self.slot.size(3) < n:
                self.slot = None
                self.slot = load_native().pinned(s.layers, s.heads, n)
            size = 2*s.heads*n*128
            for i, layer in enumerate(self.slot):
                if cancel.is_set():
                    return
                layer[:, :, :n].copy_(torch.frombuffer(mm, dtype=torch.half,
                    count=size, offset=i*size*2).view(2, s.heads, n, 128))

    def schedule(self, candidates):
        s = self.store
        target = next((k for k in candidates if k in s.cold), None)
        key = (target, *s.cold[target]) if target is not None else None
        if key == self.key:
            return
        self.cancel.set()
        if self.future:
            self.future.cancel()
        self.key = key
        self.future = None
        if key:
            self.release()
            self.cancel = Event()
            self.future = self.pool.submit(self._load, Path(key[1].name), key[2], self.cancel)

    def release(self):
        if self.active is not None:
            ring, view = self.active
            if self.store.snapshots.get(ring) is view:
                del self.store.snapshots[ring]
            self.active = None

    def promote(self, ring):
        if not self.future or not self.future.done() or self.key != (ring, *self.store.cold.get(ring, ())):
            return False
        try:
            self.future.result()
        except Exception:
            logging.exception("Backlink staging failed, retaining disk snapshot")
            return False
        finally:
            self.future = self.key = None
        view = self.slot[:, :, :, :self.store.cold[ring][1]]
        self.store.snapshots[ring] = view
        self.active = ring, view
        return True

    def reset(self):
        self.schedule(())
        self.release()
        # Queue behind any cancelled layer copy before dropping the last pin.
        if self.slot is not None or self.cancel.is_set():
            self.pool.submit(setattr, self, "slot", None).result()

    def close(self):
        self.schedule(())
        self.pool.shutdown()
        self.release()
        self.slot = None
