"""Single producer on the compute stream, one bounded background scan."""
from concurrent.futures import ThreadPoolExecutor
import time
import weakref

import torch

from ..gaia_control.interfaces import FlashlightPredictor
from .native import load_native


class CpuFlashlightPredictor(FlashlightPredictor):
    """One index per active KV store. Only the worker writes index and stage."""
    def __init__(self, store):
        self._store = weakref.ref(store)
        self.index = torch.empty((store.layers, store.heads, store.capacity, 32), dtype=torch.uint8)
        self.indexed = 0
        self.focus = -1
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flashlight")
        self.pending = None
        self.packing = []
        self.pack_ms = 0.
        self.scans = []
        self.transfers = []
        self.pins = 0
        self.ema = None
        self.transfer = torch.cuda.ExternalStream(store.arena.transfer_stream())
        # Bound transient DMA workspace independent of the illuminated budget.
        page = store.layout.page
        batch = max(1, (16 << 20)//(256*page))
        self.scratch = store.spot.new_empty(batch, page*128)
        self.dest = torch.empty(batch, device="cuda", dtype=torch.long)
        self.slots = torch.empty(store.spot.numel()//(128*page), pin_memory=True,
                                 dtype=torch.long)
        self.selected = self.visible = None
        self.tail = None
        if store.layout.magicpig:
            from .magicpig import CenteredLSH
            self.tail = CenteredLSH(store)
        if store.mapped is not None:
            self.wanted = torch.full((store.layers, store.heads, store.layout.spotlight//page),
                                     -1, device="cuda", dtype=torch.int32)
            self.resident = torch.full_like(self.wanted, -1)
            self.inbox = self.wanted.new_zeros(self.wanted.numel()+1)

    @property
    def store(self):
        store = self._store()
        if store is None:
            raise RuntimeError("KV store was released")
        return store

    def score_and_stage(self, user_id, ring_id, intent, candidates, store):
        """Score [layers, heads, queries, 128] against a half-open token interval."""
        if store is not self.store:
            raise ValueError("Index belongs to a different conversation")
        first, stop = candidates
        c = store.layout
        count = min(c.spotlight, stop-first)
        shape = (store.layers, 2, store.heads, count, 128)
        stage = store.stage.flatten()[:store.layers*2*store.heads*count*128].view(shape)
        ids = torch.empty((store.layers, store.heads, count//c.page), dtype=torch.int32)
        start = time.perf_counter()
        load_native().score(store.chart, self.index, intent, stage, ids,
                            self.indexed, stop, first, stop, c.page, c.threads, self.focus)
        self.indexed = stop
        return ids, stage, (time.perf_counter()-start)*1000

    def _delta(self, intent, interval):
        store = self.store
        c = store.layout
        first, stop = interval
        k = min(c.spotlight, stop-first)//c.page
        shape = (store.layers, store.heads, k)
        resident = torch.full(shape, -1, dtype=torch.int32)
        if self.selected is not None:
            resident[..., :self.selected.size(-1)] = self.selected
        if self.ema is None:
            self.ema = torch.full(intent.shape[:-1], float("nan"))
        ids = torch.empty_like(resident, pin_memory=store.mapped is not None)
        pins = self.pins
        if self.selected is None:
            pins = min(k, round(.0027*(stop+c.window)/c.page))
        stage = store.stage.flatten()[:ids.numel()*2*c.page*128].view(
            store.layers, 2, store.heads, k*c.page, 128)
        start = time.perf_counter()
        n = load_native().score(store.chart, self.index, intent, stage, ids,
            self.indexed, stop, first, stop, c.page, c.threads, self.focus,
            [self.ema, resident, self.slots[:2*ids.numel()]], c.spotlight//c.page,
            pins, self.pins, store.mapped is not None)
        self.indexed = stop
        samples = None if self.tail is None else self.tail.sample(
            store.chart, intent, ids, first, stop, c.page)
        # Once visibility is fixed, publish even to already queued replays.
        # Coupled tail estimates and growing prefixes still publish together
        # on the compute stream between batches.
        async_ids = (store.mapped is not None and self.tail is None and
                     self.selected is not None and self.selected.shape == self.wanted.shape)
        if async_ids:
            with torch.cuda.stream(self.transfer):
                self.inbox[:-1].copy_(ids.flatten(), non_blocking=True)
                load_native().page_table(self.inbox, self.wanted, True)
                posted = self.transfer.record_event()
            while not posted.query():
                time.sleep(.0002)
        return ids, n, pins, (time.perf_counter()-start)*1000, samples, async_ids

    def fetch(self):
        store = self.store
        if store.mapped is not None:
            load_native().page_table(self.inbox, self.wanted, False)
            load_native().gather(store.mapped, store.spot, self.wanted, self.resident)
            self.resident.copy_(self.wanted)

    def _upload(self, count):
        store = self.store
        store.check_stream()
        width = store.layout.page*128
        src = store.stage.view(-1, width)
        dst = store.spot.view(-1, width)
        batch = len(self.dest)
        self.transfer.wait_stream(store.stream)
        with torch.cuda.stream(self.transfer):
            for i in range(0, count, batch):
                n = min(count-i, batch)
                self.scratch[:n].copy_(src[i:i+n], non_blocking=True)
                self.dest[:n].copy_(self.slots[i:i+n], non_blocking=True)
                dst.index_copy_(0, self.dest[:n], self.scratch[:n])
        store.stream.wait_stream(self.transfer)

    def candidates(self):
        c = self.store.layout
        return c.anchors, (self.store.length-c.window)//c.page*c.page

    def index_prefix(self):
        store = self.store
        first, stop = self.candidates()
        if stop <= first:
            return
        ready = store.stream.record_event()

        def run():
            ready.synchronize()
            if stop <= self.indexed:
                return
            start = time.perf_counter()
            load_native().pack_range(store.chart, self.index, self.indexed, stop)
            self.indexed = stop
            self.pack_ms += (time.perf_counter()-start)*1000

        self.packing.append(self.worker.submit(run))

    def _drain_index(self):
        # The same FIFO worker runs the final scan, after all pack jobs.
        for job in self.packing:
            job.result()
        self.packing.clear()

    def submit(self, query, probes=None):
        if self.pending is not None:
            return
        store = self.store
        store.check_stream()
        interval = self.candidates()
        if interval[1] <= interval[0]:
            return
        host = torch.empty_like(query, device="cpu", pin_memory=True)
        host.copy_(query, non_blocking=True)
        # Also fences prior stage upload and all chart writes through this prefix.
        ready = torch.cuda.Event()
        ready.record(store.stream)

        @torch.inference_mode()
        def run():
            self._drain_index()
            if store.mapped is None:
                ready.synchronize()
            else:
                while not ready.query():
                    time.sleep(.0002)
            if probes is not None:
                self.focus = load_native().focus(store.chart, self.index, probes, store.rope, *interval)
            return self._delta(host, interval)

        self.pending = self.worker.submit(run)

    def publish(self, *, wait=False, replay=False):
        if self.pending is None or (not wait and not self.pending.done()):
            return
        ids, misses, pins, ms, samples, async_ids = self.pending.result()
        self.pending = None
        if self.store.mapped is not None:
            if not async_ids:
                self.wanted[..., :ids.size(-1)].copy_(ids, non_blocking=True)
            if not replay:
                self.fetch()
        elif misses:
            self._upload(misses)
        if self.tail is not None:
            self.tail.publish(self.store, samples)
        self.scans.append(ms)
        self.transfers.append((2*ids.numel(), misses))
        self.pins = pins
        self.selected = ids
        self.visible = self.store.spot[:, :, :, :ids.size(-1)*self.store.layout.page]
        if hasattr(self.store, "published"):
            self.store.published.fill_(self.visible.size(3))

    def reset(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None
        self._drain_index()
        self.pack_ms = 0.
        self.selected = self.visible = None
        if hasattr(self.store, "published"):
            self.store.published.zero_()
        if self.store.mapped is not None:
            self.wanted.fill_(-1)
            self.resident.fill_(-1)
            self.inbox.zero_()
        if self.tail is not None:
            self.tail.reset()
        self.indexed = self.pins = 0
        self.ema = None
        self.focus = -1

    def close(self):
        self.worker.shutdown()
        self.transfer.synchronize()
        self.reset()
