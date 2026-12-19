"""All graph and adapter mutations are serialized on the existing runtime owner."""
from contextlib import contextmanager
import json

import torch
from safetensors.torch import load, save

from core.atomic_io import atomic_write
from ..gaia_control.ring_graph import Ring
from .admission import Admission, FAST, DEEP, EPHEMERAL
from .canonical_store import CanonicalStore, digest
from .deep_nrem import DeepJob

NODE = "memory:deep"


class Memory:
    def __init__(self, runtime, fresh=False):
        self.r = r = runtime
        root = r.disk.path.parent
        self.store = CanonicalStore(root, fresh, self.invalidate_fast)
        self.scorer = Admission()
        self.directory = root/"deep_nrem"
        self.directory.mkdir(exist_ok=True)
        self.job = self.pending = self.active = self.error = None
        self.last = {}
        self.version = None
        self.pair = None
        for row in self.store.selected(FAST):
            if not r.sleep.path(row["ring_id"]).exists():
                row["consolidation"] = "queued"
        self.sync()
        self.snapshot()

    def snapshot(self, event=None):
        rows = self.store.rows
        self.admission = dict(recent=list(self.scorer.recent), tier_counts=dict(self.scorer.counts),
                              traces=[dict(t) for t in rows[-100:]],
                              superseded=[t["id"] for t in rows if t["status"] == "superseded"],
                              revoked=[t["id"] for t in rows if t["status"] == "revoked"])
        self.deep = dict(active_ring=NODE if self.active else None, version=self.active,
                         queue=[t["id"] for t in self.queue], error=self.error,
                         **(self.job.info() if self.job else self.last or dict(
                             step=0, total_steps=0, loss_curve=[], seconds=0., preemptions=0)))
        if event:
            r = self.r
            data = self.deep if event == "deep_nrem" else self.admission
            r.broadcast(event, dict(data, regime=r.state["regime"]))

    def observe(self, text, session, probability, docs):
        r = self.r
        decision, items = self.scorer.score(text, session, r.control.ring_id, r.rings, probability,
                                            self.store.active, docs)
        if decision["tier"] != EPHEMERAL:
            self.store.admit(decision, items)
            self.changed()
        self.snapshot("admission")

    def revoke(self, tid):
        self.store.revoke(tid)
        self.changed()
        self.snapshot("admission")
        return self.admission

    def invalidate_fast(self, stale):
        r = self.r
        if not r.auto:
            r.boundary()
        for key in stale:
            r.sleep.path(key).unlink(missing_ok=True)
            if key in r.rings:
                r.rings[key].distilled = False
        c = r.control
        if c.ring_id in stale:
            r.model.attach_ring(c.factors(c.ring_id, c.confidence.patch))
        r.invalidate()

    def changed(self):
        r = self.r
        self.sync()
        r.commit()
        r.publish()
        self.snapshot("deep_nrem")

    @contextmanager
    def isolated(self):
        """Keep the document, structured chat and input-ring baselines independent."""
        if not self.active or not self.r.model.deep_active:
            yield
            return
        self.r.model.set_deep(None)
        try:
            yield
        finally:
            self.r.model.set_deep(self.pair)

    def sync(self):
        traces = self.store.selected(DEEP)
        from ..gaia_harness.handoff import reconcile
        reconcile(self.r, traces)
        version = digest(json.dumps([(t["id"], t["content_hash"]) for t in traces])) if traces else None
        r = self.r
        self.queue = []
        if version != self.version:
            self.version = version
            self.job = self.error = None
            self.last = {}
            if self.active:
                r.model.set_deep(None)
                self.active = self.pair = None
                if hasattr(r, "semantic"):
                    r.semantic.sync(r)
                r.invalidate()
                self.path.unlink(missing_ok=True)
            if NODE in r.rings:
                r.rings[NODE].distilled = False
        if not traces:
            return
        if self.active == version:
            return
        self.path = self.directory/(version+".safetensors")
        if self.path.exists():
            self.activate(load(self.path.read_bytes()))
        else:
            self.queue = traces
            for t in traces:
                t["consolidation"] = "queued"
            self.store.save()

    def activate(self, tensors):
        r = self.r
        pair = tensors["A"], tensors["B"]
        info = json.loads(bytes(tensors["info"].tolist()))
        parents = {t["ring_id"] for t in self.store.selected(DEEP)}
        node = r.rings.setdefault(NODE, Ring(centroid=r.rings[r.control.ring_id].centroid,
                                             ring_type="deep_nrem"))
        for parent in parents:
            if parent in r.rings and NODE not in r.rings[parent].outgoing:
                r.control.graph.record(r.control.user_id, NODE, node.centroid, parent)
        r.model.set_deep(pair)
        self.pair = pair
        self.active, self.last = self.version, info
        if hasattr(r, "semantic"):
            r.semantic.sync(r)
        node.distilled = True
        r.invalidate()
        for t in self.store.selected(DEEP):
            t["consolidation"] = "published"
        self.store.save()
        from ..gaia_harness.handoff import retire
        retire(r, self.store.selected(DEEP))
        self.job = None
        self.queue = []

    def fast_queue(self):
        return next((t["ring_id"] for t in self.store.selected(FAST)
                     if t["consolidation"] == "queued"), None)

    @torch.inference_mode()
    def fast(self, interrupted, mode):
        """Replay only canonical facts, independent of the foreground KV lifetime."""
        r = self.r
        key = self.fast_queue()
        rows = self.store.selected(FAST, key)
        c = r.control
        previous = c.ring_id

        def check():
            if interrupted.is_set():
                raise InterruptedError

        with r.job_lock:
            if r.job or interrupted.is_set():
                return
            r.job = ticket = "nrem", rows[0]["subject"][:64], mode
        r.auto = True
        r.sleep.checkpoint = check
        try:
            r.clear_kv()
            r.invalidate()
            c.ring_id = key
            r.model.attach_ring(r.store.prefetch(c.confidence.patch))
            text = "\n".join(t["content"] for t in rows)
            ids = r.model.tokenizer.encode("<|im_start|>system\n"+text+"<|im_end|>\n",
                                           return_tensors="pt").cuda()
            if ids.size(1) > r.store.capacity:
                raise ValueError("Fast memory exceeds context")
            r.model(ids, r.store, r.store.step_positions(ids.size(1)))
            r.context = ids, []
            r.boundary(canonical=rows)
            status = r.last_sleep["status"]
            if status == "complete":
                for t in rows:
                    t["consolidation"] = "published"
            elif status == "failed":
                # The existing rank-eight fast fit cannot represent long answers.
                for t in rows:
                    t["tier"] = DEEP
                self.invalidate_fast({key})
                self.changed()
            self.store.save()
        finally:
            c.ring_id = previous
            r.model.attach_ring(c.factors(previous, c.confidence.patch))
            r.sleep.checkpoint = None
            r.auto = False
            with r.job_lock:
                if r.job is ticket:
                    r.job = None
            r.clear_kv()
            r.commit()
            r.publish()
            self.snapshot("admission")

    def tick(self, interrupted):
        r = self.r
        if self.pending:
            if not self.pending.done():
                return
            self.pending.result()
            self.pending = None
        if not self.job:
            self.job = DeepJob(r.model, self.queue, self.version, self.directory)
            self.snapshot("deep_nrem")
        job = self.job
        if not job.done:
            job.tick(interrupted)
        if job.done:
            data = dict(A=job.a.half(), B=job.b.half(),
                        info=torch.tensor(list(json.dumps(job.info()).encode()), dtype=torch.uint8))
            atomic_write(self.path, save(data))
            self.activate(data)
            r.commit()
            job.path.unlink(missing_ok=True)
            self.snapshot("admission")
        else:
            # CPU-only tensors remain immutable until this future completes.
            self.pending = r.sleep.worker.submit(job.save)
        r.publish()
        self.snapshot("deep_nrem")

