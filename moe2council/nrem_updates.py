"""Bounded CPU embedding-regression updates and host-only adapter history."""

from collections import OrderedDict
import math
from threading import Lock
from time import perf_counter
from uuid import uuid4
import weakref

import torch

from core.wake_sleep import NREMKnowledgeSeedingWorker
from .text_intents import encode_intent_tokens


MAX_UPDATE_NORM = .05
HISTORY_BYTES = 32 * 1024 * 1024


class AdapterHistory:
    """Engine-lock-owned history; the ID counter never resets on eviction/load."""
    max_bytes = HISTORY_BYTES
    def __init__(self, layouts):
        self.layouts = layouts
        self.records = OrderedDict()
        self.sequence, self.bytes = 0, 0

    def drop(self, ring):
        for version in [key for key, row in self.records.items() if row['ring_id'] == ring]:
            self.bytes -= self.records.pop(version)['payload'].numel() * 2

    def prepare(self, payload):
        if payload.numel() * 2 > HISTORY_BYTES:
            return None
        return payload.detach().cpu().half().clone()

    def record(self, ring, payload, source='manual'):
        if payload is None:
            return None
        self.sequence += 1
        row = dict(id=self.sequence, ring_id=ring, source=source, payload=payload,
                   markers=[float(payload[v['offset'] + v['numel'] - 1]) for v in self.layouts.values()])
        self.records[self.sequence] = row
        self.bytes += payload.numel() * 2
        same_ring = [key for key, value in self.records.items() if value['ring_id'] == ring]
        for key in same_ring[:-8]:
            self.bytes -= self.records.pop(key)['payload'].numel() * 2
        while self.bytes > HISTORY_BYTES or len(self.records) > 256:
            self.bytes -= self.records.popitem(last=False)[1]['payload'].numel() * 2
        return self.sequence

    def get(self, ring, version=None):
        rows = [row for row in self.records.values() if row['ring_id'] == ring
                and (version is None or row['id'] == version)]
        if not rows:
            raise ValueError('Adapter history version is unavailable or was evicted')
        return rows[-1]

    def status(self):
        return dict(bytes=self.bytes, max_bytes=HISTORY_BYTES, versions_per_ring=8, max_records=256,
                    versions=[{k: v for k, v in row.items() if k != 'payload'} for row in self.records.values()])


def factors(payload, layouts, rank):
    result = []
    for (layer, projection), layout in layouts.items():
        offset, split = layout['offset'], rank * layout['in_features']
        a = payload[offset:offset + split].view(rank, layout['in_features'])
        b = payload[offset + split:offset + layout['numel'] - 1].view(layout['out_features'], rank)
        result.append(dict(target_layer=layer, target_proj=projection, a=a, b=b))
    return result


def effective_norm(a, b):
    # ||BA||_F from rank-sized Gram matrices, without an out-by-in weight matrix.
    a, b = a.double(), b.double()
    return float(((a @ a.T) * (b.T @ b)).sum().clamp_min(0).sqrt())


@torch.inference_mode()
def learn_update(model, tokenizer, prompt, target, payload, layouts, rank, scaling):
    """One bounded surrogate gradient step; this is not LM backpropagation."""
    def feature(text):
        ids = tokenizer.encode(text, return_tensors='pt').reshape(-1).tolist()[:128]
        return torch.tensor(encode_intent_tokens(model, ids), dtype=torch.float32)
    prompt_feature, target_feature = feature(prompt), feature(target)
    proposals, before_loss = [], 0.
    for row in factors(payload, layouts, rank):
        old_a, old_b = row['a'], row['b']
        width, height = old_a.shape[1], old_b.shape[0]
        x = prompt_feature.repeat(math.ceil(width / prompt_feature.numel()))[:width]
        x = x / x.norm()
        y = target_feature.repeat(math.ceil(height / target_feature.numel()))[:height]
        y = y / y.norm()
        a = old_a.clone()
        b = old_b.float()
        if not a.any():
            a = torch.stack([x.roll(index) for index in range(rank)]).half()
            b = torch.zeros_like(b)
        z = a.float() @ x
        if float(z.square().sum()) < 1e-12:
            raise ValueError('Prompt has no usable projection in the current adapter factors')
        residual = b @ z * scaling - y
        before_loss += float(residual.square().sum())
        step = -.125 * torch.outer(residual, z) / (z.square().sum() * scaling)
        proposals.append((row, a, b, step, x, y))
    coefficient = 1.
    for _ in range(24):
        patches, squared_norm, after_loss = [], 0., 0.
        for row, a, b, step, x, y in proposals:
            candidate = (b + coefficient * step).half()
            if not candidate.isfinite().all():
                squared_norm = float('inf')
                break
            # A changes only when the previous effective matrix was exactly zero.
            delta_b = candidate.double() - row['b'].double() if row['a'].any() else candidate.double()
            norm = abs(scaling) * effective_norm(a, delta_b)
            squared_norm += norm * norm
            after_loss += float((candidate.float() @ (a.float() @ x) * scaling - y).square().sum())
            patches.append(dict(row, a=a, b=candidate))
        norm = math.sqrt(squared_norm)
        if math.isfinite(norm) and 0 < norm <= MAX_UPDATE_NORM and after_loss < before_loss:
            return patches, dict(effective_delta_norm=norm, max_delta_norm=MAX_UPDATE_NORM,
                                 surrogate_loss_before=before_loss, surrogate_loss_after=after_loss)
        coefficient *= min(.5, MAX_UPDATE_NORM * .95 / norm) if norm > 0 else .5
    raise ValueError('No improving update fits the FP16 precision and norm bound')


class NREMUpdateController:
    """Eight pending/running episodes, 64 CPU receipts; no retained Futures/events."""
    def __init__(self, engine):
        self.engine = weakref.ref(engine)
        self.worker = NREMKnowledgeSeedingWorker(name='feedback', max_queue=8)
        self.lock, self.jobs = Lock(), OrderedDict()
        self.close_lock, self.closing, self.closed = Lock(), False, False

    def status(self):
        with self.lock:
            return [dict(row) for row in self.jobs.values()]

    def submit(self, ring, *, prompt=None, target_text=None, version=None):
        engine = self.engine()
        if type(ring) is not int or ring < 0:
            raise ValueError('ring_id must be a nonnegative integer')
        rollback = version is not None
        if rollback:
            if type(version) is not int or version < 1:
                raise ValueError('version must be an available history ID')
        elif any(not isinstance(text, str) or not text.strip() or len(text) > 4096 for text in (prompt, target_text)):
            raise ValueError('prompt and target_text must contain 1..4096 characters')
        if engine is None:
            raise RuntimeError('Council engine is closed')
        if not rollback and (engine.config.rank not in (1, 4, 8, 16) or not math.isfinite(engine.config.scaling) or engine.config.scaling == 0):
            raise ValueError('Feedback requires rank 1/4/8/16 and finite nonzero adapter scaling')
        with engine._patch_lock:
            if ring not in engine._ring_pages:
                raise ValueError('ring_id must select a resident adapter ring')
            if rollback:
                engine.adapter_history.get(ring, version)
        job = dict(id=uuid4().hex, ring_id=ring, kind='rollback' if rollback else 'feedback', status='queued')
        def run():
            started = perf_counter()
            current = self.engine()
            try:
                if current is None:
                    raise RuntimeError('Council engine is closed')
                with self.lock:
                    job['status'] = 'running'
                with current._patch_lock:
                    if ring not in current._ring_pages:
                        raise ValueError('Adapter ring was evicted')
                    expected = (current._publication_epoch, current._weights_revision)
                    if rollback:
                        payload = current.adapter_history.get(ring, version)['payload'].clone()
                    else:
                        try:
                            payload = current.adapter_history.get(ring)['payload'].clone()
                        except ValueError:
                            # The global host cap can evict even a resident ring's
                            # latest history; feedback still starts from its live weights.
                            with current.compute_stream_context():
                                payload = current._ring_pages[ring][:current._total_adapter_numel].detach().cpu().clone()
                if rollback:
                    patches, details = factors(payload, current._adapter_layouts, current.config.rank), dict(restored_version=version)
                else:
                    patches, details = learn_update(current.model, current.tokenizer, prompt, target_text, payload,
                        current._adapter_layouts, current.config.rank, current.config.scaling)
                publication = dict(expected_revision=expected, source=job['kind'])
                current.patch_bundle(ring, patches, wait=True, _feedback=publication)
                details['version'] = publication['version']
                with self.lock:
                    job.update(details, status='published', elapsed_ms=(perf_counter() - started) * 1000)
            except Exception as error:
                with self.lock:
                    job.update(status='failed', error=str(error)[:1024], elapsed_ms=(perf_counter() - started) * 1000)
        with self.lock:
            if self.closing:
                raise RuntimeError('Feedback controller is shutting down')
            self.jobs[job['id']] = job
            try:
                self.worker.submit(run)
            except BaseException:
                self.jobs.pop(job['id'])
                raise
            while len(self.jobs) > 64:
                self.jobs.popitem(last=False)
            return dict(job)

    def close(self):
        with self.close_lock:
            with self.lock:
                self.closing = True
            self.worker.shutdown(wait=True)
            self.closed = True
