"""One producer, one bounded sleep job. Only the decode owner commits a job."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import math
import os
from time import perf_counter

from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save

from core.atomic_io import atomic_write
from .composer import emit_chunks
from .hypernet import DocToLoRAHypernet

MODES = ("gd_only", "hypernet_only", "hypernet_warmstart")


class NoImprovement(RuntimeError):
    """An already confident student may have no improving FP16 update."""


@dataclass
class Fit:
    initial: float
    final: float
    factors: torch.Tensor  # [2, rank, hidden], pinned FP16 in publication order


def projection(model, states, factors):
    """Exactly mirror the final MLP hook, skip, RMSNorm and frozen tied head."""
    x, skip, base = states
    a, bt = factors
    h = skip + torch.addmm(base, x @ a.half().T, bt.half())
    return model.lm_head(model.model.norm(h)).float()


@torch.inference_mode(False)
@torch.enable_grad()
def fit(model, states, teacher, *, steps=32, lti=0.1, previous=None, checkpoint=None):
    """Full-vocabulary KL minus reward for matching the teacher's greedy action."""
    if steps < 1 or not 0 <= lti < float("inf"):
        raise ValueError("Invalid NREM optimization parameters")
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("Backbone must be frozen")
    states = tuple(t.detach().clone() for t in states)
    log_teacher = teacher.detach().float().log_softmax(-1)
    action = log_teacher.argmax(-1, keepdim=True)
    _, rank, width = model.factors[-1].shape
    if previous is None:
        rng = torch.Generator(device=teacher.device).manual_seed(73)
        a = torch.randn(rank, width, device=teacher.device, generator=rng) / width**0.5
        bt = torch.zeros_like(a)
    else:
        a, bt = previous.float().clone().unbind()
    a, bt = a.detach().requires_grad_(), bt.detach().requires_grad_()
    opt = torch.optim.Adam([dict(params=[a], lr=0.001), dict(params=[bt], lr=0.02)],
                           foreach=False)
    best = float("inf")
    for step in range(steps + 1):
        if checkpoint:
            checkpoint()
        student = projection(model, states, (a, bt)).log_softmax(-1)
        kl = F.kl_div(student, log_teacher, log_target=True, reduction="batchmean")
        reward = student.gather(1, action).exp().mean()
        loss = kl - lti * reward
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite distillation loss")
        if step == 0:
            initial = value
        if value < best:
            best = value
            weights = torch.stack((a.detach(), bt.detach())).half()
        if step < steps:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    if not torch.isfinite(weights).all():
        raise FloatingPointError("Nonfinite adapter")
    if not best < initial:
        raise NoImprovement("No improving adapter. Keeping raw KV.")
    return Fit(initial, best, weights.cpu().pin_memory())


def adapter_path(directory, user, *rings):
    key = sha256(repr((user, *rings)).encode()).hexdigest()
    return Path(directory) / (key + ".safetensors")


def save_adapter(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    a, bt = result.factors
    atomic_write(path, save({"A": a, "B": bt.T.contiguous()}))


@dataclass
class FactFit:
    questions: list[str]
    answers: list[str]
    initial: list[float]
    final: list[float]
    anchor_kl: float | None
    steps: int
    a: torch.Tensor
    b: torch.Tensor


@torch.inference_mode()
def practice(cache, topics, anchors, checkpoint=None):
    """Roll out questions and answers against a read-only FP16 teacher prefix."""
    from .experts import chat
    model = cache.model
    tok = model.tokenizer
    eos = model.generation_config.eos_token_id

    def rollout(prompt, limit):
        ids = chat(tok, prompt)
        tokens, logits = [], []
        for _ in range(limit):
            if checkpoint:
                checkpoint()
            x, skip, base = cache.readout(ids, conditioned=True, down=True)
            scores = model.lm_head(model.model.norm(skip[-1:] + base[-1:])).float()
            token = int(scores.argmax())
            if token in eos:
                if not tokens:
                    break
                return tok.decode(tokens).strip(), ids, logits, scores
            tokens.append(token)
            logits.append(scores)
            ids = torch.cat((ids, ids.new_tensor([[token]])), dim=1)
        raise NoImprovement("Incomplete teacher trajectory. Keeping raw KV.")

    states, targets, questions, answers = [], [], [], []
    endings, stops = [], []
    for topic in topics:
        question, _, _, _ = rollout(
            f"Ask one short question about {topic}. Output only the question. "
            "Do not include the answer.", 24)
        prompt = question + " Reply with one lowercase word only."
        answer, ids, scores, stop = rollout(prompt, 5)
        # Blank-context student sees the teacher's own generated prefix at
        # each answer step, never an answer supplied by the caller.
        blank = cache.readout(ids, down=True)
        states.append(tuple(t[-len(scores)-1:-1] for t in blank))
        targets.extend(scores)
        endings.append(tuple(t[-1:] for t in blank))
        stops.append(stop)
        questions.append(prompt)
        answers.append(answer)
    states.extend(endings)
    for anchor in anchors:
        if checkpoint:
            checkpoint()
        states.append(tuple(t[-1:] for t in cache.readout(chat(tok, anchor), down=True)))
    return questions, answers, tuple(torch.cat(ts) for ts in zip(*states)), torch.cat(targets + stops)


@torch.inference_mode(False)
@torch.enable_grad()
def fit_down(model, states, teacher, endings, *, steps=192, seed=None, checkpoint=None):
    """Dual ridge input basis, then optimize B through the frozen norm and head."""
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("Backbone must be frozen")
    x, skip, base = (t.detach().clone() for t in states)
    n = len(teacher)
    facts = n-endings
    if not 0 < facts < len(model.down_a) or endings < 1 or n >= len(x):
        raise ValueError("Need rank for each answer token, a shared stop direction and general anchors")
    # Project away general directions while separating co-occurring facts.
    features = x.float()
    gram = features @ features.T
    gram.diagonal().add_(gram.diagonal().mean()*1e-5)
    dual = torch.linalg.solve(gram, features)
    # All trajectories end at the same EOS action. Share one rank across
    # their terminal states so the student learns when to stop copying.
    a = torch.cat((dual[:facts], dual[facts:n].sum(0, keepdim=True))).half().contiguous()
    aa = a.float() @ a.float().T
    with torch.no_grad():
        log_base = model.lm_head(model.model.norm(skip[n:]+base[n:])).float().log_softmax(-1)
        target = teacher.detach().clone().float().log_softmax(-1)
        actions = target.argmax(1, keepdim=True)
    bt = torch.zeros(len(a), base.size(1), device=x.device)
    if seed is not None:
        # Re-express the emitted update on the anchor-safe dual basis.
        left, right = (t.to(x.device, torch.float32) for t in seed)
        delta = (features[:n] @ left.T) @ right.T
        bt[:facts] = delta[:facts]
        bt[-1] = delta[facts:].mean(0)
        bt.div_((bt.square().mean(1, keepdim=True).sqrt() / .025).clamp_min(1))
    bt.requires_grad_()
    opt = torch.optim.AdamW([bt], lr=.025, weight_decay=.01, foreach=False)
    calibrated = False
    for step in range(steps+1):
        if checkpoint:
            checkpoint()
        logp = projection(model, (x, skip, base), (a, bt)).log_softmax(-1)
        nll = -logp[:facts].gather(1, actions[:facts]).flatten()
        stop = -logp[facts:n].gather(1, actions[facts:]).mean()
        kl = F.kl_div(logp[n:], log_base, log_target=True, reduction="batchmean")
        if step == 0:
            initial = nll.tolist()
        if ((nll >= .065) & (nll <= .14)).all() and stop < .1 and kl < .01:
            return initial, nll.tolist(), kl.item(), step, a.cpu(), bt.detach().half().T.contiguous().cpu()
        if seed is not None and not calibrated and (nll < .14).all() and stop < .1:
            # Each dual row controls one action. Back off overshoot independently.
            with torch.no_grad():
                low, high = torch.zeros_like(nll), torch.ones_like(nll)
                for _ in range(8):
                    scale = (low + high) / 2
                    trial = bt.clone()
                    trial[:facts] *= scale[:, None]
                    scores = projection(model, (x, skip, base), (a, trial))[:facts]
                    confident = -scores.log_softmax(-1).gather(1, actions[:facts]).flatten() < .1
                    high = torch.where(confident, scale, high)
                    low = torch.where(confident, low, scale)
                bt[:facts].mul_(high[:, None])
            calibrated = True
            continue
        # Penalize the actual delta norm without materializing the dense matrix.
        l2 = (aa * (bt @ bt.T)).sum()
        distill = F.kl_div(logp[:n], target, log_target=True, reduction="batchmean")
        floor = F.smooth_l1_loss(nll, torch.full_like(nll, .1), beta=.05)
        loss = floor + .1*distill + .1*stop + kl + .0001*l2
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite multi-fact loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    raise NoImprovement(f"NLL outside target {nll.tolist()}, KL {kl.item()}. Keeping raw KV.")


class NREM:
    """A paged turn is the lifetime of the short-term context during a patch.

    Submit freezes teacher and blank-context features on the owner stream.
    Optimization and staging run off-thread. The owner may publish between
    tokens, but keeps the answer's context intact until finish at EOS.
    """
    def __init__(self, control, directory, *, threshold=0.85, steps=32, lti=0.1,
                 decay_threshold=1.):
        if not 0 < threshold <= 1 or control.sleep is not None:
            raise ValueError("Invalid sleep threshold or duplicate worker")
        self.control, self.directory = control, Path(directory)
        self.cache, self.model = control.kernel.cache, control.model
        self.cache.check_stream()
        if (control.store is not self.cache or self.model.stream != self.cache.stream
                or any(layer == len(self.model.factors)-1 for layer, _, _ in self.cache.host.values())):
            raise ValueError("Sleep requires paged storage and a dedicated final layer")
        self.threshold, self.steps, self.lti = threshold, steps, lti
        self.decay_threshold = decay_threshold
        self.transfer = torch.cuda.ExternalStream(self.cache.arena.transfer_stream())
        self.training = torch.cuda.Stream()
        self.stage = torch.empty_like(self.model.factors[-1])
        if self.stage.nbytes > 1 << 28:
            raise MemoryError("NREM staging exceeds 0.25 GiB")
        self.down_stage = torch.empty_like(self.model.down_a)
        self.hypernet = self.checkpoint = None
        self.hypernet_path = os.getenv("GAIA_HYPERNET", "local_checkpoints/gaia_phase4b.safetensors")
        self.pending = self.last = None
        self.published = False
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nrem")
        control.sleep = self
        if self.path(control.ring_id).exists():
            self.model.attach_ring(control.factors(control.ring_id, control.confidence.patch))

    @torch.inference_mode()
    def emit(self, mode, context):
        if mode not in MODES:
            raise ValueError("Invalid NREM mode")
        stats = dict(mode=mode, emit_ms=0., K=0, effective_rank=0)
        if mode == "gd_only":
            return None, stats
        if context is None:
            raise ValueError("Need context token IDs for hypernetwork emission")
        start = perf_counter()
        if context.shape != (1, self.cache.length) and mode == "hypernet_warmstart":
            raise ValueError("Context must cover the teacher prefix")
        if self.hypernet is None:
            self.hypernet = DocToLoRAHypernet.load(self.hypernet_path, "cuda")
        if self.hypernet.layers != (len(self.model.factors)-1,):
            raise ValueError("Live ring requires a final-layer checkpoint")
        spec, k = emit_chunks(self.hypernet, self.model, context, scaling="mean_scaled",
                              max_rank=len(self.model.down_a), checkpoint=self.checkpoint)
        seed = spec[len(self.model.factors)-1]
        stats.update(emit_ms=1000*(perf_counter()-start), K=k,
                     effective_rank=self.hypernet.config["rank"]*k)
        return seed, stats

    def refine(self, mode, seed, states=None, teacher=None, endings=0):
        if mode == "hypernet_only":
            return ([], [], None, 0, *(t.half().contiguous() for t in seed), 0.)
        start = perf_counter()
        result = fit_down(self.model, states, teacher, endings, seed=seed,
                          steps=64 if seed is not None else 192, checkpoint=self.checkpoint)
        return (*result, 1000*(perf_counter()-start))

    @torch.inference_mode()
    def publish_down(self, a, b):
        model = self.model
        self.cache.check_stream()
        model.published.synchronize()
        if (not 0 < len(a) <= len(model.down_host) or a.shape[1:] != model.down_host.shape[1:]
                or b.shape != (model.host.size(-1), len(a))
                or not all(torch.isfinite(t.half()).all() for t in (a, b))):
            raise ValueError("Invalid FP16 down projection")
        path = self.path(self.control.ring_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, save({"A": a, "B": b}))
        model.down_host.zero_()[:len(a)].copy_(a)
        model.host[-1].zero_()[1, :len(a)].copy_(b.T)
        model.host_ranks[-1] = -len(a)
        with torch.cuda.stream(self.transfer):
            self.down_stage.copy_(model.down_host, non_blocking=True)
            self.stage.copy_(model.host[-1], non_blocking=True)
        # Arena.patch fences the last reader and the next graph replay.
        self.cache.arena.patch(model.down_a.view(2, -1, 1), self.down_stage.view(2, -1, 1))
        self.cache.arena.patch(model.factors[-1], self.stage)
        model.ring_ranks[-1].fill_(-len(a))
        model.published.record(model.stream)
        model.revision += 1
        model.published.synchronize()

    @torch.inference_mode()
    def consolidate_facts(self, topics, anchors, *, mode="gd_only", context=None):
        """Synchronous between-turn consolidation of one fresh factual ring."""
        c, cache, model = self.control, self.cache, self.model
        cache.check_stream()
        path = self.path(c.ring_id)
        if (self.pending is not None or not cache.length
                or (mode != "hypernet_only" and (not topics or not anchors))
                or path.exists() or model.factors[-1].any() or model.down_a.any()):
            raise ValueError("Expected an idle, fresh fact ring, context and anchors")
        ring = c.graph.users[c.user_id][c.ring_id]
        seed, self.stats = self.emit(mode, context)
        questions, answers, states, teacher = [], [], None, None
        if mode != "hypernet_only":
            questions, answers, states, teacher = practice(cache, topics, anchors)
        initial, final, kl, steps, a, b, ms = self.refine(mode, seed, states, teacher, len(answers))
        self.stats.update(steps=steps, refine_ms=ms, rank=len(a))
        self.publish_down(a, b)
        cache.flush(c.ring_id)
        c.kernel.reset_session_state()
        ring.distilled = True
        return FactFit(questions, answers, initial, final, kl, steps, a, b)

    def path(self, ring):
        return adapter_path(self.directory, self.control.user_id, ring)

    def restore(self, ring, spec):
        path = self.path(ring)
        if path.exists():
            data = load_file(path)
            spec[len(self.model.factors)-1] = data["A"], data["B"]

    @torch.inference_mode()
    def submit(self, query, *, automatic=False):
        self.cache.check_stream()
        if self.pending is not None or not self.cache.length:
            raise RuntimeError("Expected idle worker and nonempty context")
        if self.model.down_a.any():
            raise RuntimeError("A down_proj ring cannot accept a legacy residual patch")
        self.ring = self.control.ring_id
        self.revision = self.model.revision
        self.epoch = self.cache.epoch
        self.length = self.cache.length
        previous = self.model.factors[-1].clone()
        teacher = self.cache.readout(query, conditioned=True)
        logits = projection(self.model, tuple(t[-1:] for t in teacher), previous)
        states = tuple(t[-1:] for t in self.cache.readout(query))
        ready = self.cache.stream.record_event()
        self.published = False

        def run():
            with torch.cuda.stream(self.training):
                self.training.wait_event(ready)
                try:
                    result = fit(self.model, states, logits, steps=self.steps, lti=self.lti,
                                 previous=previous if previous.any() else None)
                except NoImprovement:
                    if automatic:
                        return None
                    raise
            with torch.cuda.stream(self.transfer), torch.inference_mode():
                self.stage.copy_(result.factors, non_blocking=True)
            return result

        self.pending = self.worker.submit(run)
        return self.pending

    @torch.inference_mode()
    def publish(self, *, wait=False):
        self.cache.check_stream()
        future = self.pending
        if future is None or self.published or (not wait and not future.done()):
            return False
        try:
            result = future.result()
            if result is None:
                # Keep this job until EOS so the next token cannot retrigger it.
                return False
            if (self.control.ring_id != self.ring or self.model.revision != self.revision
                    or self.cache.epoch != self.epoch or self.cache.length < self.length):
                raise RuntimeError("Stale adapter. Keeping raw KV.")
            save_adapter(self.path(self.ring), result)
            self.model.publish_staged(self.cache.arena, self.stage, result.factors)
            self.published = True
            return True
        except BaseException:
            self.pending = None
            raise

    def boundary(self, prompt):
        if (self.pending is None and self.cache.length >= self.threshold * self.cache.capacity
                and not self.model.down_a.any()):
            self.submit(prompt[:, -64:], automatic=True)
        self.publish()

    def prune(self, preserve=()):
        c = self.control
        return c.graph.prune_stale_rings(c.user_id, self.decay_threshold,
            preserve=(c.ring_id, *preserve), discard=self.cache.discard)

    @torch.inference_mode()
    def finish(self):
        if self.pending is None:
            return None
        self.publish(wait=True)
        if not self.published:
            self.pending = None
            return None
        self.model.published.synchronize()
        if (self.control.ring_id != self.ring or self.model.revision != self.revision + 1
                or self.cache.epoch != self.epoch):
            self.pending = None
            raise RuntimeError("Ring changed before sleep commit")
        self.cache.flush(self.ring)
        self.control.kernel.reset_session_state()
        self.control.graph.users[self.control.user_id][self.ring].distilled = True
        self.last = self.pending.result()
        self.pending = None
        self.prune()
        return self.last

    def close(self):
        try:
            self.finish()
        finally:
            self.worker.shutdown()
            self.transfer.synchronize()
            self.control.sleep = None
