"""GPU owner operations. No chat, semantic cache, or OS action dispatch."""
from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
import json
from time import perf_counter

import torch

from core.atomic_io import atomic_write


class GuiAgent:
    def __init__(self, runtime, fresh):
        self.runtime = runtime
        self.path = runtime.disk.path.parent / "gui_agent" / "state.json"
        self.sessions = OrderedDict()
        self.last = self.metrics = self.module = None
        self.datasets = []
        if fresh:
            self.path.unlink(missing_ok=True)
        elif self.path.exists():
            self.restore(json.loads(self.path.read_bytes()), persist=False)

    def status(self):
        return dict(calibrated=self.metrics is not None, calibration=self.metrics,
                    history_steps={key: len(rows) for key, rows in self.sessions.items()},
                    last=self.last)

    def save(self, data):
        payload = json.dumps(data, allow_nan=False).encode()
        if len(payload) > 40 << 20:
            raise ValueError("GUI calibration archive exceeds 40 MiB")
        self.path.parent.mkdir(exist_ok=True)
        atomic_write(self.path, payload)

    def restore(self, data, persist=True):
        from .calibrator import unpack
        module = unpack(data)
        if persist:
            self.save(data)
        self.module, self.metrics, self.datasets = module, data["metrics"], data["datasets"]
        self.sessions.clear()
        self.last = None

    def weights(self):
        from .heads import build
        if self.module is None:
            weights = self.runtime.model.model.embed_tokens.weight
            self.module = build(weights[::128].float().norm(dim=1).median().item())
        return self.module

    def reset(self, body):
        if body.keys() != {"session_id"}:
            raise ValueError("Expected session_id")
        key = session_id(body)
        self.sessions.pop(key, None)
        if self.last and self.last["session_id"] == key:
            self.last = None
        self.runtime.publish()
        return dict(session_id=key, history_steps=0)

    def calibrate(self, body):
        from .calibrator import fit, pack, prepare
        if body.keys() - {"examples", "steps"}:
            raise ValueError("Unexpected GUI calibration fields")
        batch = dict(examples=body.get("examples"), steps=body.get("steps", 32))
        r = self.runtime
        samples = prepare(batch, r.model.tokenizer)
        datasets = self.datasets + [batch]
        if len(datasets) > 32 or len(json.dumps(datasets)) > 32 << 20:
            raise ValueError("GUI calibration history full")
        torch.cuda.empty_cache()
        with r.memory.isolated():
            candidate, metrics = fit(r.model, self.weights(), samples, batch["steps"])
        self.save(pack(candidate, metrics, datasets))
        self.module, self.metrics, self.datasets = candidate, metrics, datasets
        self.sessions.clear()
        self.last = None
        r.publish()
        return dict(metrics, vram=r.state["vram"])

    @torch.inference_mode()
    def step(self, body):
        from .heads import ACTIONS, MAX_TEXT, cue, prompt
        from .history import History
        from .pruner import prune, screenshot
        started = perf_counter()
        if body.keys() - {"session_id", "goal", "image_base64", "min_confidence", "step_budget"}:
            raise ValueError("Unexpected GUI step fields")
        sid = session_id(body)
        budget = body.get("step_budget", MAX_TEXT)
        threshold = body.get("min_confidence", 0.)
        if type(budget) is not int or not 1 <= budget <= 4096:
            raise ValueError("Expected step_budget in 1..4096")
        if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
            raise ValueError("Expected min_confidence in [0,1]")
        r = self.runtime
        tok = r.model.tokenizer
        ids = prompt(tok, body.get("goal"))
        patches = prune(screenshot(body.get("image_base64")))
        kept = len(patches.boxes)
        history = self.sessions.get(sid, History())
        suffix = cue(tok)
        n = len(ids)+len(history)+kept+2
        limit = min(MAX_TEXT, budget)
        capacity = n+len(suffix)+limit
        if capacity > min(4096, r.decoder.cache.capacity):
            raise ValueError("GUI context overflow")
        d = r.decoder
        module = deepcopy(self.weights()).cuda()
        previous = [torch.cat(tuple(history)).cuda()] if history else []
        x = module.rows(r.model, ids, patches, previous)[None]
        features = x.new_empty((1, n+len(suffix), 2560)) if d.draft else None
        ready = perf_counter()
        with r.memory.isolated(), borrowed(d, capacity, r.paged):
            states = d.prefill_embeds(x, return_last_hidden_positions=[-2, -1], features=features)
            logits, xy = module(states)
            prob, predicted = logits.softmax(-1).max(-1)
            confidence, index = float(prob), int(predicted)
            if not torch.isfinite(xy).all() or not 0 <= confidence <= 1:
                raise ValueError("Nonfinite GUI prediction")
            action = ACTIONS[index]
            head = perf_counter()
            text, decoded, reused = "", 0, 0
            if action == "TYPE" or confidence < threshold:
                action = "TYPE"
                reused = d.cache.get_seq_length()
                if reused != n:
                    raise RuntimeError("Incomplete GUI prefix")
                token = d.prefill(torch.tensor([suffix], device=x.device), prefix=n, features=features)
                tokens = []
                while token not in d.eos and len(tokens) < limit:
                    tokens.append(token)
                    if len(tokens) == limit or ("\n" in tok.decode([token]) and len(tokens) > 1):
                        break
                    token = d.step(remaining=1, speculate=False)[0]
                text = tok.decode(tokens, skip_special_tokens=True).strip().split("\n", 1)[0].strip('"')
                decoded = len(tokens)
            row = module.history(states[:1], predicted.new_tensor([ACTIONS.index(action)]),
                                 xy[None], module.norm)
            if not row.isfinite().all():
                raise ValueError("Nonfinite GUI history")
            history.record(row)
        self.sessions[sid] = history
        self.sessions.move_to_end(sid)
        if len(self.sessions) > 64:
            self.sessions.popitem(last=False)
        end = perf_counter()
        self.last = dict(session_id=sid, action=action, confidence=confidence, coords=xy.tolist(),
                         decode_tokens=decoded, kv_reused_tokens=reused, patches_total=patches.total,
                         patches_kept=kept, prune_ratio=1-kept/patches.total, history_steps=len(history),
                         total_context_tokens=n+(len(suffix) if reused else 0)+decoded,
                         timings=dict(prepare_ms=(ready-started)*1000, prefill_heads_ms=(head-ready)*1000,
                                      finish_ms=(end-head)*1000, total_ms=(end-started)*1000,
                                      cache_status="semantic_bypass"))
        r.publish("gui_step", gui_step=self.last)
        return dict(self.last, type_text=text)


def session_id(body):
    key = body.get("session_id")
    if not isinstance(key, str) or not key.strip() or len(key) > 96:
        raise ValueError("Expected a session_id up to 96 characters")
    return key


@contextmanager
def borrowed(d, capacity, paged):
    """Borrow only the writable prefix. Preserve active chat and captured addresses."""
    cache = d.cache
    n = cache.get_seq_length()
    width = min(n, capacity)
    views = []
    if width:
        if paged:
            cache.stream.synchronize()
            views.append(cache.chart[:, :, :, :width])
        else:
            views.extend(cache.bank_view(i, kind)[:, :width] for i in range(len(cache.lengths))
                         for kind in (0, 1))
        if d.draft:
            views.append(d.draft.kv[:, :, :width])
    saved = [v.to("cpu", copy=True) for v in views]
    attrs = {k: getattr(d, k, None) for k in ("current", "last_decode_logits", "hidden", "gate", "history")}
    d.history = []
    try:
        yield
    finally:
        if paged:
            cache.rewind(0)
            cache.stream.synchronize()
        for view, old in zip(views, saved):
            view.copy_(old)
        if paged:
            if n:
                cache.rewind(n)
        else:
            cache.lengths = [n]*len(cache.lengths)
        for key, value in attrs.items():
            setattr(d, key, value)

