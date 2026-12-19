"""Bounded checkpointed adaptation, followed by cached final-row readout fitting."""
import base64
from copy import deepcopy
import math
import random
from time import perf_counter

from safetensors.torch import load, save
import torch
from torch.nn import functional as F

from ..gaia_inputs.calibrator import frozen_layers
from .heads import ACTIONS, POINTING, build, prompt
from .pruner import prune, screenshot


def prepare(batch, tokenizer=None):
    if not isinstance(batch, dict) or batch.keys() != {"steps", "examples"}:
        raise ValueError("Expected steps and examples")
    steps, examples = batch["steps"], batch["examples"]
    if type(steps) is not int or not 1 <= steps <= 60:
        raise ValueError("Expected 1..60 calibration steps")
    if not isinstance(examples, list) or not 1 <= len(examples) <= 32:
        raise ValueError("Expected 1..32 GUI examples")
    rows = []
    for row in examples:
        if not isinstance(row, dict) or row.keys() != {"image_base64", "goal", "action", "coords"}:
            raise ValueError("Expected image_base64, goal, action, coords")
        goal, action, xy = row["goal"], row["action"], row["coords"]
        if (action not in ACTIONS or not isinstance(xy, list) or len(xy) != 2
                or any(type(x) not in (float, int) or not 0 <= x <= 1 for x in xy)
                or not isinstance(goal, str) or not goal.strip() or len(goal) > 1024 or "<|" in goal):
            raise ValueError("Invalid GUI label, coordinates or goal")
        ids = prompt(tokenizer, goal) if tokenizer is not None else None
        rows.append((ids, prune(screenshot(row["image_base64"])), ACTIONS.index(action), xy))
    return rows


def pack(module, metrics, datasets):
    return dict(version=1, weights=base64.b64encode(save(module.state_dict())).decode("ascii"),
                metrics=metrics, datasets=datasets)


def unpack(data):
    if (not isinstance(data, dict) or data.keys() != {"version", "weights", "metrics", "datasets"}
            or data["version"] != 1 or not isinstance(data["metrics"], dict)
            or not isinstance(data["datasets"], list) or not 1 <= len(data["datasets"]) <= 32
            or not isinstance(data["weights"], str) or len(data["weights"]) > 8 << 20):
        raise ValueError("Invalid GUI archive")
    metrics = data["metrics"]
    if (metrics.keys() != {"loss_start", "loss_end", "steps", "joint_steps", "examples", "elapsed_ms"}
            or any(type(x) not in (int, float) or not 0 <= x < math.inf for x in metrics.values())):
        raise ValueError("Invalid GUI calibration metrics")
    module = build(1.)
    try:
        tensors = load(base64.b64decode(data["weights"], validate=True))
        if any(t.dtype != torch.half or not t.isfinite().all() for t in tensors.values()):
            raise ValueError("Nonfinite GUI tensor")
        module.load_state_dict(tensors, strict=True)
    except Exception as exc:
        raise ValueError("Invalid GUI weights") from exc
    for batch in data["datasets"]:
        prepare(batch)
    last = data["datasets"][-1]
    if (metrics["steps"] != last["steps"] or metrics["examples"] != len(last["examples"])
            or not 0 < module.norm.item() <= 100):
        raise ValueError("Inconsistent GUI calibration")
    return module


def objective(module, states, labels, coords):
    logits, xy = module(states)
    mask = sum(labels == ACTIONS.index(a) for a in POINTING).bool()
    distance = F.smooth_l1_loss(xy, coords, beta=.1, reduction="none").mean(-1)
    return F.cross_entropy(logits, labels) + (distance*mask).sum()/mask.sum().clamp_min(1)


@torch.inference_mode(False)
def fit(model, original, samples, steps):
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("GUI calibration requires a frozen backbone")
    started = perf_counter()
    module = deepcopy(original).float().cuda().train()
    labels = torch.tensor([s[2] for s in samples], device="cuda")
    coords = torch.tensor([s[3] for s in samples], dtype=torch.float32, device="cuda")
    width = max(len(ids)+len(p.boxes)+2 for ids, p, *_ in samples)
    indices = list(range(len(samples)))
    size = min(4, 192//(width+33), len(samples))

    def states(batch, prefix=()):
        rows = [module.rows(model, *samples[i][:2], prefix) for i in batch]
        h = frozen_layers(model.model, rows, labels.device)
        return model.model.norm(torch.stack([h[i, len(row)-2:len(row)] for i, row in enumerate(rows)]))

    @torch.no_grad()
    def encode(prefix=()):
        return torch.cat([states(indices[i:i+size], prefix) for i in range(0, len(indices), size)])

    with torch.no_grad():
        baseline = encode()
        start = float(objective(module, baseline, labels, coords))
    # Teacher-force a prior step without backpropagating through an entire trajectory.
    rng = random.Random(93)
    joint = min(8, max(1, steps//4))
    opt = torch.optim.AdamW(module.parameters(), lr=.0006, foreach=False)
    for j in range(joint):
        batch = rng.sample(indices, size)
        prev = rng.randrange(len(indices))
        opt.zero_grad(set_to_none=True)
        history = module.history(baseline[prev:prev+1, 0], labels[prev:prev+1],
                                 coords[prev:prev+1], module.norm)
        hidden = states(batch, [history] if j % 2 == 0 else [])
        loss = objective(module, hidden, labels[batch], coords[batch])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    opt.zero_grad(set_to_none=True)
    del opt
    # Quantize the soft inputs exactly as served. Cache a bounded number of
    # history lengths so later head-only updates require no backbone replay.
    module.half()
    current = encode()
    features = [current]
    if steps > joint:
        with torch.no_grad():
            history = module.history(current[:, 0], labels, coords, module.norm)
            for n in (1, 8, 32):
                order = [rng.randrange(len(samples)) for _ in range(n)]
                features.append(encode([history[order]]))
        hidden = torch.cat(features)
        module.center.copy_(hidden.float().mean(0))
        params = [*module.action.float().parameters(), *module.location.float().parameters()]
        opt = torch.optim.AdamW(params, lr=.0006, foreach=False)
        for j in range(steps-joint):
            opt.zero_grad(set_to_none=True)
            loss = objective(module, hidden, labels.repeat(len(features)), coords.repeat(len(features), 1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
        opt.zero_grad(set_to_none=True)
    module.half().eval()
    with torch.no_grad():
        end = float(objective(module, current, labels, coords))
    module.cpu()
    return module, dict(loss_start=start, loss_end=end, steps=steps, joint_steps=joint,
                        examples=len(samples), elapsed_ms=(perf_counter()-started)*1000)

