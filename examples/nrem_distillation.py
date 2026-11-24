"""One targeted token imitation step for the final Qwen decoder projection."""

from time import perf_counter

import torch
from torch.nn import functional as F


def capture_example(model, projection, ids, prefix):
    """Save the final MLP input and residual at the student's decision point."""
    features = {}

    def capture_input(_module, args):
        features["input"] = args[0][0, -1].detach().float()

    def capture_residual(_module, _args, output):
        features["residual"] = output[0][0, -1].detach().float()

    with projection.register_forward_pre_hook(capture_input), model.model.layers[-1].register_forward_hook(capture_residual):
        suffix = torch.tensor([prefix], device=ids.device, dtype=ids.dtype)
        model(torch.cat((ids, suffix), dim=1), use_cache=False, num_logits_to_keep=1)
    return features["input"], features["residual"]


def fit_rank_one(model, example, target):
    """Fit B for a rank-one B @ A update with A fixed to the decision activation."""
    activation, residual = example
    activation_norm = activation.norm()
    a = activation / activation_norm
    head = model.lm_head.weight.detach()
    norm = model.model.norm
    target_ids = torch.tensor([target], device=head.device)

    def logits(displacement):
        state = residual + displacement
        normalized = state * torch.rsqrt(state.square().mean(dim=-1, keepdim=True) + norm.variance_epsilon)
        hidden = norm.weight.detach() * normalized.to(head.dtype)
        return F.linear(hidden, head).float()

    with torch.enable_grad():
        b = torch.zeros_like(residual, requires_grad=True)
        before = logits(b.unsqueeze(0))
        baseline_loss = F.cross_entropy(before, target_ids)
        gradient, = torch.autograd.grad(baseline_loss, b)

    with torch.no_grad():
        direction = F.normalize(gradient, dim=0) * residual.norm()
        # One gradient and a bounded line search. A small margin protects the
        # target against FP16 rounding and the cached decode's numeric drift.
        steps = (0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256, 0.512)
        candidates = -direction * torch.tensor(steps, device=head.device)[:, None]
        scores = logits(candidates)
        best = scores.topk(2)
        accepted = (best.indices[:, 0] == target) & (best.values[:, 0] - best.values[:, 1] >= 0.5)
        matches = accepted.nonzero()
        if matches.numel() == 0:
            raise RuntimeError("The token imitation step did not learn the target")
        chosen = matches[0, 0].item()
        b, after = candidates[chosen], scores[chosen:chosen + 1]
        metrics = dict(rank=1, gradient_steps=1, line_search_step=steps[chosen],
                       target_cross_entropy_before=baseline_loss.item(),
                       target_cross_entropy_after=F.cross_entropy(after, target_ids).item(),
                       fitted_top_token_id=target)
    return a, b / activation_norm, metrics


def fit_patch(model, example, original, shape, target):
    started = perf_counter()
    a, b, metrics = fit_rank_one(model, example, target)
    with torch.no_grad():
        staging = torch.empty_like(original)
        source = original[:-1].view(shape)
        destination = staging[:-1].view(shape)
        changed = torch.zeros((), dtype=torch.long, device=source.device)
        for start in range(0, shape[0], 64):
            rows = slice(start, start + 64)
            merged = torch.addcmul(source[rows].float(), b[rows, None], a[None, :])
            destination[rows].copy_(merged)
            changed += (destination[rows] != source[rows]).count_nonzero()
        staging[-1].fill_(1)
        metrics.update(changed_fp16_weights=changed.item(), patch_bytes=staging.nbytes)
        if not metrics["changed_fp16_weights"] or metrics["target_cross_entropy_after"] >= metrics["target_cross_entropy_before"]:
            raise RuntimeError("The update must change FP16 weights and improve target loss")
    metrics["fit_and_merge_ms"] = (perf_counter() - started) * 1000
    return staging, metrics
