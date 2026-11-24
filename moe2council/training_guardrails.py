"""Differentiable regularizers, independent of the inference routing lifetime."""

from collections.abc import Mapping, Sequence
import math

import torch
from torch import nn


def squared_cosine_penalty(
    vectors: Sequence[torch.Tensor], *, eps: float = 1e-8, chunk_size: int = 65536,
) -> torch.Tensor:
    """Mean squared cosine over unordered pairs (i != j), with FP32 accumulation.

    Matrices are treated as flattened vectors. Chunking bounds temporary memory
    without sampling weights or detaching gradients. Zero vectors contribute zero.
    """
    if not vectors:
        raise ValueError("Provide at least one vector, including for an empty active set")
    if not math.isfinite(eps) or eps <= 0 or chunk_size < 1:
        raise ValueError("eps and chunk_size must be positive")
    reference = vectors[0]
    for vector in vectors:
        if (not vector.is_floating_point() or vector.is_meta or vector.numel() == 0
                or vector.shape != reference.shape or vector.device != reference.device):
            raise ValueError("Vectors must be nonempty floating tensors of equal shape and device")
    if len(vectors) == 1:
        return reference.reshape(-1)[:1].float().sum() * 0
    flats = [vector.reshape(-1) for vector in vectors]
    gram = torch.zeros(len(vectors), len(vectors), device=reference.device, dtype=torch.float32)
    for start in range(0, reference.numel(), chunk_size):
        block = torch.stack([vector[start:start + chunk_size].float() for vector in flats])
        gram = gram + block @ block.T
    norms = gram.diagonal().clamp_min(max(eps * eps, torch.finfo(torch.float32).tiny)).sqrt()
    cosines = gram / (norms[:, None] * norms[None, :])
    pairs = torch.triu_indices(len(vectors), len(vectors), offset=1, device=reference.device)
    return cosines[pairs[0], pairs[1]].square().mean()


def expert_orthogonality_loss(
    experts: Sequence[nn.Module], *, active_experts: Sequence[int],
    activations: Mapping[int, torch.Tensor] | None = None,
    weight_coefficient: float = 1.0, activation_coefficient: float = 1.0,
) -> torch.Tensor:
    """Regularize corresponding matrices and aligned activation vectors of active experts.

    Activation values must have the same shape (e.g. pooled [hidden] vectors).
    The caller owns activation collection and task-loss weighting; no inference
    hooks retain autograd graphs. This encourages, rather than guarantees, divergence.
    """
    if not experts:
        raise ValueError("Provide at least one expert")
    active = list(active_experts)
    if (len(set(active)) != len(active)
            or any(type(i) is not int or not 0 <= i < len(experts) for i in active)):
        raise ValueError("active_experts must contain unique valid expert indices")
    if any(not math.isfinite(c) or c < 0 for c in (weight_coefficient, activation_coefficient)):
        raise ValueError("Loss coefficients must be finite and nonnegative")
    parameters = [dict(expert.named_parameters()) for expert in experts]
    names = [name for name, p in parameters[0].items() if p.ndim >= 2]
    if not names:
        raise ValueError("Experts must contain weight matrices")
    reference = parameters[0][names[0]]
    zero = reference.reshape(-1)[:1].float().sum() * 0
    if not active:
        return zero
    selected = [parameters[i] for i in active]
    if any(set(p) != set(parameters[0]) for p in selected):
        raise ValueError("Active experts must have matching parameter names")
    weights = torch.stack([
        squared_cosine_penalty([p[name] for p in selected]) for name in names
    ]).mean()
    activation_loss = zero.to(weights.device)
    if activations is not None:
        if any(i not in activations for i in active):
            raise ValueError("Provide activations for every active expert")
        activation_loss = squared_cosine_penalty([activations[i] for i in active])
        if activation_loss.device != weights.device:
            raise ValueError("Weights and activations must be on the same device")
    return weight_coefficient * weights + activation_coefficient * activation_loss
