"""Deterministic, bounded-memory clustering of an MoE layer's experts."""

from dataclasses import dataclass
from collections.abc import Sequence
import math

import torch
from torch import nn

from .int4 import Int4QwenExpert


@dataclass(frozen=True)
class ExpertClusters:
    """A partition of expert indices; region IDs do not imply semantic labels."""

    groups: tuple[tuple[int, ...], ...]

    def validate(self, num_experts: int) -> None:
        if not self.groups or any(not group for group in self.groups):
            raise ValueError("Every region must contain at least one expert")
        indices = [index for group in self.groups for index in group]
        if sorted(indices) != list(range(num_experts)):
            raise ValueError("Regions must partition all expert indices exactly once")


def cluster_experts(
    experts: Sequence[nn.Module],
    num_regions: int | None = None,
    samples_per_weight: int = 128,
    max_iter: int = 50,
) -> ExpertClusters:
    """K-means on evenly sampled weights, without copying entire experts to CPU.

    Clustering is per MoE layer. Identical experts are split deterministically
    to preserve nonempty regions. Sampling is a proxy for weight similarity,
    not a measure of expertise; use activation data for semantic grouping.
    """
    if num_regions is None:
        num_regions = min(3, len(experts))
    if not 1 <= num_regions <= len(experts):
        raise ValueError("num_regions must be between 1 and the expert count")
    if samples_per_weight < 1 or max_iter < 1:
        raise ValueError("samples_per_weight and max_iter must be positive")
    features = []
    signature = None
    for expert in experts:
        if isinstance(expert, Int4QwenExpert):
            current = [(name, matrix.shape) for name, matrix in expert.matrices.items()]
            if signature is not None and current != signature:
                raise ValueError("Experts must have matching weight matrices")
            signature = current
            parts = []
            for matrix in expert.matrices.values():
                count = math.prod(matrix.shape)
                indices = torch.linspace(0, count-1, min(samples_per_weight, count)).long()
                parts.append(matrix.sample(indices))
            features.append(torch.cat(parts))
            continue
        weights = [(name, p) for name, p in expert.named_parameters() if p.ndim >= 2]
        current = [(name, tuple(p.shape)) for name, p in weights]
        if not weights or (signature is not None and current != signature):
            raise ValueError("Experts must have matching nonempty weight matrices")
        signature = current
        parts = []
        for _, weight in weights:
            if weight.is_meta or not weight.is_floating_point() or weight.numel() == 0:
                raise ValueError("Clustering requires materialized floating-point weights")
            flat = weight.detach().reshape(-1)
            indices = torch.linspace(
                0, flat.numel() - 1, min(samples_per_weight, flat.numel()),
                device=flat.device,
            ).long()
            parts.append(flat[indices].float().cpu())
        features.append(torch.cat(parts))
    data = torch.stack(features)
    if not torch.isfinite(data).all():
        raise ValueError("Sampled expert weights must be finite")
    # Scale uniformly to avoid overflow without changing Euclidean geometry.
    data = data / data.abs().max().clamp_min(1e-12)
    centers = [data[0]]
    for _ in range(1, num_regions):
        distances = torch.cdist(data, torch.stack(centers)).square().min(dim=1).values
        centers.append(data[int(distances.argmax())])
    centers = torch.stack(centers)
    previous = None
    for _ in range(max_iter):
        distances = torch.cdist(data, centers).square()
        labels = distances.argmin(dim=1)
        counts = torch.bincount(labels, minlength=num_regions)
        for region in range(num_regions):
            if counts[region] == 0:
                losses = distances[torch.arange(len(experts)), labels].clone()
                losses[counts[labels] <= 1] = -1
                donor = int(losses.argmax())
                counts[labels[donor]] -= 1
                labels[donor] = region
                counts[region] += 1
        if previous is not None and torch.equal(labels, previous):
            break
        centers = torch.stack([data[labels == r].mean(dim=0) for r in range(num_regions)])
        previous = labels.clone()
    result = ExpertClusters(tuple(
        tuple(torch.where(labels == region)[0].tolist()) for region in range(num_regions)
    ))
    result.validate(len(experts))
    return result
