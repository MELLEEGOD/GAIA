"""Probability-weighted tensor fusion for cross-region collaboration."""

import torch
from torch import nn


class RegionBridge(nn.Module):
    def __init__(self, collaboration_ratio: float = 0.8):
        super().__init__()
        if not 0 < collaboration_ratio <= 1:
            raise ValueError("collaboration_ratio must be in (0, 1]")
        self.collaboration_ratio = collaboration_ratio

    def select(self, probabilities: torch.Tensor) -> torch.Tensor:
        """Select the winner and a runner-up when its probability is close."""
        values, indices = probabilities.topk(min(2, probabilities.shape[-1]), dim=-1)
        active = torch.zeros_like(probabilities, dtype=torch.bool)
        active.scatter_(1, indices[:, :1], True)
        if values.shape[-1] == 2:
            active.scatter_(
                1, indices[:, 1:2],
                values[:, 1:2] >= self.collaboration_ratio * values[:, :1],
            )
        return active

    def weights(self, probabilities: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        weights = probabilities * active
        return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def forward(
        self, region_outputs: torch.Tensor, probabilities: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse [batch, regions, hidden] outputs of selected regions only."""
        weights = self.weights(probabilities, active)
        return (region_outputs * weights.to(region_outputs.dtype).unsqueeze(-1)).sum(dim=1)
