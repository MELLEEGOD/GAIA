"""Six small voting nodes route a global hidden-state context to regions."""

import torch
from torch import nn


class CouncilRing(nn.Module):
    def __init__(self, hidden_size: int, num_regions: int = 3, num_nodes: int = 6):
        super().__init__()
        if hidden_size < 1 or num_regions < 1 or num_nodes not in (5, 6):
            raise ValueError("Use positive dimensions and five or six council nodes")
        self.nodes = nn.ModuleList([
            nn.Linear(hidden_size, num_regions) for _ in range(num_nodes)
        ])

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """Return float32 probabilities of shape [batch, regions]."""
        if context.ndim != 2 or context.shape[-1] != self.nodes[0].in_features:
            raise ValueError("context must have shape [batch, hidden_size]")
        votes = torch.stack([node(context).float() for node in self.nodes])
        return votes.mean(dim=0).softmax(dim=-1)
