"""Optional residual low-rank K/V alignment for non-shared projection spaces."""

import torch
from torch import nn


class KVAlignmentAdapter(nn.Module):
    """Identity-initialized adapters, bypassed entirely for shared attention.

    Budget includes the residual adds and both K/V low-rank projections, relative
    to the source layer's dense K/V projections PER MAPPED TOKEN. It is not a
    latency guarantee or a budget for remapping a whole cache on every decode step.
    """

    def __init__(self, hidden_size: int, num_kv_heads: int, head_dim: int, rank: int = 1):
        super().__init__()
        if any(type(d) is not int or d < 1 for d in (hidden_size, num_kv_heads, head_dim, rank)):
            raise ValueError("Adapter dimensions must be positive integers")
        self.flops_per_token = 2 * num_kv_heads * (4 * head_dim * rank + head_dim)
        self.reference_flops_per_token = 4 * hidden_size * num_kv_heads * head_dim
        self.flop_ratio = self.flops_per_token / self.reference_flops_per_token
        if self.flop_ratio >= 0.001:
            raise ValueError("This rank exceeds the strict 0.1% dense K/V projection FLOP budget")
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.key_down = nn.Linear(head_dim, rank, bias=False)
        self.key_up = nn.Linear(rank, head_dim, bias=False)
        self.value_down = nn.Linear(head_dim, rank, bias=False)
        self.value_up = nn.Linear(rank, head_dim, bias=False)
        nn.init.zeros_(self.key_up.weight)
        nn.init.zeros_(self.value_up.weight)

    def forward(
        self, keys: torch.Tensor, values: torch.Tensor, *, shared_projections: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (not keys.is_floating_point() or keys.ndim != 4 or keys.shape != values.shape
                or keys.shape[1] != self.num_kv_heads or keys.shape[-1] != self.head_dim
                or keys.device != values.device or keys.dtype != values.dtype):
            raise ValueError("K/V must have matching [batch, kv_heads, tokens, head_dim] shapes")
        if shared_projections:
            return keys, values
        return (keys + self.key_up(self.key_down(keys)),
                values + self.value_up(self.value_down(values)))
