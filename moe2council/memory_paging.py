"""Regional dictionary reads over one shared K/V bank; never rewrite the sequence cache."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class KVPageView:
    keys: torch.Tensor
    values: torch.Tensor
    positions: torch.Tensor


class KVPageIndex(nn.Module):
    """A boolean [regions, pages] directory, independent of K/V storage.

    Banks use [batch or 1, kv_heads, tokens, head_dim]. Only selected pages are
    gathered for dictionary attention, so work scales with selected tokens.
    These are *dictionary* reads: native HF causal sequence attention stays global.
    """

    def __init__(self, region_pages: torch.Tensor, page_size: int):
        super().__init__()
        if (region_pages.dtype != torch.bool or region_pages.ndim != 2
                or min(region_pages.shape) < 1 or type(page_size) is not int or page_size < 1):
            raise ValueError("Use a nonempty boolean [regions, pages] table and positive page_size")
        if region_pages.layout != torch.strided:
            region_pages = region_pages.to_dense()
        self.register_buffer("region_pages", region_pages.detach().clone())
        self.page_size = page_size

    def indices(self, active_regions: torch.Tensor, length: int) -> torch.Tensor:
        if (active_regions.dtype != torch.bool
                or active_regions.shape != (self.region_pages.shape[0],)):
            raise ValueError("active_regions must be a boolean vector with one entry per region")
        if not 0 <= length <= self.region_pages.shape[1] * self.page_size:
            raise ValueError("The page directory must cover the dictionary length")
        active_regions = active_regions.to(self.region_pages.device)
        pages = torch.where((self.region_pages & active_regions[:, None]).any(dim=0))[0]
        positions = (pages[:, None] * self.page_size
                     + torch.arange(self.page_size, device=pages.device)).flatten()
        return positions[positions < length]

    def read(
        self, keys: torch.Tensor, values: torch.Tensor, active_regions: torch.Tensor,
    ) -> KVPageView:
        """Read one bank row [kv_heads, tokens, head_dim], without mutating it."""
        if (keys.ndim != 3 or values.shape != keys.shape
                or keys.device != values.device or keys.dtype != values.dtype):
            raise ValueError("K/V must have equal [kv_heads, tokens, head_dim] shapes, dtype and device")
        positions = self.indices(active_regions, keys.shape[-2]).to(keys.device)
        return KVPageView(keys.index_select(-2, positions), values.index_select(-2, positions), positions)

    def attention(
        self, query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor,
        active_regions: torch.Tensor, *, key_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend to selected dictionary pages, supporting batched regions and GQA.

        Empty selections return zero. key_valid is an optional boolean [bank_batch,
        tokens] padding mask. No causal sequence positions are inferred for dictionaries.
        """
        if (query.ndim != 4 or keys.ndim != 4 or keys.shape != values.shape
                or min(query.shape) < 1
                or keys.shape[0] not in (1, query.shape[0])
                or keys.shape[-1] != query.shape[-1] or keys.shape[1] < 1
                or query.shape[1] % keys.shape[1] != 0):
            raise ValueError("Use compatible [batch, heads, tokens, head_dim] tensors")
        if any(t.device != query.device or t.dtype != query.dtype or not t.is_floating_point()
               for t in (query, keys, values)):
            raise ValueError("Query and K/V must be floating tensors of the same dtype and device")
        if active_regions.shape != (query.shape[0], self.region_pages.shape[0]):
            raise ValueError("active_regions must have shape [query_batch, regions]")
        if key_valid is not None and (key_valid.dtype != torch.bool
                or key_valid.shape != (keys.shape[0], keys.shape[-2]) or key_valid.device != keys.device):
            raise ValueError("key_valid must be boolean [bank_batch, tokens] on the K/V device")
        outputs = []
        for row in range(query.shape[0]):
            bank_row = 0 if keys.shape[0] == 1 else row
            view = self.read(keys[bank_row], values[bank_row], active_regions[row])
            selected_keys, selected_values = view.keys, view.values
            if key_valid is not None:
                keep = key_valid[bank_row, view.positions]
                selected_keys, selected_values = selected_keys[:, keep], selected_values[:, keep]
            if selected_keys.shape[-2] == 0:
                outputs.append(query[row] * 0)
                continue
            repeats = query.shape[1] // selected_keys.shape[0]
            if repeats > 1:
                selected_keys = selected_keys.repeat_interleave(repeats, dim=0)
                selected_values = selected_values.repeat_interleave(repeats, dim=0)
            outputs.append(F.scaled_dot_product_attention(
                query[row], selected_keys, selected_values, dropout_p=0.0,
            ))
        return torch.stack(outputs)
