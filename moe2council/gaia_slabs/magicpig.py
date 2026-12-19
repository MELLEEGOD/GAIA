"""CPU centered SimHash alongside the AVX2 page selector.

A lagged query shared by a GQA group is the proposal, never the scoring
query. Fresh independent planes per scan make inclusion probabilities
conditional on the committed history. The two HT sums are unbiased.
Their self-normalized ratio, like any sampled softmax, need not be.
"""
import math

import torch


class CenteredLSH:
    def __init__(self, store):
        self.size = min(2048, store.capacity)
        shape = (store.layers, store.heads, self.size)
        self.mean = torch.zeros(*shape[:2], 128)
        self.count = 0
        self.log_weight = torch.full(shape, -torch.inf, device="cuda")
        self.kv = store.local.new_zeros(store.layers, 2, store.heads, self.size, 128)

    def reset(self):
        self.mean.zero_()
        self.count = 0
        self.log_weight.fill_(-torch.inf)
        self.kv.zero_()

    def sample(self, chart, query, selected, first, stop, page):
        layers, heads, _ = selected.shape
        tail = stop-first-selected.size(-1)*page
        if not tail:
            return None
        n = stop-first
        if n < self.count:
            raise ValueError("Reset the LSH index before rewinding")
        # Uniform sampling without replacement before hashing bounds both
        # memory and transfer size. Exclude the actual resident page set.
        size = min(tail, self.size)
        ids = torch.zeros(layers, heads, self.size, dtype=torch.long, pin_memory=True)
        bias = torch.full_like(ids, -torch.inf, dtype=torch.float32, pin_memory=True)
        planes = torch.randn(128, 4*2)
        for i in range(layers):
            keys = chart[i, 0, :, first:stop]
            mean = self.mean[i]
            if n > self.count:
                mean.mul_(self.count).add_(keys[:, self.count:].sum(1, dtype=torch.float32)).div_(n)
            excluded = torch.zeros(heads, n//page, dtype=torch.bool)
            excluded.scatter_(1, (selected[i].long()-first)//page, True)
            # Randomize individual token ranks, including the last partial draw.
            ranks = torch.rand(heads, n).view(heads, -1, page)
            ranks.masked_fill_(excluded.unsqueeze(-1), -1)
            ix = ranks.flatten(1).topk(size, sorted=False).indices
            x = keys.gather(1, ix.unsqueeze(-1).expand(-1, -1, 128)).float() - mean[:, None]
            q = query[i].mean(1, keepdim=True)
            match = ((x @ planes >= 0) == (q @ planes >= 0))
            hit = match.view(heads, size, 4, 2).all(-1).any(-1)
            # Independent uniform floor covers antipodal and zero-norm pairs.
            norm = x.norm(dim=-1)*q.norm(dim=-1)
            cosine = ((x*q).sum(-1)/norm.clamp_min(1e-30)).clamp(-1, 1)
            single = 1-torch.acos(cosine)/math.pi
            p = 1-(1-single.square()).pow(4)*(1-1/64)
            hit |= (torch.rand_like(p) < 1/64) | (norm == 0)
            p.masked_fill_(norm == 0, 1)
            ids[i, :, :size] = ix + first
            bias[i, :, :size] = -(p*(size/tail)).log().masked_fill(~hit, torch.inf)
        self.count = n
        return ids, bias

    def publish(self, store, samples):
        if samples is None:
            self.log_weight.fill_(-torch.inf)
            return
        ids, bias = samples
        self.log_weight.copy_(bias, non_blocking=True)
        if store.mapped is not None:
            ids = ids.to("cuda", non_blocking=True)
        for layer, dest in enumerate(self.kv):
            source = store.chart if store.mapped is None else store.mapped
            index = ids[layer][None, :, :, None].expand_as(dest)
            dest.copy_(source[layer].gather(2, index), non_blocking=True)

    def augment(self, layer, bank, mask):
        # Adding log(1/p) before SDPA's stabilized softmax merges numerator
        # and partition function in one log-sum-exp, without converting KV.
        if mask is None:
            mask = self.log_weight.new_zeros(1, bank.size(2))
        elif mask.dtype == torch.bool:
            mask = self.log_weight.new_zeros(mask.shape).masked_fill_(~mask, -torch.inf)
        base = mask.expand(bank.size(1), -1, -1)
        bias = self.log_weight[layer, :, None, :].expand(-1, base.size(1), -1)
        return torch.cat((bank, self.kv[layer]), 2), torch.cat((base, bias), -1)
