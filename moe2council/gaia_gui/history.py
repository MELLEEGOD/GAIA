"""Only one detached CPU FP16 row is retained per step."""
from collections import deque

import torch
from torch import nn
from torch.nn import functional as F


class History(deque):
    def __init__(self):
        super().__init__(maxlen=33)

    def record(self, token):
        self.append(token.detach().to(device="cpu", dtype=torch.half, copy=True))


class HistoryCompressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(2560, 48)
        self.action = nn.Embedding(8, 48)
        self.position = nn.Linear(2, 48)
        self.out = nn.Linear(48, 2560)

    def forward(self, act, ids, xy, norm):
        h = self.hidden(F.layer_norm(act.float(), (2560,)).to(self.hidden.weight))
        h = h + self.action(ids) + self.position(xy.to(h))
        return (F.normalize(self.out(F.silu(h)).float(), dim=-1)*norm).half()

