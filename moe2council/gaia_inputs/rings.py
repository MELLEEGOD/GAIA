"""Bounded JSON formats and variable-length Layer-0 projectors."""
import math
import re

import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 128
FORMATS = {
    "timeseries": "float[T] or float[T,C], T<=4096, C<=8",
    "bytes": "uint8[N] or hexadecimal string, N<=8192",
    "vision_patches": "uint8[H,W,3] RGB, H,W<=256",
}


def octet(x):
    return type(x) is int and 0 <= x <= 255


def parse(modality, data):
    """Validate before tensor allocation. Count frames, bytes or pixels."""
    if modality == "bytes":
        if isinstance(data, str):
            if not 2 <= len(data) <= 16384 or len(data)%2 or not re.fullmatch("[a-fA-F0-9]+", data):
                raise ValueError("Expected at most 8192 bytes as hex pairs")
            data = list(bytes.fromhex(data))
        if isinstance(data, list) and 1 <= len(data) <= 8192 and all(map(octet, data)):
            return torch.tensor(data, dtype=torch.long), len(data)
    elif modality == "timeseries" and isinstance(data, list) and 1 <= len(data) <= 4096:
        rows = data if isinstance(data[0], list) else [[v] for v in data]
        c = len(rows[0])
        if 1 <= c <= 8 and all(isinstance(row, list) and len(row) == c and all(
                type(x) in (float, int) and abs(x) <= 1e9 for x in row) for row in rows):
            x = torch.tensor(rows, dtype=torch.float32).T
            return F.pad(x.sign()*x.abs().log1p(), (0, 0, 0, 8-c)), len(rows)
    elif modality == "vision_patches" and isinstance(data, list) and 1 <= len(data) <= 256:
        w = len(data[0]) if isinstance(data[0], list) else 0
        if 1 <= w <= 256 and all(isinstance(row, list) and len(row) == w and all(
                isinstance(p, list) and len(p) == 3 and all(map(octet, p)) for p in row)
                for row in data):
            x = torch.tensor(data, dtype=torch.float32).permute(2, 0, 1)
            return F.pad(x/127.5-1, (0, -w%8, 0, -len(data)%8)), w*len(data)
    raise ValueError("Expected "+FORMATS[modality])


class InputRing(nn.Module):
    """Learned cross-attention queries over local features, one payload at a time."""
    def __init__(self, num_tokens, norm):
        super().__init__()
        if type(num_tokens) is not int or not 8 <= num_tokens <= 32:
            raise ValueError("Expected num_tokens from 8 to 32")
        self.num_tokens = num_tokens
        self.register_buffer("norm", torch.tensor(float(norm)))
        self.queries = nn.Parameter(torch.randn(num_tokens, WIDTH)*.1)
        self.position = nn.Linear(4, WIDTH, bias=False)
        self.keys = nn.Linear(WIDTH, WIDTH)
        self.output = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2560, bias=False))

    def forward(self, x):
        features = self.encode(x)
        h, w = features.shape[-2:]
        y, t = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device),
                              torch.linspace(-1, 1, w, device=x.device), indexing="ij")
        coords = torch.stack((t, y, t.square(), y.square()), -1).view(-1, 4)
        values = features.flatten(1).T
        keys = self.keys(values) + self.position(coords)
        scores = self.queries @ keys.T / math.sqrt(WIDTH)
        # A local prior preserves ordering, including short headers in long packets.
        if h == 1:
            centers = torch.linspace(-1, 1, self.num_tokens, device=x.device)
            scores = scores - ((t-centers[:, None])*self.num_tokens/2).square()
        pooled = scores.softmax(-1) @ values
        return (F.normalize(self.output(pooled + self.queries), dim=-1)*self.norm).half()


class TimeSeries(InputRing):
    def __init__(self, *args):
        super().__init__(*args)
        self.scales = nn.ModuleList(nn.Conv1d(8, 64, k, padding=k//2) for k in (3, 15))

    def encode(self, x):
        return F.gelu(torch.cat([conv(x) for conv in self.scales])).unsqueeze(1)


class Bytes(InputRing):
    def __init__(self, *args):
        super().__init__(*args)
        self.embed = nn.Embedding(256, 64)
        self.local = nn.Conv1d(64, WIDTH, 5, padding=2)

    def encode(self, x):
        return F.gelu(self.local(self.embed(x).T)).unsqueeze(1)


class VisionPatches(InputRing):
    def __init__(self, *args):
        super().__init__(*args)
        self.patch = nn.Conv2d(3, WIDTH, 8, stride=8)

    def encode(self, x):
        return F.gelu(self.patch(x))


PROJECTORS = {"timeseries": TimeSeries, "bytes": Bytes, "vision_patches": VisionPatches}
