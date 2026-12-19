"""Phase 6E bounded CPU RGB sampling, followed by spatially diverse selection."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..gaia_sidecar import media, vision


@dataclass
class Patches:
    features: torch.Tensor
    boxes: torch.Tensor
    total: int


def screenshot(value):
    raw, mime = media.unpack(value)
    if mime not in ("image/png", "image/bmp"):
        raise ValueError("Use a local PNG or BMP screenshot")
    return vision.decode(raw, mime)[0]


def prune(x, k_vis=24):
    """RGB CHW in [0,255]. Each of the 12x12 cells spans 24x24 sampled pixels."""
    if type(k_vis) is not int or not 1 <= k_vis <= 32:
        raise ValueError("Expected a visual budget of 1..32")
    if x.ndim != 3 or x.size(0) != 3:
        raise ValueError("Expected RGB channels first")
    vision.bounds(x.size(2), x.size(1))
    if x.shape[1:] != (288, 288):
        x = F.interpolate(x[None].float(), (288, 288), mode="bilinear", antialias=True)[0]
    cells = (x.float()/255).view(3, 12, 24, 12, 24).permute(1, 3, 0, 2, 4).reshape(144, 3, 24, 24)
    var, avg = torch.var_mean(cells, dim=(-1, -2), correction=0)
    edge = sum(cells.diff(dim=d).square().mean((-1, -2)) for d in (-1, -2))
    grid = avg.T.reshape(1, 3, 12, 12)
    neighbors = F.avg_pool2d(grid, 3, 1, 1, count_include_pad=False).reshape(3, -1).T
    contrast = (avg-neighbors).abs()
    score = (var.sqrt() + edge.sqrt() + contrast*.6).mean(-1)
    score = score.masked_fill(score < .004, 0)
    y, x = torch.meshgrid(torch.arange(12, device=x.device), torch.arange(12, device=x.device),
                          indexing="ij")
    centers = (torch.stack((x, y), -1).flatten(0, 1)+.5)/12
    # Greedy weighted farthest-point sampling. Retain strong adjacent edges
    # while giving smaller, separated targets priority over duplicate texture.
    distance = torch.ones_like(score)
    selected = []
    for _ in range(min(k_vis, int(score.count_nonzero()))):
        i = int((score*(.18+distance)).argmax())
        selected.append(i)
        score[i] = 0
        distance = torch.minimum(distance, (centers-centers[i]).norm(dim=1))
    ids = torch.tensor(sorted(selected), device=cells.device, dtype=torch.long)
    xy = centers[ids]
    boxes = torch.cat((xy, torch.full_like(xy, 1/12)), 1)
    tile = F.avg_pool2d(cells[ids], 8).flatten(1)
    return Patches(torch.cat([tile, avg[ids], var[ids].sqrt(), edge[ids].sqrt(), contrast[ids]], 1),
                   boxes, len(cells))


class Projector(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Linear(39, 64)
        self.spatial = nn.Linear(8, 64, bias=False)
        self.output = nn.Sequential(nn.SiLU(), nn.Linear(64, 2560, bias=False))

    def forward(self, patches, norm):
        x = patches.features.to(self.visual.weight)
        boxes = patches.boxes.to(self.visual.weight)
        phase = boxes[:, :2]*torch.pi
        pos = torch.cat((boxes, phase.sin(), phase.cos()), 1)
        h = self.output(self.visual(x) + self.spatial(pos))
        return (F.normalize(h.float(), dim=-1)*norm).half()

