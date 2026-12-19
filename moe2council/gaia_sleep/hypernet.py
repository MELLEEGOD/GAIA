"""Doc-to-LoRA resampling over frozen Qwen post-attention states."""
from contextlib import ExitStack
import json

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open
from safetensors.torch import save

from core.atomic_io import atomic_write


class DocToLoRAHypernet(nn.Module):
    def __init__(self, layers=(35,), rank=8, width=64, hidden=2560, intermediate=9728):
        super().__init__()
        self.layers = tuple(layers)
        if (not self.layers or len(set(layers)) != len(self.layers)
                or any(type(i) is not int or not 0 <= i < 36 for i in self.layers)
                or min(rank, width, hidden, intermediate) < 1):
            raise ValueError("Invalid Qwen3 layer subset or dimensions")
        self.config = dict(layers=self.layers, rank=rank, width=width,
                           hidden=hidden, intermediate=intermediate)
        self.encoder = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width))
        self.layer_ids = nn.Embedding(36, width)
        self.latents = nn.Parameter(torch.randn(16, width))
        self.queries = nn.Parameter(torch.randn(rank, width))
        self.resample = nn.MultiheadAttention(width, 1, batch_first=True)
        self.read = nn.MultiheadAttention(width, 1, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.left = nn.Linear(width, intermediate)
        self.right = nn.Linear(width, hidden)
        self.A_scale = nn.Parameter(torch.ones(rank, 1))
        self.B_scale = nn.Parameter(torch.zeros(rank, 1))

    @torch.no_grad()
    def encode(self, model, ids):
        """One cache-free pass. Keep only the requested MLP inputs."""
        if ids.ndim != 2 or ids.size(0) != 1 or not ids.size(1):
            raise ValueError("Expected a nonempty token chunk [1,T]")
        states = {}
        with ExitStack() as hooks:
            for i in self.layers:
                layer = model.model.layers[i].post_attention_layernorm
                def capture(module, args, output, index=i):
                    states[index] = output[0].detach()
                hooks.callback(layer.register_forward_hook(capture).remove)
            model.model(input_ids=ids, use_cache=False)
        return states

    def _emit(self, states, layer_ids):
        context = self.encoder(states.to(self.latents.dtype))
        latent = self.latents + self.layer_ids(layer_ids)[:, None]
        latent = latent + self.resample(latent, context, context, need_weights=False)[0]
        q = self.queries.expand(len(states), -1, -1)
        features = self.norm(q + self.read(q, latent, latent, need_weights=False)[0])
        a = self.left(features) * self.A_scale / self.left.out_features**.5
        b = self.right(features) * self.B_scale
        return a, b.transpose(1, 2).contiguous()

    def forward(self, states, mode="iterative"):
        ids = torch.tensor(self.layers, device=self.latents.device)
        if mode == "batched":
            a, b = self._emit(torch.stack([states[i] for i in self.layers]), ids)
            return dict(zip(self.layers, zip(a, b)))
        if mode != "iterative":
            raise ValueError("Expected iterative or batched")
        result = {}
        for index, i in enumerate(self.layers):
            args = (states[i][None], ids[index:index+1])
            a, b = (checkpoint(self._emit, *args, use_reentrant=False)
                    if self.training and torch.is_grad_enabled() else self._emit(*args))
            result[i] = a[0], b[0]
        return result

    def save(self, path):
        atomic_write(path, save(self.state_dict(), metadata={"config": json.dumps(self.config)}))

    @classmethod
    def load(cls, path, device="cpu"):
        with safe_open(path, framework="pt") as f:
            net = cls(**json.loads(f.metadata()["config"]))
            net.load_state_dict({key: f.get_tensor(key) for key in f.keys()}, assign=True)
        return net.to(device).eval()
