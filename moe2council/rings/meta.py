"""Deterministic LoRA simulation; no optimizer, learning claims or persistence."""

import math

import torch


class MetaRing:
    def __init__(self, *, threshold=0.35, scale=0.01):
        if not math.isfinite(threshold) or threshold < 0 or not math.isfinite(scale) or scale < 0:
            raise ValueError("threshold and scale must be finite and nonnegative")
        self.threshold, self.scale = threshold, scale

    def delta(self, down, up, divergence):
        """Compute ΔW = scale/rank * up @ down only above the threshold."""
        if not math.isfinite(divergence) or divergence < 0:
            raise ValueError("divergence must be finite and nonnegative")
        if (down.ndim != 2 or up.ndim != 2 or min(*down.shape, *up.shape) < 1
                or up.shape[1] != down.shape[0] or down.device != up.device
                or down.dtype != torch.float32 or up.dtype != torch.float32
                or down.requires_grad or up.requires_grad):
            raise ValueError("Use inference float32 factors [rank, in] and [out, rank]")
        if divergence <= self.threshold:
            return None
        return (up @ down) * (self.scale / down.shape[0])

    def adapt(self, manager, down, up, divergence):
        delta = self.delta(down, up, divergence)
        if delta is None:
            return False
        manager.inject(delta.contiguous())
        return True
