"""Live observations from the ordinary (single) Qwen prefill."""
import torch
from torch.nn import functional as F

from .experts import Activation


class LiveTelemetry:
    def __init__(self, metadata, center, *, midpoint=0.21, gain=14.):
        self.center = center
        self.ids = [e.expert_id for e in metadata.experts]
        self.matrix = torch.tensor([e.signature_vec for e in metadata.experts])
        if (center.shape != self.matrix.shape[1:] or not torch.isfinite(center).all()
                or not torch.allclose(self.matrix.norm(dim=1), torch.ones(len(self.ids)))):
            raise ValueError("Expected centered, normalized catalog")
        self.midpoint, self.gain = midpoint, gain

    def prefill(self, kernel, ids, stream):
        with Activation(kernel.model, ids) as capture:
            token = next(stream)
        intent = F.normalize(capture.vector() - self.center, dim=0)
        alignment = self.matrix @ intent
        confidence = ((alignment - self.midpoint) * self.gain).sigmoid()
        # Independent scores allow all scouts to abstain. Hysteresis sees the
        # full next-token distribution, including tokens outside the bank.
        logits = kernel.last_decode_logits[0]
        probabilities = logits.double().softmax(-1).tolist()
        return token, intent.tolist(), dict(zip(self.ids, confidence.tolist())), probabilities
