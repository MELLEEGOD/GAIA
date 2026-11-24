"""Thread-safe Novel Configuration Mapping (NCM) fallback for feature tensors."""

from dataclasses import dataclass
import threading

import torch


@dataclass(frozen=True)
class TensorSignature:
    modality: str
    shape: tuple[int, ...]
    dtype: torch.dtype

    @classmethod
    def from_tensor(cls, tensor, modality):
        if (modality not in ("visual", "audio", "text") or tensor.ndim != 2
                or min(tensor.shape) < 1 or not tensor.is_floating_point()
                or tensor.layout != torch.strided):
            raise ValueError("Use a nonempty floating feature matrix and visual/audio/text modality")
        return cls(modality, tuple(tensor.shape), tensor.dtype)


@dataclass(frozen=True)
class RingManifest:
    name: str
    signature: TensorSignature
    ad_hoc: bool = False


class ManifestRegistry:
    """Atomically synthesize one immutable manifest per exact input signature.

    NCM here is a signature fallback, not a learned classifier. It authorizes no
    executable code or VRAM allocation. Bound entries to avoid unbounded growth.
    """

    def __init__(self, max_entries=256):
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("max_entries must be a positive integer")
        self._entries = {}
        self._lock = threading.Lock()
        self.max_entries = max_entries

    def register(self, manifest):
        with self._lock:
            if manifest.signature in self._entries:
                raise ValueError("Signature already registered")
            if len(self._entries) >= self.max_entries:
                raise RuntimeError("Manifest registry capacity exceeded")
            self._entries[manifest.signature] = manifest

    def resolve(self, tensor, modality):
        signature = TensorSignature.from_tensor(tensor, modality)
        with self._lock:
            if signature not in self._entries:
                if len(self._entries) >= self.max_entries:
                    raise RuntimeError("Manifest registry capacity exceeded")
                self._entries[signature] = RingManifest(
                    f"ncm_{modality}_{len(self._entries)}", signature, ad_hoc=True)
            return self._entries[signature]
