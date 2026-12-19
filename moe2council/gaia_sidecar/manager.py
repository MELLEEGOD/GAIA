"""Run on the server's single GPU owner, between complete decode turns."""
import json
import logging
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import torch

from . import vision, voice

MB = 1 << 20
LOG = logging.getLogger(__name__)


def checkpoints(directory):
    hub = Path(os.getenv("HF_HUB_CACHE", Path(os.getenv("HF_HOME", Path.home()/".cache/huggingface"))/"hub"))
    roots = [hub]
    if directory:
        roots.insert(0, Path(directory))
    for root in roots:
        for pattern in ("config.json", "*/config.json", "models--*/snapshots/*/config.json"):
            for config in sorted(root.glob(pattern)):
                try:
                    kind = json.loads(config.read_text("utf-8")).get("model_type")
                except (OSError, ValueError, AttributeError):
                    continue
                if kind in ("whisper", "clip") and any(config.parent.glob("*.safetensors")):
                    yield kind, config.parent


class SidecarManager:
    def __init__(self, device="cpu", models_dir=None, *, broadcast=None, arena=0,
                 limit=4608*MB, transcribe=None, classify=None):
        if device not in ("cpu", "cuda_transient"):
            raise ValueError("Invalid sidecar device")
        self.device, self.broadcast = device, broadcast
        self.arena, self.limit = arena, limit
        self.lock = Lock()
        self.last = {}
        self.peaks = [0, 0]
        self.backends = {"voice": "acoustic", "vision": "spatial"}
        self.adapters = {}
        self.paths = {}
        for kind, path in checkpoints(models_dir):
            key = "voice" if kind == "whisper" else "vision"
            self.paths.setdefault(key, path)
            self.backends[key] = kind
        for key, hook in (("voice", transcribe), ("vision", classify)):
            if hook is not None:
                self.backends[key] = "local"
                self.adapters[key] = hook
                self.paths.pop(key, None)

    def status(self):
        with self.lock:
            return dict(device=self.device, backends=self.backends.copy(), last=self.last.copy())

    def _adapter(self, key):
        if key in self.paths:
            try:
                load = voice.whisper if key == "voice" else vision.clip
                self.adapters[key] = load(self.paths.pop(key))
            except Exception:
                LOG.warning("Cannot load local %s checkpoint", key, exc_info=True)
                self.backends[key] = "acoustic" if key == "voice" else "spatial"
        return self.adapters.get(key)

    def _remember(self):
        # Isolate pass peaks without losing the server's lifetime high-water marks.
        self.peaks[0] = max(self.peaks[0], torch.cuda.max_memory_allocated())
        self.peaks[1] = max(self.peaks[1], torch.cuda.max_memory_reserved())

    @torch.inference_mode()
    def run(self, modality, data, mime=None, prompt=""):
        if not isinstance(prompt, str) or len(prompt) > 2048:
            raise ValueError("Expected short image prompt")
        with self.lock:
            start = perf_counter()
            audio = modality == "voice"
            if audio:
                if mime != "audio/wav":
                    raise ValueError("Expected audio/wav")
                x, result = voice.decode(data)
            else:
                x, result = vision.decode(data, mime)
            adapter = self._adapter(modality)
            encode = voice.acoustic if audio else vision.spatial
            cuda = torch.cuda.is_initialized() or (self.device == "cuda_transient" and torch.cuda.is_available())
            before = torch.cuda.memory_allocated() if cuda else 0
            peak = after = before
            reserved = torch.cuda.memory_reserved() if cuda else 0
            device = "cpu"
            # Only bounded built-ins can use CUDA. Unknown checkpoint workspaces
            # and caller-supplied recognizers stay on CPU.
            if (self.device == "cuda_transient" and cuda and not adapter and x.numel()
                    and reserved + self.arena + 128*MB <= self.limit
                    and torch.cuda.mem_get_info()[0] >= 128*MB):
                self._remember()
                torch.cuda.reset_peak_memory_stats()
                gpu = None
                try:
                    gpu = x.to("cuda")
                    result.update(encode(gpu))
                    device = "cuda_transient"
                except torch.cuda.OutOfMemoryError:
                    pass
                finally:
                    del gpu
                    torch.cuda.empty_cache()
                    peak = torch.cuda.max_memory_allocated()
                    reserved = torch.cuda.max_memory_reserved()
                    after = torch.cuda.memory_allocated()
                    self._remember()
                if reserved + self.arena > self.limit:
                    raise MemoryError("GAIA VRAM ceiling exceeded")
            if device == "cpu":
                result.update(encode(x))
                if adapter and audio and len(x):
                    text = adapter(x)
                    if not isinstance(text, str) or len(text) > 32768:
                        raise ValueError("Invalid local transcript")
                    result.update(text=text, transcribed=bool(text.strip()))
                elif adapter and not audio:
                    result.update(adapter(x, prompt))
            metrics = dict(modality=modality, backend=self.backends[modality], device=device,
                           latency_ms=round((perf_counter()-start)*1000, 2),
                           vram_before_mb=(before+self.arena)/MB, vram_peak_mb=(peak+self.arena)/MB,
                           vram_after_mb=(after+self.arena)/MB, vram_delta_mb=(after-before)/MB,
                           vram_peak_reserved_mb=(reserved+self.arena)/MB,
                           vram_after_reserved_mb=((torch.cuda.memory_reserved() if cuda else 0)+self.arena)/MB)
            self.last[modality] = metrics
            if self.broadcast:
                self.broadcast("sidecar", metrics)
            return dict(result, **metrics)
