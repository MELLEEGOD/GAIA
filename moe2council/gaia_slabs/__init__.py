"""Opt-in GAIA Phase 3A cache. Loading this package does not build CUDA."""
from .flashlight import CpuFlashlightPredictor
from .native import load_native
from .store import NativeSlabStore, SlabConfig
