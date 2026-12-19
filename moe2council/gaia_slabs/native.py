"""Load only for paged sessions, after activating the local CUDA tools."""
from functools import lru_cache
from pathlib import Path
import sys


@lru_cache(maxsize=1)
def load_native():
    from torch.utils.cpp_extension import load
    root = Path(__file__).parent / "csrc"
    return load(name="gaia_phase3a", sources=[str(root / name) for name in
                ("bindings.cpp", "arena.cu", "flashlight_avx2.cpp")],
                extra_cflags=["/O2", "/arch:AVX2"] if sys.platform == "win32"
                else ["-O3", "-mavx2", "-mf16c"], extra_cuda_cflags=["-O3"])
