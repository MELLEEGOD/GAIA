"""MCP-friendly JSON-only diagnostics: python run_local_suite.py --benchmark."""

import argparse
import json
import math
import sys
import time

import torch

from moe2council.native_slab import RingPageManager
from moe2council.manifests import ManifestRegistry
from moe2council.rings import MetaRing, ObservationRing


def benchmark(*, device="cuda", backend="native", steps=100, decay=0.9):
    if type(steps) is not int or steps < 1 or not math.isfinite(decay) or not 0 <= decay < 1:
        raise ValueError("Use positive steps and decay in [0, 1)")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu --backend torch for reference checks")
    manager = RingPageManager(3, 32, 32, device=device, backend=backend)
    device = manager.device
    weights = torch.eye(32, device=device)
    for page in range(3):
        manager.copy(page, weights * (page + 1))
    hidden = torch.ones(4, 32, device=device)
    pointers = [manager.pointer(p) for p in range(3)]
    registry = ManifestRegistry()

    class Features(ObservationRing):
        def process(self, features, manifest):
            return manifest.name

    with Features(registry=registry) as observation:
        for modality in ("audio", "visual"):
            observation.ingest(hidden, modality).result()
    meta = MetaRing()
    factor = torch.ones(1, 32, device=device)
    meta.adapt(manager, factor, factor.T.contiguous(), 0.8)
    manager.copy(0, weights)  # Restore reference before measuring.
    for page in range(3):
        manager.activate(page)
        manager.forward(hidden)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    timings, gpu_timings, counters = [], [], [1.0]
    start_event = torch.cuda.Event(enable_timing=True) if cuda else None
    end_event = torch.cuda.Event(enable_timing=True) if cuda else None
    for step in range(steps):
        start = time.perf_counter()
        if cuda:
            start_event.record()
        manager.activate(step % 3)
        elapsed = (time.perf_counter() - start) * 1000
        if cuda:
            end_event.record()
            end_event.synchronize()
            gpu_timings.append(start_event.elapsed_time(end_event))
        timings.append(elapsed)
        output = manager.forward(hidden)
        torch.testing.assert_close(output, hidden * (step % 3 + 1))
        counters.append(counters[-1] * decay)
    if cuda:
        torch.cuda.synchronize(device)
    stable = pointers == [manager.pointer(p) for p in range(3)]
    if not stable:
        raise RuntimeError("Slab storage moved")
    return dict(status="ok", device=str(device), backend=backend, steps=steps,
                torch_version=torch.__version__, cuda_runtime_version=torch.version.cuda,
                gpu_name=torch.cuda.get_device_name(device) if cuda else None,
                max_memory_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                handoff_latency_ms=timings, mean_handoff_latency_ms=sum(timings) / steps,
                handoff_cuda_event_ms=gpu_timings,
                counter_decay=dict(configured=decay, observed=counters[1] / counters[0],
                                   initial=counters[0], final=counters[-1], samples=counters),
                static_storage_stable=stable, observation_signatures=2,
                counter_model="synthetic exponential decay", correctness="passed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--backend", choices=("native", "torch"), default="native")
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args(argv)
    try:
        result = benchmark(device=args.device, backend=args.backend, steps=args.steps)
    except Exception as exc:
        print(json.dumps(dict(status="error", error_type=type(exc).__name__, message=str(exc))))
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
