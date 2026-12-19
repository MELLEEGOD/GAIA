"""Compare the native projection and Phase 6A on identical group-64 buffers."""
from statistics import median

import torch

from .prefill import load_prefill


def time_ms(fn):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(20):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)/20


@torch.inference_mode()
def main():
    torch.manual_seed(75)
    project = load_prefill().benchmark_projection
    for name, n, k in (("Q", 4096, 2560), ("K/V", 1024, 2560), ("O", 2560, 4096),
                       ("Gate/Up", 9728, 2560), ("Down", 2560, 9728)):
        packed = torch.randint(256, (n*k//2,), device="cuda", dtype=torch.uint8)
        scales = torch.rand(n*k//64, device="cuda", dtype=torch.half)*.004
        scratch = scales.new_empty(n*k)
        for m in (128, 256, 480, 512):
            x = torch.randn(m, k, device="cuda", dtype=torch.half)
            ref, y = x.new_empty(m, n), x.new_empty(m, n)
            # Alternate the implementations and discard the first pair for warmup.
            samples = [(time_ms(lambda: project(x, packed, scales, ref, scratch)),
                        time_ms(lambda: project(x, packed, scales, y, None))) for _ in range(10)]
            baseline, fused = map(median, zip(*samples[1:]))
            error = (y-ref).abs()
            flops = 2*m*n*k/1e9
            print(f"{name} {m}x{n}x{k} cuBLAS {baseline:.4f} ms {flops/baseline:.2f} TF/s "
                  f"MMA {fused:.4f} ms {flops/fused:.2f} TF/s {baseline/fused:.3f}x "
                  f"max_abs {error.max().item()} unequal {error.count_nonzero().item()}")
            assert error.max().item() <= .002


if __name__ == "__main__":
    main()
