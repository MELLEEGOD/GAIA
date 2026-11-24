# Local RTX 2060 scaling: final shared-lock handoff

Full run exit1: serving16 and cold8 FAIL tail stability; other requested cases PASS. All workloads completed without process errors. Recorded source hashes were unchanged across the run.

| Workload | req/s before -> after | Change | p50 ms before -> after | p90 ms before -> after | p99 ms before -> after | Stable after |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| serving/8 | 3924.8133 -> 3839.2982 | -2.18% | 0.6778 -> 0.6471 | 1.0576 -> 1.0643 | 1.4163 -> 1.5231 | True |
| serving/16 | 4160.1411 -> 4102.6851 | -1.38% | 1.0935 -> 1.1245 | 1.8686 -> 1.9528 | 2.3618 -> 2.9006 | False |
| cold/8 | 1721.8620 -> 1671.5459 | -2.92% | 1.0718 -> 1.0781 | 1.1602 -> 1.1959 | 1.6213 -> 1.8012 | False |
| cold/16 | 1766.9621 -> 1711.3575 | -3.15% | 1.0745 -> 1.0835 | 1.1669 -> 1.2087 | 1.5668 -> 1.7510 | True |

All four end-to-start VRAM drifts are exactly0 bytes for allocated, reserved and device-used memory.

Stability limits: worst/median window p99 <=1.5; last/first window p99 <=1.25.
- serving/8: worst window 2 p99 1.6735ms; worst/median=1.1185; last/first=1.0338.
- serving/16: worst window 8 p99 4.3495ms; worst/median=1.6222; last/first=1.2623.
- cold/8: worst window 9 p99 2.4779ms; worst/median=1.5105; last/first=0.9084.
- cold/16: worst window 12 p99 1.9680ms; worst/median=1.1559; last/first=1.1644.

Historical single-run before/after, not randomized A/B. Serving means slab-projection requests, not full-model concurrency. No causal speedup/regression attribution.
No passing rerun was substituted for failed stability evidence. All native extension and result artifacts remain under benchmarks/. Earlier handoff measurements are preserved separately.
