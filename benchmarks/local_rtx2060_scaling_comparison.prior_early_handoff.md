# Local RTX 2060 scaling handoff: before/after

Overall run exit code: 1. Serving and cold suites FAIL p99 stability at eight rings; decode PASS. No process errors.

| Workload | req/s before -> after | Throughput change | p50 ms before -> after | p90 ms before -> after | p99 ms before -> after | Stable after |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| serving 8 | 3924.8133 -> 3890.9565 | -0.86% | 0.6778 -> 0.6346 | 1.0576 -> 1.0040 | 1.4163 -> 1.3669 | False |
| serving 16 | 4160.1411 -> 4158.0369 | -0.05% | 1.0935 -> 1.0553 | 1.8686 -> 1.8749 | 2.3618 -> 2.2561 | True |
| cold 8 | 1721.8620 -> 1454.7656 | -15.51% | 1.0718 -> 1.0792 | 1.1602 -> 1.2413 | 1.6213 -> 2.2794 | False |
| cold 16 | 1766.9621 -> 1666.3313 | -5.70% | 1.0745 -> 1.0999 | 1.1669 -> 1.2874 | 1.5668 -> 1.9333 | True |

Allocated/reserved/device-used end drift is exactly 0/0/0 bytes in all four after cases.

## Stability diagnostics

Limits: worst window / median window p99 <= 1.5; last / first window p99 <= 1.25.
- serving/8: worst window 3 p99 1.6298 ms; worst/median 1.1707; last/first 1.2893.
- serving/16: worst window 6 p99 2.5984 ms; worst/median 1.2018; last/first 1.0337.
- cold/8: worst window 5 p99 2.4964 ms; worst/median 1.3604; last/first 1.4495.
- cold/16: worst window 5 p99 2.3329 ms; worst/median 1.2450; last/first 0.8889.

## Interpretation

Single historical before/after measurement, not an alternating or randomized comparison; cannot attribute differences causally to individual optimizations. Serving is slab-projection requests, not full-model concurrency.
No speedup claim is supported by this run: 16-ring serving is essentially unchanged and cold-admission throughput is lower. All raw windows are retained in the after suite artifacts. No rerun was selected to replace failing stability evidence.
