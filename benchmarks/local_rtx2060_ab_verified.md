# Local RTX 2060 benchmark

| Workload | Rate | Median ms | p90 ms | p99 ms | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| eager decode | 21.19 tok/s | 45.626 | 52.805 | 59.826 | PASS |
| graph decode | 64.19 tok/s | 14.819 | 15.237 | 17.730 | PASS |
| nrem decode | 64.88 tok/s | 14.816 | 15.222 | 15.771 | PASS |

## VRAM bytes

| Workload | Start | End | Drift |
| --- | --- | --- | --- |

NREM: 0 deadline misses; 0 missing tokens; p99 change vs graph control -11.05%.

Serving is the existing real-slab projection stress workload, not full-model request throughput.
Decode intervals use CUDA events. Zero stalls means zero observed token gaps over the configured deadline,
not proof of literally zero synchronization or video frame drops. Inspect raw samples and NREM p99 change.

Alternating-factor validation: A=(a,b), B=(1.5*a,-b), both nonzero and preallocated before timing.

Actual final timed logits exactly match the last published parity in all four NREM trials (L2 error 0); opposite-parity L2 error 0.23143574595451355.

Per-trial switches: 13/10/10/12. One pending worker publication maximum; busy opportunities skipped without blocking; no new submissions in the final 8-token tail. No timed drain barrier. Both parities observed during decode; all last patches consumed by the final timed token.

An earlier unbounded-queue attempt correctly failed the late-publication assertion; its diagnostic log is preserved. Static eager/graph token parity remains required; dynamically adapted NREM uses independent final-logit parity instead. Four warmed AB/BA/AB/BA pairs, all modes PASS; no speedup significance claim.
