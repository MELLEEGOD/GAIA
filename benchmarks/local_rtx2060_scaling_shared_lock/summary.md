# Local RTX 2060 benchmark

| Workload | Rate | Median ms | p90 ms | p99 ms | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| serving 8 rings | 3839.30 req/s | 0.647 | 1.064 | 1.523 | PASS |
| serving 16 rings | 4102.69 req/s | 1.124 | 1.953 | 2.901 | FAIL |
| cold 8 rings | 1671.55 req/s | 1.078 | 1.196 | 1.801 | FAIL |
| cold 16 rings | 1711.36 req/s | 1.083 | 1.209 | 1.751 | PASS |
| eager decode | 21.12 tok/s | 44.907 | 52.788 | 69.806 | PASS |
| graph decode | 60.17 tok/s | 15.603 | 16.765 | 19.931 | PASS |
| nrem decode | 60.83 tok/s | 15.726 | 16.646 | 19.737 | PASS |

## VRAM bytes

| Workload | Start | End | Drift |
| --- | --- | --- | --- |
| serving/8 | {'allocated': 17220608, 'reserved': 48234496, 'device_used': 3175809024} | {'allocated': 17220608, 'reserved': 48234496, 'device_used': 3175809024} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| serving/16 | {'allocated': 25805824, 'reserved': 71303168, 'device_used': 3198877696} | {'allocated': 25805824, 'reserved': 71303168, 'device_used': 3198877696} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/8 | {'allocated': 8700928, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 8700928, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/16 | {'allocated': 8766464, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 8766464, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |

NREM: 0 deadline misses; 0 missing tokens; p99 change vs graph control -0.98%.

Serving is the existing real-slab projection stress workload, not full-model request throughput.
Decode intervals use CUDA events. Zero stalls means zero observed token gaps over the configured deadline,
not proof of literally zero synchronization or video frame drops. Inspect raw samples and NREM p99 change.
