# Local RTX 2060 benchmark

| Workload | Rate | Median ms | p90 ms | p99 ms | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| serving 8 rings | 3871.33 req/s | 0.659 | 1.079 | 1.471 | PASS |
| serving 16 rings | 4094.14 req/s | 1.060 | 1.847 | 2.386 | PASS |
| cold 8 rings | 1727.32 req/s | 1.072 | 1.159 | 1.540 | PASS |
| cold 16 rings | 1667.60 req/s | 1.090 | 1.315 | 1.975 | PASS |
| eager decode | 21.50 tok/s | 45.310 | 54.542 | 73.073 | PASS |
| graph decode | 64.36 tok/s | 14.864 | 15.514 | 18.043 | PASS |
| nrem decode | 65.03 tok/s | 14.853 | 15.237 | 17.963 | FAIL |

## VRAM bytes

| Workload | Start | End | Drift |
| --- | --- | --- | --- |
| serving/8 | {'allocated': 17220608, 'reserved': 48234496, 'device_used': 3175809024} | {'allocated': 17220608, 'reserved': 48234496, 'device_used': 3175809024} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| serving/16 | {'allocated': 25805824, 'reserved': 71303168, 'device_used': 3198877696} | {'allocated': 25805824, 'reserved': 71303168, 'device_used': 3198877696} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/8 | {'allocated': 8700928, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 8700928, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/16 | {'allocated': 8766464, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 8766464, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |

NREM: 1 deadline misses; 0 missing tokens; p99 change vs graph control -0.44%.

Serving is the existing real-slab projection stress workload, not full-model request throughput.
Decode intervals use CUDA events. Zero stalls means zero observed token gaps over the configured deadline,
not proof of literally zero synchronization or video frame drops. Inspect raw samples and NREM p99 change.
