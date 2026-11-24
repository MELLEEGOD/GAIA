# Local RTX 2060 benchmark

| Workload | Rate | Median ms | p90 ms | p99 ms | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| serving 8 rings | 3924.81 req/s | 0.678 | 1.058 | 1.416 | PASS |
| serving 16 rings | 4160.14 req/s | 1.094 | 1.869 | 2.362 | PASS |
| cold 8 rings | 1721.86 req/s | 1.072 | 1.160 | 1.621 | PASS |
| cold 16 rings | 1766.96 req/s | 1.075 | 1.167 | 1.567 | PASS |
| eager decode | 22.67 tok/s | 43.465 | 46.820 | 55.206 | PASS |
| graph decode | 63.49 tok/s | 15.046 | 16.076 | 17.070 | PASS |
| nrem decode | 63.91 tok/s | 14.959 | 15.764 | 16.498 | PASS |

## VRAM bytes

| Workload | Start | End | Drift |
| --- | --- | --- | --- |
| serving/8 | {'allocated': 17220608, 'reserved': 48234496, 'device_used': 3175809024} | {'allocated': 17220608, 'reserved': 48234496, 'device_used': 3175809024} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| serving/16 | {'allocated': 25805824, 'reserved': 71303168, 'device_used': 3198877696} | {'allocated': 25805824, 'reserved': 71303168, 'device_used': 3198877696} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/8 | {'allocated': 8700928, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 8700928, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/16 | {'allocated': 8766464, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 8766464, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |

NREM: 0 deadline misses; 0 missing tokens; p99 change vs graph control -3.35%.

Serving is the existing real-slab projection stress workload, not full-model request throughput.
Decode intervals use CUDA events. Zero stalls means zero observed token gaps over the configured deadline,
not proof of literally zero synchronization or video frame drops. Inspect raw samples and NREM p99 change.
