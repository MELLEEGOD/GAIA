# Local RTX 2060 benchmark

| Workload | Rate | Median ms | p90 ms | p99 ms | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| serving 8 rings | 3890.96 req/s | 0.635 | 1.004 | 1.367 | FAIL |
| serving 16 rings | 4158.04 req/s | 1.055 | 1.875 | 2.256 | PASS |
| cold 8 rings | 1454.77 req/s | 1.079 | 1.241 | 2.279 | FAIL |
| cold 16 rings | 1666.33 req/s | 1.100 | 1.287 | 1.933 | PASS |
| eager decode | 18.18 tok/s | 50.780 | 68.323 | 96.247 | PASS |
| graph decode | 61.91 tok/s | 15.446 | 16.026 | 17.498 | PASS |
| nrem decode | 62.88 tok/s | 15.369 | 15.726 | 16.066 | PASS |

## VRAM bytes

| Workload | Start | End | Drift |
| --- | --- | --- | --- |
| serving/8 | {'allocated': 17220608, 'reserved': 48234496, 'device_used': 3175809024} | {'allocated': 17220608, 'reserved': 48234496, 'device_used': 3175809024} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| serving/16 | {'allocated': 25805824, 'reserved': 71303168, 'device_used': 3198877696} | {'allocated': 25805824, 'reserved': 71303168, 'device_used': 3198877696} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/8 | {'allocated': 8700928, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 8700928, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/16 | {'allocated': 8766464, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 8766464, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |

NREM: 0 deadline misses; 0 missing tokens; p99 change vs graph control -8.18%.

Serving is the existing real-slab projection stress workload, not full-model request throughput.
Decode intervals use CUDA events. Zero stalls means zero observed token gaps over the configured deadline,
not proof of literally zero synchronization or video frame drops. Inspect raw samples and NREM p99 change.
