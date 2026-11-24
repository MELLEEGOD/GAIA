# Local RTX 2060 benchmark

| Workload | Rate | Median ms | p90 ms | p99 ms | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| serving 8 rings | 1304.33 req/s | 0.636 | 0.970 | 1.105 | FAIL |
| serving 16 rings | 4246.73 req/s | 1.062 | 1.761 | 1.986 | PASS |
| cold 8 rings | 1757.37 req/s | 1.068 | 1.122 | 1.245 | PASS |
| cold 16 rings | 1802.45 req/s | 1.063 | 1.120 | 1.394 | PASS |
| eager decode | 21.68 tok/s | 43.035 | 52.830 | 56.401 | PASS |
| graph decode | 59.68 tok/s | 14.703 | 14.994 | 15.336 | PASS |
| nrem decode | 59.87 tok/s | 14.684 | 14.961 | 15.543 | PASS |

## VRAM bytes

| Workload | Start | End | Drift |
| --- | --- | --- | --- |
| serving/8 | {'allocated': 17220608, 'reserved': 48234496, 'device_used': 3175809024} | {'allocated': 17220608, 'reserved': 48234496, 'device_used': 5219319808} | {'allocated': 0, 'reserved': 0, 'device_used': 2043510784} |
| serving/16 | {'allocated': 25805824, 'reserved': 71303168, 'device_used': 3198877696} | {'allocated': 25805824, 'reserved': 71303168, 'device_used': 3198877696} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/8 | {'allocated': 8700928, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 8700928, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/16 | {'allocated': 8766464, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 8766464, 'reserved': 25165824, 'device_used': 3144351744} | {'allocated': 0, 'reserved': 0, 'device_used': 0} |

NREM: 0 deadline misses; 0 missing tokens; p99 change vs graph control +1.35%.

Serving is the existing real-slab projection stress workload, not full-model request throughput.
Decode intervals use CUDA events. Zero stalls means zero observed token gaps over the configured deadline,
not proof of literally zero synchronization or video frame drops. Inspect raw samples and NREM p99 change.
