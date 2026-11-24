# Local hardware signoff

Status: **PASS**; profile: **quick_smoke**.
Quick is a smoke check, not a replacement for sustained qualification.

| Stage | Status | Exit code | Seconds |
| --- | --- | ---: | ---: |
| tests | PASS | 0 | 93.89 |
| streaming | PASS | 0 | 33.36 |
| local | PASS | 0 | 80.06 |

## Unittest discovery

total: 153, passed: 152, failures: 0, errors: 0, skipped: 1, expected_failures: 0, unexpected_successes: 0

## Streaming

| Mode | Client TTFT ms | Median ITL ms | tok/s |
| --- | ---: | ---: | ---: |
| batch | 509.558 | n/a | 16.247 |
| stream | 351.252 | 15.682 | 17.398 |

batch strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

stream strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

## Serving and cold admission

| Case | req/s | p50 ms | p90 ms | p99 ms | Drift bytes |
| --- | ---: | ---: | ---: | ---: | --- |
| serving/8 | 3878.412 | 0.703 | 1.081 | 1.512 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| serving/16 | 4117.801 | 1.145 | 1.925 | 2.460 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/8 | 1545.483 | 1.129 | 1.412 | 2.156 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/16 | 1679.957 | 1.091 | 1.347 | 1.938 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |

## Decode

| Mode | tok/s | p99 ms |
| --- | ---: | ---: |
| eager | 18.889 | 77.719 |
| graph | 60.858 | 20.464 |
| nrem | 62.527 | 17.049 |

## Evidence and limits

Per-run evidence: `C:\Users\adhvi\Documents\ChatGPT\moe2council\benchmarks\hardware_signoff_i1iop1d1`.
Unittest discovery only; skips are reported and pytest-only test functions are not executed.
Batch TTFT means complete-result visibility; batch per-token ITL is not observable.
Serving rates are slab-projection requests, not concurrent full-model requests.
Strict memory checks use raw post-close drift, never the post-GC diagnostic.
