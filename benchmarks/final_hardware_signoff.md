# Local hardware signoff

Status: **PASS**; profile: **quick_smoke**.
Quick is a smoke check, not a replacement for sustained qualification.

| Stage | Status | Exit code | Seconds |
| --- | --- | ---: | ---: |
| tests | PASS | 0 | 84.25 |
| streaming | PASS | 0 | 27.72 |
| local | PASS | 0 | 79.93 |

## Unittest discovery

total: 165, passed: 164, failures: 0, errors: 0, skipped: 1, expected_failures: 0, unexpected_successes: 0

## Streaming

| Mode | Client TTFT ms | Median ITL ms | tok/s |
| --- | ---: | ---: | ---: |
| batch | 413.176 | n/a | 19.364 |
| stream | 304.765 | 15.813 | 19.194 |

batch strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

stream strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

## Serving and cold admission

| Case | req/s | p50 ms | p90 ms | p99 ms | Drift bytes |
| --- | ---: | ---: | ---: | ---: | --- |
| serving/8 | 3853.462 | 0.688 | 1.065 | 1.508 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| serving/16 | 4101.371 | 1.117 | 1.915 | 2.436 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/8 | 1607.778 | 1.106 | 1.248 | 1.945 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/16 | 1699.807 | 1.091 | 1.190 | 1.908 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |

## Decode

| Mode | tok/s | p99 ms |
| --- | ---: | ---: |
| eager | 19.254 | 67.361 |
| graph | 62.550 | 17.988 |
| nrem | 62.437 | 16.606 |

## Evidence and limits

Per-run evidence: `C:\Users\adhvi\Documents\ChatGPT\moe2council\benchmarks\hardware_signoff_e18ngbbd`.
Unittest discovery only; skips are reported and pytest-only test functions are not executed.
Batch TTFT means complete-result visibility; batch per-token ITL is not observable.
Serving rates are slab-projection requests, not concurrent full-model requests.
Strict memory checks use raw post-close drift, never the post-GC diagnostic.
