# Local hardware signoff

Status: **PASS**; profile: **sustained**.
Quick is a smoke check, not a replacement for sustained qualification.

| Stage | Status | Exit code | Seconds |
| --- | --- | ---: | ---: |
| tests | PASS | 0 | 47.44 |
| streaming | PASS | 0 | 29.00 |
| local | PASS | 0 | 319.98 |

## Unittest discovery

total: 150, passed: 149, failures: 0, errors: 0, skipped: 1, expected_failures: 0, unexpected_successes: 0

## Streaming

| Mode | Client TTFT ms | Median ITL ms | tok/s |
| --- | ---: | ---: | ---: |
| batch | 540.662 | n/a | 29.592 |
| stream | 300.152 | 16.263 | 29.337 |

batch strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

stream strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

## Serving and cold admission

| Case | req/s | p50 ms | p90 ms | p99 ms | Drift bytes |
| --- | ---: | ---: | ---: | ---: | --- |
| serving/8 | 3648.501 | 0.685 | 1.116 | 2.484 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| serving/16 | 4071.129 | 1.159 | 2.055 | 3.337 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/8 | 1768.554 | 1.055 | 1.119 | 1.404 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/16 | 1784.255 | 1.062 | 1.154 | 1.475 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |

## Decode

| Mode | tok/s | p99 ms |
| --- | ---: | ---: |
| eager | 23.346 | 77.472 |
| graph | 64.678 | 16.235 |
| nrem | 64.524 | 16.060 |

## Evidence and limits

Per-run evidence: `C:\Users\adhvi\Documents\ChatGPT\moe2council\benchmarks\hardware_signoff_r3sswgyq`.
Unittest discovery only; skips are reported and pytest-only test functions are not executed.
Batch TTFT means complete-result visibility; batch per-token ITL is not observable.
Serving rates are slab-projection requests, not concurrent full-model requests.
Strict memory checks use raw post-close drift, never the post-GC diagnostic.
