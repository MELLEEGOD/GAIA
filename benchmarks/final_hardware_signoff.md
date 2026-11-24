# Local hardware signoff

Status: **FAIL**; profile: **quick_smoke**.
Quick is a smoke check, not a replacement for sustained qualification.

| Stage | Status | Exit code | Seconds |
| --- | --- | ---: | ---: |
| tests | PASS | 0 | 46.20 |
| streaming | PASS | 0 | 26.57 |
| local | FAIL | 1 | 75.70 |

## Unittest discovery

total: 145, passed: 144, failures: 0, errors: 0, skipped: 1, expected_failures: 0, unexpected_successes: 0

## Streaming

| Mode | Client TTFT ms | Median ITL ms | tok/s |
| --- | ---: | ---: | ---: |
| batch | 408.497 | n/a | 19.588 |
| stream | 291.147 | 15.902 | 19.934 |

batch strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

stream strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

## Serving and cold admission

| Case | req/s | p50 ms | p90 ms | p99 ms | Drift bytes |
| --- | ---: | ---: | ---: | ---: | --- |
| serving/8 | 4039.464 | 0.680 | 1.076 | 1.142 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| serving/16 | 4193.445 | 1.153 | 1.983 | 2.673 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/8 | 1622.085 | 1.079 | 1.398 | 2.087 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/16 | 1669.419 | 1.081 | 1.227 | 2.455 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |

## Decode

| Mode | tok/s | p99 ms |
| --- | ---: | ---: |
| eager | 21.202 | 60.065 |
| graph | 60.905 | 17.480 |
| nrem | 61.433 | 16.737 |

## Evidence and limits

Per-run evidence: `C:\Users\adhvi\Documents\ChatGPT\moe2council\benchmarks\hardware_signoff_f0kq57gr`.
Unittest discovery only; skips are reported and pytest-only test functions are not executed.
Batch TTFT means complete-result visibility; batch per-token ITL is not observable.
Serving rates are slab-projection requests, not concurrent full-model requests.
Strict memory checks use raw post-close drift, never the post-GC diagnostic.

- local/serving: FAIL; benchmark criteria failed; log `C:\Users\adhvi\Documents\ChatGPT\moe2council\benchmarks\hardware_signoff_f0kq57gr\local\serving.log`.