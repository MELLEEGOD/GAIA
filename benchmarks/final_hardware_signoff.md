# Local hardware signoff

Status: **PASS**; profile: **quick_smoke**.
Quick is a smoke check, not a replacement for sustained qualification.

| Stage | Status | Exit code | Seconds |
| --- | --- | ---: | ---: |
| tests | PASS | 0 | 83.29 |
| streaming | PASS | 0 | 28.25 |
| local | PASS | 0 | 78.38 |

## Unittest discovery

total: 161, passed: 160, failures: 0, errors: 0, skipped: 1, expected_failures: 0, unexpected_successes: 0

## Streaming

| Mode | Client TTFT ms | Median ITL ms | tok/s |
| --- | ---: | ---: | ---: |
| batch | 451.344 | n/a | 17.859 |
| stream | 303.011 | 15.509 | 19.448 |

batch strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

stream strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

## Serving and cold admission

| Case | req/s | p50 ms | p90 ms | p99 ms | Drift bytes |
| --- | ---: | ---: | ---: | ---: | --- |
| serving/8 | 3860.955 | 0.716 | 1.084 | 1.666 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| serving/16 | 4071.963 | 1.129 | 1.959 | 2.736 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/8 | 1662.903 | 1.099 | 1.196 | 1.736 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/16 | 1611.283 | 1.114 | 1.443 | 2.129 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |

## Decode

| Mode | tok/s | p99 ms |
| --- | ---: | ---: |
| eager | 19.598 | 77.316 |
| graph | 62.324 | 17.242 |
| nrem | 62.582 | 17.038 |

## Evidence and limits

Per-run evidence: `C:\Users\adhvi\Documents\ChatGPT\moe2council\benchmarks\hardware_signoff_heipympw`.
Unittest discovery only; skips are reported and pytest-only test functions are not executed.
Batch TTFT means complete-result visibility; batch per-token ITL is not observable.
Serving rates are slab-projection requests, not concurrent full-model requests.
Strict memory checks use raw post-close drift, never the post-GC diagnostic.
