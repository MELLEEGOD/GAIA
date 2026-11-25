# Local hardware signoff

Status: **PASS**; profile: **sustained**.
Quick is a smoke check, not a replacement for sustained qualification.

| Stage | Status | Exit code | Seconds |
| --- | --- | ---: | ---: |
| tests | PASS | 0 | 79.36 |
| streaming | PASS | 0 | 31.10 |
| local | PASS | 0 | 323.20 |

## Unittest discovery

total: 166, passed: 165, failures: 0, errors: 0, skipped: 1, expected_failures: 0, unexpected_successes: 0

## Streaming

| Mode | Client TTFT ms | Median ITL ms | tok/s |
| --- | ---: | ---: | ---: |
| batch | 526.041 | n/a | 30.414 |
| stream | 297.309 | 14.881 | 30.666 |

batch strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

stream strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

## Serving and cold admission

| Case | req/s | p50 ms | p90 ms | p99 ms | Drift bytes |
| --- | ---: | ---: | ---: | ---: | --- |
| serving/8 | 4031.547 | 0.646 | 0.997 | 1.100 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| serving/16 | 4267.250 | 1.053 | 1.770 | 1.985 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/8 | 1687.755 | 1.112 | 1.160 | 1.269 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/16 | 1721.770 | 1.104 | 1.172 | 1.451 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |

## Decode

| Mode | tok/s | p99 ms |
| --- | ---: | ---: |
| eager | 19.312 | 66.038 |
| graph | 64.496 | 23.660 |
| nrem | 64.522 | 15.305 |

## Evidence and limits

Per-run evidence: `C:\Users\adhvi\Documents\ChatGPT\moe2council\benchmarks\hardware_signoff_a8730g5u`.
Unittest discovery only; skips are reported and pytest-only test functions are not executed.
Batch TTFT means complete-result visibility; batch per-token ITL is not observable.
Serving rates are slab-projection requests, not concurrent full-model requests.
Strict memory checks use raw post-close drift, never the post-GC diagnostic.
