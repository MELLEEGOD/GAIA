# Local hardware signoff

Status: **PASS**; profile: **sustained**.
Quick is a smoke check, not a replacement for sustained qualification.

| Stage | Status | Exit code | Seconds |
| --- | --- | ---: | ---: |
| cpu_pytest | PASS | 0 | 30.63 |
| native_pytest | PASS | 0 | 78.34 |
| tests | PASS | 0 | 76.47 |
| streaming | PASS | 0 | 34.83 |
| local | PASS | 0 | 332.90 |
| real_intent | PASS | 0 | 23.94 |
| real_bundles | PASS | 0 | 19.82 |
| real_cli | PASS | 0 | 45.78 |
| real_http | PASS | 0 | 27.40 |
| cli_help | PASS | 0 | 10.40 |
| http_help | PASS | 0 | 3.81 |
| bundles | PASS | 0 | 71.15 |
| full_model | PASS | 0 | 113.04 |
| cpu_cli_smoke | PASS | 0 | 23.82 |

Prior local attempt: **FAIL**, exit 1; Eight-ring cold p99 instability (half-to-half 1.485; worst/median 1.772); all raw memory drift counters were zero. Entire local stage repeated with unchanged code, settings and gates. Raw data remain embedded in JSON.

## Unittest discovery

total: 194, passed: 189, failures: 0, errors: 0, skipped: 5, expected_failures: 0, unexpected_successes: 0

## Streaming

| Mode | Client TTFT ms | Median ITL ms | tok/s |
| --- | ---: | ---: | ---: |
| batch | 791.946 | n/a | 20.202 |
| stream | 555.469 | 15.817 | 20.188 |

batch strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

stream strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

## Serving and cold admission

| Case | req/s | p50 ms | p90 ms | p99 ms | Drift bytes |
| --- | ---: | ---: | ---: | ---: | --- |
| serving/8 | 3682.457 | 0.685 | 1.099 | 2.169 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| serving/16 | 3844.876 | 0.997 | 1.823 | 3.252 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/8 | 1861.368 | 1.024 | 1.503 | 2.518 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/16 | 2047.266 | 1.325 | 1.897 | 3.342 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |

## Decode

| Mode | tok/s | p99 ms |
| --- | ---: | ---: |
| eager | 17.207 | 75.602 |
| graph | 59.519 | 19.383 |
| nrem | 59.863 | 17.648 |

## Original-decoder control

Original generation_kernel.py from 590af28, loaded in an isolated process with the current native backend and identical 64-token/four-trial decode harness. This isolates decoder behavior; it is not an original-native-backend benchmark. Trial-range overlap is a noise check, not proof of equal population means.

graph: 59.481 end-to-end tok/s; 62.189 steady tok/s; p99 19.411 ms.
nrem: 59.551 end-to-end tok/s; 62.415 steady tok/s; p99 21.076 ms.

cpu_pytest test counts: {'passed': 200, 'skipped': 66, 'successful': True}.

native_pytest test counts: {'passed': 261, 'skipped': 5, 'successful': True}.

real_intent test counts: {'passed': 1, 'successful': True}.

real_bundles test counts: {'passed': 1, 'successful': True}.

real_cli test counts: {'passed': 1, 'successful': True}.

real_http test counts: {'passed': 1, 'successful': True}.

## Live two-layer bundles

| Rank | Graph/NREM tok/s | Graph/NREM p99 ms |
| --- | ---: | ---: |
| 1 | 63.010 / 60.900 | 15.980 / 18.438 |
| 4 | 61.224 / 60.740 | 18.323 / 18.681 |
| 8 | 59.778 / 59.512 | 17.178 / 17.228 |

## Interleaved HTTP/SSE sessions

| Rank | Fresh/reused TTFT ms | Server token p50/p99 ms | Client chunk p99 ms | tok/s |
| --- | ---: | ---: | ---: | ---: |
| 4 | 711.447 / 149.339 | 39.478 / 57.976 | 218.529 | 30.194 |
| 8 | 661.275 / 136.025 | 36.961 / 90.854 | 240.811 | 30.089 |

Rank 4: drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; owned peak 5535798272 / 6442123264 bytes; device-used saturated: True.
Rank 4: drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; owned peak 5535798272 / 6442123264 bytes; device-used saturated: True.
Rank 8: drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; owned peak 5535798272 / 6442123264 bytes; device-used saturated: True.
Rank 8: drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; owned peak 5535798272 / 6442123264 bytes; device-used saturated: True.

## Evidence and limits

Per-run evidence: `C:\Users\adhvi\Documents\ChatGPT\moe2council\benchmarks\hardware_signoff_wrchplk4`.
CPU pytest, native pytest/unittest, and isolated real-weight tests are included; skips are reported.
WDDM device-used saturation cannot exclude paging; full-model owned peak budgets are reported separately.
Batch TTFT means complete-result visibility; batch per-token ITL is not observable.
Serving rates are slab-projection requests, not concurrent full-model requests.
Strict memory checks use raw post-close drift, never the post-GC diagnostic.
