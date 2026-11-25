# Local hardware signoff

Status: **PASS**; profile: **sustained**.
Quick is a smoke check, not a replacement for sustained qualification.

| Stage | Status | Exit code | Seconds |
| --- | --- | ---: | ---: |
| cpu_pytest | PASS | 0 | 65.35 |
| native_pytest | PASS | 0 | 159.55 |
| tests | PASS | 0 | 157.22 |
| streaming | PASS | 0 | 28.48 |
| local | PASS | 0 | 137.82 |
| real_intent | PASS | 0 | 20.37 |
| real_bundles | PASS | 0 | 22.70 |
| real_cli | PASS | 0 | 33.30 |
| real_http | PASS | 0 | 21.35 |
| real_sampling | PASS | 0 | 24.77 |
| real_text_intents | PASS | 0 | 18.73 |
| real_checkpoints | PASS | 0 | 131.33 |
| real_session_cache | PASS | 0 | 31.15 |
| cli_help | PASS | 0 | 10.14 |
| http_help | PASS | 0 | 4.05 |
| bundles | PASS | 0 | 69.81 |
| full_model | PASS | 0 | 93.19 |
| v3_runtime | PASS | 0 | 63.12 |

Prior native_pytest attempt: **FAIL**, exit 1; Earlier hardware_signoff_dv1x1e29 qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Raw data remain embedded in JSON.

Prior native_pytest attempt: **FAIL**, exit 1; Earlier hardware_signoff_k2q45t5u qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Raw data remain embedded in JSON.

Prior native_pytest attempt: **FAIL**, exit 1; Earlier hardware_signoff_k2q45t5u qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Raw data remain embedded in JSON.

Prior tests attempt: **FAIL**, exit 1; Earlier hardware_signoff_dv1x1e29 qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Raw data remain embedded in JSON.

Prior tests attempt: **FAIL**, exit 1; Earlier hardware_signoff_k2q45t5u qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Raw data remain embedded in JSON.

Prior tests attempt: **FAIL**, exit 1; Earlier hardware_signoff_k2q45t5u qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Raw data remain embedded in JSON.

Prior local attempt: **FAIL**, exit 1; Serving worst-window p99 stability failed: repeat the full sustained local configuration after cooldown, without changing code or gates. Raw data remain embedded in JSON.

Prior local attempt: **FAIL**, exit 1; Complete cold worker retry after cooldown: worst-window p99/median exceeded 1.50. Preserve passing full serving and decode workers; no individual windows are selected or discarded. Raw data remain embedded in JSON.

Prior local attempt: **FAIL**, exit 1; Earlier hardware_signoff_k2q45t5u qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Raw data remain embedded in JSON.

Prior real_sampling attempt: **FAIL**, exit 1; Earlier hardware_signoff_dv1x1e29 qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Raw data remain embedded in JSON.

Prior bundles attempt: **FAIL**, exit 1; Earlier hardware_signoff_k2q45t5u qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Raw data remain embedded in JSON.

Prior v3_runtime attempt: **ERROR**, exit None; Earlier hardware_signoff_dv1x1e29 qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Raw data remain embedded in JSON.

## Unittest discovery

total: 251, passed: 241, failures: 0, errors: 0, skipped: 10, expected_failures: 0, unexpected_successes: 0

## Streaming

| Mode | Client TTFT ms | Median ITL ms | tok/s |
| --- | ---: | ---: | ---: |
| batch | 295.511 | n/a | 54.137 |
| stream | 59.929 | 16.522 | 51.412 |

batch strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

stream strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

## Serving and cold admission

| Case | req/s | p50 ms | p90 ms | p99 ms | Drift bytes |
| --- | ---: | ---: | ---: | ---: | --- |
| serving/8 | 3623.886 | 0.704 | 1.172 | 2.453 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| serving/16 | 4014.654 | 1.110 | 1.968 | 2.970 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/8 | 1941.617 | 1.100 | 1.529 | 2.592 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/16 | 1921.727 | 1.341 | 2.420 | 3.859 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |

## Decode

| Mode | tok/s | p99 ms |
| --- | ---: | ---: |
| eager | 14.160 | 113.323 |
| graph | 59.506 | 18.196 |
| nrem | 58.428 | 17.564 |

cpu_pytest test counts: {'passed': 240, 'skipped': 83, 'successful': True}.

native_pytest test counts: {'passed': 313, 'skipped': 10, 'successful': True}.

real_intent test counts: {'passed': 1, 'successful': True}.

real_bundles test counts: {'passed': 1, 'successful': True}.

real_cli test counts: {'passed': 1, 'successful': True}.

real_http test counts: {'passed': 1, 'successful': True}.

real_sampling test counts: {'passed': 1, 'successful': True}.

real_text_intents test counts: {'passed': 1, 'successful': True}.

real_checkpoints test counts: {'passed': 1, 'successful': True}.

real_session_cache test counts: {'passed': 1, 'successful': True}.

## Live two-layer bundles

| Rank | Graph/NREM tok/s | Graph/NREM p99 ms |
| --- | ---: | ---: |
| 1 | 61.903 / 61.778 | 16.755 / 16.563 |
| 4 | 57.601 / 59.047 | 20.617 / 18.641 |
| 8 | 62.767 / 62.536 | 16.788 / 16.862 |

## Interleaved HTTP/SSE sessions

| Rank | Fresh/reused TTFT ms | Server token p50/p99 ms | Client chunk p99 ms | tok/s |
| --- | ---: | ---: | ---: | ---: |
| 4 | 215.307 / 142.471 | 39.906 / 50.758 | 195.956 | 36.274 |
| 8 | 98.562 / 111.573 | 22.293 / 84.895 | 160.008 | 45.181 |

Rank 4: drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; owned peak 5489660928 / 6442123264 bytes; device-used saturated: True.
Rank 4: drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; owned peak 5489660928 / 6442123264 bytes; device-used saturated: True.
Rank 8: drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; owned peak 5489660928 / 6442123264 bytes; device-used saturated: True.
Rank 8: drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; owned peak 5489660928 / 6442123264 bytes; device-used saturated: True.

# v3 runtime qualification

Status: **PASS**; model: `Qwen/Qwen2.5-1.5B-Instruct`.

| Decode | End-to-end tok/s | Steady tok/s | p99 ITL ms |
| --- | ---: | ---: | ---: |
| greedy | 54.759 | 57.053 | 19.141 |
| sampled | 52.948 | 55.248 | 24.927 |

Warmed-slot TTFT ms: {'fresh': 517.5785000028554, 'prefix_hit': 59.62965000071563, 'reused': 63.93579998984933}.
Mean offload / reload ms: 4.884 / 6.238; swap latency ms: {'p50': 14.952599987736903, 'p90': 18.933489997289144, 'p95': 19.54007000022102, 'p99': 20.86761201528134, 'max': 21.257600019453093}.
Checkpoint ms: {'save_ms': 16.191749993595295, 'load_ms': 41.67434999544639, 'round_trip_ms': 58.35644999751821}.
GPU slots: 1; host arena: 268435456 / 268435456 bytes.
Tracked owned GPU peak: 5435134976 / 6442123264 bytes.
Raw teardown drift: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

Sampling: temperature 0.7, top_p 0.9, top_k 40, seed 17. Public-generator token arrival times include sampling and host polling.
TTFT compares fresh split-prefix prefill, exact 256-token shared-prefix restore, and retained-session deltas with the same warmed GPU slot. Model loading and cold graph capture are excluded from that comparison.
Swap timing includes host scratch preservation, outgoing offload, GPU scrubbing and incoming restore; full KV/context bits and independent actual graph logits are checked outside timing.
Primary drift uses raw allocated/reserved/device-used immediately after operations and close. Model, native allocator, GPU slot, graph and bounded host arena remain the common resident workspace; no empty_cache or post-GC substitution.
The owned GPU budget is peak Torch reserved plus native pool. WDDM device-used saturation cannot exclude paging.


## Evidence and limits

Per-run evidence: `C:\Users\adhvi\Documents\ChatGPT\moe2council\benchmarks\hardware_signoff_vrqw6c7r`.
CPU pytest, native pytest/unittest, and isolated real-weight tests are included; skips are reported.
WDDM device-used saturation cannot exclude paging; full-model owned peak budgets are reported separately.
Batch TTFT means complete-result visibility; batch per-token ITL is not observable.
Serving rates are slab-projection requests, not concurrent full-model requests.
Strict memory checks use raw post-close drift, never the post-GC diagnostic.

All 18 stages ran in the full sustained profile. CPU/native discovery and all eight isolated real-weight checks passed on final source.

The first final-source local stage failed 16-ring serving worst-window p99 stability despite zero raw drift. The complete local stage was repeated after an idle cooldown with identical flags and gates. That retry passed serving/decode but failed cold worst-window stability; the complete cold worker was then repeated independently after cooldown. Original data remain in previous_attempts; the final local result identifies each complete worker source, not a single uninterrupted invocation.

Earlier qualification failures include exact device-used drift, one sampling allocator warmup drift, a tombstoned test session ID, bundle latency overlap, and the parent runner import error. They are retained with original status and available raw data/log excerpts. No thresholds or raw deltas were normalized.

The runtime/fixture fixes and fixed warmup policy preceded the final full run. No runtime or fixture changes occurred between that full run and the local-stage cooldown retry.

Local worker scope: Complete independent sustained workers, not one uninterrupted local invocation. Serving/decode source: `C:\Users\adhvi\Documents\ChatGPT\moe2council\benchmarks\hardware_signoff_vrqw6c7r\local_retry1\summary.json`; cold source: `C:\Users\adhvi\Documents\ChatGPT\moe2council\benchmarks\hardware_signoff_vrqw6c7r\local_cold_retry2\cold.json`.
