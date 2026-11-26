# Local hardware signoff

Status: **PASS**; profile: **sustained**.
Quick is a smoke check, not a replacement for sustained qualification.

| Stage | Status | Exit code | Seconds |
| --- | --- | ---: | ---: |
| cpu_pytest | PASS | 0 | 69.20 |
| native_pytest | PASS | 0 | 170.38 |
| tests | PASS | 0 | 163.77 |
| streaming | PASS | 0 | 24.50 |
| local | PASS | 0 | 324.62 |
| real_intent | PASS | 0 | 19.74 |
| real_bundles | PASS | 0 | 19.52 |
| real_cli | PASS | 0 | 35.55 |
| real_http | PASS | 0 | 20.12 |
| real_sampling | PASS | 0 | 23.76 |
| real_text_intents | PASS | 0 | 18.75 |
| real_checkpoints | PASS | 0 | 129.87 |
| real_session_cache | PASS | 0 | 26.75 |
| real_int8 | PASS | 0 | 20.14 |
| real_structured | PASS | 0 | 36.87 |
| real_tools | PASS | 0 | 22.67 |
| real_lookup | PASS | 0 | 35.10 |
| real_feedback | PASS | 0 | 19.67 |
| cli_help | PASS | 0 | 9.53 |
| http_help | PASS | 0 | 3.98 |
| bundles | PASS | 0 | 66.75 |
| full_model | PASS | 0 | 70.69 |
| v3_runtime | PASS | 0 | 48.93 |
| v4_engine | PASS | 0 | 59.04 |

Prior native_pytest attempt: **FAIL**, exit 1; Earlier hardware_signoff_dv1x1e29 qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Compact metadata, hashes and failing metrics remain in JSON.

Prior native_pytest attempt: **FAIL**, exit 1; Earlier hardware_signoff_k2q45t5u qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Compact metadata, hashes and failing metrics remain in JSON.

Prior native_pytest attempt: **FAIL**, exit 1; Earlier hardware_signoff_k2q45t5u qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Compact metadata, hashes and failing metrics remain in JSON.

Prior tests attempt: **FAIL**, exit 1; Earlier hardware_signoff_dv1x1e29 qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Compact metadata, hashes and failing metrics remain in JSON.

Prior tests attempt: **FAIL**, exit 1; Earlier hardware_signoff_k2q45t5u qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Compact metadata, hashes and failing metrics remain in JSON.

Prior tests attempt: **FAIL**, exit 1; Earlier hardware_signoff_k2q45t5u qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Compact metadata, hashes and failing metrics remain in JSON.

Prior local attempt: **FAIL**, exit 1; Serving worst-window p99 stability failed: repeat the full sustained local configuration after cooldown, without changing code or gates. Compact metadata, hashes and failing metrics remain in JSON.

Prior local attempt: **FAIL**, exit 1; Complete cold worker retry after cooldown: worst-window p99/median exceeded 1.50. Preserve passing full serving and decode workers; no individual windows are selected or discarded. Compact metadata, hashes and failing metrics remain in JSON.

Prior local attempt: **FAIL**, exit 1; Earlier hardware_signoff_k2q45t5u qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Compact metadata, hashes and failing metrics remain in JSON.

Prior real_sampling attempt: **FAIL**, exit 1; Earlier hardware_signoff_dv1x1e29 qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Compact metadata, hashes and failing metrics remain in JSON.

Prior bundles attempt: **FAIL**, exit 1; Earlier hardware_signoff_k2q45t5u qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Compact metadata, hashes and failing metrics remain in JSON.

Prior v3_runtime attempt: **ERROR**, exit None; Earlier hardware_signoff_dv1x1e29 qualification, before the final source/fixture verification; failed evidence retained, superseded by the final successful stage. Compact metadata, hashes and failing metrics remain in JSON.

## Unittest discovery

total: 315, passed: 300, failures: 0, errors: 0, skipped: 15, expected_failures: 0, unexpected_successes: 0

## Streaming

| Mode | Client TTFT ms | Median ITL ms | tok/s |
| --- | ---: | ---: | ---: |
| batch | 272.639 | n/a | 58.677 |
| stream | 50.312 | 15.019 | 57.579 |

batch strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

stream strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

## Serving and cold admission

| Case | req/s | p50 ms | p90 ms | p99 ms | Drift bytes |
| --- | ---: | ---: | ---: | ---: | --- |
| serving/8 | 3979.267 | 0.694 | 1.159 | 1.321 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| serving/16 | 4168.404 | 1.163 | 1.998 | 2.407 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/8 | 2046.111 | 1.062 | 1.393 | 1.747 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/16 | 2126.982 | 1.439 | 2.138 | 2.640 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |

## Decode

| Mode | tok/s | p99 ms |
| --- | ---: | ---: |
| eager | 19.336 | 63.709 |
| graph | 62.466 | 19.930 |
| nrem | 64.051 | 15.969 |

cpu_pytest test counts: {'passed': 278, 'skipped': 109, 'successful': True}.

native_pytest test counts: {'passed': 372, 'skipped': 15, 'successful': True}.

real_intent test counts: {'passed': 1, 'successful': True}.

real_bundles test counts: {'passed': 1, 'successful': True}.

real_cli test counts: {'passed': 1, 'successful': True}.

real_http test counts: {'passed': 1, 'successful': True}.

real_sampling test counts: {'passed': 1, 'successful': True}.

real_text_intents test counts: {'passed': 1, 'successful': True}.

real_checkpoints test counts: {'passed': 1, 'successful': True}.

real_session_cache test counts: {'passed': 1, 'successful': True}.

real_int8 test counts: {'passed': 1, 'successful': True}.

real_structured test counts: {'passed': 1, 'successful': True}.

real_tools test counts: {'passed': 1, 'successful': True}.

real_lookup test counts: {'passed': 1, 'successful': True}.

real_feedback test counts: {'passed': 1, 'successful': True}.

## Live two-layer bundles

| Rank | Graph/NREM tok/s | Graph/NREM p99 ms |
| --- | ---: | ---: |
| 1 | 63.205 / 62.725 | 15.888 / 16.329 |
| 4 | 62.692 / 62.735 | 16.130 / 15.968 |
| 8 | 62.875 / 63.002 | 16.101 / 16.031 |

## Interleaved HTTP/SSE sessions

| Rank | Fresh/reused TTFT ms | Server token p50/p99 ms | Client chunk p99 ms | tok/s |
| --- | ---: | ---: | ---: | ---: |
| 4 | 102.112 / 112.912 | 16.152 / 40.186 | 96.556 | 56.618 |
| 8 | 86.253 / 110.256 | 16.275 / 78.820 | 145.851 | 54.549 |

Rank 4: drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; owned peak 5407872000 / 6442123264 bytes; device-used saturated: True.
Rank 4: drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; owned peak 5407872000 / 6442123264 bytes; device-used saturated: True.
Rank 8: drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; owned peak 5395289088 / 6442123264 bytes; device-used saturated: True.
Rank 8: drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; owned peak 5395289088 / 6442123264 bytes; device-used saturated: True.

# v3 runtime qualification

Status: **PASS**; model: `Qwen/Qwen2.5-1.5B-Instruct`.

| Decode | End-to-end tok/s | Steady tok/s | p99 ITL ms |
| --- | ---: | ---: | ---: |
| greedy | 58.795 | 60.831 | 17.432 |
| sampled | 55.771 | 58.144 | 18.978 |

Warmed-slot TTFT ms: {'fresh': 109.74319999513682, 'prefix_hit': 62.29899999743793, 'reused': 63.16659998265095}.
Mean offload / reload ms: 4.118 / 5.818; swap latency ms: {'p50': 13.392200009548105, 'p90': 19.920010003261268, 'p95': 20.242354995571077, 'p99': 21.96132999670226, 'max': 22.46249999734573}.
Checkpoint ms: {'save_ms': 15.380199998617172, 'load_ms': 41.938250011298805, 'round_trip_ms': 56.602600030601025}.
GPU slots: 1; host arena: 268435456 / 268435456 bytes.
Tracked owned GPU peak: 5435134976 / 6442123264 bytes.
Raw teardown drift: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

Sampling: temperature 0.7, top_p 0.9, top_k 40, seed 17. Public-generator token arrival times include sampling and host polling.
TTFT compares fresh split-prefix prefill, exact 256-token shared-prefix restore, and retained-session deltas with the same warmed GPU slot. Model loading and cold graph capture are excluded from that comparison.
Swap timing includes host scratch preservation, outgoing offload, GPU scrubbing and incoming restore; full KV/context bits and independent actual graph logits are checked outside timing.
Primary drift uses raw allocated/reserved/device-used immediately after operations and close. Model, native allocator, GPU slot, graph and bounded host arena remain the common resident workspace; no empty_cache or post-GC substitution.
The owned GPU budget is peak Torch reserved plus native pool. WDDM device-used saturation cannot exclude paging.


# v4 engine qualification

Status: **PASS**; profile: **sustained**.

```json
{
  "swap_ms": {
    "fp16": 8.32214999536518,
    "int8": 1.9259000109741464
  },
  "frame_ratio": 1.7742997448629667,
  "arena_ratio": 2.0,
  "structured_tok_s": {
    "raw": 59.43868922727027,
    "schema": 52.58342302240066
  },
  "structured_overhead_pct": 11.533340142575742,
  "schema_validity": 1.0,
  "lookup_tok_s": {
    "standard": 59.379623299712414,
    "lookup": 181.45241694526985
  },
  "lookup_speedup": 3.055802763001844,
  "acceptance_rate": 1.0,
  "tokens_per_step": 3.3684210526315788,
  "feedback_ms": 5.597049981588498,
  "rollback_ms": 1.9010500109288841
}
```

Owned peak: 5435134976 / 6442123264 bytes; GPU KV slots: 1.
Raw teardown drift: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

Timings include public-generator CPU work and token delivery, excluding warmed graph setup/model loading. Structured lengths may differ; rates and steady decode rates are retained per trial. Lookup prompts deliberately contain repeated text/source; these rates are not a general-generation speedup. Feedback uses bounded CPU embedding regression, not language-model backpropagation or a quality guarantee. The model, allocator, graph, one KV slot and bounded host arena remain the common resident workspace. No empty_cache or post-GC correction is used. Full logits are checked in memory; compact SHA-256 proofs avoid embedding megabytes of vectors.


## Evidence and limits

Per-run evidence: `C:\Users\adhvi\Documents\ChatGPT\moe2council\benchmarks\hardware_signoff_t89omsf7`.
CPU pytest, native pytest/unittest, and isolated real-weight tests are included; skips are reported.
WDDM device-used saturation cannot exclude paging; full-model owned peak budgets are reported separately.
Batch TTFT means complete-result visibility; batch per-token ITL is not observable.
Serving rates are slab-projection requests, not concurrent full-model requests.
Strict memory checks use raw post-close drift, never the post-GC diagnostic.
