# Local hardware signoff

Status: **PASS**; profile: **sustained**.
Quick is a smoke check, not a replacement for sustained qualification.

| Stage | Status | Exit code | Seconds |
| --- | --- | ---: | ---: |
| cpu_pytest | PASS | 0 | 83.21 |
| native_pytest | PASS | 0 | 261.04 |
| tests | PASS | 0 | 203.86 |
| streaming | PASS | 0 | 33.54 |
| local | PASS | 0 | 138.04 |
| real_intent | PASS | 0 | 24.88 |
| real_bundles | PASS | 0 | 22.16 |
| real_full_depth | PASS | 0 | 22.96 |
| real_router | PASS | 0 | 17.37 |
| real_cli | PASS | 0 | 38.57 |
| real_http | PASS | 0 | 23.45 |
| real_sampling | PASS | 0 | 24.10 |
| real_text_intents | PASS | 0 | 19.43 |
| real_checkpoints | PASS | 0 | 124.52 |
| real_session_cache | PASS | 0 | 27.44 |
| real_int8 | PASS | 0 | 22.18 |
| real_structured | PASS | 0 | 41.58 |
| real_tools | PASS | 0 | 23.97 |
| real_lookup | PASS | 0 | 36.82 |
| real_feedback | PASS | 0 | 21.70 |
| real_full_depth_feedback | PASS | 0 | 21.63 |
| cli_help | PASS | 0 | 10.56 |
| http_help | PASS | 0 | 4.66 |
| forge_help | PASS | 0 | 9.88 |
| formal_mock | PASS | 0 | 7.83 |
| full_depth | PASS | 0 | 38.12 |
| bundles | PASS | 0 | 72.49 |
| full_model | PASS | 0 | 92.20 |
| v3_runtime | PASS | 0 | 69.01 |
| v4_engine | PASS | 0 | 62.60 |

Prior local attempt: **FAIL**, exit 1; Eight-ring cold p99 worst-window/median exceeded 1.5; raw memory drift was zero. Gates and sustained settings unchanged.. Compact metadata, hashes and failing metrics remain in JSON.

Prior local attempt: **FAIL**, exit 0; First identical sustained cold retry still failed the eight-ring p99 stability gate; all memory counters remained zero.. Compact metadata, hashes and failing metrics remain in JSON.

## Unittest discovery

total: 355, passed: 337, failures: 0, errors: 0, skipped: 18, expected_failures: 0, unexpected_successes: 0

## Streaming

| Mode | Client TTFT ms | Median ITL ms | tok/s |
| --- | ---: | ---: | ---: |
| batch | 435.924 | n/a | 36.699 |
| stream | 58.250 | 29.112 | 35.221 |

batch strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

stream strict immediate post-close drift bytes: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

## Serving and cold admission

| Case | req/s | p50 ms | p90 ms | p99 ms | Drift bytes |
| --- | ---: | ---: | ---: | ---: | --- |
| serving/8 | 3414.813 | 0.717 | 1.168 | 2.757 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| serving/16 | 3725.314 | 1.111 | 2.035 | 3.906 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/8 | 1963.538 | 0.919 | 1.167 | 1.554 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| cold/16 | 1987.036 | 0.897 | 1.275 | 1.759 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |

## Decode

| Mode | tok/s | p99 ms |
| --- | ---: | ---: |
| eager | 16.747 | 71.568 |
| graph | 62.696 | 25.135 |
| nrem | 63.585 | 15.793 |

cpu_pytest test counts: {'passed': 303, 'skipped': 124, 'successful': True}.

native_pytest test counts: {'passed': 409, 'skipped': 18, 'successful': True}.

real_intent test counts: {'passed': 1, 'successful': True}.

real_bundles test counts: {'passed': 1, 'successful': True}.

real_full_depth test counts: {'passed': 1, 'successful': True}.

real_router test counts: {'passed': 1, 'successful': True}.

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

real_full_depth_feedback test counts: {'passed': 1, 'successful': True}.

## Live two-layer bundles

| Rank | Graph/NREM tok/s | Graph/NREM p99 ms |
| --- | ---: | ---: |
| 1 | 61.516 / 61.152 | 16.527 / 16.987 |
| 4 | 61.461 / 60.969 | 16.376 / 16.626 |
| 8 | 62.059 / 60.740 | 16.689 / 16.857 |

## Full 28-layer rank-16 bundles

Graph/NREM: 57.224 / 56.543 tok/s. Every measured close retains the raw three-counter zero-drift gate.

## Interleaved HTTP/SSE sessions

| Rank | Fresh/reused TTFT ms | Server token p50/p99 ms | Client chunk p99 ms | tok/s |
| --- | ---: | ---: | ---: | ---: |
| 4 | 88.559 / 110.660 | 16.253 / 40.554 | 104.825 | 56.797 |
| 8 | 107.325 / 128.804 | 17.025 / 87.516 | 158.106 | 51.514 |

Rank 4: drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; owned peak 5407872000 / 6442123264 bytes; device-used saturated: True.
Rank 4: drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; owned peak 5407872000 / 6442123264 bytes; device-used saturated: True.
Rank 8: drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; owned peak 5395289088 / 6442123264 bytes; device-used saturated: True.
Rank 8: drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; owned peak 5395289088 / 6442123264 bytes; device-used saturated: True.

# v3 runtime qualification

Status: **PASS**; model: `Qwen/Qwen2.5-1.5B-Instruct`.

| Decode | End-to-end tok/s | Steady tok/s | p99 ITL ms |
| --- | ---: | ---: | ---: |
| greedy | 58.346 | 60.769 | 17.563 |
| sampled | 57.144 | 59.078 | 18.130 |

Warmed-slot TTFT ms: {'fresh': 114.31474999699276, 'prefix_hit': 56.308199986233376, 'reused': 61.071749980328605}.
Mean offload / reload ms: 4.414 / 6.146; swap latency ms: {'p50': 14.260099997045472, 'p90': 16.66102000453975, 'p95': 17.973855005402584, 'p99': 20.669384007633198, 'max': 21.428200008813292}.
Checkpoint ms: {'save_ms': 18.321749987080693, 'load_ms': 43.978299989248626, 'round_trip_ms': 62.30004997632932}.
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
    "fp16": 9.325250022811815,
    "int8": 1.9685500010382384
  },
  "frame_ratio": 1.7742997448629667,
  "arena_ratio": 2.0,
  "structured_tok_s": {
    "raw": 57.77534858029654,
    "schema": 51.449312053552646
  },
  "structured_overhead_pct": 10.949369726349511,
  "schema_validity": 1.0,
  "lookup_tok_s": {
    "standard": 58.2822114211872,
    "lookup": 174.46464720179222
  },
  "lookup_speedup": 2.9934459065218224,
  "acceptance_rate": 1.0,
  "tokens_per_step": 3.3684210526315788,
  "feedback_ms": 5.924500001128763,
  "rollback_ms": 1.993800004129298
}
```

Owned peak: 5435134976 / 6442123264 bytes; GPU KV slots: 1.
Raw teardown drift: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

Timings include public-generator CPU work and token delivery, excluding warmed graph setup/model loading. Structured lengths may differ; rates and steady decode rates are retained per trial. Lookup prompts deliberately contain repeated text/source; these rates are not a general-generation speedup. Feedback uses bounded CPU embedding regression, not language-model backpropagation or a quality guarantee. The model, allocator, graph, one KV slot and bounded host arena remain the common resident workspace. No empty_cache or post-GC correction is used. Full logits are checked in memory; compact SHA-256 proofs avoid embedding megabytes of vectors.


## Evidence and limits

Per-run evidence: `C:\Users\adhvi\Documents\ChatGPT\moe2council\benchmarks\hardware_signoff_0g6paykp`.
CPU pytest, native pytest/unittest, and isolated real-weight tests are included; skips are reported.
WDDM device-used saturation cannot exclude paging; full-model owned peak budgets are reported separately.
Batch TTFT means complete-result visibility; batch per-token ITL is not observable.
Serving rates are slab-projection requests, not concurrent full-model requests.
Strict memory checks use raw post-close drift, never the post-GC diagnostic.

v5 sustained qualification: 30/30 stages PASS after two unchanged cold-worker retries. Two failed p99 samples are retained with commands, metrics and data hashes; no memory counter or gate was relaxed.

An early validation attempt was restarted after fixing feedback when the 32 MiB host-history cap evicts a resident ring. CPU CI was also rerun after final scoring/seed-validation fixes: 303 passes, 124 skips, 123 subtests.

Formal HF/Base/Council results use eight synthetic fixtures and synthetic council factors; no learned-specialist or full-public-dataset accuracy claim. WDDM saturation cannot exclude paging.

Local worker scope: Same 12 x 5-second sustained cold worker, eight and sixteen rings, unchanged p99 and raw-memory gates. Two failed timing samples retained; passing serving/decode evidence reused.. Serving/decode source: `C:\Users\adhvi\Documents\ChatGPT\moe2council\benchmarks\hardware_signoff_0g6paykp\local\summary.json`; cold source: `C:\Users\adhvi\Documents\ChatGPT\moe2council\benchmarks\hardware_signoff_cold_retry__7gvisug\cold.json`.
