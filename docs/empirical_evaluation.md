# Empirical evaluation

The [hardware signoff](../benchmarks/final_hardware_signoff.md) and
[raw stage data](../benchmarks/final_hardware_signoff.json) record qualification.
Inspect both `status` and `profile`: `quick_smoke` is not sustained signoff.
Measurements are from one RTX 2060 6 GB on Windows WDDM with cached FP16
Qwen2.5-1.5B-Instruct, plus explicitly identified synthetic projection probes.

## Workloads and proof

| Stage | Workload | Evidence |
| --- | --- | --- |
| CPU tests | Driver-hidden pytest and CLI help/mock sockets | Zero failures; no native/GPU requirement for unguarded tests |
| Native tests | Pytest and unittest discovery | Unit/native parity, stream order, malformed inputs, ownership and cleanup; skips reported |
| Intent decode | Tiny and cached real Qwen | Exact tokens, full logits within FP16 tolerance, fixed graphs/buffers, post-capture admission and zero three-counter session drift |
| Adapter bundles | Two final MLP layers, ranks 1/4/8, alternating graph/NREM trials | Complete matching markers, live fixed-input logit transition, unchanged graphs, raw zero drift |
| HTTP multi-session | Two retained sessions interleaved over three turns, ranks 4/8 | Full-prefix reuse, independent KV storage, intent changes, live JSON patch jobs and SSE, fixed-input logit controls, zero post-close drift |
| Decode | Eager/Graph/NREM, one full-model sequence | Existing token/logit/argmax, deadline and missing-token gates |
| Serving/cold | 8/16 rings; full 64 MiB GEMV pages | Intent/ring correctness, full scrub/reuse, p99 stability and raw zero drift after lease release |

The sustained local runner uses twelve five-second windows per serving/cold case,
64 decode tokens and four balanced trials. Gate definitions remain in
`run_local_rtx2060.py` and `benchmark_sustained_rings.py`. No thresholds or memory
deltas are relaxed or rounded for pass/fail.

`benchmark_adapter_bundles.py` alternates graph/NREM order, with four trials per
mode/rank. It reports throughput and p99 changes and requires the observed trial
ranges to overlap. Overlap is a noise check, not proof that population means are
equal. Synthetic nonzero factors exercise publication; this is not a task-quality
or learning-effectiveness evaluation.

`benchmark_full_model_sessions.py` uses the real HTTP endpoints, one base decode
region and two adapter intents (including ring 0 and a dynamic catalog ring).
Two session kernels remain resident while their turns alternate; GPU forwards are
serialized. Every turn publishes a two-layer bundle during SSE generation. It
checks all old KV prefix bytes, graph identities/pointers, the consumed marker on
every layer, and actual final-token logits. Untimed same-input/position replays
repeat the timed logits exactly, distinguish the opposite bundle, then restore
the original factors and current KV slot before the next turn.

## Measured implementation comparison

Before native-dispatch edits, unprofiled four-by-two-second windows gave the
following baseline. Optimized measurements use four-by-three-second windows;
each case also has a six-second warmup. These are recorded observations, not a
hardware-independent performance promise.

| Probe | Before req/s | Native dispatch req/s | Before/after p99 ms |
| --- | ---: | ---: | ---: |
| Serving, 8 rings | 3923.68 | 3928.27 | 1.447 / 1.505 |
| Serving, 16 rings | 4011.97 | 4175.47 | 2.791 / 2.675 |
| Cold admission, 8 rings | 1633.52 | 2009.51 | 1.910 / 3.051 |
| Cold admission, 16 rings | 1644.16 | 2038.52 | 3.194 / 3.829 |

All optimized cases passed the existing p99 stability criteria and had exact zero
allocated/reserved/device-used drift. Cold throughput increased while queueing
latency increased; these measurements do not claim a cold p99 improvement.
The `--python-dispatch` comparison path retains Python event/stream resolution,
scalar initialization and projection dispatch on the same data/allocator.

Profiling preceded those edits. In the instrumented 16-ring serving hot path,
event recording took 2.858 of 7.973 host seconds, including 1.897 seconds of Python
current-stream lookup. Cold 16-ring profiling attributed 1.392 of 10.012 host seconds
to scalar initialization; validation and CUDA dispatch were measured separately.
Instrumentation records two CUDA events per request and has its own overhead;
unprofiled rates above are the performance comparison. Calibrated CUDA stages
also separate queue wait, projection execution and completion tail. Native changes
retain ATen/cuBLAS arithmetic and validate writes/leases instead of specializing
for the probe's sparse contents.

A pre-v2 sustained run recorded 64.50 Graph / 64.52 NREM end-to-end tok/s. Current
same-host main-decoder controls did not exactly reproduce that absolute rate;
short qualification runs showed comparable steady decode rates for old/new code.
Use the latest full sustained report for current values. Do not confuse those
single-sequence rates with the new two-layer HTTP/SSE workload.

## Real-model bundle and HTTP qualification

The two-layer adapter-only AB/BA run (four trials per mode/rank, 64 tokens)
recorded Graph/NREM streaming rates of 62.32/61.18 tok/s at rank 1,
61.64/62.20 at rank 4, and 61.73/60.82 at rank 8. Throughput and p99 trial ranges
overlap for every rank; all 24 measured session closes have raw zero drift in all
three counters. Capture and checkpoint load are excluded from those rates.

The full HTTP run uses two trials per rank, two interleaved sessions and three
turns per session. Each turn publishes a live two-layer bundle. Its measured
client timing includes the concurrent JSON control plane:

| Rank | Fresh / reused TTFT ms | Server token p50 / p99 ms | Client chunk p99 ms | Median turn tok/s |
| --- | ---: | ---: | ---: | ---: |
| 4 | 626.07 / 107.03 | 16.764 / 37.909 | 95.842 | 54.64 |
| 8 | 634.16 / 105.77 | 16.308 / 79.202 | 141.599 | 54.17 |

All four measured multi-session trials have exact zero allocated/reserved/device-used
post-close drift, preserved prefixes/graph identities, and consumed matching markers
on both layers. Tracked owned peak (Torch reserved plus native pool) was
5,535,798,272 bytes against 6,442,123,264 reported device bytes. WDDM device-used
reported the full capacity and is flagged as saturated, so these data do not prove
spare residency headroom or absence of driver paging. Large JSON patch handling
contributes to the HTTP tail; the HTTP figures are not the pure-decode parity rates.
The final qualification report records any later sustained rerun separately.

## Final sustained signoff

The final report includes 200 CPU pytest passes (66 skips), 261 native pytest
passes (5 skips), 189 unittest passes (5 skips), and four isolated real-weight
intent/bundle/CLI/HTTP passes. Installed CLI help and the mock CPU serving command
also pass with CUDA hidden. These modes overlap; their counts are not unique tests.

The first sustained local attempt failed eight-ring cold p99 stability despite
zero drift. Repeating the entire local suite with unchanged code, settings and
gates passed. Both attempts remain embedded in the JSON signoff. The latest
16-ring serving/cold rates are 3,844.88/2,047.27 req/s; the first attempt measured
4,018.80/1,969.94. This spread limits claims about a repeatable serving speedup.

The original decoder from `590af28`, using the current native backend and the same
64-token/four-trial harness, measured Graph/NREM medians of 59.48/59.55 end-to-end
tok/s versus 59.52/59.86 on the branch. Trial ranges overlap. Graph p99 was
19.411/19.383 ms (original/branch); NREM p99 was 21.076/17.648 ms. This isolates
Python decoder changes and does not benchmark the original native backend. Neither
run reproduces the historical absolute 64.5 end-to-end rate.

Final two-layer rank-1/4/8 Graph/NREM rates are 63.01/60.90, 61.22/60.74, and
59.78/59.51 tok/s. The final HTTP rank-4/8 fresh/reused TTFT values are
711.45/149.34 and 661.28/136.03 ms; server-token p50/p99 values are 39.48/57.98
and 36.96/90.85 ms. Median turn rates are 30.19/30.09 tok/s. These later HTTP
figures are slower than the earlier qualification table; both are observations,
not service guarantees. Every measured session close still has raw zero drift;
owned peak remains 5,535,798,272 bytes and WDDM device-used remains saturated.

## Timing and memory boundaries

Client TTFT is the first nonempty content delta received, including HTTP handling,
tokenization, and fresh-session graph capture. Reused turns avoid recapture. Server
token ITL is measured at generation yields after the token is ready. SSE chunks
may hold multiple tokens, so client inter-chunk gaps are reported separately.
Concurrent JSON patch parsing/validation is included in HTTP timing. Untimed
prefix/logit probes are excluded from generation timing.

The adapter-only benchmark excludes graph construction and checkpoint load from
its timing; the HTTP benchmark includes capture in fresh-session TTFT. A batch API
exposes its whole result on return and has no directly observable per-token ITL.
Every rate must be read with that scope.

Strict memory checks compare raw `allocated`, `reserved` and device-wide
`device_used` at stated warm boundaries. Full-model checks retain the loaded model,
allocator and warmed inference worker, then compare immediately after public
session close. The public close itself collects cyclic references; no later GC or
`empty_cache` substitutes for a failed result. Slab-probe end counters are now read
after all ring leases are released, with the common buffers and pool resident.
The full-model budget independently checks peak Torch reserved bytes plus the
native pool against the reported device capacity. Device-used peaks are sampled;
WDDM can saturate that counter at capacity, including in the pre-v2 baseline. A
saturated counter cannot establish spare residency headroom or exclude driver
paging. CPU zero values are smoke results, not GPU measurements.

A 64 MiB projection reads 67,108,864 bytes; cold scrub/read traffic is nominally
134,217,728 bytes per request before other traffic. This does not prove an
absolute bandwidth ceiling or zero software overhead. Clocks, concurrency and
WDDM scheduling affect results. No measured projection req/s is a full-model
request-throughput or chatbot-quality claim.

## Reproduce

```powershell
. .\.buildtools\activate.ps1
$env:MOE2COUNCIL_TEST_NATIVE = "1"
Remove-Item Env:MOE2COUNCIL_TEST_REAL_WEIGHTS -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m pytest tests
.\.venv\Scripts\python.exe -m unittest discover tests
.\.venv\Scripts\python.exe benchmarks/run_full_validation_suite.py
.\.venv\Scripts\python.exe benchmarks/benchmark_adapter_bundles.py
.\.venv\Scripts\python.exe benchmarks/benchmark_full_model_sessions.py
```

Set `MOE2COUNCIL_TEST_REAL_WEIGHTS=1` for the isolated real intent/bundle/CLI/server
regressions. Keeping parent and subprocess checkpoints alive simultaneously can
exceed 6 GB, so real CLI tests should use an otherwise GPU-idle test process.
Run artifacts live under ignored per-run directories; the final signoff embeds
stage data. CI targets Ubuntu/Windows Python 3.11 with CUDA hidden, runs pytest
(including real localhost mock health/completion/SSE checks), both CLI help commands
and the scripted mock serving demo. It cannot certify native hardware behavior.

The final signoff driver now includes CPU/native discovery, isolated real-weight
intent/bundle/CLI/HTTP tests, both CLI help commands, and both new benchmark stages.
Its subprocess environment clears inherited real-weight opt-ins for general discovery
to avoid keeping a parent checkpoint alive while a CLI subprocess loads another.
