# Empirical evaluation

The [hardware signoff](../benchmarks/final_hardware_signoff.md) and
[raw stage data](../benchmarks/final_hardware_signoff.json) record qualification.
Inspect both `status` and `profile`: `quick_smoke` is not sustained signoff.
Measurements are from one RTX 2060 6 GB on Windows WDDM with cached FP16
Qwen2.5-1.5B-Instruct, plus explicitly identified synthetic projection probes.

## Workloads and proof

### v7 modular residual rings

The [modular report](../benchmarks/modular_ring_report.md) and
[raw measurements](../benchmarks/modular_ring_report.json) use cached real Qwen
weights, a pinned six-expert width-256 FP16 sheet and one live native KV slot.
Twenty swaps per layout/mode preserve fixed addresses; cache hits copy zero bytes.
Expert-major columns use one contiguous weight DMA; layer-major columns use 28.
Measured publication medians are 11.24/11.28 ms respectively, with approximately
5.9 GB/s effective end-to-end bandwidth. Cache-hit medians are 0.13–0.14 ms.

Base steady decode measures 58.78 tok/s; modular Column K=1/K=2 measures
51.02/50.41, and Stitched K=1/K=2 measures 52.09/50.66. All configured slots execute
regardless of mask, so K=1 and K=2 activation do not change launch topology.
Every zero-init mode matches base token IDs and logits exactly. CUDA profiling
observes over 7,500 replay kernels per modular mode with zero host/device memcpy
events in the device-only replay window. Streamed token delivery separately
performs scalar D2H readbacks.

Peak owned reservation is 3,542,089,728 bytes, below 5.65 GB. The benchmark binds
the native KV kernel directly and does not allocate the separate legacy 2 GB
LoRA pool. A separate combined CouncilEngine probe includes that pool and peaks
at 5,560,964,096 owned bytes with two active modular slots and one live KV slot.
Its Column/Stitched zero-init tokens match and close/swap drift is 0/0/0.
WDDM device-wide usage reaches 6,442,123,264 bytes; paging cannot be excluded.
All five warmed session-close checks, the mid-session Column-to-Stitched swap,
and full teardown measure exact allocated/reserved/device-used drift of 0/0/0.
Full process teardown clears PyTorch's retained per-stream cuBLAS workspace cache
only after closing every graph, then releases allocator caches. Session closes
and swaps use raw counters without either cleanup operation.

The local math residual used train-only data for 15 successful optimizer steps
in 19.28 seconds, with one FP16 overflow skipped and a 180-second process budget.
Four disjoint held-out train/dev examples give 0/4 exact answers for base, zero-init
and trained modes; final-answer markers occur in 1/4, 1/4 and 2/4 respectively.
Both general-language probes remain text-identical to base. This is a bounded
integration sanity check with truncated answers, not evidence of accuracy gains.
The new qualification never opens public test splits. The two-stage Kaggle
script is supplied but has not been executed on external T4 hardware.

Full offline CPU pytest passes 331 tests (129 skipped); native pytest passes
442 (18 skipped). Native unittest discovery runs 388 tests with 370 passes,
18 skips and no failures/errors. Five new CLI help paths also pass with CUDA
hidden and HuggingFace/Transformers offline flags enabled.

The [v7 regression ledger](../benchmarks/modular_regression_report.json) records
30/30 sustained stages verified after one retained cold-process retry. The initial
8-ring serving sample exceeded the unchanged worst-window p99/median limit
(1.631 versus 1.5); all its memory counters were zero. An unchanged 12-window
retry passed both 8/16-ring configurations (ratios 1.416/1.117). The original failed
stage and report hashes remain in the ledger; the historical v6 sign-off is intact.

### v6 public benchmark

The [public report](../benchmarks/public_benchmark_report.md) and
[compact JSON](../benchmarks/public_benchmark_report.json) record a full sequential
414-prompt RTX 2060 comparison with real specialist rings. Hardware/protocol gates
pass; quality is mixed, with a clear HumanEval regression. All configurations use
identical rendered prompt hashes, EOS IDs, seed 42, greedy temperature 0,
repetition penalty 1 and 256 new tokens. Council additionally uses structured
grammar completion for JSON/tools.

| Metric | HF FP16 | GAIA base | GAIA council |
| --- | ---: | ---: | ---: |
| GSM8K exact match | 60/100 | 60/100 | 60/100 |
| HumanEval pass@1 | 87/164 | 88/164 | 60/164 |
| IFEval strict prompts | 35/100 | 35/100 | 35/100 |
| Synthetic JSON/tools | 30/50 | 30/50 | 40/50 |
| Median steady tok/s | 17.64 | 63.07 | 55.03 |
| Fresh / prefix-hit TTFT ms | 57.51 / 62.32 | 78.44 / 83.43 | 77.28 / 80.77 |
| P99 ITL ms | 86.20 | 22.85 | 38.03 |
| Lookup acceptance | N/A | 41.92% | 33.49% |
| Peak owned bytes | 3,732,930,560 | 5,474,980,864 | 5,474,980,864 |
| Close / teardown drift, all three counters | 0 / 0 | 0 / 0 | 0 / 0 |

GSM8K uses 100 of 1,319 test rows; HumanEval all 164; IFEval 100 of the standard
541-prompt evaluation split named train. Exact revisions, selected indices and
file hashes are in JSON. Google strict IFEval verification is pinned and cached;
strict instruction accuracy is HF/base 68/148 versus council 67/148. Synthetic
tools-v2 covers four schemas and five call modes. Schema validity is 30/40,
30/40 and 40/40; all ten no-call cases make the correct no-call decision but fail
the separately required exact greeting. These are controlled fixtures, not a
public tool leaderboard.

CPU SVD produced genuine 28-layer rank-16 down_proj factors with mean relative
errors 0.984585 (Math) and 0.984730 (Code). Dev base/SVD/aligned-LoRA counts were
15/0/19 for Math and 24/24/24 for Code, each out of 24. Both selected rings use
base-aligned LoRA trained only on GSM8K train (dev excluded) and MBPP train.
The weak synthetic coding dev did not predict HumanEval transfer. All failed
development attempts and per-layer errors remain in the
[specialist provenance](../benchmarks/public_specialist_dev_report.json).

Router calibration used non-test prototypes and a fresh held-out seed after four
failed attempts: 87/88 (98.86%), with zero extra GPU allocation. Public routing
fell to 384/414 (92.75%); base selection 138/414 and threshold abstention 136/414
are distinct metrics. Public data did not retune adapters or routing. Against
GAIA base, council has Math 17 wins/17 regressions, Code 9/37, IFEval 1/1 and
JSON/tools 10/0; every changed case ID is retained.

Timings exclude load, capture, scoring and close. Prefix probes emit one token;
HF retains FP16 KV, GAIA restores INT8 host state, and structured probes retain
the full grammar budget but close after one token. HF input transfer precedes
its timer while GAIA includes it. Both GAIA runs use one live GPU slot and
5,474,980,864 owned bytes. WDDM device-used reaches physical capacity
(6,442,123,264 bytes), so absence of paging/free headroom is not established.
HumanEval uses isolated stdlib Python, official tests, a two-second timeout,
512 MiB Job Object and completion marker; it is not a security sandbox or an
official leaderboard submission. The historical v5 evidence below is preserved.

Final v6 [verification](../benchmarks/public_verification_report.json): CPU pytest
318 passed / 127 skipped; native pytest 427 passed / 18 skipped; unittest
355 passed out of 373 / 18 skipped; all 16 isolated real-weight stages passed.
The first sustained run passed 29/30 stages: 16-ring cold half-to-half p99 was
1.283803, above 1.25. A separate cold retry using the same 12 x 5-second windows
passed: 8/16-ring half ratios 0.978952/0.968739 and worst/median ratios
1.032132/1.478283, below the unchanged 1.25/1.5 limits. The qualified report
retains passing original serving/decode data and all other stages, with explicit
retry provenance and the original failure. This is 30/30 qualification after a
retry, not a first-run pass or uniformly stable desktop latency. All 114 raw
three-counter snapshots in latest sustained data plus public close/teardown
checks are zero; the failed cold attempt also had zero drift. Downloaded data,
weights, checkpoints and raw logs are ignored; all prepared-file hashes and
train/dev versus evaluation prompt separation were audited.

### v5 benchmark preparation

The sustained v5 qualification passes 30/30 stages: CPU pytest 303 passes/124 skips,
native pytest 409/18, and unittest 337 passes out of 355/18 skips. All 16 isolated
cached-weight stages pass. The report records 104 exact-zero raw
allocated/reserved/device-used checks. Latest full-depth Graph/NREM medians are
57.22/56.54 tok/s, with overlapping throughput and p99 trial ranges.

The first eight-ring cold sample failed the unchanged 1.5 worst-window/median p99
limit at 1.7755; the first retry also failed. A second identical 12 x 5-second retry
passed for both eight and sixteen rings (worst/median 1.0789/1.1762). All memory
checks were zero in every attempt. Prior timing failures, commands, metrics and
hashes remain in the report; the qualified local result reuses the passing
serving/decode measurements and explicitly identifies its replacement cold source.
This is qualified sustained evidence after retries, not a claim of uniformly
stable desktop latency. An early validation run was also restarted after fixing
feedback when the global history cap evicts a resident ring; CPU CI was rerun
after the final scoring and seed-mode validation checks.

[Initial full-depth adapter evidence](../benchmarks/full_depth_adapter_report.json) records
28-layer rank-16 Graph/NREM medians of 57.87/56.31 tok/s across four AB/BA trials
per mode. All eight measured closes had exact zero allocated/reserved/device-used
drift. Tiny and cached real-model tests require exact FP16 eager/graph logits,
unchanged graph identity during publication, and atomic malformed-bundle rejection.
Full-depth rank-16 feedback also changes actual logits and restores them exactly.

[Routing evidence](../benchmarks/router_confusion_report.json) uses 32 held-out
lexical-domain prompts and four prototypes per ring: 32/32 on an explicitly
orthogonal mock embedding fixture, 31/32 on cached Qwen embeddings. Settings are
`min_similarity=0.1`, `min_margin=0.01`; the missed arithmetic prompt abstains to
Ring 0. Encoding added zero peak GPU allocation and raw zero three-counter drift.
These fixtures do not establish broad semantic routing accuracy.

The [formal comparison](../benchmarks/formal_comparison_report.md) and
[JSON](../benchmarks/formal_comparison_report.json) contain two synthetic cases per
suite, eight total, using identical rendered prompt token hashes, greedy decoding,
128-token limits, and repetition penalty 1.0. An initial HF result inherited 1.1;
it was discarded and completely rerun with explicit matched settings.

| Configuration | Pass@1 | Median steady tok/s | Fresh/prefix TTFT ms | p99 ITL ms | Peak owned GB |
|---|---:|---:|---:|---:|---:|
| HF FP16 | 0.750 | 15.63 | 69.31 / 66.96 | 101.60 | 3.343 |
| GAIA Base | 0.750 | 62.67 | 78.51 / 79.37 | 20.44 | 5.418 |
| GAIA Council | 0.875 | 54.22 | 80.82 / 90.68 | 82.13 | 5.418 |

Tool schema/function/argument accuracy is 100% on these two cases in all three
configurations. On the one strict JSON instruction, HF/Base schema validity is
0%, Council 100%. Council alone enables schema/tool constraints and uses synthetic
nonzero rank-16 factors across all 28 layers, not trained domain specialists.
The accuracy difference therefore establishes neither specialist learning nor
published full-dataset GSM8K, HumanEval or IFEval performance. One five-word
instruction fails in all configurations.

All configurations have exact zero raw post-close drift and zero full teardown
drift. Teardown separately releases models, graphs and slabs, synchronizes CUDA,
collects garbage, clears cuBLAS workspace caches when available, and calls
`empty_cache`; it never replaces the raw post-close measurement. WDDM device-used
saturates for GAIA, so the owned peak budget cannot exclude paging or prove free
physical headroom. Prefix TTFT uses retained FP16 HF KV versus GAIA INT8 host
prefix restoration; graph capture and model loading are excluded from timing.

Run `python benchmarks/eval_formal_suite.py --mock` for scripted offline scoring
smoke; hardware fields are null and status is `MOCK`, not hardware `PASS`.
`--dataset-dir DIR` reads local `gsm8k.jsonl`, `humaneval.jsonl`, `ifeval.jsonl`, and
`tools.jsonl`. Rows use `prompt` plus `answer` (GSM8K), `entry_point`/`test` and
optional `code_prompt` (HumanEval), `constraints` (IFEval-style), or
`tools`/`expected: {name, arguments}` (tools). Native GSM8K `question`/`answer` and
HumanEval `prompt`/`test`/`entry_point` rows are accepted. The deterministic
instruction subset is json, schema, json_equals, words, sentences, keywords,
forbidden, bullets and sections; a top-level `schema` enables council masking.
Code candidates use an isolated interpreter/cwd, bounded resources and a strict
process-tree timeout; this is not an adversarial security sandbox. No downloads
occur. Full sustained driver status and counts are in the current signoff report;
the v4 records below remain historical.

### Final v4 sustained qualification

The full driver completed all 24 stages with `status: PASS` in one sustained
invocation, without `--quick`. CPU pytest passed 278 tests (109 skipped), native
pytest 372 (15 skipped), and native unittest 300 of 315 (15 skipped). All 13
isolated real-weight tests and both CLI help stages passed. Every measured raw
close, swap, rollback and teardown drift was exactly zero for allocated,
reserved and device-used counters. V4 tracked owned peak was 5,435,134,976 bytes
against a 6,442,123,264-byte device, using one GPU KV slot and no draft model.

| Measurement | RTX 2060 result |
| --- | ---: |
| FP16 / INT8 complete swap | 8.322 / 1.926 ms |
| Complete-frame / pinned-arena reduction | 1.774x / 2.000x |
| Restored logit cosine / maximum error | 0.999927 / 0.226563 |
| Minimum per-bank KV cosine | 0.999841 |
| Raw / schema end-to-end token rate | 59.439 / 52.583 tok/s |
| Raw / schema steady decode | 60.978 / 59.931 tok/s |
| Supported-schema validity | 100% |
| Standard / lookup copy rate | 59.380 / 181.452 tok/s (3.056x) |
| Draft acceptance / tokens per target step | 100% / 3.368 |
| Feedback update/publish / rollback | 5.597 / 1.901 ms |
| 16-ring serving / cold admission | 4,168.40 / 2,126.98 req/s |
| Single-layer Graph / NREM end-to-end decode | 62.466 / 64.051 tok/s |
| Single-layer Graph / NREM steady decode | 64.797 / 66.501 tok/s |

Schema outputs contain 16 tokens versus 96 for raw requests: the 11.53%
end-to-end difference includes prefill amortization. Steady delivered decode
differs by 1.72%; neither number isolates just the grammar kernel. Copy tests use
two deliberately repetitive text/source prompts, exact greedy token comparisons
and four balanced trials. Feedback medians describe one short embedding episode;
changed logits and exact rollback do not establish improved language-model quality.

Two-layer rank-1/4/8 Graph/NREM rates were 63.20/62.73, 62.69/62.73 and
62.87/63.00 tok/s, with overlapping throughput/p99 ranges at every rank. The
one-slot rank-4/8 HTTP stress passed six-turn prefix/host-state and fixed-logit
checks; server-token p99 was 40.19/78.82 ms, including live publication and swaps.
Local decode had zero deadline misses or missing tokens.

The latest JSON contains complete current stage data in 392,876 bytes, down from
the previous 2,288,361-byte report. It also retains 12 compact prior-stage attempt
records and the initial failed/passing milestone-five rank-8 timing records.
Prior full datasets remain in Git history; hashes, provenance and failure metrics
remain in the current report. No failed memory counter was normalized or replaced
with a post-GC diagnostic.

### v4 feedback/rollback qualification

The isolated Qwen rank-4/two-layer test repeated feedback, changed-logit probes
and rollback four times (two warmup, two measured), using one GPU KV slot.
The last measured CPU surrogate update/publish took 5.694 ms, rollback 1.712 ms;
actual effective-weight delta norm was 0.047500 against the fixed 0.05 bound.
Surrogate loss changed from 2.000000 to 1.868027 and full-model logit L2 changed
by 0.686194. Rollback restored logits and tokens bit-exactly, with identical graph
and storage identity and zero raw allocated/reserved/device-used drift.
These timings describe that episode, not a latency percentile or a quality gain.

CPU/native checks also cover ranks 1/4/8, actual rounded-factor norm bounds,
manual publication history, eight-episode queue rejection, history eviction,
stale feedback after manual/checkpoint changes, localhost endpoints, and live
feedback invalidating a speculative stream's unconsumed rows. The learner uses
bounded embedding regression rather than language-model backpropagation. Its
surrogate loss and changed logits do not establish better generated answers.
CPU/native discovery passed 275/369 tests (109/15 skipped). The bundle timing
gate passed at ranks 1 and 4; rank 8 initially failed range overlap at -2.38%
throughput and +3.89% p99 despite zero drift and valid logit proofs. An isolated
rank-8 retry after CPU inspection passed the unchanged gate at Graph/NREM
63.12/63.31 tok/s and 16.00/15.91 ms p99. Both attempts remain qualification
evidence; the retry does not erase the initial result or establish a speedup.
The full v4 result above supersedes this milestone-only timing check.

### v4 prompt-lookup qualification

On two warmed 96-token copy workloads (repetitive Greek-letter text and Python
`print` source with repeated lines), ordinary/speculative median rates were
61.19/190.62 and 60.34/174.17 tok/s respectively. Two balanced AB/BA rounds
measured an aggregate median speedup of 2.996x, 100% acceptance of the 360
proposed tokens, and 3.368 generated tokens per target step including prefill and
fallback. Tokens matched ordinary greedy decode exactly. Default graph identity
and storage pointers stayed fixed; repeated close cycles had zero raw allocated,
reserved and device-used drift. Tracked owned peak was 5,433,037,824 bytes, below
the device ceiling. Setup/capture and model loading are excluded from these rates.

These deliberately high-copy prompts do not establish a general speedup. The
first eager-batch implementation reached only 0.963x across a text prompt and a
low-acceptance function-copy prompt. Native verification now uses an additional
opt-in graph shape in the existing KV/graph pool; unmatched short shapes use the
one-token graph. Low acceptance can still cost throughput. FP16 batch arithmetic
can differ from single-token arithmetic; tests establish exact token parity on
the measured workloads, rather than universal bit-identical logits.

CPU discovery passed 268 tests (99 skipped), native discovery 351 (14 skipped),
followed by seven focused native passes on the final rewind implementation.
Focused native checks cover accepted/rejected seeded target draws, penalties,
logprobs, JSON completion, EOS, cancellation, private-tail cleanup and revision
changes between deliveries, draft lengths 2/4/8 and partially failed forwards.
Sustained serving/cold/decode passed with raw zero drift; default Graph/NREM
median rates were 63.25/63.29 tok/s with zero missed deadlines. This is milestone
evidence; the full v4 result is recorded above.

### v4 tool-calling qualification

CPU socket tests cover forced and automatic calls, incremental argument assembly,
tool responses and history validation. Parser tests split envelopes at every
character, including escaped quotes and closing-tag text inside JSON strings.
The isolated real Qwen rank-4/two-layer test completed eight forced JSON/SSE calls
with correct arguments, stable call IDs, unchanged graph/pointers and zero raw
allocated/reserved/device-used drift (20.75 seconds including model load).

CPU discovery passed 261 tests (91 skipped); native discovery passed 337
(13 skipped), followed by three focused native passes for structured/sampled
decode, including extreme finite temperature and nucleus settings. The latter
checks cover a float32 overflow/underflow fix in post-forward sampling.
Sustained serving, cold admission and decode passed; Graph/NREM median end-to-end
rates were 63.19/63.93 tok/s, with zero missed deadlines. These milestone checks
do not replace the pending full v4 qualification. Functions are returned to the
client for execution; the server does not execute them.

### v4 structured-output qualification

The schema masker was checked with byte-level syntax/UTF-8 boundary cases and 60
random, budget-limited completions. CPU localhost tests assemble both JSON and SSE
logprobs and compare batch/stream seeded tokens. The actual byte-mock CLI also
preloads a matching checkpoint and returns constrained JSON with logprobs.
Known-score tests verify exact bias/frequency/presence adjustments and logprobs.

The isolated real Qwen test completed eight JSON-object/schema requests, including
two warmup cycles and two measured cycles, with 100% valid supported-schema output,
deterministic repeated tokens, unchanged graph identity/pointers and zero raw
allocated/reserved/device-used drift. It passed in 51.26 seconds; this duration
includes model loading, CPU vocabulary/grammar work and checks, not a decode-rate
measurement. Structured-output overhead is measured separately in the final v4
benchmark above. CPU pytest passed 253 tests (89 skipped), native pytest 330 (12 skipped); the existing sustained
serving, cold-admission and Graph/NREM decode gates passed. Default unconstrained
forward/capture behavior is unchanged. These are milestone checks, not full v4
completion or a guarantee about factual content.

### v4 INT8 host tier qualification

Milestone-one tests retain one FP16 GPU attention slot. Four warmed snapshot/restore
round trips of a natural-language Qwen2.5-1.5B context measured median FP16/INT8
latencies of 8.022/1.990 ms. Complete frame payloads were 1.774x smaller, including
FP16 scales, context and logits; arenas were 256/128 MiB with two allowed offloaded
sessions and up to eight prefixes. The corresponding mock geometry measured 1.777x
smaller frames and 2x smaller arenas. These ratios depend on geometry and allocator
rounding, rather than promising identical savings for every configured cap.

Real restored-logit cosine was 0.999927; maximum absolute logit error was 0.226563.
Minimum per-bank KV cosine was 0.999841. FP16 control replay was bit-exact. Repeated
codec and production-manager swap/eviction/close cycles had zero raw allocated,
reserved and device-used drift; tracked owned peak was 5,430,940,672 bytes.
CPU pytest passed 244 tests (87 skipped), native pytest 320 (11 skipped), and the
isolated real test passed. Existing sustained serving, cold and decode gates passed.
This is milestone qualification; the full v4 sustained result is recorded above.

INT8 does not guarantee these fidelity bounds for arbitrary contexts. An adversarial
256-token repetition of token IDs 1 and 4 produced logit cosine 0.776 and maximum
error 7.578 despite KV cosine 0.999842. Keep the default FP16 mode where exact
continuations are required. The first per-layer transfer implementation was also
slower (14.273 vs 8.260 ms); the final native implementation batches the existing
contiguous KV banks into one packed transfer without adding another attention slot.

| Stage | Workload | Evidence |
| --- | --- | --- |
| CPU tests | Driver-hidden pytest and CLI help/mock sockets | Zero failures; no native/GPU requirement for unguarded tests |
| Native tests | Pytest and unittest discovery | Unit/native parity, stream order, malformed inputs, ownership and cleanup; skips reported |
| Intent decode | Tiny and cached real Qwen | Exact tokens, full logits within FP16 tolerance, fixed graphs/buffers, post-capture admission and zero three-counter session drift |
| Adapter bundles | Two final MLP layers, ranks 1/4/8, alternating graph/NREM trials | Complete matching markers, live fixed-input logit transition, unchanged graphs, raw zero drift |
| HTTP multi-session | Two retained sessions interleaved through one GPU slot over three turns, ranks 4/8 | Full-prefix reuse, independent inactive FP16 host state, intent changes, live JSON patch jobs and SSE, fixed-input logit controls, zero post-close drift |
| Decode | Eager/Graph/NREM, one full-model sequence | Existing token/logit/argmax, deadline and missing-token gates |
| Sampling/text | Fixed-seed batch/stream, stop holdback, pooled own-table prototypes | Greedy bit parity, deterministic sampling, actual selected adapter logits, no encoder GPU allocation |
| Checkpoints | Strict corruption tests and separate rank-4/8 real process restarts | Exact adapter/catalog/logit bits and raw three-counter drift on save/load/rejection |
| v3 runtime | One GPU slot, 256-token shared prefix, three logical sessions, rank-4 two-layer adapters | Sampled/greedy rate and p99, fresh/hit/reused TTFT, full-state reload and actual graph replay, checkpoint timings and raw drift |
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
This legacy reference explicitly configures two active GPU slots while their turns alternate; GPU forwards are
serialized. Every turn publishes a two-layer bundle during SSE generation. It
checks all old KV prefix bytes, graph identities/pointers, the consumed marker on
every layer, and actual final-token logits. Untimed same-input/position replays
repeat the timed logits exactly, distinguish the opposite bundle, then restore
the original factors and current KV slot before the next turn.

## v3 protocol and historical v0.3.0 results

`benchmark_v3_runtime.py` uses the default one active slot, 512-token capacity,
rank four on the two final MLP layers, and a bounded 256 MiB pinned host arena.
Four trials compare greedy with temperature 0.7/top_p 0.9/top_k 40/seed 17.
Public-generator token arrivals include sampling and host polling; p99 is computed
from the recorded intervals. These are different graph shape and timing scopes
from the smaller-capacity, single-layer local CUDA-event decode gate.

Fresh-prefix misses, shared-prefix hits and retained-session deltas use the same
warmed slot. Both miss/hit paths split at the same exact 256-token system prefix;
model loading and graph capture are excluded from this comparison. Cold slot TTFT
is recorded separately. Token equality checks accompany prefix timing.
Six measured switches interleave three sessions. Full KV/context bits and native
metadata are compared after restore, then an independent graph replay verifies
the full logits. Swap latency includes host scratch copying, outgoing snapshot,
GPU scrub and incoming restore; offload and reload sub-times are also reported.
Checkpoints record save/load latency and require regenerated logits, token and
catalog equality. The primary counters are read directly after each operation,
session close and final ring release, without post-GC substitution.
The sampling drift test uses two fixed warmup cycles for default-stream reference
and compute-stream allocator reuse, then compares two measured cycles with one
unchanged baseline. Test-owner teardown releases the legacy native fixture's
2 GB pool and borrowed views after its class finishes; it cannot remain resident
through unrelated later cases. These cleanup barriers follow the assertions and
do not replace a failed raw memory measurement.

The v0.3.0 qualification measured the following medians (four 64-token trials):

| Measurement | RTX 2060 result |
| --- | ---: |
| Greedy / sampled delivered rate | 54.759 / 52.948 tok/s |
| Greedy / sampled steady decode | 57.053 / 55.248 tok/s |
| Greedy / sampled p99 ITL | 19.141 / 24.927 ms |
| Fresh / shared-prefix / reused-session TTFT | 517.579 / 59.630 / 63.936 ms |
| Mean offload / reload | 4.884 / 6.238 ms |
| Complete swap p50 / p99 | 14.953 / 20.868 ms |
| Checkpoint save / load / complete round trip | 16.192 / 41.674 / 58.356 ms |
| Tracked owned GPU peak | 5,435,134,976 bytes |

Each reported checkpoint aggregate is its own median, so median save plus median
load need not equal the median round trip. All measured swaps, checkpoint loads,
phase closes and final ring releases had exactly zero raw allocated, reserved and
device-used drift. Reloads preserved full state and actual graph logits exactly.
The host arena was bounded at 256 MiB and one GPU slot served three sessions.

CPU pytest passed 240 tests with 83 skips; native pytest passed 313 with 10 skips;
native unittest ran 251 tests (241 passed, 10 skipped). Eight isolated real-weight
tests passed, including separate rank-4/8 checkpoint process restarts.
The linked signoff retains failed qualification attempts as well as final stage
results; a successful retry does not erase a failed raw measurement.
That historical qualification identified complete worker sources when a failed
sustained worker was repeated; its aggregate did not represent one uninterrupted
invocation passing every workload. The current v4 invocation above passed all
stages without a retry. No individual timing windows were discarded.

At committed v2 baseline `eede159`, the two-slot HTTP workload's owned peak was
5,535,798,272 bytes. The v3 one-slot workload above uses a different context size;
this is an observed budget comparison, not an isolated measurement of offloading's
memory savings. V2 streaming TTFT included fresh graph capture (555.469 ms), while
the v3 prefix comparison uses one warmed slot. Only the within-v3 fresh/hit pair
isolates prefix reuse under the documented protocol.
For the separate single-layer local decode control, v2 Graph/NREM end-to-end
rates were 59.519/59.863 tok/s, versus 59.506/58.428 in the final retained worker.
Their p99 intervals were 19.383/17.648 ms before and 18.196/17.564 ms after;
Graph/NREM had zero deadline misses and missing tokens. All existing gates passed;
these observations do not establish a statistically significant speed change.
The following v2 sections preserve historical baselines and their original scopes.

## Historical v2 dispatch comparison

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

## Historical v2 bundle and HTTP qualification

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

## Historical v2 sustained signoff

The historical v2 report includes 200 CPU pytest passes (66 skips), 261 native pytest
passes (5 skips), 189 unittest passes (5 skips), and four isolated real-weight
intent/bundle/CLI/HTTP passes. Installed CLI help and the mock CPU serving command
also pass with CUDA hidden. These modes overlap; their counts are not unique tests.

The first sustained local attempt failed eight-ring cold p99 stability despite
zero drift. Repeating the entire local suite with unchanged code, settings and
gates passed. Both attempts remain in Git history and compact retry records. At that signoff, the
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
tokenization and prefix preparation. Current measured HTTP turns use warmed GPU
slots; cold capture is excluded. Earlier v2 fresh-session figures included capture.
Server
token ITL is measured at generation yields after the token is ready. SSE chunks
may hold multiple tokens, so client inter-chunk gaps are reported separately.
Concurrent JSON patch parsing/validation is included in HTTP timing. Untimed
prefix/logit probes are excluded from generation timing.

The adapter-only benchmark excludes graph construction and checkpoint load from
its timing; the current HTTP benchmark also excludes warmed-slot capture. A batch API
exposes its whole result on return and has no directly observable per-token ITL.
Every rate must be read with that scope.

Strict memory checks compare raw `allocated`, `reserved` and device-wide
`device_used` at stated warm boundaries. Full-model checks retain the loaded model,
allocator, reusable GPU slot/graph and warmed inference worker, then compare immediately after public
session close. Managed close scrubs logical state and returns its slot for reuse; no later GC or
`empty_cache` substitutes for a failed result. Slab-probe end counters are now read
after all ring leases are released, with the common buffers and pool resident.
The full-model budget independently checks peak Torch reserved bytes plus the
native pool against the reported device capacity. Device-used peaks are sampled;
WDDM can saturate that counter at capacity, including in the pre-v2 baseline. A
saturated counter cannot establish spare residency headroom or exclude driver
paging. CPU zero values are smoke results, not GPU measurements.

`device_used` is computed from CUDA's `total - free` estimate. The free value is
reported by the OS and can change around allocations in other threads or processes,
as described in the [NVIDIA memory API documentation](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEM.html).
Qualification still requires exact raw equality; this caveat does not normalize
the counter or excuse a failed gate. Failed attempts remain recorded separately.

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
.\.venv\Scripts\python.exe benchmarks/run_full_validation_suite.py --output-dir local_checkpoints/v6_hardware_signoff
.\.venv\Scripts\python.exe benchmarks/benchmark_adapter_bundles.py
.\.venv\Scripts\python.exe benchmarks/benchmark_full_model_sessions.py
.\.venv\Scripts\python.exe benchmarks/benchmark_v3_runtime.py
.\.venv\Scripts\python.exe benchmarks/benchmark_v4_engine.py
```

Set `MOE2COUNCIL_TEST_REAL_WEIGHTS=1` for the isolated real intent/bundle/CLI/server
regressions. Keeping parent and subprocess checkpoints alive simultaneously can
exceed 6 GB, so real CLI tests should use an otherwise GPU-idle test process.
Run artifacts live under ignored per-run directories; the final signoff embeds
stage data. CI targets Ubuntu/Windows Python 3.11 with CUDA hidden, runs pytest
(including real localhost mock health/completion/SSE checks), both CLI help commands
and the scripted mock serving demo. It cannot certify native hardware behavior.

The final signoff driver now includes CPU/native discovery, isolated real-weight
intent/bundle/CLI/HTTP/sampling/text/checkpoint/session tests, both CLI help commands,
and the bundle, HTTP and v3/v4 benchmark stages (30 stages total). CI also explicitly smokes metrics,
dashboard, seeded sampling and terminal SSE usage on mock CPU serving.
Its subprocess environment clears inherited real-weight opt-ins for general discovery
to avoid keeping a parent checkpoint alive while a CLI subprocess loads another.
V4 CPU smokes explicitly exercise JSON schemas, tools, INT8 host frames and NREM
rollback. Latest stage data are retained in full; prior attempts retain compact
provenance/failure metrics and SHA-256 digests rather than nested raw datasets.
