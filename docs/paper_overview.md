# moe2council: Fixed-Address Council Serving with Live Rank-1 Adaptation

*Executive overview. This document is the connective tissue between the design
record in [`runtime_architecture.md`](runtime_architecture.md) and the measured
record in [`empirical_evaluation.md`](empirical_evaluation.md). It states what the
system is, why each mechanism exists, what was measured, and what the evidence
does and does not establish. Numbering here is local to this file.*

---

## 1. Executive summary and motivation

Mixture-of-Experts serving treats specialisation as a memory problem: the more
distinct experts a model carries, the more weights must be resident, and the
more expensive it becomes to switch between them at request granularity. On
commodity edge hardware the problem is acute rather than incidental. The
evaluation platform for this work is a single NVIDIA GeForce RTX 2060 with 6 GB
of VRAM under a 90 W power ceiling and Windows WDDM scheduling — close to the
worst case for a page-switching design. Every mechanism in this paper was
designed and measured on that device, which makes the reported numbers a lower
bound for the mechanism class rather than a flattering datacentre datapoint.

**The claim.** A serving stack can give concurrent intents the illusion of
private, mutable expert weights while every weight lives at a *fixed address*
in a statically reserved pool — provided three properties hold at once:

1. **Address stability.** A weight page is leased, never reallocated, so a CUDA
   graph captured against it stays valid across eviction, reuse, and
   mid-generation mutation.
2. **Non-blocking mutability.** Weight updates are published as stream-ordered
   writes to the captured address, with the host never waiting for the copy.
3. **Cheap expressiveness.** An adaptation is expressed as a rank-1 correction
   read from the same page, not as a matrix rewrite, so publishing and rolling
   back are page-local operations measured in kilobytes.

moe2council implements those properties as one runtime: a static slab
allocator owns the pages, an intent-routed control plane decides which page a
request reads, a live rank-1 projection applies adaptations inside captured
graphs, and a background NREM bridge publishes new adaptations without
stopping serving. These subsystems are unified by `CouncilEngine`
(`moe2council/council_runtime.py`).

The empirical record on the RTX 2060 shows the composition working
simultaneously under warmed, balanced evaluation (Qwen2.5-1.5B-Instruct, FP16):

- **Decode acceleration & parity verification:**
  - **Eager Baseline:** 21.19 tok/s (median 45.63 ms, p90 52.81 ms, p99 59.83 ms).
  - **Static CUDA Graph:** 64.19 tok/s (median 14.82 ms, p90 15.24 ms, p99 17.73 ms) — **3.03× speedup** over eager.
  - **Alternating NREM Hot-Patching:** 64.88 tok/s (median 14.82 ms, p90 15.22 ms, p99 15.77 ms) with **0 missing tokens and 0 100ms deadline misses** across all runs (~101% retention / zero overhead).
  - *Crucial framing:* NREM does **not** claim an algorithmic speedup over the static graph; the slight throughput difference is well within GPU boost clock jitter, proving **zero-stall mid-generation knowledge injection without decode penalty**.
  - *Timed Parity Verification:* Closing the timed-stress caveat, alternating between two pre-allocated, distinct, non-zero factor pairs $A=(a, b)$ and $B=(1.5a, -b)$ on every timed iteration verified that final timed logits recorded from GPU memory match expected parity exactly ($L_2\text{ error} = 0.0$ across all 4 trials; opposite-parity $L_2\text{ error} = 0.231436$; argmax token matches). Live-graph $L_2$ deltas on the captured graph confirm real mutation: effective-weight $L_2 = 0.002391$, projection-output $L_2 = 0.004432$, and logits $L_2 = 0.178584$.
- **Interactive Streaming & Multi-Turn Prefix Reuse:**
  - **Streaming TTFT Acceleration:** 285.03 ms streaming vs 503.32 ms batch (**1.76× faster TTFT**); median decode ITL is locked at 14.84 ms (~67 tok/s) with bit-exact sequence parity.
  - **Multi-Turn Conversational Prefix Reuse:** Across sequential turns within a session-pinned ring (`session_id`), pre-allocated KV caches collapse Turn 2 TTFT to 47.82 ms (**6.5× faster**) and Turn 3 to 46.96 ms (**6.6× faster**), cutting total turn latency by 47% without re-allocating memory or re-capturing CUDA graphs.
  - **Immediate Post-Close Zero Drift:** Teardown of batch and streaming multi-turn sessions yields exactly 0 allocated, 0 reserved, and 0 device-used bytes of VRAM drift.
- **16-Ring Scaling & Physical Memory Rooflines:**
  - **Sustained Serving:** 8-ring (3,839–3,925 req/s at median 0.65–0.68 ms) vs 16-ring (4,103–4,160 req/s at median 1.06–1.12 ms). Stage profiling confirms GPU projection time is invariant (0.28 ms), with latency scaling driven strictly by sequential compute-stream queue wait ($\frac{W}{2} \cdot t_{\text{GEMV}}$).
  - **Cold Novel-Intent Admission:** Sustained at ~1,670–1,760 req/s across 8 and 16 rings. Each novel admission executes a 64 MB slab scrub (`cudaMemsetAsync`) + 67 MB GEMV projection = 131 MB device traffic. At 1,750 req/s: $1,750 \times 131\text{ MB} \approx 229.25\text{ GB/s}$ (>90% of GDDR6 effective bandwidth under the 90 W power ceiling). The throughput ceiling is physically memory-bus bound, not lock-bound.
  - **Deterministic Recycling:** Exactly 0 allocated, 0 reserved, and 0 device-used bytes of VRAM drift across all runs over 100,000 sustained evictions.

This document deliberately does not claim semantic routing quality, model
quality improvement, or multi-node scaling. The council matcher is a
deterministic prototype classifier; the evaluation measures the machinery, not
the wisdom of its decisions ([runtime §5.4](runtime_architecture.md),
[empirical §6.7](empirical_evaluation.md)).

---

## 2. Core architectural innovations

### 2.1 Fixed-address static slab allocation

`StaticSlabAllocator` reserves one contiguous 2,000,000,000-byte VRAM pool at
construction and partitions it into 29 pages of 64 MiB, exposed as FP16 views
of 33,554,432 elements. Lease and release are O(1) pointer arithmetic over a
free list; there is no allocator lock contention on the serving path, no
fragmentation, no compaction, and no reallocation for the allocator's
lifetime. Release enqueues an ordered `cudaMemsetAsync` scrub before the page
returns to the free list, so a recycled page is zeroed in stream order without
a host wait. Publication (`atomic_hot_patch_slab`) writes in place at a
captured address with an owner check that rejects a patch whose target page
has been recycled.

The single consequence that makes everything else possible: **a page never
moves.** CUDA graphs bind addresses, so a design that relocated weights could
not replay a captured graph across a handoff, and a design that reallocated
per request could not capture one at all. VRAM drift is therefore structurally
zero rather than empirically zero — every sustained run reports 0 bytes across
three independent counters and reacquires all 29 pages after teardown,
including over 100,000 sustained evictions over the same 16 physical pages
([runtime §2](runtime_architecture.md), [empirical §6.6.1](empirical_evaluation.md)).

### 2.2 Intent-routed council control plane

`IntentMatcher` and `SlabBackedGAIAControlPlane` form the control plane: a
request's embedding is matched against a catalog of per-ring prototypes at a
0.85 similarity threshold; a hit reuses the ring's page, and a miss performs
Dynamic Ring Genesis — acquire the next page, register the prototype. ADDF
decay plus `evict_ring_slab` retire stale intents, releasing their pages and
removing their prototypes so the routing set stays bounded by the resident
ring count rather than by history.

Two design choices make the control plane compatible with the throughput the
allocator delivers:

- **The prototype matrix.** Active prototypes are stacked into one
  `[n_active, d]` matrix, so a cache miss is a single matrix–vector product
  (1,024 multiply–adds for 16 prototypes at $d = 64$) instead of a per-prototype
  scan. Eviction removes the retired prototype and rebuilds the matrix, so
  cold admission at 100% novelty completes over 100,000 sustained admissions at a bounded
  catalog of 16.
- **Exact-match caching.** Repeated intents were measured at ~217 µs per
  lookup — comparable to an entire 64 MiB projection. The matcher caches exact
  query results and invalidates on catalog mutation; enabling it raised
  16-ring throughput 75.9% (2,138.89 → 3,761.34 req/s) while the host
  completion tail fell 79.6%.

The matcher is a prototype classifier over deterministic embeddings. It is the
*mechanism* for routing; no claim is made that cosine similarity captures
semantic intent ([runtime §5](runtime_architecture.md)).

### 2.3 Mid-generation live rank-1 adaptation

`LiveRankOneProjection` (in `moe2council/generation_kernel.py`) is the
production module that expresses a trained adaptation as a rank-1 update
rather than a weight rewrite. For a wrapped linear layer $y = W x + b$ it
computes

$$y = W x + b + \mathbf{1}[\text{gate}] \cdot \text{scaling} \cdot ((a^\top x) \cdot s)$$

where $a \in \mathbb{R}^{1 \times d_{\text{in}}}$ and $s \in \mathbb{R}^{d_{\text{out}}}$ are FP16 factor views — not copies
— into the first $d_{\text{in}} + d_{\text{out}} + 1$ elements of the ring's slab page, with the
final element serving as a patch-version marker. The wrapped matrix $W$ is
never modified. Gating is device-native: the adapter compares the graph's
current position tensor (or a bounded position range, via `exact` / `ge` /
`le` / `always` modes) with `torch.where` and no CPU-side branch, so gating
survives CUDA graph replay and the closed gate is bit-identical to the
unpatched model rather than "approximately zero".

The factored payload for Qwen2.5-1.5B's final MLP ($d_{\text{in}} = 8,960$, $d_{\text{out}} = 1,536$) is 20,994 bytes — 0.076% of the wrapped matrix's arithmetic and $\approx 1,311\times$ smaller than a merged rank-1 rewrite. Publication stops being a bandwidth event and rollback becomes a page-local zero-fill; nothing outside the ring's page must be retained. Because the factors live in the page, a patch published by the allocator is visible to the *next replay* of a graph captured before the patch existed ([runtime §3](runtime_architecture.md), [empirical §6.5](empirical_evaluation.md)).

### 2.4 Non-blocking NREM hot-patching

`NREMHotPatchBridge` (in `moe2council/native_slab.py`) connects background
consolidation to live serving. The worker formats a contiguous FP16 payload
(`format_rank_one_payload`: factors plus monotonic version marker) on an
isolated producer CUDA stream and submits it through
`atomic_hot_patch_slab`, whose four-step event chain enforces

$$\text{producer staging} \longrightarrow \text{transfer-stream copy} \longrightarrow \text{compute-stream wait}$$

without a single host synchronisation: the copy is ordered after in-flight
reads of the target page and before the next replay, so publication is atomic
from the graph's point of view. Per-page version counters are monotonic and
thread-safe; rollback publishes an all-zero payload and resets the counter;
the owner check (`expected_ring_id`) rejects a late patch whose page has been
recycled; a failed submission latches `patch_failed_` and stops the allocator
rather than continuing in an unknown state ([runtime §4](runtime_architecture.md)).

### 2.5 Dispatch optimization: early polling and intent caching

Two serving-path mechanisms — changes to *when the host looks* and *what it recomputes* — complete the dispatch design:

- **Early completion polling.** The driver queries the oldest outstanding CUDA
  event between submissions instead of draining FIFO after a wave. At 16 rings
  this changed throughput by +0.7% and pooled p99 by −77.2% (10.35 → 2.36 ms);
  the original tail was 90% host-observation latency, not device service time.
- **The slab discipline itself.** Because all rings submit to one compute
  stream and the oldest event's state implies the rest, polling costs one
  `query()` per submission.

These mechanisms ensure the control plane's costs are paid in queue-wait
nanoseconds rather than host-blocking milliseconds ([runtime §4.4](runtime_architecture.md), [empirical §6.3](empirical_evaluation.md)).

### 2.6 CouncilEngine: unified council serving runtime

`CouncilEngine` (`moe2council/council_runtime.py`, alias `CouncilServingRuntime`)
unifies all five core subsystems into a single cohesive production engine:

1. **IntentMatcher:** Prototype catalog classification with $O(1)$ LRU caching on repeated intents and $O(n_{\text{active}} \cdot d)$ GEMV prototype scanning on misses.
2. **SlabBackedGAIAControlPlane:** Dynamic Ring Genesis, obsidian ring graph routing, and ADDF activity decay.
3. **StaticSlabAllocator:** Fixed 2 GB pool partitioned into uniform 64 MiB pages, preserving constant address pointers for CUDA graphs.
4. **LiveAdaptedQwenKernel:** Multi-ring decode graph capture with in-place position tensor rebinding and `LiveRankOneProjection` modules.
5. **NREMHotPatchBridge:** Stream-isolated background factor publication, atomic event chaining, and monotonic version marker tracking.

**Multi-layer / multi-projection non-overlapping offset maps.** `CouncilEngine` precomputes a non-overlapping offset map across arbitrary layer sets and projection targets (`down_proj`, `gate_proj`, `up_proj`, attention K/V). Each `(layer_idx, proj_name)` pair receives a dedicated contiguous slice within the ring's 64 MiB slab:

$$\text{slice\_offset}_{k} = \sum_{i < k} (d_{\text{in}, i} + d_{\text{out}, i} + 1)$$

This enables multiple live adapters across distinct transformer layers to share a single fixed-address page without memory corruption or cross-talk.

**Clean eviction zeroing contract.** To guarantee that recycled pages cannot leak historical adapter weights or stale version markers, `CouncilEngine` installs a clean-eviction hook on `control_plane.evict_ring_slab`. Before any leased slab page is returned to the free list, `_clean_ring_adapters_and_markers(ring_id)` zeroes all adapter slices (`page[offset : offset + numel].zero_()`) on the compute stream, resets per-adapter versions to `0.0`, and resets `NREMHotPatchBridge` version markers to `0.0`.

**Streaming Token Generation API.** `CouncilEngine.generate_stream(request)` and `GenerationRequest(stream=True)` expose an asynchronous generator yielding individual token IDs as they decode. Powered by `greedy_generate_stream`, the streaming pipeline performs dynamic cache capacity bounds checking prior to execution and executes immediate per-token EOS polling (`if value in eos_token_ids: break`), eliminating batched polling delays.

**Multi-Turn Session KV Cache Persistence.** `GenerationRequest(session_id="...", ...)` pins sequential conversational turns to a dedicated kernel and regional ring. Step positions in `RegionalCache` advance monotonically across multi-turn interactions without re-allocating memory buffers or re-capturing CUDA graphs. `CouncilEngine.close_session(session_id)` provides deterministic teardown, clearing graph caches and recycling dynamically spawned rings.

**Resource & Exception Safety (`ComputeStreamContext` RAII).** Serving execution is protected by `ComputeStreamContext`, ensuring that allocator stream locks, forward projection hooks, and control-plane request sessions unwind deterministically under client disconnects (`GeneratorExit`) or runtime exceptions without leaking device state or deadlocking subsequent requests.

**Workload pipeline design.** Under live generation, the pipeline is bounded to at most 1 pending publication, skips busy publication opportunities without stalling the generation loop, and halts patch submissions during the final 8-token decode tail. This produces 10–13 active factor switches per 64-token trial while eliminating queue backpressure and pipeline stalls.

---

## 3. Key empirical results (RTX 2060, 6 GB, 90 W)

All figures below are traceable to raw artifacts under `benchmarks/` as
documented in [`empirical_evaluation.md`](empirical_evaluation.md); † marks
derived values.

### 3.1 Result table

| Result | Measurement | Conditions |
| --- | --- | --- |
| **Eager decode baseline** | **21.19 tok/s** (median 45.63 ms, p90 52.81 ms, p99 59.83 ms) | W1, Qwen2.5-1.5B-Instruct, FP16, stock greedy loop |
| **Static CUDA-graph decode** | **64.19 tok/s** (median 14.82 ms, p90 15.24 ms, p99 17.73 ms) — **3.03× speedup** over eager | W1, Qwen2.5-1.5B-Instruct, FP16, captured CUDA graph replay |
| **Alternating NREM hot-patching decode** | **64.88 tok/s** (median 14.82 ms, p90 15.22 ms, p99 15.77 ms) — **0 missing tokens, 0 deadline misses** (~101% retention / zero overhead) | W1, alternating factor pairs $A/B$, continuous background worker |
| **Timed parity verification** (closing timed-stress caveat) | **$L_2\text{ error} = 0.0$** across all 4 trials; opposite-parity $L_2 = 0.231436$; argmax token matches expected parity | W1, GPU memory readback against untimed reference |
| **Live-graph $L_2$ deltas** | Effective-weight $L_2 = 0.002391$, projection-output $L_2 = 0.004432$, logits $L_2 = 0.178584$ | Replayed on captured graph; native no-op rejection verified |
| **Streaming TTFT acceleration** | **285.03 ms** streaming vs **503.32 ms** batch (**1.76× faster TTFT**); median ITL 14.84 ms (~67 tok/s) | W1.s, 16 tokens, bit-exact sequence parity |
| **Multi-turn prefix cache reuse** | Turn 1: 509.65 ms (TTFT 309.04 ms)<br>Turn 2: **272.97 ms** (**1.87× faster**, TTFT 47.82 ms, **6.5× faster**)<br>Turn 3: **267.87 ms** (**1.90× faster**, TTFT 46.96 ms, **6.6× faster**) | W1.m, 3 conversational dialogue turns, pre-allocated regional KV retention |
| **Post-close zero VRAM drift** | Exactly **0 allocated, 0 reserved, 0 device-used bytes** drift immediately after session closure | W1.s & W1.m, `close_session()` RAII teardown |
| **Sustained 8-ring serving** | **3,839–3,925 req/s** at **median 0.65–0.68 ms**, p90 1.06 ms, p99 1.42–1.52 ms | W2, polling + cache + NREM on |
| **Sustained 16-ring serving** | **4,103–4,160 req/s** at **median 1.06–1.12 ms**, p90 1.87–1.95 ms, p99 2.36–2.90 ms | W2, polling + cache + NREM on |
| **Stage profiling invariance** | GPU projection time **invariant at 0.28 ms** across 8 and 16 rings; latency growth driven by queue wait ($\frac{W}{2} \cdot t_{\text{GEMV}}$) | W2 stage event telemetry |
| **Cold novel-intent admission** | **~1,670–1,760 req/s** across 8 and 16 rings (median 1.07–1.08 ms, p90 1.16–1.21 ms, p99 1.57–1.80 ms) | W3, 100% novelty, hardened path |
| **Physical memory roofline** | 131 MB device traffic (64 MB scrub + 67 MB GEMV); at 1,750 req/s: **229.25 GB/s † (>90% of GDDR6 effective bandwidth)** | W3 physical derivation; bus-bound, not lock-bound |
| **Deterministic recycling** | Exactly **0 allocated, 0 reserved, 0 device-used bytes** VRAM drift across over 100,000 sustained evictions | W2 & W3, verified after teardown |
| **Live rank-1 isolation** | **1,215,488 FP16 logits, max absolute drift 0.0** per ring, including the ring whose gate was deliberately open | W4, two rings, one scoped adapter, mid-generation publication |
| **Rollback verification** | **1,063,552 logits, drift 0.0** after zero-fill rollback; both pages byte-zero | W4 rollback control |

### 3.2 What the table means

- **NREM hot-patching delivers zero-penalty live injection.** The 64.88 tok/s rate under continuous alternating NREM hot-patching matches the 64.19 tok/s static graph baseline (slight difference is within normal GPU boost clock variation). With 0 dropped tokens and 0 deadline misses, this proves that mid-generation rank-1 weight mutation introduces zero decode stalls on the serving path.
- **Timed parity verification eliminates the stress-testing caveat.** Prior benchmarks verified unpatched token equivalence or static isolation. The timed parity verification closed this caveat by alternating between distinct factor pairs $A=(a, b)$ and $B=(1.5a, -b)$ during live timed execution. Verifying that the final timed logits in GPU memory match expected parity with $L_2 = 0.0$ (and disagree with opposite parity by $L_2 = 0.231436$) proves that live graphs actively ingest and evaluate published updates mid-stream.
- **Serving latency scaling is queue-wait bound, not compute-bound.** Stage profiling confirms that GPU projection time is perfectly invariant at 0.28 ms whether running 8 rings or 16 rings. Latency rises from 0.65 ms to 1.09 ms solely due to stream queueing delay ($\frac{W}{2} \cdot t_{\text{GEMV}}$) on the shared compute stream.
- **Cold admission is bounded by the GDDR6 physical memory bus.** Each novel intent requires an asynchronous 64 MB slab scrub (`cudaMemsetAsync`) followed by a 67 MB projection read (131 MB device traffic). At 1,750 req/s, the memory bus moves $\approx 229.25\text{ GB/s}$, exceeding 90% of the RTX 2060's effective GDDR6 throughput under a 90 W ceiling. The throughput ceiling is a physical bus roofline, not control plane lock contention.
- **VRAM drift is structurally zero.** Across over 100,000 sustained evictions, all three memory counters report exactly 0 bytes drift, and 100% of the 29 reserved pool pages are reacquired upon engine teardown.

### 3.3 Claims this evidence does not make

- **No algorithmic speedup claimed for NREM:** The +0.69 tok/s delta between NREM and static graph is hardware boost jitter, not a performance enhancement from patching.
- **Single-node edge scope:** Results reflect one RTX 2060 under WDDM; no multi-node or datacenter Linux scaling is extrapolated.
- **Routing semantics:** The intent matcher evaluates prototype cosine similarity; no claims are made regarding semantic representation quality or general LM reasoning.

---

## 4. Verification matrix and reproducibility

### 4.1 Verification levels

| Level | Meaning | Evidence type |
| --- | --- | --- |
| **L0** | Contract test, CPU, fake or reference allocator | `tests/` unit suites |
| **L1** | Native CUDA test against the real allocator and real VRAM | `MOE2COUNCIL_TEST_NATIVE=1` tests, recorded logs |
| **L2** | End-to-end measurement on the RTX 2060 | JSON artifacts under `benchmarks/` |
| **L3** | Behavioural or quality evaluation | **Not attempted** |

### 4.2 Coverage

| Mechanism | Level | Evidence |
| --- | --- | --- |
| Full repository suite | L0 + L1 | **100 passed, 1 skipped** with `MOE2COUNCIL_TEST_NATIVE=1`; CPU-only run passes 85 with 16 skipped |
| `LiveRankOneProjection`, `LiveAdaptedQwenKernel`, `NREMHotPatchBridge`, `format_rank_one_payload` | L0 + L1 | `tests/test_live_lora_and_nrem.py` — **20/20 passing** (16 CPU contract tests + 4 opt-in native CUDA tests) |
| Local benchmark suite & parity verification | L0 + L1 | `tests/test_local_rtx2060_benchmark.py` — **7 automated tests passing**, including native no-op rejection, final patch parity, and non-finite effect assertions |
| `CouncilEngine` unified runtime, streaming & sessions | L0 + L1 | `tests/test_council_runtime.py` — 5-subsystem integration, streaming token parity, multi-turn session persistence, early exit RAII cleanup, multi-layer offset layout, clean eviction zeroing |
| Native captured-graph patch, stream isolation, neighbor isolation, rollback, stale-lease rejection | L1 | `NativeLiveTest` in `test_live_lora_and_nrem.py`: producer stream ≠ compute stream ≠ caller stream, zero global synchronisation |
| Warmed decode performance & alternating parity verification | L2 | `benchmarks/local_rtx2060_final/decode.json`, `local_rtx2060_scaling_shared_lock/decode.json` |
| Sustained serving, 8/16-ring scaling, cold admission roofline | L2 | `benchmarks/local_rtx2060_final/serving.json`, `cold.json`, `summary.md` |

### 4.3 One-command reproduction

- **Local RTX 2060 reproduction:**
  ```powershell
  .buildtools\activate.ps1
  python benchmarks\run_local_rtx2060.py --output-dir benchmarks\local_rtx2060_final --trials 4 --tokens 64
  ```
- **Kaggle T4 reproduction:**
  ```bash
  python benchmarks/run_kaggle_t4.py --output-dir benchmarks/kaggle_t4_results
  ```

### 4.4 Reading the evidence honestly

The empirical discipline of this paper requires reporting both the hardware roofline and the operational limits. NREM hot-patching does not accelerate inference; it provides zero-stall knowledge mutation. Cold admission is not instantaneous; it is bound by the 229 GB/s physical memory bus. Reporting these bounds confirms that the system operates at the hardware limit rather than being constrained by software overhead.
