# Runtime Architecture: Live Rank-1 Projection, NREM Hot-Patching and Intent Routing

*Design document for the runtime mechanisms on branch `swarm-work`.
Numbering is local to this file; it is not a paper section. Every claim here is
anchored to a source file, a test, or a recorded artifact, and each mechanism
carries an explicit verification level. Where a claim is only partly verified,
this document says so instead of describing it as done.*

**Scope.** This document covers the machinery that lets a council of fixed-address
weight pages (a) be routed to by intent, (b) be modified while captured CUDA
graphs read them, and (c) express a trained adaptation as a rank-one update rather
than a weight rewrite. The measurement results these mechanisms produce are in
[`empirical_evaluation.md`](empirical_evaluation.md); this file documents the
contracts, mathematical models, and the plumbing.

---

## 1. Status of the tree

| Mechanism | Implementation | Status at time of writing |
| --- | --- | --- |
| Intent routing | `IntentMatcher`, `SlabBackedGAIAControlPlane.route_intent`, `route`, `evict_ring_slab` in `core/neural_os_control.py` | Implemented; contract and CUDA tests pass; measured end to end |
| Non-blocking NREM hot-patch | `make_hot_patch_task` (`core/wake_sleep.py`), `NREMKnowledgeSeedingWorker` (same file), `atomic_hot_patch_slab` (`moe2council/csrc/slab_allocator.cu`), plus the production bridge `NREMHotPatchBridge` and `format_rank_one_payload` (`moe2council/native_slab.py`) | Implemented at all layers; measured under continuous replay with timed parity verification |
| `LiveRankOneProjection` as a first-class module | `LiveRankOneProjection`, `LiveAdaptedQwenKernel` in `moe2council/generation_kernel.py`; exported from `moe2council/__init__.py` | **Implemented and verified**: L0 contract tests plus opt-in L1 native CUDA tests pass (`tests/test_live_lora_and_nrem.py`, 20/20) |
| Unified Council Serving Engine | `CouncilEngine` (alias `CouncilServingRuntime`) in `moe2council/council_runtime.py`; exported from `moe2council/__init__.py` | **Implemented and verified**: unified runtime integrating all 5 subsystems (IntentMatcher, SlabBackedGAIAControlPlane, StaticSlabAllocator, LiveAdaptedQwenKernel, NREMHotPatchBridge); clean eviction & recycling with factor-slice zeroing; multi-layer / multi-projection non-overlapping offset slicing; streaming token generation API; multi-turn session KV cache persistence; compute stream RAII safety |

The five subsystems above are unified by `CouncilEngine` (alias `CouncilServingRuntime`) in `moe2council/council_runtime.py`:
1. **`IntentMatcher`:** Vector similarity routing with $O(1)$ LRU caching on repeats and $O(n_{\text{active}} \cdot d)$ GEMV prototype scanning on misses.
2. **`SlabBackedGAIAControlPlane`:** Ring genesis, Obsidian ring graph routing, and ADDF activity decay.
3. **`StaticSlabAllocator`:** Fixed 2 GB pool partitioned into uniform 64 MiB pages, preserving constant address pointers for CUDA graphs.
4. **`LiveAdaptedQwenKernel`:** Multi-ring decode graph capture with in-place position tensor rebinding and `LiveRankOneProjection` modules.
5. **`NREMHotPatchBridge`:** Stream-isolated background factor publication, atomic event chaining, and monotonic version marker tracking.

Section 3 documents `LiveRankOneProjection` and `LiveAdaptedQwenKernel`. Section 4 documents `NREMHotPatchBridge` and the event chain. Section 10 documents `CouncilEngine`, including its configuration dataclass, adapter offset table computation, clean-eviction zeroing hook, streaming token generation, multi-turn session persistence, and compute stream RAII context management.

### 1.1 Verification levels used in this document

| Level | Meaning | Evidence type |
| --- | --- | --- |
| **L0** | Contract test on CPU with a fake or reference allocator | `tests/test_e2e_integration.py`, `tests/test_live_lora_and_nrem.py`, `tests/test_council_runtime.py` (no CUDA required) |
| **L1** | Native CUDA test against the real allocator | `MOE2COUNCIL_TEST_NATIVE=1` tests, recorded log |
| **L2** | End-to-end measurement on the RTX 2060 | JSON artifacts under `benchmarks/` |
| **L3** | Behavioural or quality evaluation | *not attempted* |

L0 proves that the Python state machine is correct; it does **not** prove that a
page was patched. Only L1 and L2 touch real VRAM. That distinction is stated
because the L0 suite is the cheapest to run and the easiest to over-read.

---

## 2. The shared substrate: a slab is an address, not a buffer

All three mechanisms inherit the same contract from `StaticSlabAllocator`.

| Property | Value | Consequence |
| --- | --- | --- |
| Pool | one contiguous 2,000,000,000-byte reservation at construction | no reallocation, no fragmentation |
| Page | 64 MiB (`DEFAULT_SLAB_PAGE_BYTES`), FP16 view of 33,554,432 elements | one page = one projection's weight matrix |
| Pages | 29 (`pool_bytes // page_bytes`) | bounds the resident ring count |
| Acquire / release | pointer arithmetic over a free list, O(1) | address of a page never changes while the pool lives |
| Release | `cudaMemsetAsync(page, 0, page_bytes, compute_stream_)`, then the page returns to the free list | scrub is ordered, never awaited by the host |
| Patch | `atomic_hot_patch_slab(page, staging, expected_ring_id=…)` | in-place write to a captured address |

Six invariants follow, and every mechanism in this document depends on them:

1. **Address stability.** A page's pointer is constant for the allocator's
   lifetime. CUDA graphs bind addresses, so a relocated page could not be
   replayed; a non-relocating page can.
2. **Single compute stream.** All rings submit projections to the allocator's
   compute stream. Ordering arguments in §3 and §4 rely on this.
3. **Ownership is explicit.** The allocator tracks `owners_[page_id]`; a patch may
   carry an expected owner and is rejected when the page has been recycled.
4. **The host never waits for device work.** Scrub and patch are enqueued, not
   synchronised. `run_on_compute_stream` exists for measurement and validation,
   not for the serving path.
5. **Zero-fill on release.** A recycled page is zeroed before any later lease
   reads it, so a new ring cannot observe its predecessor's weights.
6. **One writer at a time per page.** Publication is serialised by the port's
   event chain (§4), and the free list cannot hand out a page that is being
   patched because release and patch both order behind the compute stream.

Arithmetic worth keeping at hand: $8,960 \times 1,536 \times 2 = 27,525,120$ bytes is the
Qwen2.5-1.5B final-MLP weight matrix, $\approx 41\%$ of a 64 MiB page; $33,554,432 \times 2 =
67,108,864$ bytes is a full page. The rank-1 form of that same matrix is 20,994
bytes (§3.3).

---

## 3. `LiveRankOneProjection`

*Production module in `moe2council/generation_kernel.py`. This section documents
the implemented class and its integration kernel `LiveAdaptedQwenKernel`; the
L2 behavioural artifacts from the earlier `RingProjection` prototype
(`examples/benchmark_qwen_ring_isolation.py`) and local benchmark suite
(`benchmarks/run_local_rtx2060.py`) provide the empirical backing.*

### 3.1 The layer it wraps, and the equation

For a linear layer $y = W x + b$ the live form keeps $W$ in the ring's page,
unchanged, and adds a rank-one term that is read from the *same* page:

$$y = W x + b + \mathbf{1}[\text{gate}] \cdot \text{scaling} \cdot ((a^\top x) \cdot s)$$

where $a \in \mathbb{R}^{1 \times d_{\text{in}}}$ and $s \in \mathbb{R}^{d_{\text{out}}}$ are FP16 factor views stored in the
page, and the gate selects the decode position (or, in a production router, the
requests that belong to this ring). The module implements exactly this:

```python
delta = F.linear(hidden, self.a) * self.b        # (batch, 1) * (d_out,) -> (batch, d_out)
if self.scaling != 1.0:
    delta = delta * self.scaling
return torch.where(position == self.trigger, base_out + delta, base_out)
```

`torch.where` matters more than it looks: when the gate is closed the output is
`base`, not `base + 0`. That makes the closed path bit-identical to the unpatched
model, which is what the isolation controls in `empirical_evaluation.md` §6.5.3
measure (1,215,488 logits, drift 0.0).

### 3.2 Why factors instead of a merged matrix

| Form | Payload for the final MLP | Copy at 300 GB/s | Rollback |
| --- | ---: | ---: | --- |
| Factored rank-1 ($a$, $s$, marker) | 20,994 B | $\approx 0.07$ µs | write zeros over the factors |
| Merged rank-1 (whole matrix rewritten) | 27,525,122 B (measured) | $\approx 92$ µs | restore a saved copy of the matrix |

The factored form is $\approx 1,311\times$ smaller. Two consequences follow, and they are the
reason to prefer it:

- **Publication stops being a bandwidth event.** A 21 KB copy is invisible next
  to the 67 MB projection that surrounds it; the cost of publishing becomes the
  event chain, not the DMA.
- **Rollback becomes a page-local zero-fill**, not a journal of original weights.
  Nothing outside the ring's page has to be retained, which is what makes the
  "reversible adaptation" claim cheap rather than aspirational.

### 3.3 Page layout

The module uses the first $d_{\text{in}} + d_{\text{out}} + 1$ FP16 slots of the ring's page —
the same layout `format_rank_one_payload` (`moe2council/native_slab.py`) emits
for `atomic_hot_patch_slab`:

| Offset (elements) | Content | Size |
| --- | --- | --- |
| `0 … d_in-1` | $a$, the input-side factor (viewed as $1 \times d_{\text{in}}$) | $d_{\text{in}} \times 2$ B |
| `d_in … d_in+d_out-1` | $s$, the output-side factor | $d_{\text{out}} \times 2$ B |
| `d_in + d_out` | version marker (`0.0` before publication, monotonically increasing after) | 2 B |

For Qwen2.5-1.5B ($d_{\text{in}} = 8,960$, $d_{\text{out}} = 1,536$) that is 10,497 elements =
20,994 bytes. `set_page` accepts either a tensor or an object exposing `tensor_view`, validates the minimum element count, and binds $a$, $b$ and the marker as views — no copy — so a later patch to the page is immediately visible to the module.

### 3.4 Device-native gate semantics

The module's gate is a device comparison, not a host branch. The position is
resolved in this order:

1. `kernel.cache._graph_position` — the device position tensor that graph
   replay updates in place (`fill_`), when a kernel is attached;
2. `kernel.position` — the eager-mode scalar position;
3. absent both, the adapter is a passthrough rather than a wrong gate.

During CUDA graph replay the comparison `position == trigger` (or `>=` / `<=`
for the `ge` / `le` modes) is captured as device work, so the gate survives
replay and the closed path emits `base_out` unchanged. `trigger_mode="always"`
applies the delta at every position; `"disabled"` forces the passthrough.

### 3.5 Multi-ring binding, markers, and rollback

| API | Behaviour |
| --- | --- |
| `pages=list\|dict` | One adapter over several pages; `set_ring(ring_id)` rebinds $a$, $b$ and the marker to the page for that ring (list index or dict key) |
| `get_marker()` / `is_patched` | Zero-copy inspection of the page's version marker |
| `update_marker(v)` | Writes the marker in place (telemetry and verification) |
| `load_factors(a, b, marker=…)` | Copies new factors into the bound page; raises if no page is bound |
| `reset_weights()` | Zeroes factors and marker in the page; the page's `data_ptr()` is unchanged |

### 3.6 Integration: `LiveAdaptedQwenKernel`

`LiveAdaptedQwenKernel(RegionalQwenKernel)` automates attachment:
- **Attachment:** Wraps target linear projections with `LiveRankOneProjection`.
- **Graph capture:** `prepare_decode_graphs()` captures one decode graph per ring with the live adapter active.
- **Lifecycle:** Attachment and restoration are exception-safe: on normal exit or error, the original modules are restored.
- **Verification:** `verify()` reports `live_adapters_count` and validates pointer stability.

---

## 4. Non-blocking NREM hot-patching

### 4.1 Three layers, three latency budgets

| Layer | File | Unit of work | Budget |
| --- | --- | --- | --- |
| Task factory | `core/wake_sleep.py::make_hot_patch_task` | build a contiguous CUDA FP16 staging tensor, call the allocator, return | microseconds to low milliseconds (tensor construction) |
| Worker | `core/wake_sleep.py::NREMKnowledgeSeedingWorker` | run the task on a private asyncio loop in a daemon thread | fire-and-forget; `submit()` returns immediately |
| Allocator | `csrc/slab_allocator.cu::atomic_hot_patch_slab` | enqueue the copy behind two events, return | microseconds; never waits for the DMA |

### 4.2 The event chain

`atomic_hot_patch_slab` is a four-step chain:

| Step | Operation | Hazard it closes |
| --- | --- | --- |
| 1 | if a producer stream is given, record `compute_ready_` on it; make the transfer stream wait | the trainer's writes may still be in flight when the copy starts |
| 2 | record `compute_ready_` on the allocator compute stream; make the transfer stream wait | the copy must not overtake an in-flight read of the target page |
| 3 | `cudaMemcpyAsync` on the transfer stream; record `transfer_done_` | the copy itself |
| 4 | make the compute stream, the producer and the staging-lifetime stream wait on `transfer_done_` | the next replay must not see a half-written page; the staging buffer must not be freed early |

### 4.3 Validation and failure latching

The native method rejects invalid states:
- Unallocated or non-live page.
- Owner mismatch against `expected_ring_id`.
- Staging buffer aliasing the slab pool.
- Stream inside graph capture.
Any validation throw latches `patch_failed_`, halting further allocator operations to protect against state corruption.

### 4.4 Thread and stream topology

```
main thread ──dispatch──► compute stream ──► projections, scrubs, replays
     │                        ▲   │
     │ submit(task)           │   │ wait(transfer_done_)
     ▼                        │   ▼
NREM worker thread ──enqueue──► transfer stream ──► cudaMemcpyAsync
  (own asyncio loop)                 │
                                     └─ record transfer_done_
```

### 4.5 Production bridge: `NREMHotPatchBridge`

`NREMHotPatchBridge` (`moe2council/native_slab.py`) provides:
- Contiguous FP16 payload packing (`format_rank_one_payload`).
- Dedicated producer CUDA stream management.
- Monotonic, thread-safe version tracking.
- Non-blocking worker dispatch with rollback support.

### 4.6 Workload pipeline design & timed parity verification

To prevent queue bloat and pipeline stalls during live generation, the dispatch loop incorporates a bounded publication pipeline:
1. **At most 1 pending publication:** A thread-safe event flag ensures no more than one patch staging task is queued at any time.
2. **Non-blocking skips:** If the worker or transfer stream is busy, intermediate publication opportunities are skipped without blocking inference.
3. **Tail cutoff:** Patch submissions halt for the final 8 tokens of generation (e.g., token 56 in a 64-token sequence), allowing in-flight transfers to drain.

**Timed Parity Verification:**
In timed trials on Qwen2.5-1.5B, the bridge alternated between two distinct, non-zero factor pairs:
- Pair $A = (a, b)$
- Pair $B = (1.5a, -b)$

Across 4 consecutive trials, 10–13 active factor switches occurred per trial. The final timed logits recorded directly from GPU memory matched the expected parity exactly:
- Expected parity $L_2\text{ error} = 0.0$.
- Opposite parity $L_2\text{ error} = 0.231436$.
- Argmax token matched the expected parity reference.
- Live-graph $L_2$ deltas on the captured graph confirmed active mutation: effective-weight $L_2 = 0.002391$, projection-output $L_2 = 0.004432$, and logits $L_2 = 0.178584$.

---

## 5. Intent routing

### 5.1 Pipeline

```
query embedding ──► IntentMatcher.match
                        │
        ┌───────────────┴────────────────┐
        │ sim ≥ 0.85                     │ sim < 0.85 (or no prototypes)
        ▼                                ▼
   reuse ring_id                 Dynamic Ring Genesis:
   (no allocation)                 acquire_slab(next_dynamic_id)
                                   register_prototype(new_id, embedding)
                                        │
                                        ▼
                               ADDF decay on route()  ──► weight ≤ 0.01
                                        │                    │
                                        │                    ▼
                                        │            evict_ring_slab:
                                        │            release_slab (scrub)
                                        │            remove_prototype
                                        ▼
                               end_request(): all dynamic rings released
```

### 5.2 Complexity and memory roofline

Active prototypes are stacked into a normalized `[n_active, d]` matrix. A miss costs a single matrix-vector product ($16 \times 64 = 1,024$ multiply-adds for 16 rings). Repeated queries hit the $O(1)$ LRU cache.

**16-Ring Scaling & Physical Memory Roofline:**
- Sustained Serving: 8 rings achieve 3,839–3,925 req/s (median 0.65–0.68 ms); 16 rings achieve 4,103–4,160 req/s (median 1.06–1.12 ms). Stage profiling proves GPU projection time is constant ($0.28$ ms), with latency growth governed by queue wait ($\frac{W}{2} \cdot t_{\text{GEMV}}$) on the shared compute stream.
- Cold Novel-Intent Admission: 1,670–1,760 req/s across 8 and 16 rings. Each admission triggers a 64 MB slab scrub (`cudaMemsetAsync`) + 67 MB projection read = 131 MB device memory traffic. At 1,750 req/s:
  $$1,750 \times 131\text{ MB} \approx 229.25\text{ GB/s}$$
  This represents $>90\%$ of effective GDDR6 bandwidth under the 90 W ceiling. The throughput bound is physically memory-bus bound, not lock-bound.

---

## 6. Composition: one request end to end

1. **Encode:** Mean-pool prompt to 64-dimensional embedding.
2. **Route:** `IntentMatcher.match` evaluates similarity; miss triggers Dynamic Ring Genesis.
3. **Replay:** Pre-captured CUDA graph executes projection against fixed slab address.
4. **Decay:** `control_plane.route()` executes ADDF step; rings below threshold are evicted.
5. **Consolidate:** Background NREM worker trains factor update and stages payload.
6. **Publish:** Four-step event chain publishes payload on transfer stream; compute stream waits.
7. **End:** Dynamic rings released; memory scrubbed in stream order.

---

## 7. Verification matrix

| Mechanism | Check | Level | Evidence | Status |
| --- | --- | --- | --- | --- |
| Full test suite | 100 passed, 1 skipped | L0 + L1 | `tests/` unit suites | Passed |
| Slab substrate | page adjacency, exhaustion, pool arithmetic | L1 | `test_static_slab_reuse_and_stream_ordered_patch` | Passed |
| Slab substrate | scrub-on-release, neighbour isolation | L1 | same test (`dirty_count == 0`, neighbour marker intact) | Passed |
| Hot patch | owner check rejects a recycled page | L1 | same test (`"no longer owned"`) | Passed |
| Hot patch | enqueue does not block the caller | L0 / L1 | `TestNonBlocking`, `test_e2e_cuda_hot_patch_non_blocking` | Passed |
| Bridge & payload | monotonic versions, thread safety, non-blocking dispatch | L0 | `test_live_lora_and_nrem.py` (20/20 tests) | Passed |
| Local benchmark suite | final patch parity, schedule balance, no-op rejection, latency quantiles | L0 + L1 | `test_local_rtx2060_benchmark.py` (7 tests) | Passed |
| CouncilEngine core & streaming | 5-subsystem integration, streaming token parity, early exit RAII | L0 + L1 | `test_council_runtime.py` (`test_generate_stream_matches_greedy_generate`, `test_generate_stream_early_break_cleans_up_lifecycle`) | Passed |
| CouncilEngine sessions | Multi-turn KV cache advancement, ring reuse, close_session cleanup | L0 + L1 | `test_council_runtime.py` (`test_multi_turn_session_advances_cache_position_and_reuses_ring`, `test_close_session_cleans_vram_and_recycles_ring`) | Passed |
| Timed parity | alternating factor pairs A/B, exact GPU logit parity | L2 | `local_rtx2060_final/decode.json` ($L_2 = 0.0$) | Passed |
| 16-ring scaling | sustained serving and queue wait scaling | L2 | `local_rtx2060_final/serving.json` | Passed |
| Cold admission | 100,000 evictions, zero VRAM drift, 229 GB/s roofline | L2 | `local_rtx2060_final/cold.json` | Passed |

---

## 8. Open items and resolutions

**Resolved: Timed-stress caveat closed.** Previous benchmarks noted that under high-frequency continuous patching, verify checks did not confirm active mid-stream mathematical ingestion during the timed window. This caveat is now completely closed: the timed parity verification alternated between distinct factor pairs $A=(a, b)$ and $B=(1.5a, -b)$ during live timed execution, demonstrating bit-exact $L_2 = 0.0$ parity against the consumed factor set and measurable separation ($L_2 = 0.231436$) against opposite parity, alongside live-graph $L_2$ deltas (weights 0.002391, projection 0.004432, logits 0.178584).

**Resolved: Unified CouncilEngine & Streaming API.** The subsystems are unified under `CouncilEngine`. Streaming autoregressive generation (`generate_stream`), multi-turn KV cache persistence (`session_id`), and RAII compute stream lock protection ensure production-grade ergonomics and zero resource leakage.

**Resolved: Multi-adapter layout.** Contiguous non-overlapping offset maps allow multiple adapters across arbitrary layers to share fixed-address slab pages without cross-talk.

**Known constraint: Memory bus roofline.** Cold admission at 1,750 req/s operates at $>90\%$ of GDDR6 memory bandwidth under the 90 W power ceiling. Any further increase in cold admission throughput would require multi-page scrub batching or hardware bandwidth expansion.

---

## 9. File map

| Concern | File | Notes |
| --- | --- | --- |
| Unified Council Serving Engine | `moe2council/council_runtime.py` (`CouncilEngine`, alias `CouncilServingRuntime`, `CouncilEngineConfig`, `GenerationRequest`, `GenerationResult`) | Unified runtime integrating all 5 subsystems; streaming token generator; multi-turn session persistence; clean eviction & recycling; multi-layer / multi-projection adapter slicing |
| Allocator, scrub, event chain | `moe2council/csrc/slab_allocator.cu`, `slab_allocator.h` | native source of truth |
| Python allocator handle | `moe2council/native_slab.py`, `moe2council/slab_allocator.py` | JIT load, contract |
| Live rank-one module & streaming | `moe2council/generation_kernel.py` (`LiveRankOneProjection`, `LiveAdaptedQwenKernel`, `greedy_generate`, `greedy_generate_stream`) | fixed-address factors, device-native gating, multi-ring rebinding, streaming token generation |
| Patch bridge | `moe2council/native_slab.py` (`NREMHotPatchBridge`, `format_rank_one_payload`) | producer stream, monotonic version markers, async submission, rollback |
| Routing | `core/neural_os_control.py` (`IntentMatcher`, `SlabBackedGAIAControlPlane`) | threshold, cache, genesis, eviction |
| Background consolidation | `core/wake_sleep.py` (`NREMKnowledgeSeedingWorker`, `make_hot_patch_task`, `WakeSleepScheduler`) | thread and task factory |
| Graph replay | `moe2council/generation_kernel.py` (`RegionalQwenKernel`, `RegionalKVCache`) | captures addresses, sets `_graph_position` |
| Local benchmark suite & parity runner | `benchmarks/run_local_rtx2060.py`, `tests/test_local_rtx2060_benchmark.py` | timed parity verification, decode schedule, automated proof tests |
| Executive overview | `docs/paper_overview.md` | links this document to [`empirical_evaluation.md`](empirical_evaluation.md) |

---

## 10. Unified Council Serving Engine — `CouncilEngine`

`CouncilEngine` (alias `CouncilServingRuntime`) in `moe2council/council_runtime.py`
is the production unified serving runtime that ties all five moe2council subsystems into
one request path:

1. **IntentMatcher:** Prototype catalog classification with $O(1)$ LRU caching on repeated intents and $O(n_{\text{active}} \cdot d)$ GEMV prototype scanning on misses.
2. **SlabBackedGAIAControlPlane:** Dynamic Ring Genesis, obsidian ring graph routing, and ADDF activity decay.
3. **StaticSlabAllocator:** Fixed 2 GB pool partitioned into uniform 64 MiB pages, preserving constant address pointers for CUDA graphs.
4. **LiveAdaptedQwenKernel:** Multi-ring decode graph capture with in-place position tensor rebinding and `LiveRankOneProjection` modules.
5. **NREMHotPatchBridge:** Stream-isolated background factor publication, atomic event chaining, and monotonic version marker tracking.

### 10.1 Configuration & Request Signatures

`CouncilEngineConfig` defines the engine parameters:

| Field | Default | Meaning |
| --- | --- | --- |
| `capacity` | 512 | KV cache capacity per ring |
| `page_size` | 16 | Tokens per KV page |
| `regions` | 3 | Number of static base rings |
| `backend` | `"native"` | `"native"` (CUDA) or `"torch"` (CPU fallback) |
| `slab_page_bytes` | `DEFAULT_SLAB_PAGE_BYTES` (64 MiB) | Slab page size in bytes |
| `eviction_threshold` | 0.05 | ADDF weight below which a ring is evicted |
| `target_layers` | `(-1,)` | Layer indices receiving live adapters |
| `target_projs` | `("down_proj",)` | Projection names receiving live adapters |
| `target_submodule` | `None` | Optional submodule override for projection lookup |
| `trigger_mode` | `"exact"` | Position-gate mode (`exact`, `ge`, `le`, `always`, `disabled`) |
| `scaling` | 1.0 | Rank-1 delta scaling factor |
| `device` | `None` | Torch device; auto-detected CUDA when `None` |
| `max_new_tokens` | 64 | Generation length |
| `eos_token_ids` | `()` | EOS token ids for early stopping |

`GenerationRequest` encapsulates generation input and execution modes:

```python
@dataclass
class GenerationRequest:
    prompt: Optional[str] = None
    input_ids: Optional[torch.Tensor] = None
    query_embedding: Optional[Sequence[float]] = None
    intent_label: Optional[str] = None
    max_new_tokens: Optional[int] = None
    trigger: Optional[int] = None
    eos_token_ids: Optional[Sequence[int]] = None
    stream: bool = False
    session_id: Optional[str] = None
```

### 10.2 Multi-layer / multi-projection non-overlapping offset maps

`CouncilEngine._calculate_adapter_layout()` computes a non-overlapping contiguous offset map across configured `(layer_idx, proj_name)` targets:

$$\text{offset}_{0} = 0$$

$$\text{numel}_{k} = d_{\text{in}, k} + d_{\text{out}, k} + 1$$

$$\text{offset}_{k+1} = \text{offset}_{k} + \text{numel}_{k}$$

| Offset (elements) | Content | Size |
| --- | --- | --- |
| `offset … offset + d_in - 1` | $a$, the input factor ($1 \times d_{\text{in}}$) | $d_{\text{in}} \times 2$ B |
| `offset + d_in … offset + d_in + d_out - 1` | $s$, the output factor ($d_{\text{out}}$) | $d_{\text{out}} \times 2$ B |
| `offset + d_in + d_out` | Version marker (`0.0` before publication, monotonic after) | 2 B |

Each target adapter slice is mapped into the ring's 64 MiB page view. Because $33,554,432$ elements are available per page, hundreds of distinct layer and projection adapters can coexist within a single ring page without cross-talk.

### 10.3 Clean eviction zeroing contract

When dynamic rings are evicted by the control plane, `CouncilEngine` enforces deterministic sanitization before releasing the slab page to the free list.

`_install_clean_eviction_hook()` wraps `control_plane.evict_ring_slab`:
1. **Factor slice zeroing:** For every registered adapter layout, `page[offset : offset + numel].zero_()` is enqueued on the compute stream (or executed synchronously in CPU mode).
2. **Version marker reset:** Per-adapter monotonic versions in `_adapter_versions` are reset to `0.0`.
3. **Bridge marker reset:** `NREMHotPatchBridge.set_version(page_id, 0)` resets the bridge's tracking counter.
4. **Registry cleanup:** The ring is popped from `_ring_pages`.

This contract ensures that a recycled page handed to a new intent never leaks historical adapter weights or stale version markers.

### 10.4 Streaming token generation API

`CouncilEngine` exposes low-latency streaming generation through:
- `CouncilEngine.generate_stream(request: GenerationRequest) -> Iterator[int]`
- `CouncilEngine.generate(GenerationRequest(..., stream=True)) -> Iterator[int]`

Streaming token generation is powered by `greedy_generate_stream` in `moe2council/generation_kernel.py`:

```python
def greedy_generate_stream(model, input_ids, kernel=None, *, max_new_tokens=64, eos_token_ids=()):
    ...
```

**Key Streaming Mechanisms:**
1. **Dynamic cache bounds checking:** Prior to generation, the generator evaluates:
   $$\text{start\_pos} + \text{input\_len} + \text{max\_new\_tokens} \le \text{cache.capacity}$$
   If the prompt plus generation length exceeds the ring's cache capacity, it raises `ValueError("Prompt plus generation exceeds the cache capacity")` before launching forward passes.
2. **First-token prefill + autoregressive replay:** Step 0 performs the full sequence prefill (caching key/values). Autoregressive decode steps ($step > 0$) replay the captured CUDA graph directly through `kernel.replay_decode(current)`.
3. **Immediate per-token EOS polling:** The generated token is emitted immediately via `yield value`. If `value in eos_token_ids`, generation halts instantaneously (`break`), eliminating the 8-token EOS polling delay present in batched offline benchmarks.

### 10.5 Multi-turn conversational session persistence

For continuous conversational serving, `CouncilEngine` supports session-pinned KV cache retention via `GenerationRequest(session_id="...", ...)`:

```python
# Turn 1
req1 = GenerationRequest(prompt="User turn 1", session_id="user_chat_123")
for token in engine.generate_stream(req1):
    ...

# Turn 2: Reuses KV cache from Turn 1 without re-allocation
req2 = GenerationRequest(prompt="User turn 2", session_id="user_chat_123")
for token in engine.generate_stream(req2):
    ...

# Deterministic cleanup
engine.close_session("user_chat_123")
```

**Lifecycle and Invariants:**
1. **Persistent Session Mapping:** Active sessions are stored in `_sessions[session_id] = {"kernel": kernel, "ring_id": ring_id, "active": True}`. The kernel's `allow_reentry` flag is set to `True`.
2. **Monotonic Cache Retention:** In Turn 1, $N_1$ tokens are cached. In Turn 2, the kernel cache starts at $N_1$, appending the new prompt at `step_positions(prompt_len)` without resetting or re-allocating regional memory banks.
3. **Deterministic Session Teardown (`close_session`):**
   - Calls `kernel.__exit__(None, None, None)` to cleanly remove PyTorch module hooks.
   - Clears CUDA decode graphs (`kernel.decode_graphs = None`) and cache references.
   - If `ring_id >= regions` (a dynamically spawned ring), triggers `self.evict_ring(ring_id)` to scrub and recycle the physical 64 MiB page.

### 10.6 Resource & Exception Safety (`ComputeStreamContext` RAII)

To prevent GPU stream lock deadlocks, leaked hooks, or dangling request sessions during client disconnects or early breaks, `CouncilEngine` establishes strict RAII resource safety:

```python
def compute_stream_context(self):
    if self.device.type == "cuda" and self.backend == "native" and self.allocator is not None:
        return self.allocator.compute_stream_context()
    return nullcontext()
```

During streaming generation, the execution pipeline is protected by nested contexts:

```python
def _stream_generator():
    self.control_plane.begin_request()
    self._active_kernel = kernel
    try:
        with self.compute_stream_context():
            with kernel:
                for token in greedy_generate_stream(...):
                    yield token
    finally:
        self._active_kernel = None
        self.control_plane.end_request()
```

**Safety Guarantees:**
- **Client Disconnects & Early Break (`GeneratorExit`):** When a consumer exits early (e.g. `for token in stream: if condition: break`), Python raises `GeneratorExit` inside the generator. The `finally` block guarantees:
  1. `_active_kernel` is immediately unlinked.
  2. `kernel.__exit__` unregisters forward projection hooks and restores original module pointers.
  3. The allocator's compute-stream lock is released.
  4. `control_plane.end_request()` runs, preventing active-state leakage and unlocking subsequent requests.
- **Exception Resilience:** Any runtime error during prefill or decode triggers the same unwinding, verified in `test_generate_stream_early_break_cleans_up_lifecycle`.

### 10.7 End-to-End CouncilEngine Architecture Lifecycle

```mermaid
flowchart TD
    subgraph Client ["Client Interface"]
        Req["GenerationRequest (stream=True, session_id='...')"]
    end

    subgraph Council ["CouncilEngine Orchestrator"]
        Router["Intent Routing & Session Cache"]
        CSCtx["ComputeStreamContext (RAII Lock)"]
        CleanHook["Clean Eviction & Zeroing Hook"]
    end

    subgraph Subsystems ["Core Subsystems"]
        Matcher["IntentMatcher (Exact Cache + GEMV Matrix)"]
        Slab["StaticSlabAllocator (2 GB Contiguous Pool, 64 MB Pages)"]
        Kernel["LiveAdaptedQwenKernel (CUDA Graphs & Multi-Offset LoRA)"]
        Bridge["NREMHotPatchBridge (Producer Stream & Atomic Event Chain)"]
    end

    Req --> Router
    Router -->|Hit session_id| Kernel
    Router -->|Miss session_id| Matcher
    Matcher -->|Dynamic Genesis| Slab
    Slab --> CSCtx
    CSCtx --> Kernel
    Bridge -.->|Atomic Patch / Zero Fill| Slab
    Kernel --> StreamGen["greedy_generate_stream"]
    StreamGen -->|Token Yield| Client
    Client -->|Early Break / End| CleanHook
```
