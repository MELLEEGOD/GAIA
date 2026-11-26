# System overview and claim boundaries

moe2council is an inference proof of concept combining fixed-address slab leases,
intent-selected low-rank adapters, Qwen2 KV storage, captured decode graphs,
background NREM publication and a local OpenAI-compatible HTTP/SSE server.

The optional v0.7 path adds non-standalone per-layer SwiGLU residual experts in
a checksummed, pinned `[expert][layer]` host sheet. The original FFN remains the
Anchor FFN. Column or Stitched plans publish into K fixed VRAM columns and a GPU
active mask through a dedicated copy stream; captured decode consumes only those
resident views. All K branches remain in the graph, including inactive slots.
Zero-initialized down matrices give exact base parity. Current cells are FP16;
INT8 expert cells are not implemented. See the
[modular architecture](runtime_architecture.md#modular-sheet-and-execution-ring-v07)
for publication ownership, cache revision rules and legacy compatibility.

## Mechanisms

1. A native 2,000,000,000-byte device pool supplies stable page addresses. Release
   orders a complete scrub and ownership transition against compute submissions.
   Correct lease lifetimes remain necessary for captured graphs.
2. Rank-r factors and a marker use `2 * (r*(d_in+d_out) + 1)` bytes per target.
   Rank 1/4/8/16 and subsets through all 28 Qwen layers are tested. Base model weights remain resident;
   the adapter adds `scaling * ((x @ A.T) @ B.T)` at configured gate positions.
3. Intent selection owns adapter data independently of chronological KV routing.
   One graph captured against fixed adapter buffers can consume a different
   ring's live slab contents without recapture or switch-time VRAM allocation.
4. Full bundles validate before mutation and publish in one stream-ordered slab
   prefix copy. Producer/transfer/compute fences prevent partial-layer visibility.
   Explicit waits and submission locks still exist; this is not a universal
   lock-free or wait-free implementation.
5. HTTP handlers remain concurrent while a bounded FIFO feeds one persistent inference thread.
   Session-prefix checks reuse exact cached input;
   incompatible transcripts reset rather than mixing histories. Disconnect and
   shutdown close retained generators on the consuming thread.
6. Request-local sampling follows the captured forward without changing graph
   addresses. Stop holdback and terminal usage chunks preserve streaming semantics.
7. Text intents pool existing token-table rows on CPU. Checksummed atomic adapter/
   catalog checkpoints preserve committed factors and reject invalid state before publication.
8. Bounded host snapshots multiplex logical sessions onto fixed GPU slots. Exact
   system-prefix snapshots reduce repeated prefill; revisions invalidate stale entries.
9. Optional INT8 host KV rows use per-token/head FP16 scales; live attention stays
   FP16. Named prompt-cache keys namespace/prioritize otherwise exact prefixes.
10. A bounded CPU JSON grammar masks post-forward scores. Tool templates and a
    streaming envelope parser share that validator for forced function arguments.
11. Prompt-lookup drafts are verified by the same target model and existing KV
    slot, with sequential target draws and rewind on rejection/cancellation.
12. Bounded CPU embedding-regression feedback publishes through the atomic bundle
    transaction. Host histories permit factor rollback with new publication IDs.

The v5 preparation adds CPU PEFT import, layer-streamed specialist SVD extraction,
and council packing without requiring PEFT or lm-eval. Routing uses filtered,
IDF-weighted token embeddings and maximum cosine over distinct seed prototypes,
with configurable base-ring abstention. The held-out lexical fixture scores 31/32
on cached Qwen embeddings; this is not broad semantic-router validation.

The matched local formal harness reports HF/Base/Council accuracy and systems
metrics on identical greedy prompts. Its retained eight-case synthetic slice gives
75%/75%/87.5% pass@1 and 15.63/62.67/54.22 steady tok/s. Council alone uses schema/tool
constraints and synthetic adapter factors; no learned-specialist benefit or full
GSM8K/HumanEval/IFEval result follows. Post-close drift is raw; full teardown
separately clears released CUDA/cuBLAS caches. WDDM saturation cannot exclude paging.
The final sustained qualification passes 30 stages after two unchanged cold timing
retries, retaining both failed samples. CPU/native pytest pass counts are 303/409,
unittest 337, isolated cached-weight stages 16, and recorded exact-zero raw
three-counter checks 104. Full-depth Graph/NREM medians are 57.22/56.54 tok/s.

## Implemented and measured

### v6 public task quality

Real 28-layer rank-16 Math/Code rings were selected using separate dev data,
then frozen for a 414-prompt RTX 2060 comparison (seed 42, greedy temperature 0,
repetition penalty 1, 256 tokens, matched prompts/EOS).

| Metric | HF FP16 | GAIA base | GAIA council |
| --- | ---: | ---: | ---: |
| GSM8K exact match | 60/100 | 60/100 | 60/100 |
| HumanEval pass@1 | 87/164 | 88/164 | 60/164 |
| IFEval strict prompts | 35/100 | 35/100 | 35/100 |
| Synthetic JSON/tools | 30/50 | 30/50 | 40/50 |
| Median steady tok/s | 17.64 | 63.07 | 55.03 |
| P99 ITL ms | 86.20 | 22.85 | 38.03 |
| Lookup acceptance | N/A | 41.92% | 33.49% |
| Peak owned bytes | 3,732,930,560 | 5,474,980,864 | 5,474,980,864 |
| Close / teardown drift, all three counters | 0 / 0 | 0 / 0 | 0 / 0 |

The specialist mechanism does not ensure improved quality: council loses 28
HumanEval passes versus base, while the constrained synthetic JSON/tools suite
gains ten. Math/Code dev base/SVD/LoRA was 15/0/19 and 24/24/24, respectively,
out of 24; both selected adapters use aligned LoRA. The simple code dev failed to
predict transfer. Held-out routing was 87/88 versus public 384/414. These public
outcomes did not trigger retuning. Both GAIA runs retain one live GPU slot;
WDDM saturation prevents a claim of free physical headroom or no paging.
The [public report](../benchmarks/public_benchmark_report.md) contains dataset
pins, paired regressions, scoring and timing boundaries; the historical
[v5 sustained signoff](../benchmarks/final_hardware_signoff.md) remains separate.

Final v6 [verification](../benchmarks/public_verification_report.json) records
318 CPU pytest passes, 427 native pytest passes and 355 unittest passes, plus
30/30 sustained stages qualified after one retained cold-latency retry.
All 114 recorded raw three-counter drift snapshots are exactly zero.

### Runtime mechanism evidence

| Capability | Evidence | Boundary |
| --- | --- | --- |
| Text/vector/label intent decode | Tiny/real routing, selected adapter logits, zero encoder VRAM | Weighted pooling ignores token order; no independently trained semantic encoder or broad quality claim |
| Regional full-model decode and sampling | Qwen eager/native/graph tests, fixed-seed batch/stream parity, sustained decode | One unpadded sequence; sampler follows capture, and delivered tokens still require host polling |
| Multi-layer rank-r NREM | Atomic rejection tests; live real-weight rank-4/8 streams and AB/BA benchmark | Synthetic nonzero factors prove mechanism, not improved model quality |
| HTTP JSON/SSE, queue and telemetry | FIFO/full/timeout/disconnect sockets, stop/usage/sampling tests, metrics/dashboard smoke | Text-only, bounded sequential scheduling; no continuous batching or authentication |
| Persistent multi-session and shared prefixes | Three-session exact KV/context restoration, independent graph-logit replay, prefix timing and raw drift | One GPU slot by default; host budget can evict idle sessions, and first use still allocates/captures |
| Adapter/catalog checkpoints | Real rank-4/8 process restart, corruption rejection, atomic replacement and rollback tests | Pretrained model/tokenizer and session KV excluded; architectural checks do not fingerprint all base weights |
| INT8 host KV and named prefixes | Mock/real frame savings, swap timing, graph replay fidelity and raw drift | Lossy and opt-in; pathological contexts can amplify logit error, so FP16 remains default |
| JSON constraints and tool loops | Supported-schema validity, CPU/real HTTP/SSE calls and incremental assembly | Bounded schema subset; the server returns calls for client execution, with no factual-content guarantee |
| Prompt-lookup verification | Exact greedy/seeded token tests, copy-workload speedup and one-slot raw drift | High acceptance helps; low acceptance may be slower, and batch FP16 arithmetic need not produce identical logits |
| Feedback and host rollback | Actual FP16 norm bounds, changed real logits and exact restoration | Embedding-regression surrogate is not language-model backpropagation or evidence of better answers; histories are bounded/volatile |
| Native dispatch optimization | Profiled 8/16-ring/cold probes, scalar/projection/event parity | Projection req/s is separate from language-model or HTTP throughput |
| Hardware qualification | [Latest signoff](../benchmarks/final_hardware_signoff.md) | Profile/status and all three raw counters matter; quick smoke is insufficient |

[Runtime architecture](runtime_architecture.md) defines layout, ownership, gates,
publication and teardown. [Evaluation](empirical_evaluation.md) defines measurement
boundaries and recorded rates. [README](../README.md) gives CLI/API usage.

Fixed storage controls memory ownership; exact-zero drift is an experimentally
checked invariant, not an automatic consequence of fixed addresses. The reported
scope is one RTX 2060 6 GB under Windows WDDM and one cached pretrained checkpoint.
It establishes mechanisms and observed limits, not task quality, a universal
throughput guarantee, or general scaling to other hardware.
