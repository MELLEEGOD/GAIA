# System overview and claim boundaries

moe2council is an inference proof of concept combining fixed-address slab leases,
intent-selected low-rank adapters, Qwen2 KV storage, captured decode graphs,
background NREM publication and a local OpenAI-compatible HTTP/SSE server.

## Mechanisms

1. A native 2,000,000,000-byte device pool supplies stable page addresses. Release
   orders a complete scrub and ownership transition against compute submissions.
   Correct lease lifetimes remain necessary for captured graphs.
2. Rank-r factors and a marker use `2 * (r*(d_in+d_out) + 1)` bytes per target.
   Rank 1/4/8 and multiple layers are tested. Base model weights remain resident;
   the adapter adds `scaling * ((x @ A.T) @ B.T)` at configured gate positions.
3. Intent selection owns adapter data independently of chronological KV routing.
   One graph captured against fixed adapter buffers can consume a different
   ring's live slab contents without recapture or switch-time VRAM allocation.
4. Full bundles validate before mutation and publish in one stream-ordered slab
   prefix copy. Producer/transfer/compute fences prevent partial-layer visibility.
   Explicit waits and submission locks still exist; this is not a universal
   lock-free or wait-free implementation.
5. HTTP handlers remain concurrent while one persistent inference thread owns
   generation and CUDA workspaces. Session-prefix checks reuse exact cached input;
   incompatible transcripts reset rather than mixing histories. Disconnect and
   shutdown close retained generators on the consuming thread.

## Implemented and measured

| Capability | Evidence | Boundary |
| --- | --- | --- |
| Embedding/label intent decode | Tiny/real full-logit and token parity; post-capture ring admission | Caller supplies embeddings; this is adapter selection, not a learned semantic encoder |
| Regional full-model decode | Qwen eager/native/graph tests and sustained decode | One unpadded batch, greedy; causal KV remains visible across page handoffs |
| Multi-layer rank-r NREM | Atomic rejection tests; live real-weight rank-4/8 streams and AB/BA benchmark | Synthetic nonzero factors prove mechanism, not improved model quality |
| HTTP JSON/SSE and control | Localhost integration and opt-in cached-weight server tests | Text-only greedy API, 429 overlap guard, no batched scheduler or authentication |
| Persistent multi-session reuse | Interleaved HTTP benchmark, prefix bytes, graph/KV identities and close drift | Multiple retained caches share one serialized generation lane |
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
