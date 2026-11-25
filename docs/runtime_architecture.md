# Runtime architecture

`CouncilEngine` in `moe2council/council_runtime.py` owns the intent matcher, adapter
layouts, slab views, bridge and session registry. `CouncilServingRuntime` remains
an alias. The caller owns the model and may supply an allocator/NREM worker.
The native pool is 2,000,000,000 device bytes; 64 MiB pages give 29 leases outside
PyTorch's caching allocator, so qualification measures device-used memory too.

## Intent and KV ownership

| Decision | Effect |
| --- | --- |
| Intent embedding / registered label | Selects the adapter slab on every request/turn; ring 0 is a valid selection |
| No intent | Keeps base decode routing `(position // page_size) % regions` |
| Chronological token position | Determines context/KV pages; all prior causal KV remains visible |

Intent-selected eager prefill reads that ring's slab views. Decode uses an
additional graph captured once against small fixed adapter buffers. Before each
replay, the compute stream copies the selected slab slices into those buffers.
The copy sees ordered NREM updates and also supports pages admitted after capture;
changing the logical ring changes neither graph identities nor GPU allocations.
The original base-region graphs remain the no-intent decode path. Pretrained K/V
copies retain identical dense-model weights; intent selection changes adapters.

```mermaid
flowchart LR
  R[Request intent] --> M[Matcher or registered label]
  M --> S[Selected live slab]
  N[NREM worker] --> V[Validate complete bundle]
  V --> S
  S --> B[Fixed adapter buffers]
  B --> G[Captured Qwen decode]
  P[Token position] --> K[Session KV pages]
  K --> G
```

One unpadded batch and greedy decoding are supported. `capacity` is the total
session sequence limit. The library takes prompt deltas; the HTTP layer constructs
chat templates and checks transcript prefixes. A turn appends prompt length plus
returned length minus one because the final returned token has not been evaluated.

## Rank-r layout and atomic publication

For target dimensions `d_in`, `d_out`, rank `r`, each contiguous FP16 slice stores:

| Offset | Contents |
| --- | --- |
| `0 .. r*d_in-1` | A, row-major `[r, d_in]` |
| `r*d_in .. r*(d_in+d_out)-1` | B, row-major `[d_out, r]` |
| `r*(d_in+d_out)` | FP16 version marker |

Slices concatenate across configured layer/projection targets. A slice uses
`2 * (r*(d_in+d_out) + 1)` bytes. For a Qwen final MLP (8960/1536), rank 1/4/8
uses 20,994 / 83,970 / 167,938 bytes per layer. Rank and target layout are fixed
for a kernel. The historical `LiveRankOneProjection` name remains compatible and
now accepts rank-r factors; rank-one vector inputs remain supported.

The projection adds `engine_scaling * ((x @ A.T) @ B.T)` at its configured gate
(`exact`, `ge`, `le`, `always`, `disabled`). Per-patch scaling is folded into B
before FP16 validation. Markers are metadata, not gates. Use `always` for adapters
active throughout intent-selected turns; position/trigger configuration is part
of capture and should remain fixed during a retained graph's lifetime.

`patch_bundle` validates every target, shape, rank, duplicate, finite FP16 value,
marker and slab bound before queueing work or changing version state. Queued work
owns its CPU payloads, so caller mutation cannot change a pending publication.
Full bundles assemble on CPU and upload once from pinned host memory. Partial
updates take an ordered snapshot to preserve other configured slices. Native
publication copies the complete prefix once through the producer/transfer/compute
event chain; a generation forward cannot observe a partially published bundle.
CPU fallback publication and forwards share a lock.

Published host counters update after successful submission; automatic versions
advance from published state. Explicit versions override them, and FP16 markers
round large values. With an NREM worker, asynchronous calls return a Future;
`wait=True` waits for its task and returns the CUDA event. Synchronize that event
when explicit host completion is needed. `get_marker` uses the compute stream.
Rollback goes through the same transaction path and preserves neighboring targets.
Raw external writes are outside this engine transaction/ownership contract.

## Lifetimes and native dispatch

A per-engine nonblocking generation lock owns model hooks. Kernel contexts restore
original modules on every exit. Streaming retains hooks across yields but releases
the compute submission guard before yielding to the consumer, allowing NREM
publication between tokens. Handoffs are recorded at actual adapter/base selection
points, including transitions from ring 0; only the current turn's records route.

Retained sessions pin base graph pages and all intent pages they have used.
Shared dynamic pages are released only after the last owning session closes.
Unused/unleased dynamic catalog pages can be evicted at request boundaries;
registered labels require a live resident page. Manual eviction of a leased ring
returns false. Close sessions before recycling captured storage.

A plain `break` does not close a retained iterator. Use `contextlib.closing`,
`iterator.close()`, or `close_session(id)` on the consuming thread. Active
cross-thread close fails explicitly. Close clears graphs, KV, adapter views and
cycles and is idempotent. Scrubbing runs in inference mode even when a different
thread originally created the page. The native compute stream comes from the
runtime-owned pool so cached tensors can outlive an allocator without naming a
destroyed stream.

Native slab dispatch also provides compute-bound completion events, checked
FP16 scalar initialization, and checked ATen/cuBLAS projection submission.
Events retain their allocator and record/query/wait in C++; scalar writes check
bounds, finiteness and optional ring ownership before enqueueing. Projection calls
require the compute context, validate dtype/device/shape/aliasing/lease ownership,
and retain PyTorch storage through its stream. Release atomically orders the full
page scrub and free-list transition against submissions. The sustained workload's
`--python-dispatch` retains the former Python path for comparison; absent native
methods fall back to the existing Torch path. CPU serving does not load the extension.

## HTTP/SSE ownership

`moe2council/http_server.py` uses `ThreadingHTTPServer`. Request handlers serve
health/status/control concurrently, while one persistent inference worker owns
GPU generation and its reusable CUDA/cuBLAS workspaces. A nonblocking guard returns
429 with `Retry-After` instead of queueing overlapping generations.

The API supports text-only JSON/SSE chat, model listing, health, telemetry and
asynchronous bundle jobs. It validates JSON/body size and request types before
inference. `X-Council-Session` retains KV. The server encodes the full transcript
and appends only a matching uncached suffix; incompatible prefixes close/reset
the session. It accounts for the last unevaluated output token automatically.
`X-Council-Intent` overrides body `intent` / `extra_body.intent`; labels, vectors,
and label/embedding objects map to the same engine route.

The installed tokenizer streamer buffers incomplete words/UTF-8; SSE comments keep
writes active while text is buffered. Disconnects close generators and sessions
on their consuming inference thread. Ephemeral sessions close before the terminal
response. Persistent successful sessions stay resident until explicit Python close
or shutdown. Shutdown stops handlers, joins inference, drains the owned NREM worker
and closes retained sessions. An injected engine/model remains caller-owned.
Recent HTTP patch jobs retain bounded CPU status, not CUDA events or tracebacks.

## Evidence

- `test_intent_decode.py`: full-logit/token parity, post-capture admission,
  graph identity and three-counter multi-intent close drift, including cached Qwen.
- `test_adapter_bundles.py`: rank 1/4/8 math, all-or-nothing rejection, queued-input
  ownership, cancellation and live two-layer real-weight publication.
- `test_http_server.py`: localhost JSON/SSE, prefix reuse, ring 0, 429, control,
  abort, shutdown, and opt-in real-weight three-counter checks.
- `test_static_slab_allocator.py`: native stream events, scalar/projection parity,
  aliases, bounds, stale ownership, recycling and complete scrub.
- [Evaluation](empirical_evaluation.md) and [hardware signoff](../benchmarks/final_hardware_signoff.md).
