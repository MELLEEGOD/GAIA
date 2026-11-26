# Runtime architecture

## Modular sheet and execution ring (v0.7)

`expert_sheet.py` owns the `.sheet` format: a magic/version prefix, bounded JSON
header protected by SHA-256, a payload checksum, and 64-byte-aligned uniform FP16
cells. Each cell packs gate/up/down and router tensors. Production storage is
`[expert][layer]`; the controlled `layer_major` alternative exists for DMA
comparison. CPU-only loads allocate ordinary host tensors and require no CUDA
runtime or network. No quantized-cell encoding is implemented in this version.

`SheetSlicePlan` coalesces adjacent source/destination spans. An expert-major
column is one span; a layer-major column requires one span per layer. Stitched
rings gather individual cells, coalescing only genuinely adjacent spans.

`ActiveRing` owns K fixed byte columns and a `[layers,K]` FP16 GPU active mask.
Its dedicated publication stream waits for the compute-stream event before
overwriting cells. The compute stream waits for the completed publication event
before consuming the mask or weights. This is an atomic publication boundary for
the owning stream, not a multi-stream concurrent-read protocol. Use one owning
thread and compute stream; do not mutate source sheets while async DMA is in
flight. Invalid descriptors are rejected before copying. File integrity is checked
on load, before any publication.
Repeated requests transfer zero bytes. Residency uses the sheet's Torch mutation
counter, so edits through cell tensor views invalidate cached weights. Raw writes
through NumPy or `.data` aliases are unsupported; they bypass that counter.

`ModularFFN` retains the original anchor and adds every configured slot's
`sigmoid(x @ router / sqrt(hidden)) * SwiGLU(x) * mask`. Slot count, matrix shapes
and launch topology stay fixed. GPU weight views are built once, before capture;
the decode forward has no host-sheet reference. Zero slots, one slot and K slots
share the captured graph. Graph input and position updates use device copies and
fill kernels; public streaming additionally reads token scalars back to the CPU.

`CouncilEngine.enable_modular_ring` is opt-in before creating sessions;
`materialize_ring` is its locked Council publication boundary. The caller supplies
the Column or Stitched plan selected by its routing policy. Publication increments
the weights revision, invalidating shared-prefix reuse. Existing session KV
history remains historical context across mid-session swaps. The legacy LoRA
publisher and serialized checkpoints remain independent. The current HTTP API
continues to expose the legacy LoRA protocol; modular plans use the Python API.

The ring is process-resident across session closes, like common model weights.
After releasing kernels/graphs and engine session storage, close the ring on its
owning stream to release its resources. Full teardown qualification collects
cycles and releases allocator caches; warmed session-close checks do neither.
The primary modular decode table uses the native KV kernel directly, with one KV
slot and no separate 2 GB legacy LoRA pool. A separate combined CouncilEngine
probe includes that pool outside PyTorch when checking the owned VRAM bound.
Complete process teardown also clears PyTorch's per-stream cuBLAS workspace
cache using `torch._C._cuda_clearCublasWorkspaces()` after every graph is closed,
before `empty_cache()`. This private Torch API is used only by the isolated
benchmark teardown; clearing it while another captured graph can replay is unsafe.
Session-close and mid-session swap checks never clear either cache.

Forge uses one residual trainer for LoRA and modular cells. Modular FP32 optimizer
parameters are exported as finite FP16 cells. Gate-only calibration can load a
multi-expert sheet and train all token gates jointly with every expert matrix and
the common model frozen. The local CLI uses a subprocess deadline; the API checks
time at step boundaries. No public test split participates in local training or
the held-out development sanity check.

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
graph captured once against small fixed adapter buffers. Before each
replay, the compute stream copies the selected slab slices into those buffers.
The copy sees ordered NREM updates and also supports pages admitted after capture;
changing the logical ring changes neither graph identities nor GPU allocations.
Managed session slots capture only this staging graph, also copying the selected
base-region factors for no-intent routing. Standalone kernel callers retain the
original per-region capture API. Pretrained K/V copies retain identical dense-model
weights; intent selection changes adapters.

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

One unpadded batch and request-local sampling are supported. `capacity` is the total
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
`2 * (r*(d_in+d_out) + 1)` bytes. For a Qwen MLP (8960/1536), rank 1/4/8/16
uses 20,994 / 83,970 / 167,938 / 335,874 bytes per layer. All 28 rank-16 targets
use 9,404,472 bytes in one 64 MiB slab page. Rank and target layout are fixed
for a kernel. The historical `LiveRankOneProjection` name remains compatible and
now accepts rank-r factors; rank-one vector inputs remain supported.

The forge constructs model layouts on the meta device and validates serialized
bundles through the existing checkpoint schema. PEFT factors use `B @ A * alpha/r`;
different ranks project through QR and a rank-sized SVD. Dense specialist deltas
are read and decomposed one layer at a time on CPU. Neither path loads specialist
weights onto the GPU or adds a mandatory runtime package.

Text routing filters filler words, weights token rows by seed-corpus IDF and
inverse within-prompt frequency, and keeps one sub-centroid per seed. The matcher
scores the maximum cosine per ring; the runner-up for abstention is another ring,
not another prototype of the winning ring. Optional `min_similarity`/`min_margin`
select base Ring 0 without dynamic allocation when evidence is weak. Unset
thresholds preserve dynamic-ring admission. Catalog checkpoints persist prototype
bits, token weights and thresholds; version-1 single-prototype files still load.

The projection adds `engine_scaling * ((x @ A.T) @ B.T)` at its configured gate
(`exact`, `ge`, `le`, `always`, `disabled`). Per-patch scaling is folded into B
before FP16 validation. Markers are metadata, not gates. Use `always` for adapters
active throughout intent-selected turns. Managed exact/ge/le gates use fixed
device trigger/enabled buffers, permitting different session triggers without
recapture. Standalone kernels retain their original fixed-trigger capture behavior.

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

## Feedback micro-updates and rollback

`nrem_updates.py` owns the host history and bounded feedback controller. Each
publication records the complete canonical CPU FP16 adapter prefix, including
partial manual patches, before its GPU transfer. The ledger keeps up to eight versions
per ring, at most 256 records and 32 MiB globally. Eviction drops that ring's
records; checkpoint replacement starts new histories for replaced rings. IDs
never reset within an engine, so an old ID cannot select a recycled ring's state.
Rollback republishes the old factors atomically with a new marker/history ID.
At full rank-16 depth each payload is about 9 MiB, so the global cap can evict a
resident ring's entire history. Feedback then takes a stream-ordered CPU snapshot
of the live slab; rollback still requires an available history ID. The cap is unchanged.

The controller reuses the existing NREM worker implementation in a separate
eight-episode CPU queue, keeping learning off the publisher's queue and avoiding
recursive waits. It retains 64 CPU receipts, no Futures, CUDA events or exception
tracebacks. HTTP shutdown drains feedback before shutting down its publisher.
Prompt/target fields are nonempty and bounded to 4096 characters, with at most
128 tokens each used by the learner. Existing HTTP body and local trust limits
apply; no authentication is added.

One normalized embedding-regression step adjusts B (initializing A only when the
old effective matrix is zero). Its CPU surrogate predicts a normalized target
embedding from the prompt embedding, lifted to projection dimensions. This is
not a token-likelihood training step. FP16 proposals are checked after rounding;
rank-sized Gram matrices bound the actual scaled effective-weight Frobenius
delta across all layers to 0.05, without constructing full weight matrices.
Nonfinite, non-improving or unrepresentable steps fail before publication.

Learning snapshots the publication epoch/revision under the engine lock, then
runs outside it. The publisher checks that pair again inside its existing atomic
transaction. A manual patch, eviction or checkpoint that wins the race causes
the learned update to fail without modifying any layer. Histories and job status
appear in `/v1/council/status` and the dashboard; acceptance is not publication.

## Lifetimes and native dispatch

A per-engine nonblocking generation lock owns model hooks. Kernel contexts restore
original modules on every exit. Streaming retains hooks across yields but releases
the compute submission guard before yielding to the consumer, allowing NREM
publication between tokens. Handoffs are recorded at actual adapter/base selection
points, including transitions from ring 0; only the current turn's records route.
The resolved adapter page remains protected throughout the generation context,
including LRU eviction before the incoming session enters the registry. Evicting
the previous owner cannot remove the incoming request's selected factors.

Retained and offloaded sessions protect base pages and all intent pages they have used.
Shared dynamic pages are released only after the last owning session closes.
Unused/unleased dynamic catalog pages can be evicted at request boundaries;
registered labels require a live resident page. Manual eviction of a leased ring
returns false. Close sessions before recycling captured storage.

A plain `break` does not close a retained iterator. Use `contextlib.closing`,
`iterator.close()`, or `close_session(id)` on the consuming thread. Active
cross-thread close fails explicitly. Managed close scrubs KV/context, counters,
handoffs and graph inputs, then returns the slot to a free list. It retains the
slot's graph and pretrained projection copies as common resident workspace.
Legacy standalone session cleanup destroys its kernel. Close is idempotent.
Scrubbing runs in inference mode even when a different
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
control to the bounded FIFO admission condition. Defaults are eight queued jobs
and a 30-second queued timeout. Only a full/timed-out chat queue returns 429 with
`Retry-After`. Queue order follows validated admission; zero queue capacity
preserves immediate rejection. Queued disconnects are checked every 25 ms.
Only the dedicated admission exception maps to 429. Busy checkpoint controls and
other unavailable resources return 503; they do not masquerade as queue rejection.

The API supports text and function-call JSON/SSE chat, model listing, health, telemetry and
asynchronous bundle jobs. It validates JSON/body size and request types before
inference. `X-Council-Session` retains KV. The server encodes the full transcript
and appends only a matching uncached suffix; incompatible prefixes close/reset
the session. It accounts for the last unevaluated output token automatically.
`X-Council-Intent` overrides body `intent` / `extra_body.intent`; labels, vectors,
and label/embedding objects map to the same engine route.

The installed tokenizer streamer buffers incomplete words/UTF-8; SSE comments keep
writes active while text is buffered. Disconnects close generators and sessions
on their consuming inference thread. Ephemeral sessions close before the terminal
response. Persistent successful sessions remain in GPU or bounded host storage
until explicit close, LRU eviction or shutdown. Active JSON also consumes the
token generator, permitting cancellation at a forward boundary. Already-submitted
CUDA forwards cannot be interrupted midway. Shutdown wakes queued handlers, joins inference, drains the owned NREM worker
and closes retained sessions. An injected engine/model remains caller-owned.
Recent HTTP patch jobs retain bounded CPU status, not CUDA events or tracebacks.

## Sampling and stop buffering

The captured Qwen forward and its greedy argmax remain unchanged. After replay,
`TokenSampler` operates on the last logits with request-local generator state.
Temperature, top-k, shifted-nucleus filtering and repetition masks use device
tensor operations outside capture. Temperature zero with default penalty bypasses
sampling and preserves existing greedy bits. Token delivery still requires host
polling; this is not a claim that the entire generation call is synchronization-free.
Persistent CPU token history mirrors processed KV tokens. The next prompt delta
supplies any previous unevaluated output token once, avoiding double frequency
counts. The HTTP transcript path handles this automatically.

Bias, frequency and presence adjustments run on FP32 post-forward scores. Optional
logprobs describe that effective distribution after temperature, filtering and
constraints (temperature zero retains the pre-argmax distribution). A selected
token outside the top 20 uses -9999; top alternatives may be fewer than requested
when the grammar/filter allows fewer tokens. Metadata reads occur only after token
delivery already synchronizes, never inside graph capture. SSE emits one logprob
record per generated token, including events where word/stop buffering withholds
visible text. Usage counts generated tokens; text stops may hide their text.

`StopBuffer` withholds the longest text suffix that could begin any stop string.
Full matches terminate text at the earliest stop. A partial suffix flushes only at
normal end. Engine/HTTP finish reasons distinguish EOS/text stop from length.
Optional SSE usage follows the finish chunk, precedes `[DONE]`, and has no choices.

## Constrained JSON

`structured_output.py` compiles a supported schema into an incremental byte-level
pushdown grammar. A CPU vocabulary trie covers Qwen ByteLevel BPE and the byte mock;
UTF-8 continuation state survives token boundaries. Token masks are copied into a
fixed request-local GPU buffer after the forward. Captured graph identity and KV
addresses are unchanged. Output property order follows the schema; optional fields
may be omitted, and declared-object schemas generate only declared properties.
Free JSON objects permit arbitrary keys and nested values. Integer/number syntax
excludes NaN/Infinity and conservatively bounds floating exponents/digits so ordinary
client parsers produce finite floats; finite enum literals retain their values.

Every admitted token leaves a grammar prefix with an encodable completion within
the remaining budget. A conservative short completion plan closes the value when necessary;
it samples constrained model tokens rather than appending text after generation.
Budgets too small for the schema fail before slot admission. Structured requests
cannot use text stops that would truncate JSON, and terminate once the value is
complete. Unsupported schema keywords fail rather than being silently ignored.
Limits are depth <16 for schemas, 256 schema nodes, 64 properties/required keys,
128 enum alternatives and 64 KiB encoded enums. Per-request transition/plan caches
are bounded at 4096 entries and token-state tables at four entries. The engine
retains one CPU vocabulary trie; no extra model or attention slot is created.
The HTTP mock uses a byte vocabulary; its checkpoint architecture differs from
the legacy word mock. Default real-model decoding and checkpoints retain their
existing architecture.

## Function calling

`tool_calls.py` validates function definitions, choices and conversation pairing
before admission. SDK history argument strings become parsed objects for Qwen's
cached template, which itself serializes them with `tojson`. Tool response IDs
must match unanswered assistant calls. Ordinary content remains text-only.
The byte mock renders compact tool definitions/envelopes; the real model uses its
own installed chat template. No function is executed by this server.

Named/required calls prefill `<tool_call>` and constrain a JSON envelope with a
known name and its matching argument object. A standalone `anyOf` schema union
supports required selection among functions with different parameter schemas.
Auto mode accepts natural text or Qwen tags; raw UTF-8 decoding preserves token
boundaries instead of waiting for word streaming. Tag prefixes are withheld and
closing tags inside JSON strings are treated as data. Stable call IDs appear once
in initial deltas, and subsequent argument deltas append without repetition.
Noncanonical field order is buffered until it can be safely parsed. Final parsing
rejects duplicate keys, non-finite data, unknown functions, invalid argument
schemas and incomplete calls; a streaming failure emits an error rather than a
successful tool finish. Pure formatting whitespace around calls is suppressed.
Tool JSON is bounded at 64 KiB, calls at eight per message/response, and definitions
at 128 subject to the shared schema-node/context caps. JSON response formatting
with auto constrains content; forced tools own their argument grammar. Logical
session reuse still requires exact templated prefixes, so a changed representation
may cause a safe full-transcript prefill.

## Prompt-lookup verification

`speculative.py` searches 2..4-token suffixes in the bounded prompt/session
history. It proposes up to `speculative_k` (1..8) known continuation tokens. A
single target forward processes the current input plus draft inputs in the same
regional KV slot. Each actual target draw accepts an equal draft or rejects it;
on rejection that same draw is the correction token. This preserves the target
distribution without consuming RNG for unused rows. Penalties, JSON constraints,
logprobs and seeded sampling use the existing sequential sampler.

The native opt-in path captures verification shapes in the existing graph pool
and KV storage, with dynamic positions and full-capacity causal masks. The
default one-token graph identity is unchanged. Shape setup uses unused tail rows,
restores live state, and is excluded from steady-state throughput. Temporary
target activations and bounded graph/logit buffers still consume memory; this is
not a claim that batching has no workspace cost. CPU uses ordinary target batches.
Page/trigger boundaries limit batches; missing matches and uncaptured short native
shapes fall back to the one-token graph. No draft weights or second KV slot exist.

Unaccepted KV/context rows are zeroed and lengths/handoffs rewound on rejection,
EOS, cancellation or close, on the owner compute stream. A weights revision change
between streamed deliveries discards the remaining verified rows before continuing.
The generation lock prevents another request from observing private future rows.
Counters include all target steps in enabled requests, including fallback/prefill.

## Text routing and checkpoint transactions

Text routing mean-pools selected rows of the existing token embedding table on CPU,
normalizes the result, and averages normalized seed vectors. Repeated IDs are
counted deterministically. Separate device-to-CPU and CPU-to-float conversion
avoids a transient GPU dtype-conversion buffer. Explicit intent wins over automatic
latest-user-text routing. Registered text/vector prototypes protect their pages
until explicit eviction. This encoder ignores order and uses no extra model.

Checkpoint version 1 stores canonical JSON state and SHA-256, with base64 raw FP16
factors. It rejects duplicate JSON keys, nonfinite values, malformed shapes/ranks/
layers/markers, incompatible layouts/catalogs and slab overflows before mutation.
Individual bundles preserve neighboring rings; full checkpoints restore catalog,
prototypes, labels/seeds, versions and dynamic cursor. Pretrained weights/tokenizers
and session KV are excluded; model/tokenizer identity remains a deployment input.

Atomic writes fsync the temporary file and replace its destination. Windows sharing
violations receive bounded retries; failures preserve the old file. HTTP paths
require an explicit sandbox root and reject traversal, drives, reserved names,
alternate data streams and escaping symlinks. Publication takes generation, patch,
catalog and compute guards in order, with CPU backup/rollback. A publication epoch
rejects older queued NREM jobs; a separate weights revision invalidates prefix
snapshots after every successful patch, including same-version patches.

## Bounded session and prefix storage

`SessionCacheManager` owns lazy fixed GPU slots (default one), active/offloaded LRU
registries, eight maximum prefix entries and one bounded host byte arena. The host
arena is pinned on CUDA, pageable on CPU, and accounts for the installed Torch
pinned allocator's power-of-two rounding. Default cap is 256 MiB; frame count also
respects eight maximum offloaded sessions plus prefix capacity and scratch. The
byte cap can reduce effective session/prefix capacity. Metadata is separately
bounded; session histories cannot exceed the context limit.

`kv_offload_dtype="fp16"` remains bit-exact. Opt-in `int8` symmetrically quantizes
each token/head vector, using one FP16 scale alongside signed byte codes. Context
and saved logits retain their original precision. CUDA native offload packs all
layer/head rows with one fused kernel and one contiguous D2H transfer; restore
uses one H2D transfer and dequantizes into the same FP16 attention banks. Only
valid rows transfer. The bounded compressed scratch buffer is neither an extra
attention slot nor a draft model. FP16 saturation prevents dequantization overflow.
CPU uses the same row format with a reference tensor codec. INT8 requires FP16
attention storage and even head dimensions; it is lossy and can change tokens.
`host_compression_ratio` compares complete frame payloads (including scales,
context and logits); `host_saved_bytes` counts payload capacity saved, excluding
allocator rounding. `host_bytes` reports the actual bounded arena reservation.
Pinned allocation size classes can reduce physical savings or admit more frames;
payload savings are not a promise that process RAM falls by the same amount.

Each snapshot contains used per-layer/head KV, context, logits, position, native
length/update/projection/handoff state, selected intent and triggers. Contiguous
per-head copies avoid temporary GPU packing. Scratch frame zero preserves an
incoming host state before freeing its old frame, so a full-pool swap cannot lose
the incoming session. The outgoing LRU session offloads into a data frame; the
same GPU addresses are scrubbed and restored. Source buffers synchronize before
host reuse. Close and eviction scrub host frames. Prefix entries are evicted before
sessions when space is needed. Evicted delta-only clients must resend full input;
HTTP transcript bookkeeping discards stale entries and recovers from full messages.

HTTP extracts an exact leading system/developer token prefix. A miss prefills that
prefix separately and snapshots it before the user suffix; an FP16 hit restores
those same bits. INT8 hits dequantize the cached state. This split on both paths
avoids a prefill-shape numerical mismatch in the FP16 mode.
Keys contain exact token IDs, routed intent, effective triggers and weight revisions.
An optional nonempty `prompt_cache_key` (up to 128 characters) namespaces these
exact keys. It never substitutes for token matching. Named namespaces have
eviction priority over anonymous prefixes; entries within a priority remain LRU.
The field is accepted by the HTTP API and `GenerationRequest`.
Weight changes remove stale entries on the next shared-prefix request. Prefix
admission never evicts a retained session merely to cache an optimization.
`cached_tokens` counts retained or shared-hit tokens, excluding newly computed misses.

## Observability

`/metrics` emits bounded counters, gauges and TTFT/ITL summary sums/counts, with no
unbounded session/ring labels. Request counters describe validated chat admission;
TTFT includes queue wait, and ITL measures server token readiness. Decode tok/s is
the last measured request's post-first-token rate. GPU/host session counts, prefix
hits/misses, rings, successful engine patch publications and three raw VRAM counters
are exposed. `/dashboard` polls status and metrics and posts text-intent registrations;
all values use text content, with no external assets or script dependencies.

## Evidence

The v5 driver adds full-depth rank-16 graph and feedback checks, held-out cached
embedding routing, forge CLI help, offline formal smoke and a sustained full-depth
bundle stage. Its 30-stage qualification records CPU/native pytest 303/409 passes,
337 unittest passes, 16 isolated cached-weight passes and 104 exact-zero raw memory
checks. Two failed cold p99 samples are retained before a qualified unchanged retry.

The v4 driver adds isolated real-weight INT8/JSON/tools/lookup/feedback stages and
`benchmark_v4_engine.py` to the existing qualification. The full-model HTTP stress
also uses one GPU KV slot, comparing independent inactive host snapshots and
restored prefixes rather than requiring separate GPU pointers. Reports retain
complete latest-stage data; prior attempts are compact metadata/failure metrics
plus SHA-256 digests, avoiding recursively embedded historical datasets.

- `test_intent_decode.py`: full-logit/token parity, post-capture admission,
  graph identity and three-counter multi-intent close drift, including cached Qwen.
- `test_adapter_bundles.py`: rank 1/4/8/16 math, all-or-nothing rejection, queued-input
  ownership, cancellation and exact full-depth rank-16 real-weight graph parity.
- `test_adapter_forge.py`: PEFT scaling, QR/SVD projection, sharded CPU extraction,
  corrupt inputs, full-depth pack/load/decode and raw zero native drift.
- `test_router_confusion.py`: distinct modes, margin abstention, checkpoint/HTTP
  compatibility and held-out mock/cached-embedding confusion.
- `test_formal_eval_suite.py`: numeric/code/format/tool scoring, completion and
  timeout guards, offline reports, matched generation settings and native teardown.
- `test_http_server.py`: localhost JSON/SSE, prefix reuse, ring 0, 429, control,
  abort, shutdown, and opt-in real-weight three-counter checks.
- `test_static_slab_allocator.py`: native stream events, scalar/projection parity,
  aliases, bounds, stale ownership, recycling and complete scrub.
- [Evaluation](empirical_evaluation.md) and [hardware signoff](../benchmarks/final_hardware_signoff.md).
