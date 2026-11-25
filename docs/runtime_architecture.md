# Runtime architecture

The public runtime is `moe2council/council_runtime.py`; `CouncilServingRuntime` is
an alias of `CouncilEngine`. The package is `moe2council/`, not `src/`.

## Ownership and routing

`CouncilEngine` owns the intent matcher, slab control plane, adapter layouts,
ring-page views, bridge and persistent-session registry. The caller owns the model
and may supply an allocator or NREM worker. Worker lifecycle remains the caller's
responsibility. The native pool is 2,000,000,000 bytes; default 64 MiB pages yield
29 leases. This allocation is outside the PyTorch caching allocator, so hardware
qualification also measures device-wide used memory.

Two routing policies coexist:

| Policy | Implementation | Effect |
| --- | --- | --- |
| Intent catalog | `IntentMatcher`, `SlabBackedGAIAControlPlane.route_intent` | Reuse a matching prototype, or acquire/register a novel dynamic page below the default .85 similarity threshold |
| Full-model decode | `RegionalQwenKernel`, `LiveAdaptedQwenKernel` | Base region = `(position // page_size) % regions`; all preceding KV tokens stay visible |

The intent result is request metadata, not graph selection. `regions` controls
base graph count. Dynamic catalog pages are cleaned at control-plane request end;
they are not persistent decode regions. The projection-serving benchmark connects
catalog routing to full-page GEMV probes independently of full-model decode.

`RegionalKVCache` supports one unpadded batch and greedy decoding. Beam reordering
raises `NotImplementedError` by design. `capacity` bounds the total sequence, not
each region separately. Native KV append uses the kernel's construction stream.

## Adapter layout and publication

For each configured layer/projection, the engine assigns a non-overlapping FP16
slice in each ring page:

| Relative offset | Contents |
| --- | --- |
| `0 .. d_in-1` | input factor `a` |
| `d_in .. d_in+d_out-1` | output factor `b` |
| `d_in+d_out` | version marker |

The adapter computes `base(x) + scaling * (x @ a.T) * b` only at selected token
positions (`exact`, `ge`, `le`, `always`, `disabled`). A closed gate uses
`torch.where` to select base output directly. The base weight remains on the model;
the factor page does not contain that full linear weight. A marker is metadata,
not the enable switch.

`CouncilEngine.patch_adapter` validates projection-specific shapes and formats the
complete payload before changing weights or engine version bookkeeping. Shared
`format_rank_one_payload` validates finiteness after dtype conversion, including
the marker. The lower-level formatter accepts flattened arbitrary two-dimensional
factors; projection-size validation belongs to the engine. Raw tensor writes and
`LiveRankOneProjection.load_factors` are lower-level operations without the full
engine publication contract.

Single-adapter native publication uses `NREMHotPatchBridge` and the allocator's
producer/transfer/compute event chain. An optional worker dispatches publication
in the background. `wait=True` waits; a producer can still wait for compute-stream
submission ownership. Multi-adapter slices use compute-stream copies to preserve
neighbor slices, returning `None`. Automatic host counters advance per accepted
engine submission; explicit versions override them. FP16 markers round larger
values and cannot be assumed to uniquely encode arbitrarily many publications.
Rollback writes zeros. Async worker failures must be observed by draining the
worker; accepted submission is not confirmation of completed publication.

Eviction clears engine factor slices and version markers before native release
scrubs the complete page. Captured graphs require their underlying addresses and
leases to remain valid. Do not manually evict/recycle pages still referenced by a
live kernel, or bypass the allocator's stream-ordering rules.

## Request and session lifecycle

Both generation paths share request preparation. They accept a nonempty `(1, n)`
long-token tensor or a prompt with a tokenizer, a positive integer token count,
and optional EOS IDs. `None` selects defaults; an empty EOS sequence overrides
defaults. Prompt plus requested generation must fit capacity.

A per-engine nonblocking lock rejects overlapping generations before model hooks
are changed. Sessions can alternate sequentially on one engine. Kernel contexts
install attention/projection replacements and an embedding hook, restoring the
original modules on exit. Use one engine per model and do not externally run or
mutate that model during generation.

Streaming is lazy: creating an iterator does not allocate a kernel or session.
The generator holds model-hook ownership across yields, but the native compute
context covers graph preparation and individual `next()` operations only. It is
released before each client-visible yield so a worker can publish a patch while
the client pauses. Native handoff collection runs on the construction stream after
generation; only new turn records are routed, with source ring zero preserved.

A retained iterator is not closed by a plain loop `break`. Use
`contextlib.closing`, `iterator.close()`, or `close_session(session_id)`. Persistent
sessions retain the current iterator; closing a session closes that iterator before
clearing graphs, caches and cyclic references. An active iterator must be consumed
and closed on the same thread. Cross-thread active close fails explicitly.

Session kernels reuse KV pointers and graph captures across turns. Each turn
caches `prompt_length + returned_length - 1` additional tokens; the last output
has not been evaluated. Callers construct prompt deltas and chat templates.
Closing a session is idempotent. Exceptions unwind hooks, request state and the
generation guard; callers close persistent sessions in `finally` to release their
retained caches. Explicit `close_session` performs garbage collection; zero-drift
benchmarks measure immediately after that public close operation, with no extra
post-measurement collection used to determine pass/fail.

## Evidence

- `tests/test_council_runtime.py`: reference/native API parity, versions,
  malformed publication, multi-adapter slices, streaming, retained cancellation,
  failure cleanup, overlap rejection, exhaustion recovery and handoff deltas.
- `tests/test_live_lora_and_nrem.py`: projection math, position gates, bridge
  ownership, native capture and live publication.
- `tests/test_static_slab_allocator.py`: pytest-only native reuse/stream test.
- `tests/test_e2e_integration.py`, `tests/test_gaia_control_plane.py`: pytest-style
  control-plane, worker and integration contracts.
- [Current hardware signoff](../benchmarks/final_hardware_signoff.md) and
  [evaluation scope](empirical_evaluation.md).
