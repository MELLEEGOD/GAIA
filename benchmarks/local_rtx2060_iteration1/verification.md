# Local RTX 2060 loop iteration 1

## Outcome

Not green. The new unified runtime suite exposes three runtime regressions.
The sustained serving/cold-admission measurements pass strict zero end drift.
The NREM decode measurement fails its explicit 100 ms token-gap deadline once.
No runtime/core files or milestone documentation were modified.

## Environment and workloads

- Local NVIDIA GeForce RTX 2060, 6144 MiB, Windows, driver 617.42.
- Native tests enabled with `MOE2COUNCIL_TEST_NATIVE=1`; SM 7.5 build.
- Device 0 only; cached FP16 `Qwen/Qwen2.5-1.5B-Instruct`, no model downloads.
- Serving and all-novel admission: 12 five-second measured windows per resident
  ring count (8 and 16), plus existing six-second warmup per case. These are
  real host-routing-to-completed-slab-projection requests, not full-model serving
  request throughput and not measurements of CouncilEngine concurrency.
- Decode: three trials per condition after an unmeasured warmup of each mode;
  64 fixed tokens, EOS disabled; final-layer nonzero rank-one `down_proj` adapter
  in eager, graph and NREM conditions. NREM republishes identical factors every
  two token completions with distinct version markers, isolating copy jitter
  from changes to model behavior. Alternate trial order limits ordering bias.
- Decode tok/s includes prefill, excludes checkpoint loading and graph capture.
  Token intervals are CUDA-event intervals and include queue/submission gaps.

## Evidence

- `summary.json` and `summary.md`: consolidated serving, cold and verified decode.
- `serving.json`, `cold.json`: complete raw windows, memory boundaries and drift.
- `decode_verified.json`: raw token intervals, version samples and nine trials.
- `decode_verified.log`: successful measurement execution (criteria still FAIL).
- `hardware.csv`: post-measurement hardware snapshot; power limit unavailable.
- `primitive_regressions.log`: 53 primitive/generation/ring regressions pass.
- `../council_runtime_iteration1.log`: 19 engine contracts plus four offline
  benchmark checks; 20 pass, three engine failures, no skips or errors.

The initial runner failed decode verification because it inspected a page manager
from outside its construction stream. That runner defect was corrected. A
diagnostic retry also revealed nested worker submission in the benchmark, which
was removed; greedy token consumption was put on the allocator compute stream.
Only `decode_verified.json` contributes to final decode metrics. Initial failed
and diagnostic artifacts remain preserved, including `summary_initial.json`.

## Runtime regressions requiring the runtime owner

1. `test_native_default_generate_uses_graphs_without_silent_fallback`: calling
   `CouncilEngine.generate` on the normal caller stream silently falls back to
   eager (`compiled_strided_append`) because the engine does not own a non-default
   graph stream. The expected engine is `compiled_append_and_graph_index_copy`.
2. `test_native_multi_projection_patch_and_rollback_preserve_other_slices`:
   native `patch_adapter` ignores the configured adapter layout offset. Patching
   layer 1 `gate_proj` writes the page prefix instead of its own slice; its marker
   remains 0 rather than 8, putting other adapters at risk. Native rollback uses
   the prefix too and must honor the same layout boundary.
3. `test_automatic_versions_advance` (reference backend): automatic patch markers
   stay at 1 instead of advancing to 2 and 3. The CPU path uses `version or 1.0`
   rather than tracking automatic versions.

The native multi-layer six-adapter graph capture/replay, ownership-isolated
single-adapter patch/rollback, routing at cosine similarity exactly 0.85,
novel genesis, page recycling, and gated non-blocking NREM dispatch tests pass.

## Measurement failure and limits

NREM has zero missing tokens, ordered publication, all 32 injected patches
published per trial (final marker 33), and 13/14/13 distinct updated versions
observed while decoding. Nevertheless it has one token gap above 100 ms, with
a worst observed gap of 2543.616 ms. Eager and unpatched graph controls each
also have a multi-second outlier in the third trial. The measurements do not
isolate the cause; attributing that outlier to NREM alone is not justified.
Pooled NREM p99 is 17.963 ms, 0.44% below graph control, which does not negate
the deadline failure. A finite run cannot prove literally zero graph stalls;
there are no video frames or video frame-rate claim in this workload.

Allocated, reserved and device-used end-to-start VRAM drift are all exactly zero
in all four sustained serving/admission cases. Memory is sampled at window
boundaries, not continuously. No production-scale multi-checkpoint sweep or
full-model concurrent-request performance claim is made.
