# Overnight engineering log

Baseline: `a4ee294`; work stays on `overnight-polish`. No push. All tests and
benchmarks use `.venv/Scripts/python.exe`, the activated `.buildtools/activate.ps1`,
and `MOE2COUNCIL_TEST_NATIVE=1`. Existing gates remain unchanged.

## 1. Audit and prioritized backlog

Audited the package (`moe2council/`; there is no `src/`), native sources, `core/`,
examples, tests, benchmark drivers, README, three design/evaluation documents,
packaging and CI. No TODO/FIXME feature stubs. `RegionalCache.reorder_cache`
deliberately rejects beam search: this is a single-batch greedy runtime. Empty
exception subclasses and the reference-test inheritance class are intentional.

Priorities, in milestone order:

1. Serving: fail explicitly when real cached weights cannot load; exercise real
   weights, two-turn streaming, patch during token iteration, and exact allocated
   post-close drift. Test early cancellation while retaining the iterator.
2. Failure paths: reject wrong factor dimensions/nonfinite or overflowing payloads
   and markers before mutation; preserve version state on rejected patches;
   exercise slab exhaustion/recovery and session overlap/repeated close.
3. Runtime: validate token limits without treating zero as an omitted value;
   protect model-wide replacement hooks against overlapping requests; preserve
   the original ring zero in handoff records. Verify hot-path changes with quick
   full validation before committing.
4. Packaging/docs: verify editable install and help; correct silent mock fallback,
   mock device claims, CLI flags, routing scope and historical measurement claims.
5. Final: native discovery and sustained validation, inspect raw zero-drift and
   parity gates, record measured results and leave a clean checkout.

The single historical skip is
`StreamingLoaderTest.test_hf_snapshot_blob_links_are_allowed_but_external_links_are_not`:
Windows denies file symlink creation without Developer Mode or symlink privilege.
It is unrelated to CUDA capability. Preserve the real symlink test and skip when
the OS denies it; changing host security settings is outside this repository.

Important invariants: kernel contexts own model replacement hooks; a generator
retains that context across yields; pages must outlive every captured graph that
references them; slab writes use the allocator's compute/transfer ordering;
invalid publication must not mutate weights or version bookkeeping. Intent
matching allocates catalog pages, while decode currently selects base rings by
token position; intent-selected full-model decoding is not implemented.

## Milestone status

- 1: complete. Native baseline: 150 tests, 149 passed, 1 OS symlink skip, 0 failures/errors (42.199 s). Evidence: `benchmarks/overnight_baseline_tests.log`.
- 2: complete — real-weight serving and retained-stream cancellation.
- 3: complete — adversarial validation and failure recovery.
- 4: complete — request and handoff refinement.
- 5: complete — packaging, CI and docs parity.
- 6: complete — sustained hardware signoff and clean final commit.


## 2. Real weights and streaming hardening — complete

Real cached Qwen2.5-1.5B loaded successfully; the baseline CLI completed two turns
with exactly 0 allocated bytes drift (`overnight_real_serving_before.log`). The CLI
now fails on unavailable weights instead of silently substituting mock weights,
avoids the optional Accelerate device-map dependency, and publishes its patch
after the first streamed token (marker 7 checked before continuing). Retained
partially consumed streams are explicitly closed by `close_session`; unstarted
streams allocate no kernel. Weak generator references preserve immediate cleanup.

Added native/reference cancellation regressions and an opt-in real-weight CLI
regression (`MOE2COUNCIL_TEST_REAL_WEIGHTS=1`). Lifecycle suite: 29/29 passed.
Quick full validation with real-weight regression enabled: PASS, 153 tests,
152 passed, 1 OS symlink skip; streaming parity and strict three-counter zero drift
passed; serving/cold/decode gates passed. Evidence: `overnight_m2_signoff.json`
and `overnight_m2_quick.log`. Initial cancellation test used an uncollected transient
warmup as its baseline (negative 7168-byte drift); collecting that warmup before
measurement fixes the test baseline without changing the exact-zero assertion.
An initial self-reference delayed transient generator cleanup; replaced by weakref.

Next at this checkpoint: milestones 3–6 (subsequently completed below).

## 3. Adversarial and failure-path resilience — complete

CouncilEngine validates both factor shapes and full FP16 payload finiteness before
mutating weights/version state. Shared payload formatting rejects nonfinite and
FP16-overflowing markers. Failed missing-ring submissions also preserve versions.
A per-engine request guard rejects overlapping use of model-wide replacement
hooks; persistent sessions may alternate sequentially. Active streams must close
on their consuming thread. The native compute guard now covers individual decode
steps rather than client-visible yields, allowing the NREM worker to publish
while a stream is suspended. A native regression proves this completes within a
bounded worker drain before consuming another token.

Added CPU/native tests for malformed/NaN/Inf/overflowing factors and markers,
unchanged payload/version state on rejection, cross-thread overlapping request and
close rejection, repeated open/close, injected midstream failure with exact-zero
allocated drift after close, and native slab exhaustion with unchanged catalog
and successful recovery after release. Focused suites: 57/57 passed. Quick full
validation: PASS, 161 tests (160 passed, 1 OS skip), all raw drift/parity/throughput
and latency gates unchanged and passing (`overnight_m3_signoff.json`).

Next at this checkpoint: milestones 4–6 (subsequently completed below).

## 4. Runtime refinement — complete

Consolidated request preparation for batch/streaming. Explicit zero, negative,
boolean and noninteger token limits are rejected before kernel creation; an empty
EOS override is preserved. Streaming now collects native handoffs on the
construction/compute stream. Both APIs report only newly generated handoffs per
turn, preserving source ring 0 instead of treating it as an absent value. Added
CPU/native two-turn regressions for telemetry and request overrides.

Focused runtime suite: 41/41 passed. Quick full hardware validation: PASS,
165 tests (164 passed, 1 OS skip), strict zero drift and existing graph/NREM parity
and throughput gates passed (`overnight_m4_signoff.json`). The initial new telemetry
test incorrectly compared per-request graph history with cumulative kernel history;
corrected it to compare per-turn deltas. Initial native collection outside the
construction stream was correctly rejected; moved it into the compute guard.
No speculative scaling implementation was justified by the audit.

Next at this checkpoint: milestones 5–6 (subsequently completed below).

## 5. Packaging, CLI, CI and documentation parity — complete

Editable install passed with `pip install -e . --no-build-isolation --no-deps`;
installed entrypoint help, CPU batch smoke and real native two-turn streaming
passed. The installed real CLI checked a midstream marker of 7 and exact allocated
baseline/after-close equality of 3,096,880,640 bytes. CLI rejects nonpositive limits
before model loading and restricts devices to its supported cpu/cuda paths.

Declared pytest in the test extra and existing benchmark-loader Accelerate use in
the CUDA extra. CI installs the test extra, runs all pytest/unittest-style tests,
checks help and retains explicit CPU mock smoke. Hosted CI was not triggered (no
push). README and design/evaluation docs now match code: catalog versus decode
routing, base-weight ownership, total cache capacity, explicit iterator close,
per-step compute guards, prompt-delta semantics, FP16 marker limits, blocking waits,
and projection-versus-full-model metrics. Historical artifacts remain linked;
unsupported bandwidth/queueing proofs and universal performance claims were removed.
All relative documentation links resolve; diff whitespace checks pass.

Running all test styles exposed an old pytest-only test's 3.73 GiB temporary
allocation when counting an entire 1 GB page. The test now checks every element
in bounded chunks, preserving all assertions and coverage. Full native pytest
rerun: 234 passed, 1 OS symlink skip, 46 subtests passed (87.45 s).
Evidence: `overnight_packaging.log`, `overnight_installed_*_cli.log`,
`overnight_pytest_verified.log`; initial failure preserved in `overnight_pytest.log`.

Environment limitation: `pip check` reports pre-existing Open WebUI 0.12.0 pins
for transformers 5.5.4 and regex 2026.5.9, conflicting with this environment's
transformers 4.47.1 and regex 2026.9.29. This project's declared Transformers range
is satisfied and all its tests pass. Unrelated Open WebUI packages were unchanged.

Next at this checkpoint: milestone 6 (subsequently completed below).


## 6. Sustained hardware signoff — complete

Morning summary, 2026-11-25 (Asia/Dubai): all six milestones completed on
`overnight-polish`, based on `a4ee294`. No push or branch switch occurred.

Commits: `86f4985` audit; `538cfb6` real serving/cancellation; `07e5f27`
adversarial resilience and request ownership; `1aa9182` request validation and
native/per-turn handoffs; `ed26c2a` packaging, CI, bounded-memory native test and
honest docs; this sixth atomic commit records final sustained qualification.

Features/fixes: true midstream CLI patch, explicit real-weight loading failure,
lazy streams and retained-iterator close, rejected malformed adapters without
engine-state mutation, finite FP16 markers, background publication between token
yields, overlap rejection, zero-drift exception cleanup regression, exhaustion
recovery, token/EOS overrides, complete native streaming handoff telemetry with
ring zero preserved, all test styles enabled in CI, and checked install/help.

Final native discovery: 166 tests, 165 passed, 1 Windows symlink permission skip,
0 failures and 0 errors. Broader native pytest verification: 234 passed, 1 identical
OS skip, 46 subtests passed. No existing test was skipped/deleted to make this pass;
the only revised old assertion still scans every slab element in bounded chunks.

Full `benchmarks/run_full_validation_suite.py` without `--quick` returned exit 0.
`benchmarks/final_hardware_signoff.json` reports `status: PASS`,
`profile: sustained`; tests, streaming and local stages all PASS. Existing gates
were independently rechecked against the emitted JSON after the process exited.

| Sustained measurement | Result |
| --- | --- |
| Eager / graph / alternating NREM decode | 19.312 / 64.496 / 64.522 tok/s |
| Graph / NREM p99 token interval | 23.660 / 15.305 ms |
| Batch / streaming client TTFT | 526.041 / 297.309 ms |
| Streaming median ITL | 14.881 ms |
| Serving 8 / 16 rings | 4031.547 / 4267.250 projection req/s |
| Serving 8 / 16 p99 | 1.100 / 1.985 ms |
| Cold admission 8 / 16 rings | 1687.755 / 1721.770 req/s |
| Cold admission 8 / 16 p99 | 1.269 / 1.451 ms |

Both three-turn session modes and every serving/cold case report raw allocated,
reserved and device-used drift of exactly 0 bytes. Streaming token parity and KV
prefix/pointer checks pass. Decode live-mutation, alternating-factor parity,
missing-token/deadline and throughput gates pass. All sustained p99 gates pass.
Evidence: `benchmarks/final_hardware_signoff.{json,md}` and
`benchmarks/overnight_sustained_signoff.log`; per-run logs remain in
`benchmarks/hardware_signoff_a8730g5u/` (ignored run directory).

Known limits remain explicit: single active generation per engine; full-model
routing uses base token regions rather than dynamic intent graph selection;
callers manage prompt deltas and async-worker lifecycle; FP16 markers have finite
precision. Windows symlink privilege and unrelated Open WebUI dependency conflicts
remain as recorded above. Hosted CI was not run because no push was authorized.
No implementation or verification milestone remains pending. Final commit includes
only the completed log and sustained evidence; clean Git status is checked after it.
