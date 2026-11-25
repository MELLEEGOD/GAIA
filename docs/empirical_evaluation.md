# Empirical evaluation

The current executable qualification is
[`run_full_validation_suite.py`](../benchmarks/run_full_validation_suite.py).
Its latest result is [the hardware signoff](../benchmarks/final_hardware_signoff.md),
with raw stage data in [JSON](../benchmarks/final_hardware_signoff.json).
Check both `status` and `profile`: `quick_smoke` is not sustained qualification.
The overnight log records each milestone and final sustained results.

## Workloads and gates

| Stage | Workload | Required evidence |
| --- | --- | --- |
| Tests | Native unittest discovery | Complete summary, nonzero count, zero failures/errors; skips reported |
| Streaming | Real Qwen2.5-1.5B, FP16; batch/stream plus three turns each | Exact token parity; preserved KV prefixes, identities and pointers; zero raw allocated/reserved/device-used drift after close |
| Decode | Real Qwen, eager versus graph versus alternating live NREM factors | Native live weight/projection/logit deltas, timed parity and argmax match, no missing tokens/deadline misses, existing throughput gates |
| Serving | 8/16-ring catalogs with full 64 MiB projection probes | Existing p99 stability and raw zero-drift gates |
| Cold admission | Novel catalog admission, eviction/scrub and projection | Existing p99 stability, recovery and raw zero-drift gates |

The sustained local runner defaults to 12 windows of 5 seconds per case, 64 decode
tokens and four trials. Quick uses two one-second windows/two trials for local
cases and eight tokens/two trials for streaming. Gate definitions live in
`benchmarks/run_local_rtx2060.py` and `examples/benchmark_sustained_rings.py`;
qualification does not change thresholds or round memory deltas. P99 stability
uses the existing half-window median comparison from baseline commit `a4ee294`.

## Interpretation

Client TTFT is the first visible token. A batch API exposes its entire result
only on return, so its TTFT equals complete-result latency; it has no observable
per-token ITL. Streaming TTFT for a fresh request includes kernel/graph setup but
not checkpoint loading. Later session turns reuse caches and captured graphs;
the benchmark supplies only new prompt deltas, not repeated complete transcripts.

Serving rates are slab-projection requests per second, not full-model token rates,
HTTP throughput or concurrently scheduled language-model requests. Full-model
decode is single batch. This distinction prevents extrapolating a 16-ring GEMV
rate into an unmeasured chatbot throughput claim.

Strict memory checks compare raw allocated, reserved and device-used counters at
the stated boundaries. Post-GC diagnostic values cannot substitute for raw drift.
The CLI additionally checks allocated drift after warmup; that narrower check is
not a three-counter hardware signoff. Fixed addresses alone cannot prove absence
of leaks in Python references, graph pools or other allocations.

## Historical measurements

Earlier evidence remains under `benchmarks/`; these are recorded measurements,
not promised performance for every run:

- [Balanced decode/NREM comparison](../benchmarks/local_rtx2060_ab_verified.json):
  the historical 64.19 graph / 64.88 NREM tok/s result and timed parity evidence.
- [Streaming/session evidence](../benchmarks/local_rtx2060_streaming_sessions/summary.json):
  historical TTFT and prefix reuse measurements.
- [Local serving and cold admission](../benchmarks/local_rtx2060_final/summary.json):
  historical 8/16-ring probe results.
- [Ring isolation](../benchmarks/qwen_ring_isolation.json): scoped adaptation and
  neighboring-page/rollback controls.

Full-page FP16 traffic is 67,108,864 bytes for a 64 MiB projection read and the same
again for a complete page scrub: 134,217,728 bytes per cold scrub/read pair,
excluding other traffic. Multiply actual req/s by that quantity for nominal
bandwidth. It does not establish an effective hardware ceiling or prove zero
software overhead. Queue-wait estimates likewise do not replace measured stage
timings; concurrency, clocks and WDDM scheduling affect the observed distribution.

The measurements cover one RTX 2060 6 GB on Windows, one pretrained Qwen checkpoint,
and synthetic full-page projections. They establish mechanisms and measured
invariants, not task quality, a lower bound for other hardware, or general scaling.

## Reproduce locally

```powershell
. .\.buildtools\activate.ps1
$env:MOE2COUNCIL_TEST_NATIVE = "1"
$env:MOE2COUNCIL_TEST_REAL_WEIGHTS = "1"
.\.venv\Scripts\python.exe -m unittest discover tests
.\.venv\Scripts\python.exe -m pytest tests
.\.venv\Scripts\python.exe benchmarks/run_full_validation_suite.py
```

Use `--quick` for a smoke profile. Per-run stage logs are written beneath the
`run_directory` named in the JSON; latest top-level signoff files are replaced.
CPU-only CI runs pytest and an explicit mock CLI smoke test and cannot certify
native hardware behavior. The Windows symlink privilege skip is reported.
