# Test results and benchmark records

The fastest saved standard FP16 Qwen2.5-1.5B-Instruct run reached **55.26 tokens/s** on the RTX 2060 on November 23, 2026. It returned a coherent answer and matched all 50 stock greedy token IDs, including EOS. The GPU reported its normal 90 W ceiling during the retest. [Run results](alignment_retest_2026-11-23.json) · [Hardware log](alignment_retest_2026-11-23_hardware.log)

## Best recorded generation results

| Measurement | Best saved result | Evidence |
| --- | ---: | --- |
| Native prefill and CUDA graph decode | **55.26 tokens/s** | [November 23 run](alignment_retest_2026-11-23.json) |
| Native generation including graph preparation | **25.54 tokens/s** | [November 23 run](alignment_retest_2026-11-23.json) |
| Stock greedy on the same prompt and checkpoint | **19.60 tokens/s** | [November 23 run](alignment_retest_2026-11-23.json) |
| Native eager prefill and decode in a saved stock parity run | **2.43 tokens/s** | [November 4 run under the GPU power restriction](alignment_isolated.json) |

The November 23 measurements cover one prompt and 50 returned tokens. They exclude model loading, library warmup, and extension compilation. Prefill and decode took 0.905 s, and graph preparation took 1.053 s. The run recorded five ring transitions, stable FP16 slab storage, and 3.244 GB peak PyTorch CUDA allocation. [Verification report](alignment_fast_path_verification.md)

## Live NREM hot-patch stress test

Six paired trials in alternating order used the same prompt, checkpoint, and regional CUDA graph path. Both conditions read the first layer's Q projection weights from a live `StaticSlabAllocator` page. The NREM worker submitted a **4,718,594-byte** device copy every two replay submissions. Each copy rewrote identical FP16 weights and advanced a marker stored after them. CUDA events ordered the producer, transfer, and graph streams. [Benchmark source](../examples/benchmark_nrem_generation.py) · [Raw samples](nrem_generation.json) · [Console log](nrem_generation.log)

| Measurement | No patches | NREM patches |
| --- | ---: | ---: |
| Median prefill + decode throughput | 54.43 tokens/s | **54.96 tokens/s** |
| Best trial throughput | 55.83 tokens/s | **55.75 tokens/s** |
| Decode inter-token p50 | 15.92 ms | 15.17 ms |
| Decode inter-token p95 | 17.64 ms | 16.78 ms |
| Decode inter-token p99 | 19.76 ms | **18.33 ms** |
| Maximum decode interval | 24.94 ms | 19.04 ms |

All 168 patches completed, including 162 between the first and last measured replay in their trial. The decode stream observed patch versions in order. All 12 trials matched the 50 stock token IDs and retained stable regional slab pointers.

The aggregate result met the benchmark tolerance of at most 5% median throughput loss and at most 5% pooled p99 increase. Median throughput changed by +0.99% and pooled p99 by −7.24%. One pair had a higher patched p99, 18.82 ms versus 17.10 ms. The result covers one live projection and one patch cadence with unchanged weight values. Throughput includes prefill and EOS polling and excludes graph preparation. The CUDA event intervals measure graph replay cadence.

```powershell
. ./.buildtools/activate.ps1
python -m examples.benchmark_nrem_generation --pairs 6
```

## Live NREM LoRA update

The NREM worker published a nonzero rank-one LoRA delta to the first layer's Q projection after **eight generated tokens**. The benchmark merged `W + ΔW` in FP32 and cast the result to FP16 for the slab copy. The fixed-seed synthetic factors produced an update with four times the base weight's Frobenius norm before rounding. The merged page changed **2,359,098 FP16 weight values**. [Benchmark source](../examples/benchmark_nrem_generation.py) · [Raw results](nrem_generation_lora.json)

The already captured graph read the updated page on its next replay. CUDA events and the page marker verified publication between replays. The Q projection kept the same address, regional storage stayed stable, and the KV cache advanced from 47 to 48 positions at the patch boundary. [Event and cache trace](nrem_generation_lora.json)

The first 16 generated tokens matched. Token 17 changed from ` with` (448) to ` but` (714), then the continuations diverged. The unpatched CUDA graph control and a fresh run after restoring the original bytes both matched all 50 stock token IDs. This test demonstrates live behavior change using a synthetic adapter. The adapted answer included an inaccurate explanation of scattering. [Console output](nrem_generation_lora.log)

```powershell
. ./.buildtools/activate.ps1
python -m examples.benchmark_nrem_generation --lora
```

## Targeted NREM distillation

The student Qwen run answered `Two plus two equals four.` The same checkpoint, prompted as the teacher with a rule to end the sentence with an exclamation mark, answered `Two plus two equals four!` The test used the teacher's `!` token as the training target at the shared response prefix. [Raw results](nrem_generation_distill.json) · [Console log](nrem_generation_distill.log)

After five tokens were generated, `NREMKnowledgeSeedingWorker` took one gradient step on the output factor of a rank-one LoRA update to the final MLP `down_proj`. It fit that factor with cross entropy through Qwen's frozen final normalization and language-model head, merged the delta into FP16 staging, and published it to the live slab through CUDA events. The worker changed **4,806,474 FP16 values** and lowered target cross entropy from **17.7345 to 0.4428**. [Distillation code](../examples/nrem_distillation.py)

The same captured graph emitted `!` as token six and then EOS. All seven tokens matched the teacher exactly. The projection address stayed fixed and the KV cache advanced from 45 to 46 positions across the patch. A fresh run after byte-for-byte restoration again matched stock. [Token and event trace](nrem_generation_distill.json)

The measured worker fit and merge took **470 ms**. The GPU timeline recorded **370 ms** from the preceding replay finishing to the patch completion event. That interval includes training and scheduling. This run tests one answer and one formatting rule, with a pause at the chosen token boundary while the worker prepares the update.

```powershell
. ./.buildtools/activate.ps1
python -m examples.benchmark_nrem_generation --distill
```

## Sustained Dynamic Ring stress test

The RTX 2060 ran **60 measured seconds at each ring count** after warmup. Each wave queued one FP16 projection per live ring on the allocator's shared compute stream. Each projection read a full 64 MiB slab. The native 2,000,000,000-byte pool held 29 full pages at that size. [Workload source](../examples/benchmark_sustained_rings.py) · [Raw results](sustained_dynamic_rings.json) · [Console log](sustained_dynamic_rings.log)

| Measurement | 8 live rings | 16 live rings |
| --- | ---: | ---: |
| Completed ring requests | 216,272 | 141,424 |
| ADDF-selected evictions and page reuses | 1,802 | 803 |
| Trained NREM patches verified by a live read | 299 | 295 |
| Pooled request p99 | **2.72 ms** | **9.86 ms** |
| Five-second window p99 range | 1.86–3.44 ms | 6.40–17.41 ms |
| p99 stability criterion | **Passed** | **Missed** |
| End-to-start VRAM drift | **0 bytes** | **0 bytes** |

The stability criterion required the worst window p99 to stay within 1.5× the median window p99 and the final window to stay within 1.25× the first. The worst windows reached 1.43× and 2.36× the median at 8 and 16 rings respectively. Request latency runs from the host's routing and submission through observed CUDA completion, including queue time within each wave. The run did not isolate the cause of the 16-ring tail spikes.

CUDA device use and PyTorch reserved memory stayed flat at every sampled boundary in both cases. At eight rings, PyTorch live allocation briefly rose by 34 KiB and returned to baseline. Teardown returned all leases and a subsequent acquisition pass obtained all 29 distinct physical pages.

The driver alternated intent prototypes and applied the existing ADDF schedule to the Dynamic Ring slots. It invoked the production control plane to release and reacquire each selected page. Production ADDF routing tracks static rings. The NREM worker trained a one-gradient rank-one update on a two-class projection task every 200 ms when available. The event-ordered copies updated 32 KiB of each target page, and the next verified live read checked the learned class and an untouched ring marker. This workload exercises the allocator and routing plane with queued GPU projections. Full Qwen decoding was outside this benchmark.

```powershell
. ./.buildtools/activate.ps1
python -m examples.benchmark_sustained_rings
```

### 16-ring ablation with NREM disabled

The ablation ran **120.06 measured seconds** across 24 five-second windows, using the same full-page projections and ADDF eviction and reuse path. It completed **294,288 requests** and **1,672 evictions** with zero NREM patches and zero end-to-start VRAM drift. [Ablation measurements](sustained_dynamic_rings_no_nrem.json) · [Window log](sustained_dynamic_rings_no_nrem.log)

| Measurement | Prior 16-ring run with NREM | 16-ring ablation without NREM |
| --- | ---: | ---: |
| Measured duration | 60.06 s | 120.06 s |
| Pooled request p99 | 9.86 ms | **8.16 ms** |
| Five-second window p99 range | 6.40–17.41 ms | **5.97–13.59 ms** |
| Stability criterion | Missed | Missed |

Pooled p99 fell by 17.2% and remained above the proposed 3–4 ms range. Millisecond spikes persisted with the worker and patches disabled. The control establishes that NREM is unnecessary for the spikes to occur. The comparison does not isolate the remaining cause or establish how much of the original 17.41 ms window came from NREM.

The 1 Hz samples recorded **1755–1860 MHz** core and **6801 MHz** memory. In the worst window, core samples stayed at 1815–1830 MHz and memory stayed at 6801 MHz. The largest per-window p99 for Python lock acquisition was **2.30 µs** for the intent matcher and **1.70 µs** for the slab registry. The largest p99 from submitting to entering the native compute callback was **34.70 µs**, including binding, mutex acquisition and stream setup. [Per-window clocks and lock timings](sustained_dynamic_rings_no_nrem.json)

```powershell
. ./.buildtools/activate.ps1
python -m examples.benchmark_sustained_rings --rings 16 --no-nrem --telemetry --windows 24 --window-seconds 5 --output benchmarks/sustained_dynamic_rings_no_nrem.json
```

### 16-ring ablation with 32 CUDA connections requested

The RTX 2060 used WDDM. The run set `CUDA_DEVICE_MAX_CONNECTIONS=32` in the process environment before CUDA initialization and kept NREM disabled. It completed **271,168 requests** and **1,541 evictions** in **120.08 measured seconds**. Device use, PyTorch allocated memory, and PyTorch reserved memory stayed flat at all sampled boundaries. All 29 pages were reacquired after teardown. [Run data](sustained_dynamic_rings_no_nrem_connections32.json) · [Window log](sustained_dynamic_rings_no_nrem_connections32.log)

| Measurement | Default setting | 32 connections requested |
| --- | ---: | ---: |
| Pooled request p99 | 8.16 ms | **11.18 ms** |
| Five-second window p99 range | 5.97–13.59 ms | **6.77–17.63 ms** |
| Stability criterion | Missed | Missed |

The larger connection setting did not relieve the spikes in this run. The pooled p99 was 37.0% higher in the retest. The two runs establish the observed comparison and cannot isolate a slowdown caused by the setting. All 16 rings submit to one allocator compute stream. The environment variable records a requested limit, and the benchmark has no measurement of the physical queue count assigned by the driver.

The 119 GPU samples recorded **1770–1860 MHz** core and **6801 MHz** memory. The largest window p99 was **3.20 µs** for Python intent-lock acquisition, **5.30 µs** for slab-registry lock acquisition, and **60.80 µs** for entry to the allocator callback. [Per-window measurements](sustained_dynamic_rings_no_nrem_connections32.json)

```powershell
. ./.buildtools/activate.ps1
$env:CUDA_DEVICE_MAX_CONNECTIONS = '32'
python -m examples.benchmark_sustained_rings --rings 16 --no-nrem --telemetry --windows 24 --window-seconds 5 --output benchmarks/sustained_dynamic_rings_no_nrem_connections32.json
```

### Latency breakdown and in-flight depth

One invocation ran **60 measured seconds per case** with NREM off and `CUDA_DEVICE_MAX_CONNECTIONS` unset. The capped case kept 16 Dynamic Rings resident and continued ADDF eviction. It observed no more than eight submitted requests awaiting completion. All cases reused the native pool with zero end-to-start VRAM drift. [Run data](sustained_dynamic_rings_stage_timing.json) · [Window log](sustained_dynamic_rings_stage_timing.log)

| Case | Requests/s | Request p99 | Worst five-second request p99 | Sampled GPU core | GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 rings, uncapped | 3,248.13 | 2.91 ms | 4.24 ms | 1665–1860 MHz | 6801 MHz |
| 16 rings, uncapped | 2,124.98 | 10.35 ms | 19.46 ms | 1230–1845 MHz | 6801 MHz |
| 16 rings, cap of 8 | 2,157.83 | **5.28 ms** | **10.13 ms** | 1800–1830 MHz | 6801 MHz |

Stage times below are **p50 / p99 / worst five-second p99**, in milliseconds. Each percentile is calculated independently.

| Stage | 8 rings, uncapped | 16 rings, uncapped | 16 rings, cap of 8 |
| --- | ---: | ---: | ---: |
| Host submit to GPU start | 0.093 / 1.097 / 1.256 | 0.052 / 0.325 / 0.902 | 0.052 / 0.161 / 0.908 |
| GPU projection event interval | 0.218 / 0.815 / 0.889 | 0.261 / 0.350 / 0.525 | 0.261 / 0.311 / 0.369 |
| GPU end to Python completion | 0.606 / 2.250 / 3.472 | 3.063 / **9.291** / **17.992** | 2.626 / **4.413** / **8.762** |

At 16 rings the cap lowered measured request p99 **49.0%**, with throughput **1.5% higher** in this run. Both 16-ring cases missed the window stability criterion. The main measured delay was between GPU completion and Python calling `synchronize()`. That interval had p99 of 9.289 ms uncapped and 4.407 ms capped. The remaining tail after the later of GPU completion and the sync call was about 0.013 ms p99 in both cases. The benchmark drains completions in submission order, which delays observation when Python is still submitting requests. [Per-window stage and host timing](sustained_dynamic_rings_stage_timing.json)

CUDA events bracketed `torch.mv`, so the GPU interval can include launch gaps. Host-to-GPU intervals use clock alignment from event brackets before and after each window. The widest selected host anchor half-width was 0.031 ms, and small negative tail estimates affected at most 0.30% of samples in a case. Request timing begins at dispatch, so it excludes time waiting for an in-flight slot to become available. Throughput includes the dispatch pacing and timing instrumentation.

```powershell
. ./.buildtools/activate.ps1
Remove-Item Env:CUDA_DEVICE_MAX_CONNECTIONS -ErrorAction SilentlyContinue
python -m examples.benchmark_sustained_rings --rings 8 16 --no-nrem --stage-timing --telemetry --max-in-flight 8 --compare-uncapped --windows 12 --window-seconds 5 --output benchmarks/sustained_dynamic_rings_stage_timing.json
```

### Early completion polling on the 16-ring path

The original benchmark dispatched each wave from one Python thread and drained the FIFO after submission. It had no thread pool and no per-ring Python threads. The driver now checks the oldest outstanding CUDA event between submissions. It reaps ready events immediately and blocks only at the in-flight limit or final drain. The intent matcher also caches repeated exact query vectors and invalidates cached results whenever a prototype is registered or replaced. Before caching, the 32-prototype cosine scan took about 217 µs per repeated lookup in a local CPU microbenchmark.

The uncapped retest ran **60.03 measured seconds** with NREM off and CUDA's default connection setting. It kept 16 rings resident, processed **225,808 requests** and **1,283 ADDF evictions**, and reaped **136,784 requests by polling**. Device and allocator VRAM had zero end-to-start drift, and all pool pages were returned. [Run data](sustained_dynamic_rings_early_reap.json) · [Window log](sustained_dynamic_rings_early_reap.log)

| Metric | Prior 16-ring FIFO drain | Early polling and intent caching |
| --- | ---: | ---: |
| Requests/s | 2,124.98 | **3,761.34** |
| Request p99 | 10.35 ms | **2.86 ms** |
| Worst five-second request p99 | 19.46 ms | **4.01 ms** |
| Host submit to GPU start p99 | 0.325 ms | 2.564 ms |
| GPU projection interval p99 | 0.350 ms | 0.924 ms |
| GPU end to Python completion p99 | 9.291 ms | **0.218 ms** |
| Worst five-second completion-tail p99 | 17.992 ms | **0.297 ms** |
| Window stability criterion | Missed | Passed |

The polling-only smoke run measured 1.01 ms host-tail p99 at about 2,097 requests/s. The sustained run includes both changes, so it does not independently attribute the throughput gain to either one. The event data shows that GPU queue wait became the largest p99 stage. The faster dispatch path exceeded the historical 8-ring rate of 3,248 requests/s by 15.8%. The host-to-GPU calibration described above still applies. The routing integration suite passed 21 tests and skipped its two opt-in CUDA cases. The sustained benchmark exercised the real CUDA allocator separately.

```powershell
. ./.buildtools/activate.ps1
Remove-Item Env:CUDA_DEVICE_MAX_CONNECTIONS -ErrorAction SilentlyContinue
python -m examples.benchmark_sustained_rings --rings 16 --no-nrem --stage-timing --telemetry --windows 12 --window-seconds 5 --completion-mode poll --output benchmarks/sustained_dynamic_rings_early_reap.json
```

### NREM restored, cache ablation, and all-novel admission

With polling and intent caching in place, the 16-ring NREM run processed **241,168 requests**, **1,369 ADDF evictions**, and **300 trained patches** in 60.01 measured seconds. Pooled p99 fell from **9.86 to 1.67 ms** against the earlier NREM run, and worst five-second p99 fell from **17.41 to 2.35 ms**. Host completion-tail p99 was **0.205 ms**. The run narrowly missed the existing relative stability check. The worst window was **1.524×** the 1.540 ms median window p99, above the **1.50×** limit. The final window was 1.197× the first, within its 1.25× limit. [NREM retest](sustained_dynamic_rings_nrem_on_poll.json) · [Window log](sustained_dynamic_rings_nrem_on_poll.log)

| 16-ring run | Requests/s | Request p99 | Worst five-second p99 | Host completion-tail p99 |
| --- | ---: | ---: | ---: | ---: |
| Repeated intents, FIFO, cache off, NREM off | 2,125 | 10.35 ms | 19.46 ms | 9.291 ms |
| Repeated intents, polling, cache off, NREM off | 2,139 | 2.36 ms | 3.55 ms | 1.071 ms |
| Repeated intents, polling, cache on, NREM off | 3,761 | 2.86 ms | 4.01 ms | 0.218 ms |
| Repeated intents, polling, cache on, NREM on | 4,019 | 1.67 ms | 2.35 ms | 0.205 ms |
| All-novel admissions, polling, cache off, NREM off | 32.13 | 96.80 ms | 129.55 ms | 45.09 ms |

The cache-off ablation retained the same 32-prototype repeated-intent catalog. It recorded **zero hits, zero retained results, and 129,178 full searches**, including 730 readmissions. Its 60.05-second result shows an 88.5% reduction in host-tail p99 compared with the earlier uncached FIFO run and throughput within 0.7%. Comparing the two polling runs, the cached run delivered 75.9% more requests per second. These are separate runs on the same repeated-intent workload, so the comparisons describe the measured differences. [Cache-off data](sustained_dynamic_rings_no_intent_cache.json) · [Window log](sustained_dynamic_rings_no_intent_cache.log)

The all-novel probe used deterministic 64-dimensional embeddings. Every measured query scored below the novelty threshold and admitted a new ring. Capacity eviction made a page available for each request, and the driver cleared and reused that full page. There were **2,048 new intents and 2,048 page replacements** while retaining 16 physical pages. The catalog grew from 864 to 2,912 prototypes during 63.75 measured seconds, including completion of the final wave in each window. Sampled GPU memory clocks ranged from 405 to 6801 MHz, compared with 6801 MHz throughout the repeated-intent runs. This is a combined admission, catalog growth, and slab initialization stress result for the tested workload. [All-novel data](sustained_dynamic_rings_novel_intents.json) · [Window log](sustained_dynamic_rings_novel_intents.log)

All three new runs recorded zero end-to-start VRAM drift and reclaimed all 29 pool pages. Control-plane integration tests passed 22 cases with two CUDA cases skipped. The real CUDA paths ran in the stress benchmarks.

```powershell
. ./.buildtools/activate.ps1
Remove-Item Env:CUDA_DEVICE_MAX_CONNECTIONS -ErrorAction SilentlyContinue
python -m examples.benchmark_sustained_rings --rings 16 --stage-timing --telemetry --output benchmarks/sustained_dynamic_rings_nrem_on_poll.json
python -m examples.benchmark_sustained_rings --rings 16 --no-nrem --no-intent-cache --stage-timing --telemetry --output benchmarks/sustained_dynamic_rings_no_intent_cache.json
python -m examples.benchmark_sustained_rings --rings 16 --no-nrem --no-intent-cache --novel-intents --stage-timing --telemetry --output benchmarks/sustained_dynamic_rings_novel_intents.json
```

### Hardened cold admission

The intent matcher now scores a contiguous matrix of normalized active prototypes with one matrix-vector product on cache misses. Eviction removes the retired prototype and invalidates cached matches. Routing cost scales with the active catalog and embedding dimension, independent of historical admissions. The native pool bounds the number of leased Dynamic Rings to 29 at 64 MiB per page.

The allocator queues `cudaMemsetAsync` on its compute stream before returning an evicted page to the free list. Earlier reads and any committed patch complete in stream order, and later reads see a clean page. The admission path skips its own full-page clear. The NREM publisher also supplies an expected ring ID, so a delayed patch cannot write into a page assigned to a different ring ID.

| All-novel, 16 resident rings, cache off | Prior run | Hardened run |
| --- | ---: | ---: |
| Requests/s | 32.13 | **1,630.68** |
| Pooled request p99 | 96.80 ms | **1.47 ms** |
| Worst five-second p99 | 129.55 ms | **1.62 ms** |
| Active catalog across measured windows | Up to 2,912 retained prototypes | **16 at every window** |
| Stability criterion | Missed | **Passed** |

The 60.05-second run admitted **97,920 new rings** with 97,920 zero-cache scans and the same 16 physical pages. VRAM drift was zero and all 29 pages were reacquired after teardown. The runs differ in GPU clocks as well as software, so these figures measure the full workload change. CUDA tests verified a fully zeroed recycled page, an intact neighbor, and rejection of an owner-mismatched patch. [Hardened run](sustained_dynamic_rings_novel_hardened.json) · [Window log](sustained_dynamic_rings_novel_hardened.log) · [Native test log](cold_admission_native_tests.log)

### Live Qwen numeral-format patch and ring isolation

The Qwen2.5-1.5B-Instruct CUDA graph changed **“Two plus two equals four.”** to **“Two plus two equals 4.”** The NREM worker used one gradient step and a human-provided target to learn rank-one FP16 factors for the final MLP projection. It published 20,994 bytes into Ring A's leased page after four generated tokens. The same graph saw the patch marker switch from 0 to 1 as KV position advanced from 44 to 45. All eight generated tokens matched the teacher continuation, including EOS. [Isolation results](qwen_ring_isolation.json) · [Console log](qwen_ring_isolation.log)

The unrelated capital-of-Australia prompt had **zero logit drift** on both Ring A and Ring B. Each comparison covered **1,215,488 bit-exact FP16 logits** across eight tokens. The harness gates the adapter by explicit request and decode position. It left Ring A's gate closed for the unrelated prompt, and deliberately opened Ring B's gate to test whether Ring A's factors leaked into its page. Ring B also retained stock tokens on the related arithmetic prompt.

Rollback restored Ring A's adapter page byte for byte. Both full pages matched their all-zero baseline, and **1,063,552 FP16 logits** on Ring A's related prompt matched its pre-patch trace bit for bit. The isolation result covers the two tested prompts and the explicitly scoped adapter. [Validation source](../examples/benchmark_qwen_ring_isolation.py)

```powershell
. ./.buildtools/activate.ps1
python -m examples.benchmark_sustained_rings --rings 16 --no-nrem --no-intent-cache --novel-intents --stage-timing --telemetry --output benchmarks/sustained_dynamic_rings_novel_hardened.json
python -m examples.benchmark_qwen_ring_isolation
```

## Regression tests

| Date | Suite | Passed | Skipped | Evidence |
| --- | --- | ---: | ---: | --- |
| NREM stress test | Native static slab ordering and generation tests | **12** | 0 | [Test log](nrem_generation_tests.log) |
| 2026-11-23 | Focused generation suite with native CUDA enabled | **11** | 0 | [Test log](alignment_retest_2026-11-23_tests.log) |
| 2026-11-04 | Full regression suite with native CUDA enabled | **75** | 1 | [Test log](alignment_full_suite.log) |

The focused suite covers multi-head FP16 KV and layer alignment, graph replay through regional handoffs, and EOS truncation. The historical full suite skipped the host-restricted symlink test. [Alignment verification](alignment_fast_path_verification.md)

## Other successful benchmarks

| Workload | Recorded result | Evidence |
| --- | --- | --- |
| Native CUDA ring handoff probe | 100 steps with correct outputs and stable storage. Mean host-side handoff latency was **0.645 ms**, including CUDA event submission. | [Native probe](local_suite_native.json) |
| CUDA observation ingestion | **59.97 FPS**, with all 60 frames completed and zero drops at the 60 FPS target. The 30 FPS run completed all 30 frames with zero drops. | [Observation probe](local_suite_observation.json) |
| Synthetic FP16 Qwen-shaped workload | **3.367 s** fastest iteration and **3.521 s** mean over five iterations. Each iteration used eight prompt tokens and eight new tokens. CUDA retention passed, with about **1.25 GB** observed peak device use against the 5 GB ceiling. | [Synthetic benchmark](synthetic_rtx2060_6gb.json) |
