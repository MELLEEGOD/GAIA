# Extended ring verification — 2026-11-03

Verified on Windows with PyTorch **2.7.1+cu126**, an **RTX 2060 (6 GB)**,
CUDA Toolkit **12.6.85**, MSVC **19.40.33821**, Windows SDK **10.0.22621**,
and Ninja **1.13.2**. Both native sources compiled and linked into the JIT
extension; the native backend executed on the GPU.

| Requirement | Evidence |
| --- | --- |
| Native C++/CUDA extension | `slab_allocator.cpp` and `slab_allocator_kernel.cu` compiled and linked successfully |
| Contiguous static pages and pointer switching | Native pointer offsets, pointer stability, page selection, bounds and stream checks in `NativePageTest` |
| Async copy and zero | Native copy/zero tests, including alias and dtype rejection |
| Direct-pointer projection kernel | Native projections matched reference results for odd matrix dimensions and the 100-step benchmark |
| Thread-safe observation interface | Concurrent visual/audio producers, bounded queue, snapshots, shutdown/error propagation and CUDA producer-stream tests |
| 30–60 FPS prototype ingestion | Paced CUDA feature ingestion at both rates completed with zero dropped frames; see the observation JSON |
| Manifest fallback | Known signatures, ad-hoc synthesis, concurrent identity, shape/dtype distinction and capacity tests |
| MetaRing simulation | Threshold gating and rank-scaled delta injection changed only the active page while retaining its pointer |
| Local benchmark and MCP JSON | Native default CLI completed 100 steps with valid JSON; unit tests also cover structured errors and CPU reference output |
| Module tests | Full suite: **65 tests, 64 passed, 1 skipped**, including all five native extension tests |
| Package sources | Wheel build succeeded and its contents include both native sources and all new package modules |

The sole skipped test is an existing checkpoint symlink test: this host does not
permit creating symlinks. Native tests were enabled and passed.

## Recorded diagnostics

- [Native 100-step run](local_suite_native.json): correct outputs, stable storage,
  peak PyTorch CUDA allocation **8,541,696 bytes**, configured and observed
  synthetic counter decay **0.9**. Host handoff timing includes CUDA event
  submission overhead; it is not a kernel throughput measurement.
- [Observation cadence probe](local_suite_observation.json): alternating audio and
  visual `[32, 128]` CUDA float32 matrices, bounded capacity 4, a worker checking
  each frame's sum. All 30 frames and all 60 frames completed in their respective
  one-second windows, at approximately **29.99** and **59.97 FPS**. Maximum
  completion latency was approximately **3.08 ms** and **4.58 ms**. These are
  measurements of this small prototype workload, not guarantees for other inputs
  or subclasses.
- [Full test log](local_suite_tests.log).

## Repeat on this checkout

The official NVIDIA CUDA redistributables and Microsoft compiler/SDK packages
were unpacked under the ignored `.buildtools/` directory. No system-wide compiler
installation or driver change was needed. The activation script only configures
the current PowerShell process; a standard CUDA/MSVC developer environment can
also run the same commands without that script.

```powershell
. ./.buildtools/activate.ps1
python run_local_suite.py --benchmark
$env:MOE2COUNCIL_TEST_NATIVE = "1"
python -m unittest discover -s tests -v
python .buildtools/verify_observation.py
```

Native execution remains inference-only float32, on the construction CUDA stream.
The projection kernel favors clarity over production GEMM performance. MetaRing
is a LoRA update simulation, and the benchmark counter is synthetic.
