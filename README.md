# moe2council: Fixed-Address Council Serving with Live Rank-1 Adaptation

[![CI](https://github.com/adhvait-ai/moe2council/actions/workflows/ci.yml/badge.svg)](https://github.com/adhvait-ai/moe2council/actions/workflows/ci.yml)

moe2council is a specialized runtime for serving multiple dynamic intents and rank-1
weight adaptations on commodity edge GPUs under constrained memory envelopes (e.g.
NVIDIA RTX 2060 6 GB, 90 W ceiling).

Rather than dynamically allocating and swapping weight buffers — which fragments VRAM
and invalidates CUDA graphs — moe2council leases weights at **immutable memory addresses**
within a pre-allocated static slab pool. This enables concurrent intent routing, captured
CUDA graph decode acceleration, and live mid-generation rank-1 adaptation without decode
stalls or VRAM drift.

---

## 1. Unified CouncilEngine Architecture

`CouncilEngine` (`moe2council/council_runtime.py`, alias `CouncilServingRuntime`) unifies
all five core subsystems into a single cohesive production engine:

```
                            ┌──────────────────────────────────────────────┐
                            │      Client Request (Batch or Streaming)     │
                            └──────────────────────┬───────────────────────┘
                                                   │
                                                   ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                          CouncilEngine                                           │
│                                                                                                  │
│  1. Intent Routing Plane                                                                         │
│     ├── IntentMatcher: O(1) exact query cache + O(n_active · d) GEMV prototype matrix scan       │
│     └── SlabBackedGAIAControlPlane: Dynamic Ring Genesis, routing graph, ADDF decay              │
│                                                                                                  │
│  2. Fixed-Address Slab Substrate                                                                 │
│     └── StaticSlabAllocator: 2 GB contiguous reservation, 29 uniform 64 MiB pages (never move)   │
│                                                                                                  │
│  3. CUDA Graph Generation & Live Adapters                                                        │
│     ├── LiveAdaptedQwenKernel: Captured graph replay per ring with in-place position updates     │
│     └── LiveRankOneProjection: Device-native position gating (torch.where), zero CPU branch      │
│                                                                                                  │
│  4. Non-Blocking Knowledge Consolidation                                                         │
│     └── NREMHotPatchBridge: Producer-stream staging, atomic 4-step event chain, monotonic marker │
│                                                                                                  │
│  5. Deterministic Eviction & Sanitization Contract                                               │
│     └── Clean Eviction Hook: Guaranteed factor slice zeroing and 0.0 marker reset before reuse   │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
```

1. **Intent-Routed Control Plane:** Incoming requests are routed via `IntentMatcher` and `SlabBackedGAIAControlPlane`. Repeated queries achieve $O(1)$ lookup via LRU caching, while novel queries scan the active catalog via a stacked prototype GEMV matrix. Novel intents dynamically trigger ring genesis and acquire a fixed slab page.
2. **Fixed-Address Static Slab Allocator:** `StaticSlabAllocator` reserves a contiguous 2,000,000,000-byte VRAM pool at construction, partitioned into 29 uniform 64 MiB pages. Addresses are permanent; pages are leased and released via $O(1)$ pointer arithmetic over a free list.
3. **Live CUDA Graph Generation & Rank-1 Projections:** `LiveAdaptedQwenKernel` captures one decode graph per ring. `LiveRankOneProjection` wraps target linear layers, applying factored rank-1 updates directly from the slab page with device-native position gating (`torch.where`).
4. **Non-Blocking NREM Hot-Patching:** `NREMHotPatchBridge` accepts factor updates on an isolated producer CUDA stream. A four-step event chain serializes transfer and compute streams without host synchronisation points, ensuring live graphs ingest updates mid-generation without stalling token decode.
5. **Deterministic Eviction & Zero VRAM Drift:** A clean-eviction hook installed on `control_plane.evict_ring_slab` zeroes adapter factor slices and resets version markers to `0.0` before any leased page returns to the free list. Across over 100,000 sustained evictions and session closures, memory drift is strictly **0 bytes**.

---

## 2. Modern Usage & Code Examples

### 2.1 Initializing CouncilEngine

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest

# Load base model in FP16
model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="cuda")

# Configure CouncilEngine
config = CouncilEngineConfig(
    capacity=512,                       # KV cache capacity per ring
    page_size=16,                       # Tokens per regional page
    regions=3,                          # Base static rings
    backend="native",                   # JIT-compiled CUDA allocator
    target_layers=(-1,),                # Target decoder layers for live LoRA
    target_projs=("down_proj",),        # Projections to wrap (down_proj, up_proj, gate_proj, etc.)
    trigger_mode="exact",               # Position gating: exact, ge, le, always, disabled
    scaling=1.0,                        # Rank-1 delta scaling factor
)

engine = CouncilEngine(model, tokenizer=tokenizer, config=config)
```

### 2.2 Batch and Streaming Token Generation

`CouncilEngine` supports both standard batch generation and low-latency token streaming with dynamic bounds checking and immediate EOS polling:

```python
# Batch generation (returns full GenerationResult)
req_batch = GenerationRequest(
    prompt="Explain quantum computing in one sentence.",
    max_new_tokens=32,
)
result = engine.generate(req_batch)
print("Batch Output:", result.text)

# Streaming token generation (returns Iterator[int])
req_stream = GenerationRequest(
    prompt="Explain general relativity simply.",
    max_new_tokens=32,
    stream=True,  # Direct routing to streaming generator
)
for token_id in engine.generate(req_stream):
    print(tokenizer.decode([token_id]), end="", flush=True)
print()
```

### 2.3 Multi-Turn Conversational Session Persistence

Pass `session_id` in `GenerationRequest` to retain `RegionalCache` step positions across sequential dialogue turns without re-allocating VRAM or re-capturing CUDA graphs. Call `close_session()` for deterministic teardown:

```python
session_id = "user_conversation_42"

# Turn 1: Cold prompt prefill + decode
req_turn1 = GenerationRequest(
    prompt="Hello, my name is Alice.",
    max_new_tokens=16,
    session_id=session_id,
    stream=True,
)
for token in engine.generate_stream(req_turn1):
    print(tokenizer.decode([token]), end="", flush=True)
print()

# Turn 2: Reuses Turn 1 prefix cache (6.5x faster TTFT; zero re-allocation)
req_turn2 = GenerationRequest(
    prompt="What is my name?",
    max_new_tokens=16,
    session_id=session_id,
    stream=True,
)
for token in engine.generate_stream(req_turn2):
    print(tokenizer.decode([token]), end="", flush=True)
print()

# Deterministic cleanup: unregisters hooks, clears graph cache, evicts dynamic rings
engine.close_session(session_id)
```

### 2.4 Live Rank-1 Hot-Patching and Rollback

Adaptations can be published into a ring's slab page or rolled back while captured graphs are actively replaying:

```python
# Create rank-1 factor payload: a in R^(1 x d_in), b in R^(d_out)
a = torch.randn(8960, dtype=torch.float16, device="cuda") * 0.01
b = torch.randn(1536, dtype=torch.float16, device="cuda") * 0.01

# Submit non-blocking hot-patch on producer stream
engine.patch_adapter(
    ring_id=0,
    a=a,
    b=b,
    target_proj="down_proj",
    target_layer=-1,
    version=1.0,
    wait=True,
)

# Inspect live version marker from slab memory
marker = engine.get_marker(ring_id=0, target_proj="down_proj", target_layer=-1)
print(f"Active patch marker: {marker}")

# Roll back adaptation to exact bit-identical baseline (zero-fill payload)
engine.rollback_adapter(ring_id=0, target_proj="down_proj", target_layer=-1, wait=True)
```

### 2.5 Command-Line Serving Interface (`moe2council-serve`)

The package exposes the standalone executable `moe2council-serve` (entrypoint `examples.serve_council:main`), which orchestrates interactive or scriptable multi-turn conversations, live adapter hot-patching, and strict 0-byte post-close VRAM drift checks:

```powershell
# Lightweight CPU/Mock smoke check (used in CI matrix)
moe2council-serve --mock --stream --turns 1 --device cpu --backend torch

# Multi-turn interactive serving on GPU with native CUDA graph acceleration
moe2council-serve --prompt "What is quantum mechanics?" --stream --turns 3 --device cuda --backend native
```

**Key CLI Options:**
- `--mock`: Runs a lightweight synthetic Qwen model on CPU without downloading weights or allocating CUDA memory.
- `--prompt <text>`: Sets the initial prompt for Turn 1 (default: `"What is the speed of light?"`).
- `--turns <int>`: Sets the count of sequential dialogue turns to evaluate cache reuse (default: `3`).
- `--stream` / `--no-stream`: Toggles streaming generator output vs batch generation (default: enabled).
- `--device <cpu|cuda>`: Selects compute device (default: auto-detected).
- `--backend <native|torch>`: Selects slab allocator backend (`native` JIT CUDA or `torch`, default: auto-detected).

---

## 3. Local Verification & Benchmark Commands

### 3.1 Activating the Toolchain

Before building native extensions or running CUDA benchmarks on Windows, dot-source the project's build environment:

```powershell
. .\.buildtools\activate.ps1
```

This configures `CUDA_HOME`, MSVC `cl.exe`, Windows SDK paths, and the local Python virtual environment.

### 3.2 Running the Test Suite

Run the full repository test suite (unit and contract tests):

```powershell
# Run CPU and mock contract tests
python -m unittest discover -s tests -v

# Run opt-in native CUDA tests (allocator, live LoRA, graph capture, CouncilEngine)
$env:MOE2COUNCIL_TEST_NATIVE = "1"
python -m unittest discover -s tests -v
```

Target specific subsystem suites:
```powershell
python -m unittest tests/test_council_runtime.py
python -m unittest tests/test_local_rtx2060_benchmark.py
python -m unittest tests/test_live_lora_and_nrem.py
```

### 3.3 One-Click Hardware Signoff & Full Validation Suite

For automated, end-to-end qualification of all unit tests and empirical benchmarks, use the one-click signoff driver:

```powershell
# Full sustained hardware qualification (unittest + streaming benchmark + RTX 2060 serving/cold suites)
python benchmarks/run_full_validation_suite.py

# Fast smoke profile (shortened measurement windows, full unit tests)
python benchmarks/run_full_validation_suite.py --quick
```

The signoff runner sequentially validates:
1. **Unittest Discovery:** Verifies full CPU contract suites and native CUDA tests.
2. **Streaming & Prefix Reuse:** Validates TTFT reduction, median ITL, bit-exact batch/streaming token parity, and strict 0-byte post-close VRAM drift across multi-turn sessions.
3. **Local RTX 2060 Serving & Cold Admission:** Validates sustained throughput across 8-ring and 16-ring catalogs, cold admission memory rooflines, and stable p99 latencies with zero drift.

A consolidated summary is automatically emitted to `benchmarks/final_hardware_signoff.md` and `benchmarks/final_hardware_signoff.json`.

### 3.4 Running Individual Benchmark Suites

Run the local RTX 2060 empirical benchmark (warmed decode, sustained serving, cold admission, timed parity verification):

```powershell
python benchmarks/run_local_rtx2060.py --output-dir benchmarks/local_rtx2060_final --trials 4 --tokens 64
```

Run the streaming arrival and multi-turn prefix reuse benchmark:

```powershell
python benchmarks/benchmark_streaming_sessions.py
```

---

## 4. Summary of Empirical RTX 2060 Results

All figures were measured on a single consumer NVIDIA GeForce RTX 2060 (6 GB VRAM, 90 W ceiling, Windows WDDM):

| Benchmark Workload | Measurement | Architectural Finding |
| --- | --- | --- |
| **CUDA Graph Decode** | **64.19 tok/s** (median 14.82 ms) | **3.03× speedup** over eager baseline (21.19 tok/s, 45.63 ms). |
| **Alternating NREM Hot-Patch** | **64.88 tok/s** (median 14.82 ms) | **0 missing tokens, 0 deadline misses**; zero decode penalty under live mutation. |
| **Timed Parity Verification** | $L_2\text{ error} = \mathbf{0.0}$ across all trials | Live logits buffer in GPU memory matches expected alternating parity bit-exact. |
| **Live Mutation Deltas** | Weights $L_2 = 0.002391$, Logits $L_2 = 0.178584$ | Replayed on captured graph; native no-op rejection verified. |
| **Streaming TTFT Reduction** | **285.03 ms** streaming vs **503.32 ms** batch | **1.76× faster TTFT** (−43.4% latency); median ITL 14.84 ms (~67 tok/s). |
| **Multi-Turn Prefix Reuse** | Turn 2: **47.82 ms** TTFT<br>Turn 3: **46.96 ms** TTFT | **6.5–6.6× faster TTFT**; 1.87–1.90× total turn speedup via pre-allocated KV reuse. |
| **Sustained Serving (8 rings)** | **3,839–3,925 req/s** (median 0.65–0.68 ms) | Invariant 0.28 ms GPU GEMV; queue wait $t_{\text{queue}} \approx \frac{W}{2} \cdot t_{\text{GEMV}}$. |
| **Sustained Serving (16 rings)** | **4,103–4,160 req/s** (median 1.06–1.12 ms) | Scaled compute-stream queueing under continuous NREM mutation. |
| **Cold Novel Admission** | **~1,670–1,760 req/s** across 8/16 rings | **229.25 GB/s device traffic** (>90% GDDR6 bus); physically memory-bus bound. |
| **VRAM Drift Across Teardown** | **0 allocated, 0 reserved, 0 used bytes** | Zero memory drift across 100,000+ evictions and post-session closures. |

---

## 5. Documentation Map

Detailed design specifications and empirical records:
- [Executive Overview & Claims (`docs/paper_overview.md`)](docs/paper_overview.md): High-level system overview, theoretical claims, and verification matrix.
- [Runtime Architecture (`docs/runtime_architecture.md`)](docs/runtime_architecture.md): Complete mechanical specifications for `CouncilEngine`, `StaticSlabAllocator`, `LiveRankOneProjection`, offset layout tables, and RAII safety.
- [Empirical Evaluation (`docs/empirical_evaluation.md`)](docs/empirical_evaluation.md): Raw benchmark telemetry, stage profiling, queueing derivations, and roofline proofs.

---

## 6. Historical Prototypes & Low-Level Kernels

For historical interest and reference, the repository retains the earlier standalone scripts:
- `run_generation_kernel.py`: Direct regional page generation runner on Qwen2.5-1.5B (`--compare-baseline`).
- `run_local_suite.py`: 100-step JSON diagnostic CLI for synthetic ring observation and fallback manifests.
- `examples/convert_test.py`: Standalone offline conversion prototype for MoE layers.
- `examples/benchmark_6gb.py`: Synthetic and quantized INT4 offloading harness under a strict 5 GB VRAM ceiling.
