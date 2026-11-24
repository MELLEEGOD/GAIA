# moe2council: Fixed-Address Council Serving with Live Rank-1 Adaptation

[![CI](https://github.com/adhvait-ai/moe2council/actions/workflows/ci.yml/badge.svg)](https://github.com/adhvait-ai/moe2council/actions/workflows/ci.yml)

An inference proof of concept for single-batch greedy Qwen2 serving on a constrained
GPU. `CouncilEngine` combines regional KV storage, live rank-1 adapters, native
CUDA graph decode, a slab-backed intent catalog, and NREM patch publication.
Measured hardware: NVIDIA GeForce RTX 2060 6 GB on Windows WDDM.

## What the runtime does

- `StaticSlabAllocator` reserves 2,000,000,000 bytes outside PyTorch's allocator.
  With 64 MiB pages it provides 29 stable-address leases. Released pages are
  scrubbed on the compute stream before reuse.
- `LiveAdaptedQwenKernel` captures one decode graph per **base region**. Decode
  selects regions by `(token_position // page_size) % regions`; it retains the
  pretrained K/V projections and all preceding causal KV context.
- `LiveRankOneProjection` adds `scaling * (x @ a.T) * b` to a target projection,
  gated by position. Factors and an FP16 marker occupy slices of each ring page;
  the base linear weight stays in the model. Marker values are metadata, not gates.
- `IntentMatcher` caches repeated normalized queries and scans prototypes on a
  miss. Novel intent matching acquires a dynamic catalog page. This catalog result
  is reported as `routed_ring`; it does **not** select full-model decode graphs.
  `active_ring` describes the separate token-position routing policy.
- `NREMHotPatchBridge` orders producer, transfer and compute work for the
  single-adapter native path. Multi-adapter slices use ordered compute-stream
  copies. `wait=True` explicitly waits for publication; it is not nonblocking.
- `session_id` retains a kernel and KV storage between sequential turns.
  One engine accepts one active generation at a time; overlapping requests fail
  explicitly. A paused stream keeps model hooks installed but releases the native
  compute guard so background patches can proceed.

This is a library and a scripted serving demonstration, not an HTTP server,
a batched scheduler, a beam-search implementation, or an evaluated chat product.
Intent embeddings are supplied by callers. Use one engine per model and consume
and close each stream on the same thread. Do not externally run or mutate that
model while the engine has an active stream.

## Install and run

Python >=3.10; dependencies are declared in `pyproject.toml`. CPU CI uses Python
3.11 on Ubuntu and Windows and runs all unittest and pytest-style tests via pytest.
The `test` extra supplies pytest; `cuda` supplies Ninja and Accelerate (used by
checkpoint-loading benchmark scripts). CUDA PyTorch, nvcc and a matching C++
compiler must also be installed for native execution.

```powershell
. .\.buildtools\activate.ps1
.\.venv\Scripts\python.exe -m pip install -e . --no-build-isolation --no-deps
.\.venv\Scripts\moe2council-serve.exe --help

# Explicit tiny randomly initialized model on CPU
.\.venv\Scripts\moe2council-serve.exe --mock --stream --turns 2 --tokens 4 --device cpu --backend torch

# Real cached weights, two streaming turns, patch after the first emitted token
.\.venv\Scripts\moe2council-serve.exe --stream --turns 2 --tokens 8 --device cuda --backend native
```

Real mode reads `Qwen/Qwen2.5-1.5B-Instruct` from `.model-cache/hub` with
`local_files_only=True`. Populate that Hugging Face cache beforehand. Unavailable
weights fail explicitly; there is no silent mock substitution. The library CLI
loader uses `.to(device)` and does not require Accelerate. Run from the repository
with `python -m examples.serve_council` as an alternative to the installed command.

| Flag | Behavior |
| --- | --- |
| `--mock` | Tiny random Qwen on the selected device; does not force CPU |
| `--prompt TEXT` | First-turn prompt; default `What is the speed of light?` |
| `--turns N` | Positive turn count; default 3 |
| `--tokens N` | Positive tokens per turn; default 4 mock / 16 real |
| `--stream` / `--no-stream` | Token iteration / complete result; streaming default |
| `--device cpu|cuda` | Default CUDA when available, otherwise CPU |
| `--backend native|torch` | Default native with CUDA, otherwise torch |

The demo checks allocated memory after warmup and session close. On CPU there is
no GPU measurement; its zero value is a smoke-test result. Native availability
and allocator fallback are logged; inspect the initialized backend. The separate
hardware signoff checks allocated, reserved **and** device-used counters.

## Library example

```python
from contextlib import closing
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest

name = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(
    name, torch_dtype=torch.float16, attn_implementation="sdpa"
).to("cuda").eval()
engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(
    device="cuda", backend="native", capacity=512, regions=3,
    target_layers=(-1,), target_projs=("down_proj",), trigger_mode="always",
))
try:
    request = GenerationRequest(prompt="Explain quantum computing briefly.",
                                max_new_tokens=16, session_id="conversation")
    with closing(engine.generate_stream(request)) as stream:
        for token in stream:
            print(tokenizer.decode([token]), end="", flush=True)
finally:
    engine.close_session("conversation")
```

Use `engine.generate(request)` for a `GenerationResult`, or `request.stream=True`
for an iterator. Explicit zero/negative/noninteger token limits are invalid. An
empty `eos_token_ids=[]` overrides configured EOS tokens. Capacity is the total
cached sequence per session, not a separate capacity per region.

A subsequent turn must supply only new token input; the engine does not build chat
templates or deduplicate a transcript. Each turn caches prompt length plus returned
length minus one, because the final returned token has not been evaluated. Include
that final token in the next delta when a complete autoregressive transcript is
needed. Cache reuse alone establishes no dialogue-quality claim.

For patches, derive factor sizes from the target projection. Pass an input factor
of shape `(in_features,)` or `(1, in_features)` and an output factor of shape
`(out_features,)` or `(out_features, 1)` to `engine.patch_adapter(ring_id, a, b,
wait=True)`. Mismatched shapes, nonfinite/FP16-overflowing factors and markers are
rejected before engine state mutation. `rollback_adapter` zeroes factors and the
marker. Automatic host version counters advance on accepted submissions; FP16
marker storage rounds large values, and explicit versions may override counters.

## Verification

All local test and benchmark runs use the activated toolchain and explicit venv:

```powershell
. .\.buildtools\activate.ps1
$env:MOE2COUNCIL_TEST_NATIVE = "1"
$env:MOE2COUNCIL_TEST_REAL_WEIGHTS = "1" # cached real-weight CLI regression
.\.venv\Scripts\python.exe -m unittest discover tests
.\.venv\Scripts\python.exe -m pytest tests
.\.venv\Scripts\python.exe benchmarks/run_full_validation_suite.py --quick
.\.venv\Scripts\python.exe benchmarks/run_full_validation_suite.py
```

The sustained driver runs native unittest discovery, real-weight streaming and
three-turn prefix validation, then decode, 8/16-ring sustained projection serving,
and cold admission. Quick reduces measurement windows; it is a smoke profile.
The driver preserves failures and raw strict memory drift without rounding,
post-GC substitution or threshold relaxation. Pytest-only tests are run separately.
A Windows symlink permission skip is independent of CUDA capability.

Current measured results and limits:
[hardware signoff](benchmarks/final_hardware_signoff.md),
[machine-readable report](benchmarks/final_hardware_signoff.json),
[overnight audit and results](OVERNIGHT_LOG.md). Serving req/s measures full-page
slab projection probes, not full-model token generation or HTTP requests.

Design and evidence: [runtime architecture](docs/runtime_architecture.md),
[empirical evaluation](docs/empirical_evaluation.md),
[overview](docs/paper_overview.md). Earlier conversion, synthetic INT4 and observation
prototypes remain in `examples/`, `run_generation_kernel.py`, and `run_local_suite.py`.
