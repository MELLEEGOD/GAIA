# moe2council: Intent-Selected Fixed-Address Qwen Serving

[![CI](https://github.com/MELLEEGOD/GAIA/actions/workflows/ci.yml/badge.svg)](https://github.com/MELLEEGOD/GAIA/actions/workflows/ci.yml)

An inference proof of concept for greedy Qwen2/2.5 serving on an RTX 2060 6 GB.
`CouncilEngine` connects intent-selected slab adapters, persistent KV caches,
CUDA graph decode, and background NREM publication. The local HTTP/SSE server
uses Python's standard library and the existing Torch/Transformers dependencies.

## Run the server

```powershell
. .\.buildtools\activate.ps1
.\.venv\Scripts\python.exe -m pip install -e . --no-build-isolation --no-deps
.\.venv\Scripts\moe2council-server.exe --help

# Explicit random tiny model; no NVIDIA driver required
.\.venv\Scripts\moe2council-server.exe --mock --device cpu --backend torch

# Cached real weights, two final MLP layers, rank four
.\.venv\Scripts\moe2council-server.exe --device cuda --backend native --rank 4 --target-layers -2 -1
```

The default address is `127.0.0.1:8000`. Flags include `--host`, `--port`,
`--mock`, `--device`, `--backend`, `--model`, `--rank {1,4,8}` and
`--target-layers`. Real mode reads `Qwen/Qwen2.5-1.5B-Instruct`, or `--model`,
from `.model-cache/hub` with `local_files_only=True`. Populate the cache first;
unavailable weights fail rather than substituting a mock. Inspect `/healthz` for
the actual backend if the requested native extension is unavailable.

| Endpoint | Behavior |
| --- | --- |
| `GET /healthz` | Readiness/liveness status, active backend and device |
| `GET /v1/models` | OpenAI-compatible model listing (`mock-qwen` in mock CLI mode) |
| `GET /v1/council/status` | Sessions, resident/leased rings, slab utilization, versions/markers, recent patch jobs and three VRAM counters |
| `POST /v1/chat/completions` | Complete JSON or `stream: true` SSE deltas, ending in `data: [DONE]` |
| `POST /v1/council/hot-patch` | Validate and queue a live adapter bundle; HTTP 202 returns a job ID and pending marker status |

For example, against the mock server:

```python
import json
from urllib.request import Request, urlopen

body = dict(model="mock-qwen", messages=[dict(role="user", content="Hello")],
            max_tokens=8, temperature=0)
request = Request("http://127.0.0.1:8000/v1/chat/completions",
                  data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
with urlopen(request) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
```

The implemented chat subset is text, greedy decoding, one choice and configured
EOS termination. Use `temperature=0`; sampling, tools, beam search and a batched
scheduler are not implemented. The server has no authentication layer.

`X-Council-Session` retains a session between requests. Send the complete messages
on each HTTP turn: the server reuses KV only when the encoded prefix matches the
actual cached tokens, otherwise it starts that session afresh. Usage includes
`prompt_tokens_details.cached_tokens`. Persistent sessions remain until explicit
Python `server.close_session(id)`, disconnect during generation, or shutdown.
Overlapping generation returns HTTP 429 with `Retry-After: 1`; health, status and
patch handling remain concurrent. Bodies are limited to 8 MiB.

Intent can be a registered label in `X-Council-Intent`, or `intent` in the JSON
body. Both a flattened OpenAI-client `extra_body` and a nested `extra_body.intent`
are accepted. JSON intent values can be a label, an embedding list, or
`{"label": "topic", "embedding": [1.0, 0.0]}` to register a label while routing.
Embeddings come from the caller; there is no embedding model dependency.

Hot-patch bodies use `ring_id`, optional `version`, and either one adapter's
fields or `adapters: [...]`. Each adapter supplies `layer` (or `target_layer`),
optional `target_proj` (default `down_proj`), `rank`, `a`, `b`, and optional
`scaling`. A is `[rank, in_features]`; B is `[out_features, rank]`. Rank must match
the server's fixed layout. Poll `/v1/council/status` for queued/published/failed
jobs and device-visible markers; HTTP acceptance alone does not prove publication.

The older scripted demo remains available as `moe2council-serve` or
`python -m examples.serve_council`, including `--mock --stream --turns 2`.

## Runtime and library API

- The native allocator reserves **2,000,000,000 device bytes**, outside PyTorch's
  allocator. Default 64 MiB pages provide 29 stable-address leases, scrubbed before reuse.
- Intent selection chooses adapter ownership independently of chronological KV
  pages. Batch and streaming APIs resolve intent on every turn, preserving ring 0.
  A fixed adapter buffer supports rings admitted after capture without recapture
  or device allocation when switching an existing session's intent.
- Unspecified intent retains the base token-position decode route. All prior KV
  pages remain visible; pretrained K/V projections retain dense Qwen semantics.
- Multi-layer/rank-r bundles publish through one ordered slab-prefix transfer.
  Invalid shapes, duplicates, NaN/Inf, FP16 overflow and bounds violations reject
  before changing any target weights or version bookkeeping.
- One engine owns one active generation. Retained session caches can alternate
  sequentially; active streams must be consumed and closed on their owning thread.

```python
from contextlib import closing
from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest

# model/tokenizer are an eval-mode Qwen and its tokenizer, already loaded.
engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(
    device="cuda", backend="native", capacity=512, regions=2,
    rank=4, target_layers=(-2, -1), trigger_mode="always"))
engine.register_intent("first", 0, [1., 0.])
engine.register_intent("second", 1, [0., 1.])
try:
    request = GenerationRequest(prompt="Explain briefly.", intent_label="second",
                                max_new_tokens=16, session_id="conversation")
    with closing(engine.generate_stream(request)) as stream:
        for token in stream:
            print(token)
finally:
    engine.close_session("conversation")
```

`generate(request)` returns `GenerationResult`; `request.stream=True` returns an
iterator. `query_embedding` supplies explicit intent vectors. Unlike HTTP, direct
library callers supply **only new input tokens** on later turns. A turn caches
prompt length plus returned length minus one: include the last returned token in
the next delta when constructing a complete autoregressive history. Capacity bounds
the total session sequence, not each region. Empty `eos_token_ids=[]` disables a
configured EOS list; explicit zero/negative/noninteger token limits reject.

Use `patch_bundle(ring_id, patches, ...)` for a multi-layer transaction, or
`patch_adapter` for one target. Per-patch scaling is folded into B; configured
engine scaling also applies. With a background worker, `wait=False` returns a
Future whose errors can be observed. `wait=True` waits for the publication task;
its returned CUDA event can be synchronized for explicit host completion. Native
inference reads are stream-ordered either way. `get_marker` reads on the compute
stream. Rollback preserves neighboring slices and resets the selected marker.
FP16 markers round large counters; explicit versions can override host counters.

## Verification and measurements

Use `.venv/Scripts/python.exe`, and activate `.buildtools/activate.ps1` for native
builds. `test` supplies pytest; `cuda` supplies Ninja/Accelerate. Native execution
also requires CUDA PyTorch, nvcc and a matching C++ compiler.

```powershell
# CPU-only simulation (setting the value inside Python also works on Windows)
.\.venv\Scripts\python.exe -c "import os; os.environ['CUDA_VISIBLE_DEVICES']=''; os.environ['PYTORCH_NVML_BASED_CUDA_CHECK']='1'; os.environ.pop('MOE2COUNCIL_TEST_NATIVE', None); import pytest; raise SystemExit(pytest.main(['tests']))"

. .\.buildtools\activate.ps1
$env:MOE2COUNCIL_TEST_NATIVE = "1"
Remove-Item Env:MOE2COUNCIL_TEST_REAL_WEIGHTS -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m pytest tests
.\.venv\Scripts\python.exe -m unittest discover tests
.\.venv\Scripts\python.exe benchmarks/run_full_validation_suite.py
.\.venv\Scripts\python.exe benchmarks/benchmark_adapter_bundles.py
.\.venv\Scripts\python.exe benchmarks/benchmark_full_model_sessions.py
```

`MOE2COUNCIL_TEST_REAL_WEIGHTS=1` enables cached-weight intent, bundle, CLI and HTTP
tests. Run real-weight tests in isolated processes when combining parent-process
models with CLI subprocess models on a 6 GB GPU. `--quick` on the validation driver
is a smoke profile, not sustained qualification. The driver runs CPU/native discovery,
isolated real-weight intent/bundle/CLI/HTTP tests, both CLI help commands, the sustained
local suite, and the bundle and HTTP multi-session benchmarks in separate processes.

Evidence and scope: [hardware signoff](benchmarks/final_hardware_signoff.md),
[raw report](benchmarks/final_hardware_signoff.json),
[runtime architecture](docs/runtime_architecture.md),
[empirical evaluation](docs/empirical_evaluation.md),
[system overview](docs/paper_overview.md).
Serving req/s measures full-page projection probes, not full-model HTTP requests.
The full-model benchmark measures two interleaved retained sessions, live two-layer
rank-4/8 bundles and HTTP/SSE. It distinguishes server-token ITL from client chunk
gaps and checks raw allocated/reserved/device-used drift immediately after close.
Measurements retain the warmed model, allocator and server worker as the baseline;
CPU zero counters are smoke results, not GPU evidence. No dialogue-quality or
cross-hardware performance claim follows from these mechanism checks.
