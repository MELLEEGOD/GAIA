# moe2council: Intent-Selected Fixed-Address Qwen Serving

[![CI](https://github.com/MELLEEGOD/GAIA/actions/workflows/ci.yml/badge.svg)](https://github.com/MELLEEGOD/GAIA/actions/workflows/ci.yml)

An inference proof of concept for Qwen2/2.5 serving on an RTX 2060 6 GB.
`CouncilEngine` connects intent-selected slab adapters, persistent KV caches,
CUDA graph decode, and background NREM publication. The local HTTP/SSE server
uses Python's standard library and the existing Torch/Transformers dependencies.

## v0.7 modular residual rings

The optional FP16 expert sheet keeps complete per-layer SwiGLU residuals in pinned
host RAM. Embeddings, attention, norms, LM head and the original Anchor FFN stay
resident. A width-256 cell holds gate/up/down matrices and a router vector;
zero-initialized down matrices preserve the base output exactly. Experts require
the common model and cannot run independently. Existing LoRA checkpoints and
Forge commands retain their formats.

```python
from moe2council.expert_sheet import ExpertSheet, SheetSlicePlan

# engine is an FP16 CouncilEngine; enable before its first session.
sheet = ExpertSheet.load("local_checkpoints/gaia_v7_6expert.sheet")
ring = engine.enable_modular_ring(sheet, slots=2)
engine.materialize_ring(SheetSlicePlan.column(sheet.spec, 0))
# Or select a different expert at every layer:
engine.materialize_ring(SheetSlicePlan.stitched(sheet.spec, [l % 6 for l in range(28)]))
```

Publish at a generation boundary on the owning thread. The dedicated copy stream
waits for preceding compute, copies fixed-address cells, publishes the GPU mask,
then fences subsequent decode. Graph replay runs all configured slots with
device-side masks and gates. It reads no host expert weights. Device-only replay
can avoid PCIe entirely; returning streamed tokens still requires scalar D2H
readbacks. See the [architecture](../docs/runtime_architecture.md) and the
[hardware report](../benchmarks/modular_ring_report.md) for measured scope and limits.

```powershell
moe2council-forge init-sheet --base-model <local-model> --output local_checkpoints/zeros.sheet --experts 5
moe2council-forge train-modular-expert --base-model <local-model> --data local_datasets/train/gsm8k.jsonl --output local_checkpoints/math.sheet --max-seconds 600
moe2council-forge pack-sheet --sources local_checkpoints/math.sheet local_checkpoints/zeros.sheet --output local_checkpoints/combined.sheet
```

Training freezes the common model, uses completion-only loss, checkpointing and
microbatch one, and caps local modular width at 512. The CLI process deadline
includes loading; timeout fails the run. The Python training API checks the
budget between optimizer steps. Training rejects test/eval/dev paths and accepts
labelled GSM8K/MBPP train rows or validated teacher traces. The
[Kaggle script](../scripts/kaggle_distill_modular_experts.py) trains up to six experts
on two T4s, then jointly calibrates their token gates on mixed training data.
That external workflow is supplied for execution on Kaggle; local qualification
does not establish T4 performance or expert accuracy gains.

## Prompt-routed expert sheets

The disjoint benchmark compares prompt-selected and static rings on the saved
cohort. For a binary sheet, the formal harness uses the native Qwen kernel and
reports routing accuracy, ring-cache counters, and peak owned VRAM.

```powershell
. .\.buildtools\activate.ps1
.\.venv\Scripts\python.exe scripts/eval_v2_v3_disjoint.py
.\.venv\Scripts\python.exe benchmarks/eval_formal_suite.py --mock --limit 4 --checkpoint local_checkpoints/gaia_v7_v2_ext.sheet
```

GAIA v8 uses the Bailing backbone from Ring-mini-2.0. Profiling reads the original
routed experts one layer at a time. Export writes FP16 backbone shards and an
expert-major host sheet with stitched domain columns. Pass `--calibration` with
a JSON object containing a list of prompts for each of the six domains. The
default calibration is a small smoke set. Pass `--source` to use an existing
safetensors snapshot and avoid downloading the source weights again.

```powershell
.\.venv\Scripts\python.exe scripts/gaia_v8_surgery.py --profile --export-sheet
```

```python
from moe2council.gaia_v8 import GaiaV8

model = GaiaV8.load("local_checkpoints/gaia_v8")
try:
    response = model.generate("Explain how series and parallel circuits differ.")
finally:
    model.close()
```

The default 4× YaRN export supports 131,072 rotary positions. Running that
entire context requires more FP16 KV memory than the RTX 2060 budget permits.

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
`--mock`, `--device`, `--backend`, `--model`, `--rank {1,4,8,16}` and
`--target-layers`, `--auto-intent`, `--max-active-sessions` (1),
`--max-offloaded-sessions` (8), `--max-host-bytes` (268435456),
`--kv-offload-dtype {fp16,int8}` (fp16),
`--speculative-lookup` and `--speculative-k` (4),
`--max-queue` (8), `--queue-timeout` (30 seconds), `--checkpoint-dir` and
`--checkpoint`. Real mode reads `Qwen/Qwen2.5-1.5B-Instruct`, or `--model`,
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
| `POST /v1/council/nrem/feedback` / `POST /v1/council/nrem/rollback` | Queue bounded CPU feedback updates or restore an available host history version; inspect `nrem.jobs` for completion |
| `GET /v1/council/intents` / `POST /v1/council/intents` | List/register text seeds or vector prototypes; batch registration accepts `{"intents": [...]}` |
| `POST /v1/council/checkpoints/save` / `POST /v1/council/checkpoints/load` | Save/load `{"path":"state.json"}` within an explicitly configured checkpoint directory; save optionally accepts `ring_id` |
| `GET /metrics` | Prometheus counters, gauges and latency summary count/sum pairs |
| `GET /dashboard` | Live ring/session/VRAM telemetry, intent registration, feedback and rollback controls/history |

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

Chat supports one text choice, EOS, `temperature`, `top_p`, `top_k`,
`repetition_penalty`, `seed`, `logit_bias`, `frequency_penalty`, `presence_penalty`,
`logprobs`, `top_logprobs`, string/list `stop`, and `max_completion_tokens`
(preferred over `max_tokens` when both appear). Defaults preserve greedy output.
Sampling runs outside the captured forward; fixed seeds reproduce identical
requests without recapture. Stop-prefix holdback prevents partial stop strings
from escaping SSE. `finish_reason` is `stop`, `length`, or `tool_calls` for function invocations.
With `stream_options: {"include_usage": true}`, SSE sends the terminal finish
chunk, then a usage chunk with `choices: []`, then `[DONE]`.
Beam search, continuous batching and authentication are not implemented.

`response_format={"type":"json_object"}` constrains generation to a JSON object.
For typed fields, use a strict schema, for example:

```python
body.update(max_completion_tokens=64, response_format={
    "type": "json_schema", "json_schema": {"name": "answer", "strict": True,
        "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}},
                   "required": ["ok"], "additionalProperties": False}}})
```

The supported subset includes objects, properties/required, boolean
`additionalProperties`, strings, enums, integers/numbers, booleans, null, arrays
and nullable type lists, plus standalone `anyOf` unions. Unsupported keywords are rejected. Masking uses exact
token bytes after the graph forward and reserves enough tokens to complete the
JSON value. Impossible budgets and text `stop` combined with JSON constraints
return 400; successful constrained completions finish with `stop` and valid JSON.
These constraints guarantee structure, not factual correctness or useful values.

Biases are added before temperature/filtering; frequency and presence penalties
are in [-2, 2], biases in [-100, 100]. With `logprobs=true`, choices carry per-token
UTF-8 bytes and effective post-control log probabilities; `top_logprobs` accepts
0..20. A selected token outside the top 20 has the -9999 sentinel. SSE attaches
records to token events even while visible text is buffered. Field shapes follow
the [Chat Completions reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).

The HTTP CLI's random `--mock` model now uses 256 byte tokens so JSON can be tested
without a GPU. The word-token demo/library mock remains unchanged. Old 32-token
HTTP mock checkpoints must be regenerated for this mock architecture; real Qwen
checkpoint format and vocabulary are unchanged.

Chat accepts standard function `tools` and `tool_choice` (`none`, `auto`,
`required`, or a named function). Qwen's chat template receives the definitions;
required/named calls constrain both the function name and its corresponding
argument schema. Automatic calls parse Qwen `<tool_call>` envelopes and validate
arguments before reporting a successful call. Responses use `message.tool_calls`,
stable `call_...` IDs and `finish_reason="tool_calls"`; SSE emits incremental
`delta.tool_calls` entries with an index and argument fragments.

Append the returned assistant message, then a `role="tool"` message with the
matching `tool_call_id` and text result, to continue a tool loop. History arguments
are parsed into objects before rendering Qwen's template, avoiding double encoding.
The server returns calls for the client to execute; it never executes functions.
Function parameter schemas use the supported subset above. Up to 128 definitions
and eight generated/history calls per message are accepted, subject to schema,
64 KiB tool-JSON and context limits. Missing/duplicate response IDs, invalid schemas
and unknown forced functions are rejected. Malformed generated calls fail rather
than returning executable-looking invalid arguments.
When JSON content formatting accompanies `auto`, it constrains a content response;
required/named calls use their argument schema instead of the content format.

`X-Council-Session` retains a session between requests. Send the complete messages
on each HTTP turn: the server reuses KV only when the encoded prefix matches the
actual cached tokens, otherwise it starts that session afresh. Usage includes
`prompt_tokens_details.cached_tokens`. Persistent sessions remain until explicit
Python `server.close_session(id)`, disconnect during generation, LRU eviction, or
shutdown. A bounded FIFO feeds one inference thread. HTTP 429 with
`Retry-After: 1` indicates a full queue or queued timeout; `--max-queue 0` restores
immediate overlap rejection. Queued disconnects are polled every 25 ms; active
JSON/SSE requests cancel between model forwards. Health, telemetry and patch
handling remain concurrent. Bodies are limited to 8 MiB.

Intent can be a registered label in `X-Council-Intent`, or `intent` in the JSON
body. Both a flattened OpenAI-client `extra_body` and a nested `extra_body.intent`
are accepted. JSON intent values can be a label, an embedding list, or
`{"label": "topic", "embedding": [1.0, 0.0]}` to register a label while routing.
`--auto-intent` derives vectors from CPU-pooled rows of the loaded model's own
embedding table when explicit intent is absent. Stopwords/punctuation are filtered;
seed-corpus IDF and inverse within-prompt frequency emphasize domain tokens. Register examples with
`{"label":"math","seed_texts":["Solve an equation","Compute a sum"]}`.
Each seed remains a distinct prototype; a ring scores its maximum cosine similarity.
Explicit vector lists are accepted as `"prototypes": [[...], [...]]` by the intent endpoint.
Configure `--min-similarity` and `--min-margin` to abstain to base Ring 0 for weak or
ambiguous matches. Leaving both unset preserves legacy dynamic-ring admission.
The encoder copies selected rows to CPU, adds no model weights or VRAM, and
ignores word order. It is a prototype matcher, not a separately trained semantic
encoder. Explicit vectors/labels take precedence.

## Forge and evaluate adapters offline

All 28 `Qwen2.5-1.5B` layers support ranks 1/4/8/16. The full rank-16 `down_proj`
bundle, including markers, occupies 9,404,472 bytes inside one existing 64 MiB page.
For full-depth serving, use `--rank 16 --target-layers (0..27)` in PowerShell.

```powershell
moe2council-forge import-peft --source LOCAL_PEFT_DIR --base-model LOCAL_MODEL_DIR --rank 16 --output math.json
moe2council-forge extract-svd --base-model LOCAL_BASE_DIR --specialist LOCAL_SPECIALIST_DIR --rank 16 --output code.json
moe2council-forge pack-council --bundle 1=math.json --bundle 2=code.json --intents seeds.json --base-model LOCAL_MODEL_DIR --output council.json
python benchmarks/eval_formal_suite.py --mock --limit 1 --output-dir tests/tmp_formal_smoke
python benchmarks/eval_formal_suite.py --limit 2 --max-tokens 128
```

`seeds.json` is a list such as `[{"label":"math","ring_id":1,"seed_texts":["Solve an equation","Compute a sum"]}]`.
Preload the result using `moe2council-server --checkpoint council.json --auto-intent`;
the CLI infers rank, layers and scaling from the verified checkpoint. Explicit
rank/layer flags remain available and must match.
The forge reads local safetensors or safe `weights_only` PEFT `.bin` files; it needs
no PEFT/lm-eval dependency. Standard unbiased linear LoRA is supported; DoRA,
RSLoRA, saved extra modules and bias adapters are rejected. Rank conversion uses
CPU QR/SVD; specialist extraction reads one layer at a time and reports FP16
relative Frobenius reconstruction error.

The [formal comparison](../benchmarks/formal_comparison_report.md) uses eight synthetic
mini-fixtures on cached weights: HF/Base/Council pass@1 is 75%/75%/87.5%, with
15.63/62.67/54.22 median steady tok/s. Council alone enables schema/tool constraints;
its deterministic adapters are synthetic, so this is not a specialist quality claim.
All configurations have raw zero post-close drift and zero drift after full teardown.
WDDM device-used saturation cannot exclude paging; owned peak is reported separately.
The [v5 sustained signoff](../benchmarks/final_hardware_signoff.md) qualifies all 30
stages: CPU/native pytest 303/409 passes, unittest 337 passes, and 16 isolated
cached-weight passes. Its 104 recorded raw three-counter checks are exactly zero.
Full-depth Graph/NREM medians are 57.22/56.54 tok/s. Two failed cold-admission p99
samples were retained before an identical retry passed; timing stability is host-dependent.
`--dataset-dir` accepts local `gsm8k.jsonl`, `humaneval.jsonl`, `ifeval.jsonl`, and
`tools.jsonl`; see [evaluation details](../docs/empirical_evaluation.md).

Checkpoint controls are disabled until `--checkpoint-dir` is supplied. For startup
preload, use `--checkpoint-dir checkpoints --checkpoint council.json`. The format
is versioned JSON with SHA-256 and FP16 payloads; save uses fsync and atomic replace.
Load validates the complete layout/catalog before publication and rolls back a
failed publication. Relative HTTP paths cannot escape the configured directory.
Checkpoints contain adapters and council state, excluding pretrained model weights,
tokenizers and session KV. Restart with matching model/tokenizer weights and layout;
the format checks architecture, not a complete pretrained-weight fingerprint.
Checkpoint controls require an idle generation lane; busy controls or unavailable
slab resources return 503. HTTP 429 is reserved for queue admission failures.

Hot-patch bodies use `ring_id`, optional `version`, and either one adapter's
fields or `adapters: [...]`. Each adapter supplies `layer` (or `target_layer`),
optional `target_proj` (default `down_proj`), `rank`, `a`, `b`, and optional
`scaling`. A is `[rank, in_features]`; B is `[out_features, rank]`. Rank must match
the server's fixed layout. Poll `/v1/council/status` for queued/published/failed
jobs and device-visible markers; HTTP acceptance alone does not prove publication.

The older scripted demo remains available as `moe2council-serve` or
`python -m examples.serve_council`, including `--mock --stream --turns 2`.

## Runtime and library API

Queue a bounded adapter micro-update with `POST /v1/council/nrem/feedback` and
`{"ring_id":0,"prompt":"The sky is","target_text":"The sky is blue"}`. The `202`
receipt is asynchronous: inspect `nrem.jobs` in status for `published` or `failed`.
`nrem.history.versions` lists available host history IDs; restore one with
`POST /v1/council/nrem/rollback` and `{"ring_id":0,"version":1}` (use an actual
available ID). The dashboard offers both controls. Library equivalents are
`submit_feedback(prompt, target_text, ring_id)`, `submit_rollback(ring_id, version)`
and `nrem_status()`; call `close_nrem_updates()` to drain its worker on shutdown.

The learner makes one CPU embedding-regression step using at most 128 tokens from
each text, with rank 1/4/8/16 and an actual FP16 effective-weight delta norm <=0.05
across all configured projections. It does not backpropagate through the language
model, and reduced surrogate loss does not establish improved answer quality.
Eight episodes may be pending/running; history retains up to eight versions per
ring within 32 MiB/256 records globally. History IDs differ from GPU version
markers: rollback restores factors and advances publication markers. If the global
cap evicts a resident ring's history, feedback snapshots its live weights; rollback
still needs a retained ID. Eviction and checkpoint replacement invalidate affected
history. These controls use the same
trusted-localhost boundary as the existing unauthenticated hot-patch endpoint.

Prompt lookup is opt-in: start the server with `--speculative-lookup
--speculative-k 4`, or set `speculative_lookup: true` and `speculative_k: 4` on a
chat request (`extra_body` is also accepted). Library requests/configs use the same
names; a request can override the server default. Draft length is bounded to 1..8.
The engine searches prompt/history suffixes and verifies drafts with the target
model in its existing KV slot. No draft model or second attention slot is loaded.
Status/metrics expose accepted/drafted counts, acceptance rate and tokens per step.
Copy-heavy prompts can benefit; low acceptance can be slower, so ordinary decode
remains the default. See the empirical evaluation for qualified workloads.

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
- One reusable GPU slot is the default. Idle sessions move to a bounded pinned
  host arena (pageable on CPU); LRU eviction enforces both session and byte caps.
  Shared leading system/developer token prefixes reuse snapshots across sessions.
  Prefix entries include intent, triggers and weight revisions, so NREM publication
  and checkpoint loads invalidate old entries. Prefixes yield to session storage.
  The host byte cap includes scratch and allocator rounding; effective frame
  capacity depends on model/context size and appears in `session_cache` telemetry.
  Close scrubs logical state and retains the warmed GPU slot/graph for reuse.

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
After host LRU eviction, direct delta callers must close the ID and resend the
full prompt. HTTP clients already send full transcripts and recover automatically.
Library callers may pass `shared_prefix` as an exact, proper token prefix on a
fresh session. Text prototypes use `register_intent_text(label, seed_texts)` or
`register_intents([...])`; `save_checkpoint(path)` and `load_checkpoint(path)`
accept trusted library paths, with optional `directory=` sandboxing.

Use `patch_bundle(ring_id, patches, ...)` for a multi-layer transaction, or
`patch_adapter` for one target. Per-patch scaling is folded into B; configured
engine scaling also applies. With a background worker, `wait=False` returns a
Future whose errors can be observed. `wait=True` waits for the publication task;
its returned CUDA event can be synchronized for explicit host completion. Native
inference reads are stream-ordered either way. `get_marker` reads on the compute
stream. Rollback preserves neighboring slices and resets the selected marker.
FP16 markers round large counters; explicit versions can override host counters.

## Verification and measurements

### v6 public evaluation

Sequential RTX 2060 results use the same 414 prompts, greedy temperature 0,
repetition penalty 1, seed 42 and 256-token cap. Council uses real 28-layer
rank-16 base-aligned Math/Code LoRA rings selected on separate dev data.
It improves synthetic JSON/tools but regresses HumanEval substantially; the
public results were not used to replace adapters or retune routing.

| Metric | HF FP16 | GAIA base | GAIA council |
| --- | ---: | ---: | ---: |
| GSM8K exact match | 60/100 | 60/100 | 60/100 |
| HumanEval pass@1 | 87/164 | 88/164 | 60/164 |
| IFEval strict prompts | 35/100 | 35/100 | 35/100 |
| Synthetic JSON/tools | 30/50 | 30/50 | 40/50 |
| Median steady tok/s | 17.64 | 63.07 | 55.03 |
| P99 ITL ms | 86.20 | 22.85 | 38.03 |
| Lookup acceptance | N/A | 41.92% | 33.49% |
| Peak owned bytes | 3,732,930,560 | 5,474,980,864 | 5,474,980,864 |
| Close / teardown drift, all three counters | 0 / 0 | 0 / 0 | 0 / 0 |

Both GAIA configurations retain one GPU KV slot. WDDM device-used saturated at
physical capacity; owned-memory bounds do not prove free physical headroom or
absence of paging. Math dev was base/SVD/LoRA 15/0/19 out of 24; code was
24/24/24 on simple synthetic dev functions, which failed to predict the public
regression. Held-out router accuracy was 87/88; public routing was 384/414.
See the [public report](../benchmarks/public_benchmark_report.md) and
[compact JSON](../benchmarks/public_benchmark_report.json) for pinned revisions,
strict scoring, TTFT, per-suite timings, all paired wins/regressions and limits.
The [historical v5 sustained signoff](../benchmarks/final_hardware_signoff.md)
remains separate and unchanged.

Final v6 verification: CPU pytest **318 passed / 127 skipped**, native pytest
**427 passed / 18 skipped**, unittest **355 passed / 18 skipped** (373 total),
and all 16 isolated cached-weight stages passed. Sustained qualification is
**30/30 after one cold-workload retry**; the original 16-ring p99 drift failure
(1.284 versus the unchanged 1.25 limit) is retained. All 114 recorded raw
three-counter drift snapshots are zero. See the
[verification report](../benchmarks/public_verification_report.json).

### Verification commands and historical qualification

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
.\.venv\Scripts\python.exe benchmarks/run_full_validation_suite.py --output-dir local_checkpoints/v6_hardware_signoff
.\.venv\Scripts\python.exe benchmarks/benchmark_adapter_bundles.py
.\.venv\Scripts\python.exe benchmarks/benchmark_full_model_sessions.py
.\.venv\Scripts\python.exe benchmarks/benchmark_v3_runtime.py
.\.venv\Scripts\python.exe benchmarks/benchmark_v4_engine.py
```

`MOE2COUNCIL_TEST_REAL_WEIGHTS=1` enables cached-weight intent, bundle, CLI and HTTP
tests. Run real-weight tests in isolated processes when combining parent-process
models with CLI subprocess models on a 6 GB GPU. `--quick` on the validation driver
is a smoke profile, not sustained qualification. `--output-dir` selects the summary
destination so a new run can preserve historical qualification. The driver runs CPU/native discovery,
isolated real-weight intent/bundle/CLI/HTTP/sampling/text/checkpoint/session and v4 feature tests,
both CLI help commands, the sustained local suite, and bundle, HTTP multi-session
and v3/v4 benchmarks in separate processes (30 stages). Latest raw stage data are
retained; prior attempts keep compact provenance, failure metrics and hashes.

Evidence and scope: [hardware signoff](../benchmarks/final_hardware_signoff.md),
[raw report](../benchmarks/final_hardware_signoff.json),
[runtime architecture](../docs/runtime_architecture.md),
[empirical evaluation](../docs/empirical_evaluation.md),
[system overview](../docs/paper_overview.md).
Serving req/s measures full-page projection probes, not full-model HTTP requests.
The full-model benchmark measures two interleaved retained sessions, live two-layer
rank-4/8 bundles and HTTP/SSE. It distinguishes server-token ITL from client chunk
gaps and checks raw allocated/reserved/device-used drift immediately after close.
The v3 stage compares greedy/sampled token arrival rates and p99, fresh/prefix-hit/
reused TTFT on the same warmed slot, three-session exact reloads, and checkpoint
round trips. The HTTP stress now uses one GPU slot and independently checks the
inactive session's FP16 host state. Context sizes and timing scopes differ from the single-layer local
CUDA-event decode gate; compare matched workloads.
Measurements retain the warmed model, allocator, slots and server worker as the baseline;
CPU zero counters are smoke results, not GPU evidence. No dialogue-quality or
cross-hardware performance claim follows from these mechanism checks.

The sustained v3 stage on the RTX 2060 measured 54.76 / 52.95 tok/s for greedy /
sampled generation (p99 ITL 19.14 / 24.93 ms). On the same warmed slot, fresh /
256-token prefix-hit / reused-session TTFT was 517.58 / 59.63 / 63.94 ms. A complete
KV swap took 14.95 ms median; checkpoint save/load round trip took 58.36 ms median.
All measured close, swap, load and teardown drifts were exactly zero across the
three counters. The one-slot owned peak was 5,435,134,976 bytes, versus the historical
two-slot v2 HTTP workload's 5,535,798,272 bytes; context sizes and workloads differ.
See the empirical evaluation for timing scopes, test counts and retained failures.

The v4 benchmark compares FP16/INT8 complete frames and swaps, raw/schema token
delivery rates, standard/lookup copy workloads, and feedback/rollback timings with
actual changed/restored logits. Tiny mode is a smoke profile; real runs shortened
below 96 tokens/four trials are labeled `short_real_smoke`. The final signoff uses
the full settings and fresh raw memory checks throughout.

The final v4 run passed all 24 sustained stages: CPU/native pytest 278/372 passes,
native unittest 300 passes, and 13 isolated real-weight passes (skips are reported
in the signoff). INT8 swaps took 1.93 ms versus FP16's 8.32 ms with 1.774x smaller
frames and a 2x smaller arena. Raw/schema steady delivered decode was 60.98/59.93
tok/s with 100% schema validity. Repetitive copy lookup reached 181.45 versus
59.38 tok/s (3.056x, 100% draft acceptance); feedback/rollback medians were
5.60/1.90 ms. All measured raw drifts were zero; one-slot owned peak was
5,435,134,976 bytes. These workload-specific figures do not establish universal
INT8 fidelity, general lookup speedups or improved model quality.

### Stage 3: recalibrate the original math/code gates

Run `python -m moe2council.adapter_forge calibrate-gates --base-model <local-model> --data <mixed-train.jsonl> --output <recalibrated.sheet>`.
The defaults read `local_checkpoints/math.sheet` as expert 0 and
`local_checkpoints/code.sheet` as expert 1. Both sources must contain one expert;
projection tensors and the base model remain frozen. The output is a new sheet.

Mixed training rows retain the usual train-only provenance requirements. Add
`"domain": "math"` or `"domain": "code"` to teacher traces for supervised routing;
GSM8K and MBPP rows infer these labels from their dataset provenance. Unlabelled
chat rows receive language-model, balancing and z-losses without router CE.
The objective adds per-layer token-batch softmax load balance
`0.02 * (E * sum(mean(p)^2) - 1)`, domain cross-entropy with weight 1,
and `0.001 * mean(logsumexp(router_logits)^2)` to language-model loss.
Microbatch size remains one sequence; balance is over tokens in that sequence.
Inference retains the existing independent sigmoid residual gates. These losses
encourage balanced, domain-aware gates; held-out evaluation must establish whether
calibration actually improves quality or prevents collapse.

The forced-routing diagnostic can be reproduced with
`python scripts/diagnose_forced_routing.py` after sourcing `.buildtools/activate.ps1`.
It uses the saved evaluation IDs and bypasses learned gates completely, activating
only the requested expert with residual scale 1 or 0.5.

Modular training and `calibrate-gates` accept `--residual-scale` (default 0.25)
and `--beta-kl` (default 0.02). New residual down projections start at zero;
SFT masks prompt labels with -100. KL(base || adapted) uses shifted completion
positions only, with a no-grad frozen-base pass and chunks of eight vocabulary
rows for FP32 KL computation. Export folds residual scale into down_proj because
version-1 sheets contain only tensors. Inference must not multiply that scale
again. When recalibrating an already scaled sheet at its existing strength, pass
`--residual-scale 1`; a smaller scale deliberately attenuates it again.
