# GAIA v1.0 · Local Neural OS

GAIA runs a frozen INT4 Qwen3-4B on a Windows workstation. A single GPU owner serves chat, tools and visual action proposals. Host memory holds reusable context. Idle periods let the system consolidate selected experiences into adapters.

[Technical paper](docs/GAIA_Technical_Paper_v1.pdf) · [Markdown source](docs/gaia_paper.md) · [Earlier Council serving guide](docs/legacy_serving.md)

## Four design constraints

- **Memory** stays within a practical ceiling of <= 4.50 GiB reserved, including the native arena.
- **KV fidelity** stays at 100% uncompressed FP16 across three slab zones (anchors, recent window and spotlight). Attention selects which pages to read.
- **Graph stability** requires 0 CUDA-graph recaptures after warmup. The reported checks observed zero wherever instrumented.
- **Offline portability** keeps canonical traces, sources and calibration examples separate from hardware-specific execution state.

```text
HTTP / SSE / MCP
       |
       v
9B AstralCache (CPU) ---- eligible hit ---> reply
       | miss or bypass
       v
6D Radix (per-tab prefixes) <--- 6C documents / 6E sidecar context
       | restore exact KV, prefill suffix
       v
Frozen INT4 Qwen3-4B   [sm_75 + EAGLE-3] <--> FP16 slabs
       |
       +--- Layer-0 InputRings (7) <--- raw payloads
       +--- gaia_gui (9C) ---> proposed action and location
       |
       v
9A Wake Harness (propose -> probe -> compose)
       | admitted evidence
       v
8 Preemptible 36-layer Deep NREM ---> adapters / canonical state
```

## Quickstart

Use the prepared Windows 11 checkout with an AVX2 CPU, RTX 2060, cached weights and tokenizer, local native toolchain, PyTorch 2.7.1+cu126 and Transformers 4.51.3. The activation script is local machine setup and is ignored by Git. On another machine activate the equivalent pre-provisioned environment. No downloads occur in these steps.

```powershell
. .\.buildtools\activate.ps1
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:PYTHONIOENCODING = "utf-8"
python -m moe2council.http_server --gaia --host 127.0.0.1 --port 8080 --state-dir local_state
```

Open [the console](http://127.0.0.1:8080/). Keep the server on loopback. External MCP peers are optional and require an explicit `--mcp-config`.

### MCP clients

Use this portable `.mcp.json` entry with a client that launches the activated Python from the repository root. For Cursor and Copilot CLI, merge the entry into the client's MCP configuration. For VS Code use `.vscode/mcp.json`, change `mcpServers` to `servers` and set `"type": "stdio"` on the entry. The bridge shares the running server and uses MCP `2026-07-28`. See the [bridge guide](moe2council/gaia_mcp/README.md) for the protocol subset.

```json
{
  "mcpServers": {
    "gaia": {
      "command": "python",
      "args": ["-m", "moe2council.gaia_mcp.stdio_server", "--url", "http://127.0.0.1:8080/mcp"]
    }
  }
}
```

### Primary endpoints

- `GET /v1/models`, `POST /v1/chat/completions` (set `"stream": true` for SSE), `POST /mcp`
- `GET /v1/gaia/state`, `GET /v1/gaia/telemetry` (SSE), `GET /v1/gaia/sessions`
- `GET /v1/gaia/cache/stats`, `GET /v1/gaia/radix/stats`, `GET /v1/gaia/memory/deep_nrem`
- `POST /v1/gaia/ingest/upload`, `POST /v1/gaia/ingest/repo`, `POST /v1/gaia/sleep/nrem`
- `POST /v1/audio/transcriptions`, `POST /v1/gaia/vision/analyze`, `POST /v1/gaia/gui/step`

### Move canonical state

Stop the server before export. Protect the archive like the original documents. Rehydrate into an empty directory, then start the target server to rebuild local state.

```powershell
python -m moe2council.gaia_memory.portable export --state-dir local_state --out gaia-memory.zip
python -m moe2council.gaia_memory.portable rehydrate --archive gaia-memory.zip --state-dir local_state_restored
python -m moe2council.http_server --gaia --port 8080 --state-dir local_state_restored
```

## RTX 2060 results

### Core inference engine

| Stage | Verified result | Peak reserved GiB |
|---|---|---:|
| 1-4A mapped EAGLE-3 | 3/3 needle retrieval | 3.650390625 |
| 4B warm start | Retention passed | 3.994140625 |
| 5B persistence | 5/5 HTTP recall after restart | 4.0078125 |
| 5C constraints | 6/6 JSON + 4/4 required tools | 3.908203125 |
| 6A Opt1, 1,024 tokens | 0.60612 s at 1,689.43 tok/s | 3.4277 |
| 6A Opt1, 8,192 tokens | 5.05480 s at 1,620.64 tok/s | 3.4277 |
| 6A Opt1, 16,384 tokens | 9.73360 s at 1,683.24 tok/s | 3.4277 |
| 6A Opt1, 32,768 tokens | 19.52289 s at 1,678.44 tok/s | 3.4277 |

Each row reports its own stage. Opt1 used one warmed, synchronized sample per length with speculation off. At 32K, FP32 accumulation took 19.52 s against a target of <15 s. The standalone Opt1 and Deep NREM peaks span 3.428 GiB to 4.203 GiB (rounded). See `local_outputs/6a_opt1_results.md` for the matched runs.

### OS subsystems

| Subsystem | Verified result | Peak reserved GiB |
|---|---|---:|
| 6B MCP | 0 recaptures | 3.966796875 |
| 6C ingestion | 3/3 restart recall | 3.951171875 |
| 6D Radix | FP16 max error 0.0 | 3.9453125 |
| 6E CPU sidecars | Voice and vision gates passed | 3.943359375 |
| 6E transient CUDA | Voice and vision gates passed | 3.919921875 |
| 7 InputRings | 12/12 each, bytes and time series | 4.146484375 |
| 8 Deep NREM | Preemption and restart passed | 4.203125 |
| 9A Wake | Rule recalled after flush | 4.14453125 |
| 9B AstralCache | 0 incorrect among 78 offline hits | 4.193359375 |
| 9C GUI | 66.67% held-out action accuracy | 4.068359375 |

Peaks refer to the live phase, excluding nested regressions. The 9B correctness sample ran offline and its peak comes from live seeding. The slowest recorded 9B HTTP hit took 28.30 ms (SSE). The [evidence excerpts](docs/release_evidence.json) identify each run.

## Honest scope and limitations

- The 32K speed gate failed. Decode bandwidth also missed thresholds twice before passing on retry. A successful driver exit alone does not establish the speed target.
- Phase 6E exercised built-in offline fallbacks. Color summaries and non-linguistic audio features provide no evidence of general vision or speech recognition.
- Phases 7 and 9C used synthetic calibration data. The GUI errors were CLICK/DONE confusions. GUI output is declarative only. TYPE can generate text, but GAIA never injects host input.
- Cache correctness is sample-specific. Migration was tested by rebuilding local state. Other accelerators require independent validation.

## Repository and verification

Inside `moe2council/`, `gaia_qwen3`, `gaia_control`, `gaia_slabs` and `gaia_spec` implement inference. `gaia_server/static` contains the offline console. `gaia_cache`, `gaia_mcp`, `gaia_ingest` and `gaia_sidecar` handle requests. `gaia_inputs` and `gaia_gui` handle continuous inputs. `gaia_sleep`, `gaia_memory` and `gaia_harness` handle adaptation. See `tests/` for suites and `docs/` for the paper and build source.

```powershell
python docs/build_paper.py
python scripts/verify_gaia_v1.py --fast
python scripts/verify_gaia_v1.py --full
```

Fast mode runs the five release pytest suites, checks inline JavaScript with local Node, compares both documents with evidence and checks the A4 PDF. Full mode needs exclusive GPU access. Stop the server first. It runs the live drivers sequentially and reports the Opt1 speed target separately from driver completion.
