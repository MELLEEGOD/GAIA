# Layer-0 Input Rings

Run GAIA with a persistent `--state-dir`. The following requests use JSON on the loopback server. A ring starts with untrained weights. Use the same prompt and input format in calibration and chat.

## Register and calibrate

`POST /v1/gaia/inputs/spinup`

```json
{"ring_id":"sensor","modality":"timeseries","num_tokens":16}
```

The optional `target_ring` defaults to the current reasoning ring. Choose 8–32 tokens and a unique ID of up to 64 ASCII letters, digits, hyphens or underscores starting with a letter or digit. Up to 32 projectors can be registered.

| Modality | JSON data | Units in telemetry |
|---|---|---|
| timeseries | 1–4096 numbers or equal-width rows of 1–8 numbers, absolute value ≤ 10⁹ | Samples |
| bytes | 1–8192 integers in 0–255 or contiguous hex pairs | Bytes |
| vision_patches | Rectangular RGB array in height × width × 3 order, each channel an integer in 0–255, up to 256 × 256 | Pixels |

`POST /v1/gaia/inputs/calibrate`

```json
{
  "ring_id":"sensor",
  "steps":20,
  "examples":[
    {"data":[-1,-0.9,-1.1],"prompt":"Classify this signal. Reply with A or B only.","target_text":"A"},
    {"data":[1,0.9,1.1],"prompt":"Classify this signal. Reply with A or B only.","target_text":"B"}
  ]
}
```

This shows the wire format. For evaluation, use a larger balanced set and separate test examples. The 8 MiB request limit covers 1–32 examples, up to 96 formatted prompt tokens and 16 target tokens each. Calibration occupies the GPU owner for 1–60 AdamW steps and reports mean target-token cross entropy over the full training set before and after. VRAM is the server high-water mark including the slab arena. Only the new weights and metadata persist under `input_rings/`. The state manifest commits the generation and its graph edge together.

## Send a turn

`POST /v1/chat/completions`

```json
{
  "messages":[{"role":"user","content":"Classify this signal. Reply with A or B only."}],
  "input_ring_payload":{"ring_id":"sensor","data":[1.05,0.8,1.2]},
  "max_tokens":1,
  "temperature":0
}
```

Soft tokens precede the final user message terminator. They apply to this request only. Resend the payload when needed. Plain chat accepts one input ring per request. Document grounding, tool and agent requests use their existing separate paths. Mixed turns use GD-only sleep because the Phase 4B hypernetwork consumes token IDs.

With `stream: true`, handle the named `input_ring` SSE event separately from completion chunks. The event also appears on `/v1/gaia/telemetry` and under `x_gaia_telemetry.input_ring`. Its compression ratio is raw units per soft token. The verification driver separately counts Qwen tokens for a compact JSON or hex representation.

Use `GET /v1/gaia/inputs/rings` to inspect sizes, backlinks and metrics. Use `DELETE /v1/gaia/inputs/rings/sensor` to remove the example ring.

## Reproduce the gates

From the repository root in PowerShell, with the cached model weights available locally, run

```powershell
. .\.buildtools\activate.ps1
$env:HF_HUB_OFFLINE = '1'
python -u -m moe2council.gaia_inputs.verify_phase7
```

The driver uses temporary state, restarts in another process, and runs the Phase 6E regression chain. Add `--inputs-only` to run the first four gates alone.
