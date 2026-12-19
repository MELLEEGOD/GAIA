# Phase 9C GUI Agent

The local GAIA server predicts declarative actions. It has no mouse, keyboard or browser executor. GUI calls share the existing GPU owner and captured decoder, and skip semantic lookup, admission and chat history.

## Local use

Start the normal GAIA server with a persistent state directory. In PowerShell, run the following from the repository root with a local screenshot.

```powershell
$gui = 'http://127.0.0.1:8080/v1/gaia/gui'
$step = @{
    session_id = 'form'
    goal = 'Fill the input field with the word violet.'
    image_base64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes((Resolve-Path '.\form.png')))
}
Invoke-RestMethod "$gui/step" -Method Post -ContentType application/json -Body ($step | ConvertTo-Json)
Invoke-RestMethod "$gui/status"
Invoke-RestMethod "$gui/reset" -Method Post -ContentType application/json -Body '{"session_id":"form"}'
```

The MCP tool `gaia_gui_step` takes the same step fields over `POST /mcp` with protocol version `2026-07-28`. A GUI step accepts only a local PNG or BMP as base64 or a matching data URI. Phase 6E limits apply, including 8 MiB decoded, at most 4096 pixels on either axis and 8,388,608 pixels overall. Goals are limited to 96 formatted tokens. Coordinates are fractions of full screen width and height from the top left.

Each step selects up to 24 of 144 cells. A session keeps a sliding window of 33 FP16 history rows in host RAM. The 65th session evicts the least recently used session. A successful calibration clears history because it changes the soft-token representation. The server does not persist step screenshots or generated text. SSE `gui_step` events include action and timings and omit the text payload.

The optional `step_budget` bounds generated payload tokens, capped at 24. The default `min_confidence` is zero. A positive threshold routes uncertain predictions to TYPE. Only TYPE appends the text cue to the populated prefix. Inspect predictions before use, particularly for an uncalibrated model or an unfamiliar screen.

## Calibration

The heads and visual projector start with deterministic random weights. Train on local examples before relying on predictions. The following example illustrates the request format for a single labeled field. Use varied screens and actions for actual calibration.

```powershell
$example = @{ goal=$step.goal; image_base64=$step.image_base64; action='TYPE'; coords=@(0.35,0.54) }
$batch = @{ examples=@($example); steps=32 }
Invoke-RestMethod "$gui/calibrate" -Method Post -ContentType application/json -Body ($batch | ConvertTo-Json -Depth 5)
```

Send 1–32 examples and 1–60 updates per request. Each example uses one of CLICK, DOUBLE_CLICK, SCROLL_UP, SCROLL_DOWN, TYPE, BACK, HOME or DONE. Supply two normalized coordinates for every example. Only CLICK, DOUBLE_CLICK and TYPE contribute to coordinate loss. Initial updates use Phase 7 layer checkpointing. Subsequent readout updates reuse detached query states for several history lengths.

The atomic file `gui_agent/state.json` under the state directory contains FP16 safetensors encoded in base64, training metrics and calibration datasets. **Phase 8 exports include the labeled screenshots and goals.** Treat these archives as private. Step history is transient. A GUI calibration uses at most 32 batches and 32 MiB of dataset JSON in total.

## Verification

```powershell
. .\.buildtools\activate.ps1
python -u -m moe2council.gaia_gui.verify_phase9c
```

Use `--gui-only` for gates 1–4 or `--regressions-only` for the recursive Phase 9B through 5B suite, TTFT and the two pytest modules. Run sequentially on an exclusive GPU. The benchmark uses server processing time and a warmed constrained JSON vocabulary. It reports predictions on synthetic layouts, not desktop-wide accuracy.

