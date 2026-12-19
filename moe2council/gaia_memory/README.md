# GAIA memory

Use the usual GAIA server with a persistent `--state-dir`. A completed user turn
is scored on the CPU. The scorer uses the probability of the first completion
token under the unmasked prefill distribution, capped at six nats, plus a
per-session moving average. Production prefill projects only that boundary
row. The score timer excludes storage and telemetry.

The recognizer accepts short English assertions, preferences, corrections,
specifications and recovery notes up to 2,048 characters per turn. Each
recognized clause has its own identity. A keyed correction supersedes only
the corresponding clause. Explicit questions may count as reuse. Model
answers, tool output, reference chunks and projected input tokens never
supply new factual labels. Review the recognized facts in **Deep Memory**.
Revocation removes a fact from training and export. The local audit log
retains its original text. Reset any conversation whose own messages still
contain stale information.

The single GPU owner services queued jobs when auto-sleep is enabled and
the idle NREM threshold has elapsed. Fast jobs replay the ring's canonical
facts through Phase 4B. A failed fast fit can promote the facts to deep
training. Deep jobs train on active deep traces together, including composed
two-hop reporting relationships. Each tick evaluates or updates one minibatch.
Foreground requests interrupt at layer boundaries. A checkpoint includes
the optimizer and the dataset version. Only a matching version can resume.
Deep adapters are shared across plain chat sessions. Input, tool and
document paths temporarily disable them. Activating an adapter invalidates
cached prefixes and leaves captured graph storage intact.

## Transfer

Use the CLI with the source server stopped. The destination must be empty.
Both JSON and ZIP are supported.

```powershell
. .\.buildtools\activate.ps1
python -m moe2council.gaia_memory.portable export --state-dir .\local_state --out .\memory.zip
python -m moe2council.gaia_memory.portable rehydrate --archive .\memory.zip --state-dir .\fresh_state
```

Start GAIA on the destination without `--fresh-state`. Its first boot rebuilds
document prefixes and input projectors from the staged archive. The idle
worker then consolidates the active traces. Conversation routing vectors
are initialized from the destination model's expert signatures. The archive
preserves edges, weights and visit counts. Old calibrated projectors created
before calibration history was recorded require their original examples.
Archives contain private plaintext, including document text and calibration
payloads. Transfer them only between trusted machines.

On a running server, POST an empty JSON object to `/v1/gaia/memory/export`.
POST the returned JSON to `/v1/gaia/memory/rehydrate` on a pristine server.
GET `/v1/gaia/memory/admission` or `/v1/gaia/memory/deep_nrem` for snapshots.
POST `{"trace_id":"…"}` to `/v1/gaia/memory/revoke`. The existing telemetry
stream carries `admission` and `deep_nrem` events.

## Verification

Run `python -u -m moe2council.gaia_memory.verify_phase8` in the project CUDA
environment with exclusive GPU access. Use `--memory-only` for gates 1–4 or
`--regressions-only` for the Phase 7 regression chain. The measured recall
checks use greedy generation from clean sessions with no retrieved answers
inserted into the prompt.

