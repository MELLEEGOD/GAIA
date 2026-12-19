# AstralCache

GAIA checks the CPU cache on the runtime owner before calling the Radix-backed generator. Only completed, nonempty assistant responses are admitted. The cache stores prompt and response text, including any reasoning and citations, in plain JSON at `<state-dir>/semantic_cache/index.json`. Protect that directory like conversation history. The index and calibration counts are disposable and excluded from canonical memory export. Use `--fresh-state` to start over with all GAIA state, or use the cache invalidation route to clear only answers.

The default encoder uses Qwen token IDs, stemmed words and character n-grams. It also checks the local Hugging Face hub for safetensors snapshots of all-MiniLM-L6-v2, paraphrase-MiniLM-L6-v2 and bge-small-en-v1.5. It never downloads weights. The index rebuilds vectors on load. Changes to the canonical snapshot, active Deep NREM adapter or ingested document generations invalidate the answer pool. A manual flush preserves calibration.

## Configuration

| CLI | Default | Meaning |
| --- | --- | --- |
| `--semantic-cache-max-entries` | 4096 | Total LRU limit across all scopes |
| `--semantic-cache-error-budget` | 0.045 | Maximum estimated error probability |
| `--semantic-cache-probe-rate` | 0.02 | Fraction of accepted proposals routed to live verification |

Set `semantic_cache` to false in a chat request for a live answer without admission. Tool, agent, structured, multimodal, memory-writing, long (>2048 characters) and high-temperature (>0.2) requests also bypass. Hits emit a complete answer through the usual response format. Their zero token counts describe GPU work.

- GET `/v1/gaia/cache/stats` returns counters, verified proposal errors, probe outcomes and trust buckets. Hit rate excludes bypasses. Average hit time measures lookup only.
- POST `/v1/gaia/cache/config` accepts any subset of `{"enabled":true,"error_budget":0.045,"probe_rate":0.02}`. Runtime settings last until restart.
- POST `/v1/gaia/cache/invalidate` accepts `{}` for all answers or a partial signature such as `{"scope":{"harness_version_id":"base","enable_thinking":false}}`. All supplied fields must match.

## Verification and limits

The selector uses the top eight positive cosine scores. It pools normalized answers and calculates each Shapley score in two linear passes. A conservative text check preserves operands and argument order. Trust is shared across scopes, while candidate answers are scoped. Bucket keys represent threshold flags for similarity, winning support, support margin and mean similarity. Values count comparisons and errors. The confidence field uses a Beta(1,1) prior. Reuse requires the 95% Wilson lower bound to clear the configured target, and the verified eligible prefix must have room for one additional error. A clean bucket needs 82 verified comparisons at the default budget.

Probes return the live answer and feed the comparison back into calibration. Exact normalized agreement with the backend is a proxy for correctness. Correlated examples or changing workloads can make calibration optimistic. No sampled method can guarantee the error fraction on unseen answers. Set the budget to zero to force live verification.

From the repository root in PowerShell, run

```powershell
. .\.buildtools\activate.ps1
python -u -m moe2council.gaia_cache.verify_phase9b
```

Use `--offline-only` for the labeled CPU replay, `--cache-only` for gates 1–4 or `--regressions-only` for the inherited regression chain. Live gates require exclusive use of the GPU.
