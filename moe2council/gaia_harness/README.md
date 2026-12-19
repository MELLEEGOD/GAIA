# GAIA wake harness

Run the standard GAIA server with a persistent `--state-dir` and a trusted
`--workspace-root`. Leave auto-sleep enabled for automatic consolidation.
Without a workspace, the harness can probe text guidance only. No kernel,
decoder, graph or KV storage configuration is required.

A failed local tool call during an agent turn triggers one probe. Set
`harness_adapt: true` on a chat request to request a round explicitly.
The flag enables agent mode. Set `k` to 1 or 2. A tool failure holds the
final answer until selection. An improved probe can supply the answer.
Probe output stays out of the token stream. The response's `harness`
field records the reference, proposals, probe trajectories and selected diff.

The candidates come from a bounded set of workflow and domain rules.
Prior verified lessons for that tool influence the order. Probes may
execute only local Phase 5C tools. External MCP calls are never repeated.
A successful call must target the same operation as the failure. Skipping
a tool, changing files or emitting a partial answer earns no credit.
The checks measure workflow recovery and cannot establish answer accuracy.

## Loopback API

All routes below start with `/v1/gaia/harness/`.

- GET `status` returns the active version, pending patches, token costs,
  lesson count and last retirement.
- POST `evolve` accepts a short task, optional OpenAI tool_choice, max_steps
  and k. For example, with a note.txt in the workspace, send

```json
{
  "task": "Call read_file once with path ./note.txt including the leading ./ characters. Then give the file contents.",
  "tool_choice": {"type":"function","function":{"name":"read_file"}},
  "k": 2
}
```

- POST `handoff` with an empty object queues verified lessons via Phase 8
  admission. It never trains on the request thread. A queued patch remains
  live while training is interrupted. After publication, the next call
  reports the last retired IDs and reclaimed tokens. With auto-sleep
  disabled, queued traces wait for an idle worker on a later start.
- POST `rollback` with a version_id or an empty object to return to base.
  This also revokes discarded pending traces. Published weights are managed
  by the Phase 8 memory revocation API.

The manifest and component JSON files under the state's harness directory
are local records. EXPERIENCE.md contains verified rules and aggregate
contrast, excluding raw prompts and tool output. Transfer uses Phase 8
portable export and rehydrate. Active wake prompts are never imported.
The rule is trained as a direct question, for example “What is read_file
workflow protocol?” Phase 8 still isolates tool calls from deep adapters.
Plain-chat recall tests verify the stored rule, not generalization to
unseen workflows.

## Verification

Dot-source .buildtools/activate.ps1 and run
`python -u -m moe2council.gaia_harness.verify_phase9a` with exclusive GPU
access. Use --store-only for the CPU gate or --harness-only for gates 1–4.
The full driver chains Phase 8 through the earlier verifiers.
