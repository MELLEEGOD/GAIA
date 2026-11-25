# System overview and claim boundaries

moe2council is an inference proof of concept combining fixed-address page leases,
regional Qwen2 KV storage, position-gated rank-1 adaptation, captured decode graphs,
and a slab-backed intent catalog with background NREM publication.

The implementation separates three useful mechanisms:

1. **Stable storage.** A native 2,000,000,000-byte pool supplies page leases whose
   addresses remain stable. Release scrubs a page before reuse. Captured graphs
   still depend on correct lease lifetime and stream ordering.
2. **Small adaptation payloads.** Rank-1 factors and an FP16 marker occupy
   `2 * (d_in + d_out + 1)` bytes. For the Qwen final MLP dimensions 8960/1536,
   that is 20,994 bytes. The model retains its base projection; the adapter adds
   a factored delta and selects unchanged base output at closed gate positions.
3. **Ordered live publication.** Native producer/transfer/compute ordering makes
   patches visible to subsequent reads of the same page. An optional NREM worker
   publishes background work. Explicit waits and submission locks still exist;
   this is not a universal lock-free or wait-free system.

`CouncilEngine` unifies their APIs, with batch/streaming generation, sequential
persistent sessions, adapter rollback, and explicit cleanup. One active generation
owns the model hooks at a time. Paused streaming releases the compute guard so
background publication can proceed. Retained iterators require explicit close.

## What is implemented and measured

| Capability | Code and evidence | Boundary |
| --- | --- | --- |
| Intent catalog matching/genesis | `core/neural_os_control.py`; pytest integration and native allocator tests | Caller supplies embeddings; catalog routing does not choose full-model decode graphs |
| Regional full-model decode | `moe2council/generation_kernel.py`; stock parity and graph/NREM benchmark | Single unpadded batch, greedy decode; base regions selected by token position |
| Live rank-1 adaptation | `LiveRankOneProjection`, `NREMHotPatchBridge`; native parity/isolation tests | Engine validates factor dimensions and FP16 finiteness; lower-level raw operations have narrower contracts |
| Session reuse and streaming | `CouncilEngine`; real-weight CLI opt-in and streaming benchmark | Explicit new prompt deltas; no automatic transcript handling or dialogue-quality evaluation |
| Failure recovery | Runtime tests for invalid publication, slab exhaustion, exceptions and overlap | Persistent sessions must close; native stream use must follow construction-thread/stream rules |
| Sustained hardware gates | [Latest signoff](../benchmarks/final_hardware_signoff.md) | Inspect profile/status; quick smoke is insufficient for sustained signoff |

The historical measurements and current qualification procedures are in
[empirical evaluation](empirical_evaluation.md). The ownership, layout and teardown
contracts are in [runtime architecture](runtime_architecture.md). Reproduction,
CLI flags and a library example are in [README](../README.md).

Projection-serving req/s and full-model generation tok/s measure different
workloads. Fixed storage is a mechanism for controlling memory use; exact-zero
post-close drift is an experimentally checked invariant, not a consequence that
can be asserted without measurement. Recorded behavior on one RTX 2060 does not
establish a performance bound for other hardware or task quality.

The [overnight log](../OVERNIGHT_LOG.md) records the baseline, prioritized backlog,
changes, test counts, signoff results and remaining limitations. No benchmark gates
were weakened to obtain those results.
