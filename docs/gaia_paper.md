# GAIA Neural OS

> ABSTRACT     /     A local inference and memory system for a constrained GPU

A conversation can outlive its working set. On the RTX 2060, keeping every past attention key, every tool result and every learned update resident would compete with the model itself. GAIA separates the state needed for the next token from the evidence needed to reconstruct a session.

A frozen INT4 Qwen3-4B serves as the common target. The GPU reuses fixed buffers while the host retains exact FP16 history and a ledger of durable observations. This arrangement gives interactive requests priority over background learning. It also lets an operator move the evidence to another installation without copying CUDA addresses.

## Design contracts

| Constraint | Implementation boundary |
|---|---|
| <= 4.50 GiB | Include the native arena in the GPU memory budget. |
| 100% FP16 KV | Keep anchors, window and spotlight uncompressed. |
| 0 recaptures | Reuse captured graphs after initial warmup. |
| Offline operation | Retain canonical inputs for local reconstruction. |

## What the measurements establish

At 32K, FP32 accumulation took 19.52 s against a target of <15 s. The standalone Opt1 and Deep NREM peaks span 3.428 GiB to 4.203 GiB (rounded). The largest reservation in the selected runs occurred during memory consolidation. Prompt processing remains the clearest performance limitation.

The evaluation separates exact comparisons against an eager reference from task outcomes. Matching logits checks an implementation. Recalling a document after restart tests persistence. Choosing an action on a rendered control tests a learned mapping. Each supports a different claim.

## Reading guide

Sections 1 and 2 follow the model and its caches. Sections 3 and 4 examine tool, document and visual inputs. Section 5 follows a correction through sleep and migration. Sections 6 and 7 report the measured envelope and the work needed to move beyond it.

---

# 1   Inference on sm_75

> PHASES 1-6A OPT1     /     Frozen weights, mutable context

## Decode and control

The Phase 1 backbone reads packed INT4 weights. In w4.cu, the decode path unpacks weights as it consumes them. A short decode step has little opportunity to reuse a weight across rows. Sustained memory traffic therefore matters even when the arithmetic count looks modest.

Phase 2 separates control decisions from target execution. The orchestrator can select a different working set while the buffers visible to the captured graph retain their addresses. Phase 4A adds EAGLE-3 proposals. The target verifies draft tokens before acceptance. The mapped needle test and greedy identity checks exercise different failure modes, retrieval loss and token divergence.

## How the slabs hold context

Phase 3A divides the active arena into logical anchors, a rolling recent window and a spotlight for selected older pages. A mapped chart backs the active set. A spotlight change transfers KV rows into the existing arena. Selection can omit relevant history even when every stored value is exact.

Phases 3B and 3C connect sleep and recall to serving. Phase 4B compares gradient refinement, hypernetwork emission and a warm start that combines them. Testing after a flush helps distinguish an adapter response from a reply copied out of live context.

## Prefill uses a different kernel

Phase 6A batches prompt rows. In prefill_w4a16_mma.cu, Opt1 unpacks grouped weights in registers and accumulates tensor-core products in FP32. Its reduction order tracks the reference implementation. Certain tail shapes still use the expansion path to preserve parity.

The matched sweep recorded zero maximum absolute error for both final logits and the FP16 chart. This comparison covers the tested prompts, shapes and software stack. Bandwidth checks varied across retries.

> Evidence     6a_opt1_results.md, opt1_final_decode.log and 4b_live.log

---

# 2   Two kinds of cache hit

> PHASES 6D AND 9B     /     Reusing an answer versus reusing computation

## AstralCache runs before the GPU

An eligible deterministic request first reaches a CPU index. AstralCache groups candidate answers and uses Shapley contributions to evaluate their collective support. A trust decision can return an existing answer without launching a target pass. The index needs no dedicated VRAM. The serving process still holds the model.

A bypass skips this decision. The live tests cover tools, audio, continuous inputs and sampling options. Reusing an earlier answer in those cases could suppress a tool invocation or discard information that never appeared in the text.

## Radix matches the actual prefix

On a miss, a tab can recover an exact token prefix from the host Radix tree. Shared branches avoid storing repeated prompt segments independently. The server restores the corresponding FP16 rows and computes the remaining suffix. A bounded pool forces eviction, while pinned paths protect context still in use.

| Request | Reusable state |
|---|---|
| Eligible semantic hit | Scoped answer and supporting trust evidence |
| Exact prefix only | KV rows up to the compatible branch point |
| Changed document | Invalidate affected answers and resolve new context |
| GUI step | Bypass semantic reuse and evaluate current input |

## Correctness and latency

The live test replaced Jade with Ruby. The next answer changed on a semantic miss. Restart restored the index and trust state, and revocation was tested separately. The offline hit count in Section 6 describes the verifier's sample only.

The slowest recorded 9B HTTP hit took 28.30 ms (SSE). The end-to-end interval includes delivery to the client. Internal lookup timing alone would hide this outlier.

> Evidence     6d_live_final.log and 9b-live.log

---

# 3   Tools, documents and media

> PHASES 5B-6E     /     Boundaries around the shared server

## From a session to a tool call

Phase 5B restores persistent session state and tests recall over HTTP. Phase 5C adds constrained JSON and required tool calls. Schema checks address the shape of a call. The receiving tool still decides whether a path or operation is valid.

Phase 6B exposes MCP 2026-07-28 on the loopback /mcp route. A stdio bridge forwards requests to that same instance. In the other direction an optional registry discovers configured peers and namespaces their tools. The live test uses controlled peers. Compatibility depends on the client's protocol and supported schemas.

## Sleep-to-Learn

Phase 6C turns a document or repository into labeled chunks with a source manifest. Retrieval can present the relevant text while consolidation prepares a learned representation. Keeping the source and label lets the system rebuild an adapter or invalidate dependent answers when content changes.

The restart test asks for passphrases from Markdown, Python and PDF fixtures. A correct answer after restart establishes that the ingestion path retained useful information. It does not isolate how much came from retrieval versus learned weights.

## Sidecar lifetime

Phase 6E can keep media processing on the CPU or temporarily move it onto CUDA. The server converts the result into context for the frozen target. The verifier measures the peak during the operation as well as memory after the sidecar returns.

The offline fixtures exercise built-in fallbacks. A color-grid description can answer a question about ordered stripes. The audio fallback reports signal properties. These checks establish transport and resource handling. General recognition quality requires separate models and evaluation.

> Evidence     5b_full.log, 5c_full.log, 6b_live.log, 6c_live.log and 6e_full.log

---

# 4   Learning at layer zero

> PHASES 7 AND 9C     /     Continuous inputs and declarative actions

## Dynamic InputRings

Serializing a byte stream as prose makes the tokenizer responsible for representing a signal. An InputRing projects a bounded payload into a sequence of embeddings before the first transformer layer. The registry associates the projection with a modality and calibration history. This lets a session select an input mapping without retraining Qwen.

The parity test feeds equivalent token IDs and embeddings through the target and compares logits and KV. Another test mixes soft inputs with a reusable prefix. It must reject malformed payloads before their values can become part of a session.

## BlinkAgent-style action selection

The GUI path reduces screenshot patches while retaining controls, then combines visual evidence, the goal and compact history. A single prefill exposes hidden states at [ACT] and [LOC]. Separate heads predict an action and a location. A direct action can finish without generating a JSON description token by token.

TYPE takes a different path. It reuses the existing KV prefix to decode a bounded text payload. The verifier checks that the chat prefix survives this operation. The response describes an action only. No mouse or keyboard event is sent to the desktop.

## What the split reveals

Both phases used synthetic calibration data. Phase 9C varies rendered positions across training and evaluation. The held-out action score was 66.67%. CLICK and DONE were confused in both directions. SCROLL_DOWN and TYPE were classified correctly on this split. The location head cannot resolve the decision to stop.

Restart and transfer preserved the calibrated result. This is evidence for persistence of the mapping. Real interfaces introduce different fonts, overlapping windows, ambiguous goals and changes between frames that this fixture does not measure.

> Evidence     7_gates.log and 9c_live.log, with fixture order in verify_phase9c.py

---

# 5   Wake, sleep and migration

> PHASES 8 AND 9A     /     The lifetime of a correction

## Propose, probe, compose

A failed read of ./note.txt illustrates the wake loop. The tool expected a relative workspace path without the leading dot slash. The harness proposed local changes, replayed the operation in a sandbox and compared tool errors and schema compliance against the reference trajectory.

One probe produced a successful read. Another repeated the failure. The harness composed the supported change and streamed progress to the client. A versioned change can be rolled back. A single successful probe establishes a local repair, with no guarantee that the same advice applies to every tool.

## Admission and preemption

Auto-admission routes observations to ephemeral storage, fast NREM or Deep NREM. Supersession replaces conflicting evidence. Revocation removes an observation from the active set. The sleep worker must account for both when constructing its next training set.

Deep NREM trains adapters across the 36-layer target while the backbone remains frozen. Serving can preempt background work. Publication into stable slots preserves graph bindings. The test checks recall after a flush and replacement after a change in evidence. Once the learned rule survives the flush, the temporary wake instruction can retire.

## What crosses machines

The portable archive carries the ring topology, source chunks, manifests, input calibration examples and active traces. It also retains harness and GUI state when present. Export uses a single-writer lock. Rehydration requires an empty destination and queues consolidation for local reconstruction.

This separation keeps execution buffers local to the destination. The archive may contain original user content. Operators should protect it and validate recall after reconstruction before retiring the source installation.

> Evidence     8_memory.log, p9live.log and 9c_live.log

---

# 6   RTX 2060 evaluation

> WINDOWS 11     /     PyTorch 2.7.1+cu126     /     Transformers 4.51.3

## Core inference engine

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

Opt1 timings use a single warmed, synchronized prefill per length with speculation disabled. The standalone allocator retained blocks across modes. The other rows use stage-specific checks. A throughput value here describes prompt processing only.

## OS subsystems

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

## Reading the budget

Peaks include the arena where reported. Each row isolates the named stage from nested regressions. The 9B peak comes from live seeding. The 0 CUDA-graph recaptures reported across instrumented phases exclude initial capture. These separate maxima cannot be added to estimate concurrent demand.

> Sources     Release excerpts in docs/release_evidence.json, keyed by local log name

---

# 7   Limits and migration

> INTERPRETATION     /     What should be tested next

## The latency target remains open

At 32K, FP32 accumulation took 19.52 s against a target of <15 s. The benchmark printed a failed speed target even though the parity and memory checks completed successfully. The component trace places substantial time in projection work. Changing attention alone would leave that work in place.

The first two bandwidth checks missed their thresholds before the successful retry. A release comparison should retain failed attempts, lock down the software environment and distinguish isolated kernels from complete requests. More repeated observations would be needed to estimate a latency distribution.

## Limits of the fixtures

The calibration examples cover synthetic signals and rendered controls. A real deployment needs held-out applications, independent task labels and an explicit policy for acting on uncertain outputs. A declarative response keeps the choice to execute outside the model.

The cache tests cover a bounded collection of prompts and invalidations. New workloads need fresh measurements of stale answers, bypasses and delivery latency. A correct hit on a repeated prompt says little about a near match after a source changes.

## A migration experiment

A candidate 128 GB unified-memory machine could hold a larger working set. First rehydrate the same archive and replay the same prompts, recalls and revocations. Then profile page movement and memory pressure before changing the placement of KV.

Blackwell FP4 would require a new numerical comparison with the frozen reference. A sparse MoE target would also change routing and adapter compatibility. Recalibrate the input mappings, verify expert selection and retest preemption on the destination. These are proposed experiments. The release contains no performance results for either target.

> Reproduction     python docs/build_paper.py     /     python scripts/verify_gaia_v1.py --fast
