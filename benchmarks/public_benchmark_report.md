# v6 public benchmark comparison

Council matches GSM8K and strict IFEval prompt accuracy, improves synthetic JSON/tools by 10/50, and loses 28/164 HumanEval passes versus GAIA base. Overall strict passes fall from 213/414 to 195/414.

**Hardware/protocol: PASS. Quality: mixed, with a substantial HumanEval regression.**

| Metric | HF FP16 | GAIA base | GAIA council |
| --- | ---: | ---: | ---: |
| gsm8k | 60/100 | 60/100 | 60/100 |
| humaneval | 87/164 | 88/164 | 60/164 |
| ifeval | 35/100 | 35/100 | 35/100 |
| tools | 30/50 | 30/50 | 40/50 |
| Median steady tok/s | 17.64 | 63.07 | 55.03 |
| Fresh TTFT ms | 57.51 | 78.44 | 77.28 |
| Prefix-hit TTFT ms | 62.32 | 83.43 | 80.77 |
| P99 ITL ms | 86.20 | 22.85 | 38.03 |
| Lookup acceptance | N/A | 41.92% | 33.49% |
| Peak owned VRAM bytes | 3,732,930,560 | 5,474,980,864 | 5,474,980,864 |
| Close drift allocated/reserved/device-used | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Teardown drift allocated/reserved/device-used | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

GAIA uses one GPU KV slot. Device-used saturated at 6,442,123,264 bytes on both GAIA configurations; owned-memory bounds do not establish absence of WDDM paging.

## Dataset and scoring protocol

Seed 42; greedy temperature 0, repetition penalty 1, top_p 1, top_k 0, 256 new tokens for every suite/configuration. EOS IDs: 151645, 151643. Full prompt-token SHA256: `bc17f2808719ed02bf51700143160a304269d59b34a0a135642010819b71daea`.

| Dataset | Revision | Source / evaluated |
| --- | --- | ---: |
| openai/gsm8k (test) | `740312add88f781978c0658806c59bc2815b9866` | 1319 / 100 |
| openai/openai_humaneval (test) | `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544` | 164 / 164 |
| google/IFEval (train) | `966cd89545d6b6acfd7638bc708b98261ca58e84` | 541 / 100 |

HumanEval uses all 164 tasks. IFEval train is the standard evaluation set and was never training/calibration data. GSM8K/IFEval slices use sorted seeded source indices, retained with file hashes in [JSON](public_benchmark_report.json). Tools-v2 has four schema families and ten cases of each of five modes: plain JSON, auto call, required, named forced, and auto no-call.

GSM8K uses final-number exact match; HumanEval executes official tests with timeout and completion marker; IFEval uses the official strict verifier pinned to `e6890f85757dd84e27ca6df2dd30651dafad28e0`, NLTK data `550b6625bcef1f2abff2ff770a5a0d272c9c6b2a`, and langdetect seed 0. No approximate constraint fallback is used.

IFEval strict instruction scores: HF/base 68/148 (45.95%), council 67/148 (45.27%). JSON/tool schema validity: HF/base 30/40 (75%), council 40/40 (100%). All configurations select the correct function/no-call decision and exact call arguments; all ten no-call answers fail the separately required exact greeting. Ten plain-JSON schema fixes account for the tools gain.

## Adapter selection and routing

Base model revision: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. CPU SVD extracted all 28 down-projection layers at rank 16 from pinned Math/Coder specialists. Mean relative reconstruction errors were 0.984585 and 0.984730. Dev results selected aligned LoRA before public evaluation:

| Non-test dev (24 each) | Base | SVD | Aligned LoRA |
| --- | ---: | ---: | ---: |
| Math | 15/24 | 0/24 | 19/24 |
| Code | 24/24 | 24/24 | 24/24 |

Both selected rings use base-aligned down_proj LoRA; code ties prefer base alignment. Frozen FP16 base, FP32 factors, microbatch 1, checkpointing, AdamW 1e-4, seed 42, 256-token sequences, 128 attempted steps / 600-second maximum. Each final run made 127 updates and skipped one overflow. Math used the 7,449 GSM8K training rows after excluding dev; code used MBPP train (374 source, 337 usable, 37 long prompts skipped). No public evaluation prompts were used. Detailed per-layer SVD errors, pinned specialist/MBPP revisions, failed attempts, memory proofs and training telemetry remain in [dev provenance](public_specialist_dev_report.json).

Frozen final checkpoint SHA256: `d670592e4fb87560f31f75788d10f3987359741f851486a609676265a400407f`.

Router: 408 prototypes; held-out seed 168 achieved 87/88 (98.86%) with similarity 0.5 and margin 0.01. Rows expected / columns actual Base, Math, Code: `[32,0,0]`, `[1,31,0]`, `[0,0,24]`. Extra GPU allocation and all routing/teardown drift counters were zero. Four failed development attempts remain in [router provenance](public_router_report.json). Public routing fell to 384/414 (92.75%); base selection 138/414 differs from true threshold abstention 136/414.

| Public expected / actual | Base | Math | Code |
| --- | ---: | ---: | ---: |
| General / JSON | 129 | 6 | 15 |
| Math | 3 | 97 | 0 |
| Code | 6 | 0 | 158 |

## Paired outcomes against GAIA base

| Suite | Wins | Regressions | Net |
| --- | ---: | ---: | ---: |
| gsm8k | 17 | 17 | +0 |
| humaneval | 9 | 37 | -28 |
| ifeval | 1 | 1 | +0 |
| tools | 10 | 0 | +10 |

Every changed case ID and complete per-suite timing/routing metrics are retained in the compact JSON. No public-result adapter replacement or router adjustment was made.

## Measurement limits

- Single RTX 2060 6144 MiB under Windows WDDM; no cross-hardware or repeated-run confidence interval claim.
- GAIA owned peak is 5,474,980,864 bytes, below both 6,000,000,000 and physical 6,442,123,264 bytes. Sampled device-used saturates physical capacity on both GAIA configurations; paging and free physical headroom are not established.
- All scored completions have a 256-token cap. Identical EOS IDs are used; council structured output additionally terminates on grammar completion. Constraints and adapters are combined, so tools gains are not attributable to adapter training alone.
- Client token arrival times exclude model load, graph capture, scoring and session close. HF input transfer is before its timer; GAIA transfer is inside. Median steady throughput is the median of per-case rates; p99 pools primary inter-token intervals.
- Prefix TTFT emits one token: HF retains FP16 KV, GAIA restores INT8 host prefixes. Structured council probes retain the full grammar completion budget but close after the first yielded token. These measure different cache representations.
- HumanEval uses the official tests in isolated Python with standard-library imports, a 2-second timeout, Windows Job Object 512 MiB bound and completion marker. This is not a security sandbox or an official leaderboard submission.
- Code adapter dev consisted of 24 simple original offset functions. The 24/24 tie did not predict the public HumanEval regression; no adapter replacement, router retuning or scoring relaxation followed public evaluation.
- Math public accuracy is unchanged despite 17 paired wins and 17 regressions. HumanEval has 9 wins and 37 regressions; strict IFEval has one win and one regression, with instruction accuracy lower by 1/148.
- Tools are controlled synthetic tools-v2 cases across four schema families and five modes, not a public tool-use leaderboard. Ten no-call cases reuse a greeting request with varied tool declarations; correct no-call choice is scored separately from exact requested content.
- Router held-out accuracy is 87/88 after four retained failed development attempts, but public accuracy is 384/414. Some router held-out math prompts may have been seen by the math adapter; they were excluded from router calibration/prototypes.
- Train/dev source provenance and split guards prevent deliberate public-test use in this work. Upstream pretraining contamination was not audited.

## Reproduce

Prepare/cache data explicitly before offline evaluation; downloads never run from pytest. Use the recorded model snapshots and frozen checkpoint, then:

```powershell
. .buildtools/activate.ps1
$env:MOE2COUNCIL_TEST_NATIVE="1"
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
.venv/Scripts/python.exe benchmarks/eval_formal_suite.py --dataset-dir local_datasets --checkpoint local_checkpoints/gaia_council_public.ckpt --seed 42 --max-tokens 256 --output-dir local_checkpoints/public_benchmark_run
```

Scored data, model weights, checkpoints and raw timing logs remain ignored. Raw aggregate SHA256: `cdb0b0b41d5a7c343e147643bbb237e286034cee9009b153fc843dabe9e9a7cb`. Milestone-4 checks: CPU 318 passed / 127 skipped (+123 subtests); targeted native 26 passed / 1 skipped (+14 subtests). Historical [v5 sustained signoff](final_hardware_signoff.md) remains unchanged; final v6 verification is recorded separately.

Final [v6 verification](public_verification_report.json): CPU pytest 318 passed / 127 skipped; native pytest 427 passed / 18 skipped; unittest 355 passed / 18 skipped (373 total); all 16 isolated cached-weight stages passed. Sustained qualification reached 30/30 after one cold retry. The initial 16-ring half-to-half p99 ratio failed at 1.283803 against the unchanged 1.25 limit; retry 8/16-ring ratios were 0.978952/0.968739, with worst/median 1.032132/1.478283 against 1.5. Original failure metrics and raw evidence hashes are retained. All 114 latest sustained/public three-counter snapshots were exactly zero; the failed cold attempt also had zero drift. This qualification does not establish uniformly stable desktop latency.
