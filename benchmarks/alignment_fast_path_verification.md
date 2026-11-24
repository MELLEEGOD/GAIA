# Tensor alignment and native decode fast path

## Successful retest — 2026-11-23

The power restriction has cleared: the GPU reports its full **90 W** ceiling,
with software power capping and thermal slowdown inactive. Under load it reached
1110 MHz core / 6801 MHz memory. No inference code or system settings were changed
for this retest.

The same clean prompt, checkpoint, FP16 native slabs, and stock greedy comparison
now verify the requested speed and coherence requirements:

| Measurement | Result |
| --- | --- |
| Native prefill + graph decode | **55.26 tokens/s**, 0.9048 seconds |
| Stock plain greedy | 19.60 tokens/s |
| Graph preparation | 1.0527 seconds |
| Throughput including graph preparation | **25.54 tokens/s** |
| Returned token IDs | All 50 match stock exactly, including EOS |
| Output | Coherent two-sentence explanation of why the sky is blue |
| Slab precision / storage | torch.float16 / stable pointers |
| Final / peak allocation | 3.241 / 3.244 GB |
| Ring handoffs | Five transitions across the regional pages |
| Focused generation tests | **11 passed**, including native multi-head alignment and graph/EOS checks |

The target of 5–10 tokens/s is exceeded both with and without graph preparation.
Timings exclude model loading, library warmup, and extension compilation. EOS
polling still occurs every eight tokens; the benchmark includes the additional
work before polling detects EOS, while returned IDs end at the first EOS.

Artifacts: [raw results](alignment_retest_2026-11-23.json),
[console log](alignment_retest_2026-11-23.log),
[focused test log](alignment_retest_2026-11-23_tests.log), and
[hardware state](alignment_retest_2026-11-23_hardware.log).

## Original verification — 2026-11-04

The clean prompt produced coherent text and **all 50 greedy token IDs matched
the unmodified FP16 Qwen2.5-1.5B-Instruct model**. The earlier refusal also matched
the unmodified model in `generation_baseline_comparison.json`; it was not evidence
that the hook had corrupted tensors.

## Changes and alignment checks

- Native KV banks are head-major `[heads, capacity, head_dim]`, exposed to Qwen as
  `[1, heads, history, head_dim]`. The Python reference uses token-major pages.
  The corrected documentation distinguishes these layouts.
- The C++ cache owner selects pretrained regional projection pointers, validates
  append positions, and counts projections. Owned position views avoid GPU reads;
  foreign public position inputs retain value validation.
- Prefill uses the fused strided K/V append. Decode replays a CUDA graph per
  regional weight page with device-position writes and full-capacity KV views.
  An explicit causal mask excludes future slots. Qwen still performs its own
  RoPE, normalization, attention scaling, and residual additions in their original
  order; no extra residual scaling is introduced.
- Regression checks cover distinct strided KV heads with exact scalar equality,
  FP16 layer outputs/logits against stock prefill and decode, stable storage,
  module restoration, graph handoffs, exact context embeddings, and EOS truncation.
- Graph EOS checks occur every eight tokens. Returned text/IDs end at the first
  EOS, but counters include up to seven extra processed tokens. Eager decoding
  remains available with `--eager-decode`.

## Measured result

Run on the RTX 2060 with the locally cached checkpoint:

```powershell
. ./.buildtools/activate.ps1
python run_generation_kernel.py --max-new-tokens 64 --compare-baseline --output benchmarks/alignment_fast_path.json
```

Prompt: **Explain why the sky is blue in two sentences.**

Output:

> The sky appears blue because the Earth's atmosphere scatters sunlight in all directions, with shorter blue wavelengths being scattered more than longer red wavelengths. This scattering effect makes the sky appear blue during the day, while the sun is high in the sky.

| Measurement | Result |
| --- | --- |
| Returned tokens, including EOS | 50 |
| Native prefill + graph decode | 3.32 tokens/s, 15.04 seconds |
| Graph preparation | 4.54 seconds |
| Throughput including graph preparation | 2.55 tokens/s |
| Stock plain greedy, same prompt/policy | 2.29 tokens/s |
| Exact stock token parity | Passed |
| Native slab precision | torch.float16 |
| Stable slab pointers | Passed |
| Final / peak allocation | 3.241 / 3.244 GB |
| Real ring transitions | 5, at positions 16/32/48/64/80 |
| Processed input positions, including work beyond EOS | 95 |

These timings exclude model load, extension compilation, and library warmup.
An earlier graph run with per-token EOS checks reached 3.60 tokens/s against a
2.70-token/s stock baseline (`alignment_graph_final.json`). The isolated eager
native path reached 2.43 tokens/s (`alignment_isolated.json`). Runs varied with
the machine's power state; the historical 0.57-token/s refusal is a different
prompt/run and is not a controlled speed comparison.

**The requested 5–10 tokens/s target had not been demonstrated on November 4.** During that testing,
`nvidia-smi` reported 100% GPU utilization at only **300 MHz core / 405 MHz memory**;
the software power-cap reason was active. `alignment_power_state.csv` records the
reported clock/power state. Rebenchmark under normal GPU performance clocks before
attributing the remaining limit to Python or claiming the target is met.

Raw results: `alignment_fast_path.json`; console: `alignment_fast_path.log`.
Full regression log: `alignment_full_suite.log`.

Native-enabled full suite: **76 tests run, 75 passed, 1 skipped** (the existing
host-restricted symlink test). The final suite includes the multi-head graph and
batched EOS regression checks.

## Follow-up hardware diagnosis

The continuation checked Windows `GetSystemPowerStatus`: AC power is connected,
battery saver is off, and the active Windows plan is Balanced. Connecting AC
alone therefore does not explain or resolve the observed GPU state.

`nvidia-smi -q -d PERFORMANCE,POWER,CLOCK` reports an effective ceiling of **10 W**,
despite requested/default limits of **90 W**. Both software power capping and
software thermal slowdown are active; hardware thermal slowdown is not active.
Maximum reported clocks are 2100 MHz core and 7001 MHz memory, versus the observed
300/405 MHz. The complete read-only diagnostic is in `alignment_hardware_limits.log`.
No power limits, thermal controls, or system settings were changed.

A CUDA-graph reduction reading a 2 GB FP16 tensor ten times measured **14.06 GB/s**:
1.4221 seconds on CUDA events versus 1.4230 seconds wall time. Thus this workload
is already constrained on the device with negligible Python launch overhead.
`alignment_bandwidth.json` records the measurements. This is a diagnostic memory
workload, not a substitute for the model benchmark or a proof of its exact ceiling.
The next useful validation requires the GPU's normal power/thermal operating
state, followed by the same stock/native generation comparison.
