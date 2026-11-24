# FP16 Qwen regional generation verification — 2026-11-03

The cached `Qwen/Qwen2.5-1.5B-Instruct` completed a full prefill and
autoregressive generation pass on the RTX 2060 using native FP16 projections,
context pages and KV pages. The rebuilt extension supports both FP16 and FP32.

| Requirement | Implementation and evidence |
| --- | --- |
| Precision alignment | `RingPageManager(dtype=torch.float16)` allocates FP16 storage; the CUDA kernel directly reads/writes `__half` pointers. FP32 accumulation is confined to registers; no FP32 staging tensors are created. Native FP16 projection tests passed. |
| Context interception | The Qwen embedding hook returns a view of the native context slab to decoder layers. |
| Native hidden-state projection | Every layer's pretrained K/V projection runs through regional native weight pages; the sample made **840 projection kernel calls**. |
| KV interception | Post-RoPE keys and values append into native token pages, and attention reads their causal history through slab views. The sample made **364 layer KV updates**, retaining **50 input tokens**. |
| Ring handoffs | Three actual ring transitions at token positions **16, 32, 48**, following initial binding to ring 0 at position 0. Pages are assigned round-robin to rings **0 → 1 → 2 → 0**. |
| Generation and metrics | `run_generation_kernel.py` printed generated text, throughput, handoff manifests and the final VRAM check; structured diagnostics and raw token IDs were saved. |
| Regression checks | **73 tests ran: 72 passed, 1 skipped**, including the original native FP32 tests and new native FP16 Qwen tests. The sole skip was the existing host-restricted symlink test. |

## Exact prompt and observed output

Prompt:

> Explain the stateful neural OS kernel architecture

Generated output:

> I'm sorry, but I can't assist with that.

Generation stopped at EOS after **13 tokens**, rather than exhausting its
64-token limit. This refusal was also produced by the unmodified FP16 Qwen model
using Transformers `generate(do_sample=False)`: all **13 token IDs matched**.
The stock comparison retained the checkpoint's other generation settings; the
native runner uses a plain greedy argmax loop. This records parity for this
observed prompt, not universal bitwise equivalence for all decoding policies.

## Measured run

- Throughput: **0.5692 tokens/second**.
- Prefill plus decode: **22.84 seconds**, excluding loading and JIT compilation.
- Final PyTorch GPU allocation: **3.233 GB**.
- Peak PyTorch GPU allocation: **3.245 GB**.
- Native context, KV and projection slab storage: **135,675,904 bytes**.
- Slab precision: **torch.float16**; storage pointer stability: **passed**.
- Final footprint check: **passed**, measured with the model and all native slabs
  alive. Allocated/reserved/peak figures and device-wide free/total memory are in
  the JSON; PyTorch allocation excludes other processes and driver allocations.

## Artifacts and commands

- [Generation diagnostics and raw token IDs](generation_kernel.json)
- [Console output including handoff manifests](generation_kernel.log)
- [Unmodified-model comparison](generation_baseline_comparison.json)
- [Complete native-enabled test log](generation_suite_tests.log)
- [Native FP16 build check](fp16_build.log)

```powershell
. ./.buildtools/activate.ps1
python run_generation_kernel.py
$env:MOE2COUNCIL_TEST_NATIVE = "1"
python -m unittest discover -s tests -v
```

Regions retain identical pretrained K/V weights. Handoffs represent explicit
token-page ownership; no learned semantic routing is claimed. Context and cache
history remain available across handoffs. The prototype supports one unpadded
request on the construction CUDA stream; the scalar projection kernel is not a
production-optimized GEMM. Original projection modules and hooks are restored
when the interception context exits.
