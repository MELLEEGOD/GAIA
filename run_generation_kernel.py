"""Generate with cached FP16 Qwen, native projections and regional context/KV pages."""

import argparse
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from moe2council.generation_kernel import RegionalQwenKernel, greedy_generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="Explain why the sky is blue in two sentences.")
    parser.add_argument("--compare-baseline", action="store_true",
                        help="Compare plain greedy token IDs and timing with the unmodified model")
    parser.add_argument("--eager-decode", action="store_true", help="Disable regional CUDA graph replay")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/generation_kernel.json"))
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    cache_dir = Path(__file__).resolve().parent / ".model-cache" / "hub"
    print(f"Loading cached FP16 {model_id} on CUDA...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=str(cache_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, cache_dir=str(cache_dir), local_files_only=True, torch_dtype=torch.float16,
        device_map="cuda", low_cpu_mem_usage=True, attn_implementation="sdpa").eval()
    if not all(p.dtype == torch.float16 and p.device.type == "cuda" for p in model.parameters()):
        raise RuntimeError("Expected all pretrained parameters resident in FP16 on CUDA")
    input_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}], add_generation_prompt=True,
        return_tensors="pt").to("cuda")
    capacity = input_ids.shape[1] + args.max_new_tokens
    if capacity > model.config.max_position_embeddings:
        raise ValueError("Prompt and generation exceed the model context limit")
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else (eos or [])

    # Initialize CUDA libraries before measuring prefill/decode, without retaining KV.
    with torch.inference_mode():
        model(input_ids=input_ids, use_cache=False, num_logits_to_keep=1)
    torch.cuda.synchronize()
    baseline = None
    if args.compare_baseline:
        started = time.perf_counter()
        expected = greedy_generate(model, input_ids, max_new_tokens=args.max_new_tokens,
                                   eos_token_ids=eos)
        torch.cuda.synchronize()
        baseline_elapsed = time.perf_counter() - started
        baseline = dict(generated_token_ids=expected,
                        generated_text=tokenizer.decode(expected, skip_special_tokens=True),
                        elapsed_seconds=baseline_elapsed,
                        tokens_per_second=len(expected) / baseline_elapsed)

    def handoff(manifest):
        print("Handoff Manifest: " + json.dumps(manifest), flush=True)

    torch.cuda.reset_peak_memory_stats()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), RegionalQwenKernel(model, capacity=capacity, on_handoff=handoff) as kernel:
        prepared = time.perf_counter()
        if not args.eager_decode:
            kernel.prepare_decode_graphs()
        torch.cuda.synchronize()
        preparation_seconds = time.perf_counter() - prepared
        started = time.perf_counter()
        generated = greedy_generate(model, input_ids, kernel, max_new_tokens=args.max_new_tokens,
                                    eos_token_ids=eos)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        metrics = kernel.verify()
        free, total = torch.cuda.mem_get_info()
        result = dict(status="ok", model=model_id, prompt=args.prompt,
                      max_new_tokens=args.max_new_tokens,
                      decode_engine="eager" if args.eager_decode else "regional_cuda_graph",
                      eos_check_interval=1 if args.eager_decode else 8,
                      graph_preparation_seconds=preparation_seconds,
                      finish_reason="eos" if generated[-1] in eos else "max_new_tokens",
                      generated_text=tokenizer.decode(generated, skip_special_tokens=True),
                      generated_token_ids=generated, generated_tokens=len(generated),
                      elapsed_seconds=elapsed, tokens_per_second=len(generated) / elapsed,
                      timing_scope="prefill_and_decode_excluding_model_load_jit_build_warmup_and_graph_preparation",
                      generation_with_preparation_seconds=elapsed + preparation_seconds,
                      tokens_per_second_with_preparation=len(generated) / (elapsed + preparation_seconds),
                      handoff_manifests=kernel.handoffs,
                      final_vram_allocated_bytes=torch.cuda.memory_allocated(),
                      final_vram_reserved_bytes=torch.cuda.memory_reserved(),
                      peak_vram_allocated_bytes=torch.cuda.max_memory_allocated(),
                      device_free_bytes=free, device_total_bytes=total,
                      vram_footprint_check=torch.cuda.memory_allocated() < total,
                      torch_version=torch.__version__, cuda_version=torch.version.cuda, **metrics)
        if not result["vram_footprint_check"]:
            raise RuntimeError("VRAM footprint check failed")
        if baseline is not None:
            result["baseline"] = baseline
            result["identical_greedy_tokens"] = generated == baseline["generated_token_ids"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\nGenerated token output:\n" + result["generated_text"], flush=True)
    print(f"\nGenerated tokens: {len(generated)}; tokens per second: {result['tokens_per_second']:.2f} "
          f"({elapsed:.2f}s prefill + decode)")
    print(f"Active Ring transitions: {len(result['handoff_manifests']) - 1}")
    print(f"Final VRAM footprint: {result['final_vram_allocated_bytes'] / 1e9:.3f} GB; "
          f"peak {result['peak_vram_allocated_bytes'] / 1e9:.3f} GB; check passed")
    print(f"Diagnostics: {args.output.resolve()}")
    if baseline is not None:
        print(f"Stock greedy: {baseline['tokens_per_second']:.2f} tokens/s; "
              f"identical tokens: {result['identical_greedy_tokens']}")
        if not result["identical_greedy_tokens"]:
            raise RuntimeError("Regional generation differs from stock greedy tokens; see diagnostics")


if __name__ == "__main__":
    main()
