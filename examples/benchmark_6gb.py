"""Bounded synthetic Qwen or real INT4 expert-offload benchmark. GB means 10**9 bytes."""

import argparse
from dataclasses import asdict
import json

import torch
import transformers

from moe2council.loading import REAL_CHECKPOINT, load_int4_qwen
from moe2council.testbed import benchmark_runner, build_synthetic_runner
from moe2council.vram_budget import CudaBudget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", nargs="?", const=REAL_CHECKPOINT,
                        help="Opt in to real checkpoint loading; optional local safetensors directory")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--prompt-tokens", type=int, default=8)
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    if (not 2 <= args.max_seq_len <= 128 or args.prompt_tokens < 1 or args.new_tokens < 1
            or args.prompt_tokens + args.new_tokens > args.max_seq_len or args.iterations < 2):
        parser.error("Use context <=128, a positive prompt/generation fitting that context, and >=2 iterations")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    budget = CudaBudget(device).activate() if device.type == "cuda" else None
    if args.checkpoint:
        runner, plan = load_int4_qwen(
            args.checkpoint, device=device, max_seq_len=args.max_seq_len, budget=budget,
            local_files_only=args.local_files_only,
        )
        gradients = None
    else:
        runner, plan, gradients = build_synthetic_runner(
            device=device, max_seq_len=args.max_seq_len, budget=budget,
        )
    ids = torch.arange(1, args.prompt_tokens + 1).remainder(runner.model.config.vocab_size).unsqueeze(0)
    report = benchmark_runner(runner, ids, max_new_tokens=args.new_tokens, iterations=args.iterations)
    report.update({
        "backend": "int4_cpu_experts_fp16_staging" if args.checkpoint else "synthetic_qwen_fp16",
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "transformers_version": transformers.__version__,
        "gpu_name": torch.cuda.get_device_name(runner.device) if runner.device.type == "cuda" else None,
        "batch_size": 1, "max_seq_len": args.max_seq_len,
        "prompt_tokens": args.prompt_tokens, "new_tokens": args.new_tokens, "warmup_requests": 2,
        "checkpoint": args.checkpoint, "model_hidden_size": runner.model.config.hidden_size,
        "model_layers": runner.model.config.num_hidden_layers, "model_experts": runner.model.config.num_experts,
        "plan_bytes": asdict(plan), "planned_total_bytes": plan.total, "gradient_check": gradients,
    })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
