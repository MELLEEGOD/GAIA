"""Measure public streaming arrivals and three-turn KV ownership on local CUDA."""

import argparse
from contextlib import closing
import gc
import json
from pathlib import Path
from statistics import median
import sys
import tempfile
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest


def memory():
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(), device_used=total - free)


def drift(before, after):
    return {key: after[key] - before[key] for key in before}


def arrivals_metrics(arrivals, elapsed, token_count, streaming):
    if not arrivals or token_count < 1 or elapsed <= 0:
        raise AssertionError("Generation did not return measurable tokens")
    intervals = [(right - left) * 1000 for left, right in zip(arrivals, arrivals[1:])]
    return dict(ttft_ms=arrivals[0] * 1000, median_itl_ms=median(intervals) if streaming and intervals else None,
                inter_token_ms=intervals if streaming else None,
                tokens_per_second=token_count / elapsed, amortized_ms_per_token=elapsed * 1000 / token_count,
                elapsed_seconds=elapsed, returned_tokens=token_count,
                ttft_scope="first client-visible token; batch exposes all tokens only on return")


@torch.inference_mode()
def measure(engine, ids, mode, count, session_id=None):
    request = GenerationRequest(input_ids=ids, max_new_tokens=count, session_id=session_id)
    arrivals, tokens = [], []
    torch.cuda.synchronize()
    started = perf_counter()
    if mode == "stream":
        with closing(engine.generate_stream(request)) as iterator:
            for token in iterator:
                tokens.append(token)
                arrivals.append(perf_counter() - started)
    else:
        tokens = engine.generate(request).tokens
        arrivals.append(perf_counter() - started)
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    if len(tokens) != count:
        raise AssertionError("Fixed-length generation dropped tokens")
    return dict(mode=mode, token_ids=tokens, **arrivals_metrics(arrivals, elapsed, len(tokens), mode == "stream"))


@torch.inference_mode()
def session_trial(engine, prompts, mode, count, session_id):
    before = memory()
    rows, prefix, identity, pointers = [], [], None, None
    previous_length = 0
    try:
        for turn, ids in enumerate(prompts, 1):
            row = measure(engine, ids, mode, count, session_id)
            kernel = engine._sessions[session_id]["kernel"]
            current_identity = id(kernel)
            current_pointers = [bank.storage().data_ptr() for bank in (*kernel.cache.keys, *kernel.cache.values)]
            length = kernel.cache.get_seq_length()
            expected = previous_length + ids.shape[1] + count - 1
            if length != expected or identity is not None and (identity != current_identity or pointers != current_pointers):
                raise AssertionError("Persistent generation replaced KV storage or advanced it incorrectly")
            banks = [bank.storage() for bank in (*kernel.cache.keys, *kernel.cache.values)]
            for bank, expected_prefix in zip(banks, prefix):
                actual_prefix = engine.allocator.run_on_compute_stream(lambda bank=bank: bank[:, :previous_length].cpu())
                torch.testing.assert_close(actual_prefix, expected_prefix, rtol=0, atol=0)
            prefix = engine.allocator.run_on_compute_stream(lambda: [bank[:, :length].cpu() for bank in banks])
            rows.append(dict(turn=turn, prompt_tokens=ids.shape[1], kv_before=previous_length, kv_after=length,
                             prefix_reused=True, same_kernel_and_storage=True, **row))
            previous_length, identity, pointers = length, current_identity, current_pointers
            del kernel, banks
        del bank
    finally:
        engine.close_session(session_id)
    after_close = memory()
    gc.collect()
    after_gc = memory()
    raw_drift = drift(before, after_close)
    gc_drift = drift(before, after_gc)
    if session_id in engine._sessions or engine._active_kernel is not None or engine.control_plane._request_active:
        raise AssertionError("Session close retained an active request")
    return dict(mode=mode, turns=rows, memory_before=before, memory_after_close=after_close,
                drift_after_close=raw_drift, strict_zero_drift=all(value == 0 for value in raw_drift.values()),
                memory_after_gc=after_gc, diagnostic_drift_after_gc=gc_drift,
                cleanup_policy="primary result immediately after close_session; separate GC diagnostic; no empty_cache",
                cached_length_rule="prompt tokens plus returned tokens minus one per turn; final returned token is not evaluated")


def markdown(report):
    lines = ["# Streaming and persistent KV sessions", "",
             "| Mode | Client TTFT ms | Observed median ITL ms | tok/s |", "| --- | ---: | ---: | ---: |"]
    for mode, row in report["summary"].items():
        interval = "n/a" if row["median_itl_ms"] is None else f"{row['median_itl_ms']:.3f}"
        lines.append(f"| {mode} | {row['ttft_ms']:.3f} | {interval} | {row['tokens_per_second']:.3f} |")
    lines.extend(("", "Batch TTFT is when its complete result becomes visible; batch per-token ITL is not observable.",
                  "Measured requests use a warmed reusable GPU slot; model loading and cold capture are excluded.", "",
                  "| Mode / turn | TTFT ms | tok/s | KV before -> after |", "| --- | ---: | ---: | --- |"))
    for session in report["sessions"]:
        for row in session["turns"]:
            lines.append(f"| {session['mode']} / {row['turn']} | {row['ttft_ms']:.3f} | {row['tokens_per_second']:.3f} | {row['kv_before']} -> {row['kv_after']} |")
        lines.extend(("", f"{session['mode']} strict close drift bytes: {session['drift_after_close']}; "
                      f"separate post-GC diagnostic: {session['diagnostic_drift_after_gc']}.", ""))
    lines.extend((f"Status: {report['status']}. Prefix bytes, kernel identity and KV pointers verified across all three turns.", ""))
    return "\n".join(lines)


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true", help="Use explicit randomly initialized tiny Qwen, not a checkpoint")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--trials", type=int, default=4)
    args = parser.parse_args(argv)
    if args.tokens < 2 or args.trials < 1:
        parser.error("Use >=2 tokens and >=1 trial")
    if not torch.cuda.is_available() or "RTX 2060" not in torch.cuda.get_device_name():
        raise RuntimeError("The local RTX 2060 is required")
    output = args.output_dir.resolve() if args.output_dir else Path(tempfile.mkdtemp(prefix="streaming_sessions_", dir=ROOT / "benchmarks"))
    if args.output_dir:
        output.mkdir(parents=True, exist_ok=False)
    if args.tiny:
        from tests.test_live_lora_and_nrem import tiny_qwen
        model = tiny_qwen("cuda")
        ids = torch.tensor([[1, 4, 5]], device="cuda")
        prompts = [ids, ids[:, :2], ids[:, :1]]
        model_name = "random tiny_qwen; NOT pretrained checkpoint"
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model_name = "Qwen/Qwen2.5-1.5B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=ROOT / ".model-cache/hub", local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=ROOT / ".model-cache/hub", local_files_only=True,
                                                   torch_dtype=torch.float16, device_map="cuda", attn_implementation="sdpa").eval()
        ids = tokenizer.apply_chat_template([dict(role="user", content="Explain why the sky is blue briefly.")],
                                           add_generation_prompt=True, return_tensors="pt").cuda()
        prompts = [tokenizer.encode(text, return_tensors="pt").cuda() for text in
                   ("What is two plus two?", " Explain your answer.", " Summarize briefly.")]
    capacity = max(128, sum(prompt.shape[1] for prompt in prompts) + 3 * args.tokens + 16, ids.shape[1] + args.tokens + 16)
    engine = CouncilEngine(model, config=CouncilEngineConfig(capacity=capacity, regions=1, backend="native",
                                                            device="cuda", trigger_mode="always", max_new_tokens=args.tokens))
    if engine.backend != "native":
        raise AssertionError("Native engine unexpectedly fell back")
    projection = model.model.layers[-1].mlp.down_proj
    factors = (torch.ones(projection.in_features) / projection.in_features, torch.linspace(-.01, .01, projection.out_features))
    engine.patch_adapter(0, *factors, wait=True)
    if engine.allocator.run_on_compute_stream(lambda: engine.get_marker(0)) != 1:
        raise AssertionError("Live rank-one adapter was not published")
    for mode in ("batch", "stream"):
        measure(engine, ids, mode, args.tokens)
        gc.collect()
    runs = []
    for trial in range(args.trials):
        for mode in (("batch", "stream") if trial % 2 == 0 else ("stream", "batch")):
            runs.append(dict(trial=trial + 1, **measure(engine, ids, mode, args.tokens)))
            gc.collect()
    if any(row["token_ids"] != runs[0]["token_ids"] for row in runs):
        raise AssertionError("Streaming and batch adapted token sequences differ")
    sessions = []
    for mode in ("batch", "stream"):
        session_trial(engine, prompts, mode, args.tokens, "warm_" + mode)
        gc.collect()
        sessions.append(session_trial(engine, prompts, mode, args.tokens, "measured_" + mode))
    summary = {}
    for mode in ("batch", "stream"):
        selected = [row for row in runs if row["mode"] == mode]
        summary[mode] = {key: median(row[key] for row in selected) for key in ("ttft_ms", "tokens_per_second", "amortized_ms_per_token")}
        summary[mode]["median_itl_ms"] = median(row["median_itl_ms"] for row in selected) if mode == "stream" else None
    report = dict(model=model_name, gpu=torch.cuda.get_device_name(), tokens=args.tokens, trials=args.trials,
                  rank_one_adapter="nonzero live final-layer down_proj, always active", runs=runs, summary=summary,
                  sessions=sessions, batch_stream_token_parity=True,
                  status="PASS" if all(session["strict_zero_drift"] for session in sessions) else "FAIL")
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (output / "summary.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report), flush=True)
    print(f"Evidence: {output}", flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
