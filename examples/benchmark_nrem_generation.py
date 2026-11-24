"""Measure live CUDA graph decoding with an NREM worker patching an active Q projection."""

import argparse
import gc
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from core.wake_sleep import NREMKnowledgeSeedingWorker
from examples.nrem_distillation import capture_example, fit_patch
from moe2council.generation_kernel import RegionalQwenKernel, greedy_generate
from moe2council.native_slab import load_native


def latency(samples):
    percentiles = quantiles(samples, n=100, method="inclusive")
    return dict(p50=median(samples), p95=percentiles[94], p99=percentiles[98], max=max(samples))


def run_trial(model, ids, eos, expected, allocator, page_id, marker, staging, worker, patched):
    # Same callback and event instrumentation in control and patched trials.
    def prepare():
        return RegionalQwenKernel(model, capacity=ids.shape[1] + 64)

    with allocator.run_on_compute_stream(prepare) as kernel:
        allocator.run_on_compute_stream(kernel.prepare_decode_graphs)
        marker_samples = torch.empty(64, device=ids.device, dtype=torch.float16)
        producer = torch.cuda.Stream(device=ids.device)
        token_events = [torch.cuda.Event(enable_timing=True) for _ in range(64)]
        patch_events, errors = [], []
        replay = kernel.replay_decode
        count = 0

        def patch(version, done):
            try:
                with torch.inference_mode(), torch.cuda.stream(producer):
                    staging[-1].fill_(version)
                    allocator.atomic_hot_patch_slab(page_id, staging)
                    done.record()
            except Exception as error:
                errors.append(error)

        def measured_replay(current):
            nonlocal count

            def submit():
                # The first token comes from prefill, already ordered on this stream.
                token = replay(current)
                marker_samples[count].copy_(marker)
                token_events[count].record()
                return token

            token = allocator.run_on_compute_stream(submit)
            count += 1
            if patched and count % 2 == 1:
                done = torch.cuda.Event(enable_timing=True)
                patch_events.append(done)
                version = len(patch_events)
                worker.submit(lambda: patch(version, done), label="live_q_projection")
            return token

        def guarded_prefill(**kwargs):
            return allocator.run_on_compute_stream(lambda: model(**kwargs))

        # PyTorch CUDA stream selection is thread-local. Keep all steady-state
        # slab accesses in guarded submissions but leave the lock available to NREM
        # while Python polls EOS and between replay submissions.
        stream = allocator.run_on_compute_stream(lambda: torch.cuda.current_stream(ids.device))
        with torch.cuda.stream(stream):
            allocator.run_on_compute_stream(marker.zero_)
            stream.synchronize()
            kernel.replay_decode = measured_replay
            try:
                start = perf_counter()
                generated = greedy_generate(guarded_prefill, ids, kernel, max_new_tokens=64, eos_token_ids=eos)
                elapsed = perf_counter() - start
            finally:
                del kernel.replay_decode
                worker.submit_and_wait(lambda: None, timeout=20)
                stream.synchronize()
                producer.synchronize()
            if errors:
                raise RuntimeError("NREM hot patch failed") from errors[0]
            versions = marker_samples[:count].tolist()
            final_version = allocator.run_on_compute_stream(marker.item)
            metrics = kernel.verify()

        token_events = token_events[:count]
        on_gpu_ms = [start.elapsed_time(end) for start, end in zip(token_events, token_events[1:])]
        decode_ms = token_events[0].elapsed_time(token_events[-1])
        during = sum(0 < token_events[0].elapsed_time(event) < decode_ms for event in patch_events)
        if generated != expected or not metrics["static_storage_stable"]:
            raise RuntimeError("Live generation differs from the stock greedy reference")
        if versions != sorted(versions) or final_version != len(patch_events):
            raise RuntimeError("Patch publication order or completion check failed")
        if patched and (during < len(patch_events) // 2 or len(set(versions) - {0}) < 3):
            raise RuntimeError("Insufficient verified overlap between NREM copies and graph replays")
        return dict(mode="nrem" if patched else "control", returned_tokens=len(generated),
                    elapsed_seconds=elapsed, tokens_per_second=len(generated) / elapsed,
                    decode_inter_token_ms=on_gpu_ms, p_ms=latency(on_gpu_ms),
                    patch_count=len(patch_events), patch_completions_between_replays=during,
                    observed_patch_versions=versions, stock_token_parity=True)


def lora_session(model, ids, eos, allocator, page, projection, worker, publish_patch, *, boundary):
    """Publish a new projection between replay submissions in a single request."""
    stream = allocator.run_on_compute_stream(lambda: torch.cuda.current_stream(ids.device))
    producer = torch.cuda.Stream(device=ids.device)
    versions = torch.empty(64, device=ids.device, dtype=page.dtype)
    before, copied, after = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    replays = 0
    cache_lengths = []

    def publish():
        with torch.cuda.stream(producer):
            publish_patch()
            copied.record()

    with torch.cuda.stream(stream), RegionalQwenKernel(model, capacity=ids.shape[1] + 64) as kernel:
        allocator.run_on_compute_stream(kernel.prepare_decode_graphs)
        replay = kernel.replay_decode
        projection_ptr = projection.weight.data_ptr()

        def guarded_prefill(**kwargs):
            return allocator.run_on_compute_stream(lambda: model(**kwargs))

        def patched_replay(current):
            nonlocal replays
            # Prefill already returned the first token. Wait only for the worker
            # to enqueue the patch; the allocator's event orders GPU completion.
            replays += 1
            if replays == boundary:
                cache_lengths.append(kernel.cache.get_seq_length())
                worker.submit_and_wait(publish, timeout=20, label="rank_one_q_projection")

            def submit():
                token = replay(current)
                versions[replays - 1].copy_(page[-1])
                if replays == boundary - 1:
                    before.record()
                if replays == boundary:
                    after.record()
                return token

            token = allocator.run_on_compute_stream(submit)
            if replays == boundary:
                cache_lengths.append(kernel.cache.get_seq_length())
            return token

        kernel.replay_decode = patched_replay
        try:
            tokens = greedy_generate(guarded_prefill, ids, kernel, max_new_tokens=64, eos_token_ids=eos)
        finally:
            del kernel.replay_decode
            stream.synchronize()
            producer.synchronize()
        metrics = kernel.verify()
        observed = versions[:replays].tolist()
        pointer_stable = projection_ptr == page.data_ptr() == projection.weight.data_ptr()
        if (not pointer_stable or not metrics["static_storage_stable"] or len(cache_lengths) != 2
                or cache_lengths[1] != cache_lengths[0] + 1
                or observed != [0] * (boundary - 1) + [1] * (replays - boundary + 1)):
            raise RuntimeError("Live projection, cache continuity, or patch boundary verification failed")
        before_to_copy = before.elapsed_time(copied)
        copy_to_after = copied.elapsed_time(after)
        if before_to_copy < 0 or copy_to_after < 0:
            raise RuntimeError("The patch completion event was outside the expected decode boundary")
        return tokens, dict(tokens_before_patch=boundary, patch_versions=observed, cache_lengths=cache_lengths,
                            projection_pointer_stable=pointer_stable, stable_regional_storage=True,
                            last_unpatched_replay_to_copy_done_ms=before_to_copy,
                            copy_done_to_first_patched_replay_done_ms=copy_to_after)


def run_lora_followup(model, tokenizer, ids, eos, stock, allocator, page_id, page, original, worker):
    """Merge a reproducible nonzero rank-one update into the live FP16 weight."""
    projection = model.model.layers[0].self_attn.q_proj
    weight = projection.weight
    seed = 23
    random = torch.Generator().manual_seed(seed)
    a = torch.nn.functional.normalize(torch.randn(1, weight.shape[1], generator=random), dim=1)
    b = torch.nn.functional.normalize(torch.randn(weight.shape[0], 1, generator=random), dim=0)
    base = original[:-1].view_as(weight).float()
    relative_norm = 4.0
    scale = relative_norm * base.norm().item()
    delta = (b @ a).to(base.device) * scale
    adapter = torch.empty_like(original)
    adapter[:-1].copy_((base + delta).view(-1))
    adapter[-1].fill_(1)
    changed = (adapter[:-1] != original[:-1]).count_nonzero().item()
    if not changed or not adapter.isfinite().all().item():
        raise RuntimeError("The LoRA update must produce finite, changed FP16 weights")
    del base, delta
    torch.cuda.current_stream().synchronize()

    try:
        tuned, trace = lora_session(model, ids, eos, allocator, page, projection, worker,
                                    lambda: allocator.atomic_hot_patch_slab(page_id, adapter), boundary=8)
        allocator.run_on_compute_stream(lambda: torch.testing.assert_close(page, adapter, rtol=0, atol=0))
    finally:
        worker.submit_and_wait(lambda: allocator.atomic_hot_patch_slab(page_id, original),
                               timeout=20, label="restore_original_projection")
        allocator.run_on_compute_stream(lambda: torch.testing.assert_close(page, original, rtol=0, atol=0))

    boundary = trace["tokens_before_patch"]
    first_changed = next((i for i, (old, new) in enumerate(zip(stock, tuned)) if old != new), None)
    if first_changed is None or first_changed < boundary:
        raise RuntimeError(f"Expected first token divergence at or after {boundary}; observed {first_changed}")
    return dict(rank=1, factor_seed=seed, delta_scale=scale, delta_to_weight_frobenius_ratio=relative_norm,
                changed_fp16_weights=changed, patch_bytes=adapter.nbytes, restored_original_bytes=True,
                first_divergent_token_index=first_changed, stock_token_ids=stock, adapted_token_ids=tuned,
                stock_text=tokenizer.decode(stock, skip_special_tokens=True),
                adapted_text=tokenizer.decode(tuned, skip_special_tokens=True), **trace)


def run_distillation(model, tokenizer, ids, eos, stock, teacher, example, projection,
                     allocator, page_id, page, original, worker):
    boundary = next(i for i, (old, new) in enumerate(zip(stock, teacher)) if old != new)
    target = teacher[boundary]
    trained = {}

    def train_and_publish():
        adapter, metrics = fit_patch(model, example, original, projection.weight.shape, target)
        allocator.atomic_hot_patch_slab(page_id, adapter)
        trained.update(metrics)

    try:
        generated, trace = lora_session(model, ids, eos, allocator, page, projection, worker,
                                         train_and_publish, boundary=boundary)
    finally:
        worker.submit_and_wait(lambda: allocator.atomic_hot_patch_slab(page_id, original),
                               timeout=20, label="restore_original_projection")
        allocator.run_on_compute_stream(lambda: torch.testing.assert_close(page, original, rtol=0, atol=0))
    if generated != teacher:
        actual = tokenizer.decode(generated, skip_special_tokens=True)
        raise RuntimeError(f"Live decode did not match the teacher completion: {actual!r}")

    return dict(rule="End the correct answer with an exclamation mark", target_token_id=target,
                stock_token_ids=stock, teacher_token_ids=teacher, adapted_token_ids=generated,
                stock_text=tokenizer.decode(stock, skip_special_tokens=True),
                adapted_text=tokenizer.decode(generated, skip_special_tokens=True),
                live_matches_teacher=True, restored_original_bytes=True, **trained, **trace)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=6)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--lora", action="store_true", help="Apply a synthetic rank-one update mid-generation")
    modes.add_argument("--distill", action="store_true", help="Distill a teacher formatting rule mid-generation")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    suffix = "_distill" if args.distill else "_lora" if args.lora else ""
    output = args.output or Path(f"benchmarks/nrem_generation{suffix}.json")
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    cache_dir = Path(__file__).resolve().parents[1] / ".model-cache" / "hub"
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, cache_dir=cache_dir, local_files_only=True, torch_dtype=torch.float16,
        device_map="cuda", low_cpu_mem_usage=True, attn_implementation="sdpa").eval()
    prompt = ("What is two plus two? Answer in one short sentence." if args.distill
              else "Explain why the sky is blue in two sentences.")
    ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                        add_generation_prompt=True, return_tensors="pt").cuda()
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else (eos or [])
    expected = greedy_generate(model, ids, max_new_tokens=64, eos_token_ids=eos)
    projection = model.model.layers[0].self_attn.q_proj
    if args.distill:
        teacher_prompt = "In one short sentence, what is two plus two? End with an exclamation mark."
        teacher_ids = tokenizer.apply_chat_template([{"role": "user", "content": teacher_prompt}],
                                                    add_generation_prompt=True, return_tensors="pt").cuda()
        teacher = greedy_generate(model, teacher_ids, max_new_tokens=64, eos_token_ids=eos)
        if (tokenizer.decode(expected, skip_special_tokens=True) != "Two plus two equals four."
                or tokenizer.decode(teacher, skip_special_tokens=True) != "Two plus two equals four!"
                or expected[:5] != teacher[:5] or expected[5] == teacher[5] or expected[6:] != teacher[6:]):
            raise RuntimeError("Expected a teacher correction to exactly one mid-session punctuation token")
        projection = model.model.layers[-1].mlp.down_proj
        example = capture_example(model, projection, ids, expected[:5])
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    weight = projection.weight
    # Append a version word after the real weights so the probes can observe
    # publication without modifying the values the projection reads.
    staging = torch.empty(weight.numel() + 1, device=weight.device, dtype=weight.dtype)
    staging[:-1].copy_(weight.flatten())
    staging[-1].zero_()
    allocator = load_native().StaticSlabAllocator(page_bytes=staging.nbytes)
    page_id, page = allocator.acquire_slab(0)
    allocator.atomic_hot_patch_slab(page_id, staging)
    projection.weight = torch.nn.Parameter(page[:-1].view_as(weight), requires_grad=False)
    if args.lora or args.distill:
        with NREMKnowledgeSeedingWorker(name="nrem_generation_lora") as worker:
            control = run_trial(model, ids, eos, expected, allocator, page_id, page[-1], staging, worker, False)
            gc.collect()
            if args.distill:
                result = run_distillation(model, tokenizer, ids, eos, expected, teacher, example,
                                          projection, allocator, page_id, page, staging, worker)
                result["teacher_prompt"] = teacher_prompt
            else:
                result = run_lora_followup(model, tokenizer, ids, eos, expected, allocator, page_id, page, staging, worker)
            gc.collect()
            restored = run_trial(model, ids, eos, expected, allocator, page_id, page[-1], staging, worker, False)
            gc.collect()
        result.update(model=model_id, gpu=torch.cuda.get_device_name(), prompt=prompt,
                      unpatched_graph_stock_token_parity=control["stock_token_parity"],
                      restored_graph_stock_token_parity=restored["stock_token_parity"])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Stock:   {result['stock_text']}\nAdapted: {result['adapted_text']}", flush=True)
        if args.distill:
            print(f"Target cross entropy: {result['target_cross_entropy_before']:.4f} -> "
                  f"{result['target_cross_entropy_after']:.4f}; fitted and merged in {result['fit_and_merge_ms']:.2f} ms",
                  flush=True)
        else:
            print(f"First divergent token index: {result['first_divergent_token_index']}", flush=True)
        return
    runs = []
    with NREMKnowledgeSeedingWorker(name="nrem_generation_stress") as worker:
        for pair in range(args.pairs):
            for patched in (False, True) if pair % 2 == 0 else (True, False):
                run = run_trial(model, ids, eos, expected, allocator, page_id, page[-1], staging, worker, patched)
                runs.append(run)
                # Reclaim graph pools held by the kernel/projection reference cycle.
                gc.collect()
                print(f"{run['mode']}: {run['tokens_per_second']:.2f} tokens/s, "
                      f"p99 {run['p_ms']['p99']:.2f} ms, "
                      f"{run['patch_completions_between_replays']}/{run['patch_count']} in-flight patches",
                      flush=True)
    allocator.run_on_compute_stream(lambda: torch.testing.assert_close(page[:-1].view_as(weight), weight,
                                                                        rtol=0, atol=0))
    summary = {}
    for mode in ("control", "nrem"):
        selected = [run for run in runs if run["mode"] == mode]
        summary[mode] = dict(median_tokens_per_second=median(run["tokens_per_second"] for run in selected),
                             decode_inter_token_ms=latency([ms for run in selected
                                                           for ms in run["decode_inter_token_ms"]]),
                             in_flight_patches=sum(run["patch_completions_between_replays"] for run in selected))
    control, nrem = summary["control"], summary["nrem"]
    throughput_delta = nrem["median_tokens_per_second"] / control["median_tokens_per_second"] - 1
    p99_delta = nrem["decode_inter_token_ms"]["p99"] / control["decode_inter_token_ms"]["p99"] - 1
    result = dict(model=model_id, gpu=torch.cuda.get_device_name(), prompt=prompt,
                  generated_text=tokenizer.decode(expected, skip_special_tokens=True),
                  stock_token_ids=expected, patch_bytes=staging.nbytes, patch_interval_replays=2,
                  paired_trials=args.pairs, summary=summary, throughput_change_pct=throughput_delta * 100,
                  p99_change_pct=p99_delta * 100, jitter_threshold_pct=5,
                  within_jitter_threshold=throughput_delta >= -.05 and p99_delta <= .05, runs=runs)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
