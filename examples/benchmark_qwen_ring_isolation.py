"""Validate a scoped numeral-format LoRA patch on two live Qwen ring pages."""

import argparse
import gc
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from core.neural_os_control import DEFAULT_SLAB_PAGE_BYTES, ObsidianRingGraph, SlabBackedGAIAControlPlane
from core.wake_sleep import NREMKnowledgeSeedingWorker
from examples.nrem_distillation import capture_example, fit_rank_one
from moe2council.generation_kernel import RegionalQwenKernel, greedy_generate
from moe2council.native_slab import load_native


class RingProjection(nn.Module):
    def __init__(self, base, page, kernel, trigger):
        super().__init__()
        self.base, self.kernel, self.trigger = base, kernel, trigger
        self.a = page[:base.in_features].view(1, -1)
        self.b = page[base.in_features:base.in_features + base.out_features]

    def forward(self, hidden):
        base = self.base(hidden)
        position = self.kernel.cache._graph_position
        if self.trigger is None or position is None:
            return base
        delta = F.linear(hidden, self.a) * self.b
        return torch.where(position == self.trigger, base + delta, base)


def decode(model, allocator, entry, ids, eos, *, boundary=None, publish=None):
    """Capture graphs with a fixed ring page and compare full-vocabulary logits."""
    layer = model.model.layers[-1].mlp
    original = layer.down_proj
    stream = allocator.run_on_compute_stream(lambda: torch.cuda.current_stream(ids.device))
    limit = 16
    trigger = ids.shape[1] + boundary - 1 if boundary is not None else None
    captured, logits = [], []
    marker_index = original.in_features + original.out_features
    trace = {}

    def remember_graph_logits(_module, _args, output):
        if torch.cuda.is_current_stream_capturing():
            captured.append(output[:, -1])

    with torch.cuda.stream(stream), RegionalQwenKernel(model, capacity=ids.shape[1] + limit) as kernel:
        layer.down_proj = RingProjection(original, entry.tensor_view, kernel, trigger)
        try:
            with model.lm_head.register_forward_hook(remember_graph_logits):
                allocator.run_on_compute_stream(kernel.prepare_decode_graphs)
            if len(captured) != kernel.regions:
                raise RuntimeError("Expected a fixed logits buffer for each captured graph")
            replay = kernel.replay_decode

            def prefill(**kwargs):
                def submit():
                    output = model(**kwargs)
                    logits.append(output.logits[:, -1].cpu())
                    return output

                return allocator.run_on_compute_stream(submit)

            def step(current):
                position = kernel.cache.get_seq_length()
                publish_now = publish is not None and position == trigger
                if publish_now:
                    trace["cache_position_before_patch"] = position
                    trace["marker_before_patch"] = allocator.run_on_compute_stream(
                        lambda: entry.tensor_view[marker_index].item())
                    publish()

                def submit():
                    token = replay(current)
                    ring = (position // kernel.page_size) % kernel.regions
                    logits.append(captured[ring].cpu())
                    if publish_now:
                        trace["marker_after_patch"] = entry.tensor_view[marker_index].item()
                    return token

                token = allocator.run_on_compute_stream(submit)
                if publish_now:
                    trace["cache_position_after_patch"] = kernel.cache.get_seq_length()
                return token

            kernel.replay_decode = step
            tokens = greedy_generate(prefill, ids, kernel, max_new_tokens=limit, eos_token_ids=eos)
            metrics = kernel.verify()
            if not metrics["static_storage_stable"]:
                raise RuntimeError("Regional storage was replaced")
            return tokens, torch.cat(logits[:len(tokens)]), trace
        finally:
            stream.synchronize()
            if "replay_decode" in vars(kernel):
                del kernel.replay_decode
            layer.down_proj = original


def require_exact(before, after):
    old_tokens, old_logits, _ = before
    new_tokens, new_logits, _ = after
    if old_tokens != new_tokens or not torch.equal(old_logits.view(torch.int16), new_logits.view(torch.int16)):
        raise RuntimeError("An isolation or rollback control changed tokens or logits")
    return dict(tokens=len(old_tokens), logits_compared=old_logits.numel(), max_absolute_logit_drift=0.0,
                bit_exact_fp16=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/qwen_ring_isolation.json"))
    args = parser.parse_args()
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    cache = Path(__file__).resolve().parents[1] / ".model-cache" / "hub"
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, cache_dir=cache, local_files_only=True, torch_dtype=torch.float16,
        device_map="cuda", low_cpu_mem_usage=True, attn_implementation="sdpa").eval()

    def encode(prompt):
        return tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                             add_generation_prompt=True, return_tensors="pt").cuda()

    prompt = "What is two plus two? Answer in one short sentence."
    other_prompt = "What is the capital of Australia? Answer in a short sentence."
    ids, other = encode(prompt), encode(other_prompt)
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos
    stock = greedy_generate(model, ids, max_new_tokens=16, eos_token_ids=eos)
    teacher = tokenizer.encode("Two plus two equals 4.", add_special_tokens=False) + [stock[-1]]
    boundary = 4
    if (tokenizer.decode(stock, skip_special_tokens=True) != "Two plus two equals four."
            or stock[:boundary] != teacher[:boundary] or stock[boundary] == teacher[boundary]
            or stock[-1] not in eos):
        raise RuntimeError("Expected a shared four-token prefix followed by the numeral correction")
    projection = model.model.layers[-1].mlp.down_proj
    example = capture_example(model, projection, ids, teacher[:boundary])
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    allocator = load_native().StaticSlabAllocator(DEFAULT_SLAB_PAGE_BYTES)
    plane = SlabBackedGAIAControlPlane(ObsidianRingGraph(num_rings=3), slab_allocator=allocator)
    plane.begin_request()
    ring_a, _, _ = plane.route_intent([1, 0], intent_label="arithmetic")
    ring_b, _, _ = plane.route_intent([0, 1], intent_label="unrelated")
    a, b = plane.slab_entry(ring_a), plane.slab_entry(ring_b)
    if a.page_id == b.page_id or a.tensor_view.data_ptr() == b.tensor_view.data_ptr():
        raise RuntimeError("Both rings map to the same slab storage")
    payload_size = projection.in_features + projection.out_features + 1
    producer = torch.cuda.Stream()
    restored = torch.zeros(payload_size, dtype=torch.float16, device=ids.device)
    torch.cuda.current_stream().synchronize()
    fit = {}

    def train_and_publish():
        with torch.cuda.stream(producer):
            x, y, metrics = fit_rank_one(model, example, teacher[boundary])
            payload = torch.cat((x.half(), y.half(), restored.new_ones(1)))
            if not payload[:-1].isfinite().all().item() or not y.half().count_nonzero().item():
                raise RuntimeError("Expected a finite, nonzero FP16 output factor")
            allocator.atomic_hot_patch_slab(a.page_id, payload, expected_ring_id=ring_a)
            fit.update(metrics, patch_bytes=payload.nbytes)

    def rollback():
        with torch.cuda.stream(producer):
            allocator.atomic_hot_patch_slab(a.page_id, restored, expected_ring_id=ring_a)

    def run(entry, inputs, *, gate=False, publish=None):
        result = decode(model, allocator, entry, inputs, eos, boundary=boundary if gate else None,
                        publish=publish)
        gc.collect()
        return result

    baseline = run(a, ids, gate=True)
    if baseline[0] != stock:
        raise RuntimeError("The unpatched Ring A graph differs from stock greedy decoding")
    before_a = run(a, other)
    # Use an open gate on B so a storage alias would affect its logits.
    before_b = run(b, other, gate=True)
    with NREMKnowledgeSeedingWorker(name="qwen_ring_isolation") as worker:
        try:
            live = run(a, ids, gate=True, publish=lambda: worker.submit_and_wait(train_and_publish, timeout=20))
            if live[0] != teacher:
                raise RuntimeError(f"Patched graph missed the teacher answer: {tokenizer.decode(live[0])!r}")
            trace = live[2]
            if (trace["marker_before_patch"] != 0 or trace["marker_after_patch"] != 1
                    or trace["cache_position_after_patch"] != trace["cache_position_before_patch"] + 1):
                raise RuntimeError("Unexpected live patch boundary or cache continuity")
            require_exact((stock[:boundary], baseline[1][:boundary], {}),
                          (live[0][:boundary], live[1][:boundary], {}))
            isolation_a = require_exact(before_a, run(a, other))
            isolation_b = require_exact(before_b, run(b, other, gate=True))
            if run(b, ids, gate=True)[0] != stock:
                raise RuntimeError("Ring B changed on the patched rule's own prompt")
        finally:
            worker.submit_and_wait(rollback, timeout=20)

    def all_bytes_zero(entry):
        return allocator.run_on_compute_stream(lambda: entry.tensor_view.view(torch.int16).count_nonzero().item()) == 0

    if not (all_bytes_zero(a) and all_bytes_zero(b)):
        raise RuntimeError("Adapter page bytes did not return to the zero baseline")
    restored_trace = require_exact(baseline, run(a, ids, gate=True))
    plane.end_request()
    result = dict(model=model_id, prompt=prompt, unrelated_prompt=other_prompt,
                  rule="Use a digit for the arithmetic result", target_token_id=teacher[boundary],
                  stock_token_ids=stock, teacher_token_ids=teacher, patched_token_ids=live[0],
                  stock_text=tokenizer.decode(stock, skip_special_tokens=True),
                  patched_text=tokenizer.decode(live[0], skip_special_tokens=True),
                  tokens_before_patch=boundary, ring_a_page=a.page_id, ring_b_page=b.page_id,
                  scope="one explicit arithmetic request and decode position", unrelated_ring_a=isolation_a,
                  unrelated_ring_b=isolation_b, ring_b_related_stock_parity=True, byte_exact_rollback=True,
                  rollback_logits=restored_trace, fit=fit, live_patch=trace)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result["stock_text"], "->", result["patched_text"], flush=True)
    print(f"Bit-exact unrelated logits on A and B, and complete page rollback. {args.output}", flush=True)


if __name__ == "__main__":
    main()
