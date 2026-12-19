"""Run with python -m moe2council.gaia_qwen3.verify on the target GPU."""
import re
import time

import torch
import transformers

from . import Qwen3Backbone, Qwen3Engine, sampling_defaults
from ..generation_kernel import greedy_generate_stream
from ..sampling import SamplingConfig

PROMPT = "Solve for x: 2x + 5 = 15. Show your steps briefly."


@torch.inference_mode()
def main():
    print(torch.cuda.get_device_name(), torch.__version__, transformers.__version__)
    model = Qwen3Backbone()
    engine = Qwen3Engine(model)
    kernel = engine.session_cache.acquire(None)
    cache = kernel.cache
    banks = [m.storage() for m in (*cache.keys, *cache.values)]
    kv = sum(t.nbytes for t in banks)
    print("Weight bytes", model.weight_bytes, "4096 KV bytes", kv)
    assert kv == 603979776 and all(t.dtype == torch.half for t in banks)
    assert model.host.is_pinned() and model.weight_bytes <= 2.6 * 2**30
    tokenizer = model.tokenizer
    torch.cuda.reset_peak_memory_stats()

    def prompt(thinking):
        return tokenizer.apply_chat_template([dict(role="user", content=PROMPT)],
            add_generation_prompt=True, return_tensors="pt", enable_thinking=thinking).cuda()

    def run(thinking, attach=False):
        kernel.reset_session_state()
        x = prompt(thinking)
        sampling = SamplingConfig(seed=42, **sampling_defaults(thinking))
        print("Thinking", thinking, "attach", attach, sampling)
        tokens = []
        for token in greedy_generate_stream(model, x, kernel, max_new_tokens=1024,
                eos_token_ids=engine.config.eos_token_ids, sampling=sampling):
            tokens.append(token)
            assert torch.isfinite(kernel.last_decode_logits).all()
            if attach and len(tokens) == 8:
                length = cache.get_seq_length()
                assert length == x.size(1) + 7
                addresses = [b.data_ptr() for b in banks]
                before = [b.flatten(0, 1)[:length].clone() for b in banks]
                model.hot_attach_experts({35: (torch.zeros(1, 2560), torch.zeros(2560, 1))})
                assert cache.get_seq_length() == length
                for old, addr, manager in zip(before, addresses, (*cache.keys, *cache.values)):
                    b = manager.storage()
                    assert b.data_ptr() == addr and torch.equal(old, b.flatten(0, 1)[:length])
        assert tokens[-1] in engine.config.eos_token_ids
        answer = tokenizer.decode(tokens[:-1])
        print(answer)
        if thinking:
            match = re.fullmatch(r"\s*<think>(.+?)</think>(.+)", answer, flags=re.S)
            assert match and match[1].strip()
            answer = match[2]
        else:
            assert "<think>" not in answer and "</think>" not in answer
        assert re.search(r"x\s*=\s*5\b", answer)
        assert not re.search(r"(.{24,}?)\1{2,}", answer, re.S)
        return tokens

    base = run(False)
    run(True)
    assert run(False, True) == base
    model.unload_council()
    print("Zero attach identical", len(base), "tokens")

    x = prompt(False)
    def timed(fn, count):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(count):
            fn()
        torch.cuda.synchronize()
        return time.perf_counter() - start

    def prefill():
        cache.lengths = [0] * len(cache.keys)
        return model(x, cache, cache.step_positions(x.size(1))).logits[:, -1]

    prefill()
    elapsed = timed(prefill, 10)
    print("Prefill", x.size(1), "tokens x 10", 10*x.size(1)/elapsed, "tok/s")
    token = prefill().argmax(-1)
    def decode():
        nonlocal token
        token = kernel.replay_decode(token.view(1, 1))
    elapsed = timed(decode, 128)
    print("Graph decode 128 steps", 128/elapsed, "tok/s")
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    print("Generation peak bytes allocated", peak, "reserved", reserved)
    assert max(peak, reserved) <= 4.5 * 2**30
    print("All five gates passed")


if __name__ == "__main__":
    main()
