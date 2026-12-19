r"""After . .\.buildtools\activate.ps1 run python -m moe2council.gaia_spec.verify_phase4a."""
import gc
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

import torch

from .decoder import SpeculativeDecoder
from ..gaia_qwen3 import Qwen3Backbone, Qwen3Kernel
from ..gaia_qwen3.verify import PROMPT
from ..gaia_slabs import SlabConfig
from ..gaia_slabs.verify_phase3a import NEEDLES, N, LIMIT, haystack


def prompt(model, text, thinking=False):
    return model.tokenizer.apply_chat_template([dict(role="user", content=text)],
        enable_thinking=thinking, add_generation_prompt=True, return_tensors="pt").cuda()


def stats(decoder, tokens, elapsed, baseline):
    accepts = [a for m, a, _, _ in decoder.history if m == 4]
    speed = len(tokens)/elapsed
    print("tokens", len(tokens), "verifies", len(accepts), "accepted/verify", statistics.mean(accepts),
          "M1", len(decoder.history)-len(accepts), "tok/s", speed, "speedup", speed/baseline)
    assert any(accepts)


def vanilla(model, ids, limit):
    kernel = Qwen3Kernel(model)
    cache = kernel.cache
    logits = model(ids, cache, cache.step_positions(ids.size(1))).logits
    token = logits[0, -1].argmax().view(1, 1)
    output = [int(token)]
    for _ in range(limit):
        token = kernel.replay_decode(token).view(1, 1)
        output.append(int(token))
        if output[-1] in model.generation_config.eos_token_id:
            break
    return output


def static(model):
    prompts = [prompt(model, PROMPT, thinking) for thinking in (False, True)]
    limit = 96
    references = [vanilla(model, ids, limit) for ids in prompts]
    gc.collect()
    torch.cuda.empty_cache()
    d = SpeculativeDecoder(model)
    for thinking, (ids, expected) in enumerate(zip(prompts, references)):
        first = d.prefill(ids)
        start = time.perf_counter()
        tokens = d.decode(limit)
        stats(d, tokens, time.perf_counter()-start, 19.13)
        print("thinking", bool(thinking), "greedy", model.tokenizer.decode([first]+tokens))
        if [first]+tokens != expected:
            print("reference", model.tokenizer.decode(expected))
            raise AssertionError("Greedy mismatch")
        assert d.cache.get_seq_length() == ids.size(1)+len(tokens)
        print("Identical", len(tokens)+1)
    d.prefill(prompt(model, "Generate random unusual multilingual Unicode strings and rare symbols."),
              temperature=8.)
    for _ in range(24):
        d.step(8.)
        if d.history[-1][0] == 1:
            break
    print("Shift", d.history)
    assert d.history[-1][0] == 1 and d.gate.alpha < .55
    d.prefill(prompt(model, "Print the word apple 100 times separated by spaces. No commentary."),
              reset_gate=False)
    for _ in range(60):
        d.step()
        if len(d.history)>1 and all(m==4 and a>=.55 for m, _, a, _ in d.history[-2:]):
            break
    print("Recovery", d.history)
    assert d.gate.alpha >= .55 and d.history[-2][0]==d.history[-1][0]==4
    d.close()


def archive(model, thinking=False):
    tokenizer = model.tokenizer
    filler = "Weather data was recorded by the observers at the station every morning. "
    task = PROMPT if thinking else "List the integers from 1 through 100 in order, separated by commas."
    ids = prompt(model, "Read these unrelated notes. "+filler*1600+"\nIgnore the notes. "+task, thinking)
    length = 6144 if thinking else N
    return torch.cat((ids[:, :length-128], ids[:, -128:]), 1)


def paged(model, layout):
    d = SpeculativeDecoder(model, N+256, slabs=layout)
    first = d.prefill(archive(model))
    start = time.perf_counter()
    tokens = d.decode(96)
    stats(d, tokens, time.perf_counter()-start, 12.81)
    print("16K", model.tokenizer.decode([first]+tokens))
    assert d.cache.length==N+len(tokens)
    d.close()


def niah(model, layout):
    d = SpeculativeDecoder(model, N+128, slabs=layout, speculative=False)
    cache, graph = d.cache, d.graphs[1]
    f = cache.predictor
    ids, starts = haystack(model.tokenizer)
    d.prefill(ids)
    rates = []
    for (depth, label, code), offset in zip(NEEDLES, starts):
        suffix = (f"\nWhat is the secret passcode for Project {label}? "
                  "Reply with the passcode only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        question = model.tokenizer.encode(suffix, return_tensors="pt", add_special_tokens=False).cuda()
        first = d.prefill(question, prefix=N)
        assert (f.selected == offset).any()
        scans = len(f.scans)
        current = d.current
        initial = f.resident.clone()
        outputs = []
        previous = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        start = time.perf_counter()
        try:
            for _ in range(10):
                current = graph.replay(current).argmax(-1).view(1, 1)
                graph.commit(1)
                outputs.append(current)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        cache.stream.synchronize()
        rates.append(len(outputs)/(time.perf_counter()-start))
        assert not torch.equal(initial, f.resident)
        f.publish(replay=True)
        result = [first]+torch.cat(outputs, 1).flatten().tolist()
        answer = model.tokenizer.decode(result[:next((i for i, t in enumerate(result)
                                        if t in d.eos), len(result))]).strip()
        updates = len(f.scans)-scans
        misses = sum(n for _, n in f.transfers[scans:])
        print("mapped", depth, answer, "tok/s", rates[-1], "updates", updates, "misses", misses)
        assert answer==code and updates and misses and graph is d.graphs[1]
        assert torch.equal(f.resident, f.wanted)
    print("3/3 NIAH, single capture, replays", graph.replays, "mean tok/s", statistics.mean(rates))
    d.close()


def attention_error(d):
    cache = d.cache
    # Finish the mapped commit before a strided CPU reference read.
    cache.stream.synchronize()
    f = cache.predictor
    _, _, _, n = d.history[-1]
    stage = d.graphs[d.history[-1][0]].stage
    sums = torch.zeros(3, device="cuda")
    for i in range(cache.layers):
        q = stage.queries[i, :, n-1]
        def attn(pair, bias=0):
            score = (q @ pair[0].float().transpose(1, 2))/128**.5
            return (score+bias).softmax(-1) @ pair[1].float()
        exact = attn(cache.chart[i, :, :, :cache.length].cuda())
        base = torch.cat((cache.local[i], f.visible[i]), 2)
        augmented, bias = f.tail.augment(i, base, None)
        sums[0] += exact.square().sum()
        sums[1] += (attn(base)-exact).square().sum()
        sums[2] += (attn(augmented, bias)-exact).square().sum()
    return sums.cpu()


def magic(model, layout):
    d = SpeculativeDecoder(model, 7168, slabs=layout)
    tokens = [d.prefill(archive(model, True))]
    errors = torch.zeros(3)
    next_probe = 0
    while len(tokens)<768 and tokens[-1] not in d.eos:
        tokens.extend(d.step())
        if len(tokens)>=next_probe:
            errors += attention_error(d)
            next_probe += 32
    text = model.tokenizer.decode(tokens)
    print(text)
    top, corrected = (errors[1:]/errors[0]).sqrt().tolist()
    print("Relative L2 TopK", top, "MagicPIG", corrected, "reduction", 1-corrected/top)
    assert corrected < top and "<think>" in text and "</think>" in text
    assert re.search(r"x\s*=\s*5\b", text.split("</think>")[-1])
    d.close()


def bandwidth():
    from ..gaia_qwen3.verify_w4 import main
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(__file__).parents[1]/"gaia_qwen3"/"csrc"/"w4.cu"
        result = subprocess.run(["nvcc", "-arch=sm_75", "-O3", "-Xptxas=-v,-warn-spills",
                                 "-c", str(src), "-o", str(Path(tmp)/"w4.obj")],
                                check=True, capture_output=True, text=True)
        report = result.stdout+result.stderr
        print(report)
        spills = re.findall(r"(\d+) bytes spill (?:stores|loads)", report)
        assert len(spills)>=8 and all(int(x)==0 for x in spills)
    main(phase4=True)


@torch.inference_mode()
def main():
    checks = ("bandwidth", "static", "paged", "magic", "niah", "regression")
    if not sys.argv[1:]:
        for check in checks:
            subprocess.run([sys.executable, "-u", "-m", __spec__.name, check], check=True)
        return
    check = sys.argv[1]
    torch.manual_seed(73)
    if check=="regression":
        subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_gaia_spec.py"], check=True)
        subprocess.run([sys.executable, "-u", "-m", "moe2council.gaia_sleep.verify_phase3c"], check=True)
        return
    if check=="bandwidth":
        return bandwidth()
    layout = None
    if check=="magic":
        layout = SlabConfig(arena_bytes=320<<20, window=1024, spotlight=1024,
                            refresh=16, fetch="mapped", magicpig=True)
    elif check in ("niah", "paged"):
        layout = SlabConfig(arena_bytes=576<<20, window=1024, spotlight=2944,
                            refresh=2 if check=="niah" else 8, fetch="mapped")
    arena = layout.arena_bytes if layout else 0
    torch.cuda.set_per_process_memory_fraction((LIMIT-arena)/torch.cuda.get_device_properties(0).total_memory)
    model = Qwen3Backbone()
    assert model.config.rope_scaling is None
    try:
        if check=="static":
            static(model)
        else:
            {"paged": paged, "niah": niah, "magic": magic}[check](model, layout)
    finally:
        peak = [x+arena for x in (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())]
        print(check, "peak allocated/reserved GiB including arena", [x/2**30 for x in peak])
        assert max(peak)<=LIMIT
    print(check, "PASS")


if __name__ == "__main__":
    main()
