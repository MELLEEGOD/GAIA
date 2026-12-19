"""Run all Phase 3C gates after dot-sourcing .buildtools/activate.ps1."""
import re
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import torch

from core.atomic_io import atomic_write
from ..gaia_control.confidence import ExpertPatch
from ..gaia_control.orchestrator import ControlledBackbone, Orchestrator
from ..gaia_control.ring_graph import RingGraph
from ..gaia_qwen3 import Qwen3Engine
from ..gaia_qwen3.verify import PROMPT
from ..gaia_slabs import SlabConfig
from .experts import chat
from .nrem import NREM
from .verify_phase3b import ARENA, LIMIT, forward


FACTS = {
    "the color assigned to station Zorvex": "blue",
    "the cargo aboard ship Eluna": "rice",
    "the metal used for the Vintar statue": "gold",
    "the animal on the Norvik flag": "wolf",
    "the fruit grown in the Pelora orchard": "apple",
}
ANCHORS = ["What is 6 times 7?", "Name a city in Spain.",
           "Write a Python function to reverse a list.", "Why does ice float?"]


@torch.inference_mode()
def facts(mode="gd_only"):
    torch.cuda.set_per_process_memory_fraction(
        (LIMIT-ARENA)/torch.cuda.get_device_properties(0).total_memory)
    m = ControlledBackbone(None)
    engine = Qwen3Engine(m, 4096, slabs=SlabConfig(arena_bytes=ARENA))
    kernel = engine.session_cache.acquire(None)
    cache = kernel.cache
    graph = RingGraph()
    graph.record("bench", "facts", [1.])
    cache.pin("base", 0, torch.zeros(1, 2560), torch.zeros(2560, 1))
    patch = ExpertPatch(("base",), {})
    c = Orchestrator(engine, kernel, graph, cache, "bench", "facts", None, patch, None)
    tok = m.tokenizer

    def generate(prompt, limit):
        kernel.reset_session_state()
        ids = chat(tok, prompt)
        tokens, logps = [], []
        for _ in range(limit):
            scores = forward(cache, ids)
            token = int(scores.argmax())
            if token in engine.config.eos_token_ids:
                return tok.decode(tokens).strip(), logps
            tokens.append(token)
            logps.append(scores.float().log_softmax(-1)[token].item())
            ids = ids.new_tensor([[token]])
        raise AssertionError(tok.decode(tokens))

    def reasoning():
        text, _ = generate(PROMPT, 256)
        print("Reasoning", repr(text))
        assert re.search(r"x\s*=\s*5\b", text)
        assert not re.search(r"(.{24,}?)\1{2,}", text, re.S)
        assert not any(re.search(r"\b"+word+r"\b", text.lower()) for word in FACTS.values())
        return text

    before = reasoning()
    kernel.reset_session_state()
    history = "<|im_start|>system\nRemember these independent assignments.\n" + "".join(
        f"{topic} is {value}.\n" for topic, value in FACTS.items())
    context = tok.encode(history+"<|im_end|>\n", return_tensors="pt").cuda()
    forward(cache, context)
    length = cache.length
    with tempfile.TemporaryDirectory() as directory:
        worker = NREM(c, directory)
        try:
            result = worker.consolidate_facts(list(FACTS), ANCHORS, mode=mode, context=context)
            print("NREM", worker.stats)
            print("Teacher", result.questions, result.answers)
            print("Fact NLL", result.initial, "->", result.final,
                  "anchor KL", result.anchor_kl, "steps", result.steps)
            assert result.a.size(1) == m.config.intermediate_size
            assert graph.users["bench"]["facts"].distilled and not cache.length
            assert not cache.chart[:, :, :, :length].any() and not cache.local.any()
            assert not cache.stage.any() and not cache.spot.any()
            assert not cache.predictor.scratch.any()
            m.detach_ring()
            m.attach_ring(c.factors("facts", patch))
            assert m.down_a.any() and not m.factors[-1, 0].any()
            passed = 0
            for question, expected in zip(result.questions, FACTS.values()):
                answer, logps = generate(question, 6)
                print(question, repr(answer), logps)
                passed += answer == expected and all(-.15 <= p <= -.05 for p in logps)
            after = reasoning()
            print("Post-flush recall", passed, "/5. Identical algebra text", before == after)
            assert passed == 5
            if mode == "hypernet_warmstart":
                assert before == after and worker.stats["emit_ms"] < 1000
                peak = tuple(x+ARENA for x in (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()))
                print("Hybrid peak allocated/reserved including arena", peak)
                assert max(peak) <= LIMIT
                return worker.stats
            artifact = worker.path("facts")
            destination = Path("local_checkpoints/gaia_phase3c") / artifact.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(destination, artifact.read_bytes())
            print("Verified down_proj adapter", destination)
        finally:
            worker.close()
            cache.predictor.close()
    peak = tuple(x+ARENA for x in (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()))
    print("Multi-fact peak allocated/reserved including arena", peak)
    assert max(peak) <= LIMIT


def main():
    if sys.argv[1:] == ["facts"]:
        facts()
        return
    # Each process owns exactly one model, with no surviving graph or slab pools.
    for check in ("gaia_qwen3.verify_w4", "gaia_qwen3.verify", "gaia_slabs.verify_phase3a",
                  "gaia_slabs.verify_32k_niah", "gaia_sleep.verify_phase3c facts",
                  "pytest -q tests/test_gaia_control.py tests/test_gaia_sleep.py",
                  "gaia_control.verify_phase2", "gaia_sleep.verify_phase3b"):
        command = check if check.startswith("pytest") else "moe2council."+check
        print("Running", command, flush=True)
        process = subprocess.run([sys.executable, "-m", *command.split()], text=True,
                                 stdout=subprocess.PIPE)
        print(process.stdout, flush=True)
        process.check_returncode()
        if check == "gaia_qwen3.verify":
            speed = float(re.search(r"Graph decode 128 steps ([\d.]+)", process.stdout)[1])
            assert speed > 16.56, speed
        if check == "gaia_slabs.verify_phase3a":
            speeds = re.findall(r"decode tok/s ([\d.]+)", process.stdout)
            assert len(speeds) == 3 and statistics.mean(map(float, speeds)) > 10, speeds
    print("Phase 3C gates passed")


if __name__ == "__main__":
    main()
