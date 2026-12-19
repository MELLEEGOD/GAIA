"""Run after dot-sourcing .buildtools/activate.ps1, with the GPU free."""
import os
from pathlib import Path
from threading import Thread
import subprocess
import sys
from time import perf_counter

import torch

from ..gaia_control.orchestrator import ControlledBackbone
from ..gaia_qwen3 import Qwen3Engine
from ..gaia_slabs import SlabConfig
from .composer import compose, compress_to_rank, emit_chunks, update_norm
from .experts import chat
from .hypernet import DocToLoRAHypernet
from .meta_trainer import MetaTrainer
from .verify_phase3b import ARENA, LIMIT, measure

CHECKPOINT = Path("local_outputs/phase4b.safetensors")


@torch.no_grad()
def emission(m, ids):
    def logits():
        return m.lm_head(m.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1])
    net = DocToLoRAHypernet().cuda().eval()
    base = logits()
    torch.cuda.synchronize()
    start = perf_counter()
    spec, k = emit_chunks(net, m, ids)
    ms = (perf_counter()-start)*1000
    m.attach_ring(spec)
    drift = (logits()-base).abs().max().item()
    m.detach_ring()
    print("Gate 1 emit ms", ms, "logit drift", drift)
    assert k == 1 and ms < 1000 and drift == 0
    net = DocToLoRAHypernet(layers=(33, 34, 35)).cuda().eval()
    states = net.encode(m, ids)
    net.B_scale.fill_(.1)
    for dtype, tol in [(torch.float32, 1e-4), (torch.float16, 1e-3)]:
        net.to(dtype)
        one, many = net(states), net(states, "batched")
        error = max((x-y).abs().max().item() for i in one for x, y in zip(one[i], many[i]))
        print(dtype, "max_abs_err", error)
        assert error <= tol


@torch.no_grad()
def composition(m, ids):
    net = DocToLoRAHypernet().cuda().eval()
    net.B_scale.fill_(.1)
    parts = [net(net.encode(m, chunk))[35] for chunk in ids.chunk(4, dim=1)]
    a, b = compose(parts)
    x = torch.randn(a.size(1), device="cuda")
    expected = sum(v @ (u @ x) for u, v in parts)
    error = (b @ (a @ x)-expected).abs().max().item()
    assert len(a) == 32 and error < 1e-4
    assert torch.allclose(compose(parts, "mean_scaled")[1], b/4)
    norm = update_norm(*compose(parts, "norm_preserving"))
    target = torch.stack([update_norm(*p) for p in parts]).mean()
    torch.testing.assert_close(norm, target)
    u, v = compress_to_rank(a, b, 8)
    left, right = torch.cat((a, u)).double(), torch.cat((b, -v), 1).double()
    residual = ((left @ left.T) * (right.T @ right)).sum().sqrt() / update_norm(a, b)
    print("Gate 2 rank", len(a), "max error", error, "norm", norm.item(),
          "target", target.item(), "relative SVD error", residual.item())
    assert len(u) == 8 and residual < 1
    m.attach_ring({35: (u, v)})
    assert torch.isfinite(m.lm_head(m.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1])).all()
    m.detach_ring()


def train(m):
    net = DocToLoRAHypernet().cuda()
    trainer = MetaTrainer(m, net)
    def tokens(text):
        return m.tokenizer.encode(text, return_tensors="pt").cuda()
    examples = [(tokens(f"The secret word for {name} is {word}."),
                 tokens(f"The secret word for {name} is"), tokens(" "+word))
                for name, word in [("Nilo", "green"), ("Tavik", "silver")]]
    losses = []
    for i in range(20):
        loss, grad = trainer.step(examples)
        print(i, "KL", loss, "grad", grad)
        assert grad > 0
        losses.append(loss)
    assert losses[-1] < losses[0]
    CHECKPOINT.parent.mkdir(exist_ok=True)
    net.eval().save(CHECKPOINT)
    with torch.no_grad():
        states = net.encode(m, examples[0][0])
        restored = DocToLoRAHypernet.load(CHECKPOINT, "cuda")
        assert all(torch.equal(a, b) for a, b in zip(net(states)[35], restored(states)[35]))
    print("Gate 3 reload identical", losses[0], "->", losses[-1])


def local():
    torch.manual_seed(73)
    torch.cuda.set_per_process_memory_fraction((LIMIT-ARENA)/torch.cuda.get_device_properties(0).total_memory)
    m = ControlledBackbone(None)
    engine = Qwen3Engine(m, 4096, slabs=SlabConfig(arena_bytes=ARENA))
    cache = engine.session_cache.acquire(None).cache
    ids = chat(m.tokenizer, "Remember the lighthouse keeper has a red bicycle. " * 12)
    peaks = []
    try:
        with measure("Emission", peaks):
            emission(m, ids)
        with measure("Composition", peaks):
            composition(m, ids)
        with measure("Meta-training", peaks):
            train(m)
    finally:
        with torch.inference_mode():
            cache.predictor.close()


def live():
    from ..gaia_server import verify_live_server as api
    Thread(target=api.listen, daemon=True).start()
    assert api.events.get(timeout=15)[0] == "telemetry"
    for mode in ("gd_only", "hypernet_warmstart", "hypernet_only"):
        api.chat("Remember that the color assigned to station Zorvex is blue. Reply OK.")
        event = api.sleep("nrem", mode=mode, topic="the color assigned to station Zorvex")
        state = api.state()
        stats = state["last_nrem"]
        assert stats == event["last_nrem"] and stats["mode"] == mode
        assert not state["memory"]["total_tokens"]
        if mode != "gd_only":
            assert stats["K"] == 1 and stats["effective_rank"] == 8
            assert 0 < stats["emit_ms"] < 1000
        if mode != "hypernet_only":
            assert stats["retention"] and stats["steps"] > 0
        else:
            assert stats["steps"] == 0
        print(mode, stats, state["vram"])
    print("Gates 4 and 5 PASS")


def main():
    os.environ["GAIA_HYPERNET"] = str(CHECKPOINT)
    if not sys.argv[1:]:
        from ..gaia_server import live_server
        for stage in ("local", "hybrid"):
            subprocess.run([sys.executable, "-u", "-m", __spec__.name, stage], check=True)
        with live_server("127.0.0.1", 8080) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            try:
                subprocess.run([sys.executable, "-u", "-m", "moe2council.gaia_server.verify_live_server"], check=True)
                live()
            finally:
                server.shutdown()
    elif sys.argv[1:] == ["hybrid"]:
        from .verify_phase3c import facts
        facts("hypernet_warmstart")
    elif sys.argv[1:] == ["local"]:
        local()
    elif sys.argv[1:] == ["live"]:
        live()
    else:
        raise SystemExit("Expected local, hybrid, live or no arguments")


if __name__ == "__main__":
    main()
