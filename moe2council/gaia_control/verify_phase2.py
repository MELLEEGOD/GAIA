"""Live RTX gate. Uses small nonzero prototype residuals, not trained specialists."""
import re
from weakref import ref

import torch

from ..gaia_qwen3 import Qwen3Engine
from .confidence import ExpertPatch
from .interfaces import LocalCouncil, LocalSlabStore
from .orchestrator import ControlledBackbone, Orchestrator
from .protocols import ExpertMetadata
from .ring_graph import RingGraph


@torch.inference_mode()
def main():
    print(torch.cuda.get_device_name())
    torch.cuda.reset_peak_memory_stats()
    metadata = ExpertMetadata(schema_version="1.0", experts=[
        dict(expert_id=name, domain=domain, signature_vec=vec, rank=1,
             size_bytes=10240, version="1", tags=["prototype"])
        for name, domain, vec in [
            ("flora", "botany", [1., 0.]), ("trees", "botany", [.9, .1]),
            ("algebra", "math", [0., 1.]), ("arithmetic", "math", [.1, .9])]])
    council = LocalCouncil(metadata)
    model = ControlledBackbone(council)
    engine = Qwen3Engine(model)
    kernel = engine.session_cache.acquire(None)
    cache = kernel.cache
    store = LocalSlabStore(model)
    for i, expert in enumerate(metadata.experts):
        word = model.tokenizer.encode(expert.expert_id, add_special_tokens=False)[0]
        vec = model.model.embed_tokens.weight[word].float().cpu()
        vec = (vec / vec.norm()).view(1, -1)
        store.pin(expert.expert_id, 30+i, vec, .01*vec.T)
    graph = RingGraph()
    source = graph.route("demo", [1., 0.])
    patch = ExpertPatch(("flora", "trees"), {"math": ("arithmetic",)})
    control = Orchestrator(engine, kernel, graph, store, "demo", source, metadata, patch, [.99, .01])
    tokenizer = model.tokenizer
    eos = engine.config.eos_token_ids
    prefills = []
    model.register_forward_pre_hook(lambda m, args, kwargs:
        prefills.append(kwargs["input_ids"].size(1)), with_kwargs=True)
    snapshots = []
    resident = None
    steady = None

    def trace(stage):
        nonlocal resident, steady
        torch.cuda.synchronize()
        length = cache.get_seq_length()
        banks = [m.storage() for m in (*cache.keys, *cache.values)]
        if stage == "evicted":
            assert source in store.evicted and not model.factors.any()
            assert all(t.is_pinned() for _, a, b in store.host.values() for t in (a, b))
            print("Previous ring evicted to pinned RAM")
        elif stage == "cushion":
            assert model.factors[32].any() and not model.factors[33].any()
            assert length == start + ids.size(1) + 1
            for b in banks:
                assert b.dtype == torch.float16
                snapshots.append((b.data_ptr(), b.flatten(0, 1)[:length].cpu()))
            print("Non-thinking prefill + 2 cushion tokens", length, "KV positions")
        else:
            assert resident is not None and resident() is None
            assert council.resident is None and council.host.is_pinned()
            assert model.factors[32].any() and model.factors[33].any() and model.factors[31].any()
            assert not model.factors[30].any()
            steady = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
            for b, (addr, data) in zip(banks, snapshots):
                assert b.data_ptr() == addr
                assert torch.equal(data.view(torch.int16), b.flatten(0, 1)[:length].cpu().view(torch.int16))
            print("Council unloaded. All 72 FP16 banks bit-identical. Steady bytes", steady)

    publish = model.hot_attach_experts

    def checked_publish(spec):
        nonlocal resident
        assert council.resident.is_cuda
        resident = ref(council.resident)
        publish(spec)
        print("Async Council hot-attached layers", sorted(spec))

    model.hot_attach_experts = checked_publish
    history = []
    for prompt in ["Name one tree. One word.", "What is 1 + 1? Reply with a number.",
                   "Solve for x: 2x + 5 = 15. Reply only with x = the number."]:
        history.append(dict(role="user", content=prompt))
        full = tokenizer.apply_chat_template(history[-1:], add_generation_prompt=True,
            return_tensors="pt", enable_thinking=False)
        start = cache.get_seq_length()
        # Append the previous EOS and the new chat turn without replaying history.
        if start:
            separator = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
            assert tokens[-1] == separator[0]
            full = torch.cat([prefix, torch.tensor([separator]), full], dim=1)
        ids = full[:, start:].cuda()
        math = any(c.isdigit() for c in prompt)
        p = [.01, .99] if math else [.99, .01]
        scores = {e.expert_id: p[int(e.domain == "math")] for e in metadata.experts}
        print(prompt)
        tokens = control.generate(ids, p, scores, p, max_tokens=256, trace=trace)
        assert tokens[-1] in eos
        answer = tokenizer.decode(tokens[:-1])
        print(answer)
        prefix = torch.cat([full, torch.tensor([tokens[:-1]])], dim=1)
        assert kernel.verify()["tokens"] == prefix.size(1)
        history.append(dict(role="assistant", content=answer))
        if len(history) < 6:
            assert control.ring_id == source and council.resident is None
    council.close()
    assert steady and len(prefills) == 3 and control.ring_id != source
    assert re.fullmatch(r"\s*x\s*=\s*5\.?\s*", answer)
    peak = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    print("Prefills per turn: 1. Peak allocated/reserved bytes", peak)
    assert max(peak) <= 4.5 * 2**30


if __name__ == "__main__":
    main()
