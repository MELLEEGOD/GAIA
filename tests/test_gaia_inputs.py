"""Projector bounds, publication rollback and draft lookahead without CUDA."""
from types import SimpleNamespace

import pytest
import torch

from moe2council.gaia_control.confidence import ExpertPatch
from moe2council.gaia_control.ring_graph import RingGraph
from moe2council.gaia_inputs.registry import Registry
from moe2council.gaia_inputs.rings import parse
from moe2council.gaia_server.radix_cache import RadixPrefixCache
from moe2council.gaia_server.state import State


@pytest.mark.parametrize("mode,small,large", [
    ("timeseries", [1], [[1e9, -1e9]*4]*4096),
    ("bytes", "00", "aF"*8192),
    ("vision_patches", [[[0, 255, 0]]], [[[255, 0, 0]]*256]*256),
])
def test_format_bounds(mode, small, large):
    for data, k in ((small, 8), (large, 32)):
        x, units = parse(mode, data)
        assert units >= 1
        ring = Registry.build(mode, k, 1.125)
        soft = ring(x)
        assert soft.shape == (k, 2560) and soft.dtype == torch.float16
        assert (soft.float().norm(dim=1)-1.125).abs().max() < .001
        soft.float().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in ring.parameters())
    with pytest.raises(ValueError):
        parse(mode, large+large)


def test_input_commit(tmp_path, monkeypatch):
    graph = RingGraph()
    graph.record("u", "base", [1.])
    control = SimpleNamespace(store=SimpleNamespace(cold={}), graph=graph, user_id="u",
                              ring_id="base", metadata=SimpleNamespace(experts=[]),
                              confidence=SimpleNamespace(patch=ExpertPatch(("test",), {})))
    model = SimpleNamespace(model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=torch.ones(1, 4))))
    r = SimpleNamespace(model=model, rings=graph.users["u"], control=control,
                        disk=State(tmp_path, True), publish=lambda: None)
    inputs = Registry(r)
    inputs.spinup(dict(ring_id="packet", modality="bytes"))
    assert graph.match("u", [1.]) == "base"
    expected = inputs.listing()
    old = r.disk.path.read_bytes()
    with monkeypatch.context() as m:
        def fail(_):
            raise OSError("disk full")
        m.setattr(r.disk, "save", fail)
        with pytest.raises(OSError):
            inputs.remove("packet")
    assert inputs.listing() == expected and r.disk.path.read_bytes() == old
    restored = Registry(r)
    assert restored.listing() == expected
    for key, tensor in restored.modules["packet"].state_dict().items():
        assert torch.equal(tensor, inputs.modules["packet"].state_dict()[key])
    restored.remove("packet")
    assert not list(r.disk.inputs.iterdir())


def test_draft_boundary():
    cache = RadixPrefixCache(1)
    cache.draft_indices = (1,)
    target = torch.arange(6, dtype=torch.half).view(1, 6, 1)
    draft = target.clone()+10
    draft[:, 2] = 99  # Depends on a soft token just beyond the cached text.
    cache.insert("a", "g", [1, 2, 3], [target, draft])
    draft[:, 2] = 12
    cache.insert("b", "g", [1, 2, 3, 4, 5], [target, draft])
    draft.zero_()
    assert cache.restore("g", [1, 2, 3, 4, 5, 6], [target, draft]) == 5
    assert draft.flatten().tolist() == [10, 11, 12, 13, 0, 0]
