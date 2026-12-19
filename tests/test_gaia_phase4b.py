import pytest
import torch

from moe2council.gaia_sleep.composer import compose, compress_to_rank
from moe2council.gaia_sleep.hypernet import DocToLoRAHypernet


def test_composition_against_dense_svd():
    rng = torch.Generator().manual_seed(73)
    chunks = [(torch.randn(2, 11, generator=rng), torch.randn(9, 2, generator=rng))
              for _ in range(4)]
    updates = torch.stack([b @ a for a, b in chunks])
    a, b = compose(chunks)
    torch.testing.assert_close(b @ a, updates.sum(0))
    left, right = compose(chunks, "mean_scaled")
    torch.testing.assert_close(right @ left, updates.mean(0))
    left, right = compose(chunks, "norm_preserving")
    torch.testing.assert_close((right @ left).norm(), updates.norm(dim=(1, 2)).mean())
    left, right = compress_to_rank(a, b, 3)
    torch.testing.assert_close((b @ a - right @ left).norm(), torch.linalg.svdvals(b @ a)[3:].norm())
    with pytest.raises(ValueError):
        compose([(a, b), (a, -b)], "norm_preserving")


def test_checkpointed_emission(tmp_path):
    net = DocToLoRAHypernet(layers=(0, 35), rank=2, width=8, hidden=12, intermediate=16)
    states = {i: torch.randn(5, 12) for i in net.layers}
    outputs = net(states)
    assert all(not b.any() for a, b in outputs.values())
    sum(b.sum() for a, b in outputs.values()).backward()
    assert net.B_scale.grad.abs().sum() > 0
    with torch.no_grad():
        net.B_scale.fill_(.5)
        path = tmp_path / "net.safetensors"
        net.save(path)
        restored = DocToLoRAHypernet.load(path)
        first, second = net(states), restored(states, "batched")
        for layer in net.layers:
            torch.testing.assert_close(first[layer], second[layer])
