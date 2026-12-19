import torch

from moe2council.gaia_spec.decoder import AcceptanceGate, verify


def test_partial_and_full_greedy():
    ids = torch.tensor([[0, 1, 2, 3]])
    for n in range(4):
        winners = [1, 2, 3, 4]
        winners[n] = 0
        logits = torch.eye(5)[winners]
        assert verify(logits, ids, [], None, 0) == (winners[:n+1], n)


def test_rejection_uses_full_vocabulary():
    # All draft mass is on 2, omitted target token 1 gets all residual mass.
    ids = torch.tensor([[0, 2, 2, 2]])
    logits = torch.tensor([[-torch.inf, 0., -torch.inf]]*4)
    assert verify(logits, ids, [torch.ones(1)]*3, torch.tensor([2]), 1.) == ([1], 0)


def test_sampling_accept_bonus():
    ids = torch.tensor([[0, 2, 2, 2]])
    logits = torch.tensor([[-torch.inf, -torch.inf, 0.]]*3+[[0., -torch.inf, -torch.inf]])
    assert verify(logits, ids, [torch.ones(1)]*3, torch.tensor([2]), 1.) == ([2, 2, 2, 0], 3)


def test_gate():
    gate = AcceptanceGate()
    for _ in range(3):
        assert gate.draft()
        gate.observe(0)
    assert gate.alpha < .55
    assert not any(gate.draft() for _ in range(4))
    assert gate.draft()
    gate.observe(3)
    assert gate.alpha >= .55 and gate.draft()


def test_centered_tail_excludes_visible_and_handles_zero_norm():
    from types import SimpleNamespace
    from moe2council.gaia_slabs.magicpig import CenteredLSH
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("Requires pinned host allocator")
    store = SimpleNamespace(layers=1, heads=1, capacity=16, local=torch.zeros(1))
    sampler = CenteredLSH(store)
    chart = torch.ones(1, 2, 1, 16, 128, dtype=torch.float16)
    chart[:, 0, :, 10:] = 3
    selected = torch.tensor([[[4]]])
    for stop in (10, 16):
        ids, bias = sampler.sample(chart, torch.zeros(1, 1, 4, 128), selected, 2, stop, 2)
        expected = set(range(2, stop)) - {4, 5}
        assert set(ids[bias.isfinite()].tolist()) == expected
        assert (bias[bias.isfinite()] == 0).all()
        torch.testing.assert_close(sampler.mean, chart[:, 0, :, 2:stop].float().mean(2))


def test_wrapped_window_causal_mask():
    from types import SimpleNamespace
    from moe2council.gaia_spec.graphs import StagedAppend
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    cfg = SimpleNamespace(window=4, anchors=1, spotlight=2)
    cache = SimpleNamespace(layout=cfg, layers=1, heads=1, groups=1,
                            local=torch.zeros(1, device="cuda"), published=1,
                            slots=torch.tensor([0, 1, 2, 3, 4, 1, 2, 3, 4], device="cuda"))
    staged = StagedAppend(cache, torch.arange(5, 9, device="cuda"))
    mask = staged.mask().cpu()
    for row in range(4):
        assert mask[row, :5].tolist() == [True]+[False]*(row+1)+[True]*(3-row)
        assert mask[row, 5:7].tolist() == [True, False]
        assert mask[row, 7:].tolist() == [True]*(row+1)+[False]*(3-row)
