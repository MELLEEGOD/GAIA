"""CPU checks for the Phase 9C input and retention boundaries."""
import copy

import pytest
import torch

from moe2council.gaia_gui.calibrator import objective, pack, prepare, unpack
from moe2council.gaia_gui.heads import ACTIONS, build
from moe2council.gaia_gui.history import History
from moe2council.gaia_gui.pruner import prune, screenshot
from moe2council.gaia_gui.verify_phase9c import example


def test_empty_and_diverse_grid():
    blank = torch.full((3, 288, 288), 255, dtype=torch.uint8)
    assert prune(blank).boxes.shape == (0, 4)
    blank[0, 4:18, 6:15] = 0
    blank[1, 264:284, 266:280] = 0
    patches = prune(blank, k_vis=2)
    assert patches.total == 144
    torch.testing.assert_close(patches.boxes, torch.tensor([[.5, .5, 1, 1], [11.5, 11.5, 1, 1]])/12)
    agent = build(.8)
    tokens = agent.projector(patches, agent.norm)
    assert tokens.dtype == torch.half and tokens.shape == (2, 2560)
    assert not torch.equal(tokens[0], tokens[1])


@pytest.mark.parametrize("payload", ["https://localhost/test.png", "data:image/jpeg;base64,AAAA",
                                      "http://example.invalid/", "%%%!", None])
def test_reject_media(payload):
    with pytest.raises(ValueError):
        screenshot(payload)


def test_labels_and_history():
    agent = build(.8).float()
    states = torch.randn(3, 2, 2560)
    labels = torch.tensor([ACTIONS.index(a) for a in ("DONE", "TYPE", "SCROLL_DOWN")])
    xy = torch.rand(3, 2, requires_grad=True)
    objective(agent, states, labels, xy).backward()
    assert not xy.grad[[0, 2]].count_nonzero() and xy.grad[1].count_nonzero()
    history = History()
    for token in agent.history(states[:, 0], labels, xy, agent.norm).split(1):
        history.record(token)
    for _ in range(32):
        history.record(token)
    assert len(history) == 33
    assert all(t.shape == (1, 2560) and t.dtype == torch.half and not t.requires_grad for t in history)


def test_archive_and_validation():
    batch = dict(examples=[example("CLICK", 108, 120)], steps=1)
    metrics = dict(loss_start=1., loss_end=.7, examples=1, steps=1, joint_steps=1, elapsed_ms=10.)
    module = build(.9)
    archive = pack(module, metrics, [batch])
    restored = unpack(archive)
    assert all(torch.equal(p, q) for p, q in zip(module.parameters(), restored.parameters(), strict=True))
    with pytest.raises(ValueError):
        unpack(dict(archive, weights="bad"))
    for bad in ([True, .1], [float("nan"), .2], [.1, 1.01], [.2]):
        invalid = copy.deepcopy(batch)
        invalid["examples"][0]["coords"] = bad
        with pytest.raises(ValueError):
            prepare(invalid)

