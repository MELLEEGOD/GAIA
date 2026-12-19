"""Query rows and small readouts on the frozen Qwen final norm."""
import torch
from torch import nn
from torch.nn import functional as F

from .history import HistoryCompressor
from .pruner import Projector

ACTIONS = ("CLICK", "DOUBLE_CLICK", "SCROLL_UP", "SCROLL_DOWN", "TYPE", "BACK", "HOME", "DONE")
POINTING = ("CLICK", "DOUBLE_CLICK", "TYPE")
MAX_TEXT = 24


def prompt(tokenizer, goal):
    if not isinstance(goal, str) or not goal.strip() or len(goal) > 1024 or "<|" in goal:
        raise ValueError("Expected a short GUI goal without control tokens")
    # The user turn stays open until the optional text-only continuation.
    ids = tokenizer.encode("<|im_start|>user\n"+goal+"\n", add_special_tokens=False)
    if len(ids) > 96:
        raise ValueError("Goal exceeds 96 formatted tokens")
    return ids


def cue(tokenizer):
    return tokenizer.encode("\nReturn only the exact text to enter. No quotes.<|im_end|>\n"
                            "<|im_start|>assistant\n<think>\n\n</think>\n\nText to type:",
                            add_special_tokens=False)


class ActionHead(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(2560, 160), nn.GELU(), nn.Linear(160, len(ACTIONS)))


class LocationHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(5120, 160), nn.GELU(), nn.Linear(160, 2))

    def forward(self, loc, act):
        return self.mlp(torch.cat((loc, act), -1)).float().sigmoid()


class GUI(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.register_buffer("norm", torch.tensor(float(norm)))
        self.projector = Projector()
        self.queries = nn.Parameter(torch.randn(2, 2560).half())
        self.action = ActionHead()
        self.location = LocationHead()
        self.history = HistoryCompressor()
        self.register_buffer("center", torch.zeros(2, 2560))

    def rows(self, model, ids, patches, history=()):
        text = model.model.embed_tokens(torch.tensor(ids, device=self.queries.device))
        visual = self.projector(patches, self.norm)
        queries = (F.normalize(self.queries.float(), dim=-1)*self.norm).half()
        return torch.cat((text, *history, visual, queries))

    def forward(self, states):
        # Remove the common final-norm offset before fitting the few-shot readouts.
        x = F.layer_norm(states.float()-self.center.float(), (2560,)).to(self.action[0].weight)
        act, loc = x.unbind(-2)
        return self.action(act).float(), self.location(loc, act)


def build(norm):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(93)
        return GUI(norm).half().eval()

