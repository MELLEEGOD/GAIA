"""Confidence and inertia belong to one active ring in one conversation."""
from collections import deque
from dataclasses import dataclass
from enum import Enum
import math


class Regime(str, Enum):
    STAY_PUT = "STAY_PUT"
    TARGETED_ALIEN = "TARGETED_ALIEN"
    UNKNOWN_ALIEN = "UNKNOWN_ALIEN"


@dataclass(frozen=True)
class ExpertPatch:
    primary: tuple[str, ...]
    scouts: dict[str, tuple[str, ...]]

    def __post_init__(self):
        if not self.primary or any(not 1 <= len(ids) <= 2 for ids in self.scouts.values()):
            raise ValueError("Expected primary experts and 1-2 scouts per external domain")
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Overlapping experts")

    @classmethod
    def from_dict(cls, data):
        return cls(tuple(data["primary"]), {k: tuple(v) for k, v in data["scouts"].items()})

    @property
    def ids(self):
        return self.primary + tuple(i for group in self.scouts.values() for i in group)


@dataclass(frozen=True)
class Decision:
    regime: Regime
    bias: str | None
    c_primary: float
    c_scout: dict[str, float]
    confirmed: bool
    kl: float = 0.


class Confidence:
    def __init__(self, patch, anchor, *, k=2, tau_switch=0.35, threshold=0.5, ratio=2.0):
        if k < 2:
            raise ValueError("Inertia requires at least two observations")
        self.patch = patch
        self.anchor = None if anchor is None else self.distribution(anchor)
        self.window = deque(maxlen=k)
        self.tau_switch, self.threshold, self.ratio = tau_switch, threshold, ratio

    @staticmethod
    def distribution(p):
        if not p or any(x < 0 or not math.isfinite(x) for x in p) or abs(sum(p) - 1) > 1e-6:
            raise ValueError("Expected normalized activations")
        return list(p)

    def observe(self, scores, probabilities):
        p = self.distribution(probabilities)
        if self.anchor is None:
            self.anchor = p
        if len(p) != len(self.anchor) or any(not 0 <= scores[i] <= 1 for i in self.patch.ids):
            raise ValueError("Invalid confidence input")
        primary = max(scores[i] for i in self.patch.primary)
        scouts = {d: max(scores[i] for i in ids) for d, ids in self.patch.scouts.items()}
        domain = max(scouts, key=scouts.get, default=None)
        kl = max(0., math.fsum(x * (math.log(x) - math.log(y or 1e-12))
                               for x, y in zip(p, self.anchor) if x))
        if primary >= self.threshold:
            self.window.clear()
            self.anchor = [0.8*a + 0.2*b for a, b in zip(self.anchor, p)]
            return Decision(Regime.STAY_PUT, None, primary, scouts, False, kl)

        # Freeze the EMA during possible excursions so it cannot absorb a switch.
        self.window.append(kl)
        confirmed = (len(self.window) == self.window.maxlen and
                     sum(self.window) / len(self.window) > self.tau_switch)
        if domain and scouts[domain] >= self.threshold and scouts[domain] / max(primary, 1e-9) >= self.ratio:
            return Decision(Regime.TARGETED_ALIEN, domain, primary, scouts, confirmed, kl)
        return Decision(Regime.UNKNOWN_ALIEN, None, primary, scouts, confirmed, kl)
