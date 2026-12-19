"""Answer competition and pooled, verified-only calibration on the server owner."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import random
from time import perf_counter

from .encoder import Encoder, compatible
from .index import Entry, Index, Scope


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def cluster(answer):
    return answer.strip().replace("\r\n", "\n")


def shapley(weights, labels):
    mass = Counter()
    total = 0.
    for s, label in zip(weights, labels, strict=True):
        mass[label] += s
        total += s
    return [.5*s + s*(mass[y]-.5*s)/total for s, y in zip(weights, labels)], mass, total


@dataclass(frozen=True)
class Condition:
    similarity: float
    support: float
    margin: float
    density: float

    def bucket(self):
        return str((int(self.similarity >= .95), int(self.support >= .75),
                    int(self.margin >= .5), int(self.density >= .5)))


def compete(neighbors):
    weights = [s for s, _ in neighbors]
    labels = [cluster(e.answer) for _, e in neighbors]
    scores, mass, total = shapley(weights, labels)
    i = max(range(len(scores)), key=scores.__getitem__)
    first = mass[labels[i]]
    other = max((m for y, m in mass.items() if y != labels[i]), default=0.)
    return neighbors[i][1], scores[i], Condition(weights[i], first/total,
                                                (first-other)/total, total/len(weights))


class Trust:
    def __init__(self, buckets=None):
        self.buckets = buckets or {}

    def feedback(self, condition, ok):
        counts = self.buckets.setdefault(condition.bucket(), [0, 0])
        counts[0] += 1
        counts[1] += int(not ok)

    def estimate(self, condition):
        n, errors = self.buckets.get(condition.bucket(), (0, 0))
        if not n:
            return .5, 0.
        # Beta(1,1) posterior mean and lower endpoint of the 95% Wilson interval.
        p, z = 1-errors/n, 1.96
        lower = (n*p+z*z/2-z*sqrt(n*p*(1-p)+z*z/4))/(n+z*z)
        return (n-errors+1)/(n+2), max(0., lower)


@dataclass
class Proposal:
    status: str
    scope: Scope | None = None
    prompt: str = ""
    vector: dict | None = None
    entry: Entry | None = None
    condition: Condition | None = None
    score: float = 0.
    confidence: float = 0.
    lower: float = 0.
    lookup_ms: float = 0.
    probe: bool = False
    eligible: bool = False


def media(value):
    if isinstance(value, list):
        return any(map(media, value))
    if isinstance(value, dict):
        return bool(value.keys() & {"input_ring_payload", "image_url", "audio_base64",
                                    "image_base64", "tool_calls"}) or any(map(media, value.values()))
    return False


def scope_for(runtime, rows, docs, thinking):
    sources = [(key, runtime.rings[key].source["adapter"]) for key in docs]
    versions = runtime.harness.active
    return Scope(digest([m for m in rows if m["role"] == "system"]), runtime.memory.active,
                 digest(sources), versions[-1]["version_id"] if versions else "base",
                 thinking, digest(rows[:-1]))


def identity(runtime):
    from ..gaia_memory.deep_nrem import cache_generation
    return digest([cache_generation(runtime.memory), sorted((k, ring.source["adapter"])
                   for k, ring in runtime.rings.items() if ring.source)])


class AstralCache:
    def __init__(self, root, tokenizer=None, broadcast=None, capacity=4096, budget=.045,
                 probe_rate=.02, fresh=False, identity=None, encoder=None):
        self.broadcast = broadcast
        self.encoder = encoder or Encoder(tokenizer)
        self.path = Path(root)/"semantic_cache"/"index.json"
        self.path.parent.mkdir(exist_ok=True)
        self.index = Index(capacity)
        self.identity = identity
        self.trust = Trust()
        self.counts = Counter()
        self.configure(enabled=True, error_budget=budget, probe_rate=probe_rate)
        if self.path.exists() and not fresh:
            try:
                data = self.index.load(self.path, self.encoder)
                if data["identity"] != identity:
                    raise ValueError("Different memory snapshot")
                self.trust = Trust(data["buckets"])
                self.counts.update(data["counts"])
            except (ValueError, KeyError, TypeError, OSError, AttributeError):
                self.index.clear({})
                self.path.unlink(missing_ok=True)
        elif fresh:
            self.path.unlink(missing_ok=True)

    def sync(self, runtime):
        current = identity(runtime)
        if current != self.identity:
            self.identity = current
            self.invalidate()

    def save(self):
        try:
            self.index.save(self.path, dict(identity=self.identity, buckets=self.trust.buckets,
                                            counts=self.counts))
        except OSError:
            # A cache write failure must never abort a canonical memory transaction.
            import logging
            logging.exception("Cannot persist semantic cache")
            self.enabled = False
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                logging.exception("Cannot remove semantic cache snapshot")

    def configure(self, **options):
        if options.keys() - {"enabled", "error_budget", "probe_rate"}:
            raise ValueError("Unknown cache setting")
        for key, value in options.items():
            if key == "enabled":
                if type(value) is not bool:
                    raise ValueError("Expected boolean enabled")
            elif type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError("Expected probability between zero and one")
        for key, value in options.items():
            setattr(self, key, value)
        return self.stats()

    def stats(self):
        c = self.counts
        return dict(enabled=self.enabled, error_budget=self.error_budget, probe_rate=self.probe_rate,
                    hits=c["hit"], misses=c["miss"], bypasses=c["bypass"],
                    hit_rate=c["hit"]/max(1, c["hit"]+c["miss"]),
                    error_rate=c["errors"]/max(1, c["verified"]), verified=c["verified"],
                    verified_errors=c["errors"], probes=c["probes"], entry_count=len(self.index.rows),
                    avg_hit_ms=c["ms"]/max(1, c["hit"]), invalidations=c["invalidated"],
                    probe_errors=c["probe_errors"], probe_error_rate=c["probe_errors"]/max(1, c["probes"]),
                    trust_buckets={k: v.copy() for k, v in self.trust.buckets.items()})

    def event(self, p):
        self.counts[p.status] += 1
        if p.status == "hit":
            self.counts["ms"] += p.lookup_ms
        if self.broadcast:
            stats = self.stats()
            self.broadcast("cache", dict(status=p.status, lookup_ms=p.lookup_ms,
                shapley_score=p.score, confidence=p.confidence, error_rate=stats["error_rate"],
                hit_rate=stats["hit_rate"], entry_count=stats["entry_count"]))
        return p

    def invalidate(self, scope=None):
        removed = self.index.clear({} if scope is None else scope)
        self.event(Proposal("invalidated"))
        self.save()
        return dict(removed=removed, **self.stats())

    def request(self, runtime, body, rows, docs, structured, limit, thinking, temp):
        from ..gaia_memory.admission import cacheable
        start = perf_counter()
        prompt = rows[-1]["content"]
        if (not self.enabled or structured or temp > .2 or body.get("semantic_cache", True) is not True
                or "tools" in body or media(body) or not cacheable(prompt)
                or not isinstance(docs, list) or any(not isinstance(k, str) or k not in runtime.rings
                                                     or not runtime.rings[k].source for k in docs)):
            return self.event(Proposal("bypass", lookup_ms=(perf_counter()-start)*1000))
        return self.lookup(scope_for(runtime, rows, docs, thinking), prompt, limit, start)

    def lookup(self, scope, prompt, limit=512, start=None):
        start = start or perf_counter()
        p = Proposal("miss", scope, prompt, self.encoder.encode(prompt))
        neighbors = self.index.nearest(scope, p.vector)
        if neighbors:
            p.entry, p.score, c = compete(neighbors)
            p.condition = c
            p.confidence, p.lower = self.trust.estimate(c)
            p.eligible = (c.similarity >= .95 and c.margin >= .5 and p.entry.tokens <= limit
                          and compatible(prompt, p.entry.prompt))
            n, errors = self.counts["verified"], self.counts["errors"]
            if (p.eligible and p.lower >= 1-self.error_budget and n
                    and (errors+1)/(n+1) <= self.error_budget):
                p.probe = random.random() < self.probe_rate
                if not p.probe:
                    p.status = "hit"
                    self.index.touch(p.entry)
        p.lookup_ms = (perf_counter()-start)*1000
        return self.event(p)

    def learn(self, p, answer, tokens, reasoning="", citations=None, complete=True):
        if p.entry:
            ok = complete and cluster(answer) == cluster(p.entry.answer)
            self.trust.feedback(p.condition, ok)
            if p.eligible:
                self.counts["verified"] += 1
                self.counts["errors"] += int(not ok)
                self.counts["probes"] += int(p.probe)
                self.counts["probe_errors"] += int(p.probe and not ok)
                if not ok:
                    self.index.discard(p.entry)
        if complete and answer.strip():
            self.index.put(Entry(p.scope, p.prompt, answer, tokens, reasoning, citations), p.vector)
        self.save()
