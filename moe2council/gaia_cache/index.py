"""Global LRU with independent sparse postings for each execution scope."""
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from heapq import nlargest
import json
from threading import RLock

from core.atomic_io import atomic_write


@dataclass(frozen=True)
class Scope:
    system_prompt_hash: str
    active_deep_ring_generation: str | None
    active_doc_rings_hash: str
    harness_version_id: str
    enable_thinking: bool
    prior_history_hash: str


@dataclass
class Entry:
    scope: Scope
    prompt: str
    answer: str
    tokens: int
    reasoning: str = ""
    citations: list | None = None


class Index:
    def __init__(self, capacity=4096):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Expected positive semantic cache capacity")
        self.capacity = capacity
        self.lock = RLock()
        self.rows = OrderedDict()
        self.postings = {}

    def _remove(self, key):
        entry, vector = self.rows.pop(key)
        group = self.postings[entry.scope]
        for term in vector:
            del group[term][entry.prompt]
            if not group[term]:
                del group[term]
        if not group:
            del self.postings[entry.scope]

    def put(self, entry, vector):
        with self.lock:
            key = entry.scope, entry.prompt
            if key in self.rows:
                self._remove(key)
            elif len(self.rows) == self.capacity:
                self._remove(next(iter(self.rows)))
            self.rows[key] = entry, vector
            group = self.postings.setdefault(entry.scope, {})
            for term, weight in vector.items():
                group.setdefault(term, {})[entry.prompt] = weight

    def nearest(self, scope, vector, k=8):
        with self.lock:
            group = self.postings.get(scope, {})
            scores = defaultdict(float)
            for term, weight in vector.items():
                for prompt, value in group.get(term, {}).items():
                    scores[prompt] += weight*value
            best = nlargest(k, ((s, p) for p, s in scores.items() if s > 0))
            return [(min(s, 1.), self.rows[scope, p][0]) for s, p in best]

    def touch(self, entry):
        with self.lock:
            key = entry.scope, entry.prompt
            if key in self.rows:
                self.rows.move_to_end(key)

    def discard(self, entry):
        with self.lock:
            key = entry.scope, entry.prompt
            if key in self.rows:
                self._remove(key)

    def clear(self, filters):
        if not isinstance(filters, dict) or filters.keys() - Scope.__annotations__.keys():
            raise ValueError("Expected scope signature fields")
        with self.lock:
            keys = [key for key in self.rows if all(getattr(key[0], k) == v for k, v in filters.items())]
            for key in keys:
                self._remove(key)
            return len(keys)

    def save(self, path, state):
        with self.lock:
            rows = [dict(vars(e), scope=vars(e.scope)) for e, _ in self.rows.values()]
            atomic_write(path, json.dumps(dict(state, rows=rows), allow_nan=False).encode())

    def load(self, path, encoder):
        with self.lock:
            data = json.loads(path.read_bytes())
            # Rebuild derived features using the currently installed CPU encoder.
            for row in data.pop("rows")[-self.capacity:]:
                entry = Entry(scope=Scope(**row.pop("scope")), **row)
                self.put(entry, encoder.encode(entry.prompt))
            return data
