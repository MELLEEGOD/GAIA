"""Single-writer canonical ledger. JSONL is authoritative, the index is rebuildable."""
from hashlib import sha256
import json
from pathlib import Path
from time import time
from uuid import uuid4

from core.atomic_io import atomic_write
from .admission import DEEP, EPHEMERAL, FAST, facts


def digest(text):
    return sha256(text.encode()).hexdigest()


def validate(rows, *, portable=False):
    ids, keys = set(), set()
    for t in rows:
        if (not isinstance(t, dict) or not all(isinstance(t.get(k), str) and t[k] for k in
                ("id", "session_id", "ring_id", "content", "key", "value", "predicate", "subject"))
                or t["id"] in ids or t.get("source_type") not in ("user", "wake_harness")
                or type(t.get("timestamp")) not in (int, float)
                or not isinstance(t.get("sessions"), list) or t["session_id"] not in t["sessions"]
                or not all(isinstance(s, str) for s in t["sessions"])
                or not isinstance(t.get("salience"), dict)
                or t.get("status") not in ("active", "superseded", "revoked")
                or t.get("tier") not in (FAST, DEEP)
                or t.get("content_hash") != digest(t["content"])
                or len(t["content"]) > 2048 or "<|" in t["content"]
                or facts(t["content"]) != [{k: t[k] for k in ("key", "value", "predicate", "subject", "content")}]):
            raise ValueError("Invalid canonical trace")
        if t["source_type"] == "wake_harness":
            from ..gaia_harness.store import positive
            if (t["tier"] != DEEP or not t["subject"].endswith(" workflow protocol")
                    or not positive(t["salience"].get("evidence"))):
                raise ValueError("Invalid wake trace")
        ids.add(t["id"])
        if t["status"] == "active":
            if t["key"] in keys:
                raise ValueError("Conflicting active facts")
            keys.add(t["key"])
        elif portable:
            raise ValueError("Expected active canonical traces only")


class CanonicalStore:
    def __init__(self, directory, fresh=False, invalidate=None):
        self.path = Path(directory)/"canonical_memory.jsonl"
        self.index = self.path.with_suffix(".index.json")
        self.rows = []
        self.invalidate = invalidate
        self.on_commit = None
        if self.path.exists() and not fresh:
            self.rows = [json.loads(line) for line in self.path.read_bytes().splitlines()]
            validate(self.rows)
        self.reindex()
        if fresh:
            self.save()
        elif self.path.exists():
            self.save_index()

    def reindex(self):
        self.active = {t["key"]: t for t in self.rows if t["status"] == "active"}

    def save_index(self):
        idx = {k: v["id"] for k, v in self.active.items()}
        atomic_write(self.index, json.dumps(idx).encode())

    def save(self):
        self.reindex()
        data = b"".join(json.dumps(t, allow_nan=False).encode()+b"\n" for t in self.rows)
        atomic_write(self.path, data)
        if self.on_commit:
            self.on_commit()
        self.save_index()

    def selected(self, tier, ring=None):
        return [t for t in self.active.values() if t["tier"] == tier
                and (ring is None or t["ring_id"] == ring)]

    def admit(self, decision, items):
        stale = set()
        if decision["tier"] == EPHEMERAL:
            return stale
        ids = decision["trace_ids"] = []
        sid = decision["session_id"]
        for item in items:
            old = self.active.get(item["key"])
            if old:
                if old["value"].casefold() == item["value"].casefold():
                    if sid not in old["sessions"]:
                        old["sessions"].append(sid)
                    if old["tier"] == FAST and decision["tier"] == DEEP:
                        stale.add(old["ring_id"])
                        old.update(tier=DEEP, consolidation="queued", salience=decision["salience"],
                                   score=decision["score"])
                    ids.append(old["id"])
                    continue
                if old["tier"] == FAST:
                    stale.add(old["ring_id"])
                old.update(status="superseded", consolidation="invalidated")
            tid = uuid4().hex
            ids.append(tid)
            self.rows.append(dict(item, id=tid, source_type=decision.get("source_type", "user"), timestamp=time(),
                                  content_hash=digest(item["content"]), status="active",
                                  consolidation="queued", sessions=[sid],
                                  **{k: decision[k] for k in ("session_id", "ring_id", "score",
                                                             "tier", "salience")}))
            if old:
                old["superseded_by"] = tid
        self.reindex()
        self.requeue(stale)
        return stale

    def revoke(self, tid):
        for row in self.active.values():
            if row["id"] == tid:
                row.update(status="revoked", consolidation="invalidated")
                self.reindex()
                stale = {row["ring_id"]} if row["tier"] == FAST else set()
                self.requeue(stale)
                return stale
        raise ValueError("Unknown or inactive trace_id")

    def requeue(self, stale):
        # Retire name-based Phase 4B adapters before the canonical commit.
        if stale and self.invalidate:
            self.invalidate(stale)
        for row in self.active.values():
            if row["tier"] == FAST and row["ring_id"] in stale:
                row["consolidation"] = "queued"
        self.save()

