"""Single-writer patch journal. Retired versions never return on rollback."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from core.atomic_io import atomic_write
from . import sandbox

COMPONENTS = ("system_prompt", "guardrails", "memory", "tool_guidance",
              "subagents", "skills", "scripts", "plugins")
BASE = dict.fromkeys(COMPONENTS, "")
BASE.update(guardrails="Phase 5C schema and step limits", memory="Phase 8 admission",
            plugins="Phase 5C workspace and tool allowlist")
CAP = 256


def positive(c):
    return (isinstance(c, dict) and c.get("resolved") is True
            and type(c.get("tool_errors_before")) is int and c["tool_errors_before"] > 0
            and c.get("tool_errors_after") == 0 and c.get("schema_compliant") is True
            and type(c.get("successful_calls")) is int and c["successful_calls"] > 0
            and c.get("same_operation") is True)


def entry(version, task, diff, costs, evidence, lifecycle):
    return dict(version_id=version, created_at=datetime.now(timezone.utc).isoformat(),
                lifecycle=lifecycle, source_task_id=task, evidence_contrast=evidence,
                token_cost=sum(costs.values()), costs=costs, diff=diff, status="active")


def lessons(text):
    for line in text.splitlines():
        if line.startswith("- "):
            row = json.loads(line[2:])
            if not positive(row["evidence_contrast"]):
                raise ValueError("Unverified experience")
            yield row
        elif line and line != "# EXPERIENCE":
            raise ValueError("Invalid experience format")


def portable(root):
    path = Path(root)/"harness"
    if not (path/"manifest.json").exists():
        return {}
    return dict(base=json.loads((path/"manifest.json").read_bytes())[0],
                experience=(path/"EXPERIENCE.md").read_text("utf-8"))


def check_archive(data):
    base = data["base"]
    if (base["diff"] != BASE or base["version_id"] != "base"
            or base["lifecycle"] != "base_persistent" or base["status"] != "active"
            or base["token_cost"] != 0 or base["costs"] != dict.fromkeys(BASE, 0)):
        raise ValueError("Unsupported built-in harness")
    list(lessons(data["experience"]))


class Store:
    def __init__(self, root, encode, fresh=False):
        self.path = Path(root)/"harness"
        self.path.mkdir(parents=True, exist_ok=True)
        self.file = self.path/"manifest.json"
        self.library = self.path/"EXPERIENCE.md"
        self.encode = encode
        self.error = None
        if self.file.exists() and not fresh:
            self.rows = json.loads(self.file.read_bytes())
        else:
            self.rows = [entry("base", "gaia", BASE, dict.fromkeys(BASE, 0), {}, "base_persistent")]
            atomic_write(self.library, b"# EXPERIENCE\n")
            self.save()
        self.history = list(lessons(self.library.read_text("utf-8")))
        if self.rows[0]["diff"] != BASE:
            raise ValueError("Unexpected base harness")
        for p in self.active:
            if not positive(p["evidence_contrast"]) or self.costs(p["diff"]) != p["costs"]:
                raise ValueError("Invalid wake patch")
        if self.status()["wake_tokens"] > CAP:
            raise ValueError("Wake budget exceeded")

    def restore(self, data):
        check_archive(data)
        if self.history or len(self.rows) != 1:
            raise ValueError("Expected a fresh harness")
        self.rows = [data["base"]]
        atomic_write(self.library, data["experience"].encode())
        self.history = list(lessons(data["experience"]))
        self.save()

    def save(self):
        # Human-readable component projections. Only the manifest is authoritative.
        for key in COMPONENTS:
            entries = [dict(version_id=p["version_id"], status=p["status"], value=p["diff"][key],
                            lifecycle=p["lifecycle"], token_cost=p["costs"][key],
                            source_task_id=p["source_task_id"], created_at=p["created_at"],
                            evidence_contrast=p["evidence_contrast"])
                       for p in self.rows if key in p["diff"]]
            atomic_write(self.path/(key+".json"), json.dumps(entries, indent=2).encode())
        atomic_write(self.file, json.dumps(self.rows, indent=2, sort_keys=True).encode())

    @property
    def active(self):
        return [p for p in self.rows[1:] if p["status"] in ("active", "handed_off")]

    def status(self):
        rows = self.active
        counts = Counter(dict.fromkeys(BASE, 0))
        for p in rows:
            counts.update(p["costs"])
        return dict(version_id=rows[-1]["version_id"] if rows else "base",
                    error=self.error, components=dict(counts), wake_tokens=sum(counts.values()),
                    wake_temporary=len(rows), base_persistent=1, lessons=len(self.history),
                    pending=[dict(version_id=p["version_id"], status=p["status"],
                                  tool=p["tool"], rule=p["rule"]) for p in rows],
                    last_retirement=next((p["retirement"] for p in reversed(self.rows)
                                          if "retirement" in p), {}))

    def costs(self, diff):
        if not diff or set(diff)-set(BASE):
            raise ValueError("Unknown harness component")
        costs = {}
        for key, value in diff.items():
            if not isinstance(value, str) or not value or len(value) > 2048 or "<|" in value:
                raise ValueError("Invalid patch")
            if key in ("scripts", "plugins"):
                sandbox.validate(value)
                costs[key] = 0
            else:
                costs[key] = len(self.encode("\n"+value))
        return costs

    def prepare(self, diff):
        costs = self.costs(diff)
        if sum(costs.values()) + self.status()["wake_tokens"] > CAP or len(self.active) >= 16:
            raise ValueError("Wake budget exceeded")
        return costs

    def commit(self, task, tool, rule, diff, contrast):
        if not positive(contrast):
            raise ValueError("Observed improvement required")
        patch = entry(uuid4().hex, task, diff, self.prepare(diff), contrast, "wake_temporary")
        patch.update(tool=tool, rule=rule)
        with self.library.open("a", encoding="utf-8") as f:
            f.write("- "+json.dumps(patch, sort_keys=True)+"\n")
        self.history.append(patch.copy())
        self.rows.append(patch)
        self.save()
        return patch

    def rollback(self, version="base"):
        active = self.active
        ids = ["base"] + [p["version_id"] for p in active]
        if version not in ids:
            raise ValueError("Unknown or obsolete harness version")
        for p in active[ids.index(version):]:
            p["status"] = "rolled_back"
        self.save()
        return self.status()
