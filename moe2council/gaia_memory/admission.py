"""Bounded CPU-only turn scoring. No torch, tokenizer, or disk operations."""
from collections import Counter, deque
import math
import re
from time import perf_counter

FAST, DEEP, EPHEMERAL = "tier1_fast_nrem", "tier2_deep_nrem", "ephemeral"
PREFIX = re.compile(r"^(?:remember (?:that )?|actually[,: ]+|correction[,: ]+|update[,: ]+)+", re.I)
FACT = re.compile(r"(.{1,120}?) (reports to|is|uses|means|prefers?|=) (.{1,240})$", re.I)
CLAUSES = re.compile(r"(?<=[.!?;])\s+|\n+")
NEW_VALUE = re.compile(r"(?i)^now |,\s*not .*$")
SPEC = re.compile(r"(?i)\b(architecture|schema|protocol|configuration|workaround|fixed by|retry succeeded)\b|def \w+\(")
QUESTION = re.compile(r"(?i)^(?:why|where|what|how|who|can|does|if|when|write|tell|please|return|say|which|is|do)\b")
LOOKUPS = (
    (re.compile(r"(?i)who does (.{1,120}) report to\??"), "reports to"),
    (re.compile(r"(?i)what is (.{1,120}?)\??"), "is"),
    (re.compile(r"(?i)what (?:does|do) (.{1,120}) prefer\??"), "prefers"),
    (re.compile(r"(?i)what does (.{1,120}) use\??"), "uses"),
)
WORDS = re.compile(r"\w+")
CORRECTION = re.compile(r"(?i)^(correction|actually|update)\b")


def facts(text):
    result = {}
    for raw in CLAUSES.split(text, maxsplit=12):
        clause = PREFIX.sub("", " ".join(raw.split())).rstrip(".;!")
        if not clause or "?" in clause or QUESTION.match(clause):
            continue
        m = FACT.fullmatch(clause)
        if m:
            subject, predicate, value = m.groups()
            predicate = {"prefer": "prefers", "=": "is", "means": "is"}.get(predicate.lower(), predicate.lower())
            value = NEW_VALUE.sub("", value).strip()
            if not value or subject.lower() in ("this", "that", "it", "there", "today", "everything"):
                continue
        elif SPEC.search(clause) or PREFIX.match(raw):
            subject, _, value = clause.partition(" ")
            predicate = "text"
            if not value:
                continue
        else:
            continue
        key = fingerprint(subject, predicate, value)
        result[key] = dict(subject=subject, predicate=predicate, value=value, content=raw.strip(), key=key)
    return list(result.values())


def fingerprint(subject, predicate, value):
    entity = subject.casefold().removeprefix("the ")
    if predicate == "text":
        return "text " + entity + " " + value.casefold()
    return predicate + " " + entity


def cacheable(text):
    # Never replay a memory write or correction.
    return len(text) <= 2048 and not PREFIX.match(text) and not facts(text)


class Admission:
    def __init__(self):
        self.momentum = {}
        self.recent = deque(maxlen=64)
        self.history = deque(maxlen=16)
        self.counts = Counter({EPHEMERAL: 0, FAST: 0, DEEP: 0})
        self.sessions = {}

    def wake(self, content, patch, ring, rings, active):
        from ..gaia_harness.store import positive
        if not positive(patch["evidence_contrast"]):
            raise ValueError("Unverified wake rule")
        decision, items = self.score(content, "wake-"+patch["version_id"], ring, rings, 1., active)
        if (len(items) != 1 or decision["tier"] != DEEP or items[0]["value"] != patch["rule"]
                or (items[0]["key"] in active and active[items[0]["key"]]["source_type"] != "wake_harness")):
            return decision, []
        decision.update(source_type="wake_harness")
        decision["salience"].update(evidence=patch["evidence_contrast"])
        return decision, items

    def score(self, text, session, ring, rings, probability, active, docs=()):
        start = perf_counter()
        # Only the boundary prediction is projected during production prefill.
        nll = min(6., -math.log(max(probability, 1e-12)))
        momentum = .75*self.momentum.get(session, 0.) + .25*nll
        self.momentum[session] = momentum
        sample = text[:2048]
        # Bound both the history footprint and pairwise similarity work.
        terms = set(WORDS.findall(sample[:256].casefold())[:48])
        overlaps = ((len(terms & t), len(terms)+len(t)) for t in self.history)
        novelty = 1.-max((n/max(total-n, 1) for n, total in overlaps), default=0.)
        self.history.append(terms)
        items = facts(sample) if len(text) <= 2048 and "<|" not in text else []
        # A retrieval can raise an existing trace's tier. A question is never
        # stored as a new assertion, nor is the model's answer used as a label.
        if not items:
            for pattern, predicate in LOOKUPS:
                match = pattern.fullmatch(sample.strip())
                if match:
                    hit = active.get(fingerprint(match[1], predicate, ""))
                    if hit:
                        items = [hit]
                    break
        conflicts, repeats = [], []
        for fact in items:
            old = active.get(fact["key"])
            if old:
                (repeats if old["value"].casefold() == fact["value"].casefold() else conflicts).append(old)
        sources = {ring, *docs}
        for k in sources:
            self.sessions.setdefault(k, set()).add(session)
        reuse = max([len(self.sessions[k])-1 for k in sources]+[0])
        cross = any(session not in row["sessions"] for row in repeats)
        gravity = min(1., sum(e.weight for node in rings.values() for k, e in node.outgoing.items()
                              if k in sources))
        correction = bool(conflicts or CORRECTION.match(sample))
        content = .48 if items else 0.
        if len(items) > 1 or (items and SPEC.search(sample)) or correction:
            content += .32
        score = (content + .12*novelty + .08*(nll+momentum)/12 + .1*gravity
                 + .05*min(2, reuse) + .35*cross)
        tier = EPHEMERAL
        if items and (len(repeats) < len(items) or cross):
            tier = DEEP if score >= .8 or correction or len(items) > 1 else FAST
        decision = dict(session_id=session, ring_id=ring, tier=tier,
                        score=round(score, 5), salience=dict(prefill_nll=nll, momentum=momentum,
                        novelty=novelty, content=content, cross_session=cross, reuse=reuse,
                        gravity=gravity, contradictions=len(conflicts)),
                        score_ms=(perf_counter()-start)*1000)
        self.counts[tier] += 1
        self.recent.append(decision)
        return decision, items

