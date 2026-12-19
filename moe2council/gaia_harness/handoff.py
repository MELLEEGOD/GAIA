"""Admission and retirement run on the GPU owner, alongside Phase 8."""
from .store import positive


def reconcile(runtime, traces):
    """A revoked or superseded trace must not keep its wake rule alive."""
    h = runtime.harness
    ids = {t["id"] for t in traces if t["source_type"] == "wake_harness"}
    stale = [p for p in h.active if p["status"] == "handed_off" and p.get("trace_id") not in ids]
    if stale:
        for p in stale:
            p["status"] = "rolled_back"
        h.save()


def retire(runtime, traces):
    h = runtime.harness
    published = {t["id"] for t in traces if t["source_type"] == "wake_harness"
                 and t["consolidation"] == "published"}
    done = [p for p in h.active if p.get("trace_id") in published]
    if not done:
        return
    receipt = dict(retired=[p["version_id"] for p in done],
                   reclaimed_tokens=sum(p["token_cost"] for p in done))
    for p in done:
        p.update(status="retired", retirement=receipt)
    h.save()
    runtime.broadcast("harness", dict(stage="retired", **receipt, wake_tokens=h.status()["wake_tokens"],
                      tool_errors_before=sum(p["evidence_contrast"]["tool_errors_before"] for p in done),
                      tool_errors_after=0))


def rollback(runtime, version):
    h, m = runtime.harness, runtime.memory
    before = h.active
    result = h.rollback(version)
    keep = {p.get("trace_id") for p in h.active}
    for p in before:
        tid = p.get("trace_id")
        if tid and tid not in keep and any(t["id"] == tid for t in m.store.active.values()):
            m.revoke(tid)
    runtime.broadcast("harness", dict(stage="compose", wake_tokens=result["wake_tokens"],
                      tool_errors_before=0, tool_errors_after=0))
    return result


def submit(runtime):
    h, m = runtime.harness, runtime.memory
    queued = []
    h.error = None
    for p in h.active:
        if p["status"] != "active":
            continue
        if not positive(p["evidence_contrast"]) or p not in h.history:
            raise ValueError("Missing verified lesson")
        content = f'{p["tool"]} workflow protocol is {p["rule"]}'
        decision, items = m.scorer.wake(content, p, runtime.control.ring_id, runtime.rings, m.store.active)
        if not items:
            continue
        m.store.admit(decision, items)
        tid, = decision["trace_ids"]
        p.update(status="handed_off", trace_id=tid)
        queued.append(tid)
        h.save()
    if queued:
        m.changed()
        # Re-admitting an identical rule can reuse an already published ring.
        if m.active and m.active == m.version:
            retire(runtime, m.store.selected("tier2_deep_nrem"))
        m.snapshot("admission")
    receipt = h.status()["last_retirement"]
    if queued and not any(p.get("trace_id") in queued and p["status"] == "retired" for p in h.rows):
        receipt = {}
    return dict(queued=queued, retired=[], reclaimed_tokens=0) | receipt
