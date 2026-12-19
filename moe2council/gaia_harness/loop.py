"""One reference and at most two non-recursive, label-free probes."""
from uuid import uuid4

from .agent import rollout
from .sandbox import RULES as TRANSFORMS
from .store import positive

RULES = {
    "read_file": ("Remove the leading dot slash", "relative_path(value)",
                  "Use read_file with a workspace-relative filename without a leading ./"),
    "calc_python": ("Use ASCII arithmetic operators", "numeric_ops(value)",
                    "Use * for multiplication and / for division with calc_python"),
    "search_files": ("Use a literal search term", None, "Give search_files a short literal query"),
}


def proposals(h, tool, workspace):
    rule, plugin, guidance = RULES.get(tool, ("Check required arguments", None,
                                            "Check the tool schema before calling it"))
    a = dict(tool_guidance=f"{tool}: {rule}.")
    if workspace and plugin:
        a["plugins"] = plugin
    b = dict(guardrails=guidance+".")
    candidates = [dict(tool=tool, rule=rule, diff=a), dict(tool=tool, rule=guidance, diff=b)]
    prior = next((p for p in reversed(h.history) if p["tool"] == tool), None)
    if prior:
        candidates.sort(key=lambda c: c["diff"] != prior["diff"])
    return candidates


def contrast(before, after, tool):
    # A successful read of a different file cannot resolve the failed operation.
    def canonical(args):
        if tool == "read_file" and isinstance(args.get("path"), str):
            return TRANSFORMS["relative_path"](args["path"])
        if tool == "calc_python" and isinstance(args.get("expression"), str):
            return TRANSFORMS["numeric_ops"](args["expression"]).replace(" ", "")
        return args

    targets = [canonical(c["arguments"]) for c in before["calls"]
               if c["tool"] == tool and c["error"] is not None]
    successes = sum(c["tool"] == tool and c["error"] is None and canonical(c["arguments"]) in targets
                    for c in after["calls"])
    return dict(tool_errors_before=before["tool_errors"], tool_errors_after=after["tool_errors"],
                step_delta=after["steps"]-before["steps"], schema_compliant=after["schema_compliant"],
                schema_before=before["schema_compliant"], successful_calls=successes, same_operation=bool(successes),
                resolved=bool(successes and not after["tool_errors"] and after["finish"] == "stop"
                              and after["artifact"].strip()))


def adapt(runtime, generate, messages, plan, steps, workspace, emit, registry, body, evolve):
    k = body.get("k", 1) if body.get("harness_adapt") else 1
    if type(k) is not int or k not in (1, 2):
        raise ValueError("Expected k=1 or 2")
    h = runtime.harness
    args = runtime, generate, messages, plan, steps, workspace, emit, registry, body
    extra, finish, baseline = rollout(*args, h.active, local_only=evolve)
    failed = next((c for c in baseline["calls"] if c["error"] is not None), None)
    if not failed and not body.get("harness_adapt"):
        return extra, finish
    tool = (failed or next(iter(baseline["calls"]), {})).get("tool", "agent")
    candidates = proposals(h, tool, workspace)
    report = extra["harness"] = dict(reference=baseline, proposals=candidates, probes=[], composed_diff={})

    def event(stage, errors):
        runtime.broadcast("harness", dict(stage=stage, tool_errors_before=baseline["tool_errors"],
                          tool_errors_after=errors, wake_tokens=h.status()["wake_tokens"]))

    event("propose", baseline["tool_errors"])
    probability = runtime.prefill_probability
    winners = []
    artifact = baseline["artifact"]
    for candidate in candidates[:k]:
        try:
            h.prepare(candidate["diff"])
            _, _, trace = rollout(*args, h.active+[candidate], probe=True)
        except ValueError as exc:
            report["probes"].append(dict(skipped=str(exc)))
            event("probe", baseline["tool_errors"])
            continue
        finally:
            runtime.prefill_probability = probability
        evidence = contrast(baseline, trace, tool)
        report["probes"].append(dict(trajectory=trace, contrast=evidence))
        event("probe", trace["tool_errors"])
        if positive(evidence):
            winners.append((candidate, evidence, trace["artifact"]))
    if any(p["tool"] == tool for p in h.active):
        winners.clear()
    if winners:
        candidate, evidence, artifact = min(winners, key=lambda pair: pair[1]["step_delta"])
        patch = h.commit(uuid4().hex, tool, candidate["rule"], candidate["diff"], evidence)
        report.update(version_id=patch["version_id"], composed_diff=patch["diff"])
    if failed:
        emit(dict(content=artifact))
        if winners:
            finish = "stop"
    event("compose", 0 if winners else baseline["tool_errors"])
    return extra, finish
