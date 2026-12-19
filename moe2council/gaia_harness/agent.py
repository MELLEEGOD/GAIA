"""Run a normal Phase 5C turn with optional scoped guidance and argument checks."""
import subprocess
from time import perf_counter

from ..gaia_server import agent
from ..gaia_server.runtime import STATIC
from . import sandbox
from .store import CAP


def rollout(runtime, generate, messages, plan, steps, workspace, emit, registry, body,
            patches, probe=False, local_only=False):
    start = perf_counter()
    calls, output = [], []
    task = messages[-1]["content"]
    guidance = []
    for patch in patches:
        for key, value in patch["diff"].items():
            if key in ("plugins", "scripts"):
                continue
            if key == "skills" and patch["tool"] not in task:
                continue
            guidance.append(value)
    rows = messages.copy()
    if guidance:
        if rows[0]["role"] == "system":
            rows[0] = dict(rows[0], content=rows[0]["content"]+"\n"+"\n".join(guidance))
        else:
            rows.insert(0, dict(role="system", content="\n".join(guidance)))

    def transform(name, args):
        if workspace and name in ("read_file", "calc_python"):
            field = "path" if name == "read_file" else "expression"
            for patch in patches:
                if name != patch["tool"]:
                    continue
                for key in ("plugins", "scripts"):
                    if key in patch["diff"] and field in args:
                        try:
                            value = sandbox.run(patch["diff"][key], args[field], workspace)
                        except (ValueError, OSError, subprocess.SubprocessError) as exc:
                            if probe:
                                raise ValueError("Sandbox check failed") from exc
                            return args
                        args = dict(args, **{field: value})
        return args

    def observe(name, args, result):
        calls.append(dict(tool=name, arguments=args, error=result.get("error"),
                          schema_compliant=result.get("error") != "Invalid tool arguments"))

    def capture(delta):
        if "content" in delta:
            output.append(delta["content"])
        # Once a tool fails, hold its final answer until composition chooses an artifact.
        if not probe and not ("content" in delta and any(c["error"] is not None for c in calls)):
            emit(delta)

    def guarded(rows, selection, send):
        if probe or guidance:
            tok = runtime.model.tokenizer
            def size(context):
                ids = tok.apply_chat_template(context, tools=selection.tools if selection.active else None,
                    enable_thinking=body.get("enable_thinking", False), add_generation_prompt=True)
                return len(ids)+body.get("max_completion_tokens", body.get("max_tokens", 512))

            original = messages + rows[len(messages)+(messages[0]["role"] != "system"):]
            base, patched = size(original), size(rows)
            if probe and ((patched > STATIC) != runtime.paged or patched-base > CAP):
                raise ValueError("Probe exceeds wake budget or would switch decoder layout")
            if not probe and ((base > STATIC) != (patched > STATIC) or patched-base > CAP):
                rows = original
        return generate(rows, selection, send)

    extra, finish = agent.run(runtime, guarded, rows, plan, steps, workspace, capture, registry,
                              observe=observe, transform=transform, probe=probe or local_only)
    trace = dict(calls=calls, tool_errors=sum(c["error"] is not None for c in calls),
                 steps=len(calls), latency_ms=round((perf_counter()-start)*1000, 2),
                 artifact="".join(output), finish=finish,
                 schema_compliant=all(c["schema_compliant"] for c in calls))
    return extra, finish, trace
