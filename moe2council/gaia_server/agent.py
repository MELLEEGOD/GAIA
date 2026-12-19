"""Fixed local tools. Run untrusted work in a time-bounded isolated interpreter."""
import ast
import json
import math
import operator
import os
from pathlib import Path
import stat
import subprocess
import sys
from time import perf_counter


def tool(name, description, *keys):
    params = dict(type="object", properties={k: dict(type="string") for k in keys},
                  required=list(keys), additionalProperties=False)
    return dict(type="function", function=dict(name=name, description=description, parameters=params))


TOOLS = [
    tool("calc_python", "Calculate a Python arithmetic expression with numeric literals.", "expression"),
    tool("read_file", "Read the start of a UTF-8 file by workspace-relative path.", "path"),
    tool("search_files", "Find workspace filenames and text containing a literal query.", "query"),
    tool("gaia_inspect_memory", "List active rings, backlinks and distilled adapters."),
]
SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
       ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def calculate(expression):
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            value = OPS[type(node.op)](visit(node.operand))
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(b) > 1024:
                raise ValueError("Exponent too large")
            value = OPS[type(node.op)](a, b)
        else:
            raise ValueError("Only arithmetic is allowed")
        if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e300:
            raise ValueError("Out of range")
        return value

    if len(expression) > 512:
        raise ValueError("Expression too long")
    return visit(ast.parse(expression.strip(), mode="eval").body)


def inside(root, relative):
    parts = relative.replace("\\", "/").split("/")
    if any(not part or part in (".", "..") or ":" in part or "\0" in part
           or part.endswith((" ", ".")) or Path(part).is_reserved() for part in parts):
        raise ValueError("Expected a relative workspace path")
    path = root
    for part in parts:
        path /= part
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("Links are disabled")
    resolved = Path(os.path.realpath(path, strict=True))
    if not resolved.is_relative_to(root):
        raise ValueError("Outside workspace")
    return resolved


def read(root, relative):
    return read_bytes(root, relative, 4096).decode("utf-8", errors="replace")


def read_bytes(root, relative, limit):
    path = inside(root, relative)
    if not path.is_file():
        raise ValueError("Expected a regular file")
    with path.open("rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Expected an unlinked regular file")
        # Check the actual handle before reading, even if a directory was swapped.
        if os.name == "nt":
            import ctypes
            import msvcrt
            buf = ctypes.create_unicode_buffer(32768)
            handle = ctypes.c_void_p(msvcrt.get_osfhandle(f.fileno()))
            n = ctypes.windll.kernel32.GetFinalPathNameByHandleW(handle, buf, len(buf), 0)
            if not 0 < n < len(buf) or Path(buf.value.removeprefix("\\\\?\\")) != path:
                raise ValueError("File changed")
        elif Path(f"/proc/self/fd/{f.fileno()}").resolve(strict=True) != path:
            raise ValueError("File changed")
        return f.read(limit)


def search(root, query):
    if not query.strip():
        raise ValueError("Empty query")
    pending, results, scanned = [root], [], 0
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                scanned += 1
                if scanned > 512 or len(results) >= 12:
                    return results
                relative = str(Path(entry.path).relative_to(root))
                try:
                    path = inside(root, relative)
                    if path.is_dir():
                        pending.append(path)
                    elif path.is_file():
                        text = read(root, relative)
                        line = next((s for s in text.splitlines() if query in s), None)
                        if query in relative or line is not None:
                            results.append([relative, (line or "")[:160]])
                except (OSError, ValueError):
                    continue
    return results


def worker(name, args, workspace, memory):
    if name == "calc_python":
        return calculate(args["expression"])
    if name == "gaia_inspect_memory":
        return memory
    if not workspace:
        raise ValueError("File access requires --workspace-root")
    root = Path(workspace)
    if name == "read_file":
        return read(root, args["path"])
    if name == "search_files":
        return search(root, args["query"])
    raise ValueError("Unknown tool")


def execute(name, args, workspace, state):
    from ..structured_output import conforms

    if not isinstance(name, str) or name not in SCHEMAS:
        return json.dumps(dict(error="Tool not allowed"))
    if not isinstance(args, dict) or not conforms(args, SCHEMAS[name]):
        return json.dumps(dict(error="Invalid tool arguments"))
    memory = {k: state.get(k) for k in ("ring_id", "nodes", "adapters")} if name == "gaia_inspect_memory" else None
    try:
        result = subprocess.run([sys.executable, "-I", "-S", __file__],
            input=json.dumps([name, args, str(workspace) if workspace else None, memory]),
            capture_output=True, text=True, timeout=3, check=True)
        return result.stdout.strip()
    except subprocess.TimeoutExpired:
        return json.dumps(dict(error="Tool timed out after 3 seconds"))
    except (OSError, subprocess.CalledProcessError):
        return json.dumps(dict(error="Tool failed"))


def run(runtime, generate, messages, plan, steps, workspace, emit, registry, *, observe=None, transform=None, probe=False):
    from ..tool_calls import ToolPlan, strict_json

    usage = {}
    for step in range(steps + 1):
        content = []

        def output(delta):
            if "content" in delta:
                content.append(delta["content"])
            elif "reasoning_content" in delta:
                emit(delta)

        extra, finish, calls = generate(messages, plan, output)
        for key, count in extra["usage"].items():
            usage[key] = usage.get(key, 0) + count
        if finish != "tool_calls":
            emit(dict(content="".join(content)))
            return dict(extra, usage=usage), finish
        if step == steps or len(calls) != 1:
            raise ValueError("Agent step limit exceeded")
        call, = calls
        name = call["function"]["name"]
        args = strict_json(call["function"]["arguments"])
        if transform:
            args = transform(name, args)
        event = dict(step=step+1, tool_name=name, arguments=args)
        if name.startswith("mcp__"):
            event.update(source="mcp", mcp_server=name.split("__", 2)[1])
        runtime.broadcast("tool", dict(event, status="running", elapsed_ms=0, result_preview=""))
        start = perf_counter()
        if "mcp_server" in event:
            if probe:
                raise ValueError("Probes cannot replay external MCP calls")
            result = json.dumps(registry.execute(name, args))
        else:
            result = execute(name, args, workspace, runtime.state)
        if observe:
            observe(name, args, json.loads(result))
        runtime.broadcast("tool", dict(event, status="error" if "error" in json.loads(result) else "complete",
                                       elapsed_ms=round((perf_counter()-start)*1000, 2), result_preview=result[:512]))
        messages.extend([dict(role="assistant", content="".join(content), tool_calls=calls),
                         dict(role="tool", tool_call_id=call["id"], content=result.replace("<", "\\u003c"))])
        plan = ToolPlan(plan.tools, "none" if step+1 == steps else "auto")


if __name__ == "__main__":
    try:
        print(json.dumps(dict(result=worker(*json.load(sys.stdin))), allow_nan=False))
    except (ValueError, ArithmeticError) as exc:
        print(json.dumps(dict(error=str(exc))))
    except Exception:
        print(json.dumps(dict(error="Invalid expression or inaccessible workspace path")))
