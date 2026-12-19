"""Capability-free expression DSL. Never compile or eval generated source."""
import ast
import json
from pathlib import Path
import subprocess
import sys

RULES = {
    "identity": lambda s: s,
    "relative_path": lambda s: s.removeprefix("./").removeprefix(".\\"),
    "numeric_ops": lambda s: s.replace("×", "*").replace("÷", "/").replace("−", "-"),
}


def validate(source):
    if not isinstance(source, str) or len(source) > 128:
        raise ValueError("Invalid harness expression")
    try:
        node = ast.parse(source, mode="eval").body
    except SyntaxError as exc:
        raise ValueError("Invalid harness expression") from exc
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in RULES and not node.keywords and len(node.args) == 1
            and isinstance(node.args[0], ast.Name) and node.args[0].id == "value"):
        raise ValueError("Only an approved transform of value is allowed")
    return node.func.id


def run(source, value, workspace):
    validate(source)
    if not workspace or not isinstance(value, str) or len(value) > 4096:
        raise ValueError("Expected workspace and bounded string")
    result = subprocess.run([sys.executable, "-I", "-S", str(Path(__file__).resolve())],
                            cwd=Path(workspace).resolve(strict=True), timeout=2, check=True,
                            input=json.dumps([source, value]), capture_output=True, text=True)
    return json.loads(result.stdout)


if __name__ == "__main__":
    expression, value = json.load(sys.stdin)
    print(json.dumps(RULES[validate(expression)](value)))
