"""Check proposed edits against the saved Python test definitions without importing Project code."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from collections import Counter

_UNAVAILABLE = "Could not check the existing test definitions. Retry with a small, complete edit."
_REASONS = {
    "missing": "This edit would remove or rename an existing test.",
    "invalid": "This edit would leave a previously readable test module with invalid syntax.",
    "duplicate": "This edit would shadow an existing test or test class.",
    "disabled": "This edit would disable a test or remove its last assertion.",
}


def suite_edit_problem(pairs: list[tuple[str, str | None]]) -> str | None:
    """Inspect all changed test modules together outside the application lock."""
    if not pairs:
        return None
    try:
        # The native tool and workspace have already bounded both trees.
        # Keep parser stack exhaustion, source and guest paths out of the server.
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "ignore", __file__],
            input=json.dumps(pairs, ensure_ascii=False).encode(),
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd="/", env={}, timeout=4, check=True,
        )
        if result.stdout == b"ok":
            return None
        return _REASONS.get(result.stdout.decode(), _UNAVAILABLE)
    except (OSError, ValueError, subprocess.SubprocessError):
        return _UNAVAILABLE


def _name(node: ast.expr) -> str:
    if isinstance(node, ast.Call):
        return _name(node.func)
    if isinstance(node, ast.Name):
        return node.id
    return node.attr if isinstance(node, ast.Attribute) else ""


def _disabled(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> bool:
    return any(_name(item) in {"skip", "skipIf", "skipUnless", "expectedFailure"} for item in node.decorator_list)


def _bindings(body: list[ast.stmt]) -> Counter[str]:
    """Count direct name bindings that can hide a class or method from discovery."""
    counts = Counter()
    for stmt in body:
        if isinstance(stmt, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            counts[stmt.name] += 1
        elif isinstance(stmt, ast.Assign | ast.Delete):
            counts.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
        elif isinstance(stmt, ast.AnnAssign) and stmt.value and isinstance(stmt.target, ast.Name):
            counts[stmt.target.id] += 1
    return counts


def _definitions(module: ast.Module) -> dict:
    """Track each qualified test and its checks, including duplicated definitions."""
    cases = {}
    top = _bindings(module.body)
    for item in module.body:
        group = item if isinstance(item, ast.ClassDef) else None
        scope = _bindings(group.body) if group else top
        for method in group.body if group else [item]:
            if not isinstance(method, ast.FunctionDef | ast.AsyncFunctionDef) or not method.name.startswith("test"):
                continue
            key = (group.name if group else "", method.name)
            checks = any(
                isinstance(node, ast.Assert)
                or (isinstance(node, ast.Call) and _name(node.func).startswith(("assert", "fail")))
                for node in ast.walk(method)
            )
            disabled = (_disabled(method) or bool(group and _disabled(group))
                        or any(isinstance(n, ast.Call) and _name(n.func) == "skipTest" for n in ast.walk(method)))
            base = bool(group and any(_name(b) != "object" for b in group.bases))
            cases[key] = (checks, disabled, base, scope[method.name], top[key[0]])
    return cases


def _compare(original: str, candidate: str | None) -> str | None:
    try:
        tree = ast.parse(original)
    except SyntaxError:
        # Existing incomplete modules still need to be repairable. Keep
        # identifiable tests even if the end of the file cannot be parsed.
        names = re.compile(r"(?m)^[ \t]*(?:async[ \t]+)?def[ \t]+(test\w*)[ \t]*\(")
        if Counter(names.findall(original)) - Counter(names.findall(candidate or "")):
            return "missing"
        return None
    before = _definitions(tree)
    if not before:
        return None
    try:
        revised = ast.parse(candidate or "")
    except SyntaxError:
        return "invalid"
    after = _definitions(revised)
    for key, (checked, disabled, base, bindings, classes) in before.items():
        if key not in after:
            return "missing"
        now_checked, now_disabled, now_base, now_bindings, now_classes = after[key]
        if now_bindings > bindings or now_classes > classes:
            return "duplicate"
        if (checked and not now_checked) or (not disabled and now_disabled) or (base and not now_base):
            return "disabled"
    return None


if __name__ == "__main__":
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (128 * 1024 * 1024,) * 2)
    for old, new in json.load(sys.stdin.buffer):
        if reason := _compare(old, new):
            sys.stdout.write(reason)
            break
    else:
        sys.stdout.write("ok")
