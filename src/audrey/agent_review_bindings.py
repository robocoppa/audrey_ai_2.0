"""Propose input representations for isolated reviewer trials without importing the delivery."""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from collections import Counter

_LITERALS = {"Tuple": ast.Tuple, "List": ast.List, "Dict": ast.Dict, "Set": ast.Set}
_PROTECTED = re.compile(r"assert|expect|oracle|golden|mock|wanted|(?:^|\.)test|(?:^|\.)check", re.I)
_MAX_CANDIDATES = 5  # One observed setup error per hosted scenario.
_MAX_EDITS = 16


def binding_candidates(source: str, files: dict[str, str], lines: list[int]) -> list[dict]:
    """Offer a trial only for an unambiguous data alias on an observed failing line.

    The inspector returns byte ranges, never replacement code. Every edit just
    removes a non-constructible type wrapper from existing input expressions.
    """
    from audrey.agent_code_snapshots import MAX_CODE_SNAPSHOT_FILE_BYTES, MAX_CODE_SNAPSHOT_FILES
    from audrey.agent_independent_author import MAX_CHALLENGE_BYTES, _surface

    try:
        if (not isinstance(source, str) or len(source.encode()) > MAX_CHALLENGE_BYTES
                or "\r" in source.replace("\r\n", "")
                or not isinstance(files, dict) or not 1 <= len(files) <= MAX_CODE_SNAPSHOT_FILES
                or any(not isinstance(k, str) or len(k) > 200 or not isinstance(v, str)
                       or len(v.encode()) > MAX_CODE_SNAPSHOT_FILE_BYTES for k, v in files.items())
                or not isinstance(lines, list) or not 1 <= len(lines) <= 32
                or any(type(n) is not int or not 1 <= n <= len(source) for n in lines)):
            return []
        modules, _, _ = _surface(files)
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "ignore", __file__],
            input=json.dumps([source, modules, lines]).encode(), stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, cwd="/", env={}, timeout=4, check=True,
        )
        plans = json.loads(result.stdout)
        if not isinstance(plans, list) or len(plans) > _MAX_CANDIDATES:
            return []
        candidates = []
        for line, kind, edits in plans:
            if (type(line) is not int or line not in lines or kind not in _LITERALS
                    or not isinstance(edits, list) or not 1 <= len(edits) <= _MAX_EDITS):
                return []
            rows = source.encode().split(b"\n")
            before = after = ""
            prior = 0
            for edit in edits:
                if not isinstance(edit, list) or any(type(x) is not int for x in edit):
                    return []
                n, start, left, right, end = edit
                if not (prior < n <= len(rows) and 0 <= start < left < right <= end <= len(rows[n - 1])
                        and end - start <= 240):
                    return []
                prior = n
                row = rows[n - 1]
                opening, closing = {"Tuple": "()", "List": "[]"}.get(kind, "{}")
                if (row[left] != ord(opening) or row[right - 1] != ord(closing)
                        or row[right:end].strip() not in (b"", b")")
                        or not all(part.isidentifier() for part in row[start:left].decode()
                                   .strip().removesuffix("(").strip().split("."))):
                    return []
                if n == line:
                    before, after = row[start:end].decode(), row[left:right].decode()
                rows[n - 1] = row[:start] + row[left:right] + row[end:]
            if not before:
                return []
            candidates.append({"line": line, "reason": f"{kind.lower()}_alias", "before": before,
                               "after": after, "source": b"\n".join(rows).decode()})
        return candidates
    except (OSError, subprocess.SubprocessError, TypeError, ValueError, RecursionError):
        return []


def _bindings(tree, method=None):
    """Resolve explicit imports in this scope. A sibling's imports are private to it."""
    counts = Counter()
    imports = {}
    siblings = {stmt for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef) and fn is not method
                for stmt in fn.body if isinstance(stmt, ast.Import | ast.ImportFrom)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            if node in siblings:
                continue
            for alias in node.names:
                if alias.name == "*":
                    raise ValueError
                name = alias.asname or alias.name.split(".")[0]
                counts[name] += 1
                if node in tree.body or (method and node in method.body):
                    if isinstance(node, ast.ImportFrom) and not node.level:
                        imports[name] = (f"{node.module}.{alias.name}", node.lineno, False)
                    elif isinstance(node, ast.Import) and (alias.asname or "." not in alias.name):
                        imports[name] = (alias.name, node.lineno, True)
        elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            counts[node.id] += 1
        elif isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
            if isinstance(node.value, ast.Name):
                counts[node.value.id] += 1
        elif isinstance(node, ast.arg):
            counts[node.arg] += 1
        elif isinstance(node, ast.Global | ast.Nonlocal):
            counts.update(node.names)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            counts[node.rest] += 1
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
                        | ast.ExceptHandler | ast.MatchStar | ast.MatchAs) and node.name:
            counts[node.name] += 1
    return {k: v for k, v in imports.items() if counts[k] == 1}, counts


def _qualified(expr, imports):
    qualified = isinstance(expr, ast.Attribute)
    root = expr.value if qualified else expr
    if not isinstance(root, ast.Name) or root.id not in imports:
        return None
    name, line, module = imports[root.id]
    if qualified != module or line >= expr.lineno:
        return None
    return f"{name}.{expr.attr}" if qualified else name


def _aliases(modules):
    if "typing.py" in modules or "typing/__init__.py" in modules:
        return {}
    result = {}
    for path, text in modules.items():
        module = path[:-3].replace("/", ".").removesuffix(".__init__")
        if "." in path[:-3] or any(piece.startswith("_") for piece in module.split(".")):
            continue
        if module.replace(".", "/") + ".py" in modules and path.endswith("/__init__.py"):
            raise ValueError
        tree = ast.parse(text)
        imports, counts = _bindings(tree)
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target = stmt.targets[0]
            elif isinstance(stmt, ast.AnnAssign):
                target = stmt.target
            elif isinstance(stmt, ast.TypeAlias) and not stmt.type_params:
                target = stmt.name
            else:
                continue
            if (not isinstance(target, ast.Name) or target.id.startswith("_") or counts[target.id] != 1
                    or not isinstance(stmt.value, ast.Subscript)):
                continue
            name = _qualified(stmt.value.value, imports)
            if not name or not name.startswith("typing.") or name[7:] not in _LITERALS:
                continue
            shape = stmt.value.slice
            parts = shape.elts if isinstance(shape, ast.Tuple) else [shape]
            if parts and all(isinstance(part, ast.Name) for part in parts):
                result[f"{module}.{target.id}"] = (name[7:], len(parts))
    return result


def _simple(value):
    if isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.UAdd | ast.USub):
        return isinstance(value.operand, ast.Constant)
    return isinstance(value, ast.Name | ast.Constant)


def _span(call, kind, arity, rows):
    if call.keywords or call.lineno != call.end_lineno or call.end_col_offset - call.col_offset > 240:
        return None
    args = call.args
    if kind == "Tuple" and len(args) == arity >= 2 and all(map(_simple, args)):
        start, end = call.func.end_col_offset, call.end_col_offset
        if rows[call.lineno - 1][start:start + 1] != b"(":
            return None
    elif len(args) == 1 and isinstance(args[0], _LITERALS[kind]):
        value = args[0]
        if isinstance(value, ast.Tuple) and len(value.elts) != arity:
            return None
        items = [*value.keys, *value.values] if isinstance(value, ast.Dict) else value.elts
        if not all(map(_simple, items)):
            return None
        start, end = value.col_offset, value.end_col_offset
    else:
        return None
    return [call.lineno, call.col_offset, start, end, call.end_col_offset]


def _inputs(body, protected):
    # Only simple assignments and direct call arguments. No assertion,
    # condition, exception handler, return expression or nested function.
    for stmt in body:
        if isinstance(stmt, ast.For):
            yield from _inputs(stmt.body, protected)
            continue
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            var = stmt.targets[0]
            if not isinstance(var, ast.Name) or _PROTECTED.search(var.id) or var.id in protected:
                continue
        elif not isinstance(stmt, ast.Expr):
            continue
        call = stmt.value
        if not isinstance(call, ast.Call) or _PROTECTED.search(ast.unparse(call.func)):
            continue
        if isinstance(stmt, ast.Assign):
            yield call
        for arg in [*call.args, *(kw.value for kw in call.keywords)]:
            if isinstance(arg, ast.Call):
                yield arg


def _plans(source, modules, lines):
    tree = ast.parse(source)
    aliases = _aliases(modules)
    rows = source.encode().split(b"\n")
    plans = []
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or fn.decorator_list or not any(
            fn.lineno <= n <= fn.end_lineno for n in lines
        ):
            continue
        helper = not fn.name.startswith("test")
        checks = [node for node in ast.walk(fn) if isinstance(node, ast.Assert)
                  or (isinstance(node, ast.Call) and _PROTECTED.search(ast.unparse(node.func)))]
        if helper and (_PROTECTED.search(fn.name) or checks):
            continue
        protected = {name.id for check in checks for name in ast.walk(check) if isinstance(name, ast.Name)}
        imports, _ = _bindings(tree, fn)
        groups = {}
        for call in _inputs(fn.body, protected):
            symbol = _qualified(call.func, imports)
            if symbol in aliases and (helper or call.lineno in lines):
                if edit := _span(call, *aliases[symbol], rows):
                    groups.setdefault(symbol, []).append(edit)
        for symbol, edits in groups.items():
            observed = {e[0] for e in edits} & set(lines)
            if observed and len(edits) <= _MAX_EDITS and len({e[0] for e in edits}) == len(edits):
                plans.append((min(observed), aliases[symbol][0], edits))
    return plans[:_MAX_CANDIDATES]


if __name__ == "__main__":
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (128 * 1024 * 1024,) * 2)
    print(json.dumps(_plans(*json.load(sys.stdin.buffer))))
