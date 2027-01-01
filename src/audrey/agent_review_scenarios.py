"""Compile independently named checks with an executable, separate setup pass.

The host owns discovery, indentation and phase boundaries. Only the isolated
parser reads the proposed Python as syntax. Only the test worker executes it.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys

_PHASES = ("setup", "action", "checks")
_BUILTINS = set("""
    abs all any bool bytes dict enumerate float frozenset int isinstance iter len list
    max min next range reversed round set sorted str sum tuple type zip
    ValueError TypeError IndexError KeyError RuntimeError LookupError AttributeError
""".split())
_UNARY = {"assertTrue", "assertFalse", "assertIsNone", "assertIsNotNone"}
_BINARY = set("""
    assertEqual assertNotEqual assertAlmostEqual assertNotAlmostEqual assertIs assertIsNot
    assertIn assertNotIn assertIsInstance assertNotIsInstance assertGreater assertGreaterEqual
    assertLess assertLessEqual assertCountEqual assertListEqual assertTupleEqual assertDictEqual
    assertSetEqual assertSequenceEqual assertRegex assertNotRegex
""".split())


def compile_scenarios(body: dict, files: dict[str, str], ids: list[str]) -> tuple[str, str, dict]:
    """Return the full suite, the setup-only suite and inclusive full-suite line ranges."""
    from audrey.agent_independent_author import (
        MAX_CHALLENGE_BYTES,
        ChallengeRejectedError,
        _surface,
        parse_challenge,
    )

    if (not isinstance(body, dict) or not isinstance(ids, list) or not 2 <= len(ids) <= 5
            or any(not isinstance(i, str) or len(i) > 40 or i == "launch"
                   or not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", i) for i in ids)
            or len(set(ids)) != len(ids) or set(body) - {"launch"} != set(ids)):
        raise ValueError("envelope")
    modules, _, targets = _surface(files)
    if bool(targets) != ("launch" in body):
        raise ValueError("launch")
    lines = ["import unittest", "", "class IndependentChecks(unittest.TestCase):"]
    setup = lines.copy()
    ranges = {}
    for i, case in enumerate(ids):
        if not isinstance(body[case], dict) or body[case].keys() != set(_PHASES):
            raise ValueError("envelope")
        header = ([""] if i else []) + [f"    def test_{case}(self):"]
        lines.extend(header)
        setup.extend(header)
        ranges[case] = {}
        for phase in _PHASES:
            block = body[case][phase]
            if (not isinstance(block, list) or not block or any(
                not isinstance(line, str) or not line.strip() or line[0].isspace()
                or line.splitlines() != [line] for line in block
            )):
                raise ValueError(phase)
            first = len(lines) + 1
            lines.extend("        " + line for line in block)
            if phase == "setup":
                setup.extend(lines[first - 1:])
            else:
                setup.extend([""] * len(block))
            ranges[case][phase] = [first, len(lines)]
    module = {"source": "\n".join(lines) + "\n"}
    if targets:
        module["launch"] = body["launch"]
    try:
        if len(module["source"].encode()) > MAX_CHALLENGE_BYTES:
            raise ValueError("size")
        payload = [[body[case] for case in ids], list(modules)]
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "ignore", __file__],
            input=json.dumps(payload).encode(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd="/", env={}, timeout=4, check=True,
        )
        reason = result.stdout.decode().strip()
        if reason != "ok":
            raise ValueError(reason if reason in (*_PHASES, "duplicate") else "source")
        full = parse_challenge(json.dumps(module), files=files)
    except ChallengeRejectedError as error:
        raise ValueError(error.reason if error.reason in ("size", "launch") else "source") from None
    except (OSError, subprocess.SubprocessError, UnicodeError, RecursionError):
        raise ValueError("source") from None
    return full, "\n".join(setup) + "\n", ranges


def _root(expr):
    while isinstance(expr, ast.Attribute):
        expr = expr.value
    return expr.id if isinstance(expr, ast.Name) else None


def _names(expr):
    return {node.id for node in ast.walk(expr) if isinstance(node, ast.Name)}


def _import(stmt, modules, names):
    if getattr(stmt, "level", 0):
        raise ValueError
    for alias in stmt.names:
        module = stmt.module if isinstance(stmt, ast.ImportFrom) else alias.name
        bound = alias.asname or alias.name.split(".")[0]
        if (module not in modules or alias.name == "*" or alias.name.startswith("_")
                or bound.startswith("_") or bound in names | {"self", "print"}):
            raise ValueError
        names.add(bound)


def _expression(expr, products, locals_):
    """Reject hidden control flow and non-product calls. Never evaluate a model expression."""
    for node in ast.walk(expr):
        if ((isinstance(node, ast.Name) and node.id not in products | locals_ | _BUILTINS)
                or (isinstance(node, ast.Attribute) and node.attr.startswith("_"))
                or (isinstance(node, ast.Call) and _root(node.func) not in products
                and not (isinstance(node.func, ast.Name) and node.func.id in _BUILTINS))
                or isinstance(node, ast.Starred | ast.NamedExpr | ast.Lambda | ast.IfExp | ast.BoolOp
                              | ast.comprehension | ast.Yield | ast.YieldFrom | ast.Await)):
            raise ValueError
        if isinstance(node, ast.Compare) and any(
            ast.dump(node.left) == ast.dump(other) for other in node.comparators
        ):
            raise ValueError


def _assertion(expr, phase, products, locals_, observed):
    if not isinstance(expr.func, ast.Attribute) or not isinstance(expr.func.value, ast.Name) or expr.keywords:
        raise ValueError
    for arg in expr.args:
        _expression(arg, products, locals_)
    method = expr.func.attr
    if phase == "action":
        if method != "assertRaises" or len(expr.args) < 2 or _root(expr.args[1]) not in products:
            raise ValueError
        return _names(expr) & locals_
    arity = 1 if method in _UNARY else 2 if method in _BINARY else 0
    if (not arity or len(expr.args) not in (arity, arity + 1)
            or (arity == 2 and ast.dump(expr.args[0]) == ast.dump(expr.args[1]))):
        raise ValueError
    names = set().union(*(_names(arg) for arg in expr.args[:arity]))
    if not names & (observed if phase == "checks" else locals_):
        raise ValueError
    return set()


def _inspect_case(case, modules, seen):
    imports, locals_, products, observed = set(), set(), set(), set()
    signature, rename, fixed = [], {}, set()
    for phase in _PHASES:
        evidence = False
        try:
            for line in case[phase]:
                stmt, = ast.parse(line).body
                if phase == "setup" and isinstance(stmt, ast.Import | ast.ImportFrom):
                    _import(stmt, modules, imports)
                    if imports & locals_:
                        raise ValueError
                    products.update(imports)
                    signature.append(stmt)
                    continue
                if not isinstance(stmt, ast.Expr | ast.Assign):
                    raise ValueError
                expr = stmt.value
                if isinstance(expr, ast.Call) and _root(expr.func) == "print":
                    if not isinstance(stmt, ast.Expr) or not isinstance(expr.func, ast.Name) or expr.keywords:
                        raise ValueError
                    for arg in expr.args:
                        _expression(arg, products, locals_)
                    continue
                signature.append(stmt)
                if isinstance(expr, ast.Call) and _root(expr.func) == "self":
                    if not isinstance(stmt, ast.Expr):
                        raise ValueError
                    observed.update(_assertion(expr, phase, products, locals_, observed) - fixed)
                    evidence = True
                    continue
                _expression(expr, products, locals_)
                public = isinstance(expr, ast.Call) and _root(expr.func) in products
                if (phase == "checks" or (phase == "action" and not public)
                        or (isinstance(stmt, ast.Expr) and not public)):
                    raise ValueError
                if phase == "action":
                    observed.update((_names(expr) & locals_) - fixed)
                    evidence = True
                if isinstance(stmt, ast.Assign):
                    target, = stmt.targets
                    if (not isinstance(target, ast.Name) or target.id.startswith("_")
                            or target.id in locals_ | imports | _BUILTINS | {"self", "print"}):
                        raise ValueError
                    rename[target.id] = f"_v{len(rename)}"
                    locals_.add(target.id)
                    # Rechecking a literal argument cannot show what a public call did.
                    if isinstance(expr, ast.Constant) or (
                        isinstance(expr, ast.Tuple) and all(isinstance(el, ast.Constant) for el in expr.elts)
                    ):
                        fixed.add(target.id)
                    if public:
                        products.add(target.id)
                    if phase == "action":
                        observed.add(target.id)
            if not evidence or not imports:
                raise ValueError
        except (SyntaxError, ValueError):
            return phase
    # Cosmetic local names, trace output and whitespace do not create a new scenario.
    for stmt in signature:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and node.id in rename:
                node.id = rename[node.id]
    key = tuple(map(ast.dump, signature))
    if key in seen:
        return "duplicate"
    seen.add(key)
    return "ok"


if __name__ == "__main__":
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (128 * 1024 * 1024,) * 2)
    cases, paths = json.load(sys.stdin.buffer)
    modules = {path[:-3].replace("/", ".").removesuffix(".__init__") for path in paths}
    seen = set()
    for case in cases:
        result = _inspect_case(case, modules, seen)
        if result != "ok":
            break
    print(result)
