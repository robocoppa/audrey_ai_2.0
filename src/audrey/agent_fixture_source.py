"""Locate small, literal inputs to one unittest fixture without loading the test module."""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from itertools import pairwise

_MAX_INPUTS = 64
_PROTECTED = re.compile(r"assert|expect|oracle|golden|mock|helper|^test|_tests?$", re.I)


def literal_allowed(value: object) -> bool:
    """Bound both the original and proposed replacement to a simple scalar."""
    return (
        (type(value) is int and 0 <= value <= 2**31 - 1)
        or (isinstance(value, str) and 1 <= len(value) <= 256 and value.isprintable())
    )


def setup_inputs(
    source: str, class_name: str, *, product_modules: set[str] | None = None,
    test_method: str | None = None, failure_line: int | None = None,
) -> list[dict]:
    """Return replaceable literal spans in Unicode offsets, or no candidates on uncertainty."""
    from audrey.agent_code_snapshots import MAX_CODE_SNAPSHOT_FILE_BYTES, MAX_CODE_SNAPSHOT_FILES

    if (not isinstance(source, str) or len(source) > MAX_CODE_SNAPSHOT_FILE_BYTES
            or not isinstance(class_name, str) or len(class_name) > 128 or not class_name.isidentifier()):
        return []
    if test_method is not None or failure_line is not None:
        if (not product_modules or not isinstance(test_method, str) or len(test_method) > 128
                or not test_method.isidentifier() or not test_method.startswith("test")
                or type(failure_line) is not int or not 1 <= failure_line <= len(source)):
            return []
    modules = None
    if product_modules is not None:
        # Each file can appear under the three worker import roots and a package-relative name.
        if (not isinstance(product_modules, set) or not 1 <= len(product_modules) <= 4 * MAX_CODE_SNAPSHOT_FILES
                or any(not isinstance(m, str) or len(m) > 512 for m in product_modules)):
            return []
        modules = sorted(product_modules)
    try:
        if len(source.encode()) > MAX_CODE_SNAPSHOT_FILE_BYTES:
            return []
        # Isolate the parser from the service. No user paths, imports or execution.
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-W", "ignore", __file__],
            input=json.dumps([source, class_name, modules, test_method, failure_line]).encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, cwd="/", env={}, timeout=4, check=True,
        )
        inputs = json.loads(result.stdout)
        if not isinstance(inputs, list) or len(inputs) > _MAX_INPUTS:
            return []
        previous = 0
        for item in inputs:
            if (not isinstance(item, dict) or item.keys() != {"start", "end", "line", "value", "argument"}
                    or any(type(item[key]) is not int for key in ("start", "end", "line"))
                    or not previous <= item["start"] < item["end"] <= len(source)
                    or not 1 <= item["line"] <= len(source) or not literal_allowed(item["value"])):
                return []
            arg = item["argument"]
            if arg is not None and (
                not isinstance(arg, dict) or arg.keys() != {"module", "name", "position"}
                or not isinstance(arg["module"], str) or len(arg["module"]) > 512
                or (modules is not None and arg["module"] not in modules)
                or not isinstance(arg["name"], str) or not arg["name"].isidentifier() or len(arg["name"]) > 128
                or type(arg["position"]) is not int or not 1 <= arg["position"] <= _MAX_INPUTS
            ):
                return []
            previous = item["end"]
        return inputs
    except (OSError, subprocess.SubprocessError, ValueError, RecursionError):
        return []


def _imports(tree: ast.Module, class_name: str) -> dict[str, tuple[str, str]]:
    """Resolve only explicit module imports with one unshadowed binding."""
    imports = {}
    ambiguous = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    raise ValueError
                name = alias.asname or alias.name.split(".")[0]
                if node not in tree.body or name in imports:
                    ambiguous.add(name)
                elif isinstance(node, ast.ImportFrom) and node.level <= 1 and node.module:
                    imports[name] = ("." * node.level + node.module, alias.name)
                elif isinstance(node, ast.Import) and (alias.asname or "." not in alias.name):
                    imports[name] = (alias.name, "")
                else:
                    ambiguous.add(name)
        elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            ambiguous.add(node.id)
        elif isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
            if isinstance(node.value, ast.Name):
                ambiguous.add(node.value.id)
        elif isinstance(node, ast.ExceptHandler | ast.MatchAs | ast.MatchStar) and node.name:
            ambiguous.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            ambiguous.add(node.rest)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            if not (isinstance(node, ast.ClassDef) and node.name == class_name):
                ambiguous.add(node.name)
        elif isinstance(node, ast.Global | ast.Nonlocal):
            ambiguous.update(node.names)
    if class_name in ambiguous or class_name in imports:
        raise ValueError
    return {name: target for name, target in imports.items() if name not in ambiguous}


def _resolve(expr: ast.expr, imports: dict[str, tuple[str, str]]) -> tuple[str, str]:
    if isinstance(expr, ast.Name):
        module, symbol = imports[expr.id]
        if symbol and expr.id != "self":
            return module, symbol
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
        module, symbol = imports[expr.value.id]
        if not symbol and expr.value.id != "self":
            return module, expr.attr
    raise ValueError


def _product(call: ast.Call, imports: dict, modules: list[str] | None) -> tuple[str, str]:
    module, symbol = _resolve(call.func, imports)
    if ((modules is not None and module not in modules)
            or module.lstrip(".").split(".")[0] in sys.stdlib_module_names or symbol.startswith("_")
            or any(_PROTECTED.search(part) for part in [*module.split("."), symbol])):
        raise ValueError
    return module, symbol


def _member(expr: ast.expr, owner: str) -> str:
    if (isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name)
            and expr.value.id == owner and not expr.attr.startswith("_")):
        return expr.attr
    return ""


def _constant_args(args: list[ast.expr]) -> bool:
    return all(isinstance(n, ast.Constant | ast.Tuple | ast.Load) for arg in args for n in ast.walk(arg))


def _action(node: ast.stmt, owner: str) -> bool:
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
        return False
    call = node.value
    method = _member(call.func, owner)
    return bool(method and not _PROTECTED.search(method) and not call.keywords and _constant_args(call.args))


def _observes(node: ast.stmt, owner: str) -> bool:
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
        return False
    call = node.value
    arity = {"assertEqual": 2, "assertTrue": 1, "assertFalse": 1, "assertIsNone": 1, "assertIsNotNone": 1}
    if call.keywords or arity.get(_member(call.func, "self")) != len(call.args):
        return False
    actual = call.args[0]
    if isinstance(actual, ast.Call) and not actual.args and not actual.keywords:
        actual = actual.func
    return bool(_member(actual, owner) and _constant_args(call.args[1:]))


def _failed_scenario(body: list[ast.stmt], owner: str, line: int) -> bool:
    """Match a failing assertRaises around one action, or a state assertion after acting."""
    if not body or any(a.end_lineno >= b.lineno for a, b in pairwise(body)):
        return False
    first, *checks = body
    if not all(_observes(n, owner) for n in checks):
        return False
    if isinstance(first, ast.With) and len(first.items) == len(first.body) == 1:
        context = first.items[0]
        call = context.context_expr
        return (line == first.lineno and context.optional_vars is None and isinstance(call, ast.Call)
                and _member(call.func, "self") == "assertRaises" and not call.keywords
                and len(call.args) == 1 and isinstance(call.args[0], ast.Name)
                and _action(first.body[0], owner))
    return _action(first, owner) and any(n.lineno == line for n in checks)


def _inline_fixture(
    body: list[ast.stmt], imports: dict, modules: list[str], line: int,
) -> list[tuple[str, str, ast.expr]]:
    # Only the initial construction of the object exercised by the failed
    # assertion. Never expose the action, expected result or subsequent calls.
    if not body or not isinstance(body[0], ast.Assign) or len(body[0].targets) != 1:
        return []
    var, call = body[0].targets[0], body[0].value
    if (not isinstance(var, ast.Name) or var.id == "self" or var.id.startswith("_")
            or _PROTECTED.search(var.id) or not isinstance(call, ast.Call)
            or len(body) < 2 or body[0].end_lineno >= body[1].lineno
            or not _failed_scenario(body[1:], var.id, line)):
        return []
    # Allow a single nested Project factory, e.g. Client(store=make_store([...])).
    if call.keywords:
        if call.args or len(call.keywords) != 1:
            return []
        key = call.keywords[0]
        if not key.arg or key.arg.startswith("_") or _PROTECTED.search(key.arg) or not isinstance(key.value, ast.Call):
            return []
        _product(call, imports, modules)
        call = key.value
    elif len(call.args) == 1 and isinstance(call.args[0], ast.Call):
        _product(call, imports, modules)
        call = call.args[0]
    module, symbol = _product(call, imports, modules)
    return [] if call.keywords else [(module, symbol, value) for value in call.args]


def _fixture(tree: ast.Module, name: str, modules: list[str] | None,
             test_method: str | None, failure_line: int | None) -> list[tuple[str, str, ast.expr]]:
    imports = _imports(tree, name)
    cls, = (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == name)
    if (cls not in tree.body or cls.decorator_list or cls.keywords or cls.type_params
            or len(cls.bases) != 1 or _resolve(cls.bases[0], imports) != ("unittest", "TestCase")):
        return []
    members = cls.body[int(ast.get_docstring(cls) is not None):]
    if not all(isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) for n in members):
        return []
    setup, = (n for n in members if n.name == (test_method or "setUp"))
    args = setup.args
    if (not isinstance(setup, ast.FunctionDef) or setup.decorator_list or setup.type_params
            or args.posonlyargs or args.vararg or args.kwonlyargs or args.kwarg or args.defaults
            or len(args.args) != 1 or args.args[0].arg != "self"):
        return []

    body = setup.body[int(ast.get_docstring(setup) is not None):]
    if test_method:
        if not modules or not failure_line:
            return []
        return _inline_fixture(body, imports, modules, failure_line)
    # One straight-line construction. Each preceding local must supply exactly
    # one positional argument. No statement, attribute or callable is editable.
    if not body or not all(isinstance(n, ast.Assign) and len(n.targets) == 1 for n in body):
        return []
    data = {}
    for node in body[:-1]:
        var = node.targets[0]
        if (not isinstance(var, ast.Name) or var.id == "self" or var.id in data
                or _PROTECTED.search(var.id)):
            return []
        data[var.id] = node.value
    target, call = body[-1].targets[0], body[-1].value
    if (not isinstance(target, ast.Attribute) or not isinstance(target.value, ast.Name)
            or target.value.id != "self" or _PROTECTED.search(target.attr)
            or target.attr.startswith("_") or not isinstance(call, ast.Call) or call.keywords):
        return []
    module, symbol = _product(call, imports, modules)
    values = [data.pop(arg.id) if isinstance(arg, ast.Name) else arg for arg in call.args]
    return [] if data else [(module, symbol, value) for value in values]


def _literals(expr: ast.expr, depth: int = 0):
    if isinstance(expr, ast.List | ast.Tuple) and depth < 4:
        for child in expr.elts:
            yield from _literals(child, depth + 1)
    elif isinstance(expr, ast.Constant) and literal_allowed(expr.value):
        yield expr
    else:
        raise ValueError


def _inspect(source: str, name: str, modules: list[str] | None,
             test_method: str | None = None, failure_line: int | None = None) -> list[dict]:
    # AST columns count UTF-8 bytes. Keep original line terminators in offsets.
    starts = [0, *(m.end() for m in re.finditer(r"\r\n?|\n", source))]
    inputs = []
    values = _fixture(ast.parse(source), name, modules, test_method, failure_line)
    for position, (module, symbol, value) in enumerate(values, 1):
        for node in _literals(value):
            if len(inputs) >= _MAX_INPUTS or node.end_lineno != node.lineno:
                return []
            base = starts[node.lineno - 1]
            line = source[base:base + node.end_col_offset].encode()
            start = base + len(line[:node.col_offset].decode())
            end = base + len(line[:node.end_col_offset].decode())
            raw = source[start:end]
            # Require a single plain token, excluding concatenations and escapes.
            if isinstance(node.value, str):
                if raw[0] not in "'\"" or raw != raw[0] + node.value + raw[0]:
                    return []
            elif raw != str(node.value):
                return []
            # Only direct arguments tell us the public input type. A string
            # inside a list, for example, says nothing about scalar calls.
            argument = ({"module": module, "name": symbol, "position": position}
                        if node is value and len(symbol) <= 128 and position <= _MAX_INPUTS else None)
            inputs.append({"start": start, "end": end, "line": node.lineno, "value": node.value,
                           "argument": argument})
    return sorted(inputs, key=lambda item: item["start"])


if __name__ == "__main__":
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (128 * 1024 * 1024,) * 2)
    print(json.dumps(_inspect(*json.load(sys.stdin.buffer))))
