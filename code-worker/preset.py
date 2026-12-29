"""Fixed unittest entry point. This file is run only by CPython inside WASI."""

import importlib.util
import json
import re
import sys
import traceback
import unittest
from pathlib import Path
from types import FunctionType
from typing import override

_HIDDEN = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|[\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069]")
_RUN = unittest.TestCase.run.__code__
_CALL_SETUP = unittest.TestCase._callSetUp.__code__


def _text(value, limit):
    clean = _HIDDEN.sub(" ", value[:limit * 4])
    return " ".join(clean.split())[:limit].encode("utf-8", "replace").decode()


def _test_id(test, modules):
    # unittest uses import names for test IDs, including setUpClass errors.
    # Replace our generated names so adding a file won't renumber failures.
    name = test.id()
    holder = re.fullmatch(r"(\w+) \(([^()]+)\)", name)
    if holder:
        name = f"{holder[2]}.{holder[1]}"
    for module, path in modules.items():
        if name == f"unittest.loader._FailedTest.{module}":
            return f"{path}::discovery"
        if name.startswith(module + "."):
            return f"{path}::{name.removeprefix(module + '.')}"
    return name


def _location(err):
    # Select the deepest Project frame, skipping unittest and stdlib helpers.
    path = line = None
    error, tb = err[1:]
    while tb:
        filename = tb.tb_frame.f_code.co_filename
        if filename.startswith("/workspace/") and tb.tb_lineno is not None:
            path, line = filename.removeprefix("/workspace/"), tb.tb_lineno
        tb = tb.tb_next
    if (isinstance(error, SyntaxError) and (error.filename or "").startswith("/workspace/")
            and type(error.lineno) is int):
        path, line = error.filename.removeprefix("/workspace/"), error.lineno
    return path, line


def _in_setup(test, test_id, modules, err):
    """Recognize unittest's own setup call, even when a helper raises deeper down."""
    cls = type(test)
    path = modules.get(cls.__module__)
    setup = vars(cls).get("setUp")
    if (not path or not isinstance(setup, FunctionType) or isinstance(err[1], AssertionError)
            or setup.__code__.co_filename != f"/workspace/{path}"
            or setup.__code__.co_qualname != f"{cls.__qualname__}.setUp"
            or test_id != f"{path}::{cls.__qualname__}.{test._testMethodName}"):
        return False
    # A test method could call setUp or even _callSetUp itself. Require the
    # direct TestCase.run -> _callSetUp -> this class's setUp frame sequence.
    tb = err[2]
    while tb and tb.tb_frame.f_code is not _RUN:
        tb = tb.tb_next
    if not tb or tb.tb_frame.f_locals.get("self") is not test:
        return False
    call = tb.tb_next
    return bool(call and call.tb_frame.f_code is _CALL_SETUP and call.tb_next
                and call.tb_next.tb_frame.f_code is setup.__code__)


class Diagnostics:
    """Record individual failures independently of unittest's console output."""

    def __init__(self):
        self.modules = {}
        self.issues = []
        self.remaining = 16384 - 2  # JSON array brackets

    def record(self, test, kind, err=None):
        if len(self.issues) >= 32 or self.remaining <= 0:
            return
        try:
            test_id = test if isinstance(test, str) else _test_id(test, self.modules)
            path, line = _location(err) if err else (None, None)
            issue = {
                "test_id": _text(test_id, 300) or "Unknown test",
                "kind": kind,
                "exception": (_text(err[0].__name__, 96) or "Exception") if err else "UnexpectedSuccess",
                "message": _text(str(err[1]), 240) if err else "A test marked expectedFailure passed.",
                "path": path, "line": line,
            }
            if kind == "error" and err and _in_setup(test, issue["test_id"], self.modules, err):
                issue["in_setup"] = True
            size = len(json.dumps(issue, separators=(",", ":"), ensure_ascii=False).encode()) + bool(self.issues)
        except BaseException:  # noqa: BLE001 - custom IDs and exception formatters can themselves fail
            return  # Count the missing diagnostic without altering the test outcome.
        if size <= self.remaining:
            self.issues.append(issue)
            self.remaining -= size


def run():
    # Keep diagnostic prints separate from the final machine-readable counts.
    report = sys.stdout
    sys.stdout = sys.stderr
    root = Path("/workspace")
    sys.path.insert(0, str(root))
    suite = unittest.TestSuite()
    diagnostics = Diagnostics()

    class Result(unittest.TextTestResult):
        @override
        def addFailure(self, test, err):
            diagnostics.record(test, "failure", err)
            super().addFailure(test, err)

        @override
        def addError(self, test, err):
            diagnostics.record(test, "error", err)
            super().addError(test, err)

        @override
        def addSubTest(self, test, subtest, err):
            if err is not None:
                kind = "failure" if issubclass(err[0], test.failureException) else "error"
                diagnostics.record(subtest, kind, err)
            super().addSubTest(test, subtest, err)

        @override
        def addUnexpectedSuccess(self, test):
            diagnostics.record(test, "failure")
            super().addUnexpectedSuccess(test)

    import_errors = 0
    for index, name in enumerate(sys.argv[1:]):
        directory = (root / name).parent
        package = []
        parent = directory
        while parent != root and (parent / "__init__.py").is_file():
            package.insert(0, parent.name)
            parent = parent.parent
        # Both packages and simple directories containing tests.py and
        # sibling modules are common in exported libraries.
        for folder in (parent, directory):
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
        module_name = ".".join([*package, f"_suite_{index}"])
        diagnostics.modules[module_name] = name
        try:
            spec = importlib.util.spec_from_file_location(module_name, root / name)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            suite.addTests(unittest.TestLoader().loadTestsFromModule(module))
        except BaseException:  # noqa: BLE001 - even SystemExit in a test module is a discovery error
            diagnostics.record(f"{name}::discovery", "error", sys.exc_info())
            traceback.print_exc()
            import_errors += 1
    result = unittest.TextTestRunner(verbosity=1, resultclass=Result).run(suite)
    failed = len(result.failures) + len(result.unexpectedSuccesses)
    errors = len(result.errors) + import_errors
    skipped = len(result.skipped) + len(result.expectedFailures)
    code = 1 if failed or errors else (5 if result.testsRun <= skipped else 0)
    if import_errors:
        print(f"{import_errors} test module(s) could not be loaded.", file=sys.stderr)
    summary = [result.testsRun, failed, errors, skipped, diagnostics.issues]
    report.buffer.write(json.dumps(summary, ensure_ascii=False, separators=(",", ":")).encode())
    report.flush()
    raise SystemExit(code)


if __name__ == "__main__":
    run()
