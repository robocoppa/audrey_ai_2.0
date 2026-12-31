"""Run the generated CLI check only on trusted fixtures defined in this file."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from audrey.agent_independent_author import parse_challenge

_REVIEWER = """import unittest
from ledger import balance

class LedgerChecks(unittest.TestCase):
    def test_total(self):
        self.assertEqual(balance([3, 7]), 10)

    def test_preview_preserves_the_input(self):
        entries = [7, 3]
        balance(entries)
        self.assertEqual(entries, [7, 3])
"""

_ENTRY = """import sys
if __name__ != "__main__" or sys.argv[1:] != ["arg"] or input() != "q":
    raise RuntimeError("incorrect launch inputs")
sys.path.insert(0, "ledger-demo")
print("ledger ready")
"""

# A separate interpreter keeps runpy's import cache and CLI globals out of
# pytest. The only inputs here are literal fixtures and Audrey's own harness.
_RUN = """
import io, json, os, sys, unittest
sys.path.insert(0, os.getcwd())
import test_acceptance
path = sys.path.copy()
sys.argv = argv = ["runner", "untouched"]
sys.stdin = stdin = io.StringIO("runner input\\n")
suite = unittest.TestLoader().loadTestsFromModule(test_acceptance)
result = suite.run(unittest.TestResult())
assert sys.argv is argv and argv == ["runner", "untouched"]
assert sys.stdin is stdin and stdin.read() == "runner input\\n"
assert sys.path == path
assert result.testsRun == 3 and not result.skipped
print(json.dumps([(test.id(), trace) for test, trace in result.failures + result.errors]), file=sys.stderr)
"""


@pytest.mark.parametrize(("ending", "outcome"), [
    ("", "pass"),
    ("", "script"),
    ("raise SystemExit(0)", "pass"),
    ("raise SystemExit()", "pass"),
    ("raise SystemExit(7)", "failed-launch"),
    ("raise SystemExit(0.0)", "failed-launch"),
    ("raise RuntimeError('broken entry')", "failed-launch"),
    (None, "missing-entry"),
    ("pass", "ignored-input"),
    ("", "session"),
    ("raise RuntimeError('action failed')", "broken-action"),
    ("", "mutating-preview"),
])
def test_independent_cli_launch_and_behavior_run_in_one_suite(tmp_path, ending, outcome):
    implementation = "def balance(entries):\n    return sum(entries)\n"
    if outcome == "mutating-preview":
        implementation = "def balance(entries):\n    entries.sort()\n    return sum(entries)\n"
    files = {"README.md": "python -m ledger arg", "ledger/__init__.py": implementation}
    stdin = "q\n"
    if outcome in {"session", "broken-action"}:
        stdin = "preview\nq\n"
        files["ledger/__main__.py"] = "if input() == 'preview':\n    " + (ending or "pass") + "\n" + _ENTRY
    elif outcome == "script":
        files["README.md"] = "python tools/cli.py arg"
        files["tools/cli.py"] = "import ledger_sibling\n" + _ENTRY
        files["tools/ledger_sibling.py"] = ""
    elif ending is not None:
        files["ledger/__main__.py"] = ending if outcome == "ignored-input" else _ENTRY + ending
    target = "/workspace/tools/cli.py" if outcome == "script" else "ledger"
    source = parse_challenge(json.dumps({
        "source": _REVIEWER,
        "launch": {"target": target, "argv": ["arg"], "stdin": stdin},
    }), files=files)
    # The isolated worker normally mounts these files at /workspace.
    source = source.replace("/workspace/", f"{tmp_path}/")
    for path, text in {**files, "test_acceptance.py": source}.items():
        (tmp_path / path).parent.mkdir(exist_ok=True)
        (tmp_path / path).write_text(text, encoding="utf-8")
    run = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", _RUN],
        cwd=tmp_path, env={}, text=True, capture_output=True, timeout=5, check=True,
    )
    problems = json.loads(run.stderr)
    if outcome in {"pass", "script", "session"}:
        assert not problems
        expected = target.replace("/workspace/", f"{tmp_path}/")
        count = len(stdin.splitlines())
        assert run.stdout.splitlines() == [
            f"Scripted input lines read: {count} of {count}", f"Launch {expected}: exit 0 13 stdout characters",
        ]
    else:
        (name, trace), = problems
        if outcome == "mutating-preview":
            assert name.endswith("LedgerChecks.test_preview_preserves_the_input")
        else:
            assert name.endswith("AudreyCommand.test_documented_launch")
            assert "exit 0" not in run.stdout
            if outcome == "missing-entry":
                assert "ledger.__main__" in trace
            elif outcome == "ignored-input":
                assert "ignored scripted input" in trace
            elif outcome == "broken-action":
                assert "action failed" in trace
            elif "RuntimeError" in ending:
                assert "broken entry" in trace
            else:
                assert "Command exited unsuccessfully" in trace
