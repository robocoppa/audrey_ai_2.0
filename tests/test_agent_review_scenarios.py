"""Check the host's line map, phase isolation and acceptance boundaries."""
from __future__ import annotations

import subprocess
import sys
from unittest.mock import Mock

import pytest

from audrey.agent_review_scenarios import compile_scenarios

_FILES = {"board/__init__.py": """class Board:
    def __init__(self):
        self.values = {}
    def record(self, pos, n):
        self.values[pos] = n
    def read(self, pos):
        return self.values[pos]
    def contains(self, pos):
        return pos in self.values
"""}
_IDS = ["read_value", "missing_value"]
_SETUP = [
    "from board import Board",
    "board = Board()",
    "pos = (0, 1)",
    "board.record(pos, 4)",
    "self.assertTrue(board.contains(pos))",
]
_READ = {"setup": _SETUP, "action": ["actual = board.read(pos)"],
         "checks": ["self.assertEqual(actual, 4)", "self.assertTrue(board.contains(pos))", "print('read', actual)"]}
_MISSING = {"setup": [*_SETUP, "self.assertFalse(board.contains((1, 1)))"],
            "action": ["self.assertRaises(KeyError, board.read, (1, 1))"],
            "checks": ["self.assertEqual(board.read(pos), 4)"]}
_BODY = {"missing_value": _MISSING, "read_value": _READ}


def test_line_numbers_match_inside_both_copies_and_ordinary_launch_is_kept():
    files = {**_FILES, "README.md": "Run `python -m board`."}
    spec = {"argv": [], "target": "board", "stdin": "go\n"}
    source, setup, lines = compile_scenarios({**_BODY, "launch": spec}, files, _IDS)
    assert lines == {
        "read_value": {"setup": [5, 9], "action": [10, 10], "checks": [11, 13]},
        "missing_value": {"setup": [16, 21], "action": [22, 22], "checks": [23, 23]},
    }
    assert "AudreyCommand" in source and "AudreyCommand" not in setup
    for case in _IDS:
        assert f"def test_{case}(self)" in setup
        for phase, (first, last) in lines[case].items():
            expected = ["        " + line for line in _BODY[case][phase]]
            assert source.splitlines()[first - 1:last] == expected
            preflight = expected if phase == "setup" else [""] * len(expected)
            assert setup.splitlines()[first - 1:last] == preflight
    with pytest.raises(ValueError, match="launch"):
        compile_scenarios(_BODY, files, _IDS)
    with pytest.raises(ValueError, match="launch"):
        compile_scenarios({**_BODY, "launch": spec}, _FILES, _IDS)


@pytest.mark.parametrize("broken", [False, True])
def test_only_full_copy_observes_the_destructive_read(tmp_path, broken):
    # Execute only fixed test literals in throwaway interpreters. No model or Project source.
    product = _FILES["board/__init__.py"]
    if broken:
        product = product.replace("return self.values[pos]", "return self.values.pop(pos)")
    (tmp_path / "board.py").write_text(product)
    full, setup, _ = compile_scenarios(_BODY, _FILES, _IDS)
    for source, code in [(setup, 0), (full, int(broken))]:
        (tmp_path / "checks.py").write_text(source)
        run = subprocess.run(
            [sys.executable, "-I", "-B", "-S", "-c",
             "import sys,unittest; sys.path.insert(0,'.'); unittest.main(module='checks')"],
            capture_output=True, cwd=tmp_path, env={}, timeout=5, text=True,
        )
        assert run.returncode == code and "Ran 2 tests" in run.stderr
        if code:
            assert "test_read_value" in run.stderr and "failures=1" in run.stderr


def test_compile_direct_tuple_alias_and_simple_iterator_examples():
    files = {**_FILES, "counter.py": "def count(items): return len(items)"}
    inputs = ["from board import Board, Pos", "board = Board()", "board.record(Pos(0, 1), 4)",
              "pos = (0, 1)", "self.assertTrue(board.contains(pos))"]
    ordinary = {"setup": ["from counter import count", "data = [1, 2]", "items = iter(data)",
                          "self.assertEqual(len(data), 2)"],
                "action": ["n = count(items)"], "checks": ["self.assertEqual(n, 2)"]}
    source, setup, _ = compile_scenarios({"a": {**_READ, "setup": inputs}, "b": ordinary}, files, ["a", "b"])
    assert inputs[2] in source and inputs[2] in setup
    assert "n = count(items)" in source and "n = count(items)" not in setup


@pytest.mark.parametrize("ids", [[], ["first"], ["x", "x"], ["a", "launch"], ["a", "x" * 41],
                                 ["one", "a\npass"], ["one", "two-words"], ["a", "b", "c", "d", "e", "f"]])
def test_invalid_case_ids(ids):
    with pytest.raises(ValueError, match="envelope"):
        compile_scenarios(dict.fromkeys(ids, _READ), _FILES, ids)


@pytest.mark.parametrize("body", [
    {"read_value": _READ}, {**_BODY, "unexpected": _READ}, {**_BODY, "read_value": {}},
    {**_BODY, "read_value": {**_READ, "extra": ["pass"]}},
])
def test_missing_or_unexpected_coverage(body):
    with pytest.raises(ValueError, match="envelope"):
        compile_scenarios(body, _FILES, _IDS)


@pytest.mark.parametrize(("phase", "lines"), [
    ("setup", []),
    ("setup", ["from board import Board", "board = Board()"]),
    ("setup", ["import board", "self.assertTrue(True)"]),
    ("setup", ["from tests import Board", *_SETUP[1:]]),
    ("setup", ["import os", *_SETUP]),
    ("setup", ["from unittest.mock import Mock", *_SETUP]),
    ("setup", ["from board import *", *_SETUP[1:]]),
    ("setup", ["from board import Board as self", *_SETUP[1:]]),
    ("setup", [*_SETUP, "board.read = board.contains"]),
    ("setup", [*_SETUP, "board.values[pos] = 5"]),
    ("setup", [*_SETUP, "Board = dict"]),
    ("setup", [*_SETUP, "skip = self.skipTest"]),
    ("action", ["actual = 4"]),
    ("action", ["actual = len(pos)"]),
    ("action", ["actual = other.read(pos)"]),
    ("action", ["actual = board._read(pos)"]),
    ("action", ["self.skipTest('no')"]),
    ("action", ["actual = board.read(pos); return"]),
    ("action", ["actual = board.read(pos)\npass"]),
    ("action", ["\tactual = board.read(pos)"]),
    ("action", ["actual = board.read(pos)", "return"]),
    ("action", ["import board", "actual = board.read(pos)"]),
    ("action", ["actual = board.read(pos)", "actual = board.read(pos)"]),
    ("action", ["actual = board.read(pos)", "self.assertEqual(actual, 4)"]),
    ("action", ["actual = board.read(pos) if False else 4"]),
    ("action", ["self.assertRaises(ValueError, int, 'bad')"]),
    ("checks", ["self.assertEqual(4, 4)"]),
    ("checks", ["self.assertTrue(True, actual)"]),
    ("checks", ["self.assertEqual(actual, actual)"]),
    ("checks", ["self.assertEqual(pos, (0, 1))"]),
    ("checks", ["self.assertTrue(actual == actual)"]),
    ("checks", ["self.assertTrue(actual or True)"]),
    ("checks", ["self.assertTrue(True)", "self.assertEqual(actual, 4)"]),
    ("checks", ["self.assertNotReal(actual)"]),
    ("checks", ["print('value', actual)"]),
    ("checks", ["assert actual == 4"]),
    ("checks", ["self.assertEqual(missing_value, 4)"]),
    ("checks", ["self.assertEqual(actual, 4)", 'open("secrets")']),
])
def test_reject_phase_escapes_and_missing_evidence(phase, lines):
    case = {**_READ, phase: lines}
    with pytest.raises(ValueError, match=f"^{phase}$"):
        compile_scenarios({**_BODY, "read_value": case}, _FILES, _IDS)


def test_do_not_count_trace_or_formatting_changes_as_distinct_scenarios():
    duplicate = {**_READ, "action": ["result=board.read(pos)  # a new observation"],
                 "checks": [line.replace("actual", "result") for line in _READ["checks"][:-1]]}
    with pytest.raises(ValueError, match="duplicate"):
        compile_scenarios({**_BODY, "missing_value": duplicate}, _FILES, _IDS)


def test_same_action_with_different_inputs_is_a_real_contrast():
    other = {**_READ, "setup": [line.replace("(0, 1)", "(1, 0)") for line in _SETUP]}
    source, _, _ = compile_scenarios({"first": _READ, "second": other}, _FILES, ["first", "second"])
    assert source.count("actual = board.read(pos)") == 2


def test_isolated_inspection_never_trusts_custom_parser_messages(monkeypatch):
    runner = Mock(side_effect=subprocess.TimeoutExpired("inspect", 4))
    monkeypatch.setattr(subprocess, "run", runner)
    with pytest.raises(ValueError, match=r"^source$"):
        compile_scenarios(_BODY, _FILES, _IDS)
    assert runner.call_args.args[0][1:4] == ["-I", "-S", "-B"] and not runner.call_args.kwargs["env"]
    runner.side_effect = None
    runner.return_value = subprocess.CompletedProcess([], 0, b"secret")
    with pytest.raises(ValueError, match=r"^source$"):
        compile_scenarios(_BODY, _FILES, _IDS)
