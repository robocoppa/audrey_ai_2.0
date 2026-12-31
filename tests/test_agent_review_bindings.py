"""Static inspection plus execution of trusted literal fixtures in a separate interpreter."""
from __future__ import annotations

import json
import subprocess
import sys
from unittest.mock import Mock

import pytest

from audrey.agent_review_bindings import binding_candidates

_FILES = {"board/models.py": "from typing import Tuple\nPosition = Tuple[int, int]\n"}
_SOURCE = """from board.models import Board, Position
import unittest

class TestBoard(unittest.TestCase):
    def _board(self):
        board = Board()
        for column in range(3):
            board.mark(Position(0, column))  # Position(0, column)
        board.add("café", pos=Position(0, -1))
        return board

    def test_contains(self):
        board = self._board()
        self.assertTrue(board.contains(Position(0, 2)))

    def test_clear(self):
        board = self._board()
        board.clear()
        self.assertFalse(board.contains((0, 2)))
"""


def test_group_shared_setup_and_preserve_line_numbers_assertions_and_comments():
    source = _SOURCE.replace("\n", "\r\n")
    fixed = source.replace("Position(0, column)", "(0, column)", 1).replace("Position(0, -1)", "(0, -1)")
    assert binding_candidates(source, _FILES, [8, 8, 8]) == [{
        "line": 8, "reason": "tuple_alias", "before": "Position(0, column)", "after": "(0, column)",
        "source": fixed,
    }]
    assert not binding_candidates(source, _FILES, [13, 14])
    assert not binding_candidates(fixed, _FILES, [8])


@pytest.mark.parametrize(("declaration", "binding", "before", "after", "kind"), [
    ("from typing import Tuple\ntype Position = Tuple[int, int]", "from board.models import Position",
     "Position(1, c)", "(1, c)", "tuple"),
    ("from typing import Tuple as T\nPosition = T[str, int]", "from board.models import Position as P",
     "P('a', c)", "('a', c)", "tuple"),
    ("import typing as t\nPosition: t.TypeAlias = t.Tuple[int, int]", "import board.models as m",
     "m.Position((0, c))", "(0, c)", "tuple"),
    ("import typing\nPosition = typing.List[int]", "from board.models import Position",
     "Position([1, 2])", "[1, 2]", "list"),
    ("from typing import Set\nPosition = Set[str]", "from board.models import Position",
     "Position({'a', 'b'})", "{'a', 'b'}", "set"),
    ("from typing import Dict\nPosition = Dict[str, int]", "from board.models import Position",
     "Position({'x': 5})", "{'x': 5}", "dict"),
])
def test_explicit_data_types_preserve_original_inputs(declaration, binding, before, after, kind):
    files = {"board/models.py": declaration}
    source = f"{binding}\ndef test_input(self):\n    value = {before}\n    push({before})\n"
    candidate, = binding_candidates(source, files, [3])
    assert (candidate["before"], candidate["after"], candidate["reason"]) == (before, after, f"{kind}_alias")
    assert candidate["source"] == source.replace(before, after, 1)


@pytest.mark.parametrize("declaration", [
    "class Position: pass",
    "Position = tuple[int, int]",
    "Position = Tuple[int, int]",
    "from other import Tuple\nPosition = Tuple[int, int]",
    "from typing import Tuple\nPosition = Tuple[int, ...]",
    "from typing import Tuple\nPosition = Tuple[int, int, int]",
    "from typing import NamedTuple\nPosition = NamedTuple('Position', [])",
    "from typing import Tuple\nTuple = something_else\nPosition = Tuple[int, int]",
    "from typing import Tuple\nPosition = Tuple[int, int]\nPosition = helper",
    "from typing import Tuple\nif flag:\n    Position = Tuple[int, int]",
    "from typing import *\nPosition = Tuple[int, int]",
    "from typing import List\nPosition = List[int]",
])
def test_uncertain_or_incompatible_declarations_produce_no_trial(declaration):
    assert not binding_candidates(_SOURCE, {"board/models.py": declaration}, [8])


@pytest.mark.parametrize("line", [
    "board.mark(Position(0))",
    "board.mark(Position(*point))",
    "board.mark(Position(row=0, column=1))",
    "board.mark(Position(0, pop()))",
    "board.mark(Position(0, x[0]))",
    "assert board.mark(Position(0, 1))",
    "self.assertEqual(board.pos, Position(0, 1))",
    "self.assertRaises(TypeError, Position(0, 1))",
    "expected = Position(0, 1)",
    "return Position(0, 1)",
    "with self.assertRaises(TypeError):\n        board.mark(Position(0, 1))",
    "if board.mark(Position(0, 1)):\n        pass",
])
def test_only_simple_setup_calls_are_candidates(line):
    source = f"from board.models import Position\ndef test_board(self):\n    {line}\n"
    assert not binding_candidates(source, _FILES, [3, 4])


@pytest.mark.parametrize("statement", [
    "Position = local_factory", "from other import Position", "from other import *",
    "def f(Position): pass", "def Position(): pass", "class Position: pass",
])
def test_shadowed_reviewer_bindings_cannot_be_replaced(statement):
    assert not binding_candidates(_SOURCE + statement, _FILES, [8])


def test_each_hosted_case_must_use_its_own_binding():
    source = """class IndependentChecks:
    def test_first(self):
        from board.models import Position
        board.mark(Position(1, 2))
    def test_second(self):
        from board.models import Position
        board.mark(Position(1, 2))
"""
    candidate, = binding_candidates(source, _FILES, [4])
    assert candidate["source"] == source.replace("Position(1, 2)", "(1, 2)", 1)
    assert not binding_candidates(source.replace("        from board.models import Position\n", "", 1), _FILES, [3])


def test_assigned_assertion_value_is_immutable():
    source = """from board.models import Position
def test_fixture(self):
    target = Position(1, 2)
    self.assertEqual(board.pos, target)
"""
    assert not binding_candidates(source, _FILES, [3])


def test_parser_is_isolated_and_fails_closed(monkeypatch):
    runner = Mock(side_effect=subprocess.TimeoutExpired("inspector", 4))
    monkeypatch.setattr(subprocess, "run", runner)
    assert not binding_candidates(_SOURCE, _FILES, [8])
    assert runner.call_args.args[0][1:4] == ["-I", "-S", "-B"]
    assert runner.call_args.kwargs["env"] == {}
    runner.side_effect = None
    for plans in ([["data", "tuple", []]], [[8, "Tuple", [[7, 3, 4, 5, 6]]]], [[8, "Tuple", [[8, 0, -1, 2, 3]]]]):
        runner.return_value = subprocess.CompletedProcess([], 0, json.dumps(plans))
        assert not binding_candidates(_SOURCE, _FILES, [8])


_SHELF = """from typing import Tuple
Cell = Tuple[int, int]
class Shelf:
    def __init__(self):
        self.items = {}
    def put(self, cell, name):
        self.items[cell] = name
    def read(self, cell):
        return self.items[cell]
"""
_CHECKS = """import unittest
from shelf import Cell, Shelf

class Checks(unittest.TestCase):
    def _shelf(self):
        shelf = Shelf()
        shelf.put(Cell(0, 1), 'book')
        shelf.put(Cell(1, 0), 'hat')
        return shelf

    def test_lookup(self):
        shelf = self._shelf()
        self.assertEqual(shelf.read((1, 0)), 'hat')

    def test_keep_contents(self):
        shelf = self._shelf()
        before = dict(shelf.items)
        shelf.read((0, 1))
        self.assertEqual(shelf.items, before)

    def test_unknown(self):
        shelf = self._shelf()
        with self.assertRaises(KeyError):
            shelf.read((0, 0))
"""
_RUN = """import os, sys, unittest, json
sys.path.insert(0, os.getcwd())
import checks
result = unittest.defaultTestLoader.loadTestsFromModule(checks).run(unittest.TestResult())
print(json.dumps([result.testsRun, len(result.errors), [case.id() for case, _ in result.failures]]))
"""


@pytest.mark.parametrize("destructive", [False, True])
def test_repair_exposes_real_behavior_without_changing_the_library(tmp_path, destructive):
    product = _SHELF.replace("return self.items[cell]", "return self.items.pop(cell)") if destructive else _SHELF
    candidate, = binding_candidates(_CHECKS, {"shelf.py": product}, [7, 7, 7])
    corrected = _CHECKS.replace("Cell(0, 1)", "(0, 1)").replace("Cell(1, 0)", "(1, 0)")
    assert candidate["source"] == corrected
    # Run only the literal fixtures in this file, never a Project or a model reply.
    (tmp_path / "shelf.py").write_text(product, encoding="utf-8")
    runs = []
    for module in (_CHECKS, corrected):
        (tmp_path / "checks.py").write_text(module, encoding="utf-8")
        run = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", _RUN],
            cwd=tmp_path, env={}, text=True, capture_output=True, timeout=5, check=True,
        )
        runs.append(json.loads(run.stdout))
    assert runs == [[3, 3, []], [3, 0, ["checks.Checks.test_keep_contents"] if destructive else []]]
    assert (tmp_path / "shelf.py").read_text(encoding="utf-8") == product
