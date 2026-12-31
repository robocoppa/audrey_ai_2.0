"""Offline independent review against a scripted worker, real checkpoints and ZIP publication."""
from __future__ import annotations

import hashlib
import json
import zipfile

import pytest
from test_agent_executor import _answer, _coding_status
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_independent_acceptance import _authors, _create, _independent
from test_agent_python_release import _output, _proposal, _result
from test_agent_release_approval import _restart, _unpublished
from test_agent_test_receipts import _issue
from test_agent_test_worker import _worker
from test_coding_workspaces import _snapshot

from audrey.agent_runtime import AgentRuntime

_BOARD = """from typing import Tuple
Pos = Tuple[int, int]

class Board:
    def __init__(self):
        self.cells = {}

    def record(self, pos: Pos, count: int):
        self.cells[pos] = count

    def read(self, pos: Pos):
        return self.cells[pos]

    def contains(self, pos: Pos):
        return pos in self.cells
"""
_DESTRUCTIVE = _BOARD.replace("return self.cells[pos]", "return self.cells.pop(pos)")
_BUILDER = """import unittest
from board import Board

class Builder(unittest.TestCase):
    def test_record_and_read(self):
        board = Board()
        board.record((0, 0), 1)
        self.assertEqual(board.read((0, 0)), 1)
"""
_REVIEWER = """import unittest
from board import Board, Pos

class BoardChecks(unittest.TestCase):
    def _make(self):
        board = Board()
        board.record(Pos(0, 1), 4)
        return board

    def test_value(self):
        board = self._make()
        self.assertEqual(board.read((0, 1)), 4)

    def test_other_cell(self):
        board = self._make()
        self.assertFalse(board.contains((1, 0)))

    def test_preservation(self):
        board = self._make()
        board.read((0, 1))
        self.assertTrue(board.contains((0, 1)))
"""
_CORRECTED = _REVIEWER.replace("Pos(0, 1)", "(0, 1)")
_TEST = "test_acceptance.py"


async def _start(s, *, destructive=False, broken_setup=True):
    files = {"board.py": _DESTRUCTIVE if destructive else _BOARD, _TEST: _BUILDER}
    owner = await _create(s, files=files, objective=(
        "Store counts by integer row and column. A read must leave every recorded count intact."
    ))
    s.responses.extend([
        _answer(json.dumps({"source": _REVIEWER if broken_setup else _CORRECTED})),
        _answer('{"verdict":"consistent"}'),
    ])
    return owner


async def _answer_job(job):
    """Only the two literal modules above have scripted independent results."""
    source = job["files"][_TEST]
    if source == _BUILDER:
        return _result(job)
    if source == _REVIEWER:
        line = source.splitlines().index("        board.record(Pos(0, 1), 4)") + 1
        return _independent(job, tests_run=3, status="failed", exit_code=1, errors=3, omitted_issues=0, issues=[
            _issue(kind="error", exception="TypeError", path=_TEST, line=line,
                   message="Type Tuple cannot be instantiated; use tuple() instead",
                   test_id=f"{_TEST}::BoardChecks.test_{case}")
            for case in ("other_cell", "preservation", "value")
        ])
    assert source == _CORRECTED
    if job["files"]["board.py"] == _DESTRUCTIVE:
        line = source.splitlines().index("        self.assertTrue(board.contains((0, 1)))") + 1
        return _independent(job, tests_run=3, status="failed", exit_code=1, failures=1, omitted_issues=0, issues=[
            _issue(path=_TEST, line=line, test_id=f"{_TEST}::BoardChecks.test_preservation",
                   message="False is not true"),
        ])
    return _independent(job, tests_run=3)


async def _assert_release(s, owner, revision, *, broken_setup=True):
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, (saved["error"], s.responses)
    assert len(_authors(s)) == 1
    assert "prior_bindings" not in json.dumps(saved)
    with s.store._lock:
        check = s.store.agents._load(**owner)["steps"][1]["independent_check"]
    assert check["source"] == _CORRECTED
    assert check["source_sha256"] == hashlib.sha256(_CORRECTED.encode()).hexdigest()
    assert len(check.get("prior_bindings", [])) == int(broken_setup)
    if broken_setup:
        prior, = check["prior_bindings"]
        assert prior["source"] == _REVIEWER
        assert prior["source_sha256"] == hashlib.sha256(_REVIEWER.encode()).hexdigest()
        assert prior["receipt"]["revision"] == 1 and prior["receipt"]["errors"] == 3
        assert (prior["sha256"] == check["sha256"]) == (revision == 1)
    assert saved["independent_result"]["tests_run"] == 3
    for key in ("test_result", "acceptance_result", "independent_result"):
        assert saved[key]["status"] == "passed" and saved[key]["revision"] == revision
    project = _snapshot(s.store, user_id=owner["user_id"], project_id=saved["project_context"]["project_id"])
    assert project == {"revision": revision, "files": {"board.py": _BOARD, _TEST: _BUILDER}}
    with zipfile.ZipFile(_output(s, saved["outputs"][0]["file_id"])) as archive:
        assert {name: archive.read(name).decode() for name in archive.namelist()} == project["files"]


@pytest.mark.parametrize("destructive", [False, True], ids=["correct", "destructive-read"])
@pytest.mark.parametrize("broken_setup", [False, True], ids=["valid-input", "broken-input"])
async def test_product_repair_requires_a_reached_failure(file_state, tmp_path, monkeypatch, destructive, broken_setup):
    s = file_state
    owner = await _start(s, destructive=destructive, broken_setup=broken_setup)
    if destructive:
        s.responses.append(_proposal(path="board.py", old_text="return self.cells.pop(pos)",
                                     new_text="return self.cells[pos]"))
    s.responses.extend([_answer("Verified board behavior."), _coding_status()])
    async with _worker(tmp_path, monkeypatch, _answer_job) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    await _assert_release(s, owner, 2 if destructive else 1, broken_setup=broken_setup)
    expected = [(1, _BUILDER), (1, _BUILDER)]
    if broken_setup:
        expected.append((1, _REVIEWER))
    expected.append((1, _CORRECTED))
    if destructive:
        expected.extend([(2, _BUILDER), (2, _BUILDER), (2, _CORRECTED)])
    assert [(j["revision"], j["files"][_TEST]) for j in jobs] == expected
    for job in jobs:
        assert job["files"]["board.py"] == (_DESTRUCTIVE if destructive and job["revision"] == 1 else _BOARD)


@pytest.mark.parametrize("changed", [False, True])
async def test_timeout_during_setup_recovery_resumes_only_corrected_checks(file_state, tmp_path, monkeypatch, changed):
    s = file_state
    owner = await _start(s)

    async def answer(job):
        if len(jobs) == 4:
            return _independent(job, status="timeout", exit_code=None, tests_run=0)
        return await _answer_job(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
        paused = await s.store.agents.get(**owner)
        assert paused["status"] == "paused" and not s.responses, paused["error"]
        assert [j["files"][_TEST] for j in jobs] == [_BUILDER, _BUILDER, _REVIEWER, _CORRECTED]
        _unpublished(s, paused)
        with _restart(s) as runtime:
            await s.store.agents.control(**owner, expected_revision=paused["revision"], action="resume")
            if changed:
                from audrey import agent_review_diagnosis as diagnosis

                original = diagnosis.binding_candidates
                monkeypatch.setattr(diagnosis, "binding_candidates", lambda *args: [
                    {**candidate, "source": candidate["source"] + "# different"} for candidate in original(*args)
                ])
                assert await runtime.run_once()
                held = await s.store.agents.get(**owner)
                assert held["status"] == "paused" and len(jobs) == 4
                _unpublished(s, held)
                return
            s.responses.extend([_answer("Reviewed."), _coding_status()])
            assert await runtime.run_once()
            await _assert_release(s, owner, 1)
            assert len(jobs) == 5 and jobs[-1] == jobs[-2]
