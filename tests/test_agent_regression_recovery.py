"""Repair related regressions in an existing release without reverting the intended change."""
from __future__ import annotations

import json
import zipfile

from test_agent_executor import (
    _answer,
    _coding_call,
    _coding_status,
    _content_requests,
    _task_context,
)
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_existing_release import _existing, _finish
from test_agent_independent_acceptance import _CHALLENGE, _REVIEWER
from test_agent_python_release import _line_proposal, _output, _proposal, _result
from test_agent_release_approval import _restart
from test_agent_test_receipts import _issue
from test_agent_test_worker import _worker
from test_coding_workspaces import _snapshot

from audrey.agent_rounds import AgentRounds
from audrey.agent_runtime import AgentRuntime

_ORIGINAL = """class Counter:
    def __init__(self):
        self.items = []
        self.total = 0

def count(items):
    return len(items)
"""
_BROKEN = """class Counter:
    def __init__(self):
        self.items = set()
        self.active = True
        self.size = 0

def count(items):
    return sum(1 for _ in items)
"""
_FIXED = _BROKEN.replace("set()", "[]").replace("self.size", "self.total")
_TESTS = """import unittest
from counter import Counter

class CounterTests(unittest.TestCase):
    def test_append(self):
        counter = Counter()
        counter.items.append(1)
        self.assertEqual(counter.items, [1])
    def test_total(self):
        self.assertEqual(Counter().total, 0)
"""


_PATCH = _answer(json.dumps({"edits": [
    {"start_line": 3, "end_line": 3, "new_text": "        self.items = []"},
    {"start_line": 5, "end_line": 5, "new_text": "        self.total = 0"},
]}))


def _checks(job):
    if job["revision"] == 2 or "self.stock = ()" in job["files"]["counter.py"]:
        return _result(job, tests_run=2, status="failed", errors=2, exit_code=1, omitted_issues=0, issues=[
            _issue(kind="error", exception="AttributeError", path="test_acceptance.py", line=line,
                   test_id=f"test_acceptance.py::CounterTests.test_{name}",
                   message=f"'{type_name}' object has no attribute '{name}'")
            for line, name, type_name in [(7, "append", "set"), (10, "total", "Counter")]
        ])
    return _result(job, tests_run=2)


async def test_existing_callers_repaired_in_one_trial_before_publication(file_state, tmp_path, monkeypatch):
    s = file_state
    original = {"counter.py": _ORIGINAL, "test_acceptance.py": _TESTS}
    workspace, owner = await _existing(s, original)
    s.responses.extend([
        _coding_call(action="apply", expected_revision=1, changes=[{"path": "counter.py", "content": _BROKEN}]),
        _coding_call(action="test", revision=2),
        _PATCH,
    ])
    _finish(s)
    heads = []

    async def answer(job):
        heads.append(_snapshot(s.store, **workspace)["revision"])
        return _checks(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, saved["error"]
    repair, = [r for r in _content_requests(s) if "edits" in r.get("format", {}).get("properties", {})]
    assert not repair.get("tools")
    context = _task_context(repair)
    assert context["pre_edit"] == {"revision": 1, "implementation": {"counter.py": [_ORIGINAL]}}
    assert context["revision"] == 2
    reviewed = [_task_context(r) for r in _content_requests(s) if r.get("tools")][-1]
    assert reviewed["current_workspace"]["test_file_changes"] == {
        "from_revision": 1, "added": 0, "modified": 0, "removed": 0,
    }
    assert "5 |         self.size = 0" in context["implementation"]["counter.py"][0]
    assert {group["example"]["line"] for group in context["failures"]} == {7, 10}
    assert [(job["revision"], job["preset"]) for job in jobs] == [
        (1, "python-unittest"), (1, "python-acceptance"), (2, "python-unittest"),
        (3, "python-unittest"), (3, "python-acceptance"), (3, "python-acceptance"),
    ]
    # The trial suite and replay see the complete candidate before it becomes the Project head.
    assert heads == [1, 1, 2, 2, 2, 3]
    fixed = {**original, "counter.py": _FIXED}
    assert jobs[2]["files"] == {**original, "counter.py": _BROKEN}
    assert jobs[3]["files"] == jobs[4]["files"] == fixed
    assert jobs[5]["files"] == {**fixed, "test_acceptance.py": _REVIEWER}
    assert _snapshot(s.store, **workspace) == {"revision": 3, "files": fixed}
    output, = saved["outputs"]
    assert output["workspace_revision"] == saved["independent_result"]["revision"] == 3
    with zipfile.ZipFile(_output(s, output["file_id"])) as archive:
        assert {path: archive.read(path).decode() for path in archive.namelist()} == fixed


async def test_paused_review_reconstructs_prior_source_on_resume(file_state, tmp_path, monkeypatch):
    s = file_state
    workspace, owner = await _existing(s, {"counter.py": _ORIGINAL, "test_acceptance.py": _TESTS})
    s.responses.extend([
        _answer("Ready for review."), _coding_status(), _CHALLENGE,
        _coding_call(action="apply", expected_revision=1, changes=[{"path": "counter.py", "content": _BROKEN}]),
        _coding_call(action="test", revision=2),
        _answer(json.dumps({"edits": [{"start_line": 3, "end_line": 3, "new_text": "        self.stock = ()"}]})),
        _proposal(action="skip"),
        _line_proposal(action="skip"), _line_proposal(action="skip"),
    ])
    s.responses.extend(_coding_call(action="read", path="counter.py", revision=2)
                       for _ in range(AgentRounds.STALL_THRESHOLD + 1))

    async def answer(job):
        return _checks(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
        paused = await s.store.agents.get(**owner)
        assert paused["status"] == "paused" and "repeated" in paused["error"], paused["error"]
        assert "The same tests still fail. The proposed edit was discarded." in paused["error"]
        assert not paused.get("outputs") and not s.responses
        assert _snapshot(s.store, **workspace)["revision"] == 2
        with _restart(s) as runtime:
            await s.store.agents.control(**owner, action="resume", expected_revision=paused["revision"])
            s.responses.extend([_PATCH, _answer("Reviewed the repaired module."), _coding_status()])
            assert await runtime.run_once()
            saved = await s.store.agents.get(**owner)
            assert saved["status"] == "completed" and not s.responses, saved["error"]
            assert saved["outputs"][0]["workspace_revision"] == 3
            assert _snapshot(s.store, **workspace)["files"]["counter.py"] == _FIXED
    before, after = [_task_context(r) for r in _content_requests(s)
                     if "edits" in r.get("format", {}).get("properties", {})]
    assert before == after and after["pre_edit"]["revision"] == 1
    assert [job["revision"] for job in jobs] == [1, 1, 1, 2, 3, 3, 3, 3]
    assert "self.stock = ()" in jobs[4]["files"]["counter.py"]
    assert jobs[5]["files"]["counter.py"] == _FIXED
    assert jobs[-1]["files"]["test_acceptance.py"] == jobs[2]["files"]["test_acceptance.py"] == _REVIEWER
