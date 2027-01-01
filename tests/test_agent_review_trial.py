"""A Review investigation must preserve the tested head until a repair passes."""
from __future__ import annotations

import json
import zipfile

import pytest
from test_agent_executor import _answer, _coding_call, _coding_status, _content_requests
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_independent_acceptance import (
    _BUILDER,
    _create,
    _independent,
)
from test_agent_python_release import _output, _proposal, _result
from test_agent_test_receipts import _issue
from test_agent_test_worker import _worker
from test_coding_workspaces import _snapshot

from audrey.agent_review_plan import PLAN_FORMAT
from audrey.agent_review_scenarios import compile_scenarios
from audrey.agent_runtime import AgentRuntime

_INIT = "counter/__init__.py"
_CORE = "counter/core.py"
_IMPORTERS = ("tests/test_prices.py", "tests/test_totals.py")
_FILES = {
    _INIT: "from .core import count, UNITS\n",
    _CORE: "UNITS = ('pieces',)\ndef count(items): return 0\n",
    "test_acceptance.py": _BUILDER,
    **dict.fromkeys(_IMPORTERS, "from counter import UNITS\n"),
}
_PLAN = {"scenarios": [
    {"id": "repetition", "basis": "including repetitions", "given": "Two identical strings",
     "action": "Count all items", "expected": "The count is two"},
    {"id": "unchanged", "basis": "Never modify the input", "given": "Two distinct numbers",
     "action": "Inspect the input after counting", "expected": "Both items remain in order"},
]}
_BODY = {
    "repetition": {"setup": ["from counter import count", "items = ['a', 'a']", "self.assertEqual(len(items), 2)"],
                   "action": ["total = count(items)"], "checks": ["self.assertEqual(total, 2)"]},
    "unchanged": {"setup": ["from counter import count", "items = [3, 4]", "self.assertEqual(len(items), 2)"],
                  "action": ["count(items)"], "checks": ["self.assertEqual(items, [3, 4])"]},
}


@pytest.mark.parametrize("action", ["append", "replace", "apply"])
async def test_review_discards_broken_imports_before_a_different_edit_replays_the_pin(
    file_state, tmp_path, monkeypatch, action,
):
    s = file_state
    owner = await _create(s, files=_FILES)
    reviewer, setup, ranges = compile_scenarios(_BODY, _FILES, list(_BODY))
    task = await s.store.agents.get(**owner)
    project = {"user_id": owner["user_id"], "project_id": task["project_context"]["project_id"]}
    override = "def count(items): return len(items)\n"
    bad_edit = {
        "append": {"path": _INIT, "new_text": override + "del UNITS\n"},
        "replace": {"path": _INIT, "old_text": _FILES[_INIT], "new_text": override},
        "apply": {"changes": [{"path": _INIT, "content": override}]},
    }[action]
    s.responses.extend([
        _answer(json.dumps(_PLAN)), _answer(json.dumps(_BODY)), _answer('{"verdict":"consistent"}'),
        _proposal(action="skip", old_text="", new_text="", path=""),
        _coding_call(action=action, expected_revision=1, **bad_edit),
        _coding_call(action="replace", expected_revision=1, path=_CORE, old_text="return 0", new_text="return len(items)"),
        _answer("Checked the corrected library."), _coding_status(),
    ])
    message = "cannot import name 'UNITS' from 'counter' (/workspace/counter/__init__.py)"

    async def answer(job):
        # The rejected trial and its replacement both propose revision 2.
        # The saved source and all original receipts must still describe 1.
        if job["revision"] == 2:
            assert _snapshot(s.store, **project) == {"revision": 1, "files": _FILES}
            with s.store._lock:
                live = s.store.agents._load(**owner)
            assert live["test_result"]["tests_run"] == 22
            assert live["steps"][1]["independent_check"]["source"] == reviewer
            assert live["independent_result"]["status"] == "failed"
            for field in ("test_result", "acceptance_result", "independent_result"):
                assert live[field]["current"] and live[field]["revision"] == 1
            assert not live["outputs"]
        if job["files"][_INIT] != _FILES[_INIT]:
            issues = [_issue(test_id=f"{path}::discovery", kind="error", path=path, line=1,
                             exception="ImportError", message=message) for path in _IMPORTERS]
            return _result(job, tests_run=12, status="failed", errors=2, exit_code=1, omitted_issues=0, issues=issues)
        if job["files"]["test_acceptance.py"] == setup:
            return _independent(job)
        if job["files"]["test_acceptance.py"] == reviewer:
            if job["revision"] == 1:
                issue = _issue(test_id="test_acceptance.py::IndependentChecks.test_repetition",
                               path="test_acceptance.py", line=ranges["repetition"]["checks"][0], message="0 != 2")
                return _independent(job, status="failed", failures=1, exit_code=1, omitted_issues=0, issues=[issue])
            return _independent(job)
        return _result(job, tests_run=22 if job["preset"] == "python-unittest" else 1)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor, max_attempts=1).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, (saved["error"], s.responses)
    assert sum(req.get("format") == PLAN_FORMAT for req in _content_requests(s)) == 1
    assert [(job["revision"], job["preset"]) for job in jobs] == [
        (1, "python-unittest"), (1, "python-acceptance"), (1, "python-acceptance"), (1, "python-acceptance"),
        (2, "python-unittest"),  # Discarded before either replay.
        (2, "python-unittest"), (2, "python-acceptance"), (2, "python-acceptance"),
    ]
    assert jobs[4]["files"][_INIT] != _FILES[_INIT]
    assert jobs[2]["files"]["test_acceptance.py"] == setup
    assert jobs[3]["files"]["test_acceptance.py"] == jobs[7]["files"]["test_acceptance.py"] == reviewer
    assert any("trial_result" in msg["content"] and "down from 22" in msg["content"] and message in msg["content"]
               for req in _content_requests(s) for msg in req["messages"] if msg["role"] == "tool")
    assert any("tests each Python implementation edit on a copy" in msg["content"]
               for req in _content_requests(s) for msg in req["messages"] if msg["role"] == "system")
    assert saved["test_result"]["tests_run"] == 22 and saved["independent_result"]["status"] == "passed"
    fixed = {**_FILES, _CORE: _FILES[_CORE].replace("return 0", "return len(items)")}
    assert _snapshot(s.store, **project) == {"revision": 2, "files": fixed}
    output, = saved["outputs"]
    assert output["workspace_revision"] == 2
    with zipfile.ZipFile(_output(s, output["file_id"])) as archive:
        assert {name: archive.read(name).decode() for name in archive.namelist()} == fixed
