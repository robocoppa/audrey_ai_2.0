"""Recover an interrupted review without repeating a verified fixture repair."""
from __future__ import annotations

import hashlib
import json

import pytest
from test_agent_executor import _answer, _coding_status, _content_requests, _task_context
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_fixture_repair import _CHOICE, _FILES, _FIX, _TEST, _failure, _project
from test_agent_independent_acceptance import _CHALLENGE, _REVIEWER, _independent
from test_agent_python_release import _output, _result
from test_agent_release_approval import _restart, _unpublished
from test_agent_test_worker import _worker
from test_coding_workspaces import _snapshot

from audrey.agent_independent_author import AUTHOR_FORMAT, CASE_FORMAT
from audrey.agent_python_release import archive_snapshot
from audrey.agent_runtime import AgentRuntime


def _author_formats(s):
    return [r["format"] for r in _content_requests(s) if r.get("format") in (AUTHOR_FORMAT, CASE_FORMAT)]


async def test_reviewer_knows_shape_of_successful_public_call_without_copying_the_test(file_state, tmp_path, monkeypatch):
    s = file_state
    test = _FILES[_TEST].replace('labels = ["red", " "]', 'labels = " "').replace("self.total, 2", "self.total, 3")
    files = {**_FILES, _TEST: test}
    workspace, owner = await _project(s, files)
    s.responses.extend([
        _answer("Check the input."), _answer(json.dumps({"action": "replace", "index": 1, "value": "abc"})),
        _answer("Checked."), _coding_status(), _answer('{"source":"pass"}'), _answer('{"source":"pass"}'),
        _answer(json.dumps({"scenario": ["from counter import count", "self.assertEqual(count('xyz'), 3)"],
                            "edge_case": ["from counter import count", "self.assertEqual(count('zzz'), 3)"]})),
        _answer("Verified."), _coding_status(),
    ])

    async def answer(job):
        return _failure(job) if job["revision"] == 1 else _result(job, tests_run=2)

    async with _worker(tmp_path, monkeypatch, answer):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, saved["error"]
    assert _snapshot(s.store, **workspace)["revision"] == 2
    assert _author_formats(s) == [AUTHOR_FORMAT, AUTHOR_FORMAT, CASE_FORMAT]
    for request in _content_requests(s):
        if request.get("format") in (AUTHOR_FORMAT, CASE_FORMAT):
            context = _task_context(request)
            assert context["observed_argument"] == {
                "module": "counter", "name": "count", "position": 1, "type": "str", "length": 3,
            }
            assert all(term not in str(context) for term in ("abc", "Labels", "assertEqual", "Label cannot be blank"))


async def test_conflicting_independent_check_after_setup_repair_needs_change_of_direction(
    file_state, tmp_path, monkeypatch,
):
    s = file_state
    workspace, owner = await _project(s)
    fixed = {"revision": 2, "files": {**_FILES, _TEST: _FIX}}
    # The reviewer mistakenly expects blank labels to be accepted.
    reviewer = _REVIEWER.replace("['a', 'a']", "[' ', ' ']")
    s.responses.extend([
        _answer("Verify the labels."), _answer(json.dumps(_CHOICE)),
        _answer("Corrected the setup input."), _coding_status(),
        _answer(json.dumps({"source": reviewer})),
    ])

    async def answer(job):
        if job["revision"] == 1:
            return _failure(job)
        if job["files"][_TEST] == reviewer:
            return _independent(job, status="failed", errors=1, exit_code=1, omitted_issues=0, issues=[{
                "kind": "error", "test_id": f"{_TEST}::IndependentUse.test_repetition",
                "exception": "ValueError", "message": "Label cannot be blank", "path": "counter.py", "line": 3,
            }])
        return _result(job, tests_run=2)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
        paused = await s.store.agents.get(**owner)
        assert paused["status"] == "paused" and "Change direction" in paused["error"], paused["error"]
        assert paused["test_result"]["status"] == paused["acceptance_result"]["status"] == "passed"
        failed = paused["independent_result"]
        assert failed["current"] and failed["status"] == "failed" and failed["revision"] == 2
        assert failed["tests_run"] == 2 and failed["errors"] == 1
        assert not s.responses and len(_content_requests(s)) == 5
        # The edited string is inside a list, not the argument to count.
        assert "observed_argument" not in _task_context(_content_requests(s)[-1])
        assert _snapshot(s.store, **workspace) == fixed
        _unpublished(s, paused)
        calls = len(s.model_admissions)
        with _restart(s) as runtime:
            await s.store.agents.control(**owner, expected_revision=paused["revision"], action="resume")
            assert await runtime.run_once()
            stopped = await s.store.agents.get(**owner)
            assert stopped["status"] == "paused" and "Change direction" in stopped["error"], stopped["error"]
            assert stopped["independent_result"] == failed
            assert len(s.model_admissions) == calls
            assert [(job["revision"], job["preset"]) for job in jobs] == [
                (1, "python-unittest"), (2, "python-unittest"), (2, "python-acceptance"), (2, "python-acceptance"),
            ]
            assert jobs[-1]["files"] == {**fixed["files"], _TEST: reviewer}
            _unpublished(s, stopped)
            queued = await s.store.agents.control(
                **owner, expected_revision=stopped["revision"], action="redirect",
                instruction="Blank labels must raise ValueError. Keep the repaired setup.",
            )
            assert queued["status"] == "queued" and not queued["error"] and "independent_result" not in queued
            assert _snapshot(s.store, **workspace) == fixed
            s.responses.extend([
                _answer("Recheck permitted calls."), _answer("Saved files confirmed."), _coding_status(),
                _CHALLENGE, _answer("Verified."), _coding_status(),
            ])
            assert await runtime.run_once()
            final = await s.store.agents.get(**owner)
            assert final["status"] == "completed" and not s.responses, final["error"]
            assert _snapshot(s.store, **workspace) == fixed
            assert jobs[-1]["files"][_TEST] == _REVIEWER
            author = [r for r in _content_requests(s) if r.get("format") == AUTHOR_FORMAT][-1]
            assert "Blank labels must raise ValueError" in _task_context(author)["directions"][-1]["instruction"]
            output, = final["outputs"]
            _, digest = archive_snapshot(fixed, "library.zip")
            assert hashlib.sha256(_output(s, output["file_id"]).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("interrupt_after_pin", [False, True])
async def test_resume_after_unusable_checks_reuses_repaired_project_and_only_runs_independent_tests(
    file_state, tmp_path, monkeypatch, interrupt_after_pin,
):
    s = file_state
    workspace, owner = await _project(s)
    fixed = {"revision": 2, "files": {**_FILES, _TEST: _FIX}}
    s.responses.extend([
        _answer("Verify the labels."), _answer(json.dumps(_CHOICE)),
        _answer("Corrected the setup input."), _coding_status(),
        _answer('{"source":"pass"}'), _answer('{"source":"pass"}'),
        _answer('{"scenario":[],"edge_case":[]}'),
    ])

    async def answer(job):
        if job["revision"] == 1:
            return _failure(job)
        if job["files"][_TEST] == _REVIEWER:
            if interrupt_after_pin and len(jobs) == 4:
                return {"error": "invalid_result"}
            return _independent(job)
        return _result(job, tests_run=2)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
        paused = await s.store.agents.get(**owner)
        assert paused["status"] == "paused" and "independent" in paused["error"].lower(), paused["error"]
        assert not s.responses and _author_formats(s) == [AUTHOR_FORMAT, AUTHOR_FORMAT, CASE_FORMAT]
        assert [step["status"] for step in paused["steps"]] == ["completed", "completed", "pending"]
        assert "independent_result" not in paused
        _unpublished(s, paused)
        assert _snapshot(s.store, **workspace) == fixed
        assert [(job["revision"], job["preset"]) for job in jobs] == [
            (1, "python-unittest"), (2, "python-unittest"), (2, "python-acceptance"),
        ]
        assert jobs[1]["files"] == jobs[2]["files"] == fixed["files"]
        _, digest = archive_snapshot(fixed, "library.zip")
        with _restart(s) as runtime:
            await s.store.agents.control(**owner, expected_revision=paused["revision"], action="resume")
            s.responses.extend([_CHALLENGE, _answer("Reviewed."), _coding_status()])
            assert await runtime.run_once()
            if interrupt_after_pin:
                stopped = await s.store.agents.get(**owner)
                assert stopped["status"] == "paused" and "independent_result" not in stopped
                _unpublished(s, stopped)
                await s.store.agents.control(**owner, expected_revision=stopped["revision"], action="resume")
                assert await runtime.run_once()
                assert jobs[3] == jobs[4]
            saved = await s.store.agents.get(**owner)
            assert saved["status"] == "completed" and not s.responses, saved["error"]
            assert _snapshot(s.store, **workspace) == fixed

    assert len(jobs) == (5 if interrupt_after_pin else 4)
    assert jobs[3]["revision"] == 2 and jobs[3]["preset"] == "python-acceptance"
    assert jobs[3]["files"] == {**fixed["files"], _TEST: _REVIEWER}
    assert _author_formats(s) == [AUTHOR_FORMAT, AUTHOR_FORMAT, CASE_FORMAT, AUTHOR_FORMAT]
    for key in ("test_result", "acceptance_result"):
        assert saved[key] == paused[key]
    result = saved["independent_result"]
    assert result["current"] and result["status"] == "passed" and result["revision"] == 2
    output, = saved["outputs"]
    assert output["workspace_revision"] == 2
    assert hashlib.sha256(_output(s, output["file_id"]).read_bytes()).hexdigest() == digest
