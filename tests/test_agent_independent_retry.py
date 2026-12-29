"""Recover an interrupted review without repeating a verified fixture repair."""
from __future__ import annotations

import hashlib
import json

import pytest
from test_agent_executor import _answer, _coding_status, _content_requests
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
