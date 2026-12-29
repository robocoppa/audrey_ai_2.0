"""A suite repair may reveal a missing acceptance module on an existing Project."""

from test_agent_executor import (
    _answer,
    _coding_call,
    _coding_status,
    _content_requests,
    _task_context,
)
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_existing_release import _FIXED, _existing, _passing
from test_agent_independent_acceptance import _CHALLENGE
from test_agent_python_release import _FILES, _implementation_failure, _proposal, _result
from test_agent_test_worker import _worker
from test_coding_workspaces import _snapshot

from audrey.agent_runtime import AgentRuntime


async def test_first_missing_replay_keeps_suite_fix_and_returns_to_work(file_state, tmp_path, monkeypatch):
    s = file_state
    files = {"counter.py": _FILES["counter.py"], "tests.py": _FILES["test_acceptance.py"]}
    workspace, owner = await _existing(s, files)
    s.responses.extend([
        _proposal(),
        _coding_call(action="apply", expected_revision=2, changes=[
            {"path": "test_acceptance.py", "content": _FIXED["test_acceptance.py"]},
        ]),
        _answer("Added the replay."), _CHALLENGE, _answer("Reviewed the counter."), _coding_status(),
    ])

    async def answer(job):
        if job["revision"] == 1:
            failure = _implementation_failure(job)
            failure["issues"][0]["test_id"] = "tests.py::Scenario.test_sequence"
            return failure
        if job["revision"] == 2:
            assert job["files"] == {**files, "counter.py": _FIXED["counter.py"]}
            if job["preset"] == "python-acceptance":
                return _result(job, status="no_tests", tests_run=0, exit_code=5)
            return _result(job)
        if job["preset"] == "python-unittest":
            return _result(job, tests_run=2)
        return await _passing(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, saved["error"]
    work = _task_context(_content_requests(s)[2])
    assert work["current_stage"] == "Work" and work["acceptance_run"]["status"] == "no_tests"
    assert "Create the missing test_acceptance.py" in work["next_work_step"]
    activity = await s.store.agents.events(**owner)
    repair, = [e["workspace"] for e in activity["items"] if e.get("workspace", {}).get("action") == "repair"]
    assert (repair["revision"], repair["outcome"], repair["check"], repair["tests_run"]) == (2, "saved", "suite", 1)
    assert [job["revision"] for job in jobs] == [1, 2, 2, 3, 3, 3]
    assert _snapshot(s.store, **workspace) == {"revision": 3, "files": {**files, **_FIXED}}
    assert [output["workspace_revision"] for output in saved["outputs"]] == [3]
