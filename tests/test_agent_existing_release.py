"""Verified Python ZIP work starts from the existing Project's tested revision."""
from __future__ import annotations

import asyncio
import zipfile

import pytest
from test_agent_action_recovery import _interrupt_next_tool
from test_agent_executor import (
    _answer,
    _coding_call,
    _coding_status,
    _content_requests,
    _task_context,
)
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_independent_acceptance import _CHALLENGE, _REVIEWER, _independent
from test_agent_python_release import _FILES, _implementation_failure, _output, _proposal, _result
from test_agent_release_approval import _restart
from test_agent_test_worker import _worker
from test_coding_workspaces import _edit, _snapshot

from audrey.agent_runtime import AgentRuntime

_FIXED = {**_FILES, "counter.py": "def count(items): return len(items)\n"}


async def _existing(s, files):
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Counter")
    workspace = {"user_id": s.owner.user_id, "project_id": project.project_id}
    _edit(s.store, **workspace, expected_revision=0, changes=files)
    task = await s.store.agents.create(
        **workspace, coding_workspace=True, python_release="library.zip", independent_acceptance=True,
        objective="Verify the existing counter library. Fix any implementation error and preserve the tests.",
        request_id="baseline",
    )
    s.responses.append(_answer("Test the saved library and fix any failing behavior."))
    return workspace, {"user_id": s.owner.user_id, "task_id": task["id"]}


def _finish(s):
    s.responses.extend([
        _answer("Verified the library."), _coding_status(),
        _CHALLENGE, _answer("Reviewed the tested counter."), _coding_status(),
    ])


async def _passing(job):
    if job["files"]["test_acceptance.py"] == _REVIEWER:
        return _independent(job)
    return _result(job)


async def test_existing_green_release_gives_first_work_call_current_receipts_once(file_state, tmp_path, monkeypatch):
    s = file_state
    workspace, owner = await _existing(s, _FIXED)
    _finish(s)
    async with _worker(tmp_path, monkeypatch, _passing) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, saved["error"]
    work = _task_context(_content_requests(s)[1])
    assert work["current_stage"] == "Work"
    for receipt in (work["current_workspace"]["test_result"], work["acceptance_run"]):
        assert receipt["current"] and receipt["revision"] == 1 and receipt["status"] == "passed"
    assert [job["preset"] for job in jobs] == ["python-unittest", "python-acceptance", "python-acceptance"]
    assert jobs[0]["files"] == jobs[1]["files"] == _FIXED
    assert jobs[2]["files"]["test_acceptance.py"] == _REVIEWER
    assert _snapshot(s.store, **workspace) == {"revision": 1, "files": _FIXED}
    assert saved["outputs"][0]["workspace_revision"] == 1


@pytest.mark.parametrize("restart", [False, True])
async def test_existing_failure_goes_straight_to_repair_even_after_lost_acknowledgement(
    file_state, tmp_path, monkeypatch, restart,
):
    s = file_state
    workspace, owner = await _existing(s, _FILES)
    s.responses.append(_proposal())
    _finish(s)

    async def answer(job):
        assert not s.app.state.gate.pressure_snapshot()["in_use"]
        if job["revision"] == 1:
            assert len(_content_requests(s)) == 1  # Only Plan has run.
            return _implementation_failure(job)
        return await _passing(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        runtime = AgentRuntime(s.store.agents, s.executor)
        if restart:
            with monkeypatch.context() as scoped:
                _interrupt_next_tool(s, {"id": owner["task_id"]}, scoped)
                with pytest.raises(asyncio.CancelledError):
                    await runtime.run_once()
            paused = await s.store.agents.get(**owner)
            assert paused["status"] == "queued" and paused["test_result"]["status"] == "failed"
            assert _snapshot(s.store, **workspace) == {"revision": 1, "files": _FILES}
            with _restart(s) as resumed:
                assert await resumed.run_once()
                saved = await s.store.agents.get(**owner)
        else:
            assert await runtime.run_once()
            saved = await s.store.agents.get(**owner)

    assert saved["status"] == "completed" and not s.responses, saved["error"]
    repair = _content_requests(s)[1]
    assert repair["format"]["title"] == "_ReleaseEdit" and not repair.get("tools")
    context = _task_context(repair)
    assert context["revision"] == 1 and context["implementation"] == {"counter.py": [_FILES["counter.py"]]}
    assert context["tests"] == {"test_acceptance.py": [_FILES["test_acceptance.py"]]}
    assert [(job["revision"], job["preset"]) for job in jobs] == [
        (1, "python-unittest"), (2, "python-unittest"), (2, "python-acceptance"), (2, "python-acceptance"),
    ]
    assert jobs[0]["files"] == _FILES
    assert jobs[1]["files"] == jobs[2]["files"] == _FIXED
    assert jobs[3]["files"]["test_acceptance.py"] == _REVIEWER
    assert saved["independent_result"]["current"] and saved["independent_result"]["revision"] == 2
    output, = saved["outputs"]
    assert output["workspace_revision"] == 2
    with zipfile.ZipFile(_output(s, output["file_id"])) as archive:
        assert {path: archive.read(path).decode() for path in archive.namelist()} == _FIXED


async def test_restart_rechecks_changed_project_before_using_an_old_failure(file_state, tmp_path, monkeypatch):
    s = file_state
    workspace, owner = await _existing(s, _FILES)
    _finish(s)

    async def answer(job):
        if job["revision"] == 1:
            return _implementation_failure(job)
        return await _passing(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        with monkeypatch.context() as scoped, pytest.raises(asyncio.CancelledError):
            _interrupt_next_tool(s, {"id": owner["task_id"]}, scoped)
            await AgentRuntime(s.store.agents, s.executor).run_once()
        _edit(s.store, **workspace, expected_revision=1, changes={"counter.py": _FIXED["counter.py"]})
        with _restart(s) as resumed:
            assert await resumed.run_once()
            saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, saved["error"]
    work = _task_context(_content_requests(s)[1])
    assert work["current_workspace"]["test_result"]["revision"] == 2
    assert work["current_workspace"]["test_result"]["current"] and "repair_source" not in work
    assert [job["revision"] for job in jobs] == [1, 2, 2, 2]
    assert saved["outputs"][0]["workspace_revision"] == 2


async def test_unavailable_baseline_prevents_work_and_preserves_existing_tree(file_state, tmp_path, monkeypatch):
    s = file_state
    workspace, owner = await _existing(s, _FILES)
    monkeypatch.setattr("audrey.agent_test_worker.SOCKET", str(tmp_path / "missing.sock"))
    monkeypatch.setattr("audrey.agent_test_worker._RETRY_DELAY", 0)
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "paused" and "test worker" in saved["error"]
    assert not saved.get("outputs") and "test_result" not in saved
    assert len(_content_requests(s)) == 1
    assert _snapshot(s.store, **workspace) == {"revision": 1, "files": _FILES}


async def test_missing_tests_on_existing_tree_can_be_added_in_work(file_state, tmp_path, monkeypatch):
    s = file_state
    workspace, owner = await _existing(s, {"counter.py": _FIXED["counter.py"]})
    s.responses.append(_coding_call(action="apply", expected_revision=1, changes=[
        {"path": "test_acceptance.py", "content": _FIXED["test_acceptance.py"]},
    ]))
    s.responses.append(_answer("Saved tests."))
    s.responses.extend([_CHALLENGE, _answer("Reviewed the tested counter."), _coding_status()])

    async def answer(job):
        if job["revision"] == 1:
            return _result(job, status="no_tests", tests_run=0, exit_code=5)
        return await _passing(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, saved["error"]
    work = _task_context(_content_requests(s)[1])
    assert work["current_workspace"]["test_result"]["status"] == "no_tests"
    assert "Create the missing test_acceptance.py" in work["next_work_step"]
    assert [job["revision"] for job in jobs] == [1, 2, 2, 2]
    assert _snapshot(s.store, **workspace) == {"revision": 2, "files": _FIXED}


async def test_workspace_changed_during_baseline_stops_before_any_repair(file_state, tmp_path, monkeypatch):
    s = file_state
    workspace, owner = await _existing(s, _FILES)

    async def answer(job):
        _edit(s.store, **workspace, expected_revision=1, changes={"counter.py": _FIXED["counter.py"]})
        return _implementation_failure(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "failed" and "Project changed" in saved["error"]
    assert not saved.get("outputs") and "test_result" not in saved
    assert len(_content_requests(s)) == len(jobs) == 1
    assert _snapshot(s.store, **workspace) == {"revision": 2, "files": _FIXED}
