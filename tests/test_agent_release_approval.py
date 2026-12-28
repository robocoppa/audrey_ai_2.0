"""Owner approval covers one tested Python archive, including across recovery."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import contextmanager

import httpx
import pytest
from test_agent_action_recovery import _actions, _interrupt_next_tool
from test_agent_executor import (
    _answer,
    _coding_call,
    _coding_status,
    _content_requests,
    _file_call,
    _task_context,
)
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_python_release import _FILES, _output, _result
from test_agent_store import _control, _owner
from test_agent_test_worker import _worker
from test_coding_workspaces import _edit, _snapshot

from audrey.agent_code_snapshots import read_code_snapshot
from audrey.agent_runtime import AgentRuntime
from audrey.app_state import ApplicationStore
from audrey.app_state.agents import AgentTaskAccessError, AgentTaskConflictError

_SOURCE = {**_FILES, "counter.py": "def count(items): return len(items)\n"}
_REVIEW = "The prepared library counts both items."


async def _green(job):
    return _result(job, output="counted two")


def _unpublished(s, task):
    assert not task.get("outputs") and not task["result"]
    with s.store._lock:
        assert not s.store._conn.execute(
            "SELECT 1 FROM app_agent_outputs WHERE task_id=?", (task["id"],),
        ).fetchone()
    with s.files_db._lock:
        assert not s.files_db._conn.execute("SELECT 1 FROM uploads").fetchone()


@contextmanager
def _restart(s):
    path = s.store.path
    s.store.close()
    s.store = s.app.state.application_store = ApplicationStore(path)
    try:
        yield AgentRuntime(s.store.agents, s.executor)
    finally:
        s.store.close()


async def _pending(s, *, private=False, clarify=False, early_exports=False):
    if private:
        s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Counter", private_required=private)
    task = await s.store.agents.create(
        user_id=s.owner.user_id, project_id=project.project_id, coding_workspace=True,
        python_release="library.zip", require_release_approval=True,
        objective="Build and verify a library for counting items.", request_id="approval-1",
    )
    owner = {"user_id": s.owner.user_id, "task_id": task["id"]}
    runtime = AgentRuntime(s.store.agents, s.executor)
    if clarify:
        s.responses.append(_answer('{"input_request":"Which public function name should I keep?"}'))
        assert await runtime.run_once()
        waiting = await s.store.agents.get(**owner)
        assert waiting["status"] == "waiting_for_input" and not waiting.get("approval_pending")
        await s.store.agents.answer_input(
            **owner, expected_revision=waiting["revision"], request_id=waiting["input_requests"][0]["id"],
            answer="Keep count.",
        )
    s.responses.extend([
        _answer("Implement and verify a counter."),
        _coding_call(action="apply", expected_revision=0, changes=[
            {"path": path, "content": content} for path, content in _SOURCE.items()
        ]),
        _answer("Implemented and tested the library."),
    ])
    if early_exports:
        # A Review model knows the filename and tested revision. That is not an owner decision.
        s.responses.extend([
            _coding_call("create_file", format="zip", filename="library.zip", workspace_revision=1),
            _file_call(content="An alternate export"),
        ])
    s.responses.extend([_answer(_REVIEW), _coding_status()])
    assert await runtime.run_once()
    pending = await s.store.agents.get(**owner)
    assert pending["status"] == "paused" and pending["approval_pending"], (pending["error"], s.responses)
    assert pending["require_release_approval"] and not s.responses
    assert pending["test_result"]["status"] == pending["acceptance_result"]["status"] == "passed"
    assert "approval_report" not in json.dumps(pending) and _REVIEW not in json.dumps(pending)
    decision = pending["release_approval"]
    assert decision["status"] == "pending" and decision["current"] and decision["id"]
    assert decision["filename"] == "library.zip" and decision["revision"] == 1
    assert len(decision["sha256"]) == 64 and not decision.get("decided_at")
    assert not await runtime.run_once()
    assert not s.app.state.gate.pressure_snapshot()["in_use"]
    _unpublished(s, pending)
    return owner, pending


@pytest.mark.parametrize("private", [False, True])
async def test_approval_publishes_only_the_tested_archive_without_another_generation(
    file_state, tmp_path, monkeypatch, private,
):
    s = file_state
    async with _worker(tmp_path, monkeypatch, _green) as (jobs, _):
        owner, pending = await _pending(s, private=private, early_exports=True)
    assert [job["preset"] for job in jobs] == ["python-unittest", "python-acceptance"]
    decision = pending["release_approval"]
    calls = len(s.model_admissions)
    with _restart(s):
        assert await s.store.agents.get(**owner) == pending
        with pytest.raises(AgentTaskConflictError):
            await _control(s, pending, "resume")
        with pytest.raises(AgentTaskConflictError):
            await _control(s, pending, "approve", approval_id="another-request")
        other = await _owner(s.store, "other")
        with pytest.raises(AgentTaskAccessError):
            await _control(s, pending, "approve", approval_id=decision["id"], user_id=other.user_id)
        assert await s.store.agents.get(**owner) == pending
        approved = await _control(s, pending, "approve", approval_id=decision["id"])
        assert approved["status"] == "queued" and not approved.get("approval_pending")
        assert approved["release_approval"]["status"] == "approved"
        assert approved["release_approval"]["decided_at"]
        _unpublished(s, approved)
    with _restart(s) as runtime:
        assert await s.store.agents.get(**owner) == approved
        assert await runtime.run_once()
        saved = await s.store.agents.get(**owner)
        assert saved["status"] == "completed", saved["error"]
        assert saved["private_required"] is private and _REVIEW in saved["result"]
        assert saved["attempts"] == pending["attempts"]
        assert "Verified Python ZIP" in saved["result"]
        assert len(s.model_admissions) == calls
        output, = saved["outputs"]
        assert output["filename"] == decision["filename"] and output["workspace_revision"] == decision["revision"]
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
            response = await client.get(output["download_url"])
        assert response.status_code == 200 and response.content == _output(s, output["file_id"]).read_bytes()
        assert hashlib.sha256(response.content).hexdigest() == decision["sha256"]
        files = json.loads(read_code_snapshot(response.content))["files"]
        assert {f["path"]: f["content"] for f in files} == jobs[0]["files"] == jobs[1]["files"] == _SOURCE
        with pytest.raises(AgentTaskConflictError):
            await _control(s, saved, "approve", approval_id=decision["id"])
        assert not await runtime.run_once()


@pytest.mark.parametrize("when", ["before", "after"])
async def test_reverted_workspace_still_invalidates_release_approval(file_state, tmp_path, monkeypatch, when):
    s = file_state
    async with _worker(tmp_path, monkeypatch, _green):
        owner, pending = await _pending(s)
    decision = pending["release_approval"]
    calls = len(s.model_admissions)
    if when == "after":
        await _control(s, pending, "approve", approval_id=decision["id"])
    project = {"user_id": owner["user_id"], "project_id": pending["project_context"]["project_id"]}
    # Same bytes at revision 3 should not silently transfer permission from revision 1.
    _edit(s.store, **project, expected_revision=1, changes={"README.md": "Independent change"})
    _edit(s.store, **project, expected_revision=2, changes={"README.md": None})
    assert _snapshot(s.store, **project) == {"revision": 3, "files": _SOURCE}
    changed = await s.store.agents.get(**owner)
    assert not changed["release_approval"]["current"]
    if when == "before":
        with pytest.raises(AgentTaskConflictError):
            await _control(s, pending, "approve", approval_id=decision["id"])
    runtime = AgentRuntime(s.store.agents, s.executor)
    await runtime.run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] in {"paused", "failed"} and len(s.model_admissions) == calls
    _unpublished(s, saved)


@pytest.mark.parametrize("action", ["decline", "cancel", "cancel_after_approval"])
async def test_stopping_a_release_keeps_the_source_and_rejects_old_decisions(file_state, tmp_path, monkeypatch, action):
    s = file_state
    async with _worker(tmp_path, monkeypatch, _green):
        owner, pending = await _pending(s)
        decision_id = pending["release_approval"]["id"]
        if action == "decline":
            stopped = await _control(s, pending, "decline", approval_id=decision_id)
            assert stopped["release_approval"]["status"] == "declined"
        else:
            if action == "cancel_after_approval":
                pending = await _control(s, pending, "approve", approval_id=decision_id)
            stopped = await _control(s, pending, "cancel")
        assert stopped["status"] == "cancelled" and not stopped.get("approval_pending")
        runtime = AgentRuntime(s.store.agents, s.executor)
        assert not await runtime.run_once()
        _unpublished(s, stopped)
        source = _snapshot(s.store, user_id=owner["user_id"], project_id=pending["project_context"]["project_id"])
        assert source == {"revision": 1, "files": _SOURCE}
        queued = await _control(s, stopped, "rerun")
        assert queued["steps"][0] == stopped["steps"][0]
        s.responses.extend([_answer("Ready to publish."), _coding_status()])
        assert await runtime.run_once()
        new = await s.store.agents.get(**owner)
        assert new["status"] == "paused" and new["approval_pending"], new["error"]
        assert new["release_approval"]["id"] != decision_id
        with pytest.raises(AgentTaskConflictError):
            await _control(s, new, "approve", approval_id=decision_id)
        _unpublished(s, await s.store.agents.get(**owner))


async def test_redirect_replans_with_saved_answer_and_replaces_pending_approval(file_state, tmp_path, monkeypatch):
    s = file_state
    instruction = "Also document the function in README.md."
    async with _worker(tmp_path, monkeypatch, _green) as (jobs, _):
        owner, pending = await _pending(s, clarify=True)
        approval_id = pending["release_approval"]["id"]
        queued = await _control(s, pending, "redirect", instruction=instruction)
        assert queued["status"] == "queued" and not queued.get("approval_pending")
        assert queued["directions"][-1]["instruction"] == instruction
        assert queued["input_requests"] == pending["input_requests"]
        assert queued["objective"] == pending["objective"]
        assert all(step["status"] == "pending" for step in queued["steps"])
        assert "test_result" not in queued and "acceptance_result" not in queued
        assert _snapshot(s.store, user_id=owner["user_id"], project_id=pending["project_context"]["project_id"])["files"] == _SOURCE
        s.responses.extend([
            _answer("Document the existing counter and verify it again."),
            _coding_call(action="apply", expected_revision=1, changes=[{"path": "README.md", "content": "Use count(items)."}]),
            _answer("Added the documentation."), _answer("Documentation checked."), _coding_status(),
        ])
        index = len(_content_requests(s))
        with _restart(s) as runtime:
            assert await runtime.run_once()
            updated = await s.store.agents.get(**owner)
            assert updated["status"] == "paused" and updated["approval_pending"], updated["error"]
            assert updated["release_approval"]["id"] != approval_id
            assert updated["release_approval"]["revision"] == 2
            assert updated["release_approval"]["sha256"] != pending["release_approval"]["sha256"]
            # Change direction retires the original checks. The new Work
            # pass starts with its own baseline before editing the README.
            assert [job["revision"] for job in jobs] == [1, 1, 1, 1, 2, 2]
            work = _task_context(_content_requests(s)[index + 1])
            assert work["current_workspace"]["test_result"]["revision"] == 1
            assert work["acceptance_run"]["current"] and work["acceptance_run"]["status"] == "passed"
            assert jobs[-1]["files"] == {**_SOURCE, "README.md": "Use count(items)."}
            context = _task_context(_content_requests(s)[index])
            assert instruction in json.dumps(context) and "Keep count." in json.dumps(context)
            with pytest.raises(AgentTaskConflictError):
                await _control(s, updated, "approve", approval_id=approval_id)
            _unpublished(s, updated)


@pytest.mark.parametrize("when", ["pending", "committed"])
async def test_restart_during_approved_write_recovers_one_file_and_the_saved_review(
    file_state, tmp_path, monkeypatch, when,
):
    s = file_state
    async with _worker(tmp_path, monkeypatch, _green):
        owner, pending = await _pending(s)
    calls = len(s.model_admissions)
    queued = await _control(s, pending, "approve", approval_id=pending["release_approval"]["id"])

    async def stop_before_write(**kwargs):
        raise asyncio.CancelledError

    with monkeypatch.context() as scoped:
        if when == "pending":
            scoped.setattr(s.store.agents, "reserve_output", stop_before_write)
        else:
            _interrupt_next_tool(s, queued, scoped)
        with pytest.raises(asyncio.CancelledError):
            await AgentRuntime(s.store.agents, s.executor).run_once()
    interrupted = await s.store.agents.get(**owner)
    assert interrupted["status"] == "queued"
    identity = {"id": pending["id"], "user_id": s.owner.user_id}
    before = _actions(s.store, identity)
    assert before[-1]["state"] == when
    if when == "pending":
        _unpublished(s, interrupted)
    with _restart(s) as runtime:
        assert await runtime.run_once()
        saved = await s.store.agents.get(**owner)
        assert saved["status"] == "completed" and len(saved["outputs"]) == 1
        if when == "committed":
            assert saved["outputs"] == interrupted["outputs"]
        after = _actions(s.store, identity)
        assert [a["action_id"] for a in before] == [a["action_id"] for a in after]
        assert after[-1]["state"] == "committed"
        assert len(s.model_admissions) == calls and _REVIEW in saved["result"]


async def test_cancellation_after_delivery_starts_fences_the_pending_write(file_state, tmp_path, monkeypatch):
    s = file_state
    async with _worker(tmp_path, monkeypatch, _green):
        owner, pending = await _pending(s)
    await _control(s, pending, "approve", approval_id=pending["release_approval"]["id"])
    reserve = s.store.agents.reserve_output

    async def cancel_before_reservation(**kwargs):
        running = await s.store.agents.get(**owner)
        assert running["status"] == "running"
        await _control(s, running, "cancel")
        return await reserve(**kwargs)

    monkeypatch.setattr(s.store.agents, "reserve_output", cancel_before_reservation)
    runtime = AgentRuntime(s.store.agents, s.executor)
    assert await runtime.run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "cancelled" and saved["release_approval"]["status"] == "invalidated"
    assert not await runtime.run_once()
    _unpublished(s, saved)


async def test_rerun_of_completed_release_requires_a_new_decision_even_for_the_same_bytes(
    file_state, tmp_path, monkeypatch,
):
    s = file_state
    runtime = AgentRuntime(s.store.agents, s.executor)
    async with _worker(tmp_path, monkeypatch, _green) as (jobs, _):
        owner, first = await _pending(s)
        release = first["release_approval"]
        await _control(s, first, "approve", approval_id=release["id"])
        assert await runtime.run_once()
        completed = await s.store.agents.get(**owner)
        assert completed["status"] == "completed"
        await _control(s, completed, "rerun")
        s.responses.extend([_answer("No changes needed."), _coding_status(), _answer("Reviewed."), _coding_status()])
        assert await runtime.run_once()
    second = await s.store.agents.get(**owner)
    assert second["status"] == "paused" and second["approval_pending"]
    assert second["release_approval"]["id"] != release["id"]
    assert second["release_approval"]["sha256"] == release["sha256"]
    assert [job["revision"] for job in jobs] == [1, 1, 1, 1]
    assert not second["result"] and not second["outputs"][0]["current"]
    with pytest.raises(AgentTaskConflictError):
        await _control(s, second, "approve", approval_id=release["id"])
    await _control(s, second, "approve", approval_id=second["release_approval"]["id"])
    assert await runtime.run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and saved["outputs"] == completed["outputs"]
