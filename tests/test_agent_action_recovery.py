"""Agent recovery after a tool commits but the worker loses the acknowledgement."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from test_agent_executor import (
    _activity,
    _answer,
    _coding_call,
    _coding_status,
    _content_requests,
    _file_call,
    _progress_call,
    _step,
    _task_context,
)
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_runtime import _get
from test_agent_store import _create
from test_agent_test_receipts import _failed, _issue, _receipt
from test_agent_test_worker import _worker
from test_coding_workspaces import _edit, _snapshot
from test_watch_store import _complete as _complete_watch
from test_watch_store import _create as _create_watch
from test_watch_store import _key as _watch_key

from audrey.agent_runtime import AgentRuntime
from audrey.app_state import ApplicationStore
from audrey.app_state.agent_actions import Command, executing
from audrey.app_state.transactions import write_transaction
from audrey.tools.agent_coding_workspace import coding_workspace_handler, coding_workspace_scope


def _actions(store, task):
    with store._lock:
        return [dict(row) for row in store._conn.execute(
            "SELECT action_id, state, arguments_json, receipt_json FROM app_agent_actions "
            "WHERE task_id=? AND user_id=? ORDER BY action_id", (task["id"], task["user_id"]),
        )]


def _interrupt_next_tool(s, task, monkeypatch, *, skip=0):
    """Stop between a native write and its activity acknowledgement."""
    finish = s.store.agents.finish_event

    async def interrupt_after_write(**kwargs):
        nonlocal skip
        event = next(row for row in await _activity(s, task) if row["seq"] == kwargs["seq"])
        if event["kind"] == "tool":
            assert kwargs["state"] == "completed"
            if not skip:
                raise asyncio.CancelledError
            skip -= 1
        await finish(**kwargs)

    monkeypatch.setattr(s.store.agents, "finish_event", interrupt_after_write)


@pytest.mark.parametrize("scenario", ["progress-and-file", "workspace-edits", "intervening-edit"])
@pytest.mark.parametrize("private", [False, True])
async def test_expired_worker_resumes_only_the_unfinished_action_before_inference(file_state, monkeypatch, scenario, private):
    s = file_state
    coding = scenario != "progress-and-file"
    stale = scenario == "intervening-edit"
    if private:
        s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Continuity", private_required=private)
    task = await _step(s, "research", project_id=project.project_id, coding_workspace=coding)
    first, second = "first_private_marker", "second_private_marker"
    if coding:
        calls = [
            _coding_call(action="apply", expected_revision=0, changes=[{"path": "labels.txt", "content": first}]),
            _coding_call(action="append", expected_revision=1, path="labels.txt", new_text=second),
        ]
    else:
        calls = [_progress_call(first), _file_call(content=second)]
    tools = [reply["message"]["tool_calls"][0] for reply in calls]
    s.responses.append(_answer(message={"tool_calls": tools}))

    # No stage failure, yield, checkpoint or explicit retry gets recorded.
    _interrupt_next_tool(s, task, monkeypatch)
    with pytest.raises(asyncio.CancelledError):
        await s.executor(task, "research")
    before = _actions(s.store, task)
    assert [row["state"] for row in before] == ["committed", "pending"]
    assert before[0]["arguments_json"] is None and first not in before[0]["receipt_json"]
    assert second in before[1]["arguments_json"]
    assert len(_content_requests(s)) == 1
    assert second not in json.dumps(await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"]))

    path = s.store.path
    s.store.close()
    reopened = ApplicationStore(path)
    s.store = s.app.state.application_store = reopened
    try:
        expired = dt.datetime.fromisoformat(task["lease_expires_at"]) + dt.timedelta(seconds=1)
        reopened.agents._clock = lambda: expired
        owner = {"user_id": s.owner.user_id, "project_id": project.project_id}
        if stale:
            with reopened._lock, write_transaction(reopened._conn):
                reopened.coding_workspaces.apply_locked(
                    **owner, expected_revision=1, changes={"labels.txt": "Independent edit"},
                )
        resumed = await reopened.agents.claim()
        assert resumed["private_required"] is private
        assert resumed["id"] == task["id"] and resumed["fence"] > task["fence"]
        assert resumed["current_step"] == "research" and resumed["steps"][0] == task["steps"][0]
        await reopened.agents.reserve_operation(**AgentRuntime._lease(resumed), step_id="research")
        s.responses.append(_answer("The revision changed." if stale else "Both actions are complete."))
        if coding:
            s.responses.append(_coding_status())
        await s.executor(resumed, "research")

        after = _actions(reopened, task)
        assert [row["action_id"] for row in after] == [row["action_id"] for row in before]
        assert after[0] == before[0]
        expected_states = ["committed", "rejected" if stale else "committed"]
        assert [row["state"] for row in after] == expected_states
        assert all(row["arguments_json"] is None for row in after)
        events = [e for e in await _activity(s, task) if e["kind"] == "tool"]
        assert [e["tool"] for e in events] == [call["function"]["name"] for call in tools]
        assert [e["attempt"] for e in events] == [task["attempts"], resumed["attempts"]]
        assert [e["state"] for e in events] == ["completed", "failed" if stale else "completed"]
        assert events[1]["duration_ms"] is not None
        context = _task_context(_content_requests(s)[1])
        assert context["saved_work"] == {"plan": "Saved plan"}
        receipts = context["recent_action_receipts"]
        assert [row["state"] for row in receipts] == expected_states
        assert [row["kind"] for row in receipts] == (
            ["workspace_edit", "workspace_edit"] if coding else ["save_progress", "create_file"]
        )
        metadata = json.dumps([events, receipts, after])
        assert first not in metadata and second not in metadata
        assert not s.tool_requests
        if coding:
            with reopened._lock:
                head = reopened.coding_workspaces.snapshot_locked(**owner)
            assert head == {"revision": 2, "files": {"labels.txt": "Independent edit" if stale else first + second}}
            assert context["current_workspace"]["revision"] == 2
        else:
            assert context["saved_progress"]["note"] == first
            output, = context["current_output_files"]
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
                response = await client.get(output["download_url"])
            assert response.status_code == 200 and response.text == second
    finally:
        reopened.close()


@pytest.mark.parametrize("scenario", ["untested", "queued-test", "tested", "other-writer", "new-suite"])
async def test_work_rechecks_its_saved_repair_before_resuming_inference(file_state, tmp_path, monkeypatch, scenario):
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Saved repair")
    owner = {"user_id": s.owner.user_id, "project_id": project.project_id}
    source = {"lib.py": "count = 1", "tests.py": "import unittest"}
    if scenario == "new-suite":
        s.responses.extend([
            _coding_call(action="apply", expected_revision=0,
                         changes=[{"path": path, "content": text} for path, text in source.items()]),
            _coding_call(action="test", revision=1),
        ])
    else:
        _edit(s.store, **owner, expected_revision=0, changes=source)
    task = await _step(s, "research", project_id=project.project_id, coding_workspace=True,
                       objective="Correct the count and verify the repair.")
    edit = _coding_call(action="replace", path="lib.py", expected_revision=1, old_text="1", new_text="2")
    if scenario in {"queued-test", "tested"}:
        test = _coding_call(action="test", revision=2)
        edit["message"]["tool_calls"].extend(test["message"]["tool_calls"])
    s.responses.append(edit)
    before_restart = len(s.responses)

    async def answer(request):
        if request["revision"] == 1:
            return _receipt(**_failed(output="Original failure", skipped=0))
        return _receipt(revision=request["revision"], skipped=0)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        # Lose the process after the baseline and edit, or just after the retest.
        _interrupt_next_tool(s, task, monkeypatch, skip=2 if scenario in {"tested", "new-suite"} else 1)
        with pytest.raises(asyncio.CancelledError):
            await s.executor(task, "research")
        assert [job["revision"] for job in jobs] == ([1, 2] if scenario == "tested" else [1])
        path = s.store.path
        s.store.close()
        s.store = s.app.state.application_store = ApplicationStore(path)
        try:
            expired = dt.datetime.fromisoformat(task["lease_expires_at"]) + dt.timedelta(seconds=1)
            s.store.agents._clock = lambda: expired
            stale = scenario == "other-writer"
            if stale:
                _edit(s.store, **owner, expected_revision=2, changes={"lib.py": "count = 3"})
            s.responses.extend([_answer("Checked saved work."), _coding_status(), _answer("Reviewed."), _coding_status()])
            assert await AgentRuntime(s.store.agents, s.executor).run_once()
            saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
            assert saved["status"] == "completed" and saved["attempts"] == 2 and not s.responses, saved["error"]
            context = _task_context(_content_requests(s)[before_restart])
            result = context["current_workspace"]["test_result"]
            assert [job["revision"] for job in jobs] == ([1] if stale else [1, 2])
            assert _snapshot(s.store, **owner)["revision"] == (3 if stale else 2)
            receipts = context["recent_action_receipts"]
            if scenario == "new-suite":
                assert receipts[0]["kind"] == "workspace_edit" and receipts[0]["revision"] == 1
                receipts = receipts[1:]
            assert [row["kind"] for row in receipts] == (
                ["workspace_test", "workspace_edit"] + ([] if stale else ["workspace_test"])
            )
            if stale:
                assert not result["current"] and "output" not in result
            else:
                assert result["current"] and result["revision"] == 2 and result["status"] == "passed"
                assert receipts[-1]["status"] == "passed" and receipts[-1]["revision"] == 2
                assert jobs[1]["files"] == {**source, "lib.py": "count = 2"}
                assert "failure_locations" not in context
        finally:
            s.store.close()


@pytest.mark.parametrize("stage", ["Work", "Review"])
@pytest.mark.parametrize("case", ["edit", "edit-and-retest", "watch"])
async def test_waiting_job_runs_after_a_saved_repair_without_replaying_actions(
    file_state, tmp_path, monkeypatch, stage, case,
):
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Shared turns")
    owner = dict(user_id=s.owner.user_id, project_id=project.project_id)
    _edit(s.store, **owner, expected_revision=0, changes={"lib.py": "count = 1", "tests.py": "import unittest"})
    first = await _create(s, project_id=project.project_id, coding_workspace=True,
                          coding_permissions=["edit", "test"], objective="Fix the count and check the tests.")
    edit = _coding_call(action="replace", path="lib.py", expected_revision=1, old_text="1", new_text="2")
    tested = case == "edit-and-retest"
    if tested:
        test = _coding_call(action="test", revision=2)
        edit["message"]["tool_calls"].extend(test["message"]["tool_calls"])
    s.responses.append(_answer("Plan once."))
    if stage == "Review":
        s.responses.extend([_answer("Inspect the count."), _coding_status()])
    s.responses.append(edit)
    waiting = None
    wake = asyncio.Event()

    async def answer(request):
        nonlocal waiting
        if request["revision"] == 1:
            if case == "watch":
                waiting = await _create_watch(s)
                await s.store.watches.run_now(**_watch_key(s, waiting))
                assert await s.store.watches.claim() is None
            else:
                waiting = await _create(s, request_id="waiting", objective="Write a greeting.")
            assert await s.store.agents.claim() is None
            return _receipt(**_failed(skipped=0))
        return _receipt(revision=request["revision"], skipped=0)

    runtime = AgentRuntime(s.store.agents, s.executor, max_attempts=1, wake_watches=wake.set if case == "watch" else None)
    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await runtime.run_once()
        pending = await _get(s, first)
        assert pending["status"] == "queued" and pending["attempts"] == 1, pending["error"]
        assert [step["status"] for step in pending["steps"]] == [
            "completed", "completed" if stage == "Review" else "pending", "pending",
        ]
        assert [job["revision"] for job in jobs] == ([1, 2] if tested else [1])
        assert _snapshot(s.store, **owner)["revision"] == 2
        assert not s.responses
        if case == "watch":
            assert wake.is_set()
            run = await s.store.watches.claim()
            assert run["watch_id"] == waiting["id"] and not await runtime.run_once()
            await _complete_watch(s, run)
        else:
            s.responses.extend([_answer("Greet."), _answer("Hi."), _answer("Hello.")])
            assert await runtime.run_once()
            assert (await _get(s, waiting))["status"] == "completed"
        assert await _get(s, first) == pending
        resumed = len(_content_requests(s))
        if stage == "Work":
            s.responses.extend([_answer("Saved the repair."), _coding_status()])
        s.responses.extend([_answer("Verified."), _coding_status()])
        assert await runtime.run_once()
        done = await _get(s, first)
        assert done["status"] == "completed" and done["attempts"] == 1 and not s.responses, done["error"]
        assert [job["revision"] for job in jobs] == [1, 2]
        context = _task_context(_content_requests(s)[resumed])
        assert context["current_stage"] == stage
        result = context["current_workspace"]["test_result"]
        assert result["current"] and result["revision"] == 2 and result["status"] == "passed"
        assert [(r["kind"], r["revision"]) for r in context["recent_action_receipts"]] == [
            ("workspace_test", 1), ("workspace_edit", 2), ("workspace_test", 2),
        ]


@pytest.mark.parametrize("case", ["alone", "read", "rejected", "no-suite"])
async def test_saved_edit_keeps_the_turn_when_a_handoff_would_lose_feedback_or_is_unneeded(
    file_state, tmp_path, monkeypatch, case,
):
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Preserve results")
    source = {"lib.py": "count = 1"}
    if case != "no-suite":
        source["tests.py"] = "import unittest"
    _edit(s.store, user_id=s.owner.user_id, project_id=project.project_id, expected_revision=0, changes=source)
    task = await _create(s, project_id=project.project_id, coding_workspace=True,
                         coding_permissions=["edit", "test"], objective="Fix the count.")
    if case != "alone":
        await _create(s, request_id="waiting", objective="Write a greeting.")
    edit = _coding_call(action="replace", path="lib.py", expected_revision=1, old_text="1", new_text="2")
    if case in {"read", "rejected"}:
        extra = (_coding_call(action="read", revision=2, path="lib.py") if case == "read"
                 else _coding_call(action="append", path="lib.py", expected_revision=1, new_text="3"))
        edit["message"]["tool_calls"].extend(extra["message"]["tool_calls"])
    s.responses.extend([_answer("Plan."), edit, _answer("Changed the count."), _answer("Checked."), _coding_status()])

    async def answer(request):
        if request["revision"] == 1:
            return _receipt(**_failed(skipped=0))
        return _receipt(revision=2, skipped=0)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
        saved = await _get(s, task)
        assert saved["status"] == "completed" and not s.responses, saved["error"]
        assert [job["revision"] for job in jobs] == ([] if case == "no-suite" else [1, 2])
        feedback = json.loads(_content_requests(s)[2]["messages"][-1]["content"])
        if case == "read":
            assert feedback["text"] == "count = 2"
        elif case == "rejected":
            assert feedback["error"] == "workspace_changed"
        else:
            assert feedback["changed"] and feedback["revision"] == 2


@pytest.mark.parametrize("edited", [False, True], ids=["same-revision", "changed-revision"])
async def test_tests_only_worker_resumes_failed_baseline_only_for_matching_revision(state, tmp_path, monkeypatch, edited):
    s = state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Counter")
    owner = {"user_id": s.owner.user_id, "project_id": project.project_id}
    _edit(s.store, **owner, expected_revision=0, changes={"lib.py": "count = 1", "tests.py": "import unittest"})
    task = await _create(s, **owner, coding_workspace=True, coding_permissions=["test"],
                         objective="Run the saved tests and report failures.")
    s.responses.extend([_answer("Run the suite."), _answer("One failure."), _coding_status(),
                        _answer("One failed assertion."), _coding_status()])

    async def failed_test(request):
        return _receipt(**_failed(revision=request["revision"], output="private console output"))

    async with _worker(tmp_path, monkeypatch, failed_test) as (requests, _):
        with monkeypatch.context() as patch, pytest.raises(asyncio.CancelledError):
            _interrupt_next_tool(s, task, patch)
            await AgentRuntime(s.store.agents, s.executor).run_once()
        queued = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
        assert queued["status"] == "queued" and queued["test_result"]["status"] == "failed"
        if edited:
            _edit(s.store, **owner, expected_revision=1, changes={"lib.py": "count = 2"})
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and saved["attempts"] == 2 and not s.responses
    assert [request["revision"] for request in requests] == ([1, 2] if edited else [1])
    context = _task_context(_content_requests(s)[1])
    test = context["current_workspace"]["test_result"]
    assert test["current"] and test["revision"] == (2 if edited else 1)
    assert test["status"] == "failed" and test["issues"] == [_issue()]
    receipt = context["recent_action_receipts"][0]
    assert receipt["kind"] == "workspace_test" and receipt["state"] == "committed"
    assert receipt["status"] == "failed" and receipt["revision"] == 1
    assert "private" not in json.dumps(receipt)


@pytest.mark.parametrize("restarted", [True, False])
async def test_rejected_edit_invalidates_following_writes_even_if_revision_number_matches(state, restarted):
    s = state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Two writers")
    owner = {"user_id": s.owner.user_id, "project_id": project.project_id}
    task = await _step(s, "research", project_id=project.project_id, coding_workspace=True)
    _edit(s.store, **owner, expected_revision=0, changes={"labels.txt": "another writer"})
    edits = [
        _coding_call(action="apply", expected_revision=0, changes=[{"path": "labels.txt", "content": "ours"}]),
        _coding_call(action="append", expected_revision=1, path="labels.txt", new_text=" unintended"),
    ]
    calls = [reply["message"]["tool_calls"][0] for reply in edits]
    if restarted:
        await s.store.agents.actions.ready(AgentRuntime._lease(task), "research", [
            Command("workspace_edit", call["function"]["arguments"]) for call in calls
        ])
    else:
        s.responses.append(_answer(message={"tool_calls": calls}))
    s.responses.extend([_answer("Source changed."), _coding_status()])
    await s.executor(task, "research")
    assert [a["state"] for a in _actions(s.store, task)] == ["rejected", "rejected"]
    assert "prior_edit_rejected" in _actions(s.store, task)[1]["receipt_json"]
    tools = [event for event in await _activity(s, task) if event["kind"] == "tool"]
    assert len(tools) == 1 and tools[0]["state"] == "failed"
    with s.store._lock:
        assert s.store.coding_workspaces.snapshot_locked(**owner) == {
            "files": {"labels.txt": "another writer"}, "revision": 1,
        }


async def test_lost_tool_reply_reloads_actual_save_without_another_attempt(file_state, monkeypatch):
    from audrey.tools import agent_progress

    s = file_state
    task = await _create(s)
    handler = agent_progress.agent_progress_handler

    def lose_reply(**kwargs):
        save = handler(**kwargs)

        async def timeout_after_write(args):
            assert (await save(args))["saved"]
            raise TimeoutError

        return timeout_after_write

    monkeypatch.setattr(agent_progress, "agent_progress_handler", lose_reply)
    calls = [reply["message"]["tool_calls"][0] for reply in (_progress_call("saved"), _file_call())]
    s.responses.extend([_answer("Plan"), _answer(message={"tool_calls": calls}), _answer("Work"), _answer("Review")])
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and saved["attempts"] == 1
    resumed = _content_requests(s)[2]
    assert not any(message["role"] == "tool" for message in resumed["messages"])
    assert _task_context(resumed)["saved_progress"]["note"] == "saved"
    assert len(_task_context(resumed)["current_output_files"]) == 1
    events = [e for e in await _activity(s, task) if e["kind"] == "tool"]
    assert [(e["tool"], e["state"]) for e in events] == [("save_progress", "completed"), ("create_file", "completed")]


@pytest.mark.parametrize("kind", ["workspace_edit", "workspace_test", "create_file"])
async def test_noop_cannot_authorize_a_later_revision_from_another_writer(file_state, kind, monkeypatch):
    run_tests = AsyncMock()
    monkeypatch.setattr("audrey.tools.agent_coding_workspace.run_workspace_tests", run_tests)
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Revision guard")
    owner = {"user_id": s.owner.user_id, "project_id": project.project_id}
    _edit(s.store, **owner, expected_revision=0, changes={"labels.txt": "original"})
    task = await _step(s, "research", project_id=project.project_id, coding_workspace=True)
    args = {
        "workspace_edit": {"action": "append", "expected_revision": 2, "path": "labels.txt", "new_text": "unwanted"},
        "workspace_test": {"action": "test", "revision": 2},
        "create_file": {"format": "zip", "workspace_revision": 2, "filename": "unwanted.zip"},
    }[kind]
    noop = {"action": "apply", "expected_revision": 1, "changes": [{"path": "labels.txt", "content": "original"}]}
    action, _ = await s.store.agents.actions.ready(AgentRuntime._lease(task), "research", [
        Command("workspace_edit", noop), Command(kind, args),
    ])

    with coding_workspace_scope(app=s.app, principal=s.owner, task=task), executing(action):
        result = await coding_workspace_handler(user_id=s.owner.storage_namespace)(noop)
        assert result["revision"] == 1
    _edit(s.store, **owner, expected_revision=1, changes={"labels.txt": "someone else's edit"})
    s.responses.extend([_answer("An unrelated edit prevented completion."), _coding_status()])
    await s.executor(task, "research")
    assert [a["state"] for a in _actions(s.store, task)] == ["committed", "rejected"]
    run_tests.assert_not_awaited()
    assert not _task_context(_content_requests(s)[0])["current_output_files"]
    with s.store._lock:
        assert s.store.coding_workspaces.snapshot_locked(**owner)["revision"] == 2
