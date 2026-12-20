"""Dispatch Python tests only from an authorized Agent's live, saved revision."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import pytest
from test_agent_executor import (
    _activity,
    _answer,
    _coding_call,
    _coding_status,
    _content_requests,
    _task_context,
)
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_test_receipts import _receipt
from test_coding_workspaces import _coding_task, _edit

from audrey import agent_test_worker
from audrey.agent_runtime import AgentRuntime
from audrey.tools.agent_coding_workspace import coding_workspace_handler, coding_workspace_scope


@asynccontextmanager
async def _worker(tmp_path, monkeypatch, answer):
    path = tmp_path / "worker.sock"
    received = []
    closed = asyncio.Event()

    async def handle(reader, writer):
        try:
            request = json.loads(await reader.readline())
            received.append(request)
            response = await answer(request)
            if response is not None:
                writer.write(json.dumps(response).encode() + b"\n")
                await writer.drain()
            await reader.read()
        finally:
            writer.close()
            closed.set()

    monkeypatch.setattr(agent_test_worker, "SOCKET", str(path))
    async with await asyncio.start_unix_server(handle, path=path, limit=2**21):
        yield received, closed


@pytest.mark.parametrize("private", [False, True])
async def test_agent_runs_current_revision_reviews_recorded_outcome_and_retests(file_state, tmp_path, monkeypatch, private):
    s = file_state
    if private:
        s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Counter", private_required=private)
    task = await s.store.agents.create(
        user_id=s.owner.user_id, project_id=project.project_id, coding_workspace=True,
        objective="Test and fix the library.", request_id="run-tests",
    )
    original = {"lib.py": "def count(xs): return 0", "tests.py": "import unittest"}
    updated = {**original, "lib.py": "def count(xs): return len(xs)"}
    s.responses.extend([
        _answer("Write, run and fix tests."),
        _coding_call(action="apply", expected_revision=0,
                     changes=[{"path": k, "content": v} for k, v in original.items()]),
        _coding_call(action="test", revision=1),
        _coding_call(action="replace", expected_revision=1, path="lib.py", old_text="0", new_text="len(xs)"),
        _answer("Fixed failing test."),
        _coding_call(action="test", revision=2), _answer("The tests now pass."), _coding_status(),
    ])

    async def answer(request):
        assert not s.app.state.gate.pressure_snapshot()["in_use"]
        if request["revision"] == 1:
            return _receipt(status="failed", exit_code=1, failures=1, output="DIAGNOSTIC " + '"' * 4080)
        return _receipt(revision=2, output="FRESH_RESULT")

    async with _worker(tmp_path, monkeypatch, answer) as (received, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    assert received == [
        {"preset": "python-unittest", "revision": 1, "files": original},
        {"preset": "python-unittest", "revision": 2, "files": updated},
    ]
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and not s.responses and not s.tool_requests
    receipt = saved["test_result"]
    assert receipt["current"] and receipt["status"] == "passed" and receipt["revision"] == 2
    plan, _, _, fix, _, review, report, check = _content_requests(s)
    assert "action=test" in json.dumps(plan["messages"])
    failure = json.loads(fix["messages"][-1]["content"])
    assert failure["status"] == "failed" and failure["truncated"]
    prior = _task_context(review)["current_workspace"]["test_result"]
    assert prior["status"] == "failed" and not prior["current"]
    assert json.loads(report["messages"][-1]["content"])["status"] == "passed"
    confirmed = _task_context(check)["current_workspace"]["test_result"]
    assert confirmed["current"] and confirmed["status"] == "passed" and "output" not in confirmed
    events = await _activity(s, task)
    assert "DIAGNOSTIC" not in str(events) and "FRESH_RESULT" not in str(events)


async def test_worker_requires_revision_and_refuses_extra_arguments_and_unavailable_socket(state, tmp_path, monkeypatch):
    app, task, _ = await _coding_task(state, "print(123)")
    monkeypatch.setattr(agent_test_worker, "SOCKET", str(tmp_path / "absent.sock"))
    with coding_workspace_scope(app=app, principal=state.owner, task=task):
        handle = coding_workspace_handler(user_id=state.owner.storage_namespace)
        for args in ({}, {"revision": 0}, {"revision": True}, {"revision": 1, "command": "anything"},
                     {"revision": 1, "path": "pkg/data.py"}, {"revision": 1, "files": {}}):
            assert (await handle({"action": "test", **args}))["error"] == "arguments_invalid"
        assert (await handle({"action": "test", "revision": 2}))["error"] == "workspace_changed"
        assert (await handle({"action": "test", "revision": 1}))["error"] == "test_worker_unavailable"
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert not saved.get("test_result")


@pytest.mark.parametrize("case", ["edit", "mismatch", "malformed", "cancel"])
async def test_worker_rejects_unconfirmed_or_stale_results_and_disconnects(state, tmp_path, monkeypatch, case):
    app, task, owner = await _coding_task(state, "print(123)")
    key = {"user_id": owner["user_id"], "task_id": task["id"]}

    async def answer(_request):
        if case == "edit":
            _edit(state.store, **owner, expected_revision=1, changes={"pkg/data.py": "print(456)"})
            return _receipt()
        if case == "mismatch":
            return _receipt(revision=2)
        if case == "cancel":
            current = await state.store.agents.get(**key)
            await state.store.agents.control(**key, action="cancel", expected_revision=current["revision"])
            return None
        return {"status": "passed", "revision": 1}

    async with _worker(tmp_path, monkeypatch, answer) as (_, closed):
        with coding_workspace_scope(app=app, principal=state.owner, task=task):
            handle = coding_workspace_handler(user_id=state.owner.storage_namespace)
            async with asyncio.timeout(3):
                if case == "cancel":
                    from audrey.agent_dispatch import AgentDispatchStoppedError
                    with pytest.raises(AgentDispatchStoppedError):
                        await handle({"action": "test", "revision": 1})
                else:
                    result = await handle({"action": "test", "revision": 1})
                    assert result["error"] == ("workspace_changed" if case == "edit" else "test_worker_unavailable")
                await closed.wait()
    assert not (await state.store.agents.get(**key)).get("test_result")
