"""An owner's change of direction retires old decisions without erasing committed work."""
from __future__ import annotations

import asyncio
import json

import pytest
from test_agent_action_recovery import _actions, _interrupt_next_tool
from test_agent_executor import (
    _answer,
    _content_requests,
    _file_call,
    _progress_call,
    _step,
    _task_context,
)
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_store import _control, _lease

from audrey.agent_runtime import AgentRuntime
from audrey.app_state import ApplicationStore
from audrey.app_state.agents import AgentTaskConflictError


@pytest.mark.parametrize("action", ["resume", "redirect", "cancel"])
async def test_pause_in_a_batch_then_reopen_and_handle_the_unfinished_action(file_state, monkeypatch, action):
    s = file_state
    task = await _step(s, "research", objective="Prepare a schedule and export it.")
    owner = {"user_id": s.owner.user_id, "task_id": task["id"]}
    calls = [
        _progress_call("Inspection starts Friday."),
        _file_call(content="Original export from the old instruction"),
    ]
    s.responses.append(_answer(message={"tool_calls": [reply["message"]["tool_calls"][0] for reply in calls]}))
    with monkeypatch.context() as scoped:
        _interrupt_next_tool(s, task, scoped)
        with pytest.raises(asyncio.CancelledError):
            await s.executor(task, "research")
    repo = s.store.agents
    paused = await _control(s, await repo.get(**owner), "pause")
    assert [a["state"] for a in _actions(s.store, task)] == ["committed", "pending"]
    with pytest.raises(AgentTaskConflictError):
        await repo.checkpoint(**_lease(task), step_id="research", result="A late answer")
    assert paused == await repo.get(**owner)

    path = s.store.path
    s.store.close()
    s.store = s.app.state.application_store = ApplicationStore(path)
    repo = s.store.agents
    try:
        assert paused == await repo.get(**owner)
        instruction = "Keep Friday. Reply in chat only. Do not export any file."
        kwargs = {"instruction": instruction} if action == "redirect" else {}
        updated = await _control(s, paused, action, **kwargs)
        assert updated["steps"][1]["progress"]["note"] == "Inspection starts Friday."
        if action == "cancel":
            assert updated["status"] == "cancelled" and not await repo.claim()
            assert [a["state"] for a in _actions(s.store, task)] == ["committed"]
            return
        if action == "redirect":
            assert updated["directions"][0]["instruction"] == instruction
            assert all(step["status"] == "pending" for step in updated["steps"])
            assert [a["state"] for a in _actions(s.store, task)] == ["committed"]
            s.responses.append(_answer("Use the saved date and reply here."))
        else:
            assert updated["steps"][0] == paused["steps"][0]
        s.responses.extend([_answer("Friday schedule."), _answer("Inspection starts Friday.")])
        assert await AgentRuntime(repo, s.executor).run_once()
        completed = await repo.get(**owner)
        assert completed["status"] == "completed", completed["error"]
        assert completed["id"] == task["id"] and completed["objective"] == task["objective"]
        assert not s.responses
        if action == "resume":
            assert len(completed["outputs"]) == 1
            assert [a["state"] for a in _actions(s.store, task)] == ["committed", "committed"]
        else:
            assert not completed.get("outputs")
            requests = _content_requests(s)[1:]
            assert [_task_context(payload)["current_stage"] for payload in requests] == ["Plan", "Work", "Review"]
            assert all(_task_context(payload)["directions"] == updated["directions"] for payload in requests)
            assert "Original export from the old instruction" not in json.dumps(requests)
            assert _task_context(requests[1])["saved_progress"]["note"] == "Inspection starts Friday."
    finally:
        s.store.close()


async def test_superseded_instructions_never_run_and_committed_outputs_remain_owned(file_state):
    s = file_state
    task = await _step(s, "research", objective="Create a handout.")
    owner = {"user_id": s.owner.user_id, "task_id": task["id"]}
    s.responses.extend([_file_call(content="First draft"), _answer("Draft ready.")])
    assert await s.executor(task, "research")
    repo = s.store.agents
    first = await _control(s, await repo.get(**owner), "pause")
    output, = first["outputs"]
    assert output["current"]
    queued = await _control(s, first, "redirect", instruction="Use bullet points.")
    with pytest.raises(AgentTaskConflictError):
        await _control(s, first, "redirect", instruction="Stale change.")
    second = await _control(s, queued, "pause")
    last = await _control(s, second, "redirect", instruction="Use numbered steps instead.")
    assert [d["instruction"] for d in last["directions"]] == ["Use bullet points.", "Use numbered steps instead."]
    assert last["outputs"] == [{**output, "current": False}]
    assert last["id"] == first["id"] and not last["result"]
    s.responses.extend([_answer("List numbered steps."), _answer("1. Check in."), _answer("1. Check in.")])
    assert await AgentRuntime(repo, s.executor).run_once()
    result = await repo.get(**owner)
    assert result["status"] == "completed" and result["result"] == "1. Check in."
    assert result["outputs"] == last["outputs"]
    assert _task_context(_content_requests(s)[-1])["directions"] == last["directions"]
    assert (await _control(s, result, "rerun"))["directions"] == last["directions"]
