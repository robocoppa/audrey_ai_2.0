"""Action boundaries under competing workers, rollbacks and user controls."""
from __future__ import annotations

import json
import sqlite3

import pytest
from test_agent_repair_history import _release, _tested
from test_agent_store import _control, _create, _lease, _step
from test_agent_store import state as state
from test_agent_test_receipts import _receipt
from test_coding_workspaces import _coding_task, _snapshot

from audrey.agent_dispatch import AgentDispatchStoppedError, AgentStalledError
from audrey.agent_python_release import archive_snapshot
from audrey.agent_workflow import AgentWorkflow
from audrey.app_state.agent_actions import Command, executing
from audrey.app_state.agents import AgentTaskConflictError
from audrey.app_state.transactions import write_transaction
from audrey.tools.agent_coding_workspace import coding_workspace_handler, coding_workspace_scope
from audrey.tools.dispatch import ToolResult


async def _work(state):
    await _create(state)
    tasks = state.store.agents
    task = await _step(state, await tasks.claim(), "plan")
    await tasks.reserve_operation(**_lease(task), step_id="research")
    return task


def _rows(state):
    return [dict(row) for row in state.store._conn.execute("SELECT * FROM app_agent_actions ORDER BY action_id")]


def _calls(*commands):
    return [{"id": str(i), "function": {"name": "coding_workspace", "arguments": args}}
            for i, args in enumerate(commands)]


@pytest.mark.parametrize("resume", [False, True])
async def test_failed_review_test_promotes_next_edit_and_retires_speculative_writes(state, resume):
    store = state.store
    owner, lease = await _release(state, stage="review")
    workflow = AgentWorkflow(store.agents.actions, lease=lease, stage="review", tools={"coding_workspace"}, coding=True)
    edit = {"action": "replace", "expected_revision": 1, "path": "lib.py", "old_text": "0", "new_text": "42"}
    calls = _calls({"action": "test", "revision": 1}, edit, {**edit, "expected_revision": 2},
                   {"action": "test", "revision": 3})

    async def dispatch(call):
        if call["function"]["arguments"] == {"action": "test", "revision": 1}:
            _tested(store, lease)
        else:
            assert call["function"]["arguments"] == edit
            trial = store.agents.actions.active_repair()
            assert trial["investigation"] and trial["edit"] == edit and trial["target_ids"] == []
            assert len(bytes.fromhex(trial["key"])) == 32
            assert [row["state"] for row in _rows(state)] == ["committed", "pending", "rejected", "rejected"]
            candidate, digest = archive_snapshot({"revision": 2, "files": {"lib.py": "answer = 42"}}, "library.zip")
            suite = _receipt(revision=2, skipped=0)
            with store._lock, write_transaction(store._conn):
                store.agents.commit_workspace_repair_locked(
                    store.agents._lease(**lease), candidate, suite=suite, digest=digest,
                    acceptance={**suite, "preset": "python-acceptance"}, independent=None,
                )
        return ToolResult("coding_workspace", call.get("id"), "{}", 0, False)

    if resume:
        await store.agents.actions.ready(lease, "review", [workflow._command(call) for call in calls])
        await workflow.resume(dispatch)
    else:
        results = await workflow.dispatch_release_model_batch(calls, dispatch)
        assert [result.is_error for result in results] == [False, False, True, True]
        assert all(json.loads(result.content)["error"] == "prior_repair_trial" for result in results[2:])
    assert _snapshot(store, **owner)["revision"] == 2
    assert all(row["arguments_json"] is None for row in _rows(state))


async def test_repair_commit_cannot_bypass_discovery_floor(state):
    store = state.store
    owner, lease = await _release(state, stage="review")
    _tested(store, lease, tests_run=22)
    actions = store.agents.actions
    edit = {"action": "append", "expected_revision": 1, "path": "lib.py", "new_text": "\n"}
    pending, = await actions.ready(lease, "review", [Command("workspace_edit", edit)])
    trial = await actions.promote_review_edit(lease, pending)
    candidate, digest = archive_snapshot({"revision": 2, "files": {"lib.py": "answer = 0\n"}}, "library.zip")
    suite = _receipt(revision=2, status="failed", exit_code=1, tests_run=12, errors=2, skipped=0)
    with pytest.raises(AgentTaskConflictError, match="down from 22"), store._lock, write_transaction(store._conn), executing(trial):
        store.agents.commit_workspace_repair_locked(
            store.agents._lease(**lease), candidate, suite=suite, digest=digest, acceptance=None, independent=None,
        )
    assert _snapshot(store, **owner) == {"revision": 1, "files": {"lib.py": "answer = 0"}}
    assert await actions.ready(lease, "review") == [trial]


async def test_review_resume_promotes_pending_edit_once_and_reuses_key_on_retry(state):
    store = state.store
    _, lease = await _release(state, stage="review")
    _tested(store, lease, acceptance=True)
    actions = store.agents.actions
    edit = {"action": "append", "expected_revision": 1, "path": "lib.py", "new_text": "\n"}
    await actions.ready(lease, "review", [Command("workspace_edit", edit), Command("workspace_test", {"revision": 2})])
    workflow = AgentWorkflow(actions, lease=lease, stage="review", tools={"coding_workspace"}, coding=True)
    trials = []

    async def dispatch(call):
        assert call["function"]["arguments"] == edit
        trials.append(actions.active_repair())
        error = "timeout" if len(trials) == 1 else "repair_rejected"
        return ToolResult("coding_workspace", None, json.dumps({"error": error}), 0, True)

    with pytest.raises(AgentStalledError):
        await workflow.resume(dispatch)
    pending, = await actions.ready(lease, "review")
    assert pending.command.kind == "workspace_repair" and pending.command.arguments == trials[0]
    await workflow.resume(dispatch)
    assert trials == [pending.command.arguments] * 2
    assert all(row["state"] == "rejected" and row["arguments_json"] is None for row in _rows(state))


@pytest.mark.parametrize(("stage", "revision"), [("research", 1), ("review", 0)])
async def test_work_and_stale_edits_keep_normal_tool_feedback(state, stage, revision):
    _, lease = await _release(state, stage=stage)
    _tested(state.store, lease)
    actions = state.store.agents.actions
    workflow = AgentWorkflow(actions, lease=lease, stage=stage, tools={"coding_workspace"}, coding=True)
    edit = {"action": "append", "expected_revision": revision, "path": "lib.py", "new_text": "\n"}

    async def dispatch(call):
        assert actions.active_repair() is None
        return ToolResult("coding_workspace", call["id"], '{"error":"workspace_changed"}', 0, True)

    result, = await workflow.dispatch_release_model_batch(_calls(edit), dispatch)
    assert json.loads(result.content)["error"] == "workspace_changed"
    assert _rows(state)[0]["kind"] == "workspace_edit"


async def test_receipt_write_failure_rolls_back_revision_and_retains_command(state):
    app, task, owner = await _coding_task(state, "initial", stage="review")
    tasks = state.store.agents
    args = {"path": "pkg/data.py", "action": "append", "new_text": " change", "expected_revision": 1}
    action, = await tasks.actions.ready(_lease(task), "review", [Command("workspace_edit", args)])
    state.store._conn.execute(
        "CREATE TRIGGER interrupt_receipt AFTER UPDATE ON app_agent_actions "
        "BEGIN SELECT RAISE(ABORT, 'lost receipt'); END"
    )
    with coding_workspace_scope(app=app, principal=state.owner, task=task):
        edit = coding_workspace_handler(user_id=state.owner.storage_namespace)
        with executing(action), pytest.raises(sqlite3.IntegrityError, match="lost receipt"):
            await edit(args)
        assert _snapshot(state.store, **owner) == {"revision": 1, "files": {"pkg/data.py": "initial"}}
        assert await tasks.actions.ready(_lease(task), "review") == [action]
        state.store._conn.execute("DROP TRIGGER interrupt_receipt")
        with executing(action):
            assert (await edit(args))["revision"] == 2
        assert not await tasks.actions.ready(_lease(task), "review")
        receipt, = _rows(state)
        assert receipt["state"] == "committed" and receipt["arguments_json"] is None
        assert json.loads(receipt["receipt_json"]) == {"revision": 2, "changed": True}


async def test_ordered_queue_survives_pause_and_prevents_premature_transitions(state):
    task = await _work(state)
    tasks = state.store.agents
    commands = [Command("save_progress", {"note": note}) for note in ("one", "two")]
    first, second = await tasks.actions.ready(_lease(task), "research", commands)
    with pytest.raises(AgentDispatchStoppedError):
        await tasks.actions.ready(_lease(task), "research", commands)
    with executing(second), pytest.raises(AgentDispatchStoppedError):
        await tasks.save_work_progress(**_lease(task), note="two")
    with pytest.raises(AgentDispatchStoppedError):
        await tasks.checkpoint(**_lease(task), step_id="research", result="premature")
    with pytest.raises(AgentDispatchStoppedError):
        await tasks.request_input(**_lease(task), step_id="research", question="premature?")
    public = await tasks.get(user_id=task["user_id"], task_id=task["id"])
    assert "progress" not in public["steps"][1]
    paused = await _control(state, public, "pause")
    with pytest.raises(AgentTaskConflictError):
        await tasks.actions.ready(_lease(task), "research")
    await _control(state, paused, "resume")
    resumed = await tasks.claim()
    queue = await tasks.actions.ready(_lease(resumed), "research")
    assert [item.action_id for item in queue] == [first.action_id, second.action_id]
    assert queue[0].fence > first.fence
    with executing(first), pytest.raises(AgentDispatchStoppedError):
        await tasks.save_work_progress(**_lease(resumed), note="one")
    for action in queue:
        with executing(action):
            await tasks.save_work_progress(**_lease(resumed), **action.command.arguments)
    assert not await tasks.actions.ready(_lease(resumed), "research")
    with executing(queue[-1]), pytest.raises(AgentDispatchStoppedError):
        await tasks.save_work_progress(**_lease(resumed), note="two")
    completed = await _step(state, resumed, "research")
    assert completed["steps"][1]["progress"]["note"] == "two"
    completed = await _step(state, completed, "review")
    saved = await tasks.complete(**_lease(completed), result="Done")
    assert len(_rows(state)) == 2
    await _control(state, saved, "rerun")
    assert not _rows(state)


async def test_history_pruning_preserves_unfinished_work_and_drops_saved_arguments(state):
    task = await _work(state)
    tasks = state.store.agents
    commands = [Command("save_progress", {"note": f"private {i}"}) for i in range(67)]
    queued = await tasks.actions.ready(_lease(task), "research", commands)
    for action in queued[:-1]:
        with executing(action):
            await tasks.save_work_progress(**_lease(task), **action.command.arguments)
    assert await tasks.actions.ready(_lease(task), "research") == queued[-1:]
    rows = _rows(state)
    assert len(rows) == 65 and rows[0]["action_id"] == queued[2].action_id
    assert "private" not in str(rows[:-1])
    with state.store._lock:
        recent = tasks.actions.receipts_locked(tasks._lease(**_lease(task)))
    assert len(recent) == 8 and all(item["state"] == "committed" for item in recent)
    assert "private" not in str(recent)


@pytest.mark.parametrize("stop", ["cancel", "fail", "purge"])
async def test_abandoned_commands_never_run_on_explicit_restart(state, stop):
    task = await _work(state)
    tasks = state.store.agents
    await tasks.actions.ready(_lease(task), "research", [Command("save_progress", {"note": "discard"})])
    if stop == "purge":
        await state.store.purge_local_user_data(user_id=task["user_id"])
    elif stop == "fail":
        stopped = await tasks.fail(**_lease(task), error="Stopped")
    else:
        current = await tasks.get(user_id=task["user_id"], task_id=task["id"])
        stopped = await _control(state, current, "cancel")
    assert not _rows(state)
    if stop != "purge":
        await _control(state, stopped, "rerun")
        resumed = await tasks.claim()
        assert not await tasks.actions.ready(_lease(resumed), "research")


async def test_queue_only_persists_valid_native_intents_and_requires_real_commits(state):
    task = await _work(state)
    tasks = state.store.agents
    workflow = AgentWorkflow(tasks.actions, lease=_lease(task), stage="research",
                             tools={"save_progress", "web_search", "calculate"}, coding=False)
    calls = [{"id": str(i), "function": {"name": name, "arguments": args}} for i, (name, args) in enumerate([
        ("web_search", {"query": "external"}), ("calculate", {"expression": "1+2"}),
        ("save_progress", {"unexpected": "untrusted"}), ("save_progress", '{"note":"pending"}'),
    ])]

    async def dispatch(call):
        fn = call["function"]
        return ToolResult(fn["name"], call["id"], '{"saved":true}', 0.001, False)

    with pytest.raises(AgentDispatchStoppedError, match="without a saved receipt"):
        await workflow.dispatch_batch(calls, dispatch)
    pending, = _rows(state)
    assert pending["state"] == "pending" and json.loads(pending["arguments_json"]) == {"note": "pending"}
    assert "external" not in str(pending)
    disabled = AgentWorkflow(tasks.actions, lease=_lease(task), stage="research", tools=set(), coding=False)
    with pytest.raises(AgentDispatchStoppedError, match="no longer available"):
        await disabled.resume(dispatch)


async def test_coding_batch_checks_the_whole_capability_set_before_queueing(state):
    _, task, _ = await _coding_task(state, "initial", stage="review")
    workflow = AgentWorkflow(state.store.agents.actions, lease=_lease(task), stage="review",
                             tools={"coding_workspace"}, coding=True)
    calls = [
        {"function": {"name": "coding_workspace", "arguments": {
            "action": "append", "expected_revision": 1, "path": "pkg/data.py", "new_text": "# change",
        }}},
        {"function": {"name": "unavailable", "arguments": {}}},
    ]

    async def unexpected(call):
        pytest.fail("No part of the batch can run")

    with pytest.raises(AgentStalledError, match="outside this stage"):
        await workflow.dispatch_release_model_batch(calls, unexpected)
    assert not _rows(state)
