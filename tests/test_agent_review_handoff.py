"""Exercise coding Review handoffs against the real task store and runtime."""

import asyncio

import pytest
from test_agent_independent_store import _PASS
from test_agent_independent_store import _save as _independent
from test_agent_repair_history import _tested
from test_agent_runtime import _get, _runtime
from test_agent_runtime import state as state
from test_agent_store import _control, _create, _lease, _step
from test_watch_store import _complete as _complete_watch
from test_watch_store import _create as _create_watch
from test_watch_store import _key as _watch_key

from audrey.agent_dispatch import (
    WORK_CHECKPOINT_NEXT_STEP_BYTES,
    AgentDispatchStoppedError,
    AgentReleaseApproval,
    AgentReviewRepair,
)
from audrey.app_state import ApplicationStore
from audrey.app_state.agent_actions import Command
from audrey.app_state.agents import AgentTaskConflictError
from audrey.app_state.transactions import write_transaction

_FINDING = "Inspect the repaired counter before delivery."


def _save_edit(state, project, lease):
    store = state.store
    with store._lock, write_transaction(store._conn):
        head = store.coding_workspaces.apply_locked(
            user_id=state.owner.user_id, project_id=project.project_id,
            expected_revision=0, changes={"lib.py": "answer = 42"},
        )
        store.agents.record_workspace_edit(store.agents._lease(**lease), head["revision"])


async def _handoff(state, *, edited=True, approval=False):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Counter")
    first = await _create(
        state, project_id=project.project_id, coding_workspace=True, objective="Check the counter.",
        python_release="library.zip" if approval else None, require_release_approval=approval,
        independent_acceptance=approval,
    )
    contender = None
    lease = None

    async def execute(current, stage):
        nonlocal contender, lease
        if stage != "review" or contender is not None:
            return f"Saved {stage}"
        lease = _lease(current)
        if edited:
            _save_edit(state, project, lease)
            if approval:
                _tested(state.store, lease, acceptance=True, failure=False)
                _independent(state.store, lease)
                _independent(state.store, lease, _PASS)
        state.clock.advance(1)
        contender = await _create(state, request_id="waiting-agent")
        state.clock.advance(1)
        return AgentReviewRepair(_FINDING, edited_revision=1 if edited else None)

    assert await _runtime(state, execute, max_attempts=1).run_once()
    saved = await _get(state, first)
    assert saved["status"] == "queued" and saved["attempts"] == 1, saved["error"]
    assert [step["status"] for step in saved["steps"]] == ["completed", "completed", "pending"]
    assert _FINDING not in repr(saved) and "yield_order" not in repr(saved)
    assert "review_continuation" not in saved["steps"][2]
    with pytest.raises(AgentTaskConflictError):
        await state.store.agents.reserve_operation(**lease, step_id="review")
    operations = state.store._conn.execute(
        "SELECT status FROM app_agent_operations WHERE task_id=? AND step_id='review'", (first["id"],),
    ).fetchall()
    assert [row[0] for row in operations] == ["committed"]
    return saved, contender


def _restart(state):
    state.store.close()
    state.store = ApplicationStore(state.path)
    state.store.agents._clock = state.clock


async def test_review_checkpoint_requires_a_drained_queue_and_one_reserved_operation(state):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Counter")
    task = await _create(state, project_id=project.project_id, coding_workspace=True)
    repo = state.store.agents
    current = await _step(state, await repo.claim(), "plan")
    lease = _lease(await _step(state, current, "research"))
    operation = await repo.reserve_operation(**lease, step_id="review")
    args = dict(**lease, operation_id=operation, finding="Review " + "detail " * 100 + "again.",
                edited_revision=None, reviewed_revision=0)
    with pytest.raises(AgentTaskConflictError):
        await repo.commit_review_checkpoint(**{**args, "operation_id": "unreserved"})
    action, = await repo.actions.ready(lease, "review", [Command("workspace_edit", {
        "action": "apply", "expected_revision": 0, "changes": [{"path": "lib.py", "content": "answer = 0"}],
    })])
    with pytest.raises(AgentDispatchStoppedError, match="pending"):
        await repo.commit_review_checkpoint(**args)
    assert not await repo.actions.reconcile(lease, action, failed=True)
    saved = await repo.commit_review_checkpoint(**args)
    assert saved == await repo.commit_review_checkpoint(**args)
    continuation = saved["steps"][2]["review_continuation"]
    assert continuation["revision"] == 0
    assert len(continuation["finding"].encode()) <= WORK_CHECKPOINT_NEXT_STEP_BYTES
    assert continuation["finding"].startswith("Review ") and continuation["finding"].endswith("again.")
    with pytest.raises(AgentTaskConflictError):
        await repo.commit_review_checkpoint(**{**args, "finding": "Replace the saved finding."})
    next_operation = await repo.reserve_operation(**lease, step_id="review")
    _save_edit(state, project, lease)
    latest = await repo.commit_review_checkpoint(
        **lease, operation_id=next_operation, finding=_FINDING, edited_revision=1,
    )
    with pytest.raises(AgentTaskConflictError):
        await repo.commit_review_checkpoint(**args)
    assert repo._lease(**lease)["steps"][2]["review_continuation"] == latest["steps"][2]["review_continuation"]
    public = await _get(state, task)
    assert "review_continuation" not in public["steps"][2] and next_operation not in repr(public)


@pytest.mark.parametrize("approval", [False, True])
async def test_waiting_agent_gets_next_turn_then_review_resumes_in_same_attempt(state, approval):
    first, second = await _handoff(state, approval=approval)
    _restart(state)
    seen = []

    async def execute(current, stage):
        seen.append((current["id"], stage, current.get("review_repair")))
        if current["id"] == first["id"] and approval:
            return AgentReleaseApproval(1, "Counter verified.")
        return f"Completed {stage}"

    runtime = _runtime(state, execute, max_attempts=1)
    assert await runtime.run_once()
    assert (await _get(state, second))["status"] == "completed"
    assert await _get(state, first) == first
    assert await runtime.run_once()
    assert seen == [
        (second["id"], "plan", None), (second["id"], "research", None), (second["id"], "review", None),
        (first["id"], "review", _FINDING),
    ]
    saved = await _get(state, first)
    assert saved["attempts"] == 1 and saved["steps"][:2] == first["steps"][:2]
    events = await state.store.agents.events(user_id=state.owner.user_id, task_id=first["id"])
    assert [(item["stage"], item["state"]) for item in reversed(events["items"]) if item["kind"] == "stage"] == [
        ("plan", "completed"), ("research", "completed"), ("review", "completed"),
    ]
    if approval:
        assert saved["status"] == "paused" and saved["approval_pending"] and not saved.get("outputs")
        assert saved["release_approval"]["revision"] == 1 and saved["release_approval"]["current"]
        with pytest.raises(AgentTaskConflictError):
            await _control(state, saved, "resume")
    else:
        assert saved["status"] == "completed" and saved["result"] == "Completed review"


async def test_uncontended_review_survives_worker_interruption_between_passes(state):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Counter")
    task = await _create(state, project_id=project.project_id, coding_workspace=True)
    seen = []

    async def execute(current, stage):
        if stage == "review":
            seen.append((current["attempts"], current.get("review_repair")))
            if len(seen) == 1:
                return AgentReviewRepair(_FINDING)
            if len(seen) == 2:
                raise asyncio.CancelledError
        return f"Completed {stage}"

    with pytest.raises(asyncio.CancelledError):
        await _runtime(state, execute).run_once()
    assert (await _get(state, task))["status"] == "queued"
    _restart(state)
    assert await _runtime(state, execute).run_once()
    assert seen == [(1, None), (1, _FINDING), (2, _FINDING)]
    assert (await _get(state, task))["status"] == "completed"


@pytest.mark.parametrize("edited", [False, True])
async def test_repeated_review_finding_or_revision_still_pauses_after_restart(state, edited):
    first, _ = await _handoff(state, edited=edited)
    _restart(state)
    seen = []

    async def execute(current, stage):
        if current["id"] == first["id"]:
            seen.append(current.get("review_repair"))
            if len(seen) == 1:
                return AgentReviewRepair("No further progress.", edited_revision=1 if edited else None)
        return f"Completed {stage}"

    runtime = _runtime(state, execute, max_attempts=1)
    assert await runtime.run_once() and await runtime.run_once()
    paused = await _get(state, first)
    assert seen == [_FINDING]
    assert paused["status"] == "paused" and "Review" in paused["error"]


@pytest.mark.parametrize("action", ["resume", "rerun", "redirect"])
async def test_owner_controls_keep_or_retire_the_pending_review(state, action):
    first, _ = await _handoff(state)
    stopped = await _control(state, first, "cancel" if action == "rerun" else "pause")
    assert stopped["status"] == ("cancelled" if action == "rerun" else "paused")
    _restart(state)
    seen = []

    async def execute(current, stage):
        if current["id"] == first["id"]:
            seen.append((stage, current.get("review_repair")))
        return f"Completed {stage}"

    runtime = _runtime(state, execute)
    assert await runtime.run_once() and not await runtime.run_once()
    assert not seen
    options = {"instruction": "Check the public interface instead."} if action == "redirect" else {}
    await _control(state, stopped, action, **options)
    assert await runtime.run_once()
    assert (await _get(state, first))["status"] == "completed"
    expected = [("plan", None), ("research", None)] if action == "redirect" else []
    assert seen == [*expected, ("review", _FINDING if action == "resume" else None)]


@pytest.mark.parametrize("worker", ["enabled", "unavailable", "disabled"])
async def test_review_offers_ready_watch_one_turn_and_resumes_without_waiting_on_disabled_worker(state, worker):
    state.store.watches._clock = state.clock
    watch = await _create_watch(state)
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Counter")
    task = await _create(state, project_id=project.project_id, coding_workspace=True)
    findings, wakes = [], []

    async def execute(current, stage):
        if stage == "review":
            findings.append(current.get("review_repair"))
            if len(findings) == 1:
                await state.store.watches.run_now(**_watch_key(state, watch))
                assert await state.store.watches.claim() is None
                return AgentReviewRepair(_FINDING)
        return f"Completed {stage}"

    wake = None if worker == "disabled" else lambda: wakes.append(True)
    runtime = _runtime(state, execute, max_attempts=1, wake_watches=wake)
    assert await runtime.run_once()
    if worker != "disabled":
        assert wakes == [True] and findings == [None]
        assert not await runtime.run_once()
        if worker == "enabled":
            run = await state.store.watches.claim()
            assert run["watch_id"] == watch["id"]
            state.clock.advance(5)
            assert not await runtime.run_once()
            await _complete_watch(state, run)
        else:
            state.clock.advance(5)
        assert await runtime.run_once()
    saved = await _get(state, task)
    assert saved["status"] == "completed" and saved["attempts"] == 1
    assert findings == [None, _FINDING]
