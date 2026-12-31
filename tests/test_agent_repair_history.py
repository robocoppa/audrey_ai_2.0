"""Rejected repair decisions belong to one failed release and earn no progress."""
from __future__ import annotations

import json

import pytest
from test_agent_store import _control, _create, _lease, _step
from test_agent_store import state as state
from test_agent_test_receipts import _failed, _issue, _receipt
from test_coding_workspaces import _edit

from audrey.agent_dispatch import RECENT_WORK_RESULTS
from audrey.agent_python_release import independent_diagnosis_required, release_repair
from audrey.app_state import ApplicationStore
from audrey.app_state.agent_actions import Command, executing
from audrey.app_state.agents import (
    AgentTaskAccessError,
    AgentTaskConflictError,
    AgentTaskContextError,
    AgentTaskError,
    AgentTaskLimitError,
)
from audrey.app_state.transactions import write_transaction


async def _release(state, *, stage="research", **options):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    owner = {"user_id": state.owner.user_id, "project_id": project.project_id}
    _edit(state.store, **owner, expected_revision=0, changes={"lib.py": "answer = 0"})
    await _create(state, **owner, coding_workspace=True, python_release="library.zip", **options)
    task = await _step(state, await state.store.agents.claim(), "plan")
    if stage == "review":
        task = await _step(state, task, "research")
    await state.store.agents.reserve_operation(**_lease(task), step_id=stage)
    return owner, _lease(task)


def _tested(store, lease, *, acceptance=False, revision=1, failure=True, **changes):
    result = _receipt(revision=revision, skipped=0, **(_failed(**changes) if failure else {}))
    replay = {**result, "preset": "python-acceptance"} if acceptance else None
    suite = _receipt(revision=revision, skipped=0) if acceptance else result
    with store._lock, write_transaction(store._conn):
        store.agents.record_workspace_test(
            store.agents._lease(**lease), suite, archive_sha256="f" * 64, acceptance=replay,
        )


def _feedback(candidate="d" * 64):
    return {"candidate": candidate, "outcome": "e" * 64, "detail": "private trial result",
            "changes": [{"path": "lib.py", "attempted_excerpt": "answer = 9"}],
            "checks": [{"check": "suite", "status": "failed", "issues": []}]}


async def _queue_trial(store, lease, key, *, stage="research", revision=1):
    edit = {"action": "replace", "expected_revision": revision, "path": "lib.py", "old_text": "0", "new_text": "9"}
    command = Command("workspace_repair", {"key": key, "edit": edit, "target_ids": [_issue()["test_id"]]})
    action, = await store.agents.actions.ready(lease, stage, [command])
    return action


async def _reject_trial(store, lease, key, *, feedback=None, **options):
    action = await _queue_trial(store, lease, key, **options)
    with store._lock, write_transaction(store._conn), executing(action):
        store.agents.actions.reject_repair_locked(store.agents._lease(**lease), feedback or _feedback())
    assert not await store.agents.actions.reconcile(lease, action, failed=True)


@pytest.mark.parametrize(("stage", "acceptance"), [("research", False), ("review", True)])
async def test_repair_history_is_private_bounded_and_survives_restart_and_retest(state, stage, acceptance):
    _, lease = await _release(state, stage=stage)
    repo = state.store.agents
    _tested(state.store, lease, acceptance=acceptance)
    identity = {"user_id": state.owner.user_id, "task_id": lease["task_id"]}
    public = await repo.get(**identity)
    before = repo._lease(**lease)
    keys = [f"{i:064x}" for i in range(RECENT_WORK_RESULTS + 2)]
    state.clock.advance(1)
    for key in keys:
        await _reject_trial(state.store, lease, key, stage=stage, feedback=_feedback(key))
    await repo.record_repair_rejection(**lease, stage=stage, revision=1, key=keys[-2])
    assert await repo.get(**identity) == public
    assert "tried_repairs" not in repr(public)
    saved = repo._lease(**lease)
    assert saved["active_seconds"] == before["active_seconds"] + 1
    for field in ("operations", "operation_base", "lease_expires_at"):
        assert saved[field] == before[field]
    expected = tuple(keys[-RECENT_WORK_RESULTS:])
    repair = release_repair(saved, 1, stage)
    assert repair.tried_repairs == repair.rejected_candidates == expected
    assert repair.failed_trials == tuple(_feedback(key) for key in keys[-4:])
    assert all(row == {"stage": stage, "kind": "workspace_repair", "state": "rejected"}
               for row in repo.actions.receipts_locked(saved, limit=64))
    state.clock.advance(61)
    reopened = ApplicationStore(state.store.path)
    try:
        reopened.agents._clock = state.clock
        resumed = await reopened.agents.claim()
        assert release_repair(resumed, 1, stage).failed_trials == repair.failed_trials
        _tested(reopened, _lease(resumed), acceptance=acceptance, output="changed console", duration_ms=11)
        retested = release_repair(reopened.agents._lease(**_lease(resumed)), 1, stage)
        assert retested.tried_repairs == retested.rejected_candidates == expected
        assert retested.failed_trials == repair.failed_trials
        with pytest.raises(AgentTaskConflictError):
            await reopened.agents.record_repair_rejection(**lease, stage=stage, revision=1, key=keys[-1])
    finally:
        reopened.close()


async def test_independent_feedback_tracks_the_active_diagnosis_only(state):
    # This module also supplies the release fixtures to the independent store tests.
    from test_agent_independent_store import _PASS, _save

    store = state.store
    _, lease = await _release(state, stage="review", independent_acceptance=True)
    _tested(store, lease, acceptance=True, failure=False)
    _save(store, lease)
    failed = {**_PASS, **_failed()}
    _save(store, lease, failed)
    await _reject_trial(store, lease, "a" * 64, stage="review")
    await _reject_trial(store, lease, "b" * 64, stage="review")
    _save(store, lease, {**failed, "duration_ms": 456})
    current = store.agents._lease(**lease)
    assert "failed_trials" not in current["steps"][1]["release_check"]
    repair = release_repair(current, 1, "review")
    assert repair.independent and repair.tried_repairs == ("a" * 64, "b" * 64)
    assert repair.failed_trials == (_feedback(),)
    assert repair.rejected_candidates == ("d" * 64,)
    _save(store, lease, {**failed, "issues": [_issue(exception="ValueError", kind="error")],
                         "errors": 1, "failures": 0})
    current = store.agents._lease(**lease)
    assert independent_diagnosis_required(current, 1) and not release_repair(current, 1, "review")
    check = current["steps"][1]["independent_check"]
    assert not any(check.get(key) for key in ("tried_repairs", "failed_trials", "rejected_candidates"))


async def test_feedback_and_queue_retirement_are_atomic_across_a_handoff(state):
    store = state.store
    _, lease = await _release(state)
    repo = store.agents
    _tested(store, lease)
    key = "b" * 64
    action = await _queue_trial(store, lease, key)
    with pytest.raises(InterruptedError), store._lock, write_transaction(store._conn), executing(action):
        repo.actions.reject_repair_locked(repo._lease(**lease), _feedback())
        raise InterruptedError
    assert await repo.actions.ready(lease, "research") == [action]
    repair = release_repair(repo._lease(**lease), 1, "research")
    assert not (repair.tried_repairs or repair.failed_trials or repair.rejected_candidates)
    with store._lock, write_transaction(store._conn), executing(action):
        repo.actions.reject_repair_locked(repo._lease(**lease), _feedback())
    # Simulate losing the native reply, so reconcile never runs.
    assert not await repo.actions.ready(lease, "research")
    operation_id = await repo.reserve_operation(**lease, step_id="research")
    await _create(state, user_id=state.other.user_id, request_id="waiting")
    assert await repo.yield_after_repair(
        **lease, operation_id=operation_id, stage="research", revision=1, watches_enabled=False, rejected_key=key,
    )
    claims = [await repo.claim(), await repo.claim()]
    resumed = next(c for c in claims if c["id"] == lease["task_id"])
    assert release_repair(resumed, 1, "research").failed_trials == (_feedback(),)


async def test_optional_feedback_cannot_exhaust_step_storage_on_rejection_or_later_save(state):
    store = state.store
    _, lease = await _release(state)
    repo = store.agents
    _tested(store, lease)
    with store._lock, write_transaction(store._conn):
        record = repo._lease(**lease)
        size = len(json.dumps(record["steps"], ensure_ascii=False).encode())
        # Leave room for the strategy and candidate digest but no attempt body.
        record["steps"][0]["result"] += "é" * ((200000 - size - 240) // 2)
        repo._save(record)
    await _reject_trial(store, lease, "b" * 64)
    repair = release_repair(repo._lease(**lease), 1, "research")
    assert not repair.failed_trials and repair.rejected_candidates == ("d" * 64,)
    with store._lock, write_transaction(store._conn):
        record = repo._lease(**lease)
        record["steps"][0]["result"] += "x" * 100
        repo._save(record)
    repair = release_repair(repo._lease(**lease), 1, "research")
    assert not repair.rejected_candidates and repair.tried_repairs == ("b" * 64,)


async def test_changed_failure_success_or_new_workspace_expires_rejections(state):
    owner, lease = await _release(state)
    repo = state.store.agents
    request = dict(**lease, stage="research", revision=1, key="a" * 64)
    with pytest.raises(AgentTaskConflictError):
        await repo.record_repair_rejection(**request)
    _tested(state.store, lease)
    await _reject_trial(state.store, lease, request["key"])
    _tested(state.store, lease, issues=[_issue(test_id="tests.py::Scenario.test_other")])
    repair = release_repair(repo._lease(**lease), 1, "research")
    assert not (repair.tried_repairs or repair.failed_trials or repair.rejected_candidates)
    await repo.record_repair_rejection(**request)
    _tested(state.store, lease, acceptance=True, failure=False)
    assert "tried_repairs" not in repo._lease(**lease)["steps"][1]["release_check"]
    with pytest.raises(AgentTaskConflictError):
        await repo.record_repair_rejection(**request)
    _tested(state.store, lease)
    await repo.record_repair_rejection(**request)
    _edit(state.store, **owner, expected_revision=1, changes={"lib.py": "answer = 2"})
    with pytest.raises(AgentTaskConflictError):
        await repo.record_repair_rejection(**request)
    _tested(state.store, lease, revision=2)
    assert not release_repair(repo._lease(**lease), 2, "research").tried_repairs


async def test_review_revert_clears_decisions_even_if_it_cannot_renew_progress(state):
    owner, lease = await _release(state, stage="review")
    repo = state.store.agents
    _edit(state.store, **owner, expected_revision=1, changes={"lib.py": "answer = 2"})
    _tested(state.store, lease, revision=2)
    await _reject_trial(state.store, lease, "a" * 64, stage="review", revision=2)
    before = repo._lease(**lease)
    with state.store._lock, write_transaction(state.store._conn):
        state.store.coding_workspaces.apply_locked(
            **owner, expected_revision=2, changes={"lib.py": "answer = 0"},
        )
        repo.record_workspace_edit(repo._lease(**lease), 3)
    saved = repo._lease(**lease)
    assert not {"tried_repairs", "failed_trials", "rejected_candidates"}.intersection(saved["steps"][1]["release_check"])
    assert saved["operation_base"] == before["operation_base"]
    assert release_repair(saved, 3, "review").action == "test"


async def test_manual_pause_keeps_rejected_options_for_current_diagnosis(state):
    _, lease = await _release(state)
    repo = state.store.agents
    _tested(state.store, lease)
    await _reject_trial(state.store, lease, "b" * 64)
    current = await repo.get(user_id=state.owner.user_id, task_id=lease["task_id"])
    stopped = await _control(state, current, "pause")
    await _control(state, stopped, "resume")
    claimed = await repo.claim()
    assert release_repair(claimed, 1, "research").tried_repairs == ("b" * 64,)
    assert release_repair(claimed, 1, "research").failed_trials == (_feedback(),)


@pytest.mark.parametrize("action", ["resume", "rerun", "redirect"])
async def test_explicit_owner_control_reopens_repair_options(state, action):
    _, lease = await _release(state)
    repo = state.store.agents
    _tested(state.store, lease)
    await _reject_trial(state.store, lease, "b" * 64)
    stop = repo.fail if action == "rerun" else repo.pause_stalled
    stopped = await stop(**lease, error="Stopped.")
    await _control(state, stopped, action, instruction="Try another approach" if action == "redirect" else None)
    claimed = await repo.claim()
    assert all(key not in repr(claimed["steps"]) for key in ("tried_repairs", "failed_trials", "rejected_candidates"))
    assert ("test_result" in claimed) == (action != "redirect")


async def test_repair_history_rejects_untrusted_keys_and_inactive_stages(state):
    _, lease = await _release(state)
    repo = state.store.agents
    _tested(state.store, lease)
    request = dict(**lease, stage="research", revision=1, key="a" * 64)
    for change in ({"key": "A" * 64}, {"key": "secret"}, {"key": 1}, {"stage": "plan"},
                   {"stage": "review"}, {"revision": True}, {"revision": 2}):
        with pytest.raises(AgentTaskError):
            await repo.record_repair_rejection(**{**request, **change})
    assert "tried_repairs" not in repo._lease(**lease)["steps"][1]["release_check"]


@pytest.mark.parametrize(("boundary", "error"), [
    ("owner", AgentTaskAccessError), ("context", AgentTaskContextError), ("budget", AgentTaskLimitError),
])
async def test_repeated_rejection_still_checks_authority_and_budget(state, boundary, error):
    owner, lease = await _release(state, limits={"max_active_seconds": 5})
    repo = state.store.agents
    _tested(state.store, lease)
    request = dict(**lease, stage="research", revision=1, key="c" * 64)
    await repo.record_repair_rejection(**request)
    if boundary == "owner":
        with state.store._lock, write_transaction(state.store._conn):
            state.store._conn.execute("UPDATE app_users SET status='disabled' WHERE user_id=?", (owner["user_id"],))
    elif boundary == "context":
        await state.store.projects.update(**owner, instructions="New instructions.")
    else:
        state.clock.advance(5)
    with pytest.raises(error):
        await repo.record_repair_rejection(**request)
