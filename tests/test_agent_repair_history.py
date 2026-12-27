"""Rejected repair decisions belong to one failed release and earn no progress."""
from __future__ import annotations

import pytest
from test_agent_store import _control, _create, _lease, _step
from test_agent_store import state as state
from test_agent_test_receipts import _failed, _issue, _receipt
from test_coding_workspaces import _edit

from audrey.agent_dispatch import RECENT_WORK_RESULTS
from audrey.agent_python_release import release_repair
from audrey.app_state import ApplicationStore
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
    for key in [*keys, keys[-2]]:
        await repo.record_repair_rejection(**lease, stage=stage, revision=1, key=key)
    assert await repo.get(**identity) == public
    assert "tried_repairs" not in repr(public)
    saved = repo._lease(**lease)
    assert saved["active_seconds"] == before["active_seconds"] + 1
    for field in ("operations", "operation_base", "lease_expires_at"):
        assert saved[field] == before[field]
    expected = tuple(keys[-RECENT_WORK_RESULTS:])
    assert release_repair(saved, 1, stage).tried_repairs == expected
    state.clock.advance(61)
    reopened = ApplicationStore(state.store.path)
    try:
        reopened.agents._clock = state.clock
        resumed = await reopened.agents.claim()
        assert release_repair(resumed, 1, stage).tried_repairs == expected
        _tested(reopened, _lease(resumed), acceptance=acceptance, output="changed console", duration_ms=11)
        assert release_repair(reopened.agents._lease(**_lease(resumed)), 1, stage).tried_repairs == expected
        with pytest.raises(AgentTaskConflictError):
            await reopened.agents.record_repair_rejection(**lease, stage=stage, revision=1, key=keys[-1])
    finally:
        reopened.close()


async def test_changed_failure_success_or_new_workspace_expires_rejections(state):
    owner, lease = await _release(state)
    repo = state.store.agents
    request = dict(**lease, stage="research", revision=1, key="a" * 64)
    with pytest.raises(AgentTaskConflictError):
        await repo.record_repair_rejection(**request)
    _tested(state.store, lease)
    await repo.record_repair_rejection(**request)
    _tested(state.store, lease, issues=[_issue(test_id="tests.py::Scenario.test_other")])
    assert not release_repair(repo._lease(**lease), 1, "research").tried_repairs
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
    await repo.record_repair_rejection(**lease, stage="review", revision=2, key="a" * 64)
    before = repo._lease(**lease)
    with state.store._lock, write_transaction(state.store._conn):
        state.store.coding_workspaces.apply_locked(
            **owner, expected_revision=2, changes={"lib.py": "answer = 0"},
        )
        repo.record_workspace_edit(repo._lease(**lease), 3)
    saved = repo._lease(**lease)
    assert "tried_repairs" not in saved["steps"][1]["release_check"]
    assert saved["operation_base"] == before["operation_base"]
    assert release_repair(saved, 3, "review").action == "test"


async def test_manual_pause_keeps_rejected_options_for_current_diagnosis(state):
    _, lease = await _release(state)
    repo = state.store.agents
    _tested(state.store, lease)
    await repo.record_repair_rejection(**lease, stage="research", revision=1, key="b" * 64)
    current = await repo.get(user_id=state.owner.user_id, task_id=lease["task_id"])
    stopped = await _control(state, current, "pause")
    await _control(state, stopped, "resume")
    claimed = await repo.claim()
    assert release_repair(claimed, 1, "research").tried_repairs == ("b" * 64,)


@pytest.mark.parametrize("action", ["resume", "rerun", "redirect"])
async def test_explicit_owner_control_reopens_repair_options(state, action):
    _, lease = await _release(state)
    repo = state.store.agents
    _tested(state.store, lease)
    await repo.record_repair_rejection(**lease, stage="research", revision=1, key="b" * 64)
    stop = repo.fail if action == "rerun" else repo.pause_stalled
    stopped = await stop(**lease, error="Stopped.")
    await _control(state, stopped, action, instruction="Try another approach" if action == "redirect" else None)
    claimed = await repo.claim()
    assert "tried_repairs" not in repr(claimed["steps"])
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
