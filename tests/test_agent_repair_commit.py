"""One queued Python repair owns the new Project revision and its test results."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import replace

import pytest
from test_agent_independent_store import _PASS, _SOURCE, _save
from test_agent_repair_history import _release, _tested
from test_agent_store import _lease
from test_agent_store import state as state
from test_agent_test_receipts import _failed, _receipt
from test_coding_workspaces import _edit, _snapshot

from audrey.agent_dispatch import AgentDispatchStoppedError
from audrey.agent_python_release import archive_snapshot, release_repair, verified_digest
from audrey.app_state import ApplicationStore
from audrey.app_state.agent_actions import Command, executing
from audrey.app_state.agents import AgentTaskConflictError, AgentTaskError
from audrey.app_state.transactions import write_transaction

_KEY = "b" * 64
_APPROVED, _DIGEST = archive_snapshot({"revision": 2, "files": {"lib.py": "answer = 42"}}, "library.zip")
_SUITE = _receipt(revision=2, skipped=0)
_ACCEPTANCE = {**_SUITE, "preset": "python-acceptance"}
_INDEPENDENT = {**_PASS, "revision": 2}


async def _prepare(state, *, review=False):
    store = state.store
    stage = "review" if review else "research"
    owner, lease = await _release(state, stage=stage, independent_acceptance=review)
    _tested(store, lease, acceptance=review, failure=not review)
    if review:
        _save(store, lease)
        _save(store, lease, {**_PASS, **_failed()})
    edit = {"action": "replace", "expected_revision": 1, "path": "lib.py", "old_text": "0", "new_text": "42"}
    command = Command("workspace_repair", {"edit": edit, "key": _KEY, "target_ids": ["tests.py::TestCounter.test_total"]})
    action, = await store.agents.actions.ready(lease, stage, [command])
    return owner, lease, action


def _commit(store, lease, action, **changes):
    args = {"snapshot": _APPROVED, "suite": _SUITE, "digest": _DIGEST, "acceptance": _ACCEPTANCE,
            "independent": _INDEPENDENT if action.stage == "review" else None, **changes}
    with store._lock, write_transaction(store._conn), executing(action):
        assert store.agents.actions.active_repair() == action.command.arguments
        return store.agents.commit_workspace_repair_locked(store.agents._lease(**lease), **args)


@pytest.mark.parametrize("review", [False, True])
async def test_lost_reply_recovers_one_verified_commit_and_no_source_in_action_history(state, review):
    owner, lease, action = await _prepare(state, review=review)
    repo = state.store.agents
    result = _commit(state.store, lease, action)
    assert repo.actions.active_repair() is None
    assert await repo.actions.reconcile(lease, action, failed=True)
    assert not await repo.actions.ready(lease, action.stage)
    assert _snapshot(state.store, **owner) == _APPROVED
    live = repo._lease(**lease)
    assert result == live["test_result"] == {**_SUITE, "current": True, "tested_at": state.clock().isoformat()}
    assert live["acceptance_result"]["revision"] == 2
    assert verified_digest(live, 2) == _DIGEST
    if review:
        assert live["steps"][1]["independent_check"]["source"] == _SOURCE
        assert live["independent_result"]["revision"] == 2
    receipt, = repo.actions.receipts_locked(live)
    assert receipt == {"kind": "workspace_repair", "state": "committed", "changed": True, "stage": action.stage,
                       **{k: _SUITE[k] for k in ("revision", "status", "tests_run", "failures", "errors", "skipped")}}
    with pytest.raises(AgentTaskConflictError):
        _commit(state.store, lease, action)
    assert _snapshot(state.store, **owner) == _APPROVED


@pytest.mark.parametrize("changes", [
    {"snapshot": {"revision": 3, "files": _APPROVED["files"]}},
    {"snapshot": {"revision": 2, "files": {**_APPROVED["files"], "test_helper.py": ""}}},
    {"digest": "a" * 64}, {"suite": {**_SUITE, "revision": 1}},
    {"acceptance": None}, {"acceptance": {**_ACCEPTANCE, "revision": 1}},
    {"independent": None}, {"independent": {**_INDEPENDENT, "revision": 1}},
    {"independent": {**_INDEPENDENT, "preset": "python-unittest"}},
])
async def test_changed_candidate_or_wrong_receipts_cannot_publish(state, changes):
    owner, lease, action = await _prepare(state, review=True)
    repo = state.store.agents
    before = repo._lease(**lease)
    with pytest.raises(AgentTaskError):
        _commit(state.store, lease, action, **changes)
    assert _snapshot(state.store, **owner)["revision"] == 1
    assert repo._lease(**lease) == before
    assert await repo.actions.ready(lease, action.stage) == [action]


async def test_repair_commit_requires_the_pending_edit_and_live_lease(state):
    owner, lease, action = await _prepare(state)
    store = state.store
    task = store.agents._lease(**lease)
    args = dict(suite=_SUITE, acceptance=_ACCEPTANCE, digest=_DIGEST, independent=None)
    with pytest.raises(RuntimeError):
        store.agents.commit_workspace_repair_locked(task, _APPROVED, **args)
    with pytest.raises(AgentTaskConflictError), store._lock, write_transaction(store._conn):
        store.agents.commit_workspace_repair_locked(task, _APPROVED, **args)
    tampered = replace(action, command=Command("workspace_repair", {**action.command.arguments, "key": "c" * 64}))
    with pytest.raises(AgentTaskConflictError):
        _commit(store, lease, tampered)
    state.clock.advance(61)
    with pytest.raises(AgentTaskConflictError), store._lock, write_transaction(store._conn), executing(action):
        store.agents.commit_workspace_repair_locked(task, _APPROVED, **args)
    assert _snapshot(store, **owner)["revision"] == 1


async def test_trial_cannot_be_batched_with_a_speculative_next_action(state):
    _, lease, action = await _prepare(state)
    queue = state.store.agents.actions
    assert not await queue.reconcile(lease, action, failed=True)
    with pytest.raises(AgentDispatchStoppedError, match="on its own"):
        await queue.ready(lease, action.stage, [action.command, Command("workspace_test", {"revision": 2})])
    assert not await queue.ready(lease, action.stage)


@pytest.mark.parametrize("reject", [False, True])
async def test_rollback_and_recovery_cover_source_results_and_rejection_history(state, reject):
    owner, lease, action = await _prepare(state, review=True)
    store = state.store
    before = store.agents._lease(**lease)
    store._conn.execute(
        "CREATE TRIGGER interrupt_receipt AFTER UPDATE ON app_agent_actions "
        "BEGIN SELECT RAISE(ABORT, 'lost receipt'); END"
    )
    with pytest.raises(sqlite3.IntegrityError, match="lost receipt"):
        if reject:
            await store.agents.actions.reconcile(lease, action, failed=True)
        else:
            _commit(store, lease, action)
    assert store.agents._lease(**lease) == before
    assert _snapshot(store, **owner)["revision"] == 1
    store._conn.execute("DROP TRIGGER interrupt_receipt")
    state.clock.advance(61)
    recovered = ApplicationStore(store.path)
    try:
        recovered.agents._clock = state.clock
        lease = _lease(await recovered.agents.claim())
        await recovered.agents.reserve_operation(**lease, step_id=action.stage)
        pending, = await recovered.agents.actions.ready(lease, action.stage)
        assert pending.action_id == action.action_id and pending.fence > action.fence
        if reject:
            assert not await recovered.agents.actions.reconcile(lease, pending, failed=True)
            assert _snapshot(recovered, **owner)["revision"] == 1
            live = recovered.agents._lease(**lease)
            assert release_repair(live, 1, "review").tried_repairs == (_KEY,)
            assert _KEY not in json.dumps(recovered.agents.actions.receipts_locked(live))
        else:
            _commit(recovered, lease, pending)
            assert _snapshot(recovered, **owner) == _APPROVED
            assert verified_digest(recovered.agents._lease(**lease), 2) == _DIGEST
        assert not await recovered.agents.actions.ready(lease, action.stage)
    finally:
        recovered.close()


async def test_competing_edit_cannot_be_overwritten_or_mark_strategy_tried_on_new_head(state):
    owner, lease, action = await _prepare(state)
    newer = _edit(state.store, **owner, expected_revision=1, changes={"lib.py": "answer = 100"})
    with pytest.raises(AgentTaskConflictError):
        _commit(state.store, lease, action)
    _tested(state.store, lease, revision=2)
    assert not await state.store.agents.actions.reconcile(lease, action, failed=True)
    live = state.store.agents._lease(**lease)
    assert not release_repair(live, 2, "research").tried_repairs
    assert _snapshot(state.store, **owner) == newer
