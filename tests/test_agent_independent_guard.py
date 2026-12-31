"""Require current evidence before an independent test error may justify a product edit."""

from __future__ import annotations

import json

import pytest
from test_agent_independent_store import _DIGEST, _PASS, _save
from test_agent_repair_commit import _commit
from test_agent_repair_history import _release, _tested
from test_agent_store import _lease
from test_agent_store import state as state
from test_agent_test_receipts import _failed, _issue
from test_coding_workspaces import _snapshot

from audrey.agent_dispatch import AgentStalledError
from audrey.agent_python_release import (
    independent_diagnosis_required,
    independent_error_key,
    release_repair,
    verified_digest,
)
from audrey.app_state import ApplicationStore
from audrey.app_state.agent_actions import Command
from audrey.app_state.agents import AgentTaskConflictError
from audrey.app_state.transactions import write_transaction

_ERROR = _issue(kind="error", exception="TypeError", path="test_acceptance.py",
                test_id="test_acceptance.py::Independent.test_value")
_FAILED = {**_PASS, **_failed(errors=1, failures=0, issues=[_ERROR])}
_EDIT = Command("workspace_edit", {"action": "replace", "expected_revision": 1,
                                   "path": "lib.py", "old_text": "0", "new_text": "42"})
_REPAIR = Command("workspace_repair", {"edit": _EDIT.arguments, "key": "b" * 64, "target_ids": [_ERROR["test_id"]]})


async def _pinned(state):
    owner, lease = await _release(state, stage="review", independent_acceptance=True)
    _tested(state.store, lease, acceptance=True, failure=False)
    check = _save(state.store, lease)["steps"][1]["independent_check"]
    assert check["qualification_version"] == check["qualification_revision"] == 1
    assert check["qualification_digest"] == _DIGEST
    return owner, lease


def _decision(check):
    proofs = {independent_error_key(i): "b" * 64 for i in check["receipt"]["issues"] if i["kind"] == "error"}
    return {"decision": "product", "revision": 1, "sha256": _DIGEST,
            "source_sha256": check["source_sha256"], "proofs": proofs}


@pytest.mark.parametrize("changes", [
    {}, {"issues": [{**_ERROR, "path": "lib.py"}]}, {"failures": 1, "issues": [_issue(), _ERROR]},
    {"issues": [], "omitted_issues": 1}, {"errors": 2, "omitted_issues": 1},
    {"failures": 1, "omitted_issues": 1}, {"skipped": 1},
])
async def test_errors_block_product_actions_regardless_of_location_or_other_failures(state, changes):
    store = state.store
    owner, lease = await _pinned(state)
    record = _save(store, lease, {**_FAILED, **changes})
    assert independent_diagnosis_required(record, 1) and not independent_diagnosis_required(record, 2)
    assert not release_repair(record, 1, "review") and not verified_digest(record, 1)
    for command in (_EDIT, _REPAIR):
        with pytest.raises(AgentStalledError, match="diagnosis"):
            await store.agents.actions.ready(lease, "review", [command])
    if changes.get("omitted_issues") or changes.get("skipped"):
        check = record["steps"][1]["independent_check"]
        check["diagnosis"] = _decision(check)
        assert independent_diagnosis_required(record, 1)
    # Even if a caller bypassed the queue the native transaction must roll back.
    with pytest.raises(AgentTaskConflictError, match="tested repair"), store._lock, write_transaction(store._conn):
        head = store.coding_workspaces.apply_locked(**owner, expected_revision=1, changes={"lib.py": "answer = 42"})
        store.agents.record_workspace_edit(store.agents._lease(**lease), head["revision"])
    assert _snapshot(store, **owner)["revision"] == 1


async def test_only_a_product_decision_bound_to_the_current_failure_can_unlock_repair(state):
    store = state.store
    _, lease = await _pinned(state)
    record = _save(store, lease, _FAILED)
    check = record["steps"][1]["independent_check"]
    decision = _decision(check)
    for stale in ({"revision": 2}, {"revision": True}, {"sha256": "a" * 64}, {"source_sha256": "a" * 64},
                  {"decision": "unclear"}, {"decision": "reviewer"}, {"proofs": {}},
                  {"proofs": {independent_error_key({**_ERROR, "message": "different"}): "b" * 64}},
                  {"proofs": {independent_error_key(_ERROR): "unconfirmed"}}):
        check["diagnosis"] = {**decision, **stale}
        assert independent_diagnosis_required(record, 1) and not release_repair(record, 1, "review")
    check["diagnosis"] = decision
    assert not independent_diagnosis_required(record, 1)
    assert release_repair(record, 1, "review").independent and not verified_digest(record, 1)
    with store._lock, write_transaction(store._conn):
        store.agents._save(record)
    public = await store.agents.get(user_id=state.owner.user_id, task_id=lease["task_id"])
    assert "diagnosis" not in json.dumps(public) and decision["source_sha256"] not in json.dumps(public)
    check["source"] += "# changed"
    assert independent_diagnosis_required(record, 1)
    action, = await store.agents.actions.ready(lease, "review", [_REPAIR])
    # A fresh receipt for identical bytes is still a new diagnosis.
    latest = _save(store, lease, _FAILED)
    assert "diagnosis" not in latest["steps"][1]["independent_check"]
    assert independent_diagnosis_required(latest, 1)
    with pytest.raises(AgentTaskConflictError, match="repair decision changed"):
        _commit(store, lease, action)


async def test_verified_product_diagnosis_permits_a_tested_trial_and_expires_on_commit(state):
    store = state.store
    owner, lease = await _pinned(state)
    record = _save(store, lease, {**_FAILED, "issues": [{**_ERROR, "path": "lib.py"}]})
    check = record["steps"][1]["independent_check"]
    check["diagnosis"] = _decision(check)
    with store._lock, write_transaction(store._conn):
        store.agents._save(record)
    action, = await store.agents.actions.ready(lease, "review", [_REPAIR])
    _commit(store, lease, action)
    saved = store.agents._lease(**lease)
    assert _snapshot(store, **owner)["revision"] == 2 and verified_digest(saved, 2)
    fixed = saved["steps"][1]["independent_check"]
    assert "diagnosis" not in fixed
    assert fixed["qualification_revision"] == 1 and fixed["qualification_digest"] == _DIGEST
    assert fixed["source"] == check["source"]


@pytest.mark.parametrize("commands", [[_EDIT, Command("workspace_test", {"revision": 2})], [_REPAIR]])
async def test_resume_retires_queued_product_mutations_and_dependent_actions(state, commands):
    owner, lease = await _pinned(state)
    actions = state.store.agents.actions
    pending = await actions.ready(lease, "review", commands)
    _save(state.store, lease, _FAILED)
    if commands[0] == _EDIT:
        with pytest.raises(AgentStalledError, match="diagnosis"):
            await actions.promote_review_edit(lease, pending[0])
    state.clock.advance(61)
    store = ApplicationStore(state.store.path)
    try:
        store.agents._clock = state.clock
        task = await store.agents.claim()
        lease = _lease(task)
        await store.agents.reserve_operation(**lease, step_id="review")
        assert not await store.agents.actions.ready(lease, "review")
        live = store.agents._lease(**lease)
        rows = store.agents.actions.receipts_locked(live)
        assert len(rows) == len(commands)
        assert all(row["state"] == "rejected" and row["reason"] == "diagnosis_required" for row in rows)
        assert "new_text" not in json.dumps(rows)
        assert independent_diagnosis_required(live, 1)
        assert _snapshot(store, **owner)["revision"] == 1
    finally:
        store.close()
