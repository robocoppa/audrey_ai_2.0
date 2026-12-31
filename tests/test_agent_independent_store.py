"""Independent acceptance belongs to the assignment, and its evidence to one archive."""
from __future__ import annotations

import json
from contextlib import nullcontext

import pytest
from test_agent_repair_history import _release, _tested
from test_agent_routes import _create
from test_agent_routes import agents as agents
from test_agent_store import _control, _lease, _step
from test_agent_store import state as state
from test_agent_test_receipts import _failed, _receipt
from test_coding_workspaces import _edit

from audrey.agent_python_release import (
    publishable_digest,
    release_repair,
    suite_digest,
    verification_report,
    verified_digest,
)
from audrey.app_state import ApplicationStore
from audrey.app_state.agents import (
    AgentTaskConflictError,
    AgentTaskContextError,
    AgentTaskError,
)
from audrey.app_state.transactions import write_transaction

_SOURCE = """import unittest
import lib
class Independent(unittest.TestCase):
    def test_value(self):
        self.assertEqual(lib.answer, 42)
    def test_type(self):
        self.assertIs(type(lib.answer), int)
"""
_DIGEST = "f" * 64
_PASS = _receipt(preset="python-acceptance", tests_run=2, skipped=0)


def _save(store, lease, receipt=None, *, revision=1, digest=_DIGEST, source=_SOURCE, **requirements):
    with store._lock, write_transaction(store._conn):
        live = store.agents._lease(**lease)
        store.agents.record_independent_check(live, revision, digest, source, receipt, **requirements)
        return live


@pytest.mark.parametrize("split,launch,minimum", [
    (False, False, 2), (False, True, 3), (True, False, 3), (True, True, 4),
])
async def test_pinned_scenario_count_and_launch_stay_distinct(state, split, launch, minimum):
    store = state.store
    _, lease = await _release(state, stage="review", independent_acceptance=True)
    _tested(store, lease, acceptance=True, failure=False)
    flags = {"split_cases": split, "require_launch": launch}
    pinned = _save(store, lease, **flags)
    assert _save(store, lease, **flags) == pinned
    assert pinned["steps"][1]["independent_check"]["minimum_tests"] == minimum
    # A launch and a third scenario can have identical floors but cannot replace each other.
    with pytest.raises(AgentTaskConflictError, match="requirements"):
        _save(store, lease, split_cases=not split, require_launch=not launch)
    short = _save(store, lease, {**_PASS, "tests_run": minimum - 1})
    assert short["independent_result"]["status"] == "error"
    assert not verified_digest(short, 1) and not publishable_digest(short, 1)
    complete = _save(store, lease, {**_PASS, "tests_run": minimum})
    assert publishable_digest(complete, 1) == _DIGEST
    report = verification_report(complete, 1, "Ready")
    assert f"{minimum} independent checks passed" in report
    assert ("including the documented launch" in report) is launch
    if not split:
        # Older pins only stored the minimum for assignments with a launch.
        legacy = complete["steps"][1]["independent_check"]
        del legacy["split_cases"], legacy["require_launch"]
        if not launch:
            del legacy["minimum_tests"]
        assert verified_digest(complete, 1) == _DIGEST
        assert verification_report(complete, 1, "Ready") == report


async def test_new_zip_requires_independent_checks_and_owner_sees_only_the_receipt(agents):
    owner = agents.current[0].user_id
    project = await agents.store.projects.create(user_id=owner, name="Library")
    options = {"coding_workspace": True, "project_id": project.project_id, "python_release": "library.zip"}
    for change in ({"independent_acceptance": False}, {"independent_result": _PASS}):
        assert (await _create(agents, **options, **change)).status_code == 422
    task = (await _create(agents, **options)).json()
    assert task["independent_acceptance"] and "independent_result" not in task
    assert (await _create(agents, **options)).json() == task
    _edit(agents.store, user_id=owner, project_id=project.project_id, expected_revision=0, changes={"lib.py": "answer = 42"})
    repo = agents.store.agents
    live = await _step(agents, await repo.claim(), "plan")
    lease = _lease(await _step(agents, live, "research"))
    await repo.reserve_operation(**lease, step_id="review")
    _tested(agents.store, lease, acceptance=True, failure=False)
    _save(agents.store, lease)
    _save(agents.store, lease, _PASS)
    detail = (await agents.client.get(f"/api/agents/{task['id']}")).json()
    assert detail["independent_result"] == {**_PASS, "tested_at": detail["independent_result"]["tested_at"], "current": True}
    assert "independent_check" not in json.dumps(detail) and "import unittest" not in json.dumps(detail)
    summary, = (await agents.client.get("/api/agents")).json()["items"]
    assert "independent_result" not in summary and "independent_acceptance" not in summary
    agents.current[0] = agents.owners[1]
    assert (await agents.client.get(f"/api/agents/{task['id']}")).status_code == 404


async def test_new_pin_needs_green_pair_and_fresh_authority(state):
    store = state.store
    owner, lease = await _release(state, stage="review", independent_acceptance=True)
    with pytest.raises(AgentTaskConflictError):
        _save(store, lease)
    _tested(store, lease, acceptance=True)
    with pytest.raises(AgentTaskConflictError):
        _save(store, lease)
    _tested(store, lease, acceptance=True, failure=False)
    with pytest.raises(AgentTaskConflictError):
        _save(store, lease, _PASS)
    for source in (None, "", " ", "😀" * 3001, "\ud800"):
        with pytest.raises(AgentTaskError):
            _save(store, lease, source=source)
    before = store.agents._lease(**lease)
    with pytest.raises(RuntimeError, match="transaction"):
        store.agents.record_independent_check(before, 1, _DIGEST, _SOURCE)
    pinned = _save(store, lease)
    assert _save(store, lease) == pinned
    assert suite_digest(pinned, 1) == _DIGEST and not verified_digest(pinned, 1)
    for changes in ({"source": "edited"}, {"digest": "e" * 64}, {"revision": 2}):
        with pytest.raises(AgentTaskConflictError):
            _save(store, lease, _PASS, **changes)
    with pytest.raises(AgentTaskConflictError):
        _save(store, lease, {**_PASS, "revision": 2})
    with pytest.raises(AgentTaskError):
        _save(store, lease, {**_PASS, "preset": "python-unittest"})
    with store._lock, write_transaction(store._conn), pytest.raises(AgentTaskConflictError):
        store.agents.record_independent_check(before, 1, _DIGEST, _SOURCE, _PASS)
    await store.projects.update(**owner, instructions="New instructions.")
    with pytest.raises(AgentTaskContextError):
        _save(store, lease, _PASS)


@pytest.mark.parametrize("stage,enabled", [("research", True), ("review", False)])
async def test_only_review_can_record_checks_for_an_enabled_release(state, stage, enabled):
    _, lease = await _release(state, stage=stage, independent_acceptance=enabled)
    _tested(state.store, lease, acceptance=True, failure=False)
    with pytest.raises(AgentTaskConflictError):
        _save(state.store, lease)
    assert verified_digest(state.store.agents._lease(**lease), 1) == (None if enabled else _DIGEST)


async def test_completed_rerun_keeps_the_requirement_and_starts_fresh_checks(state):
    _, lease = await _release(state, stage="review", independent_acceptance=True)
    repo = state.store.agents
    _tested(state.store, lease, acceptance=True, failure=False)
    _save(state.store, lease)
    file_id = "a" * 36
    await repo.reserve_output(**lease, file_id=file_id, filename="library.zip", identity_sha256=_DIGEST, stage="review")

    def publish():
        with state.store._lock, write_transaction(state.store._conn):
            state.store._conn.execute(
                "UPDATE app_agent_outputs SET status='ready',committed_at=created_at WHERE file_id=?", (file_id,),
            )
            repo.record_output(repo._lease(**lease), file_id=file_id, stage="review",
                               workspace_revision=1, archive_sha256=_DIGEST)

    with pytest.raises(AgentTaskConflictError):
        publish()
    _save(state.store, lease, _PASS)
    publish()
    await repo.checkpoint(**lease, step_id="review", result="Passed.")
    finished = await repo.complete(**lease, result="Passed.", release_guard=lambda _record: nullcontext())
    rerun = await _control(state, finished, "rerun")
    assert rerun["independent_acceptance"] and "independent_result" not in rerun
    claimed = await repo.claim()
    assert claimed["steps"][1]["independent_check"] == {}
    assert not publishable_digest(claimed, 1)


@pytest.mark.parametrize("changes", [
    {"tests_run": 1}, {"skipped": 1}, {"status": "timeout", "exit_code": None},
    {"status": "no_tests", "tests_run": 0, "exit_code": 5}, _failed(),
])
async def test_missing_or_insufficient_evidence_blocks_approval_and_publication(state, changes):
    _, lease = await _release(state, stage="review", independent_acceptance=True, require_release_approval=True)
    _tested(state.store, lease, acceptance=True, failure=False)
    invoke = state.store.agents.request_release_approval
    with pytest.raises(AgentTaskConflictError):
        await invoke(**lease, report="All checks passed.", revision=1)
    _save(state.store, lease)
    record = _save(state.store, lease, {**_PASS, **changes})
    assert not verified_digest(record, 1) and not publishable_digest(record, 1)
    with pytest.raises(AgentTaskConflictError):
        await invoke(**lease, report="All checks passed.", revision=1)


async def test_approval_is_bound_to_source_digest_and_revision(state):
    owner, lease = await _release(state, stage="review", independent_acceptance=True, require_release_approval=True)
    _tested(state.store, lease, acceptance=True, failure=False)
    _save(state.store, lease)
    live = _save(state.store, lease, _PASS)
    assert verified_digest(live, 1) == _DIGEST
    assert not publishable_digest(live, 1)
    live["steps"][1]["independent_check"]["source"] += "# changed"
    assert not verified_digest(live, 1)
    pending = await state.store.agents.request_release_approval(**lease, report="Ready.", revision=1)
    assert pending["release_approval"]["current"]
    _edit(state.store, **owner, expected_revision=1, changes={"lib.py": "answer = 3"})
    detail = await state.store.agents.get(user_id=owner["user_id"], task_id=lease["task_id"])
    assert not detail["independent_result"]["current"] and not detail["release_approval"]["current"]
    with pytest.raises(AgentTaskConflictError):
        await _control(state, pending, "approve", approval_id=pending["release_approval"]["id"])


async def test_fixed_test_survives_restart_and_reports_changes_by_revision(state):
    owner, lease = await _release(state, stage="review", independent_acceptance=True)
    _tested(state.store, lease, acceptance=True, failure=False)
    _save(state.store, lease)
    state.clock.advance(61)
    store = ApplicationStore(state.store.path)
    try:
        store.agents._clock = state.clock
        task = await store.agents.claim()
        assert task["steps"][1]["independent_check"]["source"] == _SOURCE
        await store.agents.reserve_operation(**_lease(task), step_id="review")
        with pytest.raises(AgentTaskConflictError):
            _save(store, lease, _PASS)
        lease = _lease(task)
        failed = {**_PASS, **_failed()}
        live = _save(store, lease, failed)
        assert not release_repair(live, 1, "research")
        repair = release_repair(live, 1, "review")
        assert repair.independent and repair.action == "repair" and repair.receipt["issues"] == failed["issues"]
        key = "b" * 64
        await store.agents.record_repair_rejection(**lease, stage="review", revision=1, key=key)
        live = _save(store, lease, failed)
        assert "tried_repairs" not in live["steps"][1]["release_check"]
        assert release_repair(live, 1, "review").tried_repairs == (key,)
        _edit(store, **owner, expected_revision=1, changes={"lib.py": "answer = 1"})
        with pytest.raises(AgentTaskConflictError):
            _save(store, lease, _PASS)
        _tested(store, lease, acceptance=True, failure=False, revision=2)
        fresh = store.agents._lease(**lease)
        assert not verified_digest(fresh, 2) and "independent_result" not in fresh
        live = _save(store, lease, {**failed, "revision": 2}, revision=2)
        repeated = release_repair(live, 2, "review")
        assert repeated.action == "investigate" and repeated.repeats == 1 and not repeated.tried_repairs
        _edit(store, **owner, expected_revision=2, changes={"lib.py": "answer = 42"})
        _tested(store, lease, acceptance=True, failure=False, revision=3)
        live = _save(store, lease, {**_PASS, "revision": 3}, revision=3)
        assert publishable_digest(live, 3) == _DIGEST
        report = verification_report(live, 3, "Ready")
        assert "2 independent checks passed" in report and "Independent checks failed at revision 2" in report
    finally:
        store.close()


@pytest.mark.parametrize("action", ["resume", "rerun", "redirect"])
async def test_only_a_changed_objective_replaces_an_unfinished_challenge(state, action):
    _, lease = await _release(state, stage="review", independent_acceptance=True)
    _tested(state.store, lease, acceptance=True, failure=False)
    _save(state.store, lease)
    _save(state.store, lease, {**_PASS, **_failed()})
    repo = state.store.agents
    await repo.record_repair_rejection(**lease, stage="review", revision=1, key="b" * 64)
    stop = repo.fail if action == "rerun" else repo.pause_stalled
    stopped = await stop(**lease, error="Stopped.")
    await _control(state, stopped, action, instruction="Support strings" if action == "redirect" else None)
    claimed = await repo.claim()
    assert claimed["independent_acceptance"]
    check = claimed["steps"][1]["independent_check"]
    assert "tried_repairs" not in check and "outcomes" not in check
    if action == "redirect":
        assert not check and "independent_result" not in claimed
    else:
        assert check["source"] == _SOURCE and claimed["independent_result"]["status"] == "failed"
