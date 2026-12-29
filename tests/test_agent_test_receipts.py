"""Coding test results belong to an Agent and one immutable workspace revision."""

from __future__ import annotations

import json

import pytest
from test_agent_routes import agents as agents
from test_agent_store import _control, _create, _lease, _step
from test_agent_store import state as state
from test_coding_workspaces import _coding_task, _edit

from audrey.app_state import ApplicationStore
from audrey.app_state.agents import (
    AgentTaskAccessError,
    AgentTaskConflictError,
    AgentTaskError,
    validate_test_receipt,
)
from audrey.app_state.transactions import write_transaction


def _receipt(**changes):
    return {
        "revision": 1, "preset": "python-unittest", "status": "passed", "exit_code": 0,
        "tests_run": 4, "failures": 0, "errors": 0, "skipped": 1, "duration_ms": 123,
        "output": "four tests ran", "truncated": False, **changes,
    }


def _issue(**changes):
    return {
        "test_id": "tests.py::TestCounter.test_total", "kind": "failure", "exception": "AssertionError",
        "message": "private assertion", "path": "lib.py", "line": 1, **changes,
    }


def _failed(**changes):
    return {"status": "failed", "exit_code": 1, "failures": 1, "issues": [_issue()], "omitted_issues": 0, **changes}


def _save(store, task, **changes):
    with store._lock, write_transaction(store._conn):
        record = store.agents._lease(**_lease(task))
        return store.agents.record_workspace_test(record, _receipt(**changes))


async def test_empty_discovery_and_skips_do_not_lower_the_original_suite_count(state):
    _, task, owner = await _coding_task(state, "VALUE=1\n")
    _save(state.store, task, **_failed(tests_run=56, skipped=0))
    _edit(state.store, **owner, expected_revision=1, changes={"pkg/data.py": "VALUE=2\n"})
    _save(state.store, task, revision=2, status="no_tests", tests_run=0, skipped=0, exit_code=5)
    for count, skipped in [(3, 0), (56, 53)]:
        saved = _save(state.store, task, revision=2, tests_run=count, skipped=skipped)
        assert saved["status"] == "error" and "down from 56" in saved["output"]
        assert saved["tests_run"] == count and saved["skipped"] == skipped and saved["exit_code"] == 0
    restored = _save(state.store, task, revision=2, tests_run=56, skipped=0)
    assert restored["status"] == "passed"


@pytest.mark.parametrize("changes", [
    {"preset": "custom"}, {"command": "other"}, {"tested_at": "2026-12-01"}, {"current": True},
    {"revision": True}, {"revision": 0}, {"status": "maybe"}, {"exit_code": False}, {"exit_code": None},
    {"exit_code": 1}, {"tests_run": 0, "skipped": 0}, {"tests_run": 1}, {"failures": 1}, {"errors": 1},
    {"skipped": -1}, {"truncated": 0}, {"duration_ms": 1.5}, {"output": "\ud800"},
    {"output": None}, {"status": "no_tests"},
])
def test_untrusted_receipt_cannot_forge_a_pass_or_supply_public_metadata(changes):
    with pytest.raises(AgentTaskError, match="Invalid coding test result") as exc:
        validate_test_receipt(_receipt(**changes))
    assert "four tests ran" not in str(exc.value)


@pytest.mark.parametrize("status", ["failed", "timeout", "error", "no_tests"])
def test_nonpassing_receipts_keep_known_diagnostics_and_null_exit_codes(status):
    receipt = _receipt(
        status=status, exit_code=1 if status == "failed" else None,
        failures=int(status == "failed"), tests_run=int(status == "failed"), skipped=0, truncated=True,
    )
    assert validate_test_receipt(receipt) == receipt


@pytest.mark.parametrize("changes", [
    {"test_id": " "}, {"test_id": "x" * 301}, {"test_id": "name\nnext"}, {"test_id": "\u202eabc"},
    {"exception": ""}, {"exception": "e" * 97}, {"exception": "\u2066error"}, {"kind": "passed"},
    {"message": "x" * 241}, {"message": "\ud800"}, {"message": "\x1b[31m"}, {"message": "\u2028"},
    {"path": "../bad.py"}, {"path": "/lib.py"}, {"path": "lib.js"}, {"path": None}, {"line": None},
    {"line": True}, {"line": 0}, {"line": 65537}, {"command": "unexpected"},
])
def test_unsafe_test_issue_rejected_without_echoing_guest_fields(changes):
    with pytest.raises(AgentTaskError, match="Invalid coding test result") as exc:
        validate_test_receipt(_receipt(**_failed(issues=[_issue(**changes)])))
    assert "private assertion" not in str(exc.value)


@pytest.mark.parametrize("changes", [
    {"issues": None}, {"omitted_issues": None}, {"omitted_issues": False}, {"omitted_issues": -1},
    {"omitted_issues": 1}, {"issues": [_issue(kind="error")]}, {"failures": 0, "errors": 1},
    {"failures": 33, "issues": [_issue()] * 33},
    {"failures": 20, "issues": [_issue(message="🧭" * 240)] * 20},
    {"exit_code": 0}, {"status": "timeout"}, {"status": "error"},
    {"status": "passed", "failures": 0, "exit_code": 0, "issues": []},
])
def test_inconsistent_or_oversized_test_diagnostics_are_rejected(changes):
    with pytest.raises(AgentTaskError):
        validate_test_receipt(_receipt(**_failed(**changes)))


def test_diagnostics_require_all_fields_and_allow_omitted_or_unlocated_errors():
    issue = _issue(path=None, line=None, kind="error", exception="ImportError", message="")
    receipt = _receipt(**_failed(issues=[_issue(), issue], failures=4, errors=5, omitted_issues=7))
    assert validate_test_receipt(receipt) == receipt
    for field in ("issues", "omitted_issues"):
        with pytest.raises(AgentTaskError):
            validate_test_receipt({k: v for k, v in receipt.items() if k != field})
    for field in issue:
        with pytest.raises(AgentTaskError):
            validate_test_receipt({**receipt, "issues": [_issue(), {k: v for k, v in issue.items() if k != field}]})


async def test_coding_test_result_is_bounded_replaced_and_retained_on_restart_and_rerun(state):
    _, task, owner = await _coding_task(state, "VALUE = 1")
    repo = state.store.agents
    identity = {"task_id": task["id"], "user_id": state.owner.user_id}
    before = await repo.get(**identity)
    assert "test_result" not in before
    first = _save(state.store, task, output="\x1b[31mA\x1b[0m\x00\r\n\t\x7f\u009b\u202e" + "🧭" * 1100)
    assert first == _receipt(
        tested_at=state.clock().isoformat(), current=True, truncated=True, output="A\n\t" + "🧭" * 1023,
    )
    current = await repo.get(**identity)
    assert current["revision"] == before["revision"] + 1 and current["test_result"] == first
    assert current["steps"] == before["steps"]
    assert "🧭" not in repr(await repo.events(**identity))
    work = await _step(state, task, "research")
    assert work["test_result"] == first
    state.clock.advance(2)
    second = _save(state.store, work, **_failed(output="AssertionError"))
    assert second["tested_at"] == state.clock().isoformat() and second["current"]
    assert second["issues"] == [_issue()] and second["omitted_issues"] == 0
    assert repo.response_snapshot(user_id=owner["user_id"], tasks=[current])[0]["test_result"] == second
    saved = await _step(state, work, "review")
    completed = await repo.complete(**_lease(saved), result="One test failed.")
    assert completed["test_result"] == second
    rerun = await _control(state, completed, "rerun")
    assert rerun["test_result"] == second
    reopened = ApplicationStore(state.store.path)
    try:
        assert await reopened.agents.get(**identity) == rerun
        row = reopened._conn.execute("SELECT steps_json FROM app_agent_tasks").fetchone()
        stored = json.loads(row[0])[1]["test_result"]
        assert {**stored, "current": True} == second and "current" not in stored and "🧭" not in row[0]
    finally:
        reopened.close()


async def test_other_agent_edit_changes_freshness_even_during_a_read_without_touching_task_revision(state):
    _, task, owner = await _coding_task(state, "VALUE = 1")
    receipt = _save(state.store, task)
    repo = state.store.agents
    completed = await repo.fail(**_lease(task), error="Stopped.")
    await _create(state, **owner, request_id="another", coding_workspace=True)
    other = await _step(state, await repo.claim(), "plan")
    assert other["id"] != task["id"] and "test_result" not in other
    _edit(state.store, **owner, expected_revision=1, changes={"pkg/data.py": "VALUE = 2"})
    with pytest.raises(AgentTaskConflictError):
        repo.fence_response(user_id=owner["user_id"], tasks=[completed])
    [updated] = repo.response_snapshot(user_id=owner["user_id"], tasks=[completed])
    assert updated == {**completed, "test_result": {**receipt, "current": False}}
    with pytest.raises(AgentTaskConflictError):
        _save(state.store, other, revision=1)
    assert _save(state.store, other, revision=2)["current"]
    assert await repo.get(user_id=owner["user_id"], task_id=task["id"]) == updated
    assert await state.store.projects.delete(**owner)
    assert not (await repo.get(user_id=owner["user_id"], task_id=other["id"]))["test_result"]["current"]


async def test_receipt_writer_checks_transaction_active_stage_live_lease_and_deletion(state):
    repo = state.store.agents
    await _create(state)
    ordinary = await _step(state, await repo.claim(), "plan")
    with pytest.raises(AgentTaskConflictError):
        _save(state.store, ordinary)
    await repo.fail(**_lease(ordinary), error="Stopped.")
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Test")
    owner = {"user_id": state.owner.user_id, "project_id": project.project_id}
    _edit(state.store, **owner, expected_revision=0, changes={"lib.py": "pass"})
    await _create(state, **owner, request_id="project", coding_workspace=True)
    plan = await repo.claim()
    with pytest.raises(AgentTaskConflictError):
        _save(state.store, plan)
    task = await _step(state, plan, "plan")
    _save(state.store, task)
    identity = {"user_id": owner["user_id"], "task_id": task["id"]}
    record = repo._lease(**_lease(task))
    with pytest.raises(RuntimeError, match="transaction"):
        repo.record_workspace_test(record, _receipt())
    cancelled = await _control(state, await repo.get(**identity), "cancel")
    with state.store._lock, write_transaction(state.store._conn), pytest.raises(AgentTaskConflictError):
        repo.record_workspace_test(record, _receipt())
    assert await repo.delete(**identity, expected_revision=cancelled["revision"])
    with state.store._lock, write_transaction(state.store._conn), pytest.raises(AgentTaskAccessError):
        repo.record_workspace_test(record, _receipt())
    assert not (await repo.list(user_id=owner["user_id"], project_id=owner["project_id"]))


@pytest.mark.parametrize("private", [False, True])
async def test_only_owned_detail_returns_saved_result_and_never_accepts_client_supplied_receipts(agents, private):
    owner = agents.current[0].user_id
    project = await agents.store.projects.create(user_id=owner, name="Source", private_required=private)
    scope = {"user_id": owner, "project_id": project.project_id}
    _edit(agents.store, **scope, expected_revision=0, changes={"lib.py": "pass"})
    body = {"objective": "Run the tests.", "request_id": "tests", "project_id": project.project_id,
            "coding_workspace": True}
    assert (await agents.client.post("/api/agents", json={**body, "test_result": _receipt()})).status_code == 422
    await agents.store.agents.create(user_id=owner, **body)
    task = await _step(agents, await agents.store.agents.claim(), "plan")
    receipt = _save(agents.store, task, output="private diagnostics")
    path = f"/api/agents/{task['id']}"
    detail = await agents.client.get(path)
    assert detail.status_code == 200 and detail.json()["test_result"] == receipt
    assert detail.headers["cache-control"] == "private, no-store"
    assert detail.json()["private_required"] is private
    assert "test_result" not in repr(detail.json()["steps"])
    receipt = _save(agents.store, task, **_failed(errors=1, omitted_issues=1, output="private diagnostics"))
    detail = await agents.client.get(path)
    assert detail.json()["test_result"] == receipt
    assert "private assertion" not in repr(detail.json()["steps"])
    assert "test_result" not in (await agents.client.get("/api/agents")).text
    events = (await agents.client.get(f"{path}/events")).text
    assert "private diagnostics" not in events and "private assertion" not in events
    agents.current[0] = agents.owners[1]
    assert (await agents.client.get(path)).status_code == 404
    assert (await agents.client.get("/api/agents")).json() == {"items": []}
