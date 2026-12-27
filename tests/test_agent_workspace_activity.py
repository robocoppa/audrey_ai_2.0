"""Owner-only workspace activity is bound to the invocation, never to the latest test result."""
import json
import sqlite3
from contextlib import closing

import pytest
from test_agent_store import _lease
from test_agent_store import state as state
from test_agent_test_receipts import _failed, _receipt
from test_coding_workspaces import _coding_task

from audrey.agent_dispatch import AgentDispatchStoppedError
from audrey.agent_workspace_activity import WorkspaceActivity, public_workspace, workspace_summary
from audrey.app_state import ApplicationStore
from audrey.app_state.agent_actions import Command, executing
from audrey.app_state.transactions import write_transaction
from audrey.routes.app.agents import AgentEventResponse

_EDIT = {"action": "edit", "revision": 1, "outcome": "unchanged"}
_TEST = {"action": "test", "revision": 1, "outcome": "passed", "check": "suite",
         "tests_run": 4, "failures": 0, "errors": 0, "skipped": 0}


@pytest.mark.parametrize("summary", [
    {**_EDIT, "test_id": "private data"}, {**_EDIT, "check": None}, {**_EDIT, "revision": True},
    {**_EDIT, "revision": 0}, {**_EDIT, "action": "repair"}, {**_EDIT, "outcome": "discarded"},
    {**_TEST, "skipped": 1}, {**_TEST, "errors": 1}, {**_TEST, "tests_run": 0},
    {**_TEST, "failures": None}, {**_TEST, "check": "independent", "tests_run": 1},
    {**_TEST, "action": "repair", "outcome": "discarded"}, {**_TEST, "output": "secret"},
    {**_TEST, "action": "repair", "outcome": "saved", "skipped": 1},
    {**_TEST, "action": "repair", "outcome": "saved", "check": "independent", "tests_run": 1},
])
def test_event_summaries_reject_content_and_impossible_fields(summary):
    with pytest.raises(ValueError):
        WorkspaceActivity.model_validate(summary)
    row = {"kind": "tool", "tool": "coding_workspace", "state": "completed", "workspace_json": json.dumps(summary)}
    assert public_workspace(row) is None


@pytest.mark.parametrize(("changes", "expected"), [
    ({}, _TEST),
    ({"suite": _receipt()}, {**_TEST, "skipped": 1, "outcome": "failed"}),
    ({"acceptance": _receipt(skipped=0, **_failed())}, {**_TEST, "check": "acceptance", "outcome": "failed", "failures": 1}),
    ({"independent": _receipt(skipped=0, tests_run=1)}, {**_TEST, "check": "independent", "tests_run": 1, "outcome": "failed"}),
    ({"action": "repair", "outcome": "saved", "acceptance": _receipt(skipped=0), "independent": _receipt(skipped=0)},
     {**_TEST, "action": "repair", "outcome": "saved", "check": "independent"}),
    ({"action": "repair", "outcome": "saved", "suite": _receipt(skipped=0, **_failed()), "acceptance": _receipt()},
     {**_TEST, "action": "repair", "outcome": "saved", "failures": 1}),
])
def test_summary_selects_first_failed_or_last_successful_check(changes, expected):
    args = {"action": "test", "revision": 1, "outcome": "passed", "suite": _receipt(skipped=0)}
    assert workspace_summary(**{**args, **changes}).model_dump() == expected


async def test_edit_metadata_survives_migration_replay_and_rollback(state, tmp_path):
    _, task, _ = await _coding_task(state, "secret = 1")
    repo = state.store.agents
    lease = _lease(task)
    event = await repo.start_event(**lease, stage="research", kind="tool", tool="coding_workspace")
    path = tmp_path / "legacy.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        state.store._conn.backup(db)
        db.execute("ALTER TABLE app_agent_events DROP COLUMN workspace_json")
        db.execute("DELETE FROM app_schema_migrations WHERE version=56")
        db.execute("CREATE TRIGGER reject_schema56 BEFORE INSERT ON app_schema_migrations "
                   "WHEN NEW.version=56 BEGIN SELECT RAISE(ABORT,'fixture'); END")
    with pytest.raises(sqlite3.IntegrityError, match="fixture"):
        ApplicationStore(path)
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("SELECT MAX(version) FROM app_schema_migrations").fetchone()[0] == 55
        assert not db.execute("SELECT 1 FROM pragma_table_info('app_agent_events') WHERE name='workspace_json'").fetchone()
        db.execute("DROP TRIGGER reject_schema56")

    owner = {"user_id": state.owner.user_id, "task_id": task["id"]}
    with closing(ApplicationStore(path)) as store:
        repo = store.agents
        repo._clock = state.clock
        assert store.schema_version == 56
        initial = await repo.events(**owner)
        assert all("workspace" not in item for item in initial["items"])
        action, = await repo.actions.ready(lease, "research", [Command("workspace_edit", {"secret": "source"})])
        with executing(action), write_transaction(store._conn):
            repo.actions.bind_event(event)
            repo.actions.commit_locked(repo._lease(**lease), "workspace_edit", revision=1, changed=False)
        item = (await repo.events(**owner))["items"][0]
        assert item["workspace"] == _EDIT and item["state"] == "completed"
        assert AgentEventResponse.model_validate(item).model_dump() == item
        with store._conn, pytest.raises(sqlite3.IntegrityError):
            store._conn.execute("UPDATE app_agent_events SET workspace_json=? WHERE kind='stage'", (json.dumps(_EDIT),))
        with store._conn:
            store._conn.execute("DELETE FROM app_schema_migrations WHERE version IN (52,56)")
    with closing(ApplicationStore(path)) as reopened:
        assert (await reopened.agents.events(**owner))["items"][0] == item
        assert not reopened._conn.execute("PRAGMA foreign_key_check").fetchall()


async def test_independent_annotation_respects_event_and_task_boundaries(state):
    _, task, _ = await _coding_task(state, "query = 1", stage="review")
    repo = state.store.agents
    lease = _lease(task)
    first, second = [await repo.start_event(**lease, stage="review", kind="tool", tool="coding_workspace")
                     for _ in range(2)]
    owner = {"user_id": state.owner.user_id, "task_id": task["id"]}
    details = dict(action="test", outcome="passed", revision=1, independent=_receipt(skipped=0, **_failed()))
    with write_transaction(state.store._conn):
        record = repo._lease(**lease)
        for changed in ({"user_id": state.other.user_id}, {"task_id": "other"}, {"fence": record["fence"] + 1}):
            repo.actions.annotate_workspace_locked({**record, **changed}, event_seq=first, **details)
        with pytest.raises(AgentDispatchStoppedError):
            repo.actions.annotate_workspace_locked(record, event_seq=first, action="edit", outcome="saved", revision=1)
        repo.actions.annotate_workspace_locked(record, event_seq=second, **details)
    assert all("workspace" not in e for e in (await repo.events(**owner))["items"])
    for event in (first, second):
        await repo.finish_event(**lease, seq=event)
    latest, earlier = (await repo.events(**owner))["items"][:2]
    assert "workspace" not in earlier
    assert latest["workspace"] == {**_TEST, "check": "independent", "outcome": "failed", "failures": 1}
    assert "private" not in json.dumps(latest)
