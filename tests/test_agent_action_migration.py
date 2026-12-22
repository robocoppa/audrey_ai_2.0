"""Pending actions and receipts are mutually exclusive and scoped to the task owner."""

import sqlite3

import pytest
from test_agent_store import _create, _owner
from test_agent_store import state as state

from audrey.app_state import ApplicationStore
from audrey.app_state import store as store_module
from audrey.app_state.migrations import MIGRATIONS

_INSERT = """
    INSERT INTO app_agent_actions
      (task_id,user_id,stage,kind,state,arguments_json,receipt_json,created_at,finished_at)
    VALUES (?,?,?,'example',?,?,?,CURRENT_TIMESTAMP,?)
"""


async def test_schema54_rolls_back_and_replays_without_losing_pending_actions(tmp_path, monkeypatch):
    path = tmp_path / "application.sqlite"
    with monkeypatch.context() as patch:
        patch.setattr(store_module, "MIGRATIONS", tuple(item for item in MIGRATIONS if item[0] <= 53))
        previous = ApplicationStore(path)
        try:
            owner = await _owner(previous)
            task = await previous.agents.create(user_id=owner.user_id, objective="Write a guide.", request_id="legacy")
        finally:
            previous.close()

    with sqlite3.connect(path) as db:
        db.execute("CREATE TRIGGER reject_schema54 BEFORE INSERT ON app_schema_migrations "
                   "WHEN NEW.version=54 BEGIN SELECT RAISE(ABORT,'fixture'); END")
    with pytest.raises(sqlite3.IntegrityError, match="fixture"):
        ApplicationStore(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT MAX(version) FROM app_schema_migrations").fetchone()[0] == 53
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='app_agent_actions'").fetchone()
        db.execute("DROP TRIGGER reject_schema54")

    upgraded = ApplicationStore(path)
    try:
        assert upgraded.schema_version == 54
        assert await upgraded.agents.get(user_id=owner.user_id, task_id=task["id"]) == task
        with upgraded._conn as db:
            assert not db.execute("SELECT 1 FROM app_agent_actions").fetchone()
            action_id = db.execute(_INSERT, (task["id"], owner.user_id, "research", "pending", "{}", None, None)).lastrowid
            db.execute("DELETE FROM app_schema_migrations WHERE version=54")
    finally:
        upgraded.close()

    replayed = ApplicationStore(path)
    try:
        assert replayed.schema_version == 54
        db = replayed._conn
        row = db.execute("SELECT action_id,state,arguments_json FROM app_agent_actions").fetchone()
        assert tuple(row) == (action_id, "pending", "{}")
        assert [row["name"] for row in db.execute("PRAGMA index_info(idx_app_agent_actions_task)")] == [
            "task_id", "action_id",
        ]
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
    finally:
        replayed.close()


async def test_actions_require_one_valid_payload_and_the_correct_task_owner(state):
    task = await _create(state)
    owner = (task["id"], state.owner.user_id)
    now = task["created_at"]
    db = state.store._conn
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        db.execute(_INSERT, (task["id"], state.other.user_id, "research", "pending", "{}", None, None))
    for values in (
        ("plan", "pending", "{}", None, None),
        ("research", "unknown", None, "{}", now),
        ("research", "pending", None, None, None),
        ("research", "pending", "invalid", None, None),
        ("research", "pending", "[]", None, None),
        ("research", "pending", "{}", "{}", None),
        ("research", "pending", "{}", None, now),
        ("review", "committed", "{}", "{}", now),
        ("review", "committed", None, "{}", None),
        ("review", "committed", None, "invalid", now),
        ("review", "rejected", None, "null", now),
        ("review", "rejected", None, None, now),
    ):
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            db.execute(_INSERT, (*owner, *values))

    for outcome in ("committed", "rejected"):
        action_id = db.execute(_INSERT, (*owner, "review", "pending", "{}", None, None)).lastrowid
        db.execute("UPDATE app_agent_actions SET state=?,arguments_json=NULL,receipt_json='{}',finished_at=? "
                   "WHERE action_id=?", (outcome, now, action_id))
    assert db.execute("SELECT count(*) FROM app_agent_actions").fetchone()[0] == 2
    db.execute("DELETE FROM app_agent_tasks WHERE task_id=? AND user_id=?", owner)
    assert not db.execute("SELECT 1 FROM app_agent_actions").fetchone()
