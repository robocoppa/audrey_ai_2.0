"""Schema 50 preserves question history while allowing more than one run."""

import sqlite3

import pytest

from audrey.app_state import ApplicationStore
from audrey.app_state.agents import AgentTaskError
from audrey.app_state.migrations import MIGRATIONS


def _lease(task):
    return {"task_id": task["id"], "lease_token": task["lease_token"], "fence": task["fence"]}


def _questions(connection):
    return [dict(row) for row in connection.execute("SELECT * FROM app_agent_input_requests ORDER BY sequence_no")]


async def test_schema50_preserves_history_and_persists_explicit_reset_after_restart(tmp_path):
    path = tmp_path / "application.sqlite"
    store = ApplicationStore(path)
    try:
        owner = await store.resolve_external_identity(
            provider="test", subject="alice", email="alice@example.com", display_name="Alice",
            role="user", auth_method="test",
        )
        user_id = owner.user_id
        created = await store.agents.create(
            user_id=user_id, objective="Prepare a kickoff agenda.", request_id="clarification-rerun",
        )
        task_id = created["id"]
        for number in range(1, 4):
            task = await store.agents.claim()
            await store.agents.reserve_operation(**_lease(task), step_id="plan")
            waiting = await store.agents.request_input(**_lease(task), question=f"Required detail {number}?")
            request = waiting["input_requests"][-1]
            await store.notifications.mark_read(user_id=user_id, origin="agent", notice_id=request["id"])
            await store.agents.answer_input(
                user_id=user_id, task_id=task_id, request_id=request["id"],
                expected_revision=waiting["revision"], answer=f"Detail {number}.",
            )
        old_rows = _questions(store._conn)
    finally:
        store.close()

    with sqlite3.connect(path) as connection:
        connection.execute("DROP TRIGGER trg_app_agent_privacy_immutable")
        connection.execute("ALTER TABLE app_agent_tasks DROP COLUMN private_required")
        connection.execute("ALTER TABLE app_agent_tasks DROP COLUMN input_request_base")
        connection.executescript(dict(MIGRATIONS)[41])
        connection.execute("DELETE FROM app_schema_migrations WHERE version>=50")
        connection.execute(
            "CREATE TRIGGER reject_schema50 BEFORE INSERT ON app_schema_migrations "
            "WHEN NEW.version=50 BEGIN SELECT RAISE(ABORT,'fixture rollback'); END",
        )

    with pytest.raises(sqlite3.IntegrityError, match="fixture rollback"):
        ApplicationStore(path)
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        assert connection.execute("SELECT MAX(version) FROM app_schema_migrations").fetchone()[0] == 49
        assert "input_request_base" not in {row["name"] for row in connection.execute("PRAGMA table_info(app_agent_tasks)")}
        assert _questions(connection) == old_rows
        connection.execute("DROP TRIGGER reject_schema50")

    upgraded = ApplicationStore(path)
    try:
        assert upgraded.schema_version == 51
        assert _questions(upgraded._conn) == old_rows
        task = await upgraded.agents.claim()
        assert task["input_request_base"] == 0
        with pytest.raises(AgentTaskError, match="clarification allowance"):
            await upgraded.agents.request_input(**_lease(task), question="Fourth question before rerun?")
        failed = await upgraded.agents.fail(**_lease(task), error="Question limit reached.")
        queued = await upgraded.agents.control(
            user_id=user_id, task_id=task_id, expected_revision=failed["revision"], action="rerun",
        )
        assert queued["input_requests"] == failed["input_requests"]
    finally:
        upgraded.close()

    reopened = ApplicationStore(path)
    try:
        task = await reopened.agents.claim()
        assert task["input_request_base"] == 3 and task["id"] == task_id
        await reopened.agents.reserve_operation(**_lease(task), step_id="plan")
        waiting = await reopened.agents.request_input(**_lease(task), question="Fourth question after rerun?")
        assert waiting["status"] == "waiting_for_input" and len(waiting["input_requests"]) == 4
        assert "input_request_base" not in waiting
        with reopened._conn:
            reopened._conn.execute("DELETE FROM app_schema_migrations WHERE version=50")
    finally:
        reopened.close()

    replayed = ApplicationStore(path)
    try:
        assert replayed._conn.execute("SELECT input_request_base FROM app_agent_tasks").fetchone()[0] == 3
        assert _questions(replayed._conn)[:3] == old_rows
        assert _questions(replayed._conn)[3]["sequence_no"] == 4
        assert await replayed.agents.get(user_id=user_id, task_id=task_id) == waiting
        assert not replayed._conn.execute("PRAGMA foreign_key_check").fetchall()
    finally:
        replayed.close()
