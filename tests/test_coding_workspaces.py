"""Owned coding text survives the Agent while revisions remain fenced."""

from __future__ import annotations

import asyncio
import sqlite3

import pytest
from test_agent_store import _control, _create, _lease, _owner, _step
from test_agent_store import state as state

from audrey.app_state import ApplicationStore
from audrey.app_state import store as store_module
from audrey.app_state.agents import AgentTaskAccessError, AgentTaskConflictError, AgentTaskError
from audrey.app_state.coding_workspaces import (
    MAX_CODING_WORKSPACE_REVISIONS,
    CodingWorkspaceConflictError,
)
from audrey.app_state.migrations import MIGRATIONS
from audrey.app_state.transactions import write_transaction


def _snapshot(store, *, user_id, project_id, revision=None):
    with store._lock:
        return store.coding_workspaces.snapshot_locked(user_id=user_id, project_id=project_id, revision=revision)


def _edit(store, *, user_id, project_id, expected_revision, changes):
    with store._lock, write_transaction(store._conn):
        return store.coding_workspaces.apply_locked(
            user_id=user_id, project_id=project_id, expected_revision=expected_revision, changes=changes,
        )


async def test_owned_workspace_survives_agent_and_database_reopening(state):
    owner = state.owner.user_id
    project = await state.store.projects.create(user_id=owner, name="Time loop")
    scope = dict(user_id=owner, project_id=project.project_id)
    with pytest.raises(AgentTaskError, match="require a Project"):
        await _create(state, coding_workspace=True)
    with pytest.raises(AgentTaskAccessError):
        await _create(state, user_id=state.other.user_id, coding_workspace=True, project_id=project.project_id)
    created = await _create(state, coding_workspace=True, project_id=project.project_id)
    assert created["coding_workspace"] is True
    assert await _create(state, coding_workspace=True, project_id=project.project_id) == created
    with pytest.raises(AgentTaskConflictError, match="Request identity"):
        await _create(state, project_id=project.project_id)
    assert (await state.store.agents.list(user_id=owner, summary=True))[0]["coding_workspace"] is True
    claimed = await state.store.agents.claim()
    assert claimed["coding_workspace"] is True
    await _step(state, claimed, "plan")
    event = await state.store.agents.start_event(**_lease(claimed), stage="research", kind="tool", tool="coding_workspace")
    await state.store.agents.finish_event(**_lease(claimed), seq=event, duration_ms=3)

    assert _snapshot(state.store, **scope) == {"revision": 0, "files": {}}
    initial = {"src/replay.py": "events = []\n", "README.md": "# Time Loop\n"}
    assert _edit(state.store, **scope, expected_revision=0, changes=initial) == {"revision": 1, "files": initial}
    assert _edit(state.store, **scope, expected_revision=1, changes=initial)["revision"] == 1
    with pytest.raises(AgentTaskAccessError):
        _snapshot(state.store, **(scope | {"user_id": state.other.user_id}))
    with pytest.raises(AgentTaskError):
        _edit(state.store, **scope, expected_revision=1, changes={"../untrusted.py": None})
    assert _snapshot(state.store, **scope)["files"] == initial

    task = await state.store.agents.get(user_id=owner, task_id=created["id"])
    cancelled = await _control(state, task, "cancel")
    assert await state.store.agents.delete(user_id=owner, task_id=task["id"], expected_revision=cancelled["revision"])
    reopened = ApplicationStore(state.store.path)
    try:
        assert _snapshot(reopened, **scope) == {"revision": 1, "files": initial}
        replay = await reopened.agents.create(
            **scope, objective="Revise the loop engine.", request_id="second", coding_workspace=True,
        )
        assert replay["coding_workspace"] is True
        assert _edit(reopened, **scope, expected_revision=1, changes={"README.md": None}) == {
            "revision": 2, "files": {"src/replay.py": initial["src/replay.py"]},
        }
        assert _snapshot(reopened, **scope, revision=1)["files"] == initial
        assert await reopened.projects.delete(**scope)
        with pytest.raises(AgentTaskAccessError):
            _snapshot(reopened, **scope)
        assert reopened._conn.execute("SELECT COUNT(*) FROM app_coding_workspace_revisions").fetchone()[0] == 0
    finally:
        reopened.close()


async def test_workspace_conflicts_and_history_are_bounded(state):
    owner = state.owner.user_id
    project = await state.store.projects.create(user_id=owner, name="Time loop")
    scope = dict(user_id=owner, project_id=project.project_id)
    second = ApplicationStore(state.store.path)
    try:
        results = await asyncio.gather(
            asyncio.to_thread(_edit, state.store, **scope, expected_revision=0, changes={"first.py": "value = 1\n"}),
            asyncio.to_thread(_edit, second, **scope, expected_revision=0, changes={"second.py": "value = 2\n"}),
            return_exceptions=True,
        )
        winners = [value for value in results if isinstance(value, dict)]
        conflicts = [value for value in results if isinstance(value, CodingWorkspaceConflictError)]
        assert len(winners) == len(conflicts) == 1
        assert winners[0] == _snapshot(second, **scope) and conflicts[0].current_revision == 1
        for rev in range(1, MAX_CODING_WORKSPACE_REVISIONS + 1):
            committed = _edit(second, **scope, expected_revision=rev, changes={"value.py": f"value = {rev}\n"})
            assert committed["revision"] == rev + 1
        with pytest.raises(AgentTaskAccessError, match="revision is unavailable"):
            _snapshot(second, **scope, revision=1)
        assert _snapshot(second, **scope, revision=2)["revision"] == 2
        assert _snapshot(second, **scope)["revision"] == MAX_CODING_WORKSPACE_REVISIONS + 1
    finally:
        second.close()


async def test_workspace_migration_preserves_ordinary_agent_and_events(tmp_path, monkeypatch):
    path = tmp_path / "application.sqlite"
    with monkeypatch.context() as patch:
        patch.setattr(store_module, "MIGRATIONS", tuple(item for item in MIGRATIONS if item[0] <= 51))
        previous = ApplicationStore(path)
        owner = await _owner(previous)
        await previous.agents.create(user_id=owner.user_id, objective="Do ordinary work.", request_id="legacy")
        task = await previous.agents.claim()
        event = await previous.agents.start_event(**_lease(task), stage="plan", kind="model")
        await previous.agents.finish_event(**_lease(task), seq=event, duration_ms=7)
        before = await previous.agents.get(user_id=owner.user_id, task_id=task["id"])
        activity = await previous.agents.events(user_id=owner.user_id, task_id=task["id"])
        previous.close()

    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TRIGGER reject_schema52 BEFORE INSERT ON app_schema_migrations "
            "WHEN NEW.version=52 BEGIN SELECT RAISE(ABORT,'fixture'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="fixture"):
        ApplicationStore(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT MAX(version) FROM app_schema_migrations").fetchone()[0] == 51
        assert all(row[1] != "coding_workspace" for row in db.execute("PRAGMA table_info(app_agent_tasks)"))
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='app_coding_workspace_revisions'").fetchone()
        db.execute("DROP TRIGGER reject_schema52")

    upgraded = ApplicationStore(path)
    try:
        assert upgraded.schema_version == 52
        assert await upgraded.agents.get(user_id=owner.user_id, task_id=task["id"]) == before
        assert await upgraded.agents.events(user_id=owner.user_id, task_id=task["id"]) == activity
        assert not upgraded._conn.execute("PRAGMA foreign_key_check").fetchall()
    finally:
        upgraded.close()

    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM app_schema_migrations WHERE version = 52")
    replayed = ApplicationStore(path)
    try:
        assert replayed.schema_version == 52
        assert await replayed.agents.get(user_id=owner.user_id, task_id=task["id"]) == before
        assert await replayed.agents.events(user_id=owner.user_id, task_id=task["id"]) == activity
        assert not replayed._conn.execute("PRAGMA foreign_key_check").fetchall()
    finally:
        replayed.close()
