"""Project-derived Agent privacy stays immutable across storage and recovery."""

import json
import sqlite3

import pytest
from test_agent_store import _create, _lease, _step
from test_agent_store import state as state

from audrey.app_state import ApplicationStore
from audrey.app_state.agents import (
    AgentTaskAccessError,
    AgentTaskConflictError,
    AgentTaskContextError,
)
from audrey.canonical_db_sources import database_source_rows, source_digest
from audrey.processing_policy import ProcessingPolicy, processing_scope


async def _private(state, **changes):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Private work",
                                                instructions="Use only the saved local decision.", private_required=True)
    return project, await _create(state, project_id=project.project_id, **changes)


async def _finish(state, task):
    for stage in ("plan", "research", "review"):
        task = await _step(state, task, stage, result=f"Saved {stage}.")
    return await state.store.agents.complete(**_lease(task), result="Saved private result.")


async def test_private_scope_is_derived_from_owned_project_in_full_internal_and_summary_records(state):
    project, created = await _private(state)
    assert created["private_required"] is True and created["project_context"]["current"]
    assert created["project_context"]["project_name"] == project.name
    summary = (await state.store.agents.list(user_id=state.owner.user_id, summary=True, project_id=project.project_id))[0]
    assert summary["private_required"] is True and type(summary["private_required"]) is bool
    task = await state.store.agents.claim()
    assert task["private_required"] is True
    context = await state.store.agents.resolve_project_context(**_lease(task))
    assert context["instructions"] == project.instructions
    assert await _create(state, project_id=project.project_id) == await state.store.agents.get(user_id=state.owner.user_id, task_id=created["id"])


async def test_standalone_and_ordinary_project_agents_keep_explicit_false_scope(state):
    standalone = await _create(state)
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Ordinary")
    ordinary = await _create(state, request_id="ordinary", project_id=project.project_id)
    assert standalone["private_required"] is False and ordinary["private_required"] is False
    assert all(task["private_required"] is False for task in await state.store.agents.list(user_id=state.owner.user_id, summary=True))


async def test_foreign_private_project_cannot_choose_another_owners_agent_scope(state):
    foreign = await state.store.projects.create(user_id=state.other.user_id, name="Other Private", private_required=True)
    with pytest.raises(AgentTaskAccessError):
        await _create(state, project_id=foreign.project_id)
    assert await state.store.agents.list(user_id=state.owner.user_id) == []


async def test_private_context_uses_frozen_plain_knowledge_without_persisting_copies(state):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Private",
                                                instructions="PRIVATE INSTRUCTION MARKER", private_required=True)
    entry = await state.store.knowledge.create(user_id=state.owner.user_id, project_id=project.project_id,
                                                kind="decision", text="PRIVATE SAVED DECISION MARKER")
    created = await _create(state, project_id=project.project_id)
    task = await state.store.agents.claim()
    context = await state.store.agents.resolve_project_context(**_lease(task))
    assert context["knowledge"][0]["text"] == entry["text"] and context["instructions"] == project.instructions
    manifest = dict(state.store._conn.execute("SELECT * FROM app_agent_project_contexts").fetchone())
    assert "PRIVATE" not in json.dumps(manifest)
    await state.store.knowledge.update(user_id=state.owner.user_id, project_id=project.project_id,
                                       entry_id=entry["id"], expected_revision=1, text="A revised decision.")
    with pytest.raises(AgentTaskContextError):
        await state.store.agents.reserve_operation(**_lease(task), step_id="plan")
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=created["id"])
    assert saved["private_required"] is True and not saved["project_context"]["current"]


async def test_private_message_provenance_matches_the_same_project_and_privacy(state):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Private", private_required=True)
    conversation = await state.store.conversations.create(user_id=state.owner.user_id, project_id=project.project_id, private_required=True)
    with processing_scope(ProcessingPolicy(local_models={"qwen3.8:latest": "a" * 64}, ollama_base_url="http://localhost:11434")):
        run = await state.store.conversations.begin_run(user_id=state.owner.user_id, conversation_id=conversation.conversation_id,
                                                       user_content="Use the saved private decision.", expected_private_required=True)
        await state.store.conversations.finish_run(user_id=state.owner.user_id, run_id=run.run.run_id,
                                                   outcome="succeeded", assistant_content="The approved internal code is CEDAR-17.")
    with state.store._lock:
        row = database_source_rows(state.store._conn, owner_id=state.owner.user_id, kind="message",
                                   source_id=run.user_message.message_id)[0]
    entry = await state.store.knowledge.create(user_id=state.owner.user_id, project_id=project.project_id,
        kind="decision", text="Use the approved private code.", sources=[{"source_id": f"message:{row['message_id']}", "revision": source_digest(row)}])
    created = await _create(state, project_id=project.project_id)
    assert created["project_context"]["knowledge"] == [{"id": entry["id"], "revision": 1}]
    task = await state.store.agents.claim()
    assert (await state.store.agents.resolve_project_context(**_lease(task)))["knowledge"][0]["text"] == entry["text"]


async def test_ordinary_context_does_not_read_a_private_report_as_knowledge_provenance(state, monkeypatch):
    _project, _created = await _private(state)
    task = await state.store.agents.claim()
    report = await _finish(state, task)
    ordinary = await state.store.projects.create(user_id=state.owner.user_id, name="Ordinary")
    entry = await state.store.knowledge.create(user_id=state.owner.user_id, project_id=ordinary.project_id,
        kind="decision", text="A note with a protected report reference.",
        sources=[{"source_id": f"agent:{report['id']}:report", "revision": "unavailable"}])
    calls = []

    def no_private_body(*args, **kwargs):
        calls.append(kwargs)
        return database_source_rows(*args, **kwargs)

    monkeypatch.setattr("audrey.app_state.agent_projects.database_source_rows", no_private_body)
    created = await _create(state, request_id="ordinary", project_id=ordinary.project_id)
    assert created["private_required"] is False
    assert entry["id"] not in {pin["id"] for pin in created["project_context"]["knowledge"]}
    assert not any(call.get("kind") == "agent" and call.get("source_id") == report["id"] for call in calls)


async def test_private_task_survives_reopen_completed_rerun_and_normal_response_refresh(state):
    project, created = await _private(state)
    task = await state.store.agents.claim()
    finished = await _finish(state, task)
    second = ApplicationStore(state.store.path)
    second.agents._clock = state.clock
    try:
        saved = await second.agents.get(user_id=state.owner.user_id, task_id=created["id"])
        assert saved == finished and saved["private_required"] is True
        queued = await second.agents.control(user_id=state.owner.user_id, task_id=created["id"], expected_revision=saved["revision"], action="rerun")
        assert queued["private_required"] is True and queued["steps"][0] == saved["steps"][0]
        task = await second.agents.claim()
        refreshed = second.agents.response_snapshot(user_id=state.owner.user_id, tasks=[queued])[0]
        assert refreshed["private_required"] is True and refreshed["status"] == "running"
        assert refreshed["project_context"]["project_id"] == project.project_id
        with pytest.raises(AgentTaskConflictError):
            second.agents.response_snapshot(user_id=state.owner.user_id, tasks=[{**queued, "private_required": False}])
    finally:
        second.close()


@pytest.mark.parametrize("initial_private", [False, True])
async def test_project_privacy_changes_cannot_reinterpret_frozen_task_context(state, initial_private):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Frozen", private_required=initial_private)
    created = await _create(state, project_id=project.project_id)
    task = await state.store.agents.claim()
    operation = await state.store.agents.reserve_operation(**_lease(task), step_id="plan")
    with state.store._lock, state.store._conn:
        if initial_private:
            state.store._conn.execute("DROP TRIGGER trg_app_projects_private_no_downgrade")
        state.store._conn.execute("UPDATE app_projects SET private_required=? WHERE project_id=?", (int(not initial_private), project.project_id))
    for action in (
        state.store.agents.validate_lease(**_lease(task)),
        state.store.agents.checkpoint(**_lease(task), step_id="plan", result="Late Plan."),
        state.store.agents.save_title(**_lease(task), step_id="plan", operation_id=operation, title="Late Private Task Title"),
    ):
        with pytest.raises(AgentTaskContextError):
            await action
    current = await state.store.agents.get(user_id=state.owner.user_id, task_id=created["id"])
    assert current["private_required"] is initial_private
    assert current["project_context"]["available"] is False and current["project_context"]["project_name"] is None
    retry = await _create(state, project_id=project.project_id)
    assert retry["id"] == created["id"] and retry["private_required"] is initial_private
    failed = await state.store.agents.fail(**_lease(task), error="The frozen Project changed.")
    with pytest.raises(AgentTaskContextError):
        await state.store.agents.control(user_id=state.owner.user_id, task_id=created["id"], expected_revision=failed["revision"], action="rerun")


async def test_schema51_migrates_old_tasks_as_ordinary_and_rolls_back_failed_privacy_installation(state):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Previously ordinary")
    created = await _create(state, project_id=project.project_id)
    with state.store._lock, state.store._conn:
        state.store._conn.execute("UPDATE app_projects SET private_required=1 WHERE project_id=?", (project.project_id,))
        state.store._conn.execute("DROP TRIGGER trg_app_agent_privacy_immutable")
        state.store._conn.execute("ALTER TABLE app_agent_tasks DROP COLUMN private_required")
        state.store._conn.execute("DELETE FROM app_schema_migrations WHERE version=51")
        state.store._conn.execute("CREATE TRIGGER reject_schema51 BEFORE INSERT ON app_schema_migrations "
                                 "WHEN NEW.version=51 BEGIN SELECT RAISE(ABORT,'simulated privacy migration failure'); END")
    with pytest.raises(sqlite3.IntegrityError, match="simulated privacy migration failure"):
        ApplicationStore(state.store.path)
    with state.store._lock, state.store._conn:
        assert "private_required" not in {row["name"] for row in state.store._conn.execute("PRAGMA table_info(app_agent_tasks)")}
        # Only migration 51 was removed. Later migrations are still installed.
        assert not state.store._conn.execute("SELECT 1 FROM app_schema_migrations WHERE version=51").fetchone()
        state.store._conn.execute("DROP TRIGGER reject_schema51")
    second = ApplicationStore(state.store.path)
    try:
        assert second.schema_version == 54
        task = await second.agents.get(user_id=state.owner.user_id, task_id=created["id"])
        assert task["private_required"] is False and not task["project_context"]["current"]
        assert second._conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        second.close()


async def test_schema51_partial_replay_preserves_true_scope_and_recreates_immutable_guard(state):
    _project, created = await _private(state)
    with state.store._lock, state.store._conn:
        state.store._conn.execute("DROP TRIGGER trg_app_agent_privacy_immutable")
        state.store._conn.execute("DELETE FROM app_schema_migrations WHERE version=51")
    second = ApplicationStore(state.store.path)
    try:
        assert await second.agents.get(user_id=state.owner.user_id, task_id=created["id"]) == created
        with pytest.raises(sqlite3.IntegrityError, match="privacy scope is immutable"), second._conn:
            second._conn.execute("UPDATE app_agent_tasks SET private_required=0")
        assert second._conn.execute("SELECT private_required FROM app_agent_tasks").fetchone()[0] == 1
    finally:
        second.close()
