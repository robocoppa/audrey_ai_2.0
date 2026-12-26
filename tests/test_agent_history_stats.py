"""Operator summaries use only aggregate metadata from the live application schema."""

import sqlite3

import pytest
from test_agent_executor import _answer, _coding_call, _coding_status
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_independent_acceptance import _CHALLENGE, _independent
from test_agent_independent_acceptance import _create as create_independent
from test_agent_input_store import _answer as answer_question
from test_agent_input_store import _waiting
from test_agent_python_release import _create as create_release
from test_agent_release_approval import _green, _pending
from test_agent_store import Clock, _control, _create, _lease
from test_agent_test_receipts import _save
from test_agent_test_worker import _worker
from test_coding_workspaces import _coding_task, _edit

from audrey.agent_history_stats import history_lines
from audrey.agent_runtime import AgentRuntime
from audrey.app_state.agent_actions import Command, executing
from audrey.app_state.transactions import write_transaction


def test_missing_database_is_never_created(tmp_path):
    path = tmp_path / "missing.sqlite"
    with pytest.raises(sqlite3.OperationalError):
        history_lines(path)
    assert not path.exists()


async def test_measure_verified_pair_before_approval_and_aggregate_without_content(file_state, tmp_path, monkeypatch):
    s = file_state
    clock = s.store.agents._clock = Clock()
    runtime = AgentRuntime(s.store.agents, s.executor)

    async def check(job):
        clock.advance(5)
        return await _green(job)

    async with _worker(tmp_path, monkeypatch, check):
        owner, pending = await _pending(s, clarify=True)
        assert "no timed completions" in history_lines(s.store.path)[1]
        await create_release(s)
        clock.advance(30)  # Includes the queue before the second assignment's tests.
        s.responses.extend([_answer("Work done."), _answer("Ready."), _coding_status()])
        assert await runtime.run_once()
    clock.advance(600)  # This wait for approval occurs after the first verification.
    await _control(s, pending, "approve", approval_id=pending["release_approval"]["id"])
    assert await runtime.run_once()
    assert (await s.store.agents.get(**owner))["status"] == "completed"
    lines = history_lines(s.store.path)
    assert "n=2 · median 25.0s · latest 40.0s" in lines[1]
    assert "0 retested" in lines[3]  # Different agents at revision 1.
    assert "1 asked · 1 answered" in lines[4]
    for value in (*owner.values(), "library.zip", "counted two", "Keep count.", "alice"):
        assert value not in str(lines)


@pytest.mark.parametrize("retest, seconds", [(False, 15), (True, 25)])
async def test_zip_timing_requires_the_last_matching_independent_and_suite_results(
    file_state, tmp_path, monkeypatch, retest, seconds,
):
    s = file_state
    clock = s.store.agents._clock = Clock()
    owner = await create_independent(s, approval=True)
    s.responses.append(_CHALLENGE)
    if retest:
        s.responses.append(_coding_call(action="test", revision=1))
    s.responses.extend([_answer("Ready."), _coding_status()])

    async def check(job):
        clock.advance(5)
        return _independent(job)

    runtime = AgentRuntime(s.store.agents, s.executor)
    async with _worker(tmp_path, monkeypatch, check):
        assert await runtime.run_once()
    pending = await s.store.agents.get(**owner)
    assert pending["approval_pending"]
    clock.advance(300)
    await _control(s, pending, "approve", approval_id=pending["release_approval"]["id"])
    assert await runtime.run_once()
    lines = history_lines(s.store.path)
    assert f"n=1 · median {seconds}.0s · latest {seconds}.0s" in lines[1]
    assert "independent output" not in str(lines)

    # A partial or inconsistent receipt must never turn into legacy timing.
    original = s.store._conn.execute("SELECT steps_json FROM app_agent_tasks").fetchone()[0]
    for key, value in (
        ("receipt.status", "failed"), ("receipt.revision", 2), ("sha256", "a" * 64),
        ("receipt.skipped", 1), ("receipt.tests_run", 1), ("receipt.tested_at", None), ("receipt", None),
    ):
        with s.store._lock, write_transaction(s.store._conn):
            s.store._conn.execute(
                "UPDATE app_agent_tasks SET steps_json=json_set(?, ?, ?)",
                (original, f"$[1].independent_check.{key}", value),
            )
        assert "no timed completions" in history_lines(s.store.path)[1], key


async def test_receipts_group_by_revision_and_ignore_pending_actions(state):
    _, task, project = await _coding_task(state, "private source")
    tasks = state.store.agents
    commands = [Command("workspace_test", {"revision": revision}) for revision in (1, 1, 2)]
    commands.extend(Command("save_progress", {"note": "private draft"}) for _ in range(4))
    actions = await tasks.actions.ready(_lease(task), "research", commands)
    for action in actions[:3]:
        revision = action.command.arguments["revision"]
        if revision == 2:
            _edit(state.store, **project, expected_revision=1, changes={"pkg/data.py": "edited"})
        with executing(action):
            _save(state.store, task, revision=revision)
    for action in actions[3:5]:
        with executing(action):
            await tasks.save_work_progress(**_lease(task), **action.command.arguments)
    await tasks.actions.reconcile(_lease(task), actions[5], failed=True)
    lines = history_lines(state.store.path)
    assert "5 committed · 1 rejected" in lines[2]
    assert "1 saved without changes · 1 retested" in lines[3]
    assert "private" not in str(lines)


async def test_latest_twenty_and_unanswered_questions(state):
    clock = state.store.agents._clock = Clock()
    assert "0 retained" in history_lines(state.store.path)[0]
    waiting, _ = await _waiting(state)
    assert "1 asked · 0 answered" in history_lines(state.store.path)[4]
    await answer_question(state, waiting)
    clock.advance(10)
    for index in range(20):
        task = await _create(state, request_id=f"new-{index}")
        await _control(state, task, "cancel")
    lines = history_lines(state.store.path)
    assert "20 retained" in lines[0]
    assert "0 asked · 0 answered" in lines[4]
