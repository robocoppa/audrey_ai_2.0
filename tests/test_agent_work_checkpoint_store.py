"""Bounded adaptive Work state uses the canonical task and existing lease fences."""

import asyncio
import json
import sqlite3
from types import SimpleNamespace

import pytest
from test_agent_store import _create, _lease, _step
from test_agent_store import state as state
from test_coding_workspaces import _coding_task

from audrey.agent_dispatch import MAX_WORK_CHECKPOINTS, RECENT_WORK_RESULTS
from audrey.app_state import ApplicationStore
from audrey.app_state.agent_actions import Command
from audrey.app_state.agents import (
    AgentTaskAccessError,
    AgentTaskConflictError,
    AgentTaskContextError,
    AgentTaskError,
    AgentTaskStalledError,
)
from audrey.tools.agent_coding_workspace import coding_workspace_handler, coding_workspace_scope


async def _work(state, **changes):
    await _create(state, **changes)
    task = await state.store.agents.claim()
    task = await _step(state, task, "plan", result="The original saved Plan.")
    operation = await state.store.agents.reserve_operation(**_lease(task), step_id="research")
    return task, operation


async def _commit(state, task, operation, **changes):
    values = dict(**_lease(task), operation_id=operation, label="Source comparison",
                  summary="Compared the inspected public sources; two gaps remain.",
                  next_step="Resolve the two gaps and prepare the result.")
    values.update(changes)
    return await state.store.agents.commit_work_checkpoint(**values)


async def _get(state, task):
    return await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])


async def _act(state, task, action):
    current = await _get(state, task)
    return await state.store.agents.control(user_id=state.owner.user_id, task_id=task["id"],
        expected_revision=current["revision"], action=action)


async def test_checkpoint_commits_work_receipts_atomically_without_completing_stage_or_publishing_result(state):
    task, operation = await _work(state)
    second_operation = await state.store.agents.reserve_operation(**_lease(task), step_id="research")
    progress = await state.store.agents.save_work_progress(**_lease(task), note="A separate generated draft.")
    before = await _get(state, task)
    saved = await _commit(state, task, operation, replanned=True)
    checkpoint = saved["steps"][1]["work_checkpoints"][0]
    assert checkpoint == {"number": 1, "label": "Source comparison",
        "summary": "Compared the inspected public sources; two gaps remain.",
        "next_step": "Resolve the two gaps and prepare the result.", "replanned": True,
        "saved_at": state.clock().isoformat(), "operation_id": operation}
    assert saved["status"] == "running" and saved["current_step"] == "research"
    assert saved["steps"][0] == task["steps"][0]
    assert saved["steps"][1]["status"] == "running" and saved["steps"][1]["result"] == ""
    assert saved["steps"][1]["progress"] == progress and saved["result"] == ""
    assert saved["revision"] == before["revision"] + 1 and saved["operations"] == 3
    receipts = state.store._conn.execute(
        "SELECT operation_id,status FROM app_agent_operations WHERE step_id='research'",
    ).fetchall()
    assert {tuple(row) for row in receipts} == {(operation, "committed"), (second_operation, "committed")}
    stages = [tuple(row) for row in state.store._conn.execute(
        "SELECT stage,state FROM app_agent_events WHERE kind='stage' ORDER BY seq",
    )]
    assert stages == [("plan", "completed"), ("research", "started")]
    with pytest.raises(AgentTaskConflictError):
        await state.store.agents.checkpoint(**_lease(saved), step_id="research", result="No fresh final reservation.")
    final_operation = await state.store.agents.reserve_operation(**_lease(saved), step_id="research")
    completed = await state.store.agents.checkpoint(**_lease(saved), step_id="research", result="The final Work result.")
    assert final_operation != operation and completed["steps"][1]["work_checkpoints"] == [checkpoint]
    assert [tuple(row) for row in state.store._conn.execute(
        "SELECT stage,state FROM app_agent_events WHERE kind='stage' ORDER BY seq",
    )] == [("plan", "completed"), ("research", "completed")]


async def test_public_details_strip_receipts_and_summary_paths_omit_checkpoint_bodies(state):
    task, operation = await _work(state)
    saved = await _commit(state, task, operation)
    public = await _get(state, task)
    checkpoint = public["steps"][1]["work_checkpoints"][0]
    assert "operation_id" not in checkpoint and "operation_id" in saved["steps"][1]["work_checkpoints"][0]
    assert "work_checkpoints" not in public["steps"][0] and "work_checkpoints" not in public["steps"][2]
    assert operation not in repr(public)
    full_list = await state.store.agents.list(user_id=state.owner.user_id)
    assert full_list == [public]
    summaries = await state.store.agents.list(user_id=state.owner.user_id, summary=True)
    assert "work_checkpoints" not in repr(summaries) and checkpoint["summary"] not in repr(summaries)
    assert "work_checkpoints" not in repr(state.store.agents.response_snapshot(user_id=state.owner.user_id, tasks=summaries))
    assert state.store.agents.response_snapshot(user_id=state.owner.user_id, tasks=[public]) == [public]


async def test_identical_operation_retry_is_idempotent_but_changed_payload_or_other_committed_operation_is_rejected(state):
    task, operation = await _work(state)
    other = await state.store.agents.reserve_operation(**_lease(task), step_id="research")
    first, second = await asyncio.gather(_commit(state, task, operation), _commit(state, task, operation))
    assert first == second and len(first["steps"][1]["work_checkpoints"]) == 1
    row = dict(state.store._conn.execute("SELECT * FROM app_agent_tasks").fetchone())
    state.clock.advance(1)
    repeated = await _commit(state, task, operation, max_checkpoints=0)
    assert repeated["steps"][1]["work_checkpoints"] == first["steps"][1]["work_checkpoints"]
    assert dict(state.store._conn.execute("SELECT * FROM app_agent_tasks").fetchone()) == row
    with pytest.raises(AgentTaskConflictError, match="already committed"):
        await _commit(state, task, operation, summary="A different result for the same operation.")
    with pytest.raises(AgentTaskConflictError, match="new Work operation"):
        await _commit(state, task, other)


async def test_checkpoint_history_is_ordered_and_respects_current_configured_cap(state):
    task, operation = await _work(state)
    for number in range(1, 4):
        if number > 1:
            operation = await state.store.agents.reserve_operation(**_lease(task), step_id="research")
        task = await _commit(state, task, operation, label=f"Checkpoint {number}", replanned=number == 2)
    checkpoints = task["steps"][1]["work_checkpoints"]
    assert [item["number"] for item in checkpoints] == [1, 2, 3]
    assert [item["replanned"] for item in checkpoints] == [False, True, False]
    operation = await state.store.agents.reserve_operation(**_lease(task), step_id="research")
    for cap in (0, 2, 3):
        with pytest.raises(AgentTaskError, match="checkpoint allowance"):
            await _commit(state, task, operation, max_checkpoints=cap)
    task = await _commit(state, task, operation, max_checkpoints=5)
    assert len(task["steps"][1]["work_checkpoints"]) == 4
    operation = await state.store.agents.reserve_operation(**_lease(task), step_id="research")
    task = await _commit(state, task, operation, max_checkpoints=5)
    assert len(task["steps"][1]["work_checkpoints"]) == 5
    operation = await state.store.agents.reserve_operation(**_lease(task), step_id="research")
    with pytest.raises(AgentTaskError, match="checkpoint allowance"):
        await _commit(state, task, operation, max_checkpoints=5)


async def test_checkpoint_hands_off_across_accounts_and_restart_without_charging_wait_or_hiding_expiry(state):
    task, operation = await _work(state, limits={"max_operations": 2})
    agents = state.store.agents
    state.clock.advance(1)
    other = await _create(state, user_id=state.other.user_id)
    saved = await _commit(state, task, operation)
    assert saved["status"] == "queued" and saved["active_seconds"] == 1
    assert not saved["lease_token"] and saved["lease_expires_at"] is None
    public = await _get(state, task)
    assert public["steps"][1]["status"] == "pending"
    assert not {"yield_order", "checkpoint_count"} & public["steps"][1].keys()
    with pytest.raises(AgentTaskConflictError):
        await _commit(state, task, operation)
    with pytest.raises(AgentTaskConflictError):
        await agents.reserve_operation(**_lease(task), step_id="research")

    reopened = ApplicationStore(state.store.path)
    reopened.agents._clock = state.clock
    try:
        first = await reopened.agents.claim(max_attempts=1)
        assert first["id"] == other["id"]
        state.clock.advance(15)
        resumed = await reopened.agents.claim(max_attempts=1)
        assert resumed["id"] == task["id"] and resumed["attempts"] == 1
        assert resumed["active_seconds"] == 1 and resumed["operations"] == 2
        assert resumed["steps"][1]["work_checkpoints"] == saved["steps"][1]["work_checkpoints"]
        assert resumed["fence"] > task["fence"]
        await reopened.agents.reserve_operation(**_lease(resumed), step_id="research")
        state.clock.advance(61)
        assert await reopened.agents.claim(max_attempts=1) is None
        failed = await _get(state, task)
        assert failed["status"] == "failed" and "retry limit" in failed["error"]
    finally:
        reopened.close()


async def test_same_time_yields_rotate_including_an_older_continuation(state):
    task, operation = await _work(state)
    second = await _create(state, request_id="second")
    agents = state.store.agents
    assert (await _commit(state, task, operation))["status"] == "queued"
    for expected in (second, task, second, task):
        claimed = await agents.claim(max_attempts=1)
        assert claimed["id"] == expected["id"] and claimed["attempts"] == 1
        if claimed["current_step"] == "plan":
            claimed = await _step(state, claimed, "plan")
        assert await agents.claim() is None
        op = await agents.reserve_operation(**_lease(claimed), step_id="research")
        assert (await _commit(state, claimed, op))["status"] == "queued"
    await _act(state, task, "cancel")
    final = await agents.claim(max_attempts=1)
    assert final["id"] == second["id"]
    assert (await _get(state, task))["status"] == "cancelled"


async def test_repeated_findings_cannot_extend_operations_with_new_labels_and_pass_numbers(state):
    task, operation = await _work(state, limits={"max_operations": 2})
    lease = _lease(task)
    agents = state.store.agents
    for i, summary in enumerate(("Part 1 complete.", "part 2 COMPLETE!", "Part   3 complete")):
        if i:
            operation = await agents.reserve_operation(**lease, step_id="research")
        task = await _commit(state, task, operation, summary=summary, label=f"Part {i}", next_step=f"Do part {i+1}")
    with pytest.raises(AgentTaskError, match="operation allowance exhausted"):
        await agents.reserve_operation(**lease, step_id="research")


async def test_fresh_findings_can_advance_at_the_boundary_with_bounded_history(state):
    task, operation = await _work(state, limits={"max_operations": 1})
    lease = _lease(task)
    findings = ["North", "South", "East", "West", "Above", "Below", "Center"]
    for index, summary in enumerate(findings):
        if index:
            operation = await state.store.agents.reserve_operation(**lease, step_id="research")
        task = await _commit(state, task, operation, summary=summary, max_checkpoints=1)
    saved = task["steps"][1]["work_checkpoints"]
    assert [item["number"] for item in saved] == list(range(1, MAX_WORK_CHECKPOINTS + 1))
    assert [item["summary"] for item in saved] == findings[-MAX_WORK_CHECKPOINTS:]
    operation = await state.store.agents.reserve_operation(**lease, step_id="research")
    with pytest.raises(AgentTaskStalledError):
        await _commit(state, task, operation, summary="Center 2.", max_checkpoints=1)


async def test_novel_tool_results_allow_same_summary_and_repeats_remain_charged_after_reopen(state):
    task, operation = await _work(state, limits={"max_operations": 1})
    lease = _lease(task)
    agents = state.store.agents
    for index in range(RECENT_WORK_RESULTS + 2):
        if index:
            operation = await agents.reserve_operation(**lease, step_id="research")
        digest = f"{index:064x}"
        assert await agents.record_tool_progress(**lease, stage="research", digests=(digest, digest))
        task = await _commit(state, task, operation, max_checkpoints=1)
    step = task["steps"][1]
    assert len(step["work_checkpoints"]) == MAX_WORK_CHECKPOINTS
    assert len(step["result_digests"]) == RECENT_WORK_RESULTS
    assert step["checkpoint_count"] == 1 and digest not in repr(await _get(state, task))

    path = state.store.path
    state.store.close()
    state.store = ApplicationStore(path)
    agents = state.store.agents
    agents._clock = state.clock
    operation = await agents.reserve_operation(**lease, step_id="research")
    assert not await agents.record_tool_progress(**lease, stage="research", digests=(digest,))
    with pytest.raises(AgentTaskStalledError):
        await _commit(state, task, operation, max_checkpoints=1)
    with pytest.raises(AgentTaskStalledError):
        await agents.reserve_operation(**lease, step_id="research")


async def test_progress_is_fenced_private_and_scoped_to_the_active_stage(state):
    task, _ = await _work(state, limits={"max_operations": 1})
    lease = _lease(task)
    agents = state.store.agents
    digests = ("f" * 64,)
    with pytest.raises(AgentTaskError):
        await agents.record_tool_progress(**lease, stage="plan", digests=digests)
    with pytest.raises(AgentTaskError):
        await agents.record_tool_progress(**lease, stage="research", digests=("untrusted tool text",))
    with pytest.raises(AgentTaskConflictError):
        await agents.record_tool_progress(**lease, stage="review", digests=digests)
    assert await agents.record_tool_progress(**lease, stage="research", digests=digests)
    await agents.checkpoint(**lease, step_id="research", result="Completed Work.")
    await agents.reserve_operation(**lease, step_id="review")
    assert await agents.record_tool_progress(**lease, stage="review", digests=digests)
    await agents.reserve_operation(**lease, step_id="review")
    assert not await agents.record_tool_progress(**lease, stage="review", digests=digests)
    with pytest.raises(AgentTaskStalledError):
        await agents.reserve_operation(**lease, step_id="review")
    await agents.fail(**lease, error="Stopped.")
    await _act(state, task, "rerun")
    retry = await agents.claim()
    assert "result_digests" not in repr(retry)
    with pytest.raises(AgentTaskConflictError):
        await agents.record_tool_progress(**lease, stage="review", digests=digests)
    assert await agents.record_tool_progress(**_lease(retry), stage="review", digests=digests)
    assert digests[0] not in repr(await _get(state, task))


async def test_stall_preserves_pending_actions_for_the_new_lease(state):
    task, _ = await _work(state)
    agents = state.store.agents
    command = Command("save_progress", {"note": "An unfinished save."})
    action, = await agents.actions.ready(_lease(task), "research", [command])
    paused = await agents.pause_stalled(**_lease(task), error="Resume to continue.")
    assert paused["status"] == "paused"
    await _act(state, task, "resume")
    resumed = await agents.claim(max_attempts=1)
    pending, = await agents.actions.ready(_lease(resumed), "research")
    assert pending.action_id == action.action_id and pending.command == command
    assert pending.fence > action.fence
    await _act(state, task, "cancel")
    with pytest.raises(AgentTaskConflictError):
        await agents.pause_stalled(**_lease(resumed), error="Stale worker.")
    assert (await _get(state, task))["status"] == "cancelled"


async def test_renewed_noncoding_window_survives_rerun_with_lifetime_receipts(state):
    task, operation = await _work(state, limits={"max_operations": 2})
    await _commit(state, task, operation)
    await state.store.agents.fail(**_lease(task), error="Stopped")
    await _act(state, task, "rerun")
    retry = await state.store.agents.claim()
    assert retry["operations"] == 2 and retry["steps"][1]["work_checkpoints"]
    assert (await _step(state, retry, "research"))["operations"] == 3


async def test_coding_edits_renew_allowance_and_roll_visible_history_without_duplicate_commits(state):
    app, task, _ = await _coding_task(state, "original")
    agents = state.store.agents
    first = await agents.reserve_operation(**_lease(task), step_id="research")
    task = await _commit(state, task, first, label="Original", max_checkpoints=1)
    before = task["operations"]
    with coding_workspace_scope(app=app, principal=state.owner, task=task):
        edit = coding_workspace_handler(user_id=state.owner.storage_namespace)
        operation = await agents.reserve_operation(**_lease(task), step_id="research")
        unchanged = await edit({"action": "apply", "expected_revision": 1,
                                "changes": [{"path": "pkg/data.py", "content": "original"}]})
        assert unchanged["revision"] == 1
        with pytest.raises(AgentTaskError, match="checkpoint allowance"):
            await _commit(state, task, operation, max_checkpoints=1)
        for revision in range(2, 8):
            if revision > 2:
                operation = await agents.reserve_operation(**_lease(task), step_id="research")
            edited = await edit({"action": "append", "expected_revision": revision - 1, "path": "pkg/data.py",
                                 "new_text": f"\n# {revision}"})
            assert edited["revision"] == revision
            label = f"Revision {revision}"
            task = await _commit(state, task, operation, label=label, max_checkpoints=1)
            assert task["steps"][1]["coding_checkpoint_count"] == 1
            assert task["steps"][1]["coding_edit_revision"] == revision
            assert await _commit(state, task, operation, label=label, max_checkpoints=1) == task
    assert task["operations"] == before + 6
    public = await _get(state, task)
    checkpoints = public["steps"][1]["work_checkpoints"]
    assert len(checkpoints) == MAX_WORK_CHECKPOINTS
    assert [item["number"] for item in checkpoints] == list(range(1, 6))
    assert [item["label"] for item in checkpoints] == [f"Revision {n}" for n in range(3, 8)]
    assert all(key not in repr(public) for key in ("coding_checkpoint_count", "coding_edit_revision", "operation_id"))
    with pytest.raises(AgentTaskConflictError):
        await _commit(state, task, first, label="Original")
    assert await _get(state, task) == public

    review = await _step(state, task, "research")
    with coding_workspace_scope(app=app, principal=state.owner, task=review):
        edit = coding_workspace_handler(user_id=state.owner.storage_namespace)
        assert (await edit({"action": "append", "expected_revision": 7, "path": "pkg/data.py",
                            "new_text": "\n# reviewed"}))["revision"] == 8
    reviewed = await _step(state, review, "review")
    assert reviewed["steps"][1] == review["steps"][1]
    await agents.complete(**_lease(reviewed), result="Done.")
    await _act(state, task, "rerun")
    fresh = await agents.claim()
    assert fresh["steps"][0] == task["steps"][0]
    assert not {"work_checkpoints", "coding_checkpoint_count", "coding_edit_revision"} & fresh["steps"][1].keys()


@pytest.mark.parametrize("stage,window", [("research", 2), ("review", 3)])
async def test_fresh_source_renews_coding_operations_in_place_and_across_reopen(state, stage, window):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    app = SimpleNamespace(state=SimpleNamespace(application_store=state.store, cfg=SimpleNamespace(raw={})))
    agents = state.store.agents
    task, operation = await _work(state, project_id=project.project_id, coding_workspace=True,
                                  limits={"max_operations": window})
    lease = _lease(task)
    if stage == "review":
        task = await agents.checkpoint(**lease, step_id="research", result="Work saved.")
        operation = await agents.reserve_operation(**lease, step_id=stage)

    # Each edit uses the final reservation in its window. Retain a single
    # claim, all operation charges, and one stage event across the build.
    with coding_workspace_scope(app=app, principal=state.owner, task=task):
        edit = coding_workspace_handler(user_id=state.owner.storage_namespace)
        for revision in range(1, 5):
            if revision > 1:
                for _ in range(window):
                    operation = await agents.reserve_operation(**lease, step_id=stage)
            saved = await edit({"action": "apply", "expected_revision": revision - 1,
                                "changes": [{"path": "module.py", "content": f"VERSION = {revision}"}]})
            assert saved["revision"] == revision
            if stage == "research":
                task = await _commit(state, task, operation, max_checkpoints=1)
                assert await _commit(state, task, operation, max_checkpoints=1) == task
    assert state.store._conn.execute(
        "SELECT COUNT(*) FROM app_agent_events WHERE stage=? AND kind='stage'", (stage,),
    ).fetchone()[0] == 1

    reopened = ApplicationStore(state.store.path)
    reopened.agents._clock = state.clock
    try:
        for _ in range(window):
            await reopened.agents.reserve_operation(**lease, step_id=stage)
        with pytest.raises(AgentTaskError, match="operation allowance exhausted"):
            await reopened.agents.reserve_operation(**lease, step_id=stage)
        after = await reopened.agents.heartbeat(**lease)
        assert after["operations"] == 5 * window
        assert after["attempts"] == 1
        # The first edit records the empty starting tree on Work, even
        # when only Review made changes after the Work report was saved.
        assert after["steps"][1] == {**task["steps"][1], "pre_edit_revision": 0}
        assert "operation_base" not in after["limits"]
    finally:
        reopened.close()


async def test_repeated_and_empty_trees_do_not_refill_coding_operations_or_checkpoints(state):
    app, task, _ = await _coding_task(state, "original")
    agents = state.store.agents
    lease = _lease(task)
    with coding_workspace_scope(app=app, principal=state.owner, task=task):
        edit = coding_workspace_handler(user_id=state.owner.storage_namespace)
        revision = 1
        for index, content in enumerate(("changed", "changed", "original", None, "changed")):
            operation = await agents.reserve_operation(**lease, step_id="research")
            saved = await edit({"action": "apply", "expected_revision": revision,
                                "changes": [{"path": "pkg/data.py", "content": content}]})
            revision = saved["revision"]
            if index == 0:
                task = await _commit(state, task, operation, max_checkpoints=1)
            else:
                with pytest.raises(AgentTaskError, match="checkpoint allowance"):
                    await _commit(state, task, operation, max_checkpoints=1)
            row = state.store._conn.execute("SELECT limits_json FROM app_agent_tasks").fetchone()
            assert json.loads(row[0])["operation_base"] == task["operations"]
    assert revision == 5
    assert len((await _get(state, task))["steps"][1]["work_checkpoints"]) == 1


async def test_coding_operation_renewal_rolls_back_with_a_failed_source_commit(state):
    app, task, owner = await _coding_task(state, "original")
    with state.store._lock, state.store._conn:
        state.store._conn.execute(
            "CREATE TRIGGER reject_edit BEFORE UPDATE OF steps_json ON app_agent_tasks "
            "BEGIN SELECT RAISE(ABORT,'simulated task save failure'); END"
        )
    with coding_workspace_scope(app=app, principal=state.owner, task=task):
        edit = coding_workspace_handler(user_id=state.owner.storage_namespace)
        with pytest.raises(sqlite3.IntegrityError):
            await edit({"action": "append", "expected_revision": 1, "path": "pkg/data.py", "new_text": "!"})
    with state.store._lock:
        assert state.store.coding_workspaces.snapshot_locked(**owner)["revision"] == 1
        row = state.store._conn.execute("SELECT limits_json FROM app_agent_tasks").fetchone()
        assert "operation_base" not in json.loads(row[0])


async def test_unfinished_coding_renews_legacy_checkpoint_limit_only_on_explicit_rerun(state):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    task, operation = await _work(state, coding_workspace=True, project_id=project.project_id)
    agents = state.store.agents
    for number in range(3):
        if number:
            operation = await agents.reserve_operation(**_lease(task), step_id="research")
        task = await _commit(state, task, operation, label=f"Saved {number}")
    checkpoints = task["steps"][1]["work_checkpoints"]
    # Simulate an unfinished task saved before the separate counter existed.
    with state.store._lock, state.store._conn:
        state.store._conn.execute(
            "UPDATE app_agent_tasks SET steps_json=json_remove(steps_json,'$[1].coding_checkpoint_count') WHERE task_id=?",
            (task["id"],),
        )
    operation = await agents.reserve_operation(**_lease(task), step_id="research")
    with pytest.raises(AgentTaskError, match="checkpoint allowance"):
        await _commit(state, task, operation)
    await agents.fail(**_lease(task), error="Unfinished edits.")
    await _act(state, task, "rerun")
    retry = await agents.claim()
    assert retry["steps"][0] == task["steps"][0]
    assert retry["steps"][1]["coding_checkpoint_count"] == 0
    assert retry["steps"][1]["work_checkpoints"] == checkpoints
    operation = await agents.reserve_operation(**_lease(retry), step_id="research")
    retry = await _commit(state, retry, operation, label="New pass", max_checkpoints=1)
    await _act(state, retry, "pause")
    await _act(state, retry, "resume")
    resumed = await agents.claim()
    assert resumed["steps"] == retry["steps"]
    state.clock.advance(61)
    reclaimed = await agents.claim()
    assert reclaimed["steps"] == retry["steps"]
    waiting = await agents.request_input(**_lease(reclaimed), step_id="research", question="Which format?")
    await agents.answer_input(user_id=state.owner.user_id, task_id=task["id"],
                              expected_revision=waiting["revision"], request_id=waiting["input_requests"][0]["id"],
                              answer="Markdown")
    answered = await agents.claim()
    assert answered["steps"] == retry["steps"]
    operation = await agents.reserve_operation(**_lease(answered), step_id="research")
    with pytest.raises(AgentTaskError, match="checkpoint allowance"):
        await _commit(state, answered, operation, max_checkpoints=1)


@pytest.mark.parametrize("changes", [
    {"label": ""}, {"label": "é" * 61}, {"summary": " "}, {"summary": "é" * 801},
    {"next_step": ""}, {"next_step": "é" * 201}, {"summary": "\ud800"}, {"operation_id": ""},
    {"replanned": 1}, {"replanned": None}, {"replanned": "false"},
    {"max_checkpoints": -1}, {"max_checkpoints": 6}, {"max_checkpoints": True}, {"max_checkpoints": 2.0},
])
async def test_checkpoint_payload_is_nonempty_bounded_utf8_and_strictly_typed(state, changes):
    task, operation = await _work(state)
    before = await _get(state, task)
    with pytest.raises(AgentTaskError):
        await _commit(state, task, operation, **changes)
    assert await _get(state, task) == before


async def test_checkpoint_accepts_exact_utf8_boundaries_and_keeps_operation_internal(state):
    task, operation = await _work(state)
    task = await _commit(state, task, operation, label="é" * 60, summary="é" * 800, next_step="é" * 200)
    value = task["steps"][1]["work_checkpoints"][0]
    assert [len(value[key].encode()) for key in ("label", "summary", "next_step")] == [120, 1600, 400]


async def test_checkpoint_requires_active_work_and_a_reserved_identity_from_same_task_fence_and_stage(state):
    await _create(state)
    task = await state.store.agents.claim()
    plan_operation = await state.store.agents.reserve_operation(**_lease(task), step_id="plan")
    with pytest.raises(AgentTaskConflictError, match="active Work"):
        await _commit(state, task, plan_operation)
    task = await state.store.agents.checkpoint(**_lease(task), step_id="plan", result="Saved Plan.")
    with pytest.raises(AgentTaskConflictError):
        await _commit(state, task, plan_operation)
    with pytest.raises(AgentTaskConflictError):
        await _commit(state, task, "foreign-operation")
    work_operation = await state.store.agents.reserve_operation(**_lease(task), step_id="research")
    task = await state.store.agents.checkpoint(**_lease(task), step_id="research", result="Saved Work.")
    with pytest.raises(AgentTaskConflictError, match="active Work"):
        await _commit(state, task, work_operation)


async def test_committed_checkpoints_survive_actual_reopen_pause_question_and_unfinished_rerun_then_clear_after_completion(state):
    task, operation = await _work(state)
    saved = await _commit(state, task, operation)
    checkpoints = saved["steps"][1]["work_checkpoints"]
    await _act(state, task, "pause")
    second = ApplicationStore(state.store.path)
    second.agents._clock = state.clock
    try:
        paused = await second.agents.get(user_id=state.owner.user_id, task_id=task["id"])
        assert paused["steps"][1]["work_checkpoints"][0]["summary"] == checkpoints[0]["summary"]
        await second.agents.control(user_id=state.owner.user_id, task_id=task["id"], expected_revision=paused["revision"], action="resume")
        task = await second.agents.claim(max_attempts=1)
        assert task["steps"][1]["work_checkpoints"] == checkpoints
        waiting = await second.agents.request_input(**_lease(task), step_id="research", question="Which date range is required?")
        await second.agents.answer_input(user_id=state.owner.user_id, task_id=task["id"],
            expected_revision=waiting["revision"], request_id=waiting["input_requests"][0]["id"], answer="Use 2026.")
        task = await second.agents.claim()
        failed = await second.agents.fail(**_lease(task), error="Interrupted during unfinished Work.")
        await second.agents.control(user_id=state.owner.user_id, task_id=task["id"], expected_revision=failed["revision"], action="rerun")
        task = await second.agents.claim()
        assert task["steps"][1]["work_checkpoints"] == checkpoints and task["current_step"] == "research"
        for stage in ("research", "review"):
            await second.agents.reserve_operation(**_lease(task), step_id=stage)
            task = await second.agents.checkpoint(**_lease(task), step_id=stage, result=f"Saved {stage} result.")
        finished = await second.agents.complete(**_lease(task), result="Final result.")
        assert finished["steps"][1]["work_checkpoints"][0]["label"] == checkpoints[0]["label"]
        queued = await second.agents.control(user_id=state.owner.user_id, task_id=task["id"], expected_revision=finished["revision"], action="rerun")
        assert queued["steps"][0] == finished["steps"][0]
        assert "work_checkpoints" not in queued["steps"][1]
    finally:
        second.close()


@pytest.mark.parametrize("revocation", ["pause", "purge", "expired", "context", "file_inputs"])
async def test_checkpoint_publication_and_identical_retries_recheck_live_authority(state, revocation):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Work context", instructions="Use public sources.")
    task, operation = await _work(state, project_id=project.project_id)
    await _commit(state, task, operation)
    if revocation == "pause":
        await _act(state, task, "pause")
    elif revocation == "purge":
        await state.store.purge_local_user_data(user_id=state.owner.user_id)
    elif revocation == "expired":
        state.clock.advance(61)
    elif revocation == "context":
        await state.store.projects.update(user_id=state.owner.user_id, project_id=project.project_id, instructions="A changed source scope.")
    else:
        def revoked(_record):
            raise AgentTaskContextError("Selected files changed.")
        state.store.agents._fence_file_inputs = revoked
    with pytest.raises(AgentTaskAccessError if revocation == "purge" else AgentTaskConflictError):
        await _commit(state, task, operation)


async def test_checkpoint_active_time_and_saved_step_allowances_roll_back_receipts_and_metadata(state):
    task, operation = await _work(state)
    with state.store._lock, state.store._conn:
        row = state.store._conn.execute("SELECT steps_json FROM app_agent_tasks").fetchone()
        steps = json.loads(row[0])
        steps[1]["bounded_existing_metadata"] = "x" * 198900
        encoded = json.dumps(steps, ensure_ascii=False)
        assert len(encoded.encode()) < 200000
        state.store._conn.execute("UPDATE app_agent_tasks SET steps_json=?", (encoded,))
    before = state.store._conn.execute("SELECT steps_json FROM app_agent_tasks").fetchone()[0]
    with pytest.raises(AgentTaskError, match="saved step storage"):
        await _commit(state, task, operation, summary="s" * 1600, next_step="n" * 400)
    assert state.store._conn.execute("SELECT steps_json FROM app_agent_tasks").fetchone()[0] == before
    assert state.store._conn.execute("SELECT status FROM app_agent_operations WHERE operation_id=?", (operation,)).fetchone()[0] == "reserved"
    with state.store._lock, state.store._conn:
        state.store._conn.execute("UPDATE app_agent_tasks SET active_seconds=1800")
    with pytest.raises(AgentTaskError, match="active execution allowance"):
        await _commit(state, task, operation)


async def test_checkpoint_write_failure_rolls_back_operation_publication_and_keeps_stage_event_active(state):
    task, operation = await _work(state)
    before = await _get(state, task)
    with state.store._lock, state.store._conn:
        state.store._conn.execute("CREATE TRIGGER reject_checkpoint BEFORE UPDATE ON app_agent_tasks "
                                 "BEGIN SELECT RAISE(ABORT,'simulated task save failure'); END")
    with pytest.raises(sqlite3.IntegrityError):
        await _commit(state, task, operation)
    assert await _get(state, task) == before
    assert state.store._conn.execute("SELECT status FROM app_agent_operations WHERE operation_id=?", (operation,)).fetchone()[0] == "reserved"
    assert state.store._conn.execute("SELECT state FROM app_agent_events WHERE stage='research' AND kind='stage'").fetchone()[0] == "started"
    assert not state.store._conn.in_transaction
