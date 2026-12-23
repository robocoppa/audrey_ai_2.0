"""Durable agent recovery and cancellation without models, network or GPUs."""

from __future__ import annotations

import asyncio
import datetime as dt
from types import SimpleNamespace

import pytest

from audrey.agent_dispatch import (
    AgentDispatchStoppedError,
    AgentInputRequest,
    AgentReviewRepair,
    AgentWorkCheckpoint,
)
from audrey.agent_runtime import AgentRuntime
from audrey.app_state import ApplicationStore
from audrey.app_state.agents import AgentTaskConflictError


class Clock:
    def __init__(self):
        self.now = dt.datetime(2026, 10, 28, 12, tzinfo=dt.UTC)

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += dt.timedelta(seconds=seconds)


@pytest.fixture
async def state(tmp_path):
    path = tmp_path / "application.sqlite"
    store = ApplicationStore(path)
    owner = await store.resolve_external_identity(
        provider="test",
        subject="alice",
        email="alice@example.com",
        display_name="Alice",
        role="user",
        auth_method="test",
    )
    clock = Clock()
    store.agents._clock = clock
    value = SimpleNamespace(store=store, owner=owner, clock=clock, path=path)
    yield value
    value.store.close()


async def _create(state, *, request_id="request-1", **kwargs):
    return await state.store.agents.create(
        user_id=state.owner.user_id,
        objective="Compare the public release notes.",
        request_id=request_id,
        **kwargs,
    )


async def _get(state, task):
    return await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])


async def _control(state, task, action):
    current = await _get(state, task)
    return await state.store.agents.control(
        user_id=state.owner.user_id,
        task_id=task["id"],
        expected_revision=current["revision"],
        action=action,
    )


def _lease(task):
    return {"task_id": task["id"], "lease_token": task["lease_token"], "fence": task["fence"]}


def _runtime(state, executor, **kwargs):
    return AgentRuntime(state.store.agents, executor, poll_seconds=0.01, **kwargs)


async def test_rerun_preserves_saved_plan_and_reopens_the_operation_window(state):
    task = await _create(state, limits={"max_operations": 3})
    dispatched = []

    async def execute(current, step_id):
        dispatched.append(step_id)
        if step_id == "research" and current["attempts"] == 1:
            raise AgentDispatchStoppedError("Work did not finish.")
        return f"Saved {step_id}."

    runtime = _runtime(state, execute)
    assert await runtime.run_once()
    first = await _get(state, task)
    assert first["error"] == "Work did not finish."
    assert (await _control(state, task, "rerun"))["id"] == task["id"]
    assert await runtime.run_once()
    saved = await _get(state, task)
    assert saved["status"] == "completed" and saved["attempts"] == 2
    assert not saved["error"] and saved["steps"][0] == first["steps"][0]
    assert dispatched == ["plan", "research", "research", "review"]


async def test_waiting_for_input_survives_restart_and_releases_compute_until_answer(state):
    task = await _create(state)
    seen = []

    async def execute(current, step_id):
        seen.append((current["id"], step_id))
        if not current.get("input_requests"):
            state.clock.advance(2)
            return AgentInputRequest("Which public product should I research?")
        assert current["input_requests"][0]["answer"] == "Public Example Product"
        return f"Saved {step_id}"

    assert await _runtime(state, execute).run_once()
    waiting = await _get(state, task)
    assert waiting["status"] == "waiting_for_input" and all(step["status"] == "pending" for step in waiting["steps"])
    before = state.store._conn.execute("SELECT active_seconds,operations FROM app_agent_tasks").fetchone()
    assert before["active_seconds"] == 2
    state.store.close()
    state.clock.advance(86400)
    state.store = ApplicationStore(state.path)
    state.store.agents._clock = state.clock
    runtime = _runtime(state, execute)
    assert await runtime.run_once() is False
    assert await _get(state, task) == waiting
    pending = waiting["input_requests"][0]
    await state.store.agents.answer_input(
        user_id=state.owner.user_id, task_id=task["id"], request_id=pending["id"],
        expected_revision=waiting["revision"], answer="Public Example Product",
    )
    assert await runtime.run_once()
    saved = await _get(state, task)
    assert saved["id"] == task["id"] and saved["status"] == "completed"
    assert seen == [(task["id"], step) for step in ("plan", "plan", "research", "review")]
    after = state.store._conn.execute("SELECT active_seconds,operations FROM app_agent_tasks").fetchone()
    assert after["active_seconds"] == before["active_seconds"] and after["operations"] > before["operations"]


async def test_lost_question_acknowledgement_does_not_repeat_or_fail_the_waiting_task(state, monkeypatch):
    task = await _create(state)
    request_input = state.store.agents.request_input

    async def committed_then_disconnected(**kwargs):
        await request_input(**kwargs)
        raise RuntimeError("Simulated lost question acknowledgement")

    async def execute(_task, _step):
        return AgentInputRequest("Which public product?")

    monkeypatch.setattr(state.store.agents, "request_input", committed_then_disconnected)
    runtime = _runtime(state, execute)
    assert await runtime.run_once()
    assert await runtime.run_once() is False
    waiting = await _get(state, task)
    assert waiting["status"] == "waiting_for_input" and len(waiting["input_requests"]) == 1
    feed = await state.store.notifications.feed(user_id=state.owner.user_id)
    assert [item["kind"] for item in feed["items"]] == ["input_required"]


async def test_review_executor_cannot_create_an_input_wait(state):
    task = await _create(state)

    async def execute(_task, step):
        return AgentInputRequest("A late question?") if step == "review" else f"Saved {step}"

    assert await _runtime(state, execute).run_once()
    saved = await _get(state, task)
    assert saved["status"] == "failed" and saved["error"] == "Only Plan and Work can request user input."
    assert not saved["input_requests"] and saved["steps"][0]["status"] == "completed"


async def test_work_question_survives_restart_and_answer_repeats_only_work(state):
    task = await _create(state)
    seen = []

    async def execute(current, step_id):
        seen.append((current["id"], step_id))
        state.clock.advance(1)
        if step_id == "research" and not current["input_requests"]:
            return AgentInputRequest("Which garden name should the checklist use?")
        if step_id == "research":
            assert current["input_requests"][0]["step_id"] == "research"
            assert current["input_requests"][0]["answer"] == "Fern Circle"
        return f"Saved {step_id}"

    assert await _runtime(state, execute).run_once()
    waiting = await _get(state, task)
    plan = waiting["steps"][0]
    assert waiting["status"] == "waiting_for_input" and plan["result"] == "Saved plan"
    assert [step["status"] for step in waiting["steps"]] == ["completed", "pending", "pending"]
    before = dict(state.store._conn.execute("SELECT active_seconds,operations FROM app_agent_tasks").fetchone())
    state.store.close()
    state.clock.advance(86400)
    state.store = ApplicationStore(state.path)
    state.store.agents._clock = state.clock
    assert not await _runtime(state, execute).run_once()
    assert dict(state.store._conn.execute("SELECT active_seconds,operations FROM app_agent_tasks").fetchone()) == before
    pending = waiting["input_requests"][0]
    await state.store.agents.answer_input(user_id=state.owner.user_id, task_id=task["id"],
        request_id=pending["id"], expected_revision=waiting["revision"], answer="Fern Circle")
    assert await _runtime(state, execute).run_once()
    completed = await _get(state, task)
    assert completed["status"] == "completed" and completed["steps"][0] == plan
    assert completed["attempts"] == 2 and completed["result"] == "Saved review"
    assert seen == [(task["id"], stage) for stage in ("plan", "research", "research", "review")]
    usage = state.store._conn.execute("SELECT active_seconds,operations FROM app_agent_tasks").fetchone()
    assert usage["active_seconds"] == before["active_seconds"] + 2
    assert usage["operations"] == before["operations"] + 2


async def test_commits_the_plan_research_and_review_as_one_saved_result(state):
    task = await _create(state)
    seen = []

    async def execute(current, step_id):
        seen.append(step_id)
        assert current["operation_id"]
        assert current["current_step"] == step_id
        for earlier in current["steps"][: len(seen) - 1]:
            assert earlier["status"] == "completed"
            assert earlier["result"] == f"Saved {earlier['id']}"
        return f"Saved {step_id}"

    runtime = _runtime(state, execute)
    assert await runtime.run_once() is True
    saved = await _get(state, task)
    assert seen == ["plan", "research", "review"]
    assert saved["status"] == "completed" and saved["result"] == "Saved review"
    assert saved["attempts"] == 1
    assert await runtime.run_once() is False


@pytest.mark.parametrize("failure_step", ["research", "review"])
async def test_explicit_rerun_reuses_saved_plan_and_completed_stages_without_resetting_usage(state, failure_step):
    task = await _create(state)
    seen = []
    fail = True

    async def execute(current, step_id):
        seen.append((current["id"], step_id))
        state.clock.advance(1)
        if fail and step_id == failure_step:
            raise AgentDispatchStoppedError(f"{step_id.capitalize()} returned no report text.")
        return f"Saved {step_id}"

    runtime = _runtime(state, execute)
    assert await runtime.run_once()
    failed = await _get(state, task)
    assert failed["status"] == "failed"
    usage = dict(state.store._conn.execute(
        "SELECT attempts,operations,active_seconds FROM app_agent_tasks WHERE task_id=?", (task["id"],),
    ).fetchone())
    assert usage["active_seconds"] > 0 and usage["operations"] > 0

    queued = await _control(state, failed, "rerun")
    assert queued["id"] == task["id"] and queued["steps"] == failed["steps"]
    assert dict(state.store._conn.execute(
        "SELECT attempts,operations,active_seconds FROM app_agent_tasks WHERE task_id=?", (task["id"],),
    ).fetchone()) == usage
    fail = False
    assert await runtime.run_once()
    saved = await _get(state, task)
    assert saved["id"] == task["id"] and saved["status"] == "completed"
    assert saved["steps"][0]["result"] == "Saved plan"
    assert saved["attempts"] == 2
    expected = ["plan", "research", "research", "review"] if failure_step == "research" else [
        "plan", "research", "review", "review",
    ]
    assert seen == [(task["id"], step_id) for step_id in expected]
    receipts = state.store._conn.execute(
        "SELECT COUNT(*) FROM app_agent_operations WHERE task_id=?", (task["id"],),
    ).fetchone()[0]
    assert receipts == len(expected)


async def test_completed_rerun_executes_new_research_and_review_but_keeps_the_same_plan(state):
    task = await _create(state)
    seen = []

    async def execute(current, step_id):
        seen.append((current["id"], step_id))
        state.clock.advance(1)
        return f"Saved {step_id} on attempt {current['attempts']}"

    runtime = _runtime(state, execute)
    assert await runtime.run_once()
    completed = await _get(state, task)
    assert completed["result"] == "Saved review on attempt 1"
    queued = await _control(state, completed, "rerun")
    assert queued["steps"][0] == completed["steps"][0]
    assert queued["result"] == ""
    assert await runtime.run_once()
    saved = await _get(state, task)
    assert saved["id"] == task["id"] and saved["status"] == "completed"
    assert saved["steps"][0] == completed["steps"][0]
    assert saved["steps"][1]["result"] == "Saved research on attempt 2"
    assert saved["result"] == "Saved review on attempt 2"
    assert seen == [(task["id"], step_id) for step_id in ["plan", "research", "review", "research", "review"]]
    usage = state.store._conn.execute(
        "SELECT attempts,operations,active_seconds FROM app_agent_tasks WHERE task_id=?", (task["id"],),
    ).fetchone()
    assert tuple(usage) == (2, 5, 5)
    assert len(await state.store.agents.list(user_id=state.owner.user_id)) == 1


async def test_restart_after_an_expired_lease_reuses_committed_steps(state):
    task = await _create(state)
    claimed = await state.store.agents.claim(lease_seconds=2)
    lease = _lease(claimed)
    await state.store.agents.reserve_operation(**lease, step_id="plan")
    await state.store.agents.checkpoint(**lease, step_id="plan", result="Committed plan")
    await state.store.agents.reserve_operation(**lease, step_id="research")
    # Simulate the process disappearing after dispatch, before its next commit.
    state.store.close()
    state.clock.advance(3)
    state.store = ApplicationStore(state.path)
    state.store.agents._clock = state.clock
    seen = []

    async def execute(current, step_id):
        seen.append(step_id)
        assert current["steps"][0]["result"] == "Committed plan"
        return f"Recovered {step_id}"

    assert await _runtime(state, execute).run_once() is True
    saved = await _get(state, task)
    assert seen == ["research", "review"]
    assert saved["status"] == "completed" and saved["attempts"] == 2
    row = state.store._conn.execute(
        "SELECT operations,active_seconds FROM app_agent_tasks WHERE task_id=?",
        (task["id"],),
    ).fetchone()
    assert row["operations"] == 4 and row["active_seconds"] == 2


async def test_lost_checkpoint_acknowledgement_does_not_repeat_committed_work(state, monkeypatch):
    task = await _create(state)
    checkpoint = state.store.agents.checkpoint
    seen = []

    async def committed_then_disconnected(**kwargs):
        saved = await checkpoint(**kwargs)
        if kwargs["step_id"] == "plan":
            raise RuntimeError("Simulated lost acknowledgement")
        return saved

    async def execute(_task, step_id):
        seen.append(step_id)
        return f"Saved {step_id}"

    monkeypatch.setattr(state.store.agents, "checkpoint", committed_then_disconnected)
    runtime = _runtime(state, execute)
    await runtime.run_once()
    assert (await _get(state, task))["status"] == "queued"
    await runtime.run_once()
    assert seen == ["plan", "research", "review"]
    assert (await _get(state, task))["status"] == "completed"


async def test_work_checkpoint_acknowledgement_loss_recovers_after_restart_and_question(state, monkeypatch):
    task = await _create(state)
    commit = state.store.agents.commit_work_checkpoint
    chunk = AgentWorkCheckpoint("Outline complete", "Saved the outline", "Write the message", replanned=True)
    seen = []

    async def committed_then_disconnected(**kwargs):
        await commit(**kwargs)
        raise RuntimeError("Simulated lost checkpoint acknowledgement")

    async def execute(current, step_id):
        seen.append(step_id)
        if step_id != "research":
            return f"Saved {step_id}"
        assert current["work_checkpoint_limit"] == 1
        checkpoints = current["steps"][1].get("work_checkpoints", [])
        if not checkpoints:
            return chunk
        assert [(entry["label"], entry["next_step"], entry["replanned"]) for entry in checkpoints] == [
            (chunk.label, chunk.next_step, True),
        ]
        if not current.get("input_requests"):
            return AgentInputRequest("What is the required subject line?")
        assert current["input_requests"][0]["answer"] == "Welcome"
        return "Finished Work"

    monkeypatch.setattr(state.store.agents, "commit_work_checkpoint", committed_then_disconnected)
    assert await _runtime(state, execute, max_work_checkpoints=1).run_once()
    assert (await _get(state, task))["status"] == "queued"
    state.store.close()
    state.store = ApplicationStore(state.path)
    state.store.agents._clock = state.clock
    runtime = _runtime(state, execute, max_work_checkpoints=1)
    assert await runtime.run_once()
    waiting = await _get(state, task)
    assert waiting["status"] == "waiting_for_input"
    assert waiting["steps"][1]["work_checkpoints"][0]["summary"] == chunk.summary
    assert "operation_id" not in waiting["steps"][1]["work_checkpoints"][0]
    await state.store.agents.answer_input(
        user_id=state.owner.user_id, task_id=task["id"], request_id=waiting["input_requests"][0]["id"],
        expected_revision=waiting["revision"], answer="Welcome",
    )
    assert await runtime.run_once()
    saved = await _get(state, task)
    assert seen == ["plan", "research", "research", "research", "review"]
    assert saved["status"] == "completed" and saved["result"] == "Saved review"
    assert saved["steps"][0]["result"] == "Saved plan" and saved["steps"][1]["result"] == "Finished Work"
    assert len(saved["steps"][1]["work_checkpoints"]) == 1
    operations = state.store._conn.execute(
        "SELECT operations FROM app_agent_tasks WHERE task_id=?", (task["id"],),
    ).fetchone()[0]
    assert operations == 5


async def test_checkpoint_yields_to_same_owner_then_resumes_work_without_retry(state, monkeypatch):
    first = await _create(state)
    working, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    seen, leases = [], []
    chunk = AgentWorkCheckpoint("Notes compared", "The new release adds offline access.", "Write the report")
    complete = state.store.agents.complete

    async def observe_completion(**kwargs):
        saved = await complete(**kwargs)
        if kwargs["task_id"] == first["id"]:
            finished.set()
        return saved

    async def execute(current, step_id):
        seen.append((current["id"], step_id))
        if current["id"] == first["id"] and step_id == "research":
            leases.append(_lease(current))
            if len(leases) == 1:
                working.set()
                await release.wait()
                return chunk
            assert current["steps"][0]["result"] == "Saved plan"
            assert current["steps"][1]["work_checkpoints"][-1]["summary"] == chunk.summary
        return f"Saved {step_id}"

    # Both handoffs must wake the dispatcher well before its next poll.
    monkeypatch.setattr(state.store.agents, "complete", observe_completion)
    runtime = AgentRuntime(state.store.agents, execute, poll_seconds=60, max_attempts=1, max_concurrent_users=1)
    await runtime.start()
    try:
        async with asyncio.timeout(2):
            await working.wait()
            state.clock.advance(1)
            second = await _create(state, request_id="request-2")
            release.set()
            await finished.wait()
    finally:
        await asyncio.wait_for(runtime.stop(), timeout=2)

    assert seen == [
        (first["id"], "plan"), (first["id"], "research"),
        (second["id"], "plan"), (second["id"], "research"), (second["id"], "review"),
        (first["id"], "research"), (first["id"], "review"),
    ]
    before, after = leases
    assert after["fence"] > before["fence"] and after["lease_token"] != before["lease_token"]
    for task in (first, second):
        saved = await _get(state, task)
        assert saved["status"] == "completed" and saved["attempts"] == 1
        events = await state.store.agents.events(user_id=state.owner.user_id, task_id=task["id"])
        assert [(e["stage"], e["state"], e["attempt"]) for e in reversed(events["items"])] == [
            ("plan", "completed", 1), ("research", "completed", 1), ("review", "completed", 1),
        ]


async def test_uncontended_noncoding_work_renews_operations_and_keeps_only_recent_checkpoints(state):
    task = await _create(state, limits={"max_operations": 2})
    modules = ("Editor", "Calendar", "Inbox", "Dashboard", "Gallery", "Reader", "Planner", "Map", "Chat", "Search")
    findings = (
        "supports offline use", "adds keyboard navigation", "loads large files faster", "saves custom themes",
        "displays translated labels", "remembers pinned items", "exports to PDF", "synchronizes across devices",
        "restores deleted entries", "fixes missing notifications",
    )
    summaries = [f"{module} now {finding}." for module in modules for finding in findings]
    leases = set()
    completed = []

    async def execute(current, step_id):
        leases.add((current["fence"], current["lease_token"]))
        if step_id == "research":
            history = current["steps"][1].get("work_checkpoints", [])
            assert [entry["summary"] for entry in history] == completed[-5:]
            if len(completed) < len(summaries):
                completed.append(summaries[len(completed)])
                return AgentWorkCheckpoint("Release note compared", completed[-1], "Compare the next change")
        return f"Saved {step_id}"

    assert await _runtime(state, execute, max_attempts=1).run_once()
    saved = await _get(state, task)
    assert saved["status"] == "completed" and saved["attempts"] == 1
    assert len(leases) == 1 and completed == summaries
    assert [entry["summary"] for entry in saved["steps"][1]["work_checkpoints"]] == summaries[-5:]
    operations = state.store._conn.execute(
        "SELECT operations FROM app_agent_tasks WHERE task_id=?", (task["id"],),
    ).fetchone()[0]
    assert operations == len(summaries) + 3


@pytest.mark.parametrize("limit", [0, 1])
async def test_work_checkpoint_limit_stops_unfinished_work_without_completing_it(state, limit):
    task = await _create(state)
    seen = []

    async def execute(current, step_id):
        seen.append(step_id)
        if step_id == "plan":
            return "Saved plan"
        assert current["work_checkpoint_limit"] == limit
        return AgentWorkCheckpoint("Outline complete", "Saved the outline", "Write the message")

    runtime = _runtime(state, execute, max_work_checkpoints=limit)
    assert await runtime.run_once() and not await runtime.run_once()
    saved = await _get(state, task)
    assert seen == ["plan", *(["research"] * (limit + 1))]
    assert saved["attempts"] == 1 and saved["result"] == ""
    if limit:
        assert saved["status"] == "paused" and "progress" in saved["error"]
    else:
        assert saved["status"] == "failed" and saved["error"] == "Work reached its checkpoint limit before finishing."
    assert len(saved["steps"][1].get("work_checkpoints", [])) == limit


@pytest.mark.parametrize("step_that_returns_checkpoint", ["plan", "review"])
async def test_checkpoint_results_are_rejected_outside_work(state, step_that_returns_checkpoint):
    task = await _create(state)

    async def execute(_current, step_id):
        if step_id == step_that_returns_checkpoint:
            return AgentWorkCheckpoint("Outline complete", "Saved the outline", "Write the message")
        return f"Saved {step_id}"

    assert await _runtime(state, execute).run_once()
    saved = await _get(state, task)
    assert saved["status"] == "failed" and saved["error"] == "Only Work can save a checkpoint."
    assert all(not step.get("work_checkpoints") for step in saved["steps"])


async def test_pause_during_work_preserves_the_last_checkpoint_and_fences_the_next(state):
    task = await _create(state)

    async def execute(current, step_id):
        if step_id == "plan":
            return "Saved plan"
        if not current["steps"][1].get("work_checkpoints"):
            return AgentWorkCheckpoint("Outline complete", "Saved the outline", "Write the message")
        await _control(state, task, "pause")
        return AgentWorkCheckpoint("Revoked late result", "Late text", "Continue late work")

    assert await _runtime(state, execute).run_once()
    saved = await _get(state, task)
    assert saved["status"] == "paused"
    assert [entry["label"] for entry in saved["steps"][1]["work_checkpoints"]] == ["Outline complete"]


async def test_lost_completion_acknowledgement_preserves_the_completed_result(state, monkeypatch):
    task = await _create(state)
    complete = state.store.agents.complete
    seen = []

    async def complete_then_disconnect(**kwargs):
        await complete(**kwargs)
        raise RuntimeError("Simulated lost delivery acknowledgement")

    async def execute(_task, step_id):
        seen.append(step_id)
        return f"Saved {step_id}"

    monkeypatch.setattr(state.store.agents, "complete", complete_then_disconnect)
    runtime = _runtime(state, execute)
    assert await runtime.run_once() is True
    assert await runtime.run_once() is False
    saved = await _get(state, task)
    assert saved["status"] == "completed" and saved["result"] == "Saved review"
    assert seen == ["plan", "research", "review"]


@pytest.mark.parametrize("action", ["pause", "cancel"])
async def test_controls_fence_a_result_returning_before_the_next_heartbeat(state, action):
    task = await _create(state)
    started, release = asyncio.Event(), asyncio.Event()

    async def execute(_task, _step):
        started.set()
        await release.wait()
        return "This late result must not be saved."

    attempt = asyncio.create_task(_runtime(state, execute).run_once())
    await asyncio.wait_for(started.wait(), timeout=2)
    await _control(state, task, action)
    release.set()
    await asyncio.wait_for(attempt, timeout=2)
    saved = await _get(state, task)
    assert saved["status"] == {"pause": "paused", "cancel": "cancelled"}[action]
    assert saved["result"] == "" and all(step["result"] == "" for step in saved["steps"])


@pytest.mark.parametrize("revoke_owner", [False, True])
async def test_heartbeat_cancels_work_after_pause_or_owner_revocation(state, revoke_owner):
    task = await _create(state)
    started, stopped = asyncio.Event(), asyncio.Event()

    async def execute(_task, _step):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    attempt = asyncio.create_task(_runtime(state, execute).run_once())
    await asyncio.wait_for(started.wait(), timeout=2)
    if revoke_owner:
        with state.store._lock:
            state.store._conn.execute(
                "UPDATE app_users SET status='disabled' WHERE user_id=?",
                (state.owner.user_id,),
            )
            state.store._conn.commit()
    else:
        await _control(state, task, "pause")
    await asyncio.wait_for(attempt, timeout=2)
    assert stopped.is_set()
    row = state.store._conn.execute(
        "SELECT result FROM app_agent_tasks WHERE task_id=?",
        (task["id"],),
    ).fetchone()
    assert row["result"] == ""


@pytest.mark.parametrize("limit", [0, 17, 2.0, True])
def test_dispatcher_rejects_invalid_concurrent_user_limit(limit):
    with pytest.raises(ValueError, match="concurrent agent user limit"):
        AgentRuntime(None, None, max_concurrent_users=limit)


async def test_dispatcher_rotates_owners_on_completion_and_requeues_all_on_stop(state):
    async def other_owner(name):
        owner = await state.store.resolve_external_identity(
            provider="test", subject=name, email=f"{name}@example.com",
            display_name=name.title(), role="user", auth_method="test",
        )
        return SimpleNamespace(store=state.store, owner=owner)

    bob, carol = await other_owner("bob"), await other_owner("carol")
    first = await _create(state)
    state.clock.advance(1)
    same_owner = await _create(state, request_id="request-2")
    state.clock.advance(1)
    second = await _create(bob)
    state.clock.advance(1)
    third = await _create(carol)
    started = {task["id"]: asyncio.Event() for task in (first, same_owner, second, third)}
    release_second = asyncio.Event()
    interrupted = set()

    async def execute(task, step_id):
        if step_id == "plan":
            started[task["id"]].set()
            if task["id"] == second["id"]:
                await release_second.wait()
            else:
                try:
                    await asyncio.Event().wait()
                finally:
                    interrupted.add(task["id"])
        return f"Saved {step_id}"

    # A long poll makes the completion notification necessary for Carol to start.
    runtime = AgentRuntime(state.store.agents, execute, poll_seconds=60, max_concurrent_users=2)
    await runtime.start()
    try:
        async with asyncio.timeout(2):
            await started[first["id"]].wait()
            await started[second["id"]].wait()
            assert (await _get(state, same_owner))["status"] == "queued"
            assert (await _get(carol, third))["status"] == "queued"
            release_second.set()
            await started[third["id"]].wait()
            assert (await _get(bob, second))["status"] == "completed"
            assert (await _get(state, first))["status"] == "running"
    finally:
        await asyncio.wait_for(runtime.stop(), timeout=2)
    assert interrupted == {first["id"], third["id"]}
    assert (await _get(state, first))["status"] == "queued"
    assert (await _get(carol, third))["status"] == "queued"
    assert (await _get(state, same_owner))["attempts"] == 0


async def test_stop_requeues_a_claim_returning_during_shutdown(state, monkeypatch):
    task = await _create(state)
    committed, release, started = asyncio.Event(), asyncio.Event(), asyncio.Event()
    claim = state.store.agents.claim

    async def delayed_claim(**kwargs):
        result = await claim(**kwargs)
        committed.set()
        await release.wait()
        return result

    async def execute(_task, _step):
        started.set()
        return "Unexpected work"

    monkeypatch.setattr(state.store.agents, "claim", delayed_claim)
    runtime = _runtime(state, execute)
    await runtime.start()
    await asyncio.wait_for(committed.wait(), timeout=2)
    stopping = asyncio.create_task(runtime.stop())
    await asyncio.sleep(0)
    release.set()
    await asyncio.wait_for(stopping, timeout=2)
    assert not started.is_set()
    saved = await _get(state, task)
    assert saved["status"] == "queued" and saved["attempts"] == 1


async def test_shutdown_requeues_and_the_next_runtime_continues_after_saved_plan(state):
    task = await _create(state)
    started, stopped = asyncio.Event(), asyncio.Event()
    seen = []

    async def execute(_task, step_id):
        seen.append(step_id)
        if step_id == "research":
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()
        return f"Saved {step_id}"

    runtime = _runtime(state, execute)
    await runtime.start()
    await runtime.start()  # Lifecycle startup is idempotent.
    await asyncio.wait_for(started.wait(), timeout=2)
    await asyncio.wait_for(runtime.stop(), timeout=2)
    assert stopped.is_set()
    saved = await _get(state, task)
    assert saved["status"] == "queued" and saved["steps"][0]["status"] == "completed"

    async def recover(_task, step_id):
        seen.append(step_id)
        return f"Recovered {step_id}"

    await _runtime(state, recover).run_once()
    assert seen == ["plan", "research", "research", "review"]
    saved = await _get(state, task)
    assert saved["status"] == "completed" and saved["attempts"] == 2


@pytest.mark.parametrize("stalled", [False, True])
async def test_shutdown_and_stall_timeout_bound_a_cancellation_resistant_provider(state, stalled):
    task = await _create(state, limits={"max_active_seconds": None})
    provider_tasks = []
    started, cancelled, release, returned = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )

    async def execute(_task, _step):
        provider_tasks.append(asyncio.current_task())
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            # Some provider libraries finish their cleanup before returning.
            # Ignore repeated cancellation to exercise the bounded drain.
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    continue
        returned.set()
        return "Late provider result"

    runtime = _runtime(state, execute, step_timeout_seconds=0.15 if stalled else 600)
    await runtime.start()
    await asyncio.wait_for(started.wait(), timeout=2)
    try:
        if stalled:
            await asyncio.wait_for(cancelled.wait(), timeout=2)
        await asyncio.wait_for(runtime.stop(), timeout=2)
        assert cancelled.is_set() and not returned.is_set()
        assert (await _get(state, task))["status"] == ("paused" if stalled else "queued")
    finally:
        release.set()
        await asyncio.wait_for(returned.wait(), timeout=2)
        # Let the old work attempt its fenced checkpoint and settle.
        await asyncio.wait_for(asyncio.gather(*provider_tasks, return_exceptions=True), timeout=2)
    saved = await _get(state, task)
    assert all(step["result"] == "" for step in saved["steps"])


async def test_ordinary_failures_are_bounded_and_do_not_persist_provider_errors(state):
    task = await _create(state)
    calls = 0

    async def execute(_task, _step):
        nonlocal calls
        calls += 1
        raise RuntimeError("credential=secret and private provider content")

    runtime = _runtime(state, execute, max_attempts=2)
    assert await runtime.run_once() is True
    assert await runtime.run_once() is True
    assert await runtime.run_once() is False
    saved = await _get(state, task)
    assert calls == 2 and saved["attempts"] == 2 and saved["status"] == "failed"
    assert "credential" not in str(saved) and "private provider" not in str(saved)


async def test_explicit_rerun_renews_only_retry_allowance_across_restart(state):
    task = await _create(state)
    seen = []
    fail = True

    async def execute(current, step_id):
        seen.append((step_id, current["attempts"]))
        state.clock.advance(1)
        if fail and step_id == "research":
            raise RuntimeError("Transient transport failure")
        return f"Saved {step_id}"

    runtime = _runtime(state, execute, max_attempts=2)
    for cycle in range(2):
        assert await runtime.run_once()
        assert await runtime.run_once()
        assert not await runtime.run_once()
        failed = await _get(state, task)
        assert failed["status"] == "failed" and failed["attempts"] == (cycle + 1) * 2
        saved_plan = failed["steps"][0]
        assert saved_plan["result"] == "Saved plan"
        before = dict(state.store._conn.execute(
            "SELECT operations,active_seconds FROM app_agent_tasks WHERE task_id=?", (task["id"],),
        ).fetchone())
        queued = await _control(state, task, "rerun")
        assert queued["id"] == task["id"] and queued["steps"][0] == saved_plan
        assert queued["attempts"] == failed["attempts"]
        state.store.close()
        state.store = ApplicationStore(state.path)
        state.store.agents._clock = state.clock
        runtime = _runtime(state, execute, max_attempts=2)
        assert await _get(state, task) == queued
        after = dict(state.store._conn.execute(
            "SELECT operations,active_seconds FROM app_agent_tasks WHERE task_id=?", (task["id"],),
        ).fetchone())
        assert after == before

    fail = False
    assert await runtime.run_once()
    completed = await _get(state, task)
    assert completed["status"] == "completed" and completed["attempts"] == 5
    assert completed["steps"][0] == saved_plan
    assert seen == [("plan", 1), ("research", 1), ("research", 2), ("research", 3),
                    ("research", 4), ("research", 5), ("review", 5)]
    usage = state.store._conn.execute(
        "SELECT operations,active_seconds FROM app_agent_tasks WHERE task_id=?", (task["id"],),
    ).fetchone()
    assert usage["operations"] > before["operations"]
    assert usage["active_seconds"] > before["active_seconds"]


async def test_pausing_and_resuming_neither_spends_nor_resets_automatic_retries(state):
    task = await _create(state)
    calls = 0

    async def execute(_task, _step):
        nonlocal calls
        calls += 1
        if calls in {1, 4}:
            raise RuntimeError("Transient transport failure")
        await _control(state, task, "pause")
        return "Revoked result"

    runtime = _runtime(state, execute, max_attempts=2)
    assert await runtime.run_once() is True
    for _ in range(2):
        assert await runtime.run_once() is True
        assert (await _get(state, task))["status"] == "paused"
        await _control(state, task, "resume")
    assert await runtime.run_once() is True
    assert await runtime.run_once() is False
    saved = await _get(state, task)
    assert calls == 4 and saved["attempts"] == 4 and saved["status"] == "failed"
    assert all(step["result"] == "" for step in saved["steps"])


async def test_dispatch_policy_stops_are_terminal_without_retrying(state):
    task = await _create(state)

    async def execute(_task, _step):
        raise AgentDispatchStoppedError("Public research is unavailable for this account.")

    runtime = _runtime(state, execute)
    assert await runtime.run_once() is True
    assert await runtime.run_once() is False
    saved = await _get(state, task)
    assert saved["attempts"] == 1 and saved["status"] == "failed"
    assert saved["error"] == "Public research is unavailable for this account."


@pytest.mark.parametrize("result", ["", " ", None, "x" * 65, "界" * 22000])
async def test_invalid_or_excessive_step_outputs_stop_without_retrying(state, result):
    task = await _create(state)

    async def execute(_task, _step):
        return result

    await _runtime(state, execute, max_output_chars=64 if result == "x" * 65 else 64000).run_once()
    saved = await _get(state, task)
    assert saved["status"] == "failed" and saved["attempts"] == 1
    assert saved["result"] == "" and all(step["result"] == "" for step in saved["steps"])


async def test_saved_work_can_progress_across_multiple_stall_windows(state):
    task = await _create(state, limits={"max_active_seconds": None})
    passes = 0

    async def execute(_task, step_id):
        nonlocal passes
        if step_id == "research":
            passes += 1
            await asyncio.sleep(0.09)
            if passes < 4:
                return AgentWorkCheckpoint(f"Pass {passes}", f"Completed {passes}", "Continue")
        return f"Saved {step_id}"

    assert await _runtime(state, execute, step_timeout_seconds=0.2).run_once()
    saved = await _get(state, task)
    assert saved["status"] == "completed" and saved["attempts"] == 1
    assert len(saved["steps"][1]["work_checkpoints"]) == 3


async def test_step_timeout_cancels_the_executor_and_pauses_without_losing_work(state):
    task = await _create(state)
    stopped = asyncio.Event()

    async def execute(_task, _step):
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    await _runtime(state, execute, step_timeout_seconds=0.02).run_once()
    saved = await _get(state, task)
    assert stopped.is_set() and saved["status"] == "paused"
    assert "made no progress" in saved["error"]


async def test_earlier_request_timeout_names_the_stage_and_keeps_the_saved_plan(state):
    task = await _create(state)

    async def execute(_task, step):
        if step == "research":
            raise TimeoutError("sensitive provider details")
        return "Saved plan"

    assert await _runtime(state, execute).run_once()
    saved = await _get(state, task)
    assert saved["status"] == "failed" and saved["steps"][0]["result"] == "Saved plan"
    assert saved["error"] == "A request timed out during Work. Use Run again to continue from saved work."


async def test_completed_stages_can_advance_even_at_the_end_of_an_operation_window(state):
    task = await _create(state, limits={"max_operations": 1})
    seen = []

    async def execute(_task, step_id):
        seen.append(step_id)
        return "Saved plan"

    await _runtime(state, execute).run_once()
    saved = await _get(state, task)
    assert seen == ["plan", "research", "review"] and saved["status"] == "completed"
    assert saved["steps"][0]["result"] == "Saved plan"


@pytest.mark.parametrize("action", ["resume", "redirect", "cancel"])
async def test_stall_fences_old_lease_and_keeps_owner_controls_usable_after_restart(state, action):
    task = await _create(state, limits={"max_operations": 3})
    stages = []
    old = {}

    async def execute(current, step_id):
        stages.append(step_id)
        if step_id == "research" and not old:
            old.update(_lease(current))
            await state.store.agents.save_work_progress(**old, note="Retained partial work.")
            await state.store.agents.reserve_operation(**old, step_id="research")
            await state.store.agents.reserve_operation(**old, step_id="research")
            pytest.fail("An unproductive pass must yield control.")
        return f"Saved {step_id}."

    assert await _runtime(state, execute, max_attempts=1).run_once()
    saved = await _get(state, task)
    assert saved["status"] == "paused" and "Resume" in saved["error"]
    assert saved["steps"][0]["result"] == "Saved plan."
    assert saved["steps"][1]["status"] == "pending" and saved["steps"][1]["progress"]["note"] == "Retained partial work."
    assert stages == ["plan", "research"]
    with pytest.raises(AgentTaskConflictError):
        await state.store.agents.reserve_operation(**old, step_id="research")

    state.store.close()
    state.store = ApplicationStore(state.path)
    state.store.agents._clock = state.clock
    runtime = _runtime(state, execute, max_attempts=1)
    assert not await runtime.run_once()
    controlled = await state.store.agents.control(
        user_id=state.owner.user_id, task_id=saved["id"], expected_revision=saved["revision"], action=action,
        max_attempts=1, instruction="Summarize only." if action == "redirect" else None,
    )
    assert not controlled["error"]
    if action == "cancel":
        assert controlled["status"] == "cancelled" and not await runtime.run_once()
        return
    assert await runtime.run_once()
    assert (await _get(state, task))["status"] == "completed"
    assert stages[2:] == (["plan"] if action == "redirect" else []) + ["research", "review"]


@pytest.mark.parametrize("revision", [None, 7])
async def test_repeated_review_repair_pauses_and_resumes_at_review(state, revision):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    task = await _create(state, coding_workspace=True, project_id=project.project_id)
    stages = []

    async def execute(current, step_id):
        stages.append(step_id)
        if step_id == "review" and current["attempts"] == 1:
            return AgentReviewRepair("Outstanding change.", edited_revision=revision)
        return f"Saved {step_id}."

    runtime = _runtime(state, execute, max_attempts=1)
    assert await runtime.run_once()
    paused = await _get(state, task)
    assert paused["status"] == "paused" and "Review" in paused["error"]
    assert paused["steps"][1]["result"] == "Saved research."
    await _control(state, paused, "resume")
    assert await runtime.run_once()
    assert (await _get(state, task))["status"] == "completed"
    assert stages == ["plan", "research", "review", "review", "review"]


async def test_server_active_time_allowance_cancels_inflight_work(state):
    task = await _create(state, limits={"max_active_seconds": 1})
    stopped = asyncio.Event()

    async def execute(_task, _step):
        state.clock.advance(2)
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    await _runtime(state, execute).run_once()
    saved = await _get(state, task)
    assert stopped.is_set() and saved["status"] == "failed"
    assert saved["result"] == ""
    assert await _runtime(state, execute).run_once() is False


async def test_concurrent_dispatch_calls_execute_only_one_task_at_a_time(state):
    first = await _create(state)
    second = await _create(state, request_id="request-2")
    active = maximum = 0

    async def execute(_task, step_id):
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        await asyncio.sleep(0)
        active -= 1
        return step_id

    runtime = _runtime(state, execute)
    assert await asyncio.gather(runtime.run_once(), runtime.run_once()) == [True, True]
    assert maximum == 1
    assert (await _get(state, first))["status"] == "completed"
    assert (await _get(state, second))["status"] == "completed"
