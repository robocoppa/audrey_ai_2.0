"""Keep the source before a coding run even after its rolling history advances."""

import pytest
from test_agent_store import _control, _create, _lease, _step
from test_agent_store import state as state
from test_agent_test_receipts import _save as save_test_result
from test_coding_workspaces import _coding_task, _edit, _snapshot

from audrey.app_state import ApplicationStore
from audrey.app_state.agents import AgentTaskAccessError
from audrey.app_state.coding_workspaces import (
    MAX_CODING_WORKSPACE_BASELINES,
    MAX_CODING_WORKSPACE_REVISIONS,
)
from audrey.app_state.transactions import write_transaction
from audrey.tools.agent_coding_workspace import coding_workspace_handler, coding_workspace_scope


def _write(store, owner, task, revision, content):
    with store._lock, write_transaction(store._conn):
        head = store.coding_workspaces.apply_locked(**owner, expected_revision=revision, changes={"pkg/data.py": content})
        assert head["revision"] == revision + 1
        store.agents.record_workspace_edit(store.agents._lease(**_lease(task)), head["revision"])
        return head["revision"]


async def test_pin_tracks_first_effective_edit_and_survives_restart_and_retry(state):
    app, task, owner = await _coding_task(state, "original")
    with coding_workspace_scope(app=app, principal=state.owner, task=task):
        edit = coding_workspace_handler(user_id=state.owner.storage_namespace)
        result = await edit({"action": "apply", "expected_revision": 1,
                             "changes": [{"path": "pkg/data.py", "content": "original"}]})
        assert not result["changed"]
        assert "pre_edit_revision" not in state.store.agents._lease(**_lease(task))["steps"][1]
        initial = _edit(state.store, **owner, expected_revision=1, changes={"pkg/data.py": "latest source"})
        save_test_result(state.store, task, revision=2, tests_run=56, skipped=0)
        result = await edit({"action": "append", "expected_revision": 2, "path": "pkg/data.py", "new_text": "!"})
        assert result["changed"]

    failed = await state.store.agents.fail(**_lease(task), error="Interrupted.")
    assert "pre_edit_revision" not in repr(failed) and "minimum_tests" not in repr(failed)
    await _control(state, failed, "rerun")
    reopened = ApplicationStore(state.store.path)
    try:
        reopened.agents._clock = state.clock
        resumed = await reopened.agents.claim()
        assert resumed["steps"][1]["pre_edit_revision"] == 2
        assert resumed["steps"][1]["minimum_tests"] == 56
        await reopened.agents.reserve_operation(**_lease(resumed), step_id="research")
        for rev in range(3, 31):
            _write(reopened, owner, resumed, rev, f"value = {rev}")
        assert _snapshot(reopened, **owner, revision=2) == initial
        with pytest.raises(AgentTaskAccessError):
            _snapshot(reopened, **owner, revision=3)
        assert reopened.agents._lease(**_lease(resumed))["steps"][1]["pre_edit_revision"] == 2
    finally:
        reopened.close()


async def test_first_edit_in_review_can_revert_content_and_completed_rerun_starts_fresh(state):
    _, task, owner = await _coding_task(state, "original", stage="review")
    _edit(state.store, **owner, expected_revision=1, changes={"pkg/data.py": "current"})
    save_test_result(state.store, task, revision=2, skipped=0)
    _write(state.store, owner, task, 2, "original")
    agents = state.store.agents
    assert agents._lease(**_lease(task))["steps"][1]["pre_edit_revision"] == 2
    await _step(state, task, "review")
    done = await agents.complete(**_lease(task), result="Finished.")
    await _control(state, done, "rerun")
    new = await agents.claim()
    assert not {"pre_edit_revision", "minimum_tests"}.intersection(new["steps"][1])
    await agents.reserve_operation(**_lease(new), step_id="research")
    _write(state.store, owner, new, 3, "new")
    assert agents._lease(**_lease(new))["steps"][1]["pre_edit_revision"] == 3


async def test_empty_start_does_not_pin_first_partial_edit(state):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Empty")
    owner = dict(user_id=state.owner.user_id, project_id=project.project_id)
    await _create(state, **owner, coding_workspace=True)
    task = await _step(state, await state.store.agents.claim(), "plan")
    await state.store.agents.reserve_operation(**_lease(task), step_id="research")
    for rev in range(MAX_CODING_WORKSPACE_REVISIONS + 1):
        _write(state.store, owner, task, rev, f"value = {rev}")
    assert state.store.agents._lease(**_lease(task))["steps"][1]["pre_edit_revision"] == 0
    with pytest.raises(AgentTaskAccessError):
        _snapshot(state.store, **owner, revision=1)


async def test_history_keeps_active_baseline_then_recent_tasks_within_project_budget(state):
    store = state.store
    project = await store.projects.create(user_id=state.owner.user_id, name="Shared")
    owner = dict(user_id=state.owner.user_id, project_id=project.project_id)
    _edit(store, **owner, expected_revision=0, changes={"pkg/data.py": "initial"})
    count = MAX_CODING_WORKSPACE_BASELINES + 2
    for rev in range(1, count + 1):
        await _create(state, **owner, request_id=f"task-{rev}", coding_workspace=True)
        task = await _step(state, await store.agents.claim(), "plan")
        await store.agents.reserve_operation(**_lease(task), step_id="research")
        _write(store, owner, task, rev, f"value = {rev}")
        if rev == 1:
            paused = await store.agents.pause_stalled(**_lease(task), error="Check input.")
        else:
            await store.agents.fail(**_lease(task), error="Interrupted.")
        state.clock.advance(1)
    await _control(state, paused, "resume")
    current = await store.agents.claim()
    await store.agents.reserve_operation(**_lease(current), step_id="research")
    for rev in range(count + 1, count + 1 + MAX_CODING_WORKSPACE_REVISIONS):
        _write(store, owner, current, rev, f"value = {rev}")
    head = _snapshot(store, **owner)["revision"]
    retained = {row[0] for row in store._conn.execute(
        "SELECT revision FROM app_coding_workspace_revisions WHERE project_id=:project_id AND user_id=:user_id", owner,
    )}
    recent = set(range(head - MAX_CODING_WORKSPACE_REVISIONS + 1, head + 1))
    assert retained == recent | {1} | set(range(count - MAX_CODING_WORKSPACE_BASELINES + 2, count + 1))

    other = await store.projects.create(user_id=state.owner.user_id, name="Other")
    scope = dict(user_id=state.owner.user_id, project_id=other.project_id)
    for rev in range(MAX_CODING_WORKSPACE_REVISIONS + 1):
        _edit(store, **scope, expected_revision=rev, changes={"lib.py": f"value = {rev}"})
    with pytest.raises(AgentTaskAccessError):
        _snapshot(store, **scope, revision=1)
