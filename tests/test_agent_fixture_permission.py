"""Permission to repair test inputs belongs to one independently verified Python assignment."""
from __future__ import annotations

import pytest
from test_agent_independent_store import _PASS, _save
from test_agent_repair_history import _release, _tested
from test_agent_routes import _create, _rerun
from test_agent_routes import agents as agents
from test_agent_store import _control
from test_agent_store import state as state
from test_agent_test_receipts import _failed

from audrey.agent_python_release import release_repair
from audrey.app_state import ApplicationStore
from audrey.app_state.agents import AgentTaskError


@pytest.mark.parametrize(("enabled", "inline"), [(False, False), (True, False), (True, True)])
async def test_fixture_permission_is_opt_in_bound_to_creation_and_only_in_owner_detail(agents, enabled, inline):
    project = await agents.store.projects.create(user_id=agents.current[0].user_id, name="Library")
    options = {"project_id": project.project_id, "coding_workspace": True, "python_release": "library.zip"}
    if enabled:
        options["allow_fixture_repairs"] = True
    if inline:
        options["allow_inline_fixture_repairs"] = True
    response = await _create(agents, **options)
    assert response.status_code == 201, response.text
    task = response.json()
    assert task["independent_acceptance"] and task.get("allow_fixture_repairs", False) is enabled
    assert ("allow_fixture_repairs" in task) is enabled
    assert task.get("allow_inline_fixture_repairs", False) is inline
    assert ("allow_inline_fixture_repairs" in task) is inline
    assert all("allow_fixture_repairs" not in step and "allow_inline_fixture_repairs" not in step for step in task["steps"])
    detail_url = f"/api/agents/{task['id']}"
    assert (await agents.client.get(detail_url)).json() == task
    listing = await agents.client.get("/api/agents")
    assert "allow_fixture_repairs" not in listing.text and "allow_inline_fixture_repairs" not in listing.text
    explicit = {**options, "allow_fixture_repairs": enabled, "allow_inline_fixture_repairs": inline}
    assert (await _create(agents, **explicit)).json() == task
    if not inline:
        assert (await _create(agents, **{**options, "allow_fixture_repairs": not enabled})).status_code == 409
    if enabled:
        assert (await _create(agents, **{**options, "allow_inline_fixture_repairs": not inline})).status_code == 409
    assert (await _rerun(agents, task, allow_fixture_repairs=not enabled)).status_code == 422
    assert (await _rerun(agents, task, allow_inline_fixture_repairs=not inline)).status_code == 422
    claimed = await agents.store.agents.claim()
    assert claimed.get("allow_fixture_repairs", False) is enabled
    assert claimed.get("allow_inline_fixture_repairs", False) is inline
    agents.current[0] = agents.owners[1]
    assert (await agents.client.get(detail_url)).status_code == 404


async def test_fixture_repairs_require_independent_python_release_at_both_boundaries(agents):
    user_id = agents.current[0].user_id
    project = await agents.store.projects.create(user_id=user_id, name="Library")
    options = {"project_id": project.project_id, "coding_workspace": True, "python_release": "library.zip",
               "allow_fixture_repairs": True}
    create = agents.store.agents.create
    identity = {"user_id": user_id, "objective": "Fix the library", "request_id": "test"}
    for change in (
        {"allow_fixture_repairs": 1}, {"allow_fixture_repairs": "true"}, {"allow_fixture_repairs": None},
        {"allow_inline_fixture_repairs": 1}, {"allow_inline_fixture_repairs": "true"}, {"allow_inline_fixture_repairs": None},
        {"allow_inline_fixture_repairs": True, "allow_fixture_repairs": False},
        {"coding_permissions": ["edit", "export"]}, {"coding_permissions": ["test", "export"]},
        {"python_release": None}, {"coding_workspace": False},
    ):
        request = {**options, **change}
        response = await _create(agents, **request)
        assert response.status_code == 422, response.text
        with pytest.raises(AgentTaskError):
            await create(**identity, **request, independent_acceptance=bool(request["python_release"]))
    with pytest.raises(AgentTaskError, match="independent"):
        await create(**identity, **options)
    assert not agents.wakes and await agents.store.agents.claim() is None


@pytest.mark.parametrize("action", ["resume", "rerun", "redirect"])
@pytest.mark.parametrize("inline", [False, True])
async def test_fixture_permission_survives_recovery_and_new_work(action, state, inline):
    _, lease = await _release(
        state, independent_acceptance=True, allow_fixture_repairs=True, allow_inline_fixture_repairs=inline,
    )
    repo = state.store.agents
    stop = repo.fail if action == "rerun" else repo.pause_stalled
    stopped = await stop(**lease, error="Interrupted.")
    task = await _control(state, stopped, action, instruction="Cover more inputs." if action == "redirect" else None)
    assert task["allow_fixture_repairs"] is True
    assert task.get("allow_inline_fixture_repairs", False) is inline
    reopened = ApplicationStore(state.store.path)
    try:
        claimed = await reopened.agents.claim()
        assert claimed["id"] == task["id"] and claimed["independent_acceptance"]
        assert claimed["allow_fixture_repairs"] is claimed["steps"][1]["allow_fixture_repairs"] is True
        assert claimed.get("allow_inline_fixture_repairs", False) is inline
        assert ("allow_inline_fixture_repairs" in claimed["steps"][1]) is inline
    finally:
        reopened.close()


@pytest.mark.parametrize("inline", [False, True])
async def test_inline_repairs_only_for_opted_in_project_checks(state, inline):
    _, lease = await _release(
        state, stage="review", independent_acceptance=True,
        allow_fixture_repairs=True, allow_inline_fixture_repairs=inline,
    )
    _tested(state.store, lease)
    repair = release_repair(state.store.agents._lease(**lease), 1, "review")
    assert repair.allow_fixture_repairs and repair.allow_inline_fixture_repairs is inline
    _tested(state.store, lease, acceptance=True, failure=False)
    _save(state.store, lease)
    live = _save(state.store, lease, {**_PASS, **_failed()})
    repair = release_repair(live, 1, "review")
    assert repair.independent and not repair.allow_fixture_repairs and not repair.allow_inline_fixture_repairs
