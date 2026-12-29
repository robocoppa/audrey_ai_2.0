"""Permission to repair test inputs belongs to one independently verified Python assignment."""
from __future__ import annotations

import pytest
from test_agent_repair_history import _release
from test_agent_routes import _create, _rerun
from test_agent_routes import agents as agents
from test_agent_store import _control
from test_agent_store import state as state

from audrey.app_state import ApplicationStore
from audrey.app_state.agents import AgentTaskError


@pytest.mark.parametrize("enabled", [False, True])
async def test_fixture_permission_is_opt_in_bound_to_creation_and_only_in_owner_detail(agents, enabled):
    project = await agents.store.projects.create(user_id=agents.current[0].user_id, name="Library")
    options = {"project_id": project.project_id, "coding_workspace": True, "python_release": "library.zip"}
    if enabled:
        options["allow_fixture_repairs"] = True
    response = await _create(agents, **options)
    assert response.status_code == 201, response.text
    task = response.json()
    assert task["independent_acceptance"] and task.get("allow_fixture_repairs", False) is enabled
    assert ("allow_fixture_repairs" in task) is enabled
    assert all("allow_fixture_repairs" not in step for step in task["steps"])
    detail_url = f"/api/agents/{task['id']}"
    assert (await agents.client.get(detail_url)).json() == task
    assert "allow_fixture_repairs" not in (await agents.client.get("/api/agents")).text
    assert (await _create(agents, **{**options, "allow_fixture_repairs": enabled})).json() == task
    conflict = await _create(agents, **{**options, "allow_fixture_repairs": not enabled})
    assert conflict.status_code == 409
    assert (await _rerun(agents, task, allow_fixture_repairs=not enabled)).status_code == 422
    assert (await agents.store.agents.claim()).get("allow_fixture_repairs", False) is enabled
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


@pytest.mark.parametrize("action", ["rerun", "redirect"])
async def test_fixture_permission_survives_recovery_and_new_work(action, state):
    _, lease = await _release(state, independent_acceptance=True, allow_fixture_repairs=True)
    repo = state.store.agents
    stop = repo.fail if action == "rerun" else repo.pause_stalled
    stopped = await stop(**lease, error="Interrupted.")
    task = await _control(state, stopped, action, instruction="Cover more inputs." if action == "redirect" else None)
    assert task["allow_fixture_repairs"] is True
    reopened = ApplicationStore(state.store.path)
    try:
        claimed = await reopened.agents.claim()
        assert claimed["id"] == task["id"] and claimed["independent_acceptance"]
        assert claimed["allow_fixture_repairs"] is claimed["steps"][1]["allow_fixture_repairs"] is True
    finally:
        reopened.close()
