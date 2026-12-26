"""Owner controls for changing direction and approving exactly one verified ZIP."""
from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest
from test_agent_routes import _answer_path, _create, _waiting_task
from test_agent_routes import agents as agents
from test_agent_store import _lease, _step
from test_agent_test_receipts import _receipt
from test_coding_workspaces import _edit

from audrey.agent_python_release import archive_snapshot
from audrey.app_state.transactions import write_transaction


async def _action(state, task, action, **fields):
    return await state.client.post(f"/api/agents/{task['id']}/actions", json={
        "action": action, "expected_revision": task["revision"], **fields,
    })


async def test_control_request_fields_are_specific_to_the_action(agents):
    for action, fields in (
        ("pause", {"instruction": None}), ("cancel", {"approval_id": "id"}),
        ("resume", {"instruction": "change"}), ("rerun", {"approval_id": None}),
        ("redirect", {}), ("redirect", {"instruction": "next", "approval_id": "id"}),
        ("approve", {}), ("approve", {"approval_id": "id", "instruction": "next"}),
        ("decline", {"approval_id": None}), ("decline", {"approval_id": "id", "sha256": "x"}),
        *(("redirect", {"instruction": v}) for v in ("", " ", True, [], "x" * 4001, "é" * 2001)),
        *(("approve", {"approval_id": v}) for v in ("", " ", False, "x" * 101)),
    ):
        response = await _action(agents, {"id": "missing", "revision": 1}, action, **fields)
        assert response.status_code == 422, (action, fields, response.text)
    assert not agents.wakes


async def test_release_approval_is_explicit_and_part_of_the_request_identity(agents):
    project = await agents.store.projects.create(user_id=agents.owners[0].user_id, name="Library")
    options = {"project_id": project.project_id, "coding_workspace": True}
    assert (await _create(agents, **options, require_release_approval=True)).status_code == 422
    options["python_release"] = "library.zip"
    for invalid in (None, 1, "true"):
        assert (await _create(agents, **options, require_release_approval=invalid)).status_code == 422
    assert not agents.wakes
    first = await _create(agents, **options, require_release_approval=True)
    assert first.status_code == 201, first.text
    assert first.json()["require_release_approval"] is True
    assert "approval_pending" not in first.json() and "release_approval" not in first.json()
    assert (await _create(agents, **options, require_release_approval=True)).json() == first.json()
    assert (await _create(agents, **options)).status_code == 409
    assert (await _create(agents, **options, require_release_approval=False)).status_code == 409


async def test_redirect_preserves_answer_dismisses_open_question_and_replans_same_agent(agents):
    waiting = await _waiting_task(agents, step_id="research")
    answered = await agents.client.post(_answer_path(waiting), json={
        "expected_revision": waiting["revision"], "answer": "Library",
    })
    assert answered.status_code == 200
    claim = await agents.store.agents.claim()
    await agents.store.agents.reserve_operation(**_lease(claim), step_id="research")
    pending = await agents.store.agents.request_input(
        **_lease(claim), step_id="research", question="Which page?",
    )
    changed = await _action(agents, pending, "redirect", instruction="  Use only my answer.  ")
    assert changed.status_code == 200, changed.text
    task = changed.json()
    assert task["id"] == waiting["id"] and task["objective"] == waiting["objective"]
    assert task["status"] == "queued" and task["input_requests"] == answered.json()["input_requests"]
    assert all(step["status"] == "pending" and not step["result"] for step in task["steps"])
    direction, = task["directions"]
    assert direction["instruction"] == "Use only my answer." and direction["created_at"]
    assert (await agents.client.get("/api/activity/unread")).json() == {"unread_count": 0}
    assert (await agents.client.get(f"/api/agents/{task['id']}")).json() == task
    paused = (await _action(agents, task, "pause")).json()
    assert (await _action(agents, task, "redirect", instruction="Wrong version")).status_code == 409
    next_task = await _action(agents, paused, "redirect", instruction="é" * 2000)
    assert next_task.status_code == 200, next_task.text
    assert [item["instruction"] for item in next_task.json()["directions"]] == [direction["instruction"], "é" * 2000]
    listing = await agents.client.get("/api/agents")
    assert "directions" not in listing.text and direction["instruction"] not in listing.text


@pytest.mark.parametrize("private", [False, True])
async def test_stalled_workspace_recovery_keeps_agent_paused_until_resumed(agents, private):
    user_id = agents.owners[0].user_id
    agents.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await agents.store.projects.create(user_id=user_id, name="Library", private_required=private)
    created = await _create(agents, project_id=project.project_id, coding_workspace=True)
    assert created.status_code == 201
    repo = agents.store.agents
    claim = await _step(agents, await repo.claim(), "plan")
    _edit(agents.store, user_id=user_id, project_id=project.project_id,
          expected_revision=0, changes={"lib.py": "total = 1\n"})
    reason = "The agent made no progress. Resume or change direction."
    paused = await repo.pause_stalled(**_lease(claim), error=reason)
    assert paused["status"] == "paused" and paused["error"] == reason
    detail = f"/api/agents/{claim['id']}"
    url = f"{detail}/workspace.zip"
    params = {"expected_revision": paused["revision"]}
    assert (await agents.client.get(url, params={"expected_revision": claim["revision"]})).status_code == 409
    agents.current[0] = agents.owners[1]
    assert (await agents.client.get(url, params=params)).status_code == 404
    agents.current[0] = agents.owners[0]
    before = agents.store._conn.total_changes
    response = await agents.client.get(url, params=params)
    assert response.status_code == 200
    assert response.headers["content-disposition"] == 'attachment; filename="workspace-r1.zip"'
    assert agents.store._conn.total_changes == before
    assert (await agents.client.get(detail)).json() == paused
    resumed = (await _action(agents, paused, "resume")).json()
    assert resumed["status"] == "queued" and not resumed["error"]
    assert (await agents.client.get(url, params=params)).status_code == 409
    manual = (await _action(agents, resumed, "pause")).json()
    assert (await agents.client.get(url, params={"expected_revision": manual["revision"]})).status_code == 409


async def _pending_release(state, *, private=False):
    user_id = state.owners[0].user_id
    state.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await state.store.projects.create(user_id=user_id, name="Library", private_required=private)
    owner = {"user_id": user_id, "project_id": project.project_id}
    options = {"coding_workspace": True, "python_release": "library.zip", "require_release_approval": True}
    created = await _create(state, project_id=project.project_id, **options)
    assert created.status_code == 201, created.text
    repo = state.store.agents
    claim = await _step(state, await repo.claim(), "plan")
    snapshot = _edit(state.store, **owner, expected_revision=0, changes={"test_acceptance.py": "# tested source"})
    _, digest = archive_snapshot(snapshot, "library.zip")
    with state.store._lock, write_transaction(state.store._conn):
        repo.record_workspace_test(
            repo._lease(**_lease(claim)), _receipt(skipped=0), archive_sha256=digest,
            acceptance=_receipt(preset="python-acceptance", skipped=0),
        )
    claim = await _step(state, claim, "research")
    await repo.reserve_operation(**_lease(claim), step_id="review")
    with state.store._lock, write_transaction(state.store._conn):
        live = repo._lease(**_lease(claim))
        source = "# independent test module"
        repo.record_independent_check(live, 1, digest, source)
        repo.record_independent_check(live, 1, digest, source, _receipt(preset="python-acceptance", skipped=0))
    await repo.request_release_approval(**_lease(claim), revision=1, report="Pending report marker")
    response = await state.client.get(f"/api/agents/{claim['id']}")
    assert response.status_code == 200 and "Pending report marker" not in response.text
    task = response.json()
    assert task["independent_result"]["current"] and source not in response.text
    approval = task["release_approval"]
    assert task["status"] == "paused" and task["approval_pending"]
    assert approval["status"] == "pending" and approval["current"]
    assert approval["revision"] == 1 and approval["sha256"] == digest
    return task, owner


@pytest.mark.parametrize("waiting_for", ["question", "approval"])
async def test_stale_error_cannot_unlock_workspace_recovery_while_waiting(agents, waiting_for):
    if waiting_for == "approval":
        task, _ = await _pending_release(agents)
    else:
        user_id = agents.owners[0].user_id
        project = await agents.store.projects.create(user_id=user_id, name="Library")
        await _create(agents, project_id=project.project_id, coding_workspace=True)
        claim = await agents.store.agents.claim()
        _edit(agents.store, user_id=user_id, project_id=project.project_id,
              expected_revision=0, changes={"lib.py": "total = 1\n"})
        task = await agents.store.agents.request_input(**_lease(claim), question="Which items?")
    with agents.store._lock, write_transaction(agents.store._conn):
        agents.store._conn.execute("UPDATE app_agent_tasks SET error='Old error' WHERE task_id=?", (task["id"],))
    response = await agents.client.get(f"/api/agents/{task['id']}/workspace.zip",
                                       params={"expected_revision": task["revision"]})
    assert response.status_code == 409


@pytest.mark.parametrize("private", [False, True])
async def test_pending_preview_matches_tested_bytes_without_publishing_or_approving(agents, private):
    task, _ = await _pending_release(agents, private=private)
    approval = task["release_approval"]
    summary, = (await agents.client.get("/api/agents")).json()["items"]
    assert summary["approval_pending"] and summary["status"] == "paused"
    assert not {"release_approval", "require_release_approval", "python_release", "directions"} & summary.keys()
    url = f"/api/agents/{task['id']}/workspace.zip"
    params = {"expected_revision": task["revision"], "approval_id": approval["id"]}
    before = agents.store._conn.total_changes
    assert (await agents.client.get(url, params={"expected_revision": task["revision"]})).status_code == 409
    for changed in ({"expected_revision": task["revision"] - 1}, {"approval_id": "other"}):
        assert (await agents.client.get(url, params={**params, **changed})).status_code == 409
    response = await agents.client.get(url, params=params)
    assert response.status_code == 200 and hashlib.sha256(response.content).hexdigest() == approval["sha256"]
    assert response.headers["cache-control"] == "private, no-store"
    assert response.headers["content-disposition"] == 'attachment; filename="workspace-r1.zip"'
    assert agents.store._conn.total_changes == before
    assert (await _action(agents, task, "resume")).status_code == 409
    assert (await _action(agents, task, "approve", approval_id="other")).status_code == 409
    assert (await _action(agents, task, "approve", approval_id=approval["id"],
                          expected_revision=task["revision"] - 1)).status_code == 409
    queued = await _action(agents, task, "approve", approval_id=approval["id"])
    assert queued.status_code == 200, queued.text
    assert queued.json()["status"] == "queued" and "approval_pending" not in queued.json()
    assert queued.json()["release_approval"]["status"] == "approved"
    assert queued.json()["release_approval"]["decided_at"]
    assert (await agents.client.get(url, params=params)).status_code == 409


async def test_release_decision_and_direction_require_owner_scope_and_queue_grants(agents):
    task, _ = await _pending_release(agents, private=True)
    key = {"approval_id": task["release_approval"]["id"]}
    url = f"/api/agents/{task['id']}/workspace.zip"
    for principal, code in (
        (agents.owners[1], 404),
        (replace(agents.owners[0], auth_method="personal_token", scopes=frozenset({"models:read"})), 403),
    ):
        agents.current[0] = principal
        assert (await agents.client.get(url, params={**key, "expected_revision": task["revision"]})).status_code == code
        for action in ("approve", "decline"):
            assert (await _action(agents, task, action, **key)).status_code == code
        assert (await _action(agents, task, "redirect", instruction="Another change")).status_code == code
    agents.current[0] = agents.owners[0]
    agents.app.state.cfg.raw["agent_tasks"] = {"enabled": False}
    assert (await _action(agents, task, "approve", **key)).status_code == 503
    assert (await _action(agents, task, "redirect", instruction="Another change")).status_code == 503
    declined = await _action(agents, task, "decline", **key)
    assert declined.status_code == 200, declined.text
    assert declined.json()["status"] == "cancelled" and "approval_pending" not in declined.json()
    assert declined.json()["release_approval"]["status"] == "declined"


@pytest.mark.parametrize("change", ["before", "during", "digest"])
async def test_preview_rejects_changed_or_unverified_source(agents, monkeypatch, change):
    from audrey.routes.app import agents as routes

    task, owner = await _pending_release(agents)
    params = {"expected_revision": task["revision"], "approval_id": task["release_approval"]["id"]}
    render = routes.render_code_snapshot

    def edit():
        _edit(agents.store, **owner, expected_revision=1, changes={"other.py": "# later edits"})

    def interrupted(body):
        if change == "during":
            edit()
        if change == "digest":
            body.files[0].content = "# different source"
        return render(body)

    if change == "before":
        edit()
    monkeypatch.setattr(routes, "render_code_snapshot", interrupted)
    response = await agents.client.get(f"/api/agents/{task['id']}/workspace.zip", params=params)
    assert response.status_code == 409 and response.headers["content-type"] == "application/json"
    if change != "digest":
        assert (await _action(agents, task, "approve", **params)).status_code == 409


async def test_approval_update_is_private_and_reading_never_accepts_the_zip(agents):
    task, _ = await _pending_release(agents, private=True)
    decision = task["release_approval"]
    url = f"/api/activity/agent/{decision['id']}"
    response = await agents.client.get("/api/activity")
    assert response.status_code == 200 and response.json()["unread_count"] == 1
    notice, = response.json()["items"]
    assert notice == {
        "id": decision["id"], "origin": "agent", "kind": "approval_required",
        "title": task["title"],
        "body": "A verified ZIP is waiting for your approval before it is saved to My Files.",
        "created_at": decision["requested_at"], "read_at": None,
        "target": {"kind": "agent", "task_id": task["id"], "revision": task["revision"]},
    }
    assert (await agents.client.get("/api/activity/unread")).json() == {"unread_count": 1}
    assert (await agents.client.get(f"{url}/task")).json() == task
    agents.current[0] = agents.owners[1]
    assert (await agents.client.get("/api/activity")).json() == {"items": [], "unread_count": 0}
    assert (await agents.client.get(f"{url}/task")).status_code == 404
    assert (await agents.client.post(f"{url}/read")).status_code == 404
    agents.current[0] = agents.owners[0]
    assert (await agents.client.post(f"/api/activity/watch/{decision['id']}/read")).status_code == 404
    before = len(agents.wakes)
    read = (await agents.client.post(f"{url}/read")).json()
    assert read["read_at"] and read == {**notice, "read_at": read["read_at"]}
    assert (await agents.client.post(f"{url}/read")).json() == read
    assert (await agents.client.get("/api/activity")).json() == {"items": [read], "unread_count": 0}
    assert (await agents.client.get("/api/activity/unread")).json() == {"unread_count": 0}
    assert (await agents.client.get(f"{url}/task")).json() == task
    assert await agents.store.agents.claim() is None and len(agents.wakes) == before
    accepted = await _action(agents, task, "approve", approval_id=decision["id"])
    assert accepted.status_code == 200 and accepted.json()["status"] == "queued"
    assert (await agents.client.get("/api/activity")).json() == {"items": [], "unread_count": 0}


@pytest.mark.parametrize("action", ["approve", "decline", "cancel", "redirect"])
async def test_replaced_approvals_disappear_even_if_activity_request_is_in_flight(agents, monkeypatch, action):
    task, _ = await _pending_release(agents)
    key = task["release_approval"]["id"]
    fields = {
        "approve": {"approval_id": key}, "decline": {"approval_id": key},
        "cancel": {}, "redirect": {"instruction": "Revise the release."},
    }
    original = agents.store.notifications.feed

    async def change_after_read(**kwargs):
        feed = await original(**kwargs)
        assert feed["unread_count"] == 1 and feed["items"][0]["id"] == key
        assert (await _action(agents, task, action, **fields[action])).status_code == 200
        return feed

    with monkeypatch.context() as scoped:
        scoped.setattr(agents.store.notifications, "feed", change_after_read)
        response = await agents.client.get("/api/activity")
        assert response.status_code == 404 and key not in response.text
    assert (await agents.client.get("/api/activity")).json() == {"items": [], "unread_count": 0}
    assert (await agents.client.get("/api/activity/unread")).json() == {"unread_count": 0}
    assert (await agents.client.get(f"/api/activity/agent/{key}/task")).status_code == 404
    assert (await agents.client.post(f"/api/activity/agent/{key}/read")).status_code == 404
