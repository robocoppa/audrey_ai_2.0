"""The server controls baseline testing and enforces the saved workspace permissions."""
from __future__ import annotations

import json

import pytest
from test_agent_executor import _activity, _answer, _coding_status, _content_requests, _task_context
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_routes import agents as agents
from test_agent_store import _control, _create, _lease, _step
from test_agent_test_receipts import _failed, _issue, _receipt
from test_agent_test_worker import _worker
from test_coding_workspaces import _edit, _snapshot

from audrey.agent_coding_context import AGENT_TOOL_RESULT_CHARS
from audrey.agent_coding_context import test_result_context as _view
from audrey.agent_dispatch import AgentDispatchStoppedError
from audrey.agent_files import create_agent_file
from audrey.agent_runtime import AgentRuntime
from audrey.tools.agent_coding_workspace import coding_workspace_handler, coding_workspace_scope

FILES = {"lib.py": "def parse():\n    return 1\n", "tests.py": "import unittest\n"}


def test_large_receipt_preserves_distinct_failures_and_omission_count_without_mutating_receipt():
    snapshot = {"revision": 1, "files": FILES}
    issues = [
        _issue(test_id=f"tests.py::Shared.test_{number}", line=2, message='"' * 180)
        for number in range(28)
    ]
    issues.append(_issue(kind="error", exception="ValueError", path="tests.py", line=1))
    receipt = _receipt(**_failed(failures=28, errors=3, issues=issues, omitted_issues=2),
                       current=True, output="\\" * 4096)
    result = _view(snapshot, receipt)
    assert len(json.dumps(result, ensure_ascii=False)) <= AGENT_TOOL_RESULT_CHARS
    assert result["truncated"] and result["omitted_issues"] > 2
    assert result["omitted_issues"] + len(result["issues"]) == 31
    assert result["issues"][:2] == [issues[0], issues[-1]]
    assert [row["path"] for row in result["failure_locations"]] == ["lib.py", "tests.py"]
    assert len(receipt["issues"]) == 29 and receipt["omitted_issues"] == 2 and not receipt["truncated"]
    stale = _view({**snapshot, "revision": 2}, {**receipt, "current": False})
    assert not {"issues", "output", "failure_locations"} & stale.keys()


@pytest.mark.parametrize("private", [False, True])
async def test_test_only_agent_runs_on_work_entry_and_reviews_failures_without_edits(file_state, tmp_path, monkeypatch, private):
    s = file_state
    if private:
        s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Parser", private_required=private)
    owner = {"user_id": s.owner.user_id, "project_id": project.project_id}
    _edit(s.store, **owner, expected_revision=0, changes=FILES)
    task = await _create(s, **owner, coding_workspace=True, coding_permissions=["test"],
                         objective="Test this library and explain failures.")
    s.responses.extend([
        _answer("Run the suite and explain the outcome."), _answer("One assertion failed."),
        _coding_status(), _answer("Revision one has one failed assertion."), _coding_status(),
    ])

    async def answer(request):
        assert not s.app.state.gate.pressure_snapshot()["in_use"]
        assert request["files"] == FILES and request["revision"] == 1
        return _receipt(**_failed(output='  File "/workspace/tests.py", line 1, in misleading_print'))

    async with _worker(tmp_path, monkeypatch, answer) as (requests, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed", saved["error"]
    assert len(requests) == 1 and not s.responses
    assert saved["coding_permissions"] == ["test"] and "outputs" not in saved
    assert saved["test_result"]["current"] and saved["test_result"]["status"] == "failed"
    assert _snapshot(s.store, **owner) == {"files": FILES, "revision": 1}
    plan, work, check, review, final = _content_requests(s)
    assert "create_file" not in str(_task_context(plan))
    for message in (work, review):
        context = _task_context(message)
        assert context["current_workspace"]["test_result"]["issues"] == [_issue()]
        assert context["failure_locations"] == [{"path": "lib.py", "line": 1, "read_offset": 0}]
        tools = {tool["function"]["name"]: tool["function"] for tool in message["tools"]}
        assert "create_file" not in tools
        actions = tools["coding_workspace"]["parameters"]["properties"]["action"]["enum"]
        assert "apply" not in actions and "replace" not in actions and "append" not in actions
    events = await _activity(s, task)
    assert any(event["tool"] == "coding_workspace" for event in events)
    assert "private assertion" not in str([check, final, events])
    assert "misleading_print" not in str([check, final, events])
    for message in (check, final):
        assert "edits_missing" not in message["format"]["properties"]["status"]["enum"]
    rerun = await _control(s, saved, "rerun")
    assert rerun["coding_permissions"] == ["test"]


@pytest.mark.parametrize("permissions", [[], ["test"]])
async def test_canonical_read_only_scope_rejects_forged_permissions(file_state, permissions):
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Parser")
    owner = {"user_id": s.owner.user_id, "project_id": project.project_id}
    _edit(s.store, **owner, expected_revision=0, changes=FILES)
    await _create(s, **owner, coding_workspace=True, coding_permissions=permissions)
    task = await _step(s, await s.store.agents.claim(), "plan")
    await s.store.agents.reserve_operation(**_lease(task), step_id="research")
    forged = {**task, "coding_permissions": ["edit", "test", "export"]}
    with coding_workspace_scope(app=s.app, principal=s.owner, task=forged):
        handle = coding_workspace_handler(user_id=s.owner.storage_namespace)
        assert (await handle({"action": "list"}))["revision"] == 1
        for args in (
            {"action": "apply", "changes": [{"path": "lib.py", "content": None}]},
            {"action": "replace", "path": "lib.py", "old_text": "1", "new_text": "42"},
            {"action": "append", "path": "tests.py", "new_text": "# later"},
        ):
            assert (await handle({**args, "expected_revision": 1}))["error"] == "workspace_read_only"
        if not permissions:
            result = await handle({"action": "test", "revision": 1})
            assert "disabled" in result["detail"]
    with pytest.raises(AgentDispatchStoppedError, match="exports are disabled"):
        await create_agent_file(s.app, s.owner, forged, {"format": "zip", "filename": "lib.zip", "workspace_revision": 1})
    assert _snapshot(s.store, **owner) == {"files": FILES, "revision": 1}
    assert not await s.files_db.list_user(s.owner.storage_namespace)


async def test_create_preserves_permissions_and_request_identity(agents):
    project = await agents.store.projects.create(user_id=agents.current[0].user_id, name="Workspace")
    body = {"objective": "Check the code", "request_id": "baseline", "project_id": project.project_id,
            "coding_workspace": True, "coding_permissions": ["test"]}
    for invalid in ({"coding_workspace": False}, {"coding_permissions": ["other"]},
                    {"coding_permissions": ["test", "test"]}):
        assert (await agents.client.post("/api/agents", json={**body, **invalid})).status_code == 422
    created = await agents.client.post("/api/agents", json=body)
    assert created.is_success, created.text
    saved = created.json()
    assert saved["coding_permissions"] == ["test"] and "coding_permissions" not in str(saved["steps"])
    assert (await agents.client.post("/api/agents", json=body)).json()["id"] == saved["id"]
    for changed in ([], ["edit", "test"], None):
        assert (await agents.client.post("/api/agents", json={**body, "coding_permissions": changed})).status_code == 409


@pytest.mark.parametrize("permissions", [[], ["edit"]])
async def test_inspection_and_edit_modes_do_not_authorize_execution(file_state, permissions, monkeypatch):
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Checks")
    owner = {"user_id": s.owner.user_id, "project_id": project.project_id}
    _edit(s.store, **owner, expected_revision=0, changes=FILES)
    await _create(s, **owner, coding_workspace=True, coding_permissions=permissions)
    task = await _step(s, await s.store.agents.claim(), "plan")
    await s.store.agents.reserve_operation(**_lease(task), step_id="research")
    monkeypatch.setattr("audrey.tools.agent_coding_workspace.run_workspace_tests",
                        lambda *_: pytest.fail("unexpected execution"))
    with coding_workspace_scope(app=s.app, principal=s.owner, task=task):
        handle = coding_workspace_handler(user_id=s.owner.storage_namespace)
        result = await handle({"action": "test", "revision": 1})
        assert "disabled" in result["detail"]
        edit = await handle({"action": "append", "expected_revision": 1, "path": "lib.py", "new_text": "# end"})
        if permissions:
            assert edit["revision"] == 2
        else:
            assert edit["error"] == "workspace_read_only"


async def test_worker_unavailable_cannot_be_replaced_with_model_claim(file_state, tmp_path, monkeypatch):
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Checks")
    owner = {"user_id": s.owner.user_id, "project_id": project.project_id}
    _edit(s.store, **owner, expected_revision=0, changes=FILES)
    task = await _create(s, **owner, coding_workspace=True, coding_permissions=["test"],
                         objective="Run the Python tests.")
    s.responses.extend([_answer("Run the suite."), _answer("All tests passed.")])
    monkeypatch.setattr("audrey.agent_test_worker.SOCKET", str(tmp_path / "missing.sock"))
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "failed" and "test worker" in saved["error"]
    assert "test_result" not in saved and len(_content_requests(s)) == 1
