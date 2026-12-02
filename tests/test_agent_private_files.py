"""Private Project Agents read pinned local text and publish Private downloads."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from test_agent_executor import _answer, _content_requests, _file_call, _read_call, _task_context
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state

from audrey.agent_dispatch import AgentDispatchStoppedError
from audrey.agent_file_inputs import get_agent_file_inputs
from audrey.agent_files import create_agent_file
from audrey.agent_runtime import AgentRuntime
from audrey.app_state.agents import AgentTaskAccessError
from audrey.app_state.knowledge import KnowledgeAccessError
from audrey.kb.private_documents import private_text_collection
from audrey.kb.user_store import sanitize_user
from audrey.pipeline.prompts import AGENT_REVIEW_SYSTEM
from audrey.processing_policy import ProcessingPolicy, current_processing_policy, processing_scope


async def _private_text(s, project, file_id, text, *, indexed=True):
    namespace = s.owner.storage_namespace
    directory = Path(s.app.state.cfg.raw["kb"]["upload_root"]) / sanitize_user(namespace)
    directory.mkdir(parents=True, exist_ok=True)
    # For a Private document the retained extraction is the authorized model
    # input. The original may be an Office file with other embedded material.
    (directory / f"{file_id}.txt").write_text("Original-only marker", encoding="utf-8")
    (directory / f"{file_id}.ocr.txt").write_text(text, encoding="utf-8")
    with s.files_db._lock, s.files_db._transaction_locked():
        s.files_db._record_locked(
            file_id, namespace, f"{file_id}.txt", "text/plain", len(text.encode()), "text",
            private_text_collection(namespace) if indexed else "ordinary", 1,
            "2026-12-01T16:00:00+00:00", "ready", private_required=True,
        )
    policy = ProcessingPolicy(
        local_models={"qwen3.8:latest": "a" * 64}, ollama_base_url=s.app.state.cfg.env.ollama_host,
    )
    with processing_scope(policy):
        await s.store.projects.add_file(
            user_id=s.owner.user_id, project_id=project.project_id, file_id=file_id, file_is_private=True,
        )


async def test_private_agent_api_reads_selected_text_and_creates_and_reviews_private_download(file_state):
    s = file_state
    s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    owner_id = s.owner.user_id
    await s.store.set_model_access_policy(actor_user_id=owner_id, model_id="local", enabled=False, audience="users")
    project = await s.store.projects.create(
        user_id=owner_id, name="Local garden", instructions="Use a short bullet list.", private_required=True,
    )
    marker = "The late decision is JUNIPER 29."
    prefix = "General schedule and background details.\n" * 250
    await _private_text(s, project, "chosen-input", prefix + marker)
    await _private_text(s, project, "unselected-input", "Unselected control phrase.")
    await _private_text(s, project, "bad-private-input", "Catalog control phrase.", indexed=False)
    inputs = get_agent_file_inputs(s.app)
    with pytest.raises(AgentTaskAccessError):
        await inputs.capture(s.owner, project.project_id, ["chosen-input"])
    with pytest.raises(AgentTaskAccessError):
        await inputs.capture(s.owner, project.project_id, ["bad-private-input"], private_required=True)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        response = await client.post("/api/agents", json={
            "objective": "Read the selected file's late decision and save a short Markdown checklist.",
            "request_id": "private-selected-file", "project_id": project.project_id,
            "file_ids": ["chosen-input"],
        })
        assert response.status_code == 201, response.text
        created = response.json()
        assert created["private_required"] is True
        assert created["file_inputs"]["files"][0]["truncated"] is True
        assert created["file_inputs"]["files"][0]["chars"] < len(prefix)
        assert marker not in response.text and "catalog_sha256" not in response.text
        listing = await client.get("/api/agents", params={"project_id": project.project_id})
        assert listing.status_code == 200 and listing.json()["items"][0]["private_required"] is True

        output_body = f"# Decision\n\n- {marker}\n"
        s.responses.extend([
            _answer("Read the late decision and save it in a private checklist."),
            _read_call("unselected-input"),
            _read_call(offset=len(prefix)),
            _file_call(filename="private-checklist.md", content=output_body),
            _answer("Saved the decision checklist."),
        ])
        observed = []

        async def review_output():
            assert current_processing_policy() is not None
            payload = json.loads(s.provider_requests[-1].content)
            if not payload["messages"][0]["content"].startswith(AGENT_REVIEW_SYSTEM):
                return
            results = [message for message in payload["messages"] if message["role"] == "tool"]
            if results:
                observed.append(json.loads(results[-1]["content"]))
                s.responses.append(_answer("Reviewed the saved Private checklist."))
                return
            (output,) = _task_context(payload)["current_output_files"]
            s.responses.append(_answer("", message={"tool_calls": [{"function": {
                "name": "read_output_file", "arguments": {"file_id": output["file_id"]},
            }}]}))

        s.on_chat = review_output
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
        completed = (await client.get(f"/api/agents/{created['id']}")).json()
        assert completed["status"] == "completed" and completed["private_required"] is True, completed
        assert observed and observed[0]["text"] == output_body
        (output,) = completed["outputs"]
        downloaded = await client.get(output["download_url"])
        assert downloaded.status_code == 200 and downloaded.text == output_body
        assert downloaded.headers["cache-control"] == "private, no-store"
        row = await s.files_db.get_upload(output["file_id"])
        assert row["private_required"] == 1 and row["collection"] == "" and row["chunks"] == 0
        assert row["origin"] == "generated"
        await s.store.set_model_access_policy(actor_user_id=owner_id, model_id="local", enabled=True, audience="users")
        response = await client.post(f"/api/agents/{created['id']}/knowledge-drafts", json={
            "expected_revision": completed["revision"],
        })
        assert response.status_code == 404

        # Detaching the selected source leaves the report readable and prevents
        # a rerun from processing text under stale selection authority.
        await s.store.projects.remove_file(user_id=owner_id, project_id=project.project_id, file_id="chosen-input")
        rerun = await client.post(f"/api/agents/{created['id']}/actions", json={
            "action": "rerun", "expected_revision": completed["revision"],
        })
        assert rerun.status_code == 409
        assert (await client.get(output["download_url"])).status_code == 200

    payloads = _content_requests(s)
    serialized = json.dumps(payloads)
    assert "Unselected control phrase" not in serialized and "Original-only marker" not in serialized
    assert "file_not_selected" in serialized and marker in serialized
    assert "web_search" not in serialized and "web_fetch" not in serialized and not s.tool_requests
    assert not s.responses and current_processing_policy() is None
    document = await inputs.reader.resolve(owner_id, s.owner.storage_namespace, f"agent:{created['id']}:report")
    assert document.private_required and document.project_id == project.project_id
    ordinary = await s.store.projects.create(user_id=owner_id, name="Ordinary project")
    with pytest.raises(KnowledgeAccessError):
        await s.store.knowledge.create(
            user_id=owner_id, project_id=ordinary.project_id, kind="fact", text="Private working data",
            origin="agent_report", source_task_id=created["id"], source_task_revision=completed["revision"],
        )


async def test_private_agent_source_and_output_refuse_without_a_protected_worker_scope(file_state):
    s = file_state
    s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Local sources", private_required=True)
    await _private_text(s, project, "chosen-input", "Private selected data.")
    inputs = get_agent_file_inputs(s.app)
    captured = await inputs.capture(s.owner, project.project_id, ["chosen-input"], private_required=True)
    await s.store.agents.create(
        user_id=s.owner.user_id, project_id=project.project_id, objective="Inspect selected local text.",
        request_id="private-unscoped", file_inputs=captured,
    )
    task = await s.store.agents.claim()
    lease = {"task_id": task["id"], "lease_token": task["lease_token"], "fence": task["fence"]}
    with pytest.raises(AgentDispatchStoppedError, match="unavailable in this processing mode"):
        await inputs.resolve(task, lease)
    await s.store.agents.reserve_operation(**lease, step_id="plan")
    work = await s.store.agents.checkpoint(**lease, step_id="plan", result="Saved Plan.")
    with pytest.raises(AgentDispatchStoppedError, match="unavailable in this processing mode"):
        await create_agent_file(s.app, s.owner, work, {
            "filename": "unscoped.md", "format": "md", "content": "No publication.",
        })
    assert not s.provider_requests and not s.tool_requests
