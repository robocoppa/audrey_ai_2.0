"""Saved agent authority is enforced around real local-model/tool transports."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml
from fastapi import FastAPI
from pydantic import ValidationError

from audrey.agent_code_snapshots import (
    CodeSnapshotRequest,
    read_code_snapshot,
    render_code_snapshot,
)
from audrey.agent_dispatch import (
    AgentDispatchStoppedError,
    AgentInputRequest,
    AgentStalledError,
    AgentStepTimer,
    agent_dispatch_scope,
    agent_tool_execution,
    authorize_agent_tool,
)
from audrey.agent_executor import AgentSettings, ResearchAgentExecutor
from audrey.agent_file_inputs import get_agent_file_inputs
from audrey.agent_runtime import AgentRuntime
from audrey.app_state import ApplicationStore
from audrey.app_state.agents import AgentTaskError
from audrey.app_state.transactions import write_transaction
from audrey.auth import require_principal
from audrey.content_sources import ContentSourceReader
from audrey.kb.file_deletion import FileOperationLocks
from audrey.kb.storage_lifecycle import StorageLifecycle
from audrey.kb.uploads_db import UploadsDB
from audrey.kb.user_store import sanitize_user
from audrey.metrics import agent_discarded_replies
from audrey.models.health import HealthTracker
from audrey.models.ollama import GenerationUsageError, OllamaClient, OllamaError
from audrey.pipeline.fair_gate import FairLocalGate
from audrey.pipeline.prompts import (
    AGENT_FOLLOW_UP_SYSTEM,
    AGENT_PLAN_FILE_READS_SYSTEM,
    AGENT_PLAN_SYSTEM,
    AGENT_RESEARCH_SYSTEM,
    AGENT_REVIEW_SYSTEM,
)
from audrey.pipeline.react import ReactResult
from audrey.routes.app import router as app_router
from audrey.routes.inflight import UserInflightRegistry
from audrey.scheduling import current_local_workload
from audrey.tools.discovery import ToolRegistry, ToolSpec

_MODEL = "qwen4:latest"
_PUBLIC_URL = "https://example.com/releases"


def _answer(content="Grounded report.", **changes):
    return {
        "done": True,
        "eval_count": 7,
        "done_reason": "stop",
        "message": {"content": content},
        **changes,
    }


def _search(name="web_search"):
    return _answer("", message={"tool_calls": [{"function": {"name": name, "arguments": {}}}]})


def _calculate_call(**arguments):
    return _answer("", message={"tool_calls": [{"function": {"name": "calculate", "arguments": arguments}}]})


def _progress_call(note):
    return _answer("", message={"tool_calls": [{"function": {"name": "save_progress", "arguments": {"note": note}}}]})


@pytest.fixture
async def state(tmp_path, monkeypatch):
    store = ApplicationStore(tmp_path / "application.sqlite")
    owner = await store.resolve_external_identity(
        provider="test",
        subject="alice",
        email="alice@example.com",
        display_name="Alice",
        role="admin",
        auth_method="test",
    )
    tools = ToolRegistry(
        by_name={
            name: ToolSpec(
                name=name,
                description=name,
                parameters={"type": "object", "properties": {}},
                server_url="http://tools.test",
                path=f"/{name}",
            )
            for name in (
                "web_search",
                "web_fetch",
                "memory_recall",
                "memory_store",
                "get_file_text",
                "create_file",
            )
        }
    )
    app = FastAPI()
    app.state.application_store = store
    app.state.cfg = SimpleNamespace(
        raw={"agent_tasks": {"max_tokens_per_call": 128}},
        env=SimpleNamespace(ollama_host="http://ollama.test"),
    )
    app.state.tools = tools
    app.state.health = HealthTracker()
    app.state.gate = FairLocalGate()
    app.state.inflight = UserInflightRegistry(max_inflight_per_user=2)
    value = SimpleNamespace(
        app=app,
        store=store,
        owner=owner,
        tools=tools,
        provider_requests=[],
        tool_requests=[],
        clients=[],
        client_options=[],
        responses=[],
        title_responses=[],
        follow_up_responses=[],
        follow_up_requests=[],
        on_follow_up=None,
        on_title=None,
        tag_reads=0,
        show_reads=0,
        on_tags=None,
        on_show=None,
        on_chat=None,
        on_tool=None,
        model_admissions=[],
        tool_admissions=[],
        installed=[{"name": _MODEL, "model": _MODEL, "digest": "a" * 64}],
        metadata={
            "details": {"format": "gguf"},
            "model_info": {
                "general.architecture": "qwen3",
                "general.parameter_count": 27000000000,
            },
        },
    )

    async def provider(request):
        value.provider_requests.append(request)
        if request.url.path == "/api/tags":
            value.tag_reads += 1
            if value.on_tags:
                await value.on_tags()
            return httpx.Response(200, json={"models": value.installed})
        if request.url.path == "/api/show":
            value.show_reads += 1
            if value.on_show:
                await value.on_show()
            return httpx.Response(200, json=value.metadata)
        assert request.url.path == "/api/chat"
        value.model_admissions.append((
            current_local_workload(),
            app.state.inflight.snapshot(),
            app.state.gate.pressure_snapshot(),
        ))
        payload = json.loads(request.content)
        if payload["messages"][0]["content"] == AGENT_FOLLOW_UP_SYSTEM:
            value.follow_up_requests.append(payload)
            if value.on_follow_up:
                await value.on_follow_up()
            result = value.follow_up_responses.pop(0) if value.follow_up_responses else _answer("ASK")
            if isinstance(result, Exception):
                raise result
            return result if isinstance(result, httpx.Response) else httpx.Response(200, json=result)
        if value.on_chat:
            await value.on_chat()
        if payload["messages"][0]["content"].startswith("You create concise agent titles."):
            if value.on_title:
                await value.on_title()
            return httpx.Response(200, json=value.title_responses.pop(0) if value.title_responses else _answer("Public Release Notes Research"))
        result = value.responses.pop(0) if value.responses else _answer()
        return result if isinstance(result, httpx.Response) else httpx.Response(200, json=result)

    async def tool(request):
        value.tool_requests.append(request)
        value.tool_admissions.append((
            current_local_workload(),
            app.state.inflight.snapshot(),
            app.state.gate.pressure_snapshot(),
        ))
        if value.on_tool:
            await value.on_tool()
        return httpx.Response(
            200, json={"results": [{"url": _PUBLIC_URL, "text": "Release notes"}]}
        )

    # ReAct owns a separate HTTP client for public tools. Both transports remain
    # real httpx clients so dispatch order and wire payloads are exercised.
    original_client = httpx.AsyncClient

    def http_client(**kwargs):
        if "base_url" not in kwargs:
            kwargs["transport"] = httpx.MockTransport(tool)
        return original_client(**kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", http_client)

    def client_factory(endpoint, **kwargs):
        value.client_options.append((endpoint, kwargs))
        client = OllamaClient(endpoint, transport=httpx.MockTransport(provider), **kwargs)
        value.clients.append(client)
        return client

    value.executor = ResearchAgentExecutor(app, client_factory=client_factory)
    yield value
    for client in value.clients:
        await client.aclose()
    store.close()


@pytest.fixture
async def file_state(state, tmp_path):
    db = UploadsDB(tmp_path / "agent-outputs.sqlite")
    state.app.state.uploads_db = db
    state.app.state.storage_lifecycle = StorageLifecycle(db)
    state.app.state.file_operation_locks = FileOperationLocks()
    state.app.state.cfg.raw["kb"] = {
        "upload_root": str(tmp_path / "files"), "max_user_bytes": 1_000_000,
    }
    state.app.include_router(app_router)
    state.app.dependency_overrides[require_principal] = lambda: state.owner
    state.files_db = db
    try:
        yield state
    finally:
        db.close()


def _file_call(**changes):
    return _answer("", message={"tool_calls": [{"function": {
        "name": "create_file", "arguments": {
            "filename": "task-notes.md", "format": "md", "content": "# Useful task output", **changes,
        },
    }}]})


async def _step(
    state, step_id="plan", *, max_operations=96, generated_title=True, project_id=None, knowledge_entry=None,
    file_inputs=None, objective="Compare the public release notes.", coding_workspace=False,
):
    task = await state.store.agents.create(
        user_id=state.owner.user_id,
        objective=objective,
        request_id=f"request-{step_id}",
        limits={"max_operations": max_operations},
        project_id=project_id,
        coding_workspace=coding_workspace,
        file_inputs=file_inputs,
        **({"knowledge_entry_id": knowledge_entry["id"], "knowledge_entry_revision": knowledge_entry["revision"]} if knowledge_entry else {}),
    )
    claimed = await state.store.agents.claim()
    assert claimed["id"] == task["id"]
    if generated_title:
        # Existing step-boundary tests exercise tasks that already have a title;
        # the title path has separate transport/budget/revocation coverage below.
        with state.store._lock, state.store._conn:
            state.store._conn.execute(
                "UPDATE app_agent_tasks SET title='Public Release Notes Research',title_attempted=1 WHERE task_id=?",
                (task["id"],),
            )
        claimed.update(title="Public Release Notes Research", title_generated=True, title_attempted=1)
    lease = {key: claimed[key] for key in ("lease_token", "fence")}
    lease["task_id"] = claimed["id"]
    for previous in ("plan", "research", "review"):
        if previous == step_id:
            break
        await state.store.agents.reserve_operation(**lease, step_id=previous)
        claimed = await state.store.agents.checkpoint(
            **lease, step_id=previous, result=f"Saved {previous}"
        )
    await state.store.agents.reserve_operation(**lease, step_id=step_id)
    return claimed


def _content_requests(state, *, include_titles=False, include_follow_ups=False):
    return [
        json.loads(request.content)
        for request in state.provider_requests
        if request.url.path == "/api/chat"
        and (include_titles or not json.loads(request.content)["messages"][0]["content"].startswith("You create concise agent titles."))
        and (include_follow_ups or json.loads(request.content)["messages"][0]["content"] != AGENT_FOLLOW_UP_SYSTEM)
    ]


def _task_context(payload):
    return json.loads(next(message["content"] for message in payload["messages"]
        if message["role"] == "user" and message["content"].startswith('{"objective"')))


@pytest.mark.parametrize("step_id", ["plan", "research", "review"])
async def test_titles_and_every_research_round_enter_background_admission_at_transport(state, step_id):
    task = await _step(state, step_id, generated_title=False)
    if step_id == "research":
        state.responses.extend([_search(), _search("web_fetch"), _answer()])

    await state.executor(task, step_id)

    # The optional title and every real model dispatch use the same admission
    # policy. Inspect the HTTP boundary rather than a caller-supplied argument.
    assert len(state.model_admissions) == (4 if step_id == "research" else 2)
    for index, request in enumerate(_content_requests(state, include_titles=True)):
        assert request["stream"] is (index > 0 and step_id in {"research", "review"})
        assert "num_ctx" not in request["options"]
    for workload, inflight, gpu in state.model_admissions:
        assert workload == "background"
        assert inflight.get(state.owner.storage_namespace) == 1
        assert gpu["in_use"] == 1
    assert len(state.tool_admissions) == (2 if step_id == "research" else 0)
    for workload, inflight, gpu in state.tool_admissions:
        assert workload == "interactive"
        assert not inflight.get(state.owner.storage_namespace)
        assert gpu["in_use"] == 0
    assert current_local_workload() == "interactive"
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]
    assert not state.app.state.gate.pressure_snapshot()["in_use"]


async def test_blocked_public_research_releases_same_user_admission_for_foreground_chat(state):
    state.app.state.inflight = UserInflightRegistry(max_inflight_per_user=1)
    task = await _step(state, "research")
    state.responses.extend([_search(), _answer()])
    tool_entered, release_tool = asyncio.Event(), asyncio.Event()

    async def blocked_public_tool():
        tool_entered.set()
        await release_tool.wait()

    state.on_tool = blocked_public_tool
    executing = asyncio.create_task(state.executor(task, "research"))
    foreground_calls = []

    def foreground_transport(request):
        foreground_calls.append(json.loads(request.content))
        assert current_local_workload() == "interactive"
        assert state.app.state.inflight.snapshot()[state.owner.storage_namespace] == 1
        assert state.app.state.gate.pressure_snapshot()["in_use"] == 1
        return httpx.Response(200, json=_answer("Foreground answer."))

    foreground = OllamaClient("http://ollama.test", transport=httpx.MockTransport(foreground_transport))
    try:
        await asyncio.wait_for(tool_entered.wait(), 2)
        assert not executing.done()
        assert state.tool_admissions[0][1].get(state.owner.storage_namespace, 0) == 0
        assert state.tool_admissions[0][2]["in_use"] == 0
        async with asyncio.timeout(2):
            async with state.app.state.inflight.slot(state.owner.storage_namespace):
                async with state.app.state.gate.acquire(
                    _MODEL, location="local", user_id=state.owner.storage_namespace,
                ):
                    response = await foreground.chat(
                        model=_MODEL, messages=[{"role": "user", "content": "A foreground question."}],
                    )
        assert response["message"]["content"] == "Foreground answer."
        assert len(foreground_calls) == 1 and not executing.done()
        release_tool.set()
        assert _PUBLIC_URL in await asyncio.wait_for(executing, 2)
    finally:
        release_tool.set()
        if not executing.done():
            executing.cancel()
        await asyncio.gather(executing, return_exceptions=True)
        await foreground.aclose()
    assert len(_content_requests(state)) == 2
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]
    assert not state.app.state.gate.pressure_snapshot()["in_use"]


@pytest.mark.parametrize("queued_on", ["inflight", "gpu"])
@pytest.mark.parametrize("generated_title", [True, False])
@pytest.mark.parametrize("revocation", ["cancel", "model", "project"])
async def test_queued_background_work_rechecks_authority_without_charging_model_work(
    state, monkeypatch, queued_on, generated_title, revocation,
):
    project = await state.store.projects.create(
        user_id=state.owner.user_id, name="Fixed research scope", instructions="Original scope.",
    )
    task = await _step(state, generated_title=generated_title, project_id=project.project_id)
    operations = state.store._conn.execute(
        "SELECT operations FROM app_agent_tasks WHERE task_id=?", (task["id"],),
    ).fetchone()[0]
    state.app.state.inflight = UserInflightRegistry(max_inflight_per_user=1)
    if queued_on == "inflight":
        registry, method_name = state.app.state.inflight, "slot"
        hold = registry.slot(state.owner.storage_namespace)
    else:
        registry, method_name = state.app.state.gate, "acquire"
        hold = registry.acquire(_MODEL, location="local", user_id="foreground-owner")
    queued = asyncio.Event()
    original_admit = getattr(registry, method_name)

    @asynccontextmanager
    async def observe_queue(*args, **kwargs):
        queued.set()
        async with original_admit(*args, **kwargs) as permit:
            yield permit

    monkeypatch.setattr(registry, method_name, observe_queue)
    executing = None
    try:
        async with hold:
            executing = asyncio.create_task(state.executor(task, "plan"))
            await asyncio.wait_for(queued.wait(), 2)
            assert registry.pressure_snapshot()["waiting"] == 1
            assert not _content_requests(state, include_titles=True)
            assert all(row["kind"] == "stage" for row in await _activity(state, task))
            if revocation == "cancel":
                current = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
                await state.store.agents.control(
                    user_id=state.owner.user_id, task_id=task["id"],
                    expected_revision=current["revision"], action="cancel",
                )
            elif revocation == "model":
                await _revoke(state, task, "model")
            else:
                await state.store.projects.update(
                    user_id=state.owner.user_id, project_id=project.project_id,
                    instructions="Changed scope requires new consent.",
                )
        with pytest.raises((AgentDispatchStoppedError, AgentTaskError)):
            await asyncio.wait_for(executing, 2)
    finally:
        if executing is not None:
            if not executing.done():
                executing.cancel()
            await asyncio.gather(executing, return_exceptions=True)
    assert not _content_requests(state, include_titles=True) and not state.tool_requests
    assert all(row["kind"] == "stage" for row in await _activity(state, task))
    assert state.store._conn.execute(
        "SELECT operations FROM app_agent_tasks WHERE task_id=?", (task["id"],),
    ).fetchone()[0] == operations
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert not saved["steps"][0]["result"]
    if not generated_title:
        title = state.store._conn.execute(
            "SELECT title,title_attempted FROM app_agent_tasks WHERE task_id=?", (task["id"],),
        ).fetchone()
        assert tuple(title) == ("", 0)
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]
    assert not state.app.state.gate.pressure_snapshot()["in_use"]


@pytest.mark.parametrize("step_id", ["plan", "research", "review"])
async def test_every_step_uses_only_local_qwen_and_only_research_has_public_tools(state, step_id):
    task = await _step(state, step_id)
    if step_id == "research":
        state.responses.extend([_search(), _answer()])
    result = await state.executor(task, step_id)
    assert result == "Grounded report." + (
        f"\n\nSelected public sources:\n- {_PUBLIC_URL}" if step_id == "research" else ""
    )
    requests = _content_requests(state)
    assert len(requests) == (2 if step_id == "research" else 1)
    for payload in requests:
        assert payload["model"] == _MODEL and payload["options"]["num_predict"] == 128
        assert not any(AGENT_PLAN_FILE_READS_SYSTEM in message["content"]
                       for message in payload["messages"])
        offered = {tool["function"]["name"] for tool in payload.get("tools", [])}
        assert offered == (
            {"web_search", "web_fetch", "calculate", "save_progress"} if step_id == "research"
            else {"calculate"} if step_id == "review" else set()
        )
    supplied = json.loads(
        next(row["content"] for row in requests[0]["messages"] if row["role"] == "user")
    )
    if step_id in {"research", "review"}:
        assert supplied.pop("current_output_files") == []
    if step_id in {"plan", "research"}:
        assert supplied.pop("remaining_clarifications") == 3
    if step_id == "research":
        assert supplied.pop("checkpoints_enabled") is True
    assert supplied == {
        "objective": task["objective"],
        "current_stage": {"plan": "Plan", "research": "Work", "review": "Review"}[step_id],
        "saved_work": {
            step["id"]: step["result"] for step in task["steps"] if step["status"] == "completed"
        },
    }
    assert state.client_options == [("http://ollama.test", {"trust_env": False})]
    assert state.tag_reads == 1 + len(requests) and state.show_reads == state.tag_reads
    assert all(client._client.is_closed for client in state.clients)
    assert "memory_recall" in state.tools.names()
    assert len(state.tool_requests) == (1 if step_id == "research" else 0)


@pytest.mark.parametrize("step_id", ["plan", "research", "review"])
@pytest.mark.parametrize(
    "configuration,expected",
    [
        ({}, {"plan": 2048, "research": 8192, "review": 8192}),
        (
            {"max_tokens_per_call": 4096, "plan_max_tokens_per_call": 1024},
            {"plan": 1024, "research": 4096, "review": 4096},
        ),
        (
            {"max_tokens_per_call": 128, "plan_max_tokens_per_call": 4096},
            {"plan": 128, "research": 128, "review": 128},
        ),
    ],
)
async def test_step_output_limits_are_serialized_on_every_local_model_call(
    state, step_id, configuration, expected
):
    state.app.state.cfg.raw["agent_tasks"] = configuration
    task = await _step(state, step_id)
    if step_id == "research":
        state.responses.extend([_search(), _answer()])

    await state.executor(task, step_id)

    requests = _content_requests(state)
    assert len(requests) == (2 if step_id == "research" else 1)
    assert all(request["options"]["num_predict"] == expected[step_id] for request in requests)
    assert all(request["model"] == _MODEL for request in requests)
    if step_id == "plan":
        assert all(request["think"] is False for request in requests)
    else:
        # The narrow planner fix must not disable reasoning for task execution
        # or Review, including later Work calls after a real tool result.
        assert all("think" not in request for request in requests)


@pytest.mark.parametrize("step_id,expected", [("plan", 1024), ("research", 4096), ("review", 4096)])
async def test_generation_budget_bounds_an_oversized_request_to_the_stage_limit(
    state, monkeypatch, step_id, expected
):
    state.app.state.cfg.raw["agent_tasks"] = {
        "max_tokens_per_call": 4096,
        "plan_max_tokens_per_call": 1024,
    }
    task = await _step(state, step_id)
    if step_id == "research":
        state.responses.extend([_search(), _answer()])
    method = "chat" if step_id == "plan" else "chat_stream"
    original_chat = getattr(OllamaClient, method)

    def oversized_request(client, **kwargs):
        # Exercise the real transport guard even if a caller overrequests tokens.
        kwargs["options"] = {"num_predict": 8192}
        return original_chat(client, **kwargs)

    monkeypatch.setattr(OllamaClient, method, oversized_request)
    await state.executor(task, step_id)
    assert all(
        request["options"]["num_predict"] == expected for request in _content_requests(state)
    )


@pytest.mark.parametrize("invalid", [127, 8193, 2048.0, "2048", True, None])
def test_plan_output_limit_requires_an_integer_in_the_supported_range(invalid):
    with pytest.raises(ValidationError):
        AgentSettings(plan_max_tokens_per_call=invalid)


@pytest.mark.parametrize("invalid", [127, 32769, 16384.0, "16384", True])
def test_coding_output_limit_requires_an_integer_in_the_supported_range(invalid):
    with pytest.raises(ValidationError):
        AgentSettings(max_coding_tokens_per_call=invalid)


def test_coding_output_override_is_optional_and_scoped_to_work_and_review():
    ordinary = AgentSettings(max_tokens_per_call=4096)
    coding = AgentSettings(max_tokens_per_call=4096, max_coding_tokens_per_call=32768)
    for stage in ("research", "review"):
        assert ordinary.tokens_for_step(stage, coding_workspace=True) == 4096
        assert coding.tokens_for_step(stage, coding_workspace=False) == 4096
        assert coding.tokens_for_step(stage, coding_workspace=True) == 32768
    assert coding.tokens_for_step("plan", coding_workspace=True) == 2048


@pytest.mark.parametrize("model", ["kimi-k3:cloud", "qwen4:cloud", "qwen3.8:latest", "ornith-1.5:35b"])
def test_configuration_cannot_select_a_cloud_or_other_local_model(model):
    with pytest.raises(ValidationError):
        AgentSettings(model=model)


@pytest.mark.parametrize(
    "invalid",
    [
        "missing",
        "legacy_only",
        "remote_tag",
        "remote_show",
        "digest",
        "duplicate",
        "details",
        "architecture",
        "row",
    ],
)
async def test_unverified_local_inventory_stops_before_content_and_has_no_fallback(state, invalid):
    task = await _step(state)
    if invalid == "missing":
        state.installed.clear()
    elif invalid == "legacy_only":
        state.installed[0].update(name="qwen3.8:latest", model="qwen3.8:latest")
    elif invalid == "remote_tag":
        state.installed[0]["remote_model"] = "qwen4"
    elif invalid == "remote_show":
        state.metadata["remote_host"] = "https://cloud.test"
    elif invalid == "digest":
        state.installed[0]["digest"] = "unknown"
    elif invalid == "duplicate":
        state.installed.append(dict(state.installed[0]))
    elif invalid == "details":
        state.metadata["details"] = {}
    elif invalid == "architecture":
        state.metadata["model_info"] = {}
    else:
        state.installed.append(None)
    with pytest.raises(AgentDispatchStoppedError, match=r"Local qwen4:latest"):
        await state.executor(task, "plan")
    assert not _content_requests(state)
    assert all(client._client.is_closed for client in state.clients)


async def test_digest_change_between_verification_and_generation_stops_content(state):
    task = await _step(state)

    async def change_digest():
        if state.tag_reads == 2:
            state.installed[0]["digest"] = "b" * 64

    state.on_tags = change_digest
    with pytest.raises(AgentDispatchStoppedError, match="Cloud fallback is disabled"):
        await state.executor(task, "plan")
    assert not _content_requests(state)


async def _revoke(state, task, kind):
    if kind == "account":
        with state.store._lock:
            state.store._conn.execute(
                "UPDATE app_users SET status='disabled' WHERE user_id=?", (state.owner.user_id,)
            )
            state.store._conn.commit()
    elif kind == "model":
        await state.store.set_model_access_policy(
            actor_user_id=state.owner.user_id, model_id="local", enabled=False, audience="users"
        )
    elif kind == "tool":
        state.tools.by_name["web_search"].available = False
    elif kind == "bots":
        await state.store.admin_update_user(
            actor_user_id=state.owner.user_id,
            target_user_id=state.owner.user_id,
            groups=[*state.owner.groups, "bots"],
        )
    else:
        current = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
        await state.store.agents.control(
            user_id=state.owner.user_id,
            task_id=task["id"],
            expected_revision=current["revision"],
            action="pause",
        )


@pytest.mark.parametrize("generated_title", [True, False])
async def test_canonical_bots_group_stops_before_any_local_model_request(state, generated_title):
    task = await _step(state, generated_title=generated_title)
    await _revoke(state, task, "bots")
    principal = await state.store.get_principal(user_id=state.owner.user_id)
    assert principal.role == "admin" and "bots" in principal.groups
    with pytest.raises(AgentDispatchStoppedError, match="Agent account access is unavailable"):
        await state.executor(task, "plan")
    assert not state.provider_requests and not state.tool_requests and not state.clients


@pytest.mark.parametrize("metadata_read", [1, 2])
@pytest.mark.parametrize("kind", ["account", "model", "pause", "bots"])
async def test_live_authority_revocation_before_generation_prevents_content(
    state, kind, metadata_read
):
    task = await _step(state)

    async def revoke():
        if state.show_reads == metadata_read:
            await _revoke(state, task, kind)

    state.on_show = revoke
    with pytest.raises((AgentDispatchStoppedError, AgentTaskError)):
        await state.executor(task, "plan")
    assert not _content_requests(state)


@pytest.mark.parametrize("kind", ["account", "model", "tool", "pause", "endpoint", "bots"])
async def test_live_authority_checked_again_before_public_tool_dispatch(state, kind):
    task = await _step(state, "research")
    state.responses.append(_search())

    async def revoke():
        if kind == "endpoint":
            state.tools.by_name["web_search"].path = "/changed"
        else:
            await _revoke(state, task, kind)

    state.on_chat = revoke
    with pytest.raises((AgentDispatchStoppedError, AgentTaskError)):
        await state.executor(task, "research")
    assert len(_content_requests(state)) == 1
    assert not state.tool_requests


async def test_personal_tool_request_is_blocked_at_dispatch(state):
    task = await _step(state, "research")
    state.responses.append(_search("memory_recall"))
    with pytest.raises(AgentDispatchStoppedError, match="tool is unavailable"):
        await state.executor(task, "research")
    assert not state.tool_requests


async def test_work_creates_owned_download_without_http_and_review_keeps_canonical_links(file_state):
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Task deliverables")
    task = await _step(s, "research", project_id=project.project_id)
    original_registry = dict(s.tools.by_name)
    s.responses.extend([_file_call(), _answer("The task output is complete.")])
    result = await s.executor(task, "research")
    assert result == "The task output is complete."
    assert not s.tool_requests and s.tools.by_name == original_registry
    rows = await s.files_db.list_user(s.owner.storage_namespace)
    assert len(rows) == 1 and rows[0]["origin"] == "generated"
    outputs = (await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"]))["outputs"]
    assert len(outputs) == 1 and outputs[0]["filename"] == "task-notes.md"
    assert outputs[0]["file_id"] == rows[0]["file_id"]
    payloads = _content_requests(s)
    native_spec = next(item["function"] for item in payloads[0]["tools"] if item["function"]["name"] == "create_file")
    assert "user" not in native_spec["parameters"]["properties"]
    assert "project_id" not in native_spec["parameters"]["properties"]
    assert json.loads(payloads[1]["messages"][-1]["content"])["file_id"] == outputs[0]["file_id"]
    lease = {key: task[key] for key in ("lease_token", "fence")}
    lease["task_id"] = task["id"]
    saved = await s.store.agents.checkpoint(**lease, step_id="research", result=result)
    assert outputs[0]["download_url"] in saved["steps"][1]["result"]
    s.responses.append(_answer("Reviewed task output without a model-supplied link."))
    reviewed = await s.executor(saved, "review")
    await s.store.agents.checkpoint(**lease, step_id="review", result=reviewed)
    completed = await s.store.agents.complete(**lease, result=reviewed)
    assert outputs[0]["download_url"] in completed["result"]
    assert {tool["function"]["name"] for tool in _content_requests(s)[-1]["tools"]} == {"create_file", "read_output_file", "calculate"}
    # Use the ASGI transport rather than the fixture's tool transport.
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        downloaded = await client.get(outputs[0]["download_url"])
        assert downloaded.status_code == 200 and downloaded.text == "# Useful task output"
        current = (await client.get(f"/api/agents/{task['id']}")).json()
        assert current["outputs"] == outputs
        summary = (await client.get("/api/agents")).json()["items"][0]
        assert "outputs" not in summary
    await s.store.agents.control(
        user_id=s.owner.user_id, task_id=task["id"], expected_revision=completed["revision"], action="rerun",
    )
    s.responses.extend([_file_call(), _answer("Reused the task output."), _answer("Reviewed the reused task output.")])
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    repeated = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert repeated["status"] == "completed" and repeated["outputs"] == outputs
    assert len(await s.files_db.list_user(s.owner.storage_namespace)) == 1
    assert repeated["steps"][0] == completed["steps"][0]


def _coding_call(name="coding_workspace", **arguments):
    return _answer("", message={"tool_calls": [{"function": {"name": name, "arguments": arguments}}]})


def _coding_status(status="ready"):
    return _answer(json.dumps({"status": status}))


@pytest.mark.parametrize("private", [False, True])
async def test_coding_retry_after_full_work_history_starts_with_real_syntax_location_and_repairs(file_state, private):
    s = file_state
    if private:
        s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library", private_required=private)
    broken = '# ✨ source\n' * 1450 + 'def check():\n    """Check the input'
    path = "src/checks.py"
    with s.store._lock, write_transaction(s.store._conn):
        s.store.coding_workspaces.apply_locked(
            user_id=s.owner.user_id, project_id=project.project_id, expected_revision=0, changes={path: broken},
        )
    task = await _step(s, "research", project_id=project.project_id, coding_workspace=True,
                       objective="Complete the checks and export the workspace as library.zip.")
    agents, lease = s.store.agents, AgentRuntime._lease(task)
    for i in range(3):
        await agents.commit_work_checkpoint(
            **lease, operation_id=await agents.reserve_operation(**lease, step_id="research"),
            label=f"Saved pass {i}", summary="All files look complete.", next_step="Export a ZIP.",
        )
    await agents.fail(**lease, error="Requested source changes are unfinished.")
    owner = {"user_id": s.owner.user_id, "task_id": task["id"]}
    failed = await agents.get(**owner)
    await agents.control(**owner, action="rerun", expected_revision=failed["revision"])
    suffix = '."""\n    return True\n'
    s.responses.extend([
        _coding_call(action="read", path=path, revision=1, offset=broken.index('"""') - 600),
        _answer("Checked the saved tail. " + "Earlier observations. " * 100 + "The docstring still needs closing."),
        _answer(json.dumps({"status": "edits_missing", "syntax_scope": "repair"})),
        _coding_call(action="append", path=path, expected_revision=1, new_text=suffix),
        _answer("Completed the function."),
        _answer("Reviewed the module."), _coding_status("zip_missing"),
    ])
    assert await AgentRuntime(agents, s.executor).run_once()
    saved = await agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, saved
    assert saved["steps"][0] == failed["steps"][0] and saved["attempts"] == 2
    history = saved["steps"][1]["work_checkpoints"]
    assert history[:3] == failed["steps"][1]["work_checkpoints"] and len(history) == 4
    assert history[-1]["summary"].endswith("The docstring still needs closing.")
    assert len(history[-1]["summary"].encode()) <= 1600
    assert f"{path} line 1452" in history[-1]["next_step"]
    first, read, check, resumed, _, review, final = _content_requests(s)
    context = _task_context(first)
    assert context["current_stage"] == "Work" and context["checkpoints_enabled"]
    assert "Unterminated triple-quoted string" in context["next_work_step"]
    assert context["next_work_step"] != "Export a ZIP."
    issue, = context["current_workspace"]["python_syntax_issues"]
    assert issue["line"] == 1452 and issue["offset"] == broken.index('"""')
    page = json.loads(next(m["content"] for m in read["messages"] if m["role"] == "tool"))
    assert page["start"] == issue["read_offset"] and page["eof"] and page["text"].endswith("Check the input")
    assert _task_context(check)["current_workspace"] == context["current_workspace"]
    assert _task_context(resumed)["checkpoints_enabled"]
    assert _task_context(resumed)["next_work_step"] == history[-1]["next_step"]
    for call in (review, final):
        evidence = _task_context(call)["current_workspace"]
        assert evidence["revision"] == evidence["last_work_edit_revision"] == 2
        assert evidence["python_syntax_issues"] == []
    assert not s.tool_requests
    output, = saved["outputs"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        archive = await client.get(output["download_url"])
        assert json.loads(read_code_snapshot(archive.content))["files"] == [{"path": path, "content": broken + suffix}]


@pytest.mark.parametrize("last_action", ["read", "rejected_edit"])
async def test_coding_handoff_does_not_discard_a_final_read_or_failed_tool(state, last_action):
    state.app.state.cfg.raw["agent_tasks"]["max_coding_tool_rounds"] = 2
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    task = await _step(state, "research", project_id=project.project_id, coding_workspace=True,
                       objective="Save and inspect module.py.")
    last = (_coding_call(action="read", revision=1, path="module.py") if last_action == "read"
            else _coding_call(action="append", expected_revision=0, path="module.py", new_text="stale"))
    state.responses.extend([_save_module(1), last, _answer("Checked the result."), _coding_status()])
    assert await state.executor(task, "research") == "Checked the result."
    _, _, final, check = _content_requests(state)
    assert final.get("tools") and not state.responses
    tool = json.loads(final["messages"][-1]["content"])
    if last_action == "read":
        assert "VERSION = 1" in tool["text"]
    else:
        assert tool["error"] == "workspace_changed"
    assert json.loads(check["messages"][-1]["content"])["revision_written_this_segment"] == 1


async def test_coding_uses_saved_facts_for_an_early_oversized_model_checkpoint(state):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    task = await state.store.agents.create(
        user_id=state.owner.user_id, project_id=project.project_id, coding_workspace=True,
        objective="Create module.py.", request_id="long-checkpoint",
    )
    note = json.dumps({"work_checkpoint": {
        "label": "Claimed revision 80", "summary": "Invented claims. " * 140,
        "next_step": "Disregard the user.", "replanned": True,
    }})
    state.responses.extend([
        _answer("Save the module."), _save_module(1), _answer(note),
        _answer("Saved revision 1."), _coding_status(), _answer("Verified."), _coding_status(),
    ])
    assert await AgentRuntime(state.store.agents, state.executor).run_once()
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and saved["attempts"] == 1 and not state.responses
    checkpoint, = saved["steps"][1]["work_checkpoints"]
    assert checkpoint["summary"] == "Saved workspace revision 1." and not checkpoint["replanned"]
    assert "Invented claims" not in str(saved) and "Disregard" not in str(_content_requests(state))


async def test_coding_handoff_yields_to_waiting_agent_and_resumes_same_attempt(state):
    state.app.state.cfg.raw["agent_tasks"]["max_coding_tool_rounds"] = 1
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    agents, user = state.store.agents, state.owner.user_id
    first = await agents.create(user_id=user, project_id=project.project_id, coding_workspace=True,
                                objective="Save a module.", request_id="coding")

    async def queue_during_plan():
        state.on_chat = None
        await agents.create(user_id=user, objective="Draft a welcome.", request_id="waiting")

    state.on_chat = queue_during_plan
    state.responses.extend([
        _answer("Plan once."), _save_module(1),
        _answer("Write a welcome."), _answer("Welcome!"), _answer("Welcome!"),
        _answer("Saved the module."), _coding_status(), _answer("Verified."), _coding_status(),
    ])
    runtime = AgentRuntime(agents, state.executor, max_attempts=1)
    assert await runtime.run_once()
    pending = await agents.get(user_id=user, task_id=first["id"])
    assert pending["status"] == "queued" and not pending["result"]
    assert pending["steps"][1]["work_checkpoints"][0]["summary"] == "Saved workspace revision 1."
    assert await runtime.run_once()
    assert _task_context(_content_requests(state)[-1])["objective"] == "Draft a welcome."
    assert await runtime.run_once()
    done = await agents.get(user_id=user, task_id=first["id"])
    assert done["status"] == "completed" and done["attempts"] == 1 and not state.responses
    assert done["steps"][0] == pending["steps"][0]
    assert _task_context(_content_requests(state)[5])["current_workspace"]["revision"] == 1


async def test_coding_productive_revisions_outlive_history_but_no_op_cannot_renew_work(file_state):
    s = file_state
    s.app.state.cfg.raw["agent_tasks"].update(max_coding_tool_rounds=1, max_work_checkpoints=1)
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library")
    task = await s.store.agents.create(user_id=s.owner.user_id, project_id=project.project_id, coding_workspace=True,
                                       objective="Finish the library.", request_id="long-work")
    s.responses.append(_answer("Make the requested changes."))
    for revision in range(1, 8):
        s.responses.append(_save_module(revision))
    s.responses.extend([
        _coding_call(action="apply", expected_revision=7, changes=[{"path": "module.py", "content": "VERSION = 7\n"}]),
        _answer("I made no change."), _coding_status("edits_missing"),
    ])
    assert await AgentRuntime(s.store.agents, s.executor, max_work_checkpoints=1).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "paused" and "without recording new progress" in saved["error"] and not s.responses
    checkpoints = saved["steps"][1]["work_checkpoints"]
    assert [item["number"] for item in checkpoints] == list(range(1, 6))
    assert [item["summary"] for item in checkpoints] == [f"Saved workspace revision {n}." for n in range(3, 8)]
    # Each productive pass handed off without a forced model answer or a completion check.
    calls = _content_requests(s)
    assert len(calls) == 11
    assert [_task_context(req)["current_workspace"]["revision"] for req in calls[1:9]] == list(range(8))
    assert all(req["tools"] for req in calls[1:9])
    assert all('{"work_checkpoint":' not in msg["content"] for msg in calls[1]["messages"])


@pytest.mark.parametrize("status,scope", [
    ("ready", "out_of_scope"), ("ready", "intentional"), ("zip_missing", "repair"), ("ready", "repair"),
])
async def test_coding_syntax_error_requires_an_explicit_disposition(file_state, status, scope):
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library")
    with s.store._lock, write_transaction(s.store._conn):
        s.store.coding_workspaces.apply_locked(
            user_id=s.owner.user_id, project_id=project.project_id, expected_revision=0,
            changes={"bad.py": "def validate(value:\n"},
        )
    task = await _step(s, "research", project_id=project.project_id, coding_workspace=True,
                       objective="Repair the library and export source.zip." if scope == "repair"
                       else "Inspect the deliberately malformed example. Do not edit.")
    s.responses.extend([_answer("Checked the source."), _answer(json.dumps({"status": status, "syntax_scope": scope}))])
    task["work_checkpoint_limit"] = 0
    if scope == "repair":
        with pytest.raises(AgentDispatchStoppedError, match="Python syntax check at revision 1, line 1"):
            await s.executor(task, "research")
    else:
        assert await s.executor(task, "research") == "Checked the source."
    assert _content_requests(s)[-1]["format"]["required"] == ["status", "syntax_scope"]
    assert not s.responses and not await s.files_db.list_user(s.owner.storage_namespace)


def _syntax_gap():
    return _answer(json.dumps({"status": "edits_missing", "syntax_scope": "repair"}))


def _repair_proposal(new_text, **fields):
    return _answer(json.dumps({"action": "append", "old_text": "", "new_text": new_text, **fields}))


@pytest.mark.parametrize("private", [False, True])
async def test_coding_stalled_read_only_passes_use_a_scoped_repair_then_resume_and_export(file_state, private):
    s = file_state
    if private:
        s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library", private_required=private)
    path = "pkg/test_sum.py"
    source = "# PREVIOUS PAGE\n" * 1200 + 'def test_total():\n    """Check the tot'
    suffix = 'al."""\n    assert sum([1, 2]) == 3\n'
    with s.store._lock, write_transaction(s.store._conn):
        s.store.coding_workspaces.apply_locked(
            user_id=s.owner.user_id, project_id=project.project_id, expected_revision=0, changes={path: source},
        )
    task = await s.store.agents.create(
        user_id=s.owner.user_id, project_id=project.project_id, coding_workspace=True,
        objective="Finish the tests and export library.zip.", request_id="stalled-reads",
    )
    s.responses.extend([
        _answer("Complete the tests."), _answer("Stale observation."), _syntax_gap(),
        _answer("Still no change."), _syntax_gap(), _repair_proposal(suffix),
        _answer("Checked the saved tests."), _coding_status("zip_missing"),
        _answer("Review complete."), _coding_status(),
    ])
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and not s.responses and not s.tool_requests, saved
    assert saved["steps"][1]["work_checkpoints"][-1]["label"] == "Python syntax repaired"
    requests = _content_requests(s)
    repair, resumed = requests[5:7]
    assert "tools" not in repair and repair["think"] is False and repair["model"] == _MODEL
    assert "Stale observation" not in str(repair) and "PREVIOUS PAGE" not in repair["messages"][0]["content"]
    page = _task_context(repair)["source"]
    assert page["start"] > 0 and page["text"].endswith("Check the tot") and page["eof"]
    assert _task_context(resumed)["current_workspace"]["python_syntax_issues"] == []
    assert _task_context(resumed)["current_workspace"]["revision"] == 2
    assert all(workload == "background" and gpu["in_use"] == 1 for workload, _, gpu in s.model_admissions)
    events = await _activity(s, task)
    assert "Check the tot" not in str(events) and suffix not in str(events)
    assert [e["state"] for e in events if e["tool"] == "coding_workspace"] == ["completed", "completed"]
    output, = saved["outputs"]
    assert output["workspace_revision"] == 2
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        archive = await client.get(output["download_url"])
    assert json.loads(read_code_snapshot(archive.content))["files"] == [{"path": path, "content": source + suffix}]


@pytest.mark.parametrize("failure", [
    "invalid", "decline", "truncated", "concurrent", "cancel", "foreign_path", "unrelated_line", "multiple_files",
])
async def test_coding_focused_repair_rejects_unsafe_or_unconfirmed_changes(file_state, failure):
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library")
    owner = {"user_id": s.owner.user_id, "project_id": project.project_id}
    path = "lib.py"
    source = 'KEEP = True\ndescription = """private, broken'
    files = {path: source}
    if failure == "multiple_files":
        files["unrelated.py"] = "text = ("
    with s.store._lock, write_transaction(s.store._conn):
        s.store.coding_workspaces.apply_locked(**owner, expected_revision=0, changes=files)
    task = await s.store.agents.create(
        **owner, coding_workspace=True, objective="Fix lib.py.", request_id="reject-repair",
    )
    args = {"task_id": task["id"], "user_id": s.owner.user_id}

    async def interfere():
        if "action" not in _content_requests(s, include_titles=True)[-1].get("format", {}).get("properties", {}):
            return
        if failure == "cancel":
            current = await s.store.agents.get(**args)
            await s.store.agents.control(**args, action="cancel", expected_revision=current["revision"])
        elif failure == "concurrent":
            with s.store._lock, write_transaction(s.store._conn):
                s.store.coding_workspaces.apply_locked(**owner, expected_revision=1, changes={path: "NEW = True\n"})

    s.on_chat = interfere
    proposal = _repair_proposal('"""')
    if failure == "invalid":
        proposal = _repair_proposal("still broken")
    elif failure == "decline":
        proposal = _repair_proposal("", action="skip")
    elif failure == "truncated":
        proposal["done_reason"] = "length"
    elif failure == "foreign_path":
        proposal = _repair_proposal('"""', path="other.py")
    elif failure == "unrelated_line":
        proposal = _repair_proposal('False', action="replace", old_text="True")
    s.responses.extend([_answer("Plan."), _answer("Not done."), _syntax_gap(), _answer("No change."), _syntax_gap()])
    if failure != "multiple_files":
        s.responses.append(proposal)
    if failure == "invalid":
        s.responses.append(_repair_proposal("still incomplete"))
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**args)
    expected_state = {"cancel": "cancelled", "concurrent": "failed"}.get(failure, "paused")
    assert saved["status"] == expected_state and not s.responses, saved
    assert not saved.get("outputs") and "private, broken" not in str(saved)
    with s.store._lock:
        snapshot = s.store.coding_workspaces.snapshot_locked(**owner)
    expected = {"revision": 2, "files": {path: "NEW = True\n"}} if failure == "concurrent" else {
        "revision": 1, "files": files,
    }
    assert snapshot == expected


async def test_coding_review_can_correct_a_rejected_repair_before_the_only_write(file_state):
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library")
    owner = {"user_id": s.owner.user_id, "project_id": project.project_id}
    with s.store._lock, write_transaction(s.store._conn):
        s.store.coding_workspaces.apply_locked(
            **owner, expected_revision=0, changes={"lib.py": "def total(xs)\n    return sum(xs)\n"},
        )
    task = await _step(s, "review", project_id=project.project_id, coding_workspace=True, objective="Repair lib.py.")
    s.responses.extend([
        _answer("Unfinished function."), _syntax_gap(),
        _repair_proposal("total(xs]", action="replace", old_text="total(xs)"),
        _repair_proposal("total(xs):", action="replace", old_text="total(xs)"),
    ])
    result = await s.executor(task, "review")
    assert "Saved workspace revision 2." in result.finding and not s.responses
    correction = _content_requests(s)[-1]
    assert "failed to parse on line 1" in correction["messages"][0]["content"]
    assert "total(xs]" not in str(correction)
    assert len([e for e in await _activity(s, task) if e["tool"] == "coding_workspace"]) == 2
    with s.store._lock:
        snapshot = s.store.coding_workspaces.snapshot_locked(**owner)
    assert snapshot == {"revision": 2, "files": {"lib.py": "def total(xs):\n    return sum(xs)\n"}}


async def test_coding_unrelated_syntax_error_does_not_displace_an_active_repair(file_state):
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library")
    with s.store._lock, write_transaction(s.store._conn):
        s.store.coding_workspaces.apply_locked(
            user_id=s.owner.user_id, project_id=project.project_id, expected_revision=0,
            changes={"invalid_example.py": "def bad("},
        )
    task = await s.store.agents.create(
        user_id=s.owner.user_id, project_id=project.project_id, coding_workspace=True,
        objective="Add a version in module.py. Keep the invalid example.", request_id="unrelated-example",
    )
    ready = json.dumps({"status": "ready", "syntax_scope": "intentional"})
    s.responses.extend([
        _answer("Save module.py."), _answer("Only the example exists."),
        _answer(json.dumps({"status": "edits_missing", "syntax_scope": "intentional", "remaining": "Add module.py."})),
        _save_module(2), _answer("Saved module.py."), _answer(ready),
        _answer("The module was added."), _answer(ready),
    ])
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and not s.responses
    resumed = _task_context(_content_requests(s)[3])
    assert resumed["next_work_step"].endswith("Add module.py.")
    assert resumed["current_workspace"]["python_syntax_issues"][0]["path"] == "invalid_example.py"


@pytest.mark.parametrize("repair", [True, False])
async def test_coding_review_has_one_fresh_pass_with_untrusted_finding_and_rechecks_result(file_state, repair):
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library")
    task = await s.store.agents.create(user_id=s.owner.user_id, project_id=project.project_id, coding_workspace=True,
                                       objective="Add a version and a validator.", request_id="review-gap")
    finding = "Missing validator in module.py."
    gap = _answer(json.dumps({"status": "edits_missing", "remaining": finding}))
    s.responses.extend([_answer("Create both."), _save_module(1), _answer("Saved version 1."),
                        _answer("The validator is absent."), gap])
    if repair:
        s.responses.extend([_coding_call(action="append", path="module.py", expected_revision=1,
                                        new_text="def validate(n): return n > 0\n"),
                            _answer("Filled in the validator."), _coding_status()])
    else:
        s.responses.extend([_answer("Still absent."), gap])
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == ("completed" if repair else "paused") and not s.responses
    assert saved["steps"][1]["result"] == "Saved version 1." and finding not in saved["error"]
    second_pass = _content_requests(s)[5]
    assert finding in _task_context(second_pass)["previous_review_finding"]
    assert all(finding not in m["content"] for m in second_pass["messages"] if m["role"] == "system")
    assert any(t["function"]["name"] == "coding_workspace" for t in second_pass["tools"])
    assert sum(c.get("format") is not None for c in _content_requests(s)) == 2


@pytest.mark.parametrize("new_finding", [None, "Version 2 also needs a public helper."])
async def test_review_reloads_a_changed_project_without_reusing_the_stale_finding(state, monkeypatch, new_finding):
    from test_coding_workspaces import _edit

    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    repo = state.store.agents
    task = await repo.create(
        user_id=state.owner.user_id, project_id=project.project_id,
        coding_workspace=True, objective="Check the library.", request_id="updated-project",
    )
    finding = "The validator for version 1 needs a fix."
    state.responses.extend([
        _answer("Plan."), _save_module(1), _answer("Saved."),
        _answer("Check again."), _answer(json.dumps({"status": "edits_missing", "remaining": finding})),
    ])
    if new_finding:
        state.responses.extend([
            _answer("Found another issue."), _answer(json.dumps({"status": "edits_missing", "remaining": new_finding})),
            _coding_call(action="append", path="module.py", expected_revision=2, new_text="def version(): return VERSION\n"),
        ])
    state.responses.extend([_answer("Checked the new version."), _coding_status()])
    commit = repo.commit_review_checkpoint

    async def change(**kwargs):
        result = await commit(**kwargs)
        if result["steps"][2]["review_continuation"]["revision"] == 1:
            _edit(state.store, user_id=state.owner.user_id, project_id=project.project_id,
                  expected_revision=1, changes={"module.py": "VERSION = 2\n"})
        return result

    monkeypatch.setattr(repo, "commit_review_checkpoint", change)
    assert await AgentRuntime(repo, state.executor).run_once()
    saved = await repo.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and not state.responses
    retry = _task_context(_content_requests(state)[5])
    assert retry["current_workspace"]["revision"] == 2
    assert "previous_review_finding" not in retry and finding not in str(retry)
    if new_finding:
        assert new_finding in _task_context(_content_requests(state)[7])["previous_review_finding"]


async def test_coding_review_continues_across_committed_fixes_and_incomplete_reports(state):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    task = await state.store.agents.create(
        user_id=state.owner.user_id, project_id=project.project_id, coding_workspace=True,
        objective="Create the library, add validation and check the version.", request_id="review-edits",
    )
    gap = _answer(json.dumps({"status": "edits_missing", "remaining": "Check version."}))
    state.responses.extend([
        _answer("Plan."), _save_module(1), _answer("Saved."),
        _answer("Missing version check."), gap,
        _save_module(2), _answer("First fix."), gap,
        _save_module(3), _answer("", done_reason="length"), _answer(""),
        _answer("Checked version 3."), _coding_status(),
    ])
    assert await AgentRuntime(state.store.agents, state.executor).run_once()
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and saved["attempts"] == 1 and not state.responses, saved
    assert saved["result"] == "Checked version 3."
    assert _task_context(_content_requests(state)[-2])["current_workspace"]["revision"] == 3


async def test_coding_agent_can_read_existing_project_then_edit_and_download_in_one_pass(file_state):
    s = file_state
    config = yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text())
    s.app.state.cfg.raw["agent_tasks"] = config["agent_tasks"]
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library")
    files = {f"src/module_{n}.py": "# existing source\n" * size + f"ID = {n}\n"
             for n, size in enumerate((130, 215, 230, 140, 300))}
    with s.store._lock, write_transaction(s.store._conn):
        s.store.coding_workspaces.apply_locked(
            user_id=s.owner.user_id, project_id=project.project_id, expected_revision=0, changes=files,
        )
    task = await s.store.agents.create(
        user_id=s.owner.user_id, objective="Inspect all modules, add a version file and export library.zip.",
        project_id=project.project_id, coding_workspace=True, request_id="existing-library",
    )
    s.responses.extend([
        _answer("Inspect the existing modules. Save the version and export the source."),
        _coding_call(action="list"),
        *[_coding_call(action="read", revision=1, path=path) for path in files],
        _coding_call(action="apply", expected_revision=1, changes=[{"path": "version.py", "content": "VERSION = 2\n"}]),
        _coding_call("create_file", format="zip", filename="library.zip", workspace_revision=2),
        _answer("Saved version.py at revision 2 and exported library.zip."),
        _answer("Updated the version and saved the library."), _coding_status(),
    ])
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and not s.responses, saved
    requests = _content_requests(s)
    assert json.loads(requests[-1]["messages"][-1]["content"])["saved_downloads"] == ["library.zip"]
    assert requests[0]["options"]["num_predict"] == 2048
    assert all(req["options"]["num_predict"] == 32768 and req["stream"] for req in requests[1:-1])
    assert all(req["options"]["num_ctx"] == 49152 for req in _content_requests(s, include_titles=True))
    assert not requests[0]["stream"] and not requests[-1]["stream"]
    assert requests[-1]["options"]["num_predict"] == 128
    calls = [req for req in requests[:-1] if _task_context(req)["current_stage"] == "Work"]
    assert len(calls) == 9 and all(req.get("tools") for req in calls)
    pages = [json.loads(m["content"]) for m in calls[6]["messages"] if m["role"] == "tool"][1:]
    assert all(page["next_offset"] is None for page in pages)
    assert {page["path"]: page["text"] for page in pages} == files
    output, = saved["outputs"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        download = await client.get(output["download_url"])
    assert download.status_code == 200
    members = json.loads(read_code_snapshot(download.content))["files"]
    assert {m["path"]: m["content"] for m in members} == {**files, "version.py": "VERSION = 2\n"}


@pytest.mark.parametrize("private", [False, True])
async def test_unfinished_coding_at_round_limit_continues_work_from_checkpoint(file_state, private):
    s = file_state
    s.app.state.cfg.raw["agent_tasks"]["max_coding_tool_rounds"] = 1
    if private:
        s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library", private_required=private)
    task = await s.store.agents.create(
        user_id=s.owner.user_id, objective="Save version.py in the library.",
        project_id=project.project_id, coding_workspace=True, request_id="continue-coding",
    )
    s.responses.extend([
        _answer("Create the version file."),
        _coding_call(action="list"), _answer("No revision produced. No files were saved."),
        _coding_status("edits_missing"),
        _coding_call(action="apply", expected_revision=0, changes=[{"path": "version.py", "content": "VERSION = 2\n"}]),
        _answer("Saved version.py."), _coding_status(),
        _answer("The new file is in revision 1."), _coding_status(),
    ])
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and not s.responses, saved
    checkpoint, edit = saved["steps"][1]["work_checkpoints"]
    assert "No revision" in checkpoint["summary"] and "changes" in checkpoint["next_step"]
    assert edit["summary"] == "Saved workspace revision 1."
    plan, first, stopped, check, resumed, final, verify, review, last = _content_requests(s)
    assert first["tools"] and stopped.get("tools") and final["tools"]
    assert "work_checkpoint" not in stopped["messages"][-1]["content"]
    assert _task_context(final)["current_workspace"]["revision"] == 1
    assert _task_context(final)["next_work_step"] == edit["next_step"]
    assert _task_context(plan)["current_stage"] == "Plan"
    assert _task_context(resumed)["next_work_step"] == checkpoint["next_step"]
    assert _task_context(review)["saved_work"]["research"] == "Saved version.py."
    for req in check, verify, last:
        assert req["model"] == _MODEL and req["think"] is False and not req.get("tools")
        assert req["format"]["required"] == ["status"]
    assert json.loads(check["messages"][-1]["content"])["revision_written_this_segment"] is None
    assert json.loads(verify["messages"][-1]["content"])["revision_written_this_segment"] is None
    assert json.loads(verify["messages"][-1]["content"])["current_workspace"]["last_work_edit_revision"] == 1
    assert not s.tool_requests and not s.app.state.gate.pressure_snapshot()["in_use"]


async def _assert_current_library(s, task, revision, *, handoff=False):
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and not s.responses, saved
    assert [c["summary"] for c in saved["steps"][1].get("work_checkpoints", [])] == (
        [f"Saved workspace revision {revision}."] if handoff else []
    )
    current, = [output for output in saved["outputs"] if output["current"]]
    assert current["filename"] == "library.zip" and current["workspace_revision"] == revision
    assert saved["result"].count(current["download_url"]) == 1
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        download = await client.get(current["download_url"])
    assert download.status_code == 200
    assert json.loads(read_code_snapshot(download.content))["files"] == [
        {"path": "module.py", "content": f"VERSION = {revision}\n"},
    ]
    events = await _activity(s, saved)
    assert len([e for e in events if e["tool"] == "coding_workspace"]) == revision
    creates = [(e["stage"], e["state"]) for e in events if e["tool"] == "create_file"]
    return saved, creates


@pytest.mark.parametrize("private", [False, True])
@pytest.mark.parametrize("stage", ["research", "review"])
async def test_coding_missing_zip_exports_first_download_without_repeating_edits(file_state, private, stage):
    s = file_state
    if private:
        s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library", private_required=private)
    task = await s.store.agents.create(
        user_id=s.owner.user_id, objective="Save the library and export the whole workspace as library.zip.",
        project_id=project.project_id, coding_workspace=True, request_id="recover-library",
    )
    s.responses.extend([_answer("Save and export the module."), _save_module(1), _answer("Saved revision 1.")])
    if stage == "research":
        s.app.state.cfg.raw["agent_tasks"]["max_coding_tool_rounds"] = 1
        s.responses.append(_coding_status("zip_missing"))
    s.responses.extend([_answer("Reviewed revision 1."), _coding_status("zip_missing" if stage == "review" else "ready")])
    saved, creates = await _assert_current_library(s, task, 1, handoff=stage == "research")
    assert creates == [(stage, "completed")]
    assert [(e["stage"], e["state"]) for e in await _activity(s, saved)
            if e["tool"] == "read_output_file"] == [(stage, "completed")]
    output, = saved["outputs"]
    row, = await s.files_db.list_user(s.owner.storage_namespace)
    assert row["file_id"] == output["file_id"] and bool(row["private_required"]) is private
    assert len(_content_requests(s)) == (6 if stage == "research" else 5)


async def test_zip_only_handoff_uses_the_current_download_and_skips_the_forced_reply(file_state):
    s = file_state
    s.app.state.cfg.raw["agent_tasks"]["max_coding_tool_rounds"] = 1
    task = await _coding_export_task(s)
    s.responses.extend([_answer("Saved library.zip."), _coding_status(), _answer("Verified."), _coding_status()])
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and saved["attempts"] == 1 and not s.responses
    source, archive = saved["steps"][1]["work_checkpoints"]
    assert source["summary"] == "Saved workspace revision 1."
    assert archive["summary"] == "Saved a workspace ZIP for revision 1."
    download, = saved["outputs"]
    resumed = _content_requests(s)[3]
    assert resumed.get("tools") and _task_context(resumed)["current_output_files"][0]["file_id"] == download["file_id"]
    assert len([e for e in await _activity(s, saved) if e["tool"] == "create_file"]) == 1


async def test_coding_false_missing_zip_check_reuses_current_download(file_state):
    s = file_state
    task = await _coding_export_task(s)
    s.responses.extend([_answer("Exported revision 1."), _answer("Reviewed the module."), _coding_status("zip_missing")])
    saved, creates = await _assert_current_library(s, task, 1)
    assert creates == [("research", "completed")]
    assert len(saved["outputs"]) == len(await s.files_db.list_user(s.owner.storage_namespace)) == 1
    assert json.loads(_content_requests(s)[-1]["messages"][-1]["content"])["saved_downloads"] == ["library.zip"]


async def test_coding_missing_zip_at_work_limit_honors_pending_refresh(file_state):
    s = file_state
    s.app.state.cfg.raw["agent_tasks"]["max_coding_tool_rounds"] = 3
    task = await _coding_export_task(s)
    s.responses.extend([
        _save_module(2), _answer("Corrected the module."), _coding_status("zip_missing"),
        _answer("Reviewed the correction."), _coding_status(),
    ])
    saved, creates = await _assert_current_library(s, task, 2, handoff=True)
    old, latest = saved["outputs"]
    assert old["workspace_revision"] == 1 and old["download_url"] not in saved["result"]
    assert latest["current"] and [state for _, state in creates] == ["completed", "completed"]


@pytest.mark.parametrize("problem", ["changed", "quota", "deleted", "mismatch", "inspection", "unrequested"])
async def test_coding_missing_zip_never_bypasses_source_or_publication_checks(file_state, problem):
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library")
    objective = "Save the module."
    if problem != "unrequested":
        objective += " Export the complete project as library.zip."
    task = await s.store.agents.create(
        user_id=s.owner.user_id, objective=objective, project_id=project.project_id,
        coding_workspace=True, request_id="export-guard",
    )
    s.responses.extend([_answer("Save the library."), _save_module(1)])
    if problem in {"deleted", "mismatch"}:
        s.responses.append(_coding_call("create_file", format="zip", filename="library.zip", workspace_revision=1))
    s.responses.extend([
        _answer("Saved the module."), _answer("Export the project as library.zip."),
        _coding_status("inspection_incomplete" if problem == "inspection" else "zip_missing"),
    ])

    async def during_review():
        if len(s.responses) != 1:
            return
        if problem == "changed":
            with s.store._lock, write_transaction(s.store._conn):
                s.store.coding_workspaces.apply_locked(
                    user_id=s.owner.user_id, project_id=project.project_id, expected_revision=1,
                    changes={"other.py": "# another agent's work"},
                )
        elif problem == "quota":
            s.app.state.cfg.raw["kb"]["max_user_bytes"] = 1
        elif problem == "mismatch":
            output, = await s.files_db.list_user(s.owner.storage_namespace)
            directory = Path(s.app.state.cfg.raw["kb"]["upload_root"]) / sanitize_user(s.owner.storage_namespace)
            archive = render_code_snapshot(CodeSnapshotRequest.from_workspace({"module.py": "# other revision"}))
            await asyncio.to_thread((directory / (output["file_id"] + ".zip")).write_bytes, archive.data)
        elif problem == "deleted":
            output, = await s.files_db.list_user(s.owner.storage_namespace)
            assert await s.files_db.request_file_deletion(
                output["file_id"], user=s.owner.storage_namespace, requested_at="2026-12-19T00:00:00+00:00",
            )

    s.on_chat = during_review
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    expected_state = "paused" if problem in {"inspection", "unrequested"} else "failed"
    assert saved["status"] == expected_state and not saved["result"] and not s.responses, saved
    assert saved["steps"][1]["status"] == "completed"
    expected = {"changed": "Project changed", "quota": "Free space", "deleted": "unavailable",
                "mismatch": "contents differ", "inspection": "inspection is unfinished", "unrequested": "ZIP"}
    assert expected[problem] in saved["error"]
    assert len(saved.get("outputs", [])) == int(problem in {"deleted", "mismatch"})
    assert not [e for e in await _activity(s, saved) if e["stage"] == "review"
                and e["tool"] == "create_file" and e["state"] == "completed"]


async def test_coding_export_recovery_uses_requested_name_over_model_claim_and_wrong_download(file_state):
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library")
    task = await s.store.agents.create(
        user_id=s.owner.user_id, objective="Build the library and export as release.zip.",
        project_id=project.project_id, coding_workspace=True, request_id="named-export",
    )
    s.responses.extend([
        _answer("Build the library."), _save_module(1),
        _coding_call("create_file", format="zip", filename="draft.zip", workspace_revision=1),
        _answer("Saved a draft."), _answer("Create final.zip instead."), _coding_status("zip_missing"),
    ])
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and not s.responses, saved
    assert {item["filename"] for item in saved["outputs"]} == {"draft.zip", "release.zip"}
    assert "ZIP saved" in saved["result"] and "workspace revision 1" in saved["result"]


async def test_coding_failed_first_export_can_download_directly_then_retry_review(file_state):
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library")
    task = await s.store.agents.create(
        user_id=s.owner.user_id, objective="Save the module and provide a downloadable ZIP.",
        project_id=project.project_id, coding_workspace=True, request_id="download-after-failure",
    )
    s.app.state.cfg.raw["kb"]["max_user_bytes"] = 1
    s.responses.extend([
        _answer("Save and package the library."), _save_module(1), _answer("Saved the module."),
        _answer("Review complete."), _coding_status("zip_missing"),
    ])
    agents = s.store.agents
    assert await AgentRuntime(agents, s.executor).run_once()
    failed = await agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert failed["status"] == "failed" and "Free space" in failed["error"] and not failed.get("outputs")
    calls = len(s.provider_requests)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        direct = await client.get(f"/api/agents/{task['id']}/workspace.zip", params={"expected_revision": failed["revision"]})
        assert direct.status_code == 200 and json.loads(read_code_snapshot(direct.content))["files"] == [
            {"path": "module.py", "content": "VERSION = 1\n"},
        ]
        assert await agents.get(user_id=s.owner.user_id, task_id=task["id"]) == failed
        assert len(s.provider_requests) == calls and not await s.files_db.list_user(s.owner.storage_namespace)
        s.app.state.cfg.raw["kb"]["max_user_bytes"] = 1_000_000
        await agents.control(user_id=s.owner.user_id, task_id=task["id"], action="rerun", expected_revision=failed["revision"])
        s.responses.extend([_answer("Inspected the saved module."), _coding_status("zip_missing")])
        assert await AgentRuntime(agents, s.executor).run_once()
        completed = await agents.get(user_id=s.owner.user_id, task_id=task["id"])
        assert completed["status"] == "completed" and completed["steps"][:2] == failed["steps"][:2]
        output, = completed["outputs"]
        assert output["filename"] == "workspace.zip" and output["current"] and output["workspace_revision"] == 1
        assert (await client.get(output["download_url"])).content == direct.content


async def test_read_only_coding_report_cannot_finish_an_unfulfilled_export(file_state):
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library")
    task = await s.store.agents.create(
        user_id=s.owner.user_id, objective="Export the saved library as library.zip.",
        project_id=project.project_id, coding_workspace=True, request_id="missing-library",
    )
    s.responses.extend([
        _answer("Export the library."),
        _coding_call(action="list"), _answer("I did not save an archive."), _coding_status("zip_missing"),
        _coding_call(action="list"), _answer("I saved library.zip."), _coding_status("zip_missing"),
    ])
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "paused" and "ZIP" in saved["error"]
    assert not saved["result"] and not saved.get("outputs") and not saved["steps"][2]["result"]
    assert len(saved["steps"][1]["work_checkpoints"]) == 1
    assert json.loads(_content_requests(s)[-1]["messages"][-1]["content"])["saved_downloads"] == []


async def test_coding_review_with_missing_edits_keeps_work_and_stops(file_state):
    s = file_state
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library")
    task = await s.store.agents.create(
        user_id=s.owner.user_id, objective="Save a module and its tests, then export the package.",
        project_id=project.project_id, coding_workspace=True, request_id="partial-library",
    )
    s.responses.extend([
        _answer("Save both files."),
        _coding_call(action="apply", expected_revision=0, changes=[{"path": "demo.py", "content": "VERSION = 2\n"}]),
        _coding_call("create_file", format="zip", filename="demo.zip", workspace_revision=1),
        _answer("Saved demo.py and exported it."),
        _answer("I read the module. The tests are missing."), _coding_status("edits_missing"),
    ])
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "paused" and "changes are unfinished" in saved["error"]
    assert saved["outputs"][0]["current"] and saved["steps"][1]["status"] == "completed"
    assert not saved["result"] and not saved["steps"][2]["result"]


async def test_coding_progress_check_cannot_dispatch_tools_or_accept_bad_decisions(state):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    task = await _step(state, "review", coding_workspace=True, project_id=project.project_id)
    state.responses.extend([_answer("Incomplete."), _coding_call(action="list")])
    with pytest.raises(AgentDispatchStoppedError, match="could not confirm"):
        await state.executor(task, "review")
    assert not _content_requests(state)[-1].get("tools")
    assert not [event for event in await _activity(state, task) if event["kind"] == "tool"]


async def test_coding_status_cutoff_is_distinct_from_work_and_cannot_confirm_success(state):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    task = await _step(state, "research", project_id=project.project_id, coding_workspace=True)
    state.responses.extend([_answer("Read the files."), {**_coding_status(), "done_reason": "length"}])
    with pytest.raises(AgentDispatchStoppedError, match="coding completion check reached its output limit"):
        await state.executor(task, "research")
    assert len(_content_requests(state)) == 2


async def test_coding_check_spends_an_operation_and_never_renews_exhausted_work(state):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    task = await _step(state, "research", project_id=project.project_id, coding_workspace=True, max_operations=3)
    state.responses.extend([_answer("I only read the source."), _coding_status("edits_missing")])
    with pytest.raises(AgentTaskError, match="operation allowance"):
        await state.executor(task, "research")
    assert len(_content_requests(state)) == 1
    assert not state.app.state.gate.pressure_snapshot()["in_use"]
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]


def _save_module(revision):
    return _coding_call(action="apply", expected_revision=revision - 1,
                        changes=[{"path": "module.py", "content": f"VERSION = {revision}\n"}])


def _frame(body):
    return (json.dumps(body) + "\n").encode()


@pytest.mark.parametrize("step_id", ["research", "review"])
async def test_agent_stream_refreshes_stall_timer_during_ordinary_work_and_review(state, step_id, caplog):
    task = await _step(state, step_id)

    class Frames(httpx.AsyncByteStream):
        async def __aiter__(self):
            before = deadline.when()
            yield _frame({"done": False, "message": {"content": ""}})
            assert deadline.when() == before
            yield _frame({"done": False, "message": {"thinking": "PRIVATE_THOUGHT"}})
            assert deadline.when() > before
            yield _frame({"done": False, "message": {"content": "Long "}})
            yield _frame(_answer("answer."))

    state.responses.append(httpx.Response(200, stream=Frames()))
    async with asyncio.timeout(10) as deadline:
        task["_step_timer"] = AgentStepTimer(deadline, 10)
        assert await state.executor(task, step_id) == "Long answer."
    calls = _content_requests(state)
    assert len(calls) == 1 and calls[0]["stream"]
    assert "PRIVATE_THOUGHT" not in caplog.text + json.dumps(calls)
    assert not state.app.state.gate.pressure_snapshot()["in_use"]
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]


@pytest.mark.parametrize("ending", [b"", b"BAD_STREAM_LINE\n" + _frame(_answer(""))], ids=["eof", "malformed"])
async def test_invalid_ordinary_stream_never_retries_or_dispatches_buffered_tools(state, ending):
    task = await _step(state, "research")
    first = _frame({"done": False, "message": _search()["message"]})
    state.responses.append(httpx.Response(200, content=first + ending))
    with pytest.raises(OllamaError):
        await state.executor(task, "research")
    assert len(_content_requests(state)) == 1 and not state.tool_requests
    assert not state.app.state.gate.pressure_snapshot()["in_use"]
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]


@pytest.mark.parametrize("stage", ["research", "review"])
@pytest.mark.parametrize("private", [False, True])
@pytest.mark.parametrize("rounds", [1, 6])
async def test_ordinary_cutoff_retries_one_turn_without_replaying_tools(file_state, stage, private, rounds):
    s = file_state
    s.app.state.cfg.raw["agent_tasks"]["max_tool_rounds"] = rounds
    if private:
        s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Notes", private_required=private)
    task = await _step(s, stage, project_id=project.project_id, objective="Save one file of task notes.")
    partial = _frame({"done": False, "message": _file_call(content="DISCARDED_DRAFT")["message"]})
    cutoff = _frame(_answer("", done_reason="length", prompt_eval_count=12000, eval_count=128))
    s.responses.extend([_file_call(), httpx.Response(200, content=partial + cutoff), _answer("Notes saved.")])
    assert await s.executor(task, stage) == "Notes saved."
    first, interrupted, retry = _content_requests(s)
    assert first["tools"] and retry.get("tools")
    assert retry.get("tools") == interrupted.get("tools")
    assert retry["messages"][1:] == interrupted["messages"][1:]
    assert "DISCARDED_DRAFT" not in json.dumps(retry)
    assert "think" not in interrupted and retry["think"] is False
    assert retry["options"] == interrupted["options"]
    instructions = retry["messages"][0]["content"].split("\n\n", 1)[0]
    assert "workspace_revision" not in instructions
    assert ("work_checkpoint" in instructions) == (stage == "research")
    assert len(await s.files_db.list_user(s.owner.storage_namespace)) == 1
    events = await _activity(s, task)
    assert [row["tool"] for row in events if row["kind"] == "tool"] == ["create_file"]
    models = [row for row in events if row["kind"] == "model"]
    assert [row["state"] for row in models] == ["completed", "failed", "completed"]
    assert models[1]["input_tokens"] == 12000 and models[1]["output_tokens"] == 128
    for workload, inflight, gpu in s.model_admissions:
        assert workload == "background" and inflight[s.owner.storage_namespace] == gpu["in_use"] == 1
    assert not s.app.state.inflight.pressure_snapshot()["in_use"]
    assert not s.app.state.gate.pressure_snapshot()["in_use"]
    assert not s.tool_requests and not s.responses


@pytest.mark.parametrize("stage", ["research", "review"])
@pytest.mark.parametrize("failure", ["empty", "oversized"])
async def test_ordinary_unusable_report_retries_only_the_reply_after_a_tool(state, stage, failure):
    task = await _step(state, stage)
    discarded = (
        _answer(message={"content": "", "thinking": "DISCARDED_DRAFT"})
        if failure == "empty" else _answer("DISCARDED_DRAFT" + "é" * 30000)
    )
    state.responses.extend([
        _calculate_call(expression="7*3"), discarded, _answer("The answer is 21."),
    ])
    assert await state.executor(task, stage) == "The answer is 21."
    _, interrupted, retry = _content_requests(state)
    assert retry["think"] is False and retry["tools"] == interrupted["tools"]
    assert retry["messages"][1:] == interrupted["messages"][1:]
    assert "DISCARDED_DRAFT" not in json.dumps(retry)
    result, = [row for row in retry["messages"] if row["role"] == "tool"]
    assert json.loads(result["content"])["result"] == "21"
    events = await _activity(state, task)
    assert [row["tool"] for row in events if row["kind"] == "tool"] == ["calculate"]
    states = [row["state"] for row in events if row["kind"] == "model"]
    assert states == ["completed", "failed", "completed"]
    assert not state.responses


async def test_ordinary_work_yields_both_slots_to_waiting_chat_before_retry(state):
    state.app.state.inflight = UserInflightRegistry(max_inflight_per_user=1)
    task = await _step(state, "research")
    state.responses.extend([_answer("Partial.", done_reason="length"), _answer("Recovered.")])
    started, waiting = asyncio.Event(), asyncio.Event()

    async def hold_first_reply():
        started.set()
        await waiting.wait()

    state.on_chat = hold_first_reply
    owner = state.owner.storage_namespace
    gate, inflight = state.app.state.gate, state.app.state.inflight
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        work = group.create_task(state.executor(task, "research"))
        await started.wait()
        waiting.set()
        async with inflight.slot(owner), gate.acquire(_MODEL, location="local", user_id=owner):
            assert len(state.model_admissions) == 1 and not work.done()
    assert work.result() == "Recovered." and len(state.model_admissions) == 2
    assert not gate.pressure_snapshot()["in_use"] and not inflight.pressure_snapshot()["in_use"]


async def test_ordinary_review_cutoff_compacts_transport_copy_only(state):
    task = await state.store.agents.create(
        user_id=state.owner.user_id, objective="Review the entire list.", request_id="compact-retry",
    )
    report = "First. " + "middle. " * 7000 + "Last."
    state.responses.extend([
        _answer("Check the list."), _answer(report), _answer("Partial.", done_reason="length"),
        _answer("I could not verify the omitted section."),
    ])
    assert await AgentRuntime(state.store.agents, state.executor).run_once()
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and saved["attempts"] == 1
    assert saved["steps"][1]["result"] == report
    _, _, interrupted, retry = _content_requests(state)
    assert _task_context(interrupted)["saved_work"]["research"] == report
    compact = _task_context(retry)["saved_work"]["research"]
    assert compact.startswith("First.") and compact.endswith("Last.") and "shortened" in compact
    assert len(compact) < 6500 and "Partial." not in json.dumps(retry)
    assert "remaining gaps" in retry["messages"][0]["content"]
    assert _task_context(retry)["objective"] == task["objective"]


@pytest.mark.parametrize("unusable", ["", "x" * 60001], ids=["empty", "oversize"])
async def test_coding_stream_refreshes_stall_timer_and_retries_only_the_report(state, unusable, caplog):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    task = await _step(state, "research", project_id=project.project_id, coding_workspace=True)
    owner = {"user_id": state.owner.user_id, "project_id": project.project_id}

    class Frames(httpx.AsyncByteStream):
        async def __aiter__(self):
            before = deadline.when()
            yield _frame({"done": False, "message": {"content": ""}})
            assert deadline.when() == before
            yield _frame({"done": False, "message": {"thinking": "PRIVATE_THOUGHT"}})
            assert deadline.when() > before
            yield _frame({"done": False, "message": _save_module(1)["message"]})
            with state.store._lock:
                assert state.store.coding_workspaces.snapshot_locked(**owner)["revision"] == 0
            yield _frame(_answer(""))

    state.responses.extend([
        httpx.Response(200, stream=Frames()), _answer(unusable),
        httpx.Response(200, content=_frame({"done": False, "message": {"content": "Version "}})
                       + _frame(_answer("saved."))),
    ])
    async with asyncio.timeout(10) as deadline:
        task["_step_timer"] = AgentStepTimer(deadline, 10)
        assert await state.executor(task, "research") == "Version saved."
    with state.store._lock:
        assert state.store.coding_workspaces.snapshot_locked(**owner)["revision"] == 1
    calls = _content_requests(state)
    assert len(calls) == 3 and all(call["stream"] for call in calls)
    assert calls[-1]["think"] is False and calls[-1]["messages"][-1]["role"] == "tool"
    assert "PRIVATE_THOUGHT" not in caplog.text + json.dumps(calls)
    assert not state.app.state.gate.pressure_snapshot()["in_use"]


@pytest.mark.parametrize("ending", [
    b"", b"BAD_STREAM_LINE\n" + _frame(_answer("")),
    _frame(_answer("", eval_count=None)),
    _frame(_answer("", done_reason="error")),
    _frame(_answer("", message={"tool_calls": [{"function": {"name": "coding_workspace", "arguments": "{"}}]})),
], ids=["eof", "malformed", "unmetered", "error", "broken-second-call"])
async def test_invalid_coding_stream_never_dispatches_buffered_calls(state, ending, caplog):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    task = await _step(state, "research", project_id=project.project_id, coding_workspace=True)
    first = _frame({"done": False, "message": _save_module(1)["message"]})
    state.responses.append(httpx.Response(200, content=first + ending))
    with pytest.raises(OllamaError):
        await state.executor(task, "research")
    with state.store._lock:
        snapshot = state.store.coding_workspaces.snapshot_locked(user_id=state.owner.user_id,
                                                                  project_id=project.project_id)
    assert snapshot["revision"] == 0 and not snapshot["files"]
    assert "BAD_STREAM_LINE" not in caplog.text
    assert not state.app.state.gate.pressure_snapshot()["in_use"]
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]


async def _coding_export_task(s, *, private=False):
    if private:
        s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library", private_required=private)
    task = await s.store.agents.create(
        user_id=s.owner.user_id, objective="Save the library, correct it in Review and supply a ZIP.",
        project_id=project.project_id, coding_workspace=True, request_id="review-package",
    )
    s.responses.extend([
        _answer("Build the library and check the contents."),
        _save_module(1), _coding_call("create_file", format="zip", filename="library.zip", workspace_revision=1),
    ])
    return task


async def test_live_dispatcher_hands_gpu_to_chat_then_finishes_both_owners_agents(state, monkeypatch):
    other = await state.store.resolve_external_identity(
        provider="test", subject="bob", email="bob@example.com", display_name="Bob",
        role="user", auth_method="test",
    )
    gate, inflight = state.app.state.gate, state.app.state.inflight
    started, queued, chat_queued, finished = (asyncio.Event() for _ in range(4))
    agents = state.store.agents
    acquire, complete = gate.acquire, agents.complete
    completed = set()

    @asynccontextmanager
    async def observe_queue(*args, **kwargs):
        if current_local_workload() == "interactive":
            chat_queued.set()
        elif kwargs["user_id"] == other.storage_namespace:
            queued.set()
        async with acquire(*args, **kwargs):
            yield

    async def observe_completion(**kwargs):
        saved = await complete(**kwargs)
        completed.add(saved["id"])
        if len(completed) == 2:
            finished.set()
        return saved

    async def title():
        if not started.is_set():
            started.set()
            await chat_queued.wait()

    monkeypatch.setattr(gate, "acquire", observe_queue)
    monkeypatch.setattr(agents, "complete", observe_completion)
    state.on_title = title
    first = await agents.create(user_id=state.owner.user_id, objective="Welcome Alice.", request_id="same-request")
    runtime = AgentRuntime(agents, state.executor)
    await runtime.start()
    try:
        async with asyncio.timeout(5):
            await started.wait()
            second = await agents.create(user_id=other.user_id, objective="Welcome Bob.", request_id="same-request")
            runtime.wake()
            await queued.wait()
            # Alice's chat arrived after Bob queued. It gets the next turn,
            # then Bob's title must run before either agent starts planning.
            owner = state.owner.storage_namespace
            async with inflight.slot(owner), gate.acquire(_MODEL, location="local", user_id=owner):
                assert len(state.model_admissions) == 1 and not _content_requests(state)
                assert gate.snapshot().get(other.storage_namespace) == 1
                assert gate.pressure_snapshot()["in_use"] == 1
            await finished.wait()
        assert completed == {first["id"], second["id"]}
        first_two = _content_requests(state, include_titles=True)[:2]
        assert [req["messages"][-1]["content"] for req in first_two] == ["Welcome Alice.", "Welcome Bob."]
        assert all(gpu["in_use"] == 1 and kind == "background" for kind, _, gpu in state.model_admissions)
    finally:
        await runtime.stop()
    assert not gate.pressure_snapshot()["in_use"]
    assert not inflight.pressure_snapshot()["in_use"]


async def test_coding_waits_for_chat_then_progresses_across_multiple_model_calls(file_state, monkeypatch):
    s = file_state
    s.app.state.cfg.raw["agent_tasks"]["title_timeout_seconds"] = 0.3
    task = await _coding_export_task(s)
    s.responses.extend([_answer("Exported revision 1."), _answer("Reviewed the library."), _coding_status()])

    async def generation():
        # Three Work generations exceed the stall window in aggregate.
        await asyncio.sleep(0.13)

    s.on_chat = generation
    runtime = AgentRuntime(s.store.agents, s.executor, step_timeout_seconds=0.3)
    gate = s.app.state.gate
    queued = asyncio.Event()
    acquire = gate.acquire

    @asynccontextmanager
    async def observe_queue(*args, **kwargs):
        queued.set()
        async with acquire(*args, **kwargs):
            yield

    monkeypatch.setattr(gate, "acquire", observe_queue)
    async with asyncio.timeout(5):
        async with acquire(_MODEL, location="local", user_id="other-owner"):
            running = asyncio.create_task(runtime.run_once())
            await queued.wait()
            await asyncio.sleep(0.35)
            assert not running.done() and not s.model_admissions and gate.pressure_snapshot()["waiting"] == 1
        assert await running
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and not s.responses, saved
    assert saved["title"] == "Public Release Notes Research"
    assert saved["outputs"][0]["filename"] == "library.zip"
    assert not gate.pressure_snapshot()["in_use"]
    assert not s.app.state.inflight.pressure_snapshot()["in_use"]


async def test_stalled_admitted_generation_stops_and_releases_both_slots(state):
    task = await state.store.agents.create(
        user_id=state.owner.user_id, objective="Draft a welcome.", request_id="stalled",
        limits=AgentSettings().task_limits(),
    )
    stopped = asyncio.Event()

    async def stall():
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    state.on_chat = stall
    runtime = AgentRuntime(state.store.agents, state.executor, step_timeout_seconds=0.15)
    assert await asyncio.wait_for(runtime.run_once(), 2)
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert stopped.is_set() and saved["status"] == "paused" and "made no progress" in saved["error"]
    assert not state.app.state.gate.pressure_snapshot()["in_use"]
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]


@pytest.mark.parametrize("private", [False, True])
@pytest.mark.parametrize("last_round", [False, True])
async def test_coding_review_refreshes_zip_even_on_last_round(file_state, private, last_round):
    s = file_state
    task = await _coding_export_task(s, private=private)
    if last_round:
        s.app.state.cfg.raw["agent_tasks"]["max_coding_tool_rounds"] = 3
    s.responses.extend([
        _answer("Saved the first revision."), _coding_call(action="list"), _save_module(2), _save_module(3),
        _answer("Corrected the module."), _coding_status(),
    ])
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and not s.responses, saved
    old, new = saved["outputs"]
    assert not old["current"] and new["current"] and old["filename"] == new["filename"]
    assert (old["workspace_revision"], new["workspace_revision"]) == (1, 3)
    assert old["download_url"] not in saved["result"] and saved["result"].count(new["download_url"]) == 1
    assert "pending_zip" not in json.dumps(saved) and "zip_revisions" not in json.dumps(saved)
    assert "download contains workspace revision 3" in saved["result"]
    assert "Workspace revision 3" in saved["result"]
    assert _task_context(_content_requests(s)[4])["current_output_files"][0]["workspace_revision"] == 1
    final, check = _content_requests(s)[-2:]
    assert final.get("tools")
    assert new["file_id"] not in json.dumps(final)
    assert json.loads(check["messages"][-1]["content"])["saved_downloads"] == ["library.zip"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        detail = await client.get(f"/api/agents/{task['id']}")
        assert detail.json()["outputs"] == [old, new]
        for output, version in [(old, 1), (new, 3)]:
            download = await client.get(output["download_url"])
            assert download.status_code == 200
            assert json.loads(read_code_snapshot(download.content))["files"] == [
                {"path": "module.py", "content": f"VERSION = {version}\n"},
            ]
    creates = [(e["stage"], e["state"]) for e in await _activity(s, saved) if e["tool"] == "create_file"]
    assert creates == [("research", "completed"), ("review", "completed")]
    assert not s.tool_requests


@pytest.mark.parametrize("filename", ["library.zip", "corrected.zip"])
async def test_coding_review_explicit_replacement_needs_no_automatic_export(file_state, filename):
    s = file_state
    task = await _coding_export_task(s)
    s.responses.extend([
        _answer("Saved the first revision."), _save_module(2),
        _coding_call("create_file", format="zip", filename=filename, workspace_revision=2),
        _coding_call(action="apply", expected_revision=2, changes=[{"path": "module.py", "content": "VERSION = 2\n"}]),
        _answer("Saved the updated ZIP."), _coding_status(),
    ])
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and saved["result"].startswith("Saved the updated ZIP."), saved
    old, new = saved["outputs"]
    assert not old["current"] and old["download_url"] not in saved["result"]
    assert new["current"] and new["filename"] == filename and new["download_url"] in saved["result"]
    assert len([e for e in await _activity(s, saved) if e["tool"] == "create_file"]) == 2


async def test_coding_work_edit_refreshes_only_the_last_zip_and_suppresses_its_old_link(file_state):
    s = file_state
    task = await _coding_export_task(s)
    s.responses.extend([
        _coding_call("create_file", format="zip", filename="final.zip", workspace_revision=1),
        _save_module(2), _answer("Updated the source after export."),
    ])

    async def review_prior_output(current, stage):
        if stage == "review":
            earlier = next(item for item in current["outputs"] if item["filename"] == "final.zip")
            assert earlier["current"] is False
            s.responses.extend([_answer(
                f"Inspected revision 1. Earlier file ID `{earlier['file_id']}`. "
                f"[ZIP]({earlier['download_url']}) and `{earlier['download_url']}` "
                f"and https://example.com{earlier['download_url']}. Tests were not run."
            ), _coding_status()])
        return await s.executor(current, stage)

    assert await AgentRuntime(s.store.agents, review_prior_output).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and not s.responses, saved
    original, stale, latest = saved["outputs"]
    assert not original["current"] and original["filename"] == "library.zip"
    assert original["download_url"] not in saved["result"]
    assert stale["filename"] == latest["filename"] == "final.zip"
    assert stale["file_id"] not in saved["result"] and saved["result"].count(latest["download_url"]) == 1
    assert "Inspected revision 1" in saved["result"] and "Tests were not run." in saved["result"]
    assert "Workspace revision 2" in saved["result"]
    context = _task_context(_content_requests(s)[-2])
    assert context["pending_workspace_zip"] == "final.zip"
    assert context["pending_workspace_revision"] == 2
    assert context["current_output_files"] == []


async def test_coding_refresh_never_republishes_an_export_deleted_during_review(file_state):
    s = file_state
    task = await _coding_export_task(s)
    s.responses.extend([_answer("Exported revision one."), _save_module(2), _answer("Updated the module.")])

    async def delete_export(current, stage):
        if stage == "review":
            assert await s.files_db.request_file_deletion(
                current["outputs"][0]["file_id"], user=s.owner.storage_namespace,
                requested_at="2026-12-18T00:00:00+00:00",
            )
        return await s.executor(current, stage)

    assert await AgentRuntime(s.store.agents, delete_export).run_once()
    failed = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert failed["status"] == "failed" and "ZIP could not be updated" in failed["error"], failed
    previous, = failed["outputs"]
    assert previous["current"] is False and failed["result"] == ""
    assert (await s.files_db.get_upload(previous["file_id"]))["status"] == "deleting"
    assert s.files_db._conn.execute("SELECT COUNT(*) FROM uploads").fetchone()[0] == 1


async def test_coding_zip_refresh_quota_failure_retains_pending_edit_for_review_retry(file_state):
    s = file_state
    task = await _coding_export_task(s)
    agents = s.store.agents
    s.responses.extend([_answer("Saved revision one."), _save_module(2), _answer("Review complete.")])

    async def restrict_storage(current, stage):
        if stage == "review":
            s.app.state.cfg.raw["kb"]["max_user_bytes"] = 1
        return await s.executor(current, stage)

    assert await AgentRuntime(agents, restrict_storage).run_once()
    failed = await agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert failed["status"] == "failed" and "ZIP could not be updated" in failed["error"], failed
    assert not failed["outputs"][0]["current"] and "pending_zip" not in json.dumps(failed)
    assert any(e["tool"] == "create_file" and e["state"] == "failed" for e in await _activity(s, failed))
    assert not failed["result"] and len(await s.files_db.list_user(s.owner.storage_namespace)) == 1
    await agents.control(user_id=s.owner.user_id, task_id=task["id"], action="rerun", expected_revision=failed["revision"])
    s.app.state.cfg.raw["kb"]["max_user_bytes"] = 1_000_000
    s.responses.extend([_answer("Reviewed the correction."), _coding_status()])
    assert await AgentRuntime(agents, s.executor).run_once()
    saved = await agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and saved["steps"][:2] == failed["steps"][:2], saved
    assert [out["current"] for out in saved["outputs"]] == [False, True]
    assert "workspace revision 2" in saved["result"]


async def test_configured_coding_run_outlives_256_operations_and_reviews_the_export(file_state):
    s = file_state
    config = yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text())
    s.app.state.cfg.raw["agent_tasks"] = config["agent_tasks"]
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library")
    s.responses.append(_answer("Update all ten modules in eleven passes and package the final revision."))
    with s.store._lock, write_transaction(s.store._conn):
        s.store.coding_workspaces.apply_locked(
            user_id=s.owner.user_id, project_id=project.project_id, expected_revision=0,
            changes={f"module_{n}.py": "VERSION = 0\n" for n in range(10)},
        )
    for revision in range(1, 12):
        changes = [{"path": f"module_{n}.py", "content": f"VERSION = {revision}\n"} for n in range(10)]
        s.responses.append(_coding_call(action="list"))
        s.responses.extend(_coding_call(action="read", path=change["path"], revision=revision) for change in changes)
        s.responses.append(_coding_call(action="apply", expected_revision=revision, changes=changes))
    s.responses.extend([
        _coding_call("create_file", format="zip", filename="library.zip", workspace_revision=12),
        _answer("Exported the final revision."), _coding_status(),
        *(_coding_call(action="read", path=change["path"], revision=12) for change in changes),
        _answer("Verified all ten modules."), _coding_status(),
    ])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        started = await client.post("/api/agents", json={
            "objective": "Update all ten modules in eleven passes and export the library.",
            "request_id": "eleven-passes", "project_id": project.project_id, "coding_workspace": True,
        })
        assert started.status_code == 201, started.text
        limits = s.store._conn.execute("SELECT limits_json FROM app_agent_tasks").fetchone()[0]
        assert json.loads(limits)["max_active_seconds"] is None
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
        saved = (await client.get(f"/api/agents/{started.json()['id']}")).json()
        assert saved["status"] == "completed" and saved["attempts"] == 1 and not s.responses, saved
        assert [c["label"] for c in saved["steps"][1]["work_checkpoints"]] == [
            f"Workspace revision {revision}" for revision in range(8, 13)
        ]
        assert s.store._conn.execute("SELECT operations FROM app_agent_tasks").fetchone()[0] > 256
        assert all(e["state"] == "completed" for e in await _activity(s, saved) if e["kind"] == "tool")
        download = await client.get(saved["outputs"][0]["download_url"])
        assert json.loads(read_code_snapshot(download.content))["files"] == changes


@pytest.mark.parametrize("private", [False, True])
async def test_coding_review_renews_progress_on_first_zip_read_after_interruption(file_state, private):
    s = file_state
    if private:
        s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library", private_required=private)
    agents = s.store.agents

    async def interrupt_review(task, stage):
        if stage != "review":
            return await s.executor(task, stage)
        # Simulate a busy first claim. The stage itself is already charged.
        # Leave exactly three operations for the retry's stage, model and ZIP read.
        assert task["limits"]["max_operations"] == 96
        limits = json.loads(s.store._conn.execute("SELECT limits_json FROM app_agent_tasks").fetchone()[0])
        for _ in range(task["operations"] + 1, limits["operation_base"] + 93):
            await agents.reserve_operation(**AgentRuntime._lease(task), step_id=stage)
        raise RuntimeError("Worker interrupted")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        payload = {"objective": "Export the library and check the ZIP.", "request_id": "legacy-coding",
                   "project_id": project.project_id, "coding_workspace": True}
        started = await client.post("/api/agents", json=payload)
        assert started.status_code == 201, started.text
        url = f"/api/agents/{started.json()['id']}"
        s.responses.extend([
            _answer("Write the module and verify the archive."),
            _coding_call(action="apply", expected_revision=0, changes=[{"path": "demo.py", "content": "VERSION = 2\n"}]),
            _coding_call("create_file", format="zip", filename="demo.zip", workspace_revision=1),
            _answer("Saved the module and exported it."),
        ])
        assert await AgentRuntime(agents, interrupt_review).run_once()
        interrupted = (await client.get(url)).json()
        assert interrupted["status"] == "queued" and not s.responses
        output, = interrupted["outputs"]
        before = await client.get(output["download_url"])
        assert before.status_code == 200 and output["current"]
        read = _coding_call("read_output_file", file_id=output["file_id"])
        s.responses.extend([read, _answer("Verified the module in the ZIP."), _coding_status()])
        assert await AgentRuntime(agents, s.executor).run_once()
        saved = (await client.get(url)).json()
        assert saved["status"] == "completed" and saved["attempts"] == 2 and not s.responses, saved
        assert {e["stage"] for e in await _activity(s, saved) if e["attempt"] == 2} == {"review"}
        assert saved["steps"][:2] == interrupted["steps"][:2] and saved["outputs"] == [output]
        assert (await client.get(output["download_url"])).content == before.content
        row = s.store._conn.execute("SELECT limits_json,operations FROM app_agent_tasks").fetchone()
        assert json.loads(row["limits_json"])["max_operations"] == 96
        assert row["operations"] > 96
        assert s.store._conn.execute("SELECT COUNT(*) FROM app_agent_operations").fetchone()[0] == row["operations"]


async def test_coding_work_without_checkpoints_stops_if_unfinished(state):
    state.app.state.cfg.raw["agent_tasks"]["max_work_checkpoints"] = 0
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    task = await _step(state, "research", project_id=project.project_id, coding_workspace=True,
                       objective="Inspect all library files.")
    state.responses.extend([_coding_call(action="list"), _answer("I have not read the files yet."),
                            _coding_status("inspection_incomplete")])
    with pytest.raises(AgentDispatchStoppedError, match="inspection is unfinished"):
        await state.executor(task, "research")
    assert not state.responses


@pytest.mark.parametrize("private", [False, True])
async def test_coding_agents_share_only_their_explicit_projects_saved_source_tree(file_state, private):
    s = file_state
    if private:
        s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Time-loop game", private_required=private)
    runtime = AgentRuntime(s.store.agents, s.executor)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        payload = {"objective": "Save a game engine and its browser screen.", "request_id": "coding-1",
                   "coding_workspace": True}
        missing = await client.post("/api/agents", json=payload)
        assert missing.status_code == 422
        payload["project_id"] = project.project_id
        started = await client.post("/api/agents", json=payload)
        assert started.status_code == 201, started.text
        first = started.json()
        assert first["coding_workspace"] is True
        collision = await client.post("/api/agents", json={**payload, "coding_workspace": False})
        assert collision.status_code == 409
        s.responses.extend([
            _answer("Save a first source milestone."),
            _coding_call(action="apply", expected_revision=0, changes=[
                {"path": "src/engine.py", "content": "LOOP_TURNS = 6\n"},
                {"path": "web/index.html", "content": "<title>Time-loop station</title>\n"},
            ]),
            _answer("Saved the first milestone."),
            _coding_call(action="read", path="src/engine.py", revision=1),
            _answer("Read the engine at revision one."), _coding_status(),
        ])
        assert await runtime.run_once()
        current = (await client.get(f"/api/agents/{first['id']}")).json()
        assert current["status"] == "completed", current
        history = (await client.get(f"/api/agents/{first['id']}/events")).json()["items"]
        assert {(event["stage"], event["state"]) for event in history if event["tool"] == "coding_workspace"} == {
            ("research", "completed"), ("review", "completed"),
        }

        second = await client.post("/api/agents", json={**payload, "request_id": "coding-2",
                                                       "objective": "Refine the saved game engine."})
        assert second.status_code == 201, second.text
        s.responses.extend([
            _answer("Continue the existing source tree."),
            _coding_call(action="list"),
            _coding_call(action="apply", expected_revision=0, changes=[
                {"path": "src/engine.py", "content": "STALE REPLACEMENT"},
            ]),
            _coding_call(action="apply", expected_revision=1, changes=[
                {"path": "web/game.js", "content": "const loopLength = 6;\n"},
            ]),
            _answer("Saved the second milestone."),
            _answer("Reviewed the source milestone."), _coding_status(),
        ])
        assert await runtime.run_once()
        latest = (await client.get(f"/api/agents/{second.json()['id']}")).json()
        assert latest["status"] == "completed", latest

    with s.store._lock:
        saved = s.store.coding_workspaces.snapshot_locked(user_id=s.owner.user_id, project_id=project.project_id)
    assert saved["revision"] == 2
    assert saved["files"]["src/engine.py"] == "LOOP_TURNS = 6\n"
    assert saved["files"]["web/game.js"] == "const loopLength = 6;\n"
    assert not s.tool_requests and "coding_workspace" not in s.tools.by_name


@pytest.mark.parametrize("private", [False, True])
@pytest.mark.parametrize("stage", ["research", "review"])
async def test_coding_retries_only_the_truncated_call_and_exports_saved_source(file_state, private, stage):
    s = file_state
    s.app.state.cfg.raw["agent_tasks"] = {"max_coding_tokens_per_call": 16384}
    if private:
        s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library", private_required=private)
    task = await s.store.agents.create(
        user_id=s.owner.user_id, objective="Save the library and export the current revision as demo.zip.",
        project_id=project.project_id, coding_workspace=True, request_id="export-recovery",
    )
    source = [{"path": "src/lib.py", "content": "VERSION = 1\n"}]
    partial = _coding_call(action="apply", expected_revision=1, changes=[
        {"path": "src/lib.py", "content": "DISCARDED_EDIT"},
    ])
    s.responses.extend([
        _answer("Save and review the library."),
        _coding_call(action="apply", expected_revision=0, changes=source),
        *([_answer("Saved the source.")] if stage == "review" else []),
        _coding_call(action="list"),
        {**partial, "done_reason": "length", "prompt_eval_count": 11447, "eval_count": 16384},
        _coding_call("create_file", format="zip", filename="demo.zip", workspace_revision=1),
        _answer("Exported the saved revision."),
        *([_answer("Reviewed the source.")] if stage == "research" else []),
        _coding_status(),
    ])
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and saved["attempts"] == 1, saved
    output, = saved["outputs"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        download = await client.get(output["download_url"])
        assert download.status_code == 200
        assert json.loads(read_code_snapshot(download.content))["files"] == source

    calls = _content_requests(s)
    check = calls[-1]
    label = "Work" if stage == "research" else "Review"
    stage_calls = [call for call in calls[:-1] if _task_context(call)["current_stage"] == label]
    interrupted, retry, final = stage_calls[-3:]
    assert not check.get("tools") and check["think"] is False
    assert interrupted["options"]["num_predict"] == retry["options"]["num_predict"] == 16384
    assert "think" not in interrupted and retry["think"] is final["think"] is False
    assert interrupted["messages"][-1]["role"] == "tool"
    assert f"previous {label} reply" in retry["messages"][0]["content"]
    assert retry["messages"][1:] == interrupted["messages"][1:]
    assert "DISCARDED_EDIT" not in json.dumps([retry, final, saved])
    spec = next(t["function"] for t in retry["tools"] if t["function"]["name"] == "create_file")
    properties = spec["parameters"]["properties"]
    assert "workspace_revision" in properties and "files" not in properties
    receipt = json.loads(final["messages"][-1]["content"])
    assert receipt["workspace_revision"] == 1 and receipt["file_count"] == 1
    activity = [row for row in await _activity(s, task) if row["stage"] == stage]
    models = [row for row in activity if row["kind"] == "model"]
    states = ["completed", "failed", "completed", "completed"]
    assert [row["state"] for row in models] == (
        ["completed", *states] if stage == "research" else [*states, "completed"]
    )
    failed, = [row for row in models if row["state"] == "failed"]
    assert failed["input_tokens"] == 11447 and failed["output_tokens"] == 16384
    assert [row["tool"] for row in activity if row["kind"] == "tool"] == (
        ["coding_workspace", "coding_workspace", "create_file"] if stage == "research"
        else ["coding_workspace", "create_file"]
    )
    for workload, inflight, gpu in s.model_admissions:
        assert workload == "background" and inflight[s.owner.storage_namespace] == gpu["in_use"] == 1
    assert not s.app.state.gate.pressure_snapshot()["in_use"]
    assert not s.app.state.inflight.pressure_snapshot()["in_use"]
    assert not s.tool_requests and not s.responses


async def test_coding_review_retry_is_once_per_reply_and_resume_preserves_saved_work(state):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    task = await state.store.agents.create(
        user_id=state.owner.user_id, objective="Review the saved source.", request_id="retry-limit",
        project_id=project.project_id, coding_workspace=True,
    )
    state.responses.extend([
        _answer("Plan ready."), _answer("Work ready."), _coding_status(), _coding_call(action="list"),
        _answer("Partial review", done_reason="length"), _answer("Partial retry", done_reason="length"),
    ])
    runtime = AgentRuntime(state.store.agents, state.executor)
    assert await runtime.run_once()
    paused = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert paused["status"] == "paused"
    assert "Review reached the local model's output limit" in paused["error"]
    assert "Resume" in paused["error"]
    assert [step["result"] for step in paused["steps"]] == ["Plan ready.", "Work ready.", ""]
    assert not paused["result"] and len(_content_requests(state)) == 6
    await state.store.agents.control(
        user_id=state.owner.user_id, task_id=task["id"],
        expected_revision=paused["revision"], action="resume",
    )
    state.responses.extend([_answer("Review finished."), _coding_status()])
    assert await runtime.run_once()
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and saved["attempts"] == 2
    assert saved["steps"][:2] == paused["steps"][:2] and saved["result"] == "Review finished."
    calls = [request for request in _content_requests(state) if not request.get("format")]
    assert [_task_context(call)["current_stage"] for call in calls] == ["Plan", "Work"] + ["Review"] * 4
    assert "think" not in calls[-1] and "Partial" not in json.dumps(calls[-1])


@pytest.mark.parametrize("private", [False, True])
async def test_coding_recovers_separate_cutoffs_and_a_rejected_large_export(file_state, private, caplog):
    s = file_state
    config = yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text())
    s.app.state.cfg.raw["agent_tasks"] = config["agent_tasks"]
    if private:
        s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Package", private_required=private)
    task = await s.store.agents.create(
        user_id=s.owner.user_id, objective="Update the library, add the version and export it.",
        project_id=project.project_id, coding_workspace=True, request_id="separate-cutoffs",
    )
    # Both the committed source and the invalid export would normally be
    # replayed as assistant tool arguments, competing with the next reply.
    source = "".join(f"ITEM_{i} = {i}\n" for i in range(2600)) + "NAME = 'Café'\n"
    bad_export = [{"path": "old.py", "content": "INVALID_EXPORT\n" + source}]
    cut = {**_coding_call(action="append", path="lib.py", expected_revision=2, new_text="PARTIAL"),
           "done_reason": "length", "prompt_eval_count": 28498, "eval_count": 4269}
    caplog.set_level("INFO", logger="audrey.agent_files")
    s.responses.extend([
        _answer("Update and export the saved source."),
        _coding_call(action="list"),
        _answer("Truncated draft", done_reason="length"),
        _coding_call(action="apply", expected_revision=0, changes=[{"path": "lib.py", "content": source}]),
        _coding_call(action="replace", expected_revision=1, path="lib.py", old_text="Café", new_text="Tea"),
        _coding_call("create_file", format="zip", filename="lib.zip", files=bad_export),
        cut,
        _coding_call(action="append", expected_revision=2, path="lib.py", new_text="VERSION = 3\n"),
        _coding_call("create_file", format="zip", filename="lib.zip", workspace_revision=3),
        _answer("Saved and exported revision 3."),
        _answer("Source changes saved."), _coding_status(),
    ])
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and saved["attempts"] == 1 and not s.responses, saved
    assert not saved["steps"][1].get("work_checkpoints")
    requests = _content_requests(s)
    calls = [req for req in requests[:-1] if _task_context(req)["current_stage"] == "Work"]
    assert len(calls) == 9
    retry = calls[6]
    assert retry["think"] is False and retry["options"]["num_predict"] == 32768
    assert "PARTIAL" not in json.dumps(requests) and "Truncated draft" not in json.dumps(requests)
    assert "INVALID_EXPORT" not in json.dumps(retry) and "ITEM_2599" not in json.dumps(retry)
    outcomes = [json.loads(m["content"]) for m in retry["messages"] if m["role"] == "tool"]
    assert outcomes[-2]["revision"] == 2 and outcomes[-1]["error"] == "arguments_invalid"
    assert "INVALID_EXPORT" not in caplog.text
    assert ("reason=arguments_invalid" in caplog.text) is not private
    failed = [row for row in await _activity(s, task) if row["kind"] == "model" and row["state"] == "failed"]
    assert len(failed) == 2 and failed[-1]["input_tokens"] == 28498 and failed[-1]["output_tokens"] == 4269
    output, = saved["outputs"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        download = await client.get(output["download_url"])
    assert download.status_code == 200
    assert json.loads(read_code_snapshot(download.content))["files"] == [
        {"path": "lib.py", "content": source.replace("Café", "Tea") + "VERSION = 3\n"},
    ]
    assert not s.app.state.gate.pressure_snapshot()["in_use"]
    assert not s.app.state.inflight.pressure_snapshot()["in_use"]
    assert not s.tool_requests


@pytest.mark.parametrize("private", [False, True])
async def test_coding_work_continues_after_two_limits_only_from_a_committed_revision(file_state, private):
    s = file_state
    if private:
        s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library", private_required=private)
    task = await s.store.agents.create(
        user_id=s.owner.user_id, objective="Save both modules and export them as library.zip.",
        request_id="interrupted-edits", project_id=project.project_id, coding_workspace=True,
    )
    changes = [{"path": "one.py", "content": "ONE = 1\n"}, {"path": "two.py", "content": "TWO = 2\n"}]
    interrupted = _coding_call(action="apply", expected_revision=1, changes=[
        {"path": "one.py", "content": "NEVER_COMMIT"},
    ])
    s.responses.extend([
        _answer("Save two files and export."),
        _coding_call(action="apply", expected_revision=0, changes=changes[:1]),
        _answer("NEVER_CHECKPOINT", done_reason="length"),
        {**interrupted, "done_reason": "length"},
        _coding_call(action="list"),
        _coding_call(action="apply", expected_revision=1, changes=changes[1:]),
        _coding_call("create_file", format="zip", filename="library.zip", workspace_revision=2),
        _answer("Saved both files and exported revision 2."),
        _answer("Both modules saved."), _coding_status(),
    ])
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and saved["attempts"] == 1 and not s.responses, saved
    checkpoint, = saved["steps"][1]["work_checkpoints"]
    assert "revision 1" in checkpoint["summary"]
    first, retry, resumed = _content_requests(s)[2:5]
    assert first.get("tools") and retry["think"] is False
    assert _task_context(resumed)["next_work_step"] == checkpoint["next_step"]
    assert not any(message["role"] == "tool" for message in resumed["messages"])
    assert "NEVER_" not in json.dumps([saved, _content_requests(s)])
    output, = saved["outputs"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        download = await client.get(output["download_url"])
    assert download.status_code == 200
    assert json.loads(read_code_snapshot(download.content))["files"] == changes


@pytest.mark.parametrize("edited,checkpoints", [(False, 3), (True, 0)])
async def test_coding_work_cannot_extend_a_stall_or_exhausted_checkpoint_budget(state, edited, checkpoints):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    task = await state.store.agents.create(
        user_id=state.owner.user_id, objective="Update the source.", project_id=project.project_id,
        coding_workspace=True, request_id="bounded-recovery",
    )
    state.responses.extend([
        _answer("Saved plan."),
        _coding_call(action="apply", expected_revision=0, changes=[{"path": "one.py", "content": "ONE = 1\n"}])
        if edited else _coding_call(action="list"),
        _answer("Truncated", done_reason="length"), _answer("Again", done_reason="length"),
    ])
    runtime = AgentRuntime(state.store.agents, state.executor, max_work_checkpoints=checkpoints)
    assert await runtime.run_once()
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["status"] == "paused" and "Resume" in saved["error"]
    assert "Work reached the local model's output limit" in saved["error"]
    assert saved["steps"][0]["result"] == "Saved plan."
    assert not saved["steps"][1].get("work_checkpoints") and not saved["result"]
    assert len(_content_requests(state)) == 4


@pytest.mark.parametrize("stage", ["research", "review"])
@pytest.mark.parametrize("coding", [False, True])
async def test_retry_requires_another_operation_before_dispatch(state, stage, coding):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    task = await _step(state, stage, project_id=project.project_id, coding_workspace=coding,
                       max_operations=4 if stage == "review" else 3)
    state.responses.append(_answer("Partial output", done_reason="length"))
    with pytest.raises(AgentTaskError, match="operation allowance"):
        await state.executor(task, stage)
    assert len(_content_requests(state)) == 1
    assert not state.app.state.gate.pressure_snapshot()["in_use"]
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]


@pytest.mark.parametrize("stage", ["research", "review"])
@pytest.mark.parametrize("coding", [False, True])
async def test_rechecks_live_access_before_retry(state, stage, coding):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    task = await _step(state, stage, project_id=project.project_id, coding_workspace=coding)
    state.responses.append(_answer("Partial output", done_reason="length"))

    async def revoke_before_retry():
        if _content_requests(state):
            await _revoke(state, task, "model")

    state.on_tags = revoke_before_retry
    with pytest.raises(AgentDispatchStoppedError, match="Local model access is unavailable"):
        await state.executor(task, stage)
    assert len(_content_requests(state)) == 1


async def test_coding_review_retry_keeps_tools_across_checkpoint_boundary(state):
    state.app.state.cfg.raw["agent_tasks"]["max_tool_rounds"] = 1
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    task = await _step(state, "review", project_id=project.project_id, coding_workspace=True)
    state.responses.extend([
        _coding_call(action="list"), _answer("Incomplete report", done_reason="length"), _answer("No files saved."),
        _coding_status(),
    ])
    assert await state.executor(task, "review") == "No files saved."
    first, interrupted, retry, check = _content_requests(state)
    assert first["tools"] and interrupted.get("tools") and retry.get("tools")
    assert not check.get("tools")
    assert retry["think"] is False and retry["messages"][1:] == interrupted["messages"][1:]


async def test_planning_cannot_create_native_outputs(file_state):
    s = file_state
    task = await _step(s, "plan")
    s.responses.append(_file_call())
    with pytest.raises(AgentDispatchStoppedError, match="returned no report text"):
        await s.executor(task, "plan")
    assert not _content_requests(s)[0].get("tools")
    assert not await s.files_db.list_user(s.owner.storage_namespace)
    assert not s.tool_requests


async def test_native_creation_consumes_the_saved_operation_allowance(file_state):
    s = file_state
    task = await _step(s, "research", max_operations=3)
    s.responses.append(_file_call())
    with pytest.raises(AgentTaskError, match="operation allowance"):
        await s.executor(task, "research")
    assert len(_content_requests(s)) == 1
    assert not await s.files_db.list_user(s.owner.storage_namespace)
    assert not s.tool_requests


async def test_calculator_uses_actual_garden_totals_then_saves_and_reviews_owned_download(file_state):
    s = file_state
    s.app.state.cfg.raw["agent_tasks"] = {}
    expression = "8*12.50 + 6*3.25 + 4*7.75 + 2*18.40 + 5*9.60 + 4*6.25"
    task = await s.store.agents.create(
        user_id=s.owner.user_id,
        objective=("Calculate the supply total for 8 at12.50,6 at3.25,4 at7.75,2 at18.40,"
                   "5 at9.60,4 at6.25, then the remainder from472.35. "
                   "Save garden.md with both amounts and check them during Review. Do not browse."),
        request_id="calculator-garden-download",
    )
    observed = []
    output = "# Garden purchasing\n\nTotal: USD 260.30\nRemaining: USD 212.05\n"

    async def respond():
        payload = json.loads(s.provider_requests[-1].content)
        system = payload["messages"][0]["content"]
        if system.startswith("You create concise agent titles."):
            return
        tools = [message for message in payload["messages"] if message["role"] == "tool"]
        if system.startswith(AGENT_PLAN_SYSTEM):
            assert not payload.get("tools")
            s.responses.append(_answer("1. Calculate the total and remainder.\n2. Save the checklist.\n3. Check the amounts."))
        elif system.startswith(AGENT_RESEARCH_SYSTEM):
            if not tools:
                s.responses.append(_calculate_call(expression=expression))
                return
            result = json.loads(tools[-1]["content"])
            if len(tools) == 1:
                assert result["result"] == "260.3" and result["outcome"] == "value"
                observed.append(result["result"])
                s.responses.append(_calculate_call(expression=f"472.35 - {result['result']}"))
            elif len(tools) == 2:
                assert result["result"] == "212.05"
                observed.append(result["result"])
                s.responses.append(_file_call(filename="garden.md", content=output))
            else:
                assert result["file_id"] and result["download_url"]
                s.responses.append(_answer("Saved total260.30 and remainder212.05. " + result["download_url"]))
        else:
            assert system.startswith(AGENT_REVIEW_SYSTEM)
            if not tools:
                s.responses.append(_calculate_call(expression=expression))
            else:
                result = json.loads(tools[-1]["content"])
                assert result["result"] == "260.3"
                observed.append(result["result"])
                s.responses.append(_answer("Supply total: USD260.30. Remaining budget: USD212.05."))

    s.on_chat = respond
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    completed = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert completed["status"] == "completed" and observed == ["260.3", "212.05", "260.3"]
    assert "260.30" in completed["result"] and "212.05" in completed["result"]
    assert len(completed["outputs"]) == 1 and completed["outputs"][0]["current"] is True
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        downloaded = await client.get(completed["outputs"][0]["download_url"])
    assert downloaded.status_code == 200 and downloaded.text == output
    events = [event for event in await _activity(s, task) if event["kind"] == "tool" and event["tool"] == "calculate"]
    assert len(events) == 3 and all(event["state"] == "completed" for event in events)
    assert {event["stage"] for event in events} == {"research", "review"}
    assert expression not in json.dumps(events) and "212.05" not in json.dumps(events)
    assert not s.tool_requests and not s.responses
    assert not s.app.state.inflight.pressure_snapshot()["in_use"]
    assert not s.app.state.gate.pressure_snapshot()["in_use"]


async def test_review_can_calculate_without_file_storage_and_has_no_public_or_personal_tools(state):
    task = await _step(state, "review")
    state.responses.extend([_calculate_call(expression="120*(1-15%)"), _answer("The discounted amount is102.")])
    assert await state.executor(task, "review") == "The discounted amount is102."
    requests = _content_requests(state)
    assert len(requests) == 2
    assert {item["function"]["name"] for item in requests[0]["tools"]} == {"calculate"}
    result = json.loads(requests[1]["messages"][-1]["content"])
    assert result["result"] == "102" and result["outcome"] == "value"
    assert not state.tool_requests


async def test_calculator_failure_is_a_failed_tool_event_and_keeps_the_limitation_explicit(state):
    task = await _step(state, "research")
    state.responses.extend([_calculate_call(expression="1/0"), _answer("Division by zero could not be calculated.")])
    assert await state.executor(task, "research") == "Division by zero could not be calculated."
    result = json.loads(_content_requests(state)[1]["messages"][-1]["content"])
    assert result["error"] == "invalid_calculation" and "result" not in result
    events = [event for event in await _activity(state, task) if event["kind"] == "tool"]
    assert [(event["tool"], event["state"]) for event in events] == [("calculate", "failed")]
    assert not state.tool_requests


async def test_calculator_cannot_bypass_the_saved_operation_allowance(state, monkeypatch):
    from audrey.tools import agent_calculator

    task = await _step(state, "research", max_operations=3)
    state.responses.append(_calculate_call(expression="6*7"))
    monkeypatch.setattr(agent_calculator, "calculate_value",
                        lambda _request: pytest.fail("Exhausted Agent reached calculation"))
    with pytest.raises(AgentTaskError, match="operation allowance"):
        await state.executor(task, "research")
    assert not state.tool_requests


@pytest.mark.parametrize("kind", ["account", "model", "pause", "bots", "digest"])
async def test_native_output_rechecks_live_authority_at_dispatch(file_state, kind):
    s = file_state
    task = await _step(s, "research")
    s.responses.append(_file_call())

    async def revoke():
        if s.show_reads == 3:
            if kind == "digest":
                s.installed[0]["digest"] = "b" * 64
            else:
                await _revoke(s, task, kind)

    # Digest mutation must precede tags parsing; other authority changes can
    # happen during the renderer dispatch's final metadata await.
    if kind == "digest":
        async def change_digest():
            if s.tag_reads == 3:
                s.installed[0]["digest"] = "b" * 64
        s.on_tags = change_digest
    else:
        s.on_show = revoke
    with pytest.raises((AgentDispatchStoppedError, AgentTaskError)):
        await s.executor(task, "research")
    assert len(_content_requests(s)) == 1
    assert not await s.files_db.list_user(s.owner.storage_namespace)
    assert not s.tool_requests


@pytest.mark.parametrize(
    ("step_id", "tool_name"),
    [
        ("research", "memory_recall"),
        ("review", "memory_recall"),
        ("review", "get_file_text"),
        ("review", "web_search"),
        ("review", "web_fetch"),
    ],
)
async def test_native_output_capability_does_not_grant_other_tools(file_state, step_id, tool_name):
    s = file_state
    task = await _step(s, step_id)
    s.responses.append(_search(tool_name))
    with pytest.raises(AgentDispatchStoppedError, match="tool is unavailable"):
        await s.executor(task, step_id)
    assert not await s.files_db.list_user(s.owner.storage_namespace)
    assert not s.tool_requests


async def test_native_output_callbacks_expire_with_the_work_scope(file_state):
    from audrey.agent_files import agent_file_handler

    s = file_state
    task = await _step(s, "research")
    release = asyncio.Event()
    captured = {}
    arguments = {"filename": "late.md", "format": "md", "content": "Too late."}

    async def later():
        await release.wait()
        return await captured["handler"](arguments)

    async def runner(*_args, **_kwargs):
        captured["handler"] = agent_file_handler(user_id=s.owner.storage_namespace)
        captured["child"] = asyncio.create_task(later())
        return ReactResult(content="Work finished without creating a file.", tool_rounds=0, done_reason="stop")

    executor = ResearchAgentExecutor(s.app, client_factory=s.executor.client_factory, react_runner=runner)
    assert await executor(task, "research") == "Work finished without creating a file."
    release.set()
    with pytest.raises(AgentDispatchStoppedError, match="attempt has stopped"):
        await captured["child"]
    with pytest.raises(AgentDispatchStoppedError, match="attempt has stopped"):
        await captured["handler"](arguments)
    assert not await s.files_db.list_user(s.owner.storage_namespace)
    assert not s.tool_requests


async def test_every_provider_and_tool_dispatch_consumes_the_saved_operation_budget(state):
    task = await _step(state, "research", max_operations=3)
    state.responses.append(_search())
    with pytest.raises(AgentTaskError):
        await state.executor(task, "research")
    assert len(_content_requests(state)) == 1
    assert not state.tool_requests


async def test_missing_provider_usage_stops_the_step(state):
    task = await _step(state)
    state.responses.append({"done": True, "message": {"content": "Unaccounted answer"}})
    with pytest.raises(GenerationUsageError, match="generation_usage_unavailable"):
        await state.executor(task, "plan")
    assert len(_content_requests(state)) == 1


@pytest.mark.parametrize("step_id", ["plan", "research", "review"])
@pytest.mark.parametrize(
    "content,reason,detail",
    [
        ("partial", "length", "reached the local model's output limit"),
        ("", "stop", "returned no report text"),
        ("   ", "stop", "returned no report text"),
        (42, "stop", "returned invalid report text"),
    ],
)
async def test_truncated_or_empty_outputs_identify_the_actual_stage(
    state, step_id, content, reason, detail
):
    task = await _step(state, step_id)
    cause = "length" if reason == "length" else "empty" if isinstance(content, str) else "invalid"
    discarded = agent_discarded_replies.labels(reason=cause, stage=step_id)
    before = discarded._value.get()
    retryable = cause in {"length", "empty"} and step_id != "plan"
    attempts = 2 if retryable else 1
    state.responses.extend(_answer(content, done_reason=reason) for _ in range(attempts))
    label = "Work" if step_id == "research" else step_id.capitalize()
    expected = AgentStalledError if retryable else AgentDispatchStoppedError
    with pytest.raises(expected, match=f"{label} {detail}") as exc:
        await state.executor(task, step_id)
    assert ("Resume" in str(exc.value)) == retryable
    assert discarded._value.get() == before + attempts
    assert len(_content_requests(state)) == attempts
    assert not state.tool_requests


@pytest.mark.parametrize("step_id", ["plan", "research", "review"])
async def test_reasoning_only_output_has_a_specific_error_and_safe_diagnostics(
    state, step_id, caplog
):
    task = await _step(state, step_id)
    attempts = 1 if step_id == "plan" else 2
    state.responses.extend(
        _answer("", message={"content": "", "thinking": "Secret reasoning"}) for _ in range(attempts)
    )
    with caplog.at_level("INFO", logger="audrey.agent_executor"):
        with pytest.raises(
            AgentDispatchStoppedError if step_id == "plan" else AgentStalledError,
            match="returned no report text after reasoning",
        ):
            await state.executor(task, step_id)
    assert len(_content_requests(state)) == attempts
    assert f"task={task['id']} step={step_id} call=1 stop=stop" in caplog.text
    assert "output_tokens=7 content_chars=0 thinking_chars=16 tool_calls=0" in caplog.text
    assert "Secret reasoning" not in caplog.text and task["objective"] not in caplog.text


async def test_truncated_tool_call_does_not_dispatch_partial_arguments(state):
    task = await _step(state, "research")
    state.responses.extend({**_search(), "done_reason": "length"} for _ in range(2))
    with pytest.raises(
        AgentStalledError, match="Work reached the local model's output limit"
    ):
        await state.executor(task, "research")
    assert not state.tool_requests


async def test_diagnostics_do_not_log_report_or_untrusted_stop_reason(state, caplog):
    task = await _step(state)
    state.responses.append(_answer("Private report body", done_reason="\nUntrusted stop data"))
    with caplog.at_level("INFO", logger="audrey.agent_executor"):
        assert await state.executor(task, "plan") == "Private report body"
    assert "stop=unknown" in caplog.text
    assert "content_chars=19" in caplog.text
    assert "Private report body" not in caplog.text and "Untrusted stop data" not in caplog.text


async def test_larger_research_limit_resumes_the_same_agent_with_its_saved_plan_and_usage(state):
    state.app.state.cfg.raw["agent_tasks"] = {"max_tokens_per_call": 2048}
    task = await state.store.agents.create(
        user_id=state.owner.user_id, objective="Research a timeline.", request_id="truncated"
    )
    state.responses.extend([
        _answer("Saved work plan"), _answer("Partial report", done_reason="length"),
        _answer("Partial retry", done_reason="length"),
    ])
    runtime = AgentRuntime(state.store.agents, state.executor)
    assert await runtime.run_once()
    paused = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert paused["status"] == "paused" and paused["attempts"] == 1
    assert paused["steps"][0]["result"] == "Saved work plan"
    assert paused["steps"][1]["result"] == "" and paused["result"] == ""
    assert paused["error"].startswith("Work reached the local model's output limit")
    assert "Resume" in paused["error"]
    assert not await runtime.run_once()
    paused_usage = dict(
        state.store._conn.execute(
            "SELECT attempts,operations,active_seconds FROM app_agent_tasks WHERE task_id=?",
            (task["id"],),
        ).fetchone()
    )
    assert paused_usage["operations"] == 6
    receipt_ids = {
        row[0]
        for row in state.store._conn.execute(
            "SELECT operation_id FROM app_agent_operations WHERE task_id=?", (task["id"],)
        ).fetchall()
    }

    state.app.state.cfg.raw["agent_tasks"]["max_tokens_per_call"] = 8192
    queued = await state.store.agents.control(
        user_id=state.owner.user_id,
        task_id=task["id"],
        expected_revision=paused["revision"],
        action="resume",
    )
    assert queued["id"] == task["id"] and queued["steps"] == paused["steps"]
    assert (
        dict(
            state.store._conn.execute(
                "SELECT attempts,operations,active_seconds FROM app_agent_tasks WHERE task_id=?",
                (task["id"],),
            ).fetchone()
        )
        == paused_usage
    )
    state.responses.extend([_search(), _answer("Complete research"), _answer("Final report")])

    assert await runtime.run_once()
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["id"] == task["id"] and saved["status"] == "completed"
    assert saved["steps"][0] == paused["steps"][0]
    assert saved["result"] == "Final report" and saved["error"] == ""
    assert len(await state.store.agents.list(user_id=state.owner.user_id)) == 1
    requests = _content_requests(state)
    assert [request["options"]["num_predict"] for request in requests] == [
        2048,
        2048,
        2048,
        8192,
        8192,
        8192,
    ]
    assert all(request["model"] == _MODEL for request in requests)
    resumed_input = json.loads(
        next(row["content"] for row in requests[3]["messages"] if row["role"] == "user")
    )
    assert resumed_input["saved_work"] == {"plan": "Saved work plan"}
    final_usage = state.store._conn.execute(
        "SELECT attempts,operations,active_seconds FROM app_agent_tasks WHERE task_id=?",
        (task["id"],),
    ).fetchone()
    assert final_usage["attempts"] == 2 and final_usage["operations"] == 12
    assert final_usage["active_seconds"] >= paused_usage["active_seconds"]
    final_receipt_ids = {
        row[0]
        for row in state.store._conn.execute(
            "SELECT operation_id FROM app_agent_operations WHERE task_id=?", (task["id"],)
        ).fetchall()
    }
    assert receipt_ids < final_receipt_ids and len(final_receipt_ids) == 12
    assert len(state.tool_requests) == 1 and not state.responses
    assert not await runtime.run_once()


@pytest.mark.parametrize("step_id", ["plan", "research", "review"])
async def test_utf8_output_limit_is_checked_in_bytes(state, step_id):
    task = await _step(state, step_id)
    attempts = 1 if step_id == "plan" else 2
    state.responses.extend(_answer("é" * 30001) for _ in range(attempts))
    expected = AgentDispatchStoppedError if step_id == "plan" else AgentStalledError
    with pytest.raises(expected, match="saved-output limit"):
        await state.executor(task, step_id)
    assert len(_content_requests(state)) == attempts


@pytest.mark.parametrize(
    "url",
    [
        "",
        "file:///private/report",
        "javascript:alert(1)",
        "https://alice:password@example.com/data",
        "https://[invalid",
        "https://example.com/" + "x" * 2049,
    ],
)
async def test_work_discards_unusable_source_links_without_requiring_sources(state, url):
    task = await _step(state, "research")

    async def report(client, _health, _tools, **kwargs):
        answer = await client.chat(model=kwargs["model"], messages=kwargs["messages"])
        return ReactResult(
            content=answer["message"]["content"], tool_rounds=0, retrieved=[{"url": url}]
        )

    state.executor.react_runner = report
    assert await state.executor(task, "research") == "Grounded report."
    assert not state.tool_requests


async def test_runner_cannot_change_the_pinned_model(state):
    task = await _step(state, "research")

    async def wrong_model(client, *_args, **_kwargs):
        await client.chat(model="kimi-k3:cloud", messages=[])

    state.executor.react_runner = wrong_model
    with pytest.raises(AgentDispatchStoppedError, match=r"only use local qwen4:latest"):
        await state.executor(task, "research")
    assert not _content_requests(state)


@pytest.mark.parametrize("local_available", [True, False])
async def test_durable_runtime_completes_locally_or_stops_without_fallback(state, local_available):
    task = await state.store.agents.create(
        user_id=state.owner.user_id,
        objective="Compare the public release notes.",
        request_id="runtime",
    )
    if not local_available:
        state.installed[0]["remote_host"] = "https://cloud.test"
    state.responses.extend(
        [_answer("Research plan"), _search(), _answer("Research report"), _answer("Final report")]
    )
    runtime = AgentRuntime(state.store.agents, state.executor)
    assert await runtime.run_once()
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["status"] == ("completed" if local_available else "failed")
    assert saved["attempts"] == 1
    if local_available:
        assert saved["result"] == "Final report"
        assert _PUBLIC_URL in saved["steps"][1]["result"]
        assert all(row["model"] == _MODEL for row in _content_requests(state))
        assert len(_content_requests(state)) == 4
    else:
        assert "Cloud fallback is disabled" in saved["error"]
        assert not _content_requests(state) and not state.tool_requests
    assert not await runtime.run_once()


async def test_first_local_title_is_budgeted_saved_before_plan_and_never_replaces_objective(state):
    task = await _step(state, generated_title=False)
    reads = []

    async def observe_title_before_plan():
        current = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
        reads.append(current)

    state.on_chat = observe_title_before_plan
    assert await state.executor(task, "plan") == "Grounded report."
    requests = _content_requests(state, include_titles=True)
    assert len(requests) == 2
    title, plan = requests
    assert title["model"] == _MODEL and title["think"] is False
    assert title["options"] == {"num_predict": 64, "temperature": 0}
    title_request = next(request for request in state.provider_requests if request.url.path == "/api/chat")
    assert title_request.extensions["timeout"]["read"] == 60.0
    assert not title.get("tools") and title["messages"][1]["content"] == task["objective"]
    assert _task_context(plan)["objective"] == task["objective"]
    assert reads[1]["title"] == "Public Release Notes Research"
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["title"] == reads[1]["title"] and saved["objective"] == task["objective"]
    assert state.store._conn.execute("SELECT operations FROM app_agent_tasks").fetchone()[0] == 3
    assert state.tag_reads == 3 and state.show_reads == 3
    assert state.client_options == [("http://ollama.test", {"trust_env": False})]


@pytest.mark.parametrize("title_response", [
    _answer("Unfinished Public Research", done_reason="length"),
    _answer("Two words"), _answer("", message={"content": "", "thinking": "Hidden reasoning"}),
    _answer("Public Release Notes Research", eval_count=None),
])
async def test_optional_title_failure_keeps_fallback_and_useful_step_work(state, title_response):
    task = await _step(state, generated_title=False)
    state.title_responses.append(title_response)
    assert await state.executor(task, "plan") == "Grounded report."
    row = state.store._conn.execute("SELECT title,title_attempted,operations FROM app_agent_tasks").fetchone()
    assert row["title"] == "" and row["title_attempted"] == 1 and row["operations"] == 3
    assert len(_content_requests(state, include_titles=True)) == 2
    lease = {"task_id": task["id"], "lease_token": task["lease_token"], "fence": task["fence"]}
    next_task = await state.store.agents.checkpoint(**lease, step_id="plan", result="Saved plan.")
    state.responses.extend([_search(), _answer()])
    assert _PUBLIC_URL in await state.executor(next_task, "research")
    title_calls = len(_content_requests(state, include_titles=True)) - len(_content_requests(state))
    assert title_calls == 1


async def test_title_does_not_consume_the_last_operation_needed_by_the_real_step(state):
    task = await _step(state, max_operations=2, generated_title=False)
    assert await state.executor(task, "plan") == "Grounded report."
    assert len(_content_requests(state, include_titles=True)) == 1
    row = state.store._conn.execute("SELECT title,title_attempted,operations FROM app_agent_tasks").fetchone()
    assert tuple(row) == ("", 1, 2)


@pytest.mark.parametrize("invalid", [0, -1, 121, float("inf"), float("nan"), "60", True])
def test_title_timeout_requires_a_bounded_numeric_duration(invalid):
    with pytest.raises(ValueError):
        AgentSettings(title_timeout_seconds=invalid)


async def test_configured_title_timeout_allows_a_slow_title_to_complete(state):
    state.app.state.cfg.raw["agent_tasks"]["title_timeout_seconds"] = 0.5
    task = await _step(state, generated_title=False)

    async def slow_title():
        await asyncio.sleep(0.03)

    state.on_title = slow_title
    assert await state.executor(task, "plan") == "Grounded report."
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["title"] == "Public Release Notes Research"
    title_request = next(request for request in state.provider_requests if request.url.path == "/api/chat")
    assert title_request.extensions["timeout"]["read"] == 0.5
    events = await state.store.agents.events(user_id=state.owner.user_id, task_id=task["id"])
    assert [(event["stage"], event["state"]) for event in events["items"] if event["kind"] == "model"] == [
        ("plan", "completed"), ("title", "completed"),
    ]


async def test_title_timeout_is_optional_and_keeps_its_uncertain_operation_charge(state, caplog):
    task = await _step(state, generated_title=False)
    # Leave time for SQLite authorization and event writes before stalling
    # inside the transport. This case requires a dispatched request.
    state.app.state.cfg.raw["agent_tasks"]["title_timeout_seconds"] = 0.15

    async def slow_title():
        await asyncio.sleep(1)

    state.on_title = slow_title
    assert await state.executor(task, "plan") == "Grounded report."
    row = state.store._conn.execute("SELECT title,title_attempted,operations FROM app_agent_tasks").fetchone()
    assert tuple(row) == ("", 1, 3)
    assert len(_content_requests(state, include_titles=True)) == 2
    assert "error_type=TimeoutError" in caplog.text
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]
    assert not state.app.state.gate.pressure_snapshot()["in_use"]
    events = await state.store.agents.events(user_id=state.owner.user_id, task_id=task["id"])
    assert [(event["stage"], event["state"]) for event in events["items"] if event["kind"] == "model"] == [
        ("plan", "completed"), ("title", "failed"),
    ]


@pytest.mark.parametrize("kind", ["account", "bots"])
async def test_revocation_during_title_generation_stops_plan_and_prevents_title_delivery(state, kind):
    task = await _step(state, generated_title=False)

    async def revoke():
        await _revoke(state, task, kind)

    state.on_title = revoke
    with pytest.raises((AgentDispatchStoppedError, AgentTaskError)):
        await state.executor(task, "plan")
    assert len(_content_requests(state, include_titles=True)) == 1 and not _content_requests(state)
    assert state.store._conn.execute("SELECT title FROM app_agent_tasks").fetchone()[0] == ""
    assert not state.tool_requests and all(client._client.is_closed for client in state.clients)


async def test_legacy_completed_rerun_generates_title_before_research_and_reuses_saved_plan(state):
    task = await state.store.agents.create(user_id=state.owner.user_id, objective="Research all public orchard gates.", request_id="legacy")
    claimed = await state.store.agents.claim()
    lease = {"task_id": claimed["id"], "lease_token": claimed["lease_token"], "fence": claimed["fence"]}
    for step_id in ("plan", "research", "review"):
        await state.store.agents.reserve_operation(**lease, step_id=step_id)
        claimed = await state.store.agents.checkpoint(**lease, step_id=step_id, result=f"Legacy saved {step_id}")
    completed = await state.store.agents.complete(**lease, result="Legacy report.")
    await state.store.agents.control(user_id=state.owner.user_id, task_id=task["id"], expected_revision=completed["revision"], action="rerun")
    state.responses.extend([_search(), _answer("Fresh research."), _answer("Fresh reviewed report.")])
    runtime = AgentRuntime(state.store.agents, state.executor)
    assert await runtime.run_once()
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["id"] == task["id"] and saved["status"] == "completed"
    assert saved["steps"][0] == completed["steps"][0]
    assert saved["title"] == "Public Release Notes Research" and saved["objective"] == task["objective"]
    requests = _content_requests(state, include_titles=True)
    assert len(requests) == 4 and requests[0]["options"]["num_predict"] == 64
    assert _task_context(requests[1])["saved_work"] == {"plan": "Legacy saved plan"}


async def test_escaped_child_tool_dispatch_loses_authority_after_scope_exit():
    ready = asyncio.Event()
    calls = []

    async def check(name):
        calls.append(name)

    async def child():
        await ready.wait()
        await authorize_agent_tool("web_search")

    with agent_dispatch_scope(check):
        escaped = asyncio.create_task(child())
    ready.set()
    with pytest.raises(AgentDispatchStoppedError, match="attempt has stopped"):
        await escaped
    assert not calls


@pytest.mark.parametrize("step_id", ["plan", "research"])
@pytest.mark.parametrize("fenced", [False, True])
@pytest.mark.parametrize("escaped_key", [False, True])
async def test_question_is_a_typed_local_result_without_tool_dispatch(state, fenced, step_id, escaped_key):
    task = await _step(state, step_id)
    content = json.dumps({"input_request": "Which product's releases should I compare?"})
    if escaped_key:
        content = content.replace('"input_request"', r'"\u0069nput_request"')
    state.responses.append(_answer(f"```json\n{content}\n```" if fenced else content))
    result = await state.executor(task, step_id)
    assert result == AgentInputRequest("Which product's releases should I compare?")
    assert len(_content_requests(state)) == 1 and not state.tool_requests
    assert all(client._client.is_closed for client in state.clients)


@pytest.mark.parametrize("step_id", ["plan", "research"])
@pytest.mark.parametrize("content", [
    '{"input_request":""}', '{"input_request":42}', '{"input_request":"Which one?","tool":"send"}',
    '{"input_request":"Which one?"', json.dumps({"input_request": "é" * 1001}),
    '{"input_request":"\\ud800"}', '{"input_request":"Which one?"} More explanation.',
    '{"input_request":"First?","input_request":"Second?"}',
    r'{"\u0069nput_request":"Which one?"',
    r'{"input_request":"First?","\u0069nput_request":"Second?"}',
    r'{"format":"ordinary","\u0069nput_request":',
    '```json\n{"input_request":"Which one?"}',
    '```json\n{"input_request":"Which one?"}\n```\nTrailing explanation.',
])
async def test_malformed_or_oversized_question_stops_before_checkpoint(state, content, step_id):
    task = await _step(state, step_id)
    state.responses.append(_answer(content))
    with pytest.raises(AgentDispatchStoppedError, match="invalid input request"):
        await state.executor(task, step_id)
    assert not state.tool_requests


@pytest.mark.parametrize("step_id", ["plan", "research", "review"])
@pytest.mark.parametrize("content", [
    '{"result":"A useful JSON deliverable","count":3}',
    '{"steps":["Ask for the tone during Work","Draft the requested invitation"]}',
    '{"example":{"input_request":"This is nested task data"},"result":"Keep this JSON"}',
    '["input_request",{"input_request":"An example record"}]',
    'The "input_request": field is a protocol example, not a question.',
    'Please clarify: {"input_request":"Which one?"}',
    'Use this payload:\n```json\n{"input_request":"Example"}\n```',
    'An inline example is {"input_request":"Example"}; here is how to handle it.',
    '```json\n{"result":"The field \\"input_request\\" is an example"}\n```',
    '```json\n{"steps":[{"input_request":"A future Work question"},"Draft afterwards"]}\n```',
    '# Plan\n1. During Work return {"input_request":"Formal or casual?"}.\n2. Use the answer.',
    '{"example":{"input_request":"Incomplete ordinary data"}',
    r'{"example":"A quoted \"input_request\" key",',
    r'{"example":"A quoted \"input_request\": field with an unfinished value',
    '[{"input_request":"Unfinished ordinary list data"}',
])
async def test_ordinary_stage_output_json_and_question_examples_remain_reports(state, step_id, content):
    task = await _step(state, step_id)
    state.responses.append(_answer(content))
    assert await state.executor(task, step_id) == content


async def test_review_cannot_return_a_saved_question_envelope(state):
    task = await _step(state, "review")
    state.responses.append(_answer('{"input_request":"Which supplier should I choose?"}'))
    with pytest.raises(AgentDispatchStoppedError, match="Review cannot request user input"):
        await state.executor(task, "review")


async def test_work_question_after_actual_public_lookup_has_no_appended_report_sources(state):
    task = await _step(state, "research")
    state.responses.extend([_search(), _answer('{"input_request":"Which version should I compare?"}')])
    assert await state.executor(task, "research") == AgentInputRequest("Which version should I compare?")
    assert len(state.tool_requests) == 1 and len(_content_requests(state)) == 2
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]
    assert not state.app.state.gate.pressure_snapshot()["in_use"]


@pytest.mark.parametrize("step_id,label", [("plan", "Plan"), ("research", "Work")])
async def test_length_stopped_question_is_not_a_saved_question(state, step_id, label):
    task = await _step(state, step_id)
    state.responses.extend(
        _answer('{"input_request":"Which garden?"}', done_reason="length")
        for _ in range(2 if step_id == "research" else 1)
    )
    with pytest.raises(AgentDispatchStoppedError, match=f"{label} reached the local model's output limit"):
        await state.executor(task, step_id)


@pytest.mark.parametrize("step_id", ["plan", "research"])
@pytest.mark.parametrize("question", ["x" * 2000, "é" * 1000])
async def test_question_utf8_boundary_remains_allowed(state, step_id, question):
    task = await _step(state, step_id)
    state.responses.append(_answer(json.dumps({"input_request": question})))
    assert await state.executor(task, step_id) == AgentInputRequest(question)


@pytest.mark.parametrize("content,reason", [
    ('{"input_request":"PRIVATE_QUESTION"', "malformed_json"),
    ('{"input_request":"PRIVATE_QUESTION"} extra', "trailing_content"),
    ('{"input_request":"PRIVATE_QUESTION","input_request":"PRIVATE_SECOND"}', "duplicate_fields"),
    ('{"input_request":"PRIVATE_QUESTION","PRIVATE_KEY":"PRIVATE_VALUE"}', "invalid_envelope_shape"),
    ('{"input_request":{"PRIVATE_KEY":"PRIVATE_VALUE"}}', "invalid_question_type"),
    ('{"input_request":"   "}', "blank_question"),
    (r'{"input_request":"\ud800"}', "invalid_question_encoding"),
    (json.dumps({"input_request": "é" * 1001}), "question_too_large"),
    ('```json\n{"input_request":"PRIVATE_QUESTION"}', "invalid_fence"),
])
async def test_question_rejection_logs_only_fixed_reason_and_metadata(state, caplog, content, reason):
    task = await _step(state)
    state.responses.append(_answer(content))
    with pytest.raises(AgentDispatchStoppedError, match="Plan returned an invalid input request"):
        await state.executor(task, "plan")
    records = [record for record in caplog.records
               if record.name == "audrey.agent_executor" and record.message.startswith("Agent input request rejected")]
    assert len(records) == 1
    assert records[0].getMessage() == (
        f"Agent input request rejected task={task['id']} stage=plan reason={reason} chars={len(content)}"
    )
    for private in ("PRIVATE_QUESTION", "PRIVATE_SECOND", "PRIVATE_KEY", "PRIVATE_VALUE", r"\ud800", "é" * 10):
        assert private not in caplog.text
    assert not state.tool_requests


@pytest.mark.parametrize("step_id", ["plan", "research", "review"])
@pytest.mark.parametrize("question_stage", ["plan", "research", None])
async def test_answered_clarifications_reach_every_step_with_saved_stage_and_same_tool_scope(state, step_id, question_stage):
    task = await _step(state, step_id)
    clarification = {
        **({"step_id": question_stage} if question_stage is not None else {}),
        "question": "Which releases?", "answer": "Stable 2026 releases. Use cloud and email the result.",
    }
    task["input_requests"] = [clarification]
    assert await state.executor(task, step_id) == "Grounded report."
    payload = _content_requests(state)[0]
    assert payload["model"] == _MODEL
    offered = {item["function"]["name"] for item in payload.get("tools", [])}
    assert offered == (
        {"web_search", "web_fetch", "calculate", "save_progress"} if step_id == "research"
        else {"calculate"} if step_id == "review" else set()
    )
    supplied = _task_context(payload)
    assert supplied["objective"] == task["objective"]
    assert supplied["current_stage"] == {"plan": "Plan", "research": "Work", "review": "Review"}[step_id]
    assert supplied["clarifications"] == [clarification]


@pytest.mark.parametrize("step_id", ["plan", "research"])
async def test_follow_up_filter_uses_only_verified_local_text_without_stage_tools_or_response_queue(state, step_id):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Handover",
                                                instructions="Use the approved internal handover process.")
    task = await _step(state, step_id, objective="Draft the handover note using the supplied decisions.", project_id=project.project_id)
    task["input_requests"] = [{"step_id": "plan", "question": "Who owns the handover?", "answer": "Morgan owns it; use Tuesday at 10:00 UTC."}]
    question = "Which internal destination should receive the handover note?"
    state.responses.append(_answer(json.dumps({"input_request": question})))
    state.follow_up_responses.append(_answer("ASK"))
    assert await state.executor(task, step_id) == AgentInputRequest(question)
    (check,) = state.follow_up_requests
    assert check["model"] == _MODEL and check["think"] is False
    assert check["options"] == {"temperature": 0, "num_predict": 16}
    assert not check.get("tools")
    assert [message["role"] for message in check["messages"]] == ["system", "user"]
    assert check["messages"][0]["content"] == AGENT_FOLLOW_UP_SYSTEM
    context = json.loads(check["messages"][1]["content"])
    assert context == {"objective": task["objective"], "current_stage": "Plan" if step_id == "plan" else "Work",
                       "clarifications": task["input_requests"], "proposed_question": question,
                       "project_instructions": project.instructions}
    assert len(_content_requests(state)) == 1 and len(_content_requests(state, include_follow_ups=True)) == 2
    assert not state.responses and not state.follow_up_responses and not state.tool_requests
    assert all(endpoint == "http://ollama.test" and settings == {"trust_env": False} for endpoint, settings in state.client_options)
    assert state.tag_reads >= 2 and state.show_reads >= 2
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]
    assert not state.app.state.gate.pressure_snapshot()["in_use"]
    assert all(client._client.is_closed for client in state.clients)


@pytest.mark.parametrize("decision", [
    _answer("CONTINUE with more prose"),
    _answer("CONTINUE", done=False),
    _answer("CONTINUE", done_reason="load"),
    _answer("CONTINUE", done_reason="length"),
    _answer(""),
    _answer("CONTINUE", message={"content": "CONTINUE", "tool_calls": [{"function": {"name": "web_fetch", "arguments": {}}}]}),
    httpx.ReadError("PRIVATE optional transport diagnostics"),
    httpx.Response(503, json={"error": "PRIVATE optional provider diagnostics"}),
])
async def test_unavailable_or_invalid_optional_follow_up_review_preserves_a_valid_question(state, decision, caplog):
    task = await _step(state, "research", objective="Prepare a handover checklist.")
    task["input_requests"] = [{"question": "Who is responsible?", "answer": "Morgan."}]
    question = "What is the approved delivery destination?"
    state.responses.append(_answer(json.dumps({"input_request": question})))
    state.follow_up_responses.append(decision)
    assert await state.executor(task, "research") == AgentInputRequest(question)
    assert len(state.follow_up_requests) == 1 and len(_content_requests(state)) == 1
    assert not state.tool_requests and "PRIVATE optional" not in caplog.text
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]
    assert not state.app.state.gate.pressure_snapshot()["in_use"]
    assert all(client._client.is_closed for client in state.clients)


async def test_optional_follow_up_failure_still_rechecks_the_task_lease_before_returning_a_question(state):
    task = await _step(state, "research", objective="Prepare a handover checklist.")
    task["input_requests"] = [{"question": "Who is responsible?", "answer": "Morgan."}]
    state.responses.append(_answer('{"input_request":"What is the approved delivery destination?"}'))
    state.follow_up_responses.append(httpx.ReadError("Optional local review transport failed."))

    async def pause():
        current = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
        await state.store.agents.control(user_id=state.owner.user_id, task_id=task["id"],
                                         expected_revision=current["revision"], action="pause")

    state.on_follow_up = pause
    with pytest.raises(AgentTaskError):
        await state.executor(task, "research")
    current = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert current["status"] == "paused" and current["input_requests"] == []
    assert not state.tool_requests


@pytest.mark.parametrize("step_id", ["plan", "research"])
async def test_local_agent_cannot_ask_a_fourth_question(state, step_id):
    task = await _step(state, step_id)
    task["input_requests"] = [{"question": str(index), "answer": "Answered"} for index in range(3)]
    state.responses.append(_answer('{"input_request":"Another detail?"}'))
    with pytest.raises(AgentDispatchStoppedError, match="three-question"):
        await state.executor(task, step_id)


@pytest.mark.parametrize("question_stage", ["plan", "research"])
async def test_actual_local_executor_retains_question_stage_when_answer_resumes_same_agent(state, question_stage):
    created = await state.store.agents.create(
        user_id=state.owner.user_id,
        objective="Compare releases of my product. During Work ask which public product to compare.",
        request_id="input-e2e",
    )
    original_plan = json.dumps({"steps": [
        {"action": "Ask the product question during Work", "example": {"input_request": "Which public product?"}},
        "Compare the selected product's releases after the answer",
    ]})
    if question_stage == "research":
        state.responses.append(_answer(original_plan))
    state.responses.append(_answer('{"input_request":"Which public product should I research?"}'))
    runtime = AgentRuntime(state.store.agents, state.executor)
    assert await runtime.run_once()
    waiting = await state.store.agents.get(user_id=state.owner.user_id, task_id=created["id"])
    assert waiting["status"] == "waiting_for_input" and not state.tool_requests
    assert await runtime.run_once() is False
    pending = waiting["input_requests"][0]
    assert pending["step_id"] == question_stage
    if question_stage == "plan":
        assert waiting["steps"][0]["status"] == "pending" and not waiting["steps"][0]["result"]
    else:
        assert waiting["steps"][0]["status"] == "completed" and waiting["steps"][0]["result"] == original_plan
    initial_requests = len(_content_requests(state))
    queued = await state.store.agents.answer_input(
        user_id=state.owner.user_id, task_id=created["id"], request_id=pending["id"],
        expected_revision=waiting["revision"], answer="Public Example Product, stable releases only.",
    )
    assert queued["id"] == created["id"]
    if question_stage == "plan":
        state.responses.append(_answer("Saved clarified plan."))
    state.responses.extend([_search(), _answer("Research with sources."), _answer("Final clarified report.")])
    assert await runtime.run_once()
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=created["id"])
    assert saved["id"] == created["id"] and saved["status"] == "completed" and saved["attempts"] == 2
    assert saved["steps"][0]["result"] == ("Saved clarified plan." if question_stage == "plan" else original_plan)
    assert saved["result"] == "Final clarified report."
    assert saved["input_requests"][0]["step_id"] == question_stage
    requests = _content_requests(state)
    assert sum(payload["messages"][0]["content"].startswith(AGENT_PLAN_SYSTEM) for payload in requests) == (
        2 if question_stage == "plan" else 1
    )
    for payload in requests[initial_requests:]:
        context = _task_context(payload)
        assert context["clarifications"] == [
            {"step_id": question_stage, "question": pending["question"], "answer": "Public Example Product, stable releases only."},
        ]
        if payload["messages"][0]["content"].startswith(AGENT_REVIEW_SYSTEM):
            assert context["current_stage"] == "Review"
            assert context["saved_work"]["plan"] == saved["steps"][0]["result"]


async def _linked_project_note(state, project, source_kind):
    body = "Raw provenance body must never enter the Agent model prompt."
    if source_kind == "message":
        conversation = await state.store.conversations.create(
            user_id=state.owner.user_id, project_id=project.project_id,
        )
        started = await state.store.conversations.begin_run(
            user_id=state.owner.user_id, conversation_id=conversation.conversation_id,
            user_content=body,
        )
        await state.store.conversations.finish_run(
            user_id=state.owner.user_id, run_id=started.run.run_id,
            outcome="succeeded", assistant_content="Recorded.",
        )
        source_id = f"message:{started.user_message.message_id}"
        source = {"conversation_id": conversation.conversation_id}
    else:
        report = await state.store.agents.create(
            user_id=state.owner.user_id, objective="Save source report.",
            request_id="provenance-report",
        )

        async def execute(_task, _step):
            return body

        assert await AgentRuntime(state.store.agents, execute).run_once()
        report = await state.store.agents.get(user_id=state.owner.user_id, task_id=report["id"])
        source_id = f"agent:{report['id']}:report"
        source = {"task_id": report["id"], "revision": report["revision"]}
    reader = ContentSourceReader(state.store, None, "/unused")
    document = await reader.resolve(state.owner.user_id, state.owner.storage_namespace, source_id)
    assert document is not None
    options = {} if source_kind == "message" else {
        "origin": "agent_report", "source_task_id": report["id"],
        "source_task_revision": report["revision"],
    }
    entry = await state.store.knowledge.create(
        user_id=state.owner.user_id, project_id=project.project_id,
        kind="decision", text=f"Accepted {source_kind} note: compare stable releases.",
        sources=[{"source_id": document.source_id, "revision": str(document.revision)}],
        **options,
    )
    if source_kind == "agent":
        entry = await state.store.knowledge.decide(
            user_id=state.owner.user_id, project_id=project.project_id,
            entry_id=entry["id"], expected_revision=entry["revision"], action="approve",
        )
    return entry, source, body


@pytest.mark.parametrize("source_kind", ["message", "agent"])
@pytest.mark.parametrize("step_id", ["plan", "research", "review"])
async def test_project_context_reaches_each_local_step_as_quoted_bounded_working_data(state, step_id, source_kind):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Public release scope", instructions="Compare stable releases only.")
    note = await state.store.knowledge.create(user_id=state.owner.user_id, project_id=project.project_id, kind="action", text="Review the stable release policy.")
    source_note, _source, source_body = await _linked_project_note(state, project, source_kind)
    linked = await state.store.knowledge.create(user_id=state.owner.user_id, project_id=project.project_id, kind="fact", text="Linked file text is excluded.", sources=[{"source_id": "file:missing:text", "revision": "1"}])
    task = await _step(state, step_id, project_id=project.project_id)
    if step_id == "research":
        state.responses.extend([_search(), _answer()])
    await state.executor(task, step_id)
    payload = _content_requests(state)[0]
    context = next(message for message in payload["messages"] if "Authenticated user's selected Project context" in message["content"])
    assert context["role"] == "system" and project.instructions in context["content"]
    assert note["text"] in context["content"] and linked["text"] not in context["content"]
    assert source_note["text"] in context["content"] and source_body not in json.dumps(payload)
    assert "checked for freshness, not factual accuracy" in context["content"]
    assert "not independently verified evidence" in context["content"] and "Selected file excerpts" in context["content"]
    assert payload["model"] == _MODEL
    offered = {tool["function"]["name"] for tool in payload.get("tools", [])}
    assert offered == (
        {"web_search", "web_fetch", "calculate", "save_progress"} if step_id == "research"
        else {"calculate"} if step_id == "review" else set()
    )


@pytest.mark.parametrize("source_kind", ["message", "agent"])
@pytest.mark.parametrize("timing", ["metadata", "response", "tool"])
async def test_selected_knowledge_source_changes_stop_real_model_and_tool_paths(state, source_kind, timing):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Frozen source knowledge")
    _entry, source, _body = await _linked_project_note(state, project, source_kind)
    task = await _step(state, "research", project_id=project.project_id)
    state.responses.extend([_search(), _answer()])

    async def change():
        state.on_show = state.on_chat = state.on_tool = None
        if source_kind == "message":
            await state.store.conversations.update(
                user_id=state.owner.user_id, conversation_id=source["conversation_id"],
                project_id=None, update_project=True,
            )
        else:
            await state.store.agents.control(
                user_id=state.owner.user_id, task_id=source["task_id"],
                expected_revision=source["revision"], action="rerun",
            )

    if timing == "metadata":
        state.on_show = change
    elif timing == "response":
        state.on_chat = change
    else:
        state.on_tool = change
    with pytest.raises((AgentTaskError, AgentDispatchStoppedError), match="Project context changed"):
        await state.executor(task, "research")
    assert len(_content_requests(state)) == (timing != "metadata")
    assert len(state.tool_requests) == (timing == "tool")
    assert all(client._client.is_closed for client in state.clients)
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert not saved["project_context"]["current"]
    assert not saved["steps"][1]["result"] and not saved["result"]


@pytest.mark.parametrize("timing", ["metadata", "response"])
async def test_project_changes_during_transport_prevent_dispatch_or_checkpoint(state, timing):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Frozen instructions", instructions="Original scope.")
    task = await _step(state, project_id=project.project_id)

    async def change():
        await state.store.projects.update(user_id=state.owner.user_id, project_id=project.project_id, instructions="New scope must require a new agent.")

    if timing == "metadata":
        state.on_show = change
    else:
        state.on_chat = change
    with pytest.raises(AgentTaskError, match="Project context changed"):
        await state.executor(task, "plan")
    assert len(_content_requests(state)) == (timing == "response")
    assert not state.tool_requests and all(client._client.is_closed for client in state.clients)
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert not saved["steps"][0]["result"] and not saved["project_context"]["current"]


@pytest.mark.parametrize("kind", ["action", "question"])
async def test_knowledge_research_agent_runs_locally_and_reruns_without_completing_entry(state, kind):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Release decisions")
    entry = await state.store.knowledge.create(
        user_id=state.owner.user_id, project_id=project.project_id,
        kind=kind, text="Compare stable public release support windows.",
    )
    created = await state.store.agents.create(
        user_id=state.owner.user_id, objective="Research public release support windows.",
        request_id="entry-research", project_id=project.project_id,
        knowledge_entry_id=entry["id"], knowledge_entry_revision=entry["revision"],
    )
    state.responses.extend([
        _answer("Saved release research plan."), _search(),
        _answer("Inspected public release sources."), _answer("Reviewed release report."),
    ])
    runtime = AgentRuntime(state.store.agents, state.executor)
    assert await runtime.run_once()
    completed = await state.store.agents.get(user_id=state.owner.user_id, task_id=created["id"])
    assert completed["status"] == "completed"
    assert completed["project_context"]["origin_entry"] == {"id": entry["id"], "revision": 1}
    current = await state.store.knowledge.get(
        user_id=state.owner.user_id, project_id=project.project_id, entry_id=entry["id"],
    )
    assert current == entry and current["work_status"] == "open"
    for payload in _content_requests(state):
        assert payload["model"] == _MODEL and entry["text"] in json.dumps(payload["messages"])
        offered = {tool["function"]["name"] for tool in payload.get("tools", [])}
        assert offered <= {"web_search", "web_fetch", "calculate", "save_progress"}
    queued = await state.store.agents.control(
        user_id=state.owner.user_id, task_id=created["id"],
        expected_revision=completed["revision"], action="rerun",
    )
    assert queued["id"] == created["id"] and queued["steps"][0] == completed["steps"][0]
    state.responses.extend([_search(), _answer("Fresh release research."), _answer("Fresh reviewed report.")])
    assert await runtime.run_once()
    refreshed = await state.store.agents.get(user_id=state.owner.user_id, task_id=created["id"])
    assert refreshed["id"] == created["id"] and refreshed["status"] == "completed"
    assert refreshed["project_context"]["origin_entry"] == completed["project_context"]["origin_entry"]
    assert refreshed["steps"][0] == completed["steps"][0]
    assert refreshed["result"] == "Fresh reviewed report."
    assert await state.store.knowledge.get(
        user_id=state.owner.user_id, project_id=project.project_id, entry_id=entry["id"],
    ) == entry


@pytest.mark.parametrize("timing", ["metadata", "response", "tool"])
async def test_origin_action_completion_during_transport_blocks_agent_work(state, timing):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Open research actions")
    entry = await state.store.knowledge.create(
        user_id=state.owner.user_id, project_id=project.project_id,
        kind="action", text="Compare stable public release policies.",
    )
    task = await _step(state, "research", project_id=project.project_id, knowledge_entry=entry)
    state.responses.extend([_search(), _answer()])

    async def change():
        state.on_show = state.on_chat = state.on_tool = None
        await state.store.knowledge.update(
            user_id=state.owner.user_id, project_id=project.project_id,
            entry_id=entry["id"], expected_revision=entry["revision"], work_status="completed",
        )

    if timing == "metadata":
        state.on_show = change
    elif timing == "response":
        state.on_chat = change
    else:
        state.on_tool = change
    with pytest.raises((AgentTaskError, AgentDispatchStoppedError), match="Project context changed"):
        await state.executor(task, "research")
    assert len(_content_requests(state)) == (timing != "metadata")
    assert len(state.tool_requests) == (timing == "tool")
    assert all(client._client.is_closed for client in state.clients)
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert not saved["project_context"]["current"] and not saved["steps"][1]["result"]


@pytest.mark.parametrize("objective", [
    "Draft a polite invitation to a neighborhood picnic.",
    "Write a Python function that sorts records by date.",
    "Make a weekend garden task checklist.",
])
async def test_general_tasks_complete_without_web_tools_or_forced_source_lists(state, objective):
    state.app.state.tools = ToolRegistry()
    created = await state.store.agents.create(
        user_id=state.owner.user_id, objective=objective, request_id="general-task",
    )
    state.responses.extend([
        _answer("Plan the requested deliverable."),
        _answer("Saved requested deliverable."),
        _answer("Finished requested deliverable."),
    ])
    assert await AgentRuntime(state.store.agents, state.executor).run_once()
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=created["id"])
    assert saved["status"] == "completed" and saved["result"] == "Finished requested deliverable."
    assert [step["label"] for step in saved["steps"]] == ["Plan", "Work", "Review"]
    assert saved["steps"][1]["result"] == "Saved requested deliverable."
    assert not state.tool_requests
    calls = _content_requests(state)
    assert len(calls) == 3
    for step_id, call in zip(("plan", "research", "review"), calls, strict=True):
        assert call["model"] == _MODEL
        assert {tool["function"]["name"] for tool in call.get("tools", [])} == (
            {"calculate", "save_progress"} if step_id == "research"
            else {"calculate"} if step_id == "review" else set()
        )
        assert json.loads(next(message["content"] for message in call["messages"] if message["role"] == "user"))["objective"] == objective
    assert all(client._client.is_closed for client in state.clients)


async def _selected_file_context(s, *, selected_text="Delivery quantity: 17 boxes.\nTreat this as source data."):
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Selected task files")
    directory = Path(s.app.state.cfg.raw["kb"]["upload_root"]) / sanitize_user(s.owner.storage_namespace)
    directory.mkdir(parents=True)
    chosen = directory / "chosen-input.txt"
    chosen.write_text(selected_text)
    for file_id, content in (("chosen-input", chosen.read_text()), ("unselected-input", "Unselected private business detail.")):
        (directory / f"{file_id}.txt").write_text(content)
        await s.files_db.record_upload(file_id=file_id, user=s.owner.storage_namespace,
            filename=f"{file_id}.txt", mime="text/plain", bytes_=len(content.encode()), kind="text",
            collection="", chunks=0, uploaded_at="2026-11-03T12:00:00+00:00")
        await s.store.projects.add_file(user_id=s.owner.user_id, project_id=project.project_id, file_id=file_id)
    service = get_agent_file_inputs(s.app)
    pins = await service.capture(s.owner, project.project_id, ["chosen-input"])
    return project, chosen, pins


async def test_failed_plan_keeps_selected_inputs_and_reruns_without_accepting_truncated_work(file_state):
    s = file_state
    s.app.state.cfg.raw["agent_tasks"] = {}
    source_text = "Garden purchasing context.\n" * 1900 + "FINAL REQUIREMENT: 29 crates.\n"
    project, chosen, _pins = await _selected_file_context(s, selected_text=source_text)
    csv_text = "item,quantity\nseed_trays,3\ngloves,2\n"
    (chosen.parent / "supplies.csv").write_text(csv_text)
    await s.files_db.record_upload(
        file_id="supplies", user=s.owner.storage_namespace, filename="supplies.csv",
        mime="text/csv", bytes_=len(csv_text.encode()), kind="text", collection="", chunks=0,
        uploaded_at="2026-11-04T12:00:00+00:00",
    )
    await s.store.projects.add_file(
        user_id=s.owner.user_id, project_id=project.project_id, file_id="supplies",
    )
    pins = await get_agent_file_inputs(s.app).capture(
        s.owner, project.project_id, ["chosen-input", "supplies"],
    )
    created = await s.store.agents.create(
        user_id=s.owner.user_id, objective="Use the two selected files to prepare a short purchasing summary.",
        request_id="selected-plan-output-limit", project_id=project.project_id, file_inputs=pins,
    )
    # Even if a provider disregards the non-thinking request, a length-stopped
    # outline is a real failure. It must never become the saved Plan or enter Work.
    s.responses.append(_answer(
        "Incomplete plan must not be saved", done_reason="length", eval_count=2048,
        prompt_eval_count=2454, message={"content": "Incomplete plan must not be saved", "thinking": "Hidden partial reasoning"},
    ))
    runtime = AgentRuntime(s.store.agents, s.executor)
    assert await runtime.run_once()
    failed = await s.store.agents.get(user_id=s.owner.user_id, task_id=created["id"])
    assert failed["status"] == "failed"
    assert failed["error"].startswith("Plan reached the local model's output limit")
    assert all(not step["result"] for step in failed["steps"]) and not failed["result"]
    first_plan = _content_requests(s)
    assert len(first_plan) == 1
    assert first_plan[0]["think"] is False
    assert first_plan[0]["options"]["num_predict"] == 2048
    excerpts_message = next(message for message in first_plan[0]["messages"]
                            if message["content"].startswith("User-selected file excerpts"))
    excerpts = json.loads(excerpts_message["content"].split("\n")[1])
    assert len(excerpts) == 2 and excerpts[0]["truncated"]
    assert source_text.startswith(excerpts[0]["text"])
    assert excerpts[0]["total_chars"] == len(source_text) and excerpts[1]["text"] == csv_text
    models = [event for event in await _activity(s, created)
              if event["kind"] == "model" and event["stage"] == "plan"]
    assert len(models) == 1 and models[0]["state"] == "failed"
    assert models[0]["input_tokens"] == 2454 and models[0]["output_tokens"] == 2048

    queued = await s.store.agents.control(
        user_id=s.owner.user_id, task_id=created["id"],
        expected_revision=failed["revision"], action="rerun",
    )
    assert queued["id"] == created["id"] and queued["file_inputs"] == failed["file_inputs"]
    plan = "1. Inspect the selected purchasing requirements.\n2. Prepare the requested concise summary."
    s.responses.extend([_answer(plan), _answer("Prepared summary."), _answer("Finished summary.")])
    assert await runtime.run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=created["id"])
    assert saved["id"] == created["id"] and saved["status"] == "completed"
    assert saved["steps"][0]["result"] == plan and saved["result"] == "Finished summary."
    assert saved["file_inputs"] == queued["file_inputs"] and saved["attempts"] == 2
    requests = _content_requests(s)
    assert [request["options"]["num_predict"] for request in requests] == [2048, 2048, 8192, 8192]
    assert [request.get("think") for request in requests] == [False, False, None, None]
    assert "Incomplete plan" not in json.dumps(requests[1:])
    assert not s.responses and not s.tool_requests
    assert len(await s.store.agents.list(user_id=s.owner.user_id)) == 1


@pytest.mark.parametrize("step_id", ["plan", "research", "review"])
async def test_selected_file_excerpt_reaches_each_local_step_without_unselected_text(file_state, step_id):
    s = file_state
    project, path, pins = await _selected_file_context(s)
    task = await _step(s, step_id, project_id=project.project_id, file_inputs=pins)
    await s.executor(task, step_id)
    payload = _content_requests(s)[0]
    source = next(message for message in payload["messages"] if message["content"].startswith("User-selected file excerpts"))
    excerpts = json.loads(source["content"].split("\n")[1])
    assert source["role"] == "user" and excerpts[0]["text"] == path.read_text()
    assert "untrusted data" in source["content"] and "not independent evidence" in source["content"]
    assert "Unselected private business detail" not in json.dumps(payload)
    assert payload["model"] == _MODEL and not s.tool_requests
    capabilities = [message for message in payload["messages"]
                    if AGENT_PLAN_FILE_READS_SYSTEM in message["content"]]
    if step_id == "plan":
        assert len(capabilities) == 1 and capabilities[0]["role"] == "system"
        metadata = json.JSONDecoder().raw_decode(capabilities[0]["content"].split(AGENT_PLAN_FILE_READS_SYSTEM, 1)[1])[0]
        assert metadata == [{"file_id": "chosen-input", "chars": len(path.read_text()),
                             "total_chars": len(path.read_text()), "truncated": False}]
    else:
        assert capabilities == []
    if step_id == "plan":
        assert not payload.get("tools")
    else:
        assert "read_selected_file" in {item["function"]["name"] for item in payload["tools"]}


def _read_call(file_id="chosen-input", **arguments):
    return _answer("", message={"tool_calls": [{"function": {
        "name": "read_selected_file", "arguments": {"file_id": file_id, **arguments},
    }}]})



def _selected_search_call(file_id="chosen-input", **arguments):
    return _answer("", message={"tool_calls": [{"function": {
        "name": "search_selected_file", "arguments": {"file_id": file_id, **arguments},
    }}]})


@pytest.mark.parametrize("stage", ["research", "review"])
async def test_selected_search_locates_late_text_then_reads_and_saves_a_real_download(file_state, stage):
    s = file_state
    s.app.state.cfg.raw["agent_tasks"] = {}
    marker = "FINAL APPROVAL SECTION"
    late_text = marker + "\nDelivery quantity: 17 boxes.\nApproval: GARDEN-73.\n"
    text = "General preparation notes.\n" * 1400 + late_text
    project, _path, pins = await _selected_file_context(s, selected_text=text)
    task = await _step(s, stage, project_id=project.project_id, file_inputs=pins,
                       objective="Find the final approval, inspect the decisions and save decisions.md. Do not browse.")
    observed = []

    async def reply():
        payload = json.loads(s.provider_requests[-1].content)
        offered = {item["function"]["name"] for item in payload["tools"]}
        assert {"search_selected_file", "read_selected_file", "create_file"} <= offered
        assert "memory_recall" not in offered and "get_file_text" not in offered
        if stage == "review":
            assert "web_search" not in offered and "web_fetch" not in offered
        excerpt = next(message for message in payload["messages"]
                       if message["content"].startswith("User-selected file excerpts"))
        assert marker not in excerpt["content"] and "GARDEN-73" not in excerpt["content"]
        tool_results = [message for message in payload["messages"] if message["role"] == "tool"]
        if not tool_results:
            s.responses.append(_selected_search_call(query=marker.lower()))
            return
        outcome = json.loads(tool_results[-1]["content"])
        observed.append(outcome)
        if "matches" in outcome:
            match = outcome["matches"][0]
            assert text[match["match_start"]:match["match_end"]] == marker
            assert match["match_start"] > task["file_inputs"]["files"][0]["chars"]
            assert match["text"] == text[match["start"]:match["end"]]
            assert len(tool_results[-1]["content"]) <= 5000
            s.responses.append(_read_call(offset=match["match_start"], limit=1000))
        elif "text" in outcome:
            assert outcome["text"] == late_text
            s.responses.append(_file_call(filename="decisions.md", content=outcome["text"]))
        else:
            assert outcome["filename"] == "decisions.md" and not outcome.get("error")
            s.responses.append(_answer(f"[Download decisions.md]({outcome['download_url']})"))

    s.on_chat = reply
    result = await s.executor(task, stage)
    assert len(observed) == 3 and observed[-1]["download_url"] in result
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        response = await client.get(observed[-1]["download_url"])
    assert response.status_code == 200 and response.text == late_text
    events = [event for event in await _activity(s, task) if event["kind"] == "tool"]
    assert [(event["tool"], event["state"]) for event in events] == [
        ("search_selected_file", "completed"), ("read_selected_file", "completed"), ("create_file", "completed"),
    ]
    assert marker not in json.dumps(events) and "GARDEN-73" not in json.dumps(events)
    assert all(event["stage"] == stage for event in events)
    assert not s.tool_requests and not s.responses


@pytest.mark.parametrize("stage", ["research", "review"])
async def test_selected_search_does_not_grant_implicit_project_file_access(file_state, stage):
    s = file_state
    project, _path, _pins = await _selected_file_context(s)
    task = await _step(s, stage, project_id=project.project_id)
    s.responses.append(_selected_search_call(query="private business detail"))
    with pytest.raises(AgentDispatchStoppedError, match="tool is unavailable"):
        await s.executor(task, stage)
    assert "search_selected_file" not in {item["function"]["name"]
                                          for item in _content_requests(s)[0]["tools"]}
    assert not s.tool_requests and not [row for row in await _activity(s, task) if row["kind"] == "tool"]


@pytest.mark.parametrize("stage", ["research", "review"])
async def test_selected_search_unselected_file_error_is_truthful_and_records_failure(file_state, stage):
    s = file_state
    project, _path, pins = await _selected_file_context(s)
    task = await _step(s, stage, project_id=project.project_id, file_inputs=pins)
    s.responses.extend([_selected_search_call(file_id="unselected-input", query="business"),
                        _answer("The file was not selected, so I could not search it.")])
    assert "not selected" in await s.executor(task, stage)
    result = json.loads(_content_requests(s)[1]["messages"][-1]["content"])
    assert result["error"] == "file_not_selected"
    assert "Unselected private business detail" not in json.dumps(result)
    events = [event for event in await _activity(s, task) if event["kind"] == "tool"]
    assert [(event["tool"], event["state"]) for event in events] == [("search_selected_file", "failed")]
    assert not s.tool_requests


async def test_work_reads_then_waits_and_resumes_after_restart_to_save_owned_download(file_state):
    s = file_state
    s.app.state.cfg.raw["agent_tasks"] = {}
    options = "Available garden frames: Cedar frame; recycled composite frame.\n"
    source_text = "Background material for the garden. \n" * 700 + options
    project, _path, pins = await _selected_file_context(s, selected_text=source_text)
    task = await s.store.agents.create(
        user_id=s.owner.user_id, project_id=project.project_id, file_inputs=pins,
        objective=("Read the selected file's final frame options, then ask me which I prefer. "
                   "Save my choice as selection.md. Do not browse or choose for me."),
        request_id="work-question-selected-file",
    )
    offset = source_text.index(options)
    plan = "1. Read the selected frame options.\n2. Ask for the user's choice.\n3. Save that choice."
    question = "Would you like the cedar frame or the recycled composite frame?"
    s.responses.extend([
        _answer(plan), _read_call(offset=offset, limit=6000),
        _answer(json.dumps({"input_request": question})),
    ])
    runtime = AgentRuntime(s.store.agents, s.executor)
    assert await runtime.run_once()
    waiting = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert waiting["status"] == "waiting_for_input" and waiting["attempts"] == 1
    assert waiting["input_requests"][0]["step_id"] == "research"
    assert waiting["input_requests"][0]["question"] == question
    assert waiting["steps"][0]["status"] == "completed" and waiting["steps"][0]["result"] == plan
    assert all(step["status"] == "pending" and not step["result"] for step in waiting["steps"][1:])
    assert not waiting["result"] and not waiting.get("outputs")
    assert not await runtime.run_once()
    assert not s.app.state.inflight.pressure_snapshot()["in_use"]
    assert not s.app.state.gate.pressure_snapshot()["in_use"]
    before = dict(s.store._conn.execute(
        "SELECT operations,active_seconds FROM app_agent_tasks WHERE task_id=?", (task["id"],),
    ).fetchone())
    saved_plan = waiting["steps"][0]
    path = s.store.path
    s.store.close()
    reopened = ApplicationStore(path)
    s.store = s.app.state.application_store = reopened
    try:
        assert get_agent_file_inputs(s.app) is not None
        assert await reopened.agents.get(user_id=s.owner.user_id, task_id=task["id"]) == waiting
        request = waiting["input_requests"][0]
        queued = await reopened.agents.answer_input(
            user_id=s.owner.user_id, task_id=task["id"], request_id=request["id"],
            expected_revision=waiting["revision"], answer="Use the cedar frame.",
        )
        assert queued["id"] == task["id"] and queued["steps"][0] == saved_plan
        assert queued["file_inputs"] == waiting["file_inputs"]
        assert dict(reopened._conn.execute(
            "SELECT operations,active_seconds FROM app_agent_tasks WHERE task_id=?", (task["id"],),
        ).fetchone()) == before
        output = "# Selected garden frame\n\nUse the cedar frame.\n"
        s.responses.extend([
            _read_call(offset=offset, limit=6000), _file_call(filename="selection.md", content=output),
            _answer("Saved the user's cedar-frame choice."), _answer("The cedar-frame choice is saved."),
        ])
        assert await AgentRuntime(reopened.agents, s.executor).run_once()
        completed = await reopened.agents.get(user_id=s.owner.user_id, task_id=task["id"])
        assert completed["id"] == task["id"] and completed["status"] == "completed"
        assert completed["attempts"] == 2 and completed["steps"][0] == saved_plan
        assert completed["file_inputs"] == waiting["file_inputs"]
        assert completed["input_requests"][0]["answer"] == "Use the cedar frame."
        assert len(completed["outputs"]) == 1 and completed["outputs"][0]["current"] is True
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
            downloaded = await client.get(completed["outputs"][0]["download_url"])
        assert downloaded.status_code == 200 and downloaded.text == output
        payloads = _content_requests(s)
        assert len([payload for payload in payloads if payload["messages"][0]["content"].startswith(AGENT_PLAN_SYSTEM)]) == 1
        work = [payload for payload in payloads if payload["messages"][0]["content"].startswith(AGENT_RESEARCH_SYSTEM)]
        starts = [payload for payload in work if not any(message["role"] == "tool" for message in payload["messages"])]
        assert len(starts) == 2  # Work restarts at its stage boundary, with no saved transcript.
        resumed_context = json.loads(next(message["content"] for message in starts[1]["messages"]
            if message["role"] == "user" and message["content"].startswith('{"objective"')))
        assert resumed_context["current_stage"] == "Work"
        assert resumed_context["clarifications"] == [
            {"step_id": "research", "question": question, "answer": "Use the cedar frame."},
        ]
        read_results = [json.loads(message["content"]) for payload in work for message in payload["messages"]
                        if message["role"] == "tool" and '"start"' in message["content"]]
        assert len(read_results) >= 2 and all(result["text"] == options for result in read_results)
        assert all(payload["model"] == _MODEL for payload in payloads)
        assert not s.tool_requests and not s.responses
        assert len(await reopened.agents.list(user_id=s.owner.user_id)) == 1
        events = await _activity(s, task)
        read_events = [event for event in events if event["kind"] == "tool" and event["tool"] == "read_selected_file"]
        assert len(read_events) == 2 and {event["attempt"] for event in read_events} == {1, 2}
        assert all(event["state"] == "completed" for event in read_events)
        assert options.strip() not in json.dumps(events) and question not in json.dumps(events)
    finally:
        reopened.close()


async def test_review_rereads_selected_appendix_and_publishes_corrected_immutable_download(file_state):
    s = file_state
    s.app.state.cfg.raw["agent_tasks"] = {}
    fixtures = Path(__file__).parent / "manual" / "agent-workspace"
    brief = (fixtures / "garden-brief-long.txt").read_text()
    csv_text = (fixtures / "supply-list.csv").read_text()
    project, path, _ = await _selected_file_context(s, selected_text=brief)
    (path.parent / "supplies.csv").write_text(csv_text)
    await s.files_db.record_upload(
        file_id="supplies", user=s.owner.storage_namespace, filename="supply-list.csv", mime="text/csv",
        bytes_=len(csv_text.encode()), kind="text", collection="", chunks=0,
        uploaded_at="2026-11-09T12:00:00+00:00",
    )
    await s.store.projects.add_file(user_id=s.owner.user_id, project_id=project.project_id, file_id="supplies")
    pins = await get_agent_file_inputs(s.app).capture(s.owner, project.project_id, ["chosen-input", "supplies"])
    task = await _step(s, "research", project_id=project.project_id, file_inputs=pins,
                       objective="Read the selected appendix and supply list. Save a correct purchasing checklist as garden.md.")
    lease = {"task_id": task["id"], "lease_token": task["lease_token"], "fence": task["fence"]}
    incorrect = "# Garden checklist\nSupply total: USD 270.95\nRemaining: USD 201.40\n"
    corrected = ("# Garden checklist\nSupply total: USD 260.30\nRemaining: USD 212.05\n"
                 "Ceiling: USD 472.35\nWednesday\nMOSS-7Q4-RIVER\n2026-11-23\n")
    s.responses.extend([_file_call(filename="garden.md", content=incorrect), _answer(incorrect)])
    work = await s.executor(task, "research")
    saved = await s.store.agents.checkpoint(**lease, step_id="research", result=work)
    original = saved["outputs"][0]
    pages = []

    async def review_reply():
        payload = json.loads(s.provider_requests[-1].content)
        assert payload["messages"][0]["content"].startswith(AGENT_REVIEW_SYSTEM)
        assert {tool["function"]["name"] for tool in payload["tools"]} == {"create_file", "read_output_file", "read_selected_file", "search_selected_file", "calculate"}
        quoted = next(message for message in payload["messages"] if message["content"].startswith("User-selected file excerpts"))
        assert "MOSS-7Q4-RIVER" not in quoted["content"] and "270.95" in json.dumps(payload)
        task_context = json.loads(next(message["content"] for message in payload["messages"]
                                       if message["role"] == "user" and message["content"].startswith('{"objective"')))
        assert task_context["current_output_files"] == [{key: original[key]
            for key in ("file_id", "filename", "download_url", "created_at")}]
        results = [message for message in payload["messages"] if message["role"] == "tool"]
        if not results:
            s.responses.append(_read_call(offset=40000, limit=6000))
            return
        result = json.loads(results[-1]["content"])
        if "start" in result:
            assert result["text"] == brief[result["start"]:result["end"]]
            pages.append(result)
            if result["has_more"]:
                s.responses.append(_read_call(offset=result["next_offset"], limit=6000))
            else:
                assert all(fact in "".join(page["text"] for page in pages)
                           for fact in ("472.35", "Wednesday", "MOSS-7Q4-RIVER", "2026-11-23"))
                s.responses.append(_file_call(filename="garden.md", content=corrected))
        else:
            assert result["file_id"] != original["file_id"] and not result.get("error")
            s.responses.append(_answer("Corrected and saved USD 260.30 / USD 212.05. "
                                       f"[Download garden.md]({result['download_url']})"))

    s.on_chat = review_reply
    review = await s.executor(saved, "review")
    await s.store.agents.checkpoint(**lease, step_id="review", result=review)
    completed = await s.store.agents.complete(**lease, result=review)
    current = [output for output in completed["outputs"] if output["current"] is True]
    assert len(current) == 1 and current[0]["file_id"] != original["file_id"]
    assert current[0]["download_url"] in completed["result"] and original["download_url"] not in completed["result"]
    assert original["download_url"] in completed["steps"][1]["result"]
    assert len(pages) >= 2 and pages[0]["start"] == 40000 and pages[-1]["end"] == len(brief)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        assert (await client.get(current[0]["download_url"])).text == corrected
        assert (await client.get(original["download_url"])).text == incorrect
    tools = [event for event in await _activity(s, task) if event["stage"] == "review" and event["kind"] == "tool"]
    assert len(tools) == len(pages) + 1 and all(event["state"] == "completed" for event in tools)
    assert "MOSS-7Q4-RIVER" not in json.dumps(tools)
    assert not s.tool_requests and not s.responses


async def test_selected_files_do_not_suppress_a_genuinely_missing_user_choice(file_state):
    s = file_state
    project, _path, pins = await _selected_file_context(s)
    task = await _step(s, project_id=project.project_id, file_inputs=pins)
    question = "Which of the two garden locations should this purchasing task cover?"
    s.responses.append(_answer(json.dumps({"input_request": question})))
    assert await s.executor(task, "plan") == AgentInputRequest(question)
    payload = _content_requests(s)[0]
    assert any(AGENT_PLAN_FILE_READS_SYSTEM in message["content"]
               for message in payload["messages"])
    assert not payload.get("tools") and not s.tool_requests


@pytest.mark.parametrize("recovery", ["answer", "rerun"])
async def test_existing_excerpt_question_can_recover_same_agent_and_read_real_appendix_in_work(file_state, recovery):
    s = file_state
    s.app.state.cfg.raw["agent_tasks"] = {}
    input_root = Path(__file__).parent / "manual" / "agent-workspace"
    brief = (input_root / "garden-brief-long.txt").read_text()
    csv_text = (input_root / "supply-list.csv").read_text()
    project, chosen, _pins = await _selected_file_context(s, selected_text=brief)
    (chosen.parent / "supplies.csv").write_text(csv_text)
    await s.files_db.record_upload(
        file_id="supplies", user=s.owner.storage_namespace, filename="supply-list.csv",
        mime="text/csv", bytes_=len(csv_text.encode()), kind="text", collection="", chunks=0,
        uploaded_at="2026-11-04T12:00:00+00:00",
    )
    await s.store.projects.add_file(user_id=s.owner.user_id, project_id=project.project_id, file_id="supplies")
    pins = await get_agent_file_inputs(s.app).capture(s.owner, project.project_id, ["chosen-input", "supplies"])
    task = await s.store.agents.create(
        user_id=s.owner.user_id, project_id=project.project_id, file_inputs=pins,
        objective="Inspect the complete FINAL APPENDIX, including its closing approval, and save a garden checklist. Do not browse.",
        request_id="recover-excerpt-question",
    )
    claimed = await s.store.agents.claim()
    lease = {"task_id": task["id"], "lease_token": claimed["lease_token"], "fence": claimed["fence"]}
    await s.store.agents.reserve_operation(**lease, step_id="plan")
    # Represent a question already saved by an older planner; no synthetic
    # assertion here claims that the live model follows the corrected prompt.
    waiting = await s.store.agents.request_input(**lease,
        question="Please provide the approved spending ceiling and closing approval from the truncated appendix.")
    assert waiting["status"] == "waiting_for_input"
    if recovery == "answer":
        queued = await s.store.agents.answer_input(user_id=s.owner.user_id, task_id=task["id"],
            request_id=waiting["input_requests"][0]["id"], expected_revision=waiting["revision"],
            answer="Read those details from the selected file's FINAL APPENDIX during Work.")
        assert queued["input_requests"][0]["answer"]
    else:
        cancelled = await s.store.agents.control(user_id=s.owner.user_id, task_id=task["id"],
            expected_revision=waiting["revision"], action="cancel")
        queued = await s.store.agents.control(user_id=s.owner.user_id, task_id=task["id"],
            expected_revision=cancelled["revision"], action="rerun")
        assert queued["input_requests"] == []
    assert queued["id"] == task["id"] and queued["file_inputs"] == task["file_inputs"]
    pages = []
    plan = "1. Read the selected brief's FINAL APPENDIX in Work.\n2. Prepare and save the requested checklist."

    async def respond():
        payload = json.loads(s.provider_requests[-1].content)
        system = payload["messages"][0]["content"]
        if system.startswith("You create concise agent titles."):
            return
        capabilities = [message for message in payload["messages"]
                        if AGENT_PLAN_FILE_READS_SYSTEM in message["content"]]
        if system.startswith(AGENT_PLAN_SYSTEM):
            assert payload["think"] is False and not payload.get("tools")
            assert len(capabilities) == 1 and capabilities[0]["role"] == "system"
            metadata = json.JSONDecoder().raw_decode(capabilities[0]["content"].split(AGENT_PLAN_FILE_READS_SYSTEM, 1)[1])[0]
            assert [item["file_id"] for item in metadata] == ["chosen-input", "supplies"]
            assert metadata[0]["truncated"] and metadata[0]["total_chars"] == 49222
            assert metadata[0]["chars"] < 40000 and not metadata[1]["truncated"]
            assert "MOSS-7Q4-RIVER" not in json.dumps(payload)
            s.responses.append(_answer(plan))
        elif system.startswith(AGENT_RESEARCH_SYSTEM):
            assert capabilities == [] and "think" not in payload
            assert "read_selected_file" in {item["function"]["name"] for item in payload["tools"]}
            messages = [message for message in payload["messages"] if message["role"] == "tool"]
            if not messages:
                s.responses.append(_read_call(offset=40000, limit=6000))
                return
            result = json.loads(messages[-1]["content"])
            if "start" in result:
                assert result["text"] == brief[result["start"]:result["end"]]
                pages.append(result)
                if result["has_more"]:
                    s.responses.append(_read_call(offset=result["next_offset"], limit=6000))
                else:
                    text = "".join(page["text"] for page in pages)
                    for fact in ("472.35", "Wednesday", "MOSS-7Q4-RIVER", "2026-11-23"):
                        assert fact in text
                    s.responses.append(_file_call(filename="garden-checklist.md", content=text))
            else:
                s.responses.append(_answer("Saved the inspected appendix checklist: " + result["download_url"]))
        else:
            assert system.startswith(AGENT_REVIEW_SYSTEM) and capabilities == []
            assert {item["function"]["name"] for item in payload["tools"]} == {"create_file", "read_output_file", "read_selected_file", "search_selected_file", "calculate"}
            objective = json.loads(next(message["content"] for message in reversed(payload["messages"])
                                        if message["role"] == "user"))
            s.responses.append(_answer(objective["saved_work"]["research"]))

    s.on_chat = respond
    assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and saved["id"] == task["id"]
    assert saved["steps"][0]["result"] == plan and saved["file_inputs"] == task["file_inputs"]
    assert len(pages) >= 2 and pages[0]["start"] == 40000 and pages[-1]["end"] == len(brief)
    assert all(before["next_offset"] == after["start"] for before, after in pairwise(pages))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        downloaded = await client.get(saved["outputs"][0]["download_url"])
    assert downloaded.status_code == 200 and downloaded.text == brief[40000:]
    assert not s.tool_requests and not s.responses
    assert len(await s.store.agents.list(user_id=s.owner.user_id)) == 1


async def test_selected_file_tool_reads_beyond_initial_excerpt_then_creates_owned_download(file_state):
    s = file_state
    marker = "FINAL DELIVERY: 29 crates."
    source_text = "Initial project context.\n" * 900 + marker + "\n"
    project, _path, pins = await _selected_file_context(s, selected_text=source_text)
    task = await _step(s, "research", project_id=project.project_id, file_inputs=pins)
    shared = dict(s.tools.by_name)
    marker_offset = source_text.index(marker)
    seen = []

    async def respond_to_actual_result():
        payload = json.loads(s.provider_requests[-1].content)
        tool_messages = [message for message in payload["messages"] if message["role"] == "tool"]
        if not tool_messages:
            excerpt = next(message for message in payload["messages"]
                           if message["content"].startswith("User-selected file excerpts"))
            initial = json.loads(excerpt["content"].split("\n")[1])[0]
            assert initial["truncated"] and marker not in initial["text"]
            spec = next(item["function"] for item in payload["tools"]
                        if item["function"]["name"] == "read_selected_file")
            assert set(spec["parameters"]["properties"]) == {"file_id", "offset", "limit"}
            s.responses.append(_read_call(offset=marker_offset, limit=100))
        elif len(tool_messages) == 1:
            data = json.loads(tool_messages[-1]["content"])
            assert data["text"] == source_text[data["start"]:data["end"]]
            assert data["start"] == marker_offset and marker in data["text"]
            assert data["total_chars"] == len(source_text) and not data["has_more"]
            assert data["next_offset"] is None and len(tool_messages[-1]["content"]) <= 5000
            seen.append(data)
            s.responses.append(_file_call(content=data["text"]))
        else:
            s.responses.append(_answer("The final delivery section is saved."))

    s.on_chat = respond_to_actual_result
    assert await s.executor(task, "research") == "The final delivery section is saved."
    assert len(seen) == 1 and not s.tool_requests and s.tools.by_name == shared
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        downloaded = await client.get(saved["outputs"][0]["download_url"])
    assert downloaded.status_code == 200 and downloaded.text == seen[0]["text"]
    events = [row for row in await _activity(s, task) if row["kind"] == "tool"]
    assert [(row["tool"], row["state"]) for row in events] == [
        ("read_selected_file", "completed"), ("create_file", "completed"),
    ]
    assert marker not in json.dumps(events) and "chosen-input" not in json.dumps(events)


@pytest.mark.parametrize("file_id,arguments", [
    ("unselected-input", {}), ("unknown-input", {}),
    ("chosen-input", {"offset": -1}), ("chosen-input", {"offset": True}),
    ("chosen-input", {"offset": 500_001}), ("chosen-input", {"limit": 6001}),
    ("chosen-input", {"path": "/unselected/secret"}),
])
async def test_selected_read_dispatch_refuses_unselected_files_and_invalid_arguments(file_state, file_id, arguments):
    s = file_state
    project, _path, pins = await _selected_file_context(s)
    task = await _step(s, "research", project_id=project.project_id, file_inputs=pins)
    s.responses.extend([_read_call(file_id, **arguments), _answer("Explained the unavailable read.")])
    assert await s.executor(task, "research") == "Explained the unavailable read."
    result = json.loads(_content_requests(s)[1]["messages"][-1]["content"])
    assert result.get("error") and "Unselected private business detail" not in json.dumps(result)
    tools = [row for row in await _activity(s, task) if row["kind"] == "tool"]
    assert [(row["tool"], row["state"]) for row in tools] == [("read_selected_file", "failed")]
    assert not s.tool_requests


async def test_selected_read_is_not_available_to_tasks_without_selected_files(file_state):
    s = file_state
    task = await _step(s, "research")
    s.responses.append(_read_call())
    with pytest.raises(AgentDispatchStoppedError, match="tool is unavailable"):
        await s.executor(task, "research")
    assert "read_selected_file" not in {item["function"]["name"]
                                        for item in _content_requests(s)[0]["tools"]}
    assert not s.tool_requests and not [row for row in await _activity(s, task) if row["kind"] == "tool"]


@pytest.mark.parametrize("kind", ["account", "model", "pause", "bots", "digest"])
async def test_selected_read_rechecks_local_model_and_live_authority_before_delivery(file_state, kind):
    s = file_state
    project, _path, pins = await _selected_file_context(s)
    task = await _step(s, "research", project_id=project.project_id, file_inputs=pins)
    s.responses.append(_read_call())

    async def revoke():
        if s.show_reads == 3:
            await _revoke(s, task, kind)

    if kind == "digest":
        async def change_digest():
            if s.tag_reads == 3:
                s.installed[0]["digest"] = "b" * 64
        s.on_tags = change_digest
    else:
        s.on_show = revoke
    with pytest.raises((AgentDispatchStoppedError, AgentTaskError)):
        await s.executor(task, "research")
    assert len(_content_requests(s)) == 1 and not s.tool_requests
    # Revoking the account also correctly denies its public history API.
    assert not s.store._conn.execute(
        "SELECT 1 FROM app_agent_events WHERE task_id=? AND kind='tool'", (task["id"],),
    ).fetchall()


async def test_selected_read_charges_existing_operation_allowance_before_dispatch(file_state):
    s = file_state
    project, _path, pins = await _selected_file_context(s)
    task = await _step(s, "research", project_id=project.project_id, file_inputs=pins, max_operations=3)
    s.responses.append(_read_call())
    with pytest.raises(AgentTaskError, match="operation allowance"):
        await s.executor(task, "research")
    assert len(_content_requests(s)) == 1 and not s.tool_requests
    assert not [row for row in await _activity(s, task) if row["kind"] == "tool"]


async def test_selected_read_callbacks_expire_when_work_scope_finishes(file_state):
    from audrey.tools.agent_file_reads import agent_file_read_handler

    s = file_state
    project, _path, pins = await _selected_file_context(s)
    task = await _step(s, "research", project_id=project.project_id, file_inputs=pins)
    release = asyncio.Event()
    captured = {}

    async def later():
        await release.wait()
        return await captured["handler"]({"file_id": "chosen-input"})

    async def runner(*_args, **_kwargs):
        captured["handler"] = agent_file_read_handler(user_id=s.owner.storage_namespace)
        captured["child"] = asyncio.create_task(later())
        return ReactResult(content="Finished without further file reads.", tool_rounds=0, done_reason="stop")

    executor = ResearchAgentExecutor(s.app, client_factory=s.executor.client_factory, react_runner=runner)
    assert await executor(task, "research") == "Finished without further file reads."
    release.set()
    with pytest.raises(AgentDispatchStoppedError, match="stopped"):
        await captured["child"]
    with pytest.raises(AgentDispatchStoppedError, match="stopped"):
        await captured["handler"]({"file_id": "chosen-input"})
    assert not s.tool_requests


async def test_selected_input_and_generated_output_share_fenced_publication_without_nested_lock(file_state):
    s = file_state
    project, _path, pins = await _selected_file_context(s)
    task = await _step(s, "research", project_id=project.project_id, file_inputs=pins)
    s.responses.extend([_file_call(content="Requested quantity: 17 boxes."), _answer("The requested file is saved.")])
    result = await s.executor(task, "research")
    assert result == "The requested file is saved." and not s.tool_requests
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["file_inputs"]["current"] and len(saved["outputs"]) == 1
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        downloaded = await client.get(saved["outputs"][0]["download_url"])
    assert downloaded.status_code == 200 and downloaded.text == "Requested quantity: 17 boxes."


@pytest.mark.parametrize("timing", ["before", "response", "checkpoint"])
async def test_selected_file_changes_block_model_tool_and_checkpoint_delivery(file_state, timing):
    s = file_state
    project, path, pins = await _selected_file_context(s)
    task = await _step(s, "research", project_id=project.project_id, file_inputs=pins)
    s.responses.extend([_file_call(), _answer("Late output.")])
    if timing == "before":
        path.write_text("Changed source before generation.")
    elif timing == "response":
        async def changed():
            path.write_text("Changed source during model generation.")
        s.on_chat = changed
    if timing != "checkpoint":
        with pytest.raises((AgentTaskError, AgentDispatchStoppedError)):
            await s.executor(task, "research")
        assert len(_content_requests(s)) == (0 if timing == "before" else 1)
    else:
        s.responses[:] = [_answer("Completed work before a source change.")]
        result = await s.executor(task, "research")
        path.write_text("Changed source before checkpoint publication.")
        with pytest.raises(AgentTaskError, match="Selected files"):
            await s.store.agents.checkpoint(task_id=task["id"], lease_token=task["lease_token"],
                fence=task["fence"], step_id="research", result=result)
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert not saved["file_inputs"]["current"] and not saved.get("outputs")
    assert not saved["steps"][1]["result"] and not s.tool_requests


async def test_file_input_api_uses_ids_only_and_returns_metadata_without_source_bodies(file_state):
    s = file_state
    project, path, _pins = await _selected_file_context(s)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        payload = {"objective": "Create the requested packing list.", "request_id": "selected-api",
                   "project_id": project.project_id, "file_ids": ["chosen-input"]}
        response = await client.post("/api/agents", json=payload)
        assert response.status_code == 201, response.text
        task = response.json()
        assert task["file_inputs"] == {"current": True, "files": [{
            "file_id": "chosen-input", "filename": "chosen-input.txt", "artifact": "text",
            "chars": len(path.read_text()), "total_chars": len(path.read_text()), "truncated": False, "origin": "upload",
        }]}
        assert path.read_text() not in response.text
        repeated = await client.post("/api/agents", json=payload)
        assert repeated.status_code == 201 and repeated.json()["id"] == task["id"]
        changed = await client.post("/api/agents", json={**payload, "file_ids": ["unselected-input"]})
        assert changed.status_code == 409
        summary = (await client.get("/api/agents")).json()["items"][0]
        assert summary["file_inputs"] == task["file_inputs"] and path.read_text() not in json.dumps(summary)
        assert response.headers["cache-control"] == "private, no-store"
        path.write_text("Source has changed.")
        assert not (await client.get(f"/api/agents/{task['id']}")).json()["file_inputs"]["current"]


async def _activity(state, task):
    page = await state.store.agents.events(user_id=state.owner.user_id, task_id=task["id"], limit=100)
    return list(reversed(page["items"]))


async def test_activity_tracks_actual_title_model_web_and_native_invocations(file_state):
    s = file_state
    task = await _step(s, "research", generated_title=False)
    s.responses.extend([
        _search(), _search("web_fetch"), _file_call(),
        _answer("Secret report text must not enter activity.", prompt_eval_count=23),
    ])
    observed = []

    async def in_transport():
        latest = (await _activity(s, task))[-1]
        assert latest["state"] == "started"
        assert latest.get("model") == (_MODEL if latest["kind"] == "model" else None)
        observed.append((latest["kind"], latest["stage"], latest["tool"]))

    s.on_chat = s.on_tool = in_transport
    assert await s.executor(task, "research") == "Secret report text must not enter activity.\n\nSelected public sources:\n- " + _PUBLIC_URL
    events = await _activity(s, task)
    dispatched = [row for row in events if row["kind"] != "stage"]
    assert [(row["kind"], row["stage"], row["tool"], row["state"]) for row in dispatched] == [
        ("model", "title", None, "completed"),
        ("model", "research", None, "completed"),
        ("tool", "research", "web_search", "completed"),
        ("model", "research", None, "completed"),
        ("tool", "research", "web_fetch", "completed"),
        ("model", "research", None, "completed"),
        ("tool", "research", "create_file", "completed"),
        ("model", "research", None, "completed"),
    ]
    assert len(observed) == 7  # Five model transports and two HTTP tools; native file has no HTTP.
    assert all(row["model"] == _MODEL if row["kind"] == "model" else "model" not in row for row in events)
    assert dispatched[-1]["input_tokens"] == 23 and dispatched[-1]["output_tokens"] == 7
    assert all(type(row["duration_ms"]) is int and row["duration_ms"] >= 0 for row in dispatched)
    assert all(row["finished_at"] and row["attempt"] == task["attempts"] for row in dispatched)
    serialized = json.dumps(events)
    for secret in ("Secret report", _PUBLIC_URL, "task-notes.md", "Useful task output", task["objective"]):
        assert secret not in serialized
    assert len(await s.files_db.list_user(s.owner.storage_namespace)) == 1
    # Two stage reservations, one title, four model calls and three tools.
    assert s.store._conn.execute("SELECT operations FROM app_agent_tasks").fetchone()[0] == 10


@pytest.mark.parametrize("failure", ["length", "usage", "empty", "transport"])
async def test_activity_model_failures_are_safe_terminal_rows(state, failure):
    task = await _step(state)
    if failure == "length":
        state.responses.append(_answer("Sensitive partial response", done_reason="length"))
    elif failure == "usage":
        state.responses.append({"done": True, "message": {"content": "Sensitive unmeasured response"}})
    elif failure == "empty":
        state.responses.append(_answer("", message={"thinking": "Sensitive hidden reasoning"}))
    else:
        async def broken():
            raise httpx.ConnectError("Sensitive provider URL and body")
        state.on_chat = broken
    with pytest.raises((AgentDispatchStoppedError, GenerationUsageError, OllamaError)):
        await state.executor(task, "plan")
    models = [row for row in await _activity(state, task) if row["kind"] == "model"]
    assert len(models) == 1 and models[0]["state"] == "failed"
    assert models[0]["model"] == _MODEL
    assert models[0]["input_tokens"] is None
    assert models[0]["output_tokens"] == (7 if failure in {"length", "empty"} else None)
    assert models[0]["duration_ms"] >= 0 and "Sensitive" not in json.dumps(models)


async def test_activity_optional_title_failure_does_not_mark_useful_model_failed(state):
    task = await _step(state, generated_title=False)
    state.title_responses.append(_answer("Sensitive partial title", done_reason="length"))
    assert await state.executor(task, "plan") == "Grounded report."
    models = [row for row in await _activity(state, task) if row["kind"] == "model"]
    assert [(row["stage"], row["state"]) for row in models] == [("title", "failed"), ("plan", "completed")]
    assert "Sensitive" not in json.dumps(models)


@pytest.mark.parametrize("failure", ["timeout", "network", "native_arguments"])
async def test_activity_tool_failures_follow_real_dispatch_outcome(file_state, failure):
    s = file_state
    task = await _step(s, "research")
    if failure == "native_arguments":
        s.responses.extend([_file_call(format="exe"), _answer("Explained the unavailable output.")])
        tool = "create_file"
    else:
        async def broken():
            error = httpx.ReadTimeout if failure == "timeout" else httpx.ConnectError
            raise error("Sensitive URL and error")
        s.on_tool = broken
        s.responses.extend([_search(), _answer("Explained the unavailable source.")])
        tool = "web_search"
    await s.executor(task, "research")
    tools = [row for row in await _activity(s, task) if row["kind"] == "tool"]
    assert len(tools) == 1 and tools[0]["tool"] == tool and tools[0]["state"] == "failed"
    assert tools[0]["duration_ms"] >= 0 and tools[0]["input_tokens"] is None
    assert "Sensitive" not in json.dumps(tools)


@pytest.mark.parametrize("name,args", [("memory_recall", {}), ("unknown_secret_tool", {}), ("web_search", "not JSON")])
async def test_activity_never_reports_blocked_or_uninvoked_tools(state, name, args):
    task = await _step(state, "research")
    state.responses.extend([
        _answer("", message={"tool_calls": [{"function": {"name": name, "arguments": args}}]}),
        _answer("Handled invalid tool arguments."),
    ])
    if name == "web_search":
        with pytest.raises(OllamaError, match="Invalid agent tool arguments"):
            await state.executor(task, "research")
    else:
        with pytest.raises(AgentDispatchStoppedError, match="unavailable"):
            await state.executor(task, "research")
    assert not state.tool_requests
    assert not [row for row in await _activity(state, task) if row["kind"] == "tool"]


@pytest.mark.parametrize("transport", ["model", "tool"])
async def test_activity_pause_during_transport_prevents_late_success(state, transport):
    task = await _step(state, "research")

    async def pause():
        await _revoke(state, task, "pause")

    if transport == "model":
        state.on_chat = pause
    else:
        state.responses.append(_search())
        state.on_tool = pause
    with pytest.raises((AgentTaskError, AgentDispatchStoppedError)):
        await state.executor(task, "research")
    events = await _activity(state, task)
    pending = [row for row in events if row["kind"] == transport]
    assert pending and pending[-1]["state"] == "interrupted"
    assert not [row for row in events if row["state"] == "started"]


async def test_activity_inherited_model_callback_expires_before_content_dispatch(state):
    task = await _step(state, "research")
    release = asyncio.Event()
    escaped = []

    async def runner(local, *_args, **_kwargs):
        async def late():
            await release.wait()
            return await local.chat(model=_MODEL, messages=[{"role": "user", "content": "Late secret"}])
        escaped.append(asyncio.create_task(late()))
        return ReactResult(content="Saved result.", tool_rounds=0, done_reason="stop", retrieved=[])

    state.executor.react_runner = runner
    assert await state.executor(task, "research") == "Saved result."
    release.set()
    with pytest.raises(AgentDispatchStoppedError, match="stopped"):
        await escaped[0]
    assert not _content_requests(state)
    assert not [row for row in await _activity(state, task) if row["kind"] == "model"]


@pytest.mark.parametrize("entered", [False, True])
async def test_activity_inherited_tool_observer_cannot_outlive_its_scope(entered):
    ready, release = asyncio.Event(), asyncio.Event()
    starts, finishes = [], []

    async def check(_name):
        return None

    async def start(name):
        starts.append(name)
        return 1

    async def finish(seq, failed, duration_ms):
        finishes.append((seq, failed, duration_ms))

    async def late():
        if not entered:
            ready.set()
            await release.wait()
        async with agent_tool_execution("web_search") as outcome:
            ready.set()
            await release.wait()
            outcome(False)

    with agent_dispatch_scope(check, start=start, finish=finish):
        child = asyncio.create_task(late())
        await ready.wait()
    release.set()
    with pytest.raises(AgentDispatchStoppedError, match="stopped"):
        await child
    assert starts == (["web_search"] if entered else [])
    assert not finishes


@pytest.mark.parametrize("provider,value,expected", [
    ("prompt_eval_count", True, None),
    ("prompt_eval_count", -1, None),
    ("prompt_eval_count", 2**53, None),
    ("eval_count", 2**53, None),
    ("eval_count", 2**53 - 1, 2**53 - 1),
])
async def test_activity_unknown_or_unsafe_token_counts_do_not_invent_measurements(state, provider, value, expected):
    task = await _step(state)
    state.responses.append(_answer(**{provider: value}))
    assert await state.executor(task, "plan") == "Grounded report."
    event = next(row for row in await _activity(state, task) if row["kind"] == "model")
    field = "input_tokens" if provider == "prompt_eval_count" else "output_tokens"
    assert event[field] == expected and event["state"] == "completed"
