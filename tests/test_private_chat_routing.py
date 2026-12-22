"""Exercise the shipped Private chat routes with only Ollama's HTTP replies simulated."""

import asyncio
import json
from contextlib import aclosing
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml

from audrey import private_processing
from audrey.config import Config, EnvOverrides
from audrey.identity import Principal
from audrey.model_catalog import configured_models
from audrey.models.health import HealthTracker
from audrey.models.ollama import OllamaClient
from audrey.pipeline.agui import AgUiRunEventAdapter
from audrey.pipeline.fair_gate import FairLocalGate
from audrey.pipeline.prompts import PRIVATE_EVIDENCE_GUIDANCE
from audrey.pipeline.run_events import (
    RunEventContext,
    RunFinishedEvent,
    StageFinishedEvent,
    ToolCallFinishedEvent,
)
from audrey.processing_policy import ProcessingPolicyError
from audrey.routes.inflight import UserInflightRegistry
from audrey.routes.openai.pipeline import _stream_via_pipeline
from audrey.routes.openai.schemas import ChatCompletionRequest
from audrey.scheduling import local_workload
from audrey.tools.calculator import CalculateRequest
from audrey.tools.discovery import ToolRegistry, ToolSpec
from audrey.tools.private_dispatch import private_tool_scope
from audrey.tools.private_handlers import make_private_tool_handlers

ROUTER, CHAT, CODE = "qwen3.5:4b", "qwen4:latest", "qwen3.8:latest"


@pytest.fixture
def private_cfg():
    raw = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())
    return Config(raw, EnvOverrides(_env_file=None, OLLAMA_HOST="http://ollama:11434"))


@pytest.mark.parametrize("writer", [None, "unlisted:latest", "glm-5.4:cloud"])
async def test_private_invalid_writer_refused_before_transport(private_cfg, writer, monkeypatch):
    private_cfg.raw["private_processing"]["code_model"] = writer
    monkeypatch.setattr(private_processing, "OllamaClient", lambda *_a, **_kw: pytest.fail("Unexpected I/O"))
    with pytest.raises(ProcessingPolicyError):
        await private_processing.prepare_native_private_runtime(SimpleNamespace(state=SimpleNamespace(cfg=private_cfg)))


@pytest.mark.parametrize(("question", "calculator", "fault", "expected"), [
    ("How many tickets are in 23 boxes of 17 tickets each?", True, None, [ROUTER, CODE, CHAT, CHAT, CHAT]),
    ("How many tickets are in 23 boxes of 17 tickets each?", True, "router-timeout", [ROUTER, CODE, CHAT, CHAT, CHAT]),
    ("How many tickets are in 23 boxes of 17 tickets each?", True, "busy", [CODE, CHAT, CHAT, CHAT]),
    ("Compare staging measurements with results from a debug build.", False, None, [CODE, CHAT, CHAT]),
    ("Complete this function:\ndef double(n):\n    pass", False, None, [CHAT, CODE, CODE]),
    ("Review this function:\ndef double(n):\n    return n + n", False, None, [CODE, CHAT, CHAT]),
    ("How many tickets are in 23 boxes of 17 tickets each?", True, "cooldown", [ROUTER, CODE, CODE, CODE]),
    ("Compare these measurements.", False, "changed-pin", [CODE]),
    ("Compare these measurements.", False, "synth-timeout", [CODE, CHAT, CHAT, CODE]),
    ("Compare these measurements.", False, "both-timeout", [CODE, CHAT, CHAT, CODE]),
    ("Compare these measurements.", False, "synth-pin", [CODE, CHAT]),
    ("Compare these measurements.", False, "synth-interrupted", [CODE, CHAT, CHAT]),
    ("Compare these measurements.", False, "empty-drafts", [CODE, CHAT]),
], ids=["general-with-calculator", "router-timeout", "busy", "reasoning", "code", "review", "verified-fallback", "changed-pin",
        "synth-timeout", "both-timeout", "synth-pin", "synth-interrupted", "empty-drafts"])
async def test_private_chat_synthesizes_verified_local_drafts(
    private_cfg, monkeypatch, caplog, question, calculator, fault, expected,
):
    cfg = private_cfg
    raw = cfg.raw
    private = next(model for model in configured_models(cfg) if model.id == "private")
    assert (private.mode, private.protocol_model) == ("local", "audrey_local")
    assert "private" in private.capabilities
    assert raw["private_processing"]["chat_model"] == CHAT
    assert raw["private_processing"]["code_model"] == CODE
    embed = raw["text_embedding"]
    pins = {ROUTER: "a" * 64, CHAT: "b" * 64, CODE: "c" * 64, embed["model"]: embed["digest"]}
    calls = []

    def respond(request):
        assert request.url.host == "ollama"
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [
                {"name": name, "digest": digest} for name, digest in pins.items()
            ]})
        if request.url.path == "/api/show":
            return httpx.Response(200, json={
                "details": {"format": "gguf"}, "capabilities": ["completion", "tools"],
                "model_info": {"general.architecture": "qwen", "general.parameter_count": 100},
            })
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        calls.append(body)
        if fault == "router-timeout" and body["model"] == ROUTER:
            raise httpx.ReadTimeout("router unavailable", request=request)
        if body["stream"] and (fault == "both-timeout" or (fault == "synth-timeout" and body["model"] == CHAT)):
            raise httpx.ReadTimeout("sensitive provider response", request=request)
        if body["stream"] and fault == "synth-interrupted":
            return httpx.Response(200, text='{"message":{"content":"Partial answer"}}\n{"error":"sensitive provider response"}\n')
        if fault == "empty-drafts":
            return httpx.Response(200, json={"message": {"content": ""}, "done": True})
        if fault == "synth-pin" and body["model"] == CHAT:
            pins[CHAT] = "f" * 64
        if fault == "changed-pin" and body["model"] == CODE:
            # Swap the second draft's tag after the initial roster verification.
            pins[CHAT] = "f" * 64
        message = {"content": f"Independent answer by {body['model']}"}
        if body["model"] == ROUTER:
            message = {"content": json.dumps({"task": "general", "confidence": 1.0})}
        elif body["stream"]:
            message = {"content": "391 tickets." if calculator else "Finished."}
        elif calculator and body.get("tools"):
            results = [m for m in body["messages"] if m["role"] == "tool"]
            if not results:
                function = {"name": "calculate", "arguments": {"expression": "23 * 17"}}
                message = {"content": "", "tool_calls": [{"function": function}]}
            else:
                [result] = results
                assert result["tool_name"] == "calculate"
                assert json.loads(result["content"])["result"] == "391"
                message["content"] += " with 391 tickets."
        return httpx.Response(200, json={"message": message, "done": True})

    def client(url, **kwargs):
        kwargs["transport"] = httpx.MockTransport(respond)
        return OllamaClient(url, **kwargs)

    monkeypatch.setattr(private_processing, "OllamaClient", client)
    tools = ToolRegistry({"calculate": ToolSpec(
        "calculate", "Arithmetic", CalculateRequest.model_json_schema(),
        "http://custom-tools:8001", "/calculate",
    )})
    app = SimpleNamespace(state=SimpleNamespace(
        cfg=cfg, health=HealthTracker(), gate=FairLocalGate(), tools=tools,
        inflight=UserInflightRegistry(max_inflight_per_user=3),
    ))
    runtime = await private_processing.prepare_native_private_runtime(app)
    assert runtime.policy.local_models == pins
    owner = Principal("usr_test", "owner", "test", "subject", "owner@example.com",
                      "Owner", "user", "active", "test")
    events = []
    context = RunEventContext("run_test", "con_test", "msg_test", private.mode, events.append)
    messages = [
        {"role": "system", "content": PRIVATE_EVIDENCE_GUIDANCE},
        {"role": "user", "content": question},
    ]
    payload = ChatCompletionRequest(model=private.protocol_model, messages=messages, stream=True)
    async with runtime.scope(app) as view:
        isolated = view.state.cfg.raw
        assert not {"deep_panel", "deep_panel_cloud", "deep_panel_research"}.intersection(isolated)
        assert not isolated["agentic"]["planning"]["enabled"]
        assert cfg.raw["agentic"]["planning"]["enabled"]
        assert cfg.raw["deep_panel_local"]["general"]["synthesizer"] == "mistral-5-nano:latest"
        for task, writer in (("general", CHAT), ("reasoning", CHAT), ("code", CODE)):
            assert [candidate.name for candidate in view.state.registry.candidates(task)] == [writer]
            peer = CHAT if writer == CODE else CODE
            assert isolated["deep_panel_local"][task] == {
                "workers": [peer, writer], "synthesizer": writer, "fallback_synth": peer,
            }
        if fault == "cooldown":
            view.state.health.record_failure(CHAT, "in cooldown")
        handlers = make_private_tool_handlers(view, owner)
        with private_tool_scope(user_id=owner.storage_namespace, handlers=handlers):
            stream = _stream_via_pipeline(
                view, payload, messages, {}, user_id=owner.storage_namespace,
                conversation_id=context.conversation_id, user_turn_text=question,
                event_context=context, model_tools=view.state.tools,
            )
            frames = []
            async with aclosing(stream):
                if fault == "busy":
                    # Private picks its panel before emitting the first frame.
                    # Hold the GPU through that decision, then let both writers run.
                    with local_workload("background"):
                        async with app.state.gate.acquire(CHAT, location="local", user_id="agent"):
                            with local_workload("interactive"):
                                async with asyncio.timeout(2):
                                    frames.append(await anext(stream))
                            assert not calls
                frames.extend([frame async for frame in stream])

    assert [call["model"] for call in calls] == expected
    failure_codes = {
        "changed-pin": "local_model_digest_mismatch", "synth-pin": "local_model_digest_mismatch",
        "both-timeout": "private_model_unavailable", "synth-interrupted": "private_model_unavailable",
        "empty-drafts": "no_usable_drafts",
    }
    if fault in failure_codes:
        assert isinstance(events[-1], RunFinishedEvent) and events[-1].status == "failed"
        assert events[-1].error_code == failure_codes[fault]
        assert "sensitive provider response" not in "".join(frames)
        assert "Independent answer" not in "".join(frames)
        if fault in {"both-timeout", "synth-pin", "synth-interrupted", "changed-pin"}:
            stage = "dispatching" if fault == "changed-pin" else "synthesizing"
            assert [e.stage for e in events if isinstance(e, StageFinishedEvent) and e.status == "failed"] == [stage]
            assert "sensitive provider response" not in caplog.text
            if fault in {"both-timeout", "synth-interrupted"}:
                adapter = AgUiRunEventAdapter(thread_id="con_test", run_id="run_test", assistant_message_id="msg_test")
                error = [item for event in events for item in adapter.adapt(event)][-1]
                assert "combining the drafts" in error.message
        return
    drafts = [call for call in calls if not call["stream"] and call["model"] != ROUTER]
    if fault == "synth-timeout":
        assert calls[-2]["messages"] == calls[-1]["messages"]
    for call in drafts:
        assert not call["stream"]
        assert question in [msg["content"] for msg in call["messages"] if msg["role"] == "user"]
        tools = {tool["function"]["name"] for tool in call.get("tools", [])}
        if call["model"] == drafts[-1]["model"]:
            assert tools == {"calculate", "create_file"}
            assert "answer directly without tools" in str(call["messages"])
        else:
            assert tools == set()
            assert "independently" in str(call["messages"])
    synth = calls[-1]
    assert synth["stream"] and not synth.get("tools")
    assert PRIVATE_EVIDENCE_GUIDANCE in str(synth["messages"])
    request = synth["messages"][-1]["content"]
    assert question in request
    for model in {call["model"] for call in drafts}:
        assert f"Independent answer by {model}" in request
    if calculator:
        assert "with 391 tickets" in request
    assert "Independent answer" not in "".join(frames)
    assert isinstance(events[-1], RunFinishedEvent) and events[-1].status == "succeeded"
    assert events[-1].concrete_model == expected[-1]
    statuses = [event.status for event in events if isinstance(event, ToolCallFinishedEvent)]
    assert statuses == (["succeeded"] if calculator else [])
    assert ("391 tickets." if calculator else "Finished.") in "".join(frames)
