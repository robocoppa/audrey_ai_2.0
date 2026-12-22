"""Exercise the shipped Private chat routes with only Ollama's HTTP replies simulated."""

import json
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
from audrey.pipeline.fair_gate import FairLocalGate
from audrey.pipeline.run_events import RunEventContext, RunFinishedEvent, ToolCallFinishedEvent
from audrey.processing_policy import ProcessingPolicyError
from audrey.routes.inflight import UserInflightRegistry
from audrey.routes.openai.pipeline import _stream_via_pipeline
from audrey.routes.openai.schemas import ChatCompletionRequest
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


@pytest.mark.parametrize(("question", "calculator", "expected"), [
    ("How many tickets are in 23 boxes of 17 tickets each?", True, [ROUTER, CHAT, CHAT]),
    ("Compare staging measurements with results from a debug build.", False, [CHAT]),
    ("Complete this function:\ndef double(n):\n    pass", False, [CODE]),
], ids=["general-with-calculator", "reasoning", "code"])
async def test_private_chat_uses_one_local_writer(private_cfg, monkeypatch, question, calculator, expected):
    cfg = private_cfg
    raw = cfg.raw
    private = next(model for model in configured_models(cfg) if model.id == "private")
    assert (private.mode, private.protocol_model) == ("local", "audrey_fast")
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
        calls.append(body["model"])
        message = {"content": "Finished."}
        if body["model"] == ROUTER:
            message = {"content": json.dumps({"task": "general", "confidence": 1.0})}
        else:
            assert {tool["function"]["name"] for tool in body["tools"]} == {"calculate", "create_file"}
        if calculator and body["model"] != ROUTER:
            results = [m for m in body["messages"] if m["role"] == "tool"]
            if not results:
                function = {"name": "calculate", "arguments": {"expression": "23 * 17"}}
                message = {"content": "", "tool_calls": [{"function": function}]}
            else:
                [result] = results
                assert result["tool_name"] == "calculate"
                assert json.loads(result["content"])["result"] == "391"
                message = {"content": "391 tickets."}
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
    messages = [{"role": "user", "content": question}]
    payload = ChatCompletionRequest(model=private.protocol_model, messages=messages, stream=True)
    async with runtime.scope(app) as view:
        assert "deep_panel_local" not in view.state.cfg.raw
        assert "deep_panel_local" in cfg.raw
        for task, writer in (("general", CHAT), ("reasoning", CHAT), ("code", CODE)):
            assert [candidate.name for candidate in view.state.registry.candidates(task)] == [writer]
        view.state.health.record_failure(expected[-1], "in cooldown")
        handlers = make_private_tool_handlers(view, owner)
        with private_tool_scope(user_id=owner.storage_namespace, handlers=handlers):
            frames = [frame async for frame in _stream_via_pipeline(
                view, payload, messages, {}, user_id=owner.storage_namespace,
                conversation_id=context.conversation_id, user_turn_text=question,
                event_context=context, model_tools=view.state.tools,
            )]

    assert calls == expected
    assert isinstance(events[-1], RunFinishedEvent) and events[-1].status == "succeeded"
    assert events[-1].concrete_model == expected[-1]
    statuses = [event.status for event in events if isinstance(event, ToolCallFinishedEvent)]
    assert statuses == (["succeeded"] if calculator else [])
    assert ("391 tickets." if calculator else "Finished.") in "".join(frames)
