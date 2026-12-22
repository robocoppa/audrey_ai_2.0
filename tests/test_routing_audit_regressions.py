"""Request-level routing and planner scheduling regressions; no model server."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from audrey.config import get_config
from audrey.models.health import HealthTracker
from audrey.models.registry import ModelRegistry
from audrey.pipeline import graph as graph_module
from audrey.pipeline.classify import DEFAULT_ROUTER_MODEL, classify_with_registry
from audrey.pipeline.fair_gate import FairLocalGate
from audrey.processing_policy import ProcessingPolicyError
from audrey.routes.openai import pipeline as route_pipeline
from audrey.tools.discovery import ToolRegistry


def _graph():
    cfg = deepcopy(get_config())
    gate = FairLocalGate(concurrency=1)
    compiled = graph_module.build_graph(
        cfg, object(), ModelRegistry(cfg), HealthTracker(), gate,
        ToolRegistry(), object(),
    )
    return cfg, gate, compiled


async def test_graph_skips_optional_router_under_contention_and_keeps_weak_keyword():
    _cfg, gate, compiled = _graph()
    prompt = "Please help me learn more about the history and uses of Python in schools."
    async with gate.acquire("worker", location="local", user_id="alice"):
        result = await compiled.nodes["classify"].bound.ainvoke({
            "messages": [{"role": "user", "content": prompt}], "user_id": "bob",
        })
        assert result["classify_reason"] == "fallback_keyword:code_weak"
        assert result["task_type"] == "code"
        assert gate.pressure_snapshot()["in_use"] == 1
        assert not gate.snapshot()


async def _route(gate, chat, *, timeout_s=2):
    prompt = "Tell me about Iceland."
    return await classify_with_registry(
        SimpleNamespace(chat=chat), user_text=prompt,
        messages=[{"role": "user", "content": prompt}],
        router_cfg={"timeout_s": timeout_s, "max_failures_before_fallback": 2},
        gate=gate, user_id="bob",
    )


async def test_router_holds_local_slot_and_yields_to_waiting_work_before_retry():
    gate = FairLocalGate()
    admitted = asyncio.Event()
    release = asyncio.Event()

    async def malformed(**kwargs):
        admitted.set()
        await release.wait()
        return {"message": {"content": "invalid"}}

    chat = AsyncMock(side_effect=malformed)
    task = asyncio.create_task(_route(gate, chat))
    await asyncio.wait_for(admitted.wait(), 1)
    assert gate.pressure_snapshot()["in_use"] == 1
    assert gate._last_granted["interactive"] == "bob"
    release.set()
    async with gate.acquire("writer", location="local", user_id="alice"):
        assert await task == ("general", "fallback:general", 0.25)
    chat.assert_awaited_once()
    assert gate.pressure_snapshot()["in_use"] == 0


async def test_router_deadline_falls_back_once_and_releases_the_gpu():
    gate = FairLocalGate()

    async def slow(**kwargs):
        await asyncio.Event().wait()

    chat = AsyncMock(side_effect=slow)
    assert await _route(gate, chat, timeout_s=0.01) == ("general", "fallback:general", 0.25)
    chat.assert_awaited_once()
    assert gate.pressure_snapshot()["in_use"] == 0


@pytest.mark.parametrize("code", [
    "private_model_unavailable", "local_model_digest_mismatch", "local_model_remote",
])
async def test_optional_router_can_skip_private_transport_failure_only(code):
    gate = FairLocalGate()
    chat = AsyncMock(side_effect=ProcessingPolicyError(code))
    if code == "private_model_unavailable":
        assert await _route(gate, chat) == ("general", "fallback:general", 0.25)
    else:
        with pytest.raises(ProcessingPolicyError) as error:
            await _route(gate, chat)
        assert error.value.code == code
    chat.assert_awaited_once()
    assert gate.pressure_snapshot()["in_use"] == 0


async def test_greeting_does_not_purchase_a_panel_after_a_successful_fast_reply(monkeypatch):
    cfg, _gate, compiled = _graph()
    cfg.raw["agentic"]["memory"]["enabled"] = False
    calls = []

    async def fast(*args, **kwargs):
        calls.append(kwargs)
        return "local", {"message": {"content": "Hello!"}, "done_reason": "stop"}

    async def unexpected(*args, **kwargs):
        pytest.fail("A completed greeting must not start a planner or deep panel")

    monkeypatch.setattr(graph_module, "run_fast_path", fast)
    monkeypatch.setattr(graph_module, "planner_plan", unexpected)
    monkeypatch.setattr(graph_module, "run_panel", unexpected)
    result = await compiled.ainvoke({
        "virtual_model": "audrey_auto",
        "messages": [{"role": "user", "content": "Hello"}],
    })

    assert len(calls) == 1
    assert result["classify_reason"] == "short_skip:general"
    assert result["content"] == "Hello!"
    assert result["mode"] == "fast"
    assert result["request_prompt_tokens"] == 1
    # Audrey's timestamp is still injected, but isn't mistaken for user context.
    assert result["messages"][0]["content"].startswith("Current server date and time:")


async def test_original_request_size_keeps_prior_context_and_native_transcript():
    _cfg, _gate, compiled = _graph()
    node = compiled.nodes["datetime"].bound
    history = [{"role": "assistant", "content": "Background " * 40},
               {"role": "user", "content": "Yes"}]
    ordinary = await node.ainvoke({"messages": history})
    assert ordinary["request_prompt_tokens"] > 8

    native = await node.ainvoke({
        "messages": [{"role": "system", "content": "Server instructions " * 40},
                     {"role": "user", "content": "Hello"}],
        "routing_messages": [{"role": "user", "content": "Hello"}],
    })
    assert native["request_prompt_tokens"] == 1


async def test_graph_planner_carries_the_request_gate_and_owner(monkeypatch):
    cfg, gate, compiled = _graph()
    cfg.router.pop("model")
    calls = []

    async def planner(*args, **kwargs):
        calls.append(kwargs)
        return ["one focused question"]

    monkeypatch.setattr(graph_module, "planner_plan", planner)
    result = await compiled.nodes["planner"].bound.ainvoke({
        "virtual_model": "audrey_deep", "prompt_tokens": 500,
        "messages": [{"role": "user", "content": "Plan this work"}],
        "user_id": "owner@example.com",
    })
    assert result["subtasks"] == ["one focused question"]
    assert calls[0]["gate"] is gate
    assert calls[0]["user_id"] == "owner@example.com"
    assert calls[0]["planner_model"] == DEFAULT_ROUTER_MODEL


async def test_stream_planner_carries_the_request_gate_and_owner(monkeypatch):
    gate = FairLocalGate(concurrency=1)
    calls = []

    async def planner(*args, **kwargs):
        calls.append(kwargs)
        return ["one focused question"]

    monkeypatch.setattr(route_pipeline, "planner_plan", planner)
    _messages, subtasks = await route_pipeline._phase_thinking(
        ollama=object(), tools=ToolRegistry(), http=object(), model_tools=ToolRegistry(),
        user_id="owner@example.com", messages=[{"role": "user", "content": "Plan this work"}],
        memory_enabled=False, memory_top_k=3, memory_timeout_s=5,
        planning_enabled=True, planning_min_tokens=40, planning_max_subtasks=3,
        prompt_tokens=500, router_cfg={}, gate=gate,
    )
    assert subtasks == ["one focused question"]
    assert calls[0]["gate"] is gate
    assert calls[0]["user_id"] == "owner@example.com"
    assert calls[0]["planner_model"] == DEFAULT_ROUTER_MODEL
