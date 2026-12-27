"""Exercise the production Ollama request path without loading any weights."""

import asyncio
import json
from contextlib import aclosing
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from audrey.models import residency
from audrey.models.ollama import OllamaClient
from audrey.models.residency import GpuResidency
from audrey.processing_policy import ProcessingPolicy, ProcessingPolicyError, processing_scope

WRITER = "qwen4:latest"
PEER = "qwen3.5:4b"
SETTINGS = {
    "warm_models": [WRITER, PEER], "warm_seconds": 900, "other_seconds": 60,
    "recovery_cooldown_seconds": 600,
}
MESSAGES = [{"role": "user", "content": "synthetic prompt"}]


@pytest.mark.parametrize("invalid", [
    {"warm_models": [WRITER, WRITER]}, {"warm_models": ["other:cloud"]},
    {"warm_models": ["other:1214-cloud"]}, {"warm_models": []},
    {"warm_seconds": -1}, {"other_seconds": False}, {"recovery_cooldown_seconds": 0},
])
def test_invalid_settings(invalid):
    with pytest.raises(ValidationError):
        GpuResidency.model_validate({**SETTINGS, **invalid})


def _row(tag, vram):
    return {"name": tag, "size": 100, "size_vram": vram}


@pytest.mark.parametrize("stream", [False, True])
async def test_only_actual_local_request_controls_its_own_residency(stream):
    snapshots = iter([[], [_row(WRITER, 100)], [_row(WRITER, 65)], [_row(WRITER, 65)],
                      [_row(PEER, 0)], [_row(WRITER, 100)]])
    calls = []

    def respond(request):
        if request.url.path == "/api/ps":
            assert request.method == "GET" and not request.content
            return httpx.Response(200, json={"models": next(snapshots)})
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        assert body["messages"] == MESSAGES
        assert body["options"] == {"num_ctx": 49152, "num_predict": 32768}
        assert body["stream"] is stream
        calls.append((body["model"], body.get("keep_alive")))
        return httpx.Response(200, json={"done": True, "message": {"content": "ok"}})

    policy = GpuResidency.model_validate(SETTINGS)
    for tag in (WRITER, WRITER, WRITER, WRITER, PEER, WRITER, "qwen3.8:latest", "a:cloud", "b:1214-cloud"):
        # Separate clients must share the cooldown across scopes.
        async with aclosing(OllamaClient(
            "http://ollama:11434", transport=httpx.MockTransport(respond), residency=policy,
        )) as client:
            args = dict(model=tag, messages=MESSAGES, options={"num_ctx": 49152, "num_predict": 32768})
            if stream:
                assert [chunk["done"] async for chunk in client.chat_stream(**args)] == [True]
            else:
                assert (await client.chat(**args))["done"]
    assert calls == [
        (WRITER, 900), (WRITER, 900), (WRITER, 0), (WRITER, 60), (PEER, 0), (WRITER, 900),
        ("qwen3.8:latest", 60), ("a:cloud", None), ("b:1214-cloud", None),
    ]


@pytest.mark.parametrize("metadata", [
    {}, {"models": None}, {"models": [_row(WRITER, -1)]}, {"models": [_row(WRITER, True)]},
    {"models": [_row(WRITER, 0), _row(WRITER, 100)]}, {"models": [_row("other:latest", 0)]},
    {"models": [{**_row(WRITER, 0), "model": "other:latest"}]},
    {"models": [{**_row(tag, 0), "digest": "a" * 64} for tag in (WRITER, "other:latest")]},
    {"models": [{**_row(WRITER, 0), "remote_host": "remote"}]},
])
async def test_unknown_or_unrelated_placement_never_forces_unload(metadata):
    def respond(request):
        return httpx.Response(200, json=metadata)

    async with httpx.AsyncClient(base_url="http://ollama", transport=httpx.MockTransport(respond)) as client:
        assert await GpuResidency(**SETTINGS).keep_alive(client, WRITER) == 900


async def test_persistent_pressure_allows_one_release_per_cooldown(monkeypatch):
    now = 1000
    monkeypatch.setattr(residency, "time", SimpleNamespace(monotonic=lambda: now))

    def respond(request):
        return httpx.Response(200, json={"models": [_row(WRITER, 50)]})

    policy = GpuResidency(**SETTINGS)
    async with httpx.AsyncClient(base_url="http://ollama", transport=httpx.MockTransport(respond)) as client:
        assert await policy.keep_alive(client, WRITER) == 0
        now += 599
        assert await policy.keep_alive(client, WRITER) == 60
        now += 1
        assert await policy.keep_alive(client, WRITER) == 0


async def test_telemetry_failure_backs_off_without_affecting_chat_or_embeddings(caplog):
    seen = []

    def respond(request):
        seen.append(request.url.path)
        if request.url.path == "/api/ps":
            raise httpx.ReadTimeout("sensitive diagnostics")
        if request.url.path == "/api/embed":
            assert json.loads(request.content)["keep_alive"] == "24h"
            return httpx.Response(200, json={"embeddings": [[1.0]]})
        assert json.loads(request.content)["keep_alive"] == 900
        return httpx.Response(200, json={"done": True, "message": {"content": "ok"}})

    async with aclosing(OllamaClient(
        "http://ollama:11434", transport=httpx.MockTransport(respond), residency=GpuResidency(**SETTINGS),
    )) as client:
        for model in (WRITER, PEER):
            assert (await client.chat(model=model, messages=MESSAGES))["done"]
        await client.embed(model="embed:latest", texts=["test"], keep_alive="24h")
    assert seen == ["/api/ps", "/api/chat", "/api/chat", "/api/embed"]
    assert "sensitive diagnostics" not in caplog.text


async def test_private_refusal_and_cancellation_stop_before_any_generation():
    seen = []

    def respond(request):
        seen.append(request.url.path)
        raise asyncio.CancelledError

    async with aclosing(OllamaClient(
        "http://ollama:11434", trust_env=False, transport=httpx.MockTransport(respond),
        residency=GpuResidency(**SETTINGS),
    )) as client:
        policy = ProcessingPolicy(local_models={PEER: "a" * 64}, ollama_base_url="http://ollama:11434")
        with processing_scope(policy), pytest.raises(ProcessingPolicyError):
            await client.chat(model=WRITER, messages=MESSAGES)
        assert not seen
        with pytest.raises(asyncio.CancelledError):
            await client.chat(model=WRITER, messages=MESSAGES)
    assert seen == ["/api/ps"]
