"""Healthy sidecar dependencies can degrade and recover after startup."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from audrey.tools.discovery import ToolRegistry, discover_one

_TOOLS_SERVER = Path(__file__).resolve().parent.parent / "tools-server"
if str(_TOOLS_SERVER) not in sys.path:
    sys.path.insert(0, str(_TOOLS_SERVER))

import app as tools_app  # noqa: E402
from capabilities import CapabilityRegistry, CapabilitySupervisor  # noqa: E402
from chat_archive import ChatArchiveStore  # noqa: E402
from db import MemoryStore  # noqa: E402
from text_embedding import EmbeddingProfile  # noqa: E402


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _parts():
    clock = _Clock()
    registry = CapabilityRegistry()
    memory = SimpleNamespace(
        probe_qdrant=AsyncMock(), init_qdrant=AsyncMock(),
        warm_embedder=AsyncMock(return_value=True), verify_embedder=AsyncMock(),
    )
    archive = SimpleNamespace(
        init_source=AsyncMock(), init_index=AsyncMock(),
        warm_embedder=AsyncMock(return_value=True), verify_embedder=AsyncMock(),
    )
    maintainer = SimpleNamespace(start=AsyncMock(), stop=AsyncMock())
    supervisor = CapabilitySupervisor(
        registry=registry, memory=memory, archive=archive,
        archive_maintainer=maintainer, retry_interval_s=5, probe_timeout_s=.5,
        clock=clock,
    )
    return supervisor, registry, memory, archive, maintainer, clock


async def test_healthy_models_only_recheck_identity_on_the_slow_timer():
    supervisor, registry, memory, archive, maintainer, clock = _parts()
    await supervisor.refresh()

    for second in (5, 10, 299):
        clock.now = second
        await supervisor.refresh()

    memory.init_qdrant.assert_awaited_once()
    archive.init_index.assert_awaited_once()
    memory.warm_embedder.assert_awaited_once()
    archive.warm_embedder.assert_awaited_once()
    memory.verify_embedder.assert_not_awaited()
    archive.verify_embedder.assert_not_awaited()
    assert memory.probe_qdrant.await_count == 4

    clock.now = 300
    await supervisor.refresh()

    assert memory.init_qdrant.await_count == 2
    assert archive.init_index.await_count == 2
    memory.warm_embedder.assert_awaited_once()
    archive.warm_embedder.assert_awaited_once()
    memory.verify_embedder.assert_awaited_once()
    archive.verify_embedder.assert_awaited_once()
    assert all(state.available for state in registry.snapshot().values())
    archive.init_source.assert_awaited_once()
    maintainer.start.assert_awaited_once()


@pytest.mark.parametrize(
    "component, client_name, method_name, unavailable_tools, unaffected_tool",
    [
        ("memory", "memory", "init_qdrant", {"memory_recall", "memory_search", "memory_store"}, "chat_history_search"),
        ("chat_archive", "archive", "init_index", {"chat_history_search"}, "memory_search"),
        ("text_embedding", "memory", "verify_embedder", {"kb_search", "memory_search", "memory_store", "reference_search"}, "chat_history_search"),
        ("history_embedding", "archive", "verify_embedder", {"chat_history_search"}, "memory_search"),
    ],
)
async def test_ready_component_failure_hides_its_tools_and_recovers(
    monkeypatch, caplog, component, client_name, method_name,
    unavailable_tools, unaffected_tool,
):
    supervisor, registry, memory, archive, _maintainer, clock = _parts()
    monkeypatch.setattr(tools_app.app.state, "capabilities", registry, raising=False)
    await supervisor.refresh()
    backend = memory if client_name == "memory" else archive
    method = getattr(backend, method_name)
    method.side_effect = ValueError("PRIVATE_PROVIDER_BODY")
    clock.now = 300

    await supervisor.refresh()

    assert not registry.snapshot()[component].available
    assert "PRIVATE_PROVIDER_BODY" not in caplog.text
    assert "ValueError" in caplog.text

    def transport(_request):
        return httpx.Response(200, json=tools_app.app.openapi())

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        failed = ToolRegistry(by_name={
            spec.name: spec for spec in await discover_one(client, "http://custom-tools:8001")
        })
        assert unavailable_tools.isdisjoint(failed.names())
        assert unaffected_tool in failed.names()
        assert {"web_search", "web_fetch", "calculate"}.issubset(failed.names())
        assert set(failed.by_name) - set(failed.names()) == unavailable_tools
        assert tools_app.app.openapi()["x-audrey-capabilities"][component]["available"] is False

        method.side_effect = None
        # Failed dependencies recover on the normal retry cadence, rather than
        # waiting another full healthy revalidation interval.
        clock.now = 305
        await supervisor.refresh()
        recovered = ToolRegistry(by_name={
            spec.name: spec for spec in await discover_one(client, "http://custom-tools:8001")
        })
    assert registry.snapshot()[component].available
    assert unavailable_tools.issubset(recovered.names())
    assert set(recovered.by_name) == set(recovered.names())
    assert tools_app.app.openapi()["x-audrey-capabilities"][component]["available"] is True


@pytest.mark.parametrize(
    "store_cls, component, model",
    [
        (MemoryStore, "text_embedding", "qwen3-embedding:4b"),
        (ChatArchiveStore, "history_embedding", "nomic-embed-text:latest"),
    ],
)
async def test_configured_endpoint_rechecks_only_tags_and_requires_real_recovery(
    store_cls, component, model,
):
    supervisor, registry, memory, archive, _maintainer, clock = _parts()
    backend = memory if store_cls is MemoryStore else archive
    profile = EmbeddingProfile(model, "b" * 64, 3, "", "")
    installed = {"name": model, "digest": profile.digest}
    paths = []
    embeddings = [[1., 0., 0.]]

    def transport(request):
        assert request.url.host == "embedder.invalid"
        paths.append((request.method, request.url.path))
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [installed]})
        return httpx.Response(200, json={"embeddings": embeddings})

    async with httpx.AsyncClient(
        base_url="http://embedder.invalid", transport=httpx.MockTransport(transport),
    ) as http:
        store = store_cls.__new__(store_cls)
        store._http = http
        store._embedding_profile = profile
        store._embed_model = profile.model
        store._embed_keep_alive = "24h"
        backend.verify_embedder = store.verify_embedder
        backend.warm_embedder = store.warm_embedder
        get_tags = ("GET", "/api/tags")
        warm = [get_tags, ("POST", "/api/embed"), get_tags]

        await supervisor.refresh()
        assert paths == warm
        paths.clear()
        clock.now = 300
        await supervisor.refresh()
        assert paths == [get_tags]
        assert registry.snapshot()[component].available

        installed["digest"] = "a" * 64
        clock.now = 600
        await supervisor.refresh()
        assert paths == [get_tags, get_tags]
        assert registry.snapshot()[component].reason == "identity_check_failed"

        # A restored tag alone cannot bring the tool back. Its vectors must
        # pass the same dimension and normalization checks used at startup.
        installed["digest"] = profile.digest
        embeddings[0] = [1.]
        clock.now = 605
        await supervisor.refresh()
        assert registry.snapshot()[component].reason == "warmup_failed"
        paths.clear()
        embeddings[0] = [1., 0., 0.]
        clock.now = 610
        await supervisor.refresh()
        assert paths == warm
        assert registry.snapshot()[component].available


async def test_metadata_check_bounds_stalls_and_propagates_cancellation():
    supervisor, registry, memory, archive, _maintainer, clock = _parts()
    await supervisor.refresh()

    clock.now = 300
    supervisor._probe_timeout_s = 0.01
    memory.verify_embedder.side_effect = asyncio.Event().wait
    await supervisor.refresh()
    assert registry.snapshot()["text_embedding"].reason == "identity_check_failed"
    assert registry.snapshot()["history_embedding"].available
    memory.warm_embedder.assert_awaited_once()

    clock.now = 600
    archive.verify_embedder.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await supervisor.refresh()


async def test_qdrant_outage_forces_collection_identity_revalidation_on_recovery():
    supervisor, registry, memory, archive, maintainer, clock = _parts()
    await supervisor.refresh()
    clock.now = 5
    memory.probe_qdrant.side_effect = ConnectionError("injected outage")

    await supervisor.refresh()

    assert not registry.snapshot()["qdrant"].available
    assert not registry.snapshot()["memory"].available
    assert not registry.snapshot()["chat_archive"].available
    memory.init_qdrant.assert_awaited_once()
    archive.init_index.assert_awaited_once()

    memory.probe_qdrant.side_effect = None
    memory.init_qdrant.side_effect = ValueError("collection identity changed")
    clock.now = 10
    await supervisor.refresh()

    assert registry.snapshot()["qdrant"].available
    assert not registry.snapshot()["memory"].available
    assert registry.snapshot()["chat_archive"].available
    assert memory.init_qdrant.await_count == 2
    assert archive.init_index.await_count == 2
    # A Qdrant incident does not pretend the independently healthy models failed.
    memory.warm_embedder.assert_awaited_once()
    archive.warm_embedder.assert_awaited_once()
    maintainer.start.assert_awaited_once()
