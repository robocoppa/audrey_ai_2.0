import asyncio
import json

import httpx
import pytest

from audrey.content_search_semantic import (
    SEMANTIC_MAX_PASSAGES,
    SEMANTIC_PASSAGE_CHARS,
    SemanticSearchRanker,
    SemanticSearchUnavailableError,
)
from audrey.pipeline.fair_gate import FairLocalGate
from audrey.processing_policy import ProcessingPolicyError, current_processing_policy
from audrey.scheduling import current_local_workload

ENDPOINT = "http://ollama:11434"
SETTINGS = {
    "model": "local-embed:latest",
    "digest": "a" * 64,
    "dimensions": 2,
    "query_prefix": "query: ",
    "document_prefix": "document: ",
}


def _metadata(**extra):
    return {
        "model_info": {"general.architecture": "embedding", "general.parameter_count": 10},
        "details": {"format": "gguf"},
        **extra,
    }


def _tags(**extra):
    return {"models": [{"name": SETTINGS["model"], "digest": SETTINGS["digest"], **extra}]}


def _ranker(handler, *, gate=None, history=False, settings=SETTINGS):
    return SemanticSearchRanker(
        endpoint=ENDPOINT, gate=gate or FairLocalGate(), settings=settings, history=history,
        transport=httpx.MockTransport(handler),
    )


@pytest.mark.parametrize(("history", "passing"), [(False, [2, 0]), (True, [2, 0, 1])])
async def test_semantic_batch_applies_pins_prefixes_and_rank_floor(history, passing):
    calls = []

    def handler(request):
        path = request.url.path
        calls.append(path)
        assert request.url.host == "ollama"
        assert current_processing_policy().local_models[SETTINGS["model"]] == SETTINGS["digest"]
        if path == "/api/tags":
            assert not request.content
            return httpx.Response(200, json=_tags())
        if path == "/api/show":
            assert json.loads(request.content) == {"model": SETTINGS["model"]}
            return httpx.Response(200, json=_metadata())
        assert path == "/api/embed"
        assert json.loads(request.content) == {
            "input": ["query: beekeeping", "document: honey", "document: apples", "document: hive"],
            "keep_alive": "24h", "model": SETTINGS["model"], "truncate": False,
        }
        return httpx.Response(200, json={"embeddings": [[3, 0], [6, 8], [1, 2], [2, 0]]})

    ranker = _ranker(handler, history=history)
    assert await ranker.rank("owner", "beekeeping", ["honey", "apples", "hive"]) == passing
    assert calls == ["/api/tags", "/api/show", "/api/embed", "/api/tags", "/api/show"]
    assert current_processing_policy() is None


@pytest.mark.parametrize(("passages", "ranks"), [([], []), (["A flower."], [0])])
async def test_exported_query_vector_uses_the_same_verified_batch(passages, ranks):
    bodies = []

    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json=_tags())
        if request.url.path == "/api/show":
            return httpx.Response(200, json=_metadata())
        assert request.url.path == "/api/embed"
        bodies.append(json.loads(request.content)["input"])
        return httpx.Response(200, json={"embeddings": [[3, 4], *([[3, 4]] if passages else [])]})

    order, vector = await _ranker(handler).rank_with_vector("owner", "plant", passages)
    assert order == ranks
    assert vector == pytest.approx([0.6, 0.8])
    assert bodies == [["query: plant", *[f"document: {passage}" for passage in passages]]]


@pytest.mark.parametrize("revoke", [False, True])
async def test_background_embedding_verifies_model_and_sends_only_current_passages(revoke):
    authorized = True
    paths = []

    def handler(request):
        nonlocal authorized
        path = request.url.path
        paths.append(path)
        assert current_local_workload() == "background"
        assert current_processing_policy().local_models[SETTINGS["model"]] == SETTINGS["digest"]
        if path == "/api/tags":
            return httpx.Response(200, json=_tags())
        if path == "/api/show":
            authorized = not revoke
            return httpx.Response(200, json=_metadata())
        assert path == "/api/embed" and authorized
        assert json.loads(request.content) == {
            "input": ["document: Match this passage", "document: A second passage"],
            "keep_alive": "24h", "model": SETTINGS["model"], "truncate": False,
        }
        return httpx.Response(200, json={"embeddings": [[3, 4], [0, 2]]})

    ranker = _ranker(handler)

    async def embed():
        return await ranker.embed_passages(
            "owner", ["Match this passage", "A second passage"], authorize=lambda: authorized,
        )

    if revoke:
        with pytest.raises(SemanticSearchUnavailableError):
            await embed()
        assert paths == ["/api/tags", "/api/show"]
    else:
        assert await embed() == [[0.6, 0.8], [0.0, 1.0]]
        assert paths == ["/api/tags", "/api/show", "/api/embed", "/api/tags", "/api/show"]
    assert current_local_workload() == "interactive"
    assert current_processing_policy() is None


@pytest.mark.parametrize("problem", ["remote", "wrong_digest", "redirect", "outage"])
async def test_unverified_models_never_receive_query_or_passages(problem, caplog):
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path == "/api/tags":
            if problem == "redirect":
                return httpx.Response(307, headers={"Location": "https://remote.invalid/api/tags"})
            if problem == "outage":
                return httpx.Response(503, text="untrusted sensitive text")
            payload = _tags(digest="b" * 64) if problem == "wrong_digest" else _tags()
            return httpx.Response(200, json=payload)
        assert request.url.path == "/api/show"
        return httpx.Response(200, json=_metadata(remote_host="https://remote.invalid"))

    with pytest.raises(SemanticSearchUnavailableError) as failure:
        await _ranker(handler).rank("owner", "a sensitive query", ["a sensitive passage"])
    assert requests
    assert all(request.url.host == "ollama" for request in requests)
    assert all(b"sensitive" not in request.content for request in requests)
    assert "sensitive" not in str(failure.value) + caplog.text


async def test_private_source_revoked_during_pin_verification_never_reaches_embedding(caplog):
    authorized = True
    paths = []

    async def handler(request):
        nonlocal authorized
        paths.append(request.url.path)
        assert b"sensitive" not in request.content
        if request.url.path == "/api/tags":
            return httpx.Response(200, json=_tags())
        if request.url.path == "/api/show":
            authorized = False
            return httpx.Response(200, json=_metadata())
        pytest.fail("A revoked passage was sent for embedding")

    with pytest.raises(SemanticSearchUnavailableError) as failure:
        await _ranker(handler).rank(
            "owner", "sensitive query", ["sensitive passage"], authorize=lambda: authorized,
        )
    assert paths == ["/api/tags", "/api/show"]
    assert "sensitive" not in str(failure.value) + caplog.text
    assert current_processing_policy() is None


@pytest.mark.parametrize("failure", ["replaced", "zero_vector", "wrong_dimension", "wrong_count"])
async def test_rejects_corrupt_vectors_or_changed_identity(failure):
    embedded = False

    def handler(request):
        nonlocal embedded
        match request.url.path:
            case "/api/tags":
                payload = _tags(digest="b" * 64) if embedded and failure == "replaced" else _tags()
                return httpx.Response(200, json=payload)
            case "/api/show":
                return httpx.Response(200, json=_metadata())
            case "/api/embed":
                embedded = True
                vectors = {
                    "replaced": [[1, 0], [1, 0]],
                    "zero_vector": [[1, 0], [0, 0]],
                    "wrong_dimension": [[1, 0], [1, 0, 0]],
                    "wrong_count": [[1, 0]],
                }
                return httpx.Response(200, json={"embeddings": vectors[failure]})
            case _:
                pytest.fail("Unexpected provider request")

    with pytest.raises(SemanticSearchUnavailableError):
        await _ranker(handler).rank("owner", "some query", ["some passage"])
    assert embedded


async def test_excessive_batches_and_cloud_settings_fail_before_transport():
    def no_request(_):
        pytest.fail("Unexpected provider request")

    ranker = _ranker(no_request)
    assert await ranker.rank("owner", "search terms", []) == []
    assert await ranker.embed_passages("owner", [], authorize=lambda: True) == []
    with pytest.raises(SemanticSearchUnavailableError):
        await ranker.rank("owner", "search terms", ["x"] * (SEMANTIC_MAX_PASSAGES + 1))
    with pytest.raises(SemanticSearchUnavailableError):
        await ranker.rank("owner", "search terms", ["x" * (SEMANTIC_PASSAGE_CHARS + 1)])
    with pytest.raises(SemanticSearchUnavailableError):
        await ranker.embed_passages("owner", ["x"] * (SEMANTIC_MAX_PASSAGES + 1), authorize=lambda: True)
    with pytest.raises(ProcessingPolicyError):
        _ranker(no_request, settings={**SETTINGS, "model": "relay:cloud"})


async def test_timeout_includes_gpu_admission_and_releases_waiter():
    gate = FairLocalGate()
    ranker = _ranker(
        lambda _: pytest.fail("Content sent without GPU admission"),
        gate=gate, settings={**SETTINGS, "timeout_s": 0.01},
    )
    async with gate.acquire("chat", location="local", user_id="other"):
        with pytest.raises(SemanticSearchUnavailableError):
            await ranker.rank("owner", "search terms", ["content"])
        assert gate.pressure_snapshot()["waiting"] == 0
    assert gate.pressure_snapshot()["in_use"] == 0


async def test_cancellation_propagates_and_releases_gpu_permit():
    started = asyncio.Event()

    async def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json=_tags())
        if request.url.path == "/api/show":
            return httpx.Response(200, json=_metadata())
        assert request.url.path == "/api/embed"
        started.set()
        await asyncio.Future()

    gate = FairLocalGate()
    ranker = _ranker(handler, gate=gate)
    task = asyncio.create_task(ranker.rank("owner", "search terms", ["content"]))
    async with asyncio.timeout(1):
        await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert gate.pressure_snapshot()["in_use"] == 0
