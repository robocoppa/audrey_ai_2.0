"""Check where protected chat, upload and query bodies actually go."""

from __future__ import annotations

import json
from contextlib import aclosing

import httpx
import pytest
from test_private_processing_runtime import _app

from audrey import private_processing
from audrey.embedding_profile import CPU_EMBEDDING_URL, QWEN_QUERY_PREFIX
from audrey.kb.private_documents import prepare_private_document
from audrey.models.ollama import OllamaClient
from audrey.private_task_runner import runtime_task_pins
from audrey.processing_policy import ProcessingPolicy, ProcessingPolicyError, processing_scope
from audrey.references.search import ReferenceSearchService

MAIN = "http://ollama:11434"
CHAT = "local-chat:latest"
EMBED = "qwen3-embedding:4b"
PINS = {CHAT: "a" * 64, EMBED: "b" * 64}
PRIVATE = "PRIVATE_CPU_TEST_93481"


def _policy(cpu_model=EMBED):
    return ProcessingPolicy(local_models=PINS, ollama_base_url=MAIN, cpu_embedding_model=cpu_model)


class _Provider:
    """Expose the same installed roster on both transports, with mutable CPU identity."""

    def __init__(self):
        self.requests = []
        self.cpu_issue = None

    def __call__(self, request):
        self.requests.append(request)
        cpu = request.url.host == "audrey-embeddings"
        issue = self.cpu_issue if cpu else None
        if request.url.path == "/api/tags":
            if issue == "offline":
                return httpx.Response(503, text=PRIVATE)
            pins = dict(PINS)
            if issue == "changed":
                pins[EMBED] = "c" * 64
            if issue == "missing":
                del pins[EMBED]
            return httpx.Response(200, json={"models": [
                {"name": name, "digest": digest} for name, digest in pins.items()
            ]})
        if request.url.path == "/api/show":
            metadata = {
                "details": {"format": "gguf"},
                "model_info": {"general.architecture": "qwen3", "general.parameter_count": 100},
            }
            if issue == "remote":
                metadata["remote_model"] = "remote"
            return httpx.Response(200, json=metadata)
        if request.url.path == "/api/embed":
            items = json.loads(request.content)["input"]
            return httpx.Response(200, json={"embeddings": [[3.0, 4.0] for _ in items]})
        if request.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": "ok"}, "done": True})
        pytest.fail(f"Unexpected request to {request.url}")


@pytest.mark.parametrize("cpu_enabled", [False, True])
async def test_native_private_upload_search_and_references_use_configured_host(
    tmp_path, monkeypatch, cpu_enabled,
):
    provider = _Provider()

    def client(url, **kwargs):
        kwargs["transport"] = httpx.MockTransport(provider)
        return OllamaClient(url, **kwargs)

    monkeypatch.setattr(private_processing, "OllamaClient", client)
    monkeypatch.setenv("AUDREY_CPU_EMBEDDINGS", "1" if cpu_enabled else "0")
    monkeypatch.setenv("OLLAMA_HOST", MAIN)
    app = _app(title=False)
    app.state.cfg.raw["private_processing"] = {"enabled": True}
    app.state.cfg.raw["deep_panel_local"] = {
        "general": {"workers": [CHAT], "synthesizer": CHAT, "fallback_synth": CHAT},
    }
    app.state.cfg.raw["text_embedding"] = {
        "model": EMBED, "digest": PINS[EMBED], "dimensions": 2,
        "document_prefix": "", "query_prefix": QWEN_QUERY_PREFIX,
    }
    app.state.reference_search = ReferenceSearchService(None, None, None, None)
    runtime = await private_processing.prepare_native_private_runtime(app)
    assert runtime.policy.cpu_embedding_model == (EMBED if cpu_enabled else None)
    assert {r.url.host for r in provider.requests} == {"ollama"}
    assert {json.loads(r.content)["model"] for r in provider.requests
            if r.url.path == "/api/show"} == set(PINS)
    path = tmp_path / "example.txt"
    path.write_text(PRIVATE, encoding="utf-8")
    async with runtime.scope(app) as view:
        document = await prepare_private_document(
            view, path, user="owner", file_id="file", filename=path.name,
            source_bytes=len(PRIVATE), stamp="2026-12-21T12:00:00Z",
        )
        assert document.points[0].payload["embedding_digest"] == PINS[EMBED]
        assert await view.state.text_embedder.embed_one(PRIVATE) == [0.6, 0.8]
        assert await view.state.reference_search.embedder.embed_one(PRIVATE) == [0.6, 0.8]
        await view.state.ollama.chat(model=CHAT, messages=[{"role": "user", "content": PRIVATE}])

    assert CPU_EMBEDDING_URL == "http://audrey-embeddings:11434"
    embed_url = CPU_EMBEDDING_URL if cpu_enabled else MAIN
    assert [
        (str(r.url), json.loads(r.content)["model"])
        for r in provider.requests if PRIVATE.encode() in r.content
    ] == [(embed_url + "/api/embed", EMBED)] * 3 + [(MAIN + "/api/chat", CHAT)]


@pytest.mark.parametrize(("endpoint", "model", "operation", "cpu_model"), [
    (CPU_EMBEDDING_URL, CHAT, "chat", EMBED),
    (CPU_EMBEDDING_URL, EMBED, "chat_stream", EMBED),
    (CPU_EMBEDDING_URL, CHAT, "embed", EMBED),
    (CPU_EMBEDDING_URL, EMBED, "embed", None),
    (MAIN, EMBED, "embed", EMBED),
    ("http://other:11434", EMBED, "embed", EMBED),
])
async def test_private_allowlist_does_not_grant_other_transports(endpoint, model, operation, cpu_model):
    provider = _Provider()
    with processing_scope(_policy(cpu_model)):
        async with aclosing(OllamaClient(
            endpoint, transport=httpx.MockTransport(provider), trust_env=False,
        )) as client:
            messages = [{"role": "user", "content": PRIVATE}]
            with pytest.raises(ProcessingPolicyError):
                if operation == "chat":
                    await client.chat(model=model, messages=messages)
                elif operation == "chat_stream":
                    async for _ in client.chat_stream(model=model, messages=messages):
                        pytest.fail("The embedding endpoint must not stream chat")
                else:
                    await client.embed(model=model, texts=[PRIVATE])
    assert provider.requests == []


@pytest.mark.parametrize("issue", ["changed", "missing", "remote", "offline"])
async def test_private_cpu_rechecks_identity_and_never_retries_on_main(issue, caplog):
    provider = _Provider()
    with processing_scope(_policy()):
        async with aclosing(OllamaClient(
            CPU_EMBEDDING_URL, transport=httpx.MockTransport(provider), trust_env=False,
        )) as client:
            assert await client.embed(model=EMBED, texts=["first"]) == [[3.0, 4.0]]
            provider.requests.clear()
            provider.cpu_issue = issue
            with pytest.raises(ProcessingPolicyError) as error:
                await client.embed(model=EMBED, texts=[PRIVATE])
    assert provider.requests
    for request in provider.requests:
        assert request.url.host == "audrey-embeddings"
        assert request.url.path in {"/api/tags", "/api/show"}
        assert PRIVATE.encode() not in request.content
    assert PRIVATE not in str(error.value) + caplog.text


@pytest.mark.parametrize(("parent", "child"), [(None, EMBED), (EMBED, None)])
def test_nested_scope_cannot_reroute_an_approved_model(parent, child):
    with processing_scope(_policy(parent)), pytest.raises(ProcessingPolicyError) as error:
        with processing_scope(_policy(child)):
            pytest.fail("A child changed the destination for protected content")
    assert error.value.code == "processing_policy_downgrade"


def test_changing_private_embedding_transport_invalidates_saved_task_policy():
    original = runtime_task_pins(private_processing.PrivateProcessingRuntime(_policy(None)))
    separate = runtime_task_pins(private_processing.PrivateProcessingRuntime(_policy()))
    assert original["model_digests"] == separate["model_digests"]
    assert original["policy_digest"] != separate["policy_digest"]


@pytest.mark.parametrize(("model", "host"), [
    ("unapproved:latest", MAIN),
    (EMBED, CPU_EMBEDDING_URL + "/"),
])
def test_cpu_embedding_model_requires_a_pin_and_a_separate_host(model, host):
    with pytest.raises(ProcessingPolicyError):
        ProcessingPolicy(local_models=PINS, ollama_base_url=host, cpu_embedding_model=model)
