"""HTTP search tests use a real FTS projection and a mutable canonical source."""

from __future__ import annotations

import asyncio
import hashlib
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from audrey import content_search
from audrey.agent_runtime import AgentRuntime
from audrey.app_state import ApplicationStore
from audrey.app_state import repositories as app_repositories
from audrey.app_state.history_import import ArchiveExport
from audrey.auth import require_principal
from audrey.content_search import ContentSearchError, ContentSearchIndex, SearchDocument
from audrey.content_search_chat_vectors import IndexedChatHit
from audrey.content_search_file_vectors import IndexedFileHit
from audrey.content_search_semantic import SEMANTIC_MAX_PASSAGES, SemanticSearchUnavailableError
from audrey.content_search_service import ContentSearchService
from audrey.content_sources import ContentSourceReader, SearchCoverageIssue
from audrey.kb.uploads_db import UploadsDB
from audrey.processing_policy import ProcessingPolicy, processing_scope
from audrey.routes.app import router


class SearchRanker:
    """Record the actual passages sent across the ranking boundary."""

    def __init__(self, rank=None):
        self.calls = []
        self.checked_authority = []
        self.rank_passages = rank

    async def rank(self, owner_id, query, passages, *, authorize=None):
        if authorize is not None:
            permitted = authorize()
            self.checked_authority.append(permitted)
            if not permitted:
                raise SemanticSearchUnavailableError("Search authority changed.")
        passages = list(passages)
        self.calls.append((owner_id, query, passages))
        if self.rank_passages is not None:
            return await self.rank_passages(passages)
        return list(range(len(passages)))


class Sources:
    def __init__(self):
        self.documents = {}
        self.deleted = set()
        self.on_resolve = None
        self.pages = []
        self.coverage = []

    async def list_page(self, owner, namespace, kind, *, after=None, limit=50):
        self.pages.append((owner, kind, after, limit))
        documents = sorted(
            (d for d in self.documents.values() if d.owner_id == owner and d.kind == kind),
            key=lambda d: d.source_id,
        )
        documents = [d for d in documents if after is None or d.source_id > after]
        page = documents[:limit]
        return (
            page,
            page[-1].source_id if len(documents) > limit else None,
            [issue for issue in self.coverage if issue.kind == kind],
        )

    async def resolve(self, owner, namespace, source):
        if self.on_resolve:
            self.on_resolve(source)
        document = self.documents.get(source)
        return (
            document
            if document and document.owner_id == owner and source not in self.deleted
            else None
        )

    def is_current(self, document):
        return (
            self.documents.get(document.source_id) == document
            and document.source_id not in self.deleted
        )


@pytest.fixture
async def search(tmp_path):
    store = ApplicationStore(tmp_path / "app.sqlite")
    owners = [
        await store.resolve_external_identity(
            provider="test",
            subject=name,
            email=f"{name}@example.com",
            display_name=name,
            role="user",
            auth_method="test",
        )
        for name in ("alice", "bob")
    ]
    current = [owners[0]]
    index = ContentSearchIndex(tmp_path / "search.sqlite")
    sources = Sources()
    service = ContentSearchService(store, sources, index)
    app = FastAPI()
    app.state.content_search = service
    app.include_router(router)
    app.dependency_overrides[require_principal] = lambda: current[0]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield SimpleNamespace(
            store=store,
            owners=owners,
            current=current,
            index=index,
            sources=sources,
            service=service,
            app=app,
            client=client,
        )
    await service.stop()
    index.close()
    store.close()


@pytest.fixture
def native_search(search, tmp_path):
    uploads = UploadsDB(tmp_path / "uploads.sqlite")
    search.service.reader = ContentSourceReader(search.store, uploads, tmp_path / "uploads")
    try:
        yield search
    finally:
        uploads.close()


def document(state, source="message:one", **changes):
    value = SearchDocument(
        owner_id=state.owners[0].user_id,
        source_id=source,
        kind="message",
        revision="1",
        title="A saved conversation",
        text="Body-only heliotrope detail. <script>plain text</script>",
        updated_at="2026-10-29T12:00:00Z",
        target={
            "kind": "message",
            "conversation_id": "conversation",
            "message_id": source,
            "sequence": 7,
        },
    )
    value = replace(value, **changes)
    state.sources.documents[source] = value
    return value


async def test_content_body_match_is_local_owned_and_opens_canonical_text(search):
    value = document(search)
    other = document(
        search, "message:foreign", owner_id=search.owners[1].user_id, text="foreign heliotrope"
    )
    await search.index.replace_source(other)
    response = await search.client.get("/api/search", params={"q": "heliotrope"})
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "private, no-store"
    items = response.json()["items"]
    assert len(items) == 1 and items[0]["source_id"] == value.source_id
    assert items[0]["target"]["sequence"] == 7
    assert "<script>" in items[0]["excerpt"]
    assert not {"owner_id", "body_hash", "archived"} & items[0].keys()
    opened = await search.client.get(
        "/api/search/source",
        params={
            "source_id": value.source_id,
            "revision": "1",
            "offset": items[0]["offset"],
        },
    )
    assert opened.status_code == 200 and opened.json()["text"] == value.text
    search.current[0] = search.owners[1]
    assert (
        await search.client.get(
            "/api/search/source",
            params={
                "source_id": value.source_id,
                "revision": "1",
            },
        )
    ).status_code == 404


async def test_changed_or_deleted_projection_never_returns_stale_excerpt(search):
    value = document(search)
    await search.service.prepare(value.owner_id, search.owners[0].storage_namespace)
    search.sources.documents[value.source_id] = replace(
        value, revision="2", text="replacement body"
    )
    response = await search.client.get("/api/search", params={"q": "heliotrope"})
    assert response.json()["items"] == [] and response.json()["partial"]
    assert (
        await search.client.get(
            "/api/search/source",
            params={
                "source_id": value.source_id,
                "revision": "1",
            },
        )
    ).status_code == 409
    search.sources.deleted.add(value.source_id)
    assert (
        await search.client.get(
            "/api/search/source",
            params={
                "source_id": value.source_id,
                "revision": "2",
            },
        )
    ).status_code == 404


async def test_final_fence_catches_deletion_during_another_awaited_source_read(search):
    first = document(search, "message:a")
    document(search, "message:b")
    calls = []

    def deletion_during_read(source):
        calls.append(source)
        if len(calls) == 2:
            search.sources.deleted.add(calls[0])

    search.sources.on_resolve = deletion_during_read
    response = await search.client.get("/api/search", params={"q": "heliotrope"})
    assert response.status_code == 200
    assert len(response.json()["items"]) == 1
    assert response.json()["partial"]
    assert len(calls) == 2 and first.owner_id == search.owners[0].user_id


async def test_cursor_is_bound_to_owner_query_and_filters(search):
    for number in range(30):
        document(search, f"message:{number:03}")
    page = (await search.client.get("/api/search", params={"q": "heliotrope"})).json()
    assert len(page["items"]) == 25 and page["next_cursor"]
    second = await search.client.get(
        "/api/search", params={"q": "heliotrope", "cursor": page["next_cursor"]}
    )
    assert len(second.json()["items"]) == 5 and second.json()["next_cursor"] is None
    for params in (
        {"q": "different"},
        {"q": "heliotrope", "kind": "file"},
        {"q": "heliotrope", "archived": "active"},
    ):
        assert (
            await search.client.get("/api/search", params={**params, "cursor": page["next_cursor"]})
        ).status_code == 422
    search.current[0] = search.owners[1]
    assert (
        await search.client.get(
            "/api/search", params={"q": "heliotrope", "cursor": page["next_cursor"]}
        )
    ).status_code == 422


async def test_live_project_membership_archive_and_private_metadata(search):
    project = await search.store.projects.create(
        user_id=search.owners[0].user_id, name="Local work"
    )
    document(
        search,
        "file:retained:transcript",
        kind="file",
        project_id=None,
        private_required=True,
        availability="text_only",
        archived=True,
        target={
            "kind": "file",
            "file_id": "retained",
            "artifact": "transcript",
            "project_ids": [project.project_id],
        },
    )
    params = {
        "q": "heliotrope",
        "kind": "file",
        "project_id": project.project_id,
        "archived": "archived",
    }
    result = await search.client.get("/api/search", params=params)
    assert result.status_code == 200, result.text
    item = result.json()["items"][0]
    assert item["private_required"] and item["availability"] == "text_only"
    assert (await search.client.get("/api/search", params={**params, "archived": "active"})).json()[
        "items"
    ] == []
    assert (
        await search.client.get("/api/search", params={**params, "project_id": "missing"})
    ).status_code == 404


async def test_semantic_search_keeps_exact_matches_and_opens_a_ranked_file_passage(search):
    query = "heliotrope"
    exact = document(search, "message:exact")
    related = document(search, "message:related", text="A climbing garden plant needs a trellis.")
    passage = "A fragrant purple ornamental grew near the gate."
    retained = document(
        search,
        "file:retained:transcript",
        kind="file",
        availability="text_only",
        text="🌱 " * 2_400 + passage,
        target={"kind": "file", "file_id": "retained", "artifact": "transcript"},
    )

    async def rank_passage(passages):
        return [index for index, value in enumerate(passages) if passage in value]

    messages = SearchRanker()
    files = SearchRanker(rank_passage)
    search.service.semantic_rankers = {"message": messages, "document": files}
    baseline = await search.client.get("/api/search", params={"q": query})
    assert baseline.status_code == 200
    assert [item["source_id"] for item in baseline.json()["items"]] == [exact.source_id]
    assert "semantic_available" not in baseline.json()
    assert not messages.calls and not files.calls

    response = await search.client.get("/api/search", params={"q": query, "mode": "semantic"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["semantic_available"] is True
    assert body["items"][:1] == baseline.json()["items"]
    assert {hit["source_id"] for hit in body["items"][1:]} == {related.source_id, retained.source_id}
    assert len(body["items"]) == 3
    for hit in body["items"][1:]:
        assert hit["match_kind"] == "semantic" and hit["highlights"] == []
        assert not {"owner_id", "body_hash", "archived"} & hit.keys()
    for ranker in (messages, files):
        [(owner_id, ranked_query, _)] = ranker.calls
        assert owner_id == exact.owner_id and ranked_query == query
    assert related.text in messages.calls[0][2]
    assert not any(passage in value for value in messages.calls[0][2])
    assert not any(related.text in value for value in files.calls[0][2])

    [hit] = [hit for hit in body["items"] if hit["source_id"] == retained.source_id]
    assert hit["availability"] == "text_only" and hit["target"] == retained.target
    offset = hit["offset"]
    assert offset > 0 and hit["excerpt"] == retained.text[offset : offset + len(hit["excerpt"])]
    opened = await search.client.get(
        "/api/search/source",
        params={"source_id": hit["source_id"], "revision": hit["revision"], "offset": offset},
    )
    assert opened.status_code == 200, opened.text
    assert opened.json()["text"].startswith(hit["excerpt"])
    assert passage in opened.json()["text"]


async def test_related_search_ranks_an_older_passage_beyond_the_recent_sources(search):
    def saved_file(name, text, updated_at="2026-10-29T00:00:00Z"):
        return document(
            search, f"file:{name}:text", kind="file", text=text, updated_at=updated_at,
            target={"kind": "file", "file_id": name, "artifact": "text"},
        )

    query = "invoice archive"
    exact = saved_file("exact", "The invoice archive is indexed by year.")
    recent = saved_file("recent", "Paper receipts are kept in labeled folders.", "2026-10-30T00:00:00Z")
    for number in range(content_search.MAX_RELATED_SOURCES_PER_PROFILE + 2):
        saved_file(f"newer-{number}", "Keep cloud metrics for a week.")
    passage = "The kiln invoice stays in a labeled folder on site for seven years."
    older = saved_file(
        "older", "🌱 " * 2450 + passage + "☀ " * 750, "2026-02-01T00:00:00Z",
    )

    async def rank_passages(passages):
        return [index for index, text in enumerate(passages) if passage in text or text == recent.text]

    ranker = SearchRanker(rank_passages)
    search.service.semantic_rankers = {"document": ranker}
    owner = search.owners[0]
    scan = await search.service.prepare(owner.user_id, owner.storage_namespace)
    for _ in range(0, len(search.sources.documents), 5):
        await search.service._advance(owner.user_id, scan)
    assert "file" in scan.done

    baseline = await search.client.get("/api/search", params={"q": query, "kind": "file"})
    response = await search.client.get(
        "/api/search", params={"q": query, "mode": "semantic", "kind": "file"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["semantic_available"] and body["partial"]
    assert "Related matches cover only some saved sources and passages." in body["warnings"]
    assert [item["source_id"] for item in body["items"]] == [exact.source_id, older.source_id, recent.source_id]
    assert body["items"][:1] == baseline.json()["items"]
    [(_, ranked_query, ranked_passages)] = ranker.calls
    assert ranked_query == query and len(ranked_passages) <= SEMANTIC_MAX_PASSAGES
    assert exact.text not in ranked_passages
    hit = body["items"][1]
    assert hit["match_kind"] == "semantic" and passage in hit["excerpt"]
    opened = await search.client.get(
        "/api/search/source",
        params={"source_id": hit["source_id"], "revision": hit["revision"], "offset": hit["offset"]},
    )
    assert opened.status_code == 200, opened.text
    assert opened.json()["text"].startswith(hit["excerpt"])


async def test_related_agent_search_finds_a_passage_between_the_sampled_windows(native_search):
    search = native_search
    owner, other_owner = search.owners
    project = await search.store.projects.create(user_id=owner.user_id, name="Workshop")
    repository = search.store.agents
    query = "secure entry"
    detail = "The brass padlock sits beneath the blue shelf."
    before = "🌱a" * 2_300
    report = before + detail + "b" * (18_600 - len(before) - len(detail))
    companion = "c" * len(report)

    async def save_report(objective, text):
        async def execute(_task, stage):
            return text if stage == "review" else "Prepare the saved report."

        task = await repository.create(
            user_id=owner.user_id, objective=objective, request_id=objective,
            project_id=project.project_id,
        )
        assert await AgentRuntime(repository, execute).run_once()
        return task["id"]

    task_id = await save_report("Workshop inventory", report)
    await save_report("Garden inventory", companion)

    async def rank_passages(passages):
        return [index for index, passage in enumerate(passages) if detail in passage]

    ranker = SearchRanker(rank_passages)
    search.service.semantic_rankers = {"document": ranker}
    params = {"q": query, "kind": "agent", "project_id": project.project_id}
    exact = await search.client.post("/api/search", json=params)
    assert exact.status_code == 200, exact.text
    assert not exact.json()["items"] and not ranker.calls

    broad = await search.client.post("/api/search", json={**params, "kind": "all", "mode": "semantic"})
    assert broad.status_code == 200, broad.text
    assert broad.json()["semantic_available"] and not broad.json()["items"]
    [(_, _, broad_passages)] = ranker.calls
    assert len(broad_passages) == 6
    assert all(len(passage) <= content_search.EXCERPT_CHARS for passage in broad_passages)

    related = await search.client.post("/api/search", json={**params, "mode": "semantic"})
    assert related.status_code == 200, related.text
    body = related.json()
    assert body["semantic_available"] and body["partial"]
    assert "Related matches cover only some saved sources and passages." in body["warnings"]
    [result] = body["items"]
    assert result["target"]["task_id"] == task_id
    assert result["match_kind"] == "semantic" and detail in result["excerpt"]
    assert result["offset"] > 0
    assert result["excerpt"] == report[result["offset"]:result["offset"] + 600]
    [_, (ranked_owner, ranked_query, passages)] = ranker.calls
    assert (ranked_owner, ranked_query) == (owner.user_id, query)
    assert len(passages) == SEMANTIC_MAX_PASSAGES
    assert all(len(passage) == 600 for passage in passages)
    assert passages.count(companion[:600]) == SEMANTIC_MAX_PASSAGES // 2

    link = {key: result[key] for key in ("source_id", "revision", "offset")}
    opened = await search.client.get("/api/search/source", params=link)
    assert opened.status_code == 200, opened.text
    assert opened.json()["offset"] == result["offset"]
    assert opened.json()["text"].startswith(result["excerpt"])
    search.current[0] = other_owner
    denied = await search.client.get("/api/search/source", params=link)
    assert denied.status_code == 404


async def test_indexed_agent_search_reaches_older_reports_and_checks_current_access(native_search, monkeypatch):
    search = native_search
    owner, other_owner = search.owners
    repository = search.store.agents
    project = await search.store.projects.create(user_id=owner.user_id, name="Workshop")
    private_project = await search.store.projects.create(
        user_id=owner.user_id, name="Private workshop", private_required=True,
    )
    query = "secure entry"
    detail = "The brass padlock sits beneath the blue shelf."
    private_detail = "The spare brass padlock is behind the painted mural."
    foreign_detail = "Another brass padlock belongs to the ceramic studio."
    report = "🌱a" * 8_355 + detail + "b" * 1_800
    newer_report = "The seed trays arrive on Monday."
    identity = "d" * 64
    now = datetime(2026, 11, 1, 12, tzinfo=UTC)
    monkeypatch.setattr(repository, "_clock", lambda: now)

    async def save_report(principal, objective, text, project_id=None):
        nonlocal now
        now += timedelta(days=1)

        async def execute(_task, stage):
            return text if stage == "review" else "Prepare the saved report."

        task = await repository.create(
            user_id=principal.user_id, objective=objective, request_id=objective, project_id=project_id,
        )
        assert await AgentRuntime(repository, execute).run_once()
        completed = await repository.get(user_id=principal.user_id, task_id=task["id"])
        assert completed["status"] == "completed"
        return completed

    old = await save_report(owner, "Workshop inventory", report, project.project_id)
    for ordinal in range(content_search.MAX_RELATED_SOURCES_PER_PROFILE):
        await save_report(owner, f"Garden inventory {ordinal}", newer_report, project.project_id)
    await save_report(owner, "Restricted inventory", private_detail, private_project.project_id)
    foreign = await save_report(other_owner, "Studio inventory", foreign_detail)
    expected_sources = {f"agent:{task['id']}:report" for task in (old, foreign)}
    published, embedded = set(), []
    ready = asyncio.Event()
    publish = search.index.replace_passage_vectors

    async def observe_indexing(document, profile, windows):
        saved = await publish(document, profile, windows)
        if saved:
            published.add(document.source_id)
            if expected_sources <= published:
                ready.set()
        return saved

    async def rank_passages(passages):
        return [index for index, passage in enumerate(passages) if "brass padlock" in passage]

    class ReportRanker(SearchRanker):
        profile = SimpleNamespace(identity=identity, dimensions=2)
        min_score = 0.53

        async def embed_passages(self, owner_id, passages, *, authorize):
            assert authorize() and 0 < len(passages) <= SEMANTIC_MAX_PASSAGES
            assert all(len(passage) <= 600 for passage in passages)
            embedded.append((owner_id, passages))
            return [[1.0, 0.0] if "brass padlock" in passage else [0.0, 1.0] for passage in passages]

        async def rank_with_vector(self, owner_id, query, passages, *, authorize=None):
            return await self.rank(owner_id, query, passages, authorize=authorize), [1.0, 0.0]

    ranker = ReportRanker(rank_passages)
    search.service.semantic_rankers = {"document": ranker}
    search.service.passage_ranker = ranker
    monkeypatch.setattr(search.index, "replace_passage_vectors", observe_indexing)
    params = {"q": query, "mode": "semantic"}
    exact = await search.client.post("/api/search", json={"q": query, "kind": "agent"})
    assert exact.status_code == 200 and not exact.json()["items"]
    assert not ranker.calls
    await search.service.prepare(other_owner.user_id, other_owner.storage_namespace)
    await search.service.start()
    try:
        async with asyncio.timeout(6):
            await ready.wait()
        owner_batches = [passages for owner_id, passages in embedded if owner_id == owner.user_id]
        assert sum(any(passage.startswith("🌱a") for passage in batch) for batch in owner_batches) > 1
        assert not any(private_detail in passage for batch in owner_batches for passage in batch)

        for filters in ({"kind": "agent"}, {"kind": "all", "project_id": project.project_id}):
            response = await search.client.post("/api/search", json={**params, **filters})
            assert response.status_code == 200, response.text
            assert response.json()["semantic_available"]
            [result] = response.json()["items"]
            assert result["match_kind"] == "semantic" and not result["private_required"]
            assert result["target"]["task_id"] == old["id"]
            assert result["offset"] > 16_000 and detail in result["excerpt"]
            assert result["excerpt"] == report[result["offset"]:result["offset"] + 600]
        assert len(ranker.calls) == 2
        assert all(passages and set(passages) == {newer_report} for _, _, passages in ranker.calls)

        link = {key: result[key] for key in ("source_id", "revision", "offset")}
        opened = await search.client.get("/api/search/source", params=link)
        assert opened.status_code == 200, opened.text
        assert opened.json()["text"].startswith(result["excerpt"])

        search.current[0] = other_owner
        denied = await search.client.get("/api/search/source", params=link)
        assert denied.status_code == 404
        response = await search.client.post("/api/search", json={**params, "kind": "agent"})
        assert response.status_code == 200, response.text
        [result] = response.json()["items"]
        assert result["target"]["task_id"] == foreign["id"]

        search.current[0] = owner
        assert await repository.delete(user_id=owner.user_id, task_id=old["id"], expected_revision=old["revision"])
        response = await search.client.post("/api/search", json={**params, "kind": "agent"})
        assert response.status_code == 200, response.text
        assert not response.json()["items"]
    finally:
        await search.service.stop()


@pytest.mark.parametrize("available", [True, False])
async def test_indexed_file_search_reaches_older_paraphrases_and_preserves_fallback(search, available):
    owner = search.owners[0]
    project = await search.store.projects.create(user_id=owner.user_id, name="Workshop accounts")

    def saved_file(name, text, **changes):
        return document(search, f"file:{name}:text", **{
            "kind": "file",
            "text": text,
            "target": {"kind": "file", "file_id": name, "artifact": "text", "project_ids": [project.project_id]},
            **changes,
        })

    exact = saved_file("exact", "The invoice retention policy was updated.")
    recent = saved_file(
        "recent", "The audit team keeps a copy of each receipt.", updated_at="2026-10-30T00:00:00Z",
    )
    old_passage = "Supplier bills stay locked away for seven years before disposal."
    old = saved_file("old", "🌱 " * 1450 + old_passage + "☀ " * 500, updated_at="2026-02-01T00:00:00Z")
    repeated_passage = "Frost coated the window glass."
    duplicate = saved_file("duplicate", f"{repeated_passage}\n{repeated_passage}")
    stale = saved_file("stale", "The underlying document was replaced.")
    deleted = saved_file("deleted", "This document will be removed.")
    protected = saved_file("protected", old_passage, private_required=True)
    other_project = saved_file("elsewhere", old_passage, target={"kind": "file", "file_id": "elsewhere", "artifact": "text"})
    foreign = saved_file("foreign", old_passage, owner_id=search.owners[1].user_id)
    saved_file("archived", old_passage, archived=True)
    saved_file("too-early", old_passage, updated_at="2025-12-01T00:00:00Z")
    for number in range(content_search.MAX_RELATED_SOURCES_PER_PROFILE):
        saved_file(f"newer-{number}", "Seed the lawn in spring.")

    await search.index.replace_source(foreign)
    scan = await search.service.prepare(owner.user_id, owner.storage_namespace)
    for _ in range(0, len(search.sources.documents), 5):
        await search.service._advance(owner.user_id, scan)
    search.sources.deleted.add(deleted.source_id)

    class VectorRanker(SearchRanker):
        min_score = 0.53

        async def rank_with_vector(self, owner_id, query, passages):
            return await self.rank(owner_id, query, passages), [1.0, 0.0]

    async def rank_recent(passages):
        return [index for index, text in enumerate(passages) if text == recent.text]

    lookup_calls = []

    async def lookup(namespace, vector, file_ids, *, min_score):
        lookup_calls.append((namespace, vector))
        assert min_score == 0.53
        assert old.target["file_id"] in file_ids
        assert not {doc.target["file_id"] for doc in (protected, foreign, other_project, exact)} & set(file_ids)
        assert {"archived", "too-early"}.isdisjoint(file_ids)
        if not available:
            raise SemanticSearchUnavailableError("File vector index unavailable.")
        return [
            IndexedFileHit(duplicate.source_id, repeated_passage),
            IndexedFileHit(stale.source_id, old_passage),
            IndexedFileHit(deleted.source_id, deleted.text),
            IndexedFileHit(old.source_id, old_passage),
        ]

    ranker = VectorRanker(rank_recent)
    search.service.semantic_rankers = {"document": ranker}
    search.service.indexed_file_search = SimpleNamespace(lookup=lookup)
    params = {
        "q": "invoice retention", "kind": "file", "project_id": project.project_id,
        "archived": "active", "since": "2026-01-01",
    }
    exact_response = await search.client.post("/api/search", json=params)
    assert exact_response.status_code == 200, exact_response.text
    assert [item["source_id"] for item in exact_response.json()["items"]] == [exact.source_id]
    assert not lookup_calls and not ranker.calls
    response = await search.client.post("/api/search", json={**params, "mode": "semantic"})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["semantic_available"] is True
    assert lookup_calls == [(owner.storage_namespace, [1.0, 0.0])]
    [(_, _, passages)] = ranker.calls
    assert not any(old_passage in passage for passage in passages)
    expected = [exact.source_id, old.source_id, recent.source_id] if available else [exact.source_id, recent.source_id]
    assert [item["source_id"] for item in data["items"]] == expected
    if available:
        hit = data["items"][1]
        assert hit["excerpt"].startswith(old_passage) and hit["offset"] == old.text.index(old_passage)
        opened = await search.client.get(
            "/api/search/source",
            params={"source_id": hit["source_id"], "revision": hit["revision"], "offset": hit["offset"]},
        )
        assert opened.status_code == 200, opened.text
        assert opened.json()["text"].startswith(old_passage)


@pytest.mark.parametrize("available", [True, False])
async def test_indexed_chat_search_reaches_older_native_passages(native_search, monkeypatch, available):
    search = native_search
    owner, other_owner = search.owners
    conversations = search.store.conversations
    project = await search.store.projects.create(user_id=owner.user_id, name="Workshop accounts")
    other_project = await search.store.projects.create(user_id=owner.user_id, name="Workshop planning")
    query = "invoice retention"
    passage = "Supplier bills stay locked away for seven years before disposal."
    recent_text = "The audit team keeps a copy of each receipt."
    private_policy = ProcessingPolicy({"local:latest": "a" * 64}, "http://ollama:11434")

    async def save_turn(title, text, *, day="02-01", author=owner, project_id=project.project_id, private=False):
        saved_at = f"2026-{day}T12:00:00.000000+00:00"
        with monkeypatch.context() as patch:
            patch.setattr(app_repositories, "_utc_now", lambda: saved_at)
            chat = await conversations.create(
                user_id=author.user_id, title=title, project_id=project_id, private_required=private,
            )
            with processing_scope(private_policy) if private else nullcontext():
                started = await conversations.begin_run(
                    user_id=author.user_id, conversation_id=chat.conversation_id,
                    user_content="What do we keep?", expected_private_required=private,
                )
            assert started is not None
            finished = await conversations.finish_run(
                user_id=author.user_id, run_id=started.run.run_id, outcome="succeeded", assistant_content=text,
            )
        assert finished is not None
        projection_id = f"native:{started.run.run_id}"
        if not private:
            assert await search.store.chat_projections.mark_enqueued(projection_id=projection_id)
        message_ids = tuple(
            hashlib.sha256(f"{author.storage_namespace}|{chat.conversation_id}|{role}|archive|{projection_id}".encode())
            .hexdigest()[:32]
            for role in ("user", "assistant")
        )
        hit = IndexedChatHit(
            conversation_id=chat.conversation_id, created_at=started.run.started_at,
            message_ids=message_ids, text=text,
        )
        return finished.assistant_message, hit

    older, good = await save_turn("Old workshop policy", "🌱 " * 1200 + passage + " ☀" * 250)
    good = replace(good, text=passage)
    exact, _ = await save_turn("Current policy", "The invoice retention policy changed.", day="10-30")
    recent, _ = await save_turn("Audit receipts", recent_text, day="10-30")
    for number in range(content_search.MAX_RELATED_SOURCES_PER_PROFILE):
        await save_turn(f"Recent {number}", "The weather station records temperature.", day="10-29")
    changed, outdated = await save_turn("Changed record", passage)
    _, wrong_project = await save_turn("Other project", passage, project_id=other_project.project_id)
    _, foreign = await save_turn("Other owner", passage, author=other_owner, project_id=None)
    _, protected = await save_turn("Private conversation", passage, private=True, project_id=None)
    _, archived = await save_turn("Archived conversation", passage)
    await conversations.update(user_id=owner.user_id, conversation_id=archived.conversation_id, archived=True)
    detached, moved = await save_turn("To move during lookup", passage)

    async def rank_recent(passages):
        return [index for index, text in enumerate(passages) if text == recent_text]

    class VectorRanker(SearchRanker):
        min_score = 0.40

        async def rank_with_vector(self, owner_id, query, passages):
            return await self.rank(owner_id, query, passages), [1.0, 0.0]

    lookup_calls = []

    async def lookup(namespace, vector, conversation_ids, *, min_score):
        lookup_calls.append((namespace, vector))
        assert min_score == 0.40
        assert {good.conversation_id, moved.conversation_id} <= set(conversation_ids)
        assert not {item.conversation_id for item in (wrong_project, foreign, protected, archived)} & set(conversation_ids)
        if not available:
            raise SemanticSearchUnavailableError("Archive provider details are private.")
        # Simulate results from a vector replica while the canonical sources change.
        with search.store._lock, search.store._conn:
            search.store._conn.execute(
                "UPDATE app_messages SET content=? WHERE message_id=?",
                ("The prior record was replaced.", changed.message_id),
            )
        await conversations.update(
            user_id=owner.user_id, conversation_id=detached.conversation_id,
            project_id=other_project.project_id, update_project=True,
        )
        return [outdated, moved, wrong_project, foreign, protected, archived, good]

    ranker = VectorRanker(rank_recent)
    search.service.semantic_rankers = {"message": ranker}
    search.service.indexed_chat_search = SimpleNamespace(lookup=lookup)
    params = {"q": query, "kind": "message", "project_id": project.project_id, "archived": "active"}
    baseline = await search.client.post("/api/search", json=params)
    assert baseline.status_code == 200, baseline.text
    assert [item["target"]["message_id"] for item in baseline.json()["items"]] == [exact.message_id]
    assert not lookup_calls and not ranker.calls

    response = await search.client.post("/api/search", json={**params, "mode": "semantic"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["semantic_available"] is True
    assert "Archive provider details" not in response.text
    assert lookup_calls == [(owner.storage_namespace, [1.0, 0.0])]
    [(_, ranked_query, texts)] = ranker.calls
    assert ranked_query == query and len(texts) <= SEMANTIC_MAX_PASSAGES
    assert not any(passage in text for text in texts)
    assert body["items"][:1] == baseline.json()["items"]
    related = {item["target"]["message_id"]: item for item in body["items"][1:]}
    assert set(related) == ({recent.message_id, older.message_id} if available else {recent.message_id})
    if available:
        result = related[older.message_id]
        assert result["match_kind"] == "semantic"
        assert result["target"]["conversation_id"] == older.conversation_id
        assert result["offset"] == len("🌱 " * 1200) and result["excerpt"].startswith(passage)
        opened = await search.client.get("/api/search/source", params={
            "source_id": result["source_id"], "revision": result["revision"], "offset": result["offset"],
        })
        assert opened.status_code == 200, opened.text
        assert opened.json()["target"] == result["target"]
        assert opened.json()["text"].startswith(passage)


@pytest.mark.parametrize("fault", [None, "spliced", "timestamp", "edited", "moved", "deleted"])
async def test_indexed_chat_search_follows_imported_turns_to_owned_messages(native_search, fault):
    search = native_search
    owner, other_owner = search.owners
    project = await search.store.projects.create(user_id=owner.user_id, name="Workshop")
    another = await search.store.projects.create(user_id=owner.user_id, name="Store room")
    saved_at = "2026-03-09T12:00:00Z"
    later = "2026-03-10T12:00:00Z"
    user_id, assistant_id, later_user_id, later_assistant_id = (digit * 32 for digit in "1234")
    detail = "The bronze padlock hangs beside the spare hinges."
    prefix = "🌱 " * 950
    answer = prefix + detail + " ☀" * 2100

    def import_chat(principal, archive_id, messages):
        export = ArchiveExport.model_validate({
            "schema_version": 1,
            "audrey_user_id": principal.user_id,
            "account_email": principal.email,
            "items": [{
                "message_id": message_id, "conversation_id": archive_id,
                "conversation_title": archive_id, "conversation_created_at": "",
                "conversation_updated_at": "", "role": role, "content": content,
                "created_at": stamp, "archived_at": stamp, "partial": False,
                "virtual_model": "", "concrete_model": "", "prompt_tokens": 0,
                "completion_tokens": 0,
            } for message_id, role, content, stamp in messages],
        })
        imported = search.store.history_imports.apply(
            user_id=principal.user_id, email=principal.email, export=export,
        )
        assert imported.new_messages == len(messages)

    import_chat(owner, "old-workshop", [
        (user_id, "user", "Could you locate this?", saved_at),
        (assistant_id, "assistant", answer, saved_at),
        (later_user_id, "user", "What else?", later),
        (later_assistant_id, "assistant", "A shelf is empty.", later),
    ])
    import_chat(owner, "unassigned-chat", [("5" * 32, "user", "Outside the project.", saved_at)])
    import_chat(other_owner, "foreign-chat", [("6" * 32, "user", "Another account.", saved_at)])
    conversations = search.store.conversations
    owned_chats = await conversations.list_for_user(user_id=owner.user_id)
    chat = next(chat for chat in owned_chats if chat.title == "old-workshop")
    await conversations.update(
        user_id=owner.user_id, conversation_id=chat.conversation_id,
        project_id=project.project_id, update_project=True,
    )
    messages = await conversations.list_messages(user_id=owner.user_id, conversation_id=chat.conversation_id)
    assert messages is not None
    assistant = next(message for message in messages if message.content == answer)

    class VectorRanker(SearchRanker):
        min_score = 0.40

        async def rank_with_vector(self, owner_id, query, passages):
            await self.rank(owner_id, query, passages)
            return [], [1.0, 0.0]

    lookup_calls = []

    async def lookup(namespace, vector, conversation_ids, *, min_score):
        lookup_calls.append((namespace, vector))
        assert min_score == 0.40
        assert {"old-workshop", chat.conversation_id} <= set(conversation_ids)
        assert not {"unassigned-chat", "foreign-chat"} & set(conversation_ids)
        if fault == "edited":
            with search.store._lock, search.store._conn:
                search.store._conn.execute(
                    "UPDATE app_messages SET content=? WHERE message_id=?",
                    ("The shelf was cleared.", assistant.message_id),
                )
        elif fault == "moved":
            await conversations.update(
                user_id=owner.user_id, conversation_id=chat.conversation_id,
                project_id=another.project_id, update_project=True,
            )
        elif fault == "deleted":
            assert await conversations.delete(user_id=owner.user_id, conversation_id=chat.conversation_id)
        return [IndexedChatHit(
            "old-workshop", later if fault == "timestamp" else saved_at,
            (later_user_id if fault == "spliced" else user_id, assistant_id), detail,
        )]

    ranker = VectorRanker()
    search.service.semantic_rankers = {"message": ranker}
    search.service.indexed_chat_search = SimpleNamespace(lookup=lookup)
    params = {"q": "equipment placement", "kind": "message", "project_id": project.project_id}
    excluded = await search.client.post("/api/search", json={**params, "mode": "semantic", "archived": "active"})
    assert excluded.status_code == 200 and not excluded.json()["items"]
    assert not lookup_calls and not ranker.calls

    response = await search.client.post("/api/search", json={**params, "mode": "semantic", "archived": "archived"})
    assert response.status_code == 200, response.text
    assert response.json()["semantic_available"]
    assert lookup_calls == [(owner.storage_namespace, [1.0, 0.0])]
    [(_, _, sampled)] = ranker.calls
    assert sampled and not any(detail in passage for passage in sampled)
    if fault is not None:
        assert not response.json()["items"]
        return
    [result] = response.json()["items"]
    assert result["match_kind"] == "semantic"
    assert result["target"]["conversation_id"] == chat.conversation_id
    assert result["target"]["message_id"] == assistant.message_id
    assert result["offset"] == len(prefix) and result["excerpt"].startswith(detail)
    link = {key: result[key] for key in ("source_id", "revision", "offset")}
    opened = await search.client.get("/api/search/source", params=link)
    assert opened.status_code == 200, opened.text
    assert opened.json()["text"].startswith(detail)
    search.current[0] = other_owner
    denied = await search.client.get("/api/search/source", params=link)
    assert denied.status_code == 404


async def test_semantic_candidates_apply_live_owner_project_date_archive_and_private_fences(search):
    owner = search.owners[0]
    project = await search.store.projects.create(user_id=owner.user_id, name="Field notes")
    target = {"kind": "file", "artifact": "text", "project_ids": [project.project_id]}

    def saved_file(source, **changes):
        return document(search, f"file:{source}:text", **{
            "kind": "file",
            "archived": True,
            "text": f"Unique {source} marker",
            "target": {**target, "file_id": source},
            **changes,
        })

    current = saved_file("eligible", updated_at="2026-10-30T01:00:00+02:00")
    private = saved_file("private", private_required=True, text="Private heliotrope marker")
    foreign = saved_file("foreign", owner_id=search.owners[1].user_id)
    await search.index.replace_source(foreign)
    saved_file("active", archived=False)
    saved_file("old", updated_at="2026-10-28T23:59:59Z")
    saved_file("elsewhere", target={"kind": "file", "artifact": "text", "file_id": "elsewhere"})
    detached = saved_file("detached")
    revoked = saved_file("newly-private")
    document(search, "message:excluded", text="Unique message marker")
    scan = await search.service.prepare(owner.user_id, owner.storage_namespace)
    await search.service._advance(owner.user_id, scan)
    # These two records still appear ordinary and linked in the projection.
    search.sources.documents[detached.source_id] = replace(
        detached, target={**detached.target, "project_ids": []}, revision="2"
    )
    search.sources.documents[revoked.source_id] = replace(revoked, private_required=True, revision="2")

    messages, files = SearchRanker(), SearchRanker()
    search.service.semantic_rankers = {"message": messages, "document": files}
    response = await search.client.get(
        "/api/search",
        params={
            "q": "heliotrope marker",
            "mode": "semantic",
            "kind": "file",
            "project_id": project.project_id,
            "archived": "archived",
            "since": "2026-10-29",
            "until": "2026-10-29",
        },
    )
    assert response.status_code == 200, response.text
    exact, related = response.json()["items"]
    assert exact["source_id"] == private.source_id and exact["private_required"]
    assert exact.get("match_kind") != "semantic"
    assert related["source_id"] == current.source_id and related["match_kind"] == "semantic"
    assert not messages.calls
    assert files.calls == [(owner.user_id, "heliotrope marker", [current.text])]


@pytest.mark.parametrize("private_required", [False, True])
async def test_related_search_covers_the_selected_projects_saved_knowledge(native_search, private_required):
    search = native_search
    owner, other_owner = search.owners
    project = await search.store.projects.create(
        user_id=owner.user_id, name="Workshop", private_required=private_required,
    )
    other_project = await search.store.projects.create(user_id=owner.user_id, name="Stockroom")
    knowledge = search.store.knowledge

    async def save_note(project_id, text):
        previous = await knowledge.get_text(user_id=owner.user_id, project_id=project_id)
        _, [entry_id] = await knowledge.save_text(
            user_id=owner.user_id, project_id=project_id, text=text, expected_revision=previous["revision"],
        )
        return entry_id

    query = "precision tool storage"
    detail = "The blue calipers are kept behind the spare hinges."
    before = "🌱a" * 700
    note = before + detail + "b" * (8_000 - len(before) - len(detail))
    entry_id = await save_note(project.project_id, note)
    other_note = "The brass ruler sits beside the oak clamp."
    await save_note(other_project.project_id, other_note)

    async def rank_passages(passages):
        return [index for index, passage in enumerate(passages) if detail in passage]

    ranker = SearchRanker(rank_passages)
    search.service.semantic_rankers = {"document": ranker}
    search.service.private_semantic_enabled = True
    params = {"q": query, "kind": "knowledge", "project_id": project.project_id}
    exact = await search.client.post("/api/search", json=params)
    assert exact.status_code == 200, exact.text
    assert exact.json()["items"] == []
    assert not ranker.calls

    related = await search.client.post("/api/search", json={**params, "mode": "semantic"})
    assert related.status_code == 200, related.text
    body = related.json()
    assert body["semantic_available"] is True
    assert "Related matches cover only some saved sources and passages." not in body["warnings"]
    [result] = body["items"]
    assert (result["match_kind"], result["private_required"]) == ("semantic", private_required)
    assert result["source_id"] == f"knowledge:{entry_id}"
    assert result["target"]["project_id"] == project.project_id
    assert result["offset"] == 1_000 and result["excerpt"] == note[1_000:1_600]
    assert detail in result["excerpt"]
    # At the text limit, overlapped windows reach every character in one batch.
    offsets = [*range(0, len(note) - 600, 500), len(note) - 600]
    assert len(offsets) == SEMANTIC_MAX_PASSAGES
    assert ranker.calls == [(owner.user_id, query, [note[i:i + 600] for i in offsets])]
    assert ranker.checked_authority == ([True] if private_required else [])

    link = {key: result[key] for key in ("source_id", "revision", "offset")}
    opened = await search.client.get("/api/search/source", params=link)
    assert opened.status_code == 200, opened.text
    assert opened.json()["offset"] == result["offset"]
    assert opened.json()["text"].startswith(result["excerpt"])

    # All-Project Search uses the limited sample and excludes Private passages.
    broad = await search.client.post("/api/search", json={"q": query, "kind": "knowledge", "mode": "semantic"})
    assert broad.status_code == 200, broad.text
    assert broad.json()["items"] == []
    [_, (_, _, broad_passages)] = ranker.calls
    assert other_note in broad_passages
    assert all(len(passage) <= content_search.EXCERPT_CHARS for passage in broad_passages)
    if private_required:
        assert broad_passages == [other_note]

    search.current[0] = other_owner
    denied = await search.client.get("/api/search/source", params=link)
    assert denied.status_code == 404


@pytest.mark.parametrize("edited_during_search", [False, True])
async def test_indexed_knowledge_reaches_an_older_project_and_checks_the_current_note(
    native_search, edited_during_search,
):
    search = native_search
    owner, other_owner = search.owners
    knowledge = search.store.knowledge
    query = "precision instrument storage"
    detail = "The brass calipers are behind the green vice."
    note = "🌱 " * 275 + detail + " A cedar crate collects offcuts." * 30
    recent = "The seed trays arrive on Monday."
    private = "The workshop alarm belongs to the custodian."
    identity = "a" * 64

    async def save_note(principal, project, text):
        previous = await knowledge.get_text(user_id=principal.user_id, project_id=project.project_id)
        _, [entry_id] = await knowledge.save_text(
            user_id=principal.user_id, project_id=project.project_id, text=text,
            expected_revision=previous["revision"],
        )
        document = await search.service.reader.resolve(
            principal.user_id, principal.storage_namespace, f"knowledge:{entry_id}",
        )
        assert document is not None
        await search.index.replace_source(document)
        return document

    workshop = await search.store.projects.create(user_id=owner.user_id, name="Workshop")
    old_note = await save_note(owner, workshop, note)
    assert await search.index.replace_passage_vectors(old_note, identity, [(500, 600, [1.0, 0.0])])
    for ordinal in range(content_search.MAX_RELATED_SOURCES_PER_PROFILE + 1):
        project = await search.store.projects.create(user_id=owner.user_id, name=f"Garden {ordinal + 1}")
        await save_note(owner, project, f"{recent} Batch {ordinal + 1}.")
    private_project = await search.store.projects.create(
        user_id=owner.user_id, name="Private details", private_required=True,
    )
    private_note = await save_note(owner, private_project, private)
    assert not await search.index.replace_passage_vectors(
        private_note, identity, [(0, len(private), [1.0, 0.0])],
    )
    foreign_project = await search.store.projects.create(user_id=other_owner.user_id, name="Other workshop")
    foreign_note = await save_note(other_owner, foreign_project, "The micrometer is on the shelf.")
    assert await search.index.replace_passage_vectors(
        foreign_note, identity, [(0, len(foreign_note.text), [1.0, 0.0])],
    )

    class KnowledgeRanker(SearchRanker):
        profile = SimpleNamespace(identity=identity, dimensions=2)
        min_score = 0.53

        async def rank_with_vector(self, owner_id, query, passages, *, authorize=None):
            await self.rank(owner_id, query, passages, authorize=authorize)
            if edited_during_search:
                version = await knowledge.get_text(user_id=owner.user_id, project_id=workshop.project_id)
                await knowledge.save_text(
                    user_id=owner.user_id, project_id=workshop.project_id,
                    text="The workshop inventory has been cleared.", expected_revision=version["revision"],
                )
            return [], [1.0, 0.0]

    ranker = KnowledgeRanker()
    search.service.semantic_rankers = {"document": ranker}
    search.service.passage_ranker = ranker
    params = {"q": query, "kind": "knowledge"}
    exact = await search.client.post("/api/search", json=params)
    assert exact.status_code == 200 and not exact.json()["items"]
    assert not ranker.calls

    related = await search.client.post("/api/search", json={**params, "mode": "semantic"})
    assert related.status_code == 200, related.text
    assert related.json()["semantic_available"]
    [(ranked_owner, ranked_query, passages)] = ranker.calls
    assert (ranked_owner, ranked_query) == (owner.user_id, query)
    assert len(passages) == content_search.MAX_RELATED_SOURCES_PER_PROFILE
    assert all(passage.startswith(recent) for passage in passages)
    link = {"source_id": old_note.source_id, "revision": str(old_note.revision), "offset": 500}
    if edited_during_search:
        assert not related.json()["items"]
        stale = await search.client.get("/api/search/source", params=link)
        assert stale.status_code == 409
        return

    [result] = related.json()["items"]
    assert result["match_kind"] == "semantic" and not result["private_required"]
    assert result["source_id"] == old_note.source_id
    assert result["target"]["project_id"] == workshop.project_id
    assert result["offset"] == 500 and result["excerpt"] == note[500:1_100]
    assert detail in result["excerpt"]
    opened = await search.client.get("/api/search/source", params=link)
    assert opened.status_code == 200, opened.text
    assert opened.json()["offset"] == result["offset"]
    assert opened.json()["text"].startswith(result["excerpt"])
    search.current[0] = other_owner
    denied = await search.client.get("/api/search/source", params=link)
    assert denied.status_code == 404


async def test_background_knowledge_index_cannot_publish_a_late_embedding_after_purge(
    native_search, monkeypatch,
):
    search = native_search
    service = search.service
    owner = search.owners[0]
    identity = "b" * 64
    texts = [f"The river pebble is in cabinet {ordinal}." for ordinal in (1, 2)]
    for ordinal, note in enumerate(texts, start=1):
        project = await search.store.projects.create(user_id=owner.user_id, name=f"Room {ordinal}")
        version = await search.store.knowledge.get_text(user_id=owner.user_id, project_id=project.project_id)
        await search.store.knowledge.save_text(
            user_id=owner.user_id, project_id=project.project_id, text=note,
            expected_revision=version["revision"],
        )

    entered, release, finished = (asyncio.Event() for _ in range(3))
    embedded, write_attempts = [], []

    async def embed(owner_id, passages, *, authorize):
        assert asyncio.current_task() is service._passage_task
        assert owner_id == owner.user_id and authorize()
        embedded.extend(passages)
        if len(embedded) == 2:
            entered.set()
            await release.wait()
            assert not authorize()
        return [[1.0, 0.0] for _ in passages]

    original_embed_note = service._index_passage_source

    async def observe_indexing(*args):
        await original_embed_note(*args)
        if entered.is_set():
            finished.set()

    original_publish = search.index.replace_passage_vectors

    async def observe_publish(document, profile, windows):
        write_attempts.append(document.source_id)
        return await original_publish(document, profile, windows)

    monkeypatch.setattr(service, "_index_passage_source", observe_indexing)
    monkeypatch.setattr(search.index, "replace_passage_vectors", observe_publish)
    service.passage_ranker = SimpleNamespace(
        profile=SimpleNamespace(identity=identity, dimensions=2), embed_passages=embed,
    )
    scope = dict(kinds=("knowledge",), project_id=None, archived=None, since=None, until=None, exclude=set(), min_score=0.53)

    await service.start()
    try:
        async with asyncio.timeout(5):
            exact = await search.client.post("/api/search", json={"q": "river pebble", "kind": "knowledge"})
            assert exact.status_code == 200 and len(exact.json()["items"]) == 2
            await entered.wait()
            assert sorted(embedded) == texts
            [persisted] = await search.index.related_passage_vectors(owner.user_id, identity, [1.0, 0.0], **scope)
            assert write_attempts == [persisted[0]]

            await search.store.purge_local_user_data(user_id=owner.user_id)
            await service.purge_owner(owner.user_id)
            release.set()
            await finished.wait()
            assert write_attempts == [persisted[0]]
            assert await search.index.list_sources(owner.user_id) == []
            assert await search.index.related_passage_vectors(owner.user_id, identity, [1.0, 0.0], **scope) == []
    finally:
        await service.stop()


async def test_private_project_related_search_uses_only_the_selected_owned_scope(search):
    owner, other = search.owners
    private, unrelated = [
        await search.store.projects.create(user_id=owner.user_id, name=name, private_required=True)
        for name in ("Private notes", "Other private notes")
    ]
    ordinary = await search.store.projects.create(user_id=owner.user_id, name="Ordinary notes")

    def saved(source, text, project, **changes):
        return document(search, f"message:{source}", **{
            "project_id": project.project_id,
            "private_required": project.private_required,
            "text": text,
            **changes,
        })

    exact = saved("exact", "The private garden has a heliotrope.", private)
    eligible = saved("eligible", "A fragrant purple flower blooms by the porch.", private)
    unrelated_hit = saved("elsewhere", "An unrelated protected record.", unrelated)
    ordinary_hit = saved("ordinary", "A lavender flower grows on the windowsill.", ordinary)
    inconsistent = saved("ordinary-in-private", "An ordinary row.", private, private_required=False)
    foreign = saved("foreign", "A different owner's private record.", private, owner_id=other.user_id)
    await search.index.replace_source(foreign)
    search.service.private_semantic_enabled = True
    ranker = SearchRanker()
    search.service.semantic_rankers = {"message": ranker}
    params = {"q": "heliotrope", "kind": "message", "project_id": private.project_id}

    opted_out = await search.client.post("/api/search", json=params)
    assert opted_out.status_code == 200, opted_out.text
    assert opted_out.headers["cache-control"] == "private, no-store"
    assert [hit["source_id"] for hit in opted_out.json()["items"]] == [exact.source_id]
    assert not ranker.calls

    response = await search.client.post("/api/search", json={**params, "mode": "semantic"})
    assert response.status_code == 200, response.text
    assert response.json()["semantic_available"] is True
    assert response.json()["items"][:1] == opted_out.json()["items"]
    [hit] = response.json()["items"][1:]
    assert hit["source_id"] == eligible.source_id and hit["private_required"]
    assert hit["match_kind"] == "semantic"
    assert ranker.calls == [(owner.user_id, params["q"], [eligible.text])]
    assert ranker.checked_authority == [True]
    link = {"source_id": hit["source_id"], "revision": hit["revision"], "offset": hit["offset"]}
    opened = await search.client.get("/api/search/source", params=link)
    assert opened.status_code == 200, opened.text
    assert opened.json()["private_required"] and opened.json()["text"] == eligible.text

    # Ordinary and legacy searches may use the same ranker; none may send protected passages.
    for method, arguments in (
        ("GET", {"params": {**params, "mode": "semantic"}}),
        ("POST", {"json": {"q": params["q"], "mode": "semantic"}}),
        ("POST", {"json": {**params, "mode": "semantic", "project_id": ordinary.project_id}}),
    ):
        result = await search.client.request(method, "/api/search", **arguments)
        assert result.status_code == 200, result.text
        assert all(not row["private_required"] or row.get("match_kind") != "semantic" for row in result.json()["items"])
    assert any(ordinary_hit.text in texts for _, _, texts in ranker.calls[1:])
    protected_texts = {exact.text, eligible.text, unrelated_hit.text, foreign.text}
    assert all(protected_texts.isdisjoint(texts) for _, _, texts in ranker.calls[1:])
    assert inconsistent.text not in ranker.calls[0][2]
    assert ranker.checked_authority == [True]

    search.current[0] = other
    call_count = len(ranker.calls)
    denied = await search.client.post("/api/search", json={**params, "mode": "semantic"})
    assert denied.status_code == 404
    denied_source = await search.client.get("/api/search/source", params=link)
    assert denied_source.status_code == 404
    assert len(ranker.calls) == call_count


@pytest.mark.parametrize("failure", ["disabled", "unavailable", "revoked", "deleted_after_admission"])
async def test_private_project_semantic_failure_keeps_exact_results(search, failure):
    owner = search.owners[0]
    project = await search.store.projects.create(
        user_id=owner.user_id, name="Private notes", private_required=True,
    )
    context = {"project_id": project.project_id, "private_required": True}
    exact = document(search, "message:exact", text="A saved heliotrope fact.", **context)
    candidate = document(search, "message:related", text="Private flowers beside the house.", **context)
    search.service.private_semantic_enabled = failure != "disabled"

    async def complete_rank(_passages):
        if failure == "deleted_after_admission":
            search.sources.deleted.add(candidate.source_id)
            return [0]
        raise SemanticSearchUnavailableError("sensitive provider detail")

    class RankerAtDispatch(SearchRanker):
        async def rank(self, owner_id, query, passages, *, authorize=None):
            if failure == "revoked":
                # Simulate a canonical edit while waiting for model admission.
                search.sources.documents[candidate.source_id] = replace(
                    candidate, project_id=None, revision="2",
                )
            return await super().rank(owner_id, query, passages, authorize=authorize)

    ranker = RankerAtDispatch(complete_rank)
    search.service.semantic_rankers = {"message": ranker}
    response = await search.client.post("/api/search", json={
        "q": "heliotrope", "project_id": project.project_id, "mode": "semantic",
    })
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["partial"]
    if failure != "deleted_after_admission":
        assert body["semantic_available"] is False
    assert [hit["source_id"] for hit in body["items"]] == [exact.source_id]
    assert body["items"][0]["private_required"]
    assert "sensitive provider detail" not in response.text
    assert ranker.checked_authority == {
        "disabled": [], "unavailable": [True], "revoked": [False], "deleted_after_admission": [True],
    }[failure]
    assert bool(ranker.calls) == (failure in {"unavailable", "deleted_after_admission"})


async def test_late_semantic_ranking_cannot_publish_revised_or_deleted_sources(search):
    deleted = document(search, "message:deleted", text="A plant starts from a cutting.")
    revised = document(search, "message:revised", text="A flower blooms in purple.")
    exact = document(search, "message:exact")
    retained = document(search, "message:retained", text="A fragrant plant with broad leaves.")
    started, release = asyncio.Event(), asyncio.Event()

    async def rank_while_sources_change(passages):
        started.set()
        await release.wait()
        return list(range(len(passages)))

    search.service.semantic_rankers = {
        "message": SearchRanker(rank_while_sources_change),
        "document": SearchRanker(),
    }
    pending = asyncio.create_task(
        search.client.get("/api/search", params={"q": "heliotrope", "mode": "semantic"})
    )
    try:
        await asyncio.wait_for(started.wait(), 2)
        search.sources.deleted.update((deleted.source_id, exact.source_id))
        search.sources.documents[revised.source_id] = replace(revised, text="New text", revision="2")
    finally:
        release.set()
        response = await asyncio.wait_for(pending, 2)
    assert response.status_code == 200, response.text
    body = response.json()
    assert [hit["source_id"] for hit in body["items"]] == [retained.source_id]
    assert body["partial"] and body["next_cursor"] is None


async def test_semantic_ranking_failure_keeps_exact_results_and_mode_bound_cursor(search):
    for number in range(30):
        document(search, f"message:{number:03}")
    document(search, "message:related", text="A fragrant ornamental.")

    async def unavailable(_passages):
        raise SemanticSearchUnavailableError("private dependency detail")

    messages = SearchRanker(unavailable)
    search.service.semantic_rankers = {"message": messages, "document": SearchRanker()}
    params = {"q": "heliotrope"}
    exact = (await search.client.get("/api/search", params=params)).json()
    response = await search.client.get("/api/search", params={**params, "mode": "semantic"})
    assert response.status_code == 200, response.text
    semantic = response.json()
    assert semantic["items"] == exact["items"] and semantic["partial"]
    assert semantic["semantic_available"] is False
    assert "private dependency detail" not in response.text
    assert semantic["next_cursor"] and exact["next_cursor"]
    assert messages.calls
    for invalid in (
        {"mode": "semantic", "cursor": exact["next_cursor"]},
        {"cursor": semantic["next_cursor"]},
    ):
        crossed = await search.client.get("/api/search", params={**params, **invalid})
        assert crossed.status_code == 422
    next_page = await search.client.get(
        "/api/search",
        params={**params, "mode": "semantic", "cursor": semantic["next_cursor"]},
    )
    assert next_page.status_code == 200, next_page.text
    assert len(next_page.json()["items"]) == 5 and next_page.json()["next_cursor"] is None
    assert all(hit.get("match_kind") != "semantic" for hit in next_page.json()["items"])


async def test_busy_semantic_search_does_not_block_exact_search_or_queue_more_ranking(search):
    exact = document(search, "message:exact")
    related = document(search, "message:related", text="A fragrant ornamental.")
    started, release = asyncio.Event(), asyncio.Event()

    async def held_rank(passages):
        started.set()
        await release.wait()
        return list(range(len(passages)))

    messages = SearchRanker(held_rank)
    search.service.semantic_rankers = {"message": messages, "document": SearchRanker()}
    params = {"q": "heliotrope"}
    semantic_params = {**params, "mode": "semantic"}
    pending = asyncio.create_task(search.client.get("/api/search", params=semantic_params))
    try:
        await asyncio.wait_for(started.wait(), 2)
        exact_response, busy_response = await asyncio.wait_for(
            asyncio.gather(
                search.client.get("/api/search", params=params),
                search.client.get("/api/search", params=semantic_params),
            ),
            2,
        )
        assert exact_response.status_code == busy_response.status_code == 200
        assert [hit["source_id"] for hit in exact_response.json()["items"]] == [exact.source_id]
        assert busy_response.json()["items"] == exact_response.json()["items"]
        assert busy_response.json()["semantic_available"] is False and busy_response.json()["partial"]
        assert len(messages.calls) == 1 and not pending.done()
    finally:
        release.set()
        completed = await asyncio.wait_for(pending, 2)
    assert completed.status_code == 200 and completed.json()["semantic_available"] is True
    assert [hit["source_id"] for hit in completed.json()["items"]] == [exact.source_id, related.source_id]


@pytest.mark.parametrize("query", ["!", "a " * 13, "x" * 257, "\x00"])
async def test_query_bounds(search, query):
    assert (await search.client.get("/api/search", params={"q": query})).status_code == 422


async def test_source_pages_use_real_character_offsets_and_reject_out_of_range(search):
    value = document(search, text="😀" * 4100 + "heliotrope")
    response = await search.client.get(
        "/api/search/source", params={"source_id": value.source_id, "revision": "1", "offset": 3990}
    )
    body = response.json()
    assert body["text"] == value.text[3990:] and body["offset"] == 3990
    assert body["total_chars"] == 4110 and body["next_offset"] is None
    assert (
        await search.client.get(
            "/api/search/source",
            params={"source_id": value.source_id, "revision": "1", "offset": 5000},
        )
    ).status_code == 422


async def test_bounded_backfill_and_reconciliation_remove_deleted_sources(search):
    for number in range(60):
        document(search, f"message:{number:03}")
    owner = search.owners[0]
    scan = await search.service.prepare(owner.user_id, owner.storage_namespace)
    assert len(await search.index.list_sources(owner.user_id)) == 50
    assert "message" not in scan.done
    await search.service._advance(owner.user_id, scan)
    assert len(await search.index.list_sources(owner.user_id)) == 60
    search.sources.documents.pop("message:059")
    scan.completed_at = 1
    await search.service.prepare(owner.user_id, owner.storage_namespace)
    await search.service._advance(owner.user_id, scan)
    assert len(await search.index.list_sources(owner.user_id)) == 59
    assert all(page[3] <= 50 for page in search.sources.pages)


async def test_startup_recovery_removes_disabled_owner_projection(search):
    value = document(search)
    await search.index.replace_source(value)
    with search.store._lock:
        search.store._conn.execute(
            "UPDATE app_users SET status='disabled' WHERE user_id=?", (value.owner_id,)
        )
        search.store._conn.commit()
    await search.service.start()
    assert await search.index.list_sources(value.owner_id) == []


async def test_unchanged_periodic_scan_skips_projection_writes_and_preserves_cursor(
    search, monkeypatch
):
    for number in range(30):
        document(search, f"message:{number:03}")
    writes = []
    original = search.index.replace_source

    async def replace_source(value):
        writes.append(value.source_id)
        await original(value)

    monkeypatch.setattr(search.index, "replace_source", replace_source)
    page = (await search.client.get("/api/search", params={"q": "heliotrope"})).json()
    assert len(writes) == 30
    scan = search.service._owners[search.owners[0].user_id]
    generation = scan.generation
    scan.completed_at = 1
    response = await search.client.get(
        "/api/search", params={"q": "heliotrope", "cursor": page["next_cursor"]}
    )
    assert response.status_code == 200 and len(response.json()["items"]) == 5
    assert len(writes) == 30 and scan.generation == generation


async def test_projection_changes_invalidate_offset_cursor_instead_of_skipping_sources(search):
    for number in range(30):
        document(search, f"message:{number:03}")
    page = (await search.client.get("/api/search", params={"q": "heliotrope"})).json()
    search.sources.documents.pop("message:000")
    search.service._owners[search.owners[0].user_id].completed_at = 1
    response = await search.client.get(
        "/api/search", params={"q": "heliotrope", "cursor": page["next_cursor"]}
    )
    assert response.status_code == 422
    assert "Search again" in response.json()["detail"]


async def test_stale_hydration_does_not_issue_a_cursor_into_shifted_projection(search):
    for number in range(30):
        document(search, f"message:{number:03}")
    owner = search.owners[0]
    await search.service.prepare(owner.user_id, owner.storage_namespace)
    search.sources.deleted.add("message:000")
    response = await search.client.get("/api/search", params={"q": "heliotrope"})
    body = response.json()
    assert response.status_code == 200 and len(body["items"]) == 25
    assert body["partial"] and body["next_cursor"] is None
    assert all(item["source_id"] != "message:000" for item in body["items"])


@pytest.mark.parametrize(
    "changes",
    [
        {"excerpt": "invented heliotrope text"},
        {"offset": -1},
        {"highlights": [{"start": -1, "end": 1000}]},
    ],
)
async def test_projection_excerpt_and_ranges_are_validated_against_canonical_text(
    search, monkeypatch, changes
):
    document(search)
    original = search.index.search

    async def corrupted(*args, **kwargs):
        values = await original(*args, **kwargs)
        return [{**value, **changes} for value in values]

    monkeypatch.setattr(search.index, "search", corrupted)
    response = await search.client.get("/api/search", params={"q": "heliotrope"})
    assert response.status_code == 200
    assert response.json()["items"] == [] and response.json()["partial"]


async def test_dates_filter_canonical_update_date_inclusively_in_utc(search):
    document(search, "message:start", updated_at="2026-10-29T00:00:00Z")
    document(search, "message:offset", updated_at="2026-10-30T01:00:00+02:00")
    document(search, "message:before", updated_at="2026-10-28T23:59:59Z")
    document(search, "message:after", updated_at="2026-10-30T00:00:00Z")
    response = await search.client.get(
        "/api/search",
        params={
            "q": "heliotrope",
            "since": "2026-10-29",
            "until": "2026-10-29",
        },
    )
    assert response.status_code == 200
    assert {item["source_id"] for item in response.json()["items"]} == {
        "message:start",
        "message:offset",
    }


async def test_coverage_notices_count_unique_sources_and_follow_current_filters(search):
    document(search)
    owner = search.owners[0]
    project = await search.store.projects.create(user_id=owner.user_id, name="History")
    issues = [
        SearchCoverageIssue("file:one", "file", "text_unavailable", "2026-10-29T12:00:00Z"),
        SearchCoverageIssue("file:two", "file", "text_unavailable", "2026-10-29T12:00:00Z"),
        SearchCoverageIssue(
            "file:large", "file", "size_limit", "2026-10-28T12:00:00Z",
            project_ids=(project.project_id,),
        ),
        SearchCoverageIssue(
            "message:large", "message", "size_limit", "2026-10-29T12:00:00Z",
            archived=True,
        ),
    ]
    search.sources.coverage = [*issues, issues[0]]
    response = await search.client.get("/api/search", params={"q": "heliotrope"})
    assert response.json()["warnings"] == [
        "1 saved file exceeds the local search size limits.",
        "2 saved files have no readable text for search.",
        "1 saved message exceeds the local search size limits.",
    ]
    assert len(response.json()["items"]) == 1 and response.json()["partial"]
    cases = [
        ({"kind": "agent"}, []),
        ({"kind": "message", "archived": "active"}, []),
        ({"project_id": project.project_id}, ["1 saved file exceeds the local search size limits."]),
        ({"kind": "file", "since": "2026-10-29"}, ["2 saved files have no readable text for search."]),
        ({"kind": "file", "archived": "archived"}, []),
    ]
    for filters, expected in cases:
        body = (await search.client.get(
            "/api/search", params={"q": "heliotrope", **filters}
        )).json()
        assert body["warnings"] == expected
        assert body["partial"] == bool(expected)


async def test_dates_are_validated_and_bound_to_cursor(search):
    for number in range(30):
        document(search, f"message:{number:03}")
    page = (await search.client.get("/api/search", params={"q": "heliotrope"})).json()
    for params in (
        {"since": "2026-10-30", "until": "2026-10-29"},
        {"since": "not-a-date"},
        {"since": "2026-10-28", "cursor": page["next_cursor"]},
        {"until": "2026-10-31", "cursor": page["next_cursor"]},
    ):
        assert (
            await search.client.get("/api/search", params={"q": "heliotrope", **params})
        ).status_code == 422


async def test_purge_removes_projection_invalidates_old_scan_and_accepts_new_canonical_data(search):
    value = document(search)
    owner = search.owners[0]
    old_scan = await search.service.prepare(owner.user_id, owner.storage_namespace)
    search.sources.documents.clear()
    await search.service.purge_owner(owner.user_id)
    assert await search.index.list_sources(owner.user_id) == []
    assert (
        not old_scan.seen and not old_scan.cursors and not old_scan.done and not old_scan.warnings
    )
    assert old_scan.completed_at == 0
    document(search, "message:new")
    await search.service._advance(value.owner_id, old_scan)
    assert await search.index.list_sources(owner.user_id) == []
    new_scan = await search.service.prepare(owner.user_id, owner.storage_namespace)
    assert new_scan is not old_scan and new_scan.generation != old_scan.generation
    assert [source["source_id"] for source in await search.index.list_sources(owner.user_id)] == [
        "message:new"
    ]


async def test_purge_waits_for_inflight_backfill_and_removes_its_late_insert(search, monkeypatch):
    document(search)
    owner = search.owners[0]
    entered, release = asyncio.Event(), asyncio.Event()
    original = search.index.replace_source

    async def blocked(value):
        entered.set()
        await release.wait()
        await original(value)

    monkeypatch.setattr(search.index, "replace_source", blocked)
    backfill = asyncio.create_task(search.service.prepare(owner.user_id, owner.storage_namespace))
    await asyncio.wait_for(entered.wait(), 2)
    search.sources.documents.clear()
    purge = asyncio.create_task(search.service.purge_owner(owner.user_id))
    await asyncio.sleep(0)
    assert not purge.done()
    release.set()
    await asyncio.wait_for(asyncio.gather(backfill, purge), 2)
    assert await search.index.list_sources(owner.user_id) == []


async def test_purge_waits_for_inflight_hydration_repair(search, monkeypatch):
    value = document(search)
    owner = search.owners[0]
    await search.service.prepare(owner.user_id, owner.storage_namespace)
    [candidate] = await search.index.search(owner.user_id, "heliotrope")
    search.sources.documents[value.source_id] = replace(
        value, revision="2", text="new heliotrope text"
    )
    entered, release = asyncio.Event(), asyncio.Event()
    original = search.index.replace_source

    async def blocked(document):
        entered.set()
        await release.wait()
        await original(document)

    monkeypatch.setattr(search.index, "replace_source", blocked)
    repair = asyncio.create_task(
        search.service.hydrate(owner.user_id, owner.storage_namespace, candidate)
    )
    await asyncio.wait_for(entered.wait(), 2)
    search.sources.documents.clear()
    purge = asyncio.create_task(search.service.purge_owner(owner.user_id))
    await asyncio.sleep(0)
    assert not purge.done()
    release.set()
    await asyncio.wait_for(asyncio.gather(repair, purge), 2)
    assert await search.index.list_sources(owner.user_id) == []


async def test_hydration_read_finishing_after_purge_cannot_repopulate_projection(
    search, monkeypatch
):
    value = document(search)
    owner = search.owners[0]
    await search.service.prepare(owner.user_id, owner.storage_namespace)
    [candidate] = await search.index.search(owner.user_id, "heliotrope")
    changed = replace(value, revision="2", text="new heliotrope text")
    search.sources.documents[value.source_id] = changed
    entered, release = asyncio.Event(), asyncio.Event()

    async def blocked(*args):
        entered.set()
        await release.wait()
        return changed

    monkeypatch.setattr(search.sources, "resolve", blocked)
    repair = asyncio.create_task(
        search.service.hydrate(owner.user_id, owner.storage_namespace, candidate)
    )
    await asyncio.wait_for(entered.wait(), 2)
    search.sources.documents.clear()
    await search.service.purge_owner(owner.user_id)
    release.set()
    await asyncio.wait_for(repair, 2)
    assert await search.index.list_sources(owner.user_id) == []


async def test_quota_partial_scan_still_removes_disappeared_source(search, monkeypatch):
    value = document(search)
    owner = search.owners[0]
    scan = await search.service.prepare(owner.user_id, owner.storage_namespace)
    monkeypatch.setattr(content_search, "MAX_OWNER_SOURCES", 1)
    search.sources.documents.clear()
    document(search, "message:new-one")
    document(search, "message:new-two")
    scan.completed_at = 1
    await search.service.prepare(owner.user_id, owner.storage_namespace)
    assert scan.warnings
    assert all(
        source["source_id"] != value.source_id
        for source in await search.index.list_sources(owner.user_id)
    )


async def test_failed_replacement_removes_previous_text_revision(search, monkeypatch):
    value = document(search, text="heliotrope")
    owner = search.owners[0]
    scan = await search.service.prepare(owner.user_id, owner.storage_namespace)
    monkeypatch.setattr(content_search, "MAX_OWNER_CHARS", len(value.text))
    search.sources.documents[value.source_id] = replace(
        value, revision="2", text="larger replacement heliotrope"
    )
    scan.completed_at = 1
    await search.service.prepare(owner.user_id, owner.storage_namespace)
    assert scan.warnings and await search.index.list_sources(owner.user_id) == []


@pytest.mark.parametrize("stage", ["read", "fence"])
async def test_source_read_failure_is_safe_unavailable_response(search, monkeypatch, stage):
    async def unavailable(*args):
        raise ContentSearchError("private internals must not be returned")

    if stage == "read":
        monkeypatch.setattr(search.sources, "resolve", unavailable)
    else:
        document(search)

        def failed_fence(*args):
            raise ContentSearchError("private internals must not be returned")

        monkeypatch.setattr(search.sources, "is_current", failed_fence)
    response = await search.client.get(
        "/api/search/source", params={"source_id": "message:one", "revision": "1"}
    )
    assert response.status_code == 503
    assert "private internals" not in response.text
