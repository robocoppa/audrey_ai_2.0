"""Ordinary uploaded-file embedding hints remain bounded and owner-scoped."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import httpx
import pytest
from qdrant_client import QdrantClient
from qdrant_client.http import api_client as qdrant_http

from audrey.content_search_file_vectors import IndexedFileHit, IndexedFileSearch
from audrey.content_search_semantic import SemanticSearchUnavailableError
from audrey.kb import qdrant as qdrant_module

NAMESPACE = "Owner+Research@example.test"
COLLECTION = "kb_user_text_owner_research_example_test"


async def test_file_lookup_targets_only_owned_allowlisted_points_and_validates_hits(monkeypatch):
    requests = []
    payloads = [
        {"text": "The older canvas shelter."},
        {"artifact": "summary", "text": "Saved summary.", "file_id": "other"},
        {"user": "owner-research@example.test", "text": "Colliding namespace."},
        {"file_id": "unknown", "text": "Out of scope."},
        {"private_required": True, "text": "Protected content."},
        {"artifact": "transcript", "text": "Time-normalized chunk."},
        {"artifact": ["text"], "text": "Invalid artifact type."},
        {"file_id": 1, "text": "Invalid file ID type."},
        {"text": 1234},
        {"text": "x" * 8001},
        {"text": "Below the score floor."},
    ]

    def handle(request):
        requests.append(request)
        assert request.url.host == "qdrant"
        if request.url.path == f"/collections/{COLLECTION}/exists":
            return httpx.Response(200, json={"result": {"exists": True}})
        assert request.url.path == f"/collections/{COLLECTION}/points/query"
        assert request.method == "POST"
        points = [
            {
                "id": index, "version": 1,
                "score": 0.2 if index == len(payloads) - 1 else 0.9,
                "payload": {"kind": "text", "user": NAMESPACE, "file_id": "old", **extra},
            }
            for index, extra in enumerate(payloads)
        ]
        return httpx.Response(200, json={"result": {"points": points}})

    original = httpx.Client
    monkeypatch.setattr(
        qdrant_http, "Client",
        lambda **options: original(**options, transport=httpx.MockTransport(handle)),
    )
    monkeypatch.setattr(
        qdrant_module, "QdrantClient", lambda **options: QdrantClient(check_compatibility=False, **options),
    )
    kb = qdrant_module.QdrantKB(host="qdrant", port=6333)
    try:
        hits = await IndexedFileSearch(kb).lookup(NAMESPACE, [0.6, 0.8], ["old", "other"])
        assert hits == [
            IndexedFileHit("file:old:text", "The older canvas shelter."),
            IndexedFileHit("file:other:summary", "Saved summary."),
        ]
        _, lookup = requests
        search = json.loads(lookup.content)
        assert search["query"] == {"nearest": [0.6, 0.8]} and search["limit"] == 24
        assert search["filter"]["must"] == [
            {"key": "file_id", "match": {"any": ["old", "other"]}},
            {"key": "user", "match": {"value": NAMESPACE}},
        ]
    finally:
        kb.close()


async def test_indexed_lookup_skips_empty_scope_and_sanitizes_provider_errors(caplog):
    kb = AsyncMock()
    lookup = IndexedFileSearch(kb)
    assert await lookup.lookup(NAMESPACE, [0.6, 0.8], []) == []
    kb.collection_exists.assert_not_called()
    kb.collection_exists.return_value = False
    assert await lookup.lookup(NAMESPACE, [0.6, 0.8], ["old"]) == []
    kb.search_text.assert_not_called()

    kb.collection_exists.return_value = True
    kb.search_text.side_effect = OSError("Untrusted private payload from the provider")
    with pytest.raises(SemanticSearchUnavailableError) as failure:
        await lookup.lookup(NAMESPACE, [0.6, 0.8], ["old"])
    assert "private payload" not in str(failure.value) + caplog.text
