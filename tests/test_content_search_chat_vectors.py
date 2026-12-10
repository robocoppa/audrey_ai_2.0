"""Existing Chat archive embeddings supply only owner-scoped candidate hints."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from audrey.content_search_chat_vectors import IndexedChatHit, IndexedChatSearch
from audrey.content_search_semantic import SemanticSearchUnavailableError
from audrey.embedding_profile import EmbeddingProfile
from audrey.kb import qdrant as qdrant_module

_NAMESPACE = "Owner+Archive@example.test"
_COLLECTION = "kb_chat_archive"
_HISTORY = EmbeddingProfile("nomic-embed-text:latest", "a" * 64, 2, "document: ", "query: ")
_DOCUMENTS = EmbeddingProfile("test-documents", "b" * 64, 2, "", "")
_TIME = "2026-10-27T12:00:00+00:00"
_IDS = ("1" * 32, "2" * 32)


@pytest.fixture
def qdrant(monkeypatch):
    client = QdrantClient(":memory:")
    monkeypatch.setattr(qdrant_module, "QdrantClient", lambda **_: client)
    kb = qdrant_module.QdrantKB("qdrant", 6333, embedding_profile=_DOCUMENTS)
    try:
        yield kb, client
    finally:
        kb.close()


async def test_lookup_uses_archive_profile_and_exact_owner_and_conversation(qdrant):
    kb, client = qdrant
    client.create_collection(_COLLECTION, vectors_config=qm.VectorParams(
        size=_HISTORY.dimensions, distance=qm.Distance.COSINE,
    ), metadata=_HISTORY.metadata)
    candidates = [
        {},
        {"user": "owner-archive@example.test"},
        {"conversation_id": "con_excluded"},
        {"private_required": True},
        {"created_at": "2026-10-27"},
        {"message_ids": [_IDS[0]]},
        {"message_ids": [_IDS[0], _IDS[0]]},
        {"message_ids": ["wrong", _IDS[1]]},
        {"text": "x" * 8001},
        {"text": "Below the score floor."},
    ]
    client.upsert(_COLLECTION, [
        qm.PointStruct(id=index, vector=[1.0, 0.0] if index < len(candidates) - 1 else [0.0, 1.0],
                       payload={"user": _NAMESPACE, "conversation_id": "con_old", "created_at": _TIME,
                                "message_ids": list(_IDS), "text": "User: Prior plan\nAssistant: Original answer",
                                **patches})
        for index, patches in enumerate(candidates)
    ])

    lookup = IndexedChatSearch(kb, _HISTORY, _COLLECTION)
    with patch.object(client, "query_points", wraps=client.query_points) as query:
        hits = await lookup.lookup(_NAMESPACE, [1.0, 0.0], ["con_old"], min_score=0.4)
    assert hits == [IndexedChatHit("con_old", _TIME, _IDS, "User: Prior plan\nAssistant: Original answer")]
    query.assert_called_once()
    assert query.call_args.kwargs["query_filter"].must == [
        qm.FieldCondition(key="user", match=qm.MatchValue(value=_NAMESPACE)),
        qm.FieldCondition(key="conversation_id", match=qm.MatchAny(any=["con_old"])),
    ]
    assert query.call_args.kwargs["limit"] == 24


async def test_lookup_skips_empty_scope_and_rejects_another_embedding_space(qdrant):
    kb, client = qdrant
    lookup = IndexedChatSearch(kb, _HISTORY, _COLLECTION)
    with patch.object(client, "collection_exists", wraps=client.collection_exists) as exists:
        assert await lookup.lookup(_NAMESPACE, [1.0, 0.0], [], min_score=0.4) == []
        exists.assert_not_called()
    assert await lookup.lookup(_NAMESPACE, [1.0, 0.0], ["con_old"], min_score=0.4) == []

    client.create_collection(_COLLECTION, vectors_config=qm.VectorParams(
        size=_DOCUMENTS.dimensions, distance=qm.Distance.COSINE,
    ), metadata=_DOCUMENTS.metadata)
    with (
        patch.object(client, "query_points") as query,
        pytest.raises(SemanticSearchUnavailableError, match="Indexed chat search is unavailable"),
    ):
        await lookup.lookup(_NAMESPACE, [1.0, 0.0], ["con_old"], min_score=0.4)
    query.assert_not_called()
