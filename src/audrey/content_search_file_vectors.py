"""Bounded hints from existing ordinary-file embeddings for native Search."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from qdrant_client.http.exceptions import ApiException

from audrey.content_search_semantic import SemanticSearchUnavailableError
from audrey.kb.qdrant import SearchScope
from audrey.kb.user_store import user_text_collection

if TYPE_CHECKING:
    from audrey.kb.qdrant import QdrantKB


_MAX_HITS = 24
_MAX_HIT_CHARS = 8_000
_LOOKUP_TIMEOUT_SECONDS = 2.0


@dataclass(frozen=True, slots=True)
class IndexedFileHit:
    source_id: str
    text: str


class IndexedFileSearch:
    """Query one ordinary collection; the caller must verify canonical passages."""

    def __init__(self, qdrant: QdrantKB) -> None:
        self.qdrant = qdrant

    async def lookup(
        self, namespace: str, vector: list[float], file_ids: list[str], *,
        min_score: float = 0.53,
    ) -> list[IndexedFileHit]:
        if not file_ids:
            return []
        allowed = set(file_ids)
        try:
            collection = user_text_collection(namespace)
            async with asyncio.timeout(_LOOKUP_TIMEOUT_SECONDS):
                if not await self.qdrant.collection_exists(collection):
                    return []
                hits = await self.qdrant.search_text(
                    vector, top_k=_MAX_HITS, collection=collection,
                    scope=SearchScope(user=namespace, file_ids=file_ids),
                )
        except (ApiException, OSError, RuntimeError, TypeError, ValueError, OverflowError):
            raise SemanticSearchUnavailableError("Indexed file search is unavailable.") from None

        hints = []
        for hit in hits[:_MAX_HITS]:
            payload = hit.payload
            file_id = payload.get("file_id")
            artifact = payload.get("artifact", "text")
            text = payload.get("text")
            if (
                payload.get("user") == namespace
                and payload.get("private_required", False) is False
                and payload.get("kind") == "text"
                and isinstance(file_id, str)
                and file_id in allowed
                and artifact in ("text", "summary")
                and isinstance(text, str)
                and 0 < len(text) <= _MAX_HIT_CHARS
                and text.strip()
                and math.isfinite(hit.score)
                and hit.score >= min_score
            ):
                hints.append(IndexedFileHit(f"file:{file_id}:{artifact}", text))
        return hints
