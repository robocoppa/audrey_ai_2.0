"""Bounded hints from existing ordinary-chat embeddings for native Search."""

from __future__ import annotations

import asyncio
import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from qdrant_client.http.exceptions import ApiException

from audrey.content_search_semantic import SemanticSearchUnavailableError
from audrey.kb.qdrant import SearchScope

if TYPE_CHECKING:
    from audrey.embedding_profile import EmbeddingProfile
    from audrey.kb.qdrant import QdrantKB


_MAX_HITS = 24
_MAX_HIT_CHARS = 8_000
_LOOKUP_TIMEOUT_SECONDS = 2.0
_ARCHIVE_MESSAGE_ID = re.compile(r"[0-9a-f]{32}")


@dataclass(frozen=True, slots=True)
class IndexedChatHit:
    conversation_id: str
    created_at: str
    message_ids: tuple[str, str]
    text: str


class IndexedChatSearch:
    """Read an existing archive collection without trusting its chunk text."""

    def __init__(self, qdrant: QdrantKB, profile: EmbeddingProfile, collection: str) -> None:
        self.qdrant = qdrant
        self.profile = profile
        self.collection = collection

    async def lookup(
        self, namespace: str, vector: list[float], conversation_ids: list[str], *,
        min_score: float,
    ) -> list[IndexedChatHit]:
        if not namespace or not conversation_ids:
            return []
        allowed = set(conversation_ids)
        try:
            async with asyncio.timeout(_LOOKUP_TIMEOUT_SECONDS):
                if not await self.qdrant.collection_exists(self.collection):
                    return []
                hits = await self.qdrant.search_text(
                    vector, top_k=_MAX_HITS, collection=self.collection, profile=self.profile,
                    scope=SearchScope(user=namespace, conversation_ids=conversation_ids),
                )
        except (ApiException, OSError, RuntimeError, TypeError, ValueError, OverflowError):
            raise SemanticSearchUnavailableError("Indexed chat search is unavailable.") from None

        hints = []
        for hit in hits[:_MAX_HITS]:
            payload = hit.payload
            conversation_id = payload.get("conversation_id")
            created_at = payload.get("created_at")
            message_ids = payload.get("message_ids")
            text = payload.get("text")
            if (
                payload.get("user") != namespace
                or payload.get("private_required", False) is not False
                or not isinstance(conversation_id, str)
                or conversation_id not in allowed
                or not isinstance(created_at, str)
                or not 0 < len(created_at) <= 64
                or not isinstance(message_ids, list)
                or len(message_ids) != 2
                or any(not isinstance(value, str) or not _ARCHIVE_MESSAGE_ID.fullmatch(value)
                       for value in message_ids)
                or message_ids[0] == message_ids[1]
                or not isinstance(text, str)
                or not 0 < len(text) <= _MAX_HIT_CHARS
                or not text.strip()
                or not math.isfinite(hit.score)
                or hit.score < min_score
            ):
                continue
            try:
                if datetime.fromisoformat(created_at).tzinfo is None:
                    continue
            except ValueError:
                continue
            hints.append(IndexedChatHit(conversation_id, created_at, (message_ids[0], message_ids[1]), text))
        return hints
