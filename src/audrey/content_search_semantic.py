"""Verified local embeddings and ranking for personal search passages."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import aclosing
from typing import TYPE_CHECKING

from audrey.content_search import MAX_QUERY_CHARS
from audrey.embedding_profile import profile_from_mapping
from audrey.models.ollama import OllamaClient, OllamaError
from audrey.processing_policy import ProcessingPolicy, ProcessingPolicyError, processing_scope
from audrey.scheduling import local_workload

if TYPE_CHECKING:
    import httpx

    from audrey.pipeline.fair_gate import FairLocalGate


SEMANTIC_MAX_PASSAGES = 16
SEMANTIC_PASSAGE_CHARS = 850
_MAX_TIMEOUT_SECONDS = 12.0


class SemanticSearchUnavailableError(RuntimeError):
    """Ranking could not run safely within its input or local processing limits."""


def _validate_passages(passages: Sequence[str]) -> None:
    if len(passages) > SEMANTIC_MAX_PASSAGES or any(
        not 0 < len(passage) <= SEMANTIC_PASSAGE_CHARS for passage in passages
    ):
        raise SemanticSearchUnavailableError("Semantic search inputs exceed the configured bounds.")


class SemanticSearchRanker:
    """Rank passages in one pinned embedding space and return their input indices.

    The caller owns source authority, bounds per-source coverage, and checks
    revisions after the await. This helper has no index or cross-request cache.
    """

    def __init__(
        self,
        *,
        endpoint: str,
        settings: Mapping,
        gate: FairLocalGate,
        history: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.profile = profile_from_mapping(settings)
        self.policy = ProcessingPolicy(
            local_models={self.profile.model: self.profile.digest}, ollama_base_url=endpoint,
        )
        self.gate = gate
        self.transport = transport
        self.keep_alive = settings.get("keep_alive", "24h")
        self.min_score = settings.get("min_score", 0.40 if history else 0.53)
        timeout = settings.get("timeout_s", 8.0)
        if (
            not isinstance(self.keep_alive, str)
            or type(self.min_score) not in {int, float}
            or not -1 <= self.min_score <= 1
            or type(timeout) not in {int, float}
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("Invalid semantic search embedding settings")
        self.timeout = min(timeout, _MAX_TIMEOUT_SECONDS)

    async def rank(
        self, owner_id: str, query: str, passages: Sequence[str], *,
        authorize: Callable[[], bool] | None = None,
    ) -> list[int]:
        """Return passing indices by cosine rank. Cancellation propagates to the caller."""
        if not passages:
            return []
        order, _ = await self.rank_with_vector(owner_id, query, passages, authorize=authorize)
        return order

    async def rank_with_vector(
        self, owner_id: str, query: str, passages: Sequence[str], *,
        authorize: Callable[[], bool] | None = None,
    ) -> tuple[list[int], list[float]]:
        """Return the ranks and normalized query vector from one verified batch."""
        if not 0 < len(query) <= MAX_QUERY_CHARS or not query.strip():
            raise SemanticSearchUnavailableError("Semantic search inputs exceed the configured bounds.")
        _validate_passages(passages)
        batch = [self.profile.query(query), *(self.profile.document(text) for text in passages)]
        query_vector, *document_vectors = await self._embed_batch(owner_id, batch, authorize=authorize)
        scores = [
            math.fsum(a * b for a, b in zip(query_vector, vector, strict=True))
            for vector in document_vectors
        ]
        passing = (index for index, score in enumerate(scores) if score >= self.min_score)
        return sorted(passing, key=scores.__getitem__, reverse=True), query_vector

    async def embed_passages(
        self, owner_id: str, passages: Sequence[str], *, authorize: Callable[[], bool],
    ) -> list[list[float]]:
        """Embed one document-only batch under background admission for its device."""
        if not passages:
            return []
        _validate_passages(passages)
        batch = [self.profile.document(text) for text in passages]
        with local_workload("background"):
            return await self._embed_batch(owner_id, batch, authorize=authorize)

    async def _embed_batch(
        self, owner_id: str, batch: list[str], *, authorize: Callable[[], bool] | None,
    ) -> list[list[float]]:
        model = self.profile.model
        try:
            # Include admission, transport and both metadata checks in the same deadline.
            async with asyncio.timeout(self.timeout), self.gate.acquire(
                model, location="local", user_id=owner_id,
            ):
                with processing_scope(self.policy):
                    async with aclosing(OllamaClient(
                        self.policy.ollama_base_url, trust_env=False, transport=self.transport,
                    )) as ollama:
                        vectors = await ollama.embed(
                            model=model, texts=batch, keep_alive=self.keep_alive, truncate=False,
                            authorize=authorize,
                        )
                        # The same mutable tag must still denote verified local weights.
                        self.policy.assert_local_model_metadata(
                            model, installed_models=await ollama.tags(), metadata=await ollama.show(model),
                        )
                return self.profile.normalize_vectors(vectors, len(batch))
        except (OllamaError, ProcessingPolicyError, TimeoutError, ValueError, OverflowError):
            raise SemanticSearchUnavailableError("The local semantic search model is unavailable.") from None
