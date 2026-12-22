"""custom-tools FastAPI server.

Endpoints, OpenAPI auto-discovered by the Audrey orchestrator:
  POST /web_search             — Brave and/or SearXNG search
  POST /web_fetch              — open one URL, return its readable text (SSRF-guarded)
  POST /reference_lookup       — browse retained public reference catalog entries
  POST /read_reference         — read a cited page of a retained public reference
  POST /kb_search              — text query proxied to Audrey /v1/kb/query
  POST /kb_image_search        — image query proxied to Audrey /v1/kb/query/image
  POST /memory_store           — save (key, value, user:<id>-tagged) to Qdrant
  POST /memory_recall          — fetch by exact key
  POST /memory_search          — whole-key lookup and semantic memory search
  POST /chat_history_search    — keyword and semantic search over prior conversations
  POST /list_my_files          — a user's own uploaded files, via Audrey
                                 /v1/files/list (service token)

Internal-only (hidden from /openapi.json so the model can't call them):
  POST /user_data/memories/list       — paginated current-user inventory
  POST /user_data/memories/update     — correct one current-user memory
  POST /user_data/memories/delete     — delete one current-user memory
  POST /user_data/chat_history/export — paginated current-user source export
  POST /user_data/chat_history/delete — tombstone one current-user conversation
  POST /user_data/chat_history/status — current-user repair counts
  POST /user_data/repair/status      — aggregate repair counts (service-only)
  POST /user_data/repair/run         — one bounded repair pass (service-only)
  POST /chat_history/archive   — write a turn to the chat archive
  POST /chat_history/prune     — apply retention policy
  GET  /chat_history/stats     — row counts for admin/debug

Memory and chat archive are both Qdrant-backed. config.yaml pins separate
text_embedding (memory/files) and history_embedding (conversation) profiles. On startup, a legacy `memory.db` SQLite file (from an
earlier backend) is migrated automatically. Its deterministic point IDs make
partial retries idempotent, and the source is renamed to `memory.db.migrated`
only after every row has succeeded.

Each tool endpoint has a clear operation_id so the orchestrator's
OpenAPI → Ollama-tool converter produces sensible tool names.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

import httpx
from brave import (
    BraveClient,
    BraveQuotaError,
    BraveRateLimitError,
    BraveUpstreamError,
    SearchResult,
)
from calculator import router as calculator_router
from capabilities import CapabilityRegistry, CapabilitySupervisor
from chat_archive import (
    ChatArchiveMaintainer,
    ChatArchiveStore,
    ChatExportMessage,
    ChatHistorySearchUnavailableError,
)
from db import EmbedError, MemoryEntry, MemoryStore
from evidence_tools import router as evidence_tools_router
from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.openapi.utils import get_openapi
from fetch import FetchError, fetch_readable
from memory_backup import MemoryBackup, MemoryBackupScheduler
from pydantic import BaseModel, Field
from reference_tools import router as reference_tools_router
from searxng import SearxngClient, SearxngError
from settings import settings
from text_embedding import CPU_EMBEDDING_URL, load_settings, profile_from_mapping

log = logging.getLogger("custom-tools")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


# ─── Lifespan (startup / shutdown) ────────────────────────────────────

def _service_headers(token: str) -> dict[str, str]:
    return {"X-Audrey-Service-Token": token} if token else {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    embedding_settings = load_settings(settings.embedding_config_path)
    embedding_profile = profile_from_mapping(embedding_settings)
    embed_keep_alive = str(embedding_settings.get("keep_alive", "24h"))
    history_settings = load_settings(settings.embedding_config_path, role="history")
    history_profile = profile_from_mapping(history_settings)
    embedding_url = CPU_EMBEDDING_URL if settings.cpu_embeddings else settings.ollama_url
    capabilities = CapabilityRegistry()
    brave_key = settings.brave_api_key.strip()
    searxng_url = settings.searxng_url.strip()
    brave = BraveClient(
        api_key=brave_key,
        cache_ttl_seconds=settings.brave_cache_ttl_hours * 3600,
    ) if brave_key else None
    searxng = SearxngClient(searxng_url) if searxng_url else None
    if brave is None and searxng is None:
        capabilities.set_unavailable("web_search", "not_configured")
    memory = MemoryStore(
        qdrant_url=settings.qdrant_url,
        ollama_url=embedding_url,
        collection=settings.memory_collection,
        embed_model=embedding_profile.model,
        embed_dim=embedding_profile.dimensions,
        embedding_profile=embedding_profile,
        similarity_threshold=float(embedding_settings.get("memory_min_score", 0.6)),
        embed_timeout_s=float(embedding_settings.get("memory_timeout_s", 8)),
        legacy_sqlite_path=settings.memory_db_path,
        embed_keep_alive=embed_keep_alive,
    )
    audrey = httpx.AsyncClient(
        base_url=settings.audrey_url,
        timeout=settings.audrey_kb_timeout_seconds,
        headers=_service_headers(settings.kb_service_token),
    )
    chat_archive = ChatArchiveStore(
        sqlite_path=settings.chat_archive_db_path,
        qdrant_url=settings.qdrant_url,
        ollama_url=embedding_url,
        collection=settings.chat_archive_collection,
        embed_model=history_profile.model,
        embed_dim=history_profile.dimensions,
        embedding_profile=history_profile,
        embed_timeout_s=float(history_settings.get("timeout_s", 8)),
        chunk_max_chars=settings.chat_archive_chunk_max_chars,
        chunk_overlap_chars=settings.chat_archive_chunk_overlap_chars,
        search_threshold=float(history_settings.get("min_score", 0.4)),
        retention_days=settings.chat_archive_retention_days,
        max_bytes=settings.chat_archive_max_bytes,
        embed_keep_alive=str(history_settings.get("keep_alive", "24h")),
        repair_batch_size=settings.chat_archive_repair_batch_size,
        max_retry_attempts=settings.chat_archive_max_retry_attempts,
    )
    chat_archive_maintainer = ChatArchiveMaintainer(
        chat_archive,
        interval_s=settings.chat_archive_maintenance_interval_s,
        memory_store=memory,
    )

    app.state.brave = brave
    app.state.searxng = searxng
    app.state.memory = memory
    app.state.audrey = audrey
    app.state.chat_archive = chat_archive
    app.state.capabilities = capabilities
    capability_supervisor = CapabilitySupervisor(
        registry=capabilities,
        memory=memory,
        archive=chat_archive,
        archive_maintainer=chat_archive_maintainer,
        retry_interval_s=settings.capability_retry_interval_s,
        probe_timeout_s=settings.capability_probe_timeout_s,
    )
    await capability_supervisor.start()
    memory_backups = MemoryBackupScheduler(
        MemoryBackup(
            qdrant_url=settings.qdrant_url,
            collection=settings.memory_collection,
            directory=settings.memory_backup_dir,
            archive_path=settings.chat_archive_db_path,
            retain=settings.memory_backup_retain,
            timeout_s=settings.memory_backup_timeout_s,
        ),
        interval_s=settings.memory_backup_interval_s,
        retry_s=settings.memory_backup_retry_s,
        enabled=settings.memory_backup_enabled,
    )
    app.state.memory_backups = memory_backups
    memory_backups.start()
    log.info(
        "custom-tools ready. brave=%s searxng=%s audrey=%s capabilities=%s",
        "configured" if brave is not None else "UNSET",
        searxng_url or "UNSET",
        settings.audrey_url,
        capabilities.openapi_status(),
    )
    try:
        yield
    finally:
        await memory_backups.stop()
        await capability_supervisor.stop()
        if brave is not None:
            await brave.aclose()
        if searxng is not None:
            await searxng.aclose()
        await audrey.aclose()
        await memory.aclose()
        await chat_archive.aclose()


app = FastAPI(
    title="Audrey custom-tools",
    version="0.1.0",
    description=(
        "Audrey's tool surface. Model-facing OpenAPI routes require matching "
        "orchestrator declarations and available dependencies. Internal routes "
        "are excluded from model discovery."
    ),
    lifespan=lifespan,
)

# FastAPI caches its generated schema by default.  Capability state is live,
# so regenerate the small document for every discovery request and attach the
# component snapshot Audrey combines with its own dependency catalogue.
app.state.capabilities = CapabilityRegistry.all_available()


def _dynamic_openapi() -> dict[str, Any]:
    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    capabilities: CapabilityRegistry = app.state.capabilities
    schema["x-audrey-capabilities"] = capabilities.openapi_status()
    return schema


app.include_router(calculator_router)
app.include_router(evidence_tools_router)
app.include_router(reference_tools_router)
app.openapi = _dynamic_openapi


def _require_capabilities(*names: str) -> None:
    capabilities: CapabilityRegistry = app.state.capabilities
    unavailable = capabilities.unavailable(list(names))
    if unavailable:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "capability_unavailable",
                "components": unavailable,
            },
            headers={"Retry-After": "5"},
        )


def _memory_store() -> MemoryStore:
    _require_capabilities("qdrant", "memory")
    return app.state.memory


def _archive_source() -> ChatArchiveStore:
    _require_capabilities("chat_archive_source")
    return app.state.chat_archive


def _searchable_archive() -> ChatArchiveStore:
    _require_capabilities("qdrant", "chat_archive", "history_embedding")
    return app.state.chat_archive


# ─── Schemas ──────────────────────────────────────────────────────────

class WebSearchRequest(BaseModel):
    query: Annotated[str, Field(min_length=1, max_length=500, description="Search query text.")]
    count: Annotated[int, Field(ge=1, le=10, description="Max results to return.")] = 5


class WebSearchResult(BaseModel):
    title: str
    url: str
    snippet: str


class WebSearchResponse(BaseModel):
    query: str
    results: list[WebSearchResult]


class WebFetchRequest(BaseModel):
    url: Annotated[str, Field(
        min_length=1, max_length=2000,
        description="Full http(s) URL of a page to open and read, e.g. one returned by web_search.",
    )]
    max_chars: Annotated[int, Field(
        ge=500, le=20000,
        description="Maximum characters of extracted text to return.",
    )] = 6000


class WebFetchResponse(BaseModel):
    url: str            # final URL after any redirects
    text: str


class KBSearchRequest(BaseModel):
    query: Annotated[str, Field(min_length=1, max_length=1000)]
    top_k: Annotated[int, Field(ge=1, le=20)] = 5
    user: str | None = Field(
        default=None,
        description=(
            "Optional user id. If the user has uploaded files via Audrey's "
            "/v1/files endpoint, their private collection is searched alongside "
            "the global KB and results are merged by score."
        ),
        max_length=200,
    )
    filename: str | None = Field(
        default=None,
        description=(
            "Optional. Restrict the search to one of the user's own uploaded "
            "files, by its exact filename as returned by list_my_files. Use "
            "this only when the user pointed at a particular file — 'in the "
            "standup video, what did they say about X'. Omit it to search "
            "everything; a wrong filename here answers confidently from the "
            "wrong source."
        ),
        max_length=500,
    )
    artifact: str | None = Field(
        default=None,
        description=(
            "Optional, and meaningful for audio or video. 'transcript' searches "
            "what was said, 'visual' searches what was on screen in a video "
            "(slides, signs, on-screen text), and 'summary' searches the short "
            "media summary. Omit to search every available artifact."
        ),
        pattern="^(transcript|visual|summary)$",
    )


class KBImageSearchRequest(BaseModel):
    query: str | None = Field(
        default=None,
        description=(
            "Text description of the image you want to find (e.g. 'someone in "
            "guard position', 'sedimentary rock with visible layers'). Encoded "
            "via CLIP's text tower and matched against image embeddings."
        ),
        max_length=2000,
    )
    image_url: str | None = Field(
        default=None,
        description="HTTP(S) URL of a reference image to find visually-similar matches.",
    )
    image_b64: str | None = Field(
        default=None,
        description="Base64-encoded reference image bytes.",
    )
    top_k: Annotated[int, Field(ge=1, le=20)] = 5
    user: str | None = Field(
        default=None,
        description="Optional user id; merges user's private image collection with the global one.",
        max_length=200,
    )


class KBSearchResponse(BaseModel):
    query: str | None = None
    results: list[dict[str, Any]]
    # Carries Audrey's explanation when a request could not be served as
    # asked — today, a `filename` that matched no file. The model has to see
    # it: empty results alone read as "that file says nothing about this",
    # and it would report exactly that about a file the user does not have.
    notice: str = ""


class MemoryStoreRequest(BaseModel):
    key: Annotated[str, Field(min_length=1, max_length=200)]
    value: Annotated[str, Field(min_length=1, max_length=20_000)]
    tags: Annotated[str, Field(max_length=500)] = ""


class MemoryRecallRequest(BaseModel):
    user: Annotated[str, Field(min_length=1, max_length=200, description="User scope. Filled in automatically by Audrey — you don't need to supply it. Memories are per-user; the scope can't be relaxed without leaking across accounts.")]
    key: Annotated[str, Field(min_length=1, max_length=200)]


class MemorySearchRequest(BaseModel):
    user: Annotated[str, Field(min_length=1, max_length=200, description="User scope. Filled in automatically by Audrey — you don't need to supply it. Memories are per-user.")]
    query: Annotated[str, Field(min_length=1, max_length=1000, description="A memory key or a semantic description of the saved fact.")]
    top_k: Annotated[int, Field(ge=1, le=20)] = 5


class MemoryEntryResponse(BaseModel):
    key: str
    value: str
    tags: str
    created_at: str
    updated_at: str

    @classmethod
    def from_entry(cls, e: MemoryEntry) -> MemoryEntryResponse:
        return cls(
            key=e.key, value=e.value, tags=e.tags,
            created_at=e.created_at, updated_at=e.updated_at,
        )


class UserDataPageRequest(BaseModel):
    user: Annotated[str, Field(min_length=1, max_length=200)]
    limit: Annotated[int, Field(ge=1, le=200)] = 100
    cursor: Annotated[str | None, Field(max_length=512)] = None


class MemoryCreateRequest(BaseModel):
    user: Annotated[str, Field(min_length=1, max_length=200)]
    key: Annotated[str, Field(min_length=1, max_length=200)]
    value: Annotated[str, Field(min_length=1, max_length=20_000)]
    tags: Annotated[str, Field(max_length=500)] = ""


class MemoryMutationRequest(BaseModel):
    user: Annotated[str, Field(min_length=1, max_length=200)]
    key: Annotated[str, Field(min_length=1, max_length=200)]
    value: Annotated[str, Field(min_length=1, max_length=20_000)]
    tags: Annotated[str | None, Field(max_length=500)] = None


class MemoryDeleteRequest(BaseModel):
    user: Annotated[str, Field(min_length=1, max_length=200)]
    key: Annotated[str, Field(min_length=1, max_length=200)]


class MemoryDeleteResponse(BaseModel):
    key: str
    deleted: bool


class ChatDeletionRequest(BaseModel):
    user: Annotated[str, Field(min_length=1, max_length=200)]
    conversation_id: Annotated[str, Field(min_length=1, max_length=200)]


class ChatDeletionResponse(BaseModel):
    conversation_id: str
    requested_at: str
    status: str
    chunks_queued: int
    deletions_pending: int


class UserDataStatusRequest(BaseModel):
    user: Annotated[str, Field(min_length=1, max_length=200)]


class RepairQueueResponse(BaseModel):
    pending: int = 0
    attempts: int = 0
    with_error: int = 0
    exhausted: int = 0
    completed: int = 0


class ChatRepairStatusResponse(BaseModel):
    indexing: RepairQueueResponse
    deletions: RepairQueueResponse
    conversation_deletions: RepairQueueResponse


class ArchiveRepairRunResponse(BaseModel):
    deletions_queued: int
    messages_deleted: int
    chunks_deleted: int
    qdrant_deleted: int
    delete_failed: int
    deletions_pending: int
    reindex_attempted: int
    reindexed: int
    reindex_failed: int


class UserDataPurgeCreateRequest(BaseModel):
    user: Annotated[str, Field(min_length=1, max_length=200)]
    purge_id: Annotated[str, Field(min_length=1, max_length=128)]
    cutoff_at: Annotated[str, Field(min_length=1, max_length=64)]


class UserDataPurgeStatusRequest(BaseModel):
    user: Annotated[str, Field(min_length=1, max_length=200)]
    purge_id: Annotated[str, Field(min_length=1, max_length=128)]


class PurgeMemoryStatusResponse(BaseModel):
    completed: bool
    attempts: int
    with_error: bool
    exhausted: bool


class PurgeChatStatusResponse(BaseModel):
    pending: int
    attempts: int
    with_error: int
    exhausted: int


class UserDataPurgeResponse(BaseModel):
    purge_id: str
    cutoff_at: str
    requested_at: str
    status: str
    completed_at: str
    memory: PurgeMemoryStatusResponse
    chat: PurgeChatStatusResponse


class MemoryListResponse(BaseModel):
    items: list[MemoryEntryResponse]
    next_cursor: str | None = None


class ChatExportMessageResponse(BaseModel):
    message_id: str
    conversation_id: str
    conversation_title: str
    conversation_created_at: str
    conversation_updated_at: str
    role: str
    content: str
    created_at: str
    archived_at: str
    partial: bool
    virtual_model: str
    concrete_model: str
    prompt_tokens: int
    completion_tokens: int
    skill_id: str
    skill_version: int
    skill_digest: str
    skill_reason: str

    @classmethod
    def from_entry(cls, entry: ChatExportMessage) -> ChatExportMessageResponse:
        return cls(**{name: getattr(entry, name) for name in cls.model_fields})


class ChatExportResponse(BaseModel):
    schema_version: int = 1
    items: list[ChatExportMessageResponse]
    next_cursor: str | None = None


class MemorySearchResponse(BaseModel):
    user: str
    query: str
    results: list[MemoryEntryResponse]


# ─── Health ───────────────────────────────────────────────────────────

@app.get("/health", operation_id="health", tags=["system"])
async def health() -> dict[str, str]:
    return {"status": "ok"}


# ─── Tools ────────────────────────────────────────────────────────────


def _prefer_searxng(query: str) -> bool:
    """Deterministically route a query to SearXNG-primary (True) or
    Brave-primary (False) by hashing the query. Deterministic per query so the
    same query always hits the same backend — keeps Brave's cache TTL effective
    and needs no shared mutable counter. blake2b (not Python's salted hash())
    so the split is stable across processes/restarts."""
    digest = hashlib.blake2b(query.strip().lower().encode(), digest_size=8).digest()
    return digest[0] % 2 == 1


# Provider errors that mean "this backend is unavailable right now" and so
# warrant a cross-fallback (vs. a ValueError = config bug that must surface).
_RECOVERABLE = (BraveQuotaError, BraveRateLimitError, BraveUpstreamError, SearxngError)


def _qlog(query: str, limit: int = 80) -> str:
    """Collapse+truncate a query for logging. Model-generated queries run long;
    80 chars is enough to tell two near-identical panel-worker searches apart,
    which is the whole reason these lines carry the query at all."""
    q = " ".join(query.split())
    return q if len(q) <= limit else q[: limit - 1] + "…"


async def _try_other(
    other: BraveClient | SearxngClient,
    other_name: str,
    query: str,
    count: int,
) -> list[SearchResult] | None:
    """Attempt the fallback backend. Return its hits (possibly empty), or None if
    it too hit a recoverable failure (a ValueError here is also treated as a
    recoverable dead-end for the fallback, not re-raised as a 500 — the primary
    already ran; we just couldn't get a second opinion). Shared by the
    error-path and empty-path fallbacks so their handling stays identical."""
    try:
        hits = await other.search(query=query, count=count)
        log.warning(
            "web_search: %s returned %d results for %r (first url=%r)",
            other_name, len(hits), _qlog(query), (hits[0].url if hits else ""),
        )
        return hits
    except (*_RECOVERABLE, ValueError) as fe:
        log.warning("web_search: %s fallback failed: %s", other_name, fe)
        return None


async def _search_with_fallback(
    *,
    primary: BraveClient | SearxngClient,
    other: BraveClient | SearxngClient | None,
    query: str,
    count: int,
) -> list[SearchResult]:
    """Run `primary.search`; cross-fall-back to `other` (the opposite backend) if
    the primary is unavailable OR returns EMPTY. Works either direction — Brave
    primary → SearXNG other, or SearXNG primary → Brave other — because both
    clients share `search(query, count) -> list[SearchResult]`.

    Two fallback triggers:
      * a recoverable provider ERROR (Brave 402/429/upstream, any SearxngError);
      * an EMPTY primary result. An empty is NOT an exception — a SearXNG `200`
        with zero results is usually all its upstream engines throttling at once,
        not "nothing exists" (see searxng.py). Before this, an empty primary
        returned `[]` and silently skipped a healthy `other`, so ~half of queries
        (whatever hashes to SearXNG-primary) got nothing whenever SearXNG's
        general engines throttled, even with Brave quota available. Cost: an empty
        primary now spends one `other` call, eroding the `_prefer_searxng` quota
        split — accepted, since an empty result is useless and grounding matters
        more than conserving the second provider's quota on empties.

    Outcomes: primary hits → return them. Primary empty/error + `other` has hits
    → return other's. Both empty → return empty (an honest "no results", NOT a
    503). Primary error + no `other` (or `other` also errors) → 503. A
    `ValueError` from the PRIMARY is a config bug (e.g. empty API key) → 500."""
    prim_name = "Brave" if isinstance(primary, BraveClient) else "SearXNG"
    other_name = "SearXNG" if prim_name == "Brave" else "Brave"
    try:
        hits = await primary.search(query=query, count=count)
    except ValueError as e:  # misconfiguration (e.g. empty API key) — not transient
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e),
        ) from e
    except _RECOVERABLE as e:
        if other is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"{prim_name} unavailable ({e}) and no fallback backend configured.",
            ) from e
        log.warning("web_search: %s unavailable (%s); falling back to %s for %r",
                    prim_name, e, other_name, _qlog(query))
        result = await _try_other(other, other_name, query, count)
        if result is None:  # both backends down → 503 naming both
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Search unavailable ({prim_name}: {e}; {other_name}: failed)",
            ) from e
        return result

    # Primary succeeded. Non-empty → done. Empty → try `other` for a better
    # answer; if there's no `other` or it also comes back empty/failed, the
    # honest result is the primary's empty (a 200 with [], never a 503).
    if hits or other is None:
        return hits
    log.warning("web_search: %s returned 0 results for %r; trying %s",
                prim_name, _qlog(query), other_name)
    result = await _try_other(other, other_name, query, count)
    return result or hits


@app.post(
    "/web_search",
    operation_id="web_search",
    response_model=WebSearchResponse,
    tags=["tools"],
    summary="Search the web using the configured Brave and/or SearXNG providers",
    description=(
        "Query the public web for current information. Use this for questions "
        "about news, recent events, today's date-sensitive facts, or anything "
        "not in the model's training data."
    ),
)
async def web_search(req: WebSearchRequest) -> WebSearchResponse:
    _require_capabilities("web_search")
    brave: BraveClient | None = app.state.brave
    searxng: SearxngClient | None = app.state.searxng

    # One line per REQUEST, logged before any routing. The warnings further down
    # only fire when a backend errors or comes back empty — a SearXNG-primary hit
    # logs nothing — so this is the ONLY complete record of what was asked. It's
    # what makes "how many of a deep panel's searches were near-duplicates of each
    # other?" a measurable question rather than an argument: one deep case can fan
    # out to 3 workers x 4 searches, and the cache below only dedups exact matches.
    log.info("web_search: q=%r count=%d", _qlog(req.query), req.count)

    # A single configured provider handles all queries. With both configured,
    # the stable hash splits primaries when alternation is enabled; failures
    # and empty responses still try the other provider.
    if brave is None:
        if searxng is None:
            raise HTTPException(status_code=503, detail={
                "error": "capability_unavailable", "components": ["web_search"],
            }, headers={"Retry-After": "5"})
        primary, other = searxng, None
    elif settings.web_search_alternate and searxng is not None and _prefer_searxng(req.query):
        primary, other = searxng, brave
    else:
        primary, other = brave, searxng
    hits = await _search_with_fallback(
        primary=primary, other=other, query=req.query, count=req.count,
    )
    return WebSearchResponse(
        query=req.query,
        results=[WebSearchResult(title=h.title, url=h.url, snippet=h.snippet) for h in hits],
    )


@app.post(
    "/web_fetch",
    operation_id="web_fetch",
    response_model=WebFetchResponse,
    tags=["tools"],
    summary="Open a web page and return its readable text",
    description=(
        "Open a single http(s) URL — typically one a web_search result returned — "
        "and return its main readable text with navigation and boilerplate stripped. "
        "Use this to read past a search snippet when you need an exact date, version "
        "number, spec, or a direct quote the snippet doesn't contain. One URL per "
        "call. Returns an error (with the reason) for non-HTML pages, unreachable "
        "or internal hosts, or pages with no extractable text — on error, fall back "
        "to the search snippet and its URL rather than dropping the source."
    ),
)
async def web_fetch(req: WebFetchRequest) -> WebFetchResponse:
    _require_capabilities("web_fetch")
    try:
        final_url, text = await fetch_readable(req.url, max_chars=req.max_chars)
    except FetchError as e:
        # 422 so the reason reaches the model via dispatch's http_4xx detail — it
        # can then pick another URL or use the snippet. FetchError messages are
        # written to be model-safe (no internals). A genuine bug still 500s.
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e)) from e
    return WebFetchResponse(url=final_url, text=text)


@app.post(
    "/kb_search",
    operation_id="kb_search",
    response_model=KBSearchResponse,
    tags=["tools"],
    summary="Search the local knowledge base (text)",
    description=(
        "Search Audrey's knowledge base for matching documents and image "
        "captions. Use this when the user asks about domain-specific "
        "material (e.g. geology references) or their own ingested docs, "
        "including transcripts from audio and video and on-screen text from "
        "videos they have uploaded. To search inside one particular file, pass its exact "
        "filename from list_my_files as `filename`.\n"
        "Results are POOLED across files and ordered by score, so an unscoped "
        "search of several similar documents can return hits from only one of "
        "them. Every result carries its own `filename`; attribute each claim to "
        "the file its hit came from, and never let one file's content answer "
        "for another. Search first and report what you found — a thin result is "
        "worth more to the user than a question.\n"
        "A thin or empty result is NOT proof the content is absent — it means "
        "this search did not surface it. Before telling the user that a file "
        "does not cover something, open that file with get_file_text and look. "
        "Absence is a claim about the file itself, and a search miss is not "
        "evidence for it."
    ),
)
async def kb_search(req: KBSearchRequest) -> KBSearchResponse:
    _require_capabilities("audrey_kb", "qdrant", "text_embedding")
    client: httpx.AsyncClient = app.state.audrey
    payload: dict[str, Any] = {"query": req.query, "top_k": req.top_k}
    if req.user:
        payload["user"] = req.user
    if req.filename:
        payload["filename"] = req.filename
    if req.artifact:
        payload["artifact"] = req.artifact
    try:
        r = await client.post("/v1/kb/query", json=payload)
    except httpx.RequestError as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Audrey KB unreachable: {e}",
        ) from e
    if r.status_code >= 400:
        raise HTTPException(status_code=r.status_code, detail=r.text)
    body = r.json()
    return KBSearchResponse(
        query=req.query,
        results=body.get("results", []),
        notice=body.get("notice", "") or "",
    )


@app.post(
    "/kb_image_search",
    operation_id="kb_image_search",
    response_model=KBSearchResponse,
    tags=["tools"],
    summary="Search the local knowledge base for images",
    description=(
        "Find images in the KB by either a text description (e.g. 'someone "
        "in guard position') OR a reference image (URL / base64). Provide "
        "exactly one of: query, image_url, image_b64. Use this for image "
        "lookup; use kb_search for text/document lookup."
    ),
)
async def kb_image_search(req: KBImageSearchRequest) -> KBSearchResponse:
    _require_capabilities("audrey_kb", "qdrant", "image_embedding")
    if not req.query and not req.image_url and not req.image_b64:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="One of query, image_url, or image_b64 is required.",
        )
    client: httpx.AsyncClient = app.state.audrey
    payload: dict[str, Any] = {"top_k": req.top_k}
    if req.query:
        payload["query"] = req.query
    if req.image_url:
        payload["image_url"] = req.image_url
    if req.image_b64:
        payload["image_b64"] = req.image_b64
    if req.user:
        payload["user"] = req.user
    try:
        r = await client.post("/v1/kb/query/image", json=payload)
    except httpx.RequestError as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Audrey KB unreachable: {e}",
        ) from e
    if r.status_code >= 400:
        raise HTTPException(status_code=r.status_code, detail=r.text)
    body = r.json()
    return KBSearchResponse(query=req.query, results=body.get("results", []))


@app.post(
    "/memory_store",
    operation_id="memory_store",
    response_model=MemoryEntryResponse,
    tags=["tools"],
    summary="Save a persistent memory for a specific user",
    description=(
        "Persist a key-value note to long-term memory, scoped to one user. "
        "The user scope is filled in automatically by Audrey — you don't "
        "need to supply it. Add comma-separated topic tags to improve "
        "recall (e.g. `topic:hardware,topic:preferences`). Overwrites any "
        "existing value for the same (user, key) pair."
    ),
)
async def memory_store(req: MemoryStoreRequest) -> MemoryEntryResponse:
    _require_capabilities("text_embedding")
    memory = _memory_store()
    try:
        entry = await memory.store(key=req.key, value=req.value, tags=req.tags)
    except ValueError as e:
        # Missing `user:<id>` tag — memories without a user tag can't be
        # recalled and leak across scopes, so we refuse to write them.
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        ) from e
    return MemoryEntryResponse.from_entry(entry)


@app.post(
    "/memory_recall",
    operation_id="memory_recall",
    response_model=MemoryEntryResponse,
    tags=["tools"],
    summary="Recall a persistent memory by key",
    description="Fetch a previously-stored memory by its exact key. Returns 404 if the key is unknown.",
)
async def memory_recall(req: MemoryRecallRequest) -> MemoryEntryResponse:
    memory = _memory_store()
    archive = _archive_source()
    cutoff_at = await archive.user_purge_cutoff(user=req.user)
    entry = await memory.recall(
        req.key,
        user=req.user,
        visible_after=cutoff_at,
    )
    if entry is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No memory for key: {req.key!r}")
    return MemoryEntryResponse.from_entry(entry)


@app.post(
    "/memory_search",
    operation_id="memory_search",
    response_model=MemorySearchResponse,
    tags=["tools"],
    summary="Find a user's saved memories",
    description=(
        "Find saved memories by whole-key matching first, treating spaces, "
        "underscores and hyphens as equivalent key separators, then semantic "
        "cosine search when no key matches. Scoped by the `user:<id>` tag. "
        "The similarity threshold applies to semantic matches. Used by the "
        "orchestrator for auto-recall at the top of every request, but also "
        "callable as a tool."
    ),
)
async def memory_search(req: MemorySearchRequest) -> MemorySearchResponse:
    _require_capabilities("text_embedding")
    memory = _memory_store()
    archive = _archive_source()
    cutoff_at = await archive.user_purge_cutoff(user=req.user)
    try:
        hits = await memory.search(
            user=req.user,
            query=req.query,
            top_k=req.top_k,
            visible_after=cutoff_at,
        )
    except EmbedError as e:
        # 503, not an empty result set. "I could not search" and "you have no
        # memories about this" are different answers, and the caller can only
        # act on the difference if we send it. Auto-recall treats any error as
        # skip-and-continue, so this never breaks a turn — it just stops the
        # skip being silent.
        log.warning("memory_search: embed failed for user=%s: %s", req.user, e)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"memory search unavailable (embedder): {e}",
        ) from e
    return MemorySearchResponse(
        user=req.user,
        query=req.query,
        results=[MemoryEntryResponse.from_entry(h) for h in hits],
    )


# ─── Chat archive ─────────────────────────────────────────────────────

class ChatHistorySearchRequest(BaseModel):
    user: Annotated[str, Field(min_length=1, max_length=200, description="User scope. Filled in automatically by Audrey — you don't need to supply it. Chat history is per-user.")]
    query: Annotated[str, Field(min_length=1, max_length=1000, description="Natural-language search over the user's previous conversations.")]
    limit: Annotated[int, Field(
        ge=1, le=20,
        description=(
            "Max results to return. Must be 1-20. Default 5 is right for "
            "most lookups; use a larger limit only when you need broad recall."
        ),
    )] = 5
    date_from: str | None = Field(default=None, description="ISO timestamp — only return hits at or after this time.")
    date_to: str | None = Field(default=None, description="ISO timestamp — only return hits at or before this time.")


class ChatHistorySearchHit(BaseModel):
    conversation_id: str
    chunk_id: str
    created_at: str
    snippet: str
    score: float | None = Field(description="Cosine similarity for semantic hits; null for keyword matches.")
    match_type: Literal["semantic", "keyword"] = "semantic"


class ChatHistorySearchResponse(BaseModel):
    query: str
    results: list[ChatHistorySearchHit]


@app.post(
    "/chat_history_search",
    operation_id="chat_history_search",
    response_model=ChatHistorySearchResponse,
    tags=["tools"],
    summary="Search this user's prior conversations with you",
    description=(
        "Search this user's prior conversations with you. Use only when the "
        "user references something previously discussed, or when answering "
        "requires a specific prior decision. Do not call to personalize "
        "ordinary answers or to repeat back recent context. Returns short "
        "snippets and conversation ids; never returns another user's data. "
        "Combines relevance-ranked English word matching with semantic search. "
        "Word forms such as calculate/calculations can match. Keyword matches "
        "have match_type='keyword' and score=null; semantic scores are cosine similarities."
    ),
)
async def chat_history_search(req: ChatHistorySearchRequest) -> ChatHistorySearchResponse:
    archive = _searchable_archive()
    try:
        hits = await archive.search(
            user=req.user, query=req.query, limit=req.limit,
            date_from=req.date_from, date_to=req.date_to,
        )
    except ChatHistorySearchUnavailableError as error:
        # The model must distinguish an unavailable search from no matches.
        # Keep transport details and any provider response out of the tool body.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chat history search is temporarily unavailable (embedder). Try again later.",
        ) from error
    return ChatHistorySearchResponse(
        query=req.query,
        results=[
            ChatHistorySearchHit(
                conversation_id=h.conversation_id,
                chunk_id=h.chunk_id,
                created_at=h.created_at,
                snippet=h.snippet,
                score=h.score,
                match_type=h.match_type,
            )
            for h in hits
        ],
    )


class ListMyFilesRequest(BaseModel):
    user: Annotated[str, Field(min_length=1, max_length=200, description="User scope. Filled in automatically by Audrey — you don't need to supply it. File lists are per-user.")]


class MyFileRow(BaseModel):
    # Mirrors `ModelFileRow` in `audrey/routes/files.py`. Only `description`
    # and the *request* schema reach the model (`ToolSpec.to_ollama_tool`), so
    # nothing documented on these fields is visible to it — anything the model
    # must know to read the result belongs in the description below.
    filename: str
    kind: str
    status: str
    uploaded_at: str
    duration_s: float = 0.0
    # ⚠️ No `summary`, and do not add one. Removed from `ModelFileRow` on
    # 2026-08-06 for the reason recorded there: a listing that carries contents
    # is a listing that gets answered from instead of read from. Kept absent
    # here as well so a stale Audrey still sending the field cannot put it back
    # in front of the model.
    failure_reason: str = ""
    waiting_for_s: float = 0.0
    # Named for the model's benefit, not ours. Deleting `summary` (above) in
    # 2026-08-06 stopped the listing from carrying contents, but it did not
    # stop the listing from being answered from: over the archived eval runs,
    # "summarise my most recent upload" was answered with `list_my_files` as
    # the only successful call in 30 of 42 judgeable turns, each one inventing
    # a different match from the same evocative filename. A bare `artifacts:
    # ["summary", "visual"]` reads as an inventory of what the model HAS. The
    # name is the only part of a row the model sees before it decides whether
    # it has enough, so the name is where the "you have not read this yet"
    # belongs — the two places that already say it in prose (this endpoint's
    # description, and VIDEO_SPECIALIST_SYSTEM's "never answer about a file's
    # contents from its name alone") are both deployed and both ignored.
    #
    # ⚠️ `validation_alias` keeps the WIRE name `artifacts`, which is what
    # Audrey's `ModelFileRow` sends. Renaming the field outright would make a
    # tools-server newer than Audrey read every row as having no artifacts —
    # reported to the user as "that file has no content", which is worse than
    # the defect being fixed. Missing on the wire still degrades to [].
    unread_artifacts: list[str] = Field(
        default=[],
        validation_alias="artifacts",
        serialization_alias="unread_artifacts",
    )


class ListMyFilesResponse(BaseModel):
    files: list[MyFileRow]


@app.post(
    "/list_my_files",
    operation_id="list_my_files",
    response_model=ListMyFilesResponse,
    tags=["tools"],
    summary="List the files this user has uploaded",
    description=(
        "List the files this user has uploaded to Audrey — audio recordings, "
        "videos, documents and images — returning each one's exact filename, "
        "kind, upload time, processing status and, for processed media, its duration. "
        "**This is a catalogue, not contents: it tells you what exists and "
        "what can be read, never what a file says.** Anything about what is "
        "in a file — what was said, what was on screen, what it is about, how "
        "two files compare — requires get_file_text or kb_search, and a file "
        "listed here with a 'summary' artifact has one waiting to be read. "
        "Call this when the user asks what they have "
        "uploaded, refers to 'my video' or 'that recording' without naming "
        "it, or when you need a file's exact filename. A status of 'pending' "
        "or 'processing' means Audrey is still working on that file and its "
        "contents are not searchable yet — say so rather than reporting it as "
        "empty, and use waiting_for_s (seconds so far, and only meaningful "
        "for those two statuses) if asked how long it has been going. A "
        "'failed' file carries the reason. "
        "Each file lists `unread_artifacts`: 'document' for readable text "
        "uploads, or media text: audio can have 'transcript' and 'summary'; "
        "video can also have 'visual'. These artifacts exist on disk and have "
        "NOT been read. They are names, "
        "not contents — seeing 'summary' listed tells you a summary is "
        "available to fetch, never what it says. To use one, call "
        "get_file_text with that artifact; until you do, you have not read "
        "it. **If the user asked what a file says, is about, or covers, and "
        "you have called only list_my_files, you do not yet have the answer "
        "— fetch it rather than filling it in from the filename.** An empty "
        "unread_artifacts list means there is nothing to read and nothing is "
        "known about that file's contents — report it as having none, and "
        "never describe it, compare it, or characterise its style or subject. "
        "Returns only this user's own files."
    ),
)
async def list_my_files(req: ListMyFilesRequest) -> ListMyFilesResponse:
    _require_capabilities("audrey_files")
    client: httpx.AsyncClient = app.state.audrey
    try:
        r = await client.post("/v1/files/list", json={"user": req.user})
    except httpx.RequestError as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Audrey files unreachable: {e}",
        ) from e
    if r.status_code >= 400:
        raise HTTPException(status_code=r.status_code, detail=r.text)
    body = r.json()
    return ListMyFilesResponse(files=body.get("files", []))


class GetFileTextRequest(BaseModel):
    user: Annotated[str, Field(min_length=1, max_length=200, description="User scope. Filled in automatically by Audrey — you don't need to supply it. Files are per-user.")]
    filename: Annotated[str, Field(min_length=1, max_length=500, description="The file's exact filename, as returned by list_my_files.")]
    artifact: Annotated[str, Field(description="Which text to read: 'auto' chooses document text for a text file and transcript for audio or video; 'document' reads a text upload; 'transcript' reads speech; 'visual' reads video on-screen text and scene descriptions; 'summary' reads the media overview.")] = "auto"
    offset: Annotated[int, Field(ge=0, description="Character position to start from. Use 0 for the beginning, then the next_offset from the previous response.")] = 0


class GetFileTextResponse(BaseModel):
    filename: str
    artifact: str
    text: str
    offset: int
    next_offset: int | None
    total_chars: int
    note: str = ""


@app.post(
    "/get_file_text",
    operation_id="get_file_text",
    response_model=GetFileTextResponse,
    tags=["tools"],
    summary="Read a document or an audio/video transcript, visual notes, or summary",
    description=(
        "Read ONE named file's text in order, front to back. Use this only "
        "when the user asked for the document itself — 'give me the "
        "transcript', 'what was said start to finish', a long verbatim "
        "passage. "
        "For a question ABOUT a topic, use kb_search instead, even when the "
        "user names a file: 'what did they say about X in Y.mp4' is a search "
        "scoped with kb_search(filename='Y.mp4'), and 'what do my videos say "
        "about X' is an unscoped kb_search. Reading a whole file to answer a "
        "topic question wastes rounds and, because you then summarise across "
        "page boundaries, is where details get mixed up between files. "
        "The ONE exception is checking a negative: if a kb_search came back "
        "thin or empty and you are about to tell the user that a file does not "
        "cover something, read the file here first. A search miss is not "
        "evidence of absence, and saying a file lacks content it actually has "
        "is a worse answer than spending the extra round. "
        "Leave artifact as 'auto' to read document text from a text file or "
        "the transcript from audio or video. Set it explicitly to 'document' "
        "for a text upload, 'transcript' for speech, 'visual' for video on-screen "
        "text and scene descriptions, or 'summary' for the short media overview. "
        "Long documents come back one page at a time: if next_offset is not "
        "null there is more, and you get it by calling again with offset set "
        "to that number. total_chars is the size of the whole document, so say "
        "how much you have read and how much remains rather than implying you "
        "have all of it. If a transcript is far too long to reproduce in full, "
        "say so and offer to summarise it or find a specific part. "
        "You can always reach the rest of it by calling again with the next "
        "offset, however long it is. Never tell the user to obtain the text "
        "some other way — to download the file, run transcription software, or "
        "use another tool — and never call the remaining pages a technical "
        "limit. The document is already here; more of it is one more call. "
        "If this returns empty text, follow its note exactly. An unavailable "
        "document means its contents are UNKNOWN, so report the read failure "
        "and do not infer absence. An audio or video note may instead establish "
        "that a specific artifact is empty. Never describe either from another file, "
        "a summary, or what you expect it to contain."
    ),
)
async def get_file_text(req: GetFileTextRequest) -> GetFileTextResponse:
    """Proxy to Audrey's artifact route.

    `limit` is fixed here rather than exposed to the model. It has to stay
    under the ReAct dispatcher's `max_tool_result_chars`, or the page this
    route carefully ended on a line boundary is cut mid-word on arrival — the
    exact failure the paging exists to prevent, reintroduced one layer up. A
    model-supplied limit could not respect a cap it cannot see.
    """
    _require_capabilities("audrey_files")
    client: httpx.AsyncClient = app.state.audrey
    try:
        r = await client.post("/v1/files/artifact", json={
            "user": req.user, "filename": req.filename,
            "artifact": req.artifact, "offset": req.offset,
            "limit": settings.file_text_page_chars,
        })
    except httpx.RequestError as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Audrey files unreachable: {e}",
        ) from e
    if r.status_code >= 400:
        raise HTTPException(status_code=r.status_code, detail=r.text)
    return GetFileTextResponse(**r.json())


async def _require_internal_service(
    x_audrey_service_token: str | None = Header(default=None),
) -> None:
    expected = settings.kb_service_token
    if (
        not expected
        or not x_audrey_service_token
        or not hmac.compare_digest(x_audrey_service_token, expected)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Service token required.",
        )


@app.post(
    "/user_data/memories/list",
    response_model=MemoryListResponse,
    include_in_schema=False,
    tags=["internal"],
)
async def user_data_memories_list(
    req: UserDataPageRequest,
    _: None = Depends(_require_internal_service),
) -> MemoryListResponse:
    memory = _memory_store()
    try:
        archive = _archive_source()
        cutoff_at = await archive.user_purge_cutoff(user=req.user)
        items, next_cursor = await memory.list_user(
            user=req.user,
            limit=req.limit,
            cursor=req.cursor,
            visible_after=cutoff_at,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e),
        ) from e
    return MemoryListResponse(
        items=[MemoryEntryResponse.from_entry(item) for item in items],
        next_cursor=next_cursor,
    )


@app.post(
    "/user_data/memories/create",
    response_model=MemoryEntryResponse,
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False,
    tags=["internal"],
)
async def user_data_memories_create(
    req: MemoryCreateRequest,
    _: None = Depends(_require_internal_service),
) -> MemoryEntryResponse:
    _require_capabilities("text_embedding")
    memory = _memory_store()
    try:
        item = await memory.create_user(
            user=req.user,
            key=req.key,
            value=req.value,
            tags=req.tags,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e),
        ) from e
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="memory_already_exists",
        )
    return MemoryEntryResponse.from_entry(item)


@app.post(
    "/user_data/memories/update",
    response_model=MemoryEntryResponse,
    include_in_schema=False,
    tags=["internal"],
)
async def user_data_memories_update(
    req: MemoryMutationRequest,
    _: None = Depends(_require_internal_service),
) -> MemoryEntryResponse:
    _require_capabilities("text_embedding")
    memory = _memory_store()
    item = await memory.update_user(
        user=req.user,
        key=req.key,
        value=req.value,
        tags=req.tags,
    )
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="memory_not_found",
        )
    return MemoryEntryResponse.from_entry(item)


@app.post(
    "/user_data/memories/delete",
    response_model=MemoryDeleteResponse,
    include_in_schema=False,
    tags=["internal"],
)
async def user_data_memories_delete(
    req: MemoryDeleteRequest,
    _: None = Depends(_require_internal_service),
) -> MemoryDeleteResponse:
    memory = _memory_store()
    deleted = await memory.delete_user(user=req.user, key=req.key)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="memory_not_found",
        )
    return MemoryDeleteResponse(key=req.key, deleted=True)


@app.post(
    "/user_data/chat_history/export",
    response_model=ChatExportResponse,
    include_in_schema=False,
    tags=["internal"],
)
async def user_data_chat_history_export(
    req: UserDataPageRequest,
    _: None = Depends(_require_internal_service),
) -> ChatExportResponse:
    archive = _archive_source()
    try:
        items, next_cursor = await archive.export_user_messages(
            user=req.user, limit=req.limit, cursor=req.cursor,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e),
        ) from e
    return ChatExportResponse(
        items=[ChatExportMessageResponse.from_entry(item) for item in items],
        next_cursor=next_cursor,
    )


@app.post(
    "/user_data/chat_history/delete",
    response_model=ChatDeletionResponse,
    include_in_schema=False,
    tags=["internal"],
)
async def user_data_chat_history_delete(
    req: ChatDeletionRequest,
    _: None = Depends(_require_internal_service),
) -> ChatDeletionResponse:
    archive = _archive_source()
    result = await archive.request_conversation_deletion(
        user=req.user,
        conversation_id=req.conversation_id,
    )
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="conversation_not_found",
        )
    return ChatDeletionResponse.model_validate(result)


@app.post(
    "/user_data/chat_history/status",
    response_model=ChatRepairStatusResponse,
    include_in_schema=False,
    tags=["internal"],
)
async def user_data_chat_history_status(
    req: UserDataStatusRequest,
    _: None = Depends(_require_internal_service),
) -> ChatRepairStatusResponse:
    archive = _archive_source()
    return ChatRepairStatusResponse.model_validate(
        await archive.user_stats(user=req.user)
    )


@app.post(
    "/user_data/repair/status",
    response_model=ChatRepairStatusResponse,
    include_in_schema=False,
    tags=["internal"],
)
async def user_data_repair_status(
    _: None = Depends(_require_internal_service),
) -> ChatRepairStatusResponse:
    archive = _archive_source()
    return ChatRepairStatusResponse.model_validate(await archive.repair_stats())


@app.post(
    "/user_data/repair/run",
    response_model=ArchiveRepairRunResponse,
    include_in_schema=False,
    tags=["internal"],
)
async def user_data_repair_run(
    _: None = Depends(_require_internal_service),
) -> ArchiveRepairRunResponse:
    archive = _archive_source()
    result = await archive.prune(
        retry_exhausted=True,
        memory_store=app.state.memory,
    )
    return ArchiveRepairRunResponse.model_validate(result)


@app.post(
    "/user_data/purge",
    response_model=UserDataPurgeResponse,
    include_in_schema=False,
    tags=["internal"],
)
async def user_data_purge(
    req: UserDataPurgeCreateRequest,
    _: None = Depends(_require_internal_service),
) -> UserDataPurgeResponse:
    archive = _archive_source()
    try:
        result = await archive.request_user_purge(
            user=req.user,
            purge_id=req.purge_id,
            cutoff_at=req.cutoff_at,
            memory_store=app.state.memory,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(e),
        ) from e
    return UserDataPurgeResponse.model_validate(result)


@app.post(
    "/user_data/purge/status",
    response_model=UserDataPurgeResponse,
    include_in_schema=False,
    tags=["internal"],
)
async def user_data_purge_status(
    req: UserDataPurgeStatusRequest,
    _: None = Depends(_require_internal_service),
) -> UserDataPurgeResponse:
    archive = _archive_source()
    result = await archive.user_purge_status(
        user=req.user,
        purge_id=req.purge_id,
    )
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="purge_not_found",
        )
    return UserDataPurgeResponse.model_validate(result)


# ─── Chat archive: internal write/admin (not in /openapi.json) ────────
# `include_in_schema=False` keeps these out of OpenAPI tool discovery.
# The model never sees them, only Audrey's archive client and ops.

class ArchiveTurnRequest(BaseModel):
    archive_id: Annotated[str, Field(max_length=128)] = ""
    created_at: Annotated[str, Field(max_length=64)] = ""
    user: Annotated[str, Field(min_length=1, max_length=200)]
    conversation_id: Annotated[str, Field(min_length=1, max_length=200)]
    user_content: str
    assistant_content: str
    partial: bool = False
    skill_id: Annotated[str, Field(max_length=200)] = ""
    skill_version: int = 0
    skill_digest: Annotated[str, Field(max_length=64)] = ""
    skill_reason: Annotated[str, Field(max_length=32)] = ""
    virtual_model: str = ""
    concrete_model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


@app.post("/chat_history/archive", include_in_schema=False, tags=["internal"])
async def chat_history_archive(req: ArchiveTurnRequest) -> dict[str, Any]:
    archive = _archive_source()
    return await archive.archive_turn(
        user=req.user,
        conversation_id=req.conversation_id,
        user_content=req.user_content,
        assistant_content=req.assistant_content,
        partial=req.partial,
        virtual_model=req.virtual_model,
        concrete_model=req.concrete_model,
        prompt_tokens=req.prompt_tokens,
        completion_tokens=req.completion_tokens,
        skill_id=req.skill_id,
        skill_version=req.skill_version,
        skill_digest=req.skill_digest,
        skill_reason=req.skill_reason,
        archive_id=req.archive_id,
        created_at=req.created_at,
    )


@app.post("/chat_history/prune", include_in_schema=False, tags=["internal"])
async def chat_history_prune() -> dict[str, int]:
    archive = _archive_source()
    return await archive.prune(
        retry_exhausted=True,
        memory_store=app.state.memory,
    )


@app.get("/chat_history/stats", include_in_schema=False, tags=["internal"])
async def chat_history_stats() -> dict[str, Any]:
    archive = _archive_source()
    return await archive.stats()
