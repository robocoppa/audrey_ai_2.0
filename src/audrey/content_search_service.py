"""Lifecycle-owned, bounded local indexing and canonical search hydration."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import secrets
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from functools import partial
from itertools import islice, pairwise, zip_longest
from typing import TYPE_CHECKING, Any

from audrey.content_search import (
    EXCERPT_CHARS,
    MAX_RELATED_SOURCES_PER_PROFILE,
    ContentSearchError,
    ContentSearchIndex,
    SearchDocument,
)
from audrey.content_search_file_vectors import IndexedFileSearch
from audrey.content_search_semantic import (
    SEMANTIC_MAX_PASSAGES,
    SemanticSearchRanker,
    SemanticSearchUnavailableError,
)
from audrey.content_sources import ContentSourceReader, SearchCoverageIssue

if TYPE_CHECKING:
    from audrey.content_search_chat_vectors import IndexedChatSearch

log = logging.getLogger(__name__)
SOURCE_KINDS = ("message", "file", "agent", "knowledge")
_KINDS = SOURCE_KINDS
_RELATED_LIMIT = 8
_INDEXED_FILE_LIMIT = 4
_INDEXED_FILE_READS = 8
_INDEXED_CHAT_LIMIT = 4
_INDEXED_CHAT_READS = 8
_INDEXED_KNOWLEDGE_LIMIT = 4
_INDEXED_KNOWLEDGE_READS = 8
_INDEXED_LOOKUP_TIMEOUT = 3
_KNOWLEDGE_RESCAN_SECONDS = 30
_ARCHIVE_MESSAGE_CHARS = 32_000
_EXPANDED_PASSAGE_CHARS = 600
_KNOWLEDGE_WINDOW_STEP = 500


@dataclass
class _OwnerScan:
    namespace: str
    cursors: dict[str, str | None] = field(default_factory=dict)
    done: set[str] = field(default_factory=set)
    seen: set[str] = field(default_factory=set)
    warnings: set[str] = field(default_factory=set)
    coverage: dict[str, SearchCoverageIssue] = field(default_factory=dict)
    completed_at: float = 0
    indexed: dict[str, dict] | None = None
    knowledge_after: str = ""
    knowledge_retry_at: float = 0
    generation: int = field(default_factory=lambda: secrets.randbits(64))
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass(frozen=True)
class RelatedPassage:
    document: SearchDocument
    offset: int
    length: int = EXCERPT_CHARS

    @property
    def text(self) -> str:
        return self.document.text[self.offset : self.offset + self.length]


def _passages(
    document: SearchDocument, preferred_offset: int | None, *,
    cover_knowledge: bool, expand_report: bool,
) -> list[RelatedPassage]:
    width = _EXPANDED_PASSAGE_CHARS if cover_knowledge or expand_report else EXCERPT_CHARS
    last = max(0, len(document.text) - width)
    if cover_knowledge:
        # Sixteen overlapping windows can cover the 8,000-character textbox.
        offsets = (*range(0, last, _KNOWLEDGE_WINDOW_STEP), last)
    else:
        offsets = (0, last, last // 2) if last > width else (0, last)
    if preferred_offset is not None:
        preferred = min(preferred_offset, last)
        if cover_knowledge:
            preferred = min(offsets, key=lambda offset: abs(offset - preferred))
        offsets = (preferred, *offsets)
    starts = list(dict.fromkeys(offsets))
    if expand_report:
        # Keep the original anchors first, then spread the remaining passages
        # into the biggest gaps so a long report does not use them all near its start.
        while len(starts) < SEMANTIC_MAX_PASSAGES:
            start, end = max(pairwise(sorted(starts)), key=lambda pair: pair[1] - pair[0], default=(0, 0))
            if end - start <= width:
                break
            starts.append((start + end) // 2)
    return [RelatedPassage(document, offset, width) for offset in starts]


def document_hash(document: SearchDocument) -> str:
    return hashlib.sha256(document.text.encode()).hexdigest()


def _same_document(document: SearchDocument, metadata: dict) -> bool:
    return (
        document.owner_id == metadata["owner_id"]
        and document.source_id == metadata["source_id"]
        and document.kind == metadata["kind"]
        and str(document.revision) == str(metadata["revision"])
        and document_hash(document) == metadata["body_hash"]
        and document.title == metadata["title"]
        and document.updated_at == metadata["updated_at"]
        and document.target == metadata["target"]
        and document.project_id == metadata["project_id"]
        and document.archived == metadata["archived"]
        and document.private_required == metadata["private_required"]
        and document.availability == metadata["availability"]
    )


def _valid_excerpt(document: SearchDocument, candidate: dict) -> bool:
    offset, excerpt, highlights = (
        candidate.get(key) for key in ("offset", "excerpt", "highlights")
    )
    if (
        type(offset) is not int
        or not isinstance(excerpt, str)
        or not 0 <= offset <= len(document.text)
        or len(excerpt) > EXCERPT_CHARS
        or document.text[offset : offset + len(excerpt)] != excerpt
        or not isinstance(highlights, list)
        or len(highlights) > 64
    ):
        return False
    return all(
        isinstance(span, dict)
        and type(span.get("start")) is int
        and type(span.get("end")) is int
        and 0 <= span["start"] < span["end"] <= len(excerpt)
        for span in highlights
    )


class ContentSearchService:
    """One small indexing worker, independent of model and embedding services.

    Owners are admitted by an authenticated request or recovered from the existing
    projection. Each pass advances bounded keyset pages, then removes obsolete
    rows. Query results are always hydrated from their canonical sources.
    """

    def __init__(
        self,
        store: Any,
        reader: ContentSourceReader,
        index: ContentSearchIndex,
        *,
        semantic_rankers: dict[str, SemanticSearchRanker] | None = None,
        private_semantic_enabled: bool = False,
        indexed_file_search: IndexedFileSearch | None = None,
        indexed_chat_search: IndexedChatSearch | None = None,
        knowledge_ranker: SemanticSearchRanker | None = None,
    ):
        self.store = store
        self.reader = reader
        self.index = index
        self._owners: dict[str, _OwnerScan] = {}
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._knowledge_wake = asyncio.Event()
        self._knowledge_task: asyncio.Task[None] | None = None
        self.requests = asyncio.Semaphore(4)
        self.semantic_rankers = semantic_rankers or {}
        self.private_semantic_enabled = private_semantic_enabled
        self.indexed_file_search = indexed_file_search
        self.indexed_chat_search = indexed_chat_search
        self.knowledge_ranker = knowledge_ranker
        self._related_request = asyncio.Lock()

    def _private_search_current(self, owner: str, project_id: str | None) -> bool:
        if not self.private_semantic_enabled or not project_id:
            return False
        with self.store._lock:
            project = self.store.projects._project_row_locked(owner, project_id)
            return project is not None and bool(project["private_required"])

    def _private_batch_current(
        self, owner: str, project_id: str | None, sources: tuple[SearchDocument, ...],
    ) -> bool:
        return self._private_search_current(owner, project_id) and all(
            self.reader.is_current(source) for source in sources
        )

    async def _indexed_file_passages(
        self, owner: str, namespace: str, vector: list[float], file_ids: list[str],
        exclude: set[str], matches_filters: Callable[[SearchDocument], bool], *, min_score: float,
    ) -> list[RelatedPassage]:
        if self.indexed_file_search is None:
            return []
        hits = await self.indexed_file_search.lookup(namespace, vector, file_ids, min_score=min_score)
        allowed_files = set(file_ids)
        resolved: dict[str, SearchDocument | None] = {}
        matches: dict[str, RelatedPassage] = {}
        for hit in hits:
            if hit.source_id in exclude or hit.source_id in matches:
                continue
            if hit.source_id not in resolved:
                if len(resolved) >= _INDEXED_FILE_READS:
                    continue
                resolved[hit.source_id] = await self.reader.resolve(owner, namespace, hit.source_id)
            document = resolved[hit.source_id]
            if (
                document is None or document.owner_id != owner or document.kind != "file"
                or document.private_required or document.target.get("file_id") not in allowed_files
                or not matches_filters(document) or not self.reader.is_current(document)
            ):
                continue
            # The vector index supplies a candidate, never the displayed text
            # or a guessed offset into a different revision of the file.
            offset = document.text.find(hit.text)
            if offset < 0 or document.text.find(hit.text, offset + 1) >= 0:
                continue
            matches[hit.source_id] = RelatedPassage(document, offset)
            if len(matches) == _INDEXED_FILE_LIMIT:
                break
        return list(matches.values())

    async def _indexed_chat_passages(
        self, owner: str, namespace: str, vector: list[float], conversation_ids: list[str],
        exclude: set[str], matches_filters: Callable[[SearchDocument], bool], *, min_score: float,
    ) -> list[RelatedPassage]:
        if self.indexed_chat_search is None:
            return []
        archive_ids = await self.reader.archive_chat_ids(owner, namespace, conversation_ids)
        if not archive_ids:
            return []
        hits = await self.indexed_chat_search.lookup(
            namespace, vector, archive_ids, min_score=min_score,
        )
        allowed_archive = set(archive_ids)
        allowed_conversations = set(conversation_ids)
        resolved: dict[tuple, tuple[SearchDocument, SearchDocument] | None] = {}
        matches: dict[str, RelatedPassage] = {}
        for hit in hits:
            if hit.conversation_id not in allowed_archive:
                continue
            key = (hit.conversation_id, hit.created_at, hit.message_ids)
            if key not in resolved:
                if len(resolved) >= _INDEXED_CHAT_READS:
                    continue
                resolved[key] = await self.reader.resolve_archive_chat(owner, namespace, *key)
            pair = resolved[key]
            if pair is None:
                continue
            user, assistant = pair
            user_text = user.text[:_ARCHIVE_MESSAGE_CHARS]
            assistant_text = assistant.text[:_ARCHIVE_MESSAGE_CHARS]
            # The archive indexes a prefixed question + answer. Prove the hit
            # belongs to this version before translating it to a message offset.
            prefix = f"User: {user_text}\nAssistant: "
            archive_text = prefix + assistant_text
            start = archive_text.find(hit.text)
            if start < 0 or archive_text.find(hit.text, start + 1) >= 0:
                continue
            end = start + len(hit.text)
            candidates = []
            for document, base, length in (
                (assistant, len(prefix), len(assistant_text)), (user, len("User: "), len(user_text)),
            ):
                offset = max(start, base) - base
                overlap = min(end, base + length) - (base + offset)
                if (
                    overlap > 0 and document.source_id not in exclude and document.source_id not in matches
                    and document.target["conversation_id"] in allowed_conversations
                    and not document.private_required and matches_filters(document)
                    and self.reader.is_current(document) and document.text[offset:offset + overlap].strip()
                ):
                    candidates.append((overlap, RelatedPassage(document, offset)))
            if candidates:
                _, passage = max(candidates, key=lambda entry: entry[0])
                matches[passage.document.source_id] = passage
            if len(matches) == _INDEXED_CHAT_LIMIT:
                break
        return list(matches.values())

    async def related(
        self,
        owner: str,
        namespace: str,
        query: str,
        *,
        kind: str,
        project_id: str | None,
        archived: bool | None,
        since: date | None,
        until: date | None,
        exclude: set[str],
        matches_filters: Callable[[SearchDocument], bool],
        private_required: bool = False,
    ) -> tuple[list[RelatedPassage], bool, bool]:
        """Rank ephemeral passages only after checking their canonical sources."""
        if not self.semantic_rankers or self._related_request.locked():
            raise SemanticSearchUnavailableError("Related search is unavailable.")
        if private_required and not self._private_search_current(owner, project_id):
            raise SemanticSearchUnavailableError("Private related search is unavailable.")

        loop = asyncio.get_running_loop()
        deadline = loop.time() + 12
        cover_knowledge = kind == "knowledge" and project_id is not None
        search_knowledge_index = (
            kind == "knowledge" and project_id is None and not private_required
            and self.knowledge_ranker is not None
        )
        async with self._related_request, asyncio.timeout_at(deadline):
            groups: dict[str, list[tuple[SearchDocument, int | None]]] = {
                "message": [], "document": [],
            }
            limited = stale = False
            indexed_file_ids = []
            indexed_chat_ids = []
            if self.indexed_file_search is not None and not private_required and kind in {"all", "file"}:
                try:
                    indexed_file_ids = await self.index.related_file_ids(
                        owner, project_id=project_id, archived=archived, since=since, until=until, exclude=exclude,
                    )
                except ContentSearchError:
                    limited = True
            if self.indexed_chat_search is not None and not private_required and kind in {"all", "message"}:
                try:
                    indexed_chat_ids = await self.index.related_chat_ids(
                        owner, project_id=project_id, archived=archived, since=since, until=until, exclude=exclude,
                    )
                except ContentSearchError:
                    limited = True
            for source_kind in SOURCE_KINDS if kind == "all" else (kind,):
                profile = "message" if source_kind == "message" else "document"
                limit = MAX_RELATED_SOURCES_PER_PROFILE
                if kind == "all" and profile == "document":
                    limit //= 3
                hints = await self.index.related_search_sources(
                    owner, query, kind=source_kind, project_id=project_id, archived=archived,
                    since=since, until=until, limit=limit + 1, exclude=exclude,
                    private_required=private_required,
                )
                limited |= len(hints) > limit
                for hint in hints[:limit]:
                    document = await self.reader.resolve(owner, namespace, hint["source_id"])
                    if (
                        document is None or not _same_document(document, hint)
                        or document.private_required != private_required or not self.reader.is_current(document)
                    ):
                        stale = True
                    elif matches_filters(document):
                        groups[profile].append((document, hint.get("related_offset")))

            ranked: list[list[RelatedPassage]] = []
            indexed_lookups = []
            for profile, documents in groups.items():
                windows = []
                for document, preferred_offset in documents:
                    if not self.reader.is_current(document):
                        stale = True
                        continue
                    passages = _passages(
                        document, preferred_offset, cover_knowledge=cover_knowledge, expand_report=kind == "agent",
                    )
                    offsets = sorted(passage.offset for passage in passages)
                    limited |= any(end - start > passages[0].length for start, end in pairwise(offsets))
                    windows.append(passages)
                candidates = [passage for row in zip_longest(*windows) for passage in row
                              if passage is not None and passage.text.strip()]
                limited |= len(candidates) > SEMANTIC_MAX_PASSAGES
                batch = candidates[:SEMANTIC_MAX_PASSAGES]
                indexed_ids = indexed_chat_ids if profile == "message" else indexed_file_ids
                if not batch and not indexed_ids and not (search_knowledge_index and stale):
                    continue
                ranker = self.semantic_rankers.get(profile)
                if ranker is None:
                    raise SemanticSearchUnavailableError("Related search is unavailable.")
                inputs = [passage.text for passage in batch]
                vector = None
                if private_required:
                    sources = {passage.document.source_id: passage.document for passage in batch}
                    authorize = partial(self._private_batch_current, owner, project_id, tuple(sources.values()))
                    order = await ranker.rank(owner, query, inputs, authorize=authorize)
                elif indexed_ids or search_knowledge_index:
                    order, vector = await ranker.rank_with_vector(owner, query, inputs)
                else:
                    order = await ranker.rank(owner, query, inputs)
                # Keep only the strongest passage for each source in this vector space.
                by_source: dict[str, RelatedPassage] = {}
                for index in order:
                    passage = batch[index]
                    by_source.setdefault(passage.document.source_id, passage)
                if vector is not None:
                    excluded = exclude | by_source.keys()
                    if search_knowledge_index:
                        run_lookup = partial(
                            self._indexed_knowledge_passages, owner, namespace, vector,
                            profile=ranker.profile.identity, archived=archived, since=since, until=until,
                            exclude=excluded, matches_filters=matches_filters, min_score=ranker.min_score,
                        )
                    else:
                        lookup = self._indexed_chat_passages if profile == "message" else self._indexed_file_passages
                        run_lookup = partial(
                            lookup, owner, namespace, vector, indexed_ids, excluded,
                            matches_filters, min_score=ranker.min_score,
                        )
                    indexed_lookups.append((len(ranked), run_lookup))
                    ranked.append([])
                ranked.append(list(by_source.values()))

            # Finish ranking the local sample first. An optional index lookup's
            # timeout should leave both profiles' sample results available.
            for number, (position, lookup) in enumerate(indexed_lookups):
                remaining = len(indexed_lookups) - number
                budget = min(_INDEXED_LOOKUP_TIMEOUT, (deadline - loop.time() - 0.2) / remaining)
                if budget <= 0:
                    limited = True
                    break
                try:
                    async with asyncio.timeout(budget):
                        ranked[position] = await lookup()
                except (ContentSearchError, SemanticSearchUnavailableError, TimeoutError, sqlite3.Error, OSError):
                    limited = True

            if private_required and not self._private_search_current(owner, project_id):
                raise SemanticSearchUnavailableError("Private related search is unavailable.")
            # Merge ranks instead of comparing similarity across embedding profiles.
            merged = (passage for row in zip_longest(*ranked) for passage in row if passage is not None)
            return list(islice(merged, _RELATED_LIMIT)), limited, stale

    async def _indexed_knowledge_passages(
        self, owner: str, namespace: str, vector: list[float], *, profile: str,
        archived: bool | None, since: date | None, until: date | None, exclude: set[str],
        matches_filters: Callable[[SearchDocument], bool], min_score: float,
    ) -> list[RelatedPassage]:
        hints = await self.index.related_knowledge_vectors(
            owner, profile, vector, project_id=None, archived=archived, since=since, until=until,
            exclude=exclude, min_score=min_score,
        )
        matches = []
        for source_id, revision, offset, length in hints[:_INDEXED_KNOWLEDGE_READS]:
            document = await self.reader.resolve(owner, namespace, source_id)
            if (
                document is None or document.owner_id != owner or document.kind != "knowledge"
                or document.private_required or str(document.revision) != revision
                or not matches_filters(document) or not self.reader.is_current(document)
                or offset + length > len(document.text)
            ):
                continue
            matches.append(RelatedPassage(document, offset, length))
            if len(matches) == _INDEXED_KNOWLEDGE_LIMIT:
                break
        return matches

    async def start(self) -> None:
        for owner in await self.index.list_owners():
            principal = await self.store.get_principal(user_id=owner)
            if principal is None or principal.status != "active":
                await self.index.remove_owner(owner)
            elif len(self._owners) < 512:
                self._owners[owner] = _OwnerScan(principal.storage_namespace)
        self._task = asyncio.create_task(self._run(), name="audrey.content_search")
        self._wake.set()
        if self.knowledge_ranker is not None:
            self._knowledge_task = asyncio.create_task(
                self._run_knowledge_index(self.knowledge_ranker), name="audrey.knowledge_search_index",
            )
            self._knowledge_wake.set()

    async def stop(self) -> None:
        tasks = [task for task in (self._task, self._knowledge_task) if task is not None]
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._task = None
        self._knowledge_task = None

    async def purge_owner(self, owner: str) -> None:
        """Purge cached personal text after canonical deletion fences are installed."""
        scan = self._owners.get(owner)
        if scan is None:
            await self.index.remove_owner(owner)
            return
        async with scan.lock:
            await self.index.remove_owner(owner)
            self._restart_scan(scan)
            scan.generation += 1
            if self._owners.get(owner) is scan:
                self._owners.pop(owner)

    async def refresh_knowledge(self, owner: str, namespace: str, entry_ids: list[str]) -> None:
        """Refresh at most a changed entry and its superseded predecessor.

        Canonical writes already succeeded. Never admit a new search owner here,
        and never let a read begun before purge repopulate the removed projection.
        """
        if (
            not isinstance(entry_ids, (list, tuple)) or len(entry_ids) > 2
            or any(not isinstance(entry_id, str) or not 0 < len(entry_id) <= 200
                   for entry_id in entry_ids)
        ):
            raise ContentSearchError("Invalid knowledge search refresh.")
        scan = self._owners.get(owner)
        if scan is None or scan.namespace != namespace:
            return
        documents = [
            (f"knowledge:{entry_id}", await self.reader.resolve(owner, namespace, f"knowledge:{entry_id}"))
            for entry_id in dict.fromkeys(entry_ids)
        ]
        async with scan.lock:
            if self._owners.get(owner) is not scan:
                return
            for source_id, document in documents:
                if document is not None and self.reader.is_current(document):
                    await self.index.replace_source(document)
                    scan.seen.add(source_id)
                else:
                    await self.index.remove_source(owner, source_id)
                    scan.seen.discard(source_id)
                self._changed(owner)
        self._knowledge_wake.set()

    @staticmethod
    def _restart_scan(scan: _OwnerScan) -> None:
        scan.cursors.clear()
        scan.done.clear()
        scan.seen.clear()
        scan.warnings.clear()
        scan.coverage.clear()
        scan.indexed = None
        scan.completed_at = 0

    def _changed(self, owner: str) -> None:
        scan = self._owners.get(owner)
        if scan is not None:
            scan.generation += 1
            # Hydration and backfill can run concurrently; reload metadata on
            # the next bounded pass after any out-of-band projection repair.
            scan.indexed = None

    async def prepare(self, owner: str, namespace: str) -> _OwnerScan:
        scan = self._owners.get(owner)
        if scan is None:
            if len(self._owners) >= 512:
                raise ContentSearchError("Local search owner allowance reached.")
            scan = self._owners[owner] = _OwnerScan(namespace)
        if scan.completed_at and time.monotonic() - scan.completed_at >= 30:
            self._restart_scan(scan)
        # Give an empty projection its first bounded page without waiting for a
        # whole history or for document extraction across the corpus.
        if not scan.cursors and not scan.done:
            await self._advance(owner, scan)
        self._wake.set()
        return scan

    async def _advance(self, owner: str, scan: _OwnerScan) -> None:
        async with scan.lock:
            if self._owners.get(owner) is not scan:
                return
            if len(scan.done) == len(_KINDS):
                return
            principal = await self.store.get_principal(user_id=owner)
            if principal is None or principal.status != "active":
                await self.index.remove_owner(owner)
                scan.generation += 1
                scan.done.update(_KINDS)
                scan.completed_at = time.monotonic()
                self._owners.pop(owner, None)
                return
            if scan.indexed is None:
                scan.indexed = {
                    source["source_id"]: source for source in await self.index.list_sources(owner)
                }
            for kind in _KINDS:
                if kind in scan.done:
                    continue
                documents, cursor, warnings = await self.reader.list_page(
                    owner,
                    principal.storage_namespace,
                    kind,
                    after=scan.cursors.get(kind),
                    limit=5 if kind in {"file", "knowledge"} else 50,
                )
                for warning in warnings:
                    if isinstance(warning, SearchCoverageIssue):
                        if warning.source_id in scan.coverage or len(scan.coverage) < 5_000:
                            scan.coverage[warning.source_id] = warning
                        else:
                            scan.warnings.add("Some sources exceed the local search allowance.")
                    else:
                        scan.warnings.add(warning)
                for document in documents:
                    if len(scan.seen) >= 5_000:
                        scan.warnings.add("Some sources exceed the local search allowance.")
                        scan.done.update(_KINDS)
                        break
                    if not self.reader.is_current(document):
                        continue
                    scan.seen.add(document.source_id)
                    saved = (
                        scan.indexed.get(document.source_id) if scan.indexed is not None else None
                    )
                    if saved is not None and _same_document(document, saved):
                        continue
                    try:
                        await self.index.replace_source(document)
                        scan.generation += 1
                        if document.kind == "knowledge" and not document.private_required:
                            self._knowledge_wake.set()
                    except ContentSearchError:
                        scan.warnings.add("Some sources exceed the local search allowance.")
                        # A failed replacement must not retain a previous text
                        # revision indefinitely merely because indexing is full.
                        if saved is not None:
                            await self.index.remove_source(owner, document.source_id)
                            scan.generation += 1
                scan.cursors[kind] = cursor
                if cursor is None:
                    scan.done.add(kind)
            if len(scan.done) == len(_KINDS):
                for source in await self.index.list_sources(owner):
                    if source["source_id"] not in scan.seen:
                        await self.index.remove_source(owner, source["source_id"])
                        scan.generation += 1
                scan.completed_at = time.monotonic()

    async def _run(self) -> None:
        while True:
            self._wake.clear()
            more = False
            for owner, scan in list(self._owners.items()):
                if scan.completed_at and time.monotonic() - scan.completed_at >= 30:
                    self._restart_scan(scan)
                if len(scan.done) < len(_KINDS):
                    try:
                        await self._advance(owner, scan)
                    except Exception:  # noqa: BLE001 — isolated local projection failure
                        log.warning("Local search indexing pass failed", exc_info=False)
                        scan.warnings.add("Some sources could not be indexed. Search will retry.")
                        scan.done.update(_KINDS)
                        scan.completed_at = time.monotonic()
                    more |= len(scan.done) < len(_KINDS)
            if more:
                await asyncio.sleep(0.1)
                continue
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=30)
            except TimeoutError:
                pass

    async def _run_knowledge_index(self, ranker: SemanticSearchRanker) -> None:
        """Backfill one ordinary note per owner per pass off the search path."""
        loop = asyncio.get_running_loop()
        while True:
            self._knowledge_wake.clear()
            progressed = False
            for owner, scan in list(self._owners.items()):
                if self._owners.get(owner) is not scan or scan.knowledge_retry_at > loop.time():
                    continue
                try:
                    hint = await self.index.knowledge_to_embed(owner, ranker.profile.identity, after=scan.knowledge_after)
                    if hint is None:
                        scan.knowledge_after = ""
                        scan.knowledge_retry_at = loop.time() + _KNOWLEDGE_RESCAN_SECONDS
                        continue
                    scan.knowledge_after = hint["source_id"]
                    await self._index_knowledge_note(owner, scan, hint, ranker)
                    progressed = True
                except (ContentSearchError, SemanticSearchUnavailableError, sqlite3.Error, OSError):
                    scan.knowledge_retry_at = loop.time() + _KNOWLEDGE_RESCAN_SECONDS
            if progressed:
                await asyncio.sleep(0.1)
                continue
            try:
                await asyncio.wait_for(self._knowledge_wake.wait(), timeout=_KNOWLEDGE_RESCAN_SECONDS)
            except TimeoutError:
                pass

    async def _index_knowledge_note(
        self, owner: str, scan: _OwnerScan, hint: dict, ranker: SemanticSearchRanker,
    ) -> None:
        document = await self.reader.resolve(owner, scan.namespace, hint["source_id"])
        if (
            document is None or document.private_required or not _same_document(document, hint)
            or not self.reader.is_current(document) or self._owners.get(owner) is not scan
        ):
            return

        def authorize() -> bool:
            return self._owners.get(owner) is scan and self.reader.is_current(document)

        passages = _passages(document, None, cover_knowledge=True, expand_report=False)[:SEMANTIC_MAX_PASSAGES]
        windows = [(passage.offset, passage.text) for passage in passages if passage.text.strip()]
        vectors = await ranker.embed_passages(owner, [text for _, text in windows], authorize=authorize)
        async with scan.lock:
            if vectors and authorize():
                await self.index.replace_knowledge_vectors(document, ranker.profile.identity, [
                    (offset, len(text), vector) for (offset, text), vector in zip(windows, vectors, strict=True)
                ])

    async def hydrate(self, owner: str, namespace: str, candidate: dict) -> SearchDocument | None:
        document = await self.reader.resolve(owner, namespace, candidate["source_id"])
        if (
            document is not None
            and _same_document(document, candidate)
            and _valid_excerpt(document, candidate)
        ):
            return document
        scan = self._owners.get(owner)
        if scan is None:
            return None
        # Serialize repairs with canonical-data purge as well as backfill. A
        # read started before purge must never repopulate the cleared cache.
        async with scan.lock:
            if self._owners.get(owner) is not scan:
                return None
            if document is None or not self.reader.is_current(document):
                await self.index.remove_source(owner, candidate["source_id"])
            else:
                await self.index.replace_source(document)
            self._changed(owner)
        return None
