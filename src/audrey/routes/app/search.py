"""Authenticated local search over canonically revalidated sources."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import sqlite3
from collections import Counter
from datetime import UTC, date, datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from audrey.auth import require_scope
from audrey.content_search import (
    MAX_SOURCE_CHARS,
    ContentSearchError,
    ContentSearchQueryError,
    SearchDocument,
    _query_terms,
)
from audrey.content_search_semantic import SemanticSearchUnavailableError
from audrey.content_search_service import SOURCE_KINDS, ContentSearchService
from audrey.identity import Principal

router = APIRouter(tags=["application-search"])
_access = require_scope("compat:full")
_cursor_key = secrets.token_bytes(32)


class SearchParameters(BaseModel):
    q: str = Field(min_length=1, max_length=256)
    kind: Literal["all", "message", "file", "agent", "knowledge"] = "all"
    project_id: str | None = Field(default=None, min_length=1, max_length=256)
    archived: Literal["all", "active", "archived"] = "all"
    since: date | None = None
    until: date | None = None
    cursor: str | None = Field(default=None, max_length=512)
    mode: Literal["exact", "semantic"] = "exact"


def _service(request: Request) -> ContentSearchService:
    service = getattr(request.app.state, "content_search", None)
    if service is None:
        raise HTTPException(503, "Local content search is unavailable.")
    return service


def _fingerprint(
    owner: str,
    query: str,
    kind: str,
    project: str | None,
    archived: str,
    since: date | None,
    until: date | None,
    generation: int,
    mode: str,
) -> str:
    return hashlib.sha256(
        json.dumps(
            [
                owner,
                query,
                kind,
                project,
                archived,
                since.isoformat() if since else None,
                until.isoformat() if until else None,
                generation,
                mode,
            ]
        ).encode()
    ).hexdigest()


def _updated_date(value: str) -> date | None:
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return timestamp.replace(tzinfo=timestamp.tzinfo or UTC).astimezone(UTC).date()
    except (ValueError, TypeError):
        return None


def _pdf_location(document: SearchDocument, start: int, end: int) -> dict:
    """Return a page only when the entire evidence range belongs to that page."""
    if document.availability == "available" and start < end:
        for span in document.pdf_pages:
            if span.start <= start < end <= span.end:
                return {"location": {"kind": "pdf_page", "page": span.page, "offset": start}}
    return {}


def _source_location(document: SearchDocument, start: int, end: int) -> dict:
    if document.availability == "available" and start < end:
        for span in document.transcript_times:
            if span.start <= start < end <= span.end:
                return {"location": {"kind": "media_time", "seconds": span.seconds, "offset": start}}
    return _pdf_location(document, start, end)


def _prefer_located_matches(items: list[dict]) -> None:
    """Order matches with a verified locator ahead of their own summaries."""
    earlier_summaries: dict[str, int] = {}
    for index, item in enumerate(items):
        target = item["target"]
        file_id = target.get("file_id")
        if target.get("kind") != "file" or not file_id:
            continue
        if target.get("artifact") == "summary":
            earlier_summaries[file_id] = index
        elif "location" in item and file_id in earlier_summaries:
            summary_index = earlier_summaries.pop(file_id)
            items[summary_index], items[index] = item, items[summary_index]


def _coverage_warnings(scan, kind, project_id, archived, since, until) -> list[str]:
    counts = Counter()
    for issue in scan.coverage.values():
        if kind != "all" and issue.kind != kind:
            continue
        if project_id is not None and project_id not in issue.project_ids:
            continue
        if archived != "all" and issue.archived != (archived == "archived"):
            continue
        if since is not None or until is not None:
            updated = _updated_date(issue.updated_at)
            if (
                updated is None
                or (since is not None and updated < since)
                or (until is not None and updated > until)
            ):
                continue
        counts[(issue.kind, issue.reason)] += 1
    warnings = []
    names = {"message": "saved message", "file": "saved file", "agent": "agent report", "knowledge": "knowledge entry"}
    for (source_kind, reason), count in sorted(counts.items()):
        noun = names[source_kind] + ("s" if count != 1 else "")
        if reason == "size_limit":
            warnings.append(
                f"{count} {noun} {'exceeds' if count == 1 else 'exceed'} the local search size limits."
            )
        else:
            warnings.append(
                f"{count} {noun} {'has' if count == 1 else 'have'} no readable text for search."
            )
    return warnings


def _cursor(offset: int, fingerprint: str) -> str:
    payload = json.dumps([offset, fingerprint], separators=(",", ":")).encode()
    signature = hmac.digest(_cursor_key, payload, "sha256")
    return base64.urlsafe_b64encode(signature + payload).decode().rstrip("=")


def _offset(cursor: str | None, fingerprint: str) -> int:
    if cursor is None:
        return 0
    try:
        raw = base64.b64decode(cursor + "=" * (-len(cursor) % 4), altchars=b"-_", validate=True)
        signature, payload = raw[:32], raw[32:]
        if not hmac.compare_digest(signature, hmac.digest(_cursor_key, payload, "sha256")):
            raise ValueError
        offset, bound = json.loads(payload)
        if bound != fingerprint or type(offset) is not int or not 0 <= offset < 200:
            raise ValueError
        return offset
    except (ValueError, TypeError, json.JSONDecodeError):
        raise HTTPException(422, "Search cursor is invalid. Search again.") from None


@router.get("/search")
async def search_content(
    request: Request,
    response: Response,
    parameters: Annotated[SearchParameters, Query()],
    principal: Principal = Depends(_access),
):
    return await _search(request, response, principal, parameters, allow_private_related=False)


@router.post("/search")
async def search_content_from_body(
    request: Request,
    response: Response,
    parameters: SearchParameters,
    principal: Principal = Depends(_access),
):
    return await _search(request, response, principal, parameters, allow_private_related=True)


async def _search(
    request: Request,
    response: Response,
    principal: Principal,
    parameters: SearchParameters,
    *,
    allow_private_related: bool,
):
    response.headers["Cache-Control"] = "private, no-store"
    service = _service(request)
    q, kind, mode = parameters.q, parameters.kind, parameters.mode
    project_id, archived, cursor = parameters.project_id, parameters.archived, parameters.cursor
    since, until = parameters.since, parameters.until
    try:
        _query_terms(q)
    except ContentSearchQueryError as error:
        raise HTTPException(422, str(error)) from None
    if since is not None and until is not None and since > until:
        raise HTTPException(422, "The start date must be on or before the end date.")
    private_project = False
    if project_id is not None:
        project = await service.store.projects.get(user_id=principal.user_id, project_id=project_id)
        if project is None:
            raise HTTPException(404, "Project not found.")
        private_project = project.private_required

    archive_filter = None if archived == "all" else archived == "archived"

    def matches_filters(document: SearchDocument) -> bool:
        if project_id is not None and project_id not in {
            document.project_id, *document.target.get("project_ids", []),
        }:
            return False
        if archive_filter is not None and document.archived != archive_filter:
            return False
        if since is None and until is None:
            return True
        updated = _updated_date(document.updated_at)
        return updated is not None and (since is None or updated >= since) and (
            until is None or updated <= until
        )

    async with service.requests:
        try:
            scan = await service.prepare(principal.user_id, principal.storage_namespace)
            generation = scan.generation
            fingerprint = _fingerprint(
                principal.user_id, q, kind, project_id, archived, since, until, generation, mode
            )
            offset = _offset(cursor, fingerprint)
            # Project membership is canonical and may be many-to-many for files;
            # apply it after hydration rather than trusting a singular FTS field.
            candidates = await service.index.search(
                principal.user_id,
                q,
                kind=None if kind == "all" else kind,
                archived=archive_filter,
                offset=offset,
                limit=min(50, 200 - offset),
            )
            hydrated = []
            scanned = 0
            stale = False
            for candidate in candidates:
                scanned += 1
                document = await service.hydrate(
                    principal.user_id, principal.storage_namespace, candidate
                )
                if document is None:
                    stale = True
                    continue
                if not matches_filters(document):
                    continue
                hydrated.append((candidate, document))
                if len(hydrated) == 25:
                    break

            semantic_available = None
            semantic_limited = False
            related = []
            if mode == "semantic" and cursor is None:
                try:
                    if private_project and not allow_private_related:
                        raise SemanticSearchUnavailableError("Private related search requires a request body.")
                    related, semantic_limited, semantic_stale = await service.related(
                        principal.user_id, principal.storage_namespace, q, kind=kind,
                        project_id=project_id, archived=archive_filter, since=since, until=until,
                        exclude={candidate["source_id"] for candidate in candidates},
                        matches_filters=matches_filters, private_required=private_project,
                    )
                    stale |= semantic_stale
                    semantic_available = True
                except (SemanticSearchUnavailableError, TimeoutError, ContentSearchError, sqlite3.Error, OSError):
                    semantic_available = False

            # No awaits after this final ownership/deletion/revision fence.
            items = []
            for candidate, document in hydrated:
                if not service.reader.is_current(document):
                    stale = True
                    continue
                location = {}
                if candidate["highlights"]:
                    first = candidate["highlights"][0]
                    location = _source_location(
                        document, candidate["offset"] + first["start"],
                        candidate["offset"] + first["end"],
                    )
                items.append(
                    {
                        key: value
                        for key, value in {
                            **candidate,
                            "id": document.source_id,
                            "revision": str(document.revision),
                            **location,
                        }.items()
                        if key not in {"owner_id", "body_hash", "archived"}
                    }
                )
            _prefer_located_matches(items)
            for passage in related:
                document = passage.document
                if not service.reader.is_current(document):
                    stale = True
                    continue
                excerpt = passage.text
                items.append({
                    "id": document.source_id,
                    "source_id": document.source_id,
                    "revision": str(document.revision),
                    "kind": document.kind,
                    "title": document.title,
                    "updated_at": document.updated_at,
                    "project_id": document.project_id,
                    "target": document.target,
                    "availability": document.availability,
                    "private_required": document.private_required,
                    "excerpt": excerpt,
                    "offset": passage.offset,
                    "highlights": [],
                    "match_kind": "semantic",
                    **_pdf_location(document, passage.offset, passage.offset + len(excerpt)),
                })
            next_offset = offset + scanned
            more = (
                bool(candidates)
                and scanned == len(candidates)
                and len(candidates) == min(50, 200 - offset)
            )
            more |= scanned < len(candidates)
            warnings = sorted(scan.warnings)[:20]
            warnings.extend(_coverage_warnings(scan, kind, project_id, archived, since, until))
            if semantic_limited:
                warnings.append("Related matches cover only some saved sources and passages.")
            changed = stale or generation != scan.generation
            if changed:
                warnings.append(
                    "Some sources changed during search. Search again for fresh matches."
                )
            if next_offset >= 200 and more:
                warnings.append(
                    "Showing the first 200 matching sources. Refine your search for more."
                )
            return {
                "items": items,
                "next_cursor": _cursor(next_offset, fingerprint)
                if more and next_offset < 200 and not changed
                else None,
                "partial": semantic_available is False or bool(warnings) or len(scan.done) < len(SOURCE_KINDS),
                "indexing": len(scan.done) < len(SOURCE_KINDS),
                "warnings": warnings,
                **({"semantic_available": semantic_available} if semantic_available is not None else {}),
            }
        except (ContentSearchError, sqlite3.Error, OSError):
            raise HTTPException(
                503, "Local content search could not finish. Please try again."
            ) from None


@router.get("/search/source")
async def open_search_source(
    request: Request,
    response: Response,
    source_id: str = Query(min_length=1, max_length=256),
    revision: str = Query(min_length=1, max_length=256),
    offset: int = Query(default=0, ge=0, le=MAX_SOURCE_CHARS),
    location_offset: int | None = Query(default=None, ge=0, lt=MAX_SOURCE_CHARS),
    principal: Principal = Depends(_access),
):
    response.headers["Cache-Control"] = "private, no-store"
    service = _service(request)
    async with service.requests:
        try:
            document = await service.reader.resolve(
                principal.user_id,
                principal.storage_namespace,
                source_id,
            )
            current = document is not None and service.reader.is_current(document)
        except (ContentSearchError, sqlite3.Error, OSError):
            raise HTTPException(
                503, "Local source text could not be read. Please try again."
            ) from None
        if document is None:
            raise HTTPException(404, "This source is no longer available. Search again.")
        if str(document.revision) != revision or not current:
            raise HTTPException(409, "This source changed. Search again to open its current text.")
        if offset > len(document.text):
            raise HTTPException(422, "Text offset exceeds the source length.")
        end = min(len(document.text), offset + 4000)
        return {
            "source_id": document.source_id,
            "revision": str(document.revision),
            "kind": document.kind,
            "title": document.title,
            "text": document.text[offset:end],
            "offset": offset,
            "next_offset": end if end < len(document.text) else None,
            "total_chars": len(document.text),
            "target": document.target,
            "availability": document.availability,
            "private_required": document.private_required,
            **(_source_location(document, location_offset, location_offset + 1)
               if location_offset is not None else {}),
        }
