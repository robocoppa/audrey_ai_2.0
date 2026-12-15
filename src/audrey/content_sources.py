"""Canonical, owner-scoped local sources for the rebuildable search projection.

No model, remote retrieval, embedding, or ordinary memory/history write occurs
here. File I/O is bounded and runs off-loop; authority is checked after it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import stat
import threading
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import anyio

from audrey.app_state.history_import import ARCHIVE_IMPORT_SOURCE, normalize_archive_timestamp
from audrey.app_state.titles import fallback_conversation_title
from audrey.canonical_db_sources import database_source_rows
from audrey.canonical_db_sources import source_digest as _digest
from audrey.content_search import MAX_SOURCE_CHARS, PdfPageSpan, SearchDocument
from audrey.kb.extract import EmptyExtractionError, extract_text, ocr_text_path
from audrey.kb.user_store import sanitize_user
from audrey.media.ocr import MAX_OCR_PAGE_MAP_BYTES, OCR_PAGE_MAP_SUFFIX, read_ocr_page_spans
from audrey.media.transcript import MAX_TIMING_BYTES, TIMING_SUFFIX, transcript_spans
from audrey.pdf_previews import MAX_SOURCE_BYTES as MAX_PDF_PREVIEW_BYTES

MAX_FILE_BYTES = 8 * 1024 * 1024
_ARTIFACTS = {"transcript": "transcript.txt", "visual": "frames.txt", "summary": "summary.txt"}
_OWNER_SQL = (
    "SELECT 1 FROM app_users u WHERE u.user_id=? AND u.storage_namespace=? "
    "AND u.status='active' AND NOT EXISTS "
    "(SELECT 1 FROM account_deletion_requests d WHERE d.user_id=u.user_id)"
)


class _UnavailableSourceError(ValueError):
    pass


class _SourceSizeLimitError(_UnavailableSourceError):
    pass


@dataclass(frozen=True)
class SearchCoverageIssue:
    """Content-free coverage metadata, scoped to the same filters as results."""

    source_id: str
    kind: Literal["message", "file", "agent"]
    reason: Literal["size_limit", "text_unavailable"]
    updated_at: str
    project_ids: tuple[str, ...] = ()
    archived: bool = False


def _identifier(value: str) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= 200
        and not any(char in value for char in ("/", "\\", "\x00", ":"))
        and value not in {".", ".."}
    )


def _presence_pin(path: Path) -> tuple[int, int, int, int] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _pin(path: Path) -> tuple[int, int, int, int]:
    result = _presence_pin(path)
    if result is None:
        raise _UnavailableSourceError
    if result[2] > MAX_FILE_BYTES:
        raise _SourceSizeLimitError
    return result


def _validate_archive(path: Path) -> None:
    """Refuse small Office inputs that expand beyond the local read budget."""
    if path.suffix.lower() not in {".docx", ".xlsx"}:
        return
    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if len(members) > 2000 or sum(member.file_size for member in members) > MAX_FILE_BYTES:
                raise _SourceSizeLimitError
    except zipfile.BadZipFile:
        raise _UnavailableSourceError from None


def _extract_search_text(path: Path) -> tuple[str, tuple[PdfPageSpan, ...]]:
    """Keep PDF text unchanged while retaining physical page ranges."""
    _validate_archive(path)
    if path.suffix.lower() != ".pdf":
        return extract_text(path), ()
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
        if not 0 < len(reader.pages) <= 2000:
            raise _SourceSizeLimitError
        parts, spans, characters, expanded = [], [], 0, 0
        for number, page in enumerate(reader.pages, start=1):
            contents = page.get_contents()
            if contents is not None:
                expanded += len(contents.get_data())
                if expanded > MAX_FILE_BYTES:
                    raise _SourceSizeLimitError
            text = page.extract_text() or ""
            characters += len(text) + 2
            if characters > MAX_SOURCE_CHARS:
                raise _SourceSizeLimitError
            if text.strip():
                start = spans[-1].end + 2 if spans else 0
                spans.append(PdfPageSpan(number, start, start + len(text)))
                parts.append(text)
        return "\n\n".join(parts), tuple(spans)
    except _SourceSizeLimitError:
        raise
    except Exception:  # noqa: BLE001 - untrusted PDF parser failures are content-free refusals
        # Parsers must not return a partial extraction or expose input details.
        raise _UnavailableSourceError from None


def _read_text(path: Path, expected: tuple[int, int, int, int], limit: int = MAX_FILE_BYTES) -> str:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != expected:
            raise _UnavailableSourceError
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise _SourceSizeLimitError
    return data.decode("utf-8")


class ContentSourceReader:
    """Enumerate canonical pages and resolve exact, live source identities."""

    def __init__(self, app_store, uploads_db, upload_root: str | Path) -> None:
        self.store = app_store
        self.uploads = uploads_db
        self.root = Path(upload_root)
        self._limiter: anyio.CapacityLimiter | None = None
        self._proofs: OrderedDict[tuple, tuple] = OrderedDict()
        self._proof_lock = threading.RLock()

    def _remember(self, document: SearchDocument, namespace: str, proof: tuple) -> SearchDocument:
        key = (document.owner_id, document.source_id, document.revision)
        with self._proof_lock:
            self._proofs[key] = (namespace, proof)
            self._proofs.move_to_end(key)
            while len(self._proofs) > 4096:
                self._proofs.popitem(last=False)
        return document

    def is_current(self, document: SearchDocument) -> bool:
        """Final synchronous fence; never parse text or await another source."""
        with self._proof_lock:
            saved = self._proofs.get((document.owner_id, document.source_id, document.revision))
        if saved is None:
            return False
        namespace, proof = saved
        kind, expected = proof[:2]
        if kind == "knowledge":
            entry, project_updated_at, private_required, resolution = expected
            with self.store._lock:
                try:
                    current = self.store.knowledge.get_sync(user_id=document.owner_id,
                        project_id=document.project_id, entry_id=entry["id"])
                except ValueError:
                    return False
                project = self.store._conn.execute(
                    "SELECT updated_at,private_required FROM app_projects WHERE user_id=? AND project_id=?",
                    (document.owner_id, document.project_id),
                ).fetchone()
                if (not self._owner(document.owner_id, namespace) or project is None
                        or project["updated_at"] != project_updated_at
                        or bool(project["private_required"]) != private_required or current != entry):
                    return False
            # Explicit user notes and report-linked proposals remain readable
            # with a missing-source label; only current references ground chat.
            return resolution.stale or self._knowledge_resolver.is_current(resolution)
        if kind == "file":
            file_id, projects, pins = proof[2:]
            if self._file_context(document.owner_id, namespace, file_id) != projects:
                return False
            rows = self.uploads._search_rows_sync(namespace, "", 1, file_id)
            if not rows or rows[0] != expected or not self._pins_current(pins):
                return False
            with self.store._lock:
                return self._owner(document.owner_id, namespace)
        with self.store._lock:
            if not self._owner(document.owner_id, namespace):
                return False
            rows = database_source_rows(
                self.store._conn, owner_id=document.owner_id, kind=kind,
                source_id=expected["message_id" if kind == "message" else "task_id"],
                include_text=False,
            )
            return bool(rows and rows[0] == expected)

    async def _disk(self, function, *args):
        if self._limiter is None:
            self._limiter = anyio.CapacityLimiter(2)
        task = asyncio.create_task(anyio.to_thread.run_sync(function, *args, limiter=self._limiter))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # Keep slots/SQLite alive until an already-started worker settles.
            try:
                await task
            finally:
                raise

    def _owner(self, owner_id: str, namespace: str) -> bool:
        return self.store._conn.execute(_OWNER_SQL, (owner_id, namespace)).fetchone() is not None

    async def archive_chat_ids(
        self, owner_id: str, namespace: str, conversation_ids: list[str],
    ) -> list[str]:
        """Include both archive and native IDs for eligible conversations."""
        return await anyio.to_thread.run_sync(
            self._archive_chat_ids, owner_id, namespace, conversation_ids,
        )

    def _archive_chat_ids(self, owner_id: str, namespace: str, conversation_ids: list[str]) -> list[str]:
        with self.store._lock:
            if not self._owner(owner_id, namespace):
                return []
            rows = self.store._conn.execute(
                """
                SELECT c.conversation_id, i.source_conversation_id
                FROM json_each(?) AS scoped JOIN app_conversations c ON c.conversation_id=scoped.value
                LEFT JOIN app_history_import_conversations i
                  ON i.conversation_id=c.conversation_id AND i.user_id=c.user_id AND i.source=?
                WHERE c.user_id=? AND c.private_required=0
                """,
                (json.dumps(conversation_ids), ARCHIVE_IMPORT_SOURCE, owner_id),
            ).fetchall()
            return list(dict.fromkeys(value for row in rows for value in row if value))

    async def resolve_archive_chat(
        self, owner_id: str, namespace: str, conversation_id: str, created_at: str,
        message_ids: tuple[str, str],
    ) -> tuple[SearchDocument, SearchDocument] | None:
        """Prove an archive identity against the current saved turn."""
        return await anyio.to_thread.run_sync(
            self._archive_chat, owner_id, namespace, conversation_id, created_at, message_ids,
        )

    def _archive_chat(
        self, owner_id: str, namespace: str, conversation_id: str, created_at: str,
        message_ids: tuple[str, str],
    ) -> tuple[SearchDocument, SearchDocument] | None:
        with self.store._lock:
            if not self._owner(owner_id, namespace):
                return None
            receipts = self.store._conn.execute(
                """
                SELECT p.projection_id, p.user_message_id, p.assistant_message_id
                FROM app_runs r JOIN app_chat_projections p
                  ON p.projection_id='native:' || r.run_id
                 AND p.user_id=r.user_id AND p.conversation_id=r.conversation_id
                JOIN app_conversations c ON c.conversation_id=r.conversation_id AND c.user_id=r.user_id
                WHERE r.user_id=? AND r.conversation_id=? AND r.started_at=?
                  AND r.status!='running' AND r.private_required=0 AND c.private_required=0
                  AND p.created_at=r.started_at
                ORDER BY r.run_id LIMIT 8
                """,
                (owner_id, conversation_id, created_at),
            ).fetchall()
            for receipt in receipts:
                # Same delivery ID format as the archive writer's derive_message_id.
                expected = tuple(
                    hashlib.sha256(f"{namespace}|{conversation_id}|{role}|archive|{receipt['projection_id']}".encode()).hexdigest()[:32]
                    for role in ("user", "assistant")
                )
                if expected != message_ids:
                    continue
                return self._archive_message_pair(
                    owner_id, namespace, conversation_id,
                    (receipt["user_message_id"], receipt["assistant_message_id"]),
                )
            return self._imported_archive_chat(owner_id, namespace, conversation_id, created_at, message_ids)

    def _imported_archive_chat(
        self, owner_id: str, namespace: str, conversation_id: str, created_at: str,
        message_ids: tuple[str, str],
    ) -> tuple[SearchDocument, SearchDocument] | None:
        try:
            stamp = normalize_archive_timestamp(created_at)
        except (ValueError, OverflowError):
            return None
        # Import records survive deletion of the conversation. Require live
        # messages in the mapped ordinary conversation before reading any text.
        rows = self.store._conn.execute(
            """
            SELECT c.conversation_id, m.message_id, m.sequence_no
            FROM app_history_import_conversations i
            JOIN app_conversations c ON c.conversation_id=i.conversation_id AND c.user_id=i.user_id
            JOIN app_history_import_messages a
              ON a.user_id=i.user_id AND a.source=i.source AND a.source_conversation_id=i.source_conversation_id
            JOIN app_messages m
              ON m.message_id=a.message_id AND m.user_id=c.user_id AND m.conversation_id=c.conversation_id
             AND m.role=a.role AND m.created_at=a.source_created_at AND m.run_id IS NULL
            WHERE i.user_id=? AND i.source=? AND i.source_conversation_id=? AND c.private_required=0
              AND a.source_created_at=?
              AND ((a.source_message_id=? AND a.role='user') OR (a.source_message_id=? AND a.role='assistant'))
            ORDER BY a.role DESC
            """,
            (owner_id, ARCHIVE_IMPORT_SOURCE, conversation_id, stamp, *message_ids),
        ).fetchall()
        if len(rows) != 2 or rows[0]["sequence_no"] >= rows[1]["sequence_no"]:
            return None
        return self._archive_message_pair(
            owner_id, namespace, rows[0]["conversation_id"], (rows[0]["message_id"], rows[1]["message_id"]),
        )

    def _archive_message_pair(
        self, owner_id: str, namespace: str, conversation_id: str, message_ids: tuple[str | None, str | None],
    ) -> tuple[SearchDocument, SearchDocument] | None:
        documents = []
        for role, native_id in zip(("user", "assistant"), message_ids, strict=True):
            if native_id is None:
                return None
            rows = database_source_rows(self.store._conn, owner_id=owner_id, kind="message", source_id=native_id)
            if not rows or rows[0]["role"] != role or rows[0]["conversation_id"] != conversation_id:
                return None
            document = self._document(owner_id, namespace, "message", rows[0])
            if document is None:
                return None
            documents.append(document)
        return documents[0], documents[1]

    def _rows(
        self,
        owner_id: str,
        namespace: str,
        kind: str,
        after: str,
        limit: int,
        source_id: str | None = None,
    ) -> list[dict]:
        with self.store._lock:
            if not self._owner(owner_id, namespace):
                return []
            return database_source_rows(
                self.store._conn, owner_id=owner_id, kind=kind, after=after,
                limit=limit, source_id=source_id,
            )

    def _document(
        self, owner_id: str, namespace: str, kind: str, row: dict
    ) -> SearchDocument | None:
        if kind == "message":
            text = row["content"]
            if text is None or not text.strip():
                return None
            document = SearchDocument(
                owner_id=owner_id,
                source_id=f"message:{row['message_id']}",
                kind=kind,
                revision=_digest(row),
                title=row["title"] or "Untitled conversation",
                text=text,
                updated_at=row["updated_at"],
                project_id=row["project_id"],
                archived=bool(row["archived_at"]),
                private_required=bool(row["private_required"]),
                target={
                    "kind": kind,
                    "conversation_id": row["conversation_id"],
                    "message_id": row["message_id"],
                    "sequence": row["sequence_no"],
                },
            )
            return self._remember(
                document,
                namespace,
                (kind, {key: value for key, value in row.items() if key != "content"}),
            )
        if row["result"] is None:
            return None
        document = SearchDocument(
            owner_id=owner_id,
            source_id=f"agent:{row['task_id']}:report",
            kind=kind,
            revision=_digest(row),
            title=row["title"] or fallback_conversation_title(row["objective"]),
            text=row["result"],
            updated_at=row["updated_at"],
            project_id=row["project_id"],
            private_required=bool(row.get("private_required")),
            target={"kind": kind, "task_id": row["task_id"], "origin": "generated"},
        )
        return self._remember(
            document,
            namespace,
            (kind, {key: value for key, value in row.items() if key != "result"}),
        )

    def _file_context(self, owner_id: str, namespace: str, file_id: str) -> list[str] | None:
        with self.store._lock:
            if not self._owner(owner_id, namespace):
                return None
            rows = self.store._conn.execute(
                "SELECT p.project_id FROM app_projects p JOIN app_project_files f "
                "ON f.project_id=p.project_id WHERE p.user_id=? AND f.file_id=? "
                "ORDER BY p.project_id LIMIT 201",
                (owner_id, file_id),
            ).fetchall()
        if len(rows) > 200:
            return None
        return [row[0] for row in rows]

    def _file_source_path(self, namespace: str, row: dict) -> Path:
        """Locate the retained original without opening it or selecting an artifact."""
        file_id = row["file_id"]
        if not _identifier(file_id):
            raise _UnavailableSourceError
        directory = self.root / sanitize_user(namespace)
        if directory.is_symlink():
            raise _UnavailableSourceError
        return directory / f"{file_id}{Path(row['filename']).suffix.lower()}"

    def _file_paths(self, namespace: str, row: dict, artifact: str):
        """Choose canonical saved-text paths without opening source bodies."""
        source = self._file_source_path(namespace, row)
        if artifact == "text":
            cached = ocr_text_path(source)
            if row["origin"] == "generated":
                paths = (source, cached)
                text_path = cached
            elif cached.exists():
                paths = (cached,)
                text_path = cached
            elif row["private_required"] or row["kind"] == "image":
                # Private indexing only reads the verified upload's saved text.
                raise _UnavailableSourceError
            else:
                paths = (source,)
                text_path = None
        else:
            if artifact not in _ARTIFACTS:
                raise _UnavailableSourceError
            paths = (source.parent / f"{row['file_id']}.{_ARTIFACTS[artifact]}",)
            text_path = paths[0]
        return source, paths, text_path

    @staticmethod
    def _file_path_pins(source, paths):
        pins = tuple((path, _pin(path)) for path in paths)
        if source not in paths:
            pins += ((source, _presence_pin(source)),)
        return pins

    def file_proof_metadata(self, namespace: str, row: dict, artifact: str) -> list:
        """Reconstruct bounded relative path/stat proof without parsing a file."""
        source, paths, _text_path = self._file_paths(namespace, row, artifact)
        return [[path.name, list(pin) if pin is not None else None]
                for path, pin in self._file_path_pins(source, paths)]

    def _read_file(self, namespace: str, row: dict, artifact: str):
        source, paths, text_path = self._file_paths(namespace, row, artifact)
        pins = self._file_path_pins(source, paths)
        if text_path is not None:
            text, pages = _read_text(text_path, dict(pins)[text_path]), ()
        else:
            text, pages = _extract_search_text(source)
        if not text.strip():
            raise _UnavailableSourceError
        if len(text) > MAX_SOURCE_CHARS:
            raise _SourceSizeLimitError
        if not self._pins_current(pins):
            raise _UnavailableSourceError
        return text, pins, pages

    def _read_file_for_search(self, namespace: str, row: dict, artifact: str):
        text, pins, pages = self._read_file(namespace, row, artifact)
        times = ()
        if artifact == "transcript" and not row["source_freed_at"] and pins[-1][1] is not None:
            original, _ = pins[-1]
            timing_path = original.with_name(row["file_id"] + TIMING_SUFFIX)
            try:
                timing_pin = _presence_pin(timing_path)
                if timing_pin is not None and timing_pin[2] <= MAX_TIMING_BYTES:
                    # Keep the original pin last so retention checks still use it.
                    pins = (*pins[:-1], (timing_path, timing_pin), pins[-1])
                    times = transcript_spans(text, _read_text(timing_path, timing_pin, MAX_TIMING_BYTES))
            except (OSError, UnicodeError, _UnavailableSourceError):
                # The canonical plain transcript remains usable.
                pass
        elif (
            artifact == "text" and row["mime"] == "application/pdf" and row["origin"] == "upload"
            and not row["private_required"] and not row["source_freed_at"]
            and len(pins) == 2 and pins[-1][1] is not None and 0 < pins[-1][1][2] <= MAX_PDF_PREVIEW_BYTES
        ):
            original, original_pin = pins[-1]
            map_path = original.with_suffix(OCR_PAGE_MAP_SUFFIX)
            try:
                map_pin = _presence_pin(map_path)
                if map_pin is not None and map_pin[2] <= MAX_OCR_PAGE_MAP_BYTES:
                    spans = read_ocr_page_spans(
                        text, _read_text(map_path, map_pin, MAX_OCR_PAGE_MAP_BYTES),
                        original_pin[1:], pins[0][1][1:],
                    )
                    if spans:
                        pins = (pins[0], (map_path, map_pin), pins[-1])
                        pages = tuple(PdfPageSpan(*span) for span in spans)
            except (OSError, UnicodeError, _UnavailableSourceError):
                # Regular OCR remains searchable if the optional map is unavailable.
                pass
        return text, pins, pages, times

    @staticmethod
    def _pins_current(pins) -> bool:
        try:
            return all(_presence_pin(path) == pin for path, pin in pins)
        except (OSError, _UnavailableSourceError):
            return False

    async def _file_document(
        self,
        owner_id: str,
        namespace: str,
        row: dict,
        artifact: str,
        failures: list[str] | None = None,
    ) -> SearchDocument | None:
        if row["status"] != "ready":
            return None
        expected = (
            ("text", "summary")
            if row["kind"] in {"text", "image"} or row["origin"] == "generated"
            else (
                ("transcript", "summary")
                if row["kind"] == "audio"
                else ("transcript", "visual", "summary")
                if row["kind"] == "video"
                else ()
            )
        )
        if artifact not in expected:
            return None
        projects = await self._disk(self._file_context, owner_id, namespace, row["file_id"])
        if projects is None:
            return None
        try:
            text, pins, pages, times = await self._disk(self._read_file_for_search, namespace, row, artifact)
            fresh = await self.uploads.get_owned_search_row(user=namespace, file_id=row["file_id"])
            if fresh != row or not await self._disk(self._pins_current, pins):
                return None
            if projects != await self._disk(
                self._file_context, owner_id, namespace, row["file_id"]
            ):
                return None
        except (OSError, UnicodeError, EmptyExtractionError, _UnavailableSourceError) as error:
            if failures is not None:
                failures.append(
                    "size_limit" if isinstance(error, _SourceSizeLimitError) else "text_unavailable"
                )
            return None
        document = SearchDocument(
            owner_id=owner_id,
            source_id=f"file:{row['file_id']}:{artifact}",
            kind="file",
            revision=_digest(
                [row, projects, [list(pin) if pin else None for _, pin in pins], text]
            ),
            title=row["filename"][:1000],
            text=text,
            updated_at=row["completed_at"] or row["uploaded_at"],
            private_required=bool(row["private_required"]),
            availability="text_only"
            if row["source_freed_at"] or pins[-1][1] is None
            else "available",
            pdf_pages=pages if row["mime"] == "application/pdf" and row["origin"] == "upload" else (),
            transcript_times=times,
            target={
                "kind": "file",
                "file_id": row["file_id"],
                "artifact": artifact,
                "origin": "generated" if artifact in {"visual", "summary"} else row["origin"],
                "project_ids": projects,
            },
        )
        return self._remember(document, namespace, ("file", row, row["file_id"], projects, pins))

    async def list_page(
        self,
        owner_id: str,
        storage_namespace: str,
        kind: Literal["message", "file", "agent", "knowledge"],
        after: str | None = None,
        limit: int = 50,
    ) -> tuple[list[SearchDocument], str | None, list[SearchCoverageIssue]]:
        if (
            kind not in {"message", "file", "agent", "knowledge"}
            or type(limit) is not int
            or not 1 <= limit <= 200
        ):
            raise ValueError("Invalid canonical search page.")
        if after is not None and (not isinstance(after, str) or len(after) > 256):
            raise ValueError("Invalid canonical search cursor.")
        warnings = []
        if kind == "knowledge":
            ids = await self._disk(self._knowledge_ids, owner_id, storage_namespace, after or "", limit)
            documents = []
            for entry_id in ids:
                document = await self._knowledge_document(owner_id, storage_namespace, entry_id)
                if document is not None:
                    documents.append(document)
            return documents, ids[-1] if len(ids) == limit else None, []
        if kind != "file":
            rows = await self._disk(
                self._rows, owner_id, storage_namespace, kind, after or "", limit
            )
            documents = []
            for row in rows:
                document = self._document(owner_id, storage_namespace, kind, row)
                if document is not None:
                    documents.append(document)
                elif row.get("content") is None and kind == "message":
                    warnings.append(SearchCoverageIssue(
                        source_id=f"message:{row['message_id']}",
                        kind="message",
                        reason="size_limit",
                        updated_at=row["updated_at"],
                        project_ids=(row["project_id"],) if row["project_id"] else (),
                        archived=bool(row["archived_at"]),
                    ))
                elif kind == "agent" and row["result"] is None:
                    warnings.append(SearchCoverageIssue(
                        source_id=f"agent:{row['task_id']}:report",
                        kind="agent",
                        reason="size_limit",
                        updated_at=row["updated_at"],
                        project_ids=(row["project_id"],) if row["project_id"] else (),
                    ))
            key = "message_id" if kind == "message" else "task_id"
            return documents, rows[-1][key] if len(rows) == limit else None, warnings
        if await self._disk(self._file_context, owner_id, storage_namespace, "") is None:
            return [], None, []
        rows = await self.uploads.list_search_page(
            user=storage_namespace, after_file_id=after or "", limit=limit
        )
        documents = []
        for row in rows:
            # Pending/failed uploads have not produced searchable content yet;
            # they are not failed reads of completed saved content.
            if row["status"] != "ready":
                continue
            artifacts = (
                ("text", "summary")
                if row["kind"] in {"text", "image"} or row["origin"] == "generated"
                else (
                    ("transcript", "summary")
                    if row["kind"] == "audio"
                    else ("transcript", "visual", "summary")
                    if row["kind"] == "video"
                    else ()
                )
            )
            found = []
            failures = []
            for artifact in artifacts:
                document = await self._file_document(
                    owner_id, storage_namespace, row, artifact, failures
                )
                if document is not None:
                    found.append(document)
            documents.extend(found)
            # A missing optional sidecar does not make a readable file partial.
            # An existing oversized artifact does leave a real coverage gap,
            # even when a shorter summary of that file can still be searched.
            if failures and (not found or "size_limit" in failures):
                fresh = await self.uploads.get_owned_search_row(
                    user=storage_namespace, file_id=row["file_id"]
                )
                projects = await self._disk(
                    self._file_context, owner_id, storage_namespace, row["file_id"]
                )
                if fresh == row and projects is not None:
                    warnings.append(SearchCoverageIssue(
                        source_id=f"file:{row['file_id']}",
                        kind="file",
                        reason="size_limit" if "size_limit" in failures else "text_unavailable",
                        updated_at=row["completed_at"] or row["uploaded_at"],
                        project_ids=tuple(projects),
                    ))
        return documents, rows[-1]["file_id"] if len(rows) == limit else None, warnings

    async def resolve(
        self, owner_id: str, storage_namespace: str, source_id: str
    ) -> SearchDocument | None:
        if not isinstance(source_id, str) or len(source_id) > 256:
            return None
        parts = source_id.split(":")
        if len(parts) == 2 and parts[0] == "knowledge" and _identifier(parts[1]):
            return await self._knowledge_document(owner_id, storage_namespace, parts[1])
        if len(parts) == 2 and parts[0] == "message" and _identifier(parts[1]):
            rows = await self._disk(
                self._rows, owner_id, storage_namespace, "message", "", 1, parts[1]
            )
            return self._document(owner_id, storage_namespace, "message", rows[0]) if rows else None
        if (
            len(parts) == 3
            and parts[0] == "agent"
            and parts[2] == "report"
            and _identifier(parts[1])
        ):
            rows = await self._disk(
                self._rows, owner_id, storage_namespace, "agent", "", 1, parts[1]
            )
            return self._document(owner_id, storage_namespace, "agent", rows[0]) if rows else None
        if (
            len(parts) == 3
            and parts[0] == "file"
            and _identifier(parts[1])
            and parts[2] in {"text", *_ARTIFACTS}
        ):
            row = await self.uploads.get_owned_search_row(user=storage_namespace, file_id=parts[1])
            return (
                await self._file_document(owner_id, storage_namespace, row, parts[2])
                if row
                else None
            )
        return None

    def _knowledge_ids(self, owner_id, namespace, after, limit):
        with self.store._lock:
            if not self._owner(owner_id, namespace):
                return []
            return [row[0] for row in self.store._conn.execute(
                "SELECT k.entry_id FROM app_project_knowledge k JOIN app_projects p "
                "ON p.project_id=k.project_id AND p.user_id=k.user_id "
                "WHERE k.user_id=? AND k.approval_state='approved' AND k.entry_id>? "
                "ORDER BY k.entry_id LIMIT ?", (owner_id, after, limit),
            ).fetchall()]

    async def _knowledge_document(self, owner_id, namespace, entry_id):
        from audrey.app_state.knowledge import KnowledgeError
        from audrey.knowledge_sources import KnowledgeSourceResolver

        principal = await self.store.get_principal(user_id=owner_id)
        if principal is None or principal.status != "active" or principal.storage_namespace != namespace:
            return None
        with self.store._lock:
            row = self.store._conn.execute(
                "SELECT project_id FROM app_project_knowledge WHERE user_id=? AND entry_id=?",
                (owner_id, entry_id),
            ).fetchone()
        if row is None:
            return None
        project = await self.store.projects.get(user_id=owner_id, project_id=row[0])
        if project is None:
            return None
        try:
            entry = await self.store.knowledge.get(user_id=owner_id, project_id=project.project_id, entry_id=entry_id)
        except KnowledgeError:
            return None
        if entry["approval_state"] != "approved":
            return None
        if not hasattr(self, "_knowledge_resolver"):
            self._knowledge_resolver = KnowledgeSourceResolver(self.store, self)
        resolution = await self._knowledge_resolver.resolve(principal, project, entry)
        document = SearchDocument(
            owner_id=owner_id, source_id=f"knowledge:{entry_id}", kind="knowledge",
            revision=_digest([entry, project.updated_at, resolution.stale, resolution.warnings]),
            title=f"{project.name}: {entry['kind'].capitalize()}", text=entry["text"],
            updated_at=entry["updated_at"], project_id=project.project_id,
            private_required=project.private_required,
            target={"kind": "knowledge", "project_id": project.project_id, "entry_id": entry_id,
                    "stale": resolution.stale, "source_warnings": list(resolution.warnings)},
        )
        document = self._remember(document, namespace,
            ("knowledge", (entry, project.updated_at, project.private_required, resolution)))
        return document if self.is_current(document) else None
