"""Immutable owner-bound working files from one live saved Agent Work or Review step.

Durable content-free intents bridge the application and upload databases. A
retry reconciles the deterministic catalog identity; it never overwrites bytes.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Request
from pydantic import ValidationError

from audrey.agent_code_snapshots import CodeSnapshotRequest, render_code_snapshot
from audrey.agent_dispatch import AgentDispatchStoppedError
from audrey.agent_python_release import publishable_digest
from audrey.agent_tool_authority import require_agent_tool_authority
from audrey.app_state.agents import AgentOutputLimitError, AgentTaskError, _stamp
from audrey.app_state.projects import PROJECT_MAX_FILES
from audrey.app_state.transactions import write_transaction
from audrey.file_rendering import CreateFileRequest, render_file
from audrey.generated_files import GeneratedFileError, _output_ids, _write_new
from audrey.identity import Principal
from audrey.kb.storage_lifecycle import QuotaExceededError
from audrey.processing_policy import ProcessingPolicy, current_processing_policy
from audrey.routes import files as uploads

logger = logging.getLogger(__name__)


async def recover_agent_output_staging_for_startup(app: Any, *, batch_size: int = 100) -> int:
    """Release unregistered crash staging before any Agent worker is started.

    Cataloged outputs are immutable owned files, including the cross-database
    crash case where the application receipt is still pending. Retain those
    files for an authorized retry to adopt. Never run this sweep during work.
    """
    if type(batch_size) is not int or not 1 <= batch_size <= 200:
        raise ValueError("Invalid Agent output recovery batch size.")
    runtime = getattr(app.state, "agent_runtime", None)
    if runtime is not None and getattr(runtime, "_worker", None) is not None:
        raise RuntimeError("Agent output staging recovery requires startup.")
    store = app.state.application_store
    db = app.state.uploads_db
    request = Request({"type": "http", "app": app})
    cursor, cleaned = "", 0

    def batch():
        with store._lock:
            return [dict(row) for row in store._conn.execute(
                "SELECT o.file_id,o.filename,u.storage_namespace AS user FROM app_agent_outputs o "
                "JOIN app_users u ON u.user_id=o.user_id WHERE o.status='reserved' AND o.file_id>? "
                "ORDER BY o.file_id LIMIT ?", (cursor, batch_size),
            ).fetchall()]

    try:
        while rows := await asyncio.to_thread(batch):
            for row in rows:
                file_id = row["file_id"]
                if str(uuid.UUID(file_id)) != file_id or Path(row["filename"]).suffix.lower() not in {
                    ".txt", ".md", ".csv", ".json", ".docx", ".xlsx", ".zip",
                }:
                    raise ValueError("Invalid stored Agent output identity.")
                async with app.state.file_operation_locks.hold(file_id):
                    if await db.get_upload(file_id) is not None:
                        continue
                    source = uploads._source_path(request, row)
                    await asyncio.to_thread(source.unlink, missing_ok=True)
                    await asyncio.to_thread(source.with_name(f"{file_id}.ocr.txt").unlink, missing_ok=True)
                    await db.release_storage_reservation(file_id, user=row["user"])
                    cleaned += 1
            cursor = rows[-1]["file_id"]
    except (OSError, sqlite3.Error, ValueError):
        raise RuntimeError("Agent output staging recovery failed.") from None
    return cleaned


@dataclass(slots=True)
class _Binding:
    app: Any
    principal: Principal
    task: dict
    files: list[dict]
    policy: ProcessingPolicy | None
    active: bool = True


_BINDING: ContextVar[_Binding | None] = ContextVar("audrey_agent_files", default=None)


def agent_files_available(app: Any) -> bool:
    return all(getattr(app.state, name, None) is not None for name in (
        "application_store", "uploads_db", "storage_lifecycle", "file_operation_locks",
    ))


@contextmanager
def agent_file_scope(*, app: Any, principal: Principal, task: dict, files: list[dict]) -> Iterator[None]:
    policy = current_processing_policy()
    if (_BINDING.get() is not None or not isinstance(principal, Principal)
            or task.get("user_id") != principal.user_id or task.get("current_step") not in {"research", "review"}
            or (policy is not None) != task.get("private_required", False)):
        raise AgentDispatchStoppedError("Agent file creation is unavailable.")
    binding = _Binding(app, principal, task, files, policy)
    token = _BINDING.set(binding)
    try:
        yield
    finally:
        binding.active = False
        _BINDING.reset(token)


def agent_file_handler(*, user_id: str | None):
    binding = _BINDING.get()
    if binding is None:
        return None

    def guard():
        if (not binding.active or _BINDING.get() is not binding
                or user_id != binding.principal.storage_namespace
                or current_processing_policy() is not binding.policy):
            raise AgentDispatchStoppedError("The agent attempt has stopped.")

    guard()

    async def create(arguments: dict):
        guard()
        result = await create_agent_file(binding.app, binding.principal, binding.task, arguments, scope_guard=guard)
        guard()
        if binding.task.get("coding_workspace") and result.get("error"):
            # Only internal error categories, never arguments, source, paths or model text.
            logger.info("Coding file creation failed task=%s stage=%s reason=%s",
                        binding.task["id"], binding.task["current_step"], result["error"])
        if not result.get("error") and not any(item["file_id"] == result["file_id"] for item in binding.files):
            binding.files.append({key: result[key] for key in ("file_id", "filename", "download_url", "created_at")})
        return result

    return create


def _lease(task):
    return {"task_id": task["id"], "lease_token": task["lease_token"], "fence": task["fence"]}


def _authority(app, principal, task, scope_guard=None):
    """Synchronous final authority; caller holds the shared application lock."""
    if scope_guard is not None:
        scope_guard()
    record = require_agent_tool_authority(
        app, principal, task, stages={"research", "review"}, unavailable_message="Agent file creation is unavailable.",
    )
    if "coding_permissions" in record and "export" not in record["coding_permissions"]:
        raise AgentDispatchStoppedError("File exports are disabled for this Agent.")
    return record


def _workspace_files_locked(store, record, revision):
    """Only export the current tree of the Project on the authorized lease."""
    project = record["project_context"]
    policy = current_processing_policy()
    if (not record["coding_workspace"] or not project
            or (policy is not None and not {"create_file", "coding_workspace"} <= policy.allowed_tools)):
        raise AgentDispatchStoppedError("The coding workspace is unavailable.")
    snapshot = store.coding_workspaces.snapshot_locked(
        user_id=record["user_id"], project_id=project["project_id"],
    )
    if snapshot["revision"] != revision or not store.agents.actions.matches_base_locked(revision):
        raise GeneratedFileError(
            "workspace_changed", "List and inspect the latest workspace revision before exporting it.",
        )
    if not snapshot["files"]:
        raise GeneratedFileError("workspace_empty", "Save files with coding_workspace apply before exporting a ZIP.")
    return snapshot["files"]


@contextmanager
def guard_release(app, record: dict):
    """Recheck download availability on final commit, even after a worker restart."""
    from audrey.agent_output_reads import _source_digest

    store = app.state.application_store
    db = app.state.uploads_db
    download = next(step for step in record["steps"] if step["id"] == "review")["release_download"]
    namespace = store._conn.execute(
        "SELECT storage_namespace FROM app_users WHERE user_id=?", (record["user_id"],),
    ).fetchone()[0]
    root = Path((app.state.cfg.raw.get("kb") or {}).get("upload_root", "/data/uploads"))
    # complete() already holds the app lock. No model or guest runs here.
    with db._lock:
        available = db._conn.execute(
            "SELECT 1 FROM uploads u WHERE u.file_id=? AND u.user=? AND u.filename=? AND u.status='ready' "
            "AND u.origin='generated' AND u.private_required=? AND NOT EXISTS "
            "(SELECT 1 FROM file_deletions d WHERE d.file_id=u.file_id AND d.user=u.user)",
            (download["file_id"], namespace, record["python_release"], int(record["private_required"])),
        ).fetchone()
        try:
            matches = available and _source_digest(root, namespace, download["file_id"], ".zip")[0] == download["sha256"]
        except (OSError, ValueError):
            matches = False
        if not matches:
            raise AgentDispatchStoppedError("The verified ZIP was removed or changed before completion. Saved source is retained.")
        yield


def _project_link(store, record, file_id, now):
    """Use the caller's application transaction rather than nest BEGIN writes."""
    context = record["project_context"]
    if not context:
        return None, ""
    project_id = context["project_id"]
    duplicate = store._conn.execute(
        "SELECT 1 FROM app_project_files WHERE project_id=? AND file_id=?", (project_id, file_id),
    ).fetchone()
    if duplicate:
        return project_id, ""
    count = store._conn.execute("SELECT COUNT(*) FROM app_project_files WHERE project_id=?", (project_id,)).fetchone()[0]
    if count >= PROJECT_MAX_FILES:
        return None, "File saved in My files; the Project reached its file limit."
    store._conn.execute(
        "INSERT INTO app_project_files(project_id,file_id,added_at,origin) VALUES (?,?,?,'generated')",
        (project_id, file_id, now),
    )
    store._conn.execute("UPDATE app_projects SET updated_at=? WHERE project_id=? AND user_id=?",
                        (now, project_id, record["user_id"]))
    return project_id, ""


async def create_agent_file(app, principal, task, arguments, *, scope_guard=None):
    """Render, reconcile and publish without storing model arguments in receipts."""
    if not agent_files_available(app):
        return {"error": "file_creation_unavailable", "detail": "Agent file storage is unavailable."}
    store = app.state.application_store

    def guard():
        with store._lock:
            return _authority(app, principal, task, scope_guard)

    record = guard()
    private_required = bool(record["private_required"])
    if record.get("require_release_approval") and (
        not isinstance(arguments, dict) or arguments.get("format") != "zip"
    ):
        return {"error": "release_pending", "detail": "Only the requested ZIP may be saved after owner approval."}
    workspace_revision = None
    archive_digest = None
    try:
        if len(json.dumps(arguments, ensure_ascii=False, allow_nan=False).encode()) > 262144:
            raise ValueError
        if isinstance(arguments, dict) and arguments.get("format") == "zip":
            if record["coding_workspace"]:
                workspace_revision = arguments.get("workspace_revision")
                if (set(arguments) != {"filename", "format", "workspace_revision"}
                        or type(workspace_revision) is not int or not 0 <= workspace_revision < 2**63):
                    raise ValueError
                with store._lock:
                    files = _workspace_files_locked(store, _authority(app, principal, task, scope_guard), workspace_revision)
                if filename := record.get("python_release"):
                    archive_digest = publishable_digest(record, workspace_revision)
                    if task["current_step"] != "review" or arguments["filename"] != filename or not archive_digest:
                        raise GeneratedFileError(
                            "release_pending",
                            "Audrey publishes the selected ZIP automatically after Review and passing checks.",
                        )
                body = CodeSnapshotRequest.from_workspace(files, filename=arguments["filename"])
            else:
                body = CodeSnapshotRequest.model_validate(arguments)
        else:
            body = CreateFileRequest.model_validate(arguments)
    except AgentTaskError:
        raise AgentDispatchStoppedError("The coding workspace is unavailable.") from None
    except GeneratedFileError as exc:
        return {"error": exc.code, "detail": exc.detail}
    except (ValidationError, TypeError, ValueError, RecursionError):
        if record["coding_workspace"]:
            return {"error": "arguments_invalid", "detail": (
                "For a ZIP use only format=zip, a .zip filename and the integer workspace_revision from "
                "coding_workspace list or the latest edit. Omit files and content. For other formats use the matching "
                "filename and content, data, rows or sheets. Keep total input under 256 KiB."
            )}
        return {"error": "arguments_invalid", "detail": (
            "Use a safe filename matching format (txt, md, csv, json, docx, xlsx or zip) "
            "and only its content, data, rows, sheets or files field. ZIP snapshots require unique "
            "relative source or text paths. Keep total input under 256 KiB."
        )}
    identities = _output_ids(principal, "agent:" + task["id"], private_required, body)
    file_id = identities[-1]
    identity = hashlib.sha256(json.dumps(
        [file_id, body.model_dump(mode="json", exclude_none=True)], ensure_ascii=False, sort_keys=True,
    ).encode()).hexdigest()
    request = Request({"type": "http", "app": app})
    db = uploads._get_uploads_db(request)
    storage = uploads._get_storage_lifecycle(request)
    reservation = None
    paths: list[Path] = []
    pending = store.agents.pending_workspace_zip(record) if workspace_revision is not None else None
    try:
        await store.agents.reserve_output(**_lease(task), file_id=file_id, filename=body.filename,
                                         identity_sha256=identity, stage=task["current_step"])
        guard()
        async with app.state.file_operation_locks.hold(file_id):
            deleted = await db.file_deletion_ids(principal.storage_namespace)
            guard()
            existing = await db.get_upload(file_id)
            guard()
            if file_id in deleted or (existing is None and any(old in deleted for old in identities[:-1])):
                raise GeneratedFileError("generated_file_deleted", "This output was deleted. Choose a new filename to create it again.")
            created = existing is None
            if existing is not None:
                if (existing["user"] != principal.storage_namespace or existing.get("origin") != "generated"
                        or bool(existing["private_required"]) != private_required or existing["filename"] != body.filename):
                    raise GeneratedFileError("file_creation_unavailable", "The output could not be saved.")
                if not await asyncio.to_thread(uploads._source_path(request, existing).is_file):
                    raise GeneratedFileError("generated_file_missing", "The saved file is unavailable. Choose a new filename to create a new copy.")
                guard()
                rendered = None
            else:
                if isinstance(body, CodeSnapshotRequest):
                    rendered = await asyncio.to_thread(render_code_snapshot, body)
                else:
                    rendered = await asyncio.to_thread(render_file, body)
                guard()
                now, expired = uploads._reservation_window(request)
                reservation = await storage.reserve_single_upload(
                    reservation_id=file_id, user=principal.storage_namespace, bytes_=len(rendered.data),
                    max_user_bytes=uploads._max_user_bytes(request), now=now, expired_before=expired,
                    private_required=private_required,
                )
                guard()
                source = uploads._source_path(request, {
                    "user": principal.storage_namespace, "file_id": file_id, "filename": body.filename,
                })
                paths = [source, source.with_name(f"{file_id}.ocr.txt")]
                for path in paths:
                    await asyncio.to_thread(path.unlink, missing_ok=True)
                    guard()
                await uploads._settle_private_persistence(asyncio.to_thread(_write_new, paths[0], rendered.data))
                guard()
                await uploads._settle_private_persistence(asyncio.to_thread(_write_new, paths[1], rendered.text.encode("utf-8")))
                guard()

            if archive_digest:
                # Check staged bytes as well as reused immutable outputs before
                # publication. The final transaction rechecks the physical file.
                from audrey.agent_output_reads import _physical_pin, _source_digest

                root = Path((app.state.cfg.raw.get("kb") or {}).get("upload_root", "/data/uploads"))
                source_args = (root, principal.storage_namespace, file_id, ".zip")
                actual, pin = await asyncio.to_thread(_source_digest, *source_args)
                if actual != archive_digest:
                    raise GeneratedFileError("output_changed", "The ZIP differs from the tested source.")

            def publish():
                # Global lock order is application -> uploads. There is no
                # await between the final lease fence, publication and receipt.
                inputs = store.agents._file_input_service
                with (store._lock, db._lock, write_transaction(store._conn), db._transaction_locked(),
                      inputs.catalog_lock_already_held() if inputs else nullcontext()):
                    record = _authority(app, principal, task, scope_guard)
                    if workspace_revision is not None:
                        # A different Agent can edit this Project while the archive is staged.
                        _workspace_files_locked(store, record, workspace_revision)
                        if archive_digest and _physical_pin(*source_args) != pin:
                            raise GeneratedFileError("output_changed", "The verified ZIP changed during publication.")
                        # The replacement has a different content ID. Its own
                        # tombstone check cannot detect deletion of the original.
                        if pending and pending["filename"] == body.filename:
                            if not db._conn.execute(
                                "SELECT 1 FROM uploads u WHERE u.file_id=? AND u.user=? AND u.filename=? "
                                "AND u.status='ready' AND u.origin='generated' AND u.private_required=? "
                                "AND NOT EXISTS (SELECT 1 FROM file_deletions d "
                                "WHERE d.file_id=u.file_id AND d.user=u.user)",
                                (pending["file_id"], principal.storage_namespace, body.filename, int(private_required)),
                            ).fetchone():
                                raise GeneratedFileError(
                                    "generated_file_deleted", "The previous ZIP is unavailable. Choose a new filename.",
                                )
                    receipt = store._conn.execute(
                        "SELECT * FROM app_agent_outputs WHERE file_id=? AND task_id=? AND user_id=?",
                        (file_id, task["id"], principal.user_id),
                    ).fetchone()
                    if receipt is None or receipt["identity_sha256"] != identity:
                        raise AgentDispatchStoppedError("The agent output intent changed.")
                    for candidate in identities if existing is None else [file_id]:
                        if db._conn.execute(
                            "SELECT 1 FROM file_deletions WHERE file_id=? AND user=?",
                            (candidate, principal.storage_namespace),
                        ).fetchone():
                            raise GeneratedFileError("generated_file_deleted", "This output was deleted. Choose a new filename to create it again.")
                    now = _stamp(store.agents._clock())
                    if rendered is not None:
                        decision = db._commit_reserved_upload_locked(
                            reservation.reservation_id, reservation.kind, principal.storage_namespace,
                            file_id, body.filename, rendered.mime_type, len(rendered.data), "text", "", 0,
                            now, "ready", uploads._max_user_bytes(request), "", "generated",
                        )
                        storage._require(decision)
                    catalog = db._conn.execute(
                        "SELECT user,origin,private_required,status FROM uploads WHERE file_id=?", (file_id,),
                    ).fetchone()
                    if (catalog is None or catalog["user"] != principal.storage_namespace
                            or catalog["origin"] != "generated" or catalog["status"] != "ready"
                            or bool(catalog["private_required"]) != private_required):
                        raise GeneratedFileError("generated_file_missing", "The saved file is unavailable. Choose a new filename to create a new copy.")
                    linked, notice = _project_link(store, record, file_id, now)
                    if receipt["status"] != "ready":
                        store._conn.execute("UPDATE app_agent_outputs SET status='ready',committed_at=? WHERE file_id=?", (now, file_id))
                    store.agents.record_output(
                        record, file_id=file_id, stage=task["current_step"], workspace_revision=workspace_revision,
                        archive_sha256=archive_digest,
                    )
                    return {"file_id": file_id, "filename": body.filename,
                            "download_url": f"/api/files/{file_id}/download", "created_at": receipt["created_at"],
                            "created": created, "project_id": linked, "notice": notice, "origin": "generated",
                            "persistence": "Saved in My files. This is a generated working output, not independent evidence."}

            result = await uploads._settle_private_persistence(asyncio.to_thread(publish))
            guard()
            if workspace_revision is not None:
                result.update(workspace_revision=workspace_revision, file_count=len(body.files))
            return result
    except AgentOutputLimitError as exc:
        return {"error": "generated_file_limit", "detail": str(exc)}
    except AgentTaskError:
        raise AgentDispatchStoppedError("Agent access, inputs or execution limits changed.") from None
    except QuotaExceededError:
        return {"error": "file_quota_exceeded", "detail": "Your file storage is full. Delete unneeded files before creating another."}
    except GeneratedFileError as exc:
        return {"error": exc.code, "detail": exc.detail}
    except (ValueError, OSError):
        return {"error": "file_creation_unavailable", "detail": "The file could not be saved. No previous file was replaced."}
    finally:
        async with app.state.file_operation_locks.hold(file_id):
            if reservation is not None:
                await storage.release(reservation)
            if paths and await db.get_upload(file_id) is None:
                for path in paths:
                    await asyncio.to_thread(path.unlink, missing_ok=True)
