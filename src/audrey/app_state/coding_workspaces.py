"""Project-owned source revisions for saved Coding Agents."""

from __future__ import annotations

import json
import sqlite3

from audrey.agent_code_snapshots import MAX_CODE_SNAPSHOT_FILES, CodeSnapshotRequest, _check_path
from audrey.app_state.agents import (
    AgentTaskAccessError,
    AgentTaskConflictError,
    AgentTaskError,
    AgentTaskLimitError,
)

MAX_CODING_WORKSPACE_REVISIONS = 16
MAX_CODING_WORKSPACE_BASELINES = 4
_MAX_SQLITE_REVISION = 2**63 - 1


class CodingWorkspaceConflictError(AgentTaskConflictError):
    """An edit expected a different head revision."""

    def __init__(self, current_revision: int) -> None:
        super().__init__("The workspace changed. Read the current revision before editing.")
        self.current_revision = current_revision


class CodingWorkspacesRepository:
    """Source data only. Callers hold the application lock and own authority checks."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._conn = connection

    def _require_project_locked(self, user_id: str, project_id: str) -> None:
        row = self._conn.execute(
            "SELECT 1 FROM app_projects p JOIN app_users u ON u.user_id=p.user_id "
            "WHERE p.user_id=? AND p.project_id=? AND u.status='active' "
            "AND NOT EXISTS (SELECT 1 FROM account_deletion_requests d WHERE d.user_id=u.user_id)",
            (user_id, project_id),
        ).fetchone()
        if row is None:
            raise AgentTaskAccessError("The coding workspace is unavailable.")

    @staticmethod
    def _revision(value: int) -> int:
        if type(value) is not int or not 0 <= value <= _MAX_SQLITE_REVISION:
            raise AgentTaskError("Use a valid workspace revision.")
        return value

    def snapshot_locked(self, *, user_id: str, project_id: str, revision: int | None = None) -> dict:
        """Read the current or a retained immutable snapshot for this Project."""
        self._require_project_locked(user_id, project_id)
        if revision is not None:
            self._revision(revision)
        if revision == 0:
            return {"revision": 0, "files": {}}
        row = self._conn.execute(
            "SELECT revision,files_json FROM app_coding_workspace_revisions "
            "WHERE user_id=? AND project_id=? AND (? IS NULL OR revision=?) ORDER BY revision DESC LIMIT 1",
            (user_id, project_id, revision, revision),
        ).fetchone()
        if row is None:
            if revision is not None:
                raise AgentTaskAccessError("The requested workspace revision is unavailable.")
            return {"revision": 0, "files": {}}
        return {"revision": row["revision"], "files": json.loads(row["files_json"])}

    def recovery_snapshot_locked(self, *, user_id: str, task_id: str, expected_revision: int) -> dict:
        """Read a failed or stalled Agent's authority and current Project head in one snapshot."""
        row = self._conn.execute(
            "SELECT t.status,t.error,t.revision AS task_revision,t.private_required,p.project_id,w.revision,w.files_json,"
            "json_extract(t.steps_json,'$[2].release_approval.status') AS approval_status,"
            "EXISTS(SELECT 1 FROM app_agent_input_requests q WHERE q.task_id=t.task_id AND q.user_id=t.user_id "
            "AND q.answer IS NULL AND q.dismissed_at IS NULL) AS waiting_for_input "
            "FROM app_agent_tasks t JOIN app_users u ON u.user_id=t.user_id "
            "JOIN app_agent_project_contexts c ON c.task_id=t.task_id AND c.user_id=t.user_id "
            "JOIN app_projects p ON p.project_id=c.project_id AND p.user_id=t.user_id "
            "AND p.private_required=t.private_required "
            "LEFT JOIN app_coding_workspace_revisions w ON w.project_id=p.project_id AND w.user_id=t.user_id "
            "WHERE t.user_id=? AND t.task_id=? AND t.coding_workspace=1 AND u.status='active' "
            "AND NOT EXISTS (SELECT 1 FROM account_deletion_requests d WHERE d.user_id=u.user_id) "
            "ORDER BY w.revision DESC LIMIT 1", (user_id, task_id),
        ).fetchone()
        if row is None:
            raise AgentTaskAccessError("The coding workspace is unavailable.")
        stalled = row["status"] == "paused" and bool(row["error"].strip())
        if (row["task_revision"] != expected_revision or (row["status"] != "failed" and not stalled)
                or row["approval_status"] == "pending" or row["waiting_for_input"]):
            raise AgentTaskConflictError("Agent task changed. Refresh before trying again.")
        return {"project_id": row["project_id"], "private_required": bool(row["private_required"]),
                "revision": row["revision"] or 0, "files": json.loads(row["files_json"] or "{}")}

    def apply_locked(
        self, *, user_id: str, project_id: str, expected_revision: int, changes: dict[str, str | None],
    ) -> dict:
        """Atomically append a validated source revision. Null values remove paths."""
        if not self._conn.in_transaction:
            raise RuntimeError("Workspace edits require an application write transaction.")
        self._revision(expected_revision)
        current = self.snapshot_locked(user_id=user_id, project_id=project_id)
        if current["revision"] != expected_revision:
            raise CodingWorkspaceConflictError(current["revision"])
        if not isinstance(changes, dict) or not 1 <= len(changes) <= MAX_CODE_SNAPSHOT_FILES:
            raise AgentTaskError("Supply a bounded batch of source changes.")
        files = dict(current["files"])
        try:
            for path, content in changes.items():
                if not isinstance(path, str):
                    raise ValueError("Invalid source path.")
                _check_path(path)
                if content is None:
                    files.pop(path, None)
                else:
                    files[path] = content
            if files:
                request = CodeSnapshotRequest.from_workspace(files)
                files = {member.path: member.content for member in request.files}
        except (TypeError, ValueError):
            raise AgentTaskError("Source changes contain invalid paths, contents, or sizes.") from None
        if files == current["files"]:
            return current
        if expected_revision >= _MAX_SQLITE_REVISION:
            raise AgentTaskLimitError("The workspace revision allowance is exhausted.")
        revision = expected_revision + 1
        self._conn.execute(
            "INSERT INTO app_coding_workspace_revisions(project_id,user_id,revision,files_json) VALUES (?,?,?,?)",
            (project_id, user_id, revision, json.dumps(files, ensure_ascii=False, separators=(",", ":"))),
        )
        if revision > MAX_CODING_WORKSPACE_REVISIONS:
            # Keep the rolling history intact, plus a bounded set of older
            # pre-edit snapshots. The only running Agent for this owner is
            # the current editor. Missing or still-recent pins cost no slots.
            self._conn.execute(
                """
                DELETE FROM app_coding_workspace_revisions
                WHERE project_id=:project AND user_id=:owner AND revision<=:cutoff
                  AND revision NOT IN (
                    SELECT w.revision FROM app_agent_project_contexts c
                    JOIN app_agent_tasks t ON t.task_id=c.task_id AND t.user_id=c.user_id
                    JOIN app_coding_workspace_revisions w ON w.project_id=c.project_id AND w.user_id=c.user_id
                      AND w.revision=json_extract(t.steps_json,'$[1].pre_edit_revision')
                    WHERE c.project_id=:project AND c.user_id=:owner AND t.coding_workspace=1
                      AND w.revision<=:cutoff
                    ORDER BY CASE t.status WHEN 'running' THEN 0 WHEN 'queued' THEN 1 WHEN 'paused' THEN 2 ELSE 3 END,
                             t.updated_at DESC, w.revision DESC
                    LIMIT :pins
                  )
                """,
                {"project": project_id, "owner": user_id, "cutoff": revision - MAX_CODING_WORKSPACE_REVISIONS,
                 "pins": MAX_CODING_WORKSPACE_BASELINES},
            )
        return {"revision": revision, "files": files}
