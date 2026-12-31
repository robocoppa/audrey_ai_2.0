"""Validate a coordinator's multi-file repair before trial and again at commit."""
from __future__ import annotations

from audrey.agent_code_repair import _implementation
from audrey.agent_code_snapshots import CodeSnapshotRequest


def repair_batch_changes(edit: dict, files: dict[str, str] | None = None) -> dict[str, str] | None:
    """Restrict apply to distinct, nonempty implementation changes on the failed head."""
    if (set(edit) != {"action", "expected_revision", "changes"} or edit["action"] != "apply"
            or type(edit["expected_revision"]) is not int or not 1 <= edit["expected_revision"] < 2**63 - 1):
        return None
    try:
        # Reuse the archive's portable path, uniqueness and source size checks.
        batch = CodeSnapshotRequest(format="zip", filename="workspace.zip", files=edit["changes"])
    except (TypeError, ValueError, RecursionError):
        return None
    if len(batch.files) < 2:
        return None
    changes = {}
    for member in batch.files:
        path, content = member.path, member.content
        if not _implementation(path) or not content.strip():
            return None
        if files is not None and (path not in files or files[path].rstrip() == content.rstrip()):
            return None
        changes[path] = content
    return changes
