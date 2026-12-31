"""Resolve Python workspace changes against the same source at trial and commit."""
from __future__ import annotations

from audrey.agent_code_repair import _implementation
from audrey.agent_code_snapshots import CodeSnapshotRequest


def edited_text(text: str | None, new_text: str, *, old_text: str | None = None) -> str:
    """Append or replace a unique literal match, preserving all other bytes."""
    if text is None:
        raise ValueError("The path is missing. Use apply to create it.")
    if old_text is None:
        return text + new_text
    start = text.find(old_text)
    if not old_text or start < 0:
        raise ValueError("No exact match. Read the file and copy old_text including whitespace.")
    # str.count would miss overlapping matches, such as 'aa' in 'aaa'.
    if text.find(old_text, start + 1) >= 0:
        raise ValueError("Multiple matches. Include more surrounding text in old_text.")
    return text[:start] + new_text + text[start + len(old_text):]


def investigation_changes(edit: dict, files: dict[str, str]) -> dict[str, str]:
    """Resolve an ordinary Review edit against the same base at trial and commit.

    The investigator can create missing implementation modules. Changes to
    the tests themselves still require the separate setup repair protocol.
    """
    if edit["action"] == "apply":
        entries = edit["changes"]
        changes = {item["path"]: item["content"] for item in entries}
        if len(changes) != len(entries):
            raise ValueError("Supply each path once.")
    elif edit["action"] in {"append", "replace"}:
        path = edit["path"]
        old = edit["old_text"] if edit["action"] == "replace" else None
        changes = {path: edited_text(files.get(path), edit["new_text"], old_text=old)}
    else:
        raise ValueError("Use apply, append or replace for an implementation repair.")
    changed = {p: value for p, value in changes.items() if value != files.get(p)}
    if not changed:
        raise ValueError("The proposal leaves the source unchanged.")
    if any(not _implementation(p) or not isinstance(v, str) or not v.strip() for p, v in changed.items()):
        raise ValueError("Repair the Python implementation. Keep the tests intact and do not remove files.")
    return changed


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
