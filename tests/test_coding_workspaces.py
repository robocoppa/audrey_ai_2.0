"""Owned coding text survives the Agent while revisions remain fenced."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from types import SimpleNamespace

import pytest
from test_agent_store import _control, _create, _lease, _owner, _step
from test_agent_store import state as state

from audrey.agent_code_snapshots import MAX_CODE_SNAPSHOT_FILE_BYTES
from audrey.agent_coding_context import _short_call
from audrey.agent_dispatch import AgentDispatchStoppedError
from audrey.app_state import ApplicationStore
from audrey.app_state import store as store_module
from audrey.app_state.agents import AgentTaskAccessError, AgentTaskConflictError, AgentTaskError
from audrey.app_state.coding_workspaces import (
    MAX_CODING_WORKSPACE_REVISIONS,
    CodingWorkspaceConflictError,
)
from audrey.app_state.migrations import MIGRATIONS
from audrey.app_state.transactions import write_transaction
from audrey.tools.agent_coding_workspace import (
    AGENT_TOOL_RESULT_CHARS,
    CodingWorkspaceRequest,
    _read_file,
    coding_workspace_handler,
    coding_workspace_scope,
    with_coding_workspace,
)
from audrey.tools.discovery import ToolRegistry


def _snapshot(store, *, user_id, project_id, revision=None):
    with store._lock:
        return store.coding_workspaces.snapshot_locked(user_id=user_id, project_id=project_id, revision=revision)


def _edit(store, *, user_id, project_id, expected_revision, changes):
    with store._lock, write_transaction(store._conn):
        return store.coding_workspaces.apply_locked(
            user_id=user_id, project_id=project_id, expected_revision=expected_revision, changes=changes,
        )


async def _coding_task(state, content, *, stage="research", coding_permissions=None):
    app = SimpleNamespace(state=SimpleNamespace(application_store=state.store, cfg=SimpleNamespace(raw={})))
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Source")
    owner = {"user_id": state.owner.user_id, "project_id": project.project_id}
    _edit(state.store, **owner, expected_revision=0, changes={"pkg/data.py": content})
    await _create(state, **owner, coding_workspace=True, coding_permissions=coding_permissions)
    task = await _step(state, await state.store.agents.claim(), "plan")
    if stage == "review":
        task = await _step(state, task, "research")
    await state.store.agents.reserve_operation(**_lease(task), step_id=stage)
    return app, task, owner


def test_incremental_edit_schema_and_action_specific_fields():
    spec = with_coding_workspace(ToolRegistry()).get("coding_workspace")
    properties = spec.parameters["properties"]
    assert set(properties["action"]["enum"]) == {"list", "read", "apply", "replace", "append", "test"}
    assert {"path", "expected_revision", "old_text", "new_text"} <= properties.keys()
    append = {"action": "append", "path": "pkg/data.py", "expected_revision": 1, "new_text": "\n"}
    replace = {**append, "action": "replace", "old_text": "  ", "new_text": ""}
    for valid in (append, replace):
        CodingWorkspaceRequest.model_validate(valid)
        for key in valid:
            with pytest.raises(ValueError):
                CodingWorkspaceRequest.model_validate({k: v for k, v in valid.items() if k != key})
            with pytest.raises(ValueError):
                CodingWorkspaceRequest.model_validate({**valid, key: None})
        for extra in ({"changes": []}, {"offset": 0}, {"revision": 1}, {"find": "x"}, {"expected_revision": True},
                      {"expected_revision": "1"}, {"new_text": 0}, {"project_id": "other"}):
            with pytest.raises(ValueError):
                CodingWorkspaceRequest.model_validate({**valid, **extra})
    for invalid in ({**append, "new_text": ""}, {**append, "old_text": "x"}, {**replace, "old_text": ""},
                    {"action": "list", "new_text": "x"}, {"action": "read", "path": "x.py", "old_text": "x"}):
        with pytest.raises(ValueError):
            CodingWorkspaceRequest.model_validate(invalid)


@pytest.mark.parametrize("stage", ["research", "review"])
async def test_incremental_edits_preserve_large_files_and_track_commits_only(state, stage):
    prefix = "# café\r\n" * 5000
    original = prefix + 'label = "🧭"\r\n'
    app, task, owner = await _coding_task(state, original, stage=stage)
    replace = {"action": "replace", "path": "pkg/data.py", "expected_revision": 1, "old_text": '"🧭"'}
    with coding_workspace_scope(app=app, principal=state.owner, task=task) as workspace:
        edit = coding_workspace_handler(user_id=state.owner.storage_namespace)
        assert await edit({**replace, "new_text": '"🧭"'}) == {"revision": 1, "file_count": 1, "changed": False}
        assert workspace.edited_revision is None
        assert await edit({**replace, "new_text": '"north"'}) == {"revision": 2, "file_count": 1, "changed": True}
        assert workspace.edited_revision == 2
        assert await edit({"action": "append", "path": "pkg/data.py", "expected_revision": 2,
                           "new_text": "# end"}) == {"revision": 3, "file_count": 1, "changed": True}
        assert workspace.edited_revision == 3
        assert await edit({**replace, "expected_revision": 3, "old_text": "label = ", "new_text": ""}) == {
            "revision": 4, "file_count": 1, "changed": True,
        }
        assert workspace.edited_revision == 4
        assert _snapshot(state.store, **owner)["files"] == {"pkg/data.py": prefix + '"north"\r\n# end'}
        assert _snapshot(state.store, **owner, revision=1)["files"] == {"pkg/data.py": original}
    with pytest.raises(AgentDispatchStoppedError):
        await edit({**replace, "expected_revision": 4, "old_text": "# end", "new_text": "expired"})


async def test_apply_reports_each_change_independently_of_earlier_edits(state):
    app, task, owner = await _coding_task(state, "original")
    change = {"action": "apply", "changes": [{"path": "pkg/data.py", "content": "updated"}]}
    with coding_workspace_scope(app=app, principal=state.owner, task=task) as workspace:
        edit = coding_workspace_handler(user_id=state.owner.storage_namespace)
        updated = await edit({**change, "expected_revision": 1})
        repeated = await edit({**change, "expected_revision": 2})
        assert updated == {"revision": 2, "file_count": 1, "changed": True}
        assert repeated == {"revision": 2, "file_count": 1, "changed": False}
        assert workspace.edited_revision == 2
        assert _snapshot(state.store, **owner) == {"revision": 2, "files": {"pkg/data.py": "updated"}}


async def test_incremental_edits_reject_ambiguous_stale_missing_and_oversize_changes(state):
    original = "aaa\n# secret marker\n"
    app, task, owner = await _coding_task(state, original)
    replace = {"action": "replace", "path": "pkg/data.py", "expected_revision": 1,
               "old_text": "aa", "new_text": "x"}
    append = {"action": "append", "path": "pkg/data.py", "expected_revision": 1, "new_text": "x"}
    with coding_workspace_scope(app=app, principal=state.owner, task=task) as workspace:
        with pytest.raises(AgentDispatchStoppedError):
            coding_workspace_handler(user_id=state.other.storage_namespace)
        edit = coding_workspace_handler(user_id=state.owner.storage_namespace)
        for args, detail in (
            (replace, "Multiple matches"), ({**replace, "old_text": "missing"}, "No exact match"),
            ({**replace, "old_text": "a"}, "Multiple matches"),
            ({**replace, "path": "missing.py"}, "path is missing"),
            ({**append, "path": "missing.py"}, "path is missing"),
            ({**append, "new_text": "\x00"}, "invalid paths, contents, or sizes"),
            ({**append, "new_text": "é" * (MAX_CODE_SNAPSHOT_FILE_BYTES // 2)}, "invalid paths, contents, or sizes"),
            ({**replace, "old_text": "aaa", "new_text": "x" * MAX_CODE_SNAPSHOT_FILE_BYTES}, "invalid paths, contents, or sizes"),
        ):
            result = await edit(args)
            assert result["error"] == "workspace_change_invalid" and detail in result["detail"]
            assert "secret marker" not in result["detail"]
        for args in (replace, append):
            stale = await edit({**args, "expected_revision": 0, "path": "missing.py"})
            assert stale["error"] == "workspace_changed" and stale["revision"] == 1
        for invalid, hint in (({**append, "new_text": ""}, "nonempty new_text"),
                              ({**replace, "old_text": ""}, "nonempty old_text")):
            failure = await edit(invalid)
            assert failure["error"] == "arguments_invalid" and hint in failure["detail"]
        assert workspace.edited_revision is None
        assert _snapshot(state.store, **owner) == {"revision": 1, "files": {"pkg/data.py": original}}


async def test_concurrent_appends_against_the_same_revision_commit_once(state):
    app, task, owner = await _coding_task(state, "# start\n")
    append = {"action": "append", "path": "pkg/data.py", "expected_revision": 1, "new_text": "# once\n"}
    with coding_workspace_scope(app=app, principal=state.owner, task=task) as workspace:
        edit = coding_workspace_handler(user_id=state.owner.storage_namespace)
        results = await asyncio.gather(edit(append), edit(append))
        assert sum(result.get("error") == "workspace_changed" for result in results) == 1
        assert all(result["revision"] == 2 for result in results)
        assert workspace.edited_revision == 2
        assert _snapshot(state.store, **owner)["files"] == {"pkg/data.py": "# start\n# once\n"}


def test_workspace_read_returns_typical_source_in_one_call():
    path = "src/calculations.py"
    text = "value = calculate(100, 48)\n" * 200
    snapshot = {"revision": 3, "files": {path: text}}
    assert _read_file(snapshot, path, 0) == {
        "revision": 3, "path": path, "text": text, "start": 0, "end": len(text),
        "total_chars": len(text), "eof": True, "next_offset": None,
    }


def test_workspace_find_is_a_bounded_read_only_argument_and_survives_context_compaction():
    spec = with_coding_workspace(ToolRegistry(), allow_edit=False, allow_test=False).get("coding_workspace")
    assert "find" in spec.parameters["properties"]
    read = {"action": "read", "revision": 3, "offset": 8, "path": "data.py", "find": " " + "x" * 199}
    assert CodingWorkspaceRequest.model_validate(read).find == read["find"]
    call = {"function": {"name": "coding_workspace", "arguments": json.dumps(read)}}
    assert _short_call(call)["function"]["arguments"] == read
    for invalid in (None, "", " \t", True, 1, "x" * 201):
        with pytest.raises(ValueError):
            CodingWorkspaceRequest.model_validate({**read, "find": invalid})
    for args in ({"action": "read"}, {"action": "list"}, {"action": "test", "revision": 3},
                 {"action": "apply", "expected_revision": 3, "changes": [{"path": "data.py", "content": "x"}]}):
        with pytest.raises(ValueError):
            CodingWorkspaceRequest.model_validate({**args, "find": "x"})


async def test_read_only_find_uses_requested_revision_and_literal_unicode_offsets(state):
    prefix = "# café 🧭\r\nclass Example:\r\n"
    line = "    def locate(self): pass\r\n"
    text = prefix + line * 2
    app, task, owner = await _coding_task(state, text, coding_permissions=[])
    _edit(state.store, **owner, expected_revision=1, changes={"pkg/data.py": "different head"})
    read = {"action": "read", "path": "pkg/data.py", "revision": 1, "find": "def locate("}
    with coding_workspace_scope(app=app, principal=state.owner, task=task) as workspace:
        tool = coding_workspace_handler(user_id=state.owner.storage_namespace)
        first = await tool(read)
        assert first["start"] == len(prefix) and first["match_offset"] == len(prefix) + 4
        assert first["text"] == line * 2 and first["eof"]
        second = await tool({**read, "offset": first["match_offset"] + 1})
        assert second["match_offset"] == first["match_offset"] + len(line) and second["text"] == line
        for change in ({"offset": second["match_offset"] + 1}, {"find": "def .*"}, {"revision": 2}):
            miss = await tool({**read, **change})
            assert miss["error"] == "text_not_found" and "text" not in miss
        assert (await tool({**read, "offset": len(text) + 1}))["error"] == "offset_invalid"
        assert workspace.edited_revision is None
        assert _snapshot(state.store, **owner)["revision"] == 2
    with pytest.raises(AgentDispatchStoppedError):
        await tool(read)


def test_find_pages_keep_entire_match_in_escaped_long_line_and_continue_without_find():
    path = "src/" + "nested/" * 27 + "data.py"
    needle = '🧭"\\' * 66 + "🔍x"
    text = "a" * 10000 + needle + '"\\' * 12000
    snapshot = {"revision": 2**63 - 1, "files": {path: text}}
    page = _read_file(snapshot, path, 0, needle)
    assert page["match_offset"] == 10000 and needle in page["text"] and not page["eof"]
    start = page["start"]
    while True:
        assert len(json.dumps(page, ensure_ascii=False)) <= AGENT_TOOL_RESULT_CHARS
        assert page["start"] == start < page["end"]
        assert page["text"] == text[start:page["end"]]
        if page["eof"]:
            assert page["end"] == len(text) and page["next_offset"] is None
            break
        start = page["next_offset"]
        assert start == page["end"]
        page = _read_file(snapshot, path, start)
        assert "match_offset" not in page


async def test_workspace_pages_distinguish_an_open_string_on_a_page_from_file_end(state):
    text = '"""\n' + "Long description with a compass 🧭.\n" * 200 + '"""'
    app, task, _ = await _coding_task(state, text)
    with coding_workspace_scope(app=app, principal=state.owner, task=task):
        tool = coding_workspace_handler(user_id=state.owner.storage_namespace)
        listing = await tool({"action": "list"})
        assert listing["files"] == [{"path": "pkg/data.py", "bytes": len(text.encode()), "chars": len(text)}]
        read = {"action": "read", "path": "pkg/data.py", "revision": listing["revision"]}
        first = await tool(read)
        assert not first["eof"] and first["text"].endswith("\n")
        assert first["next_offset"] == first["end"] < first["total_chars"] == len(text)
        final = await tool({**read, "offset": first["next_offset"]})
        assert final["start"] == first["end"] and final["end"] == len(text)
        assert final["eof"] and final["next_offset"] is None
        assert first["text"] + final["text"] == text


@pytest.mark.parametrize("text", [
    pytest.param('\tdata = "🔍\\\\raw"\r\n' * 1800, id="unicode-crlf"),
    pytest.param('"\\\\' * 16000, id="long-single-line"),
    pytest.param("", id="empty"),
])
def test_workspace_read_fits_escaped_source_and_continues_at_unicode_offsets(text):
    path = "src/" + "nested/" * 27 + "data.py"
    snapshot = {"revision": 2**63 - 1, "files": {path: text}}
    offset = 0
    while offset < len(text):
        serialized = json.dumps(_read_file(snapshot, path, offset), ensure_ascii=False)
        assert len(serialized) <= AGENT_TOOL_RESULT_CHARS
        page = json.loads(serialized)
        assert page["revision"] == snapshot["revision"] and page["path"] == path
        end = offset + len(page["text"])
        assert end > offset and page["text"] == text[offset:end]
        assert (page["start"], page["end"], page["total_chars"]) == (offset, end, len(text))
        assert page["eof"] is (end == len(text))
        if "\r\n" in text:
            assert page["text"].endswith("\r\n")
        assert page["next_offset"] == (end if end < len(text) else None)
        offset = end
    empty = _read_file(snapshot, path, offset)
    assert empty["text"] == "" and empty["eof"] and empty["next_offset"] is None
    assert empty["start"] == empty["end"] == empty["total_chars"] == len(text)
    assert _read_file(snapshot, path, offset + 1)["error"] == "offset_invalid"


async def test_owned_workspace_survives_agent_and_database_reopening(state):
    owner = state.owner.user_id
    project = await state.store.projects.create(user_id=owner, name="Time loop")
    scope = dict(user_id=owner, project_id=project.project_id)
    with pytest.raises(AgentTaskError, match="require a Project"):
        await _create(state, coding_workspace=True)
    with pytest.raises(AgentTaskAccessError):
        await _create(state, user_id=state.other.user_id, coding_workspace=True, project_id=project.project_id)
    created = await _create(state, coding_workspace=True, project_id=project.project_id)
    assert created["coding_workspace"] is True
    assert await _create(state, coding_workspace=True, project_id=project.project_id) == created
    with pytest.raises(AgentTaskConflictError, match="Request identity"):
        await _create(state, project_id=project.project_id)
    assert (await state.store.agents.list(user_id=owner, summary=True))[0]["coding_workspace"] is True
    claimed = await state.store.agents.claim()
    assert claimed["coding_workspace"] is True
    await _step(state, claimed, "plan")
    event = await state.store.agents.start_event(**_lease(claimed), stage="research", kind="tool", tool="coding_workspace")
    await state.store.agents.finish_event(**_lease(claimed), seq=event, duration_ms=3)

    assert _snapshot(state.store, **scope) == {"revision": 0, "files": {}}
    initial = {"src/replay.py": "events = []\n", "README.md": "# Time Loop\n"}
    assert _edit(state.store, **scope, expected_revision=0, changes=initial) == {"revision": 1, "files": initial}
    assert _edit(state.store, **scope, expected_revision=1, changes=initial)["revision"] == 1
    with pytest.raises(AgentTaskAccessError):
        _snapshot(state.store, **(scope | {"user_id": state.other.user_id}))
    with pytest.raises(AgentTaskError):
        _edit(state.store, **scope, expected_revision=1, changes={"../untrusted.py": None})
    assert _snapshot(state.store, **scope)["files"] == initial

    task = await state.store.agents.get(user_id=owner, task_id=created["id"])
    cancelled = await _control(state, task, "cancel")
    assert await state.store.agents.delete(user_id=owner, task_id=task["id"], expected_revision=cancelled["revision"])
    reopened = ApplicationStore(state.store.path)
    try:
        assert _snapshot(reopened, **scope) == {"revision": 1, "files": initial}
        replay = await reopened.agents.create(
            **scope, objective="Revise the loop engine.", request_id="second", coding_workspace=True,
        )
        assert replay["coding_workspace"] is True
        assert _edit(reopened, **scope, expected_revision=1, changes={"README.md": None}) == {
            "revision": 2, "files": {"src/replay.py": initial["src/replay.py"]},
        }
        assert _snapshot(reopened, **scope, revision=1)["files"] == initial
        assert await reopened.projects.delete(**scope)
        with pytest.raises(AgentTaskAccessError):
            _snapshot(reopened, **scope)
        assert reopened._conn.execute("SELECT COUNT(*) FROM app_coding_workspace_revisions").fetchone()[0] == 0
    finally:
        reopened.close()


async def test_workspace_conflicts_and_history_are_bounded(state):
    owner = state.owner.user_id
    project = await state.store.projects.create(user_id=owner, name="Time loop")
    scope = dict(user_id=owner, project_id=project.project_id)
    second = ApplicationStore(state.store.path)
    try:
        results = await asyncio.gather(
            asyncio.to_thread(_edit, state.store, **scope, expected_revision=0, changes={"first.py": "value = 1\n"}),
            asyncio.to_thread(_edit, second, **scope, expected_revision=0, changes={"second.py": "value = 2\n"}),
            return_exceptions=True,
        )
        winners = [value for value in results if isinstance(value, dict)]
        conflicts = [value for value in results if isinstance(value, CodingWorkspaceConflictError)]
        assert len(winners) == len(conflicts) == 1
        assert winners[0] == _snapshot(second, **scope) and conflicts[0].current_revision == 1
        for rev in range(1, MAX_CODING_WORKSPACE_REVISIONS + 1):
            committed = _edit(second, **scope, expected_revision=rev, changes={"value.py": f"value = {rev}\n"})
            assert committed["revision"] == rev + 1
        with pytest.raises(AgentTaskAccessError, match="revision is unavailable"):
            _snapshot(second, **scope, revision=1)
        assert _snapshot(second, **scope, revision=2)["revision"] == 2
        assert _snapshot(second, **scope)["revision"] == MAX_CODING_WORKSPACE_REVISIONS + 1
    finally:
        second.close()


async def test_workspace_migration_preserves_ordinary_agent_and_events(tmp_path, monkeypatch):
    path = tmp_path / "application.sqlite"
    with monkeypatch.context() as patch:
        patch.setattr(store_module, "MIGRATIONS", tuple(item for item in MIGRATIONS if item[0] <= 51))
        previous = ApplicationStore(path)
        owner = await _owner(previous)
        await previous.agents.create(user_id=owner.user_id, objective="Do ordinary work.", request_id="legacy")
        task = await previous.agents.claim()
        event = await previous.agents.start_event(**_lease(task), stage="plan", kind="model")
        await previous.agents.finish_event(**_lease(task), seq=event, duration_ms=7)
        before = await previous.agents.get(user_id=owner.user_id, task_id=task["id"])
        activity = await previous.agents.events(user_id=owner.user_id, task_id=task["id"])
        previous.close()

    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TRIGGER reject_schema52 BEFORE INSERT ON app_schema_migrations "
            "WHEN NEW.version=52 BEGIN SELECT RAISE(ABORT,'fixture'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="fixture"):
        ApplicationStore(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT MAX(version) FROM app_schema_migrations").fetchone()[0] == 51
        assert all(row[1] != "coding_workspace" for row in db.execute("PRAGMA table_info(app_agent_tasks)"))
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='app_coding_workspace_revisions'").fetchone()
        db.execute("DROP TRIGGER reject_schema52")

    upgraded = ApplicationStore(path)
    try:
        assert upgraded.schema_version == 56
        assert await upgraded.agents.get(user_id=owner.user_id, task_id=task["id"]) == before
        assert await upgraded.agents.events(user_id=owner.user_id, task_id=task["id"]) == activity
        await upgraded.agents.start_event(**_lease(task), stage="plan", kind="model", model="qwen4:latest")
        activity = await upgraded.agents.events(user_id=owner.user_id, task_id=task["id"])
        assert activity["items"][0]["model"] == "qwen4:latest" and "model" not in activity["items"][1]
        assert not upgraded._conn.execute("PRAGMA foreign_key_check").fetchall()
    finally:
        upgraded.close()

    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM app_schema_migrations WHERE version = 52")
    replayed = ApplicationStore(path)
    try:
        assert replayed.schema_version == 56
        assert await replayed.agents.get(user_id=owner.user_id, task_id=task["id"]) == before
        assert await replayed.agents.events(user_id=owner.user_id, task_id=task["id"]) == activity
        assert not replayed._conn.execute("PRAGMA foreign_key_check").fetchall()
    finally:
        replayed.close()
