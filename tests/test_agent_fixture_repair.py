"""Fixture repairs use the real task queue, workspace and archive with offline model and worker replies."""
from __future__ import annotations

import asyncio
import json
import zipfile
from dataclasses import replace

import pytest
from test_agent_executor import _answer, _content_requests, _task_context
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_existing_release import _finish
from test_agent_independent_acceptance import _REVIEWER, _independent
from test_agent_independent_store import _PASS, _save
from test_agent_python_release import _output, _result
from test_agent_release_approval import _restart
from test_agent_repair_commit import _commit
from test_agent_repair_history import _tested
from test_agent_store import _lease, _step
from test_agent_test_receipts import _failed
from test_agent_test_worker import _worker
from test_coding_workspaces import _edit, _snapshot

from audrey.agent_dispatch import AgentStalledError
from audrey.agent_fixture_repair import fixture_decisions, protected_tests, validate_trial
from audrey.agent_python_release import ReleaseRepair, archive_snapshot, release_repair
from audrey.agent_runtime import AgentRuntime
from audrey.app_state.agent_actions import Command
from audrey.app_state.agents import AgentTaskConflictError
from audrey.app_state.transactions import write_transaction
from audrey.tools.agent_coding_workspace import coding_workspace_handler, coding_workspace_scope

_TEST = "test_acceptance.py"
_SOURCE = """import unittest
from counter import count

class Labels(unittest.TestCase):
    def setUp(self):
        labels = ["red", " "]
        self.total = count(labels)

    def test_sequence(self):
        self.assertEqual(self.total, 2)

    def test_blank_rejected(self):
        with self.assertRaises(ValueError):
            count([" "])
"""
_FILES = {
    "counter.py": """def count(items):
    if any(isinstance(x, str) and not x.strip() for x in items):
        raise ValueError("Label cannot be blank")
    return len(items)
""",
    _TEST: _SOURCE,
}
_FIX = _SOURCE.replace('" "', '"blue"', 1)
_SNAPSHOT = {"revision": 1, "files": _FILES}
_CHOICE = {"action": "replace", "index": 2, "value": "blue"}


def _failure(job):
    issues = [
        {"kind": "error", "test_id": f"{_TEST}::Labels.test_{name}", "exception": "ValueError",
         "message": "Label cannot be blank", "path": "counter.py", "line": 3, "in_setup": True}
        for name in ("sequence", "blank_rejected")
    ]
    return _result(job, status="failed", tests_run=2, errors=2, exit_code=1, issues=issues, omitted_issues=0)


def _state():
    receipt = {**_failure({"revision": 1, "preset": "python-unittest"}), "current": True}
    return ReleaseRepair("repair", 1, receipt, allow_fixture_repairs=True)


async def _project(s, files=_FILES, *, enabled=True, inline=False):
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Labels")
    workspace = {"user_id": s.owner.user_id, "project_id": project.project_id}
    _edit(s.store, **workspace, expected_revision=0, changes=files)
    task = await s.store.agents.create(
        **workspace, coding_workspace=True, python_release="library.zip", independent_acceptance=True,
        allow_fixture_repairs=enabled, allow_inline_fixture_repairs=inline, request_id="labels",
        objective="Count items, reject blank labels. Use red and blue in the setup. Keep all assertions.",
    )
    return workspace, {"user_id": s.owner.user_id, "task_id": task["id"]}


_INLINE = """import unittest
from counter import Labels

class Inventory(unittest.TestCase):
    def test_duplicate(self):
        labels = Labels(["red", "green"])
        with self.assertRaises(ValueError):
            labels.add("blue")
        self.assertEqual(labels.size(), 2)
"""
_INLINE_FILES = {
    _TEST: _INLINE,
    "counter.py": _FILES["counter.py"] + """
class Labels:
    def __init__(self, items):
        self.values = set(items)
    def add(self, item):
        if item in self.values:
            raise ValueError("Duplicate")
        self.values.add(item)
    def size(self):
        return count(self.values)
""",
}
_INLINE_FIXED = _INLINE.replace("green", "blue")


def _assertion_failure(job):
    issue = {"kind": "failure", "test_id": f"{_TEST}::Inventory.test_duplicate", "exception": "AssertionError",
             "message": "ValueError not raised", "path": _TEST, "line": 7}
    return _result(job, status="failed", failures=1, exit_code=1, issues=[issue], omitted_issues=0)


def test_inline_proof_binds_scope_failure_and_single_input_on_replay():
    receipt = {**_assertion_failure({"revision": 1, "preset": "python-unittest"}), "current": True}
    state = replace(_state(), receipt=receipt, allow_inline_fixture_repairs=True)
    snapshot = {"revision": 1, "files": _INLINE_FILES}
    option, = fixture_decisions(snapshot, state)
    command = {"key": option.key, "target_ids": option.target_ids(receipt), "edit": {"path": _TEST}}
    proof = validate_trial(snapshot, state, command, _INLINE_FIXED)
    assert proof and proof.matches(state, command, _INLINE, _INLINE_FIXED)
    for change in ({"allow_inline_fixture_repairs": False}, {"allow_fixture_repairs": False},
                   {"independent": True}):
        restricted = replace(state, **change)
        assert not list(fixture_decisions(snapshot, restricted))
        assert not proof.matches(restricted, command, _INLINE, _INLINE_FIXED)
    for change in ({"path": "counter.py"}, {"line": 8}, {"exception": "RuntimeError"}, {"kind": "error"},
                   {"in_setup": True}, {"test_id": f"{_TEST}::Inventory.test_other"}):
        altered = {**receipt, "issues": [{**receipt["issues"][0], **change}]}
        assert not list(fixture_decisions(snapshot, replace(state, receipt=altered)))
    for edit in (_INLINE_FIXED.replace('add("blue")', 'add("red")'), _INLINE_FIXED.replace("size(), 2", "size(), 1"),
                 _INLINE_FIXED.replace("ValueError", "Exception"), _INLINE_FIXED.replace("red", "other")):
        assert not validate_trial(snapshot, state, command, edit)


@pytest.mark.parametrize(("restart", "inline"), [(False, False), (True, False), (True, True)])
async def test_repairs_only_failing_input_after_baseline_and_delivers_same_independently_checked_zip(
    file_state, tmp_path, monkeypatch, restart, inline,
):
    s = file_state
    files = _INLINE_FILES if inline else _FILES
    workspace, owner = await _project(s, files, inline=inline)
    s.responses.extend([_answer("Check the saved labels."), _answer(json.dumps(_CHOICE))])
    _finish(s)

    async def answer(job):
        if job["revision"] == 1:
            return _assertion_failure(job) if inline else _failure(job)
        if job["files"][_TEST] == _REVIEWER:
            return _independent(job)
        return _result(job, tests_run=1 if inline else 2)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        runtime = AgentRuntime(s.store.agents, s.executor)
        if restart:
            # Interrupt after queuing the proposal but before committing its trial.
            with monkeypatch.context() as scoped:
                from audrey.tools import agent_coding_workspace as tool
                run = tool.run_workspace_tests

                async def stop(snapshot, check_current, **kwargs):
                    if snapshot["revision"] == 2:
                        raise asyncio.CancelledError
                    return await run(snapshot, check_current, **kwargs)

                scoped.setattr(tool, "run_workspace_tests", stop)
                with pytest.raises(asyncio.CancelledError):
                    await runtime.run_once()
            assert _snapshot(s.store, **workspace) == {"revision": 1, "files": files}
            with _restart(s) as resumed:
                assert await resumed.run_once()
                saved = await s.store.agents.get(**owner)
                final = _snapshot(s.store, **workspace)
        else:
            assert await runtime.run_once()
            saved = await s.store.agents.get(**owner)
            final = _snapshot(s.store, **workspace)
    assert saved["status"] == "completed" and not s.responses, saved["error"]
    assert "corrected a test setup input at revision 2" in saved["result"]
    repair, = [r for r in _content_requests(s) if r.get("format", {}).get("title") == "_SetupInput"]
    assert not repair.get("tools")
    setup = _task_context(repair)["setup"]
    if inline:
        assert setup == {
            "path": _TEST, "class": "Inventory", "method": "test_duplicate", "inputs": [
                {"index": 1, "value": "red", "line": 6}, {"index": 2, "value": "green", "line": 6},
            ],
        }
    else:
        assert setup == {
            "path": _TEST, "class": "Labels", "inputs": [
                {"index": 1, "value": "red", "line": 6}, {"index": 2, "value": " ", "line": 6},
            ],
        }
    assert final == {"revision": 2, "files": {**files, _TEST: _INLINE_FIXED if inline else _FIX}}
    assert [(j["revision"], j["preset"]) for j in jobs] == [
        (1, "python-unittest"), (2, "python-unittest"), (2, "python-acceptance"), (2, "python-acceptance"),
    ]
    assert jobs[1]["files"] == jobs[2]["files"] == final["files"]
    assert jobs[3]["files"][_TEST] == _REVIEWER
    assert saved["independent_result"]["current"] and saved["independent_result"]["revision"] == 2
    output, = saved["outputs"]
    with zipfile.ZipFile(_output(s, output["file_id"])) as archive:
        assert {p: archive.read(p).decode() for p in archive.namelist()} == final["files"]


@pytest.mark.parametrize("enabled", [True, False])
async def test_misdiagnosed_setup_error_falls_back_to_implementation_without_saving_wrong_input(
    file_state, tmp_path, monkeypatch, enabled,
):
    s = file_state
    guard = 'if any(isinstance(x, str) and not x.strip() for x in items):'
    files = {_TEST: _FIX, "counter.py": _FILES["counter.py"].replace(guard, "if True:")}
    workspace, owner = await _project(s, files, enabled=enabled)
    s.responses.append(_answer("Test the implementation."))
    if enabled:
        s.responses.append(_answer(json.dumps({**_CHOICE, "value": "green"})))
    s.responses.append(_answer(json.dumps({
        "action": "replace", "path": "counter.py", "old_text": "if True:", "new_text": guard,
    })))
    _finish(s)

    async def answer(job):
        if job["files"]["counter.py"] == files["counter.py"]:
            return _failure(job)
        if job["files"][_TEST] == _REVIEWER:
            return _independent(job)
        return _result(job, tests_run=2)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, saved["error"]
    assert "corrected a test setup input" not in saved["result"]
    assert [j["revision"] for j in jobs] == ([1, 2, 2, 2, 2] if enabled else [1, 2, 2, 2])
    if enabled:
        assert jobs[1]["files"][_TEST] == _FIX.replace("blue", "green")
    assert _snapshot(s.store, **workspace) == {"revision": 2, "files": {**_FILES, _TEST: _FIX}}


def test_unmarked_errors_assertions_independent_checks_missing_permission_and_old_receipts_cannot_target_fixtures():
    state = _state()
    issue = state.receipt["issues"][0]
    for change in ({"kind": "failure"}, {"in_setup": False}, {"in_setup": None},
                   {"test_id": "tests.py::Labels.test_missing"}, {"test_id": "test_acceptance.py::discovery"}):
        receipt = {**state.receipt, "issues": [{**issue, **change}]}
        assert not list(fixture_decisions(_SNAPSHOT, replace(state, receipt=receipt)))
    for change in ({"current": False}, {"revision": 2}, {"omitted_issues": 1}, {"tests_run": 0}):
        assert not list(fixture_decisions(_SNAPSHOT, replace(state, receipt={**state.receipt, **change})))
    for change in ({"allow_fixture_repairs": False}, {"independent": True}):
        assert not list(fixture_decisions(_SNAPSHOT, replace(state, **change)))
    assert protected_tests({"python_release": "a.zip", "test_result": state.receipt}, _FILES) == {_TEST}
    assert not protected_tests({"test_result": state.receipt}, _FILES)


@pytest.mark.parametrize("packaged", [False, True])
def test_worker_import_roots_include_a_product_beside_nested_tests_but_not_an_unrelated_directory(packaged):
    state = _state()
    path = "labels/tests.py"
    for issue in state.receipt["issues"]:
        issue.update(test_id=issue["test_id"].replace(_TEST, path), path="labels/counter.py")
    files = {path: _SOURCE, "labels/counter.py": _FILES["counter.py"]}
    if packaged:
        files["labels/__init__.py"] = "# library"
        files[path] = _SOURCE.replace("from counter", "from .counter")
    snapshot = {"revision": 1, "files": files}
    decision, = fixture_decisions(snapshot, state)
    assert decision.path == path
    files["other/counter.py"] = files.pop("labels/counter.py")
    for issue in state.receipt["issues"]:
        issue.update(path="other/counter.py")
    assert not list(fixture_decisions(snapshot, state))


async def test_untrusted_model_cannot_select_source_change_type_edit_assertions_or_inject_code():
    option, = fixture_decisions(_SNAPSHOT, _state())
    for change in ({"index": 0}, {"index": True}, {"index": 3}, {"path": _TEST}, {"value": 7},
                   {"value": " "}, {"value": ""}, {"value": "x" * 257}, {"value": 'x"]); skip() #'},
                   {"value": "x\ny"}, {"action": "skip"}, {"new_text": "pass"}):
        assert not await option.validate(_answer(json.dumps({**_CHOICE, **change})), _SNAPSHOT)
    raw = json.dumps(_CHOICE)
    assert not await option.validate(_answer('{"index":1,' + raw[1:]), _SNAPSHOT)
    assert not await option.validate(_answer(raw, done_reason="length"), _SNAPSHOT)
    assert not await option.validate(_answer(raw), {**_SNAPSHOT, "revision": 2})


def test_replayed_proposal_must_still_be_one_eligible_change_and_clear_all_targeted_tests():
    state = _state()
    option, = fixture_decisions(_SNAPSHOT, state)
    command = {"key": option.key, "target_ids": option.target_ids(state.receipt), "edit": {"path": _TEST}}
    proof = validate_trial(_SNAPSHOT, state, command, _FIX)
    assert proof and proof.matches(state, command, _SOURCE, _FIX)
    for candidate in (_SOURCE, _FIX.replace("red", "green"), _FIX.replace("total, 2", "total, 1"),
                      _FIX.replace('"blue"', '"bl" "ue"'), _FIX + "# other edit"):
        assert not validate_trial(_SNAPSHOT, state, command, candidate)
        assert not proof.matches(state, command, _SOURCE, candidate)
    for change in ({"target_ids": []}, {"key": "0" * 64}, {"edit": {"path": "counter.py"}}):
        assert not validate_trial(_SNAPSHOT, state, {**command, **change}, _FIX)
    assert not proof.matches(replace(state, allow_fixture_repairs=False), command, _SOURCE, _FIX)
    assert proof.rejection({**state.receipt, "issues": state.receipt["issues"][:1]}, None)
    assert proof.rejection({**state.receipt, "tests_run": 1, "issues": []}, None)


async def test_workspace_cannot_overwrite_append_or_delete_a_protected_module_even_in_batch(file_state):
    s = file_state
    workspace, _ = await _project(s)
    task = await _step(s, await s.store.agents.claim(), "plan")
    await s.store.agents.reserve_operation(**_lease(task), step_id="research")
    with coding_workspace_scope(app=s.app, principal=s.owner, task=task):
        edit = coding_workspace_handler(user_id=s.owner.storage_namespace)
        for action in (
            {"action": "append", "path": _TEST, "new_text": "pass"},
            {"action": "replace", "path": _TEST, "old_text": "self.assertEqual(self.total, 2)", "new_text": "pass"},
            {"action": "apply", "changes": [{"path": _TEST, "content": _FIX}]},
            {"action": "apply", "changes": [{"path": _TEST, "content": None},
                                            {"path": "counter.py", "content": "pass"}]},
        ):
            result = await edit({"expected_revision": 1, **action})
            assert result["error"] == "test_protected"
            assert _snapshot(s.store, **workspace) == _SNAPSHOT
        result = await edit({"action": "apply", "expected_revision": 1, "changes": [
            {"path": "test_extra.py", "content": "import unittest\n"},
        ]})
        assert result["revision"] == 2


async def test_legacy_review_edit_cannot_trigger_more_repairs_or_direct_writes(file_state):
    s = file_state
    workspace, _ = await _project(s)
    repo = s.store.agents
    task = await _step(s, await _step(s, await repo.claim(), "plan"), "research")
    lease = _lease(task)
    await repo.reserve_operation(**lease, step_id="review")
    _edit(s.store, **workspace, expected_revision=1, changes={_TEST: _FIX})
    _edit(s.store, **workspace, expected_revision=2, changes={"counter.py": _FILES["counter.py"] + "# changed\n"})
    _tested(s.store, lease, revision=3, acceptance=True, failure=False)
    _save(s.store, lease, revision=3)
    _save(s.store, lease, {**_PASS, **_failed(), "revision": 3}, revision=3)
    with s.store._lock, write_transaction(s.store._conn):
        live = repo._lease(**lease)
        work, review = live["steps"][1:]
        work["release_check"]["last_setup_repair"] = work["coding_edit_revision"] = 2
        review["coding_edit_revision"] = 3
        repo._save(live)
    assert not release_repair(live, 3, "review")
    with coding_workspace_scope(app=s.app, principal=s.owner, task=task):
        tool = coding_workspace_handler(user_id=s.owner.storage_namespace)
        with pytest.raises(AgentStalledError, match="Change direction"):
            await tool({"action": "append", "expected_revision": 3, "path": "counter.py", "new_text": "# ignored"})
        historical = await tool({"action": "read", "path": "counter.py", "revision": 2})
        assert historical["text"] == _FILES["counter.py"]
    assert _snapshot(s.store, **workspace)["revision"] == 3

    # If Work continued a broader assignment after fixing setup, the
    # coordinator can still fix the new product work during independent review.
    work["coding_edit_revision"] = 3
    assert release_repair(live, 3, "review").independent


async def test_acceptance_only_repair_needs_the_exact_checked_input_at_commit(file_state):
    s = file_state
    workspace, _ = await _project(s)
    repo = s.store.agents
    lease = _lease(await _step(s, await repo.claim(), "plan"))
    await repo.reserve_operation(**lease, step_id="research")
    job = {"revision": 1, "preset": "python-unittest"}
    replay = {"revision": 1, "preset": "python-acceptance"}
    with s.store._lock, write_transaction(s.store._conn):
        repo.record_workspace_test(repo._lease(**lease), _result(job, tests_run=3),
                                   archive_sha256=archive_snapshot(_SNAPSHOT, "library.zip")[1],
                                   acceptance=_failure(replay))
    state = release_repair(repo._lease(**lease), 1, "research")
    option, = fixture_decisions(_SNAPSHOT, state)
    edit = await option.validate(_answer(json.dumps(_CHOICE)), _SNAPSHOT)
    args = {"edit": edit, "key": option.key, "target_ids": option.target_ids(state.receipt)}
    action, = await repo.actions.ready(lease, "research", [Command("workspace_repair", args)])
    proof = validate_trial(_SNAPSHOT, state, args, _FIX)
    updated, digest = archive_snapshot({"revision": 2, "files": {**_FILES, _TEST: _FIX}}, "library.zip")
    receipts = {"suite": _result({**job, "revision": 2}, tests_run=3),
                "acceptance": _result({**replay, "revision": 2}, tests_run=2)}
    for invalid in (None, replace(proof, candidate=_SOURCE), replace(proof, key="1" * 64)):
        with pytest.raises(AgentTaskConflictError, match="permitted setup"):
            _commit(s.store, lease, action, snapshot=updated, digest=digest, fixture=invalid, **receipts)
        assert _snapshot(s.store, **workspace) == _SNAPSHOT
    _commit(s.store, lease, action, snapshot=updated, digest=digest, fixture=proof, **receipts)
    assert _snapshot(s.store, **workspace) == updated
