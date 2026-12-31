"""Coupled implementation changes share one disposable trial and one durable decision."""
from __future__ import annotations

import pytest
from test_agent_executor import state as state
from test_agent_independent_store import _PASS, _SOURCE, _save
from test_agent_repair_commit import _commit
from test_agent_repair_history import _release, _tested
from test_agent_test_receipts import _failed, _issue, _receipt
from test_coding_workspaces import _edit, _snapshot

from audrey.agent_fixture_repair import FixtureTrial
from audrey.agent_python_release import archive_snapshot, release_repair, verified_digest
from audrey.app_state.agent_actions import Command, executing
from audrey.app_state.agents import AgentTaskError
from audrey.tools import agent_coding_workspace as workspace

_KEY = "c" * 64
_TARGET = "test_acceptance.py::Independent.test_value"
_FAIL = {**_PASS, **_failed(issues=[_issue(test_id=_TARGET)])}
_PRODUCT = {"lib.py": "from values import answer\n", "values.py": "answer = 42\n"}
_TEST = """import unittest
import lib
class Public(unittest.TestCase):
    def test_type(self):
        self.assertIs(type(lib.answer), int)
"""


async def _prepare(state, changes=None):
    store = state.store
    owner, lease = await _release(state, stage="review", independent_acceptance=True)
    before = _edit(store, **owner, expected_revision=1, changes={
        "values.py": "answer = -1\n", "test_acceptance.py": _TEST, "tests/helper.py": "expected = 42\n",
    })
    _tested(store, lease, revision=2, acceptance=True, failure=False)
    _save(store, lease, revision=2)
    _save(store, lease, {**_FAIL, "revision": 2}, revision=2)
    edit = {"action": "apply", "expected_revision": 2, "changes": [
        {"path": path, "content": content} for path, content in (changes or _PRODUCT.items())
    ]}
    command = Command("workspace_repair", {"edit": edit, "key": _KEY, "target_ids": [_TARGET]})
    action, = await store.agents.actions.ready(lease, "review", [command])
    return owner, lease, before, action


async def _dispatch(state, lease, action):
    repo = state.store.agents
    task = repo._internal(repo._lease(**lease))
    with workspace.coding_workspace_scope(app=state.app, principal=state.owner, task=task), executing(action):
        handle = workspace.coding_workspace_handler(user_id=state.owner.storage_namespace)
        return await handle(action.command.arguments["edit"])


@pytest.mark.parametrize("passes", [False, True])
async def test_review_tests_both_modules_together_and_records_one_decision(state, monkeypatch, passes):
    owner, lease, before, action = await _prepare(state)
    repo = state.store.agents
    files = {**before["files"], **_PRODUCT}
    candidate, digest = archive_snapshot({"revision": 3, "files": files}, "library.zip")
    calls = []

    async def worker(snapshot, check_current, *, acceptance=False):
        check_current()
        assert _snapshot(state.store, **owner) == before
        calls.append((snapshot, acceptance))
        if len(calls) == 3:
            return {**(_PASS if passes else _FAIL), "revision": 3}
        return _receipt(revision=3, skipped=0, preset="python-acceptance" if acceptance else "python-unittest")

    monkeypatch.setattr(workspace, "run_workspace_tests", worker)
    result = await _dispatch(state, lease, action)
    overlay = {"revision": 3, "files": {**files, "test_acceptance.py": _SOURCE}}
    assert calls == [(candidate, False), (candidate, True), (overlay, True)]
    # Even when the dispatch reply is lost, the queue can recover a saved commit.
    assert await repo.actions.reconcile(lease, action, failed=True) is passes
    assert not await repo.actions.ready(lease, "review")
    live = repo._lease(**lease)
    receipt, = repo.actions.receipts_locked(live)
    assert receipt["kind"] == "workspace_repair" and receipt["stage"] == "review"
    assert "values.py" not in repr(receipt) and "answer" not in repr(receipt)
    if passes:
        assert result == {"revision": 3, "changed": True, "status": "passed"}
        assert receipt["state"] == "committed" and receipt["revision"] == 3
        assert _snapshot(state.store, **owner) == candidate
        assert verified_digest(live, 3) == digest
    else:
        assert result["error"] == "repair_rejected"
        assert receipt["state"] == "rejected"
        assert _snapshot(state.store, **owner) == before
        assert release_repair(live, 2, "review").tried_repairs == (_KEY,)
        assert live["independent_result"]["revision"] == 2


async def test_interrupted_replay_keeps_both_edits_pending_and_neither_saved(state, monkeypatch):
    owner, lease, before, action = await _prepare(state)

    async def worker(snapshot, check_current, *, acceptance=False):
        if acceptance:
            raise InterruptedError
        return _receipt(revision=3, skipped=0)

    monkeypatch.setattr(workspace, "run_workspace_tests", worker)
    with pytest.raises(InterruptedError):
        await _dispatch(state, lease, action)
    assert _snapshot(state.store, **owner) == before
    assert await state.store.agents.actions.ready(lease, "review") == [action]


@pytest.mark.parametrize("replacement", [
    ("test_acceptance.py", "pass\n"), ("tests/helper.py", "expected = 0\n"),
    ("added.py", "answer = 42\n"), ("values.py", None), ("values.py", "answer = -1\n"),
    ("lib.py", "answer = 42\n"),
])
async def test_dispatch_and_commit_both_validate_queued_product_changes(state, monkeypatch, replacement):
    changes = [("lib.py", _PRODUCT["lib.py"]), replacement]
    owner, lease, before, action = await _prepare(state, changes)

    async def unexpected_worker(*args, **kwargs):
        pytest.fail("A malformed repair reached the worker")

    monkeypatch.setattr(workspace, "run_workspace_tests", unexpected_worker)
    result = await _dispatch(state, lease, action)
    assert result["error"] in {"repair_rejected", "arguments_invalid"}
    files = {**before["files"], **dict(changes)}
    await _reject_commit(state, owner, lease, before, action, {k: v for k, v in files.items() if v is not None})


@pytest.mark.parametrize("tamper", ["extra", "partial", "changed", "fixture"])
async def test_commit_requires_exactly_the_queued_change_without_setup_repairs(state, tamper):
    owner, lease, before, action = await _prepare(state)
    files = {**before["files"], **_PRODUCT}
    fixture = None
    if tamper == "extra":
        files["extra.py"] = "pass\n"
    elif tamper == "partial":
        files["values.py"] = before["files"]["values.py"]
    elif tamper == "changed":
        files["lib.py"] = "answer = 99\n"
    else:
        fixture = FixtureTrial(_KEY, (_TARGET,), "test_acceptance.py", _TEST, "pass\n", _FAIL, None)
    await _reject_commit(state, owner, lease, before, action, files, fixture=fixture)


async def _reject_commit(state, owner, lease, before, action, files, *, fixture=None):
    # Even valid receipts and a matching archive digest cannot authorize an unrelated tree.
    snapshot, digest = archive_snapshot({"revision": 3, "files": files}, "library.zip")
    suite = _receipt(revision=3, skipped=0)
    with pytest.raises(AgentTaskError):
        _commit(state.store, lease, action, snapshot=snapshot, digest=digest, suite=suite,
                acceptance={**suite, "preset": "python-acceptance"}, independent={**_PASS, "revision": 3},
                fixture=fixture)
    assert _snapshot(state.store, **owner) == before
    assert await state.store.agents.actions.ready(lease, "review") == [action]
