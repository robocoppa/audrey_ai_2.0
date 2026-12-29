"""Ordinary Agent edits must preserve existing Python tests in the saved Project."""

import json

import pytest
from test_agent_action_recovery import _actions
from test_agent_executor import _answer, _coding_call, _coding_status, _content_requests
from test_agent_executor import state as state
from test_agent_store import _create, _lease, _step
from test_coding_workspaces import _edit, _snapshot

from audrey.agent_runtime import AgentRuntime
from audrey.tools.agent_coding_workspace import coding_workspace_handler, coding_workspace_scope

_SUITE = """import unittest

class Counts(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(len([]), 0)

    def test_many(self):
        self.assertEqual(len([1, 2]), 3)
"""
_FIXED = _SUITE.replace("[1, 2]", "[1, 2, 3]")
_EXTRA = """
    def test_one(self):
        assert len([1]) == 1
"""


async def _project(state, path, permissions):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Counts")
    owner = {"user_id": state.owner.user_id, "project_id": project.project_id}
    _edit(state.store, **owner, expected_revision=0, changes={path: _SUITE, "lib.py": "value = 1\n"})
    task = await _create(state, **owner, coding_workspace=True, coding_permissions=permissions,
                         objective="Fix the test_many input to contain three items. Preserve the other tests.")
    return owner, task


@pytest.mark.parametrize(("stage", "path", "permissions"), [
    ("research", "pkg/tests.py", ["edit"]),
    ("research", "test_counts.py", ["edit", "test"]),
    ("review", "nested/counts_test.py", ["edit", "test"]),
])
async def test_ordinary_edits_cannot_silently_replace_an_existing_suite(state, stage, path, permissions):
    owner, _ = await _project(state, path, permissions)
    before = _snapshot(state.store, **owner)
    task = await _step(state, await state.store.agents.claim(), "plan")
    if stage == "review":
        task = await _step(state, task, "research")
    await state.store.agents.reserve_operation(**_lease(task), step_id=stage)
    with coding_workspace_scope(app=state.app, principal=state.owner, task=task) as workspace:
        tool = coding_workspace_handler(user_id=state.owner.storage_namespace)
        for content in (
            None, "# TODO: restore later\n", _SUITE.replace("test_empty", "test_other"),
            _SUITE.replace("class Counts", "class Other"),
            _SUITE.replace("    def test_many", "    # def test_many"),
            _SUITE.replace("    def test_many", "    @unittest.skip('later')\n    def test_many"),
            _SUITE.replace("class Counts", "@unittest.skipIf(True, 'later')\nclass Counts"),
            _SUITE.replace("(unittest.TestCase)", ""),
            _SUITE.replace("unittest.TestCase", "object"),
            _SUITE + "    test_many = None\n",
            _SUITE + "Counts = None\n",
            _SUITE.replace("self.assertEqual(len([]), 0)", "self.skipTest('later'); assert True"),
            _SUITE + "    def test_many(self): assert True\n",
            _SUITE + "class Counts(unittest.TestCase): pass\n",
            _SUITE + "    def unfinished(",
        ):
            result = await tool({"action": "apply", "expected_revision": 1, "changes": [
                {"path": "lib.py", "content": "value = 2\n"}, {"path": path, "content": content},
            ]})
            assert result.get("error") == "test_protected", (content, result)
            assert _snapshot(state.store, **owner) == before
        for change in (
            {"action": "replace", "old_text": _SUITE, "new_text": "# partial draft"},
            {"action": "replace", "old_text": "self.assertEqual(len([]), 0)", "new_text": "pass"},
            {"action": "append", "new_text": "    def test_empty(self): pass\n"},
        ):
            result = await tool({**change, "expected_revision": 1, "path": path})
            assert result.get("error") == "test_protected"
            assert _snapshot(state.store, **owner) == before
        assert workspace.edited_revision is None

        result = await tool({"action": "replace", "path": path, "expected_revision": 1,
                             "old_text": "[1, 2]", "new_text": "[1, 2, 3]"})
        assert result["revision"] == 2
        result = await tool({"action": "append", "path": path, "expected_revision": 2, "new_text": _EXTRA})
        assert result["revision"] == workspace.edited_revision == 3
        assert _snapshot(state.store, **owner)["files"] == {path: _FIXED + _EXTRA, "lib.py": "value = 1\n"}


async def test_partial_file_can_be_finished_but_cannot_be_replaced_by_a_placeholder(state):
    owner, _ = await _project(state, "tests.py", ["edit"])
    _edit(state.store, **owner, expected_revision=1, changes={"tests.py": _SUITE + "    def next("})
    task = await _step(state, await state.store.agents.claim(), "plan")
    await state.store.agents.reserve_operation(**_lease(task), step_id="research")
    with coding_workspace_scope(app=state.app, principal=state.owner, task=task):
        tool = coding_workspace_handler(user_id=state.owner.storage_namespace)
        result = await tool({"action": "apply", "expected_revision": 2,
                             "changes": [{"path": "tests.py", "content": "# TODO"}]})
        assert result["error"] == "test_protected"
        result = await tool({"action": "append", "path": "tests.py", "expected_revision": 2,
                             "new_text": "self): pass\n"})
        assert result["revision"] == 3


async def test_agent_can_correct_rejected_write_on_same_revision(state):
    owner, task = await _project(state, "tests.py", ["edit"])
    state.responses.extend([
        _answer("Correct the test input."),
        _coding_call(action="apply", expected_revision=1, changes=[{"path": "tests.py", "content": "# TODO"}]),
        _coding_call(action="read", revision=1, path="tests.py", find="def test_many("),
        _coding_call(action="replace", expected_revision=1, path="tests.py",
                     old_text="[1, 2]", new_text="[1, 2, 3]"),
        _answer("Corrected the test input."), _answer("Reviewed the saved correction."), _coding_status(),
    ])
    agents = state.store.agents
    assert await AgentRuntime(agents, state.executor).run_once()
    saved = await agents.get(user_id=owner["user_id"], task_id=task["id"])
    assert saved["status"] == "completed" and not state.responses, saved["error"]
    rejection = json.loads(_content_requests(state)[2]["messages"][-1]["content"])
    assert rejection["error"] == "test_protected" and rejection["revision"] == 1
    history = _actions(state.store, {**task, "user_id": owner["user_id"]})
    assert [row["state"] for row in history] == ["rejected", "committed"]
    assert _snapshot(state.store, **owner) == {"revision": 2, "files": {"tests.py": _FIXED, "lib.py": "value = 1\n"}}
