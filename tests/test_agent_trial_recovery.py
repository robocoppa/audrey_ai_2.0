"""A discarded candidate can reveal a later assertion without changing the saved baseline."""
from __future__ import annotations

import json
import zipfile

import pytest
from test_agent_executor import (
    _answer,
    _coding_call,
    _coding_status,
    _content_requests,
    _task_context,
)
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_python_release import _create, _line_proposal, _output, _proposal, _result
from test_agent_test_receipts import _failed, _issue
from test_agent_test_worker import _worker
from test_coding_workspaces import _snapshot

from audrey.agent_runtime import AgentRuntime

_FILES = {
    "counter.py": "def count(items): return 0\n",
    "test_acceptance.py": (
        "import unittest\nfrom counter import count\n"
        "class Scenario(unittest.TestCase):\n"
        "    def test_sequence(self):\n"
        "        self.assertEqual(count([1, 2]), 2)\n"
        "        self.assertEqual(count([0, None]), 2)\n"
    ),
}
_DISCARDED = "def count(items): return sum(bool(item) for item in items)"
_FIXED = "def count(items): return sum(1 for _ in items)"


@pytest.mark.parametrize("waiting", [False, True], ids=["continuous", "after-handoff"])
async def test_new_assertion_guides_refinement_without_retesting_a_duplicate(
    file_state, tmp_path, monkeypatch, caplog, waiting,
):
    s = file_state
    owner = await _create(s, private=True, files=_FILES)
    task = await s.store.agents.get(**owner)
    project = {"user_id": owner["user_id"], "project_id": task["project_context"]["project_id"]}
    s.responses.extend([
        _coding_call(action="test", revision=1),
        _proposal(new_text="return sum(bool(item) for item in items)"),
        # An ordinary write during investigation must not save the rejected
        # tree either, even when another unchanged file is included.
        _coding_call(action="apply", expected_revision=1, changes=[
            {"path": "counter.py", "content": _DISCARDED + "\n"},
            {"path": "test_acceptance.py", "content": _FILES["test_acceptance.py"]},
        ]),
        _answer("Investigate how falsy items are counted."),
        _line_proposal(new_text=_DISCARDED),  # Different tool syntax, identical candidate bytes.
        _answer(json.dumps({"edits": [
            {"path": "counter.py", "start_line": 1, "end_line": 1, "new_text": _FIXED},
        ]})),
        _answer("Corrected the counter."), _coding_status(), _answer("Reviewed."), _coding_status(),
    ])

    async def answer(job):
        # Even during the successful acceptance replay, only revision 1 may be visible.
        assert _snapshot(s.store, **project) == {"revision": 1, "files": _FILES}
        if job["files"]["counter.py"] == _FIXED + "\n":
            return _result(job)
        trial = job["revision"] == 2
        if trial and waiting:
            await s.store.agents.create(user_id=owner["user_id"], objective="Other work", request_id="waiting")
        issue = _issue(
            test_id="test_acceptance.py::Scenario.test_sequence", path="test_acceptance.py",
            line=6 if trial else 5, message="Private falsy diagnostic" if trial else "Wrong count",
        )
        return _result(job, **_failed(issues=[issue]), output="Private discarded console" if trial else "Failed")

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        runtime = AgentRuntime(s.store.agents, s.executor, max_attempts=1)
        assert await runtime.run_once()
        if waiting:
            queued = await s.store.agents.get(**owner)
            assert queued["status"] == "queued" and not queued.get("outputs")
            assert queued["test_result"]["revision"] == 1 and queued["test_result"]["issues"][0]["line"] == 5
            assert "Private falsy diagnostic" not in str(queued)
            assert [job["revision"] for job in jobs] == [1, 2]

            async def other(current, stage):
                assert current["objective"] == "Other work"
                return "Done."

            assert await AgentRuntime(s.store.agents, other).run_once()
            assert await runtime.run_once()

    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and saved["attempts"] == 1, (saved["error"], s.responses)
    assert not s.responses and not s.tool_requests
    discarded = {**_FILES, "counter.py": _DISCARDED + "\n"}
    fixed = {**_FILES, "counter.py": _FIXED + "\n"}
    assert [(job["revision"], job["preset"], job["files"]) for job in jobs] == [
        (1, "python-unittest", _FILES), (2, "python-unittest", discarded),
        (2, "python-unittest", fixed), (2, "python-acceptance", fixed),
    ]
    assert _snapshot(s.store, **project) == {"revision": 2, "files": fixed}
    output, = saved["outputs"]
    assert output["workspace_revision"] == 2
    with zipfile.ZipFile(_output(s, output["file_id"])) as archive:
        assert {path: archive.read(path).decode() for path in archive.namelist()} == fixed

    investigation, alternative, refinement = [
        _task_context(request) for request in _content_requests(s)
        if '"discarded_trials":' in request["messages"][-1]["content"]
    ]
    assert "repair_investigation" in investigation
    assert any("This exact change failed verification" in message["content"]
               for request in _content_requests(s) for message in request["messages"] if message["role"] == "tool")
    assert alternative["implementation"] == refinement["implementation"] == {
        "counter.py": ["1 | def count(items): return 0"],
    }
    assert refinement["refine"] is True
    for context in (investigation, alternative, refinement):
        trial, = context["discarded_trials"]
        assert set(trial) == {"checks", "changes", "detail"} and trial["detail"]
        assert trial["changes"][0]["attempted_excerpt"].strip() == _DISCARDED
        check, = trial["checks"]
        assert check["check"] == "suite" and check["status"] == "failed"
        issue, = check["issues"]
        assert issue["line"] == 6 and issue["message"] == "Private falsy diagnostic"
        assert issue["statement"] == "self.assertEqual(count([0, None]), 2)"
        assert "Private discarded console" not in str(context)
    activity = await s.store.agents.events(**owner)
    for marker in (_DISCARDED, "Private falsy diagnostic", "Private discarded console"):
        assert marker not in str(saved) + str(activity) + caplog.text


@pytest.mark.parametrize("combined_passes", [True, False])
async def test_two_individually_insufficient_edits_get_one_combined_trial(
    file_state, tmp_path, monkeypatch, combined_passes,
):
    s = file_state
    files = {
        "counter.py": "def count(items): return 0\n",
        "other.py": "def size(items): return 0\n",
        "test_acceptance.py": (
            "import unittest\nfrom counter import count\nfrom other import size\n"
            "class Scenario(unittest.TestCase):\n"
            "    def test_both(self):\n"
            "        self.assertEqual((count([1]), size([1])), (1, 1))\n"
        ),
    }
    owner = await _create(s, files=files)
    task = await s.store.agents.get(**owner)
    project = {"user_id": owner["user_id"], "project_id": task["project_context"]["project_id"]}
    edits = [{"path": p, "start_line": 1, "end_line": 1,
              "new_text": files[p].rstrip().replace("return 0", "return len(items)")}
             for p in ("counter.py", "other.py")]
    both = {**files, **{edit["path"]: edit["new_text"] + "\n" for edit in edits}}
    s.responses.extend([
        _coding_call(action="test", revision=1), _proposal(), _answer("Check the second caller."),
        _line_proposal(**edits[1]), _answer(json.dumps({"edits": edits})),
    ])
    if combined_passes:
        s.responses.extend([_answer("Fixed both."), _coding_status(), _answer("Reviewed."), _coding_status()])

    async def answer(job):
        assert _snapshot(s.store, **project) == {"revision": 1, "files": files}
        if combined_passes and job["files"] == both:
            return _result(job)
        issue = _issue(test_id="test_acceptance.py::Scenario.test_both", path="test_acceptance.py", line=6)
        return _result(job, **_failed(issues=[issue]))

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert not s.responses
    assert [j["files"] for j in jobs[:4]] == [
        files, {**files, "counter.py": both["counter.py"]}, {**files, "other.py": both["other.py"]}, both,
    ]
    combined, = [_task_context(r) for r in _content_requests(s) if '"refine": true' in r["messages"][-1]["content"]]
    assert [t["changes"][0]["path"] for t in combined["discarded_trials"]] == ["counter.py", "other.py"]
    if combined_passes:
        assert len(jobs) == 5 and jobs[-1]["files"] == both and jobs[-1]["preset"] == "python-acceptance"
        assert saved["status"] == "completed" and saved["outputs"][0]["workspace_revision"] == 2
        assert _snapshot(s.store, **project) == {"revision": 2, "files": both}
    else:
        assert len(jobs) == 4 and saved["status"] == "paused" and not saved.get("outputs")
        assert _snapshot(s.store, **project) == {"revision": 1, "files": files}
