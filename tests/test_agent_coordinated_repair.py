"""A read-only workflow can require more than one implementation edit to fix."""
from __future__ import annotations

import json
import zipfile

import pytest
from test_agent_executor import _answer, _coding_status, _content_requests
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_independent_acceptance import _authors, _create, _independent
from test_agent_python_release import _output, _result
from test_agent_test_receipts import _issue
from test_agent_test_worker import _worker

from audrey.agent_code_repair import coordinated_target, validated_line_edit
from audrey.agent_runtime import AgentRuntime

_BUILDER = """import unittest
from catalog import first

class BuilderOnly(unittest.TestCase):
    def test_first(self):
        self.assertEqual(first([7]), 7)
"""
_REVIEWER = """import unittest
from catalog import first
from display import preview

class ReadOnly(unittest.TestCase):
    def test_forward(self):
        data = [3, 4, 5]
        first(data)
        preview(data)
        self.assertEqual(data, [3, 4, 5])
    def test_backward(self):
        data = [4, 5]
        preview(data)
        first(data)
        self.assertEqual(data, [4, 5])
"""
_FILES = {
    "test_acceptance.py": _BUILDER,
    "catalog.py": "from core import consume\ndef first(data):\n    return consume(data)\n",
    "display.py": "from core import consume\ndef preview(data):\n    return str(consume(data))\n",
    "core.py": "def consume(items):\n    return items.pop(0)\n",
    "extra.py": "def other(): pass\n",
    "tests/support.py": "def first(values): return values[0]\n",
}
_ISSUES = [_issue(test_id=f"test_acceptance.py::ReadOnly.test_{name}", path="test_acceptance.py", line=line)
           for name, line in (("forward", 10), ("backward", 15))]
_FAIL = {"status": "failed", "failures": 2, "issues": _ISSUES, "exit_code": 1, "omitted_issues": 0}
_EDITS = [{"path": path, "start_line": 3, "end_line": 3, "new_text": replacement}
          for path, replacement in (("catalog.py", "    return consume(data.copy())"),
                                    ("display.py", "    return str(consume(data.copy()))"))]


async def test_review_repairs_both_callers_together_and_retests_before_publishing(file_state, tmp_path, monkeypatch):
    s = file_state
    owner = await _create(s, files=_FILES, objective="Keep first and preview read-only. Preserve consume.")
    s.responses.extend([
        _answer(json.dumps({"source": _REVIEWER})), _answer(json.dumps({"edits": _EDITS})),
        _answer("Both callers leave the list intact."), _coding_status(),
    ])

    async def answer(job):
        if job["files"]["test_acceptance.py"] == _BUILDER:
            return _result(job)
        fixed = all("data.copy()" in job["files"][edit["path"]] for edit in _EDITS)
        return _independent(job, **({} if fixed else _FAIL))

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed", (saved["error"], s.responses)
    assert not s.responses and len(_authors(s)) == 1
    request, = [r for r in _content_requests(s) if "edits" in r.get("format", {}).get("properties", {})]
    body = json.loads(request["messages"][-1]["content"])
    assert len(body["failures"]) == 2 and body["tests"] == {"test_acceptance.py": [_REVIEWER]}
    assert set(body["implementation"]) == {"catalog.py", "display.py", "core.py"}
    assert "3 |     return consume(data)" in body["implementation"]["catalog.py"][0]
    assert "BuilderOnly" not in str(request)
    assert "Keep first and preview read-only" in body["objective"]
    assert [(j["revision"], j["preset"]) for j in jobs] == [
        (revision, preset) for revision in (1, 2)
        for preset in ("python-unittest", "python-acceptance", "python-acceptance")
    ]
    fixed = {path: content.replace("consume(data)", "consume(data.copy())") for path, content in _FILES.items()}
    for tree, (suite, replay, checks) in ((_FILES, jobs[:3]), (fixed, jobs[3:])):
        assert suite["files"] == replay["files"] == tree
        assert checks["files"] == {**tree, "test_acceptance.py": _REVIEWER}
    output, = saved["outputs"]
    assert output["workspace_revision"] == 2
    with zipfile.ZipFile(_output(s, output["file_id"])) as archive:
        assert {p: archive.read(p).decode() for p in archive.namelist()} == fixed


def _focus():
    snapshot = {"revision": 1, "files": {**_FILES, "test_acceptance.py": _REVIEWER}}
    receipt = {"revision": 1, "current": True, "preset": "python-acceptance", **_FAIL}
    return coordinated_target(snapshot, receipt)


def test_shared_helper_precedes_large_setup_module_and_unstructured_errors_fall_back():
    files = {**_FILES, "test_acceptance.py": _REVIEWER + "\nprepare()\n"}
    files["core.py"] += "#" + "x" * 5000
    files["bootstrap.py"] = "def prepare(): pass\n#" + "x" * 20000
    snapshot = {"revision": 1, "files": files}
    receipt = {"revision": 1, "current": True, "preset": "python-acceptance", **_FAIL}
    focus = coordinated_target(snapshot, receipt)
    assert set(focus["implementation"]) == {"catalog.py", "display.py", "core.py"}
    receipt.pop("issues")
    assert coordinated_target(snapshot, receipt) is None


@pytest.mark.parametrize("bad", [
    {"path": "extra.py"}, {"path": "tests/support.py"}, {"path": "test_acceptance.py"},
    {"path": "new.py"}, {"start_line": 4, "end_line": 4}, {"path": "catalog.py"},
    {"new_text": "    return ("}, {"new_text": "    return str(consume(data))"}, {"new_text": " "},
])
async def test_one_invalid_range_rejects_entire_proposal(bad):
    response = _answer(json.dumps({"edits": [_EDITS[0], {**_EDITS[1], **bad}]}))
    assert await validated_line_edit(response, {"revision": 1, "files": _FILES}, _focus()) is None


async def test_revision_bound_and_single_path_uses_existing_replace_protocol():
    snapshot = {"revision": 1, "files": _FILES}
    response = _answer(json.dumps({"edits": _EDITS[:1]}))
    assert await validated_line_edit(response, {**snapshot, "revision": 2}, _focus()) is None
    assert await validated_line_edit({**response, "done_reason": "length"}, snapshot, _focus()) is None
    assert await validated_line_edit(_answer('{"edits":[]}'), snapshot, _focus()) is None
    edit = await validated_line_edit(response, snapshot, _focus())
    assert edit == {"action": "replace", "expected_revision": 1, "path": "catalog.py",
                    "old_text": "    return consume(data)\n", "new_text": "    return consume(data.copy())\n"}
