"""Rebuild a focused Python repair from trusted versions without prior tool history."""
import json

import pytest

from audrey.agent_code_repair import release_repair_context, validated_release_edit
from audrey.tools.dispatch import ToolResult


def _failure(path="test_acceptance.py", line=1, **changes):
    issue = {"path": path, "line": line, "test_id": "test_acceptance.py::Scenario.test_value"}
    return {"revision": 8, "current": True, "status": "failed", "preset": "python-acceptance",
            "issues": [issue], "tests_run": 1, **changes}


async def test_restarted_repair_follows_only_local_imports_and_anchors_on_calls():
    files = {
        "test_acceptance.py": (
            "from pkg.counter import count\n"
            "def test_value():\n" + "    # setup\n" * 300 + "    assert count([1]) == 1\n"
        ),
        "pkg/counter.py": (
            "raise RuntimeError('must not import')\n" + "# padding\n" * 900
            + "def count(items):\n    return 0\n" + "# padding\n" * 900
        ),
        "unrelated.py": "hidden = 0\n",
        "tests/counter.py": "def count(items): return 0\n",
    }
    snapshot = {"revision": 8, "files": files}
    evidence = release_repair_context(snapshot, _failure(line=303), [])
    assert list(evidence["implementation"]) == ["pkg/counter.py"]
    code, = evidence["implementation"]["pkg/counter.py"]
    assert "def count(items)" in code and len(code) <= 6000
    test, = evidence["tests"]["test_acceptance.py"]
    assert "assert count([1])" in test and len(test) <= 1600

    async def validate(path, old):
        edit = {"action": "replace", "path": path, "old_text": old, "new_text": "return len(items)"}
        reply = {"done": True, "done_reason": "stop", "message": {"content": json.dumps(edit)}}
        return await validated_release_edit(reply, snapshot, evidence)

    assert (await validate("pkg/counter.py", "return 0"))["expected_revision"] == 8
    assert not await validate("pkg/counter.py", "raise RuntimeError('must not import')")
    assert not await validate("tests/counter.py", "return 0")
    assert not await validate("test_acceptance.py", "assert count([1]) == 1")


@pytest.mark.parametrize("statement", ["import pkg.reader as reader", "from pkg import reader"])
def test_helper_trace_keeps_call_site_and_imported_module(statement):
    files = {
        "test_acceptance.py": "def test_value(): check()\n",
        "tests/helper.py": f"{statement}\ndef check(): assert reader.VALUE == 1\n",
        "pkg/reader.py": "VALUE = 0\n",
        "extra_test.py": "VALUE = 1\n",
        "other.py": "VALUE = 2\n",
    }
    evidence = release_repair_context({"revision": 8, "files": files}, _failure("tests/helper.py", 2), [])
    assert evidence["implementation"] == {"pkg/reader.py": ["VALUE = 0\n"]}
    assert set(evidence["tests"]) == {"test_acceptance.py", "tests/helper.py"}


def test_fallback_requires_a_small_workspace_and_current_executed_tests():
    files = {"test_acceptance.py": "assert value == 1\n", "tests/helper.py": "value = 2\n", "README.md": "intro"}
    snapshot = {"revision": 8, "files": files}
    assert release_repair_context(snapshot, _failure(), []) is None
    files.update({f"source{i}.py": "value = 0\n" for i in range(3)})
    assert len(release_repair_context(snapshot, _failure(), [])["implementation"]) == 3
    for changes in ({"current": False}, {"revision": 7}, {"tests_run": 0}, {"line": 2}):
        assert release_repair_context(snapshot, _failure(**changes), []) is None
    files["fourth.py"] = "value = 2\n"
    assert release_repair_context(snapshot, _failure(), []) is None


def test_only_three_of_many_referenced_modules_are_quoted():
    files = {f"part{i}.py": "x = 1\n" * 1500 for i in range(10)}
    files["test_acceptance.py"] = "".join(f"import part{i}\n" for i in range(10)) + "assert False\n"
    evidence = release_repair_context({"revision": 8, "files": files}, _failure(line=11), [])
    assert len(evidence["implementation"]) == 3
    assert all(len(windows) == 1 and len(windows[0]) <= 6000 for windows in evidence["implementation"].values())


def test_mixed_failure_sites_include_the_implementation_called_from_tests():
    files = {
        "test_acceptance.py": "from api import render\ndef test_value(): assert render(1) == '1'\n",
        "storage.py": "raise ValueError\n", "api.py": "def render(n): return n\n",
        "other.py": "value = 1\n",
    }
    receipt = _failure(line=2)
    receipt["issues"].insert(0, {"path": "storage.py", "line": 1, "test_id": "test_acceptance.py::test_save"})
    snapshot = {"revision": 8, "files": files}
    focus = release_repair_context(snapshot, receipt, [])
    assert focus["implementation"] == {path: [files[path]] for path in ("storage.py", "api.py")}

    def read(path, *, failed=False, **changes):
        page = {"path": path, "start": 0, "end": len(files[path]), "text": files[path], "revision": 8, **changes}
        return ToolResult("coding_workspace", None, json.dumps(page), 0, failed)

    reads = [
        read("storage.py"), read("api.py", text="def render", end=10), read("other.py", revision=7),
        read("other.py", text="value = 2\n"), read("other.py", failed=True), read("test_acceptance.py"),
    ]
    assert not release_repair_context(snapshot, receipt, reads, require_new_source=True)
    reads.append(read("other.py"))
    updated = release_repair_context(snapshot, receipt, reads, require_new_source=True)
    assert updated["implementation"] == {**focus["implementation"], "other.py": [files["other.py"]]}
