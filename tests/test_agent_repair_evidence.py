"""Rebuild a focused Python repair from trusted versions without prior tool history."""
import json

import pytest

from audrey.agent_code_repair import (
    release_line_request,
    release_repair_context,
    release_repair_targets,
    validated_line_edit,
    validated_release_edit,
)
from audrey.agent_python_release import ReleaseRepair
from audrey.agent_repair_plan import RepairPlan
from audrey.agent_rounds import AgentRounds
from audrey.tools.dispatch import ToolResult


def _failure(path="test_acceptance.py", line=1, **changes):
    issue = {"path": path, "line": line, "test_id": "test_acceptance.py::Scenario.test_value"}
    return {"revision": 8, "current": True, "status": "failed", "preset": "python-acceptance",
            "issues": [issue], "tests_run": 1, **changes}


def test_repeated_failures_rotate_through_all_available_sites_before_stopping():
    files = {f"part{i}.py": f"value = {i}\n" for i in range(6)}
    snapshot = {"revision": 8, "files": files}
    receipt = _failure(issues=[_failure(path)["issues"][0] for path in files])
    attempted = []
    for repeats in range(1, len(files) + 1):
        plan = RepairPlan(snapshot, ReleaseRepair("investigate", 8, receipt, repeats))
        assert not plan.exhausted(AgentRounds.STALL_THRESHOLD)
        first = next(plan.decisions(after_investigation=False, reads=[]))
        assert first.strategy == "lines"
        attempted.append(first.focus["failures"][0]["example"]["path"])
    assert len(set(attempted)) == len(files)
    last = RepairPlan(snapshot, ReleaseRepair("investigate", 8, receipt, len(files) + 1))
    assert last.exhausted(AgentRounds.STALL_THRESHOLD)


def test_volatile_messages_do_not_reset_a_rejected_decision():
    def decision(message, source):
        snapshot = {"revision": 8, "files": {"api.py": source}}
        receipt = _failure("api.py")
        receipt["issues"][0]["message"] = message
        plan = RepairPlan(snapshot, ReleaseRepair("repair", 8, receipt))
        return next(plan.decisions(after_investigation=False, reads=[]))

    original = decision("elapsed 100 ms", "value = 0")
    assert decision("elapsed 123 ms", "value = 0").key == original.key
    assert decision("elapsed 100 ms", "value = 1").key != original.key


def test_each_proposal_only_targets_cases_at_one_site_including_after_investigation():
    snapshot = {"revision": 8, "files": {
        "api.py": "def read(): return None\n", "helper.py": "value = 0\n",
        "storage.py": "def save(): raise ValueError\n",
    }}
    cases = ["test_read", "test_save", "test_flush"]
    receipt = _failure(issues=[
        {"path": file, "line": 1, "test_id": name}
        for file, name in zip(("api.py", "storage.py", "storage.py"), cases, strict=True)
    ])
    plan = RepairPlan(snapshot, ReleaseRepair("repair", 8, receipt))
    first, numbered, alternate = plan.decisions(after_investigation=False, reads=[])
    page = {"revision": 8, "path": "helper.py", "text": "value = 0\n", "start": 0, "end": 10}
    reads = [ToolResult("coding_workspace", None, json.dumps(page), 0, False)]
    inspected = next(plan.decisions(after_investigation=True, reads=reads))
    assert inspected.strategy == "inspected" and "helper.py" in inspected.focus["implementation"]
    for proposal in (first, numbered, inspected):
        assert len(proposal.focus["failures"]) == 1
        assert proposal.target_ids(receipt) == ["test_flush", "test_save"]
    assert alternate.target_ids(receipt) == ["test_read"]


def _regression_plan(*, historical=True, independent=False, other_caller_changed=False):
    files = {
        "library.py": "class Inventory:\r\n    def __init__(self):\r\n        self.stock = set()\r\n"
                      "        self.enabled = True\r\n        self.count = 0",
        "tests/test_list.py": "from library import Inventory\nitems = Inventory().stock\nitems.append(1)\n",
        "test_total.py": "from library import Inventory\nassert Inventory().total == 0\n",
        "other.py": "def read(): return 0",
        "test_read.py": "from other import read\nassert read() == 1\n",
    }
    old = {**files, "other.py": "# unrelated old text",
           "library.py": "class Inventory:\n    def __init__(self):\n        self.stock = []\n        self.total = 0"}
    if other_caller_changed:
        old["test_total.py"] = "# superseded test"
    receipt = _failure(tests_run=3, issues=[
        {"test_id": f"{path}::Suite.test_case", "path": path, "line": line}
        for path, line in (("tests/test_list.py", 3), ("test_total.py", 2), ("test_read.py", 2))
    ])
    state = ReleaseRepair("repair", 8, receipt, independent=independent)
    return RepairPlan({"revision": 8, "files": files}, state,
                      pre_edit={"revision": 4, "files": old} if historical else None)


@pytest.mark.parametrize("options", [{"historical": False}, {"independent": True}, {"other_caller_changed": True}])
def test_no_regression_group_without_shared_unchanged_callers(options):
    plan = _regression_plan(**options)
    decisions = list(plan.decisions(after_investigation=False, reads=[]))
    assert [d.strategy for d in decisions] == ["grouped", "lines", "lines", "lines"]
    assert all("pre_edit" not in d.focus for d in decisions)


async def test_regression_edits_share_current_coordinates_and_one_changed_dependency():
    plan = _regression_plan()
    decision, *others = plan.decisions(after_investigation=False, reads=[])
    assert decision.strategy == "regression" and others[0].strategy == "grouped"
    assert decision.target_ids(plan.receipt) == [
        "test_total.py::Suite.test_case", "tests/test_list.py::Suite.test_case",
    ]
    request = decision.request({"objective": "Repair."}, [], plan.snapshot)
    assert "unrelated old text" not in str(request) and "test_read.py" not in str(request)
    assert not decision.request({"objective": "keep all constraints " * 20_000}, [], plan.snapshot)
    changes = [
        {"start_line": 5, "end_line": 5, "new_text": "        self.total = 0"},
        {"start_line": 3, "end_line": 3, "new_text": "        # initial\n        self.stock = []\n"},
    ]
    response = {"done": True, "done_reason": "stop", "message": {"content": json.dumps({"edits": changes})}}
    edit = await decision.validate(response, plan.snapshot)
    assert edit["path"] == "library.py" and edit["expected_revision"] == 8
    assert edit["new_text"] == (
        "        # initial\r\n        self.stock = []\r\n        self.enabled = True\r\n        self.total = 0"
    )
    assert not await decision.validate(response, {**plan.snapshot, "revision": 9})
    assert not await decision.validate({**response, "done_reason": "length"}, plan.snapshot)
    for values in ([], changes * 2, [changes[0], {**changes[1], "end_line": 5}],
                   [changes[0], {**changes[1], "new_text": "    def broken("}],
                   [changes[0], {**changes[1], "path": "test_total.py"}],
                   [changes[0], {**changes[1], "end_line": 99}]):
        response["message"]["content"] = json.dumps({"edits": values})
        assert not await decision.validate(response, plan.snapshot)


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


@pytest.mark.parametrize(("tests_run", "caller", "line", "source"), [
    (0, "discovery", 1, "from shop.api import calculate, RATES\n"),
    (12, "discovery", 1, "from shop.api import (\n    RATES as costs,\n    calculate,\n)\n"),
    (3, "Case.test_prices", 3, "class Case:\n    def test_prices(self):\n        from shop.api import RATES\n"),
])
def test_missing_package_export_pins_initializer_and_defining_lines_before_reads(tests_run, caller, line, source):
    path = "tests/test_checkout.py"
    receipt = _failure(path, line, tests_run=tests_run)
    receipt["issues"][0].update(
        test_id=f"{path}::{caller}", kind="error", exception="ImportError",
        message="cannot import name 'RATES' from 'shop.api' (/workspace/shop/api/__init__.py)",
    )
    files = {
        path: source,
        "shop/api/__init__.py": "from .orders import calculate\n",
        "shop/api/pricing.py": "# padding\r\n" * 900 + "RATES: dict = {'a': 1}\r\n",
        "shop/api/other.py": "def f():\n    RATES = 1\n# RATES = 2\ns = '''\nRATES = 3\n'''\n",
        "shop/api/tests/helper.py": "RATES = 4\n",
        "shop/api/test_other.py": "RATES = 5\n",
        "shop/api_v2/pricing.py": "RATES = 6\n",
    }
    reads = []
    for i in range(3):
        key = f"extra{i}.py"
        files[key] = "data = 0\n"
        page = {"revision": 8, "path": key, "text": files[key], "start": 0, "end": len(files[key])}
        reads.append(ToolResult("coding_workspace", None, json.dumps(page), 0, False))
    snapshot = {"revision": 8, "files": files}
    focus, = release_repair_targets(snapshot, receipt, reads)
    assert list(focus["implementation"]) == ["shop/api/__init__.py", "shop/api/pricing.py", "extra2.py"]
    request = release_line_request({}, focus, [], snapshot)
    numbered = json.loads(request["messages"][-1]["content"])["implementation"]
    assert numbered["shop/api/__init__.py"] == ["1 | from .orders import calculate"]
    assert "901 | RATES: dict = {'a': 1}" in numbered["shop/api/pricing.py"][0]
    assert focus["tests"] == {path: [source]}
    assert not list(release_repair_targets({**snapshot, "revision": 9}, receipt, reads))


def test_discovery_import_evidence_requires_actual_import_and_unambiguous_provider():
    files = {"test_acceptance.py": "from shop import RATES\n",
             "shop/__init__.py": "from .items import Item\n",
             "shop/a.py": "RATES = 1\n", "shop/b.py": "RATES = 2\n"}
    snapshot = {"revision": 8, "files": files}
    receipt = _failure(tests_run=0)
    issue = receipt["issues"][0]
    issue.update(test_id="test_acceptance.py::discovery", kind="error", exception="ImportError",
                 message="cannot import name 'RATES' from 'shop' (/workspace/shop/__init__.py)")
    focus = release_repair_context(snapshot, receipt, [])
    assert focus["implementation"] == {"shop/__init__.py": [files["shop/__init__.py"]]}
    for source in ("# from shop import RATES\n", "from shop import Item as RATES\n",
                   "from other import RATES\n", "pass\nfrom shop import RATES\n"):
        files["test_acceptance.py"] = source
        assert release_repair_context(snapshot, receipt, []) is None
    files["test_acceptance.py"] = "from shop import RATES\n"
    issue["message"] = "cannot import name 'RATES' from 'shop' (/workspace/other/__init__.py)"
    assert release_repair_context(snapshot, receipt, []) is None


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


def test_distinct_failure_targets_prioritize_the_failing_call_and_keep_recent_source():
    files = {
        "test_acceptance.py": "from api import setup, parse\nsetup()\nassert parse('yes')\n",
        "api.py": "def setup(): pass\n" + "# padding\n" * 950 + "def parse(s): return False\n",
        "storage.py": "def save(): raise ValueError\n",
        **{f"part{i}.py": f"flag = {i}\n" for i in range(3)},
    }
    snapshot = {"revision": 8, "files": files}
    receipt = _failure(line=3)
    repeated = _failure(path="storage.py")["issues"][0]
    receipt["issues"].extend((repeated, {**repeated, "test_id": "test_acceptance.py::Scenario.test_other"}))
    calls = [
        ToolResult("coding_workspace", None, json.dumps({
            "path": path, "text": text, "revision": 8, "start": 0, "end": len(text),
        }), 0, False)
        for path, text in files.items() if path.startswith("part")
    ]
    first, second = release_repair_targets(snapshot, receipt, calls)
    assert first["failures"] == [{"count": 2, "example": repeated}]
    assert second["failures"] == [{"count": 1, "example": receipt["issues"][0]}]
    assert list(second["implementation"]) == ["api.py", "part2.py", "part1.py"]
    assert "def parse(" in second["implementation"]["api.py"][0]
    assert not list(release_repair_targets(snapshot, {**receipt, "revision": 7}, calls))
    assert not list(release_repair_targets(snapshot, {**receipt, "issues": []}, calls))


def _line_reply(**changes):
    data = {"action": "replace", "path": "api.py", "start_line": 2, "end_line": 2,
            "new_text": "    return len(items)", **changes}
    return {"done": True, "done_reason": "stop", "message": {"content": json.dumps(data)}}


async def test_line_repair_numbers_real_lines_retains_constraints_and_preserves_crlf():
    source = "def count(items):\r\n    total = 0\r\n    return total\r\nraise RuntimeError('never execute')\r\n"
    snapshot = {"revision": 8, "files": {"api.py": source}}
    focus, = release_repair_targets(snapshot, _failure("api.py", 2), [])
    constraints = {"objective": "Repair parsing", "directions": ["keep public API"], "clarifications": ["yes"]}
    inputs = [{"role": "system", "content": "Project guidance"}]
    request = release_line_request(constraints, focus, inputs, snapshot)
    assert request["format"]["title"] == "_LineEdit" and "tools" not in request
    assert request["format"]["properties"]["path"]["enum"] == ["", "api.py"]
    assert request["messages"][1] == inputs[0]
    task = json.loads(request["messages"][-1]["content"])
    assert all(task[key] == value for key, value in constraints.items())
    assert "2 |     total = 0\n3 |     return total" in task["implementation"]["api.py"][0]
    assert focus["implementation"]["api.py"] == [source]
    response = _line_reply(end_line=3, new_text="    n = len(items)\n    return n\n")
    edit = await validated_line_edit(response, snapshot, focus)
    assert edit == {"action": "replace", "expected_revision": 8, "path": "api.py",
                    "old_text": "    total = 0\r\n    return total\r\n",
                    "new_text": "    n = len(items)\r\n    return n\r\n"}
    assert not await validated_line_edit(response, {**snapshot, "revision": 9}, focus)
    assert not release_line_request(constraints, focus, inputs, {**snapshot, "revision": 9})


async def test_line_repair_needs_unique_visible_context_for_repeated_statements():
    source = "def count(items):\n    return 0\n\ndef initial():\n    return 0\n"
    snapshot = {"revision": 8, "files": {"api.py": source}}
    focus = {"revision": 8, "implementation": {"api.py": ["    return 0\n"]}}
    assert not release_line_request({}, focus, [], snapshot)
    assert not await validated_line_edit(_line_reply(), snapshot, focus)
    focus["implementation"]["api.py"] = [source]
    edit = await validated_line_edit(_line_reply(), snapshot, focus)
    assert "def count(" in edit["old_text"]
    assert source.replace(edit["old_text"], edit["new_text"]) == source.replace("0", "len(items)", 1)


async def test_line_repair_excludes_clipped_lines_disjoint_windows_and_tests():
    source = "first = 1\nsecond = 2\nthird = 3\nfourth = 4"
    snapshot = {"revision": 8, "files": dict.fromkeys(("api.py", "tests/help.py", "test_a.py", "a_test.py"), source)}
    focus = {"revision": 8, "implementation": {path: [source[2:26], "fourth = 4"] for path in snapshot["files"]}}
    task = json.loads(release_line_request({}, focus, [], snapshot)["messages"][-1]["content"])
    assert task["implementation"] == {"api.py": ["2 | second = 2", "4 | fourth = 4"]}
    for start, end in ((1, 1), (3, 3), (2, 4), (4, 5), (4, 2)):
        reply = _line_reply(start_line=start, end_line=end, new_text="x = 1")
        assert not await validated_line_edit(reply, snapshot, focus)
    for path in ("tests/help.py", "test_a.py", "a_test.py", "absent.py"):
        assert not await validated_line_edit(_line_reply(path=path, new_text="x = 1"), snapshot, focus)
    eof = await validated_line_edit(_line_reply(start_line=4, end_line=4, new_text="fourth = 5\n"), snapshot, focus)
    assert eof["new_text"] == "fourth = 5"


@pytest.mark.parametrize("changes", [
    {"new_text": "    return 0\n"}, {"new_text": " \n "}, {"new_text": "    return ("},
    {"action": "skip"}, {"start_line": True}, {"end_line": 2.0}, {"old_text": "return 0"},
])
async def test_line_repair_rejects_unchanged_invalid_or_incomplete_replies(changes):
    snapshot = {"revision": 8, "files": {"api.py": "def count(items):\n    return 0\n"}}
    focus, = release_repair_targets(snapshot, _failure("api.py", 2), [])
    assert not await validated_line_edit(_line_reply(**changes), snapshot, focus)
    assert not await validated_line_edit({**_line_reply(), "done_reason": "length"}, snapshot, focus)
