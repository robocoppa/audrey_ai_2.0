"""Real leases and ZIPs with scripted local model replies and isolated worker transport."""
from __future__ import annotations

import copy
import json
import zipfile

import pytest
from test_agent_executor import _answer, _coding_status, _content_requests
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_independent_acceptance import _create, _independent
from test_agent_python_release import _output, _proposal, _result
from test_agent_release_approval import _restart, _unpublished
from test_agent_review_binding_recovery import _BOARD, _BUILDER
from test_agent_test_receipts import _issue
from test_agent_test_worker import _worker
from test_coding_workspaces import _snapshot

from audrey.agent_package_review import is_package
from audrey.agent_python_release import independent_write_blocked, release_repair, verified_digest
from audrey.agent_review_plan import PLAN_FORMAT
from audrey.agent_review_scenarios import compile_scenarios
from audrey.agent_runtime import AgentRuntime
from audrey.agent_scenario_evidence import phase, scenario_problem, valid_scenarios

_TEST = "test_acceptance.py"
_GOAL = "Reads preserve data. Positions on a fresh board start empty."
_FILES = {"board/__init__.py": "from .cells import Board\n", "board/cells.py": _BOARD, _TEST: _BUILDER}
_PLAN = {"scenarios": [
    {"id": "keep", "basis": "Reads preserve data", "given": "One cell holding four",
     "action": "Read the cell", "expected": "Four and the cell remains occupied"},
    {"id": "empty", "basis": "start empty", "given": "An empty board",
     "action": "Check a different cell", "expected": "The board has no such cell"},
]}
_BODY = {
    "keep": {"setup": ["from board.cells import Board, Pos", "board = Board()", "board.record((0, 1), 4)",
                       "self.assertTrue(board.contains((0, 1)))"],
             "action": ["value = board.read((0, 1))"],
             "checks": ["self.assertEqual(value, 4)", "self.assertTrue(board.contains((0, 1)))"]},
    "empty": {"setup": ["from board import Board", "board = Board()", "self.assertFalse(board.contains((0, 1)))"],
              "action": ["present = board.contains((1, 1))"], "checks": ["self.assertFalse(present)"]},
}
_ID = "test_acceptance.py::IndependentChecks.test_keep"


def _reply(data):
    return _answer(json.dumps(data))


def _stored(s, owner):
    with s.store._lock:
        return s.store.agents._load(**owner)


def _pin(s, owner):
    return _stored(s, owner)["steps"][1]["independent_check"]


def _setup_error(job, path, line, **changes):
    issue = _issue(kind="error", path=path, line=line, test_id=_ID, exception="TypeError",
                   message="Type Tuple cannot be instantiated; use tuple() instead")
    issue.update(changes)
    return _independent(job, status="failed", exit_code=1, errors=1, omitted_issues=0, issues=[issue])


def test_scope_covers_public_packages_without_matching_tests_and_single_modules():
    assert is_package(_FILES)
    assert not is_package({"board.py": _BOARD, "tests/__init__.py": "", "tests/helper.py": _BOARD})
    assert not is_package({"board/__init__.py": _BOARD, "board/__main__.py": "", "balance.py": ""})
    assert not is_package({"board/__init__.py": "", "board/_private/data.py": _BOARD})


@pytest.mark.parametrize("interruption", ["none", "plan", "setup", "full", "alias", "audit"])
async def test_only_full_scenarios_can_publish_and_restart_reuses_saved_evidence(
    file_state, tmp_path, monkeypatch, interruption,
):
    s = file_state
    owner = await _create(s, files=_FILES, objective=_GOAL)
    body = copy.deepcopy(_BODY)
    if interruption == "alias":
        body["keep"]["setup"][2] = "board.record(Pos(0, 1), 4)"
    full, setup, ranges = compile_scenarios(_BODY, _FILES, list(_BODY))
    s.responses.append(_reply(_PLAN))
    if interruption == "plan":
        s.responses.extend([_reply({})] * 3)
    else:
        if interruption == "audit":
            invalid = copy.deepcopy(_BODY)
            invalid["keep"]["setup"][-1] = "self.assertFalse(board.contains((0, 1)))"
            s.responses.extend([_reply(invalid), _reply({"verdict": "setup"}), _reply(invalid)])
        s.responses.extend([_reply(body), _reply({"verdict": "consistent"})])

    async def answer(job):
        assert job["revision"] == 1
        source = job["files"][_TEST]
        if source == _BUILDER:
            return _result(job)
        pin = _pin(s, owner)
        meta = pin["scenarios"]
        assert list(meta["plan"]) == list(_BODY)
        if source != full:
            assert "source" not in pin and "setup_result" not in meta
            assert "board.read(" not in source
            if source != setup:
                assert interruption == "alias" and source.replace("Pos(0, 1)", "(0, 1)") == setup
                return _setup_error(job, _TEST, ranges["keep"]["setup"][0] + 2)
        else:
            assert pin["source"] == full and meta["setup_result"]["status"] == "passed"
            assert "independent_result" not in _stored(s, owner)
        if len(jobs) == {"setup": 3, "alias": 4, "full": 4}.get(interruption):
            return {"error": "invalid_result"}
        return _independent(job)

    done = [_answer("Verified."), _coding_status()]
    if interruption in {"none", "audit"}:
        s.responses.extend(done)
    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
        if interruption not in {"none", "audit"}:
            paused = await s.store.agents.get(**owner)
            assert paused["status"] == "paused" and "independent_result" not in paused, paused["error"]
            assert not s.responses
            _unpublished(s, paused)
            assert "plan" in _pin(s, owner)["scenarios"]
            if interruption == "plan":
                assert len(jobs) == 2
                s.responses.extend([_reply(body), _reply({"verdict": "consistent"})])
            before = len(jobs)
            with _restart(s) as runtime:
                await s.store.agents.control(**owner, expected_revision=paused["revision"], action="resume")
                s.responses.extend(done)
                assert await runtime.run_once()
                saved = await s.store.agents.get(**owner)
                record = _stored(s, owner)
            if interruption != "plan":
                assert jobs[before] == jobs[before - 1]
        else:
            saved = await s.store.agents.get(**owner)
            record = _stored(s, owner)
    assert saved["status"] == "completed" and not s.responses, saved["error"]
    assert "keep" in saved["result"] and "empty" in saved["result"]
    assert "draft_digest" not in json.dumps(saved)
    assert saved["independent_result"]["revision"] == 1
    assert [j["files"][_TEST] for j in jobs[-2:]] == ([full, full] if interruption == "full" else [setup, full])
    assert sum(r.get("format") == PLAN_FORMAT for r in _content_requests(s)) == 1
    if interruption == "audit":
        corrections = [json.loads(r["messages"][-1]["content"])["rejected_draft"]
                       for r in _content_requests(s) if "rejected_draft" in r["messages"][-1]["content"]]
        assert corrections == [invalid, invalid]
    pin = record["steps"][1]["independent_check"]
    assert pin["source"] == full and valid_scenarios(pin)
    assert ("previous_setup" in pin["scenarios"]) == (interruption == "alias")
    assert verified_digest(record, 1)
    with zipfile.ZipFile(_output(s, saved["outputs"][0]["file_id"])) as archive:
        assert {n: archive.read(n).decode() for n in archive.namelist()} == _FILES
    for field in ("plan", "ranges", "setup_result"):
        broken = copy.deepcopy(record)
        broken["steps"][1]["independent_check"]["scenarios"][field].clear()
        assert not verified_digest(broken, 1)
    pin["source"] += "# altered"
    assert not valid_scenarios(pin)


@pytest.mark.parametrize("problem", ["precondition", "skipped", "lost", "hidden", "mismatch", "unproven"])
async def test_setup_problems_never_authorize_product_edits(file_state, tmp_path, monkeypatch, problem):
    s = file_state
    owner = await _create(s, files=_FILES, objective=_GOAL)
    s.responses.extend([_reply(_PLAN), _reply(_BODY), _reply({"verdict": "consistent"})])
    full, setup, ranges = compile_scenarios(_BODY, _FILES, list(_BODY))
    if problem == "unproven":
        s.responses.append(_reply({"decision": "unclear", "setup": [], "basis": "", "operation": "", "control": ""}))

    async def answer(job):
        if job["files"][_TEST] == _BUILDER:
            return _result(job)
        if job["files"][_TEST] == setup:
            if problem == "skipped":
                return _independent(job, skipped=1)
            if problem == "precondition":
                issue = _issue(path=_TEST, line=ranges["keep"]["setup"][1], test_id=_ID)
                return _independent(job, status="failed", exit_code=1, failures=1, omitted_issues=0, issues=[issue])
            if problem in {"mismatch", "unproven"}:
                return _setup_error(job, "board/cells.py", 6, message="constructor failed")
            return _independent(job)
        assert job["files"][_TEST] == full
        if problem == "unproven":
            return _setup_error(job, "board/cells.py", 6, message="constructor failed")
        if problem == "hidden":
            issue = _issue(path=_TEST, line=ranges["keep"]["setup"][1], test_id=_ID)
            return _independent(job, status="failed", exit_code=1, failures=1, omitted_issues=0, issues=[issue])
        return _independent(job, tests_run=1 if problem == "lost" else 2)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "paused" and not s.responses, (saved["error"], s.responses)
    assert len(jobs) == (3 if problem in {"skipped", "precondition"} else 4)
    _unpublished(s, saved)
    record = _stored(s, owner)
    assert independent_write_blocked(record, 1)
    assert not release_repair(record, 1, "review") and not verified_digest(record, 1)
    assert _snapshot(s.store, user_id=owner["user_id"], project_id=saved["project_context"]["project_id"]) == {
        "revision": 1, "files": _FILES,
    }
    if problem == "hidden":
        pin = record["steps"][1]["independent_check"]
        assert phase(pin["scenarios"], pin["receipt"]["issues"][0]) == "setup"
        assert scenario_problem(pin, pin["receipt"])
    if problem in {"hidden", "precondition", "mismatch"}:
        async with _worker(tmp_path, monkeypatch, answer) as (retries, _):
            with _restart(s) as runtime:
                await s.store.agents.control(**owner, expected_revision=saved["revision"], action="resume")
                assert await runtime.run_once()
                held = await s.store.agents.get(**owner)
                assert held["status"] == "paused" and held["error"] == saved["error"]
                pin = _pin(s, owner)
                for key in ("source", "scenarios", "scenario_digest", "receipt"):
                    assert pin.get(key) == record["steps"][1]["independent_check"].get(key)
                _unpublished(s, held)
        assert not retries


async def test_product_error_while_building_inputs_needs_a_successful_control_and_reproduction(
    file_state, tmp_path, monkeypatch,
):
    s = file_state
    path = "board/cells.py"
    original = "self.cells[pos] = count"
    broken = 'if count > 3: raise TypeError("bad count")'
    files = {**_FILES, path: _BOARD.replace(original, broken + "\n        " + original)}
    goal = "Store any positive count at a position. " + _GOAL
    owner = await _create(s, files=files, objective=goal)
    full, setup, _ = compile_scenarios(_BODY, files, list(_BODY))
    operation = "board.record((0, 1), 4)"
    probe = {"decision": "compare", "basis": "Store any positive count at a position",
             "setup": ["from board import Board", "board = Board()"],
             "control": "not board.contains((0, 1))", "operation": operation}
    s.responses.extend([
        _reply(_PLAN), _reply(_BODY), _reply({"verdict": "consistent"}),
        _reply(probe), _reply({"verdict": "supported"}),
        _proposal(path=path, old_text=broken + "\n        " + original, new_text=original),
        _answer("Checked."), _coding_status(),
    ])

    async def answer(job):
        source = job["files"][_TEST]
        if source == _BUILDER:
            return _result(job)
        if job["revision"] == 2:
            assert source == full and job["files"][path] == _BOARD
            return _independent(job)
        assert job["files"] == {**files, _TEST: source}
        if source in (setup, full):
            return _setup_error(job, path, 9, message="bad count")
        assert "class Diagnostic(" in source
        assert independent_write_blocked(_stored(s, owner), 1)
        if operation not in source:
            return _independent(job, tests_run=1)
        return {**_setup_error(job, path, 9, message="bad count",
                               test_id=_TEST + "::Diagnostic.test_public_call"), "tests_run": 1}

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, (saved["error"], s.responses)
    assert [j["revision"] for j in jobs] == [1] * 6 + [2] * 3
    assert [j["files"][_TEST] for j in jobs[2:4]] == [setup, full]
    assert operation not in jobs[4]["files"][_TEST] and operation in jobs[5]["files"][_TEST]
    assert verified_digest(_stored(s, owner), 2)
