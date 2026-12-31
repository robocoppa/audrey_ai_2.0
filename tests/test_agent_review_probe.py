"""A diagnosis must reproduce an error with a valid control before any Project trial."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest
from test_agent_executor import _answer, _coding_status, _content_requests
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_independent_acceptance import _BUILDER, _FILES, _create, _independent
from test_agent_python_release import _proposal, _result
from test_agent_release_approval import _restart, _unpublished
from test_agent_test_receipts import _issue
from test_agent_test_worker import _worker

from audrey import agent_review_probe as probe
from audrey.agent_review_diagnosis import _correction, _qualified
from audrey.agent_runtime import AgentRuntime

_OBJECTIVE = "Count arbitrary finite iterables, including empty generators."
_REVIEWER = """import unittest
from counter import count

class User(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(count(iter([])), 0)
    def test_single(self):
        self.assertEqual(count(iter([1])), 1)
"""
_TEST = "test_acceptance.py"
_BAD = "def count(items):\n    return len(items)  # IMPLEMENTATION"
_GOOD = _BAD.replace("len(items)", "sum(1 for _ in items)")
_TREE = {**_FILES, "counter.py": _BAD}
_PLAN = {
    "decision": "compare", "basis": "arbitrary finite iterables",
    "setup": ["from counter import count", "items = iter([3])"],
    "control": "count([3]) == 1", "operation": "count(items)",
}
_FALLBACK = {"decision": "unclear", "basis": "", "setup": [], "control": "", "operation": ""}
_ACTION = "Diagnostic.test_public_call"


def _error(case, **changes):
    return _issue(**{
        "kind": "error", "exception": "TypeError", "test_id": f"{_TEST}::{case}",
        "path": "counter.py", "line": 2, "message": "object of type list_iterator has no len()", **changes,
    })


def _errors(job, *issues):
    return _independent(job, tests_run=2, status="failed", exit_code=1,
                        errors=len(issues), omitted_issues=0, issues=list(issues))


def _context():
    return probe.probe_messages(
        {"objective": _OBJECTIVE, "steps": [{}, {"independent_check": {"source": _REVIEWER}}]},
        _TREE, [_error("User.test_empty")], clarifications=[], instructions="",
    )


@pytest.mark.parametrize("change", [
    {"basis": "a fabricated API contract"}, {"decision": "approve"}, {"operation": "count(items); pass"},
    {"control": "True"}, {"operation": "items.clear()"}, {"operation": "count.__call__(items)"},
    {"operation": "self.fail()"}, {"operation": "del items"}, {"control": "count([3])\n"},
    {"operation": "count(count([3]))"}, {"setup": [*_PLAN["setup"], "self = items"]},
    {"operation": "count(items[0])"}, {"operation": "count(*items)"}, {"operation": "count(**items)"},
    {"setup": ["import subprocess", *_PLAN["setup"]]},
    {"setup": ["from counter import count", "items = iter([3])", "count.value = True"]},
    {"setup": ["from test_acceptance import count", "items = iter([3])"]},
])
def test_invalid_proposal_cannot_change_the_trial(change):
    with pytest.raises(ValueError):
        probe.prepare_probe(json.dumps({**_PLAN, **change}), _context(), _TREE)


def test_operation_must_be_shared_by_the_affected_cases_or_their_helpers():
    messages = _context()
    data = json.loads(messages[-1]["content"])
    data["affected_tests"].append("test_acceptance.py::User.test_single")
    data["reviewer"] = _REVIEWER.replace("count(iter([1]))", "self._sample()") + """
    def _sample(self):
        return count(iter([1]))
"""
    messages[-1]["content"] = json.dumps(data)
    assert probe.prepare_probe(json.dumps(_PLAN), messages, _TREE)
    data["reviewer"] = data["reviewer"].replace("return count(iter([1]))", "return other([1])")
    messages[-1]["content"] = json.dumps(data)
    with pytest.raises(ValueError):
        probe.prepare_probe(json.dumps(_PLAN), messages, _TREE)


def test_generated_control_and_experiment_in_fresh_interpreters(tmp_path):
    # Execute only this trusted fixture and fixed proposal, never a live model reply.
    sources, _ = probe.prepare_probe(json.dumps(_PLAN), _context(), _TREE)
    library = tmp_path / "counter.py"
    library.write_text(_BAD)
    check = tmp_path / _TEST

    def exercise(source):
        check.write_text(source)
        command = ("import sys,unittest; sys.path.insert(0, '.'); "
                   "unittest.main(module='test_acceptance')")
        return subprocess.run([sys.executable, "-I", "-S", "-B", "-c", command], text=True,
                              cwd=tmp_path, env={}, capture_output=True, timeout=5)

    control, experiment = sources
    assert exercise(control).returncode == 0
    failure = exercise(experiment)
    assert failure.returncode == 1 and "TypeError" in failure.stderr and "errors=1" in failure.stderr
    library.write_text("def count(items): raise TypeError('broken control')")
    repeated = exercise(experiment)
    assert repeated.returncode == 1 and "failures=1" in repeated.stderr
    assert "Control did not complete" in repeated.stderr
    library.write_text(_GOOD)
    assert exercise(experiment).returncode == 0


def test_control_cannot_hide_an_assertion_or_short_run():
    job = {"revision": 1, "preset": "python-acceptance"}
    disputed = _error("User.test_empty", path=_TEST, line=6)
    original = _errors(job, disputed)
    new = _independent(job, status="failed", exit_code=1, failures=1, issues=[
        _issue(test_id=disputed["test_id"], line=10, path=_TEST),
    ], omitted_issues=0)
    assert _qualified(original, new, 6, 2)
    assert not _qualified(original, {**new, "skipped": 1}, 6, 2)
    assert not _qualified(original, {**new, "tests_run": 1}, 6, 2)
    assert not _qualified(original, _errors(job, disputed), 6, 2)
    mixed = {**original, "issues": [disputed, _issue()], "failures": 1}
    assert not _qualified(mixed, _independent(job), 6, 2)
    assert not _qualified(mixed, new, 6, 2)
    assert not _qualified(original, _errors(job, _error("User.test_single")), 6, 2)
    same_id = _errors(job, disputed, _error("User.test_empty"))
    assert not _qualified(same_id, _independent(job), 6, 2)


def test_legacy_completed_and_changed_archives_are_not_eligible_for_rebinding():
    from test_agent_review_binding_recovery import _BOARD
    from test_agent_review_binding_recovery import _REVIEWER as _BOARD_CHECKS

    line = next(i for i, row in enumerate(_BOARD_CHECKS.splitlines(), 1) if "Pos(0, 1)" in row)
    issues = [_error("BoardChecks.test_value", path=_TEST, line=line,
                     message="Type Tuple cannot be instantiated; use tuple() instead")]
    pin = {"receipt": {"revision": 4}, "sha256": "x", "source": _BOARD_CHECKS}
    files = {"board.py": _BOARD}
    assert not _correction(pin, files, issues)
    pin.update(qualification_version=1, qualification_digest="x", qualification_revision=4)
    assert _correction(pin, files, issues)
    assert not _correction({**pin, "prior_bindings": [1]}, files, issues)
    assert not _correction({**pin, "sha256": "y"}, files, issues)
    assert not _correction({**pin, "qualification_revision": 3}, files, issues)


@pytest.mark.parametrize("outcome", [
    "confirmed", "ambiguous", "audit_rejected", "unrelated", "control_failed", "not_reproduced", "retry",
    "different_message",
])
async def test_only_a_confirmed_experiment_permits_a_real_repair(file_state, tmp_path, monkeypatch, outcome):
    s = file_state
    owner = await _create(s, files=_TREE, objective=_OBJECTIVE)
    s.responses.extend([
        _answer(json.dumps({"source": _REVIEWER})),
        _answer(json.dumps(_FALLBACK if outcome == "ambiguous" else _PLAN)),
    ])
    if outcome != "ambiguous":
        s.responses.append(_answer(json.dumps({"verdict": "unclear" if outcome == "audit_rejected" else "supported"})))
    expected, _ = probe.prepare_probe(json.dumps(_PLAN), _context(), _TREE)

    async def answer(job):
        source = job["files"][_TEST]
        if source == _BUILDER:
            return _result(job)
        if source == _REVIEWER:
            if job["files"]["counter.py"] == _GOOD:
                return _independent(job)
            return _errors(job, _error("User.test_empty"), _error("User.test_single"))
        assert job["files"]["counter.py"] == _BAD
        if source == expected[0]:
            assert len(jobs) == 4
            if outcome == "control_failed":
                return {**_errors(job, _error(_ACTION)), "tests_run": 1}
            return _independent(job, tests_run=1)
        assert source == expected[1]
        if outcome == "retry" and len(jobs) == 5:
            return _independent(job, tests_run=0, status="timeout", exit_code=None)
        if outcome == "not_reproduced":
            return _independent(job, tests_run=1)
        issue = _error(_ACTION, line=1 if outcome == "unrelated" else 2)
        if outcome == "different_message":
            issue["message"] = "object of type int has no len()"
        return {**_errors(job, issue), "tests_run": 1}

    repair = [_proposal(path="counter.py", old_text="return len(items)", new_text="return sum(1 for _ in items)"),
              _answer("Reviewed."), _coding_status()]
    if outcome == "confirmed":
        s.responses.extend(repair)
    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
        saved = await s.store.agents.get(**owner)
        assert not s.responses, saved["error"]
        if outcome == "retry":
            assert saved["status"] == "paused" and saved["independent_result"]["errors"] == 2
            with _restart(s) as runtime:
                await s.store.agents.control(**owner, expected_revision=saved["revision"], action="resume")
                s.responses.extend(repair)
                assert await runtime.run_once()
                saved = await s.store.agents.get(**owner)
                assert jobs[4] == jobs[5]
        elif outcome != "confirmed":
            assert saved["status"] == "paused" and "could not establish" in saved["error"]
            assert all(job["revision"] == 1 for job in jobs)
            assert len(jobs) == {"ambiguous": 3, "audit_rejected": 3, "control_failed": 4}.get(outcome, 5)
            assert saved["independent_result"]["errors"] == 2
            assert "diagnosis" not in json.dumps(saved)
            _unpublished(s, saved)
            # Resume does not turn an inconclusive result into an implementation change.
            with _restart(s) as runtime:
                await s.store.agents.control(**owner, expected_revision=saved["revision"], action="resume")
                assert await runtime.run_once()
                assert (await s.store.agents.get(**owner))["status"] == "paused"
                assert not s.responses
            return
        assert saved["status"] == "completed" and not s.responses, saved["error"]
        assert jobs[-1]["files"] == {**_TREE, "counter.py": _GOOD, _TEST: _REVIEWER}
        assert saved["independent_result"]["revision"] == 2
        assert saved["independent_result"]["tests_run"] == 2
        request, = [r for r in _content_requests(s) if r.get("format") == probe.PROBE_FORMAT]
        assert "IMPLEMENTATION" not in str(request) and "BuilderOnly" not in str(request)
        assert json.loads(request["messages"][-1]["content"])["affected"] == 2
