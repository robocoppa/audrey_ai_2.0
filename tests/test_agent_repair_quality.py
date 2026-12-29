"""Candidate repairs must advance the failing check without losing coverage."""

import pytest
from test_agent_test_receipts import _issue, _receipt

from audrey.agent_repair_quality import repair_rejection
from audrey.app_state.agents import validate_test_receipt

_A = _issue(test_id="tests.py::Count.test_empty")
_B = _issue(test_id="tests.py::Count.test_many")
_C = _issue(test_id="tests.py::Count.test_one", kind="error", exception="ValueError")


def _check(*issues, replay=False, **changes):
    result = _receipt(revision=2, preset="python-acceptance" if replay else "python-unittest", skipped=0)
    if issues:
        result.update(status="failed", exit_code=1, issues=list(issues), omitted_issues=0,
                      failures=sum(i["kind"] == "failure" for i in issues),
                      errors=sum(i["kind"] == "error" for i in issues))
    return validate_test_receipt({**result, **changes}, acceptance=replay)


def _baseline(*receipts, pinned=False):
    record = {
        name: {**item, "revision": 1, "current": True}
        for name, item in zip(("test_result", "acceptance_result", "independent_result"), receipts, strict=False)
    }
    record["steps"] = [{"id": "research", "independent_check": {"source": "private"} if pinned else {}}]
    return record


def test_repair_resolves_a_target_without_masking_another_failure():
    base = _baseline(_check(_A, _B, _C))
    candidate = _check({**_B, "line": 2, "path": "other.py", "message": "changed text"}, _C)
    assert repair_rejection(base, candidate, None, None, target_ids=(_A["test_id"], _B["test_id"])) is None
    assert repair_rejection(base, candidate, None, None, target_ids=(_B["test_id"],))
    assert repair_rejection(base, candidate, None, None, target_ids=("unrelated",))


def test_a_smaller_green_repair_cannot_erase_an_earlier_larger_suite():
    baseline = _baseline(_check(_A, tests_run=2))
    baseline["steps"][0]["minimum_tests"] = 56
    reason = repair_rejection(baseline, _check(tests_run=3), _check(replay=True), None)
    assert "down from 56" in reason
    assert repair_rejection(baseline, _check(tests_run=56), _check(replay=True), None) is None


@pytest.mark.parametrize("issues", [
    [_A, _B, _C], [_A, _A], [{**_B, "exception": "ValueError"}], [{**_C, "kind": "failure"}],
    [{**_B, "test_id": "tests.py::Count.test_private"}],
])
def test_smaller_total_cannot_hide_new_fault_or_duplicate(issues):
    reason = repair_rejection(_baseline(_check(_A, _B, _C)), _check(*issues), None, None)
    assert reason and "private" not in reason and "tests.py" not in reason


@pytest.mark.parametrize("old,new", [
    (_check(_A, failures=2, omitted_issues=1), _check(_A)),
    (_check(_A, _B, _C), _check(_A, failures=2, omitted_issues=1)),
    (_check(status="failed", failures=2, exit_code=1), _check(_A)),
])
def test_incomplete_diagnostics_only_permit_confirmed_success(old, new):
    base = _baseline(old)
    assert repair_rejection(base, new, None, None)
    assert repair_rejection(base, _check(), _check(replay=True), None) is None


@pytest.mark.parametrize("candidate", [
    _check(_B, skipped=1), _check(_B, tests_run=3), _check(_B, revision=1),
    _check(_B, replay=True), _check(status="timeout", exit_code=None),
    _check(status="error", exit_code=1), _check(status="no_tests", tests_run=0, exit_code=5),
])
def test_unusable_candidate_cannot_replace_a_failure(candidate):
    assert repair_rejection(_baseline(_check(_A, _B)), candidate, None, None)


def test_stale_or_green_baseline_cannot_authorize_repair():
    base = _baseline(_check(_A))
    base["test_result"]["current"] = False
    for invalid in (base, {}, _baseline(_check(), _check(replay=True))):
        assert repair_rejection(invalid, _check(), _check(replay=True), None)


@pytest.mark.parametrize("discovery", [
    _check(status="no_tests", tests_run=0, exit_code=5),
    _check({**_C, "test_id": "tests.py::discovery"}, tests_run=0),
])
def test_discovery_must_restore_runnable_tests(discovery):
    base = _baseline(discovery)
    assert repair_rejection(base, discovery, None, None)
    assert repair_rejection(base, _check(_A), None, None) is None
    assert repair_rejection(base, _check(), _check(replay=True), None) is None


def test_restoring_one_module_cannot_mask_unresolved_target_in_another():
    missing = {**_C, "test_id": "tests.py::discovery"}
    other = {**_C, "test_id": "test_extra.py::discovery"}
    base = _baseline(_check(missing, other, tests_run=0))
    assert repair_rejection(base, _check(missing), None, None, target_ids=(missing["test_id"],))


def test_replay_can_reveal_new_failure_but_cannot_be_lost_or_weakened():
    green, replay = _check(), _check(replay=True)
    failing = _check(_A, _B, replay=True)
    base = _baseline(_check(_A))
    assert repair_rejection(base, green, None, None)
    assert repair_rejection(base, green, failing, None) is None
    base = _baseline(green, failing)
    assert repair_rejection(base, _check(_A), None, None)
    assert repair_rejection(base, green, _check(replay=True, tests_run=3), None)
    assert repair_rejection(base, green, _check(_B, replay=True), None) is None
    assert repair_rejection(base, green, replay, None) is None


def test_suite_repair_can_expose_only_a_first_missing_root_replay():
    green = _check()
    missing = _check(replay=True, status="no_tests", tests_run=0, exit_code=5)
    base = _baseline(_check(_A))
    assert repair_rejection(base, green, missing, None, root_replay_missing=True)
    base["python_release"] = "verified.zip"
    assert repair_rejection(base, green, missing, None, root_replay_missing=True) is None
    # An existing but undiscoverable module yields the same receipt.
    assert repair_rejection(base, green, missing, None)
    for invalid in (
        _baseline(_check(_A), _check(replay=True)), _baseline(_check(_A), pinned=True),
        _baseline(_check(_A), _check(_B, replay=True)), _baseline(green),
    ):
        invalid["python_release"] = "verified.zip"
        assert repair_rejection(invalid, green, missing, None, root_replay_missing=True)
    for invalid_result in (
        None, {**missing, "revision": 1}, {**missing, "exit_code": None},
        {**missing, "tests_run": 1, "skipped": 1}, {**missing, "status": "error"},
    ):
        assert repair_rejection(base, green, invalid_result, None, root_replay_missing=True)
    for candidate in (_check(skipped=1), _check(tests_run=3), _check(_B)):
        assert repair_rejection(base, candidate, missing, None, root_replay_missing=True)


def test_only_pinned_independent_checks_must_rerun_after_both_packaged_runs_pass():
    green, replay = _check(), _check(replay=True)
    pinned = _baseline(_check(_A, _B), pinned=True)
    assert repair_rejection(pinned, _check(_A), None, None) is None
    assert repair_rejection(pinned, green, replay, None)
    assert repair_rejection(pinned, green, replay, _check(_A, replay=True)) is None
    assert repair_rejection(_baseline(_check(_A)), green, replay, replay)
    base = _baseline(green, replay, _check(_A, _B, replay=True, tests_run=2), pinned=True)
    assert repair_rejection(base, green, _check(_A, replay=True), None)
    assert repair_rejection(base, green, replay, _check(replay=True, tests_run=1))
    assert repair_rejection(base, green, replay, _check(_C, replay=True))
    assert repair_rejection(base, green, replay, _check(_A, replay=True)) is None
    assert repair_rejection(base, green, replay, replay) is None


def test_focused_repair_must_replay_the_documented_command_and_behavioral_checks():
    green, replay = _check(), _check(replay=True)
    base = _baseline(green, replay, _check(_A, replay=True, tests_run=3), pinned=True)
    base["steps"][0]["independent_check"]["minimum_tests"] = 3
    assert repair_rejection(base, green, replay, _check(replay=True, tests_run=2))
    assert repair_rejection(base, green, replay, _check(replay=True, tests_run=3)) is None
