"""Compare validated worker receipts before saving a proposed Python repair."""

from __future__ import annotations

from collections import Counter

from audrey.agent_python_release import passed
from audrey.agent_scenario_evidence import scenario_problem


def has_run_tests(task: dict) -> bool:
    """A pre-edit baseline or a test of our new source survives a handoff.

    Run again can retain an older test result for display. That result alone
    cannot trigger a handoff or a retest on the new assignment.
    """
    work = task["steps"][1]
    receipt = task.get("test_result")
    return receipt is not None and (
        "baseline_revision" in work
        or ("pre_edit_revision" in work and receipt["revision"] > work["pre_edit_revision"])
    )


def suite_shortfall(work: dict, suite: dict) -> str | None:
    """An empty discovery or truncated run must not erase an earlier execution count."""
    minimum = work.get("minimum_tests", 0)
    executed = max(0, suite["tests_run"] - suite["skipped"])
    if executed < minimum:
        return (f"Only {executed} tests ran without skips, down from {minimum} on this assignment. "
                "Restore the missing tests and check discovery before reporting a pass.")
    return None


def _failures(receipt: dict) -> Counter | None:
    # Ignore shifted lines and guest messages. A test can report several
    # subtest failures, so an increase in multiplicity matters too.
    issues = receipt.get("issues", ())
    if receipt.get("omitted_issues") != 0 or len(issues) != receipt["errors"] + receipt["failures"]:
        return None
    return Counter((i["test_id"], i["kind"], i["exception"]) for i in issues)


def _improvement(before: dict, after: dict, target_ids: tuple[str, ...]) -> str | None:
    if passed(after):
        return None
    if before["status"] == "no_tests":
        return None
    old, new = _failures(before), _failures(after)
    if old is None or new is None:
        return "Incomplete failure details prevent confirming a partial repair."
    # Restoring discovery can expose ordinary failures for the first time.
    if before["tests_run"]:
        if not new <= old:
            return "The repair introduced a new failure."
        if new == old:
            return "The same tests still fail."
    resolved = {case for case, _, _ in old} - {case for case, _, _ in new}
    if (target_ids and resolved.isdisjoint(target_ids)) or (not before["tests_run"] and not resolved):
        return "The targeted tests still fail."
    return None


def repair_rejection(
    baseline: dict, suite: dict, acceptance: dict | None, independent: dict | None,
    *, target_ids: tuple[str, ...] = (), root_replay_missing: bool = False,
) -> str | None:
    """Allow a proven improvement even if the next, newly reached check fails."""
    previous = baseline.get("test_result")
    if not previous:
        return "The repair has no test baseline."
    for step in baseline.get("steps", ()):
        if problem := suite_shortfall(step, suite):
            return problem
    revision = previous["revision"]
    check = next((step["independent_check"] for step in baseline.get("steps", ()) if "independent_check" in step), {})
    pinned = bool(baseline.get("independent_result") or check.get("source"))
    if passed(suite) != (acceptance is not None):
        return "The Python suite and acceptance replay do not match."
    if (pinned and passed(acceptance)) != (independent is not None):
        return "The independent checks do not match the saved test plan."
    if independent and independent["tests_run"] < check.get("minimum_tests", 2):
        return "The repair did not run enough independent checks."
    if independent and (reason := scenario_problem(check, independent)):
        return reason

    improved = False
    for key, preset, after in (
        ("test_result", "python-unittest", suite),
        ("acceptance_result", "python-acceptance", acceptance),
        ("independent_result", "python-acceptance", independent),
    ):
        before = baseline.get(key)
        if after is None:
            if before:
                return "The repair did not reach a previously tested check."
            continue
        if after["revision"] != revision + 1 or after["preset"] != preset:
            return "The test result belongs to another revision or check."
        # A replace-only trial cannot add the missing root module. Keep the
        # suite fix and its no_tests receipt so Work can add the replay next.
        if (key == "acceptance_result" and root_replay_missing and baseline.get("python_release")
                and not before and not pinned and improved and previous["status"] == "failed"
                and after["status"] == "no_tests" and after["exit_code"] == 5
                and not after["tests_run"] and not after["skipped"]):
            continue
        if after["skipped"] or not after["tests_run"]:
            return "The repair skipped tests or ran no tests."
        if not passed(after) and not (
            after["status"] == "failed" and after["exit_code"] == 1
            and (after["errors"] or after["failures"])
        ):
            return "The repair could not be tested successfully."
        if not before:
            continue
        if not before.get("current") or before["revision"] != revision or before["preset"] != preset:
            return "The repair baseline is out of date."
        if after["tests_run"] < before["tests_run"]:
            return "The repair ran fewer tests."
        if passed(before):
            if not passed(after):
                return "A previously passing check failed."
            continue
        if before["status"] not in {"no_tests", "failed"}:
            return "The baseline has no confirmed test failure."
        if reason := _improvement(before, after, target_ids):
            return reason
        improved = True
    return None if improved else "No failing check was repaired."
