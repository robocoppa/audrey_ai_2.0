"""Identity and outcomes of a package review. Only the full module earns release credit."""
from __future__ import annotations

import hashlib
import json

_ROOT = "test_acceptance.py"
_PREFIX = f"{_ROOT}::IndependentChecks.test_"
_LAUNCH = f"{_ROOT}::AudreyCommand.test_documented_launch"


def fingerprint(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def seal(scenarios: dict, source: str, launch: bool) -> str:
    """Include order as well as the requirements, line map and initial setup evidence."""
    return fingerprint([list(scenarios["plan"]), scenarios, source, launch])


def valid_scenarios(check: dict) -> bool:
    if "scenarios" not in check:
        return "scenario_digest" not in check
    details = check["scenarios"]
    source = check.get("source")
    launch = check.get("require_launch")
    if not source or type(launch) is not bool or not isinstance(details, dict) or details.get("version") != 1:
        return False
    plan = details.get("plan")
    setup = details.get("setup_result")
    return bool(
        isinstance(plan, dict) and 2 <= len(plan) <= 5
        and isinstance(details.get("ranges"), dict) and plan.keys() == details["ranges"].keys()
        and isinstance(setup, dict) and setup.get("revision") == details.get("revision")
        and setup.get("tests_run") == len(plan) and setup.get("skipped") == setup.get("failures") == 0
        and ((setup.get("status") == "passed" and setup.get("errors") == 0)
             or (setup.get("status") == "failed" and details.get("setup_exceptions")
                 and setup.get("errors") == len(details["setup_exceptions"])))
        and check.get("minimum_tests") == len(plan) + int(launch)
        and details.get("revision") == check.get("qualification_revision")
        and details.get("sha256") == check.get("qualification_digest")
        and check.get("scenario_digest") == seal(details, source, launch)
    )


def setup_exceptions(receipt: dict, ids: list[str]) -> dict[str, str] | None:
    """Only complete setup errors inside the product can proceed to independent reproduction."""
    if (receipt["tests_run"] != len(ids) or receipt["skipped"] or receipt["failures"]
            or receipt["status"] != "failed" or receipt["exit_code"] != 1
            or receipt.get("omitted_issues") != 0 or not receipt.get("issues")):
        return None
    result = {}
    for issue in receipt["issues"]:
        if (issue["kind"] != "error" or issue["path"] in (None, _ROOT)
                or issue["test_id"] not in {_PREFIX + name for name in ids}):
            return None
        result[issue["test_id"]] = fingerprint(issue)
    return result if len(result) == receipt["errors"] else None


def scenario_problem(check: dict, receipt: dict) -> str | None:
    """Reject lost cases, failed prerequisites and contradictory standalone results."""
    if not valid_scenarios(check):
        return "The saved review scenarios changed."
    if "scenarios" not in check:
        return None
    details = check["scenarios"]
    runs = details["setup_result"]
    if receipt["tests_run"] != check["minimum_tests"] or receipt["skipped"]:
        return "The independent run did not execute every planned scenario exactly once."
    if runs["status"] != "passed" and receipt["revision"] == details["revision"]:
        # A product exception during setup must recur before the ordinary
        # diagnosis flow can even propose an experiment. A flaky pass cannot ship.
        recorded = {i["test_id"]: fingerprint(i) for i in receipt.get("issues", ())}
        faults = details.get("setup_exceptions")
        if not faults or any(recorded.get(k) != v for k, v in faults.items()):
            return "The independent run disagreed with the separate setup run."
    if receipt["status"] == "failed":
        if receipt.get("omitted_issues") != 0 or not receipt.get("issues"):
            return "The worker could not locate every failed scenario."
        for issue in receipt["issues"]:
            if issue["test_id"] == _LAUNCH and not check["require_launch"]:
                return "The worker returned a check outside the saved plan."
            if phase(details, issue) in ("unknown", "setup"):
                return "The independent run could not establish a scenario's starting conditions."
    return None


def phase(details: dict, issue: dict) -> str:
    """Use worker locations, never printed phase labels. A deeper product frame can hide the caller."""
    test = issue["test_id"]
    if test == _LAUNCH:
        return "launch"
    if not test.startswith(_PREFIX) or test[len(_PREFIX):] not in details["ranges"]:
        return "unknown"
    if issue["path"] != _ROOT:
        return "product" if issue["path"] else "unknown"
    for name, (lo, hi) in details["ranges"][test[len(_PREFIX):]].items():
        if lo <= issue["line"] <= hi:
            return name
    return "unknown"
