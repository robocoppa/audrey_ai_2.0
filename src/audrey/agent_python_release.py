"""Host checks for an explicitly requested, tested Python workspace ZIP.

The source is decoded as data. Only the isolated worker can run the tests.
A guest's narrative and a model's report never decide whether to publish.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Literal

from audrey.agent_code_snapshots import (
    CodeSnapshotRequest,
    read_code_snapshot,
    render_code_snapshot,
)
from audrey.agent_dispatch import RECENT_WORK_RESULTS
from audrey.agent_scenario_evidence import scenario_problem

_REPAIR_HISTORY = ("tried_repairs", "failed_trials", "rejected_candidates")


def clear_repair_history(check: dict) -> None:
    """Forget both chosen strategies and discarded source for this diagnosis."""
    for key in _REPAIR_HISTORY:
        check.pop(key, None)


def archive_snapshot(snapshot: dict, filename: str) -> tuple[dict, str]:
    """Run against the exact file tree decoded from the deterministic archive."""
    rendered = render_code_snapshot(CodeSnapshotRequest.from_workspace(snapshot["files"], filename=filename))
    files = {item["path"]: item["content"] for item in json.loads(read_code_snapshot(rendered.data))["files"]}
    if files != snapshot["files"]:
        raise ValueError("The packaged source differs from the workspace.")
    return {"revision": snapshot["revision"], "files": files}, rendered.sha256


def passed(receipt: dict | None) -> bool:
    return bool(
        receipt and receipt["status"] == "passed" and receipt["exit_code"] == 0
        and receipt["tests_run"] > 0 and not (receipt["skipped"] or receipt["failures"] or receipt["errors"])
    )


def release_check(record: dict, revision: int) -> dict | None:
    """Return the current pair of results, including failed checks, or None if absent/stale."""
    if not record.get("python_release"):
        return None
    work = next(step for step in record["steps"] if step["id"] == "research")
    check = work.get("release_check")
    suite = record.get("test_result")
    if (not suite or not suite.get("current") or suite["revision"] != revision
            or not check or check["revision"] != revision):
        return None
    return check


def _failure(suite: dict | None, acceptance: dict | None) -> dict | None:
    result = acceptance if passed(suite) else suite
    if (result and result["status"] == "failed" and result["exit_code"] == 1
            and (result["errors"] or result["failures"])):
        return result
    return None


def _failure_signature(result: dict) -> str:
    # A moved line, new timing or different console output is not a new
    # outcome. Clearing one cause can expose a different one at equal counts.
    cases = sorted((i["test_id"], i["kind"], i["exception"], i["path"] or "") for i in result.get("issues", ()))
    key = (result["preset"], result["tests_run"], result["skipped"], result["errors"], result["failures"], cases)
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


def record_release_failure(work: dict, check: dict, suite: dict) -> None:
    """Commit progress with the worker results, independent of reports and checkpoint retention."""
    prior = work.get("release_check", {})
    if prior.get("last_setup_repair"):
        check["last_setup_repair"] = prior["last_setup_repair"]
        if prior["last_setup_repair"] == suite["revision"] and prior.get("setup_argument"):
            check["setup_argument"] = prior["setup_argument"]
    result = _failure(suite, check["acceptance"])
    if not result:
        previous = prior.get("failure")
        if previous and previous["revision"] < suite["revision"]:
            check["failure"] = previous
        if prior.get("outcomes") and not (passed(suite) and passed(check["acceptance"])):
            # A skip, missing test or worker error is not proof of progress.
            check["outcomes"] = prior["outcomes"]
            check["repeats"] = prior.get("repeats", 0)
        return
    check["failure"] = {key: result[key] for key in ("revision", "failures", "errors")}
    seen = prior.get("outcomes", [])
    old = _failure(work.get("test_result"), prior.get("acceptance"))
    if not seen and old:
        # Tasks saved before the coordinator tracked outcomes.
        seen = [_failure_signature(old)]
    key = _failure_signature(result)
    repeats = prior.get("repeats", 0)
    if prior.get("revision") != suite["revision"]:
        repeats = repeats + 1 if key in seen else 0
    elif prior.get("tried_repairs") and old and key == _failure_signature(old):
        # Retesting the same failing snapshot must not reopen exhausted options.
        check.update({name: prior[name] for name in _REPAIR_HISTORY if name in prior})
    check["outcomes"] = [*(item for item in seen if item != key), key][-RECENT_WORK_RESULTS:]
    check["repeats"] = repeats


@dataclass(frozen=True, slots=True)
class ReleaseRepair:
    """The next action follows from a committed test and the current workspace head."""

    action: Literal["test", "repair", "investigate"]
    revision: int
    receipt: dict | None = None
    repeats: int = 0
    tried_repairs: tuple[str, ...] = ()
    independent: bool = False
    allow_fixture_repairs: bool = False
    allow_inline_fixture_repairs: bool = False
    failed_trials: tuple[dict, ...] = field(default=(), repr=False)
    rejected_candidates: tuple[str, ...] = ()


def setup_review_conflict(record: dict, revision: int) -> str | None:
    """A new reviewer assumption alone cannot authorize expanding a successful setup fix."""
    if not record.get("allow_fixture_repairs") or not suite_digest(record, revision):
        return None
    work, review = record["steps"][1:]
    setup = work["release_check"].get("last_setup_repair")
    result = record.get("independent_result")
    if (not setup or not result or not result.get("current") or result["revision"] != revision
            or not _failure(record["test_result"], result)):
        return None
    # Older workers could already have committed a partial repair in Review.
    # Keep that history, but don't treat Resume as permission to keep editing.
    # If Work itself went on to make more changes, normal product repair applies.
    if work.get("coding_edit_revision", setup) != setup:
        return None
    if setup != revision and review.get("coding_edit_revision") != revision:
        return None
    return (
        f"The saved tests and acceptance replay passed at revision {revision}, but independent checks failed. "
        f"The test setup was corrected at revision {setup}. Further edits are on hold. "
        "See Independent checks, then use Change direction to clarify the expected behavior "
        "and which files may change. No verified ZIP was published."
    )


def independent_error_key(issue: dict) -> str:
    """Group identical exceptions across scenarios, keeping distinct messages separate."""
    fields = [issue.get(k) for k in ("path", "line", "exception", "message")]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def independent_diagnosis_required(record: dict, revision: int) -> bool:
    """A reviewer exception is evidence to investigate before editing the Project."""
    result = record.get("independent_result")
    if (not record.get("independent_acceptance") or not result or not result.get("current")
            or result["revision"] != revision or result["status"] != "failed" or not result["errors"]):
        return False
    digest = suite_digest(record, revision)
    if not digest:
        return False
    check = record["steps"][1]["independent_check"]
    diagnosis = check.get("diagnosis")
    source = check.get("source")
    # One known failure must never grant permission for unresolved errors in
    # the same receipt. New receipts invalidate the prior decision on save.
    if (not isinstance(diagnosis, dict) or diagnosis.get("decision") != "product"
            or not source or result["skipped"] or result.get("omitted_issues") != 0
            or sum(i["kind"] == "error" for i in result.get("issues", ())) != result["errors"]):
        return True
    proofs = diagnosis.get("proofs")
    expected = {independent_error_key(i) for i in result["issues"] if i["kind"] == "error"}
    return not (
        isinstance(proofs, dict) and proofs.keys() == expected
        and all(isinstance(value, str) and len(value) == 64 and not set(value) - set("0123456789abcdef")
                for value in proofs.values())
        and type(diagnosis.get("revision")) is int and diagnosis["revision"] == revision
        and digest == check.get("sha256") == diagnosis.get("sha256")
        and hashlib.sha256(source.encode()).hexdigest() == check.get("source_sha256") == diagnosis.get("source_sha256")
        and check.get("receipt") == {k: v for k, v in result.items() if k != "current"}
    )


def independent_write_blocked(record: dict, revision: int) -> bool:
    """Hold writes while qualifying a package or investigating a reviewer error."""
    if not record.get("independent_acceptance"):
        return False
    check = record["steps"][1]["independent_check"]
    if "scenarios" in check:
        receipt = record.get("independent_result")
        if (not receipt or not receipt.get("current") or receipt["revision"] != revision
                or receipt["status"] not in {"failed", "passed"} or scenario_problem(check, receipt)):
            return True
    return independent_diagnosis_required(record, revision)


def release_repair(record: dict, revision: int, stage: str) -> ReleaseRepair | None:
    if not record.get("python_release"):
        return None
    receipt = _failure(record.get("test_result"), record.get("acceptance_result"))
    independent = False
    check = release_check(record, revision)
    if not receipt and stage == "review" and record.get("independent_acceptance"):
        receipt = _failure(record.get("test_result"), record.get("independent_result"))
        if check and receipt:
            if not receipt.get("current") or receipt["revision"] != revision or not suite_digest(record, revision):
                return None
            if setup_review_conflict(record, revision) or independent_write_blocked(record, revision):
                return None
            check = record["steps"][1]["independent_check"]
            independent = True
    if not receipt:
        return None
    if check:
        repeats = check.get("repeats", 0)
        action = "investigate" if repeats or not receipt.get("issues") else "repair"
        allow_setup = (not independent and record.get("independent_acceptance") is True
                       and record.get("allow_fixture_repairs") is True)
        allow_inline = allow_setup and record.get("allow_inline_fixture_repairs") is True
        return ReleaseRepair(action, revision, receipt, repeats, tuple(check.get("tried_repairs", ())),
                             independent, allow_setup, allow_inline,
                             failed_trials=tuple(check.get("failed_trials", ())),
                             rejected_candidates=tuple(check.get("rejected_candidates", ())))
    # An interrupted edit may predate the paired edit + test queue. Never
    # apply an old diagnosis to, or automatically test, another agent's edit.
    active = next(step for step in record["steps"] if step["id"] == stage)
    if receipt["revision"] < revision and active.get("coding_edit_revision") == revision:
        return ReleaseRepair("test", revision)
    return None


def record_independent_failure(check: dict, result: dict) -> None:
    """Count recurring faults across real edits without conflating the two test authors."""
    check.pop("diagnosis", None)
    old = check.get("receipt")
    if result["status"] != "failed" or result["exit_code"] != 1 or not (result["failures"] or result["errors"]):
        clear_repair_history(check)
        return
    previous = check.get("failure")
    key = _failure_signature(result)
    if not old or old["revision"] != result["revision"] or _failure_signature(old) != key:
        clear_repair_history(check)
    seen = check.get("outcomes", [])
    if not previous or previous["revision"] != result["revision"]:
        check["repeats"] = check.get("repeats", 0) + 1 if key in seen else 0
    check["failure"] = {key: result[key] for key in ("revision", "failures", "errors")}
    check["outcomes"] = [*(item for item in seen if item != key), key][-RECENT_WORK_RESULTS:]


def suite_digest(record: dict, revision: int) -> str | None:
    """The packaged suite and root replay passed. Further checks may still be required."""
    check = release_check(record, revision)
    if not check or not passed(record["test_result"]):
        return None
    acceptance = check.get("acceptance")
    if not passed(acceptance) or acceptance["revision"] != revision or acceptance["preset"] != "python-acceptance":
        return None
    return check["sha256"]


def verified_digest(record: dict, revision: int) -> str | None:
    digest = suite_digest(record, revision)
    if not digest:
        return None
    work = next(step for step in record["steps"] if step["id"] == "research")
    if "independent_check" not in work and not record.get("independent_acceptance"):
        return digest  # Legacy assignment started before independent acceptance.
    check = work.get("independent_check") or {}
    result = check.get("receipt")
    source = check.get("source")
    if (not source or check.get("sha256") != digest or not passed(result)
            or result["revision"] != revision or result["preset"] != "python-acceptance"
            or result["tests_run"] < check.get("minimum_tests", 2)
            or scenario_problem(check, result)
            or check.get("source_sha256") != hashlib.sha256(source.encode()).hexdigest()):
        return None
    return digest


def release_approval(record: dict) -> dict | None:
    """Project one saved decision onto the current tested tree without exposing a draft report."""
    if not record.get("require_release_approval"):
        return None
    review = next(step for step in record["steps"] if step["id"] == "review")
    approval = review.get("release_approval")
    if not approval:
        return None
    current = (
        approval["status"] != "invalidated"
        and approval["filename"] == record["python_release"]
        and approval["sha256"] == verified_digest(record, approval["revision"])
        and review.get("approval_direction") == len(record.get("directions", ()))
    )
    return {**approval, "current": current}


def publishable_digest(record: dict, revision: int) -> str | None:
    """Only the owner can authorize publication of this particular tested artifact."""
    if record.get("require_release_approval"):
        approval = release_approval(record)
        if not (approval and approval["current"] and approval["status"] == "approved"
                and approval["revision"] == revision):
            return None
    return verified_digest(record, revision)


def release_problem(suite: dict, acceptance: dict | None) -> str:
    """Describe the check that blocked publication without copying guest output."""
    is_suite = not passed(suite)
    result = suite if is_suite else acceptance
    label = "Python suite" if is_suite else "Separate acceptance run"
    if not result:
        return "The separate acceptance run has no result."
    if result["status"] == "failed" and (result["failures"] or result["errors"]):
        counts = " and ".join(
            f"{count} {word}{'s' if count != 1 else ''}"
            for word, count in (("failure", result["failures"]), ("error", result["errors"])) if count
        )
        timing = " before any tests ran" if not result["tests_run"] else ""
        return f"{label} reported {counts}{timing}."
    if result["skipped"]:
        return f"{label} skipped {result['skipped']} {'check' if result['skipped'] == 1 else 'checks'}."
    if result["status"] == "no_tests":
        return f"{label} found no tests."
    return f"{label} ended with status {result['status']}."


def repair_advice(suite: dict, acceptance: dict | None, *, snapshot: dict) -> str:
    """Trusted checkpoint text, with no guest messages or generated instructions."""
    problem = release_problem(suite, acceptance)
    result = suite if not passed(suite) else acceptance
    if not result:
        return f"{problem} Run the release checks on the current revision."
    if result["status"] == "failed":
        focus = ("Check module loading, imports and setup before changing test cases."
                 if not result["tests_run"] else "Trace the first error or failed assertion to its cause.")
        return (f"{problem} {focus} Inspect the reported line and its dependencies in this revision. "
                "Save a targeted fix, preserve the required assertions and retest the changed revision.")
    # The runner returns no_tests both for zero discoveries and for an
    # entirely skipped run. Only the first case needs test discovery guidance.
    if result["skipped"]:
        return (f"{problem} Resolve skip and expected-failure conditions without removing assertions. "
                "Retest the changed revision.")
    if result["status"] == "no_tests":
        if snapshot["revision"] != result["revision"]:
            return "The workspace changed after test discovery. Check the current revision before editing."
        root = snapshot["files"].get("test_acceptance.py")
        if root is None:
            action = "Create the missing test_acceptance.py at the workspace root."
        elif not root.strip():
            action = "Fill in the empty test_acceptance.py at the workspace root."
        else:
            action = "Read the existing root test_acceptance.py and fix test discovery."
        return (f"{problem} {action} "
                "Define a module-level unittest.TestCase subclass with test_* methods that assert the requested behavior "
                "from a clean start. Save the edit and retest the changed revision.")
    return f"{problem} Check the runner diagnostics and correct the cause."


def verification_report(record: dict, revision: int, report: str) -> str:
    """Only attach worker evidence after the saved download's digest was checked."""
    check = release_check(record, revision)
    acceptance = check["acceptance"]
    counts = (f"**Verified Python ZIP** · Revision {revision} · "
              f"{record['test_result']['tests_run']} tests passed in the full suite · "
              f"{acceptance['tests_run']} passed in a separate acceptance run")
    independent = next(step for step in record["steps"] if step["id"] == "research").get("independent_check")
    if independent and verified_digest(record, revision):
        counts += f" · {independent['receipt']['tests_run']} independent checks passed"
        # Before split scenarios, only a documented launch raised the floor to three.
        if independent.get("require_launch", independent.get("minimum_tests") == 3):
            counts += " including the documented launch"
    counts += " · No skips"
    if independent and (scenarios := independent.get("scenarios")):
        counts += f"\n\nReviewed scenarios · {', '.join(f'`{name}`' for name in scenarios['plan'])}"
    if independent and (independent.get("prior_bindings") or independent.get("scenarios", {}).get("previous_setup")):
        counts += ("\n\nAudrey corrected input construction in the reviewer's temporary checks. "
                   "The correction preserved the assertions and left the Project files unchanged.")
    if setup := check.get("last_setup_repair"):
        counts += f"\n\nAudrey corrected a test setup input at revision {setup}. The repair left all assertions unchanged."
    if failed := check.get("failure"):
        errors = failed["errors"]
        counts += (f"\n\nChecks failed at revision {failed['revision']} "
                   f"({failed['failures']} failed, {errors} error{'s' if errors != 1 else ''}) before passing at revision {revision}.")
    if independent and (failure := independent.get("failure")) and failure["revision"] < revision:
        counts += f"\n\nIndependent checks failed at revision {failure['revision']} before passing at revision {revision}."
    output = acceptance["output"].strip()
    if output:
        # Never let a guest close the Markdown code fence or supply a link.
        output = output.replace("`", "\\u0060")
        shortened = acceptance["truncated"] or len(output.encode()) > 3000
        output = output.encode()[-3000:].decode("utf-8", "ignore")
        label = "Acceptance console (shortened)" if shortened else "Acceptance console"
        counts += f"\n\n{label}\n\n```text\n{output}\n```"
    result = counts + "\n\n" + report
    if len(result.encode()) > 64000:
        marker = "\n\n[Agent report shortened to retain verification results.]"
        result = result.encode()[:64000 - len(marker)].decode("utf-8", "ignore") + marker
    return result
