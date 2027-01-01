"""Qualify a failing reviewer setup on a frozen archive before opening product edits.

Only the worker runs probes. A probe can establish where an exception came
from, but it can never count as a passing independent suite or edit a Project.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
from collections import Counter

from audrey import agent_review_probe as probe
from audrey.agent_dispatch import (
    AgentDispatchStoppedError,
    AgentStalledError,
    agent_tool_execution,
    authorize_agent_tool,
)
from audrey.agent_independent_author import _surface
from audrey.agent_python_release import (
    independent_diagnosis_required,
    independent_error_key,
    passed,
)
from audrey.agent_review_bindings import binding_candidates
from audrey.agent_test_worker import TestWorkerUnavailableError, run_workspace_tests
from audrey.app_state.transactions import write_transaction

logger = logging.getLogger(__name__)
_TEST = "test_acceptance.py"
_CHANGED = "The tested revision or reviewer evidence changed. No diagnosis was applied."
_HOLD = (
    "Independent review could not establish a product defect. The original checks and Project are retained. "
    "See Independent checks. Use Change direction to clarify the expected behavior or public inputs."
)


def _hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _errors(result):
    return [i for i in result.get("issues", ()) if i["kind"] == "error"]


def _missing_entry(check, files, issue):
    """A documented module launch into a missing package entry is direct archive evidence."""
    if (issue["path"] != _TEST or issue["exception"] != "ImportError"
            or issue["test_id"] != f"{_TEST}::AudreyCommand.test_documented_launch"
            or not check.get("require_launch", check.get("minimum_tests") == 3)):
        return False
    lines = check["source"].split("\n")
    if not 1 <= issue["line"] <= len(lines):
        return False
    _, _, targets = _surface(files)
    for target in targets.get("run_module", ()):
        base = target.replace(".", "/")
        expected = f'runpy.run_module({target!r}, run_name="__main__", alter_sys=True)'
        if (lines[issue["line"] - 1].strip() == expected and f"{base}/__init__.py" in files
                and f"{base}/__main__.py" not in files and f"{base}.py" not in files):
            return True
    return False


def _correction(check, files, issues):
    # Only new, first-use reviewer inputs are eligible. A legacy pin, a
    # product repair or an already qualified scenario cannot be rewritten.
    if ("scenarios" in check or check.get("qualification_version") != 1 or check.get("prior_bindings")
            or check.get("qualification_revision") != check["receipt"]["revision"]
            or check.get("qualification_digest") != check["sha256"]):
        return None
    lines = sorted({i["line"] for i in issues if i["path"] == _TEST and i["exception"] == "TypeError"})
    if not lines:
        return None
    for candidate in binding_candidates(check["source"], files, lines):
        # A call on this line could itself have raised a different TypeError.
        kind = candidate["reason"].removesuffix("_alias").capitalize()
        if all(i["message"].startswith(f"Type {kind} cannot be instantiated")
               for i in issues if i["path"] == _TEST and i["line"] == candidate["line"]):
            return candidate
    return None


def _qualified(before, after, line, minimum):
    """Permit a newly reached failing assertion, never the loss of an existing failure."""
    if (after["tests_run"] != before["tests_run"] or after["tests_run"] < minimum
            or before["skipped"] or after["skipped"]):
        return False
    if not passed(after) and (after["status"] != "failed" or after["exit_code"] != 1
                              or after.get("omitted_issues") != 0 or not after.get("issues")):
        return False
    affected = {i["test_id"] for i in _errors(before) if i["path"] == _TEST and i["line"] == line}
    if not affected:
        return False

    # Subtests can share a test ID. Retain all other observed failures
    # even when a corrected case and an unrelated fault have the same ID.
    def key(issue):
        return issue["test_id"], issue["kind"], independent_error_key(issue)

    original = Counter(key(i) for i in before["issues"]
                       if not (i["kind"] == "error" and i["path"] == _TEST and i["line"] == line))
    observed = Counter(key(i) for i in after.get("issues", ()))
    return (original <= observed
            and all(test in affected for test, _, _ in observed - original)
            and not any(i["test_id"] in affected and i["path"] == _TEST for i in _errors(after)))


async def _design(record, files, issues, clarifications, instructions, generate):
    try:
        messages = await asyncio.to_thread(
            probe.probe_messages, record, files, issues, clarifications=clarifications, instructions=instructions,
        )
        answer = await generate(messages, probe.PROBE_FORMAT)
        candidate = await asyncio.to_thread(probe.prepare_probe, answer, messages, files)
        if candidate:
            source, audit = candidate
            if probe.confirmed(await generate(audit, probe.AUDIT_PROBE_FORMAT)):
                return source
    except (ValueError, RecursionError):
        # Invalid model output or an uninspectable draft grants no edit authority.
        return None
    return None


async def diagnose_independent(
    store, current, tested, digest, *, clarifications, instructions, generate,
):
    """Resume the same control after interruption. Commit only against the original evidence."""
    revision, files = tested["revision"], tested["files"]
    with store._lock:
        live = current()
    check = live["steps"][1]["independent_check"]
    result = check["receipt"]
    source_hash = _hash(check["source"])
    identity = {"revision": revision, "sha256": digest, "source_sha256": source_hash}
    if (source_hash != check.get("source_sha256") or digest != check.get("sha256")
            or result["revision"] != revision or result.get("omitted_issues") != 0
            or result["skipped"] or not _errors(result)):
        raise AgentStalledError(_HOLD)

    expected_pending = check.get("diagnosis", {})
    original = {k: v for k, v in check.items() if k != "diagnosis"}

    def reload():
        record = current()
        pin = record["steps"][1]["independent_check"]
        if (pin.get("diagnosis", {}) != expected_pending
                or {k: v for k, v in pin.items() if k != "diagnosis"} != original):
            raise AgentDispatchStoppedError(_CHANGED)
        return record, pin

    def save(decision, **details):
        nonlocal expected_pending
        with store._lock, write_transaction(store._conn):
            record, pin = reload()
            pin["diagnosis"] = {**identity, "decision": decision, **details}
            store.agents._save(record, revision=False)
        expected_pending = pin["diagnosis"]
        logger.info("Agent review diagnosis task=%s revision=%d decision=%s errors=%d",
                    record["task_id"], revision, decision, result["errors"])
        return record

    def guard():
        with store._lock:
            reload()

    async def run(source):
        guard()
        try:
            response = await run_workspace_tests(
                {"revision": revision, "files": {**files, _TEST: source}}, guard, acceptance=True,
            )
        except TestWorkerUnavailableError as error:
            raise AgentStalledError(f"Review diagnosis interrupted. {error} Resume to retry the saved check.") from None
        if response["status"] in {"timeout", "error"}:
            raise AgentStalledError("Review diagnosis could not finish. Resume to retry the saved check.")
        return response

    pending = expected_pending
    if pending and any(pending.get(k) != v for k, v in identity.items()):
        raise AgentDispatchStoppedError(_CHANGED)
    if pending.get("decision") == "unresolved":
        raise AgentStalledError(_HOLD)

    errors = _errors(result)
    candidate = None
    if not pending or pending.get("decision") == "qualifying":
        candidate = await asyncio.to_thread(_correction, check, files, errors)
        if pending and (not candidate or _hash(candidate["source"]) != pending.get("candidate_sha256")
                        or candidate["line"] != pending.get("line") or candidate["reason"] != pending.get("reason")):
            save("unresolved", reason="candidate_changed")
            raise AgentStalledError(_HOLD)
    if candidate:
        # Execute the exact challenged module with only the input representation
        # corrected. No authoring call can remove a test, action or assertion.
        source = candidate["source"]
        if not pending:
            save("qualifying", candidate_sha256=_hash(source), line=candidate["line"], reason=candidate["reason"])
        await authorize_agent_tool("coding_workspace")
        async with agent_tool_execution("coding_workspace") as event:
            outcome = await run(source)
            if not _qualified(result, outcome, candidate["line"], check.get("minimum_tests", 2)):
                save("unresolved", reason="control_mismatch")
                raise AgentStalledError(_HOLD)
            with store._lock, write_transaction(store._conn):
                record, pin = reload()
                pin["prior_bindings"] = [{**identity, "source": pin["source"], "receipt": result,
                                          "reason": candidate["reason"]}]
                pin["source"] = source
                store.agents._set_independent_result(record, revision, digest, outcome)
                store.agents._save(record)
                store.agents.actions.annotate_workspace_locked(
                    record, action="test", revision=revision, outcome="passed",
                    independent=record["independent_result"], event_seq=event.seq,
                )
            logger.info("Agent review setup corrected task=%s revision=%d errors=%d",
                        record["task_id"], revision, result["errors"])
            return record

    # Probe one distinct failure site at a time. Successful reproductions
    # survive a restart. No single confirmed defect clears unrelated errors.
    groups = {}
    for issue in errors:
        groups.setdefault(independent_error_key(issue), []).append(issue)
    proofs = pending.get("proofs", {})
    for key, issues in groups.items():
        if key in proofs:
            continue
        if all(_missing_entry(check, files, issue) for issue in issues):
            proofs = {**proofs, key: _hash("missing_entry:" + digest + key)}
            continue
        if issues[0]["path"] in (None, _TEST):
            save("unresolved", proofs=proofs, reason="reviewer_error")
            raise AgentStalledError(_HOLD)
        sources = pending.get("probe")
        if sources and pending.get("group") != key:
            raise AgentDispatchStoppedError(_CHANGED)
        if not sources:
            guard()
            sources = await _design(live, files, issues, clarifications, instructions, generate)
            if not sources:
                save("unresolved", proofs=proofs, reason="unsupported")
                raise AgentStalledError(_HOLD)
            save("probing", proofs=proofs, probe=sources, group=key)
        baseline, experiment = sources
        fingerprint = _hash(baseline + "\0" + experiment)
        if not pending.get("control_passed"):
            await authorize_agent_tool("coding_workspace")
            async with agent_tool_execution("coding_workspace"):
                control = await run(baseline)
            if not passed(control) or control["tests_run"] != 1:
                save("unresolved", proofs=proofs, reason="control_failed", probe_sha256=fingerprint)
                raise AgentStalledError(_HOLD)
            save("probing", proofs=proofs, probe=sources, group=key, control_passed=True)
        await authorize_agent_tool("coding_workspace")
        async with agent_tool_execution("coding_workspace"):
            outcome = await run(experiment)
        if not probe.reproduced(outcome, issues[0]):
            save("unresolved", proofs=proofs, reason="not_reproduced", probe_sha256=fingerprint)
            raise AgentStalledError(_HOLD)
        proofs = {**proofs, key: fingerprint}
        pending = {}
        save("investigating", proofs=proofs)
    record = save("product", proofs=proofs)
    if independent_diagnosis_required(record, revision):
        raise AgentStalledError(_HOLD)
    return record
