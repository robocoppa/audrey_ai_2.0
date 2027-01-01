"""Freeze requirements, audit a draft, then test prerequisites before exercising a package."""
from __future__ import annotations

import asyncio
import json
import logging

from audrey import agent_review_plan as design
from audrey.agent_dispatch import (
    AgentDispatchStoppedError,
    AgentStalledError,
    agent_tool_execution,
    authorize_agent_tool,
)
from audrey.agent_independent_author import (
    AUDIT_FORMAT,
    _surface,
    _unique_fields,
    audit_verdict,
    author_messages,
)
from audrey.agent_python_release import passed
from audrey.agent_review_bindings import binding_candidates
from audrey.agent_review_scenarios import compile_scenarios
from audrey.agent_scenario_evidence import fingerprint, setup_exceptions
from audrey.agent_test_worker import TestWorkerUnavailableError, run_workspace_tests
from audrey.app_state.transactions import write_transaction

logger = logging.getLogger(__name__)
_TEST = "test_acceptance.py"
_CHANGED = "The saved review plan or tested Project changed. No review result was applied."
_HOLD = (
    "Independent review could not verify the starting conditions. No Project edit or ZIP was authorized. "
    "Use Change direction to clarify how to set up the requested behavior."
)


def is_package(files):
    """Pilot with a regular Python package exposing a separate implementation module."""
    modules, _, _ = _surface(files)
    for path in modules:
        package, _, name = path.rpartition("/")
        if (package and f"{package}/__init__.py" in modules and not name.startswith("_")
                and all(not part.startswith("_") for part in package.split("/"))):
            return True
    return False


async def _plan(messages, generate):
    prompt = design.plan_messages(messages)
    for _ in range(2):
        reply = await generate(prompt, design.PLAN_FORMAT)
        try:
            return design.parse_plan(reply, prompt)
        except ValueError:
            prompt[0]["content"] += ("\nReturn distinct scenarios with unique IDs. Copy each basis exactly "
                                     "from the supplied evidence, using the owner's words where possible.")
    raise AgentStalledError("The reviewer could not ground a test plan in the requirements. Resume to retry.")


async def _draft(messages, files, plan, generate):
    schema = design.body_format(files, plan)
    reason = ""
    previous = None
    rejected = {}
    for _ in range(3):
        prompt = design.body_messages(messages, plan, reason=reason, previous=previous)
        answer = await generate(prompt, schema)
        previous = None
        try:
            if not isinstance(answer, str) or len(answer.encode()) > 32_000:
                raise ValueError("envelope")
            body = json.loads(answer, object_pairs_hook=_unique_fields)
            full, setup, ranges = await asyncio.to_thread(compile_scenarios, body, files, list(plan))
            # Do not ask for a different verdict on the very same program.
            verdict = rejected.get(full)
            if not verdict:
                audit = design.audit_messages(messages, plan, body)
                verdict = audit_verdict(await generate(audit, AUDIT_FORMAT))
            if verdict == "consistent":
                return {"source": full, "setup": setup, "ranges": ranges, "launch": "launch" in body}
            rejected[full] = verdict
            reason, previous = verdict, body
        except (ValueError, RecursionError) as error:
            # Only fixed reasons are allowed back into the author prompt.
            reason = str(error) if str(error) in design._CORRECTIONS else "source"
        logger.info("Agent package review draft rejected reason=%s", reason)
    raise AgentStalledError(
        "The reviewer could not turn the saved scenarios into consistent checks. "
        "Resume to try another draft or use Change direction to revise the requirements."
    )


def _fix_inputs(draft, files, receipt):
    """Only remove a known invalid type wrapper on the reported setup lines."""
    if (receipt["status"] != "failed" or receipt["failures"] or receipt["skipped"]
            or receipt["tests_run"] != len(draft["ranges"]) or receipt.get("omitted_issues") != 0):
        return None
    lines = {}
    for issue in receipt["issues"]:
        if issue["path"] != _TEST or issue["exception"] != "TypeError":
            return None
        lines.setdefault(issue["line"], set()).add(issue["message"])
    repaired = draft["setup"].split("\n")
    full = draft["source"].split("\n")
    remaining = set(lines)
    for candidate in binding_candidates(draft["setup"], files, list(lines)):
        line = candidate["line"]
        kind = candidate["reason"].removesuffix("_alias").capitalize()
        if line not in remaining or not all(msg.startswith(f"Type {kind} cannot be instantiated")
                                            for msg in lines[line]):
            return None
        changes = candidate["source"].split("\n")
        index = line - 1
        if (full[index] != repaired[index] or not any(
                row["setup"][0] <= line <= row["setup"][1] for row in draft["ranges"].values())):
            return None
        full[index] = repaired[index] = changes[index]
        remaining.remove(line)
    if lines and not remaining:
        return {**draft, "source": "\n".join(full), "setup": "\n".join(repaired)}
    return None


def _summary(receipt):
    return {k: receipt[k] for k in ("revision", "status", "tests_run", "failures", "errors", "skipped")}


async def prepare_package_review(store, current, tested, digest, *, clarifications, instructions, generate):
    """Save each decision before use. Resume never asks a model to rewrite an executed check."""
    revision, files = tested["revision"], tested["files"]
    with store._lock:
        live = current()
    work = live["steps"][1]
    state = work["independent_check"].get("scenarios")
    identity = {"version": 1, "revision": revision, "sha256": digest}
    if state is not None and (any(state.get(k) != v for k, v in identity.items())
                              or not state.get("plan")
                              or fingerprint(list(state["plan"].items())) != state.get("plan_digest")):
        raise AgentDispatchStoppedError(_CHANGED)

    def reload():
        record = current()
        pin = record["steps"][1]["independent_check"]
        if pin.get("source") or pin.get("scenarios") != state:
            raise AgentDispatchStoppedError(_CHANGED)
        return record

    def save(**changes):
        nonlocal state
        updated = {**(state or identity), **changes}
        with store._lock, write_transaction(store._conn):
            record = reload()
            record["steps"][1]["independent_check"]["scenarios"] = updated
            store.agents._save(record, revision=False)
        state = updated

    def guard():
        with store._lock:
            reload()

    if state and state.get("blocked"):
        raise AgentStalledError(_HOLD)
    if not state or "draft" not in state:
        try:
            messages = await asyncio.to_thread(
                author_messages, live["objective"], files, directions=live.get("directions", []),
                clarifications=clarifications, instructions=instructions,
                setup_argument=work["release_check"].get("setup_argument"),
            )
            if not state:
                plan = await _plan(messages, generate)
                save(plan=plan, plan_digest=fingerprint(list(plan.items())))
            draft = await _draft(messages, files, state["plan"], generate)
            save(draft=draft, draft_digest=fingerprint(draft))
        except ValueError:
            raise AgentStalledError("Independent review could not prepare the public package interface.") from None

    while True:
        draft = state["draft"]
        if fingerprint(draft) != state["draft_digest"]:
            raise AgentDispatchStoppedError(_CHANGED)
        guard()
        await authorize_agent_tool("coding_workspace")
        async with agent_tool_execution("coding_workspace"):
            try:
                receipt = await run_workspace_tests(
                    {"revision": revision, "files": {**files, _TEST: draft["setup"]}}, guard, acceptance=True,
                )
            except TestWorkerUnavailableError:
                raise AgentStalledError("The Python worker is unavailable. Resume to retry the saved setup.") from None
            if receipt["status"] in ("timeout", "error"):
                raise AgentStalledError("The setup check was interrupted. Resume to retry the saved setup.")
            guard()
            ids = list(state["plan"])
            faults = setup_exceptions(receipt, ids)
            if (passed(receipt) and receipt["tests_run"] == len(ids)) or faults:
                # A genuine constructor fault can still be diagnosed. It must
                # recur in the full suite and pass the independent experiment.
                break
            if "previous_setup" not in state:
                corrected = await asyncio.to_thread(_fix_inputs, draft, files, receipt)
                if corrected:
                    save(previous_setup={"source": draft["setup"], "result": _summary(receipt),
                                         "issues": receipt["issues"]},
                         draft=corrected, draft_digest=fingerprint(corrected))
                    continue
            save(blocked=True, setup_result=_summary(receipt), issues=receipt.get("issues", []))
            raise AgentStalledError(_HOLD)

    details = {k: v for k, v in state.items() if k != "draft"}
    details.update(ranges=draft["ranges"], setup_result=_summary(receipt))
    if faults:
        details["setup_exceptions"] = faults
    with store._lock, write_transaction(store._conn):
        record = reload()
        store.agents.record_independent_check(
            record, revision, digest, draft["source"], require_launch=draft["launch"], scenarios=details,
        )
    return draft["source"]
