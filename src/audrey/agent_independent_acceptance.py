"""Independent user scenarios for verified Python releases.

The reviewer has no tools. Its test module is fixed before the first run.
Only the isolated worker sees the disposable overlay as executable input.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from audrey.agent_coding_context import release_repair_source, test_result_context
from audrey.agent_dispatch import (
    AgentDispatchStoppedError,
    AgentStalledError,
    agent_tool_execution,
    authorize_agent_tool,
)
from audrey.agent_independent_author import (
    AUDIT_FORMAT,
    ChallengeRejectedError,
    audit_messages,
    audit_verdict,
    author_format,
    author_messages,
    parse_challenge,
)
from audrey.agent_python_release import (
    archive_snapshot,
    release_repair,
    setup_review_conflict,
    suite_digest,
    verified_digest,
)
from audrey.agent_test_worker import TestWorkerUnavailableError, run_workspace_tests
from audrey.agent_tool_authority import require_agent_tool_authority
from audrey.app_state.agents import CODING_PERMISSIONS
from audrey.app_state.transactions import write_transaction

logger = logging.getLogger(__name__)
_ROOT_TEST = "test_acceptance.py"
_CHANGED = "The Project changed during independent checks. Review the latest source before exporting."
_REPAIR = (
    "Use independent_checks to reproduce the failure. Fix the implementation against the owner's requirements "
    "and documented usage. Preserve the public interface and all tests. Audrey will rerun the fixed checks."
)


def independent_snapshot(snapshot: dict, source: str) -> dict:
    """Run only this test module. The original suite and ZIP keep the builder's bytes."""
    return {"revision": snapshot["revision"], "files": {**snapshot["files"], _ROOT_TEST: source}}


def independent_problem(record: dict) -> tuple[str, str]:
    result = record["independent_result"]
    count = result["failures"] + result["errors"]
    problem = f"Independent checks found {count} problem{'s' if count != 1 else ''}."
    return problem, f"{problem} {_REPAIR}"


def independent_context(record: dict, snapshot: dict) -> dict:
    """Give repair the actual failure location, never a pointer into the builder's test."""
    result = record["independent_result"]
    view = test_result_context(snapshot, result)
    if source := release_repair_source(snapshot, result, None):
        view["failed_excerpt"] = source
    if "failure_locations" in view:
        view["failure_locations"] = [item for item in view["failure_locations"] if item["path"] != _ROOT_TEST]
    view["test_origin"] = (
        "Here test_acceptance.py is the reviewer's isolated check, outside the Project. "
        "Do not look for those lines in the Project's own test_acceptance.py."
    )
    return view


async def _author(
    record: dict, files: dict, *, clarifications: list, instructions: str,
    generate: Callable[[list[dict], dict], Awaitable[str]],
) -> tuple[str, bool]:
    # Retry only drafts that have never been run. Once pinned, a failing check
    # must drive a product repair, never a replacement set of easier checks.
    rejection = None
    prior_draft = ""
    for attempt, cases in enumerate((False, False, True), 1):
        schema = author_format(files, cases=cases)
        try:
            messages = await asyncio.to_thread(
                author_messages, record["objective"], files, directions=record.get("directions", []),
                clarifications=clarifications, instructions=instructions,
                setup_argument=record["steps"][1]["release_check"].get("setup_argument"),
                correction=rejection.reason if rejection else "", cases=cases, prior_draft=prior_draft,
            )
        except ChallengeRejectedError as error:
            raise AgentStalledError(f"Independent review paused. {error} The saved source is retained.") from None
        except ValueError:
            raise AgentStalledError(
                "The independent reviewer could not prepare a bounded view of the public interfaces. "
                "The saved source is retained. No verified ZIP was published."
            ) from None
        response = await generate(messages, schema)
        prior_draft = ""
        try:
            source = await asyncio.to_thread(parse_challenge, response, files=files, cases=cases)
            if audit := await asyncio.to_thread(audit_messages, messages, response):
                verdict = audit_verdict(await generate(audit, AUDIT_FORMAT))
                if verdict != "consistent":
                    prior_draft = response
                    raise ChallengeRejectedError(verdict)
            return source, "launch" in schema["required"]
        except ChallengeRejectedError as error:
            rejection = error
            logger.warning("Agent independent draft rejected task=%s draft=%d reason=%s",
                           record["task_id"], attempt, error.reason)
        except ValueError:
            raise AgentStalledError(
                "Independent review could not inspect the draft. Saved work is retained. Resume to retry."
            ) from None
    raise AgentStalledError(
        f"Independent review paused before execution. {rejection} "
        "Saved work is retained. Resume to retry before publishing."
    )


async def ensure_independent_checks(
    *, app, principal, task: dict, snapshot: dict, digest: str, clarifications: list, instructions: str,
    generate: Callable[[list[dict], dict], Awaitable[str]],
) -> dict:
    """Recover from the saved pin or receipt. Never regenerate after a behavioral failure."""
    store = app.state.application_store
    revision = snapshot["revision"]

    def current():
        record = require_agent_tool_authority(
            app, principal, task, stages={"review"}, unavailable_message="Independent review is unavailable.",
        )
        if (not record.get("independent_acceptance") or "test" not in record.get("coding_permissions", CODING_PERMISSIONS)
                or suite_digest(record, revision) != digest):
            raise AgentDispatchStoppedError(_CHANGED)
        return record

    def check_current():
        with store._lock:
            current()

    with store._lock:
        live = current()
        if conflict := setup_review_conflict(live, revision):
            raise AgentStalledError(conflict)
        if verified_digest(live, revision) or release_repair(live, revision, "review"):
            return live
        pin = live["steps"][1]["independent_check"]
    # The model only sees the saved public surface. Reconstruct the exact
    # tree before placing the reviewer module in a separate disposable copy.
    tested, sha256 = await asyncio.to_thread(archive_snapshot, snapshot, live["python_release"])
    if sha256 != digest:
        raise AgentDispatchStoppedError(_CHANGED)
    source = pin.get("source")
    if not source:
        check_current()
        source, require_launch = await _author(
            live, tested["files"], clarifications=clarifications, instructions=instructions, generate=generate,
        )
        with store._lock, write_transaction(store._conn):
            store.agents.record_independent_check(current(), revision, digest, source, require_launch=require_launch)

    await authorize_agent_tool("coding_workspace")
    async with agent_tool_execution("coding_workspace") as event:
        try:
            receipt = await run_workspace_tests(independent_snapshot(tested, source), check_current, acceptance=True)
        except TestWorkerUnavailableError as error:
            raise AgentStalledError(
                f"Independent checks could not finish at revision {revision}. {error} "
                "The checks are saved. Resume to retry."
            ) from None
        with store._lock, write_transaction(store._conn):
            record = current()
            store.agents.record_independent_check(record, revision, digest, source, receipt)
            receipt = record["independent_result"]
            store.agents.actions.annotate_workspace_locked(
                record, action="test", revision=revision, outcome="passed", independent=receipt, event_seq=event.seq,
            )
            live = current()
        if conflict := setup_review_conflict(live, revision):
            raise AgentStalledError(conflict)
        if not verified_digest(live, revision) and not release_repair(live, revision, "review"):
            minimum = live["steps"][1]["independent_check"].get("minimum_tests", 2)
            raise AgentStalledError(
                f"Independent checks could not verify revision {revision} ({receipt['status']}, "
                f"{receipt['tests_run']} run, {receipt['skipped']} skipped). At least {minimum} checks and no skips "
                "are required. See Independent checks. Resume to retry the same checks or change direction "
                "to clarify the requirements. No verified ZIP was published."
            )
    return live
