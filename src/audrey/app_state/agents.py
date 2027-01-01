"""Owner-bound agent tasks with durable step boundaries and fenced leases.

Reservations charge uncertain model work before dispatch. Recovery reuses committed
steps and charges expired leases; it cannot promise exactly-once model billing.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import re
import secrets
import sqlite3
import threading
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from audrey.agent_code_snapshots import CodeSnapshotRequest, _check_path, render_code_snapshot
from audrey.agent_dispatch import (
    DEFAULT_WORK_CHECKPOINTS,
    MAX_AGENT_INPUT_REQUESTS,
    MAX_WORK_CHECKPOINTS,
    RECENT_WORK_RESULTS,
    WORK_CHECKPOINT_LABEL_BYTES,
    WORK_CHECKPOINT_NEXT_STEP_BYTES,
    WORK_CHECKPOINT_SUMMARY_BYTES,
    checkpoint_text,
    work_checkpoint_count,
)
from audrey.agent_independent_author import MAX_CHALLENGE_BYTES
from audrey.agent_python_release import (
    clear_repair_history,
    passed,
    publishable_digest,
    record_independent_failure,
    record_release_failure,
    release_approval,
    release_repair,
    suite_digest,
    verified_digest,
)
from audrey.agent_repair_quality import has_run_tests, repair_rejection, suite_shortfall
from audrey.agent_scenario_evidence import fingerprint, scenario_problem, seal, valid_scenarios
from audrey.agent_workspace_activity import public_workspace
from audrey.app_state.agent_actions import AgentActions
from audrey.app_state.agent_projects import (
    CONTEXT_CHANGED,
    AgentProjectAccessError,
    AgentProjectChangedError,
    AgentProjectContexts,
)
from audrey.app_state.notifications import _agent_notice_title, insert_agent_notice
from audrey.app_state.titles import fallback_conversation_title, normalize_agent_title
from audrey.app_state.transactions import write_transaction

if TYPE_CHECKING:
    from audrey.agent_fixture_repair import FixtureTrial

DEFAULT_LIMITS = {
    "max_operations": 96,
    "max_active_seconds": 1800,
    "max_queued_per_user": 5,
    "max_queued_global": 50,
}
_LIMIT_BOUNDS = {
    "max_operations": (1, 1000),
    "max_active_seconds": (1, 14400),
    "max_queued_per_user": (1, 20),
    "max_queued_global": (1, 1000),
}
_STEP_LABELS = (("plan", "Plan"), ("research", "Work"), ("review", "Review"))
CodingPermission = Literal["edit", "test", "export"]
CODING_PERMISSIONS: tuple[CodingPermission, ...] = ("edit", "test", "export")
_EVENT_LIMIT = 200
_EVENT_FIELDS = (
    "seq", "attempt", "stage", "kind", "state", "tool", "created_at", "finished_at",
    "duration_ms", "input_tokens", "output_tokens",
)
_REVIEW_EVENT_TOOLS = frozenset({
    "create_file", "read_selected_file", "search_selected_file", "read_output_file", "calculate", "coding_workspace",
})
_EVENT_TOOLS = _REVIEW_EVENT_TOOLS | {"web_search", "web_fetch", "save_progress"}
_PUBLIC_FIELDS = (
    "objective", "title", "status", "revision", "created_at", "updated_at", "result", "error", "attempts", "private_required",
)
_SAVED_FIELDS = (
    "status", "revision", "attempts", "attempt_base", "input_request_base", "fence", "lease_token", "lease_expires_at",
    "accounted_at", "active_seconds", "operations", "result", "error", "updated_at", "title", "title_attempted",
)


class AgentTaskError(ValueError):
    """Task input, transition or resource allowance is invalid."""


def validate_python_release(
    filename: str, *, coding_workspace: bool, coding_permissions: list[CodingPermission] | None,
) -> None:
    if not coding_workspace or (coding_permissions is not None and set(coding_permissions) != set(CODING_PERMISSIONS)):
        raise AgentTaskError("A Python release requires a Coding workspace with edit, test and export permissions.")
    if not isinstance(filename, str) or not 1 <= len(filename) <= 180:
        raise AgentTaskError("Choose a ZIP filename up to 180 characters long.")
    try:
        CodeSnapshotRequest.check_filename(filename)
    except ValueError as error:
        raise AgentTaskError(str(error)) from None


class AgentTaskConflictError(AgentTaskError):
    """The revision, lease or committed step has changed."""


class AgentTaskAccessError(AgentTaskError):
    """A task does not exist for an active owner."""


class AgentTaskLimitError(AgentTaskError):
    """A server-defined task limit has been exhausted."""


class AgentTaskStalledError(AgentTaskLimitError):
    """An operation or checkpoint window ended without fresh evidence."""


class AgentTaskContextError(AgentTaskConflictError):
    """A frozen Project input changed; cleanup and saved-report reads remain valid."""


class AgentOutputLimitError(AgentTaskError):
    """All eight durable output identities have already been used."""


_TEST_OUTPUT_BYTES = 4096
_TEST_CONTROLS = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
_TEST_ISSUE_CONTROLS = re.compile(r"[\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069]")
_TEST_ISSUES_BYTES = 16 * 1024


class WorkspaceTestIssue(BaseModel):
    """One untrusted failure or error from the guest, with an optional source location."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    test_id: str = Field(min_length=1, max_length=300)
    kind: Literal["failure", "error"]
    exception: str = Field(min_length=1, max_length=96)
    message: str = Field(max_length=240)
    path: str | None = Field(min_length=1, max_length=200)
    line: int | None = Field(ge=1, le=65536)
    in_setup: bool = Field(default=False, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def validate_issue(self):
        if "in_setup" in self.model_fields_set and (
            not self.in_setup or self.kind != "error" or self.exception == "AssertionError"
        ):
            raise ValueError("Expected a test setup error.")
        if not self.test_id.strip() or not self.exception.strip() or any(
            _TEST_ISSUE_CONTROLS.search(text) for text in (self.test_id, self.exception, self.message)
        ):
            raise ValueError("Invalid test diagnostic.")
        if (self.path is None) != (self.line is None):
            raise ValueError("A source location needs both a path and a line.")
        if self.path is not None:
            _check_path(self.path)
            if not self.path.endswith(".py"):
                raise ValueError("Expected a Python file.")
        return self


class WorkspaceTestReceipt(BaseModel):
    """The runner reports one outcome. Audrey owns timestamps and freshness."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    revision: int = Field(ge=1, le=2**63 - 1)
    preset: Literal["python-unittest"]
    status: Literal["passed", "failed", "no_tests", "timeout", "error"]
    exit_code: int | None = Field(ge=0, le=255)
    tests_run: int = Field(ge=0, le=2**31 - 1)
    failures: int = Field(ge=0, le=2**31 - 1)
    errors: int = Field(ge=0, le=2**31 - 1)
    skipped: int = Field(ge=0, le=2**31 - 1)
    duration_ms: int = Field(ge=0, le=2**31 - 1)
    output: str
    truncated: bool
    issues: list[WorkspaceTestIssue] | None = Field(default=None, max_length=32, exclude_if=lambda value: value is None)
    omitted_issues: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def validate_outcome(self):
        if self.status == "passed" and (
            self.exit_code != 0 or self.failures or self.errors or self.tests_run <= self.skipped
        ):
            raise ValueError("A passing test run needs successful, executed tests.")
        if self.status == "no_tests" and (self.failures or self.errors or self.tests_run > self.skipped):
            raise ValueError("Test results contradict the empty run.")
        # Older workers and saved receipts only have a console tail and counts.
        if self.model_fields_set & {"issues", "omitted_issues"}:
            if (self.status != "failed" or self.exit_code != 1 or not (self.failures or self.errors)
                    or self.issues is None or self.omitted_issues is None):
                raise ValueError("Expected diagnostics for a failed run.")
            failures = sum(issue.kind == "failure" for issue in self.issues)
            if (failures > self.failures or len(self.issues) - failures > self.errors
                    or len(self.issues) + self.omitted_issues != self.failures + self.errors):
                raise ValueError("Diagnostics do not match the test counts.")
            data = json.dumps([issue.model_dump() for issue in self.issues], ensure_ascii=False, separators=(",", ":"))
            if len(data.encode()) > _TEST_ISSUES_BYTES:
                raise ValueError("Test diagnostics exceed the storage budget.")
        text = self.output.replace("\r\n", "\n").replace("\r", "\n")
        data = _TEST_CONTROLS.sub("", text).encode("utf-8")
        self.truncated = self.truncated or len(data) > _TEST_OUTPUT_BYTES
        self.output = data[:_TEST_OUTPUT_BYTES].decode("utf-8", errors="ignore")
        return self


class AcceptanceTestReceipt(WorkspaceTestReceipt):
    """Never substitute a separate acceptance run for the complete suite."""

    preset: Literal["python-acceptance"]


def validate_test_receipt(receipt: dict, *, acceptance: bool = False) -> dict:
    """Never include untrusted test output in an error or an activity event."""
    try:
        schema = AcceptanceTestReceipt if acceptance else WorkspaceTestReceipt
        return schema.model_validate(receipt).model_dump()
    except ValidationError:
        raise AgentTaskError("Invalid coding test result.") from None


def _output_links(result: str, outputs: list[dict]) -> str:
    """Retain current server links without promoting historical file versions."""
    for item in outputs:
        if item.get("current") is not False:
            continue
        # A reviewer may repeat a prior Work download after publishing a
        # correction. Keep its label as text, but do not advertise that old
        # version as the current downloadable deliverable.
        path = re.escape(item["download_url"])
        result = re.sub(
            r"\[((?:\\.|[^\]\\\n])*)\]\((?:https?://[^/\s)]+)?" + path + r"\)",
            r"\1 (earlier version; see Files)", result,
        )
        # A coding review can quote the former archive as a literal URL
        # or UUID. Never redirect a claim about that file to newer bytes.
        if item["filename"].lower().endswith(".zip"):
            result = re.sub(
                r"(?:https?://[^/\s)]+)?" + path + r"\b", "previous ZIP in Files", result,
                flags=re.IGNORECASE,
            )
            result = re.sub(
                r"\b" + re.escape(item["file_id"]) + r"\b", "previous ZIP in Files", result,
                flags=re.IGNORECASE,
            )
    links = []
    for item in outputs:
        if item.get("current") is not True:
            continue
        url = item["download_url"]
        if re.search(r"\]\(" + re.escape(url) + r"\)", result):
            continue
        filename = item["filename"].replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
        revision = item.get("workspace_revision")
        suffix = f" · Workspace revision {revision}" if revision is not None else ""
        links.append(f"[Download {filename}]({url}){suffix}")
    if not links:
        return result
    suffix = "\n\n" + "\n\n".join(links)
    if len((result + suffix).encode("utf-8")) > 64000:
        marker = "\n\n[Result shortened to retain file downloads.]"
        allowance = 64000 - len((marker + suffix).encode("utf-8"))
        result = result.encode("utf-8")[:max(0, allowance)].decode("utf-8", errors="ignore") + marker
    return result + suffix


def _text(value: str, *, maximum: int, name: str, empty: bool = False) -> str:
    if not isinstance(value, str):
        raise AgentTaskError(f"Invalid {name}.")
    value = value.strip()
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError:
        raise AgentTaskError(f"Invalid {name}.") from None
    if (not value and not empty) or size > maximum:
        raise AgentTaskError(f"Invalid {name}.")
    return value


def _integer(value: int, minimum: int, maximum: int) -> None:
    if type(value) is not int or not minimum <= value <= maximum:
        raise AgentTaskError("Invalid task limit or revision.")


def _limits(value: dict | None) -> dict:
    limits = DEFAULT_LIMITS.copy()
    if value is not None:
        if not isinstance(value, dict) or value.keys() - limits.keys():
            raise AgentTaskError("Invalid agent limits.")
        limits.update(value)
    for key, item in limits.items():
        if key == "max_active_seconds" and item is None:
            continue
        _integer(item, *_LIMIT_BOUNDS[key])
    return limits


def _time_exhausted(record: dict) -> bool:
    cap = record["limits"]["max_active_seconds"]
    return cap is not None and record["active_seconds"] >= cap


def _operations_left(record: dict) -> int:
    return record["limits"]["max_operations"] - (record["operations"] - record["operation_base"])


def _finding(summary: str) -> str:
    # A new label, a different proposed action or a pass counter alone
    # shouldn't extend a run. Text-only tasks can make progress without tools.
    return " ".join(re.findall(r"[^\W\d_]+", summary.casefold()))


def _validate_digests(digests: tuple[str, ...]) -> None:
    if not isinstance(digests, tuple) or len(digests) > RECENT_WORK_RESULTS or any(
        not isinstance(item, str) or not re.fullmatch("[a-f0-9]{64}", item) for item in digests
    ):
        raise AgentTaskError("Invalid Work result digest.")


def _remember_results(step: dict, digests: tuple[str, ...]) -> bool:
    """Retain a bounded set of recent outcome hashes for this stage only."""
    recent = step.get("result_digests", [])
    fresh = [digest for digest in dict.fromkeys(digests) if digest not in recent]
    if not fresh:
        return False
    step["result_digests"] = (recent + fresh)[-RECENT_WORK_RESULTS:]
    return True


def _review_step(steps: list[dict]) -> dict:
    return next(step for step in steps if step["id"] == "review")


def _steps_json(steps: list[dict]) -> str:
    """Optional hints must never crowd out a later authoritative checkpoint."""
    encoded = json.dumps(steps, ensure_ascii=False)
    if len(encoded.encode()) <= 200000:
        return encoded
    work = steps[1]
    for field in ("failed_trials", "rejected_candidates"):
        for name in ("release_check", "independent_check"):
            check = work.get(name, {})
            while check.get(field):
                # Drop oldest excerpts first, then the optional digest cache as a unit.
                if field == "failed_trials" and len(check[field]) > 1:
                    check[field].pop(0)
                else:
                    check.pop(field)
                encoded = json.dumps(steps, ensure_ascii=False)
                if len(encoded.encode()) <= 200000:
                    return encoded
    raise AgentTaskLimitError("Agent saved step storage allowance exhausted.")


def _stamp(value: dt.datetime) -> str:
    return value.astimezone(dt.UTC).isoformat()


class AgentsRepository:
    """Serialize short writes; authenticate owner again at every worker boundary."""

    def __init__(self, connection: sqlite3.Connection, lock: threading.RLock) -> None:
        self._conn, self._lock = connection, lock
        self._project_contexts = AgentProjectContexts(connection)
        self.actions = AgentActions(self)
        self._file_input_service = None
        self._clock: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC)

    def _transaction(self, work: Callable[[], Any]) -> Any:
        with self._lock, write_transaction(self._conn):
            return work()

    def _owner(self, user_id: str) -> None:
        row = self._conn.execute(
            "SELECT 1 FROM app_users u WHERE u.user_id=? AND u.status='active' "
            "AND NOT EXISTS (SELECT 1 FROM account_deletion_requests d WHERE d.user_id=u.user_id)",
            (user_id,),
        ).fetchone()
        if row is None:
            raise AgentTaskAccessError("Agent task is unavailable.")

    def _input_history(self, task_id: str) -> tuple[list[dict], int]:
        """Return visible requests and the lifetime count from the same rows."""
        rows = self._conn.execute(
            "SELECT * FROM app_agent_input_requests WHERE task_id=? ORDER BY sequence_no", (task_id,),
        ).fetchall()
        visible = [{"id": row["request_id"], **{key: row[key] for key in (
            "step_id", "question", "answer", "created_at", "answered_at",
        )}} for row in rows if row["dismissed_at"] is None]
        return visible, len(rows)

    def _record(self, row: sqlite3.Row) -> dict:
        record = dict(row)
        record["private_required"] = bool(record["private_required"])
        record["coding_workspace"] = bool(record.get("coding_workspace", False))
        record["steps"] = json.loads(record.pop("steps_json"))
        plan = next(step for step in record["steps"] if step["id"] == "plan")
        if directions := plan.get("directions"):
            record["directions"] = directions
        # Stage identities/checkpoints survive presentation-label changes.
        labels = dict(_STEP_LABELS)
        for step in record["steps"]:
            step["label"] = labels.get(step["id"], step["label"])
        record["limits"] = json.loads(record.pop("limits_json"))
        # Progress can renew a window without discarding lifetime receipts.
        record["operation_base"] = record["limits"].pop("operation_base", 0)
        _integer(record["operation_base"], 0, record["operations"])
        record["input_requests"], record["input_request_count"] = self._input_history(record["task_id"])
        record["project_context"] = self._project_contexts.public(task_id=record["task_id"], user_id=record["user_id"])
        if record["coding_workspace"]:
            work = next(step for step in record["steps"] if step["id"] == "research")
            if "coding_permissions" in work:
                record["coding_permissions"] = work["coding_permissions"]
            if "python_release" in work:
                record["python_release"] = work["python_release"]
                if "independent_check" in work:
                    record["independent_acceptance"] = True
                    if work.get("allow_fixture_repairs") is True:
                        record["allow_fixture_repairs"] = True
                        if work.get("allow_inline_fixture_repairs") is True:
                            record["allow_inline_fixture_repairs"] = True
                if work.get("require_release_approval"):
                    record["require_release_approval"] = True
            if receipt := work.get("test_result"):
                record["test_result"] = {
                    **receipt,
                    "current": self._revision_current(record["user_id"], record["project_context"], receipt["revision"]),
                }
                # Both isolated jobs are committed together against one archive.
                acceptance = work.get("release_check", {}).get("acceptance")
                if record.get("python_release") and acceptance and acceptance["revision"] == receipt["revision"]:
                    record["acceptance_result"] = {
                        **acceptance, "tested_at": receipt["tested_at"], "current": record["test_result"]["current"],
                    }
                    independent = work.get("independent_check", {})
                    result = independent.get("receipt")
                    if (result and result["revision"] == receipt["revision"] and passed(receipt) and passed(acceptance)
                            and independent["sha256"] == work["release_check"]["sha256"]):
                        record["independent_result"] = {**result, "current": record["test_result"]["current"]}
            if approval := release_approval(record):
                record["release_approval"] = approval
        record["outputs"] = self._outputs(record["task_id"], record["user_id"], record["steps"])
        record["file_inputs"] = self._file_inputs_public(record["task_id"], record["user_id"])
        return record

    def _file_input_pins(self, task_id: str, user_id: str) -> list[tuple[str, dict]]:
        return [(row["project_id"], json.loads(row["pin_json"])) for row in self._conn.execute(
            "SELECT project_id,pin_json FROM app_agent_file_inputs WHERE task_id=? AND user_id=? ORDER BY position",
            (task_id, user_id),
        ).fetchall()]

    def _file_inputs_public(self, task_id: str, user_id: str) -> dict | None:
        from audrey.agent_file_inputs import public_file

        pins = self._file_input_pins(task_id, user_id)
        if not pins:
            return None
        service = self._file_input_service
        return {"current": bool(service and all(service.is_current(user_id, project, pin) for project, pin in pins)),
                "files": [public_file(pin) for _project, pin in pins]}

    def _fence_file_inputs(self, record: dict) -> None:
        from audrey.agent_file_inputs import FILES_CHANGED

        for _project, pin in self._file_input_pins(record["task_id"], record["user_id"]):
            private_required = pin.get("private_required", False)
            if type(private_required) is not bool or private_required != record["private_required"]:
                raise AgentTaskContextError(FILES_CHANGED)
        selected = self._file_inputs_public(record["task_id"], record["user_id"])
        if selected is not None and not selected["current"]:
            raise AgentTaskContextError(FILES_CHANGED)

    def _outputs(self, task_id: str, user_id: str, steps: list[dict]) -> list[dict]:
        rows = self._conn.execute(
            "SELECT file_id,filename,created_at FROM app_agent_outputs "
            "WHERE task_id=? AND user_id=? AND status='ready' ORDER BY created_at,file_id",
            (task_id, user_id),
        ).fetchall()
        filenames = {row["file_id"]: row["filename"] for row in rows}
        revisions = {}
        current, unknown = {}, False
        for step in steps:
            if step["id"] not in {"research", "review"}:
                continue
            revisions.update(step.get("zip_revisions", {}))
            unknown |= "output_ids" not in step or bool(step.get("output_history_unknown"))
            # Review publications supersede Work versions with the same name.
            for file_id in step.get("output_ids", []):
                if file_id in filenames:
                    current[filenames[file_id]] = file_id
        return [{"file_id": row["file_id"], "filename": row["filename"],
                 "download_url": f"/api/files/{row['file_id']}/download", "created_at": row["created_at"],
                 **({"workspace_revision": revisions[row["file_id"]]} if row["file_id"] in revisions else {}),
                 "current": (current[row["filename"]] == row["file_id"] if row["filename"] in current
                             else None if unknown else False)} for row in rows]

    @staticmethod
    def _public(record: dict) -> dict:
        approval = release_approval(record)
        return {
            "id": record["task_id"],
            **{key: record[key] for key in _PUBLIC_FIELDS},
            "title": record["title"] or fallback_conversation_title(record["objective"]),
            "status": "waiting_for_input" if record["status"] == "paused" and any(
                item["answer"] is None for item in record["input_requests"]
            ) else record["status"],
            "steps": [{key: value for key, value in step.items()
                       if key not in {"output_ids", "output_history_unknown", "work_checkpoints", "pending_zip",
                                      "python_release", "release_check", "independent_check", "release_download", "directions",
                                      "allow_fixture_repairs", "allow_inline_fixture_repairs",
                                      "require_release_approval", "release_approval",
                                      "approval_report", "approval_direction",
                                      "delivery_ready", "prior_work", "approval_notice", "review_continuation",
                                      "zip_revisions", "coding_checkpoint_count", "coding_edit_revision", "test_result", "coding_permissions",
                                      "checkpoint_count", "result_digests", "yield_order", "baseline_revision",
                                      "pre_edit_revision", "minimum_tests"}}
                      | ({"work_checkpoints": [{key: value for key, value in checkpoint.items() if key != "operation_id"}
                                               for checkpoint in step["work_checkpoints"]]}
                         if step["id"] == "research" and step.get("work_checkpoints") else {})
                      for step in record["steps"]],
            "input_requests": [dict(item) for item in record["input_requests"]],
            "project_context": record["project_context"],
            **({"coding_workspace": True} if record["coding_workspace"] else {}),
            **({"coding_permissions": list(record["coding_permissions"])} if "coding_permissions" in record else {}),
            **({"python_release": record["python_release"]} if "python_release" in record else {}),
            **({"independent_acceptance": True} if record.get("independent_acceptance") else {}),
            **({"allow_fixture_repairs": True} if record.get("allow_fixture_repairs") else {}),
            **({"allow_inline_fixture_repairs": True} if record.get("allow_inline_fixture_repairs") else {}),
            **({"directions": record["directions"]} if record.get("directions") else {}),
            **({"require_release_approval": True} if record.get("require_release_approval") else {}),
            **({"release_approval": approval} if approval else {}),
            **({"approval_pending": True} if approval and approval["status"] == "pending" else {}),
            **({"test_result": dict(record["test_result"])} if record.get("test_result") else {}),
            **({"acceptance_result": dict(record["acceptance_result"])} if record.get("acceptance_result") else {}),
            **({"independent_result": dict(record["independent_result"])} if record.get("independent_result") else {}),
            **({"outputs": [dict(item) for item in record["outputs"]]} if record["outputs"] else {}),
            **({"file_inputs": record["file_inputs"]} if record["file_inputs"] is not None else {}),
        }

    def _internal(self, record: dict) -> dict:
        return {
            **self._public(record),
            "steps": [dict(step) for step in record["steps"]],
            **{key: record[key] for key in (
                "user_id", "lease_token", "lease_expires_at", "fence", "limits",
                "operations", "active_seconds", "attempt_base",
                "title_attempted", "input_request_base", "input_request_count", "coding_workspace",
            )},
            "title_generated": bool(record["title"]),
            "current_step": next(
                (step["id"] for step in record["steps"] if step["status"] != "completed"), "",
            ),
        }

    def _load(self, task_id: str, user_id: str | None = None) -> dict:
        row = self._conn.execute(
            "SELECT * FROM app_agent_tasks WHERE task_id=? AND (? IS NULL OR user_id=?)",
            (task_id, user_id, user_id),
        ).fetchone()
        if row is None:
            raise AgentTaskAccessError("Agent task is unavailable.")
        record = self._record(row)
        self._owner(record["user_id"])
        return record

    def _save(self, record: dict, *, revision: bool = True) -> None:
        if revision:
            record["revision"] += 1
            record["updated_at"] = _stamp(self._clock())
        steps_json = _steps_json(record["steps"])
        self._conn.execute(
            "UPDATE app_agent_tasks SET status=?,revision=?,attempts=?,attempt_base=?,input_request_base=?,fence=?,lease_token=?,"
            "lease_expires_at=?,accounted_at=?,active_seconds=?,operations=?,result=?,error=?,"
            "updated_at=?,title=?,title_attempted=?,steps_json=? WHERE task_id=?",
            (*[record[key] for key in _SAVED_FIELDS],
             steps_json, record["task_id"]),
        )

    def _account(self, record: dict) -> None:
        if record["accounted_at"] is None:
            return
        start = dt.datetime.fromisoformat(record["accounted_at"])
        end = max(start, min(self._clock(), dt.datetime.fromisoformat(record["lease_expires_at"])))
        record["active_seconds"] += max(0.0, (end - start).total_seconds())
        record["accounted_at"] = _stamp(end)

    def _interrupt_events(self, record: dict) -> None:
        self._conn.execute(
            "UPDATE app_agent_events SET state='interrupted',finished_at=? "
            "WHERE task_id=? AND state='started'", (_stamp(self._clock()), record["task_id"]),
        )

    def _clear_lease(self, record: dict) -> None:
        if record["status"] in {"failed", "cancelled", "completed"}:
            self.actions.discard_pending_locked(record["task_id"])
            _review_step(record["steps"]).pop("review_continuation", None)
            if record.get("require_release_approval") and record["status"] != "completed":
                self._invalidate_release(record)
        self._interrupt_events(record)
        record.update(lease_token="", lease_expires_at=None, accounted_at=None)
        for step in record["steps"]:
            step.pop("yield_order", None)
            if step["status"] == "running":
                step["status"] = "pending"

    @staticmethod
    def _invalidate_release(record: dict) -> None:
        review = _review_step(record["steps"])
        review.pop("approval_report", None)
        review.pop("delivery_ready", None)
        if (approval := review.get("release_approval")) and approval["status"] in {"pending", "approved"}:
            approval["status"] = "invalidated"

    def _lease(self, task_id: str, lease_token: str, fence: int) -> dict:
        record = self._load(task_id)
        if (
            record["status"] != "running" or not lease_token
            or record["lease_token"] != lease_token or record["fence"] != fence
            or dt.datetime.fromisoformat(record["lease_expires_at"]) <= self._clock()
        ):
            raise AgentTaskConflictError("Agent task lease changed or expired.")
        return record

    @staticmethod
    def _budget(record: dict) -> None:
        if _time_exhausted(record):
            raise AgentTaskLimitError("Agent active execution allowance exhausted.")

    def _context(self, record: dict) -> dict | None:
        self._fence_file_inputs(record)
        try:
            return self._project_contexts.resolve(task_id=record["task_id"], user_id=record["user_id"])
        except AgentProjectChangedError:
            raise AgentTaskContextError(CONTEXT_CHANGED) from None

    def fence_execution(self, *, task_id: str, lease_token: str, fence: int) -> None:
        """Check live owner, lease, inputs and cumulative time after the final await."""
        with self._lock:
            record = self._lease(task_id, lease_token, fence)
            self._account(record)
            self._budget(record)
            self._context(record)

    async def resolve_project_context(self, *, task_id: str, lease_token: str, fence: int) -> dict | None:
        def work() -> dict | None:
            with self._lock:
                record = self._lease(task_id, lease_token, fence)
                self._account(record)
                self._budget(record)
                return self._context(record)
        return await asyncio.to_thread(work)

    @staticmethod
    def _event_identity(stage: str, kind: str, tool: str | None, model: str | None) -> None:
        tools = _EVENT_TOOLS if stage == "research" else _REVIEW_EVENT_TOOLS if stage == "review" else frozenset()
        if (not isinstance(stage, str) or stage not in {"plan", "research", "review", "title"}
                or not isinstance(kind, str) or kind not in {"stage", "model", "tool"}
                or (stage == "title" and kind != "model")
                or (kind == "tool" and (not isinstance(tool, str) or tool not in tools))
                or (kind != "tool" and tool is not None)
                or (model is not None and (kind != "model" or not isinstance(model, str)
                                           or not re.fullmatch(r"[a-zA-Z0-9._:/-]{1,200}", model)))):
            raise AgentTaskError("Invalid agent activity.")

    @staticmethod
    def _public_event(row: sqlite3.Row) -> dict:
        event = {key: row[key] for key in _EVENT_FIELDS}
        if "model" in row.keys() and row["model"] is not None:
            event["model"] = row["model"]
        if workspace := public_workspace(row):
            event["workspace"] = workspace
        return event

    def _start_event(
        self, record: dict, *, stage: str, kind: str, tool: str | None = None, model: str | None = None,
    ) -> int:
        """Insert content-free activity inside an existing fenced transaction."""
        if tool == "coding_workspace" and not record["coding_workspace"]:
            raise AgentTaskAccessError("This Agent does not have a coding workspace.")
        seq = self._conn.execute(
            "SELECT COALESCE(MAX(seq),0)+1 FROM app_agent_events WHERE task_id=?", (record["task_id"],),
        ).fetchone()[0]
        values = (record["task_id"], record["user_id"], seq, record["attempts"], record["fence"],
                  stage, kind, tool, _stamp(self._clock()))
        if model is None:
            self._conn.execute(
                "INSERT INTO app_agent_events(task_id,user_id,seq,attempt,fence,stage,kind,state,tool,created_at) "
                "VALUES (?,?,?,?,?,?,?,'started',?,?)", values,
            )
        else:
            self._conn.execute(
                "INSERT INTO app_agent_events(task_id,user_id,seq,attempt,fence,stage,kind,state,tool,created_at,model) "
                "VALUES (?,?,?,?,?,?,?,'started',?,?,?)", (*values, model),
            )
        self._conn.execute(
            "DELETE FROM app_agent_events WHERE task_id=? AND seq<=?",
            (record["task_id"], seq - _EVENT_LIMIT),
        )
        return seq

    async def start_event(
        self, *, task_id: str, lease_token: str, fence: int,
        stage: str, kind: str, tool: str | None = None, model: str | None = None,
    ) -> int:
        """Observe a dispatch without changing task revisions, charges or notices."""
        self._event_identity(stage, kind, tool, model)

        def work() -> int:
            record = self._lease(task_id, lease_token, fence)
            self._context(record)
            self._account(record)
            self._budget(record)
            if stage != "title" and self._internal(record)["current_step"] != stage:
                raise AgentTaskConflictError("Agent step changed.")
            return self._start_event(record, stage=stage, kind=kind, tool=tool, model=model)

        return await asyncio.to_thread(self._transaction, work)

    async def finish_event(
        self, *, task_id: str, lease_token: str, fence: int, seq: int,
        state: str = "completed", duration_ms: int | None = None,
        input_tokens: int | None = None, output_tokens: int | None = None,
    ) -> None:
        _integer(seq, 1, 2**63 - 1)
        if not isinstance(state, str) or state not in {"completed", "failed"}:
            raise AgentTaskError("Invalid agent activity outcome.")
        for value in (duration_ms, input_tokens, output_tokens):
            if value is not None:
                _integer(value, 0, 2**63 - 1)

        def work() -> None:
            record = self._lease(task_id, lease_token, fence)
            self._context(record)
            self._account(record)
            self._budget(record)
            row = self._conn.execute(
                "SELECT * FROM app_agent_events WHERE task_id=? AND seq=? AND fence=?",
                (task_id, seq, fence),
            ).fetchone()
            if row is None:
                oldest = self._conn.execute(
                    "SELECT MIN(seq) FROM app_agent_events WHERE task_id=?", (task_id,),
                ).fetchone()[0]
                # Activity retention must never make otherwise authorized
                # useful work fail. A pruned identity has no row left to alter.
                if oldest is not None and seq < oldest:
                    return
                raise AgentTaskConflictError("Agent activity changed or expired.")
            if row["kind"] != "model" and (input_tokens is not None or output_tokens is not None):
                raise AgentTaskError("Invalid agent activity counts.")
            if row["state"] == "started" and row["stage"] != "title" and (
                row["stage"] != self._internal(record)["current_step"]
            ):
                raise AgentTaskConflictError("Agent step changed.")
            if row["state"] != "started":
                if (row["state"] == "completed" and row["duration_ms"] is None
                        and self.actions.owns_event(task_id, fence, seq)):
                    # The writer already committed the real outcome. A late
                    # transport error cannot turn that write into a failure.
                    self._conn.execute(
                        "UPDATE app_agent_events SET duration_ms=? WHERE task_id=? AND seq=? AND fence=?",
                        (duration_ms, task_id, seq, fence),
                    )
                    return
                if all(row[key] == value for key, value in (
                    ("state", state), ("duration_ms", duration_ms), ("input_tokens", input_tokens),
                    ("output_tokens", output_tokens),
                )):
                    return
                raise AgentTaskConflictError("Agent activity already finished.")
            self._conn.execute(
                "UPDATE app_agent_events SET state=?,finished_at=?,duration_ms=?,input_tokens=?,output_tokens=? "
                "WHERE task_id=? AND seq=? AND fence=?",
                (state, _stamp(self._clock()), duration_ms, input_tokens, output_tokens, task_id, seq, fence),
            )

        return await asyncio.to_thread(self._transaction, work)

    async def events(
        self, *, user_id: str, task_id: str, before: int | None = None, limit: int = 50,
    ) -> dict:
        """Return newest-first bounded history, independently of task revisions."""
        _integer(limit, 1, 100)
        if before is not None:
            _integer(before, 1, 2**63 - 1)

        def work() -> dict:
            with self._lock:
                self._load(task_id, user_id)
                rows = self._conn.execute(
                    "SELECT * FROM app_agent_events WHERE task_id=? AND user_id=? "
                    "AND (? IS NULL OR seq<?) ORDER BY seq DESC LIMIT ?",
                    (task_id, user_id, before, before, limit + 1),
                ).fetchall()
                oldest = self._conn.execute(
                    "SELECT MIN(seq) FROM app_agent_events WHERE task_id=?", (task_id,),
                ).fetchone()[0]
                return {"items": [self._public_event(row) for row in rows[:limit]],
                        "has_more": len(rows) > limit, "truncated": oldest is not None and oldest > 1}

        return await asyncio.to_thread(work)

    def fence_events_response(self, *, user_id: str, task_id: str, page: dict) -> None:
        """Recheck owner/deletion and mutable or pruned rows after awaited reads."""
        with self._lock:
            self._load(task_id, user_id)
            for item in page["items"]:
                row = self._conn.execute(
                    "SELECT * FROM app_agent_events WHERE task_id=? AND user_id=? AND seq=?",
                    (task_id, user_id, item["seq"]),
                ).fetchone()
                if row is None or self._public_event(row) != item:
                    raise AgentTaskConflictError("Agent activity changed. Refresh before trying again.")
            oldest = self._conn.execute(
                "SELECT MIN(seq) FROM app_agent_events WHERE task_id=?", (task_id,),
            ).fetchone()[0]
            if page["truncated"] != (oldest is not None and oldest > 1):
                raise AgentTaskConflictError("Agent activity changed. Refresh before trying again.")

    async def reserve_output(
        self, *, task_id: str, lease_token: str, fence: int, file_id: str,
        filename: str, identity_sha256: str, stage: str = "research",
    ) -> dict:
        """Record content-free intent before bytes or catalog rows can be written."""
        if (not isinstance(file_id, str) or not re.fullmatch(r"[0-9a-f-]{36}", file_id)
                or not isinstance(identity_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", identity_sha256)):
            raise AgentTaskError("Invalid output identity.")
        filename = _text(filename, maximum=720, name="output filename")
        if len(filename) > 180:
            raise AgentTaskError("Invalid output filename.")
        if stage not in {"research", "review"}:
            raise AgentTaskConflictError("Only Work and Review can create files.")

        def work():
            record = self._lease(task_id, lease_token, fence)
            self._context(record)
            self._account(record)
            self._budget(record)
            if self._internal(record)["current_step"] != stage:
                raise AgentTaskConflictError("The file publication stage changed.")
            if record.get("require_release_approval"):
                approval = record.get("release_approval")
                if not (stage == "review" and approval and approval["filename"] == filename
                        and publishable_digest(record, approval["revision"])):
                    raise AgentTaskConflictError("Only the approved Python ZIP can be published.")
            row = self._conn.execute("SELECT * FROM app_agent_outputs WHERE file_id=?", (file_id,)).fetchone()
            if row is not None:
                if (row["task_id"], row["user_id"], row["filename"], row["identity_sha256"]) != (
                    task_id, record["user_id"], filename, identity_sha256,
                ):
                    raise AgentTaskConflictError("The output identity changed.")
                return dict(row)
            count = self._conn.execute(
                "SELECT COUNT(*) FROM app_agent_outputs WHERE task_id=?", (task_id,),
            ).fetchone()[0]
            if count >= 8:
                raise AgentOutputLimitError("At most eight distinct files can be created by this agent.")
            now = _stamp(self._clock())
            self._conn.execute(
                "INSERT INTO app_agent_outputs(file_id,task_id,user_id,filename,identity_sha256,status,created_at) "
                "VALUES (?,?,?,?,?,'reserved',?)", (file_id, task_id, record["user_id"], filename, identity_sha256, now),
            )
            self._save(record)
            return dict(self._conn.execute("SELECT * FROM app_agent_outputs WHERE file_id=?", (file_id,)).fetchone())

        return await asyncio.to_thread(self._transaction, work)

    def _revision_current(self, user_id: str, project: dict | None, revision: int) -> bool:
        """Another Agent can advance the Project without modifying this task."""
        if not project or not project["available"]:
            return False
        latest = self._conn.execute(
            "SELECT MAX(revision) FROM app_coding_workspace_revisions WHERE user_id=? AND project_id=?",
            (user_id, project["project_id"]),
        ).fetchone()[0]
        return latest == revision

    def record_workspace_test(
        self, record: dict, receipt: dict, *, archive_sha256: str | None = None, acceptance: dict | None = None,
    ) -> dict:
        """Publish one receipt in the native workspace tool's fenced transaction."""
        if not self._conn.in_transaction:
            raise RuntimeError("Test results require a coding task transaction.")
        live = self._lease(record["task_id"], record["lease_token"], record["fence"])
        if (not live["coding_workspace"] or live["user_id"] != record["user_id"] or live["revision"] != record["revision"]
                or not any(step["id"] in {"research", "review"} and step["status"] == "running" for step in live["steps"])):
            raise AgentTaskConflictError("The coding test stage changed.")
        self._context(live)
        self._account(live)
        self._budget(live)
        saved = validate_test_receipt(receipt)
        if not self._revision_current(live["user_id"], live["project_context"], saved["revision"]):
            raise AgentTaskConflictError("The coding workspace changed before the test result was saved.")
        if saved["status"] == "passed" and (problem := suite_shortfall(live["steps"][1], saved)):
            # The process exited successfully, but this is not a pass for the
            # original suite. Preserve the worker's actual counts and exit code.
            saved.update(status="error", output=problem, truncated=False)
            acceptance = None
        self._set_workspace_test(live, saved, archive_sha256, acceptance)
        self._save(live)
        self.actions.annotate_workspace_locked(
            live, action="test", revision=saved["revision"], outcome="passed", suite=saved, acceptance=acceptance,
        )
        self.actions.commit_locked(live, "workspace_test", **{
            key: saved[key] for key in ("revision", "status", "tests_run", "failures", "errors", "skipped")
        })
        return {**saved, "current": True}

    def _set_workspace_test(self, live: dict, saved: dict, archive_sha256: str | None, acceptance: dict | None) -> None:
        """Attach validated results to a task before committing its owning action."""
        saved["tested_at"] = _stamp(self._clock())
        work = next(step for step in live["steps"] if step["id"] == "research")
        if live.get("python_release"):
            if not archive_sha256 or not re.fullmatch(r"[0-9a-f]{64}", archive_sha256):
                raise AgentTaskConflictError("The Python release test has no archive digest.")
            if passed(saved) != (acceptance is not None):
                raise AgentTaskConflictError("The Python release needs a separate acceptance run.")
            if acceptance is not None:
                acceptance = validate_test_receipt(acceptance, acceptance=True)
                if acceptance["revision"] != saved["revision"]:
                    raise AgentTaskConflictError("The Python acceptance revision changed.")
            check = {"revision": saved["revision"], "sha256": archive_sha256, "acceptance": acceptance}
            record_release_failure(work, check, saved)
            work["release_check"] = check
            _review_step(live["steps"]).pop("release_download", None)
        if "edit" in live.get("coding_permissions", CODING_PERMISSIONS) and saved["status"] in {"failed", "passed"}:
            if saved["status"] == "passed" and suite_shortfall(work, saved):
                raise AgentTaskConflictError("The proposed repair ran fewer tests.")
            work["minimum_tests"] = max(work.get("minimum_tests", 0), saved["tests_run"] - saved["skipped"])
        work["test_result"] = saved
        if (not live.get("python_release") and "coding_edit_revision" not in work
                and "coding_edit_revision" not in _review_step(live["steps"])):
            # This run's baseline survives history pruning. Run again on a
            # finished task keeps the previous result but requests a new run.
            work["baseline_revision"] = saved["revision"]

    def record_independent_check(
        self, record: dict, revision: int, archive_sha256: str, source: str, receipt: dict | None = None,
        *, require_launch: bool = False, split_cases: bool = False, scenarios: dict | None = None,
    ) -> None:
        """Pin the independent module before dispatch and bind its result to that exact tested archive."""
        if not self._conn.in_transaction:
            raise RuntimeError("Independent checks require a coding task transaction.")
        _integer(revision, 1, 2**63 - 1)
        live = self._lease(record["task_id"], record["lease_token"], record["fence"])
        if (not live.get("independent_acceptance") or live["user_id"] != record["user_id"]
                or live["revision"] != record["revision"] or not archive_sha256
                or suite_digest(live, revision) != archive_sha256
                or _review_step(live["steps"])["status"] != "running"):
            raise AgentTaskConflictError("The independent check stage or tested archive changed.")
        self._context(live)
        self._account(live)
        self._budget(live)
        check = live["steps"][1]["independent_check"]
        try:
            source_bytes = source.encode() if isinstance(source, str) else b""
        except UnicodeEncodeError:
            raise AgentTaskError("Invalid independent test source.") from None
        if not source_bytes.strip() or len(source_bytes) > MAX_CHALLENGE_BYTES:
            raise AgentTaskError("Invalid independent test source.")
        if check.get("source", source) != source:
            raise AgentTaskConflictError("The independent test source changed.")
        if receipt is None:
            if type(require_launch) is not bool or type(split_cases) is not bool:
                raise AgentTaskError("Invalid independent check requirements.")
            if scenarios is not None:
                pending = check.get("scenarios", {})
                draft = pending.get("draft", {})
                if ("source" in check or split_cases or draft.get("source") != source
                        or draft.get("launch") != require_launch or draft.get("ranges") != scenarios.get("ranges")
                        or fingerprint(draft) != pending.get("draft_digest")
                        or any(scenarios.get(k) != v for k, v in pending.items() if k != "draft")):
                    raise AgentTaskConflictError("The independent scenario plan changed.")
                check.update(scenarios=scenarios, scenario_digest=seal(scenarios, source, require_launch))
            elif "scenarios" in check:
                raise AgentTaskConflictError("The saved scenario plan must be preserved.")
            minimum = (len(scenarios["plan"]) if scenarios else 3 if split_cases else 2) + int(require_launch)
            if "source" in check:
                if check.get("minimum_tests", 2) != minimum or check.get("split_cases", False) != split_cases:
                    raise AgentTaskConflictError("The independent check requirements changed.")
                return
            check.update(source=source, minimum_tests=minimum, split_cases=split_cases, require_launch=require_launch,
                         qualification_version=1, qualification_revision=revision, qualification_digest=archive_sha256)
            if not valid_scenarios(check):
                raise AgentTaskConflictError("The scenario evidence does not match the tested archive.")
        else:
            self._set_independent_result(live, revision, archive_sha256, receipt)
        self._save(live)
        record.update(live)

    def _set_independent_result(self, live: dict, revision: int, digest: str, receipt: dict) -> None:
        check = live["steps"][1]["independent_check"]
        saved = validate_test_receipt(receipt, acceptance=True)
        if "source" not in check or saved["revision"] != revision or not valid_scenarios(check):
            raise AgentTaskConflictError("The independent tests were not pinned for this result.")
        if passed(saved) and saved["tests_run"] < check.get("minimum_tests", 2):
            saved.update(status="error", output="The independent run did not execute enough checks.", truncated=False)
        saved["tested_at"] = _stamp(self._clock())
        record_independent_failure(check, saved)
        check.update(sha256=digest, source_sha256=hashlib.sha256(check["source"].encode()).hexdigest(), receipt=saved)
        live["independent_result"] = {**saved, "current": True}
        _review_step(live["steps"]).pop("release_download", None)

    def _remember_repair_rejection_locked(
        self, record: dict, *, stage: str, revision: int, key: str, feedback: dict | None = None,
    ) -> bool:
        """Remember only decisions for the still-current failure. Never credit progress."""
        _integer(revision, 1, 2**63 - 1)
        _validate_digests((key,))
        step = next(item for item in record["steps"] if item["id"] == stage)
        state = release_repair(record, revision, stage)
        if step["status"] != "running" or not state or not state.receipt:
            return False
        if key not in state.tried_repairs:
            check = record["steps"][1]["independent_check" if state.independent else "release_check"]
            if feedback is not None:
                if (set(feedback) != {"candidate", "outcome", "detail", "changes", "checks"}
                        or not isinstance(feedback["detail"], str)
                        or not all(isinstance(feedback[k], list) for k in ("changes", "checks"))):
                    raise AgentTaskError("Invalid repair feedback.")
                candidate = feedback["candidate"]
                _validate_digests((candidate, feedback["outcome"]))
                if candidate not in state.rejected_candidates:
                    check["failed_trials"] = [*state.failed_trials, feedback][-4:]
                    check["rejected_candidates"] = [*state.rejected_candidates, candidate][-RECENT_WORK_RESULTS:]
            # Keep room for one extra decision per diagnosed setup class.
            # Otherwise a busy queue could evict the first rejected input and retry it forever.
            history = RECENT_WORK_RESULTS + (len(state.receipt.get("issues", ())) if state.allow_fixture_repairs else 0)
            check["tried_repairs"] = [*state.tried_repairs, key][-history:]
            self._save(record, revision=False)
        return True

    async def record_repair_rejection(
        self, *, task_id: str, lease_token: str, fence: int, stage: str, revision: int, key: str,
    ) -> None:
        """Remember a rejected decision on this tested revision without crediting progress."""
        if stage not in ("research", "review"):
            raise AgentTaskError("Only Work and Review can record a rejected repair.")

        def work() -> None:
            record = self._lease(task_id, lease_token, fence)
            self._context(record)
            self._account(record)
            self._budget(record)
            if not self._remember_repair_rejection_locked(record, stage=stage, revision=revision, key=key):
                raise AgentTaskConflictError("The Python repair stage or tested revision changed.")

        await asyncio.to_thread(self._transaction, work)

    def _new_workspace_content(self, record: dict, revision: int) -> bool:
        """Compare the just-written head against this Project's retained trees."""
        # apply_locked serializes a sorted file map. A revert to a recent tree
        # or deleting every file must not fund an endless edit/revert loop.
        head = self._conn.execute(
            "SELECT w.revision, w.files_json!='{}' AND NOT EXISTS ("
            "SELECT 1 FROM app_coding_workspace_revisions prev "
            "WHERE prev.project_id=w.project_id AND prev.user_id=w.user_id "
            "AND prev.revision<w.revision AND prev.files_json=w.files_json) AS new_content "
            "FROM app_coding_workspace_revisions w WHERE w.project_id=? AND w.user_id=? "
            "ORDER BY w.revision DESC LIMIT 1",
            (record["project_context"]["project_id"], record["user_id"]),
        ).fetchone()
        if head is None or head["revision"] != revision:
            raise AgentTaskConflictError("The coding workspace changed before the edit was recorded.")
        return bool(head["new_content"])

    def _renew_operations(self, record: dict) -> None:
        """Start a new window in the same transaction as durable progress."""
        record["operation_base"] = record["operations"]
        self._conn.execute(
            "UPDATE app_agent_tasks SET limits_json=json_set(limits_json,'$.operation_base',operations) "
            "WHERE task_id=?", (record["task_id"],),
        )

    async def record_tool_progress(
        self, *, task_id: str, lease_token: str, fence: int, stage: str, digests: tuple[str, ...],
    ) -> bool:
        """Credit fresh local outcomes before another generation, including long read-only passes.

        The executor supplies hashes of successful tool results. A repeated
        batch or restart does not buy more operations. No tool text is saved.
        """
        _validate_digests(digests)
        if stage not in ("research", "review"):
            raise AgentTaskError("Only Work and Review can record tool progress.")

        def work() -> bool:
            record = self._lease(task_id, lease_token, fence)
            self._context(record)
            self._account(record)
            self._budget(record)
            step = next(step for step in record["steps"] if step["id"] == stage)
            if step["status"] != "running":
                raise AgentTaskConflictError("Agent step changed.")
            if not _remember_results(step, digests):
                return False
            self._renew_operations(record)
            if stage == "research":
                step["coding_checkpoint_count" if record["coding_workspace"] else "checkpoint_count"] = 0
            # Public responses and controls do not depend on the private hashes.
            self._save(record, revision=False)
            return True

        return await asyncio.to_thread(self._transaction, work)

    def _set_workspace_edit(self, record: dict, revision: int) -> bool:
        """Retire older snapshots in the same transaction as the edit.

        Publication order is per step. A reused immutable file can have an older
        creation time. Only this run's exports qualify, never other Project files.
        """
        if not self._conn.in_transaction or not record["coding_workspace"]:
            raise RuntimeError("Workspace changes require a coding task transaction.")
        work = next(step for step in record["steps"] if step["id"] == "research")
        review = _review_step(record["steps"])
        review.pop("release_download", None)
        clear_repair_history(work.get("release_check", {}))
        clear_repair_history(work.get("independent_check", {}))
        advanced = work["status"] == "running" and revision > work.get("coding_edit_revision", 0)
        renew = (advanced or review["status"] == "running") and self._new_workspace_content(record, revision)
        # Only changed writes get here. The first one can happen in Review.
        # Zero records a genuinely empty start. An older run that already
        # edited source has no reliable starting revision to claim retroactively.
        first_edit = ("pre_edit_revision" not in work and "coding_edit_revision" not in work
                      and "coding_edit_revision" not in review)
        if first_edit:
            work["pre_edit_revision"] = revision - 1
        if renew:
            self._renew_operations(record)
        if advanced:
            work["coding_edit_revision"] = revision
            if renew:
                work["coding_checkpoint_count"] = 0
        elif review["status"] == "running":
            review["coding_edit_revision"] = revision
        last_id = review.get("pending_zip", {}).get("file_id")
        archives = {item["file_id"] for item in record["outputs"] if item["filename"].lower().endswith(".zip")}
        for step in record["steps"]:
            ids = step.get("output_ids", [])
            retired = [file_id for file_id in ids if file_id in archives]
            if retired:
                last_id = retired[-1]
                # All coding ZIPs contain the entire tree. A renamed export
                # must not bring a previous snapshot back as a current file.
                step["output_ids"] = [file_id for file_id in ids if file_id not in archives]
        if last_id:
            review["pending_zip"] = {"file_id": last_id, "revision": revision}
        return bool(first_edit or last_id or advanced or renew or record.get("python_release"))

    def record_workspace_edit(self, record: dict, revision: int) -> None:
        # The new head already exists inside this transaction, so the old
        # result is no longer marked current. Only commit_workspace_repair_locked
        # can replace a revision with reviewer errors after diagnosis and trial.
        if record.get("independent_acceptance"):
            live = self._lease(record["task_id"], record["lease_token"], record["fence"])
            prior = live.get("independent_result")
            check = live["steps"][1]["independent_check"]
            if (("scenarios" in check and (not prior or prior["revision"] != revision - 1
                                          or not passed(prior) or scenario_problem(check, prior)))
                    or (prior and prior["revision"] == revision - 1 and prior["errors"])):
                raise AgentTaskConflictError("Independent check errors require a tested repair.")
        if self._set_workspace_edit(record, revision):
            self._save(record)
        self.actions.commit_locked(record, "workspace_edit", revision=revision, changed=True)

    def commit_workspace_repair_locked(
        self, task: dict, snapshot: dict, *, suite: dict, digest: str,
        acceptance: dict | None, independent: dict | None, fixture: FixtureTrial | None = None,
    ) -> dict:
        """Advance one failed release to its tested replacement in a single write."""
        from audrey.agent_code_repair import _implementation
        from audrey.agent_repair_batch import investigation_changes, repair_batch_changes
        from audrey.app_state.coding_workspaces import CodingWorkspacesRepository

        if not self._conn.in_transaction:
            raise RuntimeError("A tested repair requires a workspace transaction.")
        command = self.actions.active_repair()
        if command is None:
            raise AgentTaskConflictError("Missing pending workspace repair.")
        edit = command["edit"]
        base = edit["expected_revision"]
        _integer(base, 1, 2**63 - 2)
        _validate_digests((command["key"], digest))
        live = self._lease(task["task_id"], task["lease_token"], task["fence"])
        self._context(live)
        self._account(live)
        self._budget(live)
        stage = next((s["id"] for s in live["steps"] if s["status"] == "running"), None)
        repair = release_repair(live, base, stage) if stage in {"research", "review"} else None
        if (live["user_id"] != task["user_id"] or live["revision"] != task["revision"]
                or not repair or not repair.receipt
                or command["key"] in repair.tried_repairs or not self.actions.matches_base_locked(base)):
            raise AgentTaskConflictError("The failed workspace or repair decision changed.")
        validate_python_release(
            live["python_release"], coding_workspace=live["coding_workspace"],
            coding_permissions=live.get("coding_permissions"),
        )
        workspace = CodingWorkspacesRepository(self._conn)
        owner = {"user_id": live["user_id"], "project_id": live["project_context"]["project_id"]}
        head = workspace.snapshot_locked(**owner)
        if head["revision"] != base:
            raise AgentTaskConflictError("The pending source replacement no longer matches.")
        if command.get("investigation") is True:
            if stage != "review" or fixture is not None:
                raise AgentTaskConflictError("The investigation is no longer current.")
            try:
                changes = investigation_changes(edit, head["files"])
            except (ValueError, KeyError, TypeError):
                raise AgentTaskConflictError("The pending implementation changes no longer match.") from None
        elif edit["action"] == "apply":
            changes = repair_batch_changes(edit, head["files"])
            if changes is None or fixture is not None:
                raise AgentTaskConflictError("The pending implementation changes no longer match.")
        elif edit["action"] == "replace":
            path, old, new = edit["path"], edit["old_text"], edit["new_text"]
            text = head["files"].get(path, "")
            start = text.find(old)
            if (not old.strip() or not new.strip() or old.rstrip() == new.rstrip()
                    or start < 0 or text.find(old, start + 1) >= 0):
                raise AgentTaskConflictError("The pending source replacement no longer matches.")
            changes = {path: text.replace(old, new, 1)}
            if not _implementation(path) and (
                not fixture or not fixture.matches(repair, command, text, changes[path])
                or fixture.rejection(suite, acceptance)
            ):
                raise AgentTaskConflictError("The pending source replacement no longer matches a permitted setup repair.")
        else:
            raise AgentTaskConflictError("The pending repair is invalid.")
        revision = base + 1
        if snapshot != {"revision": revision, "files": {**head["files"], **changes}}:
            raise AgentTaskConflictError("The tested source differs from the pending repair.")
        request = CodeSnapshotRequest.from_workspace(snapshot["files"], filename=live["python_release"])
        if render_code_snapshot(request).sha256 != digest:
            raise AgentTaskConflictError("The repair archive digest changed.")

        saved = validate_test_receipt(suite)
        if saved["revision"] != revision:
            raise AgentTaskConflictError("The repair test result belongs to another revision.")
        if reason := repair_rejection(
            live, saved, validate_test_receipt(acceptance, acceptance=True) if acceptance else None,
            validate_test_receipt(independent, acceptance=True) if independent else None,
            target_ids=tuple(command["target_ids"]), root_replay_missing="test_acceptance.py" not in snapshot["files"],
        ):
            raise AgentTaskConflictError(reason)
        self._set_workspace_test(live, saved, digest, acceptance)
        work = live["steps"][1]
        if fixture is not None:
            work["release_check"]["last_setup_repair"] = revision
            if fixture.argument:
                work["release_check"]["setup_argument"] = fixture.argument
        pinned = work.get("independent_check", {}).get("source")
        if (bool(pinned) and passed(work["release_check"]["acceptance"])) != (independent is not None):
            raise AgentTaskConflictError("The independent checks changed during the repair.")
        if independent is not None:
            self._set_independent_result(live, revision, digest, independent)

        if workspace.apply_locked(**owner, expected_revision=base, changes=changes) != snapshot:
            raise AgentTaskConflictError("The saved repair differs from the tested source.")
        self._set_workspace_edit(live, revision)
        self._save(live)
        # A first missing replay has no executed tests to report for this
        # repair. Show the suite result and retain no_tests on the release.
        self.actions.annotate_workspace_locked(
            live, action="repair", revision=revision, outcome="saved", suite=saved,
            acceptance=acceptance if "test_acceptance.py" in snapshot["files"] else None, independent=independent,
        )
        self.actions.commit_locked(live, "workspace_repair", changed=True, **{
            key: saved[key] for key in ("revision", "status", "tests_run", "failures", "errors", "skipped")
        })
        return {**saved, "current": True}

    @staticmethod
    def pending_workspace_zip(record: dict) -> dict | None:
        pending = _review_step(record["steps"]).get("pending_zip")
        if pending is None:
            return None
        for output in record["outputs"]:
            if output["file_id"] == pending["file_id"]:
                return {**pending, "filename": output["filename"]}
        raise AgentTaskLimitError("The previous workspace ZIP is unavailable.")

    def record_output(
        self, record: dict, *, file_id: str, stage: str, workspace_revision: int | None = None,
        archive_sha256: str | None = None,
    ) -> None:
        """Publish current-version metadata inside the native publication transaction.

        The caller holds both catalog locks and has just checked the live lease,
        stage and storage deletion fences. Successful identical reuse counts as
        publication, even when its immutable receipt predates a newer version.
        """
        if stage not in {"research", "review"} or self._internal(record)["current_step"] != stage:
            raise AgentTaskConflictError("The file publication stage changed.")
        row = self._conn.execute(
            "SELECT filename FROM app_agent_outputs WHERE file_id=? AND task_id=? AND user_id=? AND status='ready'",
            (file_id, record["task_id"], record["user_id"]),
        ).fetchone()
        if row is None:
            raise AgentTaskConflictError("The published output is unavailable.")
        if record.get("require_release_approval") and (
            not workspace_revision or row["filename"] != record.get("python_release")
            or not archive_sha256 or archive_sha256 != publishable_digest(record, workspace_revision)
        ):
            raise AgentTaskConflictError("The file is outside this approval.")
        step = next(item for item in record["steps"] if item["id"] == stage)
        if "output_ids" not in step:
            # A pre-upgrade unfinished step may already have unclassified files.
            # A new success cannot establish what those other filenames mean.
            step.update(output_ids=[], output_history_unknown=True)
        versions = {item["file_id"]: item["filename"] for item in self._conn.execute(
            "SELECT file_id,filename FROM app_agent_outputs WHERE task_id=? AND user_id=? AND status='ready'",
            (record["task_id"], record["user_id"]),
        ).fetchall()}
        step["output_ids"] = [item for item in step["output_ids"] if versions.get(item) != row["filename"]]
        step["output_ids"].append(file_id)
        if record["coding_workspace"] and row["filename"].lower().endswith(".zip"):
            # Publication validated the head in this transaction. Keep the
            # last proven revision per immutable archive across edits/reruns.
            # Never infer an older archive's revision from the current Project.
            _integer(workspace_revision, 1, 2**63 - 1)
            review = _review_step(record["steps"])
            if filename := record.get("python_release"):
                if (stage != "review" or filename != row["filename"] or not archive_sha256
                        or publishable_digest(record, workspace_revision) != archive_sha256):
                    raise AgentTaskConflictError("The ZIP does not match the verified Python release.")
                review["release_download"] = {"file_id": file_id, "sha256": archive_sha256}
            review.setdefault("zip_revisions", {})[file_id] = workspace_revision
            review.pop("pending_zip", None)
        self._save(record)
        self.actions.commit_locked(record, "create_file", file_id=file_id, workspace_revision=workspace_revision)

    def _queue_capacity(self, user_id: str, limits: dict, *, exclude_task_id: str | None = None) -> None:
        queued = self._conn.execute(
            "SELECT COUNT(*) AS total,COALESCE(SUM(user_id=?),0) AS owned "
            "FROM app_agent_tasks WHERE status IN ('queued','running','paused') "
            "AND (? IS NULL OR task_id!=?)",
            (user_id, exclude_task_id, exclude_task_id),
        ).fetchone()
        if (
            queued["owned"] >= limits["max_queued_per_user"]
            or queued["total"] >= limits["max_queued_global"]
        ):
            raise AgentTaskError("Agent task capacity reached.")

    async def create(
        self, *, user_id: str, objective: str, request_id: str, limits: dict | None = None,
        project_id: str | None = None,
        knowledge_entry_id: str | None = None, knowledge_entry_revision: int | None = None,
        file_inputs=None, knowledge_file_sources=None, coding_workspace: bool = False,
        coding_permissions: list[CodingPermission] | None = None,
        python_release: str | None = None, require_release_approval: bool = False,
        independent_acceptance: bool = False, allow_fixture_repairs: bool = False,
        allow_inline_fixture_repairs: bool = False,
    ) -> dict:
        objective = _text(objective, maximum=8000, name="objective")
        request_id = _text(request_id, maximum=200, name="request identity")
        limits = _limits(limits)
        if type(coding_workspace) is not bool:
            raise AgentTaskError("Invalid coding workspace selection.")
        if coding_workspace and project_id is None:
            raise AgentTaskError("Coding Agents require a Project.")
        if coding_permissions is not None and (
            not coding_workspace or not isinstance(coding_permissions, list)
            or any(item not in CODING_PERMISSIONS for item in coding_permissions)
            or len(set(coding_permissions)) != len(coding_permissions)
        ):
            raise AgentTaskError("Invalid coding permissions.")
        # Older clients and saved tasks used the full set. An empty list
        # explicitly grants inspection only and must survive a rerun.
        permissions = [item for item in CODING_PERMISSIONS if coding_permissions is None or item in coding_permissions]
        if type(require_release_approval) is not bool or (require_release_approval and python_release is None):
            raise AgentTaskError("Publication approval requires a verified Python ZIP.")
        if type(independent_acceptance) is not bool or (independent_acceptance and python_release is None):
            raise AgentTaskError("Independent acceptance requires a verified Python ZIP.")
        if type(allow_fixture_repairs) is not bool or (allow_fixture_repairs and not independent_acceptance):
            raise AgentTaskError("Fixture repairs require a verified Python ZIP with independent checks.")
        if type(allow_inline_fixture_repairs) is not bool or (allow_inline_fixture_repairs and not allow_fixture_repairs):
            raise AgentTaskError("Inline fixture repairs require test setup repair permission.")
        if python_release is not None:
            validate_python_release(python_release, coding_workspace=coding_workspace, coding_permissions=permissions)
        from audrey.agent_file_inputs import FILES_CHANGED, CapturedFileInputs

        if file_inputs is not None and (
            not isinstance(file_inputs, CapturedFileInputs) or file_inputs.owner_id != user_id
            or file_inputs.project_id != project_id or len(file_inputs.pins) > 3
        ):
            raise AgentTaskError("Invalid selected Project files.")
        selected_pins = file_inputs.pins if file_inputs is not None else ()
        if knowledge_file_sources is not None:
            from audrey.agent_knowledge_files import CapturedKnowledgeFileSources

            if (not isinstance(knowledge_file_sources, CapturedKnowledgeFileSources)
                    or knowledge_file_sources.owner_id != user_id
                    or knowledge_file_sources.project_id != project_id
                    or len(knowledge_file_sources.proofs) > 96):
                raise AgentTaskError("Invalid Project knowledge sources.")
        if project_id is not None:
            project_id = _text(project_id, maximum=300, name="Project identity")
        if (knowledge_entry_id is None) != (knowledge_entry_revision is None):
            raise AgentTaskError("Project knowledge identity and revision must be supplied together.")
        if knowledge_entry_id is not None:
            knowledge_entry_id = _text(knowledge_entry_id, maximum=300, name="Project knowledge identity")
            _integer(knowledge_entry_revision, 1, 2**63 - 1)
            if project_id is None:
                raise AgentTaskError("Project knowledge tasks require a Project.")

        def work() -> dict:
            self._owner(user_id)
            existing = self._conn.execute(
                "SELECT * FROM app_agent_tasks WHERE user_id=? AND request_id=?",
                (user_id, request_id),
            ).fetchone()
            if existing is not None:
                record = self._record(existing)
                if (record["coding_workspace"] != coding_workspace
                        or record.get("python_release") != python_release
                        or record.get("require_release_approval", False) != require_release_approval
                        or record.get("allow_fixture_repairs", False) != allow_fixture_repairs
                        or record.get("allow_inline_fixture_repairs", False) != allow_inline_fixture_repairs
                        or list(record.get("coding_permissions", CODING_PERMISSIONS)) != permissions):
                    raise AgentTaskConflictError("Request identity already used for a different coding workspace selection.")
                saved_project = record["project_context"]["project_id"] if record["project_context"] else None
                saved_origin = record["project_context"].get("origin_entry") if record["project_context"] else None
                requested_origin = {"id": knowledge_entry_id, "revision": knowledge_entry_revision} if knowledge_entry_id is not None else None
                saved_files = sorted(pin["file_id"] for _project, pin in self._file_input_pins(record["task_id"], user_id))
                requested_files = sorted(pin["file_id"] for pin in selected_pins)
                if (record["objective"] != objective or saved_project != project_id or saved_origin != requested_origin
                        or saved_files != requested_files or any(
                            type(pin.get("private_required", False)) is not bool
                            or pin.get("private_required", False) != record["private_required"] for pin in selected_pins)):
                    raise AgentTaskConflictError("Request identity already used for another objective, Project or knowledge entry.")
                return self._public(record)
            try:
                private_required = self._project_contexts.project_privacy(user_id, project_id) if project_id is not None else False
            except AgentProjectAccessError:
                raise AgentTaskAccessError("Project context is unavailable.") from None
            if any(type(pin.get("private_required", False)) is not bool
                   or pin.get("private_required", False) != private_required for pin in selected_pins):
                raise AgentTaskContextError(FILES_CHANGED)
            self._queue_capacity(user_id, limits)
            saved = self._conn.execute(
                "SELECT COUNT(*) AS total,COALESCE(SUM(user_id=?),0) AS owned "
                "FROM app_agent_tasks", (user_id,),
            ).fetchone()
            if saved["owned"] >= 200 or saved["total"] >= 5000:
                raise AgentTaskError("Agent task capacity reached.")
            task_id, now = str(uuid.uuid4()), _stamp(self._clock())
            steps = [{"id": key, "label": label, "status": "pending", "result": "",
                      **({"output_ids": []} if key in {"research", "review"} else {})}
                     for key, label in _STEP_LABELS]
            if coding_workspace:
                work_step = next(step for step in steps if step["id"] == "research")
                if permissions != list(CODING_PERMISSIONS):
                    work_step["coding_permissions"] = permissions
                if python_release is not None:
                    work_step["python_release"] = python_release
                    if independent_acceptance:
                        work_step["independent_check"] = {}
                    if allow_fixture_repairs:
                        work_step["allow_fixture_repairs"] = True
                        if allow_inline_fixture_repairs:
                            work_step["allow_inline_fixture_repairs"] = True
                    if require_release_approval:
                        work_step["require_release_approval"] = True
            columns = ("task_id,user_id,request_id,objective,status,limits_json,steps_json,created_at,"
                       "updated_at,private_required")
            values = "?,?,?,?,'queued',?,?,?,?,?"
            # Omit the new column for ordinary tasks when preparing legacy
            # records for migration. Its database default is false.
            if coding_workspace:
                columns += ",coding_workspace"
                values += ",1"
            self._conn.execute(
                f"INSERT INTO app_agent_tasks ({columns}) VALUES ({values})",  # noqa: S608 — fixed SQL fragments
                (task_id, user_id, request_id, objective, json.dumps(limits), json.dumps(steps), now, now, int(private_required)),
            )
            if project_id is not None:
                try:
                    self._project_contexts.capture(
                        task_id=task_id, user_id=user_id, project_id=project_id, objective=objective,
                        knowledge_entry_id=knowledge_entry_id, knowledge_entry_revision=knowledge_entry_revision,
                        file_sources=knowledge_file_sources, private_required=private_required,
                    )
                except AgentProjectAccessError:
                    raise AgentTaskAccessError("Project context is unavailable.") from None
                except AgentProjectChangedError as error:
                    raise AgentTaskConflictError(str(error)) from None
            for position, pin in enumerate(selected_pins):
                if self._file_input_service is None or not self._file_input_service.is_current(user_id, project_id, pin):
                    raise AgentTaskContextError(FILES_CHANGED)
                self._conn.execute(
                    "INSERT INTO app_agent_file_inputs(task_id,user_id,project_id,position,file_id,pin_json) VALUES (?,?,?,?,?,?)",
                    (task_id, user_id, project_id, position, pin["file_id"], json.dumps(pin, ensure_ascii=False, separators=(",", ":"))),
                )
            return self._public(self._load(task_id, user_id))

        return await asyncio.to_thread(self._transaction, work)

    async def list(self, *, user_id: str, limit: int = 50, summary: bool = False, project_id: str | None = None) -> list[dict]:
        _integer(limit, 1, 200)
        if type(summary) is not bool:
            raise AgentTaskError("Invalid task summary option.")
        if project_id is not None:
            project_id = _text(project_id, maximum=300, name="Project identity")

        def work() -> list[dict]:
            with self._lock:
                self._owner(user_id)
                if project_id is not None:
                    try:
                        self._project_contexts.require_project(user_id, project_id)
                    except AgentProjectAccessError:
                        raise AgentTaskAccessError("Project context is unavailable.") from None
                if summary:
                    rows = self._conn.execute(
                        "SELECT task_id,objective,title,status,revision,created_at,updated_at,private_required,coding_workspace,"
                        "'' AS result,error,attempts,"
                        "json_extract(steps_json,'$[0].status') AS plan_status,"
                        "json_extract(steps_json,'$[1].status') AS research_status,"
                        "json_extract(steps_json,'$[2].status') AS review_status,"
                        "json_extract(steps_json,'$[2].release_approval.status') AS approval_status,"
                        "EXISTS(SELECT 1 FROM app_agent_input_requests q WHERE q.task_id=app_agent_tasks.task_id "
                        "AND q.answer IS NULL AND q.dismissed_at IS NULL) AS has_pending_input "
                        "FROM app_agent_tasks WHERE user_id=? AND (? IS NULL OR EXISTS "
                        "(SELECT 1 FROM app_agent_project_contexts c WHERE c.task_id=app_agent_tasks.task_id AND c.project_id=?)) "
                        "ORDER BY created_at DESC,task_id DESC LIMIT ?", (user_id, project_id, project_id, limit),
                    ).fetchall()
                    return [self._summary_payload(row, user_id) for row in rows]
                return [self._public(self._record(row)) for row in self._conn.execute(
                    "SELECT * FROM app_agent_tasks WHERE user_id=? AND (? IS NULL OR EXISTS "
                    "(SELECT 1 FROM app_agent_project_contexts c WHERE c.task_id=app_agent_tasks.task_id AND c.project_id=?)) "
                    "ORDER BY created_at DESC,task_id DESC LIMIT ?", (user_id, project_id, project_id, limit),
                ).fetchall()]

        return await asyncio.to_thread(work)

    def _summary_payload(self, row: sqlite3.Row, user_id: str) -> dict:
        return {
            "id": row["task_id"],
            **{key: row[key] for key in _PUBLIC_FIELDS},
            "private_required": bool(row["private_required"]),
            "title": row["title"] or fallback_conversation_title(row["objective"]),
            "status": "waiting_for_input" if row["status"] == "paused" and row["has_pending_input"] else row["status"],
            "summary": True,
            **({"approval_pending": True} if row["approval_status"] == "pending" else {}),
            "input_requests": [],
            "project_context": self._project_contexts.public(task_id=row["task_id"], user_id=user_id),
            **({"coding_workspace": True} if row["coding_workspace"] else {}),
            **({"file_inputs": selected} if (selected := self._file_inputs_public(row["task_id"], user_id)) is not None else {}),
            "steps": [{
                "id": key, "label": label, "status": row[f"{key}_status"], "result": "",
            } for key, label in _STEP_LABELS],
        }

    async def get(self, *, user_id: str, task_id: str) -> dict:
        def work() -> dict:
            with self._lock:
                return self._public(self._load(task_id, user_id))

        return await asyncio.to_thread(work)

    def response_snapshot(self, *, user_id: str, tasks: list[dict]) -> list[dict]:
        """Refresh normal progress after the last await, without replaying an action.

        The worker may claim or checkpoint between an asynchronous read/commit and
        its HTTP response. Read current bodies at one serialized boundary instead
        of treating that successful progress as an optimistic-write conflict.
        Erased owners/tasks and changed input metadata retain the strict fence.
        """
        if len(tasks) > 200:
            raise AgentTaskError("Agent response exceeds its allowance.")

        def work() -> list[dict]:
            self._owner(user_id)
            values = []
            for payload in tasks:
                try:
                    self.fence_response(user_id=user_id, tasks=[payload])
                except AgentTaskConflictError:
                    if payload.get("summary"):
                        row = self._conn.execute(
                            "SELECT task_id,objective,title,status,revision,created_at,updated_at,private_required,coding_workspace,"
                            "'' AS result,error,attempts,"
                            "json_extract(steps_json,'$[0].status') AS plan_status,"
                            "json_extract(steps_json,'$[1].status') AS research_status,"
                            "json_extract(steps_json,'$[2].status') AS review_status,"
                            "json_extract(steps_json,'$[2].release_approval.status') AS approval_status,"
                            "EXISTS(SELECT 1 FROM app_agent_input_requests q WHERE q.task_id=t.task_id "
                            "AND q.answer IS NULL AND q.dismissed_at IS NULL) AS has_pending_input "
                            "FROM app_agent_tasks t WHERE user_id=? AND task_id=?",
                            (user_id, payload["id"]),
                        ).fetchone()
                        if row is None:
                            raise AgentTaskAccessError("Agent task is unavailable.") from None
                        current = self._summary_payload(row, user_id)
                    else:
                        current = self._public(self._load(payload["id"], user_id))
                    if any(current.get(key) != payload.get(key) for key in ("project_context", "file_inputs", "private_required")):
                        raise AgentTaskConflictError("Agent task changed. Refresh before trying again.") from None
                    values.append(current)
                else:
                    values.append(payload)
            return values

        return self._transaction(work)

    def fence_response(self, *, user_id: str, tasks: list[dict] | tuple = ()) -> None:
        """Reject erased/revised task bodies synchronously after a route's last await."""
        if len(tasks) > 200:
            raise AgentTaskError("Agent response exceeds its allowance.")
        with self._lock:
            self._owner(user_id)
            for payload in tasks:
                row = self._conn.execute(
                    "SELECT revision,status,private_required,EXISTS(SELECT 1 FROM app_agent_input_requests q "
                    "WHERE q.task_id=t.task_id AND q.answer IS NULL AND q.dismissed_at IS NULL) AS waiting "
                    "FROM app_agent_tasks t WHERE task_id=? AND user_id=?", (payload["id"], user_id),
                ).fetchone()
                if row is None:
                    raise AgentTaskAccessError("Agent task is unavailable.")
                status = "waiting_for_input" if row["status"] == "paused" and row["waiting"] else row["status"]
                if (type(payload.get("private_required")) is not bool
                    or bool(row["private_required"]) != payload["private_required"]
                    or row["revision"] != payload["revision"] or status != payload["status"]) or (
                    payload.get("input_requests") and self._input_history(payload["id"])[0] != payload["input_requests"]
                ) or (
                    self._project_contexts.public(task_id=payload["id"], user_id=user_id) != payload.get("project_context")
                ) or (
                    self._file_inputs_public(payload["id"], user_id) != payload.get("file_inputs")
                ) or (
                    (receipt := payload.get("test_result")) is not None
                    and receipt["current"] != self._revision_current(
                        user_id, payload.get("project_context"), receipt["revision"],
                    )
                ):
                    raise AgentTaskConflictError("Agent task changed. Refresh before trying again.")

    async def delete(self, *, user_id: str, task_id: str, expected_revision: int) -> bool:
        """Erase terminal history and its receipts; cancel running work first."""
        _integer(expected_revision, 1, 2**63 - 1)

        def work() -> bool:
            record = self._load(task_id, user_id)
            if record["revision"] != expected_revision:
                raise AgentTaskConflictError("Agent task changed. Refresh before trying again.")
            if record["status"] not in {"completed", "cancelled", "failed"}:
                raise AgentTaskConflictError("Cancel active agent work before deleting it.")
            self._conn.execute("DELETE FROM app_agent_tasks WHERE task_id=?", (task_id,))
            return True

        return await asyncio.to_thread(self._transaction, work)

    def _candidates(self, now: dt.datetime, *, leaving: str = "") -> list[sqlite3.Row]:
        """Find claimable jobs, ignoring the lease about to be released.

        Rotate owners first, then place continuations behind the owner's
        waiting jobs. A sequence breaks ties when saves share a timestamp.
        Leave a ready Watch two seconds to claim the same account so a
        stopped Watch worker cannot strand an Agent.
        """
        return self._conn.execute(
            """
            SELECT t.task_id FROM app_agent_tasks t JOIN app_users u ON u.user_id=t.user_id
            WHERE u.status='active' AND NOT EXISTS (
                SELECT 1 FROM account_deletion_requests d WHERE d.user_id=u.user_id
            ) AND t.task_id!=:leaving AND (t.status='queued' OR
                (t.status='running' AND t.lease_expires_at<=:now))
            AND NOT EXISTS (
                SELECT 1 FROM app_agent_tasks other WHERE other.user_id=t.user_id
                AND other.status='running' AND other.task_id NOT IN (t.task_id,:leaving)
            ) AND NOT EXISTS (
                SELECT 1 FROM app_watch_runs w WHERE w.user_id=t.user_id AND w.status='running'
            ) AND NOT EXISTS (
                SELECT 1 FROM app_watch_runs w WHERE w.user_id=t.user_id AND w.status='queued'
                AND w.available_at<=:now AND EXISTS (
                    SELECT 1 FROM app_agent_tasks q WHERE q.user_id=t.user_id
                    AND q.status='queued' AND q.updated_at>:grace
                    AND json_extract(q.steps_json,'$[1].yield_order') IS NOT NULL
                )
            )
            ORDER BY MAX(t.created_at,COALESCE((SELECT MAX(p.updated_at) FROM app_agent_tasks p
                WHERE p.user_id=t.user_id AND p.attempts>0),'')),
                CASE WHEN json_extract(t.steps_json,'$[1].yield_order') IS NULL
                    THEN t.created_at ELSE t.updated_at END,
                COALESCE(json_extract(t.steps_json,'$[1].yield_order'),0),t.task_id LIMIT :count
            """,
            {"now": _stamp(now), "leaving": leaving, "grace": _stamp(now - dt.timedelta(seconds=2)),
             "count": 1 if leaving else 1000},
        ).fetchall()

    def _yield_at_checkpoint(self, record: dict, step: dict, *, watches_enabled: bool) -> None:
        """Release this owner only if another job could use the turn."""
        now = self._clock()
        if not self._candidates(now, leaving=record["task_id"]):
            if not watches_enabled or not self._conn.execute(
                "SELECT 1 FROM app_watch_runs WHERE user_id=? AND status='queued' AND available_at<=? LIMIT 1",
                (record["user_id"], _stamp(now)),
            ).fetchone():
                return
        # Preserve the active stage across this clean handoff. A control,
        # expired lease or failed context check still interrupts it normally.
        # Queue ordering and attempt accounting have one shared location
        # for the task, even when the active stage is Review.
        record["steps"][1]["yield_order"] = self._conn.execute(
            "SELECT COALESCE(MAX(json_extract(steps_json,'$[1].yield_order')),0)+1 "
            "FROM app_agent_tasks WHERE status='queued'",
        ).fetchone()[0]
        step["status"] = "pending"
        record.update(status="queued", lease_token="", lease_expires_at=None, accounted_at=None)

    def _commit_segment(self, record: dict, stage: str, operation_id: str) -> None:
        """Close the current reservation and tool calls made in this segment."""
        owner = (record["task_id"], record["fence"], stage)
        if not self._conn.execute(
            "SELECT 1 FROM app_agent_operations WHERE operation_id=? AND task_id=? "
            "AND fence=? AND step_id=? AND status='reserved'", (operation_id, *owner),
        ).fetchone():
            raise AgentTaskConflictError("The checkpoint operation changed or expired.")
        self._conn.execute(
            "UPDATE app_agent_operations SET status='committed',committed_at=? "
            "WHERE task_id=? AND fence=? AND step_id=? AND status='reserved'",
            (_stamp(self._clock()), *owner),
        )

    async def yield_after_repair(
        self, *, task_id: str, lease_token: str, fence: int, operation_id: str, stage: str,
        revision: int, watches_enabled: bool, rejected_key: str | None = None,
    ) -> bool:
        """Share a turn after a saved edit or a recorded ZIP repair rejection."""
        def work() -> bool:
            record = self._lease(task_id, lease_token, fence)
            self._context(record)
            self._account(record)
            self._budget(record)
            step = next((s for s in record["steps"] if s["status"] == "running"), None)
            if not step or step["id"] != stage or stage not in {"research", "review"}:
                raise AgentTaskConflictError("Agent stage changed before the repair handoff.")
            if rejected_key is not None:
                repair = release_repair(record, revision, stage)
                if not repair or rejected_key not in repair.tried_repairs:
                    raise AgentTaskConflictError("The repair decision changed before the handoff.")
            else:
                # Only leave when the next claim can recover the test result
                # or run the missing test against this exact saved edit.
                if (record.get("python_release") or not has_run_tests(record)
                        or not {"edit", "test"}.issubset(record.get("coding_permissions", CODING_PERMISSIONS))):
                    return False
                if (step.get("coding_edit_revision") != revision
                        or not self._revision_current(record["user_id"], record["project_context"], revision)):
                    raise AgentTaskConflictError("The saved edit changed before the repair handoff.")
            self.actions.require_drained_locked(task_id)
            self._yield_at_checkpoint(record, step, watches_enabled=watches_enabled)
            if record["status"] != "queued":
                return False
            self._commit_segment(record, stage, operation_id)
            self._save(record)
            return True

        return await asyncio.to_thread(self._transaction, work)

    async def claim(self, *, lease_seconds: int = 60, max_attempts: int = 6) -> dict | None:
        _integer(lease_seconds, 1, 3600)
        _integer(max_attempts, 1, 100)

        def work() -> dict | None:
            now = self._clock()
            for row in self._candidates(now):
                record = self._load(row["task_id"])
                work_step = next(step for step in record["steps"] if step["id"] == "research")
                continuing = record["status"] == "queued" and work_step.pop("yield_order", None) is not None
                # An owner decision continues the reviewed delivery without
                # spending another attempt or reopening the model's work.
                if record["status"] == "queued" and _review_step(record["steps"]).pop("delivery_ready", False):
                    continuing = True
                self._account(record)
                try:
                    self._context(record)
                except AgentTaskContextError:
                    record.update(status="failed", error=CONTEXT_CHANGED)
                    self._clear_lease(record)
                    self._save(record)
                    insert_agent_notice(self._conn, record, created_at=record["updated_at"])
                    continue
                if (not continuing and record["attempts"] - record["attempt_base"] >= max_attempts) or _time_exhausted(record):
                    error = (
                        "Agent execution allowance exhausted."
                        if _time_exhausted(record)
                        else "Automatic retry limit reached. Use Run again to retry this Agent."
                    )
                    record.update(status="failed", error=error)
                    self._clear_lease(record)
                    self._save(record)
                    insert_agent_notice(self._conn, record, created_at=record["updated_at"])
                    continue
                # An expired lease has an unknown dispatch outcome. Preserve
                # its history without treating an unobserved response as success.
                if not continuing:
                    self._interrupt_events(record)
                record.update(
                    status="running", attempts=record["attempts"] + int(not continuing), fence=record["fence"] + 1,
                    lease_token=secrets.token_urlsafe(32),
                    lease_expires_at=_stamp(now + dt.timedelta(seconds=lease_seconds)),
                    accounted_at=_stamp(now), error="",
                )
                for step in record["steps"]:
                    if step["status"] != "completed":
                        step["status"] = "running"
                        break
                self._save(record)
                return self._internal(record)
            return None

        return await asyncio.to_thread(self._transaction, work)

    claim_next = claim

    async def validate_lease(self, *, task_id: str, lease_token: str, fence: int) -> bool:
        def work() -> bool:
            with self._lock:
                record = self._lease(task_id, lease_token, fence)
                self._context(record)
                self._account(record)
                self._budget(record)
                return True

        return await asyncio.to_thread(work)

    async def heartbeat(
        self, *, task_id: str, lease_token: str, fence: int, lease_seconds: int = 60,
    ) -> dict:
        _integer(lease_seconds, 1, 3600)

        def work() -> dict:
            record = self._lease(task_id, lease_token, fence)
            self._context(record)
            self._account(record)
            self._budget(record)
            record["lease_expires_at"] = _stamp(max(
                dt.datetime.fromisoformat(record["lease_expires_at"]),
                self._clock() + dt.timedelta(seconds=lease_seconds),
            ))
            self._save(record, revision=False)
            return self._internal(record)

        return await asyncio.to_thread(self._transaction, work)

    async def reserve_operation(
        self, *, task_id: str, lease_token: str, fence: int, step_id: str,
    ) -> str:
        def work() -> str:
            record = self._lease(task_id, lease_token, fence)
            self._context(record)
            self._account(record)
            self._budget(record)
            if step_id not in {key for key, _ in _STEP_LABELS} or self._internal(record)["current_step"] != step_id:
                raise AgentTaskConflictError("Agent step changed.")
            if _operations_left(record) <= 0:
                raise AgentTaskStalledError("Agent operation allowance exhausted.")
            # A long build can retain many receipts. Check for a single recent
            # reservation before inserting instead of counting all prior calls.
            first = self._conn.execute(
                "SELECT 1 FROM app_agent_operations WHERE task_id=? AND fence=? AND step_id=? "
                "ORDER BY rowid DESC LIMIT 1", (task_id, fence, step_id),
            ).fetchone() is None
            operation_id = str(uuid.uuid4())
            self._conn.execute(
                "INSERT INTO app_agent_operations "
                "(operation_id,task_id,fence,step_id,status,created_at) VALUES (?,?,?,?,'reserved',?)",
                (operation_id, task_id, fence, step_id, _stamp(self._clock())),
            )
            if first and not self._conn.execute(
                "SELECT 1 FROM app_agent_events WHERE task_id=? AND attempt=? AND stage=? "
                "AND kind='stage' AND state='started'", (task_id, record["attempts"], step_id),
            ).fetchone():
                self._start_event(record, stage=step_id, kind="stage")
            record["operations"] += 1
            self._save(record)
            return operation_id

        return await asyncio.to_thread(self._transaction, work)

    async def save_work_progress(
        self, *, task_id: str, lease_token: str, fence: int, note: str,
        scope_guard: Callable[[], None] | None = None,
    ) -> dict:
        """Replace one generated Work draft without completing or replaying work."""
        note = _text(note, maximum=4000, name="Work progress")
        if scope_guard is not None and not callable(scope_guard):
            raise AgentTaskError("Invalid Work progress scope.")

        def work() -> dict:
            record = self._lease(task_id, lease_token, fence)
            self._context(record)
            self._account(record)
            self._budget(record)
            if self._internal(record)["current_step"] != "research":
                raise AgentTaskConflictError("Only the active Work stage can save progress.")
            step = next(item for item in record["steps"] if item["id"] == "research")
            # The native binding can expire while this transaction waits for
            # the write lock. Recheck it here, including identical-note retries.
            if scope_guard is not None:
                scope_guard()
            previous = step.get("progress")
            if previous is not None and previous["note"] == note:
                self.actions.commit_locked(record, "save_progress", saved_at=previous["saved_at"], changed=False)
                return dict(previous)
            progress = {"note": note, "saved_at": _stamp(self._clock())}
            step["progress"] = progress
            self._save(record)
            self.actions.commit_locked(record, "save_progress", saved_at=progress["saved_at"], changed=True)
            return dict(progress)

        return await asyncio.to_thread(self._transaction, work)

    @staticmethod
    def _require_release(record: dict) -> None:
        if not (filename := record.get("python_release")):
            return
        download = _review_step(record["steps"]).get("release_download") or {}
        for item in record["outputs"]:
            revision = item.get("workspace_revision")
            if (revision and item["current"] is True and item["filename"] == filename
                    and item["file_id"] == download.get("file_id") and download.get("sha256")
                    and publishable_digest(record, revision) == download["sha256"]):
                return
        raise AgentTaskLimitError("The current revision needs a verified Python ZIP. Saved edits are retained.")

    async def checkpoint(
        self, *, task_id: str, lease_token: str, fence: int, step_id: str, result: str,
    ) -> dict:
        result = _text(result, maximum=64000, name="step result")

        def work() -> dict:
            record = self._lease(task_id, lease_token, fence)
            self._context(record)
            self._account(record)
            self._budget(record)
            if step_id == "review" and self.pending_workspace_zip(record):
                raise AgentTaskLimitError("The ZIP needs the latest saved edits. Use Run again to retry Review.")
            if step_id == "review":
                self._require_release(record)
            saved_result = _output_links(result, record["outputs"]) if step_id in {"research", "review"} else result
            step = next((item for item in record["steps"] if item["id"] == step_id), None)
            if step is not None and step["status"] == "completed" and step["result"] == saved_result:
                return self._internal(record)
            if step is None or self._internal(record)["current_step"] != step_id:
                raise AgentTaskConflictError("Agent step changed.")
            if step_id != "plan":
                self.actions.require_drained_locked(task_id)
            if self._conn.execute(
                "SELECT 1 FROM app_agent_operations WHERE task_id=? AND fence=? AND step_id=? "
                "AND status='reserved'", (task_id, fence, step_id),
            ).fetchone() is None:
                raise AgentTaskConflictError("Reserve the agent operation before committing its result.")
            step.update(status="completed", result=saved_result)
            if step_id == "review":
                step.pop("approval_report", None)
                step.pop("review_continuation", None)
            next_step = next((item for item in record["steps"] if item["status"] != "completed"), None)
            if next_step is not None:
                next_step["status"] = "running"
                # A completed stage on the last reservation must not strand
                # the next stage before it gets to make a single decision.
                if _operations_left(record) <= 0:
                    self._renew_operations(record)
            self._conn.execute(
                "UPDATE app_agent_operations SET status='committed',committed_at=? "
                "WHERE task_id=? AND fence=? AND step_id=?",
                (_stamp(self._clock()), task_id, fence, step_id),
            )
            self._conn.execute(
                "UPDATE app_agent_events SET state='completed',finished_at=? "
                "WHERE task_id=? AND attempt=? AND stage=? AND kind='stage' AND state='started'",
                (_stamp(self._clock()), task_id, record["attempts"], step_id),
            )
            self._save(record)
            return self._internal(record)

        return await asyncio.to_thread(self._transaction, work)

    async def commit_work_checkpoint(
        self, *, task_id: str, lease_token: str, fence: int, operation_id: str,
        label: str, summary: str, next_step: str, replanned: bool = False,
        max_checkpoints: int = DEFAULT_WORK_CHECKPOINTS, watches_enabled: bool = False,
        result_digests: tuple[str, ...] = (),
    ) -> dict:
        """Save bounded generated Work state while leaving its stage active.

        The operation identity makes a lost acknowledgement retryable on the
        live lease. A handoff commits the checkpoint and revokes that lease
        together. Every subsequent segment needs its own reservation.
        """
        label = _text(label, maximum=WORK_CHECKPOINT_LABEL_BYTES, name="Work checkpoint label")
        summary = _text(summary, maximum=WORK_CHECKPOINT_SUMMARY_BYTES, name="Work checkpoint summary")
        next_step = _text(next_step, maximum=WORK_CHECKPOINT_NEXT_STEP_BYTES, name="Work checkpoint next step")
        operation_id = _text(operation_id, maximum=200, name="Work checkpoint operation")
        _integer(max_checkpoints, 0, MAX_WORK_CHECKPOINTS)
        _validate_digests(result_digests)
        if type(replanned) is not bool:
            raise AgentTaskError("Invalid Work checkpoint replan state.")

        def work() -> dict:
            record = self._lease(task_id, lease_token, fence)
            self._context(record)
            self._account(record)
            self._budget(record)
            if self._internal(record)["current_step"] != "research":
                raise AgentTaskConflictError("Only the active Work stage can save a checkpoint.")
            self.actions.require_drained_locked(task_id)
            step = next(item for item in record["steps"] if item["id"] == "research")
            operation = self._conn.execute(
                "SELECT status FROM app_agent_operations WHERE operation_id=? AND task_id=? "
                "AND fence=? AND step_id='research'", (operation_id, task_id, fence),
            ).fetchone()
            if operation is None:
                raise AgentTaskConflictError("The Work checkpoint operation changed or expired.")
            checkpoints = step.get("work_checkpoints", [])
            value = {"label": label, "summary": summary, "next_step": next_step, "replanned": replanned}
            previous = next((item for item in checkpoints if item["operation_id"] == operation_id), None)
            if previous is not None:
                if all(previous[key] == item for key, item in value.items()) and operation["status"] == "committed":
                    return self._internal(record)
                raise AgentTaskConflictError("This Work checkpoint operation was already committed.")
            if operation["status"] != "reserved":
                raise AgentTaskConflictError("Reserve a new Work operation before saving another checkpoint.")
            consumed = work_checkpoint_count(step)
            _integer(consumed, 0, MAX_WORK_CHECKPOINTS)
            if max_checkpoints == 0:
                raise AgentTaskLimitError("Agent Work checkpoint allowance exhausted.")
            # A checkpoint at the end of a window can itself establish
            # progress. Check its evidence before judging the old count.
            if not record["coding_workspace"]:
                finding = _finding(summary)
                fresh = _remember_results(step, result_digests)
                if fresh or (not result_digests and finding and all(_finding(item["summary"]) != finding for item in checkpoints)):
                    self._renew_operations(record)
                    consumed = 0
            if consumed >= max_checkpoints:
                raise AgentTaskStalledError("Agent Work checkpoint allowance exhausted.")
            now = _stamp(self._clock())
            history = [*checkpoints, {"number": len(checkpoints) + 1, **value,
                "saved_at": now, "operation_id": operation_id}]
            step["coding_checkpoint_count" if record["coding_workspace"] else "checkpoint_count"] = consumed + 1
            if len(history) > MAX_WORK_CHECKPOINTS:
                history = [dict(item, number=i) for i, item in enumerate(history[-MAX_WORK_CHECKPOINTS:], 1)]
            step["work_checkpoints"] = history
            self._conn.execute(
                "UPDATE app_agent_operations SET status='committed',committed_at=? "
                "WHERE task_id=? AND fence=? AND step_id='research' AND status='reserved'",
                (now, task_id, fence),
            )
            self._yield_at_checkpoint(record, step, watches_enabled=watches_enabled)
            self._save(record)
            return self._internal(record)

        return await asyncio.to_thread(self._transaction, work)

    async def commit_review_checkpoint(
        self, *, task_id: str, lease_token: str, fence: int, operation_id: str, finding: str,
        edited_revision: int | None, reviewed_revision: int | None = None, watches_enabled: bool = False,
    ) -> dict:
        """Keep one private continuation and release the owner if another job is ready."""
        if not isinstance(finding, str) or not finding.strip():
            raise AgentTaskError("Missing Review finding.")
        if edited_revision is not None:
            _integer(edited_revision, 1, 2**63 - 1)
        if reviewed_revision is not None:
            _integer(reviewed_revision, 0, 2**63 - 1)
        continuation = {
            "operation_id": _text(operation_id, maximum=200, name="Review checkpoint operation"),
            "finding": checkpoint_text(finding.strip(), WORK_CHECKPOINT_NEXT_STEP_BYTES),
            "edited_revision": edited_revision,
            "revision": edited_revision if edited_revision is not None else reviewed_revision,
        }

        def work() -> dict:
            record = self._lease(task_id, lease_token, fence)
            self._context(record)
            self._account(record)
            self._budget(record)
            review = _review_step(record["steps"])
            if not record["coding_workspace"] or review["status"] != "running":
                raise AgentTaskConflictError("Only an active coding Review can save this checkpoint.")
            self.actions.require_drained_locked(task_id)
            if review.get("review_continuation") == continuation:
                return self._internal(record)
            self._commit_segment(record, "review", operation_id)
            review["review_continuation"] = continuation
            self._yield_at_checkpoint(record, review, watches_enabled=watches_enabled)
            self._save(record)
            return self._internal(record)

        return await asyncio.to_thread(self._transaction, work)

    async def reserve_title_operation(
        self, *, task_id: str, lease_token: str, fence: int, step_id: str,
    ) -> str | None:
        """Charge at most one title attempt, preserving room for useful model work."""
        def work() -> str | None:
            record = self._lease(task_id, lease_token, fence)
            self._context(record)
            self._account(record)
            self._budget(record)
            if self._internal(record)["current_step"] != step_id:
                raise AgentTaskConflictError("Agent step changed.")
            if record["title"] or record["title_attempted"]:
                return None
            record["title_attempted"] = 1
            if _operations_left(record) <= 1:
                self._save(record)
                return None
            operation_id = str(uuid.uuid4())
            self._conn.execute(
                "INSERT INTO app_agent_operations "
                "(operation_id,task_id,fence,step_id,status,created_at) VALUES (?,?,?,?,'reserved',?)",
                (operation_id, task_id, fence, step_id, _stamp(self._clock())),
            )
            record["operations"] += 1
            self._save(record)
            return operation_id
        return await asyncio.to_thread(self._transaction, work)

    async def save_title(
        self, *, task_id: str, lease_token: str, fence: int, step_id: str,
        operation_id: str, title: str,
    ) -> str:
        normalized = normalize_agent_title(title)
        if not normalized:
            raise AgentTaskError("Invalid generated agent title.")

        def work() -> str:
            record = self._lease(task_id, lease_token, fence)
            self._context(record)
            self._account(record)
            self._budget(record)
            operation = self._conn.execute(
                "SELECT 1 FROM app_agent_operations WHERE operation_id=? AND task_id=? "
                "AND fence=? AND step_id=? AND status='reserved'",
                (operation_id, task_id, fence, step_id),
            ).fetchone()
            if not record["title_attempted"] or operation is None or self._internal(record)["current_step"] != step_id:
                raise AgentTaskConflictError("The title generation operation changed.")
            if not record["title"]:
                record["title"] = normalized
                self._save(record)
            self._conn.execute(
                "UPDATE app_agent_operations SET status='committed',committed_at=? WHERE operation_id=?",
                (_stamp(self._clock()), operation_id),
            )
            return record["title"]
        return await asyncio.to_thread(self._transaction, work)

    async def request_release_approval(
        self, *, task_id: str, lease_token: str, fence: int, revision: int, report: str,
    ) -> dict:
        """Park a reviewed archive without holding a lease or publishing a file."""
        _integer(revision, 1, 2**63 - 1)
        report = _text(report, name="review report", maximum=64000)

        def work() -> dict:
            record = self._lease(task_id, lease_token, fence)
            self._context(record)
            self._account(record)
            self._budget(record)
            self.actions.require_drained_locked(task_id)
            review = _review_step(record["steps"])
            digest = verified_digest(record, revision)
            if (not record.get("require_release_approval") or not digest
                    or self._internal(record)["current_step"] != "review" or review["status"] != "running"
                    or review.get("release_approval", {}).get("status") in {"pending", "approved"}):
                raise AgentTaskConflictError("The current ZIP is not ready for approval.")
            now = _stamp(self._clock())
            reserved = self._conn.execute(
                "UPDATE app_agent_operations SET status='committed',committed_at=? "
                "WHERE task_id=? AND fence=? AND step_id='review' AND status='reserved'",
                (now, task_id, fence),
            )
            if not reserved.rowcount:
                raise AgentTaskConflictError("The review has no active operation.")
            review["release_approval"] = {
                "id": str(uuid.uuid4()), "filename": record["python_release"], "revision": revision,
                "sha256": digest, "requested_at": now, "status": "pending",
            }
            review["approval_report"] = report
            review.pop("review_continuation", None)
            review["approval_notice"] = {"title": _agent_notice_title(record), "read_at": None}
            review["approval_direction"] = len(record.get("directions", ()))
            self._conn.execute(
                "UPDATE app_agent_events SET state='completed',finished_at=? "
                "WHERE task_id=? AND attempt=? AND stage='review' AND kind='stage' AND state='started'",
                (now, task_id, record["attempts"]),
            )
            record.update(status="paused", error="", fence=fence + 1)
            self._clear_lease(record)
            self._save(record)
            return self._public(record)

        return await asyncio.to_thread(self._transaction, work)

    async def request_input(
        self, *, task_id: str, lease_token: str, fence: int, question: str, step_id: str = "plan",
    ) -> dict:
        question = _text(question, maximum=2000, name="agent question")
        if step_id not in {"plan", "research"}:
            raise AgentTaskError("Agent clarification is supported during Plan and Work only.")

        def work() -> dict:
            record = self._lease(task_id, lease_token, fence)
            self._context(record)
            self._account(record)
            self._budget(record)
            if self._internal(record)["current_step"] != step_id:
                raise AgentTaskConflictError("The agent's question stage has changed.")
            if step_id == "research":
                self.actions.require_drained_locked(task_id)
            count = record["input_request_count"]
            if count - record["input_request_base"] >= MAX_AGENT_INPUT_REQUESTS:
                raise AgentTaskLimitError("Agent clarification allowance exhausted.")
            now, request_id = _stamp(self._clock()), str(uuid.uuid4())
            # The model's question is a durable result of its reserved work. It
            # consumes its existing reservation and never resets cumulative use.
            self._conn.execute(
                "UPDATE app_agent_operations SET status='committed',committed_at=? "
                "WHERE task_id=? AND fence=? AND step_id=? AND status='reserved'",
                (now, task_id, fence, step_id),
            )
            record.update(status="paused", error="", fence=record["fence"] + 1)
            self._clear_lease(record)
            self._save(record)
            self._conn.execute(
                "INSERT INTO app_agent_input_requests (request_id,user_id,task_id,task_revision,"
                "sequence_no,step_id,question,created_at,notice_title) VALUES (?,?,?,?,?,?,?,?,?)",
                (request_id, record["user_id"], task_id, record["revision"], count + 1, step_id, question, now,
                 _agent_notice_title(record)),
            )
            return self._public(self._load(task_id, record["user_id"]))

        return await asyncio.to_thread(self._transaction, work)

    async def answer_input(
        self, *, user_id: str, task_id: str, request_id: str, expected_revision: int,
        answer: str, max_attempts: int = 6, admission_limits: dict | None = None,
    ) -> dict:
        answer = _text(answer, maximum=8000, name="agent answer")
        request_id = _text(request_id, maximum=200, name="agent question identity")
        _integer(expected_revision, 1, 2**63 - 1)
        _integer(max_attempts, 1, 100)
        queue_limits = _limits(admission_limits) if admission_limits is not None else None

        def work() -> dict:
            record = self._load(task_id, user_id)
            self._context(record)
            request = self._conn.execute(
                "SELECT * FROM app_agent_input_requests WHERE request_id=? AND task_id=? AND user_id=?",
                (request_id, task_id, user_id),
            ).fetchone()
            if request is None or request["dismissed_at"] is not None:
                raise AgentTaskConflictError("This agent question is no longer pending. Refresh before trying again.")
            if request["answer"] is not None:
                if (request["answer"] == answer and record["status"] == "queued"
                        and record["revision"] == request["answer_revision"]
                        and expected_revision in {request["task_revision"], request["answer_revision"]}):
                    return self._public(record)
                raise AgentTaskConflictError("This agent question was already answered. Refresh before trying again.")
            if record["revision"] != expected_revision or record["status"] != "paused":
                raise AgentTaskConflictError("Agent task changed. Refresh before trying again.")
            self._queue_capacity(user_id, queue_limits or record["limits"], exclude_task_id=task_id)
            self._budget(record)
            if record["attempts"] - record["attempt_base"] >= max_attempts:
                raise AgentTaskError("This run reached its retry limit. Cancel, then use Run again.")
            if _operations_left(record) <= 0:
                # Receiving the missing input is progress, even if the
                # question used the last reservation in the old window.
                self._renew_operations(record)
            now = _stamp(self._clock())
            self._conn.execute(
                "UPDATE app_agent_input_requests SET answer=?,answered_at=?,answer_revision=? "
                "WHERE request_id=?", (answer, now, record["revision"] + 1, request_id),
            )
            record.update(status="queued", error="", fence=record["fence"] + 1)
            self._clear_lease(record)
            self._save(record)
            return self._public(self._load(task_id, user_id))

        return await asyncio.to_thread(self._transaction, work)

    async def complete(
        self, *, task_id: str, lease_token: str, fence: int, result: str, release_guard: Callable | None = None,
    ) -> dict:
        result = _text(result, maximum=64000, name="task result")

        def work() -> dict:
            record = self._lease(task_id, lease_token, fence)
            self._context(record)
            self._account(record)
            self._budget(record)
            if any(step["status"] != "completed" for step in record["steps"]):
                raise AgentTaskConflictError("Complete all agent steps before saving the result.")
            self._require_release(record)
            if record.get("python_release") and not release_guard:
                raise AgentTaskLimitError("The verified ZIP must be checked before completion.")
            with release_guard(record) if record.get("python_release") else nullcontext():
                record.update(status="completed", result=_output_links(result, record["outputs"]), error="")
                self._clear_lease(record)
                self._save(record)
                insert_agent_notice(self._conn, record, created_at=record["updated_at"])
                return self._public(record)

        return await asyncio.to_thread(self._transaction, work)

    async def pause_stalled(self, *, task_id: str, lease_token: str, fence: int, error: str) -> dict:
        """Fence a stalled worker without discarding pending actions or charging a retry."""
        error = _text(error, maximum=2000, name="pause reason")

        def work() -> dict:
            record = self._lease(task_id, lease_token, fence)
            self._account(record)
            if record["attempt_base"] < record["attempts"]:
                record["attempt_base"] += 1
            # Only an owner decision can requeue this task. Resume must be
            # able to run even when the previous window was fully spent.
            self._renew_operations(record)
            work_step = record["steps"][1]
            if work_step["status"] == "running":
                work_step["coding_checkpoint_count" if record["coding_workspace"] else "checkpoint_count"] = 0
            record.update(status="paused", error=error, fence=fence + 1)
            self._clear_lease(record)
            self._save(record)
            return self._public(record)

        return await asyncio.to_thread(self._transaction, work)

    async def fail(
        self, *, task_id: str, lease_token: str, fence: int, error: str, retry: bool = False,
    ) -> dict:
        error = _text(error, maximum=2000, name="task error")
        if type(retry) is not bool:
            raise AgentTaskError("Invalid task retry.")

        def work() -> dict:
            record = self._lease(task_id, lease_token, fence)
            self._account(record)
            record.update(status="queued" if retry else "failed", error=error)
            self._clear_lease(record)
            self._save(record)
            if not retry:
                insert_agent_notice(self._conn, record, created_at=record["updated_at"])
            return self._public(record)

        return await asyncio.to_thread(self._transaction, work)

    def _redirect(self, record: dict, instruction: str) -> None:
        """Replace outstanding decisions on the same assignment, retaining committed effects."""
        task_id = record["task_id"]
        now = _stamp(self._clock())
        self.actions.discard_pending_locked(task_id)
        self._invalidate_release(record)
        self._conn.execute(
            "UPDATE app_agent_input_requests SET dismissed_at=? "
            "WHERE task_id=? AND answer IS NULL AND dismissed_at IS NULL", (now, task_id),
        )
        plan, work, review = record["steps"]
        plan.setdefault("directions", []).append({"instruction": instruction, "created_at": now})
        if "independent_check" in work:
            work["independent_check"] = {}
        # Keep enough context for follow-up changes to ordinary text assignments
        # without replaying a superseded checkpoint as an action.
        last = work["result"] or next((item["summary"] for item in reversed(work.get("work_checkpoints", ()))), "")
        if last:
            work["prior_work"] = checkpoint_text(last, WORK_CHECKPOINT_SUMMARY_BYTES)
        for step in (plan, work, review):
            step.update(status="pending", result="")
            if step is not plan:
                step["output_ids"] = []
            for key in ("work_checkpoints", "checkpoint_count", "result_digests", "pending_zip",
                        "coding_checkpoint_count", "coding_edit_revision", "baseline_revision",
                        "test_result", "release_check", "release_download", "review_continuation"):
                step.pop(key, None)
        record.update(attempt_base=record["attempts"], input_request_base=record["input_request_count"],
                      result="", error="")
        self._renew_operations(record)

    async def control(
        self,
        *,
        user_id: str,
        task_id: str,
        expected_revision: int,
        action: str,
        instruction: str | None = None,
        approval_id: str | None = None,
        max_attempts: int = 6,
        admission_limits: dict | None = None,
    ) -> dict:
        _integer(expected_revision, 1, 2**63 - 1)
        _integer(max_attempts, 1, 100)
        queue_limits = _limits(admission_limits) if admission_limits is not None else None
        if action not in {"pause", "resume", "cancel", "rerun", "redirect", "approve", "decline"}:
            raise AgentTaskError("Invalid agent action.")
        if action == "redirect":
            instruction = _text(instruction, maximum=4000, name="new instruction")
        elif instruction is not None:
            raise AgentTaskError("Only Change direction accepts a new instruction.")
        if action in {"approve", "decline"}:
            approval_id = _text(approval_id, maximum=100, name="approval identity")
        elif approval_id is not None:
            raise AgentTaskError("Choose a publication decision to use this approval.")

        def work() -> dict:
            record = self._load(task_id, user_id)
            if record["revision"] != expected_revision:
                raise AgentTaskConflictError("Agent task changed. Refresh before trying again.")
            allowed = {
                "pause": {"queued", "running"},
                "resume": {"paused"},
                "cancel": {"queued", "running", "paused"},
                "rerun": {"completed", "cancelled", "failed"},
                "redirect": {"paused"},
                "approve": {"paused"},
                "decline": {"paused"},
            }
            if record["status"] not in allowed[action]:
                raise AgentTaskConflictError("Agent task cannot perform that action.")
            if action == "resume" and any(item["answer"] is None for item in record["input_requests"]):
                raise AgentTaskConflictError("Answer the agent's pending question before continuing.")
            approval = record.get("release_approval")
            if action == "resume" and approval and approval["status"] == "pending":
                raise AgentTaskConflictError("Approve or decline this ZIP before continuing.")
            if action in {"resume", "rerun", "redirect", "approve"}:
                self._context(record)
            self._account(record)
            # Manual pause preserves tried strategies. A stalled agent needs
            # a fresh investigation only when the owner explicitly retries it.
            retry_stall = action == "resume" and bool(record["error"])
            if action in {"pause", "resume", "cancel"}:
                record["error"] = ""
            if action == "pause":
                # Keep an auditable new attempt number on resume, but don't
                # charge the owner for interrupting a healthy attempt. A queued
                # retry or an expired lease still counts against the limit.
                active = record["status"] == "running" and dt.datetime.fromisoformat(
                    record["lease_expires_at"]
                ) > self._clock()
                yielded = record["steps"][1].get("yield_order") is not None
                if (active or yielded) and record["attempt_base"] < record["attempts"]:
                    record["attempt_base"] += 1
            if action in {"redirect", "approve"}:
                self._queue_capacity(user_id, queue_limits or record["limits"], exclude_task_id=task_id)
                self._budget(record)
            if action == "redirect":
                self._redirect(record, instruction)
            if (retry_stall or action == "rerun") and record.get("python_release"):
                # An explicit owner retry keeps the diagnosis and starts a
                # fresh investigation. Worker restarts preserve cycle detection.
                work = next(step for step in record["steps"] if step["id"] == "research")
                for key in ("release_check", "independent_check"):
                    if check := work.get(key):
                        check.pop("repeats", None)
                        check.pop("outcomes", None)
                        clear_repair_history(check)
            if action in {"approve", "decline"}:
                if not approval or approval["status"] != "pending" or approval["id"] != approval_id:
                    raise AgentTaskConflictError("This ZIP approval is no longer pending.")
                if action == "approve" and not approval["current"]:
                    raise AgentTaskConflictError("The tested workspace changed. Change direction to verify it again.")
                review = _review_step(record["steps"])
                review["release_approval"].update(
                    status="approved" if action == "approve" else "declined", decided_at=_stamp(self._clock()),
                )
                if action == "approve":
                    review["delivery_ready"] = True
                    self._renew_operations(record)
            if action == "rerun":
                self._queue_capacity(user_id, queue_limits or record["limits"])
                # A deliberate rerun picks up the server's wall-clock policy,
                # including older tasks that already hit the retired cap.
                if admission_limits is not None and "max_active_seconds" in admission_limits:
                    cap = queue_limits["max_active_seconds"]
                    saved_cap = record["limits"]["max_active_seconds"]
                    record["limits"]["max_active_seconds"] = (
                        cap if cap is None or saved_cap is None else min(saved_cap, cap)
                    )
                self._budget(record)
                limits = record["limits"].copy()
                # Deliberate retries open a fresh window, including older
                # exhausted tasks. Keep cumulative receipts and active time.
                limits["operation_base"] = record["operations"]
                if admission_limits is not None and "max_operations" in admission_limits:
                    limits["max_operations"] = queue_limits["max_operations"]
                self._conn.execute(
                    "UPDATE app_agent_tasks SET limits_json=? WHERE task_id=?",
                    (json.dumps(limits), task_id),
                )
                # Explicit owner intent renews the retry and clarification allowances.
                # Keep the lifetime attempt numbers and question history.
                record["attempt_base"] = record["attempts"]
                record["input_request_base"] = record["input_request_count"]
                self._invalidate_release(record)
                for step in record["steps"]:
                    step.pop("result_digests", None)
                # Continue unfinished work; a fully finished report gets fresh
                # Work/Review while its committed Plan remains reusable.
                if all(step["status"] == "completed" for step in record["steps"]):
                    self.actions.reset_locked(task_id)
                    for step in record["steps"]:
                        if step["id"] != "plan":
                            step.update(status="pending", result="", output_ids=[])
                            step.pop("output_history_unknown", None)
                            step.pop("progress", None)
                            step.pop("work_checkpoints", None)
                            step.pop("checkpoint_count", None)
                            step.pop("pending_zip", None)
                            step.pop("coding_checkpoint_count", None)
                            step.pop("coding_edit_revision", None)
                            step.pop("baseline_revision", None)
                            step.pop("pre_edit_revision", None)
                            step.pop("minimum_tests", None)
                            if record.get("python_release"):
                                step.pop("test_result", None)
                            step.pop("release_check", None)
                            if "independent_check" in step:
                                step["independent_check"] = {}
                            step.pop("release_download", None)
                else:
                    work_step = next(step for step in record["steps"] if step["id"] == "research")
                    if work_step["status"] != "completed" and record["coding_workspace"]:
                        work_step["coding_checkpoint_count"] = 0
                    elif work_step["status"] != "completed" and work_step.get("work_checkpoints"):
                        work_step["checkpoint_count"] = 0
                record.update(result="", error="")
                if not record["title"]:
                    record["title_attempted"] = 0
                # Run again replaces the current report. Its former notice
                # cannot remain a link that silently opens a different result.
                self._conn.execute("DELETE FROM app_agent_notices WHERE task_id=?", (task_id,))
                self._conn.execute(
                    "UPDATE app_agent_input_requests SET dismissed_at=? "
                    "WHERE task_id=? AND answer IS NULL AND dismissed_at IS NULL",
                    (_stamp(self._clock()), task_id),
                )
                record["input_requests"], record["input_request_count"] = self._input_history(task_id)
            record["status"] = {
                "pause": "paused",
                "resume": "queued",
                "cancel": "cancelled",
                "rerun": "queued",
                "redirect": "queued",
                "approve": "queued",
                "decline": "cancelled",
            }[action]
            record["fence"] += 1
            self._clear_lease(record)
            self._save(record)
            if action == "redirect" or (action == "rerun" and record.get("python_release")):
                # Refresh derived test freshness and current file flags after
                # clearing a completed release. Unfinished work keeps its receipts.
                return self._public(self._load(task_id, user_id))
            return self._public(record)

        return await asyncio.to_thread(self._transaction, work)
