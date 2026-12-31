"""A task's ordered local actions. The task lease also owns its queue.

Pending commands are private, temporary working data. A native writer replaces
the command with a small, server-authored receipt *inside its own transaction*.
No model response, tool output or command body belongs in the history.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from audrey.agent_dispatch import AgentDispatchStoppedError, AgentStalledError
from audrey.agent_python_release import independent_diagnosis_required, release_repair
from audrey.agent_workspace_activity import workspace_summary

if TYPE_CHECKING:
    from audrey.app_state.agents import AgentsRepository

_HISTORY = 64
_WRITES = {"workspace_edit", "workspace_repair"}
_HOLD = "Independent check errors need diagnosis before editing the Project."


@dataclass(frozen=True)
class Command:
    kind: str
    arguments: dict = field(repr=False)


@dataclass(frozen=True)
class Action:
    action_id: int
    command: Command
    task_id: str
    stage: str
    fence: int
    event_seq: int | None = None


_active: ContextVar[Action | None] = ContextVar("audrey_action", default=None)


@contextmanager
def executing(action: Action) -> Iterator[None]:
    """Propagates through asyncio.to_thread, including the native write."""
    if _active.get() is not None:
        raise AgentDispatchStoppedError("Nested agent actions are unavailable.")
    token = _active.set(action)
    try:
        yield
    finally:
        _active.reset(token)


class AgentActions:
    def __init__(self, tasks: AgentsRepository):
        self._tasks = tasks
        self._conn = tasks._conn

    def _now(self) -> str:
        return self._tasks._clock().astimezone(dt.UTC).isoformat()

    @staticmethod
    def bind_event(seq: int) -> None:
        action = _active.get()
        if action:
            _active.set(replace(action, event_seq=seq))

    @staticmethod
    def active_repair() -> dict | None:
        """The saved coordinator decision, never a field supplied to a model tool."""
        action = _active.get()
        return action.command.arguments if action and action.command.kind == "workspace_repair" else None

    @staticmethod
    def owns_event(task_id: str, fence: int, seq: int) -> bool:
        action = _active.get()
        return bool(action and (action.task_id, action.fence, action.event_seq) == (task_id, fence, seq))

    def require_drained_locked(self, task_id: str) -> None:
        if self._conn.execute(
            "SELECT 1 FROM app_agent_actions WHERE task_id=? AND state='pending' LIMIT 1", (task_id,),
        ).fetchone():
            raise AgentDispatchStoppedError("Finish the pending actions before leaving this stage.")

    def matches_base_locked(self, revision: int) -> bool:
        """A quoted future revision must come from this batch's own edits."""
        action = _active.get()
        if action is None:
            return True
        row = self._conn.execute(
            "SELECT kind,arguments_json FROM app_agent_actions "
            "WHERE action_id=? AND task_id=? AND state='pending' AND base_revision=?",
            (action.action_id, action.task_id, revision),
        ).fetchone()
        return (row is not None and row["kind"] == action.command.kind
                and (row["kind"] != "workspace_repair" or json.loads(row["arguments_json"]) == action.command.arguments))

    def _authorized(self, lease: dict, stage: str) -> dict:
        task = self._tasks._lease(**lease)
        self._tasks._context(task)
        self._tasks._account(task)
        self._tasks._budget(task)
        if stage not in ("research", "review") or not any(
            step["id"] == stage and step["status"] == "running" for step in task["steps"]
        ):
            raise AgentDispatchStoppedError("The active agent stage changed.")
        return task

    async def ready(self, lease: dict, stage: str, commands: list[Command] | None = None) -> list[Action]:
        """Enqueue a decision atomically or reclaim the outstanding suffix."""
        if commands and len(commands) > 1 and any(c.kind == "workspace_repair" for c in commands):
            # A trial owns its entire read/test/write decision. There is no
            # predictable next revision for another command to depend on.
            raise AgentDispatchStoppedError("A workspace repair must run on its own.")

        def work():
            task = self._authorized(lease, stage)
            owner = task["task_id"], task["user_id"]
            rows = self._conn.execute(
                "SELECT action_id,stage,kind,arguments_json FROM app_agent_actions "
                "WHERE task_id=? AND user_id=? AND state='pending' ORDER BY action_id", owner,
            ).fetchall()
            if any(row["stage"] != stage for row in rows) or (rows and commands):
                raise AgentDispatchStoppedError("Finish the pending agent actions before issuing new work.")
            actions = [
                Action(row["action_id"], Command(row["kind"], json.loads(row["arguments_json"])),
                       task["task_id"], stage, task["fence"])
                for row in rows
            ]
            result = task.get("independent_result")
            if result and independent_diagnosis_required(task, result["revision"]):
                if any(command.kind in _WRITES for command in commands or ()):
                    raise AgentStalledError(_HOLD)
                # A decision queued before interruption may predate diagnosis.
                # Drop its first mutation and anything depending on that write.
                for index, action in enumerate(actions):
                    if action.command.kind in _WRITES:
                        self._reject_suffix_locked(action, "diagnosis_required", include_current=True)
                        self._trim_history_locked(task["task_id"])
                        return actions[:index]
            base = None
            if commands and task["coding_workspace"]:
                base = self._conn.execute(
                    "SELECT COALESCE(MAX(revision),0) FROM app_coding_workspace_revisions "
                    "WHERE user_id=? AND project_id=?", (task["user_id"], task["project_context"]["project_id"]),
                ).fetchone()[0]
            for command in commands or ():
                cursor = self._conn.execute(
                    "INSERT INTO app_agent_actions(task_id,user_id,stage,kind,state,base_revision,arguments_json,created_at) "
                    "VALUES (?,?,?,?,'pending',?,?,?)",
                    (*owner, stage, command.kind, base, json.dumps(command.arguments, ensure_ascii=False, allow_nan=False),
                     self._now()),
                )
                actions.append(Action(cursor.lastrowid, command, task["task_id"], stage, task["fence"]))
            return actions

        return await asyncio.to_thread(self._tasks._transaction, work)

    def _reject_suffix_locked(self, action: Action, reason: str, *, include_current: bool = False) -> None:
        self._conn.execute(
            "UPDATE app_agent_actions SET state='rejected',arguments_json=NULL,receipt_json=?,finished_at=? "
            "WHERE task_id=? AND state='pending' AND action_id>=?",
            (json.dumps({"reason": reason}), self._now(), action.task_id,
             action.action_id if include_current else action.action_id + 1),
        )

    async def promote_review_edit(self, lease: dict, action: Action) -> Action:
        """Check the live release at dispatch, including after a test earlier in this batch."""
        if action.stage != "review" or action.command.kind != "workspace_edit":
            return action

        def work():
            task = self._authorized(lease, action.stage)
            row = self._conn.execute(
                "SELECT action_id,kind,stage,base_revision,arguments_json FROM app_agent_actions "
                "WHERE task_id=? AND user_id=? AND state='pending' ORDER BY action_id LIMIT 1",
                (task["task_id"], task["user_id"]),
            ).fetchone()
            if (action.task_id != task["task_id"] or action.fence != task["fence"] or not row
                    or row["action_id"] != action.action_id or row["stage"] != action.stage
                    or row["kind"] != action.command.kind or json.loads(row["arguments_json"]) != action.command.arguments):
                raise AgentDispatchStoppedError("The pending Review edit changed.")
            base = row["base_revision"]
            if base != action.command.arguments["expected_revision"]:
                return action  # Let the workspace return its ordinary revision correction.
            if independent_diagnosis_required(task, base):
                raise AgentStalledError(_HOLD)
            repair = release_repair(task, base, action.stage)
            if not repair or not repair.receipt:
                return action
            # The proposal and its one-use key must survive a lost dispatch.
            # No later write may assume this trial advanced the workspace.
            proposal = {"edit": action.command.arguments, "key": secrets.token_hex(32),
                        "target_ids": [], "investigation": True}
            self._conn.execute(
                "UPDATE app_agent_actions SET kind='workspace_repair',arguments_json=? WHERE action_id=?",
                (json.dumps(proposal, ensure_ascii=False, allow_nan=False), action.action_id),
            )
            self._reject_suffix_locked(action, "prior_repair_trial")
            return replace(action, command=Command("workspace_repair", proposal))

        return await asyncio.to_thread(self._tasks._transaction, work)

    def receipts_locked(self, task: dict, *, limit: int = 8) -> list[dict]:
        rows = self._conn.execute(
            "SELECT stage,kind,state,receipt_json FROM app_agent_actions WHERE task_id=? AND user_id=? "
            "AND state!='pending' ORDER BY action_id DESC LIMIT ?",
            (task["task_id"], task["user_id"], limit),
        ).fetchall()
        return [{"stage": row["stage"], "kind": row["kind"], "state": row["state"],
                 **json.loads(row["receipt_json"])} for row in reversed(rows)]

    def annotate_workspace_locked(
        self, task: dict, *, action: str, revision: int, outcome: str, suite: dict | None = None,
        acceptance: dict | None = None, independent: dict | None = None, event_seq: int | None = None,
    ) -> None:
        """Attach metadata to the exact invocation, in the same transaction as its result."""
        active = _active.get()
        if active is None:
            # Independent review runs a separate, fixed check outside the action queue.
            if event_seq is None:
                return
            if action != "test" or independent is None or suite is not None or acceptance is not None:
                raise AgentDispatchStoppedError("Expected the independent check event.")
            stage = "review"
        else:
            if (event_seq is not None or active.command.kind != f"workspace_{action}"
                    or active.task_id != task["task_id"] or active.fence != task["fence"]):
                raise AgentDispatchStoppedError("Unexpected workspace activity.")
            stage, event_seq = active.stage, active.event_seq
            if event_seq is None:
                return
        if not self._conn.in_transaction or not any(
            s["id"] == stage and s["status"] == "running" for s in task["steps"]
        ):
            raise AgentDispatchStoppedError("Workspace activity needs the current stage transaction.")
        summary = workspace_summary(
            action=action, revision=revision, outcome=outcome, suite=suite, acceptance=acceptance, independent=independent,
        )
        # An event already pruned by activity retention must never block a valid commit.
        self._conn.execute(
            "UPDATE app_agent_events SET workspace_json=? "
            "WHERE task_id=? AND user_id=? AND fence=? AND stage=? AND seq=? AND kind='tool' "
            "AND tool='coding_workspace' AND state='started' AND workspace_json IS NULL",
            (summary.model_dump_json(), task["task_id"], task["user_id"], task["fence"], stage, event_seq),
        )

    def _finish(self, task: dict, action: Action, state: str, receipt: dict) -> None:
        if not self._conn.in_transaction:
            raise RuntimeError("Agent receipts require the native write transaction.")
        if (action.task_id != task["task_id"] or action.fence != task["fence"]
                or not any(s["id"] == action.stage and s["status"] == "running" for s in task["steps"])):
            raise AgentDispatchStoppedError("Agent action authority changed.")
        updated = self._conn.execute(
            "UPDATE app_agent_actions SET state=?,arguments_json=NULL,receipt_json=?,finished_at=? "
            "WHERE task_id=? AND user_id=? AND stage=? AND kind=? AND action_id=? "
            "AND action_id=(SELECT MIN(action_id) FROM app_agent_actions WHERE task_id=? AND state='pending')",
            (state, json.dumps(receipt), self._now(), task["task_id"], task["user_id"], action.stage,
             action.command.kind, action.action_id, task["task_id"]),
        )
        if updated.rowcount != 1:
            raise AgentDispatchStoppedError("The agent action was already handled or changed.")
        if action.command.kind == "workspace_edit" and receipt.get("changed"):
            self._conn.execute(
                "UPDATE app_agent_actions SET base_revision=? WHERE task_id=? AND state='pending'",
                (receipt["revision"], action.task_id),
            )
        if state == "committed" and action.event_seq is not None:
            if action.command.kind == "workspace_edit" and receipt.get("revision"):
                self.annotate_workspace_locked(
                    task, action="edit", revision=receipt["revision"],
                    outcome="saved" if receipt["changed"] else "unchanged",
                )
            # A worker can disappear before dispatch returns its timing.
            # Acknowledged writes must still show as completed in activity.
            self._conn.execute(
                "UPDATE app_agent_events SET state='completed',finished_at=? "
                "WHERE task_id=? AND fence=? AND seq=? AND kind='tool' AND state='started'",
                (self._now(), action.task_id, action.fence, action.event_seq),
            )
        self._trim_history_locked(task["task_id"])

    def _trim_history_locked(self, task_id: str) -> None:
        self._conn.execute(
            "DELETE FROM app_agent_actions WHERE task_id=? AND state!='pending' AND action_id<="
            "(SELECT action_id FROM app_agent_actions WHERE task_id=? AND state!='pending' "
            "ORDER BY action_id DESC LIMIT 1 OFFSET ?)",
            (task_id, task_id, _HISTORY),
        )

    def commit_locked(self, task: dict, kind: str, **receipt) -> None:
        action = _active.get()
        if action is None:
            return
        if action.command.kind != kind:
            raise AgentDispatchStoppedError("Unexpected agent action result.")
        self._finish(task, action, "committed", receipt)

    def reject_repair_locked(self, record: dict, feedback: dict) -> None:
        """Persist a tested rejection before a lost tool reply can erase its evidence."""
        action = _active.get()
        if not self._conn.in_transaction or not action or action.command.kind != "workspace_repair":
            raise AgentDispatchStoppedError("Expected an active repair transaction.")
        command = action.command.arguments
        base = command["edit"]["expected_revision"]
        live = self._authorized(
            {"task_id": record["task_id"], "lease_token": record["lease_token"], "fence": record["fence"]},
            action.stage,
        )
        if (live["revision"] != record["revision"] or not self.matches_base_locked(base)
                or not self._tasks._remember_repair_rejection_locked(
                    live, stage=action.stage, revision=base, key=command["key"], feedback=feedback,
                )):
            raise AgentDispatchStoppedError("The failed workspace or repair decision changed.")
        self._finish(live, action, "rejected", {})

    async def reconcile(self, lease: dict, action: Action, *, failed: bool) -> bool:
        """A failed transport cannot undo an existing authoritative commit."""
        def work():
            task = self._authorized(lease, action.stage)
            row = self._conn.execute(
                "SELECT state,base_revision,arguments_json FROM app_agent_actions "
                "WHERE task_id=? AND user_id=? AND action_id=?",
                (task["task_id"], task["user_id"], action.action_id),
            ).fetchone()
            if row and row["state"] == "committed":
                return True
            if not failed:
                raise AgentDispatchStoppedError("The local action returned without a saved receipt.")
            if row and row["state"] == "rejected" and action.command.kind == "workspace_repair":
                return False  # Native rejection already retired the private proposal.
            if row and row["state"] == "pending" and action.command.kind == "workspace_repair":
                # Forget the proposal and mark its strategy tried in one transaction.
                # A competing Project write invalidates this diagnosis entirely.
                arguments = json.loads(row["arguments_json"])
                if not arguments.get("investigation") and arguments["edit"]["expected_revision"] == row["base_revision"]:
                    self._tasks._remember_repair_rejection_locked(
                        task, stage=action.stage, revision=row["base_revision"], key=arguments["key"],
                    )
            if action.command.kind in {"workspace_edit", "workspace_test"}:
                # Later writes may depend on a revision or baseline that was
                # never saved. A suite with failures has a committed result
                # and returns above. Only a rejected action gets here.
                reason = "prior_test_rejected" if action.command.kind == "workspace_test" else "prior_edit_rejected"
                # Invalidate the rest of this decision before releasing the lock.
                self._reject_suffix_locked(action, reason)
            self._finish(task, action, "rejected", {})
            return False

        return await asyncio.to_thread(self._tasks._transaction, work)

    def discard_pending_locked(self, task_id: str) -> None:
        self._conn.execute("DELETE FROM app_agent_actions WHERE task_id=? AND state='pending'", (task_id,))

    def reset_locked(self, task_id: str) -> None:
        self._conn.execute("DELETE FROM app_agent_actions WHERE task_id=?", (task_id,))
