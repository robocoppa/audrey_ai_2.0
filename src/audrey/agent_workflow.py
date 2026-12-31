"""Coordinate local changes independently of the lifetime of a model turn.

Only replayable, task-bound native tools may enter the queue. Reads, inference
and external calls have no restart contract here. Recovery always dispatches
through the live Agent tool bindings, never directly into a storage backend.
"""
from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Collection

from audrey.agent_code_snapshots import CodeSnapshotRequest
from audrey.agent_dispatch import (
    AgentActionReplyLostError,
    AgentDispatchStoppedError,
    AgentProposalRejectedError,
    AgentStalledError,
)
from audrey.agent_repair_batch import repair_batch_changes
from audrey.app_state.agent_actions import Action, AgentActions, Command, executing
from audrey.file_rendering import MAX_INPUT_BYTES, CreateFileRequest
from audrey.tools.dispatch import ToolResult

Dispatch = Callable[[dict], Awaitable[ToolResult]]
_TOOLS = {
    "workspace_edit": "coding_workspace",
    "workspace_repair": "coding_workspace",
    "workspace_test": "coding_workspace",
    "create_file": "create_file",
    "save_progress": "save_progress",
}


class AgentWorkflow:
    def __init__(self, actions: AgentActions, *, lease: dict, stage: str, tools: Collection[str],
                 coding: bool):
        self.actions = actions
        self.lease = lease
        self.stage = stage
        self.tools = frozenset(tools)
        self.coding = coding
        self.before_edit: Callable[[int], Awaitable[None]] | None = None

    def _command(self, call: dict) -> Command | None:
        """Use native input schemas. Invalid calls still get normal tool feedback."""
        fn = call.get("function") or {}
        name = fn.get("name")
        if not isinstance(name, str) or name not in self.tools or name not in _TOOLS.values():
            return None
        args = fn.get("arguments")
        try:
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict) or len(json.dumps(
                args, ensure_ascii=False, allow_nan=False,
            ).encode()) > MAX_INPUT_BYTES:
                return None
            if name == "coding_workspace":
                from audrey.tools.agent_coding_workspace import CodingWorkspaceRequest

                request = CodingWorkspaceRequest.model_validate(args)
                if request.action in {"list", "read"}:
                    return None
                return Command("workspace_test" if request.action == "test" else "workspace_edit", args)
            if name == "save_progress":
                from audrey.tools.agent_progress import SaveProgressRequest

                SaveProgressRequest.model_validate(args)
            elif args.get("format") != "zip":
                CreateFileRequest.model_validate(args)
            elif not self.coding:
                CodeSnapshotRequest.model_validate(args)
            else:
                revision = args.get("workspace_revision")
                if (set(args) != {"filename", "format", "workspace_revision"}
                        or type(revision) is not int or not 0 <= revision < 2**63
                        or not isinstance(args["filename"], str)):
                    return None
                CodeSnapshotRequest.check_filename(args["filename"])
            return Command(name, args)
        except (ValueError, TypeError, RecursionError):
            return None

    async def _execute(
        self, action: Action, dispatch: Dispatch, call_id: str | None = None,
    ) -> tuple[ToolResult, str | None]:
        name = _TOOLS.get(action.command.kind)
        if not name or name not in self.tools:
            raise AgentDispatchStoppedError("A pending local action is no longer available.")
        action = await self.actions.promote_review_edit(self.lease, action)
        # Only the coordinator creates this command. Keep its decision key
        # and target tests out of the public workspace tool schema.
        repair = action.command.kind == "workspace_repair"
        args = action.command.arguments
        call = {"function": {"name": name, "arguments": args["edit"] if repair else args}}
        if call_id is not None:
            call["id"] = call_id
        with executing(action):
            result = await dispatch(call)
        error = None
        if repair and result.is_error:
            error = json.loads(result.content).get("error")
            if error in {"timeout", "native_tool_unavailable", "private_tool_unavailable"}:
                # The agent can retry the same immutable proposal. Never burn
                # a repair strategy because the verifier could not respond.
                raise AgentStalledError(
                    "Audrey couldn't finish checking a proposed Python repair. Resume to retry it."
                )
        committed = await self.actions.reconcile(self.lease, action, failed=result.is_error)
        if committed and result.is_error:
            raise AgentActionReplyLostError
        if repair and args.get("investigation"):
            # Promotion retired speculative writes before dispatch. Even a
            # successful trial must return to the model with its fresh results.
            return result, "prior_repair_trial"
        if error == "workspace_changed":
            raise AgentDispatchStoppedError("The Project changed before the repair. The newer source is retained.")
        if not committed and action.command.kind in {"workspace_edit", "workspace_repair", "workspace_test"}:
            return result, "prior_test_rejected" if action.command.kind == "workspace_test" else "prior_edit_rejected"
        return result, None

    async def resume(self, dispatch: Dispatch) -> None:
        """Complete the saved decision before constructing a fresh model context."""
        pending = await self.actions.ready(self.lease, self.stage)
        for action in pending:
            _, invalidated = await self._execute(action, dispatch)
            if invalidated:
                break

    async def dispatch_release_model_batch(self, calls: list[dict], dispatch: Dispatch) -> list[ToolResult]:
        """Reserve ZIP publication for the coordinator. Never queue an early model export."""
        deferred = {}
        allowed = []
        for index, call in enumerate(calls):
            command = self._command(call)
            if command and command.kind == "create_file" and command.arguments.get("format") == "zip":
                deferred[index] = ToolResult(
                    name="create_file", call_id=call.get("id"), elapsed_s=0, is_error=True,
                    content=json.dumps({"error": "release_pending",
                                        "detail": "Audrey publishes the requested ZIP after Review. Finish the source and tests."}),
                )
            else:
                allowed.append(call)
        results = iter(await self.dispatch_batch(allowed, dispatch))
        return [deferred[i] if i in deferred else next(results) for i in range(len(calls))]

    async def repair_and_test(
        self, edit: dict, dispatch: Dispatch, *, key: str, target_ids: list[str],
    ) -> ToolResult:
        """Persist a trial. Only its tested source and receipts can commit together."""
        command = self._command({"function": {"name": "coding_workspace", "arguments": edit}})
        if (command is None or command.kind != "workspace_edit"
                or (edit.get("action") != "replace" and repair_batch_changes(edit) is None)):
            raise AgentDispatchStoppedError("The proposed Python repair is unavailable.")
        trial = Command("workspace_repair", {"edit": edit, "key": key, "target_ids": target_ids})
        action, = await self.actions.ready(self.lease, self.stage, [trial])
        result, _ = await self._execute(action, dispatch)
        return result

    async def dispatch_batch(self, calls: list[dict], dispatch: Dispatch) -> list[ToolResult]:
        if self.coding and any((call.get("function") or {}).get("name") not in self.tools for call in calls):
            # Protect the durable queue even if a new caller bypasses the
            # streaming client's schema validation. Never enqueue a prefix.
            raise AgentProposalRejectedError(
                "Paused before dispatch. The proposed batch contained a tool outside this stage. "
                "No action from that batch ran. Resume to continue from saved work."
            )
        commands = [self._command(call) for call in calls]
        writes = [command for command in commands if command is not None]
        if not writes:
            return list(await asyncio.gather(*(dispatch(call) for call in calls)))

        # Run any required baseline before queuing the first write. Explicit
        # tests earlier in this decision already run in order before the edit.
        if self.before_edit:
            for index, command in enumerate(writes):
                if command.kind == "workspace_edit":
                    revision = command.arguments["expected_revision"]
                    if not any(c.kind == "workspace_test" and c.arguments["revision"] == revision for c in writes[:index]):
                        await self.before_edit(revision)
                    break

        # Writes in a decision are ordered. A crash can only leave a suffix.
        pending = iter(await self.actions.ready(self.lease, self.stage, writes))
        results = []
        rejection = None
        for call, command in zip(calls, commands, strict=True):
            if command is None:
                results.append(await dispatch(call))
            elif rejection:
                detail = ("Skipped after a repair trial. Check the result and current revision before continuing."
                          if rejection == "prior_repair_trial" else
                          "Skipped after a rejected action. Read the latest revision and retry.")
                results.append(ToolResult(
                    name=_TOOLS[command.kind], call_id=call.get("id"), elapsed_s=0, is_error=True,
                    content=json.dumps({"error": rejection, "detail": detail}),
                ))
            else:
                result, rejection = await self._execute(next(pending), dispatch, call.get("id"))
                results.append(result)
        return results
