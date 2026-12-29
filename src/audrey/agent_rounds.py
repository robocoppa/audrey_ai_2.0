"""Progress and context renewal for an agent's open-ended tool loop."""
from __future__ import annotations

import asyncio
import hashlib
import json
from collections import deque
from collections.abc import Awaitable, Callable

from audrey.agent_coding_context import renew_agent_context
from audrey.agent_dispatch import RECENT_WORK_RESULTS, AgentStalledError
from audrey.tools.dispatch import ToolResult


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _outcome(result: ToolResult) -> tuple[str | None, bool]:
    """Identify useful observations without storing bodies or trusting a model's report."""
    if result.is_error or result.name == "save_progress":
        return None, False
    try:
        data = json.loads(result.content)
    except (TypeError, ValueError, RecursionError):
        return None, False
    if not isinstance(data, dict) or "error" in data:
        return None, False
    name = result.name
    if name == "coding_workspace":
        if "changed" in data:
            # Only the workspace transaction can credit an edit. Reverting
            # to an earlier tree must never renew operations a second time.
            return None, data["changed"] is True
        if "preset" in data:
            # Test duration, stdout, timestamps and volatile failures are
            # not fresh progress. Retesting the same tree earns no credit.
            return None, False
        if data.get("text") and all(key in data for key in ("path", "start")):
            return _digest((name, data["path"], data["start"], data["text"])), False
        if data.get("files"):
            return _digest((name, data["files"])), False
    elif name == "create_file" and data.get("file_id"):
        return _digest((name, data["file_id"])), False
    elif name in {"read_output_file", "read_selected_file"} and data.get("text") and "start" in data and "file_id" in data:
        return _digest((name, data["file_id"], data["start"], data["text"])), False
    elif name == "search_selected_file" and data.get("matches") and "file_id" in data:
        return _digest((name, data["file_id"], data["matches"])), False
    elif name == "calculate":
        return _digest((name, data)), False
    elif name == "web_fetch" and data.get("url") and data.get("text"):
        # Repeated fetches of a dynamic page are still one observation.
        return _digest((name, data["url"])), False
    return None, False


class AgentRounds:
    """Keep tools available while the task advances. Detect short cycles as well as identical retries."""

    STALL_THRESHOLD = 4

    def __init__(self, *, record: Callable[..., Awaitable[bool]], lease: dict, stage: str, interval: int):
        self.record = record
        self.lease = lease
        self.stage = stage
        self.interval = interval
        self.rounds = 0
        self.saved_edit = False
        self.repeated = 0
        self.repeated_reads = 0
        self.last_results: tuple[str, ...] = ()
        self.recent: deque[str] = deque(maxlen=RECENT_WORK_RESULTS)

    def guidance(self) -> str:
        if self.repeated_reads >= 2:
            return (
                "Repeated workspace reads are returning the same data. Use the available source now. "
                "If an edit is requested and authorized, make the smallest supported change. "
                "If one detail is missing, use read with find for a different exact phrase. "
                "Otherwise finish with the verified outcome or explain what is missing. "
                "Repeating the same calls will pause the agent."
            )
        if self.repeated >= 2:
            return (
                "Recent tool calls repeated earlier work without new results. Use what you learned, "
                "try a different approach, or finish if the objective is met. Repeating the same "
                "actions again will pause the agent."
            )
        if self.rounds and self.rounds % self.interval == 0 and self.stage == "research":
            return (
                "Tools remain available. Carry forward important findings before older context rolls off. "
                "When a useful part is complete, follow the checkpoint instructions for this task."
            )
        return ""

    @property
    def cycling(self) -> bool:
        return self.repeated >= self.STALL_THRESHOLD

    async def after_tools(
        self, messages: list[dict], tools: list[dict] | None, calls: list[dict], results: list[ToolResult],
        *, yield_on_cycle: bool = False,
    ) -> list[dict] | None:
        self.rounds += 1
        outcomes = [_outcome(result) for result in results]
        digests = tuple(dict.fromkeys(digest for digest, _ in outcomes if digest))[-RECENT_WORK_RESULTS:]
        self.saved_edit = any(edit for _, edit in outcomes)
        fresh = self.saved_edit
        if digests:
            fresh |= await self.record(**self.lease, stage=self.stage, digests=digests)
            # Preserve the last recorded observations for the checkpoint.
            # A reworded summary of the same results earns no extra credit.
            self.last_results = digests
        # Omit call IDs. Different ordering, generated timestamps and new
        # provider IDs must not defeat detection of an A/B/A/B cycle.
        batch = _digest(sorted(_digest(call.get("function")) for call in calls))
        if self.saved_edit:
            self.recent.clear()
        # During a repair the coordinator can take over even if the model
        # keeps varying malformed arguments. Distinct errors aren't progress.
        rejected = yield_on_cycle and bool(results) and all(result.is_error for result in results)
        if not fresh and (batch in self.recent or rejected):
            self.repeated += 1
        else:
            self.repeated = 0
        # Count repeated successful reads separately. A failed edit or a
        # mixed batch needs its own feedback, never a navigation reset.
        if self.repeated and results and all(
            result.name == "coding_workspace" and digest for result, (digest, _) in zip(results, outcomes, strict=True)
        ):
            self.repeated_reads += 1
        else:
            self.repeated_reads = 0
        self.recent.append(batch)
        if self.cycling:
            if yield_on_cycle:
                # Let the coordinator inspect the bounded result history before
                # deciding whether the investigation has to pause.
                return None
            if self.repeated_reads >= self.STALL_THRESHOLD:
                raise AgentStalledError(
                    "Paused after repeated workspace reads returned the same information. Saved work is retained. "
                    "Use Change direction to specify the file and the exact section to check."
                )
            raise AgentStalledError(
                "Paused because the agent repeated the same tool calls without new results. "
                "Saved work is retained. Change direction or resume to try again."
            )
        return await asyncio.to_thread(renew_agent_context, messages, tools)
