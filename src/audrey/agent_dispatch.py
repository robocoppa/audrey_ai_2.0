"""Optional live authorization for tools dispatched by a saved agent attempt."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass

DEFAULT_WORK_CHECKPOINTS = 3
MAX_WORK_CHECKPOINTS = 5
MAX_AGENT_INPUT_REQUESTS = 3
WORK_CHECKPOINT_LABEL_BYTES = 120
WORK_CHECKPOINT_SUMMARY_BYTES = 1600
WORK_CHECKPOINT_NEXT_STEP_BYTES = 400
RECENT_WORK_RESULTS = 32


def work_checkpoint_count(step: dict) -> int:
    """Count continuations against the current allowance, independent of retained history."""
    if "coding_checkpoint_count" in step:
        return step["coding_checkpoint_count"]
    return step.get("checkpoint_count", len(step.get("work_checkpoints", [])))


def checkpoint_text(text: str, maximum: int) -> str:
    """Fit a generated note to storage, keeping the conclusion and marking the gap."""
    raw = text.encode("utf-8")
    if len(raw) <= maximum:
        return text
    marker = " […] "
    keep = (maximum - len(marker.encode())) // 2
    return raw[:keep].decode("utf-8", "ignore") + marker + raw[-keep:].decode("utf-8", "ignore")


@dataclass(slots=True)
class AgentStepTimer:
    """Stall guard owned by the claim supervisor, refreshed by trusted dispatch."""

    timeout: asyncio.Timeout
    seconds: float
    active: bool = True

    def check(self) -> None:
        if not self.active:
            raise AgentDispatchStoppedError("The agent worker has stopped.")
        deadline = self.timeout.when()
        if self.timeout.expired() or (deadline is not None and asyncio.get_running_loop().time() >= deadline):
            raise TimeoutError

    def progress(self) -> None:
        self.check()
        self.timeout.reschedule(asyncio.get_running_loop().time() + self.seconds)

    @contextmanager
    def waiting_for_model(self) -> Iterator[None]:
        # Waiting for a shared permit consumes no generation time. Cancellation
        # and lease loss still interrupt the wait independently of this timer.
        self.check()
        self.timeout.reschedule(None)
        try:
            yield
        finally:
            if self.active:
                self.progress()


class AgentActionReplyLostError(RuntimeError):
    """The write committed, but its reply was lost. Reload canonical state."""


class AgentDispatchStoppedError(RuntimeError):
    """The saved attempt no longer authorizes content dispatch."""


class AgentStalledError(AgentDispatchStoppedError):
    """Pause with a server-authored reason and retain pending actions."""


class AgentProposalRejectedError(AgentStalledError):
    """A model decision was rejected before dispatch. Live authority failures are never this type."""


class AgentClarificationRejectedError(AgentDispatchStoppedError):
    """A valid question envelope that the current task cannot ask."""

    def __init__(self, message: str, *, correction: str) -> None:
        super().__init__(message)
        self.correction = correction


@dataclass(frozen=True)
class AgentInputRequest:
    """A Plan or Work result requiring a saved answer before that stage continues."""

    question: str


@dataclass(frozen=True, slots=True)
class AgentWorkCheckpoint:
    """A completed Work segment and the proposed next action."""

    label: str
    summary: str
    next_step: str
    replanned: bool = False
    # Derived by the executor from actual local results, never parsed from the model.
    result_digests: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AgentReleaseApproval:
    """The coordinator has checked a specific revision and needs a publication decision."""

    revision: int
    report: str


@dataclass(frozen=True, slots=True)
class AgentReviewRepair:
    """Continue after a saved edit or give a read-only finding one fresh pass."""

    finding: str
    edited_revision: int | None = None
    reviewed_revision: int | None = None


class AgentTurnYielded:
    """A stored decision released this claim without advancing the stage."""


@dataclass
class _Scope:
    check: Callable[[str], Awaitable[None]]
    start: Callable[[str], Awaitable[int]] | None = None
    finish: Callable[[int, bool, int], Awaitable[None]] | None = None
    active: bool = True


_scope: ContextVar[_Scope | None] = ContextVar("agent_dispatch_scope", default=None)


def agent_dispatch_bound() -> bool:
    """An inherited expired Agent scope must not silently become ordinary dispatch."""
    return _scope.get() is not None


@contextmanager
def agent_dispatch_scope(
    check: Callable[[str], Awaitable[None]], *,
    start: Callable[[str], Awaitable[int]] | None = None,
    finish: Callable[[int, bool, int], Awaitable[None]] | None = None,
) -> Iterator[None]:
    scope = _Scope(check, start, finish)
    token = _scope.set(scope)
    try:
        yield
    finally:
        scope.active = False
        _scope.reset(token)


async def authorize_agent_tool(name: str) -> None:
    scope = _scope.get()
    if scope is not None:
        if not scope.active:
            raise AgentDispatchStoppedError("The agent attempt has stopped.")
        await scope.check(name)
        if not scope.active:
            raise AgentDispatchStoppedError("The agent attempt has stopped.")


@dataclass(slots=True)
class _ToolOutcome:
    seq: int | None = None
    failed: bool = False

    def __call__(self, is_error: bool) -> None:
        self.failed = bool(is_error)


@asynccontextmanager
async def agent_tool_execution(name: str) -> AsyncIterator[_ToolOutcome]:
    """Observe an actual allowed invocation, never arguments or tool output.

    Dispatch enters only after its policy/argument/registry guards. Inherited
    callbacks share the scope's active flag and cannot outlive the saved attempt.
    """
    scope = _scope.get()
    if scope is None or scope.start is None or scope.finish is None:
        yield _ToolOutcome()
        return
    if not scope.active:
        raise AgentDispatchStoppedError("The agent attempt has stopped.")
    seq = await scope.start(name)
    outcome = _ToolOutcome(seq)
    started = time.monotonic()
    if not scope.active:
        raise AgentDispatchStoppedError("The agent attempt has stopped.")
    try:
        yield outcome
    except BaseException:
        # Preserve the original failure; controls may already have interrupted
        # this event and revoked the lease while transport was in flight.
        if scope.active:
            with suppress(Exception):
                await scope.finish(seq, True, max(0, int((time.monotonic() - started) * 1000)))
        raise
    else:
        if not scope.active:
            raise AgentDispatchStoppedError("The agent attempt has stopped.")
        await scope.finish(seq, outcome.failed, max(0, int((time.monotonic() - started) * 1000)))
        if not scope.active:
            raise AgentDispatchStoppedError("The agent attempt has stopped.")
