"""Lifecycle-owned execution of bounded, durable native agent steps.

Committed steps and local actions survive a retry. An interrupted model/read
operation may repeat. Repository leases fence later checkpoints and delivery.
The injected executor owns the model/tool policy for each supported step.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable
from contextlib import suppress
from typing import Any

from audrey.agent_dispatch import (
    DEFAULT_WORK_CHECKPOINTS,
    MAX_WORK_CHECKPOINTS,
    AgentActionReplyLostError,
    AgentClarificationRejectedError,
    AgentDispatchStoppedError,
    AgentInputRequest,
    AgentReleaseApproval,
    AgentReviewRepair,
    AgentStalledError,
    AgentStepTimer,
    AgentTurnYielded,
    AgentWorkCheckpoint,
)
from audrey.app_state.agents import (
    AgentTaskContextError,
    AgentTaskError,
    AgentTaskLimitError,
    AgentTaskStalledError,
)

logger = logging.getLogger(__name__)

AgentExecutor = Callable[
    [dict[str, Any], str],
    Awaitable[str | AgentInputRequest | AgentWorkCheckpoint | AgentReviewRepair | AgentReleaseApproval | AgentTurnYielded],
]
_STEP_IDS = ("plan", "research", "review")


class _RejectedStepError(ValueError):
    """A trusted runtime boundary rejected an executor result."""


class AgentRuntime:
    """Dispatch one task per active owner through Audrey's shared model admission.

    The repository serializes claims against other agents and watches for the
    same owner. Each local generation then competes for a slot at the GPU gate.
    ``run_once`` remains serialized for isolated checks without the dispatcher.
    """

    def __init__(
        self,
        repository: Any,
        executor: AgentExecutor,
        *,
        poll_seconds: float = 2,
        lease_seconds: int = 60,
        max_attempts: int = 6,
        max_concurrent_users: int = 4,
        step_timeout_seconds: float = 600,
        max_output_chars: int = 64000,
        max_work_checkpoints: int = DEFAULT_WORK_CHECKPOINTS,
        wake_watches: Callable[[], None] | None = None,
    ) -> None:
        if not math.isfinite(poll_seconds) or not 0 < poll_seconds <= 60:
            raise ValueError("Invalid agent polling interval.")
        if type(lease_seconds) is not int or not 2 <= lease_seconds <= 300:
            raise ValueError("Invalid agent lease duration.")
        if type(max_attempts) is not int or not 1 <= max_attempts <= 100:
            raise ValueError("Invalid agent attempt limit.")
        if type(max_concurrent_users) is not int or not 1 <= max_concurrent_users <= 16:
            raise ValueError("Invalid concurrent agent user limit.")
        if not math.isfinite(step_timeout_seconds) or not 0 < step_timeout_seconds <= 3600:
            raise ValueError("Invalid agent step timeout.")
        if type(max_output_chars) is not int or not 1 <= max_output_chars <= 64000:
            raise ValueError("Invalid agent output limit.")
        if type(max_work_checkpoints) is not int or not 0 <= max_work_checkpoints <= MAX_WORK_CHECKPOINTS:
            raise ValueError("Invalid agent Work checkpoint limit.")
        self.repository, self.executor = repository, executor
        self.poll_seconds, self.lease_seconds = poll_seconds, lease_seconds
        self.max_attempts = max_attempts
        self.max_concurrent_users = max_concurrent_users
        self.step_timeout_seconds, self.max_output_chars = step_timeout_seconds, max_output_chars
        self.max_work_checkpoints = max_work_checkpoints
        self.wake_watches = wake_watches
        self._wake = asyncio.Event()
        self._run_lock = asyncio.Lock()
        self._worker: asyncio.Task[None] | None = None
        self._stopping = False

    async def start(self) -> None:
        if self._worker is not None and not self._worker.done():
            return
        self._stopping = False
        self._worker = asyncio.create_task(self._dispatch(), name="audrey-agent-dispatcher")

    async def stop(self) -> None:
        """Requeue interrupted work after revoking its lease, then stop polling."""
        self._stopping = True
        self.wake()
        worker = self._worker
        if worker is None:
            return
        # A SQLite claim runs in a thread. Let the supervisor receive and
        # release its lease even if shutdown arrives during the transaction.
        await asyncio.shield(worker)
        if self._worker is worker:
            self._worker = None

    def wake(self) -> None:
        self._wake.set()

    async def _dispatch(self) -> None:
        running: set[asyncio.Task[None]] = set()
        shutdown = asyncio.get_running_loop().create_future()

        def finished(job: asyncio.Task[None]) -> None:
            running.discard(job)
            self.wake()
            if not job.cancelled() and (error := job.exception()) is not None:
                logger.warning("Agent worker failed (%s)", type(error).__name__)

        try:
            while not self._stopping:
                self._wake.clear()
                try:
                    while not self._stopping and len(running) < self.max_concurrent_users:
                        task = await self._claim()
                        if task is None:
                            break
                        job = asyncio.create_task(self._run_claim(task, shutdown), name="audrey-agent-owner")
                        running.add(job)
                        job.add_done_callback(finished)
                except Exception as error:  # noqa: BLE001 - keep the lifecycle worker available
                    # Provider/storage errors can contain credentials or source text.
                    logger.warning("Agent dispatcher cycle failed (%s)", type(error).__name__)
                with suppress(TimeoutError):
                    async with asyncio.timeout(self.poll_seconds):
                        await self._wake.wait()
        finally:
            # Interrupt active work without cancelling a worker halfway
            # through releasing its lease after a failure or timeout.
            shutdown.set_result(None)
            await asyncio.gather(*running, return_exceptions=True)

    async def _claim(self) -> dict | None:
        task = await self.repository.claim(
            lease_seconds=self.lease_seconds, max_attempts=self.max_attempts
        )
        if task is not None and self._stopping:
            message, retry = self._failure(asyncio.CancelledError())
            await self.repository.fail(**self._lease(task), error=message, retry=retry)
            return None
        return task

    async def run_once(self) -> bool:
        """Claim and execute at most one task; return whether one was claimed."""
        async with self._run_lock:
            if self._stopping or self._worker is not None:
                return False
            task = await self._claim()
            if task is None:
                return False
            await self._run_claim(task)
            return True

    @staticmethod
    def _lease(task: dict) -> dict:
        return {
            "task_id": task["id"],
            "lease_token": task["lease_token"],
            "fence": task["fence"],
        }

    async def _run_claim(self, task: dict, shutdown: asyncio.Future[None] | None = None) -> None:
        lease = self._lease(task)
        # Time the supervisor so even an executor ignoring cancellation cannot
        # keep renewing its lease. Heartbeats never reset the stall deadline.
        timer = AgentStepTimer(asyncio.timeout(self.step_timeout_seconds), self.step_timeout_seconds)
        work = asyncio.create_task(self._execute_steps(task, timer), name="audrey-agent-steps")
        watchdog = asyncio.create_task(self._heartbeat(lease), name="audrey-agent-lease")
        try:
            cap = task["limits"]["max_active_seconds"]
            remaining = None if cap is None else cap - task.get("active_seconds", 0)
            if remaining is not None and remaining <= 0:
                raise _RejectedStepError("Agent execution time limit reached.")
            async with asyncio.timeout(remaining), timer.timeout:
                pending = (work, watchdog, shutdown) if shutdown is not None else (work, watchdog)
                done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                if shutdown in done:
                    raise asyncio.CancelledError
                if watchdog in done:
                    await watchdog
                await work
        except BaseException as error:
            # Revoke before waiting for provider cleanup. A callback that ignores
            # cancellation cannot commit, or perform a new guarded dispatch.
            timer.active = False
            work.cancel()
            watchdog.cancel()
            if isinstance(error, TimeoutError) and timer.timeout.expired():
                error = AgentStalledError(
                    f"The agent made no progress for {self.step_timeout_seconds:g} seconds. "
                    "Resume to continue from saved work or change direction."
                )
            elif isinstance(error, AgentTaskStalledError):
                error = AgentStalledError(
                    "The agent kept working without recording new progress. "
                    "Resume to try again or change direction."
                )
            try:
                if isinstance(error, AgentStalledError):
                    await self.repository.pause_stalled(**lease, error=str(error))
                else:
                    message, retry = self._failure(error)
                    await self.repository.fail(**lease, error=message, retry=retry)
            except Exception as cleanup_error:  # noqa: BLE001 - preserve the original failure
                # A control, purge or newer lease may have already revoked us.
                if not isinstance(cleanup_error, AgentTaskError):
                    logger.warning("Agent lease cleanup failed (%s)", type(cleanup_error).__name__)
            if isinstance(error, asyncio.CancelledError):
                raise
        finally:
            timer.active = False
            await self._cancel_tasks(work, watchdog)

    async def _heartbeat(self, lease: dict) -> None:
        interval = min(self.poll_seconds, self.lease_seconds / 3)
        while True:
            await asyncio.sleep(interval)
            await self.repository.heartbeat(**lease, lease_seconds=self.lease_seconds)

    async def _execute_steps(self, task: dict, timer: AgentStepTimer) -> None:
        if tuple(step.get("id") for step in task["steps"]) != _STEP_IDS:
            raise _RejectedStepError("Saved agent plan is invalid.")
        lease = self._lease(task)
        for step_id in _STEP_IDS:
            step = next(step for step in task["steps"] if step["id"] == step_id)
            if step["status"] == "completed":
                continue
            saved = await self._execute_step(task, step_id=step_id, lease=lease, timer=timer)
            if saved is None:
                return
            task = saved
        final = next(step["result"] for step in task["steps"] if step["id"] == "review")
        # A recovered claim may start after Review with no model or tool calls.
        options = {"release_guard": getattr(self.executor, "guard_release", None)} if task.get("python_release") else {}
        await self.repository.complete(**lease, result=final, **options)

    async def _execute_step(self, task: dict, *, step_id: str, lease: dict, timer: AgentStepTimer) -> dict | None:
        input_correction = None
        while True:
            # Reserve before model/tool dispatch; unknown crash outcomes retain
            # their charge even when only the uncommitted segment is repeated.
            operation_id = await self.repository.reserve_operation(**lease, step_id=step_id)
            execution_task = {**task, "operation_id": operation_id, "current_step": step_id}
            execution_task["_watches_enabled"] = self.wake_watches is not None
            if input_correction is not None:
                execution_task["input_correction"] = input_correction
            continuation = task["steps"][2].get("review_continuation") if step_id == "review" else None
            if continuation:
                execution_task["review_repair"] = continuation["finding"]
            if step_id == "research":
                execution_task["work_checkpoint_limit"] = self.max_work_checkpoints
            try:
                timer.progress()
                execution_task["_step_timer"] = timer
                result = await self.executor(execution_task, step_id)
                timer.check()
            except AgentActionReplyLostError:
                # Rebuild the next decision on this lease. The pending queue
                # and committed receipt survive even if the worker stops here.
                continue
            except AgentClarificationRejectedError as error:
                # Correct one rejected question within the same claim and
                # operation budget. A rejection never becomes a saved question.
                if input_correction is not None:
                    raise
                input_correction = error.correction
                continue
            except TimeoutError:
                label = next(step["label"] for step in task["steps"] if step["id"] == step_id)
                raise _RejectedStepError(
                    f"A request timed out during {label}. Use Run again to continue from saved work."
                ) from None
            if isinstance(result, AgentReleaseApproval):
                if step_id != "review" or not task.get("require_release_approval"):
                    raise _RejectedStepError("This agent cannot request publication approval.")
                await self.repository.request_release_approval(**lease, revision=result.revision, report=result.report)
                return None
            if isinstance(result, AgentReviewRepair):
                if step_id != "review" or not task.get("coding_workspace"):
                    raise _RejectedStepError("Coding Review could not finish the requested changes.")
                # Only a revision returned by the workspace tool can extend
                # Review repeatedly. A finding alone grants one pass per
                # revision, including after another agent advances the tree.
                if result.edited_revision is not None:
                    if continuation and result.edited_revision <= (continuation["edited_revision"] or 0):
                        raise AgentStalledError("Review repeated a saved revision. Resume or change direction.")
                elif continuation and (
                    result.reviewed_revision is None or continuation["revision"] is None
                    or result.reviewed_revision <= continuation["revision"]
                ):
                    raise AgentStalledError("Review could not finish the changes. Resume or change direction.")
                task = await self.repository.commit_review_checkpoint(
                    **lease, operation_id=operation_id, finding=result.finding, edited_revision=result.edited_revision,
                    reviewed_revision=result.reviewed_revision, watches_enabled=self.wake_watches is not None,
                )
            elif isinstance(result, AgentWorkCheckpoint):
                if step_id != "research":
                    raise _RejectedStepError("Only Work can save a checkpoint.")
                # Compare new evidence and the live counter together in
                # commit_work_checkpoint. This task copy predates tool calls.
                if not self.max_work_checkpoints:
                    raise _RejectedStepError("Work reached its checkpoint limit before finishing.")
                task = await self.repository.commit_work_checkpoint(
                    **lease, operation_id=operation_id, label=result.label, summary=result.summary,
                    next_step=result.next_step, replanned=result.replanned, max_checkpoints=self.max_work_checkpoints,
                    result_digests=result.result_digests,
                    watches_enabled=self.wake_watches is not None,
                )
            if isinstance(result, (AgentReviewRepair, AgentWorkCheckpoint, AgentTurnYielded)):
                if isinstance(result, AgentTurnYielded) or task["status"] == "queued":
                    if self.wake_watches is not None:
                        self.wake_watches()
                    # Ending this claim immediately wakes the dispatcher. Its
                    # next claim rechecks owner, sources and the current queue.
                    return None
                input_correction = None
                continue
            if isinstance(result, AgentInputRequest):
                if step_id not in {"plan", "research"}:
                    raise _RejectedStepError("Only Plan and Work can request user input.")
                await self.repository.request_input(**lease, step_id=step_id, question=result.question)
                return
            if not isinstance(result, str) or not result.strip():
                raise _RejectedStepError("Agent step did not produce a usable result.")
            if len(result) > self.max_output_chars or len(result.encode("utf-8")) > 64000:
                raise _RejectedStepError("Agent step exceeded its output limit.")
            return await self.repository.checkpoint(**lease, step_id=step_id, result=result)

    @staticmethod
    def _failure(error: BaseException) -> tuple[str, bool]:
        if isinstance(error, asyncio.CancelledError):
            return "Worker stopped; saved steps will resume.", True
        if isinstance(error, _RejectedStepError):
            return str(error), False
        if isinstance(error, TimeoutError):
            return "Agent execution time limit reached.", False
        if isinstance(error, AgentDispatchStoppedError):
            # This type carries only trusted, server-defined stop descriptions.
            return str(error), False
        if isinstance(error, (AgentTaskContextError, AgentTaskLimitError)):
            return str(error), False
        if isinstance(error, AgentTaskError):
            return "Agent access, inputs or execution limits changed.", False
        return "Agent step failed.", True

    @staticmethod
    async def _cancel_tasks(*tasks: asyncio.Task) -> None:
        def consume(task: asyncio.Task) -> None:
            with suppress(asyncio.CancelledError, Exception):
                task.exception()

        for task in tasks:
            if not task.done():
                task.cancel()
        # Cancellation-resistant providers must not hold up lifecycle shutdown.
        done, pending = await asyncio.wait(tasks, timeout=1)
        for task in done:
            consume(task)
        for task in pending:
            task.add_done_callback(consume)
