"""Local generations favor interactive work while preserving per-user fairness.

Running generations finish normally. GPU handoffs account for elapsed
service by workload and owner. CPU embeddings keep their own independent
priority queue with background aging.

Admission and enqueue share one lock so a release cannot strand a waiter
between checking availability and entering the queue. Cancelled waiters
are swept before dispatch; cancellation after a grant transfers that slot
again even if the context body never starts. Cloud calls bypass the gate.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Literal

from audrey.metrics import (
    gpu_background_block_seconds,
    gpu_background_wait_seconds,
    gpu_contested_streak_max,
    gpu_gate_wait_seconds,
    gpu_slot_seconds,
    gpu_slot_turns,
    local_admission_wait_seconds,
)
from audrey.pipeline.gpu_sharing import GpuSharing, Turn
from audrey.scheduling import (
    ANON_USER_BUCKET,
    current_background_queued_at,
    current_local_workload,
)

log = logging.getLogger(__name__)


class GateBusyError(RuntimeError):
    """An optional call would have to queue for a compute slot."""


@dataclass(eq=False, slots=True)
class _Waiter(Turn):
    future: asyncio.Future[None] = field(default_factory=lambda: asyncio.get_running_loop().create_future())
    owner_slot: int = 0
    blocked_at: float | None = None
    first_release: float | None = None
    background_wait: float = 0.0


class FairLocalGate:
    """Per-user fair gate around local compute slots with background aging."""

    def __init__(
        self, *, concurrency: int = 1, background_aging_seconds: float = 30.0,
        background_gpu_share: float = 0.20,
        stage: Literal["gpu", "cpu_embeddings"] = "gpu",
    ) -> None:
        if concurrency < 1:
            concurrency = 1
        if not math.isfinite(background_aging_seconds) or background_aging_seconds < 0:
            raise ValueError("background_aging_seconds must be finite and nonnegative")
        self._sharing = GpuSharing(background_gpu_share, background_aging_seconds) if stage == "gpu" else None
        self._stage = stage
        self._concurrency = concurrency
        self._available = concurrency
        self._running_background = 0
        self._background_full_since: float | None = None
        self._contested_streak = 0
        self._longest_streak = 0
        self._background_aging_seconds = background_aging_seconds
        self._waiters: OrderedDict[str, deque[_Waiter]] = OrderedDict()
        # Separate pointers preserve round-robin order within each eligible
        # tier, including user buckets joining after an earlier grant.
        self._last_granted: dict[str, str] = {}
        self._lock = asyncio.Lock()

    @property
    def concurrency(self) -> int:
        return self._concurrency

    @asynccontextmanager
    async def acquire(
        self, model: str, *, location: str, user_id: str | None = None, wait: bool = True,
    ):
        """Acquire a local slot. With wait=False, raise GateBusyError instead of queueing."""
        if location != "local":
            yield
            return

        bucket = (user_id or "").strip() or ANON_USER_BUCKET
        workload = current_local_workload()
        t0 = time.perf_counter()
        queued_at = current_background_queued_at() if workload == "background" else None
        turn = _Waiter(bucket, model, workload, time.monotonic() if queued_at is None else queued_at)

        # Availability and enqueue must be one transition: the holder could
        # otherwise release between two separately locked operations.
        async with self._lock:
            if self._available > 0 and not self._waiters:
                self._available -= 1
                self._reserve(turn)
                queued = False
            elif not wait:
                raise GateBusyError
            else:
                # Only attribute a chat's initial wait when every slot is
                # already running background work. A pending grant can cancel.
                if workload == "interactive" and self._running_background == self._concurrency:
                    turn.blocked_at = time.monotonic()
                self._waiters.setdefault(bucket, deque()).append(turn)
                queued = True

        if queued:
            fut = turn.future
            try:
                await fut
                await self._after_waiter_granted()
            except asyncio.CancelledError:
                # Cancellation of the queued await cancels its Future. If
                # dispatch already set a result, we own a slot and must
                # transfer it even though the context body never started.
                async with self._lock:
                    was_granted = fut.done() and not fut.cancelled()
                    dq = self._waiters.get(bucket)
                    if dq is not None:
                        try:
                            dq.remove(turn)
                        except ValueError:
                            pass
                        if not dq:
                            self._waiters.pop(bucket, None)
                if was_granted:
                    await self._release(turn)
                raise

        turn.started = time.monotonic()
        waited = time.perf_counter() - t0
        if self._stage == "gpu":
            if workload == "background":
                self._running_background += 1
                if self._running_background == self._concurrency:
                    self._background_full_since = turn.started
            else:
                if turn.blocked_at is not None and turn.first_release is not None:
                    gpu_background_block_seconds.observe(turn.first_release - turn.blocked_at)
                if turn.background_wait > 0:
                    gpu_background_wait_seconds.observe(turn.background_wait)
            if queued:
                log.info(
                    "GPU handoff owner_slot=%d workload=%s reason=%s wait_s=%.3f",
                    turn.owner_slot, turn.workload, turn.reason, turn.started - turn.enqueued_at,
                )
            gpu_gate_wait_seconds.observe(waited)
        local_admission_wait_seconds.labels(stage=self._stage, workload=workload).observe(waited)
        try:
            yield
        finally:
            await self._release(turn)

    async def _after_waiter_granted(self) -> None:
        """Non-suspending production seam for grant-before-resume cancellation tests."""

    def _reserve(self, turn: _Waiter) -> None:
        self._last_granted[turn.workload] = turn.owner
        if self._sharing:
            turn.owner_slot = self._sharing.reserve(turn)

    async def _release(self, turn: _Waiter) -> None:
        """Transfer a slot without a gap between accounting and the next grant."""
        async with self._lock:
            # Selection can reach past a queue's head; sweep all cancelled
            # Futures before choosing either workload class.
            for bucket, queued in list(self._waiters.items()):
                dq = deque(waiter for waiter in queued if not waiter.future.done())
                if not dq:
                    self._waiters.pop(bucket, None)
                else:
                    self._waiters[bucket] = dq

            now = time.monotonic()
            full_since = self._background_full_since
            if self._sharing:
                self._sharing.finish(
                    turn, now, idle=not self._waiters and self._available + 1 == self._concurrency,
                )
                if turn.started is not None:
                    if turn.workload == "background":
                        self._running_background -= 1
                        self._background_full_since = None
                    gpu_slot_seconds.labels(workload=turn.workload, reason=turn.reason).inc(turn.elapsed(now))
                    gpu_slot_turns.labels(workload=turn.workload, reason=turn.reason).inc()
                    # Distinguish isolated choices from sustained contention.
                    self._contested_streak = self._contested_streak + 1 if turn.contested else 0
                    if self._contested_streak > self._longest_streak:
                        self._longest_streak = self._contested_streak
                        gpu_contested_streak_max.set(self._longest_streak)
                if not self._waiters and self._available + 1 == self._concurrency:
                    self._contested_streak = 0

            if not self._waiters:
                self._available += 1
                return

            if self._sharing:
                heads: dict[tuple[str, str], _Waiter] = {}
                for bucket, queue in self._waiters.items():
                    for waiter in queue:
                        # Later turns are scheduler queueing. Publish only
                        # after admission so cancelled waiters add no sample.
                        if waiter.blocked_at is not None and waiter.first_release is None:
                            waiter.first_release = now
                        # Include background turns granted after a chat enqueued.
                        # With multiple slots, count only the shared interval once.
                        if full_since is not None and waiter.workload == "interactive":
                            waiter.background_wait += now - max(full_since, waiter.enqueued_at)
                        heads.setdefault((bucket, waiter.workload), waiter)
                chosen = self._sharing.choose(
                    list(heads.values()), now, self._last_granted, turn.model if turn.started is not None else None,
                )
                self._reserve(chosen)
            else:
                chosen = self._next_cpu_waiter(now)
            dq = self._waiters[chosen.owner]
            dq.remove(chosen)
            if dq:
                self._waiters.move_to_end(chosen.owner)
            else:
                self._waiters.pop(chosen.owner, None)
            chosen.future.set_result(None)

    def _next_cpu_waiter(self, now: float) -> _Waiter:
        eligible = [
            next((w for w in queue if self._is_interactive_priority(w, now)), None)
            for queue in self._waiters.values()
        ]
        candidates = [w for w in eligible if w is not None]
        priority = "interactive" if candidates else "background"
        if not candidates:
            candidates = [dq[0] for dq in self._waiters.values()]
        chosen = next((w for w in candidates if w.owner != self._last_granted.get(priority)), candidates[0])
        self._last_granted[priority] = chosen.owner
        return chosen

    def _is_interactive_priority(self, waiter: _Waiter, now: float) -> bool:
        return (
            waiter.workload == "interactive"
            or now - waiter.enqueued_at >= self._background_aging_seconds
        )

    def snapshot(self) -> dict[str, int]:
        """Best-effort queued counts per user; diagnostics only, never public labels."""
        return {bucket: len(dq) for bucket, dq in list(self._waiters.items())}

    def pressure_snapshot(self) -> dict[str, int]:
        """Aggregate gate pressure without exposing queue bucket identities."""
        waiters = list(self._waiters.values())
        live = [waiter for queue in waiters for waiter in queue if not waiter.future.done()]
        now = time.monotonic()
        return {
            "capacity": self._concurrency,
            "in_use": max(0, self._concurrency - self._available),
            "waiting": len(live),
            "waiting_users": sum(
                any(not waiter.future.done() for waiter in queue) for queue in waiters
            ),
            "waiting_interactive": sum(waiter.workload == "interactive" for waiter in live),
            "waiting_background": sum(waiter.workload == "background" for waiter in live),
            "aged_background": sum(
                waiter.workload == "background" and self._is_interactive_priority(waiter, now)
                for waiter in live
            ),
        }


__all__ = ["FairLocalGate", "GateBusyError", "ANON_USER_BUCKET"]
