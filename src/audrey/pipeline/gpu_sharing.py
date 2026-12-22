"""Time accounting for one process's GPU slots. Called under FairLocalGate's lock."""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from itertools import count
from typing import Literal

from audrey.scheduling import LocalWorkload

Reason = Literal["free", "alone", "chat", "share", "aging"]
_MAX_HISTORY = 1024


@dataclass(eq=False, slots=True)
class Turn:
    owner: str
    model: str
    workload: LocalWorkload
    enqueued_at: float
    reason: Reason = "free"
    started: float | None = None

    @property
    def contested(self) -> bool:
        return self.reason in ("chat", "share", "aging")

    def elapsed(self, now: float) -> float:
        return 0.0 if self.started is None else max(0.0, now - self.started)


@dataclass(slots=True)
class _Owner:
    # Ephemeral diagnostic number, never an account ID or a metric label.
    number: int
    seconds: dict[LocalWorkload, float] = field(default_factory=dict)
    last_finish: dict[LocalWorkload, float] = field(default_factory=dict)


class GpuSharing:
    """Choose a workload by its share of occupied time, then a ready owner.

    A contested grant spends the entire turn, including model loading. The
    balance is positive when background work is owed time. A solo turn can
    repay a deficit but cannot earn credit against future arrivals. There
    are no sleeps, deadlines or interruptions in this policy.
    """

    def __init__(self, share: float, aging: float) -> None:
        if not math.isfinite(share) or not 0 < share < 1:
            raise ValueError("background_gpu_share must be strictly between zero and one")
        self.share = share
        self.aging = aging
        self._owners: OrderedDict[str, _Owner] = OrderedDict()
        self._numbers = count(1)
        self._floor: dict[LocalWorkload, float] = {}
        self._running: set[Turn] = set()
        self._balance = 0.0
        self._last_workload: LocalWorkload | None = None

    def reserve(self, turn: Turn) -> int:
        self._running.add(turn)
        if turn.owner not in self._owners:
            self._owners[turn.owner] = _Owner(next(self._numbers))
        self._owners.move_to_end(turn.owner)
        return self._owners[turn.owner].number

    def finish(self, turn: Turn, now: float, *, idle: bool) -> None:
        self._running.remove(turn)
        if idle:
            self._owners.clear()
            self._floor.clear()
            self._balance = 0.0
            self._last_workload = None
            return
        if turn.started is not None:
            kind = turn.workload
            self._last_workload = kind
            owner = self._owners[turn.owner]
            owner.last_finish[kind] = now
            elapsed = turn.elapsed(now)
            owner.seconds[kind] = self._service(turn) + elapsed
            delta = self._credit(turn, now)
            if turn.contested:
                self._balance += delta
            elif delta > 0 and self._balance < 0:
                self._balance = min(0.0, self._balance + delta)
            elif delta < 0 and self._balance > 0:
                self._balance = max(0.0, self._balance + delta)
        # Bound dormant history even on a perpetually busy server.
        if len(self._owners) > _MAX_HISTORY:
            active = {current.owner for current in self._running}
            for owner in self._owners:
                if owner not in active:
                    self._owners.pop(owner)
                    break

    def _service(self, turn: Turn) -> float:
        floor = self._floor.get(turn.workload, 0.0)
        owner = self._owners.get(turn.owner)
        return max(floor, owner.seconds.get(turn.workload, floor)) if owner else floor

    def _credit(self, turn: Turn, now: float) -> float:
        weight = self.share if turn.workload == "interactive" else self.share - 1
        return turn.elapsed(now) * weight

    def choose[T: Turn](
        self, ready: list[T], now: float, last: dict[str, str], warm_model: str | None,
    ) -> T:
        """ready contains one FIFO head per (owner, workload), in rotation order."""
        chats = [turn for turn in ready if turn.workload == "interactive"]
        agents = [turn for turn in ready if turn.workload == "background"]
        reason: Reason
        if not chats or not agents:
            candidates, reason = chats or agents, "alone"
        else:
            balance = self._balance + sum(self._credit(t, now) for t in self._running if t.contested)
            overdue = [t for t in agents if now - t.enqueued_at >= self.aging]
            if balance > 1e-9:
                candidates, reason = agents, "share"
            elif (overdue and self._last_workload != "background"
                  and balance >= -self.share * self.aging):
                # An overdue turn can borrow up to one aging interval of
                # chat credit. An old backlog cannot override the share forever.
                candidates, reason = overdue, "aging"
            else:
                candidates, reason = chats, "chat"

        kind = candidates[0].workload
        # A returning owner keeps any excess service. New owners join at
        # the least-served ready owner's time, without banking past idleness.
        service = {t.owner: self._service(t) for t in (agents if kind == "background" else chats)}
        active = set()
        for turn in self._running:
            if turn.workload == kind:
                active.add(turn.owner)
                service.setdefault(turn.owner, self._service(turn))
        self._floor[kind] = min(service.values())
        for turn in self._running:
            if turn.workload == kind:
                service[turn.owner] += turn.elapsed(now)
        # A stream of new owners must not permanently exclude a previous
        # heavy user. Waiting credit starts over each time that owner runs,
        # regardless of how many requests it queued.
        for turn in candidates:
            owner = self._owners.get(turn.owner)
            since = turn.enqueued_at
            if owner:
                since = max(since, owner.last_finish.get(kind, since))
            service[turn.owner] -= max(0.0, now - since - self.aging)
        least = min(service[t.owner] for t in candidates)
        # Ignore sub-millisecond scheduling noise. Among equals rotate
        # owners first. Locality is only a hint and never jumps an old turn.
        tied = [t for t in candidates if service[t.owner] <= least + 0.001]
        tied = [t for t in tied if t.owner not in active] or tied
        tied = [t for t in tied if t.owner != last.get(kind)] or tied
        overdue = [t for t in tied if now - t.enqueued_at >= self.aging]
        chosen = min(overdue, key=lambda t: t.enqueued_at) if overdue else next(
            (t for t in tied if t.model == warm_model), tied[0]
        )
        chosen.reason = reason
        return chosen
