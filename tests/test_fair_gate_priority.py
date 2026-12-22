"""Foreground admission and aging use controlled task events and a fake clock."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from audrey.metrics import (
    gpu_background_block_seconds,
    gpu_background_wait_seconds,
    gpu_contested_streak_max,
    gpu_gate_wait_seconds,
    gpu_slot_seconds,
    gpu_slot_turns,
    local_admission_wait_seconds,
)
from audrey.pipeline.fair_gate import FairLocalGate
from audrey.scheduling import local_workload


@pytest.fixture
def clock(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(
        "audrey.pipeline.fair_gate.time",
        SimpleNamespace(monotonic=lambda: now[0], perf_counter=time.perf_counter),
    )
    return now


async def _enqueue(
    gate, log, label, *, user="alice", workload="interactive", entered=None, release=None,
    model="local-model", clock=None, duration=0,
):
    queued = asyncio.Event()

    async def run():
        with local_workload(workload):
            queued.set()
            async with gate.acquire(model, location="local", user_id=user):
                log.append(label)
                if entered:
                    entered.set()
                if release:
                    await release.wait()
                if clock is not None:
                    clock[0] += duration

    task = asyncio.create_task(run())
    # Setting the event does not suspend run(): it continues until it is
    # parked inside the gate before this caller resumes.
    await queued.wait()
    return task


@pytest.mark.parametrize("foreground_owner", ["alice", "bob"])
async def test_interactive_passes_unaged_background_even_for_the_same_owner(clock, foreground_owner):
    gate = FairLocalGate()
    log = []
    async with gate.acquire("active", location="local", user_id="alice"):
        background = await _enqueue(gate, log, "agent", workload="background")
        foreground = await _enqueue(gate, log, "chat", user=foreground_owner)
        assert gate.pressure_snapshot() == {
            "capacity": 1, "in_use": 1, "waiting": 2, "waiting_users": len({"alice", foreground_owner}),
            "waiting_interactive": 1, "waiting_background": 1, "aged_background": 0,
        }
        assert log == []
    await asyncio.gather(background, foreground)
    assert log == ["chat", "agent"]
    assert gate._available == 1


async def test_round_robin_foreground_users_and_fifo_within_workload(clock):
    gate = FairLocalGate()
    log = []
    async with gate.acquire("active", location="local", user_id="alice"):
        tasks = [await _enqueue(gate, log, "agent", workload="background")]
        for user, label in [("alice", "a1"), ("alice", "a2"), ("bob", "b1"), ("bob", "b2")]:
            tasks.append(await _enqueue(gate, log, label, user=user))
    await asyncio.gather(*tasks)
    assert log == ["b1", "a1", "b2", "a2", "agent"]


async def test_round_robin_background_users_when_no_interactive_waits(clock):
    gate = FairLocalGate()
    log = []
    with local_workload("background"):
        async with gate.acquire("active", location="local", user_id="alice"):
            tasks = []
            for user, label in [("alice", "a1"), ("alice", "a2"), ("bob", "b1"), ("bob", "b2")]:
                tasks.append(await _enqueue(gate, log, label, user=user, workload="background"))
    await asyncio.gather(*tasks)
    assert log == ["b1", "a1", "b2", "a2"]


@pytest.mark.parametrize("age, first", [(29.99, "chat"), (30.0, "agent")])
async def test_aging_prevents_starvation_under_same_owner_chat_load(clock, age, first):
    gate = FairLocalGate(background_aging_seconds=30)
    log = []
    # The active chat started before there was contention, so it cannot
    # earn the agent a weighted turn before the aging threshold.
    async with gate.acquire("active", location="local", user_id="alice"):
        agent = await _enqueue(gate, log, "agent", workload="background")
        chat = await _enqueue(gate, log, "chat")
        clock[0] = age
        assert gate.pressure_snapshot()["aged_background"] == int(age >= 30)
        assert not log  # running generation was never preempted
    await asyncio.gather(agent, chat)
    assert log[0] == first


async def test_aged_background_shares_user_round_robin_with_interactive(clock):
    gate = FairLocalGate(background_aging_seconds=30)
    log = []
    async with gate.acquire("active", location="local", user_id="alice"):
        tasks = [
            await _enqueue(gate, log, "a-chat"),
            await _enqueue(gate, log, "b-agent", user="bob", workload="background"),
            await _enqueue(gate, log, "a-chat2"),
        ]
        clock[0] = 30
    await asyncio.gather(*tasks)
    assert log == ["b-agent", "a-chat", "a-chat2"]


async def test_zero_aging_makes_older_same_user_background_eligible_immediately(clock):
    gate = FairLocalGate(background_aging_seconds=0)
    log = []
    async with gate.acquire("active", location="local", user_id="alice"):
        background = await _enqueue(gate, log, "agent", workload="background")
        foreground = await _enqueue(gate, log, "chat")
    await asyncio.gather(background, foreground)
    assert log == ["agent", "chat"]


@pytest.mark.parametrize("cancelled_workload", ["interactive", "background"])
async def test_cancelled_interior_waiter_is_not_selected(clock, cancelled_workload):
    gate = FairLocalGate()
    log = []
    async with gate.acquire("active", location="local", user_id="alice"):
        background = await _enqueue(gate, log, "agent", workload="background")
        cancelled = await _enqueue(gate, log, "cancelled", workload=cancelled_workload)
        foreground = await _enqueue(gate, log, "chat")
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
    await asyncio.gather(background, foreground)
    assert log == ["chat", "agent"]
    assert gate._available == 1
    assert gate.snapshot() == {}


async def test_cancel_promoted_background_after_grant_passes_slot_to_foreground(clock, monkeypatch):
    gate = FairLocalGate()
    log = []
    paused = asyncio.Event()
    hook_calls = 0

    async def pause_first_grantee():
        nonlocal hook_calls
        hook_calls += 1
        if hook_calls == 1:
            paused.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(gate, "_after_waiter_granted", pause_first_grantee)
    async with gate.acquire("active", location="local", user_id="alice"):
        background = await _enqueue(gate, log, "cancelled", user="bob", workload="background")
        foreground = await _enqueue(gate, log, "chat", user="carol")
        clock[0] = 30
    await paused.wait()
    background.cancel()
    with pytest.raises(asyncio.CancelledError):
        await background
    await foreground
    assert log == ["chat"]
    assert gate._available == 1
    assert gate.snapshot() == {}


async def test_priority_preserves_two_active_slots_and_cloud_bypass(clock):
    gate = FairLocalGate(concurrency=2)
    log = []
    foreground_entered = asyncio.Event()
    foreground_release = asyncio.Event()
    with local_workload("background"):
        async with gate.acquire("active1", location="local", user_id="alice"):
            async with gate.acquire("active2", location="local", user_id="bob"):
                background = await _enqueue(gate, log, "agent", workload="background")
                foreground = await _enqueue(
                    gate, log, "chat", entered=foreground_entered, release=foreground_release,
                )
                async with gate.acquire("cloud", location="cloud", user_id="carol"):
                    assert gate.pressure_snapshot()["in_use"] == 2
                    assert gate.pressure_snapshot()["waiting"] == 2
            await foreground_entered.wait()
            assert log == ["chat"]
            assert gate.pressure_snapshot()["in_use"] == 2
            assert gate.pressure_snapshot()["waiting_background"] == 1
            foreground_release.set()
        await asyncio.gather(background, foreground)
    assert log == ["chat", "agent"]
    assert gate._available == 2


@pytest.mark.parametrize("aging", [-1, float("inf"), float("nan")])
async def test_invalid_aging_is_rejected(aging):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        FairLocalGate(background_aging_seconds=aging)


async def test_release_between_admission_and_wait_cannot_strand_a_generation():
    gate = FairLocalGate()
    paused = asyncio.Event()
    resume = asyncio.Event()

    class PauseAfterAdmissionLock:
        """Force the holder to release just after the contender's admission check."""

        def __init__(self):
            self.lock = asyncio.Lock()
            self.did_pause = False

        async def __aenter__(self):
            await self.lock.acquire()

        async def __aexit__(self, *_args):
            self.lock.release()
            if asyncio.current_task().get_name() == "contender" and not self.did_pause:
                self.did_pause = True
                paused.set()
                await resume.wait()

    gate._lock = PauseAfterAdmissionLock()
    entered = []

    async def contend():
        async with gate.acquire("next", location="local", user_id="bob"):
            entered.append("next")

    async with gate.acquire("active", location="local", user_id="alice"):
        contender = asyncio.create_task(contend(), name="contender")
        await paused.wait()
        # The original split fast/slow-path code had not enqueued yet at
        # this point; the release would miss it and leave a free slot.
        assert gate.snapshot() == {"bob": 1}
    assert gate._available == 0
    resume.set()
    await contender
    assert entered == ["next"]
    assert gate._available == 1


@pytest.mark.parametrize("stage", ["gpu", "cpu_embeddings"])
async def test_local_wait_observes_workload_and_preserves_gpu_histogram(stage):
    def observations(histogram):
        return next(
            sample.value for metric in histogram.collect() for sample in metric.samples
            if sample.name.endswith("_count")
        )

    labeled = local_admission_wait_seconds.labels(stage=stage, workload="background")
    legacy_before = observations(gpu_gate_wait_seconds)
    workload_before = observations(labeled)
    gate = FairLocalGate(stage=stage)
    with local_workload("background"):
        async with gate.acquire("local", location="local", user_id="alice"):
            pass
        async with gate.acquire("cloud", location="cloud", user_id="alice"):
            pass
    assert observations(gpu_gate_wait_seconds) == legacy_before + (stage == "gpu")
    assert observations(labeled) == workload_before + 1


@pytest.mark.parametrize("share, chats_per_agent", [(0.2, 8), (0.5, 2)])
async def test_mixed_backlog_targets_seconds_instead_of_call_counts(clock, share, chats_per_agent):
    gate = FairLocalGate(background_gpu_share=share, background_aging_seconds=300)
    log = []
    async with gate.acquire("running", location="local", user_id="other"):
        agents = [await _enqueue(gate, log, "agent", workload="background", user="a",
                                 clock=clock, duration=2) for _ in range(5)]
        chats = [await _enqueue(gate, log, "chat", user="b", clock=clock, duration=1)
                 for _ in range(4 * chats_per_agent + 1)]
    await asyncio.gather(*agents, *chats)
    # The first contested grant favors chat. A 2s agent turn needs eight
    # 1s chat turns to balance at 20%, or two at 50%.
    assert log[:2] == ["chat", "agent"]
    assert [i for i, label in enumerate(log) if label == "agent"] == [
        1 + i * (chats_per_agent + 1) for i in range(5)
    ]


async def test_old_backlog_cannot_permanently_override_interactive_share(clock):
    gate = FairLocalGate(background_aging_seconds=2)
    log = []
    async with gate.acquire("running", location="local", user_id="other"):
        tasks = [
            await _enqueue(gate, log, kind, workload=kind, user=kind, clock=clock, duration=1)
            for kind in ("background", "interactive") for _ in range(50)
        ]
        clock[0] = 5
    await asyncio.gather(*tasks)
    assert log[:2] == ["background", "interactive"]
    assert 9 <= log[:50].count("background") <= 11


@pytest.mark.parametrize("workload", ["interactive", "background"])
async def test_one_owners_many_jobs_share_service_and_keep_fifo(clock, workload):
    gate = FairLocalGate()
    log = []
    async with gate.acquire("running", location="local", user_id="other"):
        jobs = [
            await _enqueue(gate, log, f"{user}{i}", user=user, workload=workload, clock=clock, duration=cost)
            for user, cost in [("a", 4), ("b", 1)] for i in range(6)
        ]
    await asyncio.gather(*jobs)
    assert log[:6] == ["a0", "b0", "b1", "b2", "b3", "a1"]
    for user in ("a", "b"):
        assert [job for job in log if job.startswith(user)] == [f"{user}{i}" for i in range(6)]
    assert gate.pressure_snapshot()["in_use"] == 0


async def test_waiting_owner_gets_a_turn_even_with_continuous_new_arrivals(clock):
    gate = FairLocalGate(background_aging_seconds=2)
    log = []
    entered, release = asyncio.Event(), asyncio.Event()
    async with gate.acquire("running", location="local", user_id="a"):
        clock[0] = 3
        tasks = [await _enqueue(gate, log, "returning", user="a")]
        tasks.append(await _enqueue(gate, log, "job0", user="other0", entered=entered, release=release))
    # Each fresh owner arrives just before the current owner's call ends.
    async with asyncio.timeout(2):
        for i in range(1, 10):
            await entered.wait()
            clock[0] += 1
            previous, entered, release = release, asyncio.Event(), asyncio.Event()
            tasks.append(await _enqueue(gate, log, f"job{i}", user=f"other{i}", entered=entered, release=release))
            previous.set()
    release.set()
    await asyncio.gather(*tasks)
    assert log.index("returning") == 5


@pytest.mark.parametrize("age, first", [(0, "warm"), (30, "older")])
async def test_model_locality_breaks_ties_without_jumping_old_work(clock, age, first):
    gate = FairLocalGate()
    log = []
    async with gate.acquire("qwen", location="local", user_id="other"):
        older = await _enqueue(gate, log, "older", model="different", user="a")
        clock[0] = age
        warm = await _enqueue(gate, log, "warm", model="qwen", user="b")
    await asyncio.gather(older, warm)
    assert log[0] == first


async def test_idle_resets_debt_and_cpu_gate_stays_independent(clock):
    gate = FairLocalGate()
    cpu = FairLocalGate(stage="cpu_embeddings")
    log = []
    async with gate.acquire("running", location="local", user_id="holder"):
        tasks = [
            await _enqueue(gate, log, "agent", workload="background", clock=clock, duration=1),
            await _enqueue(gate, log, "chat", clock=clock, duration=20),
        ]
        async with cpu.acquire("embed", location="local"):
            log.append("cpu")
    await asyncio.gather(*tasks)
    assert log == ["cpu", "chat", "agent"]
    async with gate.acquire("running", location="local", user_id="holder"):
        tasks = [await _enqueue(gate, log, "agent2", workload="background"),
                 await _enqueue(gate, log, "chat2")]
    await asyncio.gather(*tasks)
    assert log[-2:] == ["chat2", "agent2"]


async def test_gpu_occupancy_counts_running_time_only_and_keeps_owners_private(clock, caplog):
    gate = FairLocalGate()
    log = []
    caplog.set_level("INFO", logger="audrey.pipeline.fair_gate")
    counter = gpu_slot_seconds.labels(workload="interactive", reason="chat")
    turns = gpu_slot_turns.labels(workload="interactive", reason="chat")
    before = counter._value.get()
    turns_before = turns._value.get()
    async with gate.acquire("private-model", location="local", user_id="sensitive-holder"):
        agent = await _enqueue(gate, log, "a", workload="background", user="sensitive-agent")
        chat = await _enqueue(gate, log, "b", user="sensitive-chat", clock=clock, duration=7)
        clock[0] = 12
    await asyncio.gather(agent, chat)
    assert counter._value.get() == before + 7
    assert turns._value.get() == turns_before + 1
    assert "workload=interactive reason=chat wait_s=12.000" in caplog.text
    assert "sensitive" not in caplog.text and "private-model" not in caplog.text
    for metric in (gpu_slot_seconds, gpu_slot_turns):
        assert all(set(s.labels) == {"workload", "reason"} for m in metric.collect() for s in m.samples)


async def test_longest_streak_excludes_uncontested_releases_and_separate_bursts(clock, monkeypatch):
    gate = FairLocalGate()
    log, peaks = [], []
    monkeypatch.setattr(gpu_contested_streak_max, "set", peaks.append)
    for count in (2, 1, 3):
        async with gate.acquire("running", location="local"):
            pending = [await _enqueue(gate, log, "agent", workload="background")]
            pending.extend([await _enqueue(gate, log, "chat") for _ in range(count)])
        # With no elapsed time there is no background credit. All the chats
        # are contested starts and the final agent runs alone.
        await asyncio.gather(*pending)
        assert log[-1] == "agent"
    assert peaks == [1, 2, 3]


async def test_chat_block_ends_at_first_release_even_when_other_chats_go_first(clock, monkeypatch):
    gate = FairLocalGate()
    log, samples = [], []
    monkeypatch.setattr(gpu_background_block_seconds, "observe", samples.append)
    with local_workload("background"):
        async with gate.acquire("agent", location="local"):
            first = await _enqueue(gate, log, "first", clock=clock, duration=15)
            clock[0] = 4
            second = await _enqueue(gate, log, "second")
            clock[0] = 10
    await asyncio.gather(first, second)
    assert log == ["first", "second"]
    assert clock[0] == 25
    assert samples == [10, 6]


async def test_aged_agent_running_after_chat_arrival_counts_for_each_waiting_call(clock, monkeypatch):
    gate = FairLocalGate()
    log, initial, total = [], [], []
    monkeypatch.setattr(gpu_background_block_seconds, "observe", initial.append)
    monkeypatch.setattr(gpu_background_wait_seconds, "observe", total.append)
    async with gate.acquire("running", location="local"):
        agent = await _enqueue(gate, log, "agent", workload="background", clock=clock, duration=267)
        clock[0] = 29
        first = await _enqueue(gate, log, "first", clock=clock, duration=15)
        second = await _enqueue(gate, log, "second")
        clock[0] = 30
    await asyncio.gather(agent, first, second)
    assert log == ["agent", "first", "second"]
    assert initial == []
    assert total == [267, 267]


async def test_background_wait_includes_initial_delay_and_later_grants_once(clock, monkeypatch):
    gate = FairLocalGate()
    log, initial, total = [], [], []
    monkeypatch.setattr(gpu_background_block_seconds, "observe", initial.append)
    monkeypatch.setattr(gpu_background_wait_seconds, "observe", total.append)
    with local_workload("background"):
        async with gate.acquire("running", location="local"):
            first = await _enqueue(gate, log, "first", clock=clock, duration=3)
            clock[0] = 2
            second = await _enqueue(gate, log, "second")
            agent = await _enqueue(gate, log, "agent", workload="background", clock=clock, duration=5)
            clock[0] = 10
    await asyncio.gather(first, second, agent)
    assert log == ["first", "agent", "second"]
    assert initial == [10, 8]
    assert total == [10, 13]


async def test_chat_block_requires_all_gpu_slots_running_background(clock, monkeypatch):
    gate = FairLocalGate(concurrency=2)
    log, samples, total = [], [], []
    monkeypatch.setattr(gpu_background_block_seconds, "observe", samples.append)
    monkeypatch.setattr(gpu_background_wait_seconds, "observe", total.append)
    with local_workload("background"):
        async with gate.acquire("agent", location="local"):
            with local_workload("interactive"):
                async with gate.acquire("chat", location="local"):
                    mixed = await _enqueue(gate, log, "mixed")
                    clock[0] = 3
            await mixed
            async with gate.acquire("agent2", location="local"):
                blocked = await _enqueue(gate, log, "blocked")
                clock[0] = 10
            await blocked
            clock[0] = 20
    assert log == ["mixed", "blocked"]
    assert samples == [7]
    assert total == [7]


async def test_cancelled_grant_and_cpu_work_count_no_gpu_turn_or_block(clock, monkeypatch):
    gate = FairLocalGate()
    log, samples = [], []
    monkeypatch.setattr(gpu_background_block_seconds, "observe", samples.append)
    monkeypatch.setattr(gpu_background_wait_seconds, "observe", samples.append)
    turns = gpu_slot_turns.labels(workload="interactive", reason="alone")
    before = turns._value.get()
    granted = asyncio.Event()

    async def pause_grant():
        granted.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(gate, "_after_waiter_granted", pause_grant)
    with local_workload("background"):
        async with gate.acquire("agent", location="local"):
            cancelled = await _enqueue(gate, log, "cancelled")
            clock[0] = 11
        await granted.wait()
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        cpu = FairLocalGate(stage="cpu_embeddings")
        async with cpu.acquire("embed", location="local"):
            task = await _enqueue(cpu, log, "cpu")
            clock[0] = 17
        await task
    assert log == ["cpu"]
    assert samples == []
    assert turns._value.get() == before
