"""Validate both algorithm benchmarks against handwritten solutions and realistic defects."""

from pathlib import Path

import pytest

_ESCAPE = """from collections import deque

def escape(rows):
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError
    cells = {(y, x): ch for y, row in enumerate(rows) for x, ch in enumerate(row)}
    if set(cells.values()) - set('SG#.abAB'):
        raise ValueError
    start, = [p for p, ch in cells.items() if ch == 'S']
    goal, = [p for p, ch in cells.items() if ch == 'G']
    chips = {p: 1 << i for i, p in enumerate(p for p, ch in cells.items() if ch in 'ab')}
    initial = (start, 0, 0, 0)
    seen = {initial}
    todo = deque([(initial, '')])
    while todo:
        ((y, x), picked, a, b), path = todo.popleft()
        for move, pos in [('D',(y+1,x)), ('L',(y,x-1)), ('R',(y,x+1)), ('U',(y-1,x))]:
            if pos == goal:
                return path + move
            ch = cells.get(pos, '#')
            if ch == '#' or (ch == 'A' and not a) or (ch == 'B' and not b):
                continue
            bit = chips.get(pos, 0)
            fresh = not (bit & picked)
            state = (pos, picked | bit, a + (fresh and ch == 'a') - (ch == 'A'),
                     b + (fresh and ch == 'b') - (ch == 'B'))
            if state not in seen:
                seen.add(state)
                todo.append((state, path + move))
"""

_SCHEDULE = """from graphlib import TopologicalSorter
from heapq import heapify, heappop, heappush

def schedule(jobs, workers):
    if workers < 1:
        raise ValueError
    deps = {job:set(req) for job, (_, req) in jobs.items()}
    downstream = {job:[] for job in jobs}
    for job in deps:
        for dep in deps[job]:
            if dep not in jobs:
                raise ValueError
            downstream[dep].append(job)
    rank = {}
    for job in reversed(list(TopologicalSorter(deps).static_order())):
        rank[job] = jobs[job][0] + max((rank[j] for j in downstream[job]), default=0)
    ready = [(-rank[j], j) for j in deps if not deps[j]]
    heapify(ready)
    free = list(range(workers))
    running, launches, now = [], [], 0
    while ready or running:
        while free and ready:
            w = heappop(free)
            _, job = heappop(ready)
            end = now + jobs[job][0]
            launches.append((job, w, now, end))
            heappush(running, (end, w, job))
        now = running[0][0]
        while running and running[0][0] == now:
            _, w, job = heappop(running)
            heappush(free, w)
            for nxt in downstream[job]:
                deps[nxt].remove(job)
                if not deps[nxt]:
                    heappush(ready, (-rank[nxt], nxt))
    return launches
"""


@pytest.mark.parametrize(("name", "source", "defect", "groups"), [
    ("escape.py", _ESCAPE, (" - (ch == 'A')", ""), {"consumables", "large-maps", "exhaustive-routes"}),
    ("scheduler.py", _SCHEDULE, ("rank[j] for j in downstream[job]", "0 for j in downstream[job]"),
     {"priorities-and-ties", "tick-simulation"}),
    ("scheduler.py", _SCHEDULE, ("while running and", "if running and"), {"tick-simulation"}),
])
def test_algorithm_checks(monkeypatch, name, source, defect, groups):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "evals"))
    from cases.coding_algorithms import CASES
    from eval_coding import run_checks

    case, = [item for item in CASES if item["files"] == [name]]
    expected = {check: "" for check in case["checks"]}
    assert run_checks(case, {name: source}) == expected
    broken = source.replace(*defect)
    observed = run_checks(case, {name: broken})
    assert groups <= {key for key, problem in observed.items() if "AssertionError" in problem}
