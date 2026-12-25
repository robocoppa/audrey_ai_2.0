"""Stateful pathfinding and scheduling with independent small-instance oracles."""

CASES = [
    {
        "name": "code-chip-maze",
        "files": ["escape.py"],
        "prompt": """Implement escape(rows) in escape.py. Find a shortest route through a chip factory.
rows is a list of strings. A valid map is a nonempty rectangle of positive width,
with exactly one start S, one goal G and no symbols besides SG#.abAB.
Raise ValueError for any malformed map. There are at most 6,400 cells and six
lowercase chips total. Leave the input untouched.

Start empty-handed. Each move goes one cell down, left, right or up, staying
inside the map. # is a wall, . and S are floor. Stepping on a or b automatically
picks up that chip. Each chip cell becomes floor permanently. You may carry
multiple chips of the same color. Every entry into A or B requires and spends
one matching chip, even on a return trip through the same scanner.

Return the shortest move string ending at G, breaking ties lexicographically
with D < L < R < U. Return None if G is unreachable.""",
        "checks": {
            "consumables": """from escape import escape

rows = ["S.AG", "#a##"]
assert escape(rows) == "RDURR", "revisit the junction carrying a chip"
assert rows == ["S.AG", "#a##"]
assert escape(["SabBAG"]) == "RRRRR"
assert escape(["SaaAAG"]) == "RRRRR"
assert escape(["Sa.AAG"]) is None, "one chip cannot pay for two scanners"
assert escape(["b.AaS.BG"]) is None, "the scanner must charge again on return"
assert escape(["b.AaaS.BG"]) == "LLLLLRRRRRRRR"
""",
            "ties-and-validation": """from escape import escape

assert escape(["S...", ".##.", "...G"]) == "DDRRR"
assert escape([".G.", ".#.", ".S."]) == "LUUR"
assert escape(["S#G"]) is None
for bad in ([], [""], ["SG", "."], ["S."], ["G."], ["SSG"], ["GSG"], ["SG?"]):
    try:
        escape(bad)
    except ValueError:
        continue
    raise AssertionError(bad)
""",
            "exhaustive-routes": """from random import Random
from escape import escape

def oracle(board):
    # Enumerate simple paths in the expanded state space, editing the tiny map
    # directly. Any route repeating an identical state has a shorter alternative.
    best = None
    active = set()
    def visit(grid, pos, bag, path):
        nonlocal best
        state = grid, pos, bag
        if grid[pos] == 'G':
            best = min(best or (len(path), path), (len(path), path))
            return
        if state in active or (best and len(path) >= best[0]):
            return
        active.add(state)
        r, c = divmod(pos, 3)
        for move, y, x in [('U',r-1,c), ('R',r,c+1), ('L',r,c-1), ('D',r+1,c)]:
            if not (0 <= y < 3 and 0 <= x < 3):
                continue
            i = y*3+x
            ch = grid[i]
            if ch == '#' or (ch in 'AB' and ch.lower() not in bag):
                continue
            if ch in 'ab':
                visit(grid[:i]+'.'+grid[i+1:], i, ''.join(sorted(bag+ch)), path+move)
            else:
                visit(grid, i, bag.replace(ch.lower(), '', 1), path+move)
        active.remove(state)
    visit(board, board.index('S'), '', '')
    return best[1] if best else None

rng = Random(459)
for trial in range(120):
    cells = ['S'] + rng.choices('...#abAB', k=7) + ['G']
    if trial % 2:
        rng.shuffle(cells)
    if cells.count('a') + cells.count('b') > 6:
        continue
    board = ''.join(cells)
    rows = [board[:3], board[3:6], board[6:]]
    expected = oracle(board)
    assert escape(rows) == expected, (board, expected)
""",
            "large-maps": """from escape import escape

assert escape(["S" + "."*1598 + "G"]) == "R"*1599
rows = ["S" + "."*79] + ["."*80]*78 + ["."*79 + "G"]
assert escape(rows) == "D"*79 + "R"*79
rows[-2:] = ["."*78 + "##", "a" + "."*76 + "AAG"]
assert escape(rows) is None
""",
        },
        "rubric": [
            "Represents both chip inventory and the identities of collected chips in search state.",
            "Finds the shortest route and resolves equal lengths correctly without enumerating all paths.",
            "Validates the whole map before searching and handles deep and unreachable maps efficiently.",
        ],
    },
    {
        "name": "code-build-schedule",
        "files": ["scheduler.py"],
        "prompt": """Implement schedule(jobs, workers) in scheduler.py for a parallel build system.
jobs is a dictionary mapping each job name (string) to (duration, prerequisites).
Durations are positive integer ticks. The prerequisite list names jobs that
must finish before this job starts. Repeated names in a list count once.
workers is an integer. Raise ValueError for workers below 1, missing dependencies
or any cycle, even in a disconnected component. Do not mutate jobs.

Define a job's priority as its own duration plus the largest priority of any
job directly depending on it (add zero if none). This is a static critical
path estimate ignoring worker limits. At time zero and each completion time,
first process ALL finishes at that time. Fill free workers in increasing worker
ID order (0-based), choosing the highest priority ready job each time.
Break ties by lexicographically smallest job name. Never interrupt a running job.

Return a list of (job_name, worker_id, start_tick, finish_tick) tuples in start
order, then worker ID order. Handle up to 4,000 jobs and 20,000 dependency edges,
including long chains and many independent jobs.""",
        "checks": {
            "priorities-and-ties": """from copy import deepcopy
from scheduler import schedule

jobs = {'a': (4, []), 'z': (2, []), 'c': (3, ['z']), 'e': (2, ['z']),
        'f': (1, ['c', 'e', 'z', 'e'])}
before = deepcopy(jobs)
assert schedule(jobs, 2) == [('z',0,0,2), ('a',1,0,4), ('c',0,2,5), ('e',1,4,6), ('f',0,6,7)]
assert jobs == before
assert schedule({'z': (4, []), 'a': (1, []), 'd': (3, ['a'])}, 1) == [
    ('a',0,0,1), ('z',0,1,5), ('d',0,5,8)]
""",
            "invalid-graphs": """from scheduler import schedule

assert schedule({}, 1) == []
for jobs, n in [({}, 0), ({'a': (1, [])}, -1), ({'a': (2, ['x'])}, 1),
                ({'r': (2, ['r'])}, 1),
                ({'a': (1, []), 'b': (1, ['c']), 'c': (1, ['b'])}, 2)]:
    try:
        schedule(jobs, n)
    except ValueError:
        continue
    raise AssertionError((jobs, n))
""",
            "tick-simulation": """from random import Random
from scheduler import schedule

def oracle(jobs, workers):
    # Brute force every downstream path. Advance one tick at a time.
    def rank(job):
        return jobs[job][0] + max((rank(j) for j in jobs if job in jobs[j][1]), default=0)
    todo = sorted(jobs, key=lambda job: (-rank(job), job))
    events = []
    for t in range(sum(cost for cost, _ in jobs.values())):
        done = {j for j, w, start, end in events if end <= t}
        busy = {w for j, w, start, end in events if end > t}
        for w in range(workers):
            if w in busy:
                continue
            for j in todo:
                if done.issuperset(jobs[j][1]):
                    events.append((j, w, t, t + jobs[j][0]))
                    todo.remove(j)
                    break
    return events

rng = Random(119)
for _ in range(120):
    names = rng.sample('abcdefgh', 8)
    jobs = {j: (rng.randint(1, 4), [p for p in names[:i] if rng.random() < 0.3])
            for i, j in enumerate(names)}
    workers = rng.randint(1, 4)
    assert schedule(jobs, workers) == oracle(jobs, workers), (jobs, workers)
""",
            "deep-and-wide": """from scheduler import schedule

names = [f'job-{i:04}' for i in range(4000)]
chain = {j: (1, names[i+1:i+2]) for i,j in enumerate(names)}
assert schedule(chain, 4) == [(j,0,i,i+1) for i,j in enumerate(reversed(names))]
wide = {j: (3, []) for j in reversed(names)}
assert schedule(wide, 8) == [(j,i%8,3*(i//8),3*(i//8+1)) for i,j in enumerate(names)]
""",
        },
        "rubric": [
            "Validates the full graph and computes priorities from the longest downstream chain.",
            "Batches simultaneous finishes and follows both job and worker tie rules.",
            "Advances by events and handles long chains and broad queues without repeated graph scans.",
        ],
    },
]
