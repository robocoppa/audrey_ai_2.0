# Qwen 4 · Advanced local Python

Each fresh submission gets four independent groups of hidden Python checks. Consistency requires two or more attempts with every attempt passing. A dash means there were no repeated tasks. Missing, ambiguous or incomplete replies earn zero groups. Unfenced multi-file replies need a filename comment for every file. These are direct model responses with no agent tools or test feedback.

| Model | Full passes | Consistent tasks | Groups passed | Untested replies | Worst request |
|---|---:|---:|---:|---:|---:|
| qwen4:latest | 8/12 | — | 38/48 | 1 | 270.07s |

## Original and new challenges

Seconds per pass divides all measured request time in each set by its full passes. It includes failed attempts and excludes warm-ups and offline checks.

| Model | Set | Full passes | Groups passed | Total seconds | Seconds per pass |
|---|---|---:|---:|---:|---:|
| qwen4:latest | Original | 4/8 | 22/32 | 1370.7 | 342.7 |
| qwen4:latest | New | 4/4 | 16/16 | 369.1 | 92.3 |

## Local memory after warm-up

Ollama reports one snapshot per local model. Load times include warm calls during single-request cases.

| Model | Resident GiB | GPU GiB | Context tokens | Load p50 / p95 (s) |
|---|---:|---:|---:|---:|
| `qwen4:latest` | 21.05 | 21.05 | 32768 | 0.00 / 0.00 (n=12) |

# Single-request performance

Every model received the same text cases and used its Ollama defaults. Requests ran sequentially in model order. Each model's first request is shown separately.

| Model | Location by tag | Cases passed / measured | Completed streams | Stream errors | Truncated answers | Python cases passed / checked | Ollama tag digest |
|---|---|---:|---:|---:|---:|---:|---|
| `qwen4:latest` | Local | 8/12 | 12 | 0 | 1 | 8/11 | `2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd` |

## Measured requests

Cells show p50 (median), nearest-rank p95 and sample count. Latencies use completed streams. First visible text may arrive after a reasoning delay. End-to-end wall time includes the provider and network on cloud calls. Stream errors are counted in the results above.

Native rates use matching positive token counts and Ollama durations. Generation counts can include reasoning tokens. A cell with n=0 had no usable samples.

| Model | First visible text (s) | Total (s) | Prompt (tokens/s) | Generation (tokens/s) |
|---|---:|---:|---:|---:|
| `qwen4:latest` | 85.14 / 243.82 (n=11) | 115.43 / 270.07 (n=12) | 1923.68 / 2380.23 (n=12) | 131.57 / 142.55 (n=12) |

## First request per model

The warm-up is excluded from measured timings and quality scores. Ollama can start with the model already loaded and can evict it during the run. The reported load times reflect these specific first requests.

| Model | Outcome | First visible text (s) | Total (s) | Reported load (s) |
|---|---|---:|---:|---:|
| `qwen4:latest` | Completed | 29.81 | 29.81 | 28.48 |

The case matrix includes stream failures and their observed durations. The paired answers show the evidence and writing that the automated checks only partly assess.

## Case × model matrix

| case | `qwen4:latest` |
|---|---|
| code-chip-maze | ✅ 205s |
| code-build-schedule | ✅ 89s |
| code-stream-log | ❌ 253s |
| code-regression-tests | ❌ 105s |
| code-batch-fetch | ❌ 239s |
| code-profile-merge | ❌ 270s |
| code-reservation-ledger | ✅ 84s |
| code-priority-timeline | ✅ 126s |
| code-stock-import | ✅ 125s |
| code-cache-tests | ✅ 83s |
| code-wire-resync | ✅ 88s |
| code-reversible-circuit | ✅ 73s |

## Per-model summary

| model | pass | flaky | mean ttft | mean total | mean answer chars |
|---|---|---|---|---|---|
| `qwen4:latest` | 8/12 | 0 | 124.1s | 145.0s | 5557.5 |

## Failures

- **code-stream-log** on `qwen4:latest` — code_runs, test_errors; code: 3/4 groups passed · errors: raise AssertionError("accepted invalid frame") AssertionError: accepted invalid frame
- **code-regression-tests** on `qwen4:latest` — code_runs, test_weight, test_capacity, test_order, test_contracts; code: 0/4 groups passed · weight: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation · capacity: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation · order: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation · contracts: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation
- **code-batch-fetch** on `qwen4:latest` — code_runs, test_cancellation; code: 3/4 groups passed · cancellation: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError
- **code-profile-merge** on `qwen4:latest` — has_answer, not_truncated


# Blind answer review

Review ID `83df782a6797d5a0`

Score each criterion from 0 to 2. Use 0 for wrong or missing, 1 for partly met, and 2 for met. Record incomplete or missing responses separately. Review the matched answers before opening the identity key. Letters are assigned separately for each case and repeat. Responses appear verbatim.

## code-chip-maze

**Prompt**

~~~text
Implement escape(rows) in escape.py. Find a shortest route through a chip factory.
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
with D < L < R < U. Return None if G is unreachable.

Use only the Python 3.12 standard library. Return one complete fenced Python code block per file in this order: escape.py. Begin each block with a filename comment such as '# escape.py'. Use ordinary imports between files. Return only the requested code.
~~~

### Response A

consumables passed · ties-and-validation passed · exhaustive-routes passed · large-maps passed

~~~text
```python
# escape.py
"""Shortest escape route through a chip factory.

The map is a rectangle built from "SG#.abAB".  A route is a string over
{"D", "L", "R", "U"}; among shortest routes the lexicographically least one
(with D < L < R < U) is returned, or None when G cannot be reached.
"""

from collections import deque

_MOVES = "DLRU"  # tie-break order: D < L < R < U


def escape(rows):
    """Return the shortest move string leading from S to G, else None."""

    # ------------------------------------------------------------ validation
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows must be a list of strings")
    if len(rows) == 0:
        raise ValueError("map must be nonempty")
    width = len(rows[0])
    if width == 0:
        raise ValueError("map must have positive width")
    for row in rows:
        if not isinstance(row, str):
            raise ValueError("every row must be a string")
        if len(row) != width:
            raise ValueError("map must be a rectangle")
    for row in rows:
        for ch in row:
            if ch not in "SG#.abAB":
                raise ValueError("map contains an illegal symbol")

    height = len(rows)
    n = height * width

    # cell kinds: 0 floor (., S, G), 1 wall, 2 chip a, 3 chip b, 4 gate A, 5 gate B
    kind = bytearray(n)
    a_cells = []
    b_cells = []
    start = -1
    goal = -1
    for y in range(height):
        row = rows[y]
        base = y * width
        for x in range(width):
            ch = row[x]
            i = base + x
            if ch == "#":
                kind[i] = 1
            elif ch == "S":
                if start >= 0:
                    raise ValueError("map must contain exactly one S")
                start = i
            elif ch == "G":
                if goal >= 0:
                    raise ValueError("map must contain exactly one G")
                goal = i
            elif ch == "a":
                kind[i] = 2
                a_cells.append(i)
            elif ch == "b":
                kind[i] = 3
                b_cells.append(i)
            elif ch == "A":
                kind[i] = 4
            elif ch == "B":
                kind[i] = 5
    if start < 0:
        raise ValueError("map must contain exactly one S")
    if goal < 0:
        raise ValueError("map must contain exactly one G")

    # one bit per chip cell: a cells get bits 0..na-1, b cells the next bits
    na = len(a_cells)
    nb = len(b_cells)
    chip_bit = [0] * n
    for k, cell in enumerate(a_cells):
        chip_bit[cell] = 1 << k
    for k, cell in enumerate(b_cells):
        chip_bit[cell] = 1 << (na + k)
    nmask = 1 << (na + nb)
    nca = na + 1
    ncb = nb + 1

    # legal moves out of every open cell, stored in D, L, R, U order (-1 blocked)
    nbrs = [()] * n
    for y in range(height):
        base = y * width
        for x in range(width):
            i = base + x
            if kind[i] == 1:
                continue
            d = i + width if y + 1 < height and kind[i + width] != 1 else -1
            l = i - 1 if x > 0 and kind[i - 1] != 1 else -1
            r = i + 1 if x + 1 < width and kind[i + 1] != 1 else -1
            u = i - width if y > 0 and kind[i - width] != 1 else -1
            nbrs[i] = (d, l, r, u)

    # BFS over (cell, collected-chip mask, a chips held, b chips held).
    # States leave the queue in BFS order and children are generated in the
    # order D < L < R < U, so the first discovery of a state -- and of the
    # goal -- is via the shortest, lexicographically least route.
    start_key = start * nmask * nca * ncb
    seen = bytearray(n * nmask * nca * ncb)
    seen[start_key] = 1
    parent = {}
    queue = deque([start_key])
    while queue:
        key = queue.popleft()
        cb = key % ncb
        rest = key // ncb
        ca = rest % nca
        rest //= nca
        mask = rest % nmask
        cell = rest // nmask
        if cell == goal:
            route = []
            k = key
            while k in parent:
                k, move = parent[k]
                route.append(move)
            route.reverse()
            return "".join(route)
        nbr = nbrs[cell]
        for mi in range(4):
            nxt = nbr[mi]
            if nxt < 0:
                continue
            what = kind[nxt]
            n_mask = mask
            n_ca = ca
            n_cb = cb
            if what == 2:                      # chip "a", picked up once
                bit = chip_bit[nxt]
                if not mask & bit:
                    n_mask = mask | bit
                    n_ca = ca + 1
            elif what == 3:                     # chip "b", picked up once
                bit = chip_bit[nxt]
                if not mask & bit:
                    n_mask = mask | bit
                    n_cb = cb + 1
            elif what == 4:                      # scanner A spends an "a"
                if ca == 0:
                    continue
                n_ca = ca - 1
            elif what == 5:                      # scanner B spends a "b"
                if cb == 0:
                    continue
                n_cb = cb - 1
            n_key = ((nxt * nmask + n_mask) * nca + n_ca) * ncb + n_cb
            if not seen[n_key]:
                seen[n_key] = 1
                parent[n_key] = (key, _MOVES[mi])
                queue.append(n_key)
    return None
```
~~~

| Criterion | A |
| --- | ---: |
| Represents both chip inventory and the identities of collected chips in search state. | |
| Finds the shortest route and resolves equal lengths correctly without enumerating all paths. | |
| Validates the whole map before searching and handles deep and unreachable maps efficiently. | |

## code-build-schedule

**Prompt**

~~~text
Implement schedule(jobs, workers) in scheduler.py for a parallel build system.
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
including long chains and many independent jobs.

Use only the Python 3.12 standard library. Return one complete fenced Python code block per file in this order: scheduler.py. Begin each block with a filename comment such as '# scheduler.py'. Use ordinary imports between files. Return only the requested code.
~~~

### Response A

priorities-and-ties passed · invalid-graphs passed · tick-simulation passed · deep-and-wide passed

~~~text
```python
# scheduler.py
"""Deterministic parallel-build scheduler.

schedule(jobs, workers) takes a mapping of job name -> (duration,
prerequisites) and returns (job_name, worker_id, start_tick,
finish_tick) tuples in start order, then worker ID order.  It raises
ValueError for workers below 1, missing dependencies, or any
dependency cycle.  `jobs` is never mutated.
"""

from collections import deque
import heapq


def schedule(jobs, workers):
    if workers < 1:
        raise ValueError("workers must be at least 1")

    # ---- Validate and index the dependency graph (read-only over jobs). ----
    duration = {}
    dependents = {}  # job -> unique jobs that directly depend on it
    indegree = {}    # job -> number of unique prerequisites
    for name, spec in jobs.items():
        duration[name] = spec[0]
        dependents[name] = []
        indegree[name] = 0

    for name, spec in jobs.items():
        unique = set()
        for dep in spec[1]:
            if dep not in jobs:
                raise ValueError(f"job {name!r} lists missing dependency {dep!r}")
            unique.add(dep)
        indegree[name] = len(unique)
        for dep in unique:
            dependents[dep].append(name)

    # ---- Kahn topological order over every component; leftovers mean a cycle. ----
    counts = dict(indegree)
    queue = deque(name for name in jobs if counts[name] == 0)
    order = []
    while queue:
        name = queue.popleft()
        order.append(name)
        for child in dependents[name]:
            counts[child] -= 1
            if counts[child] == 0:
                queue.append(child)
    if len(order) != len(jobs):
        raise ValueError("dependency cycle detected")

    # ---- Static priority: own duration + largest priority of direct dependents. ----
    priority = {}
    for name in reversed(order):
        best = 0
        for child in dependents[name]:
            if priority[child] > best:
                best = priority[child]
        priority[name] = duration[name] + best

    # ---- Greedy event simulation with a fixed worker pool. ----
    # Heap key (-priority, name): highest priority first, smallest name on ties.
    ready = [(-priority[name], name) for name in jobs if indegree[name] == 0]
    heapq.heapify(ready)
    free_workers = list(range(min(workers, len(jobs))))  # at most len(jobs) ever needed
    pending = dict(indegree)  # unfinished prerequisites per job
    running = []              # heap of (finish_tick, worker_id, job_name)

    results = []
    tick = 0
    scheduled = 0
    total = len(jobs)
    while scheduled < total:
        # First process ALL completions occurring at this tick.
        while running and running[0][0] == tick:
            _, worker_id, name = heapq.heappop(running)
            heapq.heappush(free_workers, worker_id)
            for child in dependents[name]:
                pending[child] -= 1
                if pending[child] == 0:
                    heapq.heappush(ready, (-priority[child], child))
        # Then fill free workers, lowest worker ID first, best job first.
        while ready and free_workers:
            worker_id = heapq.heappop(free_workers)
            _, name = heapq.heappop(ready)
            finish_tick = tick + duration[name]
            results.append((name, worker_id, tick, finish_tick))
            scheduled += 1
            heapq.heappush(running, (finish_tick, worker_id, name))
        # Advance time to the next completion (or stop once everything is done).
        if running:
            tick = running[0][0]
        else:
            break
    return results
```
~~~

| Criterion | A |
| --- | ---: |
| Validates the full graph and computes priorities from the longest downstream chain. | |
| Batches simultaneous finishes and follows both job and worker tie rules. | |
| Advances by events and handles long chains and broad queues without repeated graph scans. | |

## code-stream-log

**Prompt**

~~~text
Build a streaming log reader. In frames.py, decode(chunks) yields bytes payloads
from a one-shot iterable of bytes chunks, including empty chunks. Each frame is an ASCII
decimal byte count, a colon, exactly that many arbitrary bytes, and a comma. Counts
range from 0 to 65535 with no leading zeros except 0 itself. No other bytes may occur
between frames. For example b'3:a,b,0:,' yields b'a,b' then b''. Handle any split
including several frames per chunk. Empty input is valid. Raise ValueError for malformed
or incomplete input. Reject an impossible length prefix immediately. Yield each complete
frame before reading more input or reporting a later error. Use linear time and at most
one frame of buffering in addition to the current input chunk.

In logbook.py implement totals(chunks) using frames.decode. Each payload must be UTF-8
JSON, an object with exactly 'sensor' (nonempty string) and 'delta' (integer, excluding
booleans). Reject duplicate JSON keys. Return a dict mapping sensor to the sum of its
deltas, retaining zero totals. Raise ValueError for any invalid record or frame. Propagate
input iterator failures. Do not collect the full stream in either module.

Use only the Python 3.12 standard library. Return one complete fenced Python code block per file in this order: frames.py, logbook.py. Begin each block with a filename comment such as '# frames.py'. Use ordinary imports between files. Return only the requested code.
~~~

### Response A

fragmentation passed · errors failed · streaming passed · integration passed

~~~text
```python
# frames.py
"""Streaming decoder for length-prefixed frames.

    <ascii decimal count>:<count payload bytes>,

The count is an ASCII decimal number in 0..65535 written without leading
zeros (the lone digit ``0`` is the only permitted zero), and nothing but
frames may occur between frames.
"""

__all__ = ["decode"]

_MAX_COUNT = 65535
_MAX_DIGITS = 5

_ZERO = 48     # ord("0")
_NINE = 57     # ord("9")
_COLON = 58    # ord(":")
_COMMA = 44    # ord(",")

_HEADER = 0        # reading a decimal length prefix
_PAYLOAD = 1        # reading that prefix's payload bytes
_COMMA_STATE = 2   # reading the terminating comma

_BYTESLIKE = (bytes, bytearray, memoryview)


def decode(chunks):
    """Yield each frame payload of ``chunks`` as :class:`bytes`.

    ``chunks`` is a one-shot iterable of bytes-like objects.  Empty chunks
    are ignored, frames may begin and end inside any chunk, and several
    frames may share one chunk.  A payload is yielded as soon as its
    terminating comma has been seen, i.e. before any further chunk is pulled
    from the iterator and before any later error is reported.  Only the frame
    currently under construction is buffered, so memory stays bounded and the
    work done is linear in the size of the input.

    :class:`ValueError` is raised for malformed framing (bad prefix, leading
    zero, count above 65535, missing comma, stray byte between frames) and
    for input that stops in the middle of a frame.  Empty input is valid and
    yields nothing.  Exceptions raised by ``chunks`` itself propagate.
    """
    state = _HEADER
    digits = 0       # length-prefix digits read so far
    count = 0        # value accumulated from those digits
    leading = False  # prefix began with '0', so no digit may follow it
    need = 0         # payload bytes still outstanding
    parts = []       # pieces of the payload still being assembled

    for chunk in chunks:
        if not isinstance(chunk, _BYTESLIKE):
            raise TypeError("chunks must yield bytes-like objects")
        size = len(chunk)
        if size == 0:
            continue
        pos = 0
        while pos < size:
            if state == _HEADER:
                # At most _MAX_DIGITS digits are legal, so this scan cannot
                # run away even when a prefix never reaches its colon.
                closed = False
                while pos < size:
                    byte = chunk[pos]
                    if _ZERO <= byte <= _NINE:
                        if digits:
                            if leading:
                                raise ValueError("leading zero in frame length")
                        elif byte == _ZERO:
                            leading = True
                        count = count * 10 + (byte - _ZERO)
                        digits += 1
                        if count > _MAX_COUNT or digits > _MAX_DIGITS:
                            raise ValueError("frame length out of range")
                        pos += 1
                    elif byte == _COLON:
                        pos += 1
                        state = _PAYLOAD
                        need = count
                        closed = True
                        break
                    else:
                        raise ValueError("expected a frame length prefix")
                if not closed:
                    break  # prefix split across chunks: fetch more input
            elif state == _PAYLOAD:
                available = size - pos
                take = need if need < available else available
                if take:
                    parts.append(bytes(chunk[pos:pos + take]))
                    pos += take
                    need -= take
                if need:
                    break  # payload split across chunks: fetch more input
                state = _COMMA_STATE
            else:  # state == _COMMA_STATE
                if chunk[pos] != _COMMA:
                    raise ValueError("frame is not terminated by a comma")
                pos += 1
                if len(parts) == 1:
                    payload = parts[0]
                else:
                    payload = b"".join(parts)
                del parts[:]
                state = _HEADER
                digits = 0
                count = 0
                leading = False
                need = 0
                yield payload

    if state != _HEADER or digits:
        raise ValueError("incomplete frame at end of input")
```

```python
# logbook.py
"""Sum sensor deltas recorded in a stream of length-prefixed frames."""

import json

import frames

_KEYS = frozenset(("sensor", "delta"))


def _unique_pairs(pairs):
    """json.loads hook that builds an object but rejects duplicate keys."""
    member = {}
    for key, value in pairs:
        if key in member:
            raise ValueError("duplicate JSON key %r" % (key,))
        member[key] = value
    return member


def _parse(payload):
    """Validate one frame payload and return its (sensor, delta) pair."""
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("frame payload is not valid UTF-8") from exc
    try:
        record = json.loads(text, object_pairs_hook=_unique_pairs)
    except ValueError as exc:
        raise ValueError("frame payload is not valid JSON") from exc
    if not isinstance(record, dict):
        raise ValueError("frame payload is not a JSON object")
    if set(record) != _KEYS:
        raise ValueError("JSON object needs exactly the keys 'sensor' and 'delta'")
    sensor = record["sensor"]
    if not isinstance(sensor, str) or not sensor:
        raise ValueError("'sensor' must be a non-empty string")
    delta = record["delta"]
    if isinstance(delta, bool) or not isinstance(delta, int):
        raise ValueError("'delta' must be an integer")
    return sensor, delta


def totals(chunks):
    """Return a dict mapping each sensor to the sum of its deltas.

    Frames are consumed one at a time by :func:`frames.decode`; only the
    running sums are kept, never the stream itself.  Sensors whose deltas
    cancel out still appear in the result with a total of zero.  Any
    malformed frame, invalid record, or failure of the ``chunks`` iterator
    raises out of this function.
    """
    sums = {}
    for payload in frames.decode(chunks):
        sensor, delta = _parse(payload)
        if sensor in sums:
            sums[sensor] += delta
        else:
            sums[sensor] = delta
    return sums
```
~~~

| Criterion | A |
| --- | ---: |
| Consumes frames incrementally, validates the byte grammar and bounds the parser buffer. | |
| Separates framing from JSON validation and rejects duplicate keys, booleans and malformed records. | |
| Handles arbitrary chunk boundaries and late input failures without losing complete frames. | |

## code-regression-tests

**Prompt**

~~~text
Write a black-box unittest suite in test_shipments.py for the existing public
function shipments.plan(items, limit, slots). Import the function. Do not implement or
inspect it. The suite must pass on correct implementations and detect plausible faulty
ones. Define discoverable unittest.TestCase methods without skips or expected failures.

items is a list of (label, weight) pairs with string labels. Duplicate labels and pairs
are allowed. The function must leave its input unchanged. limit, slots and every weight
must be positive built-in integers, excluding booleans. A weight above limit or any
invalid numeric parameter raises ValueError, including invalid limits on empty input.
For valid inputs, pack items in arrival order. Append each to the current batch unless
adding it would exceed the weight limit or the number of slots. In that case close the
batch and start a new one with the item. Return a list of nonempty tuples of labels.
An empty input returns []. No sorting, splitting or reordering. Exercise boundaries,
interacting constraints, validation, input preservation and repeated items.

Use only the Python 3.12 standard library. Return one complete fenced Python code block per file in this order: test_shipments.py. Begin each block with a filename comment such as '# test_shipments.py'. Use ordinary imports between files. Return only the requested code.
~~~

### Response A

weight failed · capacity failed · order failed · contracts failed

~~~text
```python
# test_shipments.py
"""Black-box unit tests for the public function shipments.plan(items, limit, slots).

The tests exercise only the documented behaviour of the function: validation of
the numeric parameters, the greedy arrival-order packing rules, the returned
structure, and the guarantee that the caller's input is left unchanged.
"""

import unittest

from shipments import plan

# Values that are not positive built-in integers (booleans are excluded too).
NON_INT_PARAMETERS = (
    1.0,
    0.0,
    2.5,
    -3.5,
    "10",
    "",
    " ",
    None,
    (1,),
    [1],
    {"a": 1},
    1 + 2j,
    complex(0, 0),
)
NON_POSITIVE_PARAMETERS = (0, -1, -2, -1000)
BOOL_PARAMETERS = (True, False)
BAD_PARAMETERS = NON_POSITIVE_PARAMETERS + BOOL_PARAMETERS + NON_INT_PARAMETERS


class TestParameterValidation(unittest.TestCase):
    def test_bad_limit_raises_value_error(self):
        for value in BAD_PARAMETERS:
            with self.subTest(limit=value):
                with self.assertRaises(ValueError):
                    plan([("a", 1), ("b", 2)], value, 2)

    def test_bad_limit_raises_value_error_on_empty_input(self):
        for value in BAD_PARAMETERS:
            with self.subTest(limit=value):
                with self.assertRaises(ValueError):
                    plan([], value, 2)

    def test_bad_slots_raises_value_error(self):
        for value in BAD_PARAMETERS:
            with self.subTest(slots=value):
                with self.assertRaises(ValueError):
                    plan([("a", 1), ("b", 2)], 10, value)

    def test_bad_weight_raises_value_error(self):
        for value in BAD_PARAMETERS:
            with self.subTest(weight=value):
                with self.assertRaises(ValueError):
                    plan([("a", 1), ("b", 1), ("c", value)], 10, 4)

    def test_bad_weight_raises_even_when_it_is_the_only_item(self):
        for value in BAD_PARAMETERS:
            with self.subTest(weight=value):
                with self.assertRaises(ValueError):
                    plan([("only", value)], 10, 1)

    def test_weight_above_limit_raises_value_error(self):
        cases = ((11, 10), (1000, 10), (10, 9), (2, 1), (6, 5), (10**12, 10))
        for weight, limit in cases:
            with self.subTest(weight=weight, limit=limit):
                with self.assertRaises(ValueError):
                    plan([("a", 1), ("b", weight)], limit, 4)

    def test_weight_above_limit_raises_on_single_item(self):
        with self.assertRaises(ValueError):
            plan([("only", 6)], 5, 1)

    def test_weight_above_limit_raises_regardless_of_slot_count(self):
        for slots in (1, 2, 100):
            with self.subTest(slots=slots):
                with self.assertRaises(ValueError):
                    plan([("a", 10)], 10, slots)

    def test_valid_limits_and_slots_are_accepted(self):
        self.assertEqual(plan([("a", 1)], 1, 1), [("a",)])
        self.assertEqual(plan([("a", 1)], 10**12, 10**12), [("a",)])


class TestPackingRules(unittest.TestCase):
    def test_empty_input_returns_empty_list(self):
        result = plan([], 10, 3)
        self.assertEqual(result, [])
        self.assertIsInstance(result, list)

    def test_empty_input_with_extreme_parameters(self):
        self.assertEqual(plan([], 1, 1), [])
        self.assertEqual(plan([], 10**12, 10**12), [])

    def test_single_item_at_limit(self):
        self.assertEqual(plan([("a", 5)], 5, 1), [("a",)])

    def test_single_item_below_limit(self):
        self.assertEqual(plan([("a", 2)], 100, 100), [("a",)])

    def test_all_items_fit_in_one_batch(self):
        self.assertEqual(plan([("a", 2), ("b", 3), ("c", 5)], 10, 10), [("a", "b", "c")])

    def test_weight_total_equal_to_limit_is_allowed(self):
        self.assertEqual(plan([("a", 4), ("b", 4)], 8, 10), [("a", "b")])

    def test_weight_one_over_limit_closes_batch(self):
        self.assertEqual(plan([("a", 4), ("b", 4), ("c", 4)], 8, 10), [("a", "b"), ("c",)])

    def test_batch_size_equal_to_slots_is_allowed(self):
        self.assertEqual(plan([("a", 1), ("b", 1), ("c", 1)], 10, 3), [("a", "b", "c")])

    def test_batch_size_one_over_slots_closes_batch(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1), ("d", 1)], 10, 3),
            [("a", "b", "c"), ("d",)],
        )

    def test_slots_one_puts_each_item_in_its_own_batch(self):
        self.assertEqual(plan([("a", 1), ("b", 2), ("c", 3)], 100, 1), [("a",), ("b",), ("c",)])

    def test_limit_one_puts_each_item_in_its_own_batch(self):
        self.assertEqual(plan([("a", 1), ("a", 1), ("a", 1)], 1, 3), [("a",), ("a",), ("a",)])

    def test_weight_limit_forces_split(self):
        items = [("a", 4), ("b", 4), ("c", 4), ("d", 4)]
        self.assertEqual(plan(items, 10, 10), [("a", "b"), ("c", "d")])

    def test_slot_limit_forces_split(self):
        items = [("a", 1), ("b", 1), ("c", 1), ("d", 1), ("e", 1)]
        self.assertEqual(plan(items, 100, 2), [("a", "b"), ("c", "d"), ("e",)])

    def test_both_constraints_interact(self):
        items = [("a", 2), ("b", 2), ("c", 2), ("d", 1), ("e", 1), ("f", 5)]
        self.assertEqual(plan(items, 5, 3), [("a", "b"), ("c", "d", "e"), ("f",)])

    def test_both_constraints_interact_with_varying_weights(self):
        items = [("a", 5), ("b", 1), ("c", 1), ("d", 5), ("e", 2), ("f", 2), ("g", 5)]
        self.assertEqual(plan(items, 5, 3), [("a",), ("b", "c"), ("d",), ("e", "f"), ("g",)])

    def test_duplicate_labels_group_by_constraints(self):
        items = [("a", 3), ("a", 3), ("a", 3), ("b", 1)]
        self.assertEqual(plan(items, 6, 2), [("a", "a"), ("a", "b")])

    def test_repeated_identical_pairs(self):
        items = [("x", 2)] * 30
        self.assertEqual(plan(items, 5, 10), [("x", "x")] * 15)

    def test_repeated_identical_pairs_with_slots_binding(self):
        items = [("y", 1)] * 7
        self.assertEqual(plan(items, 10**6, 3), [("y", "y", "y"), ("y", "y", "y"), ("y",)])

    def test_no_sorting_by_label(self):
        items = [("zz", 5), ("aa", 5), ("mm", 5)]
        self.assertEqual(plan(items, 10, 10), [("zz", "aa"), ("mm",)])

    def test_no_sorting_by_weight(self):
        items = [("big", 5), ("small", 1), ("mid", 3)]
        self.assertEqual(plan(items, 6, 10), [("big",), ("small", "mid")])

    def test_large_weight_values(self):
        items = [("a", 10**12), ("b", 10**12)]
        self.assertEqual(plan(items, 2 * 10**12, 5), [("a", "b")])

    def test_repeated_calls_with_different_parameters(self):
        items = [("a", 2), ("b", 3), ("c", 5)]
        self.assertEqual(plan(items, 10, 10), [("a", "b", "c")])
        self.assertEqual(plan(items, 5, 2), [("a", "b"), ("c",)])
        self.assertEqual(plan(items, 2, 1), [("a",), ("b",), ("c",)])


class TestStructureOfResult(unittest.TestCase):
    def test_result_is_a_list_of_nonempty_tuples_of_strings(self):
        result = plan([("a", 1), ("b", 1), ("c", 1)], 10, 2)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)
        for batch in result:
            self.assertIsInstance(batch, tuple)
            self.assertGreaterEqual(len(batch), 1)
            for label in batch:
                self.assertIsInstance(label, str)

    def test_every_batch_is_nonempty_for_many_shapes(self):
        items = [("a", 3), ("a", 1), ("b", 2), ("c", 3), ("c", 3), ("d", 1)]
        for limit in (3, 4, 6):
            for slots in (1, 2, 3):
                with self.subTest(limit=limit, slots=slots):
                    result = plan(list(items), limit, slots)
                    self.assertTrue(result)
                    for batch in result:
                        self.assertGreaterEqual(len(batch), 1)

    def test_labels_are_returned_verbatim(self):
        items = [("Alpha", 1), ("beta", 1), ("", 1), ("Alpha", 1)]
        result = plan(items, 10, 10)
        self.assertEqual(result, [("Alpha", "beta", "", "Alpha")])


class TestInputPreservation(unittest.TestCase):
    def test_items_list_is_unchanged_by_a_successful_call(self):
        items = [("b", 4), ("a", 4), ("b", 4), ("c", 1)]
        snapshot = list(items)
        plan(items, 8, 2)
        self.assertEqual(items, snapshot)
        self.assertEqual(len(items), len(snapshot))
        self.assertEqual([id(pair) for pair in items], [id(pair) for pair in snapshot])
        self.assertTrue(all(isinstance(pair, tuple) for pair in items))

    def test_items_list_is_unchanged_by_a_rejected_call(self):
        items = [("a", 1), ("b", 50)]
        snapshot = list(items)
        with self.assertRaises(ValueError):
            plan(items, 10, 5)
        self.assertEqual(items, snapshot)

    def test_items_list_is_unchanged_for_empty_input(self):
        items = []
        self.assertEqual(plan(items, 10, 10), [])
        self.assertEqual(items, [])

    def test_repeated_calls_on_the_same_list_are_stable(self):
        items = [("a", 2), ("b", 2), ("c", 2), ("a", 2), ("d", 5)]
        snapshot = list(items)
        first = plan(items, 4, 2)
        second = plan(items, 4, 2)
        self.assertEqual(first, second)
        self.assertEqual(items, snapshot)

    def test_mutating_the_result_does_not_affect_the_input(self):
        items = [("a", 1), ("b", 1)]
        snapshot = list(items)
        result = plan(items, 10, 10)
        result.append(("injected",))
        self.assertEqual(items, snapshot)
        self.assertEqual(plan(items, 10, 10), [("a", "b")])


class TestBatchInvariants(unittest.TestCase):
    """Cross-check the documented packing invariants over parameter grids."""

    def assert_packing_invariants(self, items, limits, slot_values):
        weights_by_label = {}
        for label, weight in items:
            weights_by_label[label] = weight
        for limit in limits:
            for slots in slot_values:
                with self.subTest(limit=limit, slots=slots):
                    result = plan(list(items), limit, slots)
                    self.assertIsInstance(result, list)
                    self.assertTrue(result)
                    cursor = 0
                    for position, batch in enumerate(result):
                        self.assertIsInstance(batch, tuple)
                        self.assertGreaterEqual(len(batch), 1)
                        self.assertLessEqual(len(batch), slots)
                        expected = tuple(label for label, _ in items[cursor : cursor + len(batch)])
                        self.assertEqual(batch, expected)
                        batch_weight = sum(weights_by_label[label] for label in batch)
                        self.assertLessEqual(batch_weight, limit)
                        cursor += len(batch)
                        if position < len(result) - 1:
                            next_weight = items[cursor][1]
                            self.assertTrue(
                                batch_weight + next_weight > limit or len(batch) + 1 > slots
                            )
                    self.assertEqual(cursor, len(items))
                    self.assertEqual(
                        [label for batch in result for label in batch],
                        [label for label, _ in items],
                    )

    def test_invariants_with_unique_labels(self):
        items = list(
            zip(
                ["i0", "i1", "i2", "i3", "i4", "i5", "i6", "i7", "i8", "i9"],
                [1, 2, 3, 2, 1, 3, 3, 1, 2, 2],
            )
        )
        self.assert_packing_invariants(items, (3, 4, 5, 8, 20), (1, 2, 3, 4, 10))

    def test_invariants_with_duplicate_labels(self):
        items = [("a", 2), ("a", 2), ("b", 1), ("a", 2), ("c", 4), ("b", 1), ("c", 4)]
        self.assert_packing_invariants(items, (4, 5, 8), (1, 2, 3, 7))

    def test_invariants_with_a_single_repeated_pair(self):
        items = [("z", 3)] * 11
        self.assert_packing_invariants(items, (3, 6, 9), (1, 2, 5))

    def test_invariants_with_long_items(self):
        items = [("item-%d" % index, index % 4 + 1) for index in range(40)]
        self.assert_packing_invariants(items, (1, 2, 5, 8), (1, 3, 4, 40))


if __name__ == "__main__":
    unittest.main()

```
~~~

| Criterion | A |
| --- | ---: |
| Assertions pin exact batch contents across multiple boundaries and interacting constraints. | |
| Invalid cases isolate the reason for rejection and distinguish booleans from positive integers. | |
| The suite uses the public API and checks preservation of inputs and duplicates without copying the implementation. | |

## code-batch-fetch

**Prompt**

~~~text
Repair batch.py for a service that fetches many records concurrently.
Keep the existing async API and default. Validate limit before consuming keys. Raise ValueError
unless it is a positive integer, excluding bool. Keys are a finite, possibly one-shot iterable
of hashable values. Return a list in input order, including duplicates. Coalesce equal keys
within one call only, sharing the identical result object across duplicate positions.
Call async fetch(key) once per distinct key. If it raises TimeoutError, retry that key once.
Map other raised Exception instances and failed retries to None. Preserve all successful
values, even returned exception objects. Run at most limit fetches at once, retries included.
Use the available concurrency even if the first requests stall. A CancelledError from fetch
or cancellation by the caller must cancel the batch. Cancel and await any remaining work
owned by this batch before propagating CancelledError. Leave unrelated tasks alone.

Existing batch.py
import asyncio

async def load_many(fetch, keys, limit=4):
    values = await asyncio.gather(*(fetch(k) for k in keys), return_exceptions=True)
    return [None if isinstance(v, Exception) else v for v in values]

Use only the Python 3.12 standard library. Return one complete fenced Python code block per file in this order: batch.py. Begin each block with a filename comment such as '# batch.py'. Use ordinary imports between files. Return only the requested code.
~~~

### Response A

coalescing passed · failure-isolation passed · parallelism passed · cancellation failed

~~~text
```python
# batch.py
"""Concurrent batch fetching.

``await load_many(fetch, keys, limit=4)`` runs ``fetch`` over ``keys`` with at
most ``limit`` fetches (retries included) in flight and returns a list holding
one entry per input position, in input order.

Semantics implemented here:
  * ``limit`` is validated before ``keys`` is touched, so an invalid limit never
    consumes a one-shot iterable.
  * Equal keys are coalesced within a single call; every duplicate position
    shares the very same result object.
  * ``TimeoutError`` is retried once for that key, other ``Exception`` instances
    and failed retries become ``None``; values that ``fetch`` returns (even
    exception instances) are preserved untouched.
  * Cancellation - whether raised by ``fetch`` or by the caller - cancels the
    batch: every task owned by this call is cancelled and awaited before
    ``CancelledError`` propagates.  Unrelated tasks are never touched.
"""

import asyncio
from collections.abc import Awaitable, Callable, Hashable, Iterable
from typing import Any

__all__ = ["load_many"]


def _validate_limit(limit: Any) -> None:
    """Raise ``ValueError`` unless *limit* is a positive ``int`` (``bool`` excluded)."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")


def _cancel_all(tasks: list) -> None:
    """Cancel only the tasks owned by this batch."""
    for task in tasks:
        if not task.done():
            task.cancel()


async def _await_all(tasks: list, absorb_cancellation: bool) -> None:
    """Block until every task in *tasks* has finished.

    Individual task failures are not re-raised here; the batch tracks them
    itself.  With *absorb_cancellation* the wait survives repeated cancellation
    so that tearing a batch down can never be interrupted halfway.
    """
    owned = list(tasks)
    if not owned:
        return

    remaining = len(owned)
    settled = asyncio.Event()

    def _on_finished(_task: Any) -> None:
        nonlocal remaining
        remaining -= 1
        if remaining <= 0:
            settled.set()

    for task in owned:
        task.add_done_callback(_on_finished)

    if absorb_cancellation:
        while not settled.is_set():
            try:
                await settled.wait()
            except asyncio.CancelledError:
                # Cleanup of this batch must still run to completion.
                continue
    else:
        await settled.wait()


async def _fetch_with_retry(fetch: Callable[[Any], Awaitable[Any]], key: Any) -> Any:
    """Await ``fetch(key)``, retrying exactly once when the attempt times out."""
    try:
        return await fetch(key)
    except TimeoutError:
        return await fetch(key)


async def load_many(fetch: Callable[[Any], Awaitable[Any]],
                    keys: Iterable[Any],
                    limit: int = 4) -> list:
    """Fetch *keys* concurrently and return the results in input order."""
    # Validated first: a bad limit must not consume the (possibly one-shot)
    # iterable of keys.
    _validate_limit(limit)

    key_list = list(keys)

    # Coalesce equal keys, keeping first-seen order.
    position_of: dict = {}
    distinct: list = []
    for key in key_list:
        if key not in position_of:
            position_of[key] = len(distinct)
            distinct.append(key)

    if not distinct:
        return []

    slots: list = [None] * len(distinct)
    queue = iter(range(len(distinct)))
    failure: list = []  # first BaseException that aborts the batch, if any
    workers: list = []

    async def worker() -> None:
        while True:
            try:
                slot = next(queue)
            except StopIteration:
                return
            try:
                slots[slot] = await _fetch_with_retry(fetch, distinct[slot])
            except Exception:
                # Ordinary failures affect this key only.
                slots[slot] = None
            except BaseException as exc:  # CancelledError & friends: cancel the batch
                if not failure:
                    failure.append(exc)
                _cancel_all(workers)
                return

    try:
        # One worker per available slot => at most `limit` fetches in flight,
        # and nothing stalls just because earlier requests are slow.
        for _ in range(min(limit, len(distinct))):
            workers.append(asyncio.create_task(worker()))

        await _await_all(workers, absorb_cancellation=False)

        if failure:
            raise failure[0]
    except BaseException:
        # Cancel and await everything this call owns before letting anything
        # escape; unrelated tasks are left alone.
        _cancel_all(workers)
        await _await_all(workers, absorb_cancellation=True)
        raise

    # Duplicates share the identical object produced for their key.
    return [slots[position_of[key]] for key in key_list]
```
~~~

| Criterion | A |
| --- | ---: |
| Preserves input order and per-call result identity across duplicate keys. | |
| Separates raised failures from returned data and retries only once per timed-out key. | |
| Bounds parallel fetches and drains its own work on both kinds of cancellation. | |

## code-profile-merge

**Prompt**

~~~text
Upgrade two Python modules for a configuration service. Preserve both public APIs.
layers.overlay(base, changes) returns a fresh dictionary. Inputs are shallow JSON trees with
dictionary roots. Recursively merge dictionary values into existing dictionaries (otherwise
start from an empty dictionary). Only the exact one-key dictionary {"$delete": true} as a
change value deletes that key if present. Numeric 1 in place of true is ordinary data.
All lists and scalars, including null and false,
replace the old value wholesale. Never interpret markers inside lists.
profiles.resolve(profiles, name) returns the merged settings dictionary for a named profile.
Each profile has optional settings (a dictionary) and optional extends (a single parent
name as before, or an ordered list of parent names). All names are nonempty strings.
Visit only reachable profiles by depth-first search, parents left to right. Apply each
profile's own settings via overlay once after its parents, even in diamonds. A deletion
must remove earlier inherited values. Support chains of 5000 profiles without changing
the recursion limit. Raise KeyError(missing_name) for a missing profile. For a cycle
raise ValueError(path) where path is a tuple from the first occurrence of the repeated
name on the active path through its repetition, e.g. ('b','c','b') for a -> b -> c -> b.
Neither API may modify inputs or share mutable objects with them.

Existing layers.py
def overlay(base, changes):
    out = base.copy()
    for key, value in changes.items():
        if isinstance(value, dict):
            out[key] = overlay(out.get(key, {}), value)
        else:
            out[key] = value or out.get(key)
    return out

Existing profiles.py
from layers import overlay

def resolve(profiles, name):
    spec = profiles[name]
    parent = spec.get("extends")
    base = resolve(profiles, parent) if parent else {}
    return overlay(base, spec.get("settings", {}))

Use only the Python 3.12 standard library. Return one complete fenced Python code block per file in this order: layers.py, profiles.py. Begin each block with a filename comment such as '# layers.py'. Use ordinary imports between files. Return only the requested code.
~~~

### Response A

Response unavailable for scoring.

overlay unrun · inheritance unrun · graph-errors unrun · deep-chain unrun

| Criterion | A |
| --- | ---: |
| Merges recursively without mutating inputs, retaining sentinels inside atomic lists. | |
| Preserves single inheritance and handles repeated ancestors, overrides and deletions. | |
| Traverses deep graphs iteratively with clear missing-name and cycle diagnostics. | |

## code-reservation-ledger

**Prompt**

~~~text
Implement Ledger(stock) in inventory.py for a single-threaded warehouse.
stock is a dict of SKU strings to nonnegative integer counts. available() returns a fresh
dict of free units for every original SKU, including zero. Copy inputs so caller changes
cannot affect balances, holds or history. Never modify caller objects.

apply(commands) accepts a possibly one-shot iterable of (operation_id, action, hold_id, items)
tuples in order. IDs are nonempty strings. items is a dict. On success return the same
kind of snapshot as available(). Raise ValueError for any invalid operation:
- 'hold' requires a never-used hold_id and a nonempty dict of known SKUs to positive
  integers (exclude booleans). Deduct from free stock immediately. Never overdraw.
- 'cancel' and 'ship' require empty items and an active hold. Both close it permanently.
  Cancel restores its units. Ship leaves the free counts unchanged.
- An operation_id replay with the same action, hold_id and items (ignore key order)
  is a no-op, even after closure or within a batch. A different payload is a conflict.
  Invalid item types must still be rejected on replay.

Every batch is atomic. Any error, including an exception from iterating commands, must
propagate and leave balances, holds and replay history exactly as before the batch.

Use only the Python 3.12 standard library. Return one complete fenced Python code block per file in this order: inventory.py. Begin each block with a filename comment such as '# inventory.py'. Use ordinary imports between files. Return only the requested code.
~~~

### Response A

lifecycle passed · replay passed · rollback passed · validation passed

~~~text
```python
# inventory.py
"""Atomic, replay-safe inventory ledger for a single-threaded warehouse.

The ledger owns three pieces of state:

* free counts per original SKU (never negative, never overdrawn),
* hold lifecycle (``open`` -> ``closed`` permanently),
* replay history keyed by operation id.

Every public entry point copies what it is given and hands back fresh objects,
so no caller-owned structure can ever influence (or be influenced by) the
ledger.  ``apply`` is all-or-nothing: if anything at all goes wrong -- a bad
command, a conflict, or an exception raised by the caller's own iterable --
balances, holds and replay history are left exactly as they were.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

__all__ = ["Ledger"]

_HOLD = "hold"
_CANCEL = "cancel"
_SHIP = "ship"
_ACTIONS = frozenset({_HOLD, _CANCEL, _SHIP})

_OPEN = "open"
_CLOSED = "closed"


def _check_identifier(value: Any, what: str) -> str:
    """Return ``value`` when it is a nonempty string, else raise ValueError."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a nonempty string, got {value!r}")
    return value


def _check_count(value: Any, what: str, minimum: int) -> int:
    """Return ``value`` when it is a plain int >= ``minimum`` (bools are rejected)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} must be a plain integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{what} must be >= {minimum}, got {value!r}")
    return value


def _unpack_command(command: Any) -> tuple[Any, Any, Any, Any]:
    """Split one command into its four fields or raise ValueError."""
    if isinstance(command, (str, bytes, bytearray)):
        raise ValueError(f"command must be a 4-field sequence, got {command!r}")
    try:
        operation_id, action, hold_id, items = command
    except (TypeError, ValueError) as exc:
        raise ValueError(f"command must be a 4-field sequence, got {command!r}") from exc
    return operation_id, action, hold_id, items


def _copy_hold_lines(items: Any, free: dict[str, int]) -> dict[str, int]:
    """Validate a 'hold' items mapping and return an owned copy of it."""
    if not isinstance(items, Mapping):
        raise ValueError(f"'hold' requires items to be a dict, got {items!r}")
    if not items:
        raise ValueError("'hold' requires a non-empty items dict")
    lines: dict[str, int] = {}
    for sku, quantity in items.items():
        if not isinstance(sku, str):
            raise ValueError(f"SKU keys must be strings, got {sku!r}")
        if sku not in free:
            raise ValueError(f"unknown SKU {sku!r}")
        _check_count(quantity, f"quantity for SKU {sku!r}", 1)
        lines[sku] = quantity
    return lines


def _check_empty_items(items: Any, action: str) -> dict[str, int]:
    """Ensure a 'cancel'/'ship' carries an empty items mapping."""
    if not isinstance(items, Mapping) or items:
        raise ValueError(f"{action!r} requires empty items, got {items!r}")
    return {}


class Ledger:
    """Single-threaded warehouse book-keeping.

    ``stock`` is copied on construction; the caller keeps ownership of their
    own object and may mutate it freely afterwards.
    """

    def __init__(self, stock: Mapping[Any, Any]) -> None:
        if not isinstance(stock, Mapping):
            raise ValueError(f"stock must be a dict of SKU -> count, got {stock!r}")
        free: dict[str, int] = {}
        for sku, count in stock.items():
            if not isinstance(sku, str):
                raise ValueError(f"SKU keys must be strings, got {sku!r}")
            free[sku] = _check_count(count, f"count for SKU {sku!r}", 0)
        self._free: dict[str, int] = free
        # hold_id -> _OPEN / _CLOSED ; every hold_id ever used is remembered.
        self._hold_state: dict[str, str] = {}
        # hold_id -> owned items mapping, only for holds that are still open.
        self._hold_items: dict[str, dict[str, int]] = {}
        # operation_id -> owned (action, hold_id, items) replay fingerprint.
        self._history: dict[str, tuple[str, str, dict[str, int]]] = {}

    def available(self) -> dict[str, int]:
        """Fresh snapshot of free units for every original SKU (zeros included)."""
        return dict(self._free)

    def apply(self, commands: Iterable[Any]) -> dict[str, int]:
        """Apply ``commands`` atomically and return the resulting free snapshot."""
        if not isinstance(commands, Iterable):
            raise ValueError(f"commands must be an iterable, got {commands!r}")

        # Work exclusively on private copies; nothing below touches self until
        # the whole batch has succeeded, so any exception leaves the ledger
        # untouched.
        free = dict(self._free)
        hold_state = dict(self._hold_state)
        held_items = dict(self._hold_items)
        history = dict(self._history)

        for command in commands:
            operation_id, action, hold_id, items = _unpack_command(command)
            _check_identifier(operation_id, "operation_id")
            _check_identifier(hold_id, "hold_id")
            if not isinstance(action, str) or action not in _ACTIONS:
                raise ValueError(f"unknown action {action!r}")

            # Structural/type validation happens first so that malformed payloads
            # are rejected even when the operation id is being replayed.
            if action == _HOLD:
                payload = _copy_hold_lines(items, free)
            else:
                payload = _check_empty_items(items, action)

            record = (action, hold_id, payload)
            known = history.get(operation_id)
            if known is not None:
                if known != record:  # dict comparison ignores key order
                    raise ValueError(
                        f"conflicting payload for operation_id {operation_id!r}"
                    )
                continue  # faithful replay: no-op
            history[operation_id] = record

            if action == _HOLD:
                if hold_id in hold_state:
                    raise ValueError(f"hold_id {hold_id!r} has already been used")
                for sku, quantity in payload.items():
                    if quantity > free[sku]:
                        raise ValueError(
                            f"hold of {quantity} x {sku!r} exceeds free stock"
                        )
                for sku, quantity in payload.items():
                    free[sku] -= quantity
                hold_state[hold_id] = _OPEN
                held_items[hold_id] = payload
            elif hold_state.get(hold_id) != _OPEN:
                raise ValueError(f"no active hold {hold_id!r} to {action}")
            else:
                hold_state[hold_id] = _CLOSED
                if action == _CANCEL:
                    for sku, quantity in held_items.pop(hold_id).items():
                        free[sku] += quantity
                # 'ship' leaves the free counts alone.

        self._free = free
        self._hold_state = hold_state
        self._hold_items = held_items
        self._history = history
        return dict(free)
```
~~~

| Criterion | A |
| --- | ---: |
| Free and held units remain consistent through shipping, cancellation and rejection. | |
| Replay uses a stable payload snapshot and distinguishes invalid values from equal integers. | |
| The transaction boundary protects all mutable state, including on an input iterator error. | |

## code-priority-timeline

**Prompt**

~~~text
Build a scheduling library in two modules. A feed is a finite, possibly
one-shot iterable of (job, revision, start, end, priority) tuples in arbitrary order.
Jobs are nonempty strings. Revisions are nonnegative integers. Times and priorities are
integers and may be negative. Each interval is half-open [start, end) with start < end.
A delete event has None in all three payload fields instead. Assume these shapes are valid.

In revisions.py, resolve(feed) returns a dict mapping each job to (start, end, priority)
at its highest revision, omitting jobs whose latest event deletes them. Identical events
may repeat. If any (job, revision) has two different payloads, even if superseded, raise
ValueError. A job may reappear at a higher revision after deletion.

In timeline.py, assign(feed) must call resolve, propagating conflicts. Return a list of
(start, end, job) tuples in time order showing the winner for every occupied span. Higher
priority wins. Break ties by lexicographically smallest job. Coalesce adjacent spans of
the same winner and omit idle gaps. Do not mutate inputs. Handle 100,000 events in
O(n log n) time and O(n) space independent of the time range.

Use only the Python 3.12 standard library. Return one complete fenced Python code block per file in this order: revisions.py, timeline.py. Begin each block with a filename comment such as '# revisions.py'. Use ordinary imports between files. Return only the requested code.
~~~

### Response A

revisions passed · boundaries passed · differential passed · nested passed

~~~text
```python
# revisions.py
"""Highest-revision resolution for a finite feed of job events.

A *feed* is any finite (possibly one-shot) iterable of events shaped as
``(job, revision, start, end, priority)`` in arbitrary order.  A delete event
carries ``None`` in the three payload fields.  Jobs are nonempty strings,
revisions are nonnegative integers, and times/priorities are (possibly
negative) integers; intervals are half-open ``[start, end)``.
"""

from collections.abc import Iterable

__all__ = ["resolve"]

# Stand-in for "no event with this (job, revision) seen yet", kept distinct
# from any real payload so that a delete (payload None) is still recorded.
_ABSENT = object()


def resolve(feed: Iterable[tuple]) -> dict[str, tuple[int, int, int]]:
    """Collapse *feed* to one entry per job: its highest revision.

    Returns ``{job: (start, end, priority)}`` for every job whose latest
    event is not a delete; jobs whose latest event deletes them are omitted.
    Identical events may repeat freely.  Two different payloads for the same
    ``(job, revision)`` raise :class:`ValueError`, even if that pair is later
    superseded by a higher revision.  The feed is consumed in a single pass
    and is never mutated; the work is linear in the number of events.
    """
    payloads: dict[tuple[str, int], tuple[int, int, int] | None] = {}
    latest: dict[str, tuple[int, tuple[int, int, int] | None]] = {}

    for event in feed:
        job, revision, payload = _split(event)

        pair = (job, revision)
        seen = payloads.get(pair, _ABSENT)
        if seen is _ABSENT:
            payloads[pair] = payload
        elif seen != payload:
            raise ValueError(
                f"conflicting payloads for job {job!r} at revision {revision!r}: "
                f"{seen!r} and {payload!r}"
            )

        current = latest.get(job)
        if current is None or revision > current[0]:
            latest[job] = (revision, payload)

    return {
        job: payload
        for job, (_revision, payload) in latest.items()
        if payload is not None
    }


def _split(event: tuple) -> tuple[str, int, tuple[int, int, int] | None]:
    """Return ``(job, revision, payload)``, with ``payload is None`` for deletes."""
    job = event[0]
    revision = event[1]
    payload = tuple(event[2:])

    if len(payload) == 3:
        start, end, priority = payload
        if start is None and end is None and priority is None:
            return job, revision, None
        return job, revision, payload

    # Tolerate the short delete spellings (job, revision[, None]) as well.
    if all(field is None for field in payload):
        return job, revision, None

    raise ValueError(f"malformed event: {event!r}")
```

```python
# timeline.py
"""Sweep-line timeline naming the winner of every occupied span."""

import heapq
from collections.abc import Iterable

from revisions import resolve

__all__ = ["assign"]


def assign(feed: Iterable[tuple]) -> list[tuple[int, int, str]]:
    """Return the winning ``(start, end, job)`` spans of *feed*, in time order.

    :func:`revisions.resolve` picks each job's highest revision, so conflicting
    ``(job, revision)`` payloads propagate their :class:`ValueError` unchanged.
    Within any occupied span the highest priority wins, ties go to the
    lexicographically smallest job, adjacent spans owned by the same winner are
    coalesced, and idle gaps are dropped.  The feed is consumed once and never
    mutated; runtime is O(n log n) in the number of resolved jobs and memory is
    O(n), independent of how far apart the timestamps are.
    """
    resolved = resolve(feed)
    if not resolved:
        return []

    # Sort key (-priority, job): the heap's minimum is the span's winner,
    # i.e. highest priority first, then lexicographically smallest job.
    openings: list[tuple[int, int, str]] = []  # (start, -priority, job)
    closings: list[tuple[int, int, str]] = []  # (end, -priority, job)
    for job, (start, end, priority) in resolved.items():
        openings.append((start, -priority, job))
        closings.append((end, -priority, job))

    openings.sort()
    closings.sort()
    marks = sorted({mark[0] for mark in openings} | {mark[0] for mark in closings})

    live: dict[tuple[int, str], int] = {}  # key -> intervals still covering now
    heap: list[tuple[int, str]] = []       # keys, lazily retired
    active = 0                              # intervals covering `now`
    head = 0                                 # next opening
    tail = 0                                 # next closing
    n_open = len(openings)
    n_close = len(closings)
    n_marks = len(marks)
    timeline: list[tuple[int, int, str]] = []

    heappush = heapq.heappush
    heappop = heapq.heappop

    for index, now in enumerate(marks):
        # Half-open spans: everything ending at `now` is already gone, everything
        # starting at `now` is present.
        while tail < n_close and closings[tail][0] == now:
            key = (closings[tail][1], closings[tail][2])
            live[key] = live.get(key, 0) - 1
            active -= 1
            tail += 1
        while head < n_open and openings[head][0] == now:
            key = (openings[head][1], openings[head][2])
            live[key] = live.get(key, 0) + 1
            heappush(heap, key)
            active += 1
            head += 1

        if active == 0:
            continue

        # Drop keys that are no longer covering any time from here on; each heap
        # entry is retired at most once, so this stays O(n log n) overall.
        while heap and live[heap[0]] == 0:
            heappop(heap)

        job = heap[0][1]
        nxt = marks[index + 1] if index + 1 < n_marks else now

        if timeline and timeline[-1][2] == job and timeline[-1][1] == now:
            timeline[-1] = (timeline[-1][0], nxt, job)  # coalesce adjacency
        else:
            timeline.append((now, nxt, job))

    return timeline
```
~~~

| Criterion | A |
| --- | ---: |
| Reconciliation checks even stale revisions and handles tombstones independently of order. | |
| Winner selection handles ties, simultaneous endpoints, coalescing, gaps and resumed jobs. | |
| The timeline delegates to resolve and meets the time and space bounds without scanning ticks. | |

## code-stock-import

**Prompt**

~~~text
Repair both modules for an inventory service. Keep the public APIs.
rows.events(lines) yields (event, sku, delta) tuples from a one-shot iterable of CSV text
lines with line endings. Parse with the standard excel dialect in strict mode, including
quoted commas and multiline fields. Require the header event,sku,delta in that order and
exactly three fields per record. Preserve event and sku verbatim as nonempty strings.
Delta is an optional + or - followed by 1 to 6 ASCII digits. Leading zeros are fine.
Yield it as a nonzero integer. Raise ValueError for any malformed CSV or invalid record,
including a missing header. Yield each row before reading the next record.

stock.ingest(db, lines) uses events to apply each record before reading the next.
db is a sqlite3 connection with default settings and these existing tables
    log(event TEXT PRIMARY KEY, sku TEXT, delta INTEGER)
    stock(sku TEXT PRIMARY KEY, qty INTEGER)
For each new event, record it in log and add delta to the sku's quantity (initially
zero if absent). Keep zero balances. If the result would be negative raise ValueError.
Ignore any replay of an event with the same sku and numeric delta, even within a batch.
A conflicting replay raises ValueError. Return the number of newly recorded events.

Make each import atomic. With no active transaction commit on success and leave no open
transaction on failure. Inside an existing transaction preserve the caller's pending
changes and leave it open on either outcome. On any error undo the whole import and
propagate the exception, including producer and database exceptions. Keep db usable.
Do not collect the input or copy the tables. Use parameterized SQL for data values.

Existing rows.py
def events(lines):
    next(lines)
    for line in lines:
        event, sku, change = line.strip().split(",")
        yield event, sku, int(change)

Existing stock.py
from rows import events

def ingest(db, lines):
    count = 0
    with db:
        for event, sku, change in events(iter(lines)):
            db.execute("INSERT OR IGNORE INTO log VALUES (?, ?, ?)", (event, sku, change))
            db.execute("UPDATE stock SET qty=qty+? WHERE sku=?", (change, sku))
            count += 1
    return count

Use only the Python 3.12 standard library. Return one complete fenced Python code block per file in this order: rows.py, stock.py. Begin each block with a filename comment such as '# rows.py'. Use ordinary imports between files. Return only the requested code.
~~~

### Response A

csv passed · replays passed · nested-rollback passed · stream-failure passed

~~~text
```python
# rows.py
"""Streaming reader for the inventory CSV feed.

``events`` turns a one-shot iterable of CSV text lines into
``(event, sku, delta)`` tuples.  Parsing uses the standard excel dialect in
strict mode, so quoted commas and multiline quoted fields are handled, and each
record is handed out as soon as it is complete -- before the next line is read.
"""

import csv
import re

_HEADER = ("event", "sku", "delta")
_DELTA = re.compile(r"[+-]?[0-9]{1,6}")


def events(lines):
    """Yield ``(event, sku, delta)`` for every record in ``lines``.

    ``lines`` is any one-shot iterable of CSV text lines.  The header
    ``event,sku,delta`` must be the first record; every record must hold
    exactly three fields, with nonempty ``event`` and ``sku`` and a nonzero
    delta of at most six ASCII digits (an optional sign is allowed).
    """
    reader = csv.reader(lines, strict=True)

    try:
        header = next(reader)
    except StopIteration:
        raise ValueError("empty feed: missing header row") from None
    except csv.Error as exc:
        raise ValueError("malformed header: %s" % (exc,)) from exc
    if tuple(header) != _HEADER:
        raise ValueError("bad header %r, expected %r" % (tuple(header), _HEADER))

    while True:
        try:
            row = next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            raise ValueError("malformed record: %s" % (exc,)) from exc
        yield _record(row)


def _record(row):
    """Validate one parsed CSV record and return it as a tuple."""
    if len(row) != 3:
        raise ValueError("expected 3 fields, got %d in %r" % (len(row), row))
    event, sku, raw = row
    if not event:
        raise ValueError("empty event field in %r" % (row,))
    if not sku:
        raise ValueError("empty sku field in %r" % (row,))
    return event, sku, _delta(raw)


def _delta(raw):
    """Return the numeric value of a delta field, or raise ValueError."""
    if _DELTA.fullmatch(raw) is None:
        raise ValueError("bad delta field %r" % (raw,))
    value = int(raw)
    if value == 0:
        raise ValueError("zero delta field %r" % (raw,))
    return value
```

```python
# stock.py
"""Apply an inventory feed to a SQLite database, atomically."""

import sqlite3

from rows import events

_SAVEPOINT = "_inventory_ingest"


def ingest(db, lines):
    """Apply each record of ``lines`` to ``db`` and return how many were new.

    Records are consumed lazily: each one is written before the next is read.
    A replay (an event id already in ``log`` carrying the same sku and delta)
    is ignored, while a conflicting replay raises ValueError.  On any error the
    whole import is undone and the exception propagates; a transaction already
    open on ``db`` is left open, otherwise none is left open.
    """
    nested = db.in_transaction
    if nested:
        db.execute("SAVEPOINT " + _SAVEPOINT)
    else:
        db.execute("BEGIN")

    try:
        count = 0
        for event, sku, delta in events(lines):
            if _is_replay(db, event, sku, delta):
                continue
            _apply(db, event, sku, delta)
            count += 1
    except BaseException:
        _undo(db, nested)
        raise

    if nested:
        db.execute("RELEASE " + _SAVEPOINT)
    else:
        db.commit()
    return count


def _is_replay(db, event, sku, delta):
    """True if this event was already logged identically."""
    row = db.execute(
        "SELECT sku, delta FROM log WHERE event = ?", (event,)
    ).fetchone()
    if row is None:
        return False
    if row[0] == sku and row[1] == delta:
        return True
    raise ValueError(
        "conflicting replay of event %r: logged (%r, %r), got (%r, %r)"
        % (event, row[0], row[1], sku, delta)
    )


def _apply(db, event, sku, delta):
    """Log the event and move the sku's balance by delta."""
    db.execute(
        "INSERT INTO log(event, sku, delta) VALUES (?, ?, ?)", (event, sku, delta)
    )
    row = db.execute("SELECT qty FROM stock WHERE sku = ?", (sku,)).fetchone()
    total = delta if row is None else row[0] + delta
    if total < 0:
        raise ValueError("negative stock balance for sku %r" % (sku,))
    if row is None:
        db.execute("INSERT INTO stock(sku, qty) VALUES (?, ?)", (sku, total))
    else:
        db.execute("UPDATE stock SET qty = ? WHERE sku = ?", (total, sku))


def _undo(db, nested):
    """Discard everything this import wrote, keeping the caller's work."""
    try:
        if nested:
            db.execute("ROLLBACK TO " + _SAVEPOINT)
            db.execute("RELEASE " + _SAVEPOINT)
        else:
            db.rollback()
    except sqlite3.Error:
        pass
```
~~~

| Criterion | A |
| --- | ---: |
| Reads strict CSV lazily, preserving quoted text and validating exact integer syntax. | |
| Distinguishes no-op replays from conflicts and prevents overdraw in arrival order. | |
| Isolates rollback from caller transactions even on late feed and database errors. | |

## code-cache-tests

**Prompt**

~~~text
Write a black-box unittest suite in test_cache.py for cache.Cache.
Import the class and call only its public API. Do not implement or inspect the cache.
Define discoverable unittest.TestCase methods without skips or expected failures.
They must pass on correct implementations and catch subtle defects in the contract.

Each Cache() starts empty and independent. Keys are strings, values may be any Python
value including None. Explicit now arguments are nondecreasing integer ticks per
instance. get(key, now) returns None for absent or expired keys and (version, value)
otherwise. Reading never changes the expiry time.
put(key, value, ttl, expected, now) first validates ttl. It must be a positive built-in
integer excluding booleans. Invalid ttl raises ValueError without changing state.
Expected is either a positive version integer or None. A write succeeds only when
expected equals the current live version, or when expected is None and no live entry
exists. Otherwise it returns None and changes nothing. Success returns a new version,
starting at 1 and advancing by exactly one per successful write to that key, even
across expiry. Each success replaces the value and sets expiry to now + ttl.
At the expiry tick itself the entry is already absent. Exercise interactions between
expiry, overwrites, conditional writes, validation, falsy values and different keys.

Use only the Python 3.12 standard library. Return one complete fenced Python code block per file in this order: test_cache.py. Begin each block with a filename comment such as '# test_cache.py'. Use ordinary imports between files. Return only the requested code.
~~~

### Response A

expiry passed · overwrite passed · versions passed · contracts passed

~~~text
```python
# test_cache.py

import unittest

from cache import Cache


class CacheContractTests(unittest.TestCase):
    def setUp(self):
        self.cache = Cache()

    def test_new_cache_is_empty(self):
        for key in ("missing", "", "k", "0"):
            for now in (0, 1, 10**9):
                self.assertIsNone(self.cache.get(key, now))

    def test_instances_are_independent(self):
        a = Cache()
        b = Cache()
        self.assertEqual(a.put("k", "v", 5, None, 0), 1)
        self.assertIsNone(b.get("k", 0))
        self.assertEqual(b.put("k", "v", 5, None, 0), 1)
        self.assertEqual(a.put("k", "v2", 5, 1, 1), 2)
        self.assertEqual(a.get("k", 1), (2, "v2"))
        self.assertEqual(b.get("k", 1), (1, "v"))

    def test_put_then_get_returns_version_and_value(self):
        self.assertEqual(self.cache.put("k", 42, 10, None, 100), 1)
        self.assertEqual(self.cache.get("k", 100), (1, 42))

    def test_none_value_is_stored_not_absent(self):
        self.assertEqual(self.cache.put("k", None, 10, None, 0), 1)
        result = self.cache.get("k", 0)
        self.assertIsNotNone(result)
        self.assertEqual(result, (1, None))

    def test_falsy_values_round_trip(self):
        for value in (False, 0, "", [], {}):
            with self.subTest(value=value):
                c = Cache()
                self.assertEqual(c.put("k", value, 10, None, 0), 1)
                self.assertEqual(c.get("k", 0), (1, value))

    def test_expiry_boundary_is_exact(self):
        self.assertEqual(self.cache.put("k", "v", 3, None, 10), 1)
        self.assertEqual(self.cache.get("k", 10), (1, "v"))
        self.assertEqual(self.cache.get("k", 12), (1, "v"))  # expiry tick - 1
        self.assertIsNone(self.cache.get("k", 13))  # expiry tick itself
        self.assertIsNone(self.cache.get("k", 1000))

    def test_reads_do_not_extend_expiry(self):
        self.cache.put("k", "v", 2, None, 0)
        for _ in range(5):
            self.assertEqual(self.cache.get("k", 1), (1, "v"))
        self.assertIsNone(self.cache.get("k", 2))

    def test_overwrite_replaces_value_and_resets_expiry(self):
        c = self.cache
        self.assertEqual(c.put("k", "v1", 1, None, 0), 1)  # old expiry 1
        self.assertEqual(c.put("k", "v2", 10, 1, 0), 2)    # new expiry 10
        self.assertEqual(c.get("k", 1), (2, "v2"))
        self.assertIsNone(c.get("k", 10))

    def test_expected_none_requires_no_live_entry(self):
        c = self.cache
        self.assertEqual(c.put("k", "v1", 10, None, 0), 1)
        self.assertIsNone(c.put("k", "v2", 10, None, 5))  # live entry exists
        self.assertEqual(c.get("k", 5), (1, "v1"))
        self.assertIsNone(c.get("k", 10))  # expiry not extended by failure

    def test_expected_must_match_live_version(self):
        c = self.cache
        self.assertEqual(c.put("k", "v1", 10, None, 0), 1)
        self.assertEqual(c.put("k", "v2", 10, 1, 1), 2)
        self.assertEqual(c.get("k", 1), (2, "v2"))
        self.assertIsNone(c.put("k", "v3", 10, 1, 2))  # stale expected
        self.assertEqual(c.get("k", 2), (2, "v2"))
        self.assertEqual(c.put("k", "v3", 10, 2, 3), 3)  # current expected
        self.assertEqual(c.get("k", 3), (3, "v3"))

    def test_version_advances_across_expiry(self):
        c = self.cache
        self.assertEqual(c.put("k", "v1", 1, None, 0), 1)  # expiry 1
        self.assertEqual(c.get("k", 0), (1, "v1"))
        self.assertIsNone(c.get("k", 1))
        self.assertEqual(c.put("k", "v2", 1, None, 1), 2)  # not reset to 1
        self.assertEqual(c.get("k", 1), (2, "v2"))
        self.assertIsNone(c.get("k", 2))
        self.assertEqual(c.put("k", "v3", 1, None, 2), 3)
        self.assertEqual(c.get("k", 2), (3, "v3"))

    def test_stale_expected_after_expiry_fails(self):
        c = self.cache
        self.assertEqual(c.put("k", "v1", 1, None, 0), 1)  # expiry 1
        self.assertIsNone(c.get("k", 1))
        self.assertIsNone(c.put("k", "v2", 1, 1, 1))  # no live entry -> fails
        self.assertIsNone(c.get("k", 1))
        self.assertEqual(c.put("k", "v2", 1, None, 1), 2)
        self.assertEqual(c.get("k", 1), (2, "v2"))

    def test_keys_are_independent(self):
        c = self.cache
        self.assertEqual(c.put("a", "va", 1, None, 0), 1)  # a expiry 1
        self.assertEqual(c.put("b", "vb", 5, None, 0), 1)  # b expiry 5
        self.assertIsNone(c.get("a", 1))
        self.assertEqual(c.get("b", 1), (1, "vb"))
        self.assertEqual(c.put("a", "va2", 1, None, 1), 2)
        self.assertEqual(c.get("a", 1), (2, "va2"))
        self.assertEqual(c.get("b", 1), (1, "vb"))
        self.assertIsNone(c.get("b", 5))

    def test_invalid_ttl_raises_valueerror_without_mutation(self):
        c = self.cache
        self.assertEqual(c.put("k", "v1", 5, None, 0), 1)
        expected_state = c.get("k", 1)
        bad_ttls = (0, -1, -100, True, False, 1.0, 2.5, "1", None, [], ())
        for bad_ttl in bad_ttls:
            with self.subTest(ttl=bad_ttl):
                with self.assertRaises(ValueError):
                    c.put("k", "v2", bad_ttl, None, 1)
                self.assertEqual(c.get("k", 1), expected_state)

    def test_invalid_ttl_on_absent_key_stays_absent(self):
        for bad_ttl in (0, True, -5, 3.0, "2"):
            with self.subTest(ttl=bad_ttl):
                c = Cache()
                with self.assertRaises(ValueError):
                    c.put("k", "v", bad_ttl, None, 0)
                self.assertIsNone(c.get("k", 0))


if __name__ == "__main__":
    unittest.main()
```
~~~

| Criterion | A |
| --- | ---: |
| Checks exact deadlines, reads near expiry and writes that replace the prior TTL. | |
| Pins per-key version sequences across stale writes, expiration and recreation. | |
| Covers independent keys, falsy values and invalid TTLs without inspecting internals. | |

## code-wire-resync

**Prompt**

~~~text
Implement wire.Decoder() for a continuous byte stream from a noisy sensor.
feed(chunk) takes bytes and returns a list of bytes payloads completed in this call,
in order. Accept arbitrary splits, empty inputs and multiple frames per chunk.
Instances are independent.

Discard everything before the first 0x7E delimiter. Each pair of consecutive
delimiters bounds one candidate. The closing delimiter doubles as the next opening
delimiter, even after invalid data. An empty candidate is ignored. A delimiter
ALWAYS takes priority, even immediately after an escape byte.

Within a candidate, decode the byte pairs 7D 5D and 7D 5E (hex) as single bytes
7D and 7E respectively. A dangling 7D or any other escape is invalid. Unescaped
5D and 5E are ordinary data. After unescaping, require exactly two little-endian
length bytes, that many arbitrary payload bytes (0 through 4096), then one checksum
byte. The sum of all unescaped bytes including length and checksum must be divisible
by 256. Drop invalid candidates silently and recover at the next delimiter.

Emit nothing for a candidate until its closing delimiter arrives. Retain partial
state across calls. Process in linear time with bounded buffering even for an
endless malformed candidate (under 1 MiB retained Python allocations per decoder).

Use only the Python 3.12 standard library. Return one complete fenced Python code block per file in this order: wire.py. Begin each block with a filename comment such as '# wire.py'. Use ordinary imports between files. Return only the requested code.
~~~

### Response A

fragmentation passed · corruption-and-recovery passed · noisy-stream passed · bounded-recovery passed

~~~text
```python
# wire.py
"""Incremental decoder for 0x7E-delimited frames on a noisy continuous byte stream.

Framing rules implemented here:

* ``0x7E`` is a delimiter.  Everything before the first delimiter is discarded,
  and every two successive delimiters bound exactly one candidate frame.  A
  closing delimiter immediately opens the next candidate, even when the candidate
  it closed was invalid.
* Inside a candidate, the pairs ``7D 5D`` and ``7D 5E`` decode to the single
  bytes ``7D`` and ``7E``.  A ``7D`` that is not followed by ``5D``/``5E``
  (including one that is followed by a delimiter) makes the whole candidate
  invalid: a delimiter always outranks escape handling.
* After unescaping, a candidate must be ``len_lo len_hi payload... csum`` with
  ``length = len_lo | (len_hi << 8)`` (little endian), ``0 <= length <= 4096``
  and ``sum(all unescaped bytes) % 256 == 0``.  Only the payload is emitted.

Buffering is bounded: at most ``MAX_UNESCAPED`` (4099) unescaped bytes are ever
retained, so even an endless malformed candidate cannot grow retained memory.
``feed`` runs in time linear in the size of the data handed to it, accepts
arbitrary splits (including empty ones) and may emit several payloads per call.
Decoder instances share no state, so they are independent.
"""

DELIMITER = 0x7E
ESCAPE = 0x7D
MAX_PAYLOAD = 4096

# Largest legal unescaped candidate: 2 length bytes + 4096 payload + 1 checksum.
MAX_UNESCAPED = MAX_PAYLOAD + 3

# What each escaped partner byte stands for.
_UNESCAPE = {0x5D: 0x7D, 0x5E: 0x7E}

Chunk = bytes | bytearray | memoryview


def _candidate_payload(body: bytearray, bad: bool, total: int) -> bytes | None:
    """Return the payload of one candidate, or None if it must be dropped."""
    if bad:
        return None
    size = len(body)
    if size < 3:
        return None
    length = body[0] | (body[1] << 8)
    if length > MAX_PAYLOAD or size != length + 3:
        return None
    if total & 0xFF:
        return None
    return bytes(body[2:size - 1])


class Decoder:
    """Streaming frame decoder; call :meth:`feed` with any slice of the stream."""

    __slots__ = ("_opened", "_escaped", "_body", "_total", "_bad")

    def __init__(self) -> None:
        self._opened = False      # opening delimiter seen -> candidate may run
        self._escaped = False     # previous byte was 0x7D, awaiting its partner
        self._body = bytearray()  # unescaped bytes of the candidate in progress
        self._total = 0           # running sum of _body (only mod 256 matters)
        self._bad = False         # candidate is doomed; only a delimiter matters

    def feed(self, chunk: Chunk) -> list[bytes]:
        """Consume ``chunk`` and return the payloads completed by it, in order."""
        out: list[bytes] = []
        body = self._body
        opened = self._opened
        escaped = self._escaped
        bad = self._bad
        total = self._total

        for byte in chunk:
            if byte == DELIMITER:
                if opened:
                    # A delimiter beats a pending escape: the 0x7D is dangling.
                    if escaped:
                        bad = True
                    payload = _candidate_payload(body, bad, total)
                    if payload is not None:
                        out.append(payload)
                # Close this candidate and open the next one right here.
                opened = True
                escaped = False
                bad = False
                total = 0
                del body[:]
                continue

            # Leading noise, or a candidate that can no longer be valid.
            if not opened or bad:
                continue

            if escaped:
                escaped = False
                plain = _UNESCAPE.get(byte)
                if plain is None:
                    bad = True
                    total = 0
                    del body[:]
                    continue
                byte = plain
            elif byte == ESCAPE:
                escaped = True
                continue

            body.append(byte)
            total += byte
            if len(body) > MAX_UNESCAPED:
                # No legal frame can be this long; stop buffering it.
                bad = True
                total = 0
                del body[:]

        self._opened = opened
        self._escaped = escaped
        self._bad = bad
        self._total = total
        return out
```
~~~

| Criterion | A |
| --- | ---: |
| Tracks synchronization, escapes and completion across chunk boundaries. | |
| Rejects invalid encodings, length mismatches and damaged checksums without losing the next frame. | |
| Keeps bounded state and processes each byte in amortized constant time. | |

## code-reversible-circuit

**Prompt**

~~~text
Implement circuit.Circuit(n) for interactive debugging of n binary signals
numbered 0 through n-1. Start with no constraints. Provide three instance methods.
Inputs always have valid indices and bits. Operations arrive online.

push(a, b, bit) records a wire requiring signal[a] XOR signal[b] == bit.
Record every wire, including redundant, parallel, contradictory and self wires.
pop() removes exactly the most recently pushed remaining wire. Raise IndexError
if none remain. Both update methods return None on success.

relation(a, b) queries the current undirected graph of wires. Return None if a and b
are disconnected, even if one or both components are inconsistent. Otherwise return
-1 if their connected component has no assignment satisfying every wire. In a
consistent component return the implied XOR, 0 or 1. Include self queries.

Support up to 100,000 signals and 200,000 operations in O(log n) amortized time
per operation or better and O(n + active wires) storage. Undo must work across
interleaved queries, conflicts and new branches of edits.

Use only the Python 3.12 standard library. Return one complete fenced Python code block per file in this order: circuit.py. Begin each block with a filename comment such as '# circuit.py'. Use ordinary imports between files. Return only the requested code.
~~~

### Response A

local-conflicts passed · undo-and-branch passed · graph-oracle passed · large-branches passed

~~~text
```python
# circuit.py
"""Interactive debugging of ``n`` binary signals numbered 0 .. n-1.

Model
-----
``push(a, b, bit)`` records the wire ``signal[a] XOR signal[b] == bit``.
Every wire is recorded, including redundant, parallel, contradictory and self
wires, because ``pop()`` removes exactly the most recently pushed *remaining*
wire: the wire collection behaves as a LIFO undo stack.
``relation(a, b)`` inspects the current undirected graph of the surviving
wires and reports connectivity plus the implied XOR.

Data structures
---------------
A weighted union-find forest over the signals keeps four parallel arrays:

``_parent[i]``  parent of ``i`` (``i`` itself when ``i`` is a root),
``_parity[i]``  ``value(i) XOR value(parent(i))`` for non-roots (0 for roots),
``_size[i]``    number of nodes in the tree rooted at ``i`` (meaningful for roots),
``_bad[i]``     1 when the component rooted at ``i`` is unsatisfiable.

A wire joins the two roots of ``a`` and ``b``; the parity that has to be stored
on the merged edge is ``t = parity(a) XOR parity(b) XOR bit``, which is the same
value whichever root becomes the child.  If the two ends already share a root the
wire only tests a constraint: it either confirms it or flags the component as
unsatisfiable.  Contradictory wires never split connectivity, so ``relation`` can
still distinguish "disconnected" (None) from "inconsistent" (-1).

Undo
----
Every ``push`` appends exactly one 4-tuple undo record ``(child, keep, size, bad)``
whose inverse replay (``parent[child] = child``, ``parity[child] = 0``,
``size[keep] = size``, ``bad[keep] = bad``) restores the exact previous state.
Since ``pop`` consumes the records in LIFO order and each record is a perfect
inverse of the change it logged, the structure is restored bit for bit no matter
how queries, contradictions and new edit branches are interleaved.  The log length
equals the number of live wires, so storage stays O(n + active wires).

Complexity: union by size with no path compression bounds the forest height by
log2(n), hence push / pop / relation run in O(log n) worst case per operation
(with a tiny O(1) amortised part for the log bookkeeping), and memory is
O(n + active wires).  Standard library only.
"""


class Circuit:
    """``n`` binary signals with XOR wires on a stack (``push`` / ``pop``)."""

    __slots__ = ("_n", "_parent", "_parity", "_size", "_bad", "_stack")

    def __init__(self, n: int) -> None:
        n = int(n)
        if n < 0:
            raise ValueError("n must be non-negative")
        self._n = n
        self._parent = list(range(n))
        self._parity = bytearray(n)          # XOR to parent (0 for roots)
        self._size = [1] * n                 # tree size, meaningful at roots
        self._bad = bytearray(n)              # 1 => component unsatisfiable
        self._stack = []                      # undo log, one record per wire

    # ------------------------------------------------------------------
    def push(self, a: int, b: int, bit: int) -> None:
        """Add the wire ``signal[a] XOR signal[b] == bit`` (always recorded)."""
        parent = self._parent
        parity = self._parity
        size = self._size
        bad = self._bad

        # root of a, together with the XOR of a with that root
        ra = a
        pa = 0
        p = parent[ra]
        while p != ra:
            pa ^= parity[ra]
            ra = p
            p = parent[ra]

        # root of b, together with the XOR of b with that root
        rb = b
        pb = 0
        p = parent[rb]
        while p != rb:
            pb ^= parity[rb]
            rb = p
            p = parent[rb]

        if ra == rb:
            # Same component: the wire is a redundant consistency check.
            old_bad = bad[ra]
            if (pa ^ pb) != bit:
                bad[ra] = 1
            # Undo record: nothing structural changed, only ``bad`` may have.
            self._stack.append((ra, ra, size[ra], old_bad))
            return None

        # Different components: merge them, parity of the merged edge is t
        # whichever end is kept as the new root.
        t = pa ^ pb ^ bit
        if size[ra] < size[rb]:
            child, keep = ra, rb
        else:
            child, keep = rb, ra
        old_size = size[keep]
        old_bad = bad[keep]
        parent[child] = keep
        parity[child] = t
        size[keep] = old_size + size[child]
        bad[keep] = old_bad | bad[child]
        self._stack.append((child, keep, old_size, old_bad))
        return None

    # ------------------------------------------------------------------
    def pop(self) -> None:
        """Remove the most recently pushed wire that is still present."""
        stack = self._stack
        if not stack:
            raise IndexError("pop from an empty wire stack")
        child, keep, old_size, old_bad = stack.pop()
        parent = self._parent
        parent[child] = child                 # detach (and un-root the child)
        self._parity[child] = 0               # roots always carry parity 0
        self._size[keep] = old_size
        self._bad[keep] = old_bad
        return None

    # ------------------------------------------------------------------
    def relation(self, a: int, b: int):
        """None (disconnected), -1 (inconsistent) or the implied XOR (0/1)."""
        parent = self._parent
        parity = self._parity

        ra = a
        pa = 0
        p = parent[ra]
        while p != ra:
            pa ^= parity[ra]
            ra = p
            p = parent[ra]

        rb = b
        pb = 0
        p = parent[rb]
        while p != rb:
            pb ^= parity[rb]
            rb = p
            p = parent[rb]

        if ra != rb:
            return None                        # disconnected, consistency aside
        if self._bad[ra]:
            return -1                           # component cannot be satisfied
        return pa ^ pb
```
~~~

| Criterion | A |
| --- | ---: |
| Maintains XOR relationships and isolates contradictions to connected components. | |
| Restores prior state on every pop, including redundant and conflicting wires. | |
| Handles deep online edit histories without rebuilding or traversing the graph per operation. | |
