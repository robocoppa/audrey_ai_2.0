"""Stateful coding challenges with independent, offline behavioral checks."""

_LEDGER = """from inventory import Ledger

def reject(batch):
    before = ledger.available().copy()
    try:
        ledger.apply(batch)
    except ValueError:
        assert ledger.available() == before
    else:
        raise AssertionError("accepted an invalid batch")

ledger = Ledger({"tea": 4, "milk": 2})
"""

_TIMELINE = """from revisions import resolve
from timeline import assign
"""

CASES = [
    {
        "name": "code-reservation-ledger",
        "files": ["inventory.py"],
        "prompt": """Implement Ledger(stock) in inventory.py for a single-threaded warehouse.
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
propagate and leave balances, holds and replay history exactly as before the batch.""",
        "checks": {
            "lifecycle": _LEDGER + """
assert ledger.apply(iter([("a", "hold", "one", {"tea": 3, "milk": 2}),
                          ("b", "hold", "two", {"tea": 1})])) == {"tea": 0, "milk": 0}
reject([("c", "hold", "three", {"tea": 1})])
assert ledger.apply([("d", "cancel", "two", {}), ("e", "ship", "one", {})]) == {"tea": 1, "milk": 0}
reject([("f", "cancel", "one", {})])
reject([("g", "hold", "two", {"tea": 1})])
assert ledger.apply([]) == {"tea": 1, "milk": 0}
""",
            "replay": _LEDGER + """
stock = {"tea": 4, "milk": 2}
ledger = Ledger(stock)
stock.clear()
items = {"tea": 1, "milk": 2}
command = ("a", "hold", "one", items)
snapshot = ledger.apply([command, command])
assert items == {"tea": 1, "milk": 2}
items.clear()
snapshot.clear()
ledger.available().clear()
assert ledger.available() == {"tea": 3, "milk": 0}
close = ("b", "cancel", "one", {})
ledger.apply([close])
assert ledger.apply([("a", "hold", "one", {"milk": 2, "tea": 1}), close]) == {"tea": 4, "milk": 2}
reject([("a", "hold", "other", {"tea": 1, "milk": 2})])
reject([("a", "hold", "one", {"tea": True, "milk": 2})])
""",
            "rollback": _LEDGER + """
ledger.apply([("a", "hold", "one", {"milk": 2})])
cancel = ("b", "cancel", "one", {})
reject([cancel, ("c", "hold", "two", {"milk": 1}), ("c", "hold", "three", {"tea": 1})])
def interrupted():
    yield cancel
    raise RuntimeError("upstream")
try:
    ledger.apply(interrupted())
except RuntimeError as exc:
    assert str(exc) == "upstream"
else:
    raise AssertionError("swallowed producer error")
assert ledger.available() == {"tea": 4, "milk": 0}
assert ledger.apply([("b", "ship", "one", {}), ("c", "hold", "two", {"tea": 4})]) == {"tea": 0, "milk": 0}
""",
            "validation": _LEDGER + """
for qty in (0, -1, True, 1.0, "2", 5):
    reject([("a", "hold", "one", {"tea": qty})])
for items in ({}, {"missing": 1}, {"tea": 1, "milk": 3}):
    reject([("a", "hold", "one", items)])
reject([("a", "cancel", "one", {})])
ledger.apply([("a", "hold", "one", {"tea": 2})])
reject([("b", "return", "one", {})])
reject([("b", "ship", "one", {"tea": 2})])
reject([("a", "hold", "one", {"tea": 1})])
assert ledger.apply([("b", "cancel", "one", {})]) == {"tea": 4, "milk": 2}
""",
        },
        "rubric": [
            "Free and held units remain consistent through shipping, cancellation and rejection.",
            "Replay uses a stable payload snapshot and distinguishes invalid values from equal integers.",
            "The transaction boundary protects all mutable state, including on an input iterator error.",
        ],
    },
    {
        "name": "code-priority-timeline",
        "files": ["revisions.py", "timeline.py"],
        "prompt": """Build a scheduling library in two modules. A feed is a finite, possibly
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
O(n log n) time and O(n) space independent of the time range.""",
        "checks": {
            "revisions": _TIMELINE + """
feed = [("z", 9, None, None, None), ("a", 4, -2, 4, 1), ("z", 3, 1, 7, 8),
        ("a", 3, None, None, None), ("a", 4, -2, 4, 1)]
assert resolve(iter(feed)) == {"a": (-2, 4, 1)}
assert assign(iter(feed)) == [(-2, 4, "a")]
for fn in (resolve, assign):
    try:
        fn(feed + [("z", 3, 1, 7, 2)])
    except ValueError:
        continue
    raise AssertionError("missed conflicting old revision")
""",
            "boundaries": _TIMELINE + """
assert assign([]) == []
feed = [("b", 1, -4, 7, -2), ("a", 0, -1, 2, -2), ("c", 2, 2, 4, 0),
        ("d", 1, 0, 6, -3), ("e", 1, 8, 9, 1), ("x", 1, -4, -1, -2)]
before = feed.copy()
assert assign(feed) == [(-4, -1, "b"), (-1, 2, "a"), (2, 4, "c"), (4, 7, "b"), (8, 9, "e")]
assert feed == before
""",
            "differential": _TIMELINE + """
from random import Random
rng = Random(705)
for trial in range(80):
    feed, ticks = [], {}
    for job in "abcdefghi":
        for revision in range(rng.randrange(1, 6)):
            start = rng.randrange(-12, 10)
            payload = (start, rng.randrange(start+1, 13), rng.randrange(-2, 3))
            if rng.randrange(5) == 0:
                payload = (None, None, None)
            feed.append((job, revision, *payload))
        start, end, priority = payload
        if start is not None:
            for t in range(start, end):
                ticks.setdefault(t, []).append((-priority, job))
    expected = []
    for t in sorted(ticks):
        job = min(ticks[t])[1]
        if expected and expected[-1][1:] == (t, job):
            expected[-1] = (expected[-1][0], t+1, job)
        else:
            expected.append((t, t+1, job))
    feed.extend(feed[:3])
    rng.shuffle(feed)
    assert assign(iter(feed)) == expected, trial
""",
            "nested": _TIMELINE + """
n = 12000
feed = [(str(i), 0, i, 2*n-i, i) for i in range(n)]
expected = [(i, i+1, str(i)) for i in range(n-1)] + [(n-1, n+1, str(n-1))]
expected.extend((2*n-i-1, 2*n-i, str(i)) for i in reversed(range(n-1)))
assert assign(feed) == expected
""",
        },
        "rubric": [
            "Reconciliation checks even stale revisions and handles tombstones independently of order.",
            "Winner selection handles ties, simultaneous endpoints, coalescing, gaps and resumed jobs.",
            "The timeline delegates to resolve and meets the time and space bounds without scanning ticks.",
        ],
    },
]
