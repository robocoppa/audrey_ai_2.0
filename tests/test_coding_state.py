"""Exercise the hidden checks against small independent solutions and broken variants."""
from pathlib import Path

import pytest

_INVENTORY = """
class Ledger:
    def __init__(self, stock):
        self.free, self.holds, self.seen = dict(stock), {}, {}

    def available(self):
        return self.free.copy()

    def apply(self, commands):
        free = self.free.copy()
        holds = self.holds.copy()
        seen = self.seen.copy()
        for op, action, key, items in commands:
            if not op or not key or any(type(q) is not int or q <= 0 for q in items.values()):
                raise ValueError
            record = action, key, items.copy()
            if op in seen:
                if record != seen[op]:
                    raise ValueError
                continue
            seen[op] = record
            if action == "hold" and items and key not in holds:
                for sku, q in items.items():
                    if free.get(sku, 0) < q:
                        raise ValueError
                    free[sku] -= q
                holds[key] = items.copy()
            elif action in ("ship", "cancel") and not items and holds.get(key):
                if action == "cancel":
                    for sku, q in holds[key].items():
                        free[sku] += q
                holds[key] = None
            else:
                raise ValueError
        self.free, self.holds, self.seen = free, holds, seen
        return self.available()
"""

_REVISIONS = """
def resolve(feed):
    history = {}
    for job, revision, *values in feed:
        row = tuple(values)
        if history.setdefault(job, {}).setdefault(revision, row) != row:
            raise ValueError
    return {job: versions[max(versions)] for job, versions in history.items()
            if versions[max(versions)][0] is not None}
"""

_TIMELINE = """
import heapq
from revisions import resolve

def assign(feed):
    events = []
    for job, (start, end, rank) in resolve(feed).items():
        events.extend([(start, 1, -rank, job), (end, 0, -rank, job)])
    active, heap, spans = set(), [], []
    for t, add, weight, job in sorted(events):
        if heap and t > last:
            winner = heap[0][1]
            if spans and spans[-1][1:] == (last, winner):
                last = spans.pop()[0]
            spans.append((last, t, winner))
        if add:
            active.add(job)
            heapq.heappush(heap, (weight, job))
        else:
            active.remove(job)
        while heap and heap[0][1] not in active:
            heapq.heappop(heap)
        last = t
    return spans
"""


@pytest.mark.parametrize(("name", "files", "target", "before", "after", "failed"), [
    ("code-reservation-ledger", {"inventory.py": _INVENTORY}, "inventory.py",
     "seen = self.seen.copy()", "seen = self.seen", "rollback"),
    ("code-priority-timeline", {"revisions.py": _REVISIONS, "timeline.py": _TIMELINE}, "timeline.py",
     "weight, job))", "-weight, job))", "differential"),
])
def test_state_checks(monkeypatch, name, files, target, before, after, failed):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "evals"))
    from cases.coding_state import CASES
    from eval_coding import run_checks

    case, = [case for case in CASES if case["name"] == name]
    assert run_checks(case, files) == dict.fromkeys(case["checks"], "")
    broken = {**files, target: files[target].replace(before, after)}
    assert run_checks(case, broken)[failed]
