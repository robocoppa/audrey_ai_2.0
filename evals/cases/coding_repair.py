"""Maintenance prompts. Starter files are visible to the model, check groups are held out."""

from textwrap import indent

_BATCH = '''import asyncio

async def load_many(fetch, keys, limit=4):
    values = await asyncio.gather(*(fetch(k) for k in keys), return_exceptions=True)
    return [None if isinstance(v, Exception) else v for v in values]
'''

_LAYERS = '''def overlay(base, changes):
    out = base.copy()
    for key, value in changes.items():
        if isinstance(value, dict):
            out[key] = overlay(out.get(key, {}), value)
        else:
            out[key] = value or out.get(key)
    return out
'''

_PROFILES = '''from layers import overlay

def resolve(profiles, name):
    spec = profiles[name]
    parent = spec.get("extends")
    base = resolve(profiles, parent) if parent else {}
    return overlay(base, spec.get("settings", {}))
'''


def _batch_check(body: str) -> str:
    return (
        "import asyncio\nfrom batch import load_many\n\nasync def check():\n"
        + indent(body.strip("\n"), "    ")
        + "\n\nasyncio.run(check())\n"
    )


CASES = [
    {
        "name": "code-batch-fetch",
        "files": ["batch.py"],
        "prompt": """Repair batch.py for a service that fetches many records concurrently.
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
""" + _BATCH,
        "checks": {
            "coalescing": _batch_check("""
seen = []
released = asyncio.Event()
async def fetch(key):
    seen.append(key)
    if key == "y":
        released.set()
    if key == "x":
        await released.wait()
    return [key]
for invalid in (0, -1, True, 1.5):
    keys = iter([7])
    try:
        await load_many(fetch, keys, invalid)
    except ValueError:
        assert next(keys) == 7
    else:
        raise AssertionError("invalid limit accepted")
assert await load_many(fetch, []) == []
out = await asyncio.wait_for(load_many(fetch, iter(["x", "y", "x"])), 2)
assert out == [["x"], ["y"], ["x"]] and out[0] is out[2]
assert (await load_many(fetch, ["x"]))[0] is not out[0]
assert sorted(seen) == ["x", "x", "y"]
"""),
            "failure-isolation": _batch_check("""
from collections import Counter
calls = Counter()
data = TimeoutError("data")
async def fetch(k):
    calls[k] += 1
    if k == 1 or k == 2 and calls[k] == 1:
        raise TimeoutError
    if k == 3:
        raise ValueError
    return data if k == 4 else False
out = await load_many(fetch, [1, 2, 3, 4, 5, 2, 1], limit=2)
assert out == [None, False, None, data, False, False, None] and out[3] is data
assert calls == {1: 2, 2: 2, 3: 1, 4: 1, 5: 1}
"""),
            "parallelism": _batch_check("""
for bound in (1, 3, 4):
    started = asyncio.Event()
    active = peak = 0
    async def fetch(k):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == bound:
            started.set()
        await started.wait()
        await asyncio.sleep(0)
        active -= 1
        return k
    opts = {} if bound == 4 else {"limit": bound}
    assert await asyncio.wait_for(load_many(fetch, range(12), **opts), 2) == list(range(12))
    assert peak == bound
"""),
            "cancellation": _batch_check("""
for by_caller in (False, True):
    active = set()
    ready, blocked = asyncio.Event(), asyncio.Event()
    bystander = asyncio.create_task(blocked.wait())
    async def fetch(k):
        active.add(k)
        try:
            if len(active) == 2:
                ready.set()
            await ready.wait()
            if k == 0 and not by_caller:
                raise asyncio.CancelledError
            await blocked.wait()
        finally:
            await asyncio.sleep(0)
            active.remove(k)
    job = asyncio.create_task(load_many(fetch, [0, 1], 2))
    await asyncio.wait_for(ready.wait(), 2)
    if by_caller:
        job.cancel()
    try:
        await asyncio.wait_for(job, 2)
    except asyncio.CancelledError:
        assert job.cancelled() and not active and not bystander.done()
    else:
        raise AssertionError("batch swallowed cancellation")
    blocked.set()
    await bystander
"""),
        },
        "rubric": [
            "Preserves input order and per-call result identity across duplicate keys.",
            "Separates raised failures from returned data and retries only once per timed-out key.",
            "Bounds parallel fetches and drains its own work on both kinds of cancellation.",
        ],
    },
    {
        "name": "code-profile-merge",
        "files": ["layers.py", "profiles.py"],
        "prompt": """Upgrade two Python modules for a configuration service. Preserve both public APIs.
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
""" + _LAYERS + "\nExisting profiles.py\n" + _PROFILES,
        "checks": {
            "overlay": '''from layers import overlay
from copy import deepcopy
drop = {"$delete": True}
base = {"a": [1], "b": {"x": 1, "y": 2}, "c": 7, "d": 8, "q": 1}
delta = {"b": {"x": drop, "y": 0}, "c": {"a": drop}, "d": None, "e": [drop],
         "q": False, "r": {"$delete": True, "more": 2}, "s": {"$delete": 1}}
old = deepcopy((base, delta))
out = overlay(base, delta)
assert out == {"a": [1], "b": {"y": 0}, "c": {}, "d": None, "e": [drop],
               "q": False, "r": {"$delete": True, "more": 2}, "s": {"$delete": 1}}
assert out["q"] is False
out["a"].append(2)
out["e"][0].clear()
out["b"].clear()
assert (base, delta) == old
''',
            "inheritance": '''from profiles import resolve
graph = {
    "root": {"settings": {"x": 1, "z": [1], "q": 5}},
    "left": {"extends": "root", "settings": {"x": 2, "q": 3}},
    "right": {"extends": ["root"], "settings": {"z": {"$delete": True}, "q": 4}},
    "child": {"extends": ["left", "right", "left"], "settings": {"w": []}},
}
assert resolve(graph, "left") == {"x": 2, "z": [1], "q": 3}
out = resolve(graph, "child")
assert out == {"x": 2, "q": 4, "w": []}
out["w"].append(1)
assert graph["child"]["settings"]["w"] == []
''',
            "graph-errors": '''from profiles import resolve
graph = {"a": {"extends": ["ok", "b"]}, "ok": {}, "b": {"extends": "c"},
         "c": {"extends": ["ok", "b"]}, "d": {"extends": "gone"}}
assert resolve(graph, "ok") == {}
for start, kind, detail in (("a", ValueError, ("b", "c", "b")), ("d", KeyError, "gone")):
    try:
        resolve(graph, start)
    except kind as exc:
        assert exc.args == (detail,)
    else:
        raise AssertionError("invalid graph accepted")
''',
            "deep-chain": '''from profiles import resolve
import sys
limit = sys.getrecursionlimit()
graph = {"0": {"settings": {"origin": True}}}
for i in range(1, 5000):
    graph[str(i)] = {"extends": str(i-1), "settings": {"end": i}}
assert resolve(graph, "4999") == {"origin": True, "end": 4999}
assert sys.getrecursionlimit() == limit
''',
        },
        "rubric": [
            "Merges recursively without mutating inputs, retaining sentinels inside atomic lists.",
            "Preserves single inheritance and handles repeated ancestors, overrides and deletions.",
            "Traverses deep graphs iteratively with clear missing-name and cycle diagnostics.",
        ],
    },
]
