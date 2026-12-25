"""Prove that the maintenance checks distinguish broken starters from working repairs."""

from pathlib import Path

import pytest

_FIXED = {
    "batch.py": """import asyncio

async def load_many(fetch, keys, limit=4):
    if type(limit) is not int or limit <= 0:
        raise ValueError
    keys = list(keys)
    slots = asyncio.Semaphore(limit)

    async def attempt(key):
        async with slots:
            try:
                try:
                    return await fetch(key)
                except TimeoutError:
                    return await fetch(key)
            except Exception:
                return None

    jobs = {key: asyncio.create_task(attempt(key)) for key in dict.fromkeys(keys)}
    try:
        await asyncio.gather(*jobs.values())
    except asyncio.CancelledError:
        for task in jobs.values():
            task.cancel()
        await asyncio.gather(*jobs.values(), return_exceptions=True)
        raise
    return [jobs[key].result() for key in keys]
""",
    "layers.py": """from copy import deepcopy

def overlay(base, changes):
    out = deepcopy(base)
    for key, value in changes.items():
        if not isinstance(value, dict):
            out[key] = deepcopy(value)
        elif len(value) == 1 and value.get("$delete") is True:
            out.pop(key, None)
        else:
            old = out.get(key)
            out[key] = overlay(old if isinstance(old, dict) else {}, value)
    return out
""",
    "profiles.py": """from layers import overlay

def resolve(profiles, name):
    result, active = {}, {}
    done, path, stack = set(), [], [(name, False)]
    while stack:
        key, closing = stack.pop()
        if key in done:
            continue
        if closing:
            result = overlay(result, profiles[key].get("settings", {}))
            done.add(key)
            del active[key]
            path.pop()
            continue
        if key in active:
            raise ValueError(tuple(path[active[key]:] + [key]))
        active[key] = len(path)
        path.append(key)
        parents = profiles[key].get("extends", [])
        if isinstance(parents, str):
            parents = [parents]
        stack.append((key, True))
        stack.extend((parent, False) for parent in reversed(parents))
    return result
""",
}


@pytest.mark.parametrize("index", [0, 1], ids=["batch", "profiles"])
def test_repair_checks(monkeypatch, index):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "evals"))
    from cases.coding_repair import _BATCH, _LAYERS, _PROFILES, CASES
    from eval_coding import run_checks

    case = CASES[index]
    original = {"batch.py": _BATCH, "layers.py": _LAYERS, "profiles.py": _PROFILES}
    starter = {name: original[name] for name in case["files"]}
    assert all(source in case["prompt"] for source in starter.values())
    failures = run_checks(case, starter)
    assert failures.keys() == case["checks"].keys() and all(failures.values())
    fixed = run_checks(case, {name: _FIXED[name] for name in case["files"]})
    assert fixed == dict.fromkeys(case["checks"], "")
