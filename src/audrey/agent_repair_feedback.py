"""Evidence from disposable Python trials. Never a source revision or proof of progress."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator


def _digest(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def candidate_id(files: dict, changes: dict) -> str:
    """Compare effective edits on one immutable head, regardless of the tool syntax."""
    return _digest({path: content for path, content in changes.items() if files.get(path) != content})


def _change(path: str, old: str, new: str) -> dict:
    # A common prefix and suffix give a linear-time bounding range, even
    # for repetitive files. Preserve only a short excerpt of the attempt.
    before, after = old.splitlines(keepends=True), new.splitlines(keepends=True)
    first = 0
    while first < min(len(before), len(after)) and before[first] == after[first]:
        first += 1
    while first < min(len(before), len(after)) and before[-1] == after[-1]:
        before.pop()
        after.pop()
    attempted = "".join(after[first:])
    return {"path": path, "start_line": first + 1, "original_lines": len(before) - first,
            "attempted_excerpt": attempted[:480], "clipped": len(attempted) > 480}


def _outcome(check: str, result: dict) -> str:
    # Guest prints, changing exception messages, timing and offsets shifted
    # by an implementation edit cannot buy more attempts. Reaching a new
    # assertion in a fixed test, even in the same method, can be useful.
    sites = sorted((i["test_id"], i["kind"], i["exception"], i["path"] or "",
                    i["line"] if i["path"] == i["test_id"].partition("::")[0] else 0)
                   for i in result.get("issues", ()))
    return _digest([check, result["status"], result["failures"], result["errors"], sites])


def failed_trial(files: dict, changes: dict, reason: str, *, suite: dict, acceptance: dict | None,
                 independent: dict | None, reviewer_source: str | None = None) -> dict:
    """Keep a bounded private description, never the console or the runnable proposal."""
    checks = []
    for name, result in (("suite", suite), ("acceptance", acceptance), ("independent", independent)):
        if result is None:
            continue
        issues = []
        for issue in result.get("issues", ())[:3]:
            path, line = issue["path"], issue["line"]
            entry = {"test_id": issue["test_id"][:200], "path": path, "line": line,
                     "exception": issue["exception"], "message": issue["message"][:240]}
            # The independent overlay can have an entirely different test at
            # the same path. Never attribute its failure to the builder.
            source = (reviewer_source if name == "independent" and path == "test_acceptance.py"
                      else changes.get(path, files.get(path)))
            if source and line:
                lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
                if line <= len(lines):
                    entry["statement"] = lines[line - 1].strip()[:240]
            issues.append(entry)
        checks.append({"check": name, "status": result["status"], "tests_run": result["tests_run"],
                       "failures": result["failures"], "errors": result["errors"], "issues": issues})
    return {
        "candidate": candidate_id(files, changes),
        "outcome": _outcome(checks[-1]["check"], independent or acceptance or suite),
        "detail": reason,
        "changes": [_change(p, files.get(p, ""), changes[p]) for p in sorted(changes)[:4]],
        "checks": checks,
    }


def trial_context(trials: tuple[dict, ...]) -> list[dict]:
    return [{k: trial[k] for k in ("changes", "checks", "detail")} for trial in trials[-2:]]


def new_finding(trial: dict, baseline: dict, *, independent: bool) -> bool:
    check = trial["checks"][-1]
    if check["status"] != "failed" or not check["issues"]:
        return False
    origin = "independent" if independent else "acceptance" if baseline["preset"] == "python-acceptance" else "suite"
    return trial["outcome"] != _outcome(origin, baseline)


def refinement_evidence(trials: tuple[dict, ...], baseline: dict, *, independent: bool) -> Iterator[tuple[dict, ...]]:
    """A later failure or two different sites that failed in isolation merit a combined trial."""
    def sites(trial):
        return {(change["path"], change["start_line"]) for change in trial["changes"]}

    for i in reversed(range(len(trials))):
        trial = trials[i]
        check = trial["checks"][-1]
        if check["status"] != "failed" or not check["issues"]:
            continue
        if new_finding(trial, baseline, independent=independent):
            yield (trial,)
            continue
        for prior in reversed(trials[:i]):
            if prior["outcome"] == trial["outcome"] and sites(prior).isdisjoint(sites(trial)):
                yield prior, trial
                break
