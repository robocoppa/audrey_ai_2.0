"""Read-only Tower report. Run inside the backend with python -m audrey.agent_performance."""

from __future__ import annotations

import datetime as dt
import math
import re
import sqlite3
import sys
from pathlib import Path

import httpx
from prometheus_client.parser import text_string_to_metric_families

from audrey.agent_history_stats import history_lines
from audrey.config import get_config

_METRICS = "http://127.0.0.1:8000/metrics"
_CONTESTED = (("interactive", "chat"), ("background", "share"), ("background", "aging"))


def runtime_lines(text: str) -> list[str]:
    """Read the running process's counters. The CLI's own registry is empty."""
    values = {}
    models = set()
    placements = set()
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if not sample.name.startswith(("audrey_gpu_", "audrey_local_admission_wait_",
                                           "audrey_agent_", "audrey_model_load_", "process_start_time_")):
                continue
            if not math.isfinite(sample.value) or sample.value < 0:
                raise ValueError("Invalid counter")
            values[sample.name, frozenset(sample.labels.items())] = sample.value
            if sample.name == "audrey_model_load_seconds_count":
                models.add(sample.labels["model"])
            if sample.name == "audrey_gpu_residency_checks_total":
                placements.add(sample.labels["model"])

    def read(metric: str, **labels: str) -> float:
        # Labeled counters are absent until their first use.
        return values.get((metric, frozenset(labels.items())), 0.0)

    target = read("audrey_gpu_background_share_target")
    if not 0 < target < 1:
        raise ValueError("Missing running scheduler configuration")
    start = read("process_start_time_seconds")
    since = dt.datetime.fromtimestamp(start, dt.UTC).strftime("%Y-%m-%d %H:%M UTC") if start else "backend start"
    lines = [f"Audrey since {since}"]

    def turns(workload: str) -> float:
        return sum(read("audrey_gpu_slot_turns_total", workload=workload, reason=reason)
                   for reason in ("free", "alone", "chat", "share", "aging"))

    def contested(metric: str, workload: str | None = None) -> float:
        return sum(read(metric, workload=kind, reason=reason) for kind, reason in _CONTESTED
                   if workload is None or kind == workload)

    count = contested("audrey_gpu_slot_turns_total")
    seconds = contested("audrey_gpu_slot_seconds_total")
    background = contested("audrey_gpu_slot_seconds_total", "background")
    longest = read("audrey_gpu_contested_streak_max")
    aging = read("audrey_gpu_slot_turns_total", workload="background", reason="aging")
    lines.append(f"Finished GPU turns · {turns('interactive'):.0f} interactive · {turns('background'):.0f} background")
    lines.append(f"  Both queues waiting · {count:.0f} finished · longest sequence {longest:.0f} · {aging:.0f} due to aging")
    share = f"{background / seconds:.1%} ({background:.1f}s of {seconds:.1f}s)" if seconds else "no contested time yet"
    lines.append(f"Background share of contested time · {share} · target {target:.1%}")
    if longest < 2:
        lines.append("No consecutive contested turns yet. Wait for overlapping work before tuning.")

    def timing(metric: str, **labels: str) -> str:
        calls = read(metric + "_count", **labels)
        if not calls:
            return "no samples"
        total = read(metric + "_sum", **labels)
        fast = read(metric + "_bucket", le="5.0", **labels)
        return f"{calls:.0f} {'call' if calls == 1 else 'calls'} · {total / calls:.2f}s mean · {total:.2f}s total · {calls - fast:.0f} over 5s"

    queue = timing("audrey_local_admission_wait_seconds", stage="gpu", workload="interactive")
    lines.append(f"Interactive GPU queue wait · {queue}")
    lines.append(f"  All time waiting behind background work · {timing('audrey_gpu_background_wait_seconds')}")
    lines.append(f"    Of that, initial wait on arrival · {timing('audrey_gpu_background_block_seconds')}")
    lines.append("Local Ollama load time (includes warm calls)" if models else "Local Ollama load time · no samples")
    for model in sorted(models):
        label = model if re.fullmatch(r"[a-zA-Z0-9._:/-]{1,160}", model) else "other"
        for workload in ("interactive", "background"):
            if read("audrey_model_load_seconds_count", model=model, workload=workload):
                duration = timing("audrey_model_load_seconds", model=model, workload=workload)
                lines.append(f"  {label} · {workload} · {duration}")
    if placements:
        lines.append("Ollama placement before requests · since backend start")
    for model in sorted(placements):
        label = model if re.fullmatch(r"[a-zA-Z0-9._:/-]{1,160}", model) else "other"
        checks = {
            state: read("audrey_gpu_residency_checks_total", model=model, placement=state, action="retain")
            for state in ("gpu", "cold", "partial", "cpu", "unknown")
        }
        releases = 0
        for state in ("partial", "cpu"):
            count = read("audrey_gpu_residency_checks_total", model=model,
                         placement=state, action="release")
            checks[state] += count
            releases += count
        lines.append(
            f"  {label} · {checks['gpu']:.0f} fully on GPU · {checks['cold']:.0f} absent · "
            f"{checks['partial']:.0f} split · {checks['cpu']:.0f} CPU · {checks['unknown']:.0f} unknown · "
            f"{releases:.0f} {'release' if releases == 1 else 'releases'} requested"
        )
    reasons = {
        "length": "hit output limit", "empty": "empty", "oversized": "oversized", "invalid": "invalid",
        "unoffered_tool": "unavailable tool requests",
    }
    stages = {"title": "optional title", "plan": "Plan", "research": "Work", "review": "Review"}
    metric = "audrey_agent_discarded_replies_total"

    def total(reason: str) -> float:
        # Older backends only reported a reason.
        return read(metric, reason=reason) + sum(read(metric, reason=reason, stage=key) for key in stages)

    discarded = " · ".join(f"{total(kind):.0f} {label}" for kind, label in reasons.items())
    answered = read("audrey_agent_skipped_questions_total", reason="answered")
    reviewed = read("audrey_agent_skipped_questions_total", reason="review")
    lines.append(f"Discarded agent replies · {discarded}")
    limits = [f"{label} {count:.0f}" for key, label in stages.items()
              if (count := read(metric, reason="length", stage=key))]
    if limits:
        lines.append("  Output limits by stage · " + " · ".join(limits))
    lines.append(f"Questions suppressed · {answered:.0f} already answered · {reviewed:.0f} skipped by local review")
    return lines


def main() -> int:
    status = 0
    try:
        response = httpx.get(_METRICS, timeout=10, trust_env=False, follow_redirects=False)
        response.raise_for_status()
        print(*runtime_lines(response.text), sep="\n")
    except (httpx.HTTPError, ValueError, KeyError, OverflowError, OSError) as exc:
        print(f"Runtime metrics unavailable ({type(exc).__name__}). Check backend health and version.", file=sys.stderr)
        status = 1
    try:
        application = get_config().raw.get("application") or {}
        path = Path(application.get("sqlite_path", "/data/audrey_app.sqlite"))
        print(*history_lines(path), sep="\n")
    except (sqlite3.Error, OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Saved agent history unavailable ({type(exc).__name__}). Check the application database.", file=sys.stderr)
        status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
