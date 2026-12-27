"""Check the operator report against Prometheus output and isolated SQLite data."""

from types import SimpleNamespace

import httpx
import pytest
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from audrey import agent_performance as report
from audrey import metrics
from audrey.app_state import ApplicationStore


def test_contested_report_uses_seconds_not_grant_count_or_idle_capacity():
    registry = CollectorRegistry()
    Gauge("audrey_gpu_background_share_target", "", registry=registry).set(0.25)
    Gauge("audrey_gpu_contested_streak_max", "", registry=registry).set(4)
    turns = Counter("audrey_gpu_slot_turns_total", "", ("workload", "reason"), registry=registry)
    occupied = Counter("audrey_gpu_slot_seconds_total", "", ("workload", "reason"), registry=registry)
    for kind, reason, count, seconds in (
        ("interactive", "free", 5, 300), ("background", "alone", 8, 900),
        ("interactive", "chat", 2, 75), ("background", "aging", 1, 15), ("background", "share", 1, 10),
    ):
        turns.labels(kind, reason).inc(count)
        occupied.labels(kind, reason).inc(seconds)
    wait = Histogram("audrey_local_admission_wait_seconds", "", ("stage", "workload"), registry=registry)
    wait.labels("gpu", "interactive").observe(5)
    wait.labels("gpu", "interactive").observe(9)
    wait.labels("cpu_embeddings", "interactive").observe(150)
    wait.labels("gpu", "background").observe(180)
    Histogram("audrey_gpu_background_block_seconds", "", registry=registry).observe(6)
    Histogram("audrey_gpu_background_wait_seconds", "", registry=registry).observe(8)
    loads = Histogram("audrey_model_load_seconds", "", ("model", "workload"), registry=registry)
    loads.labels("qwen4:latest", "interactive").observe(0)
    loads.labels("qwen4:latest", "background").observe(12)
    loads.labels("invalid\nlabel", "interactive").observe(1)
    placement = Counter("audrey_gpu_residency_checks", "", ("model", "placement", "action"), registry=registry)
    placement.labels("qwen4:latest", "partial", "retain").inc(2)
    placement.labels("qwen4:latest", "partial", "release").inc()
    placement.labels("qwen4:latest", "gpu", "retain").inc(4)
    placement.labels("qwen4:latest", "cold", "retain").inc(2)
    Counter("audrey_agent_discarded_replies_total", "", ("reason",), registry=registry).labels("length").inc(3)
    Counter("audrey_agent_skipped_questions_total", "", ("reason",), registry=registry).labels("answered").inc(2)
    output = "\n".join(report.runtime_lines(generate_latest(registry).decode()))
    assert "7 interactive · 10 background" in output
    assert "4 finished · longest sequence 4 · 1 due to aging" in output
    assert "25.0% (25.0s of 100.0s) · target 25.0%" in output
    assert "2 calls · 7.00s mean · 14.00s total · 1 over 5s" in output
    assert "All time waiting behind background work · 1 call · 8.00s mean" in output
    assert "Of that, initial wait on arrival · 1 call · 6.00s mean" in output
    assert "qwen4:latest · background · 1 call · 12.00s mean" in output
    assert "qwen4:latest · interactive · 1 call · 0.00s mean" in output
    assert "4 fully on GPU · 2 absent · 3 split · 0 CPU · 0 unknown · 1 release requested" in output
    assert "invalid\nlabel" not in output
    assert "3 hit output limit" in output and "2 already answered" in output


def test_report_separates_optional_titles_from_work_cutoffs():
    text = (
        'audrey_gpu_background_share_target 0.2\n'
        'audrey_agent_discarded_replies_total{reason="length",stage="title"} 2\n'
        'audrey_agent_discarded_replies_total{reason="length",stage="research"} 1\n'
        'audrey_agent_discarded_replies_total{reason="invalid",stage="review"} 1\n'
        'audrey_agent_discarded_replies_total{reason="unoffered_tool",stage="research"} 2\n'
    )
    output = "\n".join(report.runtime_lines(text))
    assert "3 hit output limit · 0 empty · 0 oversized · 1 invalid" in output
    assert "2 unavailable tool requests" in output
    assert "Output limits by stage · optional title 2 · Work 1" in output


def test_idle_and_isolated_handoffs_are_not_evidence_of_sustained_contention():
    text = "audrey_gpu_background_share_target 0.2\n"
    idle = "\n".join(report.runtime_lines(text))
    assert "no contested time yet" in idle and "no samples" in idle
    single = text + (
        'audrey_gpu_slot_turns_total{reason="chat",workload="interactive"} 1\n'
        'audrey_gpu_slot_seconds_total{reason="chat",workload="interactive"} 20\n'
        'audrey_gpu_contested_streak_max 1\n'
    )
    assert "No consecutive contested turns" in "\n".join(report.runtime_lines(single))


@pytest.mark.parametrize("failure", ["none", "db", "metrics", "old"])
def test_command_handles_partial_availability_without_creating_a_database(tmp_path, monkeypatch, capsys, failure):
    path = tmp_path / "private path.sqlite"
    if failure != "db":
        ApplicationStore(path).close()
    cfg = SimpleNamespace(raw={"application": {"sqlite_path": str(path)}})
    monkeypatch.setattr(report, "get_config", lambda: cfg)
    monkeypatch.setattr(metrics.gpu_background_share_target, "_value", SimpleNamespace(get=lambda: 0.2))

    def get(url, **kwargs):
        assert url == "http://127.0.0.1:8000/metrics"
        assert not kwargs["trust_env"] and not kwargs["follow_redirects"]
        if failure == "metrics":
            raise httpx.ConnectError("private transport details")
        content = b"old_backend 1\n" if failure == "old" else metrics.render()[0]
        return httpx.Response(200, content=content, request=httpx.Request("GET", url))

    monkeypatch.setattr(report.httpx, "get", get)
    assert report.main() == (0 if failure == "none" else 1)
    out, err = capsys.readouterr()
    assert ("target 20.0%" in out) == (failure not in {"metrics", "old"})
    assert ("no timed completions" in out) == (failure != "db")
    assert ("unavailable" in err) == (failure != "none")
    assert path.exists() == (failure != "db")
    assert "private" not in err
