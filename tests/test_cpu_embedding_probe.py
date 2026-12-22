"""Run the Tower CPU pilot with a fake loopback transport only."""

from __future__ import annotations

import json
import sys
import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ops"))
import check_cpu_embeddings as probe  # noqa: E402

LEGACY_QWEN = "a1bc421fab36feed5e99823cf8a15fafaaa8b0f0b946e7ddeb2fce8c60d6ac12"


@pytest.fixture
def service(monkeypatch):
    config = ROOT / "config.yaml"
    monkeypatch.setattr(probe, "CONFIG", config)
    text, history = (probe.load_profile(config, role=role) for role in ("text", "history"))
    models = {p.model: p for p in (text, history)}
    state = SimpleNamespace(
        text=text, history=history, requests=[], loaded=set(), issue=None,
        pair=threading.Barrier(2, timeout=1), counts=Counter(),
    )

    def serve(path, payload):
        if path == "/api/tags":
            tags = [{"name": p.model, "digest": p.digest} for p in models.values()]
            if state.issue == "digest" or (state.issue == "changed" and state.requests):
                tags[0]["digest"] = LEGACY_QWEN
            if state.issue == "history_digest":
                tags[1]["digest"] = "0" * 64
            return {"models": tags}
        if path == "/api/show":
            return {
                "model_info": {"general.architecture": "embed", "general.parameter_count": 42},
                "details": {"format": "unknown" if state.issue == "weights" else "gguf"},
                "remote_host": "SECRET" if state.issue == "remote" else None,
            }
        if path == "/api/ps":
            return {"models": [
                {"name": model, "digest": "SECRET" if state.issue == "invalid_digest" else models[model].digest,
                 "size_vram": 123 if state.issue == "gpu" else 0}
                for model in state.loaded
            ]}
        assert path == "/api/embed"
        state.requests.append(payload)
        p = models[payload["model"]]
        if state.issue == "evict":
            state.loaded.clear()
        state.loaded.add(p.model)
        state.counts[p.model] += 1
        if state.counts[p.model] in (3, 4):
            state.pair.wait()  # Both lookups must actually be in flight.
        vector = [1.0] * (1 if state.issue == "dimension" else p.dimensions)
        return {"model": p.model, "embeddings": [vector for _ in payload["input"]]}

    class FakeConnection:
        def __init__(self, host, port, timeout):
            assert (host, port) == ("127.0.0.1", 11434)
            assert 0 < timeout <= 90

        def request(self, method, path, body=None, headers=None):
            assert method == ("GET" if path in {"/api/tags", "/api/ps"} else "POST")
            self.reply = serve(path, json.loads(body) if body else None)

        def getresponse(self):
            if state.issue == "redirect":
                return SimpleNamespace(status=302, read=lambda _: b"SECRET")
            return SimpleNamespace(status=200, read=lambda _: json.dumps(self.reply).encode())

        def close(self):
            pass

    monkeypatch.setattr(probe, "HTTPConnection", FakeConnection)
    return state


def test_two_models_cold_warm_simultaneous_and_search_batches(service, capsys):
    assert probe.main() == 0
    output = capsys.readouterr().out
    assert output.count("first (cold)") == 2
    assert output.count("simultaneous") == 2
    assert output.count("16 short passages") == 2
    assert "PASS" in output and "greenhouse" not in output
    for profile in (service.text, service.history):
        assert f"Verified {profile.model} ({profile.digest[:12]})" in output
        calls = [r for r in service.requests if r["model"] == profile.model]
        assert [len(r["input"]) for r in calls] == [1, 1, 1, 1, 17]
        assert all(r["truncate"] is False and r["keep_alive"] == "24h" for r in calls)
        assert all(r["input"][0].startswith(profile.query_prefix) for r in calls)
        assert calls[-1]["input"][1:] == [profile.document(p) for p in probe._PASSAGES]


@pytest.mark.parametrize("issue", ["digest", "history_digest", "remote", "weights", "redirect", "gpu", "invalid_digest"])
def test_refuses_unverified_setup_before_embedding(service, capsys, issue):
    service.issue = issue
    service.loaded.add(service.text.model)
    assert probe.main() == 2
    assert not service.requests
    output = capsys.readouterr().out
    assert "FAIL setup" in output and "SECRET" not in output
    assert ".. Keep current routing" not in output
    if issue == "digest":
        assert f"{service.text.model} digest mismatch" in output
        assert service.text.digest in output and LEGACY_QWEN in output
    if issue == "history_digest":
        assert f"{service.history.model} digest mismatch" in output
        assert service.history.digest in output and "0" * 64 in output


@pytest.mark.parametrize("issue", ["dimension", "changed", "gpu", "evict"])
def test_bad_results_or_residency_fail_the_pilot(service, capsys, issue):
    service.issue = issue
    assert probe.main() == 1
    assert service.requests
    output = capsys.readouterr().out
    assert "Keep current routing" in output and "PASS" not in output


def test_preloaded_model_not_reported_cold_and_slow_batch_rejected(service, monkeypatch, capsys):
    service.loaded.add(service.history.model)
    measure = probe._measure

    def slow_text_batch(profile, *args, **kwargs):
        elapsed = measure(profile, *args, **kwargs)
        return 9.0 if profile == service.text and kwargs.get("batch") else elapsed

    monkeypatch.setattr(probe, "_measure", slow_text_batch)
    assert probe.main() == 1
    output = capsys.readouterr().out
    assert f"{service.history.model} first (already resident)" in output
    assert f"FAIL {service.text.model}" in output
    assert "budget -1.00s" in output
