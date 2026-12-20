"""Transport and scoring coverage for the cloud model evaluation presets."""
import importlib
import json
import sys
from pathlib import Path

import httpx
import pytest

_CLOUD_REFRESH_MODELS = ("deepseek-v4.1-flash:1214-cloud", "glm-5.4:cloud", "ergo:cloud")


@pytest.fixture
def bakeoff(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "evals"))
    return importlib.import_module("eval_cloud_models")


def _client(monkeypatch, bakeoff, response):
    client = httpx.Client
    transport = httpx.MockTransport(response)
    monkeypatch.setattr(
        bakeoff.httpx, "Client", lambda **kwargs: client(transport=transport, **kwargs)
    )


def _run(monkeypatch, bakeoff, *args):
    monkeypatch.setattr(sys, "argv", ["eval_cloud_models.py", *map(str, args)])
    return bakeoff.main()


def _tags(models):
    return httpx.Response(
        200, json={"models": [{"name": tag, "digest": f"digest-{i}"} for i, tag in enumerate(models)]}
    )


def test_inventory_check_never_generates(monkeypatch, bakeoff, tmp_path, capsys):
    def response(request):
        assert request.method == "GET"
        assert request.url.path == "/api/tags"
        assert "authorization" not in request.headers
        return _tags(bakeoff.MODELS)

    _client(monkeypatch, bakeoff, response)
    capture = tmp_path / "capture.jsonl"
    assert _run(monkeypatch, bakeoff, "collect", "--check", "--capture", capture) == 0
    assert "156 planned requests" in capsys.readouterr().out
    assert not capture.exists()


def test_cloud_comparisons_use_current_models_without_duplicate_arms(bakeoff):
    for preset in ("cloud-bakeoff", "qwen4-performance", "cloud-refresh-performance", "cloud-refresh-quality"):
        tags = bakeoff._selected_models(None, preset=preset)
        assert [tag for tag in tags if tag.startswith("deepseek-")] == ["deepseek-v4.1-flash:1214-cloud"]
        assert [tag for tag in tags if tag.startswith("glm-")] == ["glm-5.4:cloud"]
        assert all(tag == "kimi-k3.1-pro:cloud" for tag in tags if tag.startswith("kimi-"))
        assert len(tags) == len(set(tags))
    assert "ergo:cloud" in bakeoff.BASELINES
    assert [tag for tag in bakeoff.QWEN4_MODELS if tag.startswith("muse-")] == ["muse-glimmer-1.5:latest"]
    assert set(tag for tag in bakeoff.QWEN4_MODELS if tag.startswith("qwen")) == {
        "qwen4:latest", "qwen3.8:latest",
    }


@pytest.mark.parametrize(("preset", "missing"), [
    ("cloud-bakeoff", "hy4:cloud"),
    ("cloud-refresh-performance", "ergo:cloud"),
])
def test_missing_tag_stops_before_inference(monkeypatch, bakeoff, tmp_path, capsys, preset, missing):
    models = bakeoff.MODELS if preset == "cloud-bakeoff" else _CLOUD_REFRESH_MODELS

    def response(request):
        assert request.method == "GET"
        return _tags(tag for tag in models if tag != missing)

    _client(monkeypatch, bakeoff, response)
    capture = tmp_path / "capture.jsonl"
    assert _run(monkeypatch, bakeoff, "collect", "--preset", preset, "--capture", capture) == 2
    assert f"missing Ollama tags: {missing}" in capsys.readouterr().err
    assert not capture.exists()


@pytest.mark.parametrize(("extra", "planned"), [([], 192), (["--full"], 624)])
def test_qwen4_preflight_lists_local_and_cloud_models_without_inference(
    monkeypatch, bakeoff, tmp_path, capsys, extra, planned,
):
    calls = []

    def response(request):
        calls.append((request.method, request.url.path))
        return _tags(bakeoff.QWEN4_MODELS)

    _client(monkeypatch, bakeoff, response)
    capture = tmp_path / "capture.jsonl"
    assert _run(
        monkeypatch, bakeoff, "collect", "--preset", "qwen4-performance",
        "--check", "--capture", capture, *extra,
    ) == 0
    assert calls == [("GET", "/api/tags")]
    output = capsys.readouterr().out
    assert f"{planned} planned requests" in output
    assert "8 additional priming requests" in output
    assert "qwen4:latest (digest-0)" in output
    assert "hy4:cloud" in output
    assert not capture.exists()


@pytest.mark.parametrize(("extra", "planned"), [([], 72), (["--full"], 234)])
def test_cloud_refresh_preflight_lists_three_exact_tags(monkeypatch, bakeoff, tmp_path, capsys, extra, planned):
    calls = []

    def response(request):
        calls.append((request.method, request.url.path))
        return _tags((*_CLOUD_REFRESH_MODELS, "deepseek-v4.1-flash:cloud", "glm-5.3:cloud"))

    _client(monkeypatch, bakeoff, response)
    capture = tmp_path / "capture.jsonl"
    assert _run(
        monkeypatch, bakeoff, "collect", "--preset", "cloud-refresh-performance",
        "--check", "--capture", capture, *extra,
    ) == 0
    assert calls == [("GET", "/api/tags")]
    assert capsys.readouterr().out.splitlines() == [
        *(f">> {tag} (digest-{index})" for index, tag in enumerate(_CLOUD_REFRESH_MODELS)),
        f">> inventory OK · {planned} planned requests · 3 additional priming requests · provider defaults",
    ]
    assert not capture.exists()


def test_cloud_refresh_scores_three_repeats_per_model_and_excludes_priming(monkeypatch, bakeoff, tmp_path):
    payloads = []
    prime = "Reply with only the word ready."

    def response(request):
        assert "authorization" not in request.headers
        if request.url.path == "/api/tags":
            return _tags(_CLOUD_REFRESH_MODELS)
        assert request.method == "POST" and request.url.path == "/api/chat"
        body = json.loads(request.content)
        assert set(body) == {"model", "messages", "stream"} and body["stream"] is True
        prompt = body["messages"][0]["content"]
        payloads.append((body["model"], prompt))
        frames = [
            {"message": {"content": "ready" if prompt == prime else "COLD_START_MS: 2140"}},
            {"done": True, "done_reason": "stop", "eval_count": 10, "eval_duration": 500_000_000},
        ]
        return httpx.Response(200, text="\n".join(map(json.dumps, frames)))

    _client(monkeypatch, bakeoff, response)
    capture = tmp_path / "capture.jsonl"
    assert _run(
        monkeypatch, bakeoff, "collect", "--preset", "cloud-refresh-performance",
        "--capture", capture, "--only", "ground-fact-present",
    ) == 0
    prompt = payloads[1][1]
    assert prompt != prime
    assert payloads == [(model, text) for model in _CLOUD_REFRESH_MODELS for text in (prime, prompt, prompt, prompt)]
    assert json.loads(capture.read_text().splitlines()[0])["preset"] == "cloud-refresh-performance"

    def unexpected_network(**_):
        pytest.fail("scoring must use the capture offline")

    monkeypatch.setattr(bakeoff.httpx, "Client", unexpected_network)
    answers, results, report = (tmp_path / name for name in ("answers.md", "results.json", "compare.md"))
    assert _run(
        monkeypatch, bakeoff, "score", "--capture", capture, "--answers", answers,
        "--results", results, "--compare", report,
    ) == 0
    records = json.loads(results.read_text())
    assert [row["model"] for row in records] == [model for model in _CLOUD_REFRESH_MODELS for _ in range(3)]
    text = report.read_text()
    assert text.startswith("# DeepSeek 1214, GLM 5.4, and Ergo performance\n")
    for model in _CLOUD_REFRESH_MODELS:
        assert f"| `{model}` | Cloud | 3/3 | 3 | 0 | 0 |" in text
    assert text.count("20.00 / 20.00 (n=3)") == 3


@pytest.mark.parametrize(("extra", "planned", "models"), [
    ([], 72, _CLOUD_REFRESH_MODELS),
    (["--only", "ground-fact-present", "--models", "ergo:cloud", "--repeat", "3"], 3, ("ergo:cloud",)),
])
def test_quality_preflight_counts_matched_responses_without_priming(
    monkeypatch, bakeoff, tmp_path, capsys, extra, planned, models,
):
    def response(request):
        assert request.method == "GET" and request.url.path == "/api/tags"
        return _tags((*_CLOUD_REFRESH_MODELS, "glm-5.3:cloud"))

    _client(monkeypatch, bakeoff, response)
    capture = tmp_path / "capture.jsonl"
    assert _run(monkeypatch, bakeoff, "collect", "--preset", "cloud-refresh-quality",
                "--capture", capture, "--check", *extra) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[1] for line in lines[:-1]] == list(models)
    assert lines[-1] == f">> inventory OK · {planned} planned requests · provider defaults"
    assert not capture.exists()


@pytest.mark.parametrize("extra,message", [
    (["--full"], "already includes every rubric case"),
    (["--only", "reasoning-unit-conversion"], "no cases match"),
    (["--repeat", "100"], "benchmark exceeds"),
])
def test_quality_rejects_ungraded_case_selection_or_large_runs_before_network(
    monkeypatch, bakeoff, tmp_path, capsys, extra, message,
):
    def response(request):
        pytest.fail(f"quality setup error reached {request.url.path}")

    _client(monkeypatch, bakeoff, response)
    assert _run(monkeypatch, bakeoff, "collect", "--preset", "cloud-refresh-quality",
                "--capture", tmp_path / "unused", *extra) == 2
    assert message in capsys.readouterr().err


def test_quality_reuses_frozen_rubrics_and_writes_identity_key_only_with_named_answers(
    monkeypatch, bakeoff, tmp_path,
):
    payloads = []

    def response(request):
        if request.method == "GET":
            return _tags(_CLOUD_REFRESH_MODELS)
        body = json.loads(request.content)
        assert set(body) == {"model", "messages", "stream"} and body["stream"] is True
        payloads.append((body["model"], body["messages"][0]["content"]))
        frames = [
            {"message": {"content": "COLD_START_MS: 2140"}},
            {"done": True, "done_reason": "stop"},
        ]
        return httpx.Response(200, text="\n".join(map(json.dumps, frames)))

    _client(monkeypatch, bakeoff, response)
    capture = tmp_path / "capture.jsonl"
    assert _run(monkeypatch, bakeoff, "collect", "--preset", "cloud-refresh-quality",
                "--capture", capture, "--only", "ground-fact-present") == 0
    manifest, *replies = map(json.loads, capture.read_text().splitlines())
    assert manifest["preset"] == "cloud-refresh-quality"
    assert list(manifest["quality_rubrics"]) == ["ground-fact-present"]
    assert len(replies) == 6 and all("warmup" not in reply for reply in replies)
    prompt = payloads[0][1]
    assert "vault-sync" in prompt
    assert payloads == [(model, prompt) for model in _CLOUD_REFRESH_MODELS for _ in range(2)]

    def unexpected(**_):
        pytest.fail("quality scoring must use the captured answers and rubrics offline")

    monkeypatch.setattr(bakeoff.httpx, "Client", unexpected)
    monkeypatch.setattr(bakeoff, "load_quality_rubrics", unexpected)
    answers, results, review = (tmp_path / name for name in ("answers.md", "results.json", "review.md"))
    assert _run(monkeypatch, bakeoff, "score", "--capture", capture, "--answers", answers,
                "--results", results, "--compare", review) == 0
    entries = json.loads(results.read_text())
    assert len(entries) == 6 and all(row["ok"] for row in entries)
    deck = review.read_text()
    assert deck.startswith("# Blind answer review\n")
    assert deck.count("\nCOLD_START_MS: 2140\n") == 6
    assert all(model not in deck for model in _CLOUD_REFRESH_MODELS)
    assert "Blind review answer key" not in deck
    key = answers.read_text().split("## Blind review answer key\n", 1)[1]
    assert all(key.count(f"`{model}`") == 2 for model in _CLOUD_REFRESH_MODELS)


@pytest.mark.parametrize(
    ("arg", "message"),
    [
        ("qwen4:latest,qwen4:latest", "--models must not contain duplicate tags"),
        ("qwen4:latest,../../secrets", "--models requires a list"),
    ],
)
def test_qwen4_rejects_invalid_lineup_before_contacting_ollama(
    monkeypatch, bakeoff, tmp_path, capsys, arg, message,
):
    def response(request):
        pytest.fail(f"Invalid lineup reached {request.url.path}")

    _client(monkeypatch, bakeoff, response)
    assert _run(
        monkeypatch, bakeoff, "collect", "--preset", "qwen4-performance",
        "--capture", tmp_path / "unused", "--models", arg,
    ) == 2
    assert message in capsys.readouterr().err


def test_qwen4_collects_one_priming_request_before_each_matched_measurement_block(
    monkeypatch, bakeoff, tmp_path,
):
    models = ("qwen4:latest", "kimi-k3.1-pro:cloud")
    payloads = []
    prime = "Reply with only the word ready."

    def response(request):
        assert "authorization" not in request.headers
        if request.url.path == "/api/tags":
            return _tags(models)
        assert request.method == "POST" and request.url.path == "/api/chat"
        body = json.loads(request.content)
        assert set(body) == {"model", "messages", "stream"}
        assert body["stream"] is True
        payloads.append((body["model"], body["messages"][0]["content"]))
        done = {
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 60,
            "eval_count": 12,
            "load_duration": 1_000_000_000,
            "prompt_eval_duration": 250_000_000,
            "eval_duration": 500_000_000,
            "total_duration": 2_000_000_000,
        }
        if body["model"] == models[1]:
            # Some cloud streams supply counts only. The collector must leave
            # unavailable timing fields empty instead of making up throughput.
            done = {key: value for key, value in done.items() if not key.endswith("_duration")}
        frames = [
            {"message": {"thinking": "unpublished reasoning"}, "done": False},
            {"message": {"content": "ready" if payloads[-1][1] == prime else "Fixture answer"}},
            done,
        ]
        return httpx.Response(200, text="\n".join(json.dumps(frame) for frame in frames))

    _client(monkeypatch, bakeoff, response)
    capture = tmp_path / "capture.jsonl"
    assert _run(
        monkeypatch, bakeoff, "collect", "--preset", "qwen4-performance",
        "--capture", capture, "--models", ",".join(models),
        "--only", "ground-fact-present", "--repeat", 2,
    ) == 0

    prompt = payloads[1][1]
    assert prompt != prime
    assert payloads == [
        (model, text) for model in models for text in (prime, prompt, prompt)
    ]
    raw = capture.read_text()
    assert "unpublished reasoning" not in raw
    manifest, *records = (json.loads(line) for line in raw.splitlines())
    assert tuple(manifest["tags"]) == models
    assert manifest["preset"] == "qwen4-performance"
    assert manifest["warmups"] is True
    assert [row.get("warmup") for row in records] == [True, None, None, True, None, None]
    assert records[0]["model"] == models[0] and records[3]["model"] == models[1]
    assert records[1]["prompt_tokens"] == 60 and records[1]["output_tokens"] == 12
    assert records[1]["timing"]["ttft_s"] is not None
    assert records[1]["load_s"] == 1.0 and records[1]["provider_total_s"] == 2.0
    assert records[1]["prompt_eval_s"] == 0.25 and records[1]["eval_s"] == 0.5
    assert not {"load_s", "prompt_eval_s", "eval_s", "provider_total_s"} & records[-1].keys()


def test_paired_run_scores_code_truncation_and_service_errors(monkeypatch, bakeoff, tmp_path):
    requests = []
    code = r"""import re
def parse_duration(s):
    if not re.fullmatch(r"(\d+[hms])+", s):
        raise ValueError(s)
    pairs = re.findall(r"(\d+)([hms])", s)
    if len({unit for _, unit in pairs}) != len(pairs):
        raise ValueError(s)
    return sum(int(value) * {"h": 3600, "m": 60, "s": 1}[unit] for value, unit in pairs)
"""

    def response(request):
        assert "authorization" not in request.headers
        if request.url.path == "/api/tags":
            return _tags(bakeoff.MODELS)
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        assert set(body) == {"model", "messages", "stream"}
        assert body["stream"]
        requests.append(body)
        if body["model"] == "deepseek-v4.1-flash:1214-cloud":
            return httpx.Response(429)
        answer = code.replace("3600", "360") if body["model"] == "glm-5.4:cloud" else code
        frames = [
            {"message": {"thinking": "private thinking"}, "done": False},
            {"message": {"content": f"```python\n{answer}```"}, "done": False},
            {
                "done": True,
                "done_reason": "length" if body["model"] == "hy4:cloud" else "stop",
                "prompt_eval_count": 120,
                "eval_count": 90,
            },
        ]
        if body["model"] == "minimax-m3.1-flash:cloud":
            frames.pop()
        return httpx.Response(200, text="\n".join(map(json.dumps, frames)))

    _client(monkeypatch, bakeoff, response)
    capture = tmp_path / "capture.jsonl"
    assert _run(
        monkeypatch, bakeoff, "collect", "--capture", capture, "--only", "parse-duration",
        "--repeat", 2,
    ) == 0
    assert [body["model"] for body in requests] == [tag for tag in bakeoff.MODELS for _ in range(2)]
    assert all(body["messages"] == requests[0]["messages"] for body in requests)
    assert "private thinking" not in capture.read_text()
    requests.clear()

    answers = tmp_path / "answers.md"
    results = tmp_path / "results.json"
    comparison = tmp_path / "compare.md"
    score_args = (
        "score", "--capture", capture, "--answers", answers,
        "--results", results, "--compare", comparison,
    )
    assert _run(monkeypatch, bakeoff, *score_args) == 1
    assert not requests
    records = json.loads(results.read_text())
    assert len(records) == 12
    assert "| `kimi-k3.1-pro:cloud` | Candidate | 2/2 | 2/2 |" in comparison.read_text()
    assert "ValueError" in answers.read_text()
    assert records[0]["checks"]["code_runs"] is True
    glm = next(record for record in records if record["model"] == "glm-5.4:cloud")
    assert glm["checks"]["code_runs"] is False
    hy4 = next(record for record in records if record["model"] == "hy4:cloud")
    assert hy4["checks"]["not_truncated"] is False
    assert hy4["ollama"]["output_tokens"] == 90
    deepseek = next(record for record in records if record["model"] == "deepseek-v4.1-flash:1214-cloud")
    assert deepseek["error"] == "HTTP 429 from Ollama"
    minimax = next(record for record in records if record["model"] == "minimax-m3.1-flash:cloud")
    assert minimax["error"] == "Ollama stream ended before its done frame"
    assert "| `deepseek-v4.1-flash:1214-cloud` | Baseline | 0/2 |" in comparison.read_text()

    capture.write_text("\n".join(capture.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="capture is incomplete"):
        _run(monkeypatch, bakeoff, *score_args)
