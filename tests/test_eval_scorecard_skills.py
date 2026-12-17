"""Synthetic /v1 skill checks exercise the actual Audrey wire contracts offline."""
import base64
import importlib
import io
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from audrey.models.ollama import _to_ollama_messages
from audrey.routes.openai.responses import _ollama_to_openai_tool_calls, _to_openai_response
from audrey.routes.openai.schemas import ChatCompletionRequest

_QWEN = "qwen4:latest"
_VL = "qwen3-vl:32b"
_KEY = "aud_pat_test_never_print"


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "evals"))
    module = importlib.import_module("eval_scorecard_skills")
    monkeypatch.setattr(module, "load_dotenv", lambda: None)
    monkeypatch.setenv("AUDREY_EVAL_BASE_URL", "http://audrey:8000/v1")
    monkeypatch.setenv("AUDREY_EVAL_API_KEY", _KEY)
    return module


def _answer(model, text="", *, tool=None, reason="stop"):
    calls = _ollama_to_openai_tool_calls([{"function": tool}]) if tool else None
    return httpx.Response(200, json=_to_openai_response(
        virtual=f"audrey_passthrough/{model}", concrete=model, content=text, tool_calls=calls,
        prompt_tokens=40, completion_tokens=10, finish_reason=reason,
    ))


def _run(monkeypatch, probe, tmp_path, response, models=_QWEN, skills="agentic"):
    def server(request):
        assert request.headers["Authorization"] == f"Bearer {_KEY}"
        if request.url.path == "/v1/models":
            assert request.method == "GET"
            return httpx.Response(200, json={"data": [{"id": f"audrey_passthrough/{t}"} for t in (_QWEN, _VL)]})
        assert request.method == "POST" and request.url.path == "/v1/chat/completions"
        request_body = ChatCompletionRequest.model_validate_json(request.content)
        assert request_body.stream is False
        model = request_body.model.removeprefix("audrey_passthrough/")
        assert model in models.split(",")
        wire = _to_ollama_messages([msg.model_dump(exclude_none=True) for msg in request_body.messages])
        return response(model, wire, request_body.tools)

    client = httpx.Client
    monkeypatch.setattr(probe.httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(server), **kw))
    output = tmp_path / "result.json"
    code = probe.main(["--models", models, "--skills", skills, "--output", str(output)])
    return code, json.loads(output.read_text())["results"]


def test_two_step_tool_selection_handles_retired_id_with_matched_call_results(monkeypatch, probe, tmp_path):
    steps = [
        ("find_part", {"name": "moon clamp"}, {"part_id": "MC-482"}),
        ("read_stock", {"part_id": "MC-482"}, {"error": "retired", "replacement_id": "MC-914"}),
        ("read_stock", {"part_id": "MC-914"}, {"available": 7, "reserved": 4}),
    ]
    calls = []

    def respond(model, wire, tools):
        assert {t["function"]["name"] for t in tools} == {"find_part", "read_stock"}
        assert len(wire) == 1 + 2 * len(calls)
        assert "moon clamp" in wire[0]["content"] and "MC-" not in wire[0]["content"]
        for i in range(len(calls)):
            name, args, result = steps[i]
            assistant, tool = wire[1+2*i:3+2*i]
            fn = assistant["tool_calls"][0]["function"]
            assert fn["name"] == tool["tool_name"] == name
            assert fn["arguments"] == args and json.loads(tool["content"]) == result
        calls.append(model)
        if len(calls) == 4:
            return _answer(model, "MC-914 7")
        name, args, _ = steps[len(calls)-1]
        return _answer(model, tool={"name": name, "arguments": args})

    code, (row,) = _run(monkeypatch, probe, tmp_path, respond)
    assert code == 0 and row["points"] == [4, 4] and row["samples"] == 1
    assert calls == [_QWEN] * 4


def test_unexpected_tool_stops_without_dispatch_or_retry(monkeypatch, probe, tmp_path):
    calls = []

    def respond(model, wire, tools):
        calls.append(model)
        return _answer(model, tool={"name": "unknown", "arguments": {"name": "moon clamp"}})

    code, (row,) = _run(monkeypatch, probe, tmp_path, respond)
    assert calls == [_QWEN] and code == 1 and row["points"] == [0, 4]


def test_context_grades_only_exact_codes_in_the_requested_order(monkeypatch, probe, tmp_path):
    def respond(model, wire, tools):
        assert not tools
        lines = wire[0]["content"].splitlines()
        assert len(lines) == 276
        assert "003, 139 and 273" in lines[-1]
        assert len({line.split()[-1] for line in lines[:-1]}) == 275
        return _answer(model, " ".join(lines[i-1].split()[-1] for i in (3, 138, 273)))

    code, (row,) = _run(monkeypatch, probe, tmp_path, respond, skills="context")
    assert code == 1 and row["points"] == [2, 3] and row["checks"]["event_139"] is False


def test_only_direct_vision_targets_receive_actual_png(monkeypatch, probe, tmp_path):
    def respond(model, wire, tools):
        assert model == _VL and not tools
        png, = wire[0]["images"]
        with Image.open(io.BytesIO(base64.b64decode(png, validate=True))) as image:
            assert image.format == "PNG"
            assert image.getpixel((300, 60)) == (255, 0, 0)
            assert image.getpixel((180, 300)) == (0, 0, 255)
            assert image.getpixel((60, 60)) == (0, 128, 0)
            assert image.getpixel((60, 180)) == (255, 255, 0)
        return _answer(model, "red C2 green B1")

    code, (sidecar, direct, absent) = _run(
        monkeypatch, probe, tmp_path, respond, models=f"{_QWEN},{_VL},unknown:tag", skills="vision",
    )
    assert code == 1 and direct["points"] == [4, 4]
    assert sidecar["reason"] == "no_direct_pixels" and absent["reason"] == "not_listed"
    assert all(row["status"] == "skipped" and "points" not in row for row in (absent, sidecar))


@pytest.mark.parametrize("reply,points", [
    ("**Red**, C2, green, B1.", [4, 4]),
    ("orange c3 yellow a1", [0, 4]),
    ("red A2 blue A3 green B1 yellow B2", [2, 4]),
    ("circle color: A1\ncell of the blue shape: C2\ndiamond color: B3\ncell of the yellow shape: A3", [1, 4]),
    ("The circle is red and the blue object is C2. Green and B1.", None),
])
def test_vision_separates_unparseable_prose_from_wrong_answers(monkeypatch, probe, tmp_path, reply, points):
    def respond(model, wire, tools):
        return _answer(model, reply)

    _, (row,) = _run(monkeypatch, probe, tmp_path, respond, models=_VL, skills="vision")
    assert row.get("points") == points
    if points is None:
        assert row["reason"] == "unexpected_answer_format"


@pytest.mark.parametrize("reason", ["http_502", "ReadTimeout", "model_mismatch", "incomplete_response"])
def test_errors_remain_unrated_and_never_echo_sensitive_data(monkeypatch, probe, tmp_path, reason, capsys):
    calls = []

    def respond(model, wire, tools):
        calls.append(model)
        if reason == "http_502":
            return httpx.Response(502, text=_KEY)
        if reason == "ReadTimeout":
            raise httpx.ReadTimeout(_KEY)
        if reason == "model_mismatch":
            return _answer("other:latest", _KEY)
        return _answer(model, _KEY, reason="length")

    code, (row,) = _run(monkeypatch, probe, tmp_path, respond)
    assert code == 1 and calls == [_QWEN]
    assert row["status"] == "error" and row["reason"] == reason and "points" not in row
    assert _KEY not in repr(capsys.readouterr()) + repr(row)


def test_preflight_rejects_non_audrey_target_without_any_network(monkeypatch, probe, tmp_path):
    monkeypatch.setenv("AUDREY_EVAL_BASE_URL", "https://example.com/v1")
    monkeypatch.setattr(probe.httpx, "Client", lambda **kw: pytest.fail("unexpected network access"))
    path = tmp_path / "result.json"
    assert probe.main(["--models", _QWEN, "--output", str(path)]) == 2
    assert not path.exists()
