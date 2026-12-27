"""Exercise general model presets against a synthetic Ollama transport only."""
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

MODELS = ("mistral-5-nano:latest", "qwen4:latest", "qwen3.8:latest", "muse-glimmer-1.5:latest")
NEMOTRON = (
    "nemotron-3.5-bolt:latest", "nemotron-3.5-lightning:latest", "qwen4:latest", "qwen3.8:latest",
    "kimi-k3.1-pro:cloud", "nemotron-3.5-super:cloud",
)
FLINT = ("flint-1.1:latest", "nemotron-3.5-bolt:latest", "qwen3.8:latest")
QWEN_CODE = ("qwen4:latest",)


@pytest.fixture
def suite(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "evals"))
    harness = importlib.import_module("eval_cloud_models")
    capture = tmp_path / "capture.jsonl"
    outputs = {name: tmp_path / name for name in ("compare", "answers", "results")}
    client = httpx.Client

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["eval_cloud_models.py", *map(str, args)])
        return harness.main()

    def collect(*args, chat=None, rows=None, metadata=None, preset="mistral5-nano", ps=None):
        models = NEMOTRON if preset.startswith("nemotron35") else MODELS
        if preset == "flint11-code":
            models = FLINT
        elif preset == "qwen4-code":
            models = QWEN_CODE

        def service(request):
            assert "authorization" not in request.headers
            if request.url.path == "/api/tags":
                installed = rows() if callable(rows) else rows
                return httpx.Response(200, json={"models": installed if installed is not None else [
                    {"name": model, "digest": str(i) * 64} for i, model in enumerate(models)
                ]})
            if request.url.path == "/api/ps":
                assert "--check" not in args
                return ps() if ps else httpx.Response(503)
            body = json.loads(request.content)
            if request.url.path == "/api/show":
                assert body["model"] in models and body["model"].endswith(":latest")
                return httpx.Response(200, json={
                    "details": {"format": "gguf"},
                    "model_info": {"general.architecture": "fixture", "general.parameter_count": 100},
                    **(metadata or {}),
                })
            assert request.url.path == "/api/chat" and chat is not None
            assert "options" not in body and "think" not in body
            return chat(body)

        monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(service), **kw))
        return run("collect", "--capture", capture, "--preset", preset, *args)

    def score(status):
        monkeypatch.setattr(httpx, "Client", lambda **kw: pytest.fail("offline scorer tried to connect"))
        assert run("score", "--capture", capture, "--compare", outputs["compare"],
                   "--answers", outputs["answers"], "--results", outputs["results"]) == status
        return (outputs["compare"].read_text(), outputs["answers"].read_text(),
                json.loads(outputs["results"].read_text()))

    return collect, score, capture


def _reply(content="", calls=None, reason="stop"):
    message = {"role": "assistant", "thinking": "hidden scratch", "content": content}
    if calls:
        message["tool_calls"] = calls
    return httpx.Response(200, json={"message": message, "done": True, "done_reason": reason})


def test_default_preflight_lists_local_models_and_counts_multi_turn_cases(suite, capsys):
    collect, _, capture = suite
    assert collect("--check") == 0
    output = capsys.readouterr().out
    assert all(tag in output for tag in MODELS)
    assert "224 planned cases · up to 252 calls including 4 warm-ups" in output
    assert not capture.exists()


@pytest.mark.parametrize(("tag", "row", "metadata"), [
    ("alias:cloud", {}, {}),
    (MODELS[0], {"remote_model": "elsewhere"}, {}),
    (MODELS[0], {}, {"remote_host": "elsewhere"}),
    (MODELS[0], {}, {"model_info": {"general.architecture": "fake"}}),
    (MODELS[0], {}, {"details": {"format": "remote"}}),
    (MODELS[0], {"digest": ""}, {}),
])
def test_refuses_unverified_models_before_generation(suite, tag, row, metadata):
    collect, _, capture = suite
    rows = [{"name": tag, "digest": "a" * 64, **row}]
    assert collect("--models", tag, rows=rows, metadata=metadata) == 2
    assert not capture.exists()


def test_changed_local_digest_stops_before_priming(suite, capsys):
    collect, _, capture = suite
    digests = iter(["a" * 64, "b" * 64])

    def inventory():
        return [{"name": MODELS[0], "digest": next(digests)}]

    assert collect("--models", MODELS[0], rows=inventory) == 2
    assert "local tag changed since preflight" in capsys.readouterr().err
    assert len(capture.read_text().splitlines()) == 1


def test_full_capture_has_matched_repeats_and_blind_review(suite):
    collect, score, capture = suite

    def chat(body):
        if "tools" in body:
            return httpx.Response(400, json={"error": "model does not support tools"})
        assert body["stream"] is True
        return _reply("A sample response for the quality review.")

    assert collect("--models", ",".join(MODELS[:2]), chat=chat) == 0
    manifest = json.loads(capture.read_text().splitlines()[0])
    assert len(manifest["cases"]) == 56 and len(manifest["quality_rubrics"]) == 12
    assert len({case["category"] for case in manifest["cases"]}) == 9
    assert "hidden scratch" not in capture.read_text()
    report, answers, records = score(1)
    assert len(records) == 112
    assert "| Tool use | Unsupported | Unsupported |" in report
    assert "| Writing |" in report and "| Scientific explanation |" in report
    assert "Single-request performance" in report
    assert all(f"| `{tag}` | Local | " in report for tag in MODELS[:2])
    assert report.count("/54 | 54 | 0 |") == 2
    review = report.split("# Blind answer review")[1]
    assert review.count("### Response A") == review.count("### Response B") == 24
    assert "writing-cold-email#2" in review
    assert all(model not in review for model in MODELS)
    assert "Blind review answer key" in answers and "Blind review answer key" not in report


@pytest.mark.parametrize("wrong_order", [False, True])
def test_recall_checks_all_three_positions_in_order(suite, wrong_order):
    collect, score, _ = suite

    def chat(body):
        lines = body["messages"][0]["content"].splitlines()
        if len(lines) == 1:
            return _reply("ready")
        assert len(lines) == 276
        seals = [lines[index-1].split()[-1] for index in (3, 139, 273)]
        return _reply(" ".join(reversed(seals) if wrong_order else seals))

    assert collect("--models", MODELS[0], "--only", "context", "--repeat", 1, chat=chat) == 0
    report, _, (record,) = score(int(wrong_order))
    assert record["checks"]["ordered_codes"] is not wrong_order
    assert "Context recall" in report and "Blind answer review" not in report


@pytest.mark.parametrize("outcome", ["complete", "invented", "wrong_argument", "cutoff", "extra_call"])
def test_tool_case_requires_exact_calls_receipts_and_final_answer(suite, outcome):
    collect, score, capture = suite
    steps = [
        ("find_part", {"name": "moon clamp"}, {"part_id": "MC-482"}),
        ("read_stock", {"part_id": "MC-482"}, {"error": "retired", "replacement_id": "MC-914"}),
        ("read_stock", {"part_id": "MC-914"}, {"available": 7, "reserved": 4}),
    ]
    turns = []

    def chat(body):
        if "tools" not in body:
            return _reply("ready")
        assert body["stream"] is False and "hidden scratch" not in str(body)
        assert {tool["function"]["name"] for tool in body["tools"]} == {"find_part", "read_stock"}
        index = len(turns)
        turns.append(body)
        messages = body["messages"]
        assert len(messages) == 1 + 2 * index
        if index:
            name, _, result = steps[index-1]
            assert messages[-1]["tool_name"] == name and json.loads(messages[-1]["content"]) == result
        if outcome == "invented":
            return _reply("MC-914 7")
        if index == 3:
            extra = [{"function": {"name": "unknown"}}] if outcome == "extra_call" else []
            return _reply("MC-914 7", extra, "length" if outcome == "cutoff" else "stop")
        name, args, _ = steps[index]
        if outcome == "wrong_argument" and index == 1:
            args = {"part_id": "other"}
        return _reply(calls=[{"function": {"name": name, "arguments": args}}])

    loaded = [{"name": MODELS[0], "digest": "0" * 64, "size": 100, "size_vram": 100}]
    snapshots = iter([[], loaded, loaded, []])
    assert collect("--models", MODELS[0], "--only", "tools", "--repeat", 1, chat=chat,
                   ps=lambda: httpx.Response(200, json={"models": next(snapshots)})) == 0
    assert len(turns) == {"invented": 1, "wrong_argument": 2}.get(outcome, 4)
    assert all(turn.get("keep_alive") == (0 if i == 3 else None) for i, turn in enumerate(turns))
    assert "hidden scratch" not in capture.read_text()
    report, _, (record,) = score(0 if outcome == "complete" else 1)
    assert record["ok"] is (outcome == "complete")
    assert "Simulated inventory lookup" in report and "Single-request performance" not in report


@pytest.mark.parametrize(("preset", "cases", "calls", "extra"), [
    ("nemotron35", 168, 192, []),
    ("nemotron35", 336, 378, ["--full"]),
    ("nemotron35-code", 24, 30, []),
    ("nemotron35-code", 96, 102, ["--full"]),
])
def test_nemotron_preflight_checks_local_weights_and_requires_only_super_cloud(suite, capsys, preset, cases, calls, extra):
    collect, _, capture = suite
    assert collect("--check", *extra, preset=preset) == 0
    output = capsys.readouterr().out
    assert [line.split()[1] for line in output.splitlines() if " (" in line] == list(NEMOTRON)
    assert f"{cases} planned cases · up to {calls} calls including 6 warm-ups" in output
    rows = [{"name": tag, "digest": "a" * 64}
            for tag in (*NEMOTRON[:-1], "nemotron-3-super:cloud", "nemotron-3.5-super:latest")]
    assert collect("--check", preset=preset, rows=rows) == 2
    assert "missing Ollama tags: nemotron-3.5-super:cloud" in capsys.readouterr().err
    assert collect("--check", preset=preset, metadata={"remote_host": "elsewhere"}) == 2
    assert "cannot verify local execution" in capsys.readouterr().err
    assert not capture.exists()


def test_coding_prompts_are_matched_and_keep_checks_off_the_wire(suite):
    collect, score, capture = suite
    seen = {tag: [] for tag in NEMOTRON}

    def chat(body):
        [message] = body["messages"]
        assert message["role"] == "user" and "tools" not in body
        seen[body["model"]].append(message["content"])
        return _reply("incomplete", reason="length")

    assert collect("--full", preset="nemotron35-code", chat=chat, ps=lambda: httpx.Response(503)) == 0
    manifest = json.loads(capture.read_text().splitlines()[0])
    cases = manifest["cases"]
    assert len(cases) == 16 and len(manifest["quality_rubrics"]) == 8
    assert sum(len(case["files"]) > 1 for case in cases) == 6
    prompts = [case["prompt"] for case in cases]
    assert prompts[:8] == prompts[8:] and len(set(prompts)) == 8
    assert all(calls[1:] == prompts for calls in seen.values())
    assert all(len(case["checks"]) == 4 and
               all(src not in case["prompt"] for src in case["checks"].values()) for case in cases)
    report, answers, results = score(1)
    assert len(results) == 96 and all(not row["ok"] for row in results)
    assert "0/16 | 0/8 | 0/64 | 16 |" in report
    assert "Blind review answer key" in answers
    review = report.split("# Blind answer review")[1]
    assert review.count("### Response F") == 16 and all(tag not in review for tag in NEMOTRON)


def test_flint_preflight_requires_all_three_local_tags_without_inference(suite, capsys):
    collect, _, capture = suite
    assert collect("--check", preset="flint11-code") == 0
    output = capsys.readouterr().out
    assert [line.split()[1] for line in output.splitlines() if " (" in line] == list(FLINT)
    assert "24 planned cases · up to 27 calls including 3 warm-ups" in output
    assert collect("--check", "--full", preset="flint11-code") == 0
    assert "108 planned cases · up to 111 calls including 3 warm-ups" in capsys.readouterr().out
    rows = [{"name": tag, "digest": "a" * 64} for tag in (*FLINT[1:], "kimi-k3.1-pro:cloud")]
    assert collect(preset="flint11-code", rows=rows) == 2
    assert "missing Ollama tags: flint-1.1:latest" in capsys.readouterr().err
    assert collect("--models", "kimi-k3.1-pro:cloud", preset="flint11-code", rows=rows) == 2
    assert "expected one installed local tag" in capsys.readouterr().err
    assert collect(preset="flint11-code", metadata={"remote_model": "remote"}) == 2
    assert "cannot verify local execution" in capsys.readouterr().err
    assert not capture.exists()


@pytest.mark.parametrize(("preset", "models", "selected"), [
    ("flint11-code", FLINT, {"code-regression-tests", "code-profile-merge", "code-wire-resync",
                              "code-reversible-circuit"}),
    ("nemotron35-code", NEMOTRON, {"code-regression-tests", "code-batch-fetch"}),
])
def test_compact_coding_keeps_two_matched_passes_and_only_their_rubrics(suite, preset, models, selected):
    collect, score, capture = suite
    seen = {m: [] for m in models}

    def chat(body):
        seen[body["model"]].append(body["messages"][0]["content"])
        return _reply("incomplete", reason="length")

    assert collect(preset=preset, chat=chat, ps=lambda: httpx.Response(503)) == 0
    manifest = json.loads(capture.read_text().splitlines()[0])
    assert set(manifest["quality_rubrics"]) == selected
    cases = manifest["cases"]
    assert {c["name"] for c in cases} == selected | {name + "#2" for name in selected}
    prompts = [case["prompt"] for case in cases]
    assert prompts == prompts[:len(selected)] * 2
    assert all(calls[1:] == prompts for calls in seen.values())
    report, _, rows = score(1)
    assert len(rows) == 24
    assert report.count(f"| 0/{len(cases)} | 0/{len(selected)} | 0/{4 * len(cases)} |") == len(models)
    if preset == "flint11-code":
        assert report.count("| Original | 0/4 | 0/16 |") == 3
        assert report.count("| New | 0/4 | 0/16 |") == 3


def test_flint_can_target_an_omitted_case_and_override_the_sample_count(suite, capsys):
    collect, _, capture = suite
    assert collect("--check", "--only", "stock-import", "--repeat", "1", preset="flint11-code") == 0
    assert "3 planned cases · up to 6 calls including 3 warm-ups" in capsys.readouterr().out
    assert not capture.exists()


def test_flint_fresh_matched_challenges_and_offline_breakdown(suite):
    import eval_coding

    collect, score, capture = suite
    seen = {model: [] for model in FLINT}

    def chat(body):
        [message] = body["messages"]
        assert message["role"] == "user" and "tools" not in body
        seen[body["model"]].append(message["content"])
        return _reply("incomplete", reason="length")

    assert collect("--full", preset="flint11-code", chat=chat, ps=lambda: httpx.Response(503)) == 0
    manifest = json.loads(capture.read_text().splitlines()[0])
    cases = manifest["cases"]
    assert len(manifest["quality_rubrics"]) == 12
    assert [{k: v for k, v in c.items() if k != "series"} for c in cases[:8]] == eval_coding.load_cases()
    assert {c["name"] for c in cases[8:12]} == {
        "code-stock-import", "code-cache-tests", "code-wire-resync", "code-reversible-circuit",
    }
    prompts = [c["prompt"] for c in cases]
    assert prompts == prompts[:12] * 3 and len(set(prompts)) == 12
    assert all(calls[1:] == prompts for calls in seen.values())
    assert all(src not in case["prompt"] for case in cases for src in case["checks"].values())
    report, answers, records = score(1)
    assert len(records) == 108 and all(not r["ok"] for r in records)
    assert "0/36 | 0/12 | 0/144 | 36 |" in report
    assert report.count("| Original | 0/24 | 0/96 |") == 3
    assert report.count("| New | 0/12 | 0/48 |") == 3
    review = report.split("# Blind answer review")[1]
    assert review.count("### Response C") == 36 and all(model not in review for model in FLINT)
    assert "Blind review answer key" in answers and "Blind review answer key" not in report


def test_qwen4_code_preflight_is_local_and_requires_only_qwen4(suite, capsys):
    collect, _, capture = suite
    assert collect("--check", preset="qwen4-code") == 0
    output = capsys.readouterr().out
    assert "12 planned cases · up to 13 calls including 1 warm-up" in output
    assert "qwen4:latest" in output and "qwen3.8" not in output
    assert collect(preset="qwen4-code", rows=[]) == 2
    assert collect(preset="qwen4-code", metadata={"remote_model": "remote"}) == 2
    assert not capture.exists()


def test_qwen4_code_matches_full_flint_first_pass_and_runs_hidden_checks(suite):
    collect, score, capture = suite
    assert collect("--full", preset="flint11-code", chat=lambda _: _reply("ready"),
                   ps=lambda: httpx.Response(503)) == 0
    flint = json.loads(capture.read_text().splitlines()[0])
    capture.rename(capture.with_name("reference.jsonl"))
    prompts = []

    def chat(body):
        assert body["model"] == "qwen4:latest" and "tools" not in body
        [message] = body["messages"]
        prompts.append(message["content"])
        if "Implement circuit.Circuit" in message["content"]:
            return _reply("class Circuit:\n    def __init__(self, n): pass")
        return _reply("ready") if len(prompts) == 1 else _reply(reason="length")

    assert collect(preset="qwen4-code", chat=chat, ps=lambda: httpx.Response(503)) == 0
    manifest = json.loads(capture.read_text().splitlines()[0])
    assert manifest["cases"] == flint["cases"][:12]
    assert manifest["quality_rubrics"] == flint["quality_rubrics"]
    assert prompts[1:] == [case["prompt"] for case in flint["cases"][:12]]
    report, answers, records = score(1)
    assert len(records) == 12 and {r["model"] for r in records} == {"qwen4:latest"}
    assert "| qwen4:latest | 0/12 | — | 0/48 | 11 |" in report
    assert "Original | 0/8 | 0/32" in report and "New | 0/4 | 0/16" in report
    assert records[-1]["checks"]["test_graph-oracle"] is False
    assert "AttributeError" in answers and "Blind review answer key" in answers


def test_flint_skips_failed_warmup_and_runs_new_checks_offline(suite):
    collect, score, _ = suite
    calls = []

    def chat(body):
        calls.append(body["model"])
        if body["model"] == FLINT[0]:
            return httpx.Response(500)
        return _reply("class Circuit:\n    def __init__(self, n): pass")

    assert collect("--only", "reversible-circuit", "--repeat", "1", preset="flint11-code",
                   chat=chat, ps=lambda: httpx.Response(503)) == 0
    assert calls == [FLINT[0], FLINT[1], FLINT[1], FLINT[2], FLINT[2]]
    report, answers, rows = score(1)
    assert "Warm-up failed" in report and "Warm-up failed" in answers
    assert [r["model"] for r in rows] == list(FLINT[1:])
    assert all(r["checks"]["test_graph-oracle"] is False for r in rows)
    assert "AttributeError" in answers and "Original |" not in report


def test_coding_runs_both_modules_offline_and_distinguishes_missing_sources(suite, monkeypatch):
    import eval_coding

    collect, score, _ = suite
    layers = """```python
# layers.py
def overlay(base, changes):
    return {**base, **changes}
```"""
    profiles = """```python
# profiles.py
from layers import overlay
def resolve(profiles, name):
    settings = []
    while name is not None:
        settings.append(profiles[name]["settings"])
        name = profiles[name].get("extends")
    result = {}
    for layer in reversed(settings):
        result = overlay(result, layer)
    return result
```"""
    replies = iter([_reply("ready"), _reply(layers + "\n" + profiles), _reply(layers)])
    with monkeypatch.context() as block:
        block.setattr(eval_coding, "run_checks", lambda *_: pytest.fail("code ran in collector"))
        assert collect("--only", "profile-merge", "--models", NEMOTRON[0], preset="nemotron35-code",
                       ps=lambda: httpx.Response(503), chat=lambda _: next(replies)) == 0
    report, answers, (partial, missing) = score(1)
    assert partial["checks"]["test_deep-chain"] is True
    assert partial["checks"]["test_inheritance"] is False
    assert missing["checks"]["code_block"] is False
    assert missing["checks"]["test_deep-chain"] is None
    assert "expected 2 source blocks" in answers and "1/8 | 1 |" in report


@pytest.mark.parametrize(("preset", "models"), [
    ("nemotron35-code", NEMOTRON[-2:]), ("flint11-code", FLINT[:2]),
])
def test_coding_scores_partial_progress_and_consistency_from_held_out_checks(suite, preset, models):
    collect, score, capture = suite
    valid = """```python
# test_shipments.py
import unittest
from shipments import plan
class Tests(unittest.TestCase):
    def test_batches(self):
        rows = [('Z', 4), ('A', 1), ('A', 1), ('Z', 4)]
        expected = rows.copy()
        self.assertEqual(plan(rows, 5, 4), [('Z','A'), ('A','Z')])
        self.assertEqual(rows, expected)
        self.assertEqual(plan(rows, 20, 2), [('Z','A'), ('A','Z')])
        for w in (True, 6):
            with self.assertRaises(ValueError):
                plan([('A', w)], 5, 1)
```"""
    replies = iter([_reply("ready"), _reply(valid), _reply(valid.replace("(True, 6)", "(6,)")),
                    _reply("ready"), _reply(valid), _reply(valid)])
    assert collect("--only", "regression-tests", "--models", ",".join(models), "--repeat", "2",
                   preset=preset, chat=lambda _: next(replies), ps=lambda: httpx.Response(503)) == 0
    # Fixed timings distinguish warm-ups, missed attempts and successful solutions.
    lines = [json.loads(line) for line in capture.read_text().splitlines()]
    for reply, seconds in zip(lines[1:], (90, 8, 14, 90, 8, 14), strict=True):
        reply["timing"]["total_s"] = seconds
    capture.write_text("".join(json.dumps(line) + "\n" for line in lines))
    report, answers, results = score(1)
    assert [r["ok"] for r in results] == [True, False, True, True]
    assert "1/2 | 0/1 | 7/8 | 0 |" in report and "2/2 | 1/1 | 8/8 | 0 |" in report
    assert results[1]["checks"]["test_contracts"] is False
    assert "missed defect: bool" in answers and "contracts failed" in report
    if preset == "flint11-code":
        assert "| Original | 1/2 | 7/8 | 22.0 | 22.0 |" in report
        assert "| Original | 2/2 | 8/8 | 22.0 | 11.0 |" in report


@pytest.mark.parametrize("all_failed", [True, False])
def test_nemotron_load_failure_skips_repeated_calls_and_retains_other_scores(suite, all_failed):
    collect, score, _ = suite
    calls = []

    def chat(body):
        calls.append(body["model"])
        if all_failed or body["model"] == NEMOTRON[-1]:
            return httpx.Response(500)
        return _reply("COLD_START_MS: 2140")

    assert collect("--only", "ground-fact-present", "--models", ",".join(NEMOTRON[-2:]),
                   preset="nemotron35", chat=chat) == 0
    report, answers, records = score(1)
    assert calls.count(NEMOTRON[-1]) == 1
    assert "Warm-up failed" in answers and "Warm-up failed" in report
    assert len(records) == (0 if all_failed else 2)
    assert all(row["model"] == NEMOTRON[-2] and row["ok"] for row in records)


def test_nemotron_mixed_comparison_and_residency(suite):
    collect, score, capture = suite
    calls = []

    def chat(body):
        calls.append(body["model"])
        if "tools" in body:
            return httpx.Response(400, json={"error": "model does not support tools"})
        return _reply("A brief answer.")

    def ps():
        if not calls:
            return httpx.Response(200, json={"models": []})
        tag = calls[-1]
        assert tag.endswith(":latest")
        if tag == NEMOTRON[1]:
            return httpx.Response(503)
        return httpx.Response(200, json={"models": [
            {"name": "unrelated-owner", "digest": "0" * 64},
            {"name": tag, "digest": "b" * 64, "size": 999 << 30},
            {"name": tag, "digest": "sha256:" + str(NEMOTRON.index(tag)) * 64,
             "size": 24 << 30, "size_vram": 22 << 30, "context_length": 8192},
        ]})

    assert collect("--full", preset="nemotron35", chat=chat, ps=ps) == 0
    assert calls == [model for model in NEMOTRON for _ in range(57)]
    assert "unrelated-owner" not in capture.read_text() and "hidden scratch" not in capture.read_text()
    report, answers, records = score(1)
    assert len(records) == 336 and len({r["skill"] for r in records}) == 9
    assert all(r["ollama"]["tag_digest"] == str(NEMOTRON.index(r["model"])) * 64 for r in records)
    assert "# Nemotron 3.5" in report and "Mistral" not in report
    assert "nemotron-3.5-super:cloud` | Cloud |" in report
    assert "nemotron-3.5-bolt:latest` | 24.00 | 22.00 | 8192 |" in report
    assert "nemotron-3.5-bolt:latest was only partly GPU resident" in report
    assert "nemotron-3.5-super:latest" not in report
    assert "nemotron-3.5-lightning:latest` | — | — | — |" in report
    review = report.split("# Blind answer review")[1]
    assert review.count("### Response F") == 24 and all(model not in review for model in NEMOTRON)
    assert "Blind review answer key" in answers and "Blind review answer key" not in report


def test_releases_only_new_benchmark_models_after_final_case_and_waits_for_removal(suite, capsys):
    collect, score, capture = suite
    models = (*NEMOTRON[:2], NEMOTRON[-1])
    calls = []
    other = {"name": "other-user", "digest": "e" * 64}
    rows = [{"name": tag, "digest": f"sha256:{str(i)*64}", "size": 24 << 30, "size_vram": 19 << 30}
            for i, tag in enumerate(models[:2])]
    snapshots = iter([[], [rows[0]], [rows[0]], [rows[0]], [], [], [rows[1]], [rows[1]], []])

    def ps():
        resident = next(snapshots)
        calls.append(("ps", bool(resident)))
        return httpx.Response(200, json={"models": [other, *resident]})

    def chat(body):
        calls.append((body["model"], body.get("keep_alive")))
        return _reply("COLD_START_MS: 2140")

    assert collect("--only", "ground-fact-present", "--models", ",".join(models), "--repeat", "2",
                   preset="nemotron35", chat=chat, ps=ps) == 0
    assert calls == [
        ("ps", False), (models[0], None), ("ps", True), (models[0], None), ("ps", True), (models[0], 0),
        ("ps", True), ("ps", False),
        ("ps", False), (models[1], None), ("ps", True), (models[1], None), ("ps", True), (models[1], 0),
        ("ps", False), *[(models[2], None)] * 3,
    ]
    assert "other-user" not in capture.read_text()
    assert "only partly GPU resident" in capsys.readouterr().err
    report, _, records = score(0)
    assert all(row["ok"] for row in records) and "CPU work can distort timing" in report


@pytest.mark.parametrize("condition", ["already-loaded", "alias", "unknown", "invalid", "replaced", "shared"])
def test_does_not_expire_preexisting_or_unconfirmed_models(suite, condition):
    collect, _, _ = suite
    tag = QWEN_CODE[0]
    loaded = {"name": tag, "digest": "0" * 64, "size": 100}
    alias = {**loaded, "name": "shared-local:latest"}
    initial = {
        "already-loaded": [loaded], "alias": [alias], "unknown": None,
        "invalid": [{"name": tag}], "replaced": [], "shared": [],
    }[condition]
    final = [{**loaded, "digest": "a" * 64}] if condition == "replaced" else [loaded, alias]
    snapshots = iter([initial, [loaded], final])

    def ps():
        snapshot = next(snapshots)
        return httpx.Response(503) if snapshot is None else httpx.Response(200, json={"models": snapshot})

    def chat(body):
        assert "keep_alive" not in body
        return _reply("ready")

    assert collect("--only", "profile-merge", preset="qwen4-code", ps=ps, chat=chat) == 0


def test_unconfirmed_release_warns_and_continues_without_extra_generation(suite, monkeypatch, capsys):
    import eval_cloud_models as harness

    collect, _, _ = suite
    now = 0.0
    calls = []

    def advance(seconds):
        nonlocal now
        now += seconds

    def ps():
        rows = [{"name": QWEN_CODE[0], "digest": "0" * 64, "size": 100}] if calls else []
        return httpx.Response(200, json={"models": rows})

    def chat(body):
        calls.append(body.get("keep_alive"))
        return _reply("ready")

    monkeypatch.setattr(harness, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance))
    assert collect("--only", "profile-merge", preset="qwen4-code", ps=ps, chat=chat) == 0
    assert "could not confirm GPU release" in capsys.readouterr().err
    assert calls == [None, 0] and now == pytest.approx(3.0)
