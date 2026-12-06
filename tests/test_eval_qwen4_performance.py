"""Offline Qwen 4 report checks with an Ollama-shaped capture."""

import importlib
import json
from argparse import Namespace
from pathlib import Path

import pytest


@pytest.fixture
def bakeoff(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "evals"))
    return importlib.import_module("eval_cloud_models")


@pytest.fixture
def capture_rows(bakeoff):
    tags = {"qwen4:latest": "local-digest", "kimi-k3.1-pro:cloud": "cloud-digest"}
    case = {"name": "marker", "prompt": "State the benchmark marker.", "answer_contains": ["benchmark marker"]}
    cases = bakeoff._expand_repeats([case], 3)
    manifest = {"preset": "qwen4-performance", "warmups": True, "cases": cases, "tags": tags}
    cases_by_model = bakeoff._expand_sweep(cases, list(tags))
    rows = []
    for model in tags:
        rows.append({
            "model": model, "warmup": True, "answer": "discarded warm-up answer", "error": "",
            "timing": {"ttft_s": 20.0, "total_s": 30.0, "done_reason": "stop"},
            **({"load_s": 21.0} if model == "qwen4:latest" else {}),
        })
        for index, case in enumerate(item for item in cases_by_model if item["model"] == model):
            rows.append({
                "name": case["name"], "answer": "This is the benchmark marker.", "error": "",
                "timing": {"ttft_s": 2.0 + 2 * index, "total_s": 5.0 + 2 * index, "done_reason": "stop"},
            })
    rows[1].update(prompt_tokens=100, output_tokens=60, prompt_eval_s=2.0, eval_s=4.0, provider_total_s=4.8)
    rows[2].update(prompt_tokens=100, output_tokens=0, prompt_eval_s=0, eval_s=4.0)
    rows[3].update(error="HTTP 429 from Ollama", timing={"total_s": 0.01})
    rows[7]["timing"]["done_reason"] = "length"
    return manifest, rows


def _write_capture(path, manifest, rows):
    path.write_text("\n".join(map(json.dumps, [manifest, *rows])) + "\n")


@pytest.fixture
def paths(tmp_path):
    return Namespace(**{
        key: tmp_path / filename
        for key, filename in {
            "capture": "raw.jsonl",
            "answers": "answers.md",
            "results": "results.json",
            "compare": "compare.md",
        }.items()
    })


def test_performance_scores_only_measured_rows_and_reports_native_telemetry(
    bakeoff, capture_rows, paths, monkeypatch, capsys,
):
    def unexpected_network(**_):
        pytest.fail("scoring must use the capture offline")

    monkeypatch.setattr(bakeoff.httpx, "Client", unexpected_network)
    _write_capture(paths.capture, *capture_rows)
    assert bakeoff.score(paths) == 1
    assert "4/6 cases passed all applicable checks" in capsys.readouterr().out

    records = json.loads(paths.results.read_text())
    assert len(records) == 6
    assert records[0]["ollama"]["prompt_tokens"] == 100
    assert records[0]["ollama"]["output_tokens"] == 60
    assert records[0]["ollama"]["provider_total_s"] == 4.8
    assert records[0]["ollama"]["prompt_eval_s"] == 2.0
    assert records[0]["ollama"]["eval_s"] == 4.0
    assert records[3]["ollama"]["load_s"] is None
    assert "discarded warm-up answer" not in paths.answers.read_text()

    report = paths.compare.read_text()
    assert "| `qwen4:latest` | Local | 2/3 | 2 | 1 | 0 | — | `local-digest` |" in report
    assert "| `kimi-k3.1-pro:cloud` | Cloud | 2/3 | 3 | 0 | 1 | — | `cloud-digest` |" in report
    assert "| `qwen4:latest` | 3.00 / 4.00 (n=2) | 6.00 / 7.00 (n=2) | 50.00 / 50.00 (n=1) | 15.00 / 15.00 (n=1) |" in report
    assert "| `kimi-k3.1-pro:cloud` | 4.00 / 6.00 (n=3) | 7.00 / 9.00 (n=3) | — (n=0) | — (n=0) |" in report
    assert "| `qwen4:latest` | Completed | 20.00 | 30.00 | 21.00 |" in report
    assert "HTTP 429 from Ollama" in report
    assert "| `kimi-k3.1-pro:cloud` | Completed | 20.00 | 30.00 | — |" in report


@pytest.mark.parametrize("issue", ["missing", "duplicate", "swapped", "unexpected model"])
def test_incomplete_or_out_of_order_performance_captures_do_not_publish(bakeoff, capture_rows, paths, issue):
    manifest, rows = capture_rows
    if issue == "missing":
        rows.pop(4)
    elif issue == "duplicate":
        rows.insert(4, rows[0])
    elif issue == "swapped":
        rows[0], rows[1] = rows[1], rows[0]
    else:
        rows[0]["model"] = "unknown:latest"
    _write_capture(paths.capture, manifest, rows)
    with pytest.raises(ValueError, match="capture is incomplete"):
        bakeoff.score(paths)
    assert not paths.answers.exists()
    assert not paths.results.exists()
    assert not paths.compare.exists()
