"""Blind review exports keep provider metadata out of the review packet."""
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

_EVALS = Path(__file__).resolve().parents[1] / "evals"


@pytest.fixture
def quality(monkeypatch):
    monkeypatch.syspath_prepend(str(_EVALS))
    return importlib.import_module("eval_cloud_quality")


def test_quality_rubrics_cover_existing_prompts(quality):
    suite = json.loads((_EVALS / "cases" / "eval_prompts_cloud_models.json").read_text())
    rubrics = quality.load_quality_rubrics()
    assert len(rubrics) == 12
    assert rubrics.keys() <= {case["name"] for case in suite}
    assert all(len(criteria) == 3 for criteria in rubrics.values())


def test_quality_review_groups_repeats_and_preserves_blinding(quality):
    models = ("model-one:cloud", "model-two:cloud", "model-three:cloud")
    cases = [
        {"name": f"{name} [{model}]", "model": model, "prompt": "Prompt with `x`."}
        for model in models
        for name in ("test-case", "test-case#2")
    ]
    hostile_markdown = "~~~\n<script>fake</script>\n### Response A\n~~~"
    results = [
        SimpleNamespace(
            name=case["name"], model=case["model"],
            answer=f"Reply {index}\n{hostile_markdown}" if index != 5 else "",
            error=f"upstream error from {case['model']}" if index == 5 else "",
            checks={"code_runs": True, "not_truncated": index != 4},
        )
        for index, case in enumerate(cases)
    ]
    rubrics = {"test-case": ["Accuracy", "Complete coverage", "Clear explanation"]}

    packet, key = quality.render_quality_review(cases, results, rubrics)

    assert quality.render_quality_review(cases, results, rubrics) == (packet, key)
    assert packet.count("**Prompt**") == 2
    assert packet.count("| Criterion | A | B | C |") == 2
    assert "~~~~text\nReply 0\n" + hostile_markdown + "\n~~~~" in packet
    assert "Incomplete response." in packet
    assert "Response unavailable for scoring." in packet
    assert "upstream error" not in packet
    for model in models:
        assert model not in packet
        assert key.count(f"`{model}`") == 2
    assert packet.splitlines()[2] == key.splitlines()[2]
    assert "| test-case#2 |" in key
