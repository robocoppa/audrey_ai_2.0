"""The picker and chat advice use the same measured, access-filtered ratings."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from audrey.model_advice import model_advice_message, model_advice_query
from audrey.model_catalog import configured_models, discover_models
from audrey.model_scores import _Evidence, _registry, model_scorecard
from audrey.routes.app.models import model_response

EVALS = Path(__file__).parents[1] / "evals"
CFG = SimpleNamespace(
    raw={
        "passthrough": {"enabled": True, "allowed_models": ["qwen4:latest"]},
        "private_processing": {"enabled": True},
    },
    model_registry={},
)


def _row(case, points, samples=1, date="2026-11-27"):
    return {"source": f"{date}-example", "case": case, "samples": samples,
            "points": {"coding": points}, "note": "Example."}


def test_averages_cases_without_overweighting_repeats_or_mixing_in_speed():
    evidence = _Evidence.model_validate({
        "observations": [_row("first", [0, 3], 3), _row("second", [1, 1], date="2026-12-06")],
        "speed": {"as_of": "2026-12-16", "first_text_seconds": 0.5, "total_seconds": 30},
    })
    assert evidence.ratings()["coding"].model_dump(mode="json") == {
        "score": 5.0, "samples": 4, "as_of": "2026-12-06",
    }
    assert "writing" not in evidence.ratings()
    evidence.observations.pop()
    assert evidence.ratings()["coding"].score == 0


@pytest.mark.parametrize("observation", [
    _row("first", [1, 2]), _row("next", [1, 0]), _row("next", [3, 2]),
    _row("next", [True, 1]), _row("next", [1, "2"]),
    _row("next", [-1, 2]), _row("next", [0, 1], 0), _row("next", [1, 1], date="not-a-date"),
    {**_row("next", [0, 1]), "points": {"typo": [1, 2]}},
])
def test_invalid_or_duplicate_evidence_is_never_published(observation):
    with pytest.raises((ValidationError, ValueError)):
        _Evidence.model_validate({"observations": [_row("first", [0, 1]), observation]}).ratings()


def test_impossible_latency_is_rejected():
    with pytest.raises(ValidationError):
        _Evidence.model_validate({
            "observations": [_row("first", [0, 1])],
            "speed": {"as_of": "2026-12-16", "first_text_seconds": 4, "total_seconds": 3},
        })


def test_every_paired_task_observation_maps_to_an_actual_reply():
    name = "2026-12-17-model-picker-answers.json"
    answers = json.loads((EVALS / "results" / name).read_text())
    prompts = json.loads((EVALS / "cases" / "eval_prompts_scorecard.json").read_text())
    entries = json.loads((EVALS / "model-scorecards.json").read_text())
    expected = {
        (key, case) for key, cases in answers.items() for case, reply in cases.items()
        if reply["answer"].strip() and 0 <= reply["first_text_seconds"] <= reply["total_seconds"]
    }
    assert expected and {case for _, case in expected} == {item["name"] for item in prompts}
    assert {
        (key, row["case"]) for key, entry in entries.items() for row in entry["observations"]
        if row["source"] == name and row["samples"] == 1
    } == expected


def test_shipped_registry_is_valid_and_contains_real_evidence_for_all_three_columns():
    entries = json.loads((EVALS / "model-scorecards.json").read_text())
    assert entries.keys() == _registry().keys()
    for key, entry in entries.items():
        validated = _Evidence.model_validate(entry)
        digest, scores, speed = _registry()[key]
        assert (digest, scores, speed) == (validated.digest, validated.ratings(), validated.speed)
        if digest:
            assert key.startswith("direct/")
            source = next(row.source for row in validated.observations if "onbox-answers" in row.source)
            assert digest in (EVALS / "results" / source).read_text()
    for key in ("auto", "fast", "deep", "direct/kimi-k3.1-pro:cloud", "direct/qwen4:latest",
                "direct/glm-5.4:cloud", "direct/deepseek-v4.1-flash:1214-cloud", "direct/ergo:cloud"):
        assert {"reasoning", "writing", "coding"} <= _registry()[key][1].keys()


async def test_replaced_tag_loses_scores_and_latency_without_leaking_inventory_identifiers():
    digest = _registry()["direct/qwen4:latest"][0]
    ollama = SimpleNamespace(tags=AsyncMock(return_value=[
        {"name": "qwen4:latest", "modified_at": "2026-12-17T12:30:00Z", "digest": "sha256:" + digest},
        {"name": "qwen4:latest", "modified_at": "2026-12-17T12:00:00Z", "digest": "a" * 64},
    ]))
    inventory = await discover_models(CFG, ollama)
    model, = [model for model in inventory.models if model.kind == "direct"]
    published = model_response(replace(model, label="My Qwen"))
    assert published.scorecard.scores and published.scorecard.speed
    assert digest not in published.model_dump_json()
    replaced = replace(model, digest="f" * 64)
    assert model_scorecard(replaced).model_dump() == {"location": "local", "scores": {}, "speed": None}
    assert "changed since testing" in model_response(replaced).strengths
    assert model_scorecard(replace(model, concrete_model="qwen4:other")).scores == {}


def test_advice_respects_access_and_matches_what_the_picker_says():
    models = {m.id: m for m in configured_models(CFG)}
    private = models["private"]
    qwen = models["direct/qwen4:latest"]
    disabled = replace(qwen, id="direct/hidden:latest", enabled=False)
    assert private.protocol_model == models["local"].protocol_model
    assert model_scorecard(private).location == "local"
    assert model_scorecard(private).scores == _registry().get("private", (None, {}))[1]
    advice = model_advice_message("Compare writing scores", [qwen, private, disabled])["content"]
    choices = json.loads(advice.split("Selectable choices (relevant subset): ")[1].split("\n")[0])
    assert [item["id"] for item in choices] == ["private", qwen.id]
    rating = model_response(qwen).scorecard.scores["writing"]
    assert choices[1]["ratings"]["writing"] == [rating.score, rating.samples]


def test_large_catalog_preserves_requested_model_and_report_in_advice_budget():
    models = list(configured_models(CFG))
    qwen = next(m for m in models if m.kind == "direct")
    catalog = [replace(qwen, id=f"direct/extra-{i}", label="x" * 100) for i in range(30)] + models
    query = "Show Qwen4 model scores for coding, reasoning and writing"
    assert model_advice_query(query) == query
    assert model_advice_query("Show the game scores") is None
    content = model_advice_message(query, catalog)["content"]
    assert len(content) <= 12_000
    assert '"id": "direct/qwen4:latest"' in content
    assert "## Model picker scores" in content


def test_supplemental_scores_match_saved_checks_and_exclude_unmeasured_results():
    entries = json.loads((EVALS / "model-scorecards.json").read_text())
    for report in ("2026-12-17-picker-skills.json", "2026-12-17-picker-vision.json"):
        results = json.loads((EVALS / "results" / report).read_text())
        for row in results["results"]:
            key = "direct/" + row["model"]
            published = [
                item for item in entries.get(key, {}).get("observations", [])
                if item["source"] == report and item["case"] == row["case"]
            ]
            if row["status"] == "scored":
                item, = published
                checks = row["checks"].values()
                assert row["points"] == [sum(checks), len(checks)]
                assert item["points"] == {row["skill"]: row["points"]}
                assert item["samples"] == row["samples"]
            else:
                assert not published
