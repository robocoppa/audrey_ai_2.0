"""The picker and chat advice use the same measured, access-filtered ratings."""
from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import median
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


def test_grouped_cases_have_the_same_weight_as_individually_reported_prompts():
    single = _row("third", [0, 6])
    grouped = _Evidence.model_validate({"observations": [_row("first, second", [9, 12], 6), single]})
    separate = _Evidence.model_validate({"observations": [
        _row("first", [6, 6], 3), _row("second", [3, 6], 3), single,
    ]})
    assert grouped.ratings() == separate.ratings()
    assert grouped.ratings()["coding"].score == 5.0
    assert grouped.ratings()["coding"].samples == 7


@pytest.mark.parametrize("observation", [
    _row("first", [1, 2]), _row("next", [1, 0]), _row("next", [3, 2]),
    _row("next", [True, 1]), _row("next", [1, "2"]),
    _row("next", [-1, 2]), _row("next", [0, 1], 0), _row("next", [1, 1], date="not-a-date"),
    _row("first, second", [2, 2], 2), _row("next, next", [2, 2], 2), _row("next, ", [0, 2], 2),
    _row("next, last", [0, 2], 3), _row("next, last", [0, 3], 2),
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


def test_dispatch_gives_partial_credit_for_one_effective_rounding_example():
    answers = json.loads((EVALS / "results" / "2026-12-17-model-picker-answers.json").read_text())
    key = "direct/medgemma:27b"
    response = answers[key]["scorecard-dispatch"]["answer"]
    assertions = json.loads(response.strip().removeprefix("```json").removesuffix("```"))["Fix"]["Assert Statements"]
    assert "assert crates(137, 12) == 12" in assertions and round(137 / 12) != 12
    assert "assert crates(138, 12) == 12" in assertions and round(138 / 12) == 12
    assert _registry()[key].scores["coding"].score == 8.3


def test_shipped_registry_is_valid_and_contains_real_evidence_for_all_three_columns():
    entries = json.loads((EVALS / "model-scorecards.json").read_text())
    assert entries.keys() == _registry().keys()
    for key, entry in entries.items():
        validated = _Evidence.model_validate(entry)
        card = _registry()[key]
        assert card.digest == validated.digest
        assert card.scores == validated.ratings()
        assert card.speed == validated.speed
        assert card.primary_benchmark == validated.primary_benchmark
        if card.digest:
            assert key.startswith("direct/")
            sources = {EVALS / "results" / row.source for row in validated.observations}
            assert any(source.is_file() and card.digest in source.read_text() for source in sources)
    for key in ("auto", "fast", "deep", "direct/kimi-k3.1-pro:cloud", "direct/qwen4:latest",
                "direct/glm-5.4:cloud", "direct/deepseek-v4.1-flash:1214-cloud", "direct/ergo:cloud"):
        assert {"reasoning", "writing", "coding"} <= _registry()[key].scores.keys()


def test_muse_15_uses_its_own_default_thinking_results_and_distinct_prompt_mix():
    tag = "muse-glimmer-1.5:latest"
    name = "2026-12-20-muse-glimmer-1.5-local.json"
    report = json.loads((EVALS / "results" / name).read_text())
    model, = [row for row in report["models"] if row["tag"] == tag]
    arm, = [row for row in model["text"] if row["think"] == "default"]
    card = _registry()[f"direct/{tag}"]
    assert card.digest == model["digest"] != _registry()["direct/muse-glimmer:latest"].digest
    assert card.primary_benchmark == "other"
    assert card.speed.total_seconds == round(arm["turn_median_s"], 2)
    assert card.speed.first_text_seconds == round(median(r["first_text_s"] for r in arm["replies"][:10]), 2)
    entry = json.loads((EVALS / "model-scorecards.json").read_text())[f"direct/{tag}"]
    reviewed = report["review"]["cases_by_tag_and_thinking"][f"{tag}/default"]
    for row in entry["observations"]:
        assert row["source"] == name
        case = row["case"]
        if case in reviewed:
            expected = [sum(reviewed[case]["criteria"]), 6]
        elif case in model["skills"]:
            checks = model["skills"][case]["checks"]
            expected = [sum(checks.values()), len(checks)]
        elif case == "reasoning-decimal-compare":
            expected = [arm["decimal_correct_of_3"], 3]
        else:
            assert set(case.split(", ")) == {r["case"] for r in arm["replies"] if "code" in r}
            expected = [arm["unit_passes_of_10"], 10]
        assert all(points == expected for points in row["points"].values())


NEMOTRON_REVIEW = "2026-12-23-204434-nemotron35-review.json"


@pytest.mark.parametrize(("name", "tag"), [
    ("2026-12-21-142437-mistral5-nano-review.json", "mistral-5-nano:latest"),
    (NEMOTRON_REVIEW, "nemotron-3.5-bolt:latest"),
    (NEMOTRON_REVIEW, "nemotron-3.5-lightning:latest"),
    (NEMOTRON_REVIEW, "nemotron-3.5-super:cloud"),
])
def test_picker_uses_both_saved_draws_and_the_matching_blind_reviews(name, tag):
    review = json.loads((EVALS / "results" / name).read_text())
    answers = (EVALS / "results" / review["answer_key"]).read_text()
    letters = {}
    for line in answers.splitlines():
        if line.endswith(f"| `{tag}` |"):
            case, letter, _ = line.strip("| ").split(" | ")
            letters[case] = letter
    entry = json.loads((EVALS / "model-scorecards.json").read_text())[f"direct/{tag}"]
    reviewed = review["scores_by_case_and_letter"]
    for row in entry["observations"]:
        assert row["source"] == review["answer_key"]
        draws = [case + suffix for case in row["case"].split(", ") for suffix in ("", "#2")]
        assert row["samples"] == len(draws)
        assert all(f"## {draw} [{tag}]" in answers for draw in draws)
        if row["case"] in reviewed:
            grades = [reviewed[draw][letters[draw]] for draw in draws]
            for category, points in row["points"].items():
                criteria = 2 if category == "reasoning" else 3
                assert points == [sum(sum(map(int, grade[:criteria])) for grade in grades), 4 * criteria]


def test_nemotron_review_totals_use_the_correct_letter_for_every_draw():
    review = json.loads((EVALS / "results" / NEMOTRON_REVIEW).read_text())
    answers = (EVALS / "results" / review["answer_key"]).read_text()
    comparison = (EVALS / "results" / review["comparison"]).read_text()
    assert review["review_id"] in comparison and review["review_id"] in answers
    grades = review["scores_by_case_and_letter"]
    assert len(grades) == review["matched_attempts"] == 24
    assert review["maximum_points"] == 6 * len(grades)
    for tag, total in review["matched_points"].items():
        lines = [line for line in answers.splitlines() if line.endswith(f"| `{tag}` |")]
        key = dict(line.strip("| ").split(" | ")[:2] for line in lines)
        assert key.keys() == grades.keys()
        assert sum(sum(map(int, grades[case][letter])) for case, letter in key.items()) == total


def test_local_python_review_compares_the_same_first_attempts():
    results = EVALS / "results"
    review = json.loads((results / "2026-12-26-local-python-review.json").read_text())
    grades = review["scores_by_case"]
    prompts, submissions, letters = {}, {}, {}
    for run in review["runs"]:
        answers = (results / run["answer_key"]).read_text()
        comparison = (results / run["comparison"]).read_text()
        assert run["review_id"] in answers and run["review_id"] in comparison
        body, _, key = answers.partition("## Blind review answer key")
        for section in body.split("\n---\n\n## ")[1:]:
            heading, metadata, _ = section.split("\n\n", 2)
            task, tag = heading.removesuffix("]").split(" [")
            if "#" not in task:
                submissions.setdefault(tag, {})[task] = metadata
        for line in key.splitlines():
            if line.startswith("| code-") and "#" not in line:
                task, letter, tag = line.strip("| ").split(" | ")
                letters[task, tag.strip("`")] = "Q" if "qwen4-code" in run["comparison"] else letter
        for task in grades:
            prompt = comparison.split(f"\n## {task}\n", 1)[1].split("\n### Response A", 1)[0]
            assert prompts.setdefault(task, prompt) == prompt

    assert len(grades) == 12 and len(submissions) == 4
    assert submissions.keys() == review["first_pass"].keys()
    for tag, rows in submissions.items():
        assert rows.keys() == grades.keys()
        stats = review["first_pass"][tag]
        assert sum("- status: PASS\n" in row for row in rows.values()) == stats["passes"]
        checks = [check for row in rows.values()
                  for check in row.split("- checks: ")[1].splitlines()[0].split() if check.startswith("test_")]
        assert len(checks) == 48
        assert sum(check.endswith(":✅") for check in checks) == stats["groups"]
        assert sum("groups passed" in row for row in rows.values()) == stats["executed"]
        times = [float(row.split("total:")[1].split("s")[0]) for row in rows.values()]
        assert round(median(times), 2) == stats["median_seconds"]
        assert round(sum(times), 1) == stats["request_seconds"]
        points = {}
        for task, row in grades.items():
            assert sorted(row["order"]) == list("ABCQ")
            grade = row["scores"][row["order"].index(letters[task, tag])]
            points[task] = sum(map(int, grade or "000"))
        assert sum(points.values()) == stats["source_points"]
        assert sum(points[k] for k, v in grades.items() if None not in v["scores"]) == stats["source_points_all_visible"]


def test_flint_advice_uses_the_first_pass_and_explains_the_timing_limit():
    query = "How good is Flint 1.1 for coding?"
    assert model_advice_query(query) == query
    assert model_advice_query("Is flint a rock?") is None
    report = model_advice_message(query, [])["content"]
    assert "Flint 1.1 | 5/12" in report and "Qwen 4 | 8/12" in report
    assert "11.76/18.61 GiB" in report


def test_advanced_coding_advice_tracks_blind_reviews_and_untested_submissions():
    results = EVALS / "results"
    review = json.loads((results / "2026-12-24-195601-nemotron35-code-review.json").read_text())
    comparison = (results / review["comparison"]).read_text()
    answers = (results / review["answer_key"]).read_text()
    assert review["review_id"] in comparison and review["review_id"] in answers
    grades = review["scores_by_case_and_letter"]
    excluded = {case for case, row in grades.items() if None in row.values()}
    assert excluded == set(review["excluded_attempts"])
    assert len(grades) == 16 and len(grades) - len(excluded) == review["matched_attempts"]
    assert sum(review["automated_passes_as_reported"].values()) == 47
    for tag, total in review["points_all_draws"].items():
        lines = [line for line in answers.splitlines() if line.endswith(f"| `{tag}` |")]
        key = dict(line.strip("| ").split(" | ")[:2] for line in lines)
        assert key.keys() == grades.keys()
        points = {case: sum(map(int, grades[case][letter] or "000")) for case, letter in key.items()}
        assert sum(points.values()) == total
        assert sum(value for case, value in points.items() if case not in excluded) == review["matched_points"][tag]
        for case, letter in key.items():
            metadata = answers.split(f"## {case} [{tag}]\n\n")[1].split("\n\n")[0]
            assert (grades[case][letter] is None) == ("done_reason=length" in metadata)


def test_advanced_coding_rescore_reuses_original_answers_and_updates_advice():
    results = EVALS / "results"
    review = json.loads((results / "2026-12-24-195601-nemotron35-code-review.json").read_text())
    rescore = review["rescore"]

    def submissions(run):
        answers = (results / run["answer_key"]).read_text()
        assert run["review_id"] in answers and run["review_id"] in (results / run["comparison"]).read_text()
        # The anonymous letters changed. Match on the case, repeat and model heading.
        entries = answers.partition("## Blind review answer key")[0].split("\n---\n\n## ")[1:]
        return dict(entry.split("\n\n", 1) for entry in entries)

    original, corrected = submissions(review), submissions(rescore)
    assert original.keys() == corrected.keys() and len(corrected) == 96
    assert sum("split by filename comments" in entry for entry in corrected.values()) == 11
    for heading, entry in corrected.items():
        previous, body = original[heading].split("\n\n", 1)
        metadata, same_body = entry.split("\n\n", 1)
        assert body == same_body
        if "split by filename comments" not in metadata:
            assert metadata == previous
    for tag, passes in rescore["automated_passes"].items():
        rows = [entry for heading, entry in corrected.items() if heading.endswith(f"[{tag}]")]
        assert len(rows) == 16 and sum("- status: PASS\n" in row for row in rows) == passes
    assert sum(rescore["automated_passes"].values()) == 56
    advice = model_advice_message("Which local model is best at coding?", [])["content"]
    assert "Nemotron 3.5 Bolt | 10/16" in advice and "Qwen 3.8 | 9/16" in advice
    assert "48/64" in advice and "139.53s" in advice and "64.19s" in advice


async def test_nemotron_repull_keeps_ratings_with_the_measured_tag_and_digest():
    expected = {
        "nemotron-3.5-bolt:latest": (8.8, 8.3, 8.3, 5.17),
        "nemotron-3.5-lightning:latest": (8.8, 5.0, 9.2, 12.86),
        "nemotron-3.5-super:cloud": (8.3, 8.3, 8.8, 1.71),
    }
    review = json.loads((EVALS / "results" / NEMOTRON_REVIEW).read_text())
    comparison = (EVALS / "results" / review["comparison"]).read_text()
    local_super = "nemotron-3.5-super:latest"
    report = json.loads((EVALS / "results" / "2026-12-20-muse-glimmer-1.5-local.json").read_text())
    lightning = "nemotron-3.5-lightning:latest"
    previous, = [row for row in report["models"] if row["tag"] == lightning]
    registry = _registry()
    assert registry["direct/nemotron-3-super:cloud"].scores
    ollama = SimpleNamespace(tags=AsyncMock(return_value=[
        *({"name": tag, "digest": registry[f"direct/{tag}"].digest} for tag in expected),
        {"name": local_super, "digest": registry["direct/nemotron-3.5-super:cloud"].digest},
    ]))
    inventory = await discover_models(CFG, ollama)
    models = {m.concrete_model: m for m in inventory.models if m.kind == "direct"}
    for tag, (reasoning, writing, coding, latency) in expected.items():
        assert any(line.startswith(f"| `{tag}` |") and models[tag].digest in line
                   for line in comparison.splitlines())
        card = model_response(models[tag]).scorecard
        assert card.primary_benchmark == "other"
        assert tuple(card.scores[k].score for k in ("reasoning", "writing", "coding")) == (reasoning, writing, coding)
        assert card.speed.total_seconds == latency
        assert card.scores["agentic"].samples == 2 and card.scores["agentic"].score == 10
        assert "vision" not in card.scores
    changed = model_response(replace(models[lightning], digest=previous["digest"]))
    assert "changed since testing" in changed.strengths and not changed.scorecard.scores
    assert changed.scorecard.speed is None
    local = model_response(models[local_super]).scorecard
    assert not local.scores and local.speed is None


async def test_discovered_mistral_5_nano_publishes_only_measured_ratings_for_the_tested_version():
    tag = "mistral-5-nano:latest"
    digest = "2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0"
    ollama = SimpleNamespace(tags=AsyncMock(return_value=[{"name": tag, "digest": "sha256:" + digest}]))
    inventory = await discover_models(CFG, ollama)
    model, = [item for item in inventory.models if item.id == f"direct/{tag}"]
    card = model_response(model).scorecard
    assert card.primary_benchmark == "other"
    assert {key: (rating.score, rating.samples) for key, rating in card.scores.items()} == {
        "reasoning": (10, 6), "writing": (8.3, 2), "coding": (8.8, 4),
        "mathematics": (10, 4), "knowledge": (10, 8), "research": (10, 6),
        "instructions": (10, 12), "agentic": (10, 2), "context": (10, 2),
    }
    assert (card.speed.first_text_seconds, card.speed.total_seconds, card.speed.tokens_per_second) == (
        7.07, 8.80, 83.75,
    )
    assert not model_scorecard(replace(model, digest="f" * 64)).scores


def test_flash_replies_cover_the_same_eight_prompts_as_glm_54():
    name = "2026-12-17-glm-flash-picker.json"
    report = json.loads((EVALS / "results" / name).read_text())
    prompts = json.loads((EVALS / "cases" / "eval_prompts_cloud_models.json").read_text())
    hashes = {item["name"]: sha256(item["prompt"].encode()).hexdigest() for item in prompts}
    entries = json.loads((EVALS / "model-scorecards.json").read_text())
    flash = entries["direct/glm-5.3-flash:cloud"]["observations"]
    newer = entries["direct/glm-5.4:cloud"]["observations"]
    cases = {row["case"] for row in newer if row["samples"] == 3}
    assert len(cases) == 8
    assert cases == {row["case"] for row in flash if row["source"] == name and row["samples"] == 3}
    assert report["model"] == "glm-5.3-flash:cloud"
    replies = report["responses"]
    assert len(replies) == 24
    assert {(r["case"], r["repeat"]) for r in replies} == {(c, i) for c in cases for i in range(1, 4)}
    for reply in replies:
        assert reply["prompt_sha256"] == hashes[reply["case"]]
        assert reply["finish_reason"] == "stop" and reply["answer"].strip()
        if reply["case"].startswith("code-"):
            assert reply["original_python_check"]
            assert reply["extra_python_check"] == (reply["case"] == "code-hard-tokenizer" and reply["repeat"] == 2)


def test_primary_scores_compare_matching_prompts_and_ignore_unshared_challenges():
    for tag, expected in (("glm-5.3-flash", (9.2, 9.4, 8.6)), ("glm-5.4", (9.4, 10, 9.2))):
        card = _registry()[f"direct/{tag}:cloud"]
        assert card.primary_benchmark == "standard"
        primary = [card.scores[k] for k in ("reasoning", "writing", "coding")]
        assert tuple(r.score for r in primary) == expected
        assert [r.samples for r in primary] == [9, 3, 6]

    entry = json.loads((EVALS / "model-scorecards.json").read_text())["direct/glm-5.4:cloud"]
    original = _Evidence.model_validate(entry).ratings()
    extra = _row("additional", [0, 6])
    extra["points"]["research"] = [0, 6]
    entry["observations"].append(extra)
    revised = _Evidence.model_validate(entry)
    assert revised.primary_benchmark == "standard"
    assert revised.ratings()["coding"] == original["coding"]
    assert revised.ratings()["research"].score < original["research"].score


def test_primary_benchmark_distinguishes_partial_and_unrated_results():
    assert _registry()["cloud"].primary_benchmark == "paired"
    assert _registry()["direct/qwen3-vl:32b"].primary_benchmark is None
    entry = json.loads((EVALS / "model-scorecards.json").read_text())["direct/glm-5.4:cloud"]
    rows = entry["observations"]
    rewrite = next(row for row in rows if row["case"] == "writing-eli5-rewrite")
    rewrite["samples"] = 1
    assert _Evidence.model_validate(entry).primary_benchmark == "other"
    rewrite.update(samples=3, points={"writing": [6, 6]})
    assert _Evidence.model_validate(entry).primary_benchmark == "other"
    rows.remove(rewrite)
    assert _Evidence.model_validate(entry).primary_benchmark == "other"


async def test_replaced_tag_loses_scores_and_latency_without_leaking_inventory_identifiers():
    digest = _registry()["direct/qwen4:latest"].digest
    ollama = SimpleNamespace(tags=AsyncMock(return_value=[
        {"name": "qwen4:latest", "modified_at": "2026-12-17T12:30:00Z", "digest": "sha256:" + digest},
        {"name": "qwen4:latest", "modified_at": "2026-12-17T12:00:00Z", "digest": "a" * 64},
    ]))
    inventory = await discover_models(CFG, ollama)
    model, = [model for model in inventory.models if model.kind == "direct"]
    published = model_response(replace(model, label="My Qwen"))
    assert published.scorecard.scores and published.scorecard.speed
    assert published.scorecard.primary_benchmark == "standard"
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
    assert model_scorecard(private).scores == (_registry()["private"].scores if "private" in _registry() else {})
    advice = model_advice_message("Compare writing scores", [qwen, private, disabled])["content"]
    choices = json.loads(advice.split("Selectable choices (relevant subset): ")[1].split("\n")[0])
    assert [item["id"] for item in choices] == ["private", qwen.id]
    assert choices[1]["primary_benchmark"] == "standard"
    rating = model_response(qwen).scorecard.scores["writing"]
    assert choices[1]["ratings"]["writing"] == [rating.score, rating.samples]


async def test_nemotron_advice_distinguishes_local_cloud_and_earlier_weights():
    models = ("nemotron-3.5-super:latest", "nemotron-3.5-super:cloud")
    ollama = SimpleNamespace(tags=AsyncMock(return_value=[
        {"name": tag, "digest": str(index) * 64} for index, tag in enumerate(models)
    ]))
    inventory = await discover_models(CFG, ollama)
    query = "How good is Nemotron 3.5 Super for coding?"
    content = model_advice_message(query, inventory.models)["content"]
    choices, report = content.split("Language model field report excerpts:")
    assert all(f"direct/{tag}" in choices for tag in models)
    assert "direct/nemotron-3-super:cloud" not in choices
    assert "distinct local and cloud versions" in report
    assert "owner removed" in report and "match Lightning's full digest" in report
    assert "127/144" in report and "13.71s" in report
    assert "Nemotron 3.5 Super Cloud | 13/16" in report and "61/64" in report


def test_mistral_question_retrieves_comparison_without_granting_access():
    query = "How good is Mistral 5 Nano?"
    assert model_advice_query(query) == query
    content = model_advice_message(query, [])["content"]
    choices, report = content.split("Language model field report excerpts:")
    assert "Selectable choices (relevant subset): []" in choices
    assert "mistral-5-nano:latest" in report
    assert "116/120" in report
    assert "103.45s" in report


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


def test_replacement_guidance_fits_advice_excerpt_without_offering_retired_models():
    content = model_advice_message("What replaced DeepSeek V4 Pro?", configured_models(CFG))["content"]
    choices, report = content.split("Language model field report excerpts:")
    assert "DeepSeek V4.1 Flash 1214" in report
    assert "Kimi K3.1 Pro" in report
    assert "GLM 5.4" in report
    assert "## The useful findings" in report
    assert "direct/deepseek-v4-pro:cloud" not in choices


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
