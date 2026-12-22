"""Build picker ratings from reviewed, version-specific benchmark evidence."""
from __future__ import annotations

import datetime as dt
import json
import logging
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean
from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from audrey.model_catalog import ServedModel

Category = Literal[
    "reasoning", "writing", "coding", "mathematics", "knowledge",
    "research", "instructions", "agentic", "vision", "context",
]
Location = Literal["local", "cloud", "mixed", "adaptive"]
PrimaryBenchmark = Literal["standard", "paired", "other"]
_LOG = logging.getLogger(__name__)
_REGISTRY = "model-scorecards.json"

# Fixed prompt mix and possible points across three replies per prompt.
# Keep these independent of model identity, release order and earned points.
_STANDARD: dict[Category, dict[str, int]] = {
    "reasoning": {"ground-fact-absent": 12, "synth-conflicting-drafts": 12, "reasoning-markup-discount": 6},
    "writing": {"writing-eli5-rewrite": 18},
    "coding": {"code-hard-tokenizer": 18, "code-word-frequency": 18},
}
_PAIRED = {"scorecard-dispatch", "scorecard-handoff"}


class Rating(BaseModel):
    score: float = Field(ge=0, le=10)
    samples: int = Field(gt=0)
    as_of: dt.date


class Speed(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    first_text_seconds: float = Field(ge=0)
    total_seconds: float = Field(gt=0)
    tokens_per_second: float | None = Field(default=None, gt=0)
    as_of: dt.date

    @model_validator(mode="after")
    def check_latency(self):
        if self.first_text_seconds > self.total_seconds:
            raise ValueError("First output cannot arrive after the answer finishes")
        return self


class ModelScorecard(BaseModel):
    scores: dict[Category, Rating]
    speed: Speed | None = None
    location: Location
    primary_benchmark: PrimaryBenchmark | None = Field(default=None, exclude_if=lambda value: value is None)


class _Observation(BaseModel):
    """One prompt or a group with equal repeats and possible points per prompt."""

    model_config = ConfigDict(extra="forbid")
    source: str = Field(min_length=11)
    case: str = Field(min_length=1)
    samples: int = Field(gt=0, strict=True)
    points: dict[Category, tuple[StrictInt, StrictInt]] = Field(min_length=1)
    note: str = Field(min_length=1)

    @property
    def case_names(self) -> tuple[str, ...]:
        return tuple(name.strip() for name in self.case.split(","))

    @model_validator(mode="after")
    def check_evidence(self):
        dt.date.fromisoformat(self.source[:10])
        names = self.case_names
        if not all(names) or len(set(names)) != len(names) or self.samples % len(names):
            raise ValueError("Expected distinct prompts with equal repeat counts")
        if any(total <= 0 or total % len(names) or not 0 <= earned <= total
               for earned, total in self.points.values()):
            raise ValueError("Invalid rubric points")
        return self


class _Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    digest: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    speed: Speed | None = None
    observations: list[_Observation] = Field(min_length=1)

    @property
    def primary_benchmark(self) -> PrimaryBenchmark | None:
        coverage = {
            (category, row.case): (row.samples, possible)
            for row in self.observations
            for category, (_, possible) in row.points.items() if category in _STANDARD
        }
        if not coverage:
            return None
        if all(coverage.get((category, case)) == (3, possible)
               for category, cases in _STANDARD.items() for case, possible in cases.items()):
            return "standard"
        if coverage == {(category, case): (1, 6) for category in _STANDARD for case in _PAIRED}:
            return "paired"
        return "other"

    def ratings(self) -> dict[Category, Rating]:
        # Each included prompt contributes one mean. Sample counts and dates
        # describe only the replies used in the displayed score.
        by_category: dict[Category, list[_Observation]] = defaultdict(list)
        for observation in self.observations:
            for category in observation.points:
                by_category[category].append(observation)
        scores = {}
        standard = self.primary_benchmark == "standard"
        for category, rows in by_category.items():
            names = [name for row in rows for name in row.case_names]
            if len(set(names)) != len(names):
                raise ValueError("Duplicate benchmark case for a category")
            # Additional reviews still inform the field report and secondary
            # categories, but must not change the shared comparison.
            if standard and category in _STANDARD:
                rows = [row for row in rows if row.case in _STANDARD[category]]
            fractions = [row.points[category][0] / row.points[category][1] for row in rows]
            # A group of six prompts has the same weight as six individual
            # rows, regardless of how many times the prompts were repeated.
            weights = [len(row.case_names) for row in rows]
            scores[category] = Rating(
                score=round(10 * fmean(fractions, weights=weights), 1),
                samples=sum(row.samples for row in rows),
                as_of=dt.date.fromisoformat(max(row.source[:10] for row in rows)),
            )
        return scores


class _Published(NamedTuple):
    digest: str | None
    scores: dict[Category, Rating]
    speed: Speed | None
    primary_benchmark: PrimaryBenchmark | None


@lru_cache(maxsize=1)
def _registry() -> dict[str, _Published]:
    package = Path(__file__).resolve()
    bundled = package.with_name(_REGISTRY)
    path = bundled if bundled.is_file() else package.parents[2] / "evals" / _REGISTRY
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError
    except (OSError, ValueError):
        _LOG.warning("Model ratings unavailable. Showing unscored models.")
        return {}
    result = {}
    for key, item in raw.items():
        try:
            entry = _Evidence.model_validate(item)
            result[key] = _Published(entry.digest, entry.ratings(), entry.speed, entry.primary_benchmark)
        except ValueError:
            _LOG.warning("Ignoring invalid scorecard for %s", key)
    return result


def model_version_changed(model: ServedModel) -> bool:
    """An install can replace a tag without changing its public name."""
    if model.kind != "direct" or not model.digest:
        return False
    evidence = _registry().get(f"direct/{model.concrete_model}")
    return bool(evidence and evidence.digest and model.digest.removeprefix("sha256:") != evidence.digest)


def model_scorecard(model: ServedModel) -> ModelScorecard:
    # Workflow performance belongs to the entire route, never an individual
    # participant. Private has its own identity even when it uses the Fast pipeline.
    if model.kind == "workflow":
        key = model.id
        location: Location = {
            "local": "local", "private": "local", "cloud": "cloud",
            "research": "mixed", "deep": "mixed",
        }.get(key, "adaptive")
    else:
        key = f"direct/{model.concrete_model}"
        location = "cloud" if model.presentation == "cloud" else "local"
    entry = _registry().get(key)
    if entry is None or model_version_changed(model):
        return ModelScorecard(location=location, scores={})
    return ModelScorecard(location=location, scores=entry.scores, speed=entry.speed,
                          primary_benchmark=entry.primary_benchmark)
