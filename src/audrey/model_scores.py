"""Build picker ratings from reviewed, version-specific benchmark evidence."""
from __future__ import annotations

import datetime as dt
import json
import logging
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from audrey.model_catalog import ServedModel

Category = Literal[
    "reasoning", "writing", "coding", "mathematics", "knowledge",
    "research", "instructions", "agentic", "vision", "context",
]
Location = Literal["local", "cloud", "mixed", "adaptive"]
_LOG = logging.getLogger(__name__)
_REGISTRY = "model-scorecards.json"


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


class _Observation(BaseModel):
    """One scored case, possibly repeated. Keep review notes off the API."""

    model_config = ConfigDict(extra="forbid")
    source: str = Field(min_length=11)
    case: str = Field(min_length=1)
    samples: int = Field(gt=0, strict=True)
    points: dict[Category, tuple[StrictInt, StrictInt]] = Field(min_length=1)
    note: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_evidence(self):
        dt.date.fromisoformat(self.source[:10])
        if any(total <= 0 or not 0 <= earned <= total for earned, total in self.points.values()):
            raise ValueError("Invalid rubric points")
        return self


class _Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    digest: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    speed: Speed | None = None
    observations: list[_Observation] = Field(min_length=1)

    def ratings(self) -> dict[Category, Rating]:
        # A repeated prompt contributes one mean, so it cannot drown out a
        # different skill measured once. Always count every reviewed answer.
        by_category: dict[Category, list[_Observation]] = defaultdict(list)
        for observation in self.observations:
            for category in observation.points:
                by_category[category].append(observation)
        scores = {}
        for category, rows in by_category.items():
            if len({row.case for row in rows}) != len(rows):
                raise ValueError("Duplicate benchmark case for a category")
            fractions = [row.points[category][0] / row.points[category][1] for row in rows]
            scores[category] = Rating(
                score=round(10 * fmean(fractions), 1),
                samples=sum(row.samples for row in rows),
                as_of=dt.date.fromisoformat(max(row.source[:10] for row in rows)),
            )
        return scores


@lru_cache(maxsize=1)
def _registry() -> dict[str, tuple[str | None, dict[Category, Rating], Speed | None]]:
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
            result[key] = entry.digest, entry.ratings(), entry.speed
        except ValueError:
            _LOG.warning("Ignoring invalid scorecard for %s", key)
    return result


def model_version_changed(model: ServedModel) -> bool:
    """An install can replace a tag without changing its public name."""
    if model.kind != "direct" or not model.digest:
        return False
    evidence = _registry().get(f"direct/{model.concrete_model}")
    return bool(evidence and evidence[0] and model.digest.removeprefix("sha256:") != evidence[0])


def model_scorecard(model: ServedModel) -> ModelScorecard:
    # Workflow performance belongs to the entire route, never an individual
    # participant. Private and Local share a protocol ID but have distinct IDs.
    if model.kind == "workflow":
        key = model.id
        location: Location = {
            "local": "local", "private": "local", "cloud": "cloud",
            "research": "mixed", "deep": "mixed",
        }.get(key, "adaptive")
    else:
        key = f"direct/{model.concrete_model}"
        location = "cloud" if model.presentation == "cloud" else "local"
    _, scores, speed = _registry().get(key, (None, {}, None))
    if model_version_changed(model):
        return ModelScorecard(location=location, scores={})
    return ModelScorecard(location=location, scores=scores, speed=speed)
