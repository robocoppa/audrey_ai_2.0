"""Build an offline review packet and a separate model identity key."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from string import ascii_uppercase
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from eval_research import CaseResult

_RUBRICS = Path(__file__).with_name("cases") / "cloud_quality_rubrics.json"


def load_quality_rubrics() -> dict[str, list[str]]:
    """Load the three criteria for each quality benchmark prompt."""
    rubrics = json.loads(_RUBRICS.read_text(encoding="utf-8"))
    if not isinstance(rubrics, dict) or not rubrics or any(
        not isinstance(criteria, list)
        or len(criteria) != 3
        or any(not isinstance(criterion, str) or not criterion.strip() for criterion in criteria)
        for criteria in rubrics.values()
    ):
        raise ValueError("each quality rubric must have three written criteria")
    return rubrics


def _fenced_text(text: str) -> str:
    # Preserve model text without letting nested code or markup escape the block.
    width = max((len(match[0]) + 1 for match in re.finditer(r"~{3,}", text)), default=3)
    fence = "~" * width
    return f"{fence}text\n{text}\n{fence}"


def render_quality_review(
    cases: list[dict], results: list[CaseResult], rubrics: dict[str, list[str]],
) -> tuple[str, str]:
    """Group matched replies by prompt and repeat, with stable anonymous labels."""
    groups: dict[str, tuple[str, list[CaseResult]]] = {}
    digest = hashlib.sha256(json.dumps(rubrics, sort_keys=True).encode())
    for case, result in zip(cases, results, strict=True):
        if (case["name"], case["model"]) != (result.name, result.model):
            raise ValueError("quality results are out of order")
        name = result.name.removesuffix(f" [{result.model}]")
        prompt, members = groups.setdefault(name, (case["prompt"], []))
        if case["prompt"] != prompt:
            raise ValueError(f"quality group {name!r} has different prompts")
        members.append(result)
        digest.update(json.dumps((
            name, prompt, result.model, result.answer, bool(result.error),
            result.checks.get("not_truncated"), result.checks.get("code_runs"),
        )).encode())
    if not groups:
        raise ValueError("quality review needs at least one completed case group")

    review_id = digest.hexdigest()[:16]
    review = [
        "# Blind answer review", "", f"Review ID `{review_id}`", "",
        "Score each criterion from 0 to 2. Use 0 for wrong or missing, 1 for partly met, "
        "and 2 for met. Record incomplete or missing responses separately. Review the "
        "matched answers before opening the identity key. Letters are assigned separately "
        "for each case and repeat. Responses appear verbatim.", "",
    ]
    key = [
        "## Blind review answer key", "", f"Review ID `{review_id}`", "",
        "| Case and repeat | Response | Model |", "| --- | --- | --- |",
    ]
    for name, (prompt, members) in groups.items():
        criteria = rubrics[name.partition("#")[0]]
        if len({result.model for result in members}) != len(members) or len(members) > len(ascii_uppercase):
            raise ValueError(f"invalid quality group for {name!r}")
        # Hash each member independently so the order can change across cases.
        ordered = sorted(members, key=lambda result: hashlib.sha256(
            f"{review_id}\n{name}\n{result.model}".encode(),
        ).digest())
        labels = list(ascii_uppercase[:len(ordered)])
        review.extend((f"## {name}", "", "**Prompt**", "", _fenced_text(prompt), ""))
        for label, result in zip(labels, ordered, strict=True):
            review.extend((f"### Response {label}", ""))
            if not result.answer.strip():
                review.extend(("Response unavailable for scoring.", ""))
            elif result.error or result.checks.get("not_truncated") is False:
                review.extend(("Incomplete response.", ""))
            groups = {key.removeprefix("test_"): value for key, value in result.checks.items()
                      if key.startswith("test_")}
            code_runs = result.checks.get("code_runs")
            if groups:
                status = {True: "passed", False: "failed", None: "unrun"}
                summary = " · ".join(f"{name} {status[ok]}" for name, ok in groups.items())
                review.extend((summary, ""))
            elif code_runs is not None:
                review.extend((f"Executed Python assertions {'passed' if code_runs else 'failed'}.", ""))
            if result.answer.strip():
                review.extend((_fenced_text(result.answer), ""))
            key.append(f"| {name} | {label} | `{result.model}` |")

        review.extend((
            "| Criterion | " + " | ".join(labels) + " |",
            "| --- |" + " ---: |" * len(labels),
            *("| " + criterion.replace("|", r"\|") + " |" + " |" * len(labels) for criterion in criteria),
            "",
        ))
    return "\n".join(review), "\n".join((*key, ""))
