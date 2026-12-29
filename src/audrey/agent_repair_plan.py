"""A finite set of repair decisions for one verified failure.

The host chooses the evidence and edit protocol. The model cannot select
tools here. A saved change retires the entire plan and requires new tests.
Only rejection fingerprints survive loss of the transient investigation.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from audrey.agent_code_repair import (
    regression_targets,
    release_line_request,
    release_repair_request,
    release_repair_targets,
    validated_line_edit,
    validated_release_edit,
)
from audrey.agent_fixture_repair import FixtureDecision, fixture_decisions
from audrey.agent_python_release import ReleaseRepair


def _key(strategy: str, evidence: dict) -> str:
    data = json.dumps([strategy, evidence], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class RepairDecision:
    strategy: Literal["grouped", "inspected", "lines", "regression"]
    focus: dict

    @property
    def key(self) -> str:
        # Error strings can contain elapsed times or object addresses.
        # Only a new location, diagnosis or source window justifies another try.
        sites = sorted((group["example"]["path"], group["example"]["line"], group["count"])
                       for group in self.focus["failures"])
        return _key(self.strategy, {**self.focus, "failures": sites})

    def request(self, context: dict, inputs: list[dict], snapshot: dict) -> dict | None:
        if self.strategy in {"lines", "regression"}:
            return release_line_request(context, self.focus, inputs, snapshot)
        return release_repair_request(context, self.focus, inputs)

    def target_ids(self, receipt: dict) -> list[str]:
        """Include all tests at the selected sites, even when the prompt shows one example."""
        sites = {(group["example"]["path"], group["example"]["line"]) for group in self.focus["failures"]}
        return sorted({issue["test_id"] for issue in receipt["issues"]
                       if (issue["path"], issue["line"]) in sites})

    async def validate(self, response: dict, snapshot: dict) -> dict | None:
        validate = validated_line_edit if self.strategy in {"lines", "regression"} else validated_release_edit
        return await validate(response, snapshot, self.focus)


class RepairPlan:
    """Reconstruct untried options from the current receipt after each handoff."""

    def __init__(self, snapshot: dict, state: ReleaseRepair, *, pre_edit: dict | None = None):
        if not state.receipt or snapshot["revision"] != state.revision or not state.receipt.get("current"):
            raise ValueError("A repair requires a current failure.")
        self.snapshot = snapshot
        self.pre_edit = None if state.independent else pre_edit
        self.state = state
        self.receipt = state.receipt
        self.repeats = state.repeats
        self.tried = set(state.tried_repairs)
        self.investigation_key = _key("investigation", {"revision": state.revision, "preset": self.receipt["preset"]})

    @property
    def investigated(self) -> bool:
        return self.investigation_key in self.tried

    def exhausted(self, stall_threshold: int) -> bool:
        # Count repeated outcomes across edited revisions. The grouped edit
        # and a rotation through every independent target must fit, even
        # when there are more sites than the ordinary tool-cycle threshold.
        if self.repeats < stall_threshold:
            return False
        return self.repeats > sum(1 for _ in release_repair_targets(self.snapshot, self.receipt, []))

    def decisions(self, *, after_investigation: bool, reads: list) -> Iterator[RepairDecision | FixtureDecision]:
        # Check malformed inputs before proposing changes to a possibly correct guard.
        if not after_investigation and self.state.allow_fixture_repairs:
            yield from fixture_decisions(self.snapshot, self.state)
        # Bind the proposed edit and the progress check to the same site.
        # An improvement in an unrelated group cannot validate this repair.
        if after_investigation and reads:
            inspected = release_repair_targets(self.snapshot, self.receipt, reads, require_new_source=True)
            if focus := next(inspected, None):
                yield RepairDecision("inspected", focus)

        targets = release_repair_targets(self.snapshot, self.receipt, reads)
        first = next(targets, None)
        if not first:
            return
        # A rewrite can break several callers at once. Try a single tested
        # candidate for their common dependency before isolating each site.
        ordered = [first, *targets]
        if not after_investigation and self.pre_edit and len(ordered) > 1:
            for focus in regression_targets(self.snapshot, self.pre_edit, ordered):
                yield RepairDecision("regression", focus)
        if not after_investigation and not self.repeats:
            yield RepairDecision("grouped", first)

        # One difficult failure must not hide the next independent one. With
        # only one site let the model inspect dependencies before narrowing.
        if not after_investigation and len(ordered) == 1:
            return
        # When an edit left the same failures, start with a different cause.
        offset = self.repeats % len(ordered)
        for focus in ordered[offset:] + ordered[:offset]:
            yield RepairDecision("lines", focus)
