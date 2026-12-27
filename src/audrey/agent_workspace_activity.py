"""Bounded, content-free summaries for the owner's coding workspace events."""
from __future__ import annotations

import sqlite3
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from audrey.agent_python_release import passed

_Count = Annotated[int, Field(ge=0, le=2**31 - 1)]
_COUNTS = ("tests_run", "failures", "errors", "skipped")


class WorkspaceActivity(BaseModel):
    """The tool can finish successfully while the Python checks fail."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    action: Literal["edit", "test", "repair"]
    revision: int = Field(ge=1, le=2**63 - 1)
    outcome: Literal["saved", "unchanged", "discarded", "passed", "failed"]
    check: Literal["suite", "acceptance", "independent"] | None = Field(default=None, exclude_if=lambda v: v is None)
    tests_run: _Count | None = Field(default=None, exclude_if=lambda v: v is None)
    failures: _Count | None = Field(default=None, exclude_if=lambda v: v is None)
    errors: _Count | None = Field(default=None, exclude_if=lambda v: v is None)
    skipped: _Count | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def validate_summary(self) -> Self:
        outcomes = {"edit": ("saved", "unchanged"), "test": ("passed", "failed"), "repair": ("saved", "discarded")}
        if self.outcome not in outcomes[self.action]:
            raise ValueError("Invalid workspace activity outcome.")
        if self.action == "edit" or self.outcome == "discarded":
            if self.model_fields_set != {"action", "revision", "outcome"}:
                raise ValueError("This action has no test counts.")
        elif self.check is None or any(getattr(self, k) is None for k in _COUNTS):
            raise ValueError("Missing workspace check or counts.")
        elif self.outcome in {"passed", "saved"}:
            if not self.tests_run or self.skipped or (self.check == "independent" and self.tests_run < 2):
                raise ValueError("Incomplete workspace check.")
            if self.outcome == "passed" and (self.failures or self.errors):
                raise ValueError("Invalid passing check.")
        return self


def workspace_summary(
    *, action: str, revision: int, outcome: str, suite: dict | None = None,
    acceptance: dict | None = None, independent: dict | None = None,
) -> WorkspaceActivity:
    """Use the first failing check, or the last completed one. Never copy guest strings."""
    fields = {}
    for check, receipt in (("suite", suite), ("acceptance", acceptance), ("independent", independent)):
        if receipt is None:
            continue
        if receipt["revision"] != revision:
            raise ValueError("Workspace check and event revisions differ.")
        fields = {"check": check, **{k: receipt[k] for k in _COUNTS}}
        if not passed(receipt) or (check == "independent" and receipt["tests_run"] < 2):
            if action == "test":
                outcome = "failed"
            break
    return WorkspaceActivity(action=action, revision=revision, outcome=outcome, **fields)


def public_workspace(row: sqlite3.Row) -> dict | None:
    """Omit legacy rows and unrecognized metadata without hiding valid activity."""
    if ("workspace_json" not in row.keys() or not row["workspace_json"]
            or row["kind"] != "tool" or row["tool"] != "coding_workspace"):
        return None
    try:
        summary = WorkspaceActivity.model_validate_json(row["workspace_json"])
    except ValidationError:
        return None
    if row["state"] != ("failed" if summary.outcome == "discarded" else "completed"):
        return None
    return summary.model_dump()
