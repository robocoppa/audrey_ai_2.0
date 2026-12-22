"""Explicit, owner-bound watches and their in-app activity."""

from __future__ import annotations

import datetime as dt
import logging
import sqlite3
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from audrey.agent_dispatch import AgentDispatchStoppedError
from audrey.app_state.watches import (
    WATCH_PAGE_MAX_SOURCES,
    WATCH_SNAPSHOT_PAGE_LIMIT,
    WATCH_SOURCE_MAX_BYTES,
    WatchAccessError,
    WatchConflictError,
    WatchError,
    WatchLimitError,
)
from audrey.auth import require_scope
from audrey.identity import Principal
from audrey.watch_executor import watch_authority, watch_settings
from audrey.watch_file_text import ProjectFileTextWatchSource
from audrey.watch_schedule import preview_schedule

router = APIRouter(tags=["application-watches"])
_access = require_scope("compat:full")
logger = logging.getLogger(__name__)
WatchSourceKind = Literal["public_page", "project_files"]
WatchPageURL = Annotated[str, StringConstraints(min_length=1, max_length=4096, strip_whitespace=True)]


class WatchProject(BaseModel):
    id: str
    name: str | None
    available: bool
    private_required: Literal[True] | None = Field(default=None, exclude_if=lambda value: value is None)


class WatchPriceTarget(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    product: str = Field(min_length=1, max_length=120)
    under_cents: int = Field(ge=1, le=100_000_000)
    duration_days: int = Field(default=14, ge=1, le=365)


class WatchPriceStore(BaseModel):
    url: str
    last_success_at: str | None
    last_price_cents: int | None
    best_offer_cents: int | None = None
    best_offer_at: str | None = None
    best_offer_report: str = ""
    gaps: int
    reason: str
    product: str


class WatchPriceSummary(BaseModel):
    ends_at: str
    expired: bool
    missed_checks: int
    checks: int
    alerts: int
    stores: list[WatchPriceStore]


class WatchRunInputs(BaseModel):
    title: str
    source_kind: WatchSourceKind = "public_page"
    source_filename: str | None = Field(default=None, exclude_if=lambda value: value is None)
    private_required: Literal[True] | None = Field(default=None, exclude_if=lambda value: value is None)
    url: str | None
    additional_urls: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    criterion: str
    price_target: WatchPriceTarget | None = Field(default=None, exclude_if=lambda value: value is None)
    schedule: dict[str, Any]
    project: WatchProject | None = None


class WatchPageResult(BaseModel):
    url: str
    outcome: Literal["baseline", "unchanged", "changed", "failed"]
    significant: bool | None
    report: str
    diff: str


class WatchRunSummary(BaseModel):
    id: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    kind: Literal["scheduled", "catchup", "manual"]
    rebaseline: bool = False
    scheduled_at: str
    created_at: str
    completed_at: str | None
    outcome: Literal["baseline", "unchanged", "changed"] | None
    significant: bool | None
    error: str
    report: str
    diff: str
    definition: WatchRunInputs
    missed_checks: int | None = Field(default=None, exclude_if=lambda value: value is None)
    source_results: list[WatchPageResult] = Field(default_factory=list, exclude_if=lambda value: not value)


class WatchRunResponse(WatchRunSummary):
    watch_id: str
    watch_revision: int
    updated_at: str
    attempts: int


class WatchSnapshotPage(BaseModel):
    watch_id: str
    run_id: str
    source_url: str
    source_index: int | None = Field(default=None, exclude_if=lambda value: value is None)
    start: int
    end: int
    total_chars: int
    next_offset: int | None
    text: str


class WatchSnapshotMatch(BaseModel):
    start: int
    end: int


class WatchSnapshotSearch(BaseModel):
    watch_id: str
    run_id: str
    source_index: int | None = Field(default=None, exclude_if=lambda value: value is None)
    total_chars: int
    matches: list[WatchSnapshotMatch]
    truncated: bool


class WatchResponse(BaseModel):
    id: str
    title: str
    source_kind: WatchSourceKind = "public_page"
    source_filename: str | None = Field(default=None, exclude_if=lambda value: value is None)
    private_required: Literal[True] | None = Field(default=None, exclude_if=lambda value: value is None)
    url: str | None
    additional_urls: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    criterion: str
    price_target: WatchPriceTarget | None = Field(default=None, exclude_if=lambda value: value is None)
    price_summary: WatchPriceSummary | None = Field(default=None, exclude_if=lambda value: value is None)
    schedule: dict[str, Any]
    enabled: bool
    revision: int
    created_at: str
    updated_at: str
    next_run_at: str | None
    active_run_id: str | None
    latest_run: WatchRunSummary | None
    project: WatchProject | None = None


class NoticeResponse(BaseModel):
    id: str
    watch_id: str
    run_id: str
    kind: Literal["change", "failure"]
    title: str
    body: str
    created_at: str
    read_at: str | None


class WatchCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=100)
    source_kind: WatchSourceKind = "public_page"
    source_filename: Annotated[str, StringConstraints(min_length=1, max_length=255, strip_whitespace=False)] | None = None
    private_required: bool = Field(default=False, strict=True)
    url: WatchPageURL | None = None
    additional_urls: list[WatchPageURL] = Field(default_factory=list, max_length=WATCH_PAGE_MAX_SOURCES - 1)
    criterion: str | None = Field(default=None, min_length=1, max_length=2000)
    price_target: WatchPriceTarget | None = None
    schedule: dict[str, Any]
    enabled: bool = Field(default=True, strict=True)
    request_id: str = Field(min_length=1, max_length=200)
    project_id: str | None = Field(default=None, min_length=1, max_length=300)

    @model_validator(mode="after")
    def validate_price_source(self) -> WatchCreate:
        if self.price_target is not None:
            if self.source_kind != "public_page" or self.private_required or self.source_filename or self.url is None:
                raise ValueError("Price watches require public product URLs.")
            if "criterion" in self.model_fields_set:
                raise ValueError("Omit the criterion for a price watch.")
        return self


class WatchUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    expected_revision: int = Field(ge=1, strict=True)
    title: str | None = Field(default=None, min_length=1, max_length=100)
    url: WatchPageURL | None = None
    additional_urls: list[WatchPageURL] | None = Field(default=None, max_length=WATCH_PAGE_MAX_SOURCES - 1)
    criterion: str | None = Field(default=None, min_length=1, max_length=2000)
    price_target: WatchPriceTarget | None = None
    schedule: dict[str, Any] | None = None
    enabled: bool | None = Field(default=None, strict=True)
    project_id: str | None = Field(default=None, min_length=1, max_length=300)


class WatchAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["pause", "resume", "run", "rebaseline"]
    expected_revision: int = Field(ge=1, strict=True)


class SchedulePreview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schedule: dict[str, Any]


def _repository(request: Request):
    store = getattr(request.app.state, "application_store", None)
    if store is None or not hasattr(store, "watches"):
        raise HTTPException(503, "Saved watches are unavailable.")
    return store.watches


def _error(error: WatchError) -> HTTPException:
    code = 404 if isinstance(error, WatchAccessError) else (
        409 if isinstance(error, WatchConflictError) else (
            429 if isinstance(error, WatchLimitError) else 422
        )
    )
    return HTTPException(code, str(error))


def _unavailable(error: Exception) -> HTTPException:
    logger.warning("Watch storage unavailable (%s)", type(error).__name__)
    return HTTPException(503, "Saved watches are temporarily unavailable.")


def _wake(request: Request) -> None:
    runtime = getattr(request.app.state, "watch_runtime", None)
    if runtime is not None:
        runtime.wake()


def _fence(request: Request, principal: Principal, **payloads) -> None:
    # Reads run in a thread. Recheck canonical identities after the last await,
    # so a deletion/purge while that thread returns cannot expose removed bodies.
    _repository(request).fence_response(user_id=principal.user_id, **payloads)


async def _authorize_watch(
    request: Request, principal: Principal, source_kind: str | None, *, private_required: bool = False,
) -> None:
    await watch_authority(
        request.app, principal.user_id, require_model=source_kind != "project_files",
        private_required=private_required,
    )


@router.post("/watches/preview")
async def preview_watch(body: SchedulePreview, response: Response, principal: Principal = Depends(_access)):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        return {"occurrences": preview_schedule(body.schedule, after=dt.datetime.now(dt.UTC), count=3)}
    except ValueError as error:
        raise HTTPException(422, str(error)) from None


@router.get("/watches", response_model=dict[str, list[WatchResponse]])
async def list_watches(request: Request, response: Response,
                       project_id: str | None = Query(default=None, min_length=1, max_length=300),
                       principal: Principal = Depends(_access)):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        items = await _repository(request).list(user_id=principal.user_id, limit=20, project_id=project_id)
        _fence(request, principal, watches=items, project_id=project_id)
        return {"items": items}
    except WatchError as error:
        raise _error(error) from None
    except (sqlite3.Error, OSError) as error:
        raise _unavailable(error) from None


@router.post("/watches", response_model=WatchResponse, status_code=201)
async def create_watch(body: WatchCreate, request: Request, response: Response,
                       principal: Principal = Depends(_access)):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        if body.private_required and (
            body.source_kind != "project_files" or body.source_filename is None or body.project_id is None
        ):
            raise WatchError("Choose a specific text file in a Private Project.")
        await _authorize_watch(request, principal, body.source_kind, private_required=body.private_required)
        if body.source_filename is not None:
            if body.source_kind != "project_files" or body.project_id is None:
                raise WatchError("Choose a Project for the watched file.")
            await ProjectFileTextWatchSource(request.app, private_required=body.private_required).validate(
                principal, body.project_id, body.source_filename,
            )
        settings = watch_settings(request.app)
        watch = await _repository(request).create(
            user_id=principal.user_id, **body.model_dump(), limits=settings.run_limits(),
            max_per_user=settings.max_watches_per_user, max_global=settings.max_watches_global,
        )
        _fence(request, principal, watches=[watch])
    except AgentDispatchStoppedError as error:
        raise HTTPException(503, str(error)) from None
    except WatchError as error:
        raise _error(error) from None
    except (sqlite3.Error, OSError) as error:
        raise _unavailable(error) from None
    _wake(request)
    return watch


@router.get("/watches/{watch_id}", response_model=WatchResponse)
async def get_watch(watch_id: str, request: Request, response: Response,
                    principal: Principal = Depends(_access)):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        watch = await _repository(request).get(user_id=principal.user_id, watch_id=watch_id)
        _fence(request, principal, watches=[watch])
        return watch
    except WatchError as error:
        raise _error(error) from None
    except (sqlite3.Error, OSError) as error:
        raise _unavailable(error) from None


@router.patch("/watches/{watch_id}", response_model=WatchResponse)
async def update_watch(watch_id: str, body: WatchUpdate, request: Request, response: Response,
                       principal: Principal = Depends(_access)):
    response.headers["Cache-Control"] = "private, no-store"
    repository = _repository(request)
    values = body.model_dump(exclude_unset=True)
    if body.price_target is not None:
        values["price_target"] = body.price_target.model_dump()
    if any(value is None for key, value in values.items() if key != "project_id") or len(values) <= 1:
        raise HTTPException(422, "Choose at least one watch field to change; only Project may be null.")
    try:
        existing = await repository.get(user_id=principal.user_id, watch_id=watch_id)
        # Pausing and deletion remain available after grants/configuration change.
        if values.keys() - {"expected_revision", "enabled"} or values.get("enabled") is True:
            await _authorize_watch(
                request, principal, existing.get("source_kind"), private_required=existing.get("private_required") is True,
            )
        watch = await repository.update(user_id=principal.user_id, watch_id=watch_id, **values)
        _fence(request, principal, watches=[watch])
    except AgentDispatchStoppedError as error:
        raise HTTPException(503, str(error)) from None
    except WatchError as error:
        raise _error(error) from None
    except (sqlite3.Error, OSError) as error:
        raise _unavailable(error) from None
    _wake(request)
    return watch


@router.post("/watches/{watch_id}/actions", response_model=WatchResponse)
async def watch_action(watch_id: str, body: WatchAction, request: Request, response: Response,
                       principal: Principal = Depends(_access)):
    response.headers["Cache-Control"] = "private, no-store"
    repository = _repository(request)
    try:
        existing = await repository.get(user_id=principal.user_id, watch_id=watch_id)
        if body.action != "pause":
            await _authorize_watch(
                request, principal, existing.get("source_kind"), private_required=existing.get("private_required") is True,
            )
        if body.action in {"run", "rebaseline"}:
            watch = await repository.run_now(user_id=principal.user_id, watch_id=watch_id,
                                             expected_revision=body.expected_revision,
                                             rebaseline=body.action == "rebaseline")
        else:
            watch = await repository.update(user_id=principal.user_id, watch_id=watch_id,
                                            expected_revision=body.expected_revision,
                                            enabled=body.action == "resume")
        if body.action == "rebaseline":
            watch = repository.rebaseline_response(user_id=principal.user_id, watch=watch)
        else:
            _fence(request, principal, watches=[watch])
    except AgentDispatchStoppedError as error:
        raise HTTPException(503, str(error)) from None
    except WatchError as error:
        raise _error(error) from None
    except (sqlite3.Error, OSError) as error:
        raise _unavailable(error) from None
    _wake(request)
    return watch


@router.delete("/watches/{watch_id}")
async def delete_watch(watch_id: str, request: Request, response: Response,
                       expected_revision: int = Query(ge=1), principal: Principal = Depends(_access)):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        deleted = await _repository(request).delete(user_id=principal.user_id, watch_id=watch_id,
                                                   expected_revision=expected_revision)
    except WatchError as error:
        raise _error(error) from None
    except (sqlite3.Error, OSError) as error:
        raise _unavailable(error) from None
    _wake(request)
    return {"deleted": deleted}


@router.get("/watches/{watch_id}/runs", response_model=dict[str, list[WatchRunResponse]])
async def list_watch_runs(watch_id: str, request: Request, response: Response,
                          principal: Principal = Depends(_access)):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        items = await _repository(request).list_runs(user_id=principal.user_id, watch_id=watch_id, limit=50)
        _fence(request, principal, runs=items)
        return {"items": items}
    except WatchError as error:
        raise _error(error) from None
    except (sqlite3.Error, OSError) as error:
        raise _unavailable(error) from None


@router.get("/watches/{watch_id}/runs/{run_id}", response_model=WatchRunResponse)
async def get_watch_run(watch_id: str, run_id: str, request: Request, response: Response,
                       principal: Principal = Depends(_access)):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        run = await _repository(request).get_run(user_id=principal.user_id, watch_id=watch_id, run_id=run_id)
        _fence(request, principal, runs=[run])
        return run
    except WatchError as error:
        raise _error(error) from None
    except (sqlite3.Error, OSError) as error:
        raise _unavailable(error) from None


@router.get("/watches/{watch_id}/runs/{run_id}/snapshot", response_model=WatchSnapshotPage)
async def get_watch_snapshot(
    watch_id: str, run_id: str, request: Request, response: Response,
    offset: int = Query(default=0, ge=0, le=WATCH_SOURCE_MAX_BYTES),
    limit: int = Query(default=4000, ge=1, le=WATCH_SNAPSHOT_PAGE_LIMIT),
    source_index: int = Query(default=0, ge=0, lt=WATCH_PAGE_MAX_SOURCES),
    principal: Principal = Depends(_access),
):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        page, updated_at = await _repository(request).get_snapshot_page(
            user_id=principal.user_id, watch_id=watch_id, run_id=run_id, offset=offset, limit=limit,
            source_index=source_index,
        )
        _fence(request, principal, snapshot=(watch_id, run_id, updated_at, source_index))
        return page
    except WatchError as error:
        raise _error(error) from None
    except (sqlite3.Error, OSError) as error:
        raise _unavailable(error) from None


@router.get("/watches/{watch_id}/runs/{run_id}/snapshot/search", response_model=WatchSnapshotSearch)
async def search_watch_snapshot(
    watch_id: str, run_id: str, request: Request, response: Response,
    q: str = Query(default=""), source_index: int = Query(default=0, ge=0, lt=WATCH_PAGE_MAX_SOURCES),
    principal: Principal = Depends(_access),
):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        results, updated_at = await _repository(request).search_snapshot(
            user_id=principal.user_id, watch_id=watch_id, run_id=run_id, query=q, source_index=source_index,
        )
        _fence(request, principal, snapshot=(watch_id, run_id, updated_at, source_index))
        return results
    except WatchError as error:
        raise _error(error) from None
    except (sqlite3.Error, OSError) as error:
        raise _unavailable(error) from None


@router.get("/notifications")
async def list_notifications(request: Request, response: Response, principal: Principal = Depends(_access)):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        feed = await _repository(request).notification_feed(user_id=principal.user_id, limit=50)
        _fence(request, principal, notices=feed["items"])
        return {"items": [NoticeResponse.model_validate(item).model_dump() for item in feed["items"]],
                "unread_count": feed["unread_count"]}
    except WatchError as error:
        raise _error(error) from None
    except (sqlite3.Error, OSError) as error:
        raise _unavailable(error) from None


@router.get("/notifications/unread")
async def unread_notifications(request: Request, response: Response, principal: Principal = Depends(_access)):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        return {"unread_count": await _repository(request).unread_count(user_id=principal.user_id)}
    except WatchError as error:
        raise _error(error) from None
    except (sqlite3.Error, OSError) as error:
        raise _unavailable(error) from None


@router.post("/notifications/{notice_id}/read", response_model=NoticeResponse)
async def read_notification(notice_id: str, request: Request, response: Response,
                            principal: Principal = Depends(_access)):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        notice = await _repository(request).mark_notice_read(user_id=principal.user_id, notice_id=notice_id)
        _fence(request, principal, notices=[notice])
        return notice
    except WatchError as error:
        raise _error(error) from None
    except (sqlite3.Error, OSError) as error:
        raise _unavailable(error) from None
