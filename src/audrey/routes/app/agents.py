"""Native owner-bound saved agents and lifecycle controls."""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import sqlite3
from collections.abc import Coroutine
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from audrey.agent_code_snapshots import CodeSnapshotRequest, render_code_snapshot
from audrey.agent_dispatch import (
    MAX_WORK_CHECKPOINTS,
    WORK_CHECKPOINT_LABEL_BYTES,
    WORK_CHECKPOINT_NEXT_STEP_BYTES,
    WORK_CHECKPOINT_SUMMARY_BYTES,
    AgentDispatchStoppedError,
)
from audrey.agent_executor import agent_settings, research_authority
from audrey.agent_knowledge_drafts import DraftError, ReportKnowledgeDrafts
from audrey.agent_python_release import verified_digest
from audrey.agent_workspace_activity import WorkspaceActivity
from audrey.app_state.agents import (
    AgentTaskAccessError,
    AgentTaskConflictError,
    AgentTaskError,
    CodingPermission,
    WorkspaceTestReceipt,
    validate_python_release,
)
from audrey.auth import require_scope
from audrey.identity import Principal

router = APIRouter(tags=["application-agents"])
_agents_access = require_scope("compat:full")
logger = logging.getLogger(__name__)


def _saved_work_time(value: str) -> None:
    try:
        timestamp = dt.datetime.fromisoformat(value)
    except ValueError:
        raise ValueError("Invalid saved Work timestamp.") from None
    if timestamp.utcoffset() != dt.timedelta(0) or value != timestamp.isoformat():
        raise ValueError("Invalid saved Work timestamp.")


class AgentWorkProgressResponse(BaseModel):
    note: str = Field(min_length=1, max_length=4000)
    saved_at: str = Field(min_length=1, max_length=40)

    @model_validator(mode="after")
    def bounded_note(self):
        try:
            if not self.note.strip() or len(self.note.encode("utf-8")) > 4000:
                raise ValueError("Invalid saved Work progress.")
        except UnicodeEncodeError:
            raise ValueError("Invalid saved Work progress.") from None
        _saved_work_time(self.saved_at)
        return self


class AgentWorkCheckpointResponse(BaseModel):
    number: int = Field(ge=1, le=MAX_WORK_CHECKPOINTS, strict=True)
    label: str = Field(min_length=1, max_length=WORK_CHECKPOINT_LABEL_BYTES)
    summary: str = Field(min_length=1, max_length=WORK_CHECKPOINT_SUMMARY_BYTES)
    next_step: str = Field(min_length=1, max_length=WORK_CHECKPOINT_NEXT_STEP_BYTES)
    replanned: bool = Field(strict=True)
    saved_at: str = Field(min_length=1, max_length=40)

    @model_validator(mode="after")
    def bounded_checkpoint(self):
        try:
            for text, limit in (
                (self.label, WORK_CHECKPOINT_LABEL_BYTES),
                (self.summary, WORK_CHECKPOINT_SUMMARY_BYTES),
                (self.next_step, WORK_CHECKPOINT_NEXT_STEP_BYTES),
            ):
                if not text.strip() or len(text.encode("utf-8")) > limit:
                    raise ValueError("Invalid saved Work checkpoint.")
        except UnicodeEncodeError:
            raise ValueError("Invalid saved Work checkpoint.") from None
        _saved_work_time(self.saved_at)
        return self


class AgentStepResponse(BaseModel):
    id: Literal["plan", "research", "review"]
    label: str
    status: Literal["pending", "running", "completed"]
    result: str
    progress: AgentWorkProgressResponse | None = Field(default=None, exclude_if=lambda value: value is None)
    work_checkpoints: list[AgentWorkCheckpointResponse] = Field(
        default_factory=list, max_length=MAX_WORK_CHECKPOINTS, exclude_if=lambda value: not value,
    )

    @model_validator(mode="after")
    def work_progress_only(self):
        if self.progress is not None and self.id != "research":
            raise ValueError("Saved progress belongs to Work only.")
        if self.work_checkpoints and self.id != "research":
            raise ValueError("Saved Work checkpoints belong to Work only.")
        if any(checkpoint.number != index for index, checkpoint in enumerate(self.work_checkpoints, 1)):
            raise ValueError("Saved Work checkpoints are out of order.")
        return self


class AgentInputResponse(BaseModel):
    id: str
    step_id: Literal["plan", "research"]
    question: str
    answer: str | None
    created_at: str
    answered_at: str | None


class AgentKnowledgePinResponse(BaseModel):
    id: str
    revision: int


class AgentProjectContextResponse(BaseModel):
    project_id: str
    project_name: str | None
    available: bool
    current: bool
    instructions_included: bool
    knowledge: list[AgentKnowledgePinResponse]
    origin_entry: AgentKnowledgePinResponse | None = Field(default=None, exclude_if=lambda value: value is None)


class AgentOutputResponse(BaseModel):
    file_id: str
    filename: str
    download_url: str
    created_at: str
    current: bool | None = None
    workspace_revision: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)


class AgentFileInputResponse(BaseModel):
    file_id: str
    filename: str
    artifact: Literal["text", "transcript"]
    chars: int = Field(ge=1)
    total_chars: int = Field(ge=1)
    truncated: bool
    origin: Literal["upload", "generated"]


class AgentFileInputsResponse(BaseModel):
    current: bool
    files: list[AgentFileInputResponse] = Field(min_length=1, max_length=3)


class AgentTestResultResponse(WorkspaceTestReceipt):
    tested_at: str = Field(min_length=1, max_length=40)
    current: bool

    @model_validator(mode="after")
    def valid_timestamp(self):
        _saved_work_time(self.tested_at)
        return self


class AgentAcceptanceResultResponse(AgentTestResultResponse):
    preset: Literal["python-acceptance"]


class AgentDirectionResponse(BaseModel):
    instruction: str = Field(min_length=1, max_length=4000)
    created_at: str


class AgentReleaseApprovalResponse(BaseModel):
    id: str = Field(min_length=1, max_length=100)
    status: Literal["pending", "approved", "declined", "invalidated"]
    revision: int = Field(ge=1, strict=True)
    filename: str = Field(min_length=1, max_length=180)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    requested_at: str
    decided_at: str | None = Field(default=None, exclude_if=lambda value: value is None)
    current: bool


class AgentTaskResponse(BaseModel):
    id: str
    objective: str
    title: str = ""
    status: Literal["queued", "running", "paused", "waiting_for_input", "completed", "cancelled", "failed"]
    revision: int
    created_at: str
    updated_at: str
    steps: list[AgentStepResponse]
    result: str
    error: str
    attempts: int
    private_required: bool = False
    coding_workspace: bool = Field(default=False, exclude_if=lambda value: not value)
    coding_permissions: list[CodingPermission] | None = Field(default=None, exclude_if=lambda value: value is None)
    python_release: str | None = Field(default=None, exclude_if=lambda value: value is None)
    independent_acceptance: bool = Field(default=False, exclude_if=lambda value: not value)
    allow_fixture_repairs: bool = Field(default=False, exclude_if=lambda value: not value)
    allow_inline_fixture_repairs: bool = Field(default=False, exclude_if=lambda value: not value)
    require_release_approval: bool = Field(default=False, exclude_if=lambda value: not value)
    approval_pending: bool = Field(default=False, exclude_if=lambda value: not value)
    release_approval: AgentReleaseApprovalResponse | None = Field(default=None, exclude_if=lambda value: value is None)
    directions: list[AgentDirectionResponse] = Field(default_factory=list, exclude_if=lambda value: not value)
    test_result: AgentTestResultResponse | None = Field(default=None, exclude_if=lambda value: value is None)
    acceptance_result: AgentAcceptanceResultResponse | None = Field(default=None, exclude_if=lambda value: value is None)
    independent_result: AgentAcceptanceResultResponse | None = Field(default=None, exclude_if=lambda value: value is None)
    input_requests: list[AgentInputResponse] = Field(default_factory=list)
    project_context: AgentProjectContextResponse | None = None
    outputs: list[AgentOutputResponse] = Field(
        default_factory=list, max_length=8, exclude_if=lambda value: not value,
    )
    file_inputs: AgentFileInputsResponse | None = Field(default=None, exclude_if=lambda value: value is None)


class AgentTaskSummaryResponse(AgentTaskResponse):
    summary: Literal[True] = True
    allow_fixture_repairs: bool = Field(default=False, exclude=True)
    allow_inline_fixture_repairs: bool = Field(default=False, exclude=True)
    require_release_approval: bool = Field(default=False, exclude=True)
    release_approval: AgentReleaseApprovalResponse | None = Field(default=None, exclude=True)
    directions: list[AgentDirectionResponse] = Field(default_factory=list, exclude=True)
    outputs: list[AgentOutputResponse] = Field(default_factory=list, exclude=True)
    test_result: AgentTestResultResponse | None = Field(default=None, exclude=True)
    acceptance_result: AgentAcceptanceResultResponse | None = Field(default=None, exclude=True)
    independent_result: AgentAcceptanceResultResponse | None = Field(default=None, exclude=True)


class AgentListResponse(BaseModel):
    items: list[AgentTaskSummaryResponse]


class AgentEventResponse(BaseModel):
    seq: int = Field(ge=1)
    attempt: int = Field(ge=1)
    stage: Literal["plan", "research", "review", "title"]
    kind: Literal["stage", "model", "tool"]
    state: Literal["started", "completed", "failed", "interrupted"]
    model: str | None = Field(default=None, min_length=1, max_length=200, exclude_if=lambda value: value is None)
    workspace: WorkspaceActivity | None = Field(default=None, exclude_if=lambda value: value is None)
    tool: Literal["web_search", "web_fetch", "create_file", "read_selected_file", "search_selected_file",
                  "read_output_file", "calculate", "save_progress", "coding_workspace"] | None
    created_at: str
    finished_at: str | None
    duration_ms: int | None = Field(ge=0)
    input_tokens: int | None = Field(ge=0)
    output_tokens: int | None = Field(ge=0)


class AgentEventsResponse(BaseModel):
    items: list[AgentEventResponse] = Field(max_length=50)
    has_more: bool
    truncated: bool


class AgentCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    objective: str = Field(min_length=1, max_length=8000)
    request_id: str = Field(min_length=1, max_length=200)
    project_id: str | None = Field(default=None, min_length=1, max_length=300)
    coding_workspace: bool = Field(default=False, strict=True)
    coding_permissions: list[CodingPermission] | None = Field(default=None, max_length=3)
    python_release: Annotated[str, StringConstraints(strict=True, strip_whitespace=False, min_length=1, max_length=180)] | None = None
    require_release_approval: bool = Field(default=False, strict=True)
    allow_fixture_repairs: bool = Field(default=False, strict=True)
    allow_inline_fixture_repairs: bool = Field(default=False, strict=True)
    knowledge_entry_id: str | None = Field(default=None, min_length=1, max_length=300)
    knowledge_entry_revision: int | None = Field(default=None, ge=1, le=2**63 - 1, strict=True)
    file_ids: list[Annotated[str, Field(min_length=1, max_length=200, strict=True)]] = Field(
        default_factory=list, max_length=3,
    )

    @model_validator(mode="after")
    def validate_knowledge_origin(self):
        if (self.knowledge_entry_id is None) != (self.knowledge_entry_revision is None):
            raise ValueError("Project knowledge identity and revision must be supplied together.")
        if self.knowledge_entry_id is not None and self.project_id is None:
            raise ValueError("Project knowledge tasks require a Project.")
        if self.file_ids and self.project_id is None:
            raise ValueError("Selected files require a Project.")
        if self.coding_workspace and self.project_id is None:
            raise ValueError("A Coding workspace requires a Project.")
        if self.coding_permissions is not None and (
            not self.coding_workspace or len(set(self.coding_permissions)) != len(self.coding_permissions)
        ):
            raise ValueError("Choose distinct permissions for a Coding workspace.")
        if self.python_release is not None:
            validate_python_release(
                self.python_release, coding_workspace=self.coding_workspace, coding_permissions=self.coding_permissions,
            )
        elif self.require_release_approval:
            raise ValueError("Publication approval requires a verified Python ZIP.")
        elif self.allow_fixture_repairs:
            raise ValueError("Fixture repairs require a verified Python ZIP with independent checks.")
        if self.allow_inline_fixture_repairs and not self.allow_fixture_repairs:
            raise ValueError("Inline fixture repairs require test setup repair permission.")
        if len(set(self.file_ids)) != len(self.file_ids):
            raise ValueError("Choose each file only once.")
        return self


class AgentRevisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_revision: int = Field(ge=1, strict=True)


class AgentLifecycleRequest(AgentRevisionRequest):
    action: Literal["pause", "resume", "cancel", "rerun"]


class AgentRedirectRequest(AgentRevisionRequest):
    action: Literal["redirect"]
    instruction: Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=4000)]

    @model_validator(mode="after")
    def bounded_instruction(self):
        if len(self.instruction.encode()) > 4000:
            raise ValueError("An instruction can use up to 4,000 UTF-8 bytes.")
        return self


class AgentReleaseDecisionRequest(AgentRevisionRequest):
    action: Literal["approve", "decline"]
    approval_id: str = Field(strict=True, min_length=1, max_length=100, pattern=r"^\S+$")


AgentActionRequest = Annotated[
    AgentLifecycleRequest | AgentRedirectRequest | AgentReleaseDecisionRequest, Field(discriminator="action"),
]


class AgentInputAnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    expected_revision: int = Field(ge=1, strict=True)
    answer: str = Field(min_length=1, max_length=8000)


class AgentKnowledgeDraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_revision: int = Field(ge=1, strict=True)


class AgentKnowledgeSuggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["fact", "decision", "question", "action"]
    text: str = Field(min_length=1, max_length=1200)


class AgentKnowledgeDraftResponse(BaseModel):
    task_id: str
    task_revision: int
    suggestions: list[AgentKnowledgeSuggestion] = Field(max_length=3)


def _repository(request: Request):
    store = getattr(request.app.state, "application_store", None)
    if store is None or not hasattr(store, "agents"):
        raise HTTPException(status_code=503, detail="Saved agents are unavailable.")
    from audrey.agent_file_inputs import get_agent_file_inputs

    get_agent_file_inputs(request.app)
    return store.agents


def _error(error: AgentTaskError) -> HTTPException:
    code = 404 if isinstance(error, AgentTaskAccessError) else (
        409 if isinstance(error, AgentTaskConflictError) else 422
    )
    return HTTPException(status_code=code, detail=str(error))


def _wake(request: Request) -> None:
    runtime = getattr(request.app.state, "agent_runtime", None)
    if runtime is not None:
        runtime.wake()


@router.get("/agents", response_model=AgentListResponse)
async def list_agents(request: Request, response: Response,
                      project_id: str | None = Query(default=None, min_length=1, max_length=300),
                      principal: Principal = Depends(_agents_access)):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        repository = _repository(request)
        tasks = await repository.list(user_id=principal.user_id, limit=200, summary=True, project_id=project_id)
        tasks = repository.response_snapshot(user_id=principal.user_id, tasks=tasks)
        return {"items": tasks}
    except AgentTaskError as error:
        raise _error(error) from None


@router.post("/agents", response_model=AgentTaskResponse, status_code=201)
async def create_agent(body: AgentCreateRequest, request: Request, response: Response,
                       principal: Principal = Depends(_agents_access)):
    response.headers["Cache-Control"] = "private, no-store"
    repository = _repository(request)
    try:
        project = None
        if body.project_id is not None:
            project = await request.app.state.application_store.projects.get(
                user_id=principal.user_id, project_id=body.project_id,
            )
            if project is None:
                raise AgentTaskAccessError("Project is unavailable.")
        private_required = bool(project and project.private_required)
        await research_authority(request.app, principal.user_id, private_required=private_required)
        settings = agent_settings(request.app)
        from audrey.agent_file_inputs import get_agent_file_inputs

        inputs = get_agent_file_inputs(request.app)
        if body.file_ids and inputs is None:
            raise HTTPException(status_code=503, detail="Agent file inputs are unavailable.")
        pins = await inputs.capture(
            principal, body.project_id, body.file_ids, private_required=private_required,
        ) if body.file_ids else None
        from audrey.agent_knowledge_files import get_agent_knowledge_files

        knowledge_files = get_agent_knowledge_files(request.app, inputs=inputs)
        knowledge_sources = await knowledge_files.prepare(
            user_id=principal.user_id, project_id=body.project_id, objective=body.objective,
            knowledge_entry_id=body.knowledge_entry_id,
            knowledge_entry_revision=body.knowledge_entry_revision,
        ) if knowledge_files is not None and body.project_id and not private_required else None
        task = await repository.create(user_id=principal.user_id, objective=body.objective,
                                       request_id=body.request_id, project_id=body.project_id,
                                       limits=settings.task_limits(coding_workspace=body.coding_workspace),
                                       knowledge_entry_id=body.knowledge_entry_id,
                                       knowledge_entry_revision=body.knowledge_entry_revision, file_inputs=pins,
                                       knowledge_file_sources=knowledge_sources, coding_workspace=body.coding_workspace,
                                       coding_permissions=body.coding_permissions, python_release=body.python_release,
                                       independent_acceptance=bool(body.python_release),
                                       allow_fixture_repairs=body.allow_fixture_repairs,
                                       allow_inline_fixture_repairs=body.allow_inline_fixture_repairs,
                                       require_release_approval=body.require_release_approval)
        [task] = repository.response_snapshot(user_id=principal.user_id, tasks=[task])
    except AgentDispatchStoppedError as error:
        raise HTTPException(status_code=503, detail=str(error)) from None
    except AgentTaskError as error:
        raise _error(error) from None
    _wake(request)
    return task


async def _knowledge_drafts_while_connected(request: Request, operation: Coroutine) -> dict:
    """Cancel a bounded, unsaved helper when its requesting browser goes away."""
    stop_watching = asyncio.Event()

    async def disconnected():
        while not stop_watching.is_set():
            if await request.is_disconnected():
                return
            try:
                await asyncio.wait_for(stop_watching.wait(), timeout=0.1)
            except TimeoutError:
                pass

    work = asyncio.create_task(operation)
    watcher = asyncio.create_task(disconnected())
    try:
        done, _pending = await asyncio.wait((work, watcher), return_when=asyncio.FIRST_COMPLETED)
        if watcher in done:
            await watcher
            raise HTTPException(499, "Suggestion generation was cancelled.")
        return await work
    finally:
        # Starlette's nonblocking disconnect probe uses a cancelled AnyIO
        # scope, which can swallow an external task cancellation. End the
        # watcher cooperatively so even an immediate worker error cleans up.
        stop_watching.set()
        if not work.done():
            work.cancel()
        await asyncio.gather(work, watcher, return_exceptions=True)


@router.post("/agents/{task_id}/knowledge-drafts", response_model=AgentKnowledgeDraftResponse)
async def generate_agent_knowledge_drafts(
    task_id: str,
    body: AgentKnowledgeDraftRequest,
    request: Request,
    response: Response,
    principal: Principal = Depends(_agents_access),
):
    response.headers["Cache-Control"] = "private, no-store"
    _repository(request)
    service = getattr(request.app.state, "agent_knowledge_drafts", None)
    if service is None:
        service = ReportKnowledgeDrafts(request.app)
        request.app.state.agent_knowledge_drafts = service
    scope = {"user_id": principal.user_id, "task_id": task_id, "expected_revision": body.expected_revision}
    try:
        result = await _knowledge_drafts_while_connected(request, service.generate(**scope))
        # The generation coroutine can finish before this route resumes. Recheck
        # the canonical report and current authority after that last await.
        service.fence_response(**scope)
        return result
    except DraftError as error:
        raise HTTPException(error.status_code, str(error)) from None
    except (sqlite3.Error, OSError) as error:
        logger.warning("Knowledge suggestion storage unavailable (%s)", type(error).__name__)
        raise HTTPException(503, "Knowledge suggestions are temporarily unavailable.") from None


@router.delete("/agents/{task_id}")
async def delete_agent(task_id: str, request: Request, response: Response,
                       expected_revision: int = Query(ge=1),
                       principal: Principal = Depends(_agents_access)):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        deleted = await _repository(request).delete(user_id=principal.user_id, task_id=task_id,
                                                   expected_revision=expected_revision)
    except AgentTaskError as error:
        raise _error(error) from None
    return {"deleted": deleted}


@router.get("/agents/{task_id}", response_model=AgentTaskResponse)
async def get_agent(task_id: str, request: Request, response: Response,
                    principal: Principal = Depends(_agents_access)):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        repository = _repository(request)
        task = await repository.get(user_id=principal.user_id, task_id=task_id)
        [task] = repository.response_snapshot(user_id=principal.user_id, tasks=[task])
        return task
    except AgentTaskError as error:
        raise _error(error) from None


@router.get("/agents/{task_id}/workspace.zip", response_class=Response)
async def download_agent_workspace(
    task_id: str, request: Request, expected_revision: int = Query(ge=1, le=2**63 - 1),
    approval_id: str | None = Query(default=None, min_length=1, max_length=100, pattern=r"^\S+$"),
    principal: Principal = Depends(_agents_access),
) -> Response:
    """Recover source after a failure or automatic pause, or preview the ZIP awaiting approval."""
    store = getattr(request.app.state, "application_store", None)
    if not hasattr(store, "coding_workspaces"):
        raise HTTPException(503, "Coding workspaces are unavailable.")
    repository = _repository(request) if approval_id is not None else None

    def snapshot():
        with store._lock:
            if repository is None:
                return store.coding_workspaces.recovery_snapshot_locked(
                    user_id=principal.user_id, task_id=task_id, expected_revision=expected_revision,
                ), None
            record = repository._load(task_id, principal.user_id)
            decision = record.get("release_approval")
            if (
                record["revision"] != expected_revision or record["status"] != "paused"
                or not decision or decision["status"] != "pending" or decision["id"] != approval_id
                or not decision["current"] or decision["filename"] != record.get("python_release")
                or verified_digest(record, decision["revision"]) != decision["sha256"]
            ):
                raise AgentTaskConflictError("This approval has changed. Refresh the agent.")
            repository._context(record)
            source = store.coding_workspaces.snapshot_locked(
                user_id=principal.user_id, project_id=record["project_context"]["project_id"],
            )
            if source["revision"] != decision["revision"]:
                raise AgentTaskConflictError("The workspace changed. Review the new revision.")
            return source, decision["sha256"]

    try:
        saved, expected_digest = await asyncio.to_thread(snapshot)
        if not saved["files"]:
            raise AgentTaskAccessError("There are no saved files in the coding workspace.")
        # Match the workspace's storage validation budget, including the internal filename.
        body = CodeSnapshotRequest.from_workspace(saved["files"])
        archive = await asyncio.to_thread(render_code_snapshot, body)
        if expected_digest is not None and archive.sha256 != expected_digest:
            raise AgentTaskConflictError("The ZIP differs from the tested source. Refresh the agent.")
        if snapshot() != (saved, expected_digest):
            raise AgentTaskConflictError("The workspace changed. Download it again.")
    except AgentTaskError as error:
        raise _error(error) from None
    except ValueError:
        raise HTTPException(404, "The coding workspace is unavailable.") from None
    except (sqlite3.Error, OSError) as error:
        logger.warning("Agent workspace unavailable (%s)", type(error).__name__)
        raise HTTPException(503, "Coding workspaces are temporarily unavailable.") from None
    return Response(
        archive.data, media_type=archive.mime_type,
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
                 "Content-Disposition": f'attachment; filename="workspace-r{saved["revision"]}.zip"'},
    )


@router.get("/agents/{task_id}/events", response_model=AgentEventsResponse)
async def agent_events(
    task_id: str, request: Request, response: Response,
    before: int | None = Query(default=None, ge=1),
    limit: int = Query(default=50, ge=1, le=50),
    principal: Principal = Depends(_agents_access),
):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        repository = _repository(request)
        page = await repository.events(user_id=principal.user_id, task_id=task_id, before=before, limit=limit)
        repository.fence_events_response(user_id=principal.user_id, task_id=task_id, page=page)
        return page
    except AgentTaskError as error:
        raise _error(error) from None
    except (sqlite3.Error, OSError) as error:
        logger.warning("Agent events unavailable (%s)", type(error).__name__)
        raise HTTPException(503, "Agent activity is temporarily unavailable.") from None


@router.post("/agents/{task_id}/actions", response_model=AgentTaskResponse)
async def agent_action(
    task_id: str,
    body: AgentActionRequest,
    request: Request,
    response: Response,
    principal: Principal = Depends(_agents_access),
):
    response.headers["Cache-Control"] = "private, no-store"
    repository = _repository(request)
    try:
        # Resolve ownership before checking execution grants for queued work.
        current = await repository.get(user_id=principal.user_id, task_id=task_id)
        if body.action in {"resume", "rerun", "redirect", "approve"}:
            await research_authority(request.app, principal.user_id, private_required=current["private_required"])
        options = {}
        if body.action in {"rerun", "redirect", "approve"}:
            settings = agent_settings(request.app)
            options = {
                "max_attempts": settings.max_attempts,
                "admission_limits": settings.task_limits(coding_workspace=current.get("coding_workspace", False)),
            }
        if isinstance(body, AgentRedirectRequest):
            options["instruction"] = body.instruction
        elif isinstance(body, AgentReleaseDecisionRequest):
            options["approval_id"] = body.approval_id
        task = await repository.control(
            user_id=principal.user_id,
            task_id=task_id,
            expected_revision=body.expected_revision,
            action=body.action,
            **options,
        )
        [task] = repository.response_snapshot(user_id=principal.user_id, tasks=[task])
    except AgentDispatchStoppedError as error:
        raise HTTPException(status_code=503, detail=str(error)) from None
    except AgentTaskError as error:
        raise _error(error) from None
    _wake(request)
    return task


@router.post("/agents/{task_id}/inputs/{request_id}/answer", response_model=AgentTaskResponse)
async def answer_agent_input(
    task_id: str,
    request_id: str,
    body: AgentInputAnswerRequest,
    request: Request,
    response: Response,
    principal: Principal = Depends(_agents_access),
):
    response.headers["Cache-Control"] = "private, no-store"
    repository = _repository(request)
    try:
        current = await repository.get(user_id=principal.user_id, task_id=task_id)
        await research_authority(request.app, principal.user_id, private_required=current["private_required"])
        settings = agent_settings(request.app)
        task = await repository.answer_input(
            user_id=principal.user_id, task_id=task_id, request_id=request_id,
            expected_revision=body.expected_revision, answer=body.answer,
            max_attempts=settings.max_attempts, admission_limits=settings.task_limits(),
        )
        [task] = repository.response_snapshot(user_id=principal.user_id, tasks=[task])
    except AgentDispatchStoppedError as error:
        raise HTTPException(status_code=503, detail=str(error)) from None
    except AgentTaskError as error:
        raise _error(error) from None
    except (sqlite3.Error, OSError) as error:
        logger.warning("Agent input storage unavailable (%s)", type(error).__name__)
        raise HTTPException(status_code=503, detail="Saved agent input is temporarily unavailable.") from None
    _wake(request)
    return task
