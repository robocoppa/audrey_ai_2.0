import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AgentsWorkspace } from "./AgentsWorkspace";
import * as api from "./api";
import * as downloads from "./fileDownloads";
import type { AgentTask } from "./api";

function task(patch: Partial<AgentTask> = {}): AgentTask {
  return {
    id: "agt_first", objective: "Compare public documentation", status: "running", revision: 2,
    created_at: "2026-10-28T16:00:00Z", updated_at: "2026-10-28T16:01:00Z", attempts: 1,
    steps: [
      { id: "plan", label: "Plan the research", status: "completed", result: "Compare the official sources." },
      { id: "research", label: "Research public sources", status: "running", result: "" },
      { id: "review", label: "Review the report", status: "pending", result: "" },
    ],
    result: "", error: "", ...patch,
  };
}

function waitingTask(patch: Partial<AgentTask> = {}): AgentTask {
  return task({ status: "waiting_for_input", revision: 6, steps: [{ id: "plan", label: "Plan the research", status: "pending", result: "" }, { id: "research", label: "Research public sources", status: "pending", result: "" }, { id: "review", label: "Review the report", status: "pending", result: "" }], input_requests: [{ id: "input-1", step_id: "plan", question: "Which years should the comparison cover?", answer: null, created_at: "2026-10-30T15:00:00Z", answered_at: null }], ...patch });
}

function agentSection(name: "New" | "Watches" | "Agents") {
  if (!screen.queryByRole("navigation", { name: "Agent sections" })) {
    const toggle = screen.queryByRole("button", { name: /^(Agent|Watch) controls$/ });
    if (toggle?.getAttribute("aria-expanded") === "false") fireEvent.click(toggle);
  }
  if (name === "New") {
    agentSection("Agents");
    fireEvent.click(screen.getByRole("button", { name: "New agent" }));
    return;
  }
  fireEvent.click(within(screen.getByRole("navigation", { name: "Agent sections" })).getByRole("button", { name: name === "Agents" ? /^Agents/ : name }));
}

async function openUpdates() {
  agentSection("Agents");
  fireEvent.click(screen.getByText("Updates", { selector: "summary" }));
  await screen.findByRole("heading", { name: "Updates", level: 3 });
}

const project = { id: "project-research", name: "Public release work", instructions: "Stable releases only.", created_at: "2026-10-31T10:00:00Z", updated_at: "2026-10-31T10:00:00Z" };
const projectContext = { project_id: project.id, project_name: project.name, available: true, current: true, instructions_included: true, knowledge: [{ id: "note-one", revision: 1 }] };
const knowledgeEntry: api.KnowledgeEntry = { id: "entry-open", project_id: project.id, kind: "action", text: "Compare public release dates.", approval_state: "approved", work_status: "open", revision: 3, pinned: false, origin: "user", sources: [], source_task_id: null, created_at: project.created_at, updated_at: project.updated_at, approved_at: project.updated_at, stale: false, source_warnings: [], replaces_id: null, base_revision: null };
const knowledgeRequest = { project, entry: knowledgeEntry, serial: 1 };
const savedOutput: api.AgentOutput = { file_id: "file_checklist", filename: "task-checklist.md", download_url: "/api/files/file_checklist/download", created_at: "2026-11-02T10:00:00Z" };
const selectedProjectFile: api.AudreyProjectFile = { id: "file-input", filename: "project-instructions.txt", mime: "text/plain", kind: "text", bytes: 900, status: "ready", uploaded_at: project.created_at, added_at: project.created_at };
const fileInputs: api.AgentFileInputs = { current: true, files: [{ file_id: selectedProjectFile.id, filename: selectedProjectFile.filename, artifact: "text", chars: 500, total_chars: 900, truncated: true, origin: "upload" }] };
const workProgress: api.AgentWorkProgress = { note: "**Draft supply total:** USD 260.30.", saved_at: "2026-11-16T20:01:00.123456+00:00" };
const workCheckpoint: api.AgentWorkCheckpoint = {
  number: 1, label: "Subtotal verified", summary: "Saved subtotal: **131.00**.",
  next_step: "Ask for the approved ceiling.", replanned: true, saved_at: workProgress.saved_at,
};
const pythonTests: api.AgentTestResult = {
  preset: "python-unittest", revision: 7, status: "passed", current: true, tests_run: 3, failures: 0, errors: 0, skipped: 1,
  tested_at: "2026-12-19T12:34:56Z", duration_ms: 1300, exit_code: 0, output: "OK (skipped=1)", truncated: false,
};
const pendingApproval: api.AgentReleaseApproval = {
  status: "pending", id: "approval-3", revision: 7, filename: "app.zip", sha256: "b".repeat(64),
  requested_at: "2026-12-22T13:00:00Z", current: true,
};

function approvalTask(patch: Partial<AgentTask> = {}) {
  return task({
    revision: 20, status: "paused", coding_workspace: true, project_context: projectContext,
    python_release: pendingApproval.filename, require_release_approval: true, approval_pending: true, release_approval: pendingApproval,
    test_result: { ...pythonTests, skipped: 0 }, acceptance_result: { ...pythonTests, preset: "python-acceptance", skipped: 0 },
    ...patch,
  });
}

beforeEach(() => {
  vi.spyOn(api, "listProjects").mockResolvedValue({ items: [], next_cursor: null, limits: { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 } });
  vi.spyOn(api, "getActivityUnreadCount").mockResolvedValue({ unread_count: 0 });
  vi.spyOn(api, "listAgentEvents").mockResolvedValue({ items: [], has_more: false, truncated: false });
  vi.spyOn(api, "listAgentTasks").mockResolvedValue({ items: [] });
  vi.spyOn(api, "getAgentTask").mockResolvedValue(task());
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("AgentsWorkspace", () => {
  it("restores the requested agent, follows explicit choices and keeps drafts through browser history", async () => {
    const first = task({ status: "completed" });
    const second = task({ id: "agt_second", objective: "Sort the expenses", status: "completed" });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [first, second] });
    vi.mocked(api.getAgentTask).mockImplementation(async (id) => id === first.id ? first : second);
    const onNavigate = vi.fn();
    const create = vi.spyOn(api, "createAgentTask");
    const view = render(<AgentsWorkspace routeRequest={{ page: "agents", id: second.id, serial: 1 }} onNavigate={onNavigate} />);
    expect(await screen.findByRole("heading", { name: second.objective })).toBeVisible();
    expect(api.getAgentTask).not.toHaveBeenCalledWith(first.id, expect.anything());
    fireEvent.click(screen.getByRole("button", { name: `Open agent: ${first.objective}` }));
    expect(onNavigate).toHaveBeenCalledWith({ page: "agents", id: first.id });
    fireEvent.click(screen.getByRole("button", { name: "New agent" }));
    expect(onNavigate).toHaveBeenCalledWith({ page: "agents", id: "new" });
    fireEvent.change(screen.getByLabelText("Task objective"), { target: { value: "An unsent task" } });
    view.rerender(<AgentsWorkspace routeRequest={{ page: "agents", id: first.id, serial: 2 }} onNavigate={onNavigate} />);
    expect(screen.getByRole("heading", { name: first.objective })).toBeVisible();
    view.rerender(<AgentsWorkspace routeRequest={{ page: "agents", id: "new", serial: 3 }} onNavigate={onNavigate} />);
    expect(screen.getByLabelText("Task objective")).toHaveValue("An unsent task");
    expect(create).not.toHaveBeenCalled();
  });

  it("switches mounted sections on browser history and preserves the Watch draft", async () => {
    vi.spyOn(api, "listWatches").mockResolvedValue({ items: [] });
    vi.spyOn(api, "previewWatchSchedule").mockResolvedValue({ occurrences: [] });
    const onNavigate = vi.fn();
    const view = render(<AgentsWorkspace routeRequest={{ page: "watches", id: "new", serial: 1 }} onNavigate={onNavigate} />);
    fireEvent.change(screen.getByRole("textbox", { name: "Title" }), { target: { value: "Watch my list" } });
    agentSection("Agents");
    expect(onNavigate).toHaveBeenCalledWith({ page: "agents" });
    view.rerender(<AgentsWorkspace routeRequest={{ page: "watches", id: "new", serial: 2 }} onNavigate={onNavigate} />);
    expect(screen.getByRole("textbox", { name: "Title" })).toHaveValue("Watch my list");
    view.rerender(<AgentsWorkspace routeRequest={{ page: "agents", id: "new", serial: 3 }} onNavigate={onNavigate} />);
    expect(screen.getByLabelText("Task objective")).toBeVisible();
    agentSection("Watches");
    expect(await screen.findByRole("heading", { name: "Watch history" })).toBeVisible();
    expect(onNavigate).toHaveBeenCalledWith({ page: "watches" });
  });

  it("replaces an unavailable agent link without opening any other agent or reading the missing one", async () => {
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [task()] });
    const onNavigate = vi.fn();
    render(<AgentsWorkspace routeRequest={{ page: "agents", id: "other", serial: 1 }} onNavigate={onNavigate} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("This agent is unavailable.");
    expect(screen.queryByRole("heading", { name: task().objective })).not.toBeInTheDocument();
    expect(api.getAgentTask).not.toHaveBeenCalled();
    await waitFor(() => expect(onNavigate).toHaveBeenCalledWith({ page: "agents" }, "replace"));
  });

  it.each(["paused", "waiting_for_input", "completed"] as const)("shows saved Work progress on a %s task without completing or replacing the Work result", async (status) => {
    const note = `${workProgress.note}\n\n[Source](https://example.com/source)\n<script>alert('unsafe')</script>\n[unsafe](javascript:alert)\n![tracking](https://example.com/tracker.png)`;
    const saved = task({ status, result: status === "completed" ? "Reviewed final result." : "",
      steps: task().steps.map((step) => step.id === "research" ? { ...step,
        status: status === "completed" ? "completed" : "pending", result: status === "completed" ? "Completed Work result." : "", progress: { ...workProgress, note } }
        : status === "completed" ? { ...step, status: "completed" } : step),
      input_requests: status === "waiting_for_input" ? [{ ...waitingTask().input_requests![0], step_id: "research" }] : [],
    });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace timezone="UTC" />);
    const disclosure = await screen.findByLabelText("View saved Work progress");
    expect(disclosure).toHaveTextContent("Saved progress");
    expect(screen.getByTitle(workProgress.saved_at)).toHaveAttribute("datetime", workProgress.saved_at);
    expect(screen.getByTitle(workProgress.saved_at)).toBeVisible();
    expect(screen.getByText("Draft supply total:")).not.toBeVisible();
    fireEvent.click(disclosure);
    expect(screen.getByText("Unverified working draft")).toBeVisible();
    expect(screen.getByText("Draft supply total:")).toBeVisible();
    expect(screen.getByRole("link", { name: "Source" })).toHaveAttribute("rel", "noopener noreferrer");
    expect(document.querySelector("script")).toBeNull();
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
    expect(screen.getByText("unsafe").closest("a")).toHaveAttribute("href", "");
    const work = disclosure.closest("li");
    expect(work).toHaveClass(status === "completed" ? "agents-step-completed" : "agents-step-pending");
    if (status === "completed") {
      fireEvent.click(screen.getByLabelText("View saved work"));
      expect(screen.getByText("Completed Work result.")).toBeVisible();
      expect(screen.getByText("Reviewed final result.")).toBeVisible();
    } else expect(screen.queryByLabelText("View saved work")).not.toBeInTheDocument();
  });

  it("retains a full saved Work note through same-revision summaries without copying it into list state", async () => {
    const saved = task({ status: "paused", steps: task().steps.map((step) => step.id === "research" ? { ...step, status: "pending", progress: workProgress } : step) });
    const summary = { ...saved, summary: true, steps: saved.steps.map((step) => ({ id: step.id, label: step.label, status: step.status, result: "" })) };
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [summary] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    agentSection("Agents");
    fireEvent.click(await screen.findByLabelText("View saved Work progress"));
    expect(screen.getByText("Draft supply total:")).toBeVisible();
    vi.mocked(api.getAgentTask).mockImplementation(() => new Promise(() => {}));
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Refresh agents" })).toBeEnabled());
    expect(screen.getByText("Draft supply total:")).toBeVisible();
    expect(screen.getByTitle(workProgress.saved_at)).toBeVisible();
    expect(screen.getAllByLabelText("View saved Work progress")).toHaveLength(1);
  });

  it.each(["paused", "completed"] as const)("shows committed Work checkpoints on a %s Agent", async (status) => {
    const saved = task({ status, steps: task().steps.map((step) => step.id === "research" ? {
      ...step, status: status === "completed" ? "completed" : "pending",
      work_checkpoints: [workCheckpoint],
    } : step) });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace timezone="UTC" />);
    const disclosure = await screen.findByLabelText("Work checkpoints");
    expect(disclosure).toHaveTextContent("1 saved");
    expect(screen.getByText("Subtotal verified")).not.toBeVisible();
    fireEvent.click(disclosure);
    expect(screen.getByText("Subtotal verified")).toBeVisible();
    expect(screen.getByText("131.00")).toBeVisible();
    expect(screen.getByText("Next action revised")).toBeVisible();
    if (status === "completed") expect(screen.queryByText("Proposed next action")).not.toBeInTheDocument();
    else expect(screen.getByText(/Ask for the approved ceiling/)).toBeVisible();
  });

  it("keeps expanded Work checkpoints and progress visible between each poll and its delayed detail", async () => {
    vi.useFakeTimers();
    const checkpoints = [workCheckpoint, { ...workCheckpoint, number: 2, label: "Ceiling received" }];
    const saved = task({ steps: task().steps.map((step) => step.id === "research"
      ? { ...step, progress: workProgress, work_checkpoints: checkpoints } : step) });
    const next = { ...saved, revision: saved.revision + 1, steps: saved.steps.map((step) => step.id === "research"
      ? { ...step, work_checkpoints: [...checkpoints, { ...workCheckpoint, number: 3, label: "Budget checked" }] } : step) };
    const summary = { ...saved, summary: true, steps: task().steps.map((step) => ({ ...step, result: "" })) };
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [summary] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    await act(async () => { await Promise.resolve(); });
    const disclosure = screen.getByLabelText("Work checkpoints");
    fireEvent.click(disclosure);
    fireEvent.click(screen.getByLabelText("View saved Work progress"));
    for (const detail of [saved, next]) {
      vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [{ ...summary, revision: detail.revision }] });
      let finish!: (value: AgentTask) => void;
      vi.mocked(api.getAgentTask).mockImplementation(() => new Promise((resolve) => { finish = resolve; }));
      await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
      expect(screen.getByLabelText("Work checkpoints")).toBe(disclosure);
      expect(disclosure).toHaveTextContent("2 saved");
      expect(screen.getByText("Ceiling received")).toBeVisible();
      expect(screen.getByText("Draft supply total:")).toBeVisible();
      await act(async () => finish(detail));
    }
    expect(disclosure).toHaveTextContent("3 saved");
    expect(screen.getByText("Budget checked")).toBeVisible();
  });

  it.each(["queued rerun", "later running attempt"])("drops old Work details when a %s summary arrives before its full detail", async (transition) => {
    const queued = transition === "queued rerun";
    const saved = task({ status: queued ? "completed" : "running", steps: task().steps.map((step) => ({
      ...step, status: queued ? "completed" : step.status,
      ...(step.id === "research" ? { progress: workProgress, work_checkpoints: [workCheckpoint] } : {}),
    })) });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    agentSection("Agents");
    fireEvent.click(await screen.findByLabelText("View saved Work progress"));
    expect(screen.getByText("Draft supply total:")).toBeVisible();
    expect(screen.getByLabelText("Work checkpoints")).toHaveTextContent("1 saved");
    const next: AgentTask = { ...saved, status: queued ? "queued" : "running", revision: saved.revision + 1,
      summary: true, attempts: queued ? saved.attempts : saved.attempts + 1,
      steps: task().steps.map((step) => ({ ...step, status: queued && step.id !== "plan" ? "pending" : step.status, result: "" })),
    };
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [next] });
    vi.mocked(api.getAgentTask).mockImplementation(() => new Promise(() => {}));
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    await waitFor(() => expect(screen.queryByLabelText("View saved Work progress")).not.toBeInTheDocument());
    expect(screen.queryByText("Draft supply total:")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Work checkpoints")).not.toBeInTheDocument();
  });

  it("opens one main creation form while retaining sidebar history and restoring the draft after saved work", async () => {
    const saved = task();
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.listProjects).mockResolvedValue({ items: [project], next_cursor: null, limits: { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 } });
    vi.spyOn(api, "listProjectFiles").mockResolvedValue({ items: [selectedProjectFile], limits: { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 } });
    const create = vi.spyOn(api, "createAgentTask");
    render(<AgentsWorkspace />);
    const navigation = within(screen.getByRole("navigation", { name: "Agent sections" }));
    expect(navigation.getByRole("button", { name: "Agents" })).toHaveAttribute("aria-current", "page");
    expect(navigation.getAllByRole("button")).toHaveLength(2);
    expect(navigation.queryByRole("button", { name: "New" })).not.toBeInTheDocument();
    expect(navigation.queryByRole("button", { name: "Tasks" })).not.toBeInTheDocument();
    expect(navigation.queryByRole("button", { name: "Activity" })).not.toBeInTheDocument();
    expect(screen.getByRole("group", { name: "Filter agents" })).toBeVisible();
    expect(screen.queryByRole("textbox", { name: "Task objective" })).not.toBeInTheDocument();
    expect(await screen.findByRole("button", { name: `Open agent: ${saved.objective}` })).toBeVisible();
    agentSection("New");
    const composer = screen.getByRole("region", { name: "New agent" });
    const sidebar = screen.getByRole("complementary", { name: "Agents" });
    expect(composer).toContainElement(screen.getByRole("textbox", { name: "Task objective" }));
    expect(sidebar).not.toContainElement(composer);
    expect(within(sidebar).getByRole("group", { name: "Filter agents" })).toBeVisible();
    expect(within(sidebar).getByText("Updates", { selector: "summary" })).toBeVisible();
    expect(within(sidebar).getByRole("button", { name: `Open agent: ${saved.objective}` })).toBeVisible();
    expect(screen.queryByRole("button", { name: "Back to agents" })).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: saved.objective })).not.toBeInTheDocument();
    expect(navigation.getByRole("button", { name: "Agents" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("combobox", { name: "Project" })).toBeVisible();
    fireEvent.change(screen.getByRole("combobox", { name: "Project" }), { target: { value: project.id } });
    fireEvent.click(await screen.findByRole("button", { name: "Project files Optional" }));
    fireEvent.click(await screen.findByRole("checkbox", { name: selectedProjectFile.filename }));
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Keep my next task" } });
    fireEvent.click(screen.getByRole("button", { name: "New agent" }));
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("Keep my next task");
    fireEvent.click(within(sidebar).getByRole("button", { name: `Open agent: ${saved.objective}` }));
    expect(await screen.findByRole("heading", { name: saved.objective })).toBeVisible();
    expect(screen.getByRole("button", { name: `Open agent: ${saved.objective}` })).toBeVisible();
    expect(screen.queryByRole("textbox", { name: "Task objective" })).not.toBeInTheDocument();
    agentSection("New");
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("Keep my next task");
    expect(screen.getByRole("combobox", { name: "Project" })).toHaveValue(project.id);
    const files = screen.getByRole("button", { name: "Project files 1 / 3 selected" });
    if (files.getAttribute("aria-expanded") === "false") fireEvent.click(files);
    expect(await screen.findByRole("checkbox", { name: selectedProjectFile.filename })).toBeChecked();
    expect(screen.queryByRole("heading", { name: saved.objective })).not.toBeInTheDocument();
    expect(create).not.toHaveBeenCalled();
  });

  it("keeps the main draft active when a catalog refresh and a saved-detail read finish late", async () => {
    const saved = task({ status: "completed", result: "Original saved report." });
    const latest = { ...saved, revision: 5, result: "Late refreshed report." };
    let finishDetail!: (value: AgentTask) => void;
    let finishCatalog!: (value: { items: AgentTask[] }) => void;
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockImplementationOnce(() => new Promise((resolve) => { finishDetail = resolve; }))
      .mockResolvedValue(latest);
    render(<AgentsWorkspace />);
    await screen.findByRole("heading", { name: saved.objective });
    await waitFor(() => expect(api.getAgentTask).toHaveBeenCalled());
    agentSection("New");
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Keep this unsent main draft" } });
    vi.mocked(api.listAgentTasks).mockImplementationOnce(() => new Promise((resolve) => { finishCatalog = resolve; }));
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    await waitFor(() => expect(finishCatalog).toBeTypeOf("function"));
    await act(async () => finishDetail(latest));
    await act(async () => finishCatalog({ items: [{ ...latest, summary: true, result: "" }] }));
    expect(screen.getByRole("region", { name: "New agent" })).toBeVisible();
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("Keep this unsent main draft");
    expect(screen.queryByRole("heading", { name: saved.objective })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: `Open agent: ${saved.objective}` }));
    expect(await screen.findByText(latest.result)).toBeVisible();
    agentSection("New");
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("Keep this unsent main draft");
  });

  it("records a submitted Agent without replacing saved work selected while creation is pending", async () => {
    const saved = task({ status: "completed", title: "Previously saved Agent", result: "Keep this saved report open." });
    const created = task({ id: "new-agent", title: "New Agent saved in history", objective: "Prepare a new checklist", status: "queued" });
    let finishCreate!: (value: AgentTask) => void;
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockImplementation(async (id) => id === saved.id ? saved : created);
    const create = vi.spyOn(api, "createAgentTask").mockImplementation(() => new Promise((resolve) => { finishCreate = resolve; }));
    render(<AgentsWorkspace />);
    await screen.findByRole("heading", { name: saved.title });
    agentSection("New");
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: created.objective } });
    fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    fireEvent.click(screen.getByRole("button", { name: `Open agent: ${saved.title}` }));
    expect(await screen.findByRole("heading", { name: saved.title })).toBeVisible();
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [created, saved] });
    await act(async () => finishCreate(created));
    expect(await screen.findByRole("button", { name: `Open agent: ${created.title}` })).toBeVisible();
    expect(screen.getByRole("heading", { name: saved.title })).toBeVisible();
    expect(screen.getByText(saved.result)).toBeVisible();
    expect(screen.queryByRole("heading", { name: created.title })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: `Open agent: ${created.title}` }));
    expect(await screen.findByRole("heading", { name: created.title })).toBeVisible();
    expect(create).toHaveBeenCalledOnce();
  });

  it("shows every running and past task with its saved status", async () => {
    const statuses = [["queued", "Queued"], ["running", "Running"], ["paused", "Paused"], ["waiting_for_input", "Waiting for input"], ["completed", "Completed"], ["failed", "Failed"], ["cancelled", "Cancelled"]] as const;
    const saved = statuses.map(([status]) => task({ id: `agent-${status}`, objective: `${status} task`, status }));
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: saved });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved[0]);
    render(<AgentsWorkspace />);
    agentSection("Agents");
    for (const [status, label] of statuses) {
      expect(await screen.findByRole("button", { name: `Open agent: ${status} task` })).toHaveTextContent(label);
    }
    expect(screen.getByRole("button", { name: "All" })).toHaveAttribute("aria-pressed", "true");
  });

  it.each([false, true])("creates and selects a Project (Private %s) without losing the task draft or starting an agent", async (privateRequired) => {
    const created = { ...project, id: "project-created", name: "Garden preparations", private_required: privateRequired };
    const createProject = vi.spyOn(api, "createProject").mockResolvedValue(created);
    vi.spyOn(api, "getProject").mockResolvedValue(created);
    const saved = task({ private_required: privateRequired, project_context: { ...projectContext, project_id: created.id, project_name: created.name } });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const start = vi.spyOn(api, "createAgentTask").mockImplementation(async () => { vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); return saved; });
    render(<AgentsWorkspace />);
    agentSection("New");
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Prepare my garden checklist" } });
    fireEvent.click(screen.getByRole("button", { name: "New project" }));
    const dialog = await screen.findByRole("dialog", { name: "New project" });
    const privateChoice = within(dialog).getByRole("button", { name: /Private\s*Local models and document tools/ });
    expect(privateChoice).toHaveAttribute("aria-pressed", "false");
    if (privateRequired) fireEvent.click(privateChoice);
    fireEvent.change(within(dialog).getByRole("textbox", { name: "Project name" }), { target: { value: "Garden preparations" } });
    fireEvent.change(within(dialog).getByRole("textbox", { name: "Project instructions Optional" }), { target: { value: "Keep the checklist short." } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Create project" }));
    await waitFor(() => expect(createProject).toHaveBeenCalledWith(created.name, "Keep the checklist short.", privateRequired ? "private" : "auto"));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "New project" })).not.toBeInTheDocument());
    expect(screen.getByRole("combobox", { name: "Project" })).toHaveValue(created.id);
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("Prepare my garden checklist");
    expect(start).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    await waitFor(() => expect(start).toHaveBeenCalledWith("Prepare my garden checklist", expect.any(String), created.id));
  });

  it("keeps the existing Project, selected files and objective after a failed or cancelled Project creation", async () => {
    vi.spyOn(api, "listProjectFiles").mockResolvedValue({ items: [selectedProjectFile], limits: { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 } });
    const createProject = vi.spyOn(api, "createProject").mockRejectedValue(new api.ApiError(503, "Project creation unavailable"));
    const start = vi.spyOn(api, "createAgentTask");
    render(<AgentsWorkspace composerProjectRequest={{ project, serial: 1 }} />);
    fireEvent.click(await screen.findByRole("button", { name: "Project files Optional" }));
    fireEvent.click(await screen.findByRole("checkbox", { name: selectedProjectFile.filename }));
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Keep my existing task" } });
    fireEvent.click(screen.getByRole("button", { name: "New project" }));
    const dialog = await screen.findByRole("dialog", { name: "New project" });
    fireEvent.change(within(dialog).getByRole("textbox", { name: "Project name" }), { target: { value: "Another Project" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Create project" }));
    expect(await within(dialog).findByRole("alert")).toHaveTextContent("Project creation unavailable");
    expect(within(dialog).getByRole("textbox", { name: "Project name" })).toHaveValue("Another Project");
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("Keep my existing task");
    expect(screen.getByRole("combobox", { name: "Project" })).toHaveValue(project.id);
    expect(screen.getByRole("checkbox", { name: selectedProjectFile.filename })).toBeChecked();
    expect(createProject).toHaveBeenCalledTimes(1); expect(start).not.toHaveBeenCalled();
  });

  it("starts only with explicitly selected Project files, keeps selections across navigation, then clears them on success", async () => {
    vi.spyOn(api, "listProjectFiles").mockResolvedValue({ items: [selectedProjectFile], limits: { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 } });
    vi.spyOn(api, "getProject").mockResolvedValue(project);
    const saved = task({ file_inputs: fileInputs, project_context: projectContext });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const create = vi.spyOn(api, "createAgentTask").mockImplementation(async () => { vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); return saved; });
    const request = { project, serial: 1 };
    const { rerender } = render(<AgentsWorkspace composerProjectRequest={request} />);
    fireEvent.click(await screen.findByRole("button", { name: "Project files Optional" }));
    fireEvent.click(await screen.findByRole("checkbox", { name: "project-instructions.txt" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Make a checklist from this file." } });
    rerender(<AgentsWorkspace composerProjectRequest={request} visible={false} />);
    rerender(<AgentsWorkspace composerProjectRequest={request} visible />);
    await waitFor(() => expect(screen.getByRole("checkbox", { name: "project-instructions.txt" })).toBeChecked());
    expect(create).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    await waitFor(() => expect(create).toHaveBeenCalledWith("Make a checklist from this file.", expect.any(String), project.id, undefined, [selectedProjectFile.id]));
    await waitFor(() => expect(within(screen.getByRole("navigation", { name: "Agent sections" })).getByRole("button", { name: "Agents" })).toHaveAttribute("aria-current", "page"));
    fireEvent.click(await screen.findByText("Input files · 1", { selector: "summary" }));
    expect(screen.getByText(/500 of 900 characters · Shortened/)).toBeVisible();
    agentSection("New");
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue(""));
    fireEvent.click(screen.getByRole("button", { name: "Project files Optional" }));
    expect(await screen.findByRole("checkbox", { name: "project-instructions.txt" })).not.toBeChecked();
  });

  it("keeps the objective and file selection after the server rejects unavailable saved text", async () => {
    vi.spyOn(api, "listProjectFiles").mockResolvedValue({ items: [selectedProjectFile], limits: { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 } });
    vi.spyOn(api, "getProject").mockResolvedValue(project);
    const create = vi.spyOn(api, "createAgentTask").mockRejectedValue(new api.ApiError(422, "Saved text is unavailable for a selected file. Choose another file."));
    render(<AgentsWorkspace composerProjectRequest={{ project, serial: 1 }} />);
    fireEvent.click(await screen.findByRole("button", { name: "Project files Optional" }));
    fireEvent.click(await screen.findByRole("checkbox", { name: "project-instructions.txt" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Use this file" } });
    fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Saved text is unavailable");
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("Use this file");
    expect(screen.getByRole("checkbox", { name: "project-instructions.txt" })).toBeChecked();
    expect(create).toHaveBeenCalledTimes(1);
  });

  it.each(["change Project", "clear draft"])("discards file selections when users %s", async (action) => {
    vi.mocked(api.listProjects).mockResolvedValue({ items: [project], next_cursor: null, limits: { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 } });
    vi.spyOn(api, "listProjectFiles").mockResolvedValue({ items: [selectedProjectFile], limits: { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 } });
    vi.spyOn(api, "getProject").mockResolvedValue(project);
    const create = vi.spyOn(api, "createAgentTask").mockResolvedValue(task());
    render(<AgentsWorkspace composerProjectRequest={{ project, serial: 1 }} />);
    fireEvent.click(await screen.findByRole("button", { name: "Project files Optional" }));
    fireEvent.click(await screen.findByRole("checkbox", { name: "project-instructions.txt" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Use my objective" } });
    if (action === "change Project") {
      fireEvent.change(screen.getByRole("combobox", { name: "Project" }), { target: { value: "" } });
      fireEvent.change(screen.getByRole("combobox", { name: "Project" }), { target: { value: project.id } });
      fireEvent.click(screen.getByRole("button", { name: "Project files Optional" }));
    } else {
      fireEvent.click(screen.getByRole("button", { name: "Clear draft" }));
      fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Fresh objective" } });
    }
    expect(await screen.findByRole("checkbox", { name: "project-instructions.txt" })).not.toBeChecked();
    fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    await waitFor(() => expect(create).toHaveBeenCalledTimes(1)); expect(create.mock.calls[0]).toHaveLength(3);
  });

  it.each(["completed", "paused", "waiting_for_input"] as const)("blocks continuation for stale file inputs on a %s task", async (status) => {
    const saved = status === "waiting_for_input" ? waitingTask({ file_inputs: { ...fileInputs, current: false } }) : task({ status, file_inputs: { ...fileInputs, current: false } });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const action = vi.spyOn(api, "actOnAgentTask"); const answer = vi.spyOn(api, "answerAgentInput");
    render(<AgentsWorkspace />);
    agentSection("Agents");
    fireEvent.click(await screen.findByText("Input files changed", { selector: "summary" }));
    expect(screen.getByText(/A selected file changed or is unavailable/)).toBeVisible();
    if (status === "waiting_for_input") {
      fireEvent.change(screen.getByRole("textbox", { name: "Your answer" }), { target: { value: "Use this answer" } });
      expect(screen.getByRole("button", { name: "Answer and continue" })).toBeDisabled();
      fireEvent.submit(screen.getByRole("form", { name: "Answer agent question" }));
    } else expect(screen.getByRole("button", { name: status === "paused" ? "Resume" : "Run again" })).toBeDisabled();
    expect(action).not.toHaveBeenCalled(); expect(answer).not.toHaveBeenCalled();
  });

  it.each(["running", "paused", "failed", "cancelled", "completed"] as const)("keeps produced files available on a %s task with no result", async (status) => {
    const saved = task({ status, result: "", outputs: [savedOutput] });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    expect(await screen.findByRole("button", { name: "Download task-checklist.md" })).toBeVisible();
    expect(screen.getByRole("region", { name: "Files" })).toHaveTextContent("Saved in My Files.");
    expect(screen.getByRole("heading", { name: "Result" })).toBeVisible();
  });

  it("shows the tested revision and keeps its output visible while refresh detects a newer Project revision", async () => {
    const saved = task({ status: "completed", coding_workspace: true, project_context: projectContext });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [{ ...saved, summary: true }] });
    vi.mocked(api.getAgentTask).mockResolvedValue({ ...saved, test_result: pythonTests });
    render(<AgentsWorkspace />);
    const card = await screen.findByRole("group", { name: "Python tests" });
    expect(within(card).getByText("Passed")).toBeVisible();
    expect(card).toHaveTextContent("Revision 7");
    expect(card).toHaveTextContent("3 tests · 1 skipped");
    expect(within(card).getByLabelText("Test output")).not.toBeVisible();
    fireEvent.click(within(card).getByText("Details"));
    expect(card).toHaveTextContent("1.3 s · Exit code 0");
    expect(within(card).getByTitle(pythonTests.tested_at)).toBeVisible();

    let finish!: (value: AgentTask) => void;
    vi.mocked(api.getAgentTask).mockImplementation(() => new Promise((resolve) => { finish = resolve; }));
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    await waitFor(() => expect(finish).toBeDefined());
    expect(within(card).getByLabelText("Test output")).toBeVisible();
    await act(async () => finish({ ...saved, test_result: { ...pythonTests, current: false } }));
    expect(within(card).getByText("Out of date")).toBeVisible();
    expect(within(card).getByText(/Revision 7 · Passed/)).toBeVisible();
    expect(within(card).getByLabelText("Test output")).toBeVisible();
    expect(card.querySelector(".agents-status-completed")).toBeNull();
  });

  it("shows the separate replay failure and preserves its open details while refreshing a stale revision", async () => {
    const saved = task({ coding_workspace: true, python_release: "release.zip", status: "failed" });
    const suite = { ...pythonTests, skipped: 0, output: "Suite passed" };
    const replay: api.AgentAcceptanceResult = { ...suite, preset: "python-acceptance", status: "failed",
      exit_code: 1, failures: 1, tests_run: 1, output: "<b>Exit never reached</b>" };
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [task({ summary: true, coding_workspace: true, status: "failed" })] });
    vi.mocked(api.getAgentTask).mockResolvedValue({ ...saved, test_result: suite, acceptance_result: replay });
    render(<AgentsWorkspace />);
    const card = await screen.findByRole("group", { name: "Acceptance replay" });
    const full = screen.getByRole("group", { name: "Python tests" });
    expect(within(full).getByText("Passed")).toBeVisible();
    expect(within(card).getByText("Failed")).toBeVisible();
    expect(within(card).getByText("Revision 7 · 1 test · 1 failure")).toBeVisible();
    expect(within(card).getByLabelText("Test output")).not.toBeVisible();
    fireEvent.click(within(card).getByText("Details"));
    expect(within(card).getByText(replay.output)).toBeVisible();
    expect(within(full).getByText(suite.output)).not.toBeVisible();
    let finish!: (value: AgentTask) => void;
    vi.mocked(api.getAgentTask).mockImplementation(() => new Promise((resolve) => { finish = resolve; }));
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    await waitFor(() => expect(finish).toBeDefined());
    expect(within(card).getByText(replay.output)).toBeVisible();
    await act(async () => finish({
      ...saved, test_result: { ...suite, current: false }, acceptance_result: { ...replay, current: false },
    }));
    expect(within(full).getByText("Out of date")).toBeVisible();
    expect(within(card).getByText("Out of date")).toBeVisible();
    expect(within(card).getByText(/Revision 7 · Failed/)).toBeVisible();
    expect(within(card).getByText(replay.output)).toBeVisible();
  });

  it("separates reviewer failures from the packaged tests and preserves open details across refresh", async () => {
    const suite = { ...pythonTests, skipped: 0, output: "Suite passed" };
    const replay: api.AgentAcceptanceResult = { ...suite, preset: "python-acceptance", output: "Replay passed" };
    const independent: api.AgentAcceptanceResult = { ...replay, status: "failed", errors: 1, exit_code: 1, tests_run: 2,
      output: "Launch failed", omitted_issues: 0, issues: [{ test_id: "test_acceptance.py::Smoke.test_launch",
        kind: "error", path: "test_acceptance.py", line: 9, exception: "ImportError", message: "<b>Missing module</b>" }] };
    const saved = task({ coding_workspace: true, python_release: "demo.zip", independent_acceptance: true,
      status: "paused", test_result: suite, acceptance_result: replay, independent_result: independent });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [task({ summary: true, coding_workspace: true, status: "paused" })] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    const card = await screen.findByRole("group", { name: "Independent checks" });
    expect(within(screen.getByRole("group", { name: "Acceptance replay" })).getByText("Passed")).toBeVisible();
    expect(within(card).getByText("Failed")).toBeVisible();
    expect(card).toHaveTextContent("Revision 7 · 2 tests · 1 error");
    fireEvent.click(within(card).getByText("Details"));
    expect(within(card).getByText(/reviewer’s temporary tests/)).toBeVisible();
    fireEvent.click(within(card).getByText("test_acceptance.py:9"));
    expect(within(card).getByText("<b>Missing module</b>")).toBeVisible();
    let finish!: (value: AgentTask) => void;
    vi.mocked(api.getAgentTask).mockImplementation(() => new Promise((resolve) => { finish = resolve; }));
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    await waitFor(() => expect(finish).toBeDefined());
    expect(within(card).getByText("<b>Missing module</b>")).toBeVisible();
    await act(async () => finish({ ...saved, test_result: { ...suite, current: false },
      acceptance_result: { ...replay, current: false }, independent_result: { ...independent, current: false } }));
    expect(within(card).getByText("Out of date")).toBeVisible();
    expect(within(card).getByText(/Revision 7 · Failed/)).toBeVisible();
    expect(within(card).getByText("<b>Missing module</b>")).toBeVisible();
  });

  it("does not show a green pass for skipped release tests", async () => {
    const saved = task({ coding_workspace: true, python_release: "release.zip", test_result: pythonTests });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    const card = await screen.findByRole("group", { name: "Python tests" });
    expect(within(card).getByText("Passed with skips")).toBeVisible();
    expect(card.querySelector(".agents-status-completed")).toBeNull();
    expect(screen.queryByRole("group", { name: "Acceptance replay" })).toBeNull();
  });

  it("renders bounded, untrusted test output as literal text", async () => {
    const output = "[open](https://example.com)\n<img src='https://example.com/image'>\n**passed**";
    const saved = task({ coding_workspace: true, test_result: {
      ...pythonTests, status: "failed", failures: 1, errors: 1, exit_code: 1, output, truncated: true,
    } });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    const card = await screen.findByRole("group", { name: "Python tests" });
    expect(card).toHaveTextContent("1 failure · 1 error · 1 skipped");
    expect(within(card).getByText("Failed")).toBeVisible();
    fireEvent.click(within(card).getByText("Details"));
    expect(within(card).getByLabelText("Test output").textContent).toBe(output);
    expect(card).toHaveTextContent("Exit code 1 · Output shortened");
    expect(card.querySelector("img, a, pre strong")).toBeNull();
  });

  it("groups saved issues by reported location and exception, separately from the shortened console", async () => {
    const issue: api.AgentTestIssue = { test_id: "Suite.test_one", kind: "error", exception: "ValueError",
      path: "pkg/setup.py", line: 17, message: "<img src='https://example.com/image'>" };
    const saved = task({ coding_workspace: true, test_result: {
      ...pythonTests, status: "failed", current: false, tests_run: 6, failures: 1, errors: 5, skipped: 0,
      exit_code: 1, output: "Tail only", truncated: true, omitted_issues: 1, issues: [
        issue, { ...issue, test_id: "Suite.test_two", message: "[open](https://example.com)" },
        { ...issue, test_id: "SetupSuite.test_one", in_setup: true },
        { ...issue, test_id: "Suite.test_three", kind: "failure", exception: "AssertionError" },
        { ...issue, test_id: "TestImport", message: "", path: null, line: null },
      ],
    } });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    const card = await screen.findByRole("group", { name: "Python tests" });
    expect(card).toHaveTextContent("Out of date");
    expect(card).toHaveTextContent("Revision 7 · Failed · 6 tests · 1 failure · 5 errors");
    fireEvent.click(within(card).getByText("Details"));
    const issues = within(card).getByRole("region", { name: "Test failures and errors" });
    expect(within(issues).getAllByRole("group")).toHaveLength(4);
    expect(within(issues).getByText("setUp")).toBeVisible();
    expect(within(card).getByText("1 issue omitted from the list.")).toBeVisible();
    expect(within(issues).getByText("Suite.test_one")).not.toBeVisible();
    fireEvent.click(within(issues).getByText("2 errors"));
    expect(within(issues).getByText("Suite.test_one")).toBeVisible();
    expect(within(issues).getByText("Suite.test_two")).toBeVisible();
    expect(within(issues).getByText("SetupSuite.test_one")).not.toBeVisible();
    expect(within(issues).getByText("Suite.test_three")).not.toBeVisible();
    expect(issues).toHaveTextContent(issue.message);
    expect(card.querySelector("img, a")).toBeNull();
    fireEvent.click(within(issues).getByText("TestImport"));
    expect(within(issues).getByText("No message recorded.")).toBeVisible();
    expect(within(card).getByLabelText("Test output")).not.toBeVisible();
    fireEvent.click(within(card).getByText("Console output"));
    expect(within(card).getByText("Tail only")).toBeVisible();
  });

  it.each([["no_tests", "No tests ran"], ["timeout", "Timed out"], ["error", "Test error"]] as const)(
    "does not show a passing result for %s", async (status, label) => {
      const saved = task({ coding_workspace: true, test_result: {
        ...pythonTests, status, tests_run: 0, skipped: 0, exit_code: null, output: "",
      } });
      vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
      vi.mocked(api.getAgentTask).mockResolvedValue(saved);
      render(<AgentsWorkspace />);
      const card = await screen.findByRole("group", { name: "Python tests" });
      expect(within(card).getByText(label)).toBeVisible();
      expect(card).not.toHaveTextContent("Passed");
      expect(card).not.toHaveTextContent("Exit code");
      expect(within(card).queryByLabelText("Test output")).toBeNull();
    },
  );

  it("offers the latest Project source after a coding failure without starting another run", async () => {
    const saved = task({ status: "failed", coding_workspace: true, revision: 18, error: "The requested ZIP is missing.",
      project_context: { ...projectContext, current: false } });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const rerun = vi.spyOn(api, "actOnAgentTask");
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ detail: "private info" }), { status: 404 }))
      .mockResolvedValueOnce(new Response("", { status: 409 }))
      .mockResolvedValueOnce(new Response("PK\x03\x04archive", { headers: {
        "Content-Type": "application/zip", "Content-Disposition": 'attachment; filename="workspace-r23.zip"',
      } }));
    vi.stubGlobal("fetch", fetchMock);
    const createObjectURL = vi.fn().mockReturnValue("blob:workspace");
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", { createObjectURL, revokeObjectURL });
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
    render(<AgentsWorkspace />);
    const download = await screen.findByRole("button", { name: "Download workspace ZIP" });
    expect(download).toHaveAccessibleDescription(/latest saved source, including any later edits/);
    expect(screen.getByRole("alert")).toHaveTextContent(saved.error);
    expect(screen.getByRole("button", { name: "Run again" })).toBeDisabled();
    expect(fetchMock).not.toHaveBeenCalled();
    fireEvent.click(download);
    expect(download).toBeDisabled();
    expect(await screen.findByText("This workspace is empty or no longer available.")).toBeVisible();
    expect(screen.queryByText("private info")).not.toBeInTheDocument();
    fireEvent.click(download);
    expect(await screen.findByText("The agent or workspace changed. Refresh and try again.")).toBeVisible();
    expect(createObjectURL).not.toHaveBeenCalled();
    fireEvent.click(download);
    await waitFor(() => expect(click).toHaveBeenCalledOnce());
    expect(fetchMock).toHaveBeenLastCalledWith("/api/agents/agt_first/workspace.zip?expected_revision=18",
      expect.objectContaining({ credentials: "same-origin", cache: "no-store", signal: expect.any(AbortSignal) }));
    expect(click.mock.instances[0]).toHaveAttribute("download", "workspace-r23.zip");
    await waitFor(() => expect(revokeObjectURL).toHaveBeenCalledWith("blob:workspace"));
    expect(screen.getByRole("alert")).toHaveTextContent(saved.error);
    expect(rerun).not.toHaveBeenCalled();
  });

  it("offers unverified source and keeps the recovery controls on an automatically paused coding agent", async () => {
    const saved = task({ status: "paused", coding_workspace: true, revision: 18,
      error: "The agent made no progress. Resume or change direction.", project_context: projectContext });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const action = vi.spyOn(api, "actOnAgentTask");
    const download = vi.spyOn(downloads, "downloadAgentWorkspace").mockResolvedValue(undefined);
    render(<AgentsWorkspace />);
    const button = await screen.findByRole("button", { name: "Download workspace ZIP" });
    expect(button).toHaveAccessibleDescription(/Unverified ZIP.*latest saved source/);
    expect(screen.getByRole("alert")).toHaveTextContent(saved.error);
    fireEvent.click(button);
    await waitFor(() => expect(button).toBeEnabled());
    expect(download).toHaveBeenCalledExactlyOnceWith(saved.id, saved.revision, expect.any(AbortSignal));
    expect(action).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Resume" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Change direction" })).toBeEnabled();
  });

  it.each([
    task({ status: "paused", coding_workspace: true, project_context: projectContext }),
    approvalTask({ error: "Old error" }),
    waitingTask({ coding_workspace: true, project_context: projectContext, error: "Old error" }),
    task({ status: "failed", project_context: projectContext }),
    task({ status: "completed", coding_workspace: true, project_context: projectContext }),
    task({ status: "failed", coding_workspace: true, project_context: { ...projectContext, available: false } }),
  ])("omits ZIP recovery when this agent or Project is ineligible (%#)", async (saved) => {
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    expect(await screen.findByRole("heading", { name: saved.objective })).toBeVisible();
    expect(screen.queryByRole("button", { name: "Download workspace ZIP" })).not.toBeInTheDocument();
  });

  it("keeps saved files through summaries, reloads newer detail and removes a canonically deleted file", async () => {
    const saved = task({ status: "completed", revision: 8, outputs: [savedOutput], file_inputs: { ...fileInputs, current: false } });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    agentSection("Agents");
    await screen.findByRole("button", { name: "Download task-checklist.md" });
    await waitFor(() => expect(screen.getByRole("button", { name: "Refresh agents" })).toBeEnabled());
    let release!: (value: AgentTask) => void;
    vi.mocked(api.getAgentTask).mockImplementation(() => new Promise((resolve) => { release = resolve; }));
    const { outputs: _outputs, file_inputs: _inputs, ...summary } = saved;
    void _outputs; void _inputs;
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [{ ...summary, revision: 9, summary: true }] });
    const calls = vi.mocked(api.getAgentTask).mock.calls.length;
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    await waitFor(() => expect(api.getAgentTask).toHaveBeenCalledTimes(calls + 1));
    expect(screen.getAllByRole("button", { name: "Download task-checklist.md" })).toHaveLength(1);
    expect(screen.getByText("Input files changed", { selector: "summary" })).toBeVisible();
    expect(screen.getByRole("button", { name: "Run again" })).toBeDisabled();
    await act(async () => release({ ...summary, revision: 9 }));
    await waitFor(() => expect(screen.queryByRole("heading", { name: "Files" })).not.toBeInTheDocument());
    expect(screen.queryByText("Input files changed", { selector: "summary" })).not.toBeInTheDocument();
    expect(screen.getByRole("heading", { name: saved.objective })).toBeVisible();
  });

  it.each(["running", "failed", "completed"] as const)("uses Result for a general %s task", async (status) => {
    const saved = task({ status, result: status === "completed" ? "The drafted checklist." : "" });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    expect(await screen.findByRole("heading", { name: "Result" })).toBeVisible();
    expect(screen.queryByRole("heading", { name: "Report" })).not.toBeInTheDocument();
    if (status === "running") expect(screen.getByText("The result will appear here when Audrey completes its review.")).toBeVisible();
    else if (status === "failed") expect(screen.getByText("This task stopped before a final result was saved. Any completed steps are available above.")).toBeVisible();
    else expect(screen.getByRole("button", { name: "Delete task" })).toHaveAttribute("title", "Delete saved task and result. Created files stay in My Files.");
  });

  it("describes an empty general task workflow with a saved result", async () => {
    render(<AgentsWorkspace />);
    expect(await screen.findByText("Review and save the result")).toBeVisible();
    expect(screen.queryByText("Review and save the report")).not.toBeInTheDocument();
  });
  it("prefills an open Knowledge entry without starting and sends its reviewed pair only on explicit Start", async () => {
    vi.spyOn(api, "getProject").mockResolvedValue(project);
    const origin = { id: knowledgeEntry.id, revision: 3 };
    const saved = task({ project_context: { ...projectContext, origin_entry: origin } });
    const create = vi.spyOn(api, "createAgentTask").mockImplementation(async () => { vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); return saved; });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const update = vi.spyOn(api, "updateProjectKnowledge");
    render(<AgentsWorkspace composerKnowledgeRequest={knowledgeRequest} />);
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("Compare public release dates."));
    expect(screen.getByText(/From Project Knowledge · Revision 3/)).toBeVisible();
    expect(create).not.toHaveBeenCalled(); expect(update).not.toHaveBeenCalled();
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Research stable releases only." } });
    fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    await waitFor(() => expect(create).toHaveBeenCalledWith("Research stable releases only.", expect.any(String), project.id, origin));
    expect(update).not.toHaveBeenCalled();
    expect(await screen.findByLabelText(`Project: ${project.name}`)).toHaveAttribute("title", expect.stringContaining("Started from Project Knowledge · Revision 3"));
  });

  it("preserves a different composer draft until Use entry and supports Keep my draft", async () => {
    const create = vi.spyOn(api, "createAgentTask");
    const { rerender } = render(<AgentsWorkspace />);
    agentSection("New");
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "My unsent objective" } });
    rerender(<AgentsWorkspace composerKnowledgeRequest={knowledgeRequest} />);
    expect(await screen.findByRole("group", { name: "Use Project Knowledge entry" })).toBeVisible();
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("My unsent objective");
    expect(screen.getByRole("combobox", { name: "Project" })).toHaveValue("");
    expect(screen.getByRole("button", { name: "Start agent" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Keep my draft" }));
    expect(screen.queryByRole("group", { name: "Use Project Knowledge entry" })).not.toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("My unsent objective");
    rerender(<AgentsWorkspace composerKnowledgeRequest={{ ...knowledgeRequest, serial: 2 }} />);
    fireEvent.click(await screen.findByRole("button", { name: "Use entry" }));
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("Compare public release dates.");
    expect(screen.getByRole("combobox", { name: "Project" })).toHaveValue(project.id); expect(create).not.toHaveBeenCalled();
  });

  it.each(["change Project", "remove entry link", "clear draft"])("clears the Knowledge origin when users %s", async (action) => {
    vi.spyOn(api, "getProject").mockResolvedValue(project);
    const create = vi.spyOn(api, "createAgentTask").mockResolvedValue(task());
    render(<AgentsWorkspace composerKnowledgeRequest={knowledgeRequest} />);
    await screen.findByRole("button", { name: "Remove entry link" });
    if (action === "change Project") fireEvent.change(screen.getByRole("combobox", { name: "Project" }), { target: { value: "" } });
    else fireEvent.click(screen.getByRole("button", { name: action === "clear draft" ? "Clear draft" : "Remove entry link" }));
    expect(screen.queryByRole("button", { name: "Remove entry link" })).not.toBeInTheDocument();
    if (action === "clear draft") fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "A fresh objective" } });
    fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
    expect(create.mock.calls[0]).toHaveLength(action === "change Project" ? 2 : 3);
  });

  it("retains the objective and origin after an authoritative entry conflict", async () => {
    vi.spyOn(api, "getProject").mockResolvedValue(project);
    const create = vi.spyOn(api, "createAgentTask").mockRejectedValue(new api.ApiError(409, "The selected Knowledge entry changed. Review it before starting."));
    render(<AgentsWorkspace composerKnowledgeRequest={knowledgeRequest} />);
    await screen.findByRole("button", { name: "Remove entry link" });
    fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("The selected Knowledge entry changed");
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("Compare public release dates.");
    expect(screen.getByRole("button", { name: "Remove entry link" })).toBeVisible(); expect(create).toHaveBeenCalledTimes(1);
  });

  it("keeps an available Project selected after origin deletion and lets users remove its entry link", async () => {
    vi.spyOn(api, "getProject").mockResolvedValue(project);
    const create = vi.spyOn(api, "createAgentTask").mockRejectedValueOnce(new api.ApiError(404, "The selected Knowledge entry is unavailable.")).mockResolvedValueOnce(task());
    render(<AgentsWorkspace composerKnowledgeRequest={knowledgeRequest} />);
    await screen.findByRole("button", { name: "Remove entry link" }); fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("The selected Knowledge entry is unavailable");
    expect(screen.getByRole("combobox", { name: "Project" })).toHaveValue(project.id);
    expect(screen.getByRole("button", { name: "Start agent" })).toBeEnabled();
    expect(screen.queryByText(/The selected Project is unavailable/)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Remove entry link" })); fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    await waitFor(() => expect(create).toHaveBeenCalledTimes(2)); expect(create.mock.calls[1]).toHaveLength(3);
  });

  it("rejects a Unicode objective over the backend byte limit while retaining its entry text", async () => {
    const text = "“date” ".repeat(850); const create = vi.spyOn(api, "createAgentTask");
    render(<AgentsWorkspace composerKnowledgeRequest={{ ...knowledgeRequest, entry: { ...knowledgeEntry, text } }} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("8,000 UTF-8 bytes");
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue(`${text}`);
    fireEvent.submit(screen.getByRole("button", { name: "Start agent" }).closest("form")!); expect(create).not.toHaveBeenCalled();
  });

  it("keeps an oversized entry intact and requires an edited bounded objective", async () => {
    const create = vi.spyOn(api, "createAgentTask"); const text = "a".repeat(7000);
    render(<AgentsWorkspace composerKnowledgeRequest={{ ...knowledgeRequest, entry: { ...knowledgeEntry, text } }} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("6,000 characters");
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue(`${text}`);
    fireEvent.submit(screen.getByRole("button", { name: "Start agent" }).closest("form")!); expect(create).not.toHaveBeenCalled();
  });

  it("applies only the latest composer navigation and never restores an older Knowledge origin", async () => {
    render(<AgentsWorkspace composerKnowledgeRequest={knowledgeRequest} composerProjectRequest={{ project, serial: 2 }} />);
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Project" })).toHaveValue(project.id));
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("");
    expect(screen.queryByRole("button", { name: "Remove entry link" })).not.toBeInTheDocument();
  });
  it("keeps completed results free of Project Knowledge proposal controls", async () => {
    const saved = task({ status: "completed", result: "Completed source report.", revision: 8 });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const generate = vi.spyOn(api, "generateAgentKnowledgeDrafts"), propose = vi.spyOn(api, "createProjectKnowledge");
    render(<AgentsWorkspace />);
    expect(await screen.findByText(saved.result)).toBeVisible();
    expect(screen.queryByRole("button", { name: "Propose Project knowledge" })).not.toBeInTheDocument();
    expect(screen.queryByRole("dialog", { name: "Propose from this report" })).not.toBeInTheDocument();
    expect(generate).not.toHaveBeenCalled(); expect(propose).not.toHaveBeenCalled();
  });

  it("creates an explicitly selected ordinary Project agent while offering labelled Private choices", async () => {
    vi.mocked(api.listProjects).mockResolvedValue({ items: [project, { ...project, id: "protected", name: "Private work", private_required: true }], next_cursor: null, limits: { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 } });
    vi.spyOn(api, "getProject").mockResolvedValue(project);
    const create = vi.spyOn(api, "createAgentTask").mockResolvedValue(task({ project_context: projectContext }));
    render(<AgentsWorkspace />);
    agentSection("New");
    await screen.findByRole("option", { name: project.name });
    expect(screen.getByRole("option", { name: "Private work · Private" })).toBeVisible();
    fireEvent.change(screen.getByRole("combobox", { name: "Project" }), { target: { value: project.id } });
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Compare public releases" } });
    fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    await waitFor(() => expect(create).toHaveBeenCalledWith("Compare public releases", expect.any(String), project.id));
  });

  it("keeps a coding workspace bound to the selected Project and retries the same opted-in draft", async () => {
    const otherProject = { ...project, id: "other-project", name: "Other work" };
    const objective = "Build a replayable station puzzle.";
    const saved = task({ objective, project_context: projectContext, coding_workspace: true });
    vi.mocked(api.listProjects).mockResolvedValue({ items: [project, otherProject], next_cursor: null, limits: { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 } });
    vi.spyOn(api, "getProject").mockResolvedValue(project);
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const create = vi.spyOn(api, "createAgentTask")
      .mockRejectedValueOnce(new TypeError("First response was lost."))
      .mockRejectedValueOnce(new TypeError("Second response was lost."))
      .mockImplementationOnce(async () => { vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); return saved; });
    render(<AgentsWorkspace />);
    agentSection("New");
    await screen.findByRole("option", { name: project.name });
    expect(screen.queryByRole("checkbox", { name: "Coding workspace" })).not.toBeInTheDocument();
    const projectSelect = screen.getByRole("combobox", { name: "Project" });
    fireEvent.change(projectSelect, { target: { value: project.id } });
    expect(screen.getByRole("checkbox", { name: "Coding workspace" })).toHaveAccessibleDescription(/Python unit tests in an isolated environment/);
    fireEvent.click(screen.getByRole("checkbox", { name: "Coding workspace" }));
    fireEvent.change(projectSelect, { target: { value: otherProject.id } });
    expect(screen.getByRole("checkbox", { name: "Coding workspace" })).not.toBeChecked();
    fireEvent.change(projectSelect, { target: { value: project.id } });
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: objective } });
    fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("First response was lost.");
    expect(create).toHaveBeenNthCalledWith(1, objective, expect.any(String), project.id);

    fireEvent.click(screen.getByRole("checkbox", { name: "Coding workspace" }));
    fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Second response was lost.");
    const codingRequest = create.mock.calls[1][1];
    expect(codingRequest).not.toBe(create.mock.calls[0][1]);
    expect(create).toHaveBeenNthCalledWith(2, objective, codingRequest, project.id, undefined, undefined, { codingWorkspace: true });

    expect(screen.getByRole("checkbox", { name: "Coding workspace" })).toBeChecked();
    fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    await screen.findByRole("heading", { name: objective });
    expect(screen.getByText("Coding workspace")).toBeVisible();
    expect(create).toHaveBeenNthCalledWith(3, objective, codingRequest, project.id, undefined, undefined, { codingWorkspace: true });
    agentSection("New");
    expect(screen.getByRole("checkbox", { name: "Coding workspace" })).not.toBeChecked();
  });

  it("keeps restrictive settings on retry, uses a new identity when settings change, and resets the draft", async () => {
    const objective = "Report the current failures.";
    const saved = task({ objective, project_context: projectContext, coding_workspace: true, coding_permissions: ["test"] });
    vi.spyOn(api, "getProject").mockResolvedValue(project);
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const create = vi.spyOn(api, "createAgentTask")
      .mockRejectedValueOnce(new TypeError("Inspect response lost."))
      .mockRejectedValueOnce(new TypeError("Test response lost."))
      .mockImplementationOnce(async () => { vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); return saved; });
    render(<AgentsWorkspace composerProjectRequest={{ project, serial: 1 }} />);
    const workspace = await screen.findByRole("checkbox", { name: "Coding workspace" });
    const mode = () => screen.getByRole("combobox", { name: "Workspace mode" });
    const exports = () => screen.getByRole("checkbox", { name: "Allow file exports" });
    fireEvent.click(workspace);
    expect(mode()).toHaveValue("Edit and test");
    expect(mode()).toHaveAccessibleDescription(/existing Python tests in isolation before the first edit.*edited code before Review ends/);
    expect(exports()).toBeChecked();
    fireEvent.change(mode(), { target: { value: "Edit only" } });
    expect(exports()).toBeChecked();
    fireEvent.change(mode(), { target: { value: "Inspect only" } });
    expect(exports()).not.toBeChecked();
    fireEvent.click(exports());
    expect(exports()).toBeChecked();
    fireEvent.click(screen.getByRole("button", { name: "Clear draft" }));
    expect(workspace).not.toBeChecked();
    expect(screen.queryByRole("combobox", { name: "Workspace mode" })).toBeNull();
    fireEvent.click(workspace);
    expect(mode()).toHaveValue("Edit and test");
    fireEvent.change(mode(), { target: { value: "Inspect only" } });
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: objective } });
    const submit = () => fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    submit();
    expect(await screen.findByRole("alert")).toHaveTextContent("Inspect response lost.");
    expect(create.mock.calls[0][5]).toEqual({ codingWorkspace: true, codingPermissions: [] });
    fireEvent.change(mode(), { target: { value: "Test only" } });
    expect(mode()).toHaveAccessibleDescription(/when Work begins/);
    expect(exports()).not.toBeChecked();
    submit();
    expect(await screen.findByRole("alert")).toHaveTextContent("Test response lost.");
    expect(create.mock.calls[1][1]).not.toEqual(create.mock.calls[0][1]);
    expect(create.mock.calls[1][5]).toEqual({ codingWorkspace: true, codingPermissions: ["test"] });
    expect(mode()).toHaveValue("Test only");
    expect(exports()).not.toBeChecked();
    submit();
    expect(await screen.findByText("Coding workspace · Test only · Exports off")).toBeVisible();
    expect(create.mock.calls[2]).toEqual(create.mock.calls[1]);
    expect(screen.queryByRole("combobox", { name: "Workspace mode" })).toBeNull();
    agentSection("New");
    expect(screen.getByRole("checkbox", { name: "Coding workspace" })).not.toBeChecked();
  });

  it("clears Python verification when changing permissions, switching projects or clearing a draft", async () => {
    vi.mocked(api.listProjects).mockResolvedValue({ items: [project], next_cursor: null, limits: { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 } });
    render(<AgentsWorkspace composerProjectRequest={{ project, serial: 1 }} />);
    const workspace = () => screen.getByRole("checkbox", { name: "Coding workspace" });
    const verify = () => screen.getByRole("checkbox", { name: "Verify Python ZIP" });
    const ask = () => screen.getByRole("checkbox", { name: "Ask before publishing" });
    const repair = () => screen.getByRole("checkbox", { name: "Allow test setup repairs" });
    const mode = () => screen.getByRole("combobox", { name: "Workspace mode" });
    const exports = () => screen.getByRole("checkbox", { name: "Allow file exports" });
    fireEvent.click(await screen.findByRole("checkbox", { name: "Coding workspace" }));
    expect(verify()).not.toBeChecked();
    fireEvent.click(verify());
    expect(verify()).toHaveAccessibleDescription(/test_acceptance.py.*project root.*local reviewer.*independent checks.*no failures or skips/);
    expect(ask()).not.toBeChecked();
    expect(repair()).not.toBeChecked();
    expect(repair()).toHaveAccessibleDescription(/test modules are protected.*literal input.*setUp.*start of a failing test method.*Assertions/);
    fireEvent.click(repair());
    expect(screen.getByText(/literal input.*setUp/)).toBeVisible();
    fireEvent.click(ask());
    expect(repair()).toBeChecked();
    expect(ask()).toHaveAccessibleDescription(/Only the approved ZIP can be saved to My Files/);
    fireEvent.click(verify());
    expect(screen.queryByRole("checkbox", { name: "Ask before publishing" })).toBeNull();
    expect(screen.queryByRole("checkbox", { name: "Allow test setup repairs" })).toBeNull();
    fireEvent.click(verify());
    expect(ask()).not.toBeChecked();
    expect(repair()).not.toBeChecked();
    fireEvent.click(ask());
    fireEvent.click(repair());
    expect(screen.getByRole("textbox", { name: "ZIP filename" })).toHaveValue("release.zip");
    fireEvent.click(exports());
    expect(screen.queryByRole("checkbox", { name: "Verify Python ZIP" })).toBeNull();
    expect(screen.queryByRole("textbox", { name: "ZIP filename" })).toBeNull();
    fireEvent.click(exports());
    expect(verify()).not.toBeChecked();
    fireEvent.click(verify());
    expect(ask()).not.toBeChecked();
    expect(repair()).not.toBeChecked();
    fireEvent.change(mode(), { target: { value: "Edit only" } });
    expect(screen.queryByRole("checkbox", { name: "Verify Python ZIP" })).toBeNull();
    fireEvent.change(mode(), { target: { value: "Edit and test" } });
    expect(verify()).not.toBeChecked();
    fireEvent.click(verify());
    fireEvent.click(screen.getByRole("button", { name: "Clear draft" }));
    fireEvent.click(workspace());
    expect(verify()).not.toBeChecked();
    fireEvent.click(verify());
    const select = screen.getByRole("combobox", { name: "Project" });
    fireEvent.change(select, { target: { value: "" } });
    expect(screen.queryByRole("checkbox", { name: "Verify Python ZIP" })).toBeNull();
    fireEvent.change(select, { target: { value: project.id } });
    fireEvent.click(workspace());
    expect(verify()).not.toBeChecked();
  });

  it("binds verification, approval, setup repairs and the filename to retry identity across list refreshes", async () => {
    const objective = "Build a small library.";
    const saved = task({ objective, project_context: projectContext, coding_workspace: true, python_release: "demo.zip",
      require_release_approval: true, allow_fixture_repairs: true, allow_inline_fixture_repairs: true, independent_acceptance: true });
    vi.spyOn(api, "getProject").mockResolvedValue(project);
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const create = vi.spyOn(api, "createAgentTask")
      .mockRejectedValueOnce(new TypeError("Default response lost."))
      .mockRejectedValueOnce(new TypeError("Custom response lost."))
      .mockRejectedValueOnce(new TypeError("Approval response lost."))
      .mockRejectedValueOnce(new TypeError("Repair response lost."))
      .mockImplementationOnce(async () => { vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); return saved; });
    render(<AgentsWorkspace composerProjectRequest={{ project, serial: 1 }} />);
    fireEvent.click(await screen.findByRole("checkbox", { name: "Coding workspace" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: objective } });
    fireEvent.click(screen.getByRole("checkbox", { name: "Verify Python ZIP" }));
    const filename = screen.getByRole("textbox", { name: "ZIP filename" });
    const submit = screen.getByRole("button", { name: "Start agent" });
    fireEvent.change(filename, { target: { value: "../bad.zip" } });
    expect(filename).toHaveAccessibleDescription(/filename ending in .zip/);
    expect(submit).toBeDisabled();
    fireEvent.change(filename, { target: { value: "release.zip" } });
    fireEvent.click(submit);
    expect(await screen.findByRole("alert")).toHaveTextContent("Default response lost.");
    expect(create.mock.calls[0][5]).toEqual({ codingWorkspace: true, pythonRelease: "release.zip" });
    fireEvent.change(filename, { target: { value: "demo.zip" } });
    fireEvent.click(submit);
    expect(await screen.findByRole("alert")).toHaveTextContent("Custom response lost.");
    expect(create.mock.calls[1][1]).not.toEqual(create.mock.calls[0][1]);
    expect(create.mock.calls[1][5]).toEqual({ codingWorkspace: true, pythonRelease: "demo.zip" });
    expect(filename).toHaveValue("demo.zip");
    fireEvent.click(screen.getByRole("checkbox", { name: "Ask before publishing" }));
    fireEvent.click(submit);
    expect(await screen.findByRole("alert")).toHaveTextContent("Approval response lost.");
    expect(create.mock.calls[2][1]).not.toEqual(create.mock.calls[1][1]);
    expect(create.mock.calls[2][5]).toEqual({ codingWorkspace: true, pythonRelease: "demo.zip", requireReleaseApproval: true });
    fireEvent.click(screen.getByRole("checkbox", { name: "Allow test setup repairs" }));
    fireEvent.click(submit);
    expect(await screen.findByRole("alert")).toHaveTextContent("Repair response lost.");
    expect(create.mock.calls[3][1]).not.toEqual(create.mock.calls[2][1]);
    expect(create.mock.calls[3][5]).toEqual({ ...create.mock.calls[2][5], allowFixtureRepairs: true, allowInlineFixtureRepairs: true });
    fireEvent.click(submit);
    expect(await screen.findByText("· Verify demo.zip")).toBeVisible();
    expect(create.mock.calls[4]).toEqual(create.mock.calls[3]);
    expect(screen.getByText("Test setup repairs allowed")).toHaveAttribute("title", expect.stringContaining("start of a failing test method"));
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [task({ summary: true, coding_workspace: true, revision: 3 })] });
    vi.mocked(api.getAgentTask).mockImplementation(() => new Promise(() => {}));
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Refresh agents" })).toBeEnabled());
    expect(screen.getByText("· Verify demo.zip")).toBeVisible();
    expect(screen.getByText("Test setup repairs allowed")).toHaveAttribute("title", expect.stringContaining("start of a failing test method"));
    expect(screen.getByText(/Publishing the verified ZIP requires your approval/)).toBeVisible();
    agentSection("New");
    fireEvent.click(screen.getByRole("checkbox", { name: "Coding workspace" }));
    expect(screen.getByRole("checkbox", { name: "Verify Python ZIP" })).not.toBeChecked();
  });

  it("keeps older setup repair permissions limited to class setUp", async () => {
    const saved = task({ coding_workspace: true, python_release: "demo.zip", independent_acceptance: true, allow_fixture_repairs: true });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    const badge = await screen.findByText("Test setup repairs allowed");
    expect(badge.title).toContain("setUp");
    expect(badge.title).not.toContain("test method");
  });

  it("keeps restricted coding permissions across summary polls", async () => {
    const saved = task({ coding_workspace: true, coding_permissions: ["edit", "export"] });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    const badge = "Coding workspace · Edit only · Exports on";
    expect(await screen.findByText(badge)).toBeVisible();
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [task({ summary: true, coding_workspace: true, revision: 3 })] });
    vi.mocked(api.getAgentTask).mockImplementation(() => new Promise(() => {}));
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Refresh agents" })).toBeEnabled());
    expect(screen.getByText(badge)).toBeVisible();
  });

  it("prefills a Private Project and starts only with explicitly selected Private document IDs", async () => {
    const privateProject = { ...project, id: "private-project", name: "Private records", private_required: true };
    const document = { ...selectedProjectFile, id: "private-input", filename: "private-budget.txt", private_required: true };
    const saved = task({ private_required: true, project_context: { ...projectContext, project_id: privateProject.id, project_name: privateProject.name } });
    vi.mocked(api.listProjects).mockResolvedValue({ items: [privateProject, project], next_cursor: null, limits: { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 } });
    vi.spyOn(api, "getProject").mockResolvedValue(privateProject);
    vi.spyOn(api, "listProjectFiles").mockResolvedValue({ items: [document, { ...selectedProjectFile, private_required: false }, { ...document, id: "private-media", filename: "private-video.mp4", kind: "video" }], limits: { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 } });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const create = vi.spyOn(api, "createAgentTask").mockImplementation(async () => { vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); return saved; });
    render(<AgentsWorkspace composerProjectRequest={{ project: privateProject, serial: 1 }} />);
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Project" })).toHaveValue(privateProject.id));
    expect(screen.getByText("Local models and tools. Web access is unavailable.")).toBeVisible();
    expect(create).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Project files Optional" }));
    fireEvent.click(await screen.findByRole("checkbox", { name: document.filename }));
    expect(screen.queryByRole("checkbox", { name: selectedProjectFile.filename })).not.toBeInTheDocument();
    expect(screen.queryByRole("checkbox", { name: "private-video.mp4" })).not.toBeInTheDocument();
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Prepare the private budget" } });
    fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    await waitFor(() => expect(create).toHaveBeenCalledWith("Prepare the private budget", expect.any(String), privateProject.id, undefined, [document.id]));
    expect(await screen.findByRole("note", { name: "Private agent" })).toHaveTextContent("Private");
    expect(screen.getByRole("button", { name: `Open agent: ${saved.objective}` })).toHaveTextContent("Running · Private");
  });

  it("includes Private Projects from later picker pages without replacing the existing draft", async () => {
    const privateProject = { ...project, id: "private-next", name: "Private next page", private_required: true };
    const limits = { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 };
    vi.mocked(api.listProjects).mockResolvedValueOnce({ items: [project], next_cursor: "page-two", limits })
      .mockResolvedValue({ items: [privateProject], next_cursor: null, limits });
    render(<AgentsWorkspace />);
    agentSection("New");
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Keep the task draft" } });
    fireEvent.click(await screen.findByRole("button", { name: "Load more Projects" }));
    await screen.findByRole("option", { name: `${privateProject.name} · Private` });
    fireEvent.change(screen.getByRole("combobox", { name: "Project" }), { target: { value: privateProject.id } });
    expect(screen.getByText("Local models and tools. Web access is unavailable.")).toBeVisible();
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("Keep the task draft");
  });

  it("retains a known immutable Private label when a legacy summary omits the field", async () => {
    const saved = task({ private_required: true });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    expect(await screen.findByRole("note", { name: "Private agent" })).toBeVisible();
    const legacy = { ...saved };
    delete legacy.private_required;
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [{ ...legacy, revision: 3, summary: true }] });
    vi.mocked(api.getAgentTask).mockImplementation(() => new Promise(() => {}));
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Refresh agents" })).toBeEnabled());
    expect(screen.getByRole("note", { name: "Private agent" })).toBeVisible();
  });

  it("prefills a Project without starting, preserving the objective across navigation", async () => {
    const create = vi.spyOn(api, "createAgentTask");
    const { rerender } = render(<AgentsWorkspace />);
    agentSection("New");
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "An unsent objective" } });
    rerender(<AgentsWorkspace composerProjectRequest={{ project, serial: 1 }} />);
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Project" })).toHaveValue(project.id));
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("An unsent objective");
    rerender(<AgentsWorkspace visible={false} composerProjectRequest={{ project, serial: 1 }} />);
    rerender(<AgentsWorkspace visible composerProjectRequest={{ project, serial: 1 }} />);
    expect(screen.getByRole("combobox", { name: "Project" })).toHaveValue(project.id);
    expect(create).not.toHaveBeenCalled();
  });

  it("keeps unavailable Project selection explicit and never retries as an unscoped task", async () => {
    vi.spyOn(api, "getProject").mockRejectedValue(new api.ApiError(404, "Unavailable"));
    const create = vi.spyOn(api, "createAgentTask");
    render(<AgentsWorkspace composerProjectRequest={{ project, serial: 1 }} />);
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Project" })).toHaveValue(project.id));
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "A selected objective" } });
    fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("The selected Project is unavailable");
    expect(screen.getByRole("button", { name: "Start agent" })).toBeDisabled(); expect(create).not.toHaveBeenCalled();
  });

  it("opens a linked agent's Project and blocks rerun after its context changes", async () => {
    const saved = task({ status: "completed", result: "Saved report", project_context: { ...projectContext, current: false } });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const open = vi.fn(), control = vi.spyOn(api, "actOnAgentTask"); render(<AgentsWorkspace onOpenProject={open} />);
    fireEvent.click(await screen.findByRole("button", { name: `Open Project: ${project.name}` })); expect(open).toHaveBeenCalledWith(project.id);
    expect(screen.getByText("Changed")).toBeVisible();
    expect(screen.getByText("The Project context has changed. Start a new agent to use its current instructions and knowledge.")).toBeVisible();
    expect(screen.getByRole("button", { name: "Run again" })).toBeDisabled(); expect(control).not.toHaveBeenCalled();
  });

  it("keeps the saved Project in the running agent header without a detail dropdown", async () => {
    const saved = task({ project_context: projectContext });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const open = vi.fn(); render(<AgentsWorkspace onOpenProject={open} />);
    const badge = await screen.findByRole("button", { name: `Open Project: ${project.name}` });
    const heading = badge.closest<HTMLElement>(".thread-title")!;
    expect(within(heading).getByRole("heading", { name: saved.objective })).toBeVisible();
    expect(within(heading).getByText("Running")).toBeVisible();
    expect(badge).toHaveAccessibleDescription(expect.stringContaining("1 saved knowledge revision pinned for this agent."));
    const detail = screen.getByRole("region", { name: "Selected agent" });
    expect(within(detail).queryByRole("combobox", { name: "Project" })).not.toBeInTheDocument();
    expect(detail.querySelector(".agents-project-context")).toBeNull();
    fireEvent.click(badge); expect(open).toHaveBeenCalledExactlyOnceWith(project.id);
    expect(screen.queryByRole("combobox", { name: "Project" })).not.toBeInTheDocument();
    agentSection("New");
    expect(screen.getByRole("combobox", { name: "Project" })).toBeVisible();
  });

  it("keeps an unavailable saved Project visible and continuation blocked", async () => {
    const saved = task({ status: "completed", project_context: { ...projectContext, available: false, project_name: null } });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace onOpenProject={vi.fn()} />);
    expect(await screen.findByLabelText("Project: Saved Project · Unavailable")).toBeVisible();
    expect(screen.getByText("This Project is no longer available. Continuing or running this agent again is unavailable.")).toBeVisible();
    expect(screen.queryByRole("button", { name: /^Open Project:/ })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Run again" })).toBeDisabled();
  });

  it("opens a Project's existing agent without creating another task", async () => {
    const saved = task({ project_context: projectContext });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const create = vi.spyOn(api, "createAgentTask"); render(<AgentsWorkspace externalAgentRequest={{ task: saved, serial: 1 }} />);
    expect(await screen.findByRole("heading", { name: saved.objective })).toBeVisible();
    expect(screen.getAllByRole("button", { name: `Open agent: ${saved.objective}` })).toHaveLength(1); expect(create).not.toHaveBeenCalled();
  });

  it("shows a waiting agent's plain question, only Cancel, and includes it in Active without a moving badge", async () => {
    const saved = waitingTask({ input_requests: [{ ...waitingTask().input_requests![0], question: "<img src=x onerror=alert(1)> Which years?" }] });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const active = vi.fn(); render(<AgentsWorkspace onActiveCountChange={active} />);
    agentSection("Agents");
    expect(await screen.findByRole("heading", { name: "Agent needs your input" })).toBeVisible();
    expect(screen.getByText(saved.input_requests![0].question)).toBeVisible(); expect(document.querySelector('img[src="x"]')).toBeNull();
    expect(screen.getByRole("button", { name: "Cancel" })).toBeVisible(); expect(screen.queryByRole("button", { name: "Resume" })).not.toBeInTheDocument(); expect(screen.queryByRole("button", { name: "Pause" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Active" })); expect(screen.getByRole("button", { name: `Open agent: ${saved.objective}` })).toBeVisible();
    expect(screen.getAllByText("Waiting for input").length).toBeGreaterThan(0); expect(active).toHaveBeenLastCalledWith(0);
    expect(screen.getByRole("button", { name: "Answer and continue" })).toBeDisabled();
  });

  it("answers and continues the same task, preserving the objective and saved questions as plain text", async () => {
    const saved = waitingTask(), response = "Use 2000–2026. <b>Keep this plain text</b>";
    const answered = { ...saved, status: "queued" as const, revision: 7, input_requests: saved.input_requests!.map((input) => ({ ...input, answer: response, answered_at: saved.updated_at })) };
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const answer = vi.spyOn(api, "answerAgentInput").mockImplementation(async () => { vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [answered] }); vi.mocked(api.getAgentTask).mockResolvedValue(answered); return answered; });
    const create = vi.spyOn(api, "createAgentTask"); render(<AgentsWorkspace />);
    fireEvent.change(await screen.findByRole("textbox", { name: "Your answer" }), { target: { value: response } });
    fireEvent.click(screen.getByRole("button", { name: "Answer and continue" }));
    await waitFor(() => expect(answer).toHaveBeenCalledWith(saved.id, "input-1", 6, response));
    const confirmation = await screen.findByText(/Answer saved\. This agent will continue/);
    expect(confirmation).toBeVisible();
    expect(confirmation).toHaveAttribute("role", "status");
    expect(confirmation.closest(".agents-detail-header")).not.toBeNull();
    agentSection("Agents");
    expect(screen.getAllByRole("button", { name: `Open agent: ${saved.objective}` })).toHaveLength(1); expect(create).not.toHaveBeenCalled();
    fireEvent.click(screen.getByLabelText("Questions and answers"));
    expect(screen.getByText(response)).toBeVisible(); expect(document.querySelector(".agents-input-history b")).toBeNull();
  });

  it("answers a Work question on the same saved task while retaining its Plan and stage-labelled history", async () => {
    const plan = task().steps[0];
    const planningQuestion = { ...waitingTask().input_requests![0], id: "plan-input", question: "Which garden?", answer: "Fern Circle", answered_at: "2026-10-30T15:01:00Z" };
    const workQuestion = { ...waitingTask().input_requests![0], id: "work-input", step_id: "research" as const, question: "Which delivery day should I use?" };
    const saved = waitingTask({ objective: "Prepare the garden checklist", steps: [plan, { ...task().steps[1], status: "pending" }, task().steps[2]], input_requests: [planningQuestion, workQuestion] });
    const response = "Wednesday <b>afternoon</b>";
    const answered: AgentTask = { ...saved, revision: 7, status: "queued", input_requests: [planningQuestion, { ...workQuestion, answer: response, answered_at: saved.updated_at }] };
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    vi.spyOn(api, "listWatches").mockResolvedValue({ items: [] });
    const answer = vi.spyOn(api, "answerAgentInput").mockImplementation(async () => {
      vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [answered] });
      vi.mocked(api.getAgentTask).mockResolvedValue(answered);
      return answered;
    });
    const create = vi.spyOn(api, "createAgentTask");
    render(<AgentsWorkspace />);
    expect(await screen.findByText("The saved Plan is retained. Answer to continue Work on this same task.")).toBeVisible();
    expect(screen.getByRole("heading", { name: "Agent needs your input" })).toBeVisible();
    fireEvent.change(screen.getByRole("textbox", { name: "Your answer" }), { target: { value: response } });
    agentSection("Watches");
    agentSection("Agents");
    expect(await screen.findByRole("textbox", { name: "Your answer" })).toHaveValue(response);
    fireEvent.click(screen.getByLabelText("View saved plan"));
    expect(screen.getByText(plan.result)).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Answer and continue" }));
    await waitFor(() => expect(answer).toHaveBeenCalledWith(saved.id, workQuestion.id, saved.revision, response));
    const notice = await screen.findByText("Answer saved. This agent will continue working with your answer.");
    expect(notice.closest(".agents-detail-header")).not.toBeNull();
    expect(screen.queryByRole("textbox", { name: "Your answer" })).not.toBeInTheDocument();
    expect(screen.getByText(plan.result)).toBeVisible();
    expect(screen.getAllByRole("button", { name: `Open agent: ${saved.objective}` })).toHaveLength(1);
    expect(create).not.toHaveBeenCalled();
    fireEvent.click(screen.getByLabelText("Questions and answers"));
    expect(screen.getByRole("heading", { name: "Planning question" })).toBeVisible();
    expect(screen.getByRole("heading", { name: "Work question" })).toBeVisible();
    expect(screen.getByText("Fern Circle")).toBeVisible();
    expect(screen.getByText(response)).toBeVisible();
    expect(document.querySelector(".agents-input-history b")).toBeNull();
  });

  it("keeps a delayed answer confirmation off another selected task", async () => {
    const first = waitingTask(), second = task({ id: "agent-second", objective: "Prepare a welcome note" });
    const answered = { ...first, status: "queued" as const, revision: 7, input_requests: first.input_requests!.map((input) => ({ ...input, answer: "Use 2026.", answered_at: first.updated_at })) };
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [first, second] });
    vi.mocked(api.getAgentTask).mockImplementation(async (id) => id === first.id ? first : second);
    let finishAnswer!: (saved: AgentTask) => void;
    vi.spyOn(api, "answerAgentInput").mockImplementation(() => new Promise((resolve) => { finishAnswer = resolve; }));
    render(<AgentsWorkspace />);
    fireEvent.change(await screen.findByRole("textbox", { name: "Your answer" }), { target: { value: "Use 2026." } });
    fireEvent.click(screen.getByRole("button", { name: "Answer and continue" }));
    agentSection("Agents");
    fireEvent.click(screen.getByRole("button", { name: `Open agent: ${second.objective}` }));
    expect(await screen.findByRole("heading", { name: second.objective })).toBeVisible();
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [answered, second] });
    await act(async () => { finishAnswer(answered); });
    expect(screen.queryByText(/Answer saved\. This agent will continue/)).not.toBeInTheDocument();
    expect(screen.getByRole("heading", { name: second.objective })).toBeVisible();
  });

  it("preserves separate answer drafts across task selection, hidden tabs and same-revision summaries", async () => {
    const first = waitingTask(), second = waitingTask({ id: "agent-second", objective: "Second research objective", input_requests: [{ ...waitingTask().input_requests![0], id: "input-2", question: "Which comparison should be used?" }] });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [first, second] }); vi.mocked(api.getAgentTask).mockImplementation(async (id) => id === first.id ? first : second);
    vi.spyOn(api, "listWatches").mockResolvedValue({ items: [] }); render(<AgentsWorkspace />);
    agentSection("Agents");
    fireEvent.change(await screen.findByRole("textbox", { name: "Your answer" }), { target: { value: "First answer draft" } });
    fireEvent.click(screen.getByRole("button", { name: `Open agent: ${second.objective}` }));
    await screen.findByText("Which comparison should be used?"); fireEvent.change(screen.getByRole("textbox", { name: "Your answer" }), { target: { value: "Second answer draft" } });
    agentSection("Watches"); await screen.findByRole("heading", { name: "Watches", level: 1 }); agentSection("Agents");
    expect(await screen.findByRole("textbox", { name: "Your answer" })).toHaveValue("Second answer draft");
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [{ ...first, summary: true, input_requests: [] }, { ...second, summary: true, input_requests: [] }] });
    fireEvent.click(screen.getByRole("button", { name: `Open agent: ${first.objective}` }));
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Your answer" })).toHaveValue("First answer draft"));
  });

  it("keeps a conflicted answer draft and requires explicit review before using a newer revision", async () => {
    const saved = waitingTask(), latest = waitingTask({ revision: 8 });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const answer = vi.spyOn(api, "answerAgentInput").mockRejectedValueOnce(new api.ApiError(409, "Changed")); render(<AgentsWorkspace />);
    fireEvent.change(await screen.findByRole("textbox", { name: "Your answer" }), { target: { value: "Preserved answer" } });
    vi.mocked(api.getAgentTask).mockResolvedValue(latest); vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [latest] });
    fireEvent.click(screen.getByRole("button", { name: "Answer and continue" }));
    expect(await screen.findByText(/This agent changed while you were answering\. Review its latest question and saved answers/)).toBeVisible();
    expect(screen.getByRole("textbox", { name: "Your answer" })).toHaveValue("Preserved answer"); expect(screen.getByRole("button", { name: "Answer and continue" })).toBeDisabled();
    fireEvent.submit(screen.getByRole("form", { name: "Answer agent question" })); expect(answer).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("button", { name: "Use my answer with this revision" })); expect(screen.getByRole("button", { name: "Answer and continue" })).toBeEnabled();
  });

  it("enforces the answer's UTF-8 byte limit before sending and retains the draft after request errors", async () => {
    const saved = waitingTask(); vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const answer = vi.spyOn(api, "answerAgentInput").mockRejectedValue(new TypeError("Connection lost")); render(<AgentsWorkspace />);
    const input = await screen.findByRole("textbox", { name: "Your answer" }); fireEvent.change(input, { target: { value: "🙂".repeat(2001) } });
    expect(await screen.findByRole("alert")).toHaveTextContent("8,000-byte limit"); expect(screen.getByRole("button", { name: "Answer and continue" })).toBeDisabled();
    fireEvent.submit(screen.getByRole("form", { name: "Answer agent question" })); expect(answer).not.toHaveBeenCalled();
    fireEvent.change(input, { target: { value: "A valid retained answer" } }); fireEvent.click(screen.getByRole("button", { name: "Answer and continue" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Connection lost"); expect(screen.getByRole("textbox", { name: "Your answer" })).toHaveValue("A valid retained answer");
  });

  it("never applies a previous question's draft when a poll supplies a different pending question", async () => {
    const saved = waitingTask(), latest = waitingTask({ revision: 9, input_requests: [{ ...waitingTask().input_requests![0], id: "input-new", question: "Which source should take priority?" }] });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); vi.mocked(api.getAgentTask).mockResolvedValue(saved); const answer = vi.spyOn(api, "answerAgentInput"); render(<AgentsWorkspace />);
    agentSection("Agents");
    fireEvent.change(await screen.findByRole("textbox", { name: "Your answer" }), { target: { value: "Answer intended for the previous question" } });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [latest] }); vi.mocked(api.getAgentTask).mockResolvedValue(latest); fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    expect(await screen.findByText("Which source should take priority?")).toBeVisible(); expect(screen.getByRole("textbox", { name: "Your answer" })).toHaveValue("");
    fireEvent.submit(screen.getByRole("form", { name: "Answer agent question" })); expect(answer).not.toHaveBeenCalled();
  });

  it("retains the full waiting question, draft and answered history during same-revision summary refreshes", async () => {
    const pending = waitingTask().input_requests![0];
    const saved = waitingTask({ input_requests: [{ ...pending, id: "earlier-input", question: "Which edition?", answer: "The public edition", answered_at: pending.created_at }, pending] });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); vi.mocked(api.getAgentTask).mockResolvedValue(saved); render(<AgentsWorkspace />);
    agentSection("Agents");
    fireEvent.change(await screen.findByRole("textbox", { name: "Your answer" }), { target: { value: "Retained while detail reloads" } });
    fireEvent.click(screen.getByLabelText("Questions and answers")); expect(screen.getByText("The public edition")).toBeVisible();
    vi.mocked(api.getAgentTask).mockImplementation(() => new Promise(() => {}));
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [{ ...saved, summary: true, input_requests: [] }] });
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Refresh agents" })).toBeEnabled());
    expect(screen.getByText(pending.question)).toBeVisible(); expect(screen.getByRole("textbox", { name: "Your answer" })).toHaveValue("Retained while detail reloads"); expect(screen.getByText("The public edition")).toBeVisible();
  });
  it("opens an Update's saved agent in the existing task card and preserves the composer draft", async () => {
    const saved = task({ status: "completed", revision: 4, result: "The saved complete report.", title: "Official public documentation comparison" });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] }); vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const item: api.ActivityNotice = { id: "notice-1", origin: "agent", kind: "completed", title: saved.title!, body: "The agent completed.", target: { kind: "agent", task_id: saved.id, revision: saved.revision }, created_at: saved.updated_at, read_at: null };
    const feed = vi.spyOn(api, "listActivity").mockResolvedValue({ items: [item], unread_count: 1 });
    vi.spyOn(api, "getActivityAgentTask").mockResolvedValue(saved);
    vi.spyOn(api, "readActivity").mockResolvedValue({ ...item, read_at: saved.updated_at });
    const create = vi.spyOn(api, "createAgentTask");
    render(<AgentsWorkspace />);
    agentSection("New");
    await screen.findByRole("button", { name: `Open agent: ${saved.title}` });
    expect(feed).not.toHaveBeenCalled(); expect(api.getActivityUnreadCount).toHaveBeenCalled();
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "My next unsaved agent objective" } });
    await openUpdates();
    fireEvent.click(await screen.findByRole("button", { name: /Open agent result/ }));
    expect(await screen.findByRole("heading", { name: saved.title })).toBeVisible();
    expect(screen.getAllByRole("button", { name: `Open agent: ${saved.title}` })).toHaveLength(1);
    agentSection("New");
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("My next unsaved agent objective");
    expect(create).not.toHaveBeenCalled();
  });

  it("does not let an older count-only request overwrite a newer Activity count", async () => {
    let finishCount!: (value: { unread_count: number }) => void;
    vi.mocked(api.getActivityUnreadCount).mockImplementation(() => new Promise((resolve) => { finishCount = resolve; }));
    vi.spyOn(api, "listActivity").mockResolvedValue({ items: [], unread_count: 7 });
    render(<AgentsWorkspace />);
    await openUpdates();
    expect(await screen.findByLabelText("7 unread notifications")).toBeVisible();
    await act(async () => finishCount({ unread_count: 1 }));
    expect(screen.getByLabelText("7 unread notifications")).toBeVisible();
  });

  it("opens a task Update's exact saved watch check and keeps the New draft", async () => {
    const watch: api.PublicWatch = { id: "watch-1", title: "Garden discounts", url: "https://example.com/garden", criterion: "New discounts", revision: 1, enabled: false, schedule: { kind: "daily", time: "09:00", timezone: "UTC" }, next_run_at: null, active_run_id: null, latest_run: null, created_at: project.created_at, updated_at: project.updated_at };
    const run: api.WatchRun = { id: "run-old", watch_id: watch.id, watch_revision: 1, status: "completed", outcome: "changed", kind: "scheduled", scheduled_at: project.created_at, created_at: project.created_at, updated_at: project.updated_at, completed_at: project.updated_at, attempts: 1, report: "The saved garden discount assessment.", diff: "+ Discount", significant: true, error: "" };
    const item: api.ActivityNotice = { id: "watch-notice", origin: "watch", kind: "change", title: "Garden discount update", body: "A relevant discount changed.", target: { kind: "watch", watch_id: watch.id, run_id: run.id }, created_at: project.updated_at, read_at: null };
    vi.spyOn(api, "listActivity").mockResolvedValue({ items: [item], unread_count: 1 });
    vi.spyOn(api, "getWatch").mockResolvedValue(watch);
    vi.spyOn(api, "getWatchRun").mockResolvedValue(run);
    vi.spyOn(api, "listWatches").mockResolvedValue({ items: [watch] });
    vi.spyOn(api, "listWatchRuns").mockResolvedValue({ items: [run] });
    const read = vi.spyOn(api, "readActivity").mockResolvedValue({ ...item, read_at: project.updated_at });
    const create = vi.spyOn(api, "createWatch");
    render(<AgentsWorkspace />);
    agentSection("New");
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Keep my next garden task" } });
    await openUpdates();
    fireEvent.click(await screen.findByRole("button", { name: /Garden discount update/ }));
    expect(await screen.findByRole("heading", { name: watch.title })).toBeVisible();
    expect(await screen.findByText(run.report)).toBeVisible();
    expect(api.getWatchRun).toHaveBeenCalledWith(watch.id, run.id, expect.any(AbortSignal));
    expect(read).toHaveBeenCalledWith("watch", item.id, expect.any(AbortSignal));
    agentSection("New");
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("Keep my next garden task");
    expect(create).not.toHaveBeenCalled();
  });

  it("rejects an older Activity result when the same task already has a newer cached revision", async () => {
    const current = task({ revision: 17, status: "completed", result: "The newer cached report." });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [current] }); vi.mocked(api.getAgentTask).mockResolvedValue(current);
    const item: api.ActivityNotice = { id: "old-notice", origin: "agent", kind: "completed", title: "Older result", body: "The agent completed.", target: { kind: "agent", task_id: current.id, revision: 15 }, created_at: current.updated_at, read_at: null };
    vi.spyOn(api, "listActivity").mockResolvedValue({ items: [item], unread_count: 1 });
    vi.spyOn(api, "getActivityAgentTask").mockResolvedValue({ ...current, revision: 15, result: "The older saved report." });
    const read = vi.spyOn(api, "readActivity"); render(<AgentsWorkspace />);
    await screen.findByText("The newer cached report."); await openUpdates();
    fireEvent.click(await screen.findByRole("button", { name: /Older result/ }));
    expect(await screen.findByRole("alert")).toHaveTextContent("refresh updates");
    expect(read).not.toHaveBeenCalled(); expect(screen.getByRole("heading", { name: "Updates" })).toBeVisible();
    expect(screen.queryByText("The older saved report.")).not.toBeInTheDocument();
  });

  it("keeps a Watch creation draft and schedule preview across Agents history and Updates navigation", async () => {
    vi.spyOn(api, "listWatches").mockResolvedValue({ items: [] });
    vi.spyOn(api, "listActivity").mockResolvedValue({ items: [], unread_count: 0 });
    vi.spyOn(api, "previewWatchSchedule").mockResolvedValue({ occurrences: ["2026-11-01T09:00:00Z", "2026-11-02T09:00:00Z", "2026-11-03T09:00:00Z"] });
    render(<AgentsWorkspace timezone="UTC" />);
    fireEvent.click(screen.getByRole("button", { name: "Watches" }));
    fireEvent.click(await screen.findByRole("button", { name: "New watch" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Title" }), { target: { value: "Unsaved release watch" } });
    await screen.findByText("Next three checks (UTC)");
    await openUpdates();
    await screen.findByText("No updates yet.");
    fireEvent.click(screen.getByRole("button", { name: "Watches" }));
    await waitFor(() => expect(screen.queryByRole("textbox", { name: "Title" })).not.toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "New watch" }));
    expect(screen.getByRole("textbox", { name: "Title" })).toHaveValue("Unsaved release watch");
    expect(await screen.findByText("Next three checks (UTC)")).toBeVisible();
  });

  it("uses the saved model title and keeps the unchanged original prompt expandable", async () => {
    const original = "Give me an exhaustive timeline of the Crusades, including the major campaigns, their context, and the relevant sources.";
    const saved = task({ title: "Crusades Timeline and Major Campaigns", objective: original });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    expect(await screen.findByRole("heading", { name: saved.title })).toBeVisible();
    agentSection("Agents");
    expect(screen.getByRole("button", { name: `Open agent: ${saved.title}` })).toBeVisible();
    const prompt = screen.getByText(original, { selector: ".agents-original-prompt > p" });
    expect(prompt).not.toBeVisible();
    fireEvent.click(screen.getByText("Original prompt", { selector: "summary" }));
    expect(prompt).toBeVisible();
  });
  it("starts a saved public research task from the objective", async () => {
    const created = task({ status: "queued", revision: 1 });
    const create = vi.spyOn(api, "createAgentTask").mockImplementation(async () => {
      vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [created] });
      return created;
    });
    vi.mocked(api.getAgentTask).mockResolvedValue(created);
    const onNavigate = vi.fn();
    render(<AgentsWorkspace onNavigate={onNavigate} />);
    agentSection("Agents");
    expect(await screen.findByText("No agents yet. Choose New agent to start.")).toBeVisible();
    agentSection("New");
    expect(screen.getByRole("button", { name: "Start agent" })).toBeDisabled();
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "  Compare public documentation  " } });
    fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    expect(await screen.findByRole("heading", { name: created.objective })).toBeVisible();
    expect(create).toHaveBeenCalledWith(created.objective, expect.any(String));
    expect(onNavigate).toHaveBeenCalledWith({ page: "agents", id: created.id }, "replace");
    expect(within(screen.getByRole("navigation", { name: "Agent sections" })).getByRole("button", { name: "Agents" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("heading", { name: "Plan and progress" })).toBeVisible();
    expect(screen.getByText("Work", { selector: "strong" })).toBeVisible();
    expect(screen.queryByRole("button", { name: "Schedule" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Delete task" })).not.toBeInTheDocument();
    agentSection("New");
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("");
  });

  it("keeps the same creation identity when retrying after a lost response", async () => {
    const create = vi.spyOn(api, "createAgentTask")
      .mockRejectedValueOnce(new TypeError("The connection was lost."))
      .mockImplementationOnce(async () => {
        vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [task()] });
        return task();
      });
    render(<AgentsWorkspace />);
    agentSection("New");
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Compare public documentation" } });
    fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("The connection was lost.");
    fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
    await screen.findByRole("heading", { name: "Compare public documentation" });
    expect(create.mock.calls[0][1]).toBe(create.mock.calls[1][1]);
  });

  it("opens the direction editor from the header and keeps the draft when closed without acting", async () => {
    const saved = task({ status: "paused" });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const action = vi.spyOn(api, "actOnAgentTask");
    render(<AgentsWorkspace />);
    const toolbar = within(await screen.findByRole("group", { name: "Agent controls" }));
    const button = toolbar.getByRole("button", { name: "Change direction", expanded: false });
    const workflow = screen.getByRole("region", { name: "Agent progress and result" });
    expect(screen.queryByRole("form", { name: "Change direction" })).toBeNull();
    workflow.scrollTop = 400;
    fireEvent.click(button);
    expect(workflow.scrollTop).toBe(0);
    expect(button).toHaveAttribute("aria-expanded", "true");
    const editor = within(workflow).getByRole("form", { name: "Change direction" });
    expect(document.getElementById(button.getAttribute("aria-controls")!)).toContainElement(editor);
    expect(editor.closest("details")).toBeNull();
    const field = within(editor).getByRole("textbox", { name: "New instructions" });
    expect(field).toHaveFocus();
    fireEvent.change(field, { target: { value: "Include the totals." } });
    fireEvent.keyDown(field, { key: "Escape" });
    expect(button).toHaveFocus();
    expect(button).toHaveAttribute("aria-expanded", "false");
    expect(editor).not.toBeVisible();
    fireEvent.click(button);
    expect(field).toHaveFocus();
    expect(field).toHaveValue("Include the totals.");
    fireEvent.click(within(editor).getByRole("button", { name: "Close" }));
    expect(button).toHaveFocus();
    expect(editor).not.toBeVisible();
    expect(action).not.toHaveBeenCalled();
  });

  it("redirects the same waiting agent, keeping the prompt and ordering saved directions", async () => {
    const saved = waitingTask({ directions: [{ instruction: "Include both regions.", created_at: project.created_at }] });
    const instruction = "Use the latest quarter.";
    const updated = task({ revision: 7, status: "queued", directions: [
      ...saved.directions!, { instruction, created_at: "2026-12-22T15:00:00Z" },
    ] });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const action = vi.spyOn(api, "actOnAgentTask").mockResolvedValue(updated);
    const answer = vi.spyOn(api, "answerAgentInput");
    render(<AgentsWorkspace />);
    fireEvent.click(await screen.findByRole("button", { name: "Change direction" }));
    expect(screen.getByRole("button", { name: "Answer and continue" })).toBeVisible();
    const input = screen.getByLabelText("New instructions");
    const save = screen.getByRole("button", { name: "Save and resume" });
    expect(save).toBeDisabled();
    fireEvent.change(input, { target: { value: "é".repeat(2001) } });
    expect(save).toBeDisabled();
    fireEvent.submit(screen.getByRole("form", { name: "Change direction" }));
    expect(action).not.toHaveBeenCalled();
    fireEvent.change(input, { target: { value: `  ${instruction}  ` } });
    fireEvent.click(save);
    expect(await screen.findByText(/Direction saved/)).toBeVisible();
    expect(action).toHaveBeenCalledExactlyOnceWith(saved.id, { action: "redirect", instruction }, saved.revision);
    expect(answer).not.toHaveBeenCalled();
    expect(screen.queryByText("Change direction")).toBeNull();
    expect(screen.queryByRole("button", { name: "Answer and continue" })).toBeNull();
    fireEvent.click(screen.getByText("Original prompt"));
    expect(screen.getByText(saved.objective, { selector: "p" })).toBeVisible();
    const history = screen.getByText("Directions (2)");
    fireEvent.click(history);
    expect(within(history.parentElement!).getAllByRole("listitem").map((item) => item.querySelector("p")?.textContent))
      .toEqual(["Include both regions.", instruction]);
  });

  it("preserves the direction draft after a conflict but requires an explicit retry on the new revision", async () => {
    const paused = task({ status: "paused" });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [paused] });
    vi.mocked(api.getAgentTask).mockResolvedValue(paused);
    const action = vi.spyOn(api, "actOnAgentTask").mockRejectedValueOnce(new api.ApiError(409, "Stale"))
      .mockResolvedValueOnce(task({ revision: 5 }));
    render(<AgentsWorkspace />);
    fireEvent.click(await screen.findByRole("button", { name: "Change direction" }));
    const input = screen.getByLabelText("New instructions");
    const save = screen.getByRole("button", { name: "Save and resume" });
    fireEvent.change(input, { target: { value: "Use the new figures" } });
    vi.mocked(api.getAgentTask).mockResolvedValue({ ...paused, revision: 4 });
    fireEvent.click(save);
    const latest = await screen.findByRole("button", { name: "Use with latest revision" });
    expect(input).toHaveValue("Use the new figures");
    expect(save).toBeDisabled();
    fireEvent.click(latest);
    expect(action).toHaveBeenCalledOnce();
    fireEvent.click(save);
    await waitFor(() => expect(action).toHaveBeenLastCalledWith(paused.id, { action: "redirect", instruction: "Use the new figures" }, 4));
  });

  it("marks approval in list summaries before details load and hides Resume", async () => {
    const summary = task({ status: "paused", revision: 20, approval_pending: true, summary: true });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [summary] });
    vi.mocked(api.getAgentTask).mockImplementation(() => new Promise(() => {}));
    render(<AgentsWorkspace />);
    expect(await screen.findByText("Loading ZIP approval…")).toBeVisible();
    expect(screen.getAllByText("Needs approval")).toHaveLength(2);
    expect(screen.queryByRole("button", { name: "Resume" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Approve and save" })).toBeNull();
  });

  it.each(["approve", "decline"] as const)("scopes the ZIP inspection and %s decision to this exact request", async (decision) => {
    const saved = approvalTask();
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const action = vi.spyOn(api, "actOnAgentTask").mockResolvedValue(approvalTask({
      revision: 21, status: decision === "approve" ? "queued" : "cancelled", approval_pending: undefined,
      release_approval: { ...pendingApproval, status: decision === "approve" ? "approved" : "declined" },
    }));
    const download = vi.spyOn(downloads, "downloadAgentWorkspace").mockResolvedValue(undefined);
    render(<AgentsWorkspace />);
    const panel = within(await screen.findByRole("region", { name: "Publish tested ZIP?" }));
    expect(panel.getByText("app.zip")).toBeVisible();
    expect(panel.getByText(/Revision 7/)).toBeVisible();
    expect(screen.queryByRole("button", { name: "Resume" })).toBeNull();
    expect(screen.getByRole("button", { name: "Change direction", expanded: false })).toBeEnabled();
    fireEvent.click(panel.getByRole("button", { name: "Inspect ZIP" }));
    expect(download).toHaveBeenCalledExactlyOnceWith(saved.id, saved.revision, expect.any(AbortSignal), pendingApproval);
    const button = panel.getByRole("button", { name: decision === "approve" ? "Approve and save" : "Decline" });
    await waitFor(() => expect(button).toBeEnabled());
    expect(action).not.toHaveBeenCalled();
    fireEvent.click(button);
    const history = await screen.findByText(decision === "approve" ? /^ZIP approved/ : /^ZIP declined/, { selector: "p" });
    expect(history).toHaveTextContent("app.zip · Revision 7");
    expect(action).toHaveBeenCalledExactlyOnceWith(saved.id, { action: decision, approval_id: pendingApproval.id }, saved.revision);
    expect(screen.queryByRole("button", { name: "Approve and save" })).toBeNull();
  });

  it("enables publication only with complete independent evidence on the approval revision", async () => {
    const independent: api.AgentAcceptanceResult = { ...pythonTests, preset: "python-acceptance", tests_run: 2,
      skipped: 0, output: "Reviewer passed" };
    const saved = approvalTask({ independent_acceptance: true });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [task({ revision: 20, summary: true, status: "paused", approval_pending: true })] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    const approve = await screen.findByRole("button", { name: "Approve and save" });
    expect(approve).toBeDisabled();
    expect(screen.getByRole("button", { name: "Decline" })).toBeEnabled();
    expect(screen.getByRole("alert")).toHaveTextContent("All three checks must pass");
    for (const [patch, label] of [
      [{ tests_run: 1 }, "Insufficient checks"], [{ skipped: 1 }, "Passed with skips"], [{ current: false }, "Out of date"],
      [{ status: "failed", failures: 1, exit_code: 1 }, "Failed"], [{ revision: 8 }, "Revision 8 · 2 tests"],
      [{}, "Revision 7 · 2 tests"],
    ] as const) {
      vi.mocked(api.getAgentTask).mockResolvedValue({ ...saved, independent_result: { ...independent, ...patch } });
      fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
      const card = await screen.findByRole("group", { name: "Independent checks" });
      await waitFor(() => expect(within(card).getByText(label)).toBeVisible());
      if (Object.keys(patch).length) {
        expect(approve).toBeDisabled();
        expect(screen.queryByRole("region", { name: "Publish tested ZIP?" })).toBeNull();
      }
    }
    expect(approve).toBeEnabled();
    expect(screen.getByRole("button", { name: "Inspect ZIP" })).toBeEnabled();
    expect(screen.getByRole("region", { name: "Publish tested ZIP?" })).toBeVisible();
  });

  it("blocks publication when the inspected workspace changed even without a new task revision", async () => {
    const saved = approvalTask();
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const action = vi.spyOn(api, "actOnAgentTask");
    vi.spyOn(downloads, "downloadAgentWorkspace").mockRejectedValue(new api.ApiError(409, "Changed"));
    render(<AgentsWorkspace />);
    const inspect = await screen.findByRole("button", { name: "Inspect ZIP" });
    const approve = screen.getByRole("button", { name: "Approve and save" });
    fireEvent.click(inspect);
    expect(await screen.findByRole("alert")).toHaveTextContent(/out of date/);
    expect(inspect).toBeDisabled();
    expect(approve).toBeDisabled();
    expect(action).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Decline" })).toBeEnabled();
  });

  it("does not enable stale approval when reopening an agent", async () => {
    const saved = approvalTask({ release_approval: { ...pendingApproval, current: false } });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    expect(await screen.findByRole("button", { name: "Approve and save" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Inspect ZIP" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Decline" })).toBeEnabled();
  });

  it("refreshes on an approval conflict without approving a new release automatically", async () => {
    const saved = approvalTask();
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const action = vi.spyOn(api, "actOnAgentTask").mockRejectedValueOnce(new api.ApiError(409, "Changed"))
      .mockResolvedValueOnce(task({ revision: 24, status: "queued" }));
    render(<AgentsWorkspace />);
    const approve = await screen.findByRole("button", { name: "Approve and save" });
    vi.mocked(api.getAgentTask).mockResolvedValue(approvalTask({
      revision: 23, release_approval: { ...pendingApproval, id: "approval-4", revision: 8 },
    }));
    fireEvent.click(approve);
    expect(await screen.findByText(/This agent changed while you were acting/)).toBeVisible();
    expect(action).toHaveBeenCalledExactlyOnceWith(saved.id, { action: "approve", approval_id: pendingApproval.id }, 20);
    expect(screen.getByText(/Revision 8/)).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Approve and save" }));
    await waitFor(() => expect(action).toHaveBeenLastCalledWith(saved.id, { action: "approve", approval_id: "approval-4" }, 23));
  });

  it("shows status and actions in the title bar and uses saved revisions to control the agent", async () => {
    let current = task();
    vi.mocked(api.listAgentTasks).mockImplementation(async () => ({ items: [current] }));
    vi.mocked(api.getAgentTask).mockImplementation(async () => current);
    const action = vi.spyOn(api, "actOnAgentTask").mockImplementation(async (_id, value) => {
      current = { ...current, revision: current.revision + 1, status: value === "pause" ? "paused" : value === "resume" ? "queued" : "cancelled" };
      return current;
    });
    render(<AgentsWorkspace />);
    agentSection("Agents");
    const sidebar = within(screen.getByRole("complementary", { name: "Agents" }));
    const detail = within(screen.getByRole("region", { name: "Selected agent" }));
    expect(sidebar.queryByRole("textbox", { name: "Task objective" })).not.toBeInTheDocument();
    const toolbar = within((await detail.findByRole("group", { name: "Agent controls" })).parentElement!);
    const title = toolbar.getByRole("heading", { name: current.objective });
    expect(title).toBeVisible();
    expect(sidebar.queryByRole("group", { name: "Agent controls" })).not.toBeInTheDocument();
    fireEvent.click(toolbar.getByRole("button", { name: "Pause" }));
    expect(await within(title.parentElement!).findByText("Paused", { exact: true })).toBeVisible();
    expect(toolbar.getByRole("status")).toHaveTextContent("Completed steps are saved.");
    fireEvent.click(toolbar.getByRole("button", { name: "Resume" }));
    expect(await toolbar.findByText("Queued", { exact: true })).toBeVisible();
    expect(toolbar.getByRole("status")).toHaveTextContent("Agent resumed.");
    fireEvent.click(toolbar.getByRole("button", { name: "Cancel" }));
    expect(await toolbar.findByRole("button", { name: "Run again" })).toBeEnabled();
    expect(toolbar.getByRole("status")).toHaveTextContent("Cancelled.");
    expect(toolbar.getByRole("button", { name: "Delete task" })).toBeVisible();
    expect(action.mock.calls).toEqual([
      ["agt_first", "pause", 2], ["agt_first", "resume", 3], ["agt_first", "cancel", 4],
    ]);
  });

  it("opens a selected saved agent at the top of the workflow without moving sidebar focus", async () => {
    const first = task();
    const second = task({ id: "agt_second", objective: "A different research report" });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [first, second] });
    vi.mocked(api.getAgentTask).mockImplementation(async (id) => id === first.id ? first : second);
    render(<AgentsWorkspace />);
    agentSection("Agents");
    await screen.findByRole("heading", { name: first.objective });
    const workflow = screen.getByRole("region", { name: "Agent progress and result" });
    workflow.scrollTop = 800;
    const savedTask = screen.getByRole("button", { name: `Open agent: ${second.objective}` });
    savedTask.focus();
    fireEvent.click(savedTask);
    const title = await screen.findByRole("heading", { name: second.objective });
    expect(title).toBeVisible();
    expect(workflow).not.toContainElement(title);
    await waitFor(() => expect(workflow.scrollTop).toBe(0));
    expect(savedTask).toHaveFocus();
    expect(within(workflow).queryByRole("textbox", { name: "Task objective" })).not.toBeInTheDocument();
  });

  it("keeps mobile navigation in a focus-trapped drawer and shows actions in the selected workflow", async () => {
    vi.stubGlobal("matchMedia", vi.fn(() => ({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() })));
    const saved = task();
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    render(<AgentsWorkspace />);
    await screen.findByRole("heading", { name: saved.objective });
    const toggle = screen.getByRole("button", { name: "Agent controls" });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("dialog", { name: "Agents" })).not.toBeInTheDocument();
    fireEvent.click(toggle);
    const drawer = screen.getByRole("dialog", { name: "Agents" });
    const close = within(drawer).getByRole("button", { name: "Close agent controls" });
    expect(drawer).toHaveAttribute("aria-modal", "true");
    expect(screen.getByRole("region", { name: "Selected agent" })).toHaveAttribute("inert");
    expect(close).toHaveFocus();
    agentSection("Agents");
    expect(screen.getByRole("dialog", { name: "Agents" })).toBe(drawer);
    expect(within(drawer).getByRole("button", { name: `Open agent: ${saved.objective}` })).toBeVisible();
    const firstControl = close;
    const lastControl = within(drawer).getByText("Updates", { selector: "summary" });
    firstControl.focus(); fireEvent.keyDown(firstControl, { key: "Tab", shiftKey: true });
    expect(lastControl).toHaveFocus();
    fireEvent.keyDown(lastControl, { key: "Tab" });
    expect(firstControl).toHaveFocus();
    fireEvent.keyDown(close, { key: "Escape" });
    await waitFor(() => expect(toggle).toHaveFocus());
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(toggle);
    fireEvent.click(within(screen.getByRole("dialog", { name: "Agents" })).getByRole("button", { name: `Open agent: ${saved.objective}` }));
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    const workflow = screen.getByRole("region", { name: "Selected agent" });
    await waitFor(() => expect(workflow).toHaveFocus());
    expect(workflow).not.toHaveAttribute("inert");
    expect(within(workflow).getByRole("button", { name: "Pause" })).toBeVisible();
  });

  it("closes mobile navigation for New agent and keeps a failed creation visible in its main form", async () => {
    vi.stubGlobal("matchMedia", vi.fn(() => ({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() })));
    vi.spyOn(api, "createAgentTask").mockRejectedValue(new Error("No local worker is available."));
    render(<AgentsWorkspace />);
    fireEvent.click(screen.getByRole("button", { name: "Agent controls" }));
    agentSection("New");
    const composer = screen.getByRole("region", { name: "New agent" });
    expect(screen.queryByRole("dialog", { name: "Agents" })).not.toBeInTheDocument();
    const objective = within(composer).getByRole("textbox", { name: "Task objective" });
    await waitFor(() => expect(objective).toHaveFocus());
    fireEvent.change(objective, { target: { value: "Research public sources" } });
    fireEvent.click(within(composer).getByRole("button", { name: "Start agent" }));
    expect(await within(composer).findByRole("alert")).toHaveTextContent("No local worker is available.");
    expect(objective).toHaveValue("Research public sources");
    expect(screen.queryByRole("dialog", { name: "Agents" })).not.toBeInTheDocument();
  });

  it("opens a Project-prefilled main draft on mobile and closes the history drawer before focusing it", async () => {
    vi.stubGlobal("matchMedia", vi.fn(() => ({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() })));
    const create = vi.spyOn(api, "createAgentTask");
    const { rerender } = render(<AgentsWorkspace />);
    fireEvent.click(screen.getByRole("button", { name: "Agent controls" }));
    expect(screen.getByRole("dialog", { name: "Agents" })).toBeVisible();
    rerender(<AgentsWorkspace composerProjectRequest={{ project, serial: 1 }} />);
    const composer = await screen.findByRole("region", { name: "New agent" });
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Agents" })).not.toBeInTheDocument());
    expect(within(composer).getByRole("combobox", { name: "Project" })).toHaveValue(project.id);
    await waitFor(() => expect(within(composer).getByRole("textbox", { name: "Task objective" })).toHaveFocus());
    expect(create).not.toHaveBeenCalled();
  });

  it("keeps mobile history and Watch navigation available while New agent focuses its retained main draft", async () => {
    vi.stubGlobal("matchMedia", vi.fn(() => ({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() })));
    vi.spyOn(api, "listWatches").mockResolvedValue({ items: [] });
    render(<AgentsWorkspace />);
    fireEvent.click(screen.getByRole("button", { name: "Agent controls" }));
    agentSection("New");
    expect(screen.queryByRole("dialog", { name: "Agents" })).not.toBeInTheDocument();
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "My compact-screen draft" } });
    agentSection("Watches");
    const watchDrawer = await screen.findByRole("dialog", { name: "Saved watches" });
    expect(watchDrawer).toHaveAttribute("aria-modal", "true");
    await waitFor(() => expect(watchDrawer).toContainElement(document.activeElement as HTMLElement));
    agentSection("Agents");
    const taskDrawer = screen.getByRole("dialog", { name: "Agents" });
    expect(taskDrawer).toHaveAttribute("aria-modal", "true");
    expect(within(taskDrawer).getByRole("group", { name: "Filter agents" })).toBeVisible();
    agentSection("New");
    expect(screen.queryByRole("dialog", { name: "Agents" })).not.toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("My compact-screen draft");
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveFocus());
  });

  it("does not close Chat navigation when hidden Agents crosses its sidebar breakpoint", () => {
    let resize: ((event: MediaQueryListEvent) => void) | undefined;
    vi.stubGlobal("matchMedia", vi.fn(() => ({
      matches: true,
      addEventListener: (_name: string, listener: (event: MediaQueryListEvent) => void) => { resize = listener; },
      removeEventListener: vi.fn(),
    })));
    const navigationChanged = vi.fn();
    render(<AgentsWorkspace visible={false} navigationOpen onNavigationOpenChange={navigationChanged} />);
    act(() => resize?.({ matches: false } as MediaQueryListEvent));
    expect(navigationChanged).not.toHaveBeenCalled();
  });

  it("restores focus to Agents when its mobile toggle disappears at desktop width", async () => {
    let resize!: (event: MediaQueryListEvent) => void;
    vi.stubGlobal("matchMedia", vi.fn(() => ({
      matches: true,
      addEventListener: (_name: string, listener: (event: MediaQueryListEvent) => void) => { resize = listener; },
      removeEventListener: vi.fn(),
    })));
    render(<AgentsWorkspace />);
    fireEvent.click(screen.getByRole("button", { name: "Agent controls" }));
    agentSection("Agents");
    fireEvent.keyDown(screen.getByRole("button", { name: "Close agent controls" }), { key: "Escape" });
    await waitFor(() => expect(screen.getByRole("button", { name: "Agent controls" })).toHaveFocus());
    act(() => resize({ matches: false } as MediaQueryListEvent));
    await waitFor(() => expect(screen.getByRole("button", { name: "Agents" })).toHaveFocus());
    expect(screen.queryByRole("textbox", { name: "Task objective" })).not.toBeInTheDocument();
  });

  it("reloads a revision conflict without repeating the user's action", async () => {
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [task()] });
    const action = vi.spyOn(api, "actOnAgentTask").mockRejectedValue(new api.ApiError(409, "Revision changed"));
    render(<AgentsWorkspace />);
    agentSection("Agents");
    const pause = await screen.findByRole("button", { name: "Pause" });
    await waitFor(() => expect(api.getAgentTask).toHaveBeenCalled());
    vi.mocked(api.getAgentTask).mockResolvedValue(task({ status: "completed", revision: 5, result: "Reviewed report." }));
    fireEvent.click(pause);
    expect(await screen.findByText(/This agent changed while you were acting/u)).toBeVisible();
    expect(screen.getByRole("button", { name: "Run again" })).toBeEnabled();
    expect(screen.getByText("Reviewed report.")).toBeVisible();
    expect(action).toHaveBeenCalledOnce();
  });

  it.each(["failed", "completed", "cancelled"] as const)("runs the same %s agent again with its saved plan", async (status) => {
    const steps = task().steps.map((step) => status === "completed"
      ? { ...step, status: "completed" as const, result: step.result || `Saved ${step.id}.` }
      : step.id === "plan" ? step : { ...step, status: "pending" as const });
    const original = task({
      status, revision: 7, result: status === "completed" ? "Original report." : "",
      error: status === "failed" ? "Research stopped." : "", steps, outputs: [savedOutput],
    });
    let current = original;
    vi.mocked(api.listAgentTasks).mockImplementation(async () => ({ items: [current] }));
    vi.mocked(api.getAgentTask).mockImplementation(async () => current);
    const create = vi.spyOn(api, "createAgentTask");
    const action = vi.spyOn(api, "actOnAgentTask").mockImplementation(async () => {
      current = {
        ...original, status: "queued", revision: 8, result: "", error: "",
        steps: original.steps.map((step) => step.id === "plan" ? step : { ...step, status: "pending", result: "" }),
      };
      return current;
    });
    render(<AgentsWorkspace />);
    agentSection("Agents");
    await screen.findByRole("button", { name: "Run again" });
    fireEvent.click(screen.getByRole("button", { name: "Finished" }));
    agentSection("New");
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Keep this next task draft" } });
    fireEvent.click(screen.getByRole("button", { name: `Open agent: ${original.objective}` }));
    fireEvent.click(screen.getByRole("button", { name: "Run again" }));
    expect(await screen.findByRole("button", { name: "Pause" })).toBeEnabled();
    expect(action).toHaveBeenCalledExactlyOnceWith(original.id, "rerun", 7);
    expect(create).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: /^All$/u })).toHaveAttribute("aria-pressed", "true");
    const cards = screen.getAllByRole("button", { name: `Open agent: ${original.objective}` });
    expect(cards).toHaveLength(1);
    expect(cards[0]).toHaveAttribute("aria-pressed", "true");
    expect(cards[0]).toHaveTextContent("Queued");
    expect(screen.getByRole("heading", { name: original.objective })).toBeVisible();
    expect(screen.getAllByRole("button", { name: "Download task-checklist.md" })).toHaveLength(1);
    fireEvent.click(screen.getByLabelText("View saved plan"));
    expect(screen.getByText(original.steps[0].result)).toBeVisible();
    expect(screen.queryByText("Original report.")).not.toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    agentSection("New");
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("Keep this next task draft");
  });

  it("reloads a rerun conflict on the same agent without creating or retrying a task", async () => {
    let current = task({ status: "failed", revision: 7, error: "Research stopped." });
    vi.mocked(api.listAgentTasks).mockImplementation(async () => ({ items: [current] }));
    vi.mocked(api.getAgentTask).mockImplementation(async () => current);
    const create = vi.spyOn(api, "createAgentTask");
    const action = vi.spyOn(api, "actOnAgentTask").mockImplementation(async () => {
      current = { ...current, status: "running", revision: 8, error: "" };
      throw new api.ApiError(409, "Revision changed");
    });
    render(<AgentsWorkspace />);
    agentSection("Agents");
    fireEvent.click(await screen.findByRole("button", { name: "Run again" }));
    expect(await screen.findByText(/This agent changed while you were acting/u)).toBeVisible();
    expect(screen.getByRole("button", { name: "Pause" })).toBeEnabled();
    expect(action).toHaveBeenCalledExactlyOnceWith(current.id, "rerun", 7);
    expect(create).not.toHaveBeenCalled();
    expect(screen.getAllByRole("button", { name: `Open agent: ${current.objective}` })).toHaveLength(1);
    expect(screen.getByRole("button", { name: `Open agent: ${current.objective}` })).toHaveAttribute("aria-pressed", "true");
  });

  it("confirms terminal task deletion and prevents stale listings from restoring it", async () => {
    const saved = task({ status: "completed", revision: 8, result: "Saved report." });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const remove = vi.spyOn(api, "deleteAgentTask").mockResolvedValue();
    const onNavigate = vi.fn();
    render(<AgentsWorkspace onNavigate={onNavigate} />);
    agentSection("Agents");
    const deleteButton = await screen.findByRole("button", { name: "Delete task" });
    expect(deleteButton).toHaveClass("danger-button");
    expect(deleteButton).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(deleteButton);
    expect(remove).not.toHaveBeenCalled();
    const confirmButton = screen.getByRole("button", { name: "Confirm delete task" });
    expect(confirmButton).toBe(deleteButton);
    expect(confirmButton).toHaveTextContent("✓");
    expect(confirmButton).toHaveClass("danger-button", "confirming-delete");
    expect(confirmButton).toHaveAttribute("aria-pressed", "true");
    expect(screen.queryByRole("group", { name: "Confirm task deletion" })).not.toBeInTheDocument();
    fireEvent.click(confirmButton);
    expect(await screen.findByText("No agents yet. Choose New agent to start.")).toBeVisible();
    expect(remove).toHaveBeenCalledWith(saved.id, 8);
    expect(onNavigate).toHaveBeenCalledWith({ page: "agents" }, "replace");
    expect(screen.queryByRole("heading", { name: saved.objective })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Refresh agents" })).toBeEnabled());
    expect(screen.queryByRole("button", { name: `Open agent: ${saved.objective}` })).not.toBeInTheDocument();
  });

  it.each(["blur", "Escape"])("cancels the delete checkmark on %s", async (event) => {
    const saved = task({ status: "completed" });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const remove = vi.spyOn(api, "deleteAgentTask").mockResolvedValue();
    render(<AgentsWorkspace />);
    const deleteButton = await screen.findByRole("button", { name: "Delete task" });
    fireEvent.click(deleteButton);
    expect(deleteButton).toHaveTextContent("✓");
    if (event === "blur") fireEvent.blur(deleteButton);
    else fireEvent.keyDown(deleteButton, { key: "Escape" });
    expect(screen.getByRole("button", { name: "Delete task" })).toBe(deleteButton);
    expect(deleteButton).toHaveAttribute("aria-pressed", "false");
    expect(remove).not.toHaveBeenCalled();
    fireEvent.click(deleteButton);
    expect(remove).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Confirm delete task" })).toHaveTextContent("✓");
  });

  it("requires a fresh delete confirmation when switching saved agents", async () => {
    const first = task({ status: "completed" });
    const second = task({ id: "agt_second", objective: "Another saved task", status: "completed" });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [first, second] });
    vi.mocked(api.getAgentTask).mockImplementation(async (id) => id === first.id ? first : second);
    const remove = vi.spyOn(api, "deleteAgentTask").mockResolvedValue();
    render(<AgentsWorkspace />);
    agentSection("Agents");
    fireEvent.click(await screen.findByRole("button", { name: "Delete task" }));
    expect(screen.getByRole("button", { name: "Confirm delete task" })).toHaveTextContent("✓");
    fireEvent.click(screen.getByRole("button", { name: `Open agent: ${second.objective}` }));
    expect(screen.getByRole("button", { name: "Delete task" })).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(screen.getByRole("button", { name: `Open agent: ${first.objective}` }));
    expect(screen.getByRole("button", { name: "Delete task" })).toHaveAttribute("aria-pressed", "false");
    expect(remove).not.toHaveBeenCalled();
  });

  it("clears a pending delete confirmation when leaving the Agents workspace", async () => {
    const saved = task({ status: "completed" });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const { rerender } = render(<AgentsWorkspace />);
    fireEvent.click(await screen.findByRole("button", { name: "Delete task" }));
    expect(screen.getByRole("button", { name: "Confirm delete task" })).toHaveTextContent("✓");
    rerender(<AgentsWorkspace visible={false} />);
    rerender(<AgentsWorkspace visible />);
    expect(screen.getByRole("button", { name: "Delete task" })).toHaveAttribute("aria-pressed", "false");
  });

  it("requires a fresh confirmation if a refreshed task revision changes", async () => {
    let saved = task({ status: "completed" });
    vi.mocked(api.listAgentTasks).mockImplementation(async () => ({ items: [saved] }));
    vi.mocked(api.getAgentTask).mockImplementation(async () => saved);
    const remove = vi.spyOn(api, "deleteAgentTask").mockResolvedValue();
    render(<AgentsWorkspace />);
    agentSection("Agents");
    fireEvent.click(await screen.findByRole("button", { name: "Delete task" }));
    saved = { ...saved, revision: saved.revision + 1 };
    await waitFor(() => expect(screen.getByRole("button", { name: "Refresh agents" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    await screen.findByRole("button", { name: "Delete task" });
    expect(screen.queryByRole("button", { name: "Confirm delete task" })).not.toBeInTheDocument();
    expect(remove).not.toHaveBeenCalled();
  });

  it("reloads a deletion conflict and requires a fresh confirmation", async () => {
    const saved = task({ status: "completed" });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    const remove = vi.spyOn(api, "deleteAgentTask").mockRejectedValue(new api.ApiError(409, "Revision changed"));
    render(<AgentsWorkspace />);
    fireEvent.click(await screen.findByRole("button", { name: "Delete task" }));
    vi.mocked(api.getAgentTask).mockResolvedValue({ ...saved, revision: 6 });
    fireEvent.click(screen.getByRole("button", { name: "Confirm delete task" }));
    await screen.findByText(/This agent changed while you were acting/u);
    expect(remove).toHaveBeenCalledOnce();
    expect(screen.queryByRole("button", { name: "Confirm delete task" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Delete task" })).toBeEnabled();
  });

  it("retains selection and newer revisions when an older refresh completes", async () => {
    const first = task();
    const second = task({ id: "agt_second", objective: "Check release documentation", revision: 3 });
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [first, second] });
    vi.mocked(api.getAgentTask).mockImplementation(async (id) => id === first.id ? first : second);
    vi.spyOn(api, "actOnAgentTask").mockResolvedValue({ ...second, status: "paused", revision: 4 });
    render(<AgentsWorkspace />);
    agentSection("Agents");
    fireEvent.click(await screen.findByRole("button", { name: `Open agent: ${second.objective}` }));
    await screen.findByRole("heading", { name: second.objective });
    let finishRefresh!: (value: { items: AgentTask[] }) => void;
    vi.mocked(api.listAgentTasks).mockImplementationOnce(() => new Promise((resolve) => { finishRefresh = resolve; }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Refresh agents" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    fireEvent.click(screen.getByRole("button", { name: "Pause" }));
    await screen.findByRole("button", { name: "Resume" });
    await act(async () => { finishRefresh({ items: [first, second] }); });
    expect(screen.getByRole("heading", { name: second.objective })).toBeVisible();
    expect(screen.getByRole("button", { name: "Resume" })).toBeEnabled();
  });

  it("removes a task deleted in another session when the full catalog refreshes", async () => {
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [task()] });
    const count = vi.fn();
    render(<AgentsWorkspace onActiveCountChange={count} />);
    agentSection("Agents");
    await screen.findByRole("heading", { name: task().objective });
    await waitFor(() => expect(screen.getByRole("button", { name: "Refresh agents" })).toBeEnabled());
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [] });
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    expect(await screen.findByText("No agents yet. Choose New agent to start.")).toBeVisible();
    expect(screen.queryByRole("heading", { name: task().objective })).not.toBeInTheDocument();
    expect(count).toHaveBeenLastCalledWith(0);
  });

  it.each([false, true])("keeps Refresh steady during a delayed poll and usable for manual refresh (compact %s)", async (compact) => {
    vi.useFakeTimers();
    vi.stubGlobal("matchMedia", vi.fn(() => ({ matches: compact, addEventListener: vi.fn(), removeEventListener: vi.fn() })));
    const saved = task();
    const list = vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    render(<AgentsWorkspace />);
    await act(async () => { await Promise.resolve(); });
    if (compact) fireEvent.click(screen.getByRole("button", { name: "Agent controls" }));
    const refresh = screen.getByRole("button", { name: "Refresh agents" });
    const before = list.mock.calls.length;
    let finish!: () => void;
    list.mockImplementation(() => new Promise((resolve) => { finish = () => resolve({ items: [saved] }); }));
    await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(list).toHaveBeenCalledTimes(before + 1);
    expect(refresh).toHaveTextContent(/^Refresh$/);
    expect(refresh).toBeEnabled();
    const poll = list.mock.calls.at(-1)?.[0];
    fireEvent.click(refresh);
    expect(list).toHaveBeenCalledTimes(before + 2);
    expect(poll?.aborted).toBe(true);
    expect(refresh).toHaveTextContent(/^Refresh$/);
    expect(refresh).toBeDisabled();
    await act(async () => finish());
    expect(refresh).toBeEnabled();
  });

  it("polls active tasks, reports the active count, and stops polling on unmount", async () => {
    vi.useFakeTimers();
    let current = task();
    vi.mocked(api.listAgentTasks).mockImplementation(async () => ({ items: [{ ...current, summary: true, result: "", steps: current.steps.map((step) => ({ ...step, result: "" })) }] }));
    vi.mocked(api.getAgentTask).mockImplementation(async () => current);
    const count = vi.fn();
    const { unmount } = render(<AgentsWorkspace onActiveCountChange={count} />);
    await act(async () => { await Promise.resolve(); });
    expect(count).toHaveBeenLastCalledWith(1);
    current = { ...current, status: "completed", revision: 4, result: "The completed report." };
    await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(screen.getByText("The completed report.")).toBeVisible();
    expect(count).toHaveBeenLastCalledWith(0);
    unmount();
    const calls = vi.mocked(api.listAgentTasks).mock.calls.length;
    await act(async () => { await vi.advanceTimersByTimeAsync(6000); });
    expect(api.listAgentTasks).toHaveBeenCalledTimes(calls);
  });

  it("keeps a running agent visible when a focus refresh loses its connection and recovers on poll", async () => {
    vi.useFakeTimers();
    let current = task();
    const list = vi.mocked(api.listAgentTasks).mockImplementation(async () => ({ items: [current] }));
    vi.mocked(api.getAgentTask).mockImplementation(async () => current);
    render(<AgentsWorkspace />);
    await act(async () => { await Promise.resolve(); });
    expect(screen.getByRole("heading", { name: current.objective })).toBeVisible();
    list.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    await act(async () => { window.dispatchEvent(new Event("focus")); });
    expect(screen.getByText("Showing saved agents. Retrying refresh…")).toBeVisible();
    expect(screen.queryByText("Could not refresh agents. Failed to fetch")).not.toBeInTheDocument();
    expect(screen.getByRole("heading", { name: current.objective })).toBeVisible();

    current = { ...current, status: "completed", revision: 4, result: "The agent finished while reconnecting." };
    await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(screen.getByText("The agent finished while reconnecting.")).toBeVisible();
    expect(screen.queryByText("Showing saved agents. Retrying refresh…")).not.toBeInTheDocument();
  });

  it("hydrates summary records from detail and preserves saved bodies during a refresh", async () => {
    const full = task({ status: "completed", result: "The saved detailed report." });
    const summary = { ...full, summary: true, result: "", steps: full.steps.map((step) => ({ ...step, result: "" })) };
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [summary] });
    vi.mocked(api.getAgentTask).mockResolvedValue(full);
    render(<AgentsWorkspace />);
    agentSection("Agents");
    expect(await screen.findByText("The saved detailed report.")).toBeVisible();
    fireEvent.click(screen.getByLabelText("View saved plan"));
    expect(screen.getByText("Compare the official sources.")).toBeVisible();
    vi.mocked(api.getAgentTask).mockImplementation(() => new Promise(() => {}));
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Refresh agents" })).toBeEnabled());
    expect(screen.getByText("The saved detailed report.")).toBeVisible();
    expect(screen.getByText("Compare the official sources.")).toBeVisible();
  });

  it("recovers from a failed list refresh and renders report Markdown safely", async () => {
    vi.mocked(api.listAgentTasks).mockRejectedValueOnce(new Error("Temporarily unavailable"));
    const saved = task({ status: "completed", result: "## Findings\n[Source](https://example.com/report)\n<script>alert('unsafe')</script>\n[unsafe](javascript:alert)\n![tracking](https://example.com/tracker.png)" });
    vi.mocked(api.getAgentTask).mockResolvedValue(saved);
    render(<AgentsWorkspace />);
    agentSection("Agents");
    expect(await screen.findByRole("alert")).toHaveTextContent("Temporarily unavailable");
    vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [saved] });
    fireEvent.click(screen.getByRole("button", { name: "Refresh agents" }));
    expect(await screen.findByRole("heading", { name: "Findings" })).toBeVisible();
    expect(screen.getByRole("link", { name: "Source" })).toHaveAttribute("rel", "noopener noreferrer");
    expect(document.querySelector("script")).not.toBeInTheDocument();
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
    expect(screen.getByText("unsafe", { selector: "a" })).not.toHaveAttribute("href", expect.stringContaining("javascript:"));
  });
});


it("discards an old catalog error while starting a new Agent", async () => {
  let rejectOld!: (reason: Error) => void;
  let finish!: (value: AgentTask) => void;
  const created = task({ id: "agt_new", title: "New garden task" });
  vi.mocked(api.listAgentTasks).mockImplementationOnce(() => new Promise((_, reject) => { rejectOld = reject; })).mockResolvedValue({ items: [created] });
  vi.mocked(api.getAgentTask).mockResolvedValue(created);
  vi.spyOn(api, "createAgentTask").mockImplementation(() => new Promise((resolve) => { finish = resolve; }));
  render(<AgentsWorkspace />);
  agentSection("New");
  await waitFor(() => expect(api.listAgentTasks).toHaveBeenCalled());
  fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "New garden task" } });
  fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
  await act(async () => rejectOld(new api.ApiError(409, "Agent task changed. Refresh before trying again.")));
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  await act(async () => finish(created));
  expect(await screen.findByRole("heading", { name: created.title })).toBeVisible();
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
});

it("discards the previous task's late detail conflict during deletion and permits a new task", async () => {
  let rejectOld!: (reason: Error) => void;
  let finishDelete!: () => void;
  const old = task({ id: "agt_old", title: "Old completed task", status: "completed", result: "Old report" });
  const created = task({ id: "agt_new", title: "New task" });
  vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [old] });
  vi.mocked(api.getAgentTask).mockImplementationOnce(() => new Promise((_, reject) => { rejectOld = reject; })).mockResolvedValue(created);
  vi.spyOn(api, "deleteAgentTask").mockImplementation(() => new Promise((resolve) => { finishDelete = resolve; }));
  vi.spyOn(api, "createAgentTask").mockImplementation(async () => { vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [created] }); return created; });
  render(<AgentsWorkspace />);
  expect(await screen.findByRole("heading", { name: old.title })).toBeVisible();
  await waitFor(() => expect(api.getAgentTask).toHaveBeenCalled());
  fireEvent.click(screen.getByRole("button", { name: "Delete task" }));
  fireEvent.click(screen.getByRole("button", { name: "Confirm delete task" }));
  await act(async () => rejectOld(new api.ApiError(409, "Agent task changed. Refresh before trying again.")));
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  vi.mocked(api.listAgentTasks).mockResolvedValue({ items: [] });
  await act(async () => finishDelete());
  agentSection("New");
  fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "New task" } });
  fireEvent.click(screen.getByRole("button", { name: "Start agent" }));
  expect(await screen.findByRole("heading", { name: created.title })).toBeVisible();
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
});
