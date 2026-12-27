import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AgentRecentActivity } from "./AgentRecentActivity";
import * as api from "./api";

const task = { id: "agent-first", status: "running" as api.AgentTaskStatus, revision: 1 };
function event(patch: Partial<api.AgentEvent> = {}): api.AgentEvent {
  return { seq: 1, attempt: 1, stage: "research", kind: "model", state: "started", tool: null,
    created_at: "2026-11-03T14:00:00Z", finished_at: null, duration_ms: null, input_tokens: null, output_tokens: null, ...patch };
}
const page = (items: api.AgentEvent[], has_more = false, truncated = false): api.AgentEventsPage => ({ items, has_more, truncated });
afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.useRealTimers(); });

describe("AgentRecentActivity", () => {
  const coding = event({ kind: "tool", tool: "coding_workspace", state: "completed", finished_at: "2026-11-03T14:00:01Z", duration_ms: 42 });
  const counts = { tests_run: 4, failures: 1, errors: 0, skipped: 0 };
  const failing: api.AgentTestResult = {
    ...counts, revision: 3, status: "failed", current: true, tested_at: coding.finished_at!, preset: "python-unittest",
    exit_code: 1, duration_ms: 42, output: "secret output", truncated: false,
    issues: [{ test_id: "test_acceptance.py::Suite.test_order", kind: "failure", exception: "AssertionError",
      message: "secret message", path: "private.py", line: 3 }],
  };
  it("distinguishes failed checks from failed tools, discarded proposals, partial repairs and ordinary edits", async () => {
    vi.spyOn(api, "listAgentEvents").mockResolvedValue(page([
      { ...coding, seq: 6, workspace: { revision: 4, action: "test", check: "independent", outcome: "passed", ...counts, failures: 0 } },
      { ...coding, seq: 5, workspace: { revision: 4, action: "edit", outcome: "unchanged" } },
      { ...coding, seq: 4, workspace: { revision: 3, action: "repair", outcome: "saved", check: "acceptance", ...counts } },
      { ...coding, seq: 3, state: "failed", workspace: { revision: 2, action: "repair", outcome: "discarded" } },
      { ...coding, seq: 2, workspace: { revision: 2, action: "test", check: "suite", outcome: "failed", ...counts, errors: 2, skipped: 1 } },
      { ...coding, seq: 1, workspace: { revision: 2, action: "edit", outcome: "saved" } },
    ]));
    render(<AgentRecentActivity task={{ ...task, test_result: failing }} visible />);
    const [pass, unchanged, repair, rejected, failure, edit] = await screen.findAllByRole("listitem");
    expect(pass).toHaveTextContent("Independent checks · Revision 4");
    expect(within(pass).getByText("Passed")).toBeVisible();
    expect(unchanged).toHaveTextContent("Source edit · Revision 4");
    expect(within(unchanged).getByText("Unchanged")).toBeVisible();
    expect(repair).toHaveTextContent("Repair · Revision 3");
    expect(within(repair).getByText("Saved")).toBeVisible();
    expect(repair).toHaveTextContent("Acceptance replay · 4 tests · 1 failure · 42 ms");
    expect(rejected).toHaveTextContent("Repair · Revision 2");
    expect(within(rejected).getByText("Discarded")).toBeVisible();
    expect(failure).toHaveTextContent("Python tests · Revision 2");
    expect(within(failure).getByText("Failed")).toBeVisible();
    expect(failure).toHaveTextContent("4 tests · 1 failure · 2 errors · 1 skipped · 42 ms");
    expect(edit).toHaveTextContent("Source edit · Revision 2");
    expect(within(edit).getByText("Saved")).toBeVisible();
    // The new revision has reached activity before the task details refresh.
    expect(screen.queryByText(/Suite.test_order/)).not.toBeInTheDocument();
  });
  it("clears an outdated failure as soon as the same revision passes a newer retest", async () => {
    const check = { ...counts, revision: 3, action: "test", check: "suite", failures: 0, outcome: "passed" } as const;
    vi.spyOn(api, "listAgentEvents")
      .mockResolvedValueOnce(page([{ ...coding, workspace: check, finished_at: "2026-11-03T14:00:00Z" }]))
      .mockResolvedValue(page([{ ...coding, seq: 2, workspace: check, finished_at: "2026-11-03T14:00:02Z" }]));
    const { rerender } = render(<AgentRecentActivity task={{ ...task, test_result: failing }} visible />);
    expect(await screen.findByText(/Suite.test_order/)).toBeVisible();
    rerender(<AgentRecentActivity task={{ ...task, revision: 2, test_result: failing }} visible />);
    await waitFor(() => expect(screen.queryByText(/Suite.test_order/)).not.toBeInTheDocument());
  });
  it.each([
    ["test_result", "Python tests"], ["acceptance_result", "Acceptance replay"], ["independent_result", "Independent checks"],
  ] as const)("shows only the first current failure from %s above the history", async (key, label) => {
    vi.spyOn(api, "listAgentEvents").mockResolvedValue(page([coding]));
    const issue = failing.issues![0];
    const result = { ...failing, issues: [issue, { ...issue, test_id: "second" }] };
    const { rerender } = render(<AgentRecentActivity task={{ ...task, [key]: result }} visible />);
    expect(await screen.findByText(`${label} failed · Revision 3`)).toBeVisible();
    expect(screen.getByText(issue.test_id)).toBeVisible();
    expect(screen.getByRole("list")).not.toHaveTextContent(issue.test_id);
    expect(screen.getByText("Coding workspace")).toBeVisible();
    expect(screen.queryByText(/secret|second|private\.py/)).not.toBeInTheDocument();
    rerender(<AgentRecentActivity task={{ ...task, [key]: { ...result, current: false } }} visible />);
    expect(screen.queryByText(issue.test_id)).not.toBeInTheDocument();
  });
  it("names the model recorded for each call and keeps older calls without a tag readable", async () => {
    vi.spyOn(api, "listAgentEvents").mockResolvedValue(page([
      event({ seq: 3, model: "qwen4:latest" }),
      event({ seq: 2, stage: "plan", model: null, state: "completed", finished_at: "2026-11-03T14:00:01Z" }),
      event({ stage: "title", model: "qwen3.5:4b", state: "failed", finished_at: "2026-11-03T14:00:01Z" }),
    ]));
    render(<AgentRecentActivity task={task} visible />);
    const [work, plan, title] = await screen.findAllByRole("listitem");
    expect(within(work).getByText("qwen4:latest")).toBeVisible();
    expect(within(plan).getByText("Local model")).toBeVisible();
    expect(within(title).getByText("qwen3.5:4b")).toBeVisible();
  });
  it("labels a selected-file read without rendering source text", async () => {
    vi.spyOn(api, "listAgentEvents").mockResolvedValue(page([
      event({ kind: "tool", tool: "read_selected_file", state: "completed", finished_at: "2026-11-03T14:00:01Z" }),
    ]));
    render(<AgentRecentActivity task={task} visible />);
    expect(await screen.findByText("Read selected file")).toBeVisible();
    expect(screen.getByText("Completed")).toBeVisible();
  });
  it.each([
    ["research", "Work", "completed", "Completed"], ["research", "Work", "failed", "Failed"],
    ["review", "Review", "completed", "Completed"], ["review", "Review", "failed", "Failed"],
  ] as const)("labels %s Read output file %s without displaying saved content or identity", async (stage, label, state, stateLabel) => {
    const read = { ...event({ kind: "tool", tool: "read_output_file", stage, state, finished_at: "2026-11-03T14:00:01Z", duration_ms: 4 }),
      text: "Saved deliverable body", file_id: "agent-output", revision: "d".repeat(64), arguments: { file_id: "agent-output" } };
    vi.spyOn(api, "listAgentEvents").mockResolvedValue(page([read]));
    render(<AgentRecentActivity task={{ ...task, status: "completed" }} visible timezone="UTC" />);
    const operations = await screen.findByRole("list", { name: "Agent operations" });
    expect(within(operations).getByText("Read output file")).toBeVisible();
    expect(within(operations).getByText(stateLabel)).toBeVisible();
    expect(within(operations).getByText(new RegExp(`${label} · Attempt 1`))).toBeVisible();
    expect(within(operations).getByText("4 ms")).toBeVisible();
    expect(screen.queryByText(read.text)).not.toBeInTheDocument();
    expect(screen.queryByText(read.file_id)).not.toBeInTheDocument();
    expect(screen.queryByText(read.revision)).not.toBeInTheDocument();
  });
  it.each([
    ["research", "Work", "completed", "Completed"], ["research", "Work", "failed", "Failed"],
    ["review", "Review", "completed", "Completed"], ["review", "Review", "failed", "Failed"],
  ] as const)("labels %s Search selected file %s without displaying the query or source matches", async (stage, label, state, stateLabel) => {
    const search = { ...event({ kind: "tool", tool: "search_selected_file", stage, state, finished_at: "2026-11-03T14:00:01Z", duration_ms: 9 }),
      query: "Saved approval marker", matches: [{ text: "Protected source snippet", start: 12200 }] };
    vi.spyOn(api, "listAgentEvents").mockResolvedValue(page([search]));
    render(<AgentRecentActivity task={{ ...task, status: "completed" }} visible timezone="UTC" />);
    const operations = await screen.findByRole("list", { name: "Agent operations" });
    expect(within(operations).getByText("Search selected file")).toBeVisible();
    expect(within(operations).getByText(stateLabel)).toBeVisible();
    expect(within(operations).getByText(new RegExp(`${label} · Attempt 1`))).toBeVisible();
    expect(within(operations).getByText("9 ms")).toBeVisible();
    expect(screen.queryByText(search.query)).not.toBeInTheDocument();
    expect(screen.queryByText(search.matches[0].text)).not.toBeInTheDocument();
  });
  it.each([
    ["research", "Work", "completed", "Completed"], ["research", "Work", "failed", "Failed"],
    ["review", "Review", "completed", "Completed"], ["review", "Review", "failed", "Failed"],
  ] as const)("labels %s Calculate %s without displaying calculator content", async (stage, label, state, stateLabel) => {
    const calculation = { ...event({ kind: "tool", tool: "calculate", stage, state, finished_at: "2026-11-03T14:00:01Z", duration_ms: 7 }),
      expression: "472.35 - 260.30", result: "212.05", arguments: { expression: "472.35 - 260.30" }, output: { result: "212.05" } };
    vi.spyOn(api, "listAgentEvents").mockResolvedValue(page([calculation]));
    render(<AgentRecentActivity task={{ ...task, status: "completed" }} visible timezone="UTC" />);
    const operations = await screen.findByRole("list", { name: "Agent operations" });
    expect(within(operations).getByText("Calculate")).toBeVisible();
    expect(within(operations).getByText(stateLabel)).toBeVisible();
    expect(within(operations).getByText(new RegExp(`${label} · Attempt 1`))).toBeVisible();
    expect(within(operations).getByText("7 ms")).toBeVisible();
    expect(screen.queryByText("472.35 - 260.30")).not.toBeInTheDocument();
    expect(screen.queryByText("212.05")).not.toBeInTheDocument();
  });
  it.each([["completed", "Completed"], ["failed", "Failed"]] as const)("labels Save progress %s without displaying the draft body", async (state, label) => {
    const progress = { ...event({ kind: "tool", tool: "save_progress", state, finished_at: "2026-11-03T14:00:01Z", duration_ms: 5 }),
      note: "A model-generated working draft", saved_at: "2026-11-16T20:01:00+00:00" };
    vi.spyOn(api, "listAgentEvents").mockResolvedValue(page([progress]));
    render(<AgentRecentActivity task={{ ...task, status: "completed" }} visible timezone="UTC" />);
    expect(await screen.findByText("Save progress")).toBeVisible();
    expect(screen.getByText(label)).toBeVisible();
    expect(screen.getByText(/Work · Attempt 1/)).toBeVisible();
    expect(screen.getByText("5 ms")).toBeVisible();
    expect(screen.queryByText(progress.note)).not.toBeInTheDocument();
    expect(screen.queryByTitle(progress.saved_at)).not.toBeInTheDocument();
  });
  it("shows honest local operation states and compact token/timing metadata", async () => {
    vi.spyOn(api, "listAgentEvents").mockResolvedValue(page([
      event({ seq: 4, kind: "tool", tool: "web_search", state: "interrupted", finished_at: "2026-11-03T14:00:02Z", duration_ms: 2000 }),
      event({ seq: 3, kind: "tool", tool: "web_fetch", state: "completed", finished_at: "2026-11-03T14:00:01Z", duration_ms: 950 }),
      event({ seq: 2, kind: "tool", tool: "create_file", state: "failed", finished_at: "2026-11-03T14:00:01Z" }),
      event({ input_tokens: 48, output_tokens: 7 }),
    ]));
    render(<AgentRecentActivity task={task} visible timezone="UTC" />);
    const operations = await screen.findByRole("list", { name: "Agent operations" });
    expect(within(operations).getByText("Local model")).toBeVisible();
    expect(within(operations).getByText("Started")).toBeVisible();
    expect(within(operations).getByText("Search web")).toBeVisible();
    expect(within(operations).getByText("Read web page")).toBeVisible();
    expect(within(operations).getByText("Create file")).toBeVisible();
    expect(within(operations).getByText("The outcome was not recorded.")).toBeVisible();
    expect(within(operations).getByText("48 input tokens · 7 output tokens")).toBeVisible();
    expect(within(operations).getByText("2.0 s")).toBeVisible();
    expect(screen.queryByText(/research/i)).not.toBeInTheDocument();
  });

  it("polls selected active tasks only and never regresses a terminal row to Started", async () => {
    vi.useFakeTimers();
    const read = vi.spyOn(api, "listAgentEvents").mockResolvedValueOnce(page([event()]))
      .mockResolvedValueOnce(page([event({ state: "completed", finished_at: "2026-11-03T14:00:01Z" })]))
      .mockResolvedValue(page([event()]));
    render(<AgentRecentActivity task={task} visible />);
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(screen.getByText("Started")).toBeVisible();
    await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(screen.getByText("Completed")).toBeVisible();
    await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(screen.getByText("Completed")).toBeVisible();
    expect(read).toHaveBeenCalledTimes(3);
  });

  it("refreshes terminal revisions, stops polling and ignores late replies after a task change", async () => {
    let release!: (value: api.AgentEventsPage) => void;
    const read = vi.spyOn(api, "listAgentEvents").mockImplementationOnce(() => new Promise((resolve) => { release = resolve; }))
      .mockResolvedValue(page([event({ stage: "review", state: "completed", finished_at: "2026-11-03T14:00:01Z" })]));
    const { rerender } = render(<AgentRecentActivity task={task} visible />);
    await waitFor(() => expect(read).toHaveBeenCalledTimes(1));
    const signal = read.mock.calls[0][1];
    rerender(<AgentRecentActivity task={{ ...task, id: "agent-second", status: "completed", revision: 4 }} visible />);
    expect(await screen.findByText("Completed")).toBeVisible();
    expect(signal?.aborted).toBe(true);
    await act(async () => release(page([event({ kind: "tool", tool: "web_search" })])));
    expect(screen.queryByText("Search web")).not.toBeInTheDocument();
    vi.useFakeTimers();
    await act(async () => { await vi.advanceTimersByTimeAsync(6000); });
    expect(read).toHaveBeenCalledTimes(2);
    rerender(<AgentRecentActivity task={{ ...task, id: "agent-second", status: "completed", revision: 5 }} visible />);
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(read).toHaveBeenCalledTimes(3);
  });

  it("aborts on collapse, hidden workspace and unmount, revalidating each reopening", async () => {
    let release!: (value: api.AgentEventsPage) => void;
    const read = vi.spyOn(api, "listAgentEvents").mockImplementationOnce(() => new Promise((resolve) => { release = resolve; }))
      .mockResolvedValue(page([event()]));
    const { rerender, unmount } = render(<AgentRecentActivity task={task} visible />);
    await waitFor(() => expect(read).toHaveBeenCalledTimes(1));
    fireEvent.click(screen.getByRole("button", { name: "Recent activity" }));
    expect(read.mock.calls[0][1]?.aborted).toBe(true);
    await act(async () => release(page([event({ kind: "tool", tool: "create_file" })])));
    expect(screen.queryByText("Create file")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Recent activity" }));
    expect(await screen.findByText("Local model")).toBeVisible();
    expect(read).toHaveBeenCalledTimes(2);
    rerender(<AgentRecentActivity task={task} visible={false} />);
    expect(screen.queryByText("Local model")).not.toBeInTheDocument();
    rerender(<AgentRecentActivity task={task} visible />);
    expect(await screen.findByText("Local model")).toBeVisible();
    expect(read).toHaveBeenCalledTimes(3);
    const controllerSignal = read.mock.calls[2][1];
    unmount();
    // Completed requests need no cancellation; there is no timer after unmount.
    expect(controllerSignal).toBeInstanceOf(AbortSignal);
  });

  it("pauses requests while the browser page is hidden and revalidates on return", async () => {
    const visibility = vi.spyOn(document, "visibilityState", "get").mockReturnValue("visible");
    const read = vi.spyOn(api, "listAgentEvents").mockResolvedValue(page([event()]));
    render(<AgentRecentActivity task={task} visible />);
    await screen.findByText("Local model");
    visibility.mockReturnValue("hidden"); fireEvent(document, new Event("visibilitychange"));
    expect(screen.queryByText("Local model")).not.toBeInTheDocument();
    vi.useFakeTimers(); await act(async () => { await vi.advanceTimersByTimeAsync(9000); });
    expect(read).toHaveBeenCalledTimes(1);
    visibility.mockReturnValue("visible"); fireEvent(document, new Event("visibilitychange"));
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(read).toHaveBeenCalledTimes(2);
    expect(screen.getByText("Local model")).toBeVisible();
  });

  it("aborts an unfinished request on unmount and ignores its late completion", async () => {
    let release!: (value: api.AgentEventsPage) => void;
    const read = vi.spyOn(api, "listAgentEvents").mockImplementation(() => new Promise((resolve) => { release = resolve; }));
    const { unmount } = render(<AgentRecentActivity task={task} visible />);
    await waitFor(() => expect(read).toHaveBeenCalledOnce());
    const signal = read.mock.calls[0][1];
    unmount();
    expect(signal?.aborted).toBe(true);
    await act(async () => release(page([event()])));
    expect(screen.queryByRole("region", { name: "Recent activity" })).not.toBeInTheDocument();
  });

  it("ignores an older page that arrives after history becomes unavailable", async () => {
    let release!: (value: api.AgentEventsPage) => void;
    const read = vi.spyOn(api, "listAgentEvents").mockResolvedValueOnce(page(Array.from({ length: 7 }, (_, i) => event({ seq: 20 - i })), true))
      .mockImplementationOnce(() => new Promise((resolve) => { release = resolve; }))
      .mockRejectedValueOnce(new api.ApiError(404, "private detail"));
    const { rerender } = render(<AgentRecentActivity task={task} visible />);
    await screen.findByRole("list", { name: "Agent operations" });
    fireEvent.click(screen.getByRole("button", { name: "Show more activity" }));
    fireEvent.click(screen.getByRole("button", { name: "Load older activity" }));
    await waitFor(() => expect(read).toHaveBeenCalledTimes(2));
    const signal = read.mock.calls[1][1];
    rerender(<AgentRecentActivity task={{ ...task, revision: 2 }} visible />);
    expect(await screen.findByRole("alert")).toHaveTextContent("This agent’s activity is no longer available.");
    expect(signal?.aborted).toBe(true);
    await act(async () => release(page([event({ seq: 2, kind: "tool", tool: "create_file" })])));
    expect(screen.queryByRole("list", { name: "Agent operations" })).not.toBeInTheDocument();
    expect(screen.queryByText("Create file")).not.toBeInTheDocument();
  });

  it("expands and contracts from the header and loads bounded older pages with the oldest sequence", async () => {
    const first = Array.from({ length: 50 }, (_, index) => event({ seq: 100 - index }));
    const read = vi.spyOn(api, "listAgentEvents").mockResolvedValueOnce(page(first, true))
      .mockResolvedValueOnce(page(Array.from({ length: 50 }, (_, index) => event({ seq: 50 - index })), false, true));
    render(<AgentRecentActivity task={{ ...task, status: "completed" }} visible />);
    const operations = await screen.findByRole("list", { name: "Agent operations" });
    const header = screen.getByRole("region", { name: "Recent activity" }).querySelector("header")!;
    const expand = within(header).getByRole("button", { name: "Show more activity" });
    expect(expand).toHaveAttribute("aria-expanded", "false");
    expect(expand).toHaveAttribute("aria-controls", operations.id);
    expect(within(header).getByRole("heading", { name: "Recent activity" })).not.toContainElement(expand);
    expect(within(operations).getAllByRole("listitem")).toHaveLength(6);
    fireEvent.click(expand);
    expect(within(header).getByRole("button", { name: "Show recent only" })).toHaveAttribute("aria-expanded", "true");
    expect(within(operations).getAllByRole("listitem")).toHaveLength(50);
    fireEvent.click(within(header).getByRole("button", { name: "Show recent only" }));
    expect(within(operations).getAllByRole("listitem")).toHaveLength(6);
    fireEvent.click(within(header).getByRole("button", { name: "Show more activity" }));
    expect(read).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("button", { name: "Load older activity" }));
    await waitFor(() => expect(within(operations).getAllByRole("listitem")).toHaveLength(100));
    expect(read).toHaveBeenLastCalledWith(task.id, expect.any(AbortSignal), 51);
    expect(screen.queryByRole("button", { name: "Load older activity" })).not.toBeInTheDocument();
    expect(screen.getByText(/Older activity has been removed/)).toBeVisible();
    expect(document.activeElement).not.toBe(operations);
    fireEvent.click(within(header).getByRole("button", { name: "Recent activity" }));
    expect(screen.queryByRole("list", { name: "Agent operations" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Show recent only" })).not.toBeInTheDocument();
  });

  it("clears unavailable rows, hides raw server details and permits a safe explicit retry", async () => {
    const read = vi.spyOn(api, "listAgentEvents").mockResolvedValueOnce(page([event()]))
      .mockRejectedValueOnce(new api.ApiError(404, "private owner and path"))
      .mockResolvedValue(page([]));
    const { rerender } = render(<AgentRecentActivity task={task} visible />);
    await screen.findByText("Local model");
    rerender(<AgentRecentActivity task={{ ...task, revision: 2 }} visible />);
    expect(await screen.findByRole("alert")).toHaveTextContent("This agent’s activity is no longer available.");
    expect(screen.queryByText("Local model")).not.toBeInTheDocument();
    expect(screen.queryByText(/private owner/)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Retry activity" }));
    expect(await screen.findByText(/No saved activity yet/)).toBeVisible();
    expect(read).toHaveBeenCalledTimes(3);
  });
});
