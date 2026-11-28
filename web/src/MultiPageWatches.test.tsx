import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import * as api from "./api";
import { WatchForm } from "./WatchForm";
import { WatchesWorkspace } from "./WatchesWorkspace";
import { WatchPageSnapshot } from "./WatchPageSnapshot";

const urls = ["https://www.python.org/downloads/", "https://devguide.python.org/versions/", "https://www.python.org/static/img/python-logo.png"];
const schedule: api.WatchSchedule = { kind: "daily", time: "09:00", timezone: "UTC" };
const stamp = "2026-11-27T12:00:00Z";
const saved: api.PublicWatch = { id: "multi-watch", title: "Python releases", url: urls[0], additional_urls: urls.slice(1), criterion: "Stable Python releases", schedule, enabled: true, revision: 1, next_run_at: "2026-11-28T09:00:00Z", active_run_id: null, latest_run: null, created_at: stamp, updated_at: stamp };
function run(patch: Partial<api.WatchRun> = {}): api.WatchRun {
  return { id: "multi-run", watch_id: saved.id, watch_revision: 1, status: "completed", outcome: null, kind: "manual", significant: null, report: "", diff: "", error: "", scheduled_at: stamp, created_at: stamp, updated_at: stamp, completed_at: stamp, attempts: 1,
    definition: { title: saved.title, url: urls[0], additional_urls: urls.slice(1), criterion: saved.criterion, schedule },
    source_results: [
      { url: urls[0], outcome: "changed", significant: true, report: "A stable release was announced.", diff: "Saved comparison for page one." },
      { url: urls[1], outcome: "unchanged", significant: null, report: "This page has not changed.", diff: "" },
      { url: urls[2], outcome: "failed", significant: null, report: "The source is not a supported public text page.", diff: "" },
    ], ...patch };
}
function page(index: number, text: string): api.WatchRunSnapshotPage {
  return { watch_id: saved.id, run_id: "multi-run", source_index: index, source_url: urls[index], start: 0, end: Array.from(text).length, total_chars: Array.from(text).length, next_offset: null, text };
}
function form(watch?: api.PublicWatch) {
  const save = vi.fn().mockResolvedValue(undefined);
  render(<WatchForm watch={watch} timezone="UTC" busy={false} onSave={save} onCancel={vi.fn()} />);
  return save;
}
async function preview() {
  fireEvent.click(screen.getByRole("button", { name: "Preview next checks" }));
  await screen.findByText("Next three checks (UTC)");
}
beforeEach(() => {
  vi.spyOn(api, "listProjects").mockResolvedValue({ items: [], next_cursor: null, limits: { max_name_chars: 100, max_instructions_chars: 10000, max_files: 100 } });
  vi.spyOn(api, "previewWatchSchedule").mockResolvedValue({ occurrences: ["2026-11-28T09:00:00Z", "2026-11-29T09:00:00Z", "2026-11-30T09:00:00Z"] });
  vi.spyOn(api, "listWatches").mockResolvedValue({ items: [{ ...saved, latest_run: run() }] });
  vi.spyOn(api, "listWatchRuns").mockResolvedValue({ items: [run()] });
  vi.spyOn(api, "getWatchRun").mockResolvedValue(run());
});
afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

it("creates up to three ordered pages with a shared criterion and schedule", async () => {
  const save = form();
  fireEvent.change(screen.getByRole("textbox", { name: "Title" }), { target: { value: saved.title } });
  fireEvent.change(screen.getByRole("textbox", { name: "Public page URL" }), { target: { value: "www.python.org/downloads/" } });
  fireEvent.change(screen.getByRole("textbox", { name: "What changes matter?" }), { target: { value: saved.criterion } });
  fireEvent.click(screen.getByRole("button", { name: "Add another page" }));
  fireEvent.change(screen.getByRole("textbox", { name: "Additional page URL 2" }), { target: { value: "devguide.python.org/versions/" } });
  fireEvent.click(screen.getByRole("button", { name: "Add another page" }));
  expect(screen.queryByRole("button", { name: "Add another page" })).not.toBeInTheDocument();
  await preview();
  expect(screen.getByRole("button", { name: "Create watch" })).toBeDisabled();
  fireEvent.change(screen.getByRole("textbox", { name: "Additional page URL 3" }), { target: { value: urls[2] } });
  fireEvent.click(screen.getByRole("button", { name: "Create watch" }));
  expect(save).toHaveBeenCalledExactlyOnceWith({ title: saved.title, url: urls[0], additional_urls: urls.slice(1), criterion: saved.criterion, schedule, enabled: true }, undefined);
});

it("sends an empty additional list when removing the last extra page on edit", async () => {
  const save = form(saved);
  fireEvent.click(screen.getByRole("button", { name: "Remove page 3" }));
  fireEvent.click(screen.getByRole("button", { name: "Remove page 2" }));
  await preview();
  fireEvent.click(screen.getByRole("button", { name: "Save watch" }));
  expect(save).toHaveBeenCalledExactlyOnceWith({ title: saved.title, url: urls[0], additional_urls: [], criterion: saved.criterion, schedule, enabled: true }, 1);
});

it.each(["https://www.python.org/downloads/", "https://user:secret@example.com/page", "https://example.com/page?secret=value"])("rejects an invalid or duplicate extra source: %s", async (url) => {
  const save = form({ ...saved, additional_urls: [url] });
  await preview();
  fireEvent.click(screen.getByRole("button", { name: "Save watch" }));
  expect(await screen.findByRole("alert")).toHaveTextContent(/Use a (different|public)/);
  expect(save).not.toHaveBeenCalled();
});

it("omits additional URLs when a new draft switches to file scope", async () => {
  const project: api.AudreyProject = { id: "project", name: "Project", instructions: "", created_at: stamp, updated_at: stamp };
  vi.mocked(api.listProjects).mockResolvedValue({ items: [project], next_cursor: null, limits: { max_name_chars: 100, max_instructions_chars: 10000, max_files: 100 } });
  const save = form();
  fireEvent.click(screen.getByRole("button", { name: "Add another page" }));
  fireEvent.change(screen.getByRole("textbox", { name: "Additional page URL 2" }), { target: { value: urls[1] } });
  fireEvent.change(screen.getByRole("combobox", { name: "Watch source" }), { target: { value: "project_files" } });
  await screen.findByRole("option", { name: project.name });
  fireEvent.change(screen.getByRole("combobox", { name: "Project" }), { target: { value: project.id } });
  fireEvent.change(screen.getByRole("textbox", { name: "Title" }), { target: { value: "Files" } });
  await preview(); fireEvent.click(screen.getByRole("button", { name: "Create watch" }));
  expect(save).toHaveBeenCalledExactlyOnceWith({ title: "Files", source_kind: "project_files", project_id: project.id, schedule, enabled: true }, undefined);
});

it("shows partial coverage and frozen per-page evidence without implying failed pages are unchanged", async () => {
  vi.mocked(api.listWatches).mockResolvedValue({ items: [{ ...saved, additional_urls: ["https://example.com/new-source"], latest_run: run() }] });
  const snapshot = vi.spyOn(api, "getWatchRunSnapshot");
  render(<WatchesWorkspace visible timezone="UTC" />);
  const check = within(await screen.findByRole("region", { name: "Selected check" }));
  expect(await check.findByRole("heading", { name: "Partial coverage" })).toBeVisible();
  expect(screen.getByRole("heading", { name: "Watched sites (2)" })).toBeVisible();
  expect(check.getByText("2 of 3 pages checked. 1 page failed; changes on those pages are unknown.")).toBeVisible();
  expect(check.getByText("A stable release was announced.")).toBeVisible();
  expect(check.getByRole("combobox", { name: "Page to inspect" })).toHaveValue("0");
  fireEvent.change(check.getByRole("combobox", { name: "Page to inspect" }), { target: { value: "2" } });
  expect(check.getByRole("heading", { name: "Page 3: Failed" })).toBeVisible();
  expect(check.getByText("The source is not a supported public text page.")).toBeVisible();
  expect(check.queryByText("A stable release was announced.")).not.toBeInTheDocument();
  expect(check.queryByText("Saved page text")).not.toBeInTheDocument();
  expect(check.queryByText(/normalized page text is unchanged/)).not.toBeInTheDocument();
  fireEvent.click(check.getByText("Saved check inputs", { selector: "summary" }));
  expect(check.getByText(urls[1], { selector: "li" })).toBeVisible();
  expect(check.queryByText("https://example.com/new-source")).not.toBeInTheDocument();
  expect(snapshot).not.toHaveBeenCalled();
});

it("aborts a late page read when switching sources and scopes snapshot search to the selected page", async () => {
  let finish!: (value: api.WatchRunSnapshotPage) => void;
  const snapshot = vi.spyOn(api, "getWatchRunSnapshot").mockImplementation((_watch, _run, _offset, _signal, index) => index === 0 ? new Promise((resolve) => { finish = resolve; }) : Promise.resolve(page(1, "other page text")));
  const search = vi.spyOn(api, "searchWatchRunSnapshot").mockResolvedValue({ watch_id: saved.id, run_id: "multi-run", source_index: 1, total_chars: 15, matches: [{ start: 0, end: 5 }], truncated: false });
  render(<WatchesWorkspace visible timezone="UTC" />);
  const check = within(await screen.findByRole("region", { name: "Selected check" }));
  fireEvent.click(await check.findByText("Saved page text", { selector: "summary" }));
  await waitFor(() => expect(snapshot).toHaveBeenCalledWith(saved.id, "multi-run", 0, expect.any(AbortSignal), 0));
  const oldSignal = snapshot.mock.calls[0][3];
  fireEvent.change(check.getByRole("combobox", { name: "Page to inspect" }), { target: { value: "1" } });
  expect(oldSignal?.aborted).toBe(true);
  fireEvent.click(check.getByText("Saved page text", { selector: "summary" }));
  expect(await check.findByText("other page text", { selector: "pre" })).toBeVisible();
  await act(async () => finish(page(0, "late wrong source")));
  expect(check.queryByText("late wrong source")).not.toBeInTheDocument();
  fireEvent.change(check.getByRole("searchbox", { name: "Find text" }), { target: { value: "other" } });
  fireEvent.click(check.getByRole("button", { name: "Find" }));
  await waitFor(() => expect(search).toHaveBeenCalledWith(saved.id, "multi-run", "other", expect.any(AbortSignal), 1));
  expect(await check.findByText("Match 1 of 1")).toBeVisible();
});

it("does not substitute a different page's report for a missing result", async () => {
  const incomplete = run({ source_results: [run().source_results![1]] });
  vi.mocked(api.listWatchRuns).mockResolvedValue({ items: [incomplete] });
  vi.mocked(api.getWatchRun).mockResolvedValue(incomplete);
  render(<WatchesWorkspace visible timezone="UTC" />);
  const check = within(await screen.findByRole("region", { name: "Selected check" }));
  expect(await check.findByRole("heading", { name: "Page 1: Not checked" })).toBeVisible();
  expect(check.getByText("No result was saved for this page.")).toBeVisible();
  expect(check.queryByText("This page has not changed.")).not.toBeInTheDocument();
});

it("rejects snapshot text carrying another source index", async () => {
  vi.spyOn(api, "getWatchRunSnapshot").mockResolvedValue(page(0, "wrong page text"));
  render(<WatchPageSnapshot watchId={saved.id} runId="multi-run" sourceIndex={1} />);
  fireEvent.click(screen.getByText("Saved page text", { selector: "summary" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("Could not load saved page text");
  expect(screen.queryByText("wrong page text")).not.toBeInTheDocument();
});

it("keeps legacy snapshot URLs and adds an explicit source index only when requested", async () => {
  const fetch = vi.fn<typeof globalThis.fetch>(async () => new Response("{}", { headers: { "Content-Type": "application/json" } }));
  vi.stubGlobal("fetch", fetch);
  await api.getWatchRunSnapshot("watch", "run", 0);
  await api.getWatchRunSnapshot("watch", "run", 4000, undefined, 2);
  await api.searchWatchRunSnapshot("watch", "run", "release");
  await api.searchWatchRunSnapshot("watch", "run", "release", undefined, 1);
  expect(fetch.mock.calls.map(([url]) => url)).toEqual([
    "/api/watches/watch/runs/run/snapshot?offset=0&limit=4000",
    "/api/watches/watch/runs/run/snapshot?offset=4000&limit=4000&source_index=2",
    "/api/watches/watch/runs/run/snapshot/search?q=release",
    "/api/watches/watch/runs/run/snapshot/search?q=release&source_index=1",
  ]);
});
