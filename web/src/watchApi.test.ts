import { afterEach, expect, it, vi } from "vitest";
import { actOnWatch, createWatch, deleteWatch, getWatch, getWatchRun, getWatchRunSnapshot, getWatchUnreadCount, listWatchNotifications, listWatchRuns, listWatches, previewWatchSchedule, readWatchNotification, updateWatch, type WatchDefinition } from "./api";
afterEach(() => vi.unstubAllGlobals());
it("creates an explicit price watch and patches only editable settings", async () => {
  const fetchMock = vi.fn().mockImplementation(async () => new Response("{}", { headers: { "Content-Type": "application/json" } }));
  vi.stubGlobal("fetch", fetchMock);
  const editable = { title: "Drives", enabled: true, schedule: { kind: "daily", time: "09:00", timezone: "UTC" } as const };
  const definition: WatchDefinition = {
    ...editable, project_id: "project-1", url: "https://store.example/drives", additional_urls: ["https://other.example/drives"],
    price_target: { product: "2 TB SSD", under_cents: 9999, duration_days: 14 },
  };
  await createWatch(definition, "price-request");
  await updateWatch("watch-1", { ...definition, project_id: null }, 4);
  expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({ ...definition, request_id: "price-request" });
  expect(JSON.parse(fetchMock.mock.calls[1][1].body)).toEqual({ ...editable, project_id: null, expected_revision: 4 });
});
it("keeps watch reads cancellable and mutations revisioned with owner authentication", async () => {
  const fetchMock = vi.fn().mockImplementation(async () => new Response(JSON.stringify({ items: [], occurrences: [] }), { status: 200, headers: { "Content-Type": "application/json" } })); vi.stubGlobal("fetch", fetchMock);
  const signal = new AbortController().signal;
  const definition: WatchDefinition = { title: "New release", url: "https://example.com/releases", criterion: "Stable releases", enabled: true, schedule: { kind: "weekly", weekday: 0, time: "09:00", timezone: "America/Denver" } };
  await listWatches(signal); await getWatch("watch / one", signal); await previewWatchSchedule(definition.schedule, signal); await createWatch(definition, "request-1"); await updateWatch("watch / one", definition, 2); await actOnWatch("watch / one", "run", 3); await deleteWatch("watch / one", 4); await listWatchRuns("watch / one", signal); await getWatchRun("watch / one", "run / one", signal); await listWatchNotifications(signal); await getWatchUnreadCount(signal); await readWatchNotification("notice / one");
  expect(fetchMock).toHaveBeenCalledWith("/api/watches/watch%20%2F%20one", expect.objectContaining({ signal, cache: "no-store" }));
  expect(fetchMock).toHaveBeenCalledWith("/api/watches/preview", expect.objectContaining({ method: "POST", signal, body: JSON.stringify({ schedule: definition.schedule }) }));
  expect(fetchMock).toHaveBeenCalledWith("/api/watches", expect.objectContaining({ method: "POST", body: JSON.stringify({ ...definition, request_id: "request-1" }) }));
  expect(fetchMock).toHaveBeenCalledWith("/api/watches/watch%20%2F%20one", expect.objectContaining({ method: "PATCH", body: JSON.stringify({ ...definition, expected_revision: 2 }) }));
  expect(fetchMock).toHaveBeenCalledWith("/api/watches/watch%20%2F%20one/actions", expect.objectContaining({ method: "POST", body: JSON.stringify({ action: "run", expected_revision: 3 }) }));
  expect(fetchMock).toHaveBeenCalledWith("/api/watches/watch%20%2F%20one?expected_revision=4", expect.objectContaining({ method: "DELETE" }));
  expect(fetchMock).toHaveBeenCalledWith("/api/watches/watch%20%2F%20one/runs/run%20%2F%20one", expect.objectContaining({ signal, cache: "no-store" }));
  expect(fetchMock).toHaveBeenCalledWith("/api/notifications/unread", expect.objectContaining({ signal, cache: "no-store" }));
  expect(fetchMock).toHaveBeenCalledWith("/api/notifications/notice%20%2F%20one/read", expect.objectContaining({ method: "POST" }));
  for (const [, init] of fetchMock.mock.calls as [string, RequestInit][]) { expect(init.credentials).toBe("same-origin"); expect(init.headers).not.toHaveProperty("Authorization"); }
});

it("requests one owned snapshot page with the encoded target, offset and cancellation signal", async () => {
  const page = { watch_id: "watch / one", run_id: "run / one", source_url: "https://example.com/releases", start: 4000, end: 4002, total_chars: 4002, next_offset: null, text: "a🧪" };
  const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(page), { headers: { "Content-Type": "application/json" } }));
  vi.stubGlobal("fetch", fetchMock);
  const signal = new AbortController().signal;
  expect(await getWatchRunSnapshot(page.watch_id, page.run_id, 4000, signal)).toEqual(page);
  expect(fetchMock).toHaveBeenCalledExactlyOnceWith("/api/watches/watch%20%2F%20one/runs/run%20%2F%20one/snapshot?offset=4000&limit=4000", expect.objectContaining({ signal, credentials: "same-origin", cache: "no-store" }));
});

it("filters Project watches without changing legacy list URLs or explicit detach bodies", async () => {
  const fetchMock = vi.fn().mockImplementation(async () => new Response("{}", { status: 200, headers: { "Content-Type": "application/json" } }));
  vi.stubGlobal("fetch", fetchMock);
  const signal = new AbortController().signal;
  const definition: WatchDefinition = { title: "Page", url: "https://example.com/page", criterion: "New release", enabled: true, schedule: { kind: "daily", time: "09:00", timezone: "UTC" } };
  await listWatches(signal);
  await listWatches(signal, "project / one");
  await createWatch({ ...definition, project_id: "project / one" }, "request-project");
  await updateWatch("watch-1", { ...definition, project_id: null }, 3);
  expect(fetchMock).toHaveBeenCalledWith("/api/watches", expect.objectContaining({ signal, cache: "no-store" }));
  expect(fetchMock).toHaveBeenCalledWith("/api/watches?project_id=project+%2F+one", expect.objectContaining({ signal, cache: "no-store" }));
  expect(fetchMock).toHaveBeenCalledWith("/api/watches", expect.objectContaining({ body: JSON.stringify({ ...definition, project_id: "project / one", request_id: "request-project" }) }));
  expect(fetchMock).toHaveBeenCalledWith("/api/watches/watch-1", expect.objectContaining({ body: JSON.stringify({ ...definition, project_id: null, expected_revision: 3 }) }));
});

it.each([undefined, "Release notes.MD"])("binds a new file watch to its source while schedule edits omit source fields (%s)", async (sourceFilename) => {
  const fetchMock = vi.fn().mockImplementation(async () => new Response("{}", { headers: { "Content-Type": "application/json" } }));
  vi.stubGlobal("fetch", fetchMock);
  const editable = { title: "Attachments", schedule: { kind: "daily", time: "09:00", timezone: "UTC" } as const, enabled: true };
  const definition: WatchDefinition = {
    ...editable, source_kind: "project_files", project_id: "project-1",
    ...(sourceFilename ? { source_filename: sourceFilename } : {}),
  };
  await createWatch(definition, "request-1");
  await updateWatch("watch-1", definition, 3);
  expect(fetchMock).toHaveBeenCalledWith("/api/watches", expect.objectContaining({
    method: "POST", body: JSON.stringify({ ...definition, request_id: "request-1" }),
  }));
  expect(fetchMock).toHaveBeenCalledWith("/api/watches/watch-1", expect.objectContaining({
    method: "PATCH", body: JSON.stringify({ ...editable, expected_revision: 3 }),
  }));
});
