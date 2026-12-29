import { afterEach, describe, expect, it, vi } from "vitest";

import {
  actOnAgentTask,
  answerAgentInput,
  addProjectFile,
  createConversation,
  createAgentTask,
  createProject,
  createProjectConversation,
  createProjectKnowledge,
  createKnowledgeProposal,
  deleteProject,
  deleteAgentTask,
  deleteProjectKnowledge,
  decideProjectKnowledge,
  fetchVideoFromUrl,
  generateAgentKnowledgeDrafts,
  getFileArtifactDownloadUrl,
  getFileDownloadUrl,
  getAgentTask,
  getProject,
  getSearchSource,
  getKnowledgeSource,
  getKnowledgeSourcePreview,
  getProjectKnowledge,
  getProjectKnowledgeHistory,
  listAgentTasks,
  listAgentEvents,
  listActivity,
  getActivityUnreadCount,
  getActivityAgentTask,
  readActivity,
  listProjects,
  listProjectKnowledge,
  listProjectFiles,
  listKnowledgeSourceCandidates,
  removeProjectFile,
  resetAdminModelPolicy,
  searchContent,
  updateAdminModel,
  updateConversation,
  updateConversationModel,
  updateProjectKnowledge,
  uploadFile,
  uploadPrivateProjectFile,
  type AudreyFileLimits,
  type SearchResult,
  type KnowledgeEntry,
} from "./api";

describe("Agent activity metadata", () => {
  const event = { seq: 7, attempt: 1, stage: "research", kind: "model", state: "completed", tool: null,
    created_at: "2026-11-03T14:00:00Z", finished_at: "2026-11-03T14:00:01Z", duration_ms: 1000, input_tokens: 20, output_tokens: 10 };
  afterEach(() => { vi.unstubAllGlobals(); });
  it("reads an owned cancellable page, preserving only allowlisted metadata", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ items: [{ ...event, prompt: "must not enter state", result: "raw result", url: "https://private.example" }], has_more: true, truncated: false, secret: "drop" }));
    vi.stubGlobal("fetch", fetchMock);
    const signal = new AbortController().signal;
    expect(await listAgentEvents("agent / one", signal, 8)).toEqual({ items: [event], has_more: true, truncated: false });
    expect(fetchMock).toHaveBeenCalledExactlyOnceWith("/api/agents/agent%20%2F%20one/events?limit=50&before=8", expect.objectContaining({ credentials: "same-origin", signal, cache: "no-store" }));
  });
  it("preserves recorded model tags alongside legacy activity", async () => {
    const items = [{ ...event, model: "team/qwen3.8:q8_0-32k" }, { ...event, seq: 6, model: null }, { ...event, seq: 5 }];
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ items, has_more: false, truncated: false })));
    expect((await listAgentEvents("owned")).items).toEqual(items);
  });
  const coding = { ...event, kind: "tool", tool: "coding_workspace", input_tokens: null, output_tokens: null };
  const testRun = { revision: 3, action: "test", outcome: "failed", check: "suite", tests_run: 4, failures: 0, errors: 1, skipped: 0 };
  it("retains only revision and verification metadata for workspace operations", async () => {
    const items = [
      { ...coding, seq: 6, workspace: { ...testRun, check: "independent", action: "repair", outcome: "saved" } },
      { ...coding, seq: 5, state: "failed", workspace: { revision: 2, action: "repair", outcome: "discarded" } },
      { ...coding, seq: 4, workspace: { ...testRun, revision: 2 } },
      { ...coding, seq: 3, workspace: { revision: 2, action: "edit", outcome: "unchanged" } },
      { ...coding, seq: 2, workspace: { revision: 2, action: "edit", outcome: "saved" } },
      { ...coding, seq: 1, workspace: { ...testRun, revision: 1, check: "acceptance", outcome: "passed", errors: 0 } },
    ];
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({
      items: items.map((item) => ({ ...item, filename: "private.py", test_id: "case", arguments: { new_text: "secret" } })),
      has_more: false, truncated: false,
    })));
    expect((await listAgentEvents("owned")).items).toEqual(items);
  });
  it.each([
    { tool: "calculate" }, { kind: "model", tool: null }, { stage: "plan" }, { state: "failed" },
    { workspace: null }, { workspace: { ...testRun, revision: 0 } }, { workspace: { ...testRun, errors: -1 } },
    { workspace: { ...testRun, tests_run: 2.1 } }, { workspace: { ...testRun, skipped: null } },
    { workspace: { ...testRun, check: "arbitrary" } }, { workspace: { ...testRun, outcome: "passed" } },
    { workspace: { ...testRun, check: "independent", tests_run: 1, outcome: "passed", errors: 0 } },
    { workspace: { ...testRun, action: "repair", check: "independent", tests_run: 1, outcome: "saved" } },
    { workspace: { ...testRun, failures: 2 ** 31 } },
    { workspace: { ...testRun, test_id: "hidden" } }, { workspace: { ...testRun, action: "edit", outcome: "saved" } },
    { workspace: { revision: 1, action: "repair", outcome: "saved" } },
    { workspace: { revision: 1, action: "repair", outcome: "discarded" } },
    { workspace: { revision: 1, action: "edit", outcome: "passed" } },
  ])("rejects invalid workspace metadata %#", async (patch) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({
      items: [{ ...coding, workspace: testRun, ...patch }], has_more: false, truncated: false,
    })));
    await expect(listAgentEvents("owned")).rejects.toThrow("This agent’s activity could not be read.");
  });
  it("accepts selected-file reads as metadata-only tool activity", async () => {
    const read = { ...event, kind: "tool", tool: "read_selected_file", input_tokens: null, output_tokens: null };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ items: [{ ...read, text: "source body must be dropped", offset: 9000 }], has_more: false, truncated: false })));
    expect(await listAgentEvents("owned")).toEqual({ items: [read], has_more: false, truncated: false });
  });
  it.each([
    ["research", "completed"], ["research", "failed"], ["review", "completed"], ["review", "failed"],
  ])("reads %s Search selected file %s activity without retaining queries or matches", async (stage, state) => {
    const search = { ...event, stage, state, kind: "tool", tool: "search_selected_file", input_tokens: null, output_tokens: null };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ items: [{ ...search,
      query: "Saved approval marker", file_id: "selected-file", offset: 12000,
      matches: [{ text: "Protected source snippet", start: 12200 }], arguments: { query: "Saved approval marker" } }], has_more: false, truncated: false })));
    expect(await listAgentEvents("owned")).toEqual({ items: [search], has_more: false, truncated: false });
  });
  it.each(["plan", "title"])("rejects Search selected file activity in %s", async (stage) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ items: [{ ...event,
      stage, kind: "tool", tool: "search_selected_file", input_tokens: null, output_tokens: null }], has_more: false, truncated: false })));
    await expect(listAgentEvents("owned")).rejects.toThrow("This agent’s activity could not be read.");
  });
  it.each([
    ["research", "completed"], ["research", "failed"], ["review", "completed"], ["review", "failed"],
  ])("reads %s Read output file %s activity without retaining content or file identity", async (stage, state) => {
    const read = { ...event, stage, state, kind: "tool", tool: "read_output_file", input_tokens: null, output_tokens: null };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ items: [{ ...read,
      text: "Saved deliverable body", file_id: "agent-output", revision: "d".repeat(64), offset: 12000,
      arguments: { file_id: "agent-output" }, result: { text: "Saved deliverable body" } }], has_more: false, truncated: false })));
    expect(await listAgentEvents("owned")).toEqual({ items: [read], has_more: false, truncated: false });
  });
  it.each(["plan", "title"])("rejects Read output file activity in %s", async (stage) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ items: [{ ...event,
      stage, kind: "tool", tool: "read_output_file", input_tokens: null, output_tokens: null }], has_more: false, truncated: false })));
    await expect(listAgentEvents("owned")).rejects.toThrow("This agent’s activity could not be read.");
  });
  it.each([
    ["research", "completed"], ["research", "failed"], ["review", "completed"], ["review", "failed"],
  ])("accepts %s Calculate %s metadata without retaining expressions or results", async (stage, state) => {
    const calculation = { ...event, stage, state, kind: "tool", tool: "calculate", duration_ms: 7, input_tokens: null, output_tokens: null };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({
      items: [{ ...calculation, expression: "472.35 - 260.30", result: "212.05", arguments: { expression: "472.35 - 260.30" }, output: { result: "212.05" } }],
      has_more: false, truncated: false,
    })));
    expect(await listAgentEvents("owned")).toEqual({ items: [calculation], has_more: false, truncated: false });
  });
  it.each(["plan", "title"])("rejects Calculate activity in %s", async (stage) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({
      items: [{ ...event, stage, kind: "tool", tool: "calculate", input_tokens: null, output_tokens: null }], has_more: false, truncated: false,
    })));
    await expect(listAgentEvents("owned")).rejects.toThrow("This agent’s activity could not be read.");
  });
  it.each(["completed", "failed"])("reads Save progress %s activity without retaining its note or receipt", async (state) => {
    const progress = { ...event, state, kind: "tool", tool: "save_progress", input_tokens: null, output_tokens: null };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ items: [{ ...progress,
      note: "A model-generated working draft", saved_at: "2026-11-16T20:01:00+00:00", arguments: { note: "A model-generated working draft" } }], has_more: false, truncated: false })));
    expect(await listAgentEvents("owned")).toEqual({ items: [progress], has_more: false, truncated: false });
  });
  it.each(["plan", "review", "title"])("rejects Save progress activity in %s", async (stage) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ items: [{ ...event,
      stage, kind: "tool", tool: "save_progress", input_tokens: null, output_tokens: null }], has_more: false, truncated: false })));
    await expect(listAgentEvents("owned")).rejects.toThrow("This agent’s activity could not be read.");
  });
  it.each([
    { seq: 0 }, { seq: 1.2 }, { attempt: 0 }, { stage: "prompt body" }, { kind: "reasoning" }, { state: "success" },
    { model: 4 }, { model: "" }, { model: "x".repeat(201) }, { model: "raw body" }, { kind: "stage", model: "qwen4:latest" },
    { tool: "web_search" }, { kind: "tool", tool: null }, { kind: "tool", tool: "execute_code" },
    { created_at: "invalid" }, { finished_at: null }, { state: "started" }, { duration_ms: -1 }, { input_tokens: "5" }, { output_tokens: 2.3 },
  ])("rejects malformed operation metadata %#", async (patch) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ items: [{ ...event, ...patch }], has_more: false, truncated: false })));
    await expect(listAgentEvents("owned")).rejects.toThrow("This agent’s activity could not be read.");
  });
  it.each([
    { items: [event, event], has_more: false, truncated: false },
    { items: [{ ...event, seq: 6 }, event], has_more: false, truncated: false },
    { items: [], has_more: "false", truncated: false },
    { items: [], has_more: false },
  ])("rejects broken paging contracts %#", async (value) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse(value)));
    await expect(listAgentEvents("owned")).rejects.toThrow("This agent’s activity could not be read.");
  });
  it("rejects cursor violations and does not dispatch invalid cursor requests", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ items: [event], has_more: false, truncated: false }));
    vi.stubGlobal("fetch", fetchMock);
    await expect(listAgentEvents("owned", undefined, 7)).rejects.toThrow("This agent’s activity could not be read.");
    await expect(listAgentEvents("owned", undefined, -1)).rejects.toThrow("Choose a valid activity page.");
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});

describe("Project agent requests", () => {
  afterEach(() => { vi.unstubAllGlobals(); });
  it("sends coding workspace opt-in only for a selected Project", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => jsonResponse({ coding_workspace: true }));
    vi.stubGlobal("fetch", fetchMock);
    await expect(createAgentTask("Build a game", "coding", undefined, undefined, undefined, { codingWorkspace: true }))
      .rejects.toThrow("Choose a Project");
    expect(fetchMock).not.toHaveBeenCalled();
    await createAgentTask("Build a game", "coding", "station", undefined, undefined, { codingWorkspace: true });
    expect(JSON.parse(fetchMock.mock.calls[0][1].body as string)).toEqual({
      objective: "Build a game", request_id: "coding", project_id: "station", coding_workspace: true,
    });
  });
  it("sends only restricted coding permissions, including an empty list for inspection", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => jsonResponse({ coding_workspace: true }));
    vi.stubGlobal("fetch", fetchMock);
    const send = (options: Parameters<typeof createAgentTask>[5]) => createAgentTask("Check", "id", "project", undefined, undefined, options);
    await expect(send({ codingPermissions: ["edit"] })).rejects.toThrow("permissions");
    await expect(send({ codingWorkspace: true, codingPermissions: ["test", "test"] })).rejects.toThrow("permissions");
    expect(fetchMock).not.toHaveBeenCalled();
    await send({ codingWorkspace: true, codingPermissions: [] });
    await send({ codingWorkspace: true, codingPermissions: ["test", "export"] });
    await send({ codingWorkspace: true, codingPermissions: ["edit", "test", "export"] });
    const bodies = fetchMock.mock.calls.map(([, init]) => JSON.parse(init.body));
    expect(bodies[0].coding_permissions).toEqual([]);
    expect(bodies[1].coding_permissions).toEqual(["test", "export"]);
    expect(bodies[2]).not.toHaveProperty("coding_permissions");
  });
  it("binds an explicit Python ZIP name only to a fully enabled coding workspace", async () => {
    const saved = { coding_workspace: true, python_release: "Demo 2.zip" };
    const fetchMock = vi.fn().mockImplementation(async () => jsonResponse(saved));
    vi.stubGlobal("fetch", fetchMock);
    const send = (options: Parameters<typeof createAgentTask>[5]) => createAgentTask("Ship", "id", "project", undefined, undefined, options);
    await expect(send({ pythonRelease: "demo.zip" })).rejects.toThrow("Python ZIP");
    await expect(send({ codingWorkspace: true, requireReleaseApproval: true })).rejects.toThrow("approval");
    await expect(send({ codingWorkspace: true, codingPermissions: ["test", "export"], pythonRelease: "demo.zip" })).rejects.toThrow("Python ZIP");
    for (const pythonRelease of ["", "tests.py", ".zip", "CON.zip", "../demo.zip", "file?.zip", "a".repeat(177) + ".zip"]) {
      await expect(send({ codingWorkspace: true, pythonRelease })).rejects.toThrow("Python ZIP");
    }
    expect(fetchMock).not.toHaveBeenCalled();
    await expect(send({ codingWorkspace: true, pythonRelease: saved.python_release })).resolves.toEqual(saved);
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({
      objective: "Ship", request_id: "id", project_id: "project", ...saved,
    });
    await send({ codingWorkspace: true, pythonRelease: saved.python_release, requireReleaseApproval: true });
    expect(JSON.parse(fetchMock.mock.calls[1][1].body)).toEqual({
      objective: "Ship", request_id: "id", project_id: "project", ...saved, require_release_approval: true,
    });
    for (const invalid of [{ python_release: "demo.zip" }, { ...saved, python_release: null }, { ...saved, coding_permissions: [] }]) {
      fetchMock.mockResolvedValueOnce(jsonResponse(invalid));
      await expect(getAgentTask("owned")).rejects.toThrow("Python ZIP");
    }
  });

  it("opts into test setup repairs only for ZIPs with independent checks and keeps the permission in details", async () => {
    const saved = { coding_workspace: true, python_release: "lib.zip", independent_acceptance: true, allow_fixture_repairs: true };
    const fetchMock = vi.fn().mockResolvedValueOnce(jsonResponse(saved));
    vi.stubGlobal("fetch", fetchMock);
    const send = (options: Parameters<typeof createAgentTask>[5]) => createAgentTask("Ship", "id", "project", undefined, undefined, options);
    await expect(send({ codingWorkspace: true, allowFixtureRepairs: true })).rejects.toThrow("Verify Python ZIP");
    await expect(send({ codingWorkspace: true, pythonRelease: "lib.zip", allowInlineFixtureRepairs: true })).rejects.toThrow("test setup repairs");
    expect(fetchMock).not.toHaveBeenCalled();
    await expect(send({ codingWorkspace: true, pythonRelease: "lib.zip", allowFixtureRepairs: true })).resolves.toEqual(saved);
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({
      objective: "Ship", request_id: "id", project_id: "project", coding_workspace: true, python_release: "lib.zip", allow_fixture_repairs: true,
    });
    const expanded = { ...saved, allow_inline_fixture_repairs: true };
    fetchMock.mockResolvedValueOnce(jsonResponse(expanded));
    await expect(send({ codingWorkspace: true, pythonRelease: "lib.zip", allowFixtureRepairs: true, allowInlineFixtureRepairs: true })).resolves.toEqual(expanded);
    expect(JSON.parse(fetchMock.mock.calls[1][1].body)).toEqual({
      ...JSON.parse(fetchMock.mock.calls[0][1].body), allow_inline_fixture_repairs: true,
    });
    for (const invalid of [
      { independent_acceptance: undefined }, { allow_fixture_repairs: false }, { allow_fixture_repairs: "true" },
      { allow_inline_fixture_repairs: true, allow_fixture_repairs: undefined },
      { allow_inline_fixture_repairs: false }, { allow_inline_fixture_repairs: "true" },
    ]) {
      fetchMock.mockResolvedValueOnce(jsonResponse({ ...saved, ...invalid }));
      await expect(getAgentTask("owned")).rejects.toThrow("test setup permission");
    }
    fetchMock.mockResolvedValueOnce(jsonResponse({ items: [{ summary: true, coding_workspace: true, allow_fixture_repairs: true }] }));
    await expect(listAgentTasks()).rejects.toThrow("test setup permission");
    fetchMock.mockResolvedValueOnce(jsonResponse({ items: [{ summary: true, coding_workspace: true, allow_inline_fixture_repairs: true }] }));
    await expect(listAgentTasks()).rejects.toThrow("test setup permission");
  });

  it("binds new directions and publication decisions to the saved task revision", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => jsonResponse({}));
    vi.stubGlobal("fetch", fetchMock);
    for (const instruction of [" ", "é".repeat(2001)]) {
      await expect(actOnAgentTask("a", { action: "redirect", instruction }, 5)).rejects.toThrow("4,000");
    }
    expect(fetchMock).not.toHaveBeenCalled();
    await actOnAgentTask("a", { action: "redirect", instruction: "  Use fewer examples.  " }, 5);
    await actOnAgentTask("a", { action: "approve", approval_id: "a1" }, 9);
    await actOnAgentTask("a", { action: "decline", approval_id: "a2" }, 11);
    expect(fetchMock.mock.calls.map(([, init]) => JSON.parse(init.body))).toEqual([
      { action: "redirect", instruction: "Use fewer examples.", expected_revision: 5 },
      { action: "approve", approval_id: "a1", expected_revision: 9 },
      { action: "decline", approval_id: "a2", expected_revision: 11 },
    ]);
  });

  it("validates saved directions and ZIP approvals separately from the list's pending flag", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    const summary = { status: "paused", summary: true, coding_workspace: true, approval_pending: true };
    const created_at = "2026-12-22T11:20:00Z";
    const approval = { status: "pending", id: "release-1", revision: 3, filename: "release.zip",
      sha256: "a".repeat(64), requested_at: created_at, current: true };
    const detail = { ...summary, summary: false, directions: [{ instruction: "Make a ZIP.", created_at }],
      require_release_approval: true, python_release: "release.zip", release_approval: approval };
    fetchMock.mockResolvedValueOnce(jsonResponse({ items: [summary] }));
    expect((await listAgentTasks()).items).toEqual([summary]);
    fetchMock.mockResolvedValueOnce(jsonResponse(detail));
    expect(await getAgentTask("a")).toEqual(detail);
    for (const invalid of [
      { status: "completed" }, { approval_pending: undefined }, { require_release_approval: undefined },
      { release_approval: undefined }, { release_approval: { ...approval, filename: "other.zip" } },
      { release_approval: { ...approval, revision: -1 } }, { release_approval: { ...approval, sha256: "123" } },
      { release_approval: { ...approval, current: "false" } }, { release_approval: { ...approval, status: "approved" } },
    ]) {
      fetchMock.mockResolvedValueOnce(jsonResponse({ ...detail, ...invalid }));
      await expect(getAgentTask("a")).rejects.toThrow("ZIP approval");
    }
    for (const directions of [null, ["new"], [{ instruction: "  ", created_at }], [{ instruction: "x", created_at: "now" }],
      [{ instruction: "é".repeat(2001), created_at }]]) {
      fetchMock.mockResolvedValueOnce(jsonResponse({ ...detail, directions }));
      await expect(getAgentTask("a")).rejects.toThrow("directions");
    }
  });

  it("validates saved coding permissions on detail and list reads", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    for (const coding_permissions of [[], ["test"], ["export", "edit"]]) {
      const detail = { coding_workspace: true, coding_permissions };
      fetchMock.mockResolvedValueOnce(jsonResponse(detail));
      expect(await getAgentTask("owned")).toEqual(detail);
    }
    for (const coding_permissions of [null, "test", ["unknown"], ["test", "test"]]) {
      fetchMock.mockResolvedValueOnce(jsonResponse({ coding_workspace: true, coding_permissions }));
      await expect(getAgentTask("owned")).rejects.toThrow("permissions");
    }
    fetchMock.mockResolvedValueOnce(jsonResponse({ items: [{ coding_permissions: [] }] }));
    await expect(listAgentTasks()).rejects.toThrow("permissions");
  });
  it("binds Project creation and filtered reads while keeping legacy creation compatible", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => jsonResponse({ items: [] })); vi.stubGlobal("fetch", fetchMock);
    const signal = new AbortController().signal;
    await createAgentTask("Research", "key", "project / one");
    await listAgentTasks(signal, "project / one"); await getProject("project / one", signal); await listProjects("cursor", signal);
    expect(fetchMock).toHaveBeenCalledWith("/api/agents", expect.objectContaining({ body: JSON.stringify({ objective: "Research", request_id: "key", project_id: "project / one" }) }));
    expect(fetchMock).toHaveBeenCalledWith("/api/agents?project_id=project+%2F+one", expect.objectContaining({ signal, cache: "no-store" }));
    expect(fetchMock).toHaveBeenCalledWith("/api/projects/project%20%2F%20one", expect.objectContaining({ signal, cache: "no-store" }));
    await createAgentTask("Legacy", "old-key");
    expect(fetchMock).toHaveBeenLastCalledWith("/api/agents", expect.objectContaining({ body: JSON.stringify({ objective: "Legacy", request_id: "old-key" }) }));
  });
  it("sends the reviewed Knowledge entry pair only when explicitly supplied", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => jsonResponse({})); vi.stubGlobal("fetch", fetchMock);
    await createAgentTask("Research this action", "entry-key", "project-one", { id: "note-one", revision: 7 });
    expect(JSON.parse(fetchMock.mock.calls[0][1].body as string)).toEqual({ objective: "Research this action", request_id: "entry-key", project_id: "project-one", knowledge_entry_id: "note-one", knowledge_entry_revision: 7 });
    await createAgentTask("Another objective", "plain-key", "project-one");
    expect(JSON.parse(fetchMock.mock.calls[1][1].body as string)).toEqual({ objective: "Another objective", request_id: "plain-key", project_id: "project-one" });
  });

  it("sends only explicit selected file IDs and binds cancellable Project file reads", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => jsonResponse({})); vi.stubGlobal("fetch", fetchMock);
    await createAgentTask("Draft a checklist", "file-key", "project-one", { id: "note-one", revision: 7 }, ["file-one", "file-two"]);
    expect(JSON.parse(fetchMock.mock.calls[0][1].body as string)).toEqual({ objective: "Draft a checklist", request_id: "file-key", project_id: "project-one", knowledge_entry_id: "note-one", knowledge_entry_revision: 7, file_ids: ["file-one", "file-two"] });
    await createAgentTask("Another task", "empty-key", "project-one", undefined, []);
    expect(JSON.parse(fetchMock.mock.calls[1][1].body as string)).not.toHaveProperty("file_ids");
    const signal = new AbortController().signal; await listProjectFiles("project / one", signal);
    expect(fetchMock).toHaveBeenLastCalledWith("/api/projects/project%20%2F%20one/files", expect.objectContaining({ signal, cache: "no-store", credentials: "same-origin" }));
  });

  it.each([[undefined, ["file-one"]], ["project", ["one", "two", "three", "four"]], ["project", ["one", "one"]], ["project", ["../other"]]] as const)("rejects invalid file selection before dispatch %#", async (projectId, ids) => {
    const fetchMock = vi.fn(); vi.stubGlobal("fetch", fetchMock);
    await expect(createAgentTask("Task", "request", projectId, undefined, [...ids])).rejects.toThrow("Choose up to three files");
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe("unified Activity requests", () => {
  afterEach(() => { vi.unstubAllGlobals(); });
  it("keeps count reads separate and resolves notice-bound agent revisions with owner authentication", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => jsonResponse({ items: [] })); vi.stubGlobal("fetch", fetchMock);
    const signal = new AbortController().signal;
    await getActivityUnreadCount(signal); await listActivity(signal);
    await getActivityAgentTask("agent / notice", signal); await readActivity("agent", "agent / notice", signal); await readActivity("watch", "watch / notice", signal);
    expect(fetchMock).toHaveBeenCalledWith("/api/activity/unread", expect.objectContaining({ signal, cache: "no-store", credentials: "same-origin" }));
    expect(fetchMock).toHaveBeenCalledWith("/api/activity", expect.objectContaining({ signal, cache: "no-store" }));
    expect(fetchMock).toHaveBeenCalledWith("/api/activity/agent/agent%20%2F%20notice/task", expect.objectContaining({ signal, cache: "no-store" }));
    expect(fetchMock).toHaveBeenCalledWith("/api/activity/agent/agent%20%2F%20notice/read", expect.objectContaining({ signal, method: "POST" }));
    expect(fetchMock).toHaveBeenCalledWith("/api/activity/watch/watch%20%2F%20notice/read", expect.objectContaining({ signal, method: "POST" }));
  });
});

describe("agent clarification answers", () => {
  afterEach(() => { vi.unstubAllGlobals(); });
  it("binds a trimmed answer to the exact task, question and expected revision", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ id: "agent / one", status: "queued" })); vi.stubGlobal("fetch", fetchMock);
    await answerAgentInput("agent / one", "question / two", 7, "  Use 2000–2026.  ");
    expect(fetchMock).toHaveBeenCalledWith("/api/agents/agent%20%2F%20one/inputs/question%20%2F%20two/answer", expect.objectContaining({ method: "POST", credentials: "same-origin", body: JSON.stringify({ expected_revision: 7, answer: "Use 2000–2026." }) }));
  });
  it("rejects empty or oversized UTF-8 answers before dispatch", async () => {
    const fetchMock = vi.fn(); vi.stubGlobal("fetch", fetchMock);
    await expect(answerAgentInput("agent", "question", 7, " \n ")).rejects.toThrow("8,000 UTF-8 bytes");
    await expect(answerAgentInput("agent", "question", 7, "🙂".repeat(2001))).rejects.toThrow("8,000 UTF-8 bytes");
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe("project knowledge requests", () => {
  afterEach(() => { vi.unstubAllGlobals(); });

  it("binds every read and revisioned mutation to the encoded project and entry", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => jsonResponse({ items: [] }));
    vi.stubGlobal("fetch", fetchMock);
    const signal = new AbortController().signal;
    await listProjectKnowledge("project / owned", "page+/=", signal);
    await getProjectKnowledge("project / owned", "entry / one", signal);
    await createProjectKnowledge("project / owned", { kind: "decision", text: "Use local models", pinned: true, request_id: "manual-1" });
    await createKnowledgeProposal("project / owned", { task_id: "task-1", task_revision: 4, kind: "question", text: "Which date?", request_id: "proposal-1" });
    await updateProjectKnowledge("project / owned", "entry / one", { expected_revision: 4, text: "Updated", pinned: false });
    await decideProjectKnowledge("project / owned", "entry / one", "approve", 5);
    await decideProjectKnowledge("project / owned", "entry / one", "reject", 6);
    await getProjectKnowledgeHistory("project / owned", "entry / one", signal);
    await getKnowledgeSource("project / owned", { id: "entry / one", revision: 6 } as KnowledgeEntry, 2, 4000, signal);
    await deleteProjectKnowledge("project / owned", "entry / one", 7);
    const root = "/api/projects/project%20%2F%20owned/knowledge";
    const item = `${root}/entry%20%2F%20one`;
    expect(fetchMock).toHaveBeenCalledWith(`${root}?limit=50&cursor=page%2B%2F%3D`, expect.objectContaining({ signal, cache: "no-store" }));
    expect(fetchMock).toHaveBeenCalledWith(item, expect.objectContaining({ signal, cache: "no-store" }));
    expect(fetchMock).toHaveBeenCalledWith(root, expect.objectContaining({ method: "POST", body: JSON.stringify({ kind: "decision", text: "Use local models", pinned: true, request_id: "manual-1" }) }));
    expect(fetchMock).toHaveBeenCalledWith(`${root}/proposals`, expect.objectContaining({ method: "POST", body: JSON.stringify({ task_id: "task-1", task_revision: 4, kind: "question", text: "Which date?", request_id: "proposal-1" }) }));
    expect(fetchMock).toHaveBeenCalledWith(item, expect.objectContaining({ method: "PATCH", body: JSON.stringify({ expected_revision: 4, text: "Updated", pinned: false }) }));
    expect(fetchMock).toHaveBeenCalledWith(`${item}/decision`, expect.objectContaining({ method: "POST", body: JSON.stringify({ decision: "approve", expected_revision: 5 }) }));
    expect(fetchMock).toHaveBeenCalledWith(`${item}/decision`, expect.objectContaining({ method: "POST", body: JSON.stringify({ decision: "reject", expected_revision: 6 }) }));
    expect(fetchMock).toHaveBeenCalledWith(`${item}/history`, expect.objectContaining({ signal, cache: "no-store" }));
    expect(fetchMock).toHaveBeenCalledWith(`${item}/sources/2?expected_revision=6&offset=4000`, expect.objectContaining({ signal, cache: "no-store" }));
    expect(fetchMock).toHaveBeenCalledWith(`${item}?expected_revision=7`, expect.objectContaining({ method: "DELETE" }));
    for (const [, init] of fetchMock.mock.calls as unknown as Array<[string, RequestInit]>) {
      expect(init.credentials).toBe("same-origin");
      expect(init.headers).not.toHaveProperty("Authorization");
    }
  });

  it("keeps source browsing Project scoped and pins paginated previews only when requested", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => jsonResponse({ items: [] }));
    vi.stubGlobal("fetch", fetchMock);
    const signal = new AbortController().signal;
    await listKnowledgeSourceCandidates("project / owned", "message", "page+/=", signal);
    await getKnowledgeSourcePreview("project / owned", "message / one", undefined, 0, signal);
    await getKnowledgeSourcePreview("project / owned", "message / one", "revision/+", 4000, signal);
    const root = "/api/projects/project%20%2F%20owned/knowledge";
    expect(fetchMock).toHaveBeenCalledWith(`${root}/source-candidates?kind=message&limit=20&cursor=page%2B%2F%3D`, expect.objectContaining({ signal, cache: "no-store", credentials: "same-origin" }));
    expect(fetchMock).toHaveBeenCalledWith(`${root}/source-preview?source_id=message+%2F+one&offset=0`, expect.objectContaining({ signal, cache: "no-store" }));
    expect(fetchMock).toHaveBeenLastCalledWith(`${root}/source-preview?source_id=message+%2F+one&offset=4000&revision=revision%2F%2B`, expect.objectContaining({ signal, cache: "no-store" }));
  });

  it("sends selected reference metadata and distinguishes an explicit unlink from an omitted patch", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => jsonResponse({}));
    vi.stubGlobal("fetch", fetchMock);
    const sources = [{ source_id: "file:owned:text", revision: "revision-1" }];
    await createProjectKnowledge("project-1", { kind: "fact", text: "A statement", sources, request_id: "selected" });
    await updateProjectKnowledge("project-1", "entry-1", { expected_revision: 1, sources: [] });
    await updateProjectKnowledge("project-1", "entry-1", { expected_revision: 2, text: "Reworded" });
    expect(fetchMock.mock.calls.map(([, options]) => JSON.parse(options.body as string))).toEqual([
      { kind: "fact", text: "A statement", sources, request_id: "selected" },
      { expected_revision: 1, sources: [] },
      { expected_revision: 2, text: "Reworded" },
    ]);
  });
});

describe("transient agent knowledge suggestions", () => {
  afterEach(() => { vi.unstubAllGlobals(); });

  it("sends only the pinned report revision with cancellation and accepts bounded suggestions", async () => {
    const response = { task_id: "task / owned", task_revision: 8, suggestions: [{ kind: "decision", text: "Review the source dates." }] };
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(response));
    vi.stubGlobal("fetch", fetchMock);
    const signal = new AbortController().signal;
    expect(await generateAgentKnowledgeDrafts("task / owned", 8, signal)).toEqual(response);
    expect(fetchMock).toHaveBeenCalledWith("/api/agents/task%20%2F%20owned/knowledge-drafts", expect.objectContaining({ method: "POST", signal, cache: "no-store", credentials: "same-origin", body: JSON.stringify({ expected_revision: 8 }) }));
  });

  it("accepts an explicit empty result and counts Unicode characters consistently", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(jsonResponse({ task_id: "task", task_revision: 8, suggestions: [] }))
      .mockResolvedValueOnce(jsonResponse({ task_id: "task", task_revision: 8, suggestions: [{ kind: "fact", text: "🙂".repeat(1200) }] })));
    expect((await generateAgentKnowledgeDrafts("task", 8)).suggestions).toEqual([]);
    expect((await generateAgentKnowledgeDrafts("task", 8)).suggestions[0].text).toHaveLength(2400);
  });

  it.each([
    { task_id: "foreign", task_revision: 8, suggestions: [] },
    { task_id: "task", task_revision: 9, suggestions: [] },
  ])("rejects suggestions for a different report snapshot", async (response) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse(response)));
    await expect(generateAgentKnowledgeDrafts("task", 8)).rejects.toThrow("The saved report changed.");
  });

  it.each([
    null,
    [{ kind: "fact", text: "A fact" }, { kind: "fact", text: "B fact" }, { kind: "fact", text: "C fact" }, { kind: "fact", text: "D fact" }],
    [{ kind: "unknown", text: "Unexpected kind" }],
    [{ kind: "fact", text: " " }],
    [{ kind: "fact", text: "x".repeat(1201) }],
    [{ kind: "fact", text: 2 }],
    [null],
  ].map((suggestions) => ({ suggestions })))("rejects malformed or oversized suggestions without returning partial drafts", async ({ suggestions }) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ task_id: "task", task_revision: 8, suggestions })));
    await expect(generateAgentKnowledgeDrafts("task", 8)).rejects.toThrow("The generated suggestions could not be read.");
  });
});

describe("native content search requests", () => {
  afterEach(() => { vi.unstubAllGlobals(); });

  it("keeps the query and filters out of the URL while preserving cancellation and authentication", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ items: [], next_cursor: null, partial: false, indexing: false, warnings: [] }));
    vi.stubGlobal("fetch", fetchMock);
    const signal = new AbortController().signal;
    await searchContent("plans & <notes> / 🗂", { kind: "file", project_id: "prj / private", archived: "archived", since: "2026-10-01", until: "2026-10-29", cursor: "cursor+/?=" }, signal);

    const [path, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(path).toBe("/api/search");
    expect(JSON.parse(init.body as string)).toEqual({ q: "plans & <notes> / 🗂", kind: "file", project_id: "prj / private", archived: "archived", since: "2026-10-01", until: "2026-10-29", cursor: "cursor+/?=" });
    expect(init).toEqual(expect.objectContaining({ method: "POST", credentials: "same-origin", cache: "no-store", signal }));
    expect(init.headers).toHaveProperty("Content-Type", "application/json");
    expect(init.headers).not.toHaveProperty("Authorization");
  });

  it("searches all source kinds and archive states by default", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ items: [], next_cursor: null, partial: false, indexing: false, warnings: [] }));
    vi.stubGlobal("fetch", fetchMock);
    await searchContent("a saved decision");
    expect(fetchMock).toHaveBeenCalledWith("/api/search", expect.objectContaining({
      method: "POST", cache: "no-store", body: JSON.stringify({ q: "a saved decision", kind: "all", archived: "all" }),
    }));
  });

  it("sends the related-match mode only when requested", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => jsonResponse({ items: [], next_cursor: null, partial: false, indexing: false, warnings: [], semantic_available: true }));
    vi.stubGlobal("fetch", fetchMock);
    const signal = new AbortController().signal;
    await searchContent("a saved decision", { mode: "exact" }, signal);
    const response = await searchContent("how we store data", { mode: "semantic", kind: "file", project_id: "private-project" }, signal);
    expect(fetchMock).toHaveBeenNthCalledWith(1, "/api/search", expect.objectContaining({
      signal, body: JSON.stringify({ q: "a saved decision", kind: "all", archived: "all" }),
    }));
    expect(fetchMock).toHaveBeenNthCalledWith(2, "/api/search", expect.objectContaining({
      signal, cache: "no-store",
      body: JSON.stringify({ q: "how we store data", kind: "file", archived: "all", mode: "semantic", project_id: "private-project" }),
    }));
    expect(response.semantic_available).toBe(true);
  });

  it("pins canonical source reads to the returned source ID, revision, and real text offset", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => jsonResponse({ text: "Saved source" }));
    vi.stubGlobal("fetch", fetchMock);
    const signal = new AbortController().signal;
    const item = { source_id: "file / transcript", revision: "sha/+=", offset: 150 } as SearchResult;
    await getSearchSource(item, undefined, signal);
    await getSearchSource(item, 4150, signal);
    const params = new URL(fetchMock.mock.calls[0][0] as string, "https://audrey.test").searchParams;
    expect(Object.fromEntries(params)).toEqual({ source_id: "file / transcript", revision: "sha/+=", offset: "150" });
    expect(fetchMock).toHaveBeenLastCalledWith("/api/search/source?source_id=file+%2F+transcript&revision=sha%2F%2B%3D&offset=4150", expect.objectContaining({ credentials: "same-origin", cache: "no-store", signal }));
  });

  it("requests a valid PDF anchor independently from the saved text page offset", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => jsonResponse({ text: "Saved PDF text" }));
    vi.stubGlobal("fetch", fetchMock);
    const item = {
      kind: "file", availability: "available", source_id: "file:pdf:text", revision: "saved", offset: 180,
      target: { kind: "file", file_id: "pdf", artifact: "text" },
      location: { kind: "pdf_page", page: 3, offset: 195 },
    } as SearchResult;
    await getSearchSource(item, 4180);
    await getSearchSource({ ...item, location: { kind: "pdf_page", page: 2001, offset: 195 } });
    expect(fetchMock).toHaveBeenNthCalledWith(1, "/api/search/source?source_id=file%3Apdf%3Atext&revision=saved&offset=4180&location_offset=195", expect.objectContaining({ cache: "no-store" }));
    expect(fetchMock).toHaveBeenNthCalledWith(2, "/api/search/source?source_id=file%3Apdf%3Atext&revision=saved&offset=180", expect.objectContaining({ cache: "no-store" }));
  });

  it("requests only valid media time anchors from available transcripts", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => jsonResponse({ text: "Saved transcript" }));
    vi.stubGlobal("fetch", fetchMock);
    const item = {
      kind: "file", availability: "available", source_id: "file:audio:transcript", revision: "saved", offset: 180,
      target: { kind: "file", file_id: "audio", artifact: "transcript" },
      location: { kind: "media_time", seconds: 0, offset: 195 },
    } as SearchResult;
    await getSearchSource(item, 4180);
    await getSearchSource({ ...item, availability: "text_only" });
    await getSearchSource({ ...item, target: { kind: "file", file_id: "audio", artifact: "summary" } });
    await getSearchSource({ ...item, location: { kind: "media_time", seconds: Infinity, offset: 195 } });
    await getSearchSource({ ...item, location: { kind: "media_time", seconds: 1.5, offset: -1 } });
    expect(fetchMock.mock.calls.map(([path]) => path)).toEqual([
      "/api/search/source?source_id=file%3Aaudio%3Atranscript&revision=saved&offset=4180&location_offset=195",
      ...Array.from({ length: 4 }, () => "/api/search/source?source_id=file%3Aaudio%3Atranscript&revision=saved&offset=180"),
    ]);
  });
});

describe("saved agent task requests", () => {
  afterEach(() => { vi.unstubAllGlobals(); });

  it.each([true, false, undefined])("reads canonical Agent privacy (%s) without requiring it on legacy responses", async (privateRequired) => {
    const task = { id: "owned", ...(privateRequired !== undefined ? { private_required: privateRequired } : {}) };
    const fetchMock = vi.fn().mockImplementation(async (path: string, options?: RequestInit) =>
      jsonResponse(path === "/api/agents" && options?.method !== "POST" ? { items: [task] } : task));
    vi.stubGlobal("fetch", fetchMock);
    expect((await getAgentTask("owned")).private_required).toBe(privateRequired);
    expect((await listAgentTasks()).items[0].private_required).toBe(privateRequired);
    await createAgentTask("Private work", "key", "private-project");
    expect(fetchMock).toHaveBeenLastCalledWith("/api/agents", expect.objectContaining({
      body: JSON.stringify({ objective: "Private work", request_id: "key", project_id: "private-project" }),
    }));
  });

  it.each(["true", 1, null])("rejects malformed Agent privacy %s", async (privateRequired) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ id: "owned", private_required: privateRequired })));
    await expect(getAgentTask("owned")).rejects.toThrow("processing mode could not be read");
  });

  const output = { file_id: "file_owned-1", filename: "task-checklist.md", download_url: "/api/files/file_owned-1/download", created_at: "2026-11-02T10:00:00Z" };
  const input = { file_id: "file-input", filename: "instructions.txt", artifact: "text", chars: 100, total_chars: 200, truncated: true, origin: "upload" };
  const question = { id: "question-work", step_id: "research", question: "Which delivery day?", answer: null, created_at: "2026-11-13T15:00:00Z", answered_at: null };
  const progress = { note: "**Supply count:** six rows.", saved_at: "2026-11-16T20:01:00.123456+00:00" };
  const work = { id: "research", label: "Work", status: "pending", result: "" };

  it("reads ordered Work checkpoints without accepting operation receipts or summary bodies", async () => {
    const entry = { number: 1, label: "Subtotal", summary: "Verified 131.00", next_step: "Ask for the ceiling",
      replanned: false, saved_at: progress.saved_at };
    const fetchMock = vi.fn<typeof fetch>();
    vi.stubGlobal("fetch", fetchMock);
    fetchMock.mockResolvedValueOnce(jsonResponse({ steps: [{ ...work, work_checkpoints: [entry] }] }));
    expect((await getAgentTask("owned")).steps[0].work_checkpoints).toEqual([entry]);
    for (const step of [
      { ...work, work_checkpoints: [{ ...entry, number: 2 }] },
      { ...work, work_checkpoints: [{ ...entry, operation_id: "receipt" }] },
      { ...work, id: "plan", work_checkpoints: [entry] },
    ]) {
      fetchMock.mockResolvedValueOnce(jsonResponse({ steps: [step] }));
      await expect(getAgentTask("owned")).rejects.toThrow("The saved Work checkpoints could not be read.");
    }
    fetchMock.mockResolvedValueOnce(jsonResponse({ items: [{ summary: true, steps: [{ ...work, work_checkpoints: [entry] }] }] }));
    await expect(listAgentTasks()).rejects.toThrow("The saved Work checkpoints could not be read.");
  });

  it("reads saved Work progress on full task responses while leaving summaries and old payloads note-free", async () => {
    const full = { id: "agent-owned", steps: [{ ...work, progress }] };
    const summary = { id: full.id, summary: true, steps: [work] };
    const fetchMock = vi.fn().mockImplementation(async (path: string, init: RequestInit) => jsonResponse(path === "/api/agents" && init.method !== "POST" ? { items: [summary] } : full));
    vi.stubGlobal("fetch", fetchMock);
    expect((await listAgentTasks()).items[0].steps[0]).not.toHaveProperty("progress");
    expect((await getAgentTask(full.id)).steps[0].progress).toEqual(progress);
    expect((await actOnAgentTask(full.id, "pause", 3)).steps[0].progress).toEqual(progress);
    expect((await answerAgentInput(full.id, question.id, 3, "Wednesday")).steps[0].progress).toEqual(progress);
    expect((await getActivityAgentTask("notice")).steps[0].progress).toEqual(progress);
    expect((await createAgentTask("Prepare the checklist", "new-task")).steps[0].progress).toEqual(progress);
    fetchMock.mockResolvedValueOnce(jsonResponse({ id: "legacy", steps: [work] }));
    expect((await getAgentTask("legacy")).steps[0]).not.toHaveProperty("progress");
  });

  it.each(["2026-11-16T20:01:00Z", "2026-11-16T20:01:00.123+00:00"])("accepts exactly 4,000 UTF-8 bytes and a UTC saved timestamp %s", async (saved_at) => {
    const bounded = { note: "🙂".repeat(1000), saved_at };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ steps: [{ ...work, progress: bounded }] })));
    expect((await getAgentTask("owned")).steps[0].progress).toEqual(bounded);
  });

  it.each([
    { id: "plan", progress }, { id: "review", progress },
    { progress: null }, { progress: {} }, { progress: { ...progress, extra: "unexpected" } },
    { progress: { ...progress, note: " " } }, { progress: { ...progress, note: "🙂".repeat(1001) } },
    { progress: { ...progress, note: 3 } }, { progress: { note: progress.note } },
    ...["invalid", "2026-11-16", "2026-11-16T20:01:00", "2026-11-16T20:01:00+01:00", "2026-02-30T20:01:00Z", "2026-11-16T24:00:00Z", "0000-01-01T00:00:00Z"].map((saved_at) => ({ progress: { ...progress, saved_at } })),
  ])("rejects unsupported or malformed saved Work progress %#", async (patch) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ steps: [{ ...work, ...patch }] })));
    await expect(getAgentTask("owned")).rejects.toThrow("The saved Work progress could not be read.");
  });

  it("rejects a summary that includes a working-draft body", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ items: [{ summary: true, steps: [{ ...work, progress }] }] })));
    await expect(listAgentTasks()).rejects.toThrow("The saved Work progress could not be read.");
  });

  it("reads questions across reruns and task responses without extra provider metadata", async () => {
    const planningAnswer = { ...question, id: "question-plan", step_id: "plan", question: "Which garden?", answer: "Fern Circle", answered_at: "2026-11-13T15:00:10Z" };
    const workAnswers = [
      { ...question, id: "question-ceiling", question: "What is the spending ceiling?", answer: "$180.00", answered_at: "2026-11-13T15:00:20Z" },
      { ...question, id: "question-week", question: "Which week should the supplies arrive?", answer: "The last week of November.", answered_at: "2026-11-13T15:00:30Z" },
    ];
    const input_requests = [planningAnswer, ...workAnswers, question];
    const value = { id: "agent-owned", input_requests: input_requests.map((item) => ({ ...item, provider_debug: "discard" })) };
    const fetchMock = vi.fn().mockImplementation(async (path: string) => jsonResponse(path === "/api/agents" ? { items: [value] } : value));
    vi.stubGlobal("fetch", fetchMock);
    expect((await listAgentTasks()).items[0].input_requests).toEqual(input_requests);
    expect((await getAgentTask(value.id)).input_requests).toEqual(input_requests);
    expect((await actOnAgentTask(value.id, "resume", 3)).input_requests).toEqual(input_requests);
    expect((await answerAgentInput(value.id, question.id, 3, "Wednesday")).input_requests).toEqual(input_requests);
    expect((await getActivityAgentTask("notice")).input_requests).toEqual(input_requests);
    fetchMock.mockResolvedValueOnce(jsonResponse(value));
    expect((await createAgentTask("Prepare the checklist", "new-task")).input_requests).toEqual(input_requests);
  });

  it.each([
    [{ ...question, step_id: "review" }],
    [{ ...question, question: "🙂".repeat(501) }],
    [{ ...question, answer: "🙂".repeat(2001), answered_at: question.created_at }],
    [{ ...question, answer: "Wednesday", answered_at: null }],
    [{ ...question, answered_at: question.created_at }],
    [{ ...question, created_at: "invalid" }],
    [question, { ...question, answer: "Wednesday", answered_at: question.created_at }],
    [question, { ...question, id: "another-pending-question" }],
  ])("rejects unsupported, malformed or oversized agent questions %#", async (...input_requests) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ input_requests })));
    await expect(getAgentTask("owned")).rejects.toThrow("The saved agent questions could not be read.");
  });

  it("retains bounded input metadata and drops unexpected source bodies on every task read", async () => {
    const value = { id: "agent-owned", file_inputs: { current: false, files: [{ ...input, body: "Not response metadata" }] } };
    const fetchMock = vi.fn().mockImplementation(async (path: string) => jsonResponse(path === "/api/agents" ? { items: [value] } : value)); vi.stubGlobal("fetch", fetchMock);
    const expected = { current: false, files: [input] };
    expect((await listAgentTasks()).items[0].file_inputs).toEqual(expected);
    expect((await getAgentTask(value.id)).file_inputs).toEqual(expected);
    expect((await actOnAgentTask(value.id, "resume", 3)).file_inputs).toEqual(expected);
    expect((await answerAgentInput(value.id, "question", 3, "Continue")).file_inputs).toEqual(expected);
    expect((await getActivityAgentTask("notice")).file_inputs).toEqual(expected);
  });

  it.each([null, {}, { current: true, files: [] }, { current: "true", files: [input] }, { current: true, files: [input, input] }, { current: true, files: [{ ...input, chars: 201 }] }, { current: true, files: [{ ...input, artifact: "source" }] }, { current: true, files: [{ ...input, origin: "external" }] }, { current: true, files: [{ ...input, file_id: "../other" }] }])("rejects malformed file input metadata %#", async (file_inputs) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ file_inputs })));
    await expect(getAgentTask("owned")).rejects.toThrow("The saved agent input files could not be read.");
  });

  it.each([undefined, null, true, false])("reads canonical file metadata and its current marker %s across task responses", async (current) => {
    const savedOutput = { ...output, ...(current !== undefined ? { current } : {}) };
    const value = { id: "agent-owned", outputs: [{ ...savedOutput, body: "Not response metadata" }] };
    const fetchMock = vi.fn().mockImplementation(async (path: string) => jsonResponse(path === "/api/agents" ? { items: [value] } : value));
    vi.stubGlobal("fetch", fetchMock);
    expect((await listAgentTasks()).items[0].outputs).toEqual([savedOutput]);
    expect((await getAgentTask(value.id)).outputs).toEqual([savedOutput]);
    expect((await actOnAgentTask(value.id, "rerun", 3)).outputs).toEqual([savedOutput]);
    expect((await answerAgentInput(value.id, "question", 3, "Continue.")).outputs).toEqual([savedOutput]);
    expect((await getActivityAgentTask("notice")).outputs).toEqual([savedOutput]);
    fetchMock.mockResolvedValueOnce(jsonResponse(value));
    expect((await createAgentTask("Prepare a checklist", "new-task")).outputs).toEqual([savedOutput]);
  });

  it("keeps bounded Python test results only on coding task details", async () => {
    const test_result = { revision: 7, preset: "python-unittest", status: "passed", exit_code: 0, tests_run: 3,
      failures: 0, errors: 0, skipped: 0, duration_ms: 350, output: "OK", truncated: false, tested_at: progress.saved_at, current: false };
    const detail = { coding_workspace: true, test_result };
    const fetchMock = vi.fn<typeof fetch>();
    vi.stubGlobal("fetch", fetchMock);
    fetchMock.mockResolvedValueOnce(jsonResponse(detail));
    expect((await getAgentTask("owned")).test_result).toEqual(test_result);
    for (const bad of [
      { current: "true" }, { preset: "other" }, { output: "🌧".repeat(1025) }, { output: {} }, { skipped: 3 },
      { tests_run: 0 }, { failures: 1 }, { exit_code: 1 }, { revision: -1 }, { tested_at: "never" }, { duration_ms: -1 },
    ]) {
      fetchMock.mockResolvedValueOnce(jsonResponse({ ...detail, test_result: { ...test_result, ...bad } }));
      await expect(getAgentTask("owned")).rejects.toThrow("The saved test result could not be read.");
    }
    fetchMock.mockResolvedValueOnce(jsonResponse({ test_result }));
    await expect(getAgentTask("owned")).rejects.toThrow("The saved test result could not be read.");
    fetchMock.mockResolvedValueOnce(jsonResponse({ items: [{ ...detail, summary: true }] }));
    await expect(listAgentTasks()).rejects.toThrow("The saved test result could not be read.");
  });

  it("accepts a bounded acceptance replay only for the matching release and suite", async () => {
    const suite = { revision: 7, preset: "python-unittest", status: "passed", exit_code: 0, tests_run: 3,
      failures: 0, errors: 0, skipped: 0, duration_ms: 100, output: "OK", truncated: false, tested_at: progress.saved_at, current: true };
    const replay = { ...suite, preset: "python-acceptance", status: "failed", tests_run: 1, failures: 1, exit_code: 1,
      output: "Replay failed", issues: [], omitted_issues: 1 };
    const saved = { coding_workspace: true, python_release: "release.zip", test_result: suite, acceptance_result: replay };
    const fetchMock = vi.fn<typeof fetch>();
    vi.stubGlobal("fetch", fetchMock);
    const read = (patch: object) => {
      fetchMock.mockResolvedValueOnce(jsonResponse({ ...saved, ...patch }));
      return getAgentTask("owned");
    };
    expect(await read({})).toEqual(saved);
    const stale = { ...replay, current: false };
    expect((await read({ test_result: { ...suite, current: false }, acceptance_result: stale })).acceptance_result).toEqual(stale);
    for (const patch of [
      { python_release: undefined }, { test_result: undefined }, { test_result: { ...suite, skipped: 1 } },
      { acceptance_result: stale }, { acceptance_result: { ...replay, revision: 8 } },
    ]) await expect(read(patch)).rejects.toThrow("acceptance replay");
    for (const patch of [
      { acceptance_result: null }, { acceptance_result: suite }, { test_result: replay }, { summary: true },
      { acceptance_result: { ...replay, output: "x".repeat(4097) } },
      { acceptance_result: { ...replay, omitted_issues: 2 } },
      { acceptance_result: { ...replay, tested_at: "never" } },
    ]) await expect(read(patch)).rejects.toThrow("saved test result");
  });

  it("binds independent checks to a requested ZIP and the matching clean replay", async () => {
    const suite = { revision: 7, preset: "python-unittest", status: "passed", exit_code: 0, tests_run: 3,
      failures: 0, errors: 0, skipped: 0, duration_ms: 100, output: "OK", truncated: false, tested_at: progress.saved_at, current: true };
    const replay = { ...suite, preset: "python-acceptance" };
    const independent = { ...replay, tests_run: 2, status: "failed", errors: 1, exit_code: 1, output: "Launch failed" };
    const saved = { coding_workspace: true, python_release: "release.zip", independent_acceptance: true,
      test_result: suite, acceptance_result: replay, independent_result: independent };
    const fetchMock = vi.fn<typeof fetch>();
    vi.stubGlobal("fetch", fetchMock);
    const read = (patch: object) => {
      fetchMock.mockResolvedValueOnce(jsonResponse({ ...saved, ...patch }));
      return getAgentTask("owned");
    };
    expect(await read({})).toEqual(saved);
    expect((await read({ independent_result: undefined })).independent_acceptance).toBe(true);
    const stale = { ...independent, current: false };
    expect((await read({ test_result: { ...suite, current: false }, acceptance_result: { ...replay, current: false },
      independent_result: stale })).independent_result).toEqual(stale);
    for (const patch of [
      { independent_acceptance: false }, { independent_acceptance: undefined }, { python_release: undefined },
      { summary: true }, { acceptance_result: undefined }, { acceptance_result: { ...replay, skipped: 1 } },
      { acceptance_result: independent }, { independent_result: stale }, { independent_result: { ...independent, revision: 8 } },
    ]) await expect(read(patch)).rejects.toThrow(/independent check/);
    for (const result of [suite, null, { ...independent, output: "x".repeat(4097) }, { ...independent, tested_at: "never" }]) {
      await expect(read({ independent_result: result })).rejects.toThrow("saved test result");
    }
  });

  it("checks structured Python diagnostics against the recorded totals and bounds", async () => {
    const issue = { test_id: "tests/sample.py::Suite.test_parse", kind: "failure",
      exception: "AssertionError", message: "Expected 42", path: "pkg/parser.py", line: 17 };
    const test = { revision: 7, preset: "python-unittest", status: "failed", exit_code: 1, tests_run: 3,
      failures: 1, errors: 2, skipped: 0, duration_ms: 350, output: "", truncated: true, tested_at: progress.saved_at, current: true,
      issues: [issue, { ...issue, kind: "error", message: "", path: null, line: null }], omitted_issues: 1 };
    const fetchMock = vi.fn<typeof fetch>();
    vi.stubGlobal("fetch", fetchMock);
    const read = (patch: object) => {
      fetchMock.mockResolvedValueOnce(jsonResponse({ coding_workspace: true, test_result: { ...test, ...patch } }));
      return getAgentTask("owned");
    };
    expect((await read({})).test_result).toEqual(test);
    const setup = { ...issue, kind: "error", exception: "ValueError", in_setup: true };
    expect((await read({ issues: [issue, setup] })).test_result?.issues).toEqual([issue, setup]);
    expect((await read({ issues: [], omitted_issues: 3 })).test_result?.omitted_issues).toBe(3);
    for (const invalid of [
      { status: "error" }, { exit_code: 0 }, { failures: 0, errors: 0, issues: [], omitted_issues: 0 },
      { issues: undefined }, { issues: null }, { omitted_issues: undefined },
      { omitted_issues: -1 }, { omitted_issues: 0 }, { issues: [issue, issue] },
      { issues: Array(33).fill(issue), failures: 33, errors: 0, omitted_issues: 0 },
      { issues: Array(32).fill({ ...issue, message: "🌧".repeat(240) }), failures: 32, errors: 0, omitted_issues: 0 },
    ]) await expect(read(invalid)).rejects.toThrow("The saved test result could not be read.");
    for (const invalid of [
      { path: "/pkg/parser.py" }, { path: "pkg/../parser.py" }, { path: "data.csv" },
      { path: null }, { line: null }, { line: 0 }, { line: 65537 }, { line: 2.5 },
      { ...setup, kind: "failure" }, { ...setup, in_setup: false }, { ...setup, in_setup: "true" },
      { ...setup, extra: true }, { ...setup, exception: "AssertionError" },
      { kind: "unknown" }, { test_id: "" }, { test_id: "x".repeat(301) }, { exception: "X".repeat(97) },
      { message: "\u202ereversed" }, { message: "line\nbreak" }, { message: "🌧".repeat(241) },
    ]) await expect(read({ issues: [{ ...issue, ...invalid }], omitted_issues: 2 })).rejects.toThrow("The saved test result could not be read.");
  });

  it("retains the recorded workspace revision of each ZIP without inferring it for old downloads", async () => {
    const archive = { ...output, filename: "library.zip" };
    const outputs = [
      { ...archive, current: true, workspace_revision: 12 },
      { ...archive, file_id: "old", download_url: "/api/files/old/download", current: false, workspace_revision: 9 },
      { ...archive, file_id: "legacy", download_url: "/api/files/legacy/download", current: false },
    ];
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ coding_workspace: true, outputs })));
    expect((await getAgentTask("owned")).outputs).toStrictEqual(outputs);
  });

  it.each([
    ...[0, -1, 1.5, "18", null, true, Number.MAX_SAFE_INTEGER + 1].map((workspace_revision) =>
      ({ ...output, filename: "library.zip", workspace_revision })),
    { ...output, workspace_revision: 18 },
    { ...output, download_url: "https://outside.example/api/files/file_owned-1/download" },
    { ...output, download_url: "//outside.example/api/files/file_owned-1/download" },
    { ...output, download_url: "/api/files/another/download" },
    { ...output, download_url: "/api/files/file_owned-1/download?token=secret" },
    { ...output, file_id: "../other", download_url: "/api/files/..%2Fother/download" },
    { ...output, filename: "../private.md" },
    { ...output, filename: "unsafe\nname.md" },
    { ...output, filename: "" },
    { ...output, created_at: "invalid" },
    { ...output, current: "true" },
    { ...output, current: 1 },
    { ...output, current: {} },
  ])("rejects malformed or noncanonical file output %#", async (invalid) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ outputs: [invalid] })));
    await expect(getAgentTask("owned")).rejects.toThrow("The saved agent files could not be read.");
  });

  it.each([null, {}, [output, output], Array.from({ length: 9 }, (_, index) => ({ ...output, file_id: `file_${index}`, download_url: `/api/files/file_${index}/download` }))])("rejects invalid output collections %#", async (outputs) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ outputs })));
    await expect(getAgentTask("owned")).rejects.toThrow("The saved agent files could not be read.");
  });

  it("allows summaries and old task payloads without output metadata", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ id: "legacy", summary: true })));
    expect(await getAgentTask("legacy")).toEqual({ id: "legacy", summary: true });
  });

  it("uses the authenticated native API, encoded task IDs, idempotency and revisions", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => jsonResponse({ items: [] }));
    vi.stubGlobal("fetch", fetchMock);
    const signal = new AbortController().signal;
    await listAgentTasks(signal);
    await createAgentTask("Compare official sources", "request-unique");
    await getAgentTask("agent / owned", signal);
    await actOnAgentTask("agent / owned", "pause", 7);
    await actOnAgentTask("agent / owned", "rerun", 8);
    await deleteAgentTask("agent / owned", 8);
    expect(fetchMock).toHaveBeenCalledWith("/api/agents", expect.objectContaining({ credentials: "same-origin", signal, cache: "no-store" }));
    expect(fetchMock).toHaveBeenCalledWith("/api/agents", expect.objectContaining({ method: "POST", credentials: "same-origin", body: JSON.stringify({ objective: "Compare official sources", request_id: "request-unique" }) }));
    expect(fetchMock).toHaveBeenCalledWith("/api/agents/agent%20%2F%20owned", expect.objectContaining({ credentials: "same-origin", signal }));
    expect(fetchMock).toHaveBeenCalledWith("/api/agents/agent%20%2F%20owned/actions", expect.objectContaining({ method: "POST", credentials: "same-origin", body: JSON.stringify({ action: "pause", expected_revision: 7 }) }));
    expect(fetchMock).toHaveBeenCalledWith("/api/agents/agent%20%2F%20owned/actions", expect.objectContaining({ method: "POST", credentials: "same-origin", body: JSON.stringify({ action: "rerun", expected_revision: 8 }) }));
    expect(fetchMock).toHaveBeenCalledWith("/api/agents/agent%20%2F%20owned?expected_revision=8", expect.objectContaining({ method: "DELETE", credentials: "same-origin" }));
    for (const [, init] of fetchMock.mock.calls as unknown as Array<[string, RequestInit]>) {
      expect(init.headers).not.toHaveProperty("Authorization");
    }
  });
});

const LIMITS: AudreyFileLimits = {
  max_upload_bytes: 4,
  max_user_bytes: 1_000,
  allowed_extensions: [".txt"],
  chunked_max_bytes: 20,
  part_size: 4,
  fetch_hosts: ["www.youtube.com"],
  max_images_per_turn: 4,
};

describe("native file uploads", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("builds an encoded same-origin original download URL", () => {
    expect(getFileDownloadUrl("file / 123")).toBe("/api/files/file%20%2F%20123/download");
  });

  it("builds an encoded same-origin artifact download URL", () => {
    expect(getFileArtifactDownloadUrl("file / 123", "visual")).toBe(
      "/api/files/file%20%2F%20123/artifacts/visual/download",
    );
  });

  it("queues a trimmed video URL through the same-origin native API", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({
      id: "file_video",
      filename: "video123",
      mime: "",
      bytes: 0,
      kind: "video",
      chunks: 0,
      status: "fetch_pending",
    }));
    vi.stubGlobal("fetch", fetchMock);

    const result = await fetchVideoFromUrl("  https://www.youtube.com/watch?v=video123  ");

    expect(result.status).toBe("fetch_pending");
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/files/from-url",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ url: "https://www.youtube.com/watch?v=video123" }),
        credentials: "same-origin",
      }),
    );
    expect((fetchMock.mock.calls[0][1] as RequestInit).headers).not.toHaveProperty("Authorization");
  });

  it("reports transfer completion while a multipart file is still processing", async () => {
    let progressListener: ((event: ProgressEvent) => void) | undefined;
    let uploadLoadListener: (() => void) | undefined;
    let loadListener: (() => void) | undefined;
    const request = {
      status: 200,
      responseText: JSON.stringify({
        id: "file_small",
        filename: "small.txt",
        mime: "text/plain",
        bytes: 4,
        kind: "text",
        chunks: 1,
        status: "ready",
      }),
      upload: {
        addEventListener: vi.fn((name: string, listener: (event: ProgressEvent) => void) => {
          if (name === "progress") progressListener = listener;
          if (name === "load") uploadLoadListener = () => listener({} as ProgressEvent);
        }),
      },
      open: vi.fn(),
      setRequestHeader: vi.fn(),
      addEventListener: vi.fn((name: string, listener: () => void) => {
        if (name === "load") loadListener = listener;
      }),
      send: vi.fn((body: FormData) => {
        expect(body).toBeInstanceOf(FormData);
        progressListener?.({ lengthComputable: true, loaded: 2, total: 4 } as ProgressEvent);
      }),
      withCredentials: false,
    };
    const xhr = vi.fn(function () { return request; });
    vi.stubGlobal("XMLHttpRequest", xhr);
    const progress: number[] = [];

    let settled = false;
    const pending = uploadFile(
      new File(["tiny"], "small.txt", { type: "text/plain" }),
      LIMITS,
      (value) => progress.push(value),
    ).then((result) => {
      settled = true;
      return result;
    });

    expect(progress).toEqual([0, 0.5]);
    // No final byte-progress event: upload load must still expose processing.
    uploadLoadListener?.();
    await Promise.resolve();
    expect(progress).toEqual([0, 0.5, 1]);
    expect(settled).toBe(false);

    loadListener?.();
    const result = await pending;
    expect(result.id).toBe("file_small");
    expect(xhr).toHaveBeenCalledOnce();
    expect(request.open).toHaveBeenCalledWith("POST", "/api/files");
    expect(request.withCredentials).toBe(true);
    expect(request.setRequestHeader).toHaveBeenCalledWith("Accept", "application/json");
    expect(progress).toEqual([0, 0.5, 1, 1]);
  });

  it("reports all chunked bytes transferred before server processing finishes", async () => {
    const partSizes: number[] = [];
    let finishProcessing: ((response: Response) => void) | undefined;
    const processingResponse = new Promise<Response>((resolve) => { finishProcessing = resolve; });
    const fetchMock = vi.fn().mockImplementation(
      async (path: string, request?: RequestInit) => {
        if (path === "/api/files/upload-sessions") {
          return jsonResponse({
            upload_id: "upload_123",
            part_size: 4,
            parts_total: 3,
            received_parts: [],
          });
        }
        if (path.includes("/parts/")) {
          partSizes.push((request?.body as Blob).size);
          return jsonResponse({ ok: true });
        }
        return processingResponse;
      },
    );
    vi.stubGlobal("fetch", fetchMock);
    const progress: number[] = [];

    let settled = false;
    const pending = uploadFile(
      new File(["0123456789"], "large.txt", { type: "text/plain" }),
      LIMITS,
      (value) => progress.push(value),
    ).then((result) => {
      settled = true;
      return result;
    });

    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
      "/api/files/upload-sessions/upload_123/complete", expect.anything(),
    ));
    expect(progress).toEqual([0, 1 / 3, 2 / 3, 1]);
    expect(settled).toBe(false);
    finishProcessing?.(jsonResponse({
      id: "file_large", filename: "large.txt", mime: "text/plain",
      bytes: 10, kind: "text", chunks: 1, status: "ready",
    }));
    const result = await pending;
    expect(result.id).toBe("file_large");
    expect(partSizes).toEqual([4, 4, 2]);
    expect(fetchMock.mock.calls.map(([path]) => path)).toEqual([
      "/api/files/upload-sessions",
      "/api/files/upload-sessions/upload_123/parts/0",
      "/api/files/upload-sessions/upload_123/parts/1",
      "/api/files/upload-sessions/upload_123/parts/2",
      "/api/files/upload-sessions/upload_123/complete",
    ]);
    expect(progress).toEqual([0, 1 / 3, 2 / 3, 1]);
  });

  it("sends Private documents only to their encoded conversation endpoint", async () => {
    let onLoad: (() => void) | undefined;
    const request = {
      status: 200, responseText: JSON.stringify({ id: "private_file", status: "ready" }),
      upload: { addEventListener: vi.fn() }, open: vi.fn(), setRequestHeader: vi.fn(),
      addEventListener: vi.fn((name: string, listener: () => void) => { if (name === "load") onLoad = listener; }),
      send: vi.fn(() => queueMicrotask(() => onLoad?.())), withCredentials: false,
    };
    vi.stubGlobal("XMLHttpRequest", vi.fn(function () { return request; }));
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    await uploadFile(new File(["one"], "private.txt"), LIMITS, undefined, "con / private");
    expect(request.open).toHaveBeenCalledWith("POST", "/api/conversations/con%20%2F%20private/files");
    expect(request.withCredentials).toBe(true);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("uploads a protected project document through its encoded project endpoint", async () => {
    let onLoad: (() => void) | undefined;
    const request = {
      status: 200, responseText: JSON.stringify({ id: "private_file", status: "ready" }),
      upload: { addEventListener: vi.fn() }, open: vi.fn(), setRequestHeader: vi.fn(),
      addEventListener: vi.fn((name: string, listener: () => void) => { if (name === "load") onLoad = listener; }),
      send: vi.fn(() => queueMicrotask(() => onLoad?.())), withCredentials: false,
    };
    vi.stubGlobal("XMLHttpRequest", vi.fn(function () { return request; }));
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    await uploadPrivateProjectFile("proj / private", new File(["one"], "private.txt"), LIMITS);
    expect(request.open).toHaveBeenCalledWith("POST", "/api/projects/proj%20%2F%20private/uploads");
    expect(fetchMock).not.toHaveBeenCalled();
    await expect(uploadPrivateProjectFile("proj_private", new File(["one"], "bad.png"), LIMITS)).rejects.toThrow("Private accepts documents only");
  });

  it.each([
    ["large.txt", "too large"], ["image.png", "one"], ["empty.txt", ""],
  ])("refuses unsupported Private upload %s without using any transport", async (name, content) => {
    const fetchMock = vi.fn();
    const xhrMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    vi.stubGlobal("XMLHttpRequest", xhrMock);
    await expect(uploadFile(new File([content], name), LIMITS, undefined, "con_private")).rejects.toThrow();
    expect(fetchMock).not.toHaveBeenCalled();
    expect(xhrMock).not.toHaveBeenCalled();
  });

  it("rejects a file above the published limit before sending bytes", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);

    await expect(uploadFile(
      new File(["012345678901234567890"], "too-large.txt"),
      LIMITS,
    )).rejects.toThrow("exceeds Audrey's");
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe("owner-scoped project requests", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("creates a Private project with its immutable processing choice", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ id: "proj_private", private_required: true }));
    vi.stubGlobal("fetch", fetchMock);
    await createProject("Private taxes", "Use original documents.", "private");
    expect(fetchMock).toHaveBeenCalledWith("/api/projects", expect.objectContaining({
      body: JSON.stringify({ name: "Private taxes", instructions: "Use original documents.", model_id: "private" }),
    }));
  });

  it("encodes project resources and sends explicit membership changes", async () => {
    const fetchMock = vi.fn().mockImplementation(() => Promise.resolve(jsonResponse({})));
    vi.stubGlobal("fetch", fetchMock);

    await listProjects("next page");
    await createProject("Launch", "Keep answers concise.");
    await createProjectConversation("proj / 1", "research");
    await addProjectFile("proj / 1", "file / 1");
    await removeProjectFile("proj / 1", "file / 1");
    await updateConversation("con / 1", { project_id: null });
    await deleteProject("proj / 1");

    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      "/api/projects?limit=100&cursor=next+page",
      expect.objectContaining({ credentials: "same-origin" }),
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      "/api/projects",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ name: "Launch", instructions: "Keep answers concise.", model_id: "auto" }),
      }),
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      3,
      "/api/projects/proj%20%2F%201/conversations",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ model_id: "research" }),
      }),
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      4,
      "/api/projects/proj%20%2F%201/files",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ file_id: "file / 1" }),
      }),
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      5,
      "/api/projects/proj%20%2F%201/files/file%20%2F%201",
      expect.objectContaining({ method: "DELETE" }),
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      6,
      "/api/conversations/con%20%2F%201",
      expect.objectContaining({
        method: "PATCH",
        body: JSON.stringify({ project_id: null }),
      }),
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      7,
      "/api/projects/proj%20%2F%201",
      expect.objectContaining({ method: "DELETE" }),
    );
  });
});

describe("server-owned model selections", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("sends stable model IDs when conversations are created and changed", async () => {
    const fetchMock = vi.fn().mockImplementation(() => Promise.resolve(jsonResponse({})));
    vi.stubGlobal("fetch", fetchMock);

    await createConversation("direct/qwen3.8-27b");
    await updateConversationModel("con_example", "research");

    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      "/api/conversations",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ model_id: "direct/qwen3.8-27b" }),
      }),
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      "/api/conversations/con_example",
      expect.objectContaining({
        method: "PATCH",
        body: JSON.stringify({ model_id: "research" }),
      }),
    );
  });

  it("encodes direct-model IDs and sends the complete policy mutation", async () => {
    const fetchMock = vi.fn().mockImplementation(() => Promise.resolve(jsonResponse({})));
    vi.stubGlobal("fetch", fetchMock);

    await updateAdminModel("direct/qwen3.8-27b", {
      enabled: false,
      audience: "testers",
    });
    await resetAdminModelPolicy("direct/qwen3.8-27b");

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/admin/models/direct%2Fqwen3.8-27b",
      expect.objectContaining({
        method: "PATCH",
        body: JSON.stringify({ enabled: false, audience: "testers" }),
      }),
    );
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/admin/model-policies/direct%2Fqwen3.8-27b",
      expect.objectContaining({ method: "DELETE" }),
    );
  });
});

function jsonResponse(payload: unknown): Response {
  return new Response(JSON.stringify(payload), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });
}
