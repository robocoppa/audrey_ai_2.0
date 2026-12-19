import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ComponentProps } from "react";

import { App } from "./App";
import { latestActionFetch } from "./agentTransport";
import type { KnowledgeEntry, PublicWatch, SearchTarget } from "./api";

const workspaceMock = vi.hoisted(() => ({ enabled: false, projectBridge: false }));

vi.mock("./ChatWorkspace", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./ChatWorkspace")>();
  return {
    ...actual,
    ChatWorkspace: (props: ComponentProps<typeof actual.ChatWorkspace>) => workspaceMock.enabled ? (
      <>
        <span>Workspace ready</span>
        {props.conversationOpenRequest ? <span>Opened conversation {props.conversationOpenRequest.conversation.id} at {props.conversationOpenRequest.messageId}</span> : null}
        {workspaceMock.projectBridge ? <>
          <button onClick={() => void props.onNewProjectAgent?.(BRIDGE_PROJECT)}>Prefill Project agent</button>
          <button onClick={() => void props.onResearchProjectKnowledge?.(BRIDGE_PROJECT, BRIDGE_KNOWLEDGE)}>Research saved Project entry</button>
          <button onClick={() => void props.onOpenProjectAgent?.(BRIDGE_AGENT)}>Open saved Project agent</button>
          <button onClick={() => void props.onNewProjectWatch?.(BRIDGE_PROJECT)}>Prefill Project watch</button>
          <button onClick={() => void props.onOpenProjectWatch?.(BRIDGE_WATCH)}>Open saved Project watch</button>
          {props.projectOpenRequest ? <span>Opened Project {props.projectOpenRequest.project.name}</span> : null}
        </> : null}
        {props.menuActions}
        {props.menuFooter}
      </>
    ) : <actual.ChatWorkspace {...props} />,
  };
});

const DEFAULT_PREFERENCES = {
  timezone: "UTC",
  persona: "",
  detail: "balanced",
  tone: "natural",
  show_progress: true,
  created_at: "2026-09-01T00:00:00+00:00",
  updated_at: "2026-09-01T00:00:00+00:00",
} as const;

const BRIDGE_PROJECT = { id: "project-bridge", name: "Public releases", instructions: "Stable only.", created_at: "2026-10-31T10:00:00Z", updated_at: "2026-10-31T10:00:00Z" };
const BRIDGE_KNOWLEDGE: KnowledgeEntry = { id: "entry-bridge", project_id: BRIDGE_PROJECT.id, kind: "question", text: "What changed in public releases?", approval_state: "approved", work_status: "open", revision: 4, pinned: false, origin: "user", sources: [], source_task_id: null, created_at: BRIDGE_PROJECT.created_at, updated_at: BRIDGE_PROJECT.updated_at, approved_at: BRIDGE_PROJECT.updated_at, stale: false, source_warnings: [], replaces_id: null, base_revision: null };
const BRIDGE_AGENT = { id: "agent-bridge", objective: "Compare public releases", title: "Release comparison", status: "completed" as const, revision: 8, created_at: BRIDGE_PROJECT.created_at, updated_at: BRIDGE_PROJECT.updated_at, steps: [], result: "A saved report.", error: "", attempts: 1, project_context: { project_id: BRIDGE_PROJECT.id, project_name: BRIDGE_PROJECT.name, available: true, current: true, instructions_included: true, knowledge: [] } };

const BRIDGE_WATCH: PublicWatch = { id: "watch-bridge", title: "Release monitoring", url: "https://example.com/releases", criterion: "New stable releases", schedule: { kind: "daily", time: "09:00", timezone: "UTC" }, enabled: true, revision: 1, next_run_at: "2026-11-02T09:00:00Z", active_run_id: null, latest_run: null, created_at: BRIDGE_PROJECT.created_at, updated_at: BRIDGE_PROJECT.updated_at, project: { id: BRIDGE_PROJECT.id, name: BRIDGE_PROJECT.name, available: true } };

const DEFAULT_MODELS = [
  {
    id: "auto",
    label: "Auto",
    description: "Let Audrey choose the response path.",
    kind: "workflow",
    mode: "auto",
    presentation: "auto",
    capabilities: ["text", "files", "tools"],
    enabled: true,
    audience: "users",
  },
] as const;

const DEFAULT_SKILLS = [
  {
    id: "video-analysis",
    name: "Video analysis",
    description: "Analyze uploaded videos and documents from the user evidence.",
    version: 1,
    supported_modes: ["auto", "fast", "deep"],
    availability: "available",
  },
] as const;

function collectionPayload(path: string) {
  if (path.endsWith("/knowledge/text")) return { text: "", revision: "0".repeat(64), max_text_chars: 8000 };
  if (path === "/api/activity/unread") return { unread_count: 0 };
  if (path === "/api/search") return { items: [], next_cursor: null, partial: false, indexing: false, warnings: [] };
  if (path === "/api/files") return {
    items: [],
    total_bytes: 0,
    server_time: "2026-09-01T00:00:00+00:00",
    limits: {
      max_upload_bytes: 50_000_000,
      max_user_bytes: 1_000_000_000,
      allowed_extensions: [".txt"],
      chunked_max_bytes: 2_000_000_000,
      part_size: 8_000_000,
      fetch_hosts: [],
      max_images_per_turn: 4,
    },
  };
  if (path === "/api/models") return { items: DEFAULT_MODELS };
  if (path === "/api/skills") {
    return { enabled: true, status: "ready", items: DEFAULT_SKILLS };
  }
  return { items: [], next_cursor: null };
}

function mockCapabilitySession(health: "degraded" | "unavailable" | "missing") {
  const fetchMock = vi.fn((path: string) => {
    if (path === "/api/capabilities" && health === "missing") {
      return Promise.resolve(new Response(null, { status: 503 }));
    }
    const payload = path === "/api/me" ? {
      id: "usr_example", email: "alice@example.com", display_name: "Alice",
      role: "user", status: "active", groups: ["users"], auth_provider: "cloudflare_access",
    } : path === "/api/me/preferences" ? DEFAULT_PREFERENCES
      : path === "/api/capabilities" ? {
        status: health, generated_at: "2026-10-21T12:00:00+00:00",
        chat: { status: health === "unavailable" ? "unavailable" : "available" },
        tools: { status: "available" }, knowledge: { status: "degraded" },
      } : collectionPayload(path);
    return Promise.resolve(new Response(JSON.stringify(payload), {
      status: 200, headers: { "Content-Type": "application/json" },
    }));
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("App", () => {
  afterEach(() => {
    cleanup();
    workspaceMock.enabled = false;
    workspaceMock.projectBridge = false;
    vi.useRealTimers();
    vi.unstubAllGlobals();
    window.history.replaceState({}, "", "/");
  });

  it.each(["/admin", "/projects/bad%2Fid", "/chat/a/b", "/other"])("keeps unavailable routes out of active workspaces for a user at %s", async (path) => {
    workspaceMock.enabled = true;
    const api = mockCapabilitySession("degraded");
    window.history.replaceState(null, "", path);
    render(<App />);
    await screen.findByText("Workspace ready", {}, { timeout: 5000 });
    expect(window.location.pathname).toBe("/chat");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(api.mock.calls.some(([url]) => url.startsWith("/api/admin/") || url.startsWith("/api/projects/"))).toBe(false);
  });

  it("closes bookmarked Files to Chat without going back to an external site", async () => {
    workspaceMock.enabled = true;
    vi.stubGlobal("innerWidth", 1440);
    mockCapabilitySession("degraded");
    window.history.replaceState(null, "", "/files");
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Close files" }));
    expect(window.location.pathname).toBe("/chat");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add files to My Files" })).toHaveFocus();
  });

  it("keeps Settings open when a Project chat finishes creating and restores focus on Back", async () => {
    workspaceMock.enabled = true;
    vi.stubGlobal("innerWidth", 1440);
    const base = mockCapabilitySession("degraded").getMockImplementation()!;
    const path = `/projects/${BRIDGE_PROJECT.id}`;
    window.history.replaceState(null, "", path);
    let finish!: (response: Response) => void;
    const pending = new Promise<Response>((resolve) => { finish = resolve; });
    const fetchMock = vi.fn((url: string, request?: RequestInit) => {
      if (url === `/api${path}`) return Promise.resolve(Response.json(BRIDGE_PROJECT));
      if (url === `/api${path}/conversations` && request?.method === "POST") return pending;
      return base(url);
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "New conversation in project" }));
    expect(fetchMock).toHaveBeenCalledWith(`/api${path}/conversations`, expect.objectContaining({ method: "POST" }));
    const trigger = screen.getByRole("button", { name: "Open account settings" });
    const header = trigger.closest("header");
    const main = screen.getByRole("main");
    fireEvent.click(trigger);
    const dialog = await screen.findByRole("dialog", { name: "Settings" });
    expect(header).toHaveAttribute("inert");
    expect(main).toHaveAttribute("inert");
    await act(async () => finish(Response.json({ id: "con_delayed", project_id: BRIDGE_PROJECT.id, title: "Delayed" })));
    expect(fetchMock.mock.calls.some(([url]) => url === "/api/conversations/con_delayed")).toBe(false);
    expect(dialog).toBeVisible();
    expect(window.location.pathname).toBe("/settings");
    act(() => window.history.back());
    await waitFor(() => expect(dialog).not.toBeInTheDocument());
    expect(window.location.pathname).toBe(path);
    expect(header).not.toHaveAttribute("inert");
    expect(main).not.toHaveAttribute("inert");
    expect(trigger).toHaveFocus();
  });

  it("cancels an unfinished Project link when the browser navigates away", async () => {
    workspaceMock.enabled = workspaceMock.projectBridge = true;
    const base = mockCapabilitySession("degraded").getMockImplementation()!;
    let answer!: (response: Response) => void;
    const pending = new Promise<Response>((resolve) => { answer = resolve; });
    vi.stubGlobal("fetch", vi.fn((path: string) => path === `/api/agents/${BRIDGE_AGENT.id}` ? pending : base(path)));
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Open saved Project agent" }));
    act(() => {
      window.history.replaceState(null, "", "/projects");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    await act(async () => answer(Response.json(BRIDGE_AGENT)));
    expect(window.location.pathname).toBe("/projects");
    expect(screen.getByRole("region", { name: "Selected project" })).toBeVisible();
  });

  it.each(["note", "file-backed note"])("re-reads the canonical Project and %s before an explicit agent prefill without writes", async (kind) => {
    workspaceMock.enabled = workspaceMock.projectBridge = true;
    const base = mockCapabilitySession("degraded").getMockImplementation()!;
    const fetchMock = vi.fn<(path: string, options?: RequestInit) => Promise<Response>>((path: string) => {
      const payload = path === `/api/projects/${BRIDGE_PROJECT.id}` ? { ...BRIDGE_PROJECT, name: "Renamed public releases" }
        : path === `/api/projects/${BRIDGE_PROJECT.id}/knowledge/${BRIDGE_KNOWLEDGE.id}` ? { ...BRIDGE_KNOWLEDGE,
          ...(kind === "file-backed note" ? { sources: [{ source_id: "file:owned:text", revision: "1" }] } : {}),
        } : null;
      return payload ? Promise.resolve(new Response(JSON.stringify(payload), { headers: { "Content-Type": "application/json" } })) : base(path);
    }); vi.stubGlobal("fetch", fetchMock); render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Research saved Project entry" }, { timeout: 5000 }));
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("What changed in public releases?"));
    expect(screen.getByRole("option", { name: "Renamed public releases" })).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledWith(`/api/projects/${BRIDGE_PROJECT.id}/knowledge/${BRIDGE_KNOWLEDGE.id}`, expect.objectContaining({ cache: "no-store", signal: expect.any(AbortSignal) }));
    expect(fetchMock.mock.calls.some(([, options]) => options?.method === "POST")).toBe(false);
  });

  it.each(["revision", "closed", "Private", "unsupported source", "stale"])("rejects a canonical %s Knowledge change without overwriting the composer", async (change) => {
    workspaceMock.enabled = workspaceMock.projectBridge = true;
    const base = mockCapabilitySession("degraded").getMockImplementation()!;
    const changed = { ...BRIDGE_KNOWLEDGE,
      ...(change === "revision" ? { revision: 5 } : {}), ...(change === "closed" ? { work_status: "resolved" } : {}),
      ...(change === "unsupported source" ? { sources: [{ source_id: "file:owned:original", revision: "1" }] } : {}), ...(change === "stale" ? { stale: true } : {}),
    };
    vi.stubGlobal("fetch", vi.fn((path: string) => {
      const payload = path === `/api/projects/${BRIDGE_PROJECT.id}` ? { ...BRIDGE_PROJECT, private_required: change === "Private" }
        : path === `/api/projects/${BRIDGE_PROJECT.id}/knowledge/${BRIDGE_KNOWLEDGE.id}` ? changed : null;
      return payload ? Promise.resolve(new Response(JSON.stringify(payload), { headers: { "Content-Type": "application/json" } })) : base(path);
    })); render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Research saved Project entry" }));
    expect(await screen.findByText("This entry changed or is unavailable for an agent task. Refresh and review it before trying again.")).toBeVisible();
    const navigation = within(screen.getByRole("navigation", { name: "Workspaces" }));
    expect(navigation.getByRole("link", { name: "Chat" })).toHaveAttribute("aria-current", "page");
    fireEvent.click(navigation.getByRole("link", { name: "Agents" }));
    expect(screen.queryByRole("textbox", { name: "Task objective" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "New agent" }));
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("");
  });

  it("ignores a late Knowledge prefill after another navigation", async () => {
    workspaceMock.enabled = workspaceMock.projectBridge = true;
    let finish!: (response: Response) => void;
    const base = mockCapabilitySession("degraded").getMockImplementation()!;
    vi.stubGlobal("fetch", vi.fn((path: string) => path.endsWith(`/knowledge/${BRIDGE_KNOWLEDGE.id}`)
      ? new Promise<Response>((resolve) => { finish = resolve; }) : path === `/api/projects/${BRIDGE_PROJECT.id}`
        ? Promise.resolve(new Response(JSON.stringify(BRIDGE_PROJECT), { headers: { "Content-Type": "application/json" } })) : base(path)));
    render(<App />); fireEvent.click(await screen.findByRole("button", { name: "Research saved Project entry" }));
    const navigation = within(screen.getByRole("navigation", { name: "Workspaces" }));
    fireEvent.click(navigation.getByRole("link", { name: "Agents" })); fireEvent.click(navigation.getByRole("link", { name: "Chat" }));
    await act(async () => finish(new Response(JSON.stringify(BRIDGE_KNOWLEDGE), { headers: { "Content-Type": "application/json" } })));
    expect(navigation.getByRole("link", { name: "Chat" })).toHaveAttribute("aria-current", "page");
    fireEvent.click(navigation.getByRole("link", { name: "Agents" }));
    expect(screen.queryByRole("textbox", { name: "Task objective" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "New agent" }));
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("");
  });

  it("prefills a canonical Project without creating and opens the existing agent and Project", async () => {
    workspaceMock.enabled = workspaceMock.projectBridge = true;
    const base = mockCapabilitySession("degraded").getMockImplementation()!;
    const fetchMock = vi.fn<(path: string, options?: RequestInit) => Promise<Response>>((path: string) => {
      const payload = path === `/api/projects/${BRIDGE_PROJECT.id}` ? BRIDGE_PROJECT
        : path === `/api/agents/${BRIDGE_AGENT.id}` ? BRIDGE_AGENT : path === "/api/agents" ? { items: [BRIDGE_AGENT] } : null;
      return payload ? Promise.resolve(new Response(JSON.stringify(payload), { headers: { "Content-Type": "application/json" } })) : base(path);
    }); vi.stubGlobal("fetch", fetchMock); render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Prefill Project agent" }, { timeout: 5000 }));
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Project" })).toHaveValue(BRIDGE_PROJECT.id));
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Preserved Project draft" } });
    const navigation = within(screen.getByRole("navigation", { name: "Workspaces" })); fireEvent.click(navigation.getByRole("link", { name: "Chat" }));
    fireEvent.click(screen.getByRole("button", { name: "Open saved Project agent" }));
    expect(await screen.findByRole("heading", { name: BRIDGE_AGENT.title })).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: `Open Project: ${BRIDGE_PROJECT.name}` }));
    expect(await screen.findByRole("heading", { name: BRIDGE_PROJECT.name })).toBeVisible();
    fireEvent.click(navigation.getByRole("link", { name: "Agents" }));
    fireEvent.click(screen.getByRole("button", { name: "New agent" }));
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("Preserved Project draft");
    expect(fetchMock.mock.calls.some(([, options]) => (options as RequestInit | undefined)?.method === "POST")).toBe(false);
  });

  it("ignores late Project links after the user navigates elsewhere", async () => {
    workspaceMock.enabled = workspaceMock.projectBridge = true;
    let resolve!: (response: Response) => void;
    const base = mockCapabilitySession("degraded").getMockImplementation()!;
    vi.stubGlobal("fetch", vi.fn((path: string) => path === `/api/projects/${BRIDGE_PROJECT.id}` ? new Promise<Response>((done) => { resolve = done; }) : base(path)));
    render(<App />); fireEvent.click(await screen.findByRole("button", { name: "Prefill Project agent" }));
    const navigation = within(screen.getByRole("navigation", { name: "Workspaces" })); fireEvent.click(navigation.getByRole("link", { name: "Agents" })); fireEvent.click(navigation.getByRole("link", { name: "Chat" }));
    await act(async () => resolve(new Response(JSON.stringify(BRIDGE_PROJECT), { headers: { "Content-Type": "application/json" } })));
    expect(navigation.getByRole("link", { name: "Chat" })).toHaveAttribute("aria-current", "page");
    fireEvent.click(navigation.getByRole("link", { name: "Agents" }));
    expect(screen.queryByRole("combobox", { name: "Project" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "New agent" }));
    expect(screen.getByRole("combobox", { name: "Project" })).toHaveValue("");
  });

  it("prefills a Project watch without a write and opens its existing definition before its first check", async () => {
    workspaceMock.enabled = workspaceMock.projectBridge = true;
    const base = mockCapabilitySession("degraded").getMockImplementation()!;
    const fetchMock = vi.fn<(path: string, options?: RequestInit) => Promise<Response>>((path) => {
      const payload = path === `/api/projects/${BRIDGE_PROJECT.id}` ? BRIDGE_PROJECT
        : path === `/api/watches/${BRIDGE_WATCH.id}` ? BRIDGE_WATCH : path === "/api/watches" ? { items: [BRIDGE_WATCH] } : null;
      return payload ? Promise.resolve(new Response(JSON.stringify(payload), { headers: { "Content-Type": "application/json" } })) : base(path);
    }); vi.stubGlobal("fetch", fetchMock); render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Prefill Project watch" }));
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Project" })).toHaveValue(BRIDGE_PROJECT.id));
    fireEvent.change(screen.getByRole("textbox", { name: "Title" }), { target: { value: "Preserved watch draft" } });
    const navigation = within(screen.getByRole("navigation", { name: "Workspaces" })); fireEvent.click(navigation.getByRole("link", { name: "Chat" }));
    fireEvent.click(screen.getByRole("button", { name: "Open saved Project watch" }));
    expect(await screen.findByRole("heading", { name: BRIDGE_WATCH.title })).toBeVisible();
    expect(screen.getByText("No saved checks yet. Run now to establish a baseline, or wait for the first scheduled check.")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Open Project" }));
    expect(await screen.findByRole("heading", { name: BRIDGE_PROJECT.name })).toBeVisible();
    fireEvent.click(navigation.getByRole("link", { name: "Agents" }));
    fireEvent.click(screen.getByRole("button", { name: "Resume draft" }));
    expect(screen.getByRole("textbox", { name: "Title" })).toHaveValue("Preserved watch draft");
    expect(screen.getByRole("combobox", { name: "Project" })).toHaveValue(BRIDGE_PROJECT.id);
    expect(fetchMock.mock.calls.some(([, options]) => options?.method === "POST")).toBe(false);
  });

  it("ignores a late Project watch prefill after another navigation", async () => {
    workspaceMock.enabled = workspaceMock.projectBridge = true;
    let resolve!: (response: Response) => void;
    const base = mockCapabilitySession("degraded").getMockImplementation()!;
    vi.stubGlobal("fetch", vi.fn((path: string) => path === `/api/projects/${BRIDGE_PROJECT.id}` ? new Promise<Response>((done) => { resolve = done; }) : base(path)));
    render(<App />); fireEvent.click(await screen.findByRole("button", { name: "Prefill Project watch" }));
    const navigation = within(screen.getByRole("navigation", { name: "Workspaces" })); fireEvent.click(navigation.getByRole("link", { name: "Agents" })); fireEvent.click(navigation.getByRole("link", { name: "Chat" }));
    await act(async () => resolve(new Response(JSON.stringify(BRIDGE_PROJECT), { headers: { "Content-Type": "application/json" } })));
    expect(navigation.getByRole("link", { name: "Chat" })).toHaveAttribute("aria-current", "page");
    fireEvent.click(navigation.getByRole("link", { name: "Agents" }));
    expect(within(screen.getByRole("navigation", { name: "Agent sections" })).getByRole("button", { name: "Agents" })).toHaveAttribute("aria-current", "page");
    expect(screen.queryByRole("form", { name: "Create watch" })).not.toBeInTheDocument();
  });

  it("prefills Private agents while keeping Private text-watch navigation intact", async () => {
    workspaceMock.enabled = workspaceMock.projectBridge = true;
    const privateProject = { ...BRIDGE_PROJECT, private_required: true, name: "Private records" };
    const privateWatch: PublicWatch = { ...BRIDGE_WATCH, title: "Private notes watch", private_required: true, source_kind: "project_files", source_filename: "notes.md", url: null, project: { ...BRIDGE_WATCH.project!, name: privateProject.name, private_required: true } };
    const base = mockCapabilitySession("degraded").getMockImplementation()!;
    const fetchMock = vi.fn<(path: string, options?: RequestInit) => Promise<Response>>((path) => {
      const payload = path === `/api/projects/${BRIDGE_PROJECT.id}` ? privateProject
        : path === `/api/watches/${BRIDGE_WATCH.id}` ? privateWatch : path === "/api/watches" ? { items: [privateWatch] } : null;
      return payload ? Promise.resolve(new Response(JSON.stringify(payload), { headers: { "Content-Type": "application/json" } })) : base(path);
    });
    vi.stubGlobal("fetch", fetchMock); render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Prefill Project watch" }));
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Watch source" })).toHaveValue("project_file_text"));
    expect(screen.getByRole("combobox", { name: "Project" })).toHaveValue(privateProject.id);
    expect(screen.queryByRole("textbox", { name: "Public page URL" })).not.toBeInTheDocument();
    const navigation = within(screen.getByRole("navigation", { name: "Workspaces" }));
    fireEvent.click(navigation.getByRole("link", { name: "Chat" }));
    fireEvent.click(screen.getByRole("button", { name: "Open saved Project watch" }));
    expect(await screen.findByRole("heading", { name: privateWatch.title })).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Open Project" }));
    expect(await screen.findByRole("heading", { name: privateProject.name })).toBeVisible();
    expect(screen.getByRole("tab", { name: "Agents" })).toBeVisible();
    expect(screen.getByRole("tab", { name: "Watches" })).toBeVisible();
    fireEvent.click(navigation.getByRole("link", { name: "Chat" }));
    fireEvent.click(screen.getByRole("button", { name: "Prefill Project agent" }));
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Project" })).toHaveValue(privateProject.id));
    expect(screen.getByText("Local models and tools. Web access is unavailable.")).toBeVisible();
    expect(navigation.getByRole("link", { name: "Agents" })).toHaveAttribute("aria-current", "page");
    expect(fetchMock.mock.calls.some(([, options]) => options?.method === "POST")).toBe(false);
  });

  it("ignores a late saved-watch read after the user leaves its Project", async () => {
    workspaceMock.enabled = workspaceMock.projectBridge = true;
    let resolve!: (response: Response) => void;
    let signal: AbortSignal | null | undefined;
    const base = mockCapabilitySession("degraded").getMockImplementation()!;
    vi.stubGlobal("fetch", vi.fn((path: string, options?: RequestInit) => {
      if (path === `/api/watches/${BRIDGE_WATCH.id}`) {
        signal = options?.signal;
        return new Promise<Response>((done) => { resolve = done; });
      }
      return base(path);
    }));
    render(<App />); fireEvent.click(await screen.findByRole("button", { name: "Open saved Project watch" }));
    const navigation = within(screen.getByRole("navigation", { name: "Workspaces" }));
    fireEvent.click(navigation.getByRole("link", { name: "Agents" }));
    expect(signal?.aborted).toBe(true);
    await act(async () => resolve(new Response(JSON.stringify(BRIDGE_WATCH), { headers: { "Content-Type": "application/json" } })));
    expect(within(screen.getByRole("navigation", { name: "Agent sections" })).getByRole("button", { name: "Agents" })).toHaveAttribute("aria-current", "page");
    expect(screen.queryByRole("heading", { name: BRIDGE_WATCH.title })).not.toBeInTheDocument();
  });

  it.each(["mismatched", "unavailable"] as const)("rejects a %s canonical Project watch link", async (reason) => {
    workspaceMock.enabled = workspaceMock.projectBridge = true;
    const base = mockCapabilitySession("degraded").getMockImplementation()!;
    const fetchMock = vi.fn((path: string) => {
      const payload = path === `/api/projects/${BRIDGE_PROJECT.id}` ? { ...BRIDGE_PROJECT, private_required: true }
        : path === `/api/watches/${BRIDGE_WATCH.id}` ? { ...BRIDGE_WATCH, project: { ...BRIDGE_WATCH.project!, id: reason === "mismatched" ? "other-project" : BRIDGE_PROJECT.id, available: reason !== "unavailable" } } : null;
      return payload ? Promise.resolve(new Response(JSON.stringify(payload), { headers: { "Content-Type": "application/json" } })) : base(path);
    }); vi.stubGlobal("fetch", fetchMock); render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Open saved Project watch" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("no longer available in this Project");
    expect(within(screen.getByRole("navigation", { name: "Workspaces" })).getByRole("link", { name: "Chat" })).toHaveAttribute("aria-current", "page");
  });

  it.each(["message", "file", "pdf", "video", "agent", "knowledge"] as const)("follows a Search %s into its existing workspace after revalidating the source", async (variant) => {
    workspaceMock.enabled = workspaceMock.projectBridge = true;
    const base = mockCapabilitySession("degraded").getMockImplementation()!;
    const kind = variant === "pdf" || variant === "video" ? "file" : variant;
    const pdf = variant === "pdf";
    const video = variant === "video";
    const target: SearchTarget = kind === "message" ? { kind, conversation_id: "saved-chat", message_id: "saved-message", sequence: 2 }
      : kind === "file" ? { kind, file_id: "saved-file", artifact: video ? "transcript" : "text" }
      : kind === "agent" ? { kind, task_id: BRIDGE_AGENT.id, step_id: "review" }
      : { kind, project_id: BRIDGE_PROJECT.id, entry_id: "note" };
    const result = { id: "match", source_id: "source", kind, revision: "saved", title: "Matching work", excerpt: "local text", highlights: [], offset: 0,
      updated_at: BRIDGE_PROJECT.updated_at, project_id: null, private_required: false, availability: "available", target,
      ...(pdf ? { location: { kind: "pdf_page", page: 2, offset: 10 } } : video ? { location: { kind: "media_time", seconds: 10.75, offset: 10 } } : {}) };
    const file = { id: "saved-file", filename: pdf ? "Linked file.pdf" : video ? "Linked file.mp4" : "Linked file.txt", kind: video ? "video" : "text", mime: pdf ? "application/pdf" : video ? "video/mp4" : "text/plain", bytes: 12,
      uploaded_at: BRIDGE_PROJECT.created_at, chunks: 1, status: "ready", failure_reason: "", duration_s: video ? 60 : 0, summary: "", source_freed_at: "", leased_at: "", source_url: "", transcript_source: "", fetch_downloaded_bytes: 0, fetch_total_bytes: 0 };
    const source = { ...result, text: "Canonical local text", total_chars: 20, next_offset: null,
      ...(pdf ? { location: { kind: "pdf_page", page: 3, offset: 10 } } : video ? { location: { kind: "media_time", seconds: 12.25, offset: 10 } } : {}) };
    const fetchMock = vi.fn<(path: string, options?: RequestInit) => Promise<Response>>((path) => {
      const payload = path.startsWith("/api/search/source?") ? source
        : path === "/api/search" ? { items: [result], next_cursor: null, warnings: [], partial: false, indexing: false }
        : path === "/api/conversations/saved-chat" ? { id: "saved-chat", title: "Saved chat", default_model_id: "auto", default_mode: "auto", project_id: null, private_required: false, archived_at: null }
        : path === `/api/agents/${BRIDGE_AGENT.id}` ? BRIDGE_AGENT
        : path === `/api/projects/${BRIDGE_PROJECT.id}` ? BRIDGE_PROJECT
        : path === "/api/files/saved-file" ? file
        : path === "/api/files" ? { items: [file], total_bytes: 12, limits: { max_user_bytes: 1000, allowed_extensions: [pdf ? ".pdf" : ".txt"], fetch_hosts: [] } }
        : path === "/api/files/saved-file/preview" && pdf ? { id: file.id, filename: file.filename, kind: "pdf", format: "pdf", page_count: 4, truncated: false }
        : path.startsWith("/api/files/saved-file/text") ? { id: file.id, text: "Linked file text", offset: 0, next_offset: null, total_chars: 16 }
        : null;
      return payload ? Promise.resolve(new Response(JSON.stringify(payload), { headers: { "Content-Type": "application/json" } })) : base(path);
    });
    vi.stubGlobal("fetch", fetchMock); render(<App />);
    await screen.findByText("Workspace ready");
    fireEvent.click(screen.getByRole("button", { name: "Open Search" }));
    fireEvent.change(screen.getByRole("searchbox", { name: "Search your content" }), { target: { value: "local" } });
    fireEvent.submit(screen.getByRole("search"));
    const resultAction = pdf ? "Open PDF page 2 match" : video ? "Open transcript match at 0:10" : kind === "file" ? "Open saved text" : `Open ${kind === "message" ? "chat" : kind}`;
    fireEvent.click(await screen.findByRole("button", { name: `${resultAction}: Matching work` }));
    if (pdf) {
      expect(screen.queryByRole("button", { name: "Back to search results" })).not.toBeInTheDocument();
    } else {
      const label = video ? "Open at 0:12" : kind === "message" ? "Open conversation" : kind === "knowledge" ? "Open Project" : `Open ${kind}`;
      fireEvent.click(await screen.findByRole("button", { name: label }));
    }
    if (kind === "message") expect(await screen.findByText("Opened conversation saved-chat at saved-message")).toBeVisible();
    if (kind === "knowledge") expect(await screen.findByRole("heading", { name: BRIDGE_PROJECT.name })).toBeVisible();
    if (kind === "agent") expect(await screen.findByRole("heading", { name: BRIDGE_AGENT.title })).toBeVisible();
    const expectedPath = kind === "message" ? "/chat/saved-chat" : kind === "agent" ? `/agents/${BRIDGE_AGENT.id}`
      : kind === "knowledge" ? `/projects/${BRIDGE_PROJECT.id}` : "/files";
    await waitFor(() => expect(window.location.pathname).toBe(expectedPath));
    if (variant === "file") {
      expect(await screen.findByRole("heading", { name: file.filename })).toBeVisible();
      expect(screen.getByRole("button", { name: "Transcript" })).toHaveAttribute("aria-pressed", "true");
      expect(await screen.findByText("Linked file text")).toBeVisible();
    }
    if (pdf) {
      const files = within(await screen.findByRole("dialog", { name: "Your files" }));
      const page = await files.findByRole("region", { name: "PDF page 3" });
      expect(page.querySelector("img")).toHaveAttribute("src", "/api/files/saved-file/preview/pages/3");
      expect(files.queryByRole("region", { name: "PDF page 1" })).not.toBeInTheDocument();
    }
    if (video) {
      vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined);
      vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => undefined);
      const player = await screen.findByLabelText<HTMLVideoElement>("Video player for Linked file.mp4");
      expect(screen.getByRole("button", { name: "Player" })).toHaveAttribute("aria-pressed", "true");
      expect(player).toHaveAttribute("src", "/api/files/saved-file/media");
      expect(player.currentTime).toBe(0);
      fireEvent.loadedMetadata(player);
      expect(player.currentTime).toBe(12.25);
      expect(player.paused).toBe(true);
      fireEvent.click(screen.getByRole("button", { name: "Close files" }));
      await waitFor(() => expect(window.location.pathname).toBe("/chat"));
    }
    const sourceRequests = fetchMock.mock.calls.filter(([path]) => path.startsWith("/api/search/source?"));
    expect(sourceRequests).toHaveLength(pdf ? 1 : 2);
    if (pdf || video) {
      for (const [path] of sourceRequests) expect(path).toContain("location_offset=10");
    }
    expect(screen.queryByRole("complementary", { name: "Search" })).not.toBeInTheDocument();
    expect(fetchMock.mock.calls.filter(([, options]) => options?.method === "POST").map(([path]) => path)).toEqual(["/api/search"]);
  });

  it("opens Agents history as a primary workspace while preserving Chat and an explicitly opened draft", async () => {
    workspaceMock.enabled = true;
    mockCapabilitySession("degraded");
    render(<App />);
    const chat = await screen.findByText("Workspace ready", {}, { timeout: 5000 });
    const workspaceNavigation = screen.getByRole("navigation", { name: "Workspaces" });
    expect(document.querySelector(".topbar")).toContainElement(workspaceNavigation);
    const navigation = within(workspaceNavigation);
    fireEvent.click(navigation.getByRole("link", { name: "Agents" }));
    expect(screen.getByRole("heading", { name: "Agents", level: 1 })).toBeVisible();
    expect(window.location.pathname).toBe("/agents");
    expect(screen.queryByRole("textbox", { name: "Task objective" })).not.toBeInTheDocument();
    expect(chat).not.toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "New agent" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Keep this Agent draft" } });
    fireEvent.click(navigation.getByRole("link", { name: "Chat" }));
    expect(screen.getByText("Workspace ready")).toBe(chat);
    expect(chat).toBeVisible();
    fireEvent.click(navigation.getByRole("link", { name: "Agents" }));
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("Keep this Agent draft");
    expect(window.location.pathname).toBe("/agents/new");
    const length = window.history.length;
    fireEvent.click(navigation.getByRole("link", { name: "Agents" }));
    expect(window.history.length).toBe(length);
  });

  it("opens a Search sidebar beside Chat and reads the matching source inside it", async () => {
    workspaceMock.enabled = true;
    const baseFetch = mockCapabilitySession("degraded");
    const result = {
      id: "message:one", source_id: "message:one", kind: "message", revision: "saved-revision",
      title: "Saved decision", excerpt: "Choose heliotrope for the border.",
      highlights: [{ start: 7, end: 17 }], offset: 200,
      updated_at: "2026-10-29T12:00:00Z", project_id: null,
      private_required: false, availability: "available",
      target: { kind: "message", conversation_id: "conversation", message_id: "one", sequence: 9 },
    };
    vi.stubGlobal("fetch", vi.fn(async (path: string) => {
      if (path.startsWith("/api/search/source?")) return new Response(JSON.stringify({
        source_id: result.source_id, revision: result.revision, kind: result.kind, title: result.title,
        text: "Choose heliotrope for the border. Here is the saved source context.",
        offset: 200, next_offset: null, total_chars: 265,
        target: result.target, availability: "available", private_required: false,
      }), { headers: { "Content-Type": "application/json" } });
      if (path === "/api/search") return new Response(JSON.stringify({
        items: [result], next_cursor: null, partial: false, indexing: false, warnings: [],
      }), { headers: { "Content-Type": "application/json" } });
      return baseFetch(path);
    }));
    render(<App />);
    const chat = await screen.findByText("Workspace ready", {}, { timeout: 5000 });
    const navigation = within(screen.getByRole("navigation", { name: "Workspaces" }));
    const launcher = screen.getByRole("button", { name: "Open Search" });
    expect(navigation.getByRole("button", { name: "Open Search" })).toBe(launcher);
    expect(document.querySelector(".topbar")).toContainElement(launcher);
    expect(document.querySelector(".app-search-edge-tab")).not.toBeInTheDocument();
    expect(launcher).toHaveTextContent("Search");
    expect(launcher.querySelector("svg")).not.toBeInTheDocument();
    expect(launcher).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(launcher);
    const panel = screen.getByRole("complementary", { name: "Search" });
    expect(chat).toBeVisible();
    expect(navigation.getByRole("link", { name: "Chat" })).toHaveAttribute("aria-current", "page");
    expect(launcher).toHaveAttribute("aria-expanded", "true");
    expect(launcher).toBeVisible();
    expect(panel).toHaveAttribute("id", launcher.getAttribute("aria-controls"));
    await waitFor(() => expect(screen.getByRole("searchbox", { name: "Search your content" })).toHaveFocus());
    fireEvent.change(within(panel).getByRole("searchbox"), { target: { value: "heliotrope" } });
    fireEvent.submit(within(panel).getByRole("search"));
    fireEvent.click(await screen.findByRole("button", { name: "Open chat: Saved decision" }));
    const source = await within(panel).findByRole("region", { name: "Saved decision" });
    await waitFor(() => expect(within(source).getByLabelText("Saved source text")).toHaveTextContent("Here is the saved source context."));
    expect(source.querySelector("mark")).toHaveTextContent("heliotrope");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    fireEvent.keyDown(within(source).getByRole("button", { name: "Back to search results" }), { key: "Escape" });
    expect(source).not.toBeInTheDocument();
    fireEvent.keyDown(within(panel).getByRole("searchbox"), { key: "Escape" });
    expect(panel).not.toBeVisible();
    await waitFor(() => expect(launcher).toHaveFocus());
    expect(chat).toBeVisible();
    fireEvent.click(launcher);
    expect(screen.getByRole("searchbox", { name: "Search your content" })).toHaveValue("heliotrope");
    fireEvent.click(launcher);
    expect(panel).not.toBeVisible();
  });

  it("searches beside Agents without losing its current workspace or draft", async () => {
    workspaceMock.enabled = true;
    const fetchMock = mockCapabilitySession("degraded");
    render(<App />);
    await screen.findByText("Workspace ready", {}, { timeout: 5000 });
    const navigation = within(screen.getByRole("navigation", { name: "Workspaces" }));
    fireEvent.click(navigation.getByRole("link", { name: "Agents" }));
    fireEvent.click(screen.getByRole("button", { name: "New agent" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Task objective" }), { target: { value: "Keep this agent draft" } });
    fireEvent.click(screen.getByRole("button", { name: "Open Search" }));
    const panel = screen.getByRole("complementary", { name: "Search" });
    fireEvent.change(within(panel).getByRole("searchbox"), { target: { value: "  trees in Minecraft  " } });
    fireEvent.submit(within(panel).getByRole("search"));
    expect(await screen.findByRole("heading", { name: "Results for “trees in Minecraft”" })).toBeVisible();
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith("/api/search", expect.objectContaining({
      method: "POST", body: JSON.stringify({ q: "trees in Minecraft", kind: "all", archived: "all" }),
    })));
    expect(screen.getByRole("searchbox", { name: "Search your content" })).toHaveValue("  trees in Minecraft  ");
    expect(navigation.getByRole("link", { name: "Agents" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("Keep this agent draft");
    fireEvent.click(within(panel).getByRole("button", { name: "Collapse Search" }));
    expect(screen.getByRole("textbox", { name: "Task objective" })).toHaveValue("Keep this agent draft");
  });

  it("uses a modal Search drawer on narrow screens and restores launcher focus after dismissal", async () => {
    workspaceMock.enabled = true;
    vi.stubGlobal("matchMedia", vi.fn((query: string) => ({
      matches: query.includes("1279"), media: query, onchange: null,
      addEventListener: vi.fn(), removeEventListener: vi.fn(), dispatchEvent: vi.fn(),
    })));
    mockCapabilitySession("degraded");
    render(<App />);
    const chat = await screen.findByText("Workspace ready", {}, { timeout: 5000 });
    const launcher = screen.getByRole("button", { name: "Open Search" });
    fireEvent.click(launcher);
    const panel = screen.getByRole("dialog", { name: "Search" });
    expect(launcher).toBeVisible();
    expect(panel).toHaveAttribute("aria-modal", "true");
    expect(document.querySelector(".app-primary-workspaces")).toHaveAttribute("inert");
    expect(document.querySelector(".topbar")).toHaveAttribute("inert");
    await waitFor(() => expect(within(panel).getByRole("searchbox")).toHaveFocus());
    fireEvent.click(screen.getByRole("button", { name: "Dismiss Search" }));
    expect(panel).not.toBeVisible();
    expect(document.querySelector(".app-primary-workspaces")).not.toHaveAttribute("inert");
    expect(document.querySelector(".topbar")).not.toHaveAttribute("inert");
    await waitFor(() => expect(launcher).toHaveFocus());
    expect(chat).toBeVisible();
  });

  it("closes portalled Chat pickers and releases Escape when Agents opens", async () => {
    const conversation = {
      id: "con_visibility", title: "Visibility boundary", default_mode: "auto", default_model_id: "auto",
      created_at: "2026-10-28T16:00:00Z", updated_at: "2026-10-28T16:00:00Z", last_message_at: "2026-10-28T16:00:00Z", archived_at: null,
    };
    vi.stubGlobal("fetch", vi.fn(async (path: string) => {
      const payload = path === "/api/me" ? {
        id: "usr_example", email: "alice@example.com", display_name: "Alice", role: "user", status: "active", groups: ["users"], auth_provider: "cloudflare_access",
      } : path === "/api/me/preferences" ? DEFAULT_PREFERENCES
        : path.startsWith("/api/conversations?") ? { items: [conversation], next_cursor: null }
        : path === "/api/conversations/con_visibility" ? conversation
        : collectionPayload(path);
      return new Response(JSON.stringify(payload), { headers: { "Content-Type": "application/json" } });
    }));
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Audrey model" }, { timeout: 5000 }));
    expect(screen.getByRole("dialog", { name: "Choose an Audrey model" })).toBeVisible();
    // click alone deliberately omits pointerdown/focus: visibility must close the body portal.
    fireEvent.click(within(screen.getByRole("navigation", { name: "Workspaces" })).getByRole("link", { name: "Agents" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Choose an Audrey model" })).not.toBeInTheDocument());
    const escape = new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true });
    document.dispatchEvent(escape);
    expect(escape.defaultPrevented).toBe(false);
    fireEvent.click(within(screen.getByRole("navigation", { name: "Workspaces" })).getByRole("link", { name: "Chat" }));
    expect(screen.getByRole("button", { name: "Audrey model" })).toBeVisible();
    expect(screen.queryByRole("dialog", { name: "Choose an Audrey model" })).not.toBeInTheDocument();
  });

  it("shows the Cloudflare account check beneath the centered Audrey Auto portrait", () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>(() => undefined)));

    render(<App />);

    const loader = screen.getByRole("status", { name: "Processing Cloudflare Authentication" });
    expect(loader).toHaveClass("audrey-loader-fullscreen");
    expect(loader.querySelector("strong")).toHaveTextContent("Processing Cloudflare Authentication");
    expect(loader.querySelector(".audrey-loader-copy > span")).toHaveTextContent("Please wait...");
    expect(loader.querySelector(".audrey-loading-orbit")).toBeInTheDocument();
    expect(loader.querySelector("img")).toHaveAttribute(
      "src",
      expect.stringContaining("audrey2.png"),
    );
    expect(screen.queryByText("Checking session…")).not.toBeInTheDocument();
    expect(screen.queryByText("A quieter place to think.")).not.toBeInTheDocument();
  });

  it("holds a newly authenticated account at the approval boundary", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({
      id: "usr_pending",
      email: "alice@example.com",
      display_name: "Alice Example",
      role: "user",
      status: "pending",
      groups: [],
      auth_provider: "cloudflare_access",
    }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    }));
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    expect(await screen.findByRole("heading", { name: "Approval is pending" })).toBeVisible();
    expect(screen.getByText("alice@example.com")).toBeVisible();
    expect(screen.queryByRole("banner")).not.toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledOnce();
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/me",
      expect.objectContaining({ credentials: "same-origin" }),
    );
  });

  it("keeps administration reachable when every model is disabled", async () => {
    const fetchMock = vi.fn().mockImplementation((path: string) => {
      const payload = path === "/api/me"
        ? {
            id: "usr_admin",
            email: "admin@example.com",
            display_name: "Admin User",
            role: "admin",
            status: "active",
            groups: ["admins", "users"],
            auth_provider: "cloudflare_access",
          }
        : path === "/api/me/preferences"
          ? DEFAULT_PREFERENCES
          : { items: [] };
      return Promise.resolve(new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }));
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    expect(await screen.findByRole("heading", { name: "No models available" }, { timeout: 5000 })).toBeVisible();
    expect(await screen.findByText("Status unavailable")).toBeVisible();
    expect(screen.getByRole("button", { name: "Admin Panel" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Add files to My Files" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "New conversation" })).toBeDisabled();
  });

  it("loads the current same-origin Audrey identity", async () => {
    const fetchMock = vi.fn().mockImplementation((path: string, request?: RequestInit) => {
      const payload = path === "/api/me"
        ? {
            id: "usr_example",
            email: "alice@example.com",
            display_name: "Alice Example",
            role: "user",
            status: "active",
            groups: ["users"],
            auth_provider: "cloudflare_access",
          }
        : path === "/api/me/preferences"
          ? DEFAULT_PREFERENCES
          : path === "/api/conversations" && request?.method === "POST"
            ? {
                id: "con_new",
                title: "New conversation",
                default_mode: "auto",
                default_model_id: "auto",
                created_at: "2026-09-01T00:00:00+00:00",
                updated_at: "2026-09-01T00:00:00+00:00",
                last_message_at: null,
                archived_at: null,
              }
            : collectionPayload(path);
      return Promise.resolve(
        new Response(JSON.stringify(payload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    const identity = await screen.findByLabelText("Signed in user");
    const toolsAndSkills = await screen.findByRole("button", {
      name: "Tools and skills: Automatic",
    });
    fireEvent.click(toolsAndSkills);
    const skillPicker = screen.getByRole("dialog", {
      name: "Choose how Audrey uses tools",
    });
    expect(skillPicker).toHaveTextContent(
      "Audrey chooses the available tools when they are useful.",
    );
    const videoSkill = screen.getByRole("button", {
      name: /Video analysis/u,
    });
    expect(videoSkill).toBeEnabled();
    expect(videoSkill).toHaveTextContent(DEFAULT_SKILLS[0].description);
    fireEvent.click(videoSkill);
    expect(
      screen.getByRole("button", { name: "Tools and skills: Video analysis" }),
    ).toBeVisible();
    expect(screen.getByRole("link", { name: "Audrey home" })).toContainElement(
      document.querySelector(".brand-wordmark img"),
    );
    expect(document.querySelector(".brand-wordmark img")).toHaveAttribute(
      "src",
      expect.stringContaining("builtryte-wordmark.png"),
    );
    expect(document.querySelector("#light-wordmark-on-dark feColorMatrix")).toHaveAttribute(
      "values",
      expect.stringContaining("0.843"),
    );
    expect(identity).toHaveTextContent("Alice");
    expect(identity).not.toHaveTextContent("Example");
    expect(screen.getByRole("button", { name: "Add files to My Files" })).toBeVisible();
    expect(screen.queryByText("Authenticated")).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Log out" })).toHaveAttribute(
      "href",
      "/cdn-cgi/access/logout",
    );
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/me",
      expect.objectContaining({ credentials: "same-origin" }),
    );
  });

  it("dismisses file shortcuts and opens the library on the next activation or from the dropdown", async () => {
    workspaceMock.enabled = true;
    mockCapabilitySession("degraded");
    vi.stubGlobal("innerWidth", 1440);
    render(<App />);

    const trigger = await screen.findByRole("button", { name: "Add files to My Files" });
    trigger.focus();
    fireEvent.click(trigger);
    const quickAdd = screen.getByRole("button", { name: "Quick add files" });
    expect(trigger).toHaveAttribute("aria-expanded", "true");
    expect(trigger).toHaveFocus();
    quickAdd.focus();
    fireEvent.keyDown(quickAdd, { key: "Escape" });
    expect(trigger).toHaveAttribute("aria-expanded", "false");
    expect(trigger).toHaveFocus();

    fireEvent.click(trigger);
    fireEvent.pointerDown(screen.getByRole("link", { name: "Agents" }));
    expect(trigger).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("dialog", { name: "Your files" })).not.toBeInTheDocument();

    fireEvent.click(trigger);
    fireEvent.click(trigger);
    fireEvent.click(await screen.findByRole("button", { name: "Close files" }));
    await waitFor(() => expect(window.location.pathname).toBe("/chat"));
    expect(trigger).toHaveFocus();
    expect(trigger).toHaveAttribute("aria-expanded", "false");

    fireEvent.click(trigger);
    fireEvent.click(screen.getByRole("button", { name: "Open My Files" }));
    expect(await screen.findByRole("dialog", { name: "Your files" })).toBeVisible();
  });

  it("opens the native multiple-file picker and carries its selection to the library", async () => {
    workspaceMock.enabled = true;
    mockCapabilitySession("degraded");
    render(<App />);

    const trigger = await screen.findByRole("button", { name: "Add files to My Files" });
    fireEvent.click(trigger);
    const picker = screen.getByLabelText<HTMLInputElement>("Quick add files from your device");
    const pickerClick = vi.spyOn(picker, "click");
    fireEvent.click(screen.getByRole("button", { name: "Quick add files" }));
    expect(pickerClick).toHaveBeenCalledOnce();
    expect(picker).toHaveAttribute("multiple");

    fireEvent.change(picker, { target: { files: [] } });
    expect(trigger).toHaveAttribute("aria-expanded", "true");
    expect(screen.queryByRole("dialog", { name: "Your files" })).not.toBeInTheDocument();

    fireEvent.change(picker, { target: { files: [
      new File(["alpha"], "alpha.bin"),
      new File(["beta"], "beta.bin"),
    ] } });
    const dialog = await screen.findByRole("dialog", { name: "Your files" });
    expect(await within(dialog).findByText(/^alpha\.bin: skipped/u)).toBeVisible();
    expect(within(dialog).getByText(/^beta\.bin: skipped/u)).toBeVisible();
    expect(trigger).toHaveAttribute("aria-expanded", "false");
    expect(picker.value).toBe("");
    expect(window.history.state).toEqual({ audreyReturnTo: "/chat" });
    act(() => window.history.back());
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    act(() => window.history.forward());
    const reopened = await screen.findByRole("dialog", { name: "Your files" });
    await within(reopened).findByRole("button", { name: "Add files" });
    expect(within(reopened).queryByText(/alpha\.bin|beta\.bin/u)).not.toBeInTheDocument();
  });

  it.each(["user", "admin"] as const)(
    "opens files and role-scoped administration from the mobile menu for a %s",
    async (role) => {
      vi.stubGlobal("innerWidth", 390);
      vi.stubGlobal("matchMedia", vi.fn((query: string) => ({
        matches: query === "(max-width: 1100px)",
        media: query,
        onchange: null,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      })));
      vi.stubGlobal("fetch", vi.fn().mockImplementation((path: string, request?: RequestInit) => {
        const payload = path === "/api/me"
          ? {
              id: "usr_example",
              email: "alice@example.com",
              display_name: "Alice",
              role,
              status: "active",
              groups: role === "admin" ? ["admins", "users"] : ["users"],
              auth_provider: "cloudflare_access",
            }
          : path === "/api/me/preferences"
            ? DEFAULT_PREFERENCES
            : path === "/api/conversations" && request?.method === "POST"
              ? {
                  id: "con_mobile",
                  title: "New conversation",
                  default_mode: "auto",
                  default_model_id: "auto",
                  created_at: "2026-09-01T00:00:00+00:00",
                  updated_at: "2026-09-01T00:00:00+00:00",
                  last_message_at: null,
                  archived_at: null,
                }
              : collectionPayload(path);
        return Promise.resolve(new Response(JSON.stringify(payload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }));
      }));
      render(<App />);

      const toggle = await screen.findByRole("button", { name: "Menu" });
      const topbar = toggle.closest("header");
      expect(toggle).toHaveAttribute("id", "app-mobile-menu-toggle");
      expect(document.querySelector(".topbar-mobile-menu")).toContainElement(toggle);
      expect(document.querySelector(".topbar-mobile-new-chat")).toContainElement(
        screen.getByRole("button", { name: "New chat" }),
      );

      fireEvent.click(toggle);
      const navigation = screen.getByRole("dialog", { name: "Conversations" });
      const actions = within(navigation);
      expect(actions.getByText("Alice - My chats", { exact: true })).toHaveClass("drawer-user-name");
      expect(actions.queryByText("Search titles", { exact: true })).not.toBeInTheDocument();
      expect(actions.queryByText(/Swipe right to/u)).not.toBeInTheDocument();
      expect(actions.getByRole("searchbox", { name: "Search titles" }))
        .toHaveAttribute("placeholder", "Search conversations");
      expect(actions.getByRole("button", { name: "Active" })).toBeVisible();
      expect(actions.getByRole("button", { name: "Archived" })).toBeVisible();
      expect(actions.queryByRole("button", { name: "Open account settings" })).not.toBeInTheDocument();
      const footer = within(actions.getByRole("group", { name: "Account actions" }));
      expect(footer.getByRole("link", { name: "Log out" })).toHaveAttribute("href", "/cdn-cgi/access/logout");
      expect(footer.queryByRole("button", { name: "Admin Panel" }) !== null).toBe(role === "admin");
      const filesButton = footer.getByRole("button", { name: "My Files" });
      expect(filesButton.querySelector("svg")).toBeInTheDocument();
      fireEvent.click(filesButton);
      expect(toggle).toHaveAttribute("aria-expanded", "false");
      const files = await screen.findByRole("dialog", { name: "Your files" });
      expect(topbar).not.toContainElement(files);
      fireEvent.click(screen.getByRole("button", { name: "Close files" }));
      await waitFor(() => expect(window.location.pathname).toMatch(/^\/chat\//u));
      expect(toggle).toHaveFocus();

      if (role === "admin") {
        fireEvent.click(toggle);
        fireEvent.click(actions.getByRole("button", { name: "Admin Panel" }));
        expect(toggle).toHaveAttribute("aria-expanded", "false");
        const administration = await screen.findByRole("dialog", { name: "Access control" });
        expect(window.location.pathname).toBe("/admin");
        expect(topbar).not.toContainElement(administration);
        fireEvent.click(screen.getByRole("button", { name: "Close administration" }));
        await waitFor(() => expect(window.location.pathname).toMatch(/^\/chat\//u));
        expect(toggle).toHaveFocus();
      }
    },
  );

  it("keeps degraded capabilities out of the workspace header", async () => {
    const fetchMock = vi.fn().mockImplementation((path: string) => {
      const payload = path === "/api/me"
        ? {
            id: "usr_example",
            email: "alice@example.com",
            display_name: "Alice",
            role: "user",
            status: "active",
            groups: ["users"],
            auth_provider: "cloudflare_access",
          }
        : path === "/api/me/preferences"
          ? DEFAULT_PREFERENCES
          : path === "/api/capabilities"
            ? {
                status: "degraded",
                generated_at: "2026-09-16T12:00:00+00:00",
                chat: { status: "available" },
                tools: { status: "degraded" },
                knowledge: { status: "available" },
                skills: { status: "disabled" },
              }
            : collectionPayload(path);
      return Promise.resolve(new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }));
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    expect(await screen.findByLabelText("Signed in user")).toBeVisible();
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
      "/api/capabilities",
      expect.objectContaining({ credentials: "same-origin" }),
    ));
    expect(screen.queryByText("Some features degraded")).not.toBeInTheDocument();
  });

  it("omits generic degradation from all native session surfaces", async () => {
    workspaceMock.enabled = true;
    const fetchMock = mockCapabilitySession("degraded");
    render(<App />);

    expect(await screen.findByText("Workspace ready")).toBeVisible();
    await waitFor(() => expect(fetchMock.mock.calls.some(([path]) => path === "/api/capabilities")).toBe(true));
    expect(screen.getByRole("group", { name: "Session controls" })).toBeInTheDocument();
    expect(screen.getByRole("group", { name: "Menu actions" })).toBeInTheDocument();
    expect(screen.getByRole("group", { name: "Account actions" })).toBeInTheDocument();
    expect(screen.queryByText("Some features degraded")).not.toBeInTheDocument();
    expect(screen.queryByTitle(/Knowledge:/)).not.toBeInTheDocument();
  });

  it.each([
    ["unavailable", "Models offline"],
    ["missing", "Status unavailable"],
  ] as const)("keeps %s health visible", async (health, label) => {
    workspaceMock.enabled = true;
    mockCapabilitySession(health);
    render(<App />);

    expect(await screen.findByText("Workspace ready")).toBeVisible();
    expect(await screen.findAllByText(label)).toHaveLength(2);
  });

  it("holds through multiple transient Access bootstrap rejections", async () => {
    let identityReads = 0;
    window.history.replaceState({}, "", "/?__cf_access_message=logged_out&kept=yes#chat");
    const fetchMock = vi.fn().mockImplementation((path: string) => {
      if (path === "/api/me") {
        identityReads += 1;
        if (identityReads <= 3) {
          return Promise.resolve(
            new Response(JSON.stringify({ detail: "Missing bearer token." }), {
              status: 401,
              headers: { "Content-Type": "application/json" },
            }),
          );
        }
        return Promise.resolve(
          new Response(JSON.stringify({
            id: "usr_example",
            email: "alice@example.com",
            display_name: "Alice Example",
            role: "user",
            status: "active",
            groups: ["users"],
            auth_provider: "cloudflare_access",
          }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (path === "/api/me/preferences") {
        return Promise.resolve(
          new Response(JSON.stringify(DEFAULT_PREFERENCES), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify(collectionPayload(path)), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    expect(screen.getByRole("status", { name: "Processing Cloudflare Authentication" })).toHaveTextContent(
      "Processing Cloudflare Authentication",
    );
    expect(screen.queryByRole("banner")).not.toBeInTheDocument();

    const identity = await screen.findByLabelText(
      "Signed in user",
      undefined,
      { timeout: 7000 },
    );
    expect(identity).toHaveTextContent("Alice");
    expect(identityReads).toBe(4);
    expect(screen.queryByText("A quieter place to think.")).not.toBeInTheDocument();
    expect(window.location.search).toBe("?kept=yes");
    expect(window.location.hash).toBe("#chat");
    expect(window.location.href).not.toContain("__cf_access_message");
  });

  it("keeps checking through 45 seconds without requiring a manual retry", async () => {
    vi.useFakeTimers();
    window.history.replaceState({}, "", "/?__cf_access_message=logged_out");
    let identityReads = 0;
    const fetchMock = vi.fn().mockImplementation((path: string) => {
      if (path === "/api/me") {
        identityReads += 1;
        if (identityReads < 9) {
          return Promise.resolve(new Response(JSON.stringify({ detail: "Not authenticated." }), {
            status: 401,
            headers: { "Content-Type": "application/json" },
          }));
        }
        return Promise.resolve(new Response(JSON.stringify({
          id: "usr_example",
          email: "alice@example.com",
          display_name: "Alice Example",
          role: "user",
          status: "active",
          groups: ["users"],
          auth_provider: "cloudflare_access",
        }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }));
      }
      const payload = path === "/api/me/preferences"
        ? DEFAULT_PREFERENCES
        : collectionPayload(path);
      return Promise.resolve(new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }));
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(30_000);
    });
    expect(identityReads).toBe(7);
    expect(screen.getByRole("status", { name: "Processing Cloudflare Authentication" })).toBeVisible();
    expect(screen.queryByRole("button", { name: "Retry session" })).not.toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(7_500);
    });
    expect(identityReads).toBe(8);
    expect(screen.queryByRole("button", { name: "Retry session" })).not.toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(7_500);
    });
    expect(identityReads).toBe(9);
    expect(screen.getByLabelText("Signed in user")).toHaveTextContent("Alice");
    expect(window.location.search).toBe("");
  });

  it("accepts Access authentication after the original sign-in window", async () => {
    vi.useFakeTimers();
    vi.stubGlobal("fetch", vi.fn().mockImplementation(() => Promise.resolve(new Response(
      JSON.stringify({ detail: "Not authenticated." }),
      { status: 401, headers: { "Content-Type": "application/json" } },
    ))));

    render(<App />);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(110_000);
    });
    expect(screen.getByRole("status", { name: "Processing Cloudflare Authentication" })).toBeVisible();
    expect(screen.queryByRole("button", { name: "Retry session" })).not.toBeInTheDocument();

    mockCapabilitySession("degraded");
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_000);
    });
    expect(screen.getByLabelText("Signed in user")).toHaveTextContent("Alice");
    expect(screen.queryByRole("heading", { name: "Sign-in is taking longer than expected" })).not.toBeInTheDocument();
  });

  it("offers retry and logout after two minutes without Access authentication", async () => {
    vi.useFakeTimers();
    let sessionReady = false;
    const fetchMock = vi.fn().mockImplementation((path: string) => {
      if (!sessionReady) {
        return Promise.resolve(new Response(JSON.stringify({ detail: "Not authenticated." }), {
          status: 401,
          headers: { "Content-Type": "application/json" },
        }));
      }
      const payload = path === "/api/me"
        ? {
            id: "usr_example",
            email: "alice@example.com",
            display_name: "Alice Example",
            role: "user",
            status: "active",
            groups: ["users"],
            auth_provider: "cloudflare_access",
          }
        : path === "/api/me/preferences"
          ? DEFAULT_PREFERENCES
          : collectionPayload(path);
      return Promise.resolve(
        new Response(JSON.stringify(payload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(119_999);
    });
    expect(screen.getByRole("status", { name: "Processing Cloudflare Authentication" })).toBeVisible();
    expect(screen.queryByRole("button", { name: "Retry session" })).not.toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1);
    });
    expect(screen.getByRole("alert")).toHaveTextContent(
      "did not establish this browser session within 120 seconds",
    );
    expect(screen.getByRole("heading", {
      name: "Sign-in is taking longer than expected",
    })).toBeInTheDocument();
    expect(screen.queryByRole("banner")).not.toBeInTheDocument();
    expect(screen.queryByText("A quieter place to think.")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Retry session" })).toBeEnabled();
    expect(screen.getByRole("link", { name: "Log out" })).toHaveAttribute(
      "href",
      "/cdn-cgi/access/logout",
    );
    expect(window.localStorage).toHaveLength(0);
    expect(window.sessionStorage).toHaveLength(0);

    vi.useRealTimers();
    sessionReady = true;
    fireEvent.click(screen.getByRole("button", { name: "Retry session" }));
    expect(await screen.findByLabelText("Signed in user")).toHaveTextContent(
      "Alice",
    );
    expect(fetchMock).toHaveBeenCalled();
  });

  it("uses the account handle when the provider has no display name", async () => {
    const fetchMock = vi.fn().mockImplementation((path: string) => {
      const payload = path === "/api/me"
        ? {
            id: "usr_example",
            email: "alice@example.com",
            display_name: "",
            role: "user",
            status: "active",
            groups: ["users"],
            auth_provider: "cloudflare_access",
          }
        : path === "/api/me/preferences"
          ? DEFAULT_PREFERENCES
          : collectionPayload(path);
      return Promise.resolve(
        new Response(JSON.stringify(payload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    expect(await screen.findByLabelText("Signed in user")).toHaveTextContent("alice");
  });

  it("updates the current user's profile name and refreshes the header", async () => {
    let currentName = "";
    const fetchMock = vi.fn().mockImplementation(
      (path: string, request?: RequestInit) => {
        if (path === "/api/me" && request?.method === "PATCH") {
          currentName = "Alice Example";
          return Promise.resolve(new Response(JSON.stringify({
            id: "usr_example",
            email: "alice@example.com",
            display_name: currentName,
            role: "user",
            status: "active",
            groups: ["users"],
            auth_provider: "cloudflare_access",
          }), { status: 200, headers: { "Content-Type": "application/json" } }));
        }
        const payload = path === "/api/me"
          ? {
              id: "usr_example",
              email: "alice@example.com",
              display_name: currentName,
              role: "user",
              status: "active",
              groups: ["users"],
              auth_provider: "cloudflare_access",
            }
          : path === "/api/me/preferences"
            ? DEFAULT_PREFERENCES
            : collectionPayload(path);
        return Promise.resolve(new Response(JSON.stringify(payload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }));
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    fireEvent.click(await screen.findByRole("button", { name: "Open account settings" }));
    expect(screen.getByText("alice@example.com · User")).toBeVisible();
    fireEvent.change(screen.getByRole("textbox", { name: "Profile name" }), {
      target: { value: "Alice Example" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save profile" }));

    await waitFor(() => {
      expect(screen.getByLabelText("Signed in user")).toHaveTextContent("Alice");
    });
    const patch = fetchMock.mock.calls.find(
      ([path, request]) => path === "/api/me" && request?.method === "PATCH",
    ) as [string, RequestInit] | undefined;
    expect(patch).toBeDefined();
    expect(JSON.parse(String(patch?.[1].body))).toEqual({
      display_name: "Alice Example",
    });
  });

  it("updates validated Audrey preferences from account settings", async () => {
    const savedPreferences = {
      ...DEFAULT_PREFERENCES,
      timezone: "America/Denver",
      persona: "Be direct and practical.",
      detail: "concise" as const,
      tone: "professional" as const,
      show_progress: false,
    };
    const fetchMock = vi.fn().mockImplementation(
      (path: string, request?: RequestInit) => {
        if (path === "/api/me/preferences" && request?.method === "PUT") {
          return Promise.resolve(new Response(JSON.stringify(savedPreferences), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }));
        }
        const payload = path === "/api/me"
          ? {
              id: "usr_example",
              email: "alice@example.com",
              display_name: "Alice Example",
              role: "user",
              status: "active",
              groups: ["users"],
              auth_provider: "cloudflare_access",
            }
          : path === "/api/me/preferences"
            ? DEFAULT_PREFERENCES
            : collectionPayload(path);
        return Promise.resolve(new Response(JSON.stringify(payload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }));
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    fireEvent.click(await screen.findByRole("button", { name: "Open account settings" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Timezone" }), {
      target: { value: "America/Denver" },
    });
    fireEvent.change(screen.getByRole("textbox", { name: "Persona and style" }), {
      target: { value: "Be direct and practical." },
    });
    fireEvent.change(screen.getByRole("combobox", { name: "Response detail" }), {
      target: { value: "concise" },
    });
    fireEvent.change(screen.getByRole("combobox", { name: "Tone" }), {
      target: { value: "professional" },
    });
    fireEvent.click(screen.getByRole("checkbox", {
      name: "Show the live stage and source summary above the composer",
    }));
    fireEvent.click(screen.getByRole("button", { name: "Save preferences" }));

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Save preferences" })).not.toBeDisabled();
    });
    const update = fetchMock.mock.calls.find(
      ([path, request]) => path === "/api/me/preferences" && request?.method === "PUT",
    ) as [string, RequestInit] | undefined;
    expect(update).toBeDefined();
    expect(JSON.parse(String(update?.[1].body))).toEqual({
      timezone: "America/Denver",
      persona: "Be direct and practical.",
      detail: "concise",
      tone: "professional",
      show_progress: false,
    });
  });
  it("creates, reveals once, and revokes personal tokens without browser storage", async () => {
    const existingToken = {
      id: "pat_existing",
      name: "Laptop token",
      scopes: ["compat:full"],
      created_at: "2026-09-01T00:00:00+00:00",
      expires_at: "2099-10-01T00:00:00+00:00",
      last_used_at: null,
      revoked_at: null,
    };
    const createdToken = {
      ...existingToken,
      id: "pat_created",
      name: "CLI token",
      scopes: ["account:read", "compat:full"],
      token: "aud_pat_created.one-time-secret",
      expires_at: null,
    };
    const fetchMock = vi.fn().mockImplementation(
      (path: string, request?: RequestInit) => {
        if (path === "/api/tokens" && request?.method === "POST") {
          return Promise.resolve(new Response(JSON.stringify(createdToken), {
            status: 201,
            headers: { "Content-Type": "application/json" },
          }));
        }
        if (path === "/api/tokens") {
          return Promise.resolve(new Response(JSON.stringify({ items: [existingToken] }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }));
        }
        if (path === "/api/tokens/pat_existing" && request?.method === "DELETE") {
          return Promise.resolve(new Response(JSON.stringify({
            id: "pat_existing",
            revoked: true,
          }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }));
        }
        const payload = path === "/api/me"
          ? {
              id: "usr_example",
              email: "alice@example.com",
              display_name: "Alice Example",
              role: "user",
              status: "active",
              groups: ["users"],
              auth_provider: "cloudflare_access",
            }
          : path === "/api/me/preferences"
            ? DEFAULT_PREFERENCES
            : collectionPayload(path);
        return Promise.resolve(new Response(JSON.stringify(payload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }));
      },
    );
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    fireEvent.click(await screen.findByRole("button", { name: "Open account settings" }));
    fireEvent.click(screen.getByRole("button", { name: "Manage personal tokens" }));
    expect(await screen.findByText("Laptop token")).toBeInTheDocument();

    fireEvent.change(screen.getByRole("textbox", { name: "Token name" }), {
      target: { value: "CLI token" },
    });
    fireEvent.change(screen.getByRole("spinbutton", { name: "Token lifetime in days" }), {
      target: { value: "0" },
    });
    fireEvent.click(screen.getByRole("checkbox", {
      name: "Read Audrey account details and preferences",
    }));
    fireEvent.click(screen.getByRole("button", { name: "Create token" }));

    const secret = await screen.findByRole("textbox", { name: "New personal token" });
    expect(secret).toHaveValue("aud_pat_created.one-time-secret");
    expect(screen.getByRole("button", { name: "Close settings" })).toBeDisabled();
    act(() => {
      window.history.replaceState(null, "", "/chat");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    expect(window.location.pathname).toBe("/settings");
    expect(secret).toBeVisible();
    expect(document.querySelector(".topbar")).toHaveAttribute("inert");
    expect(document.querySelector(".native-main")).toHaveAttribute("inert");
    const create = fetchMock.mock.calls.find(
      ([path, request]) => path === "/api/tokens" && request?.method === "POST",
    ) as [string, RequestInit] | undefined;
    expect(JSON.parse(String(create?.[1].body))).toEqual({
      name: "CLI token",
      scopes: ["compat:full", "account:read"],
      expires_in_days: 0,
    });
    expect(screen.getAllByText("Never").length).toBeGreaterThanOrEqual(1);
    expect(window.localStorage).toHaveLength(0);
    expect(window.sessionStorage).toHaveLength(0);

    fireEvent.click(screen.getByRole("button", { name: "I saved it" }));
    expect(screen.getByRole("button", { name: "Close settings" })).not.toBeDisabled();
    expect(screen.queryByRole("textbox", { name: "New personal token" })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Revoke Laptop token" }));
    const confirmRevoke = screen.getByRole("button", { name: "Confirm revoke Laptop token" });
    expect(confirmRevoke).toHaveTextContent("✓");
    fireEvent.click(confirmRevoke);
    await waitFor(() => {
      expect(screen.queryByText("Laptop token")).not.toBeInTheDocument();
    });
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/tokens/pat_existing",
      expect.objectContaining({ method: "DELETE", credentials: "same-origin" }),
    );
  });

  it("lists, corrects, and confirms deletion of owner-scoped memories", async () => {
    const firstMemory = {
      key: "profile/timezone",
      value: "The user's timezone is UTC.",
      tags: "profile",
      created_at: "2026-09-01T00:00:00+00:00",
      updated_at: "2026-09-01T00:00:00+00:00",
    };
    const secondMemory = {
      ...firstMemory,
      key: "preferred_name",
      value: "Call the user Alice.",
      tags: "",
    };
    const memoryPath = "/api/me/memories/profile%2Ftimezone";
    const fetchMock = vi.fn().mockImplementation((path: string, request?: RequestInit) => {
      if (path === "/api/me/memories?limit=50") {
        return Promise.resolve(new Response(JSON.stringify({
          items: [firstMemory],
          next_cursor: "next/page",
        }), { status: 200, headers: { "Content-Type": "application/json" } }));
      }
      if (path === "/api/me/memories?limit=50&cursor=next%2Fpage") {
        return Promise.resolve(new Response(JSON.stringify({
          items: [secondMemory],
          next_cursor: null,
        }), { status: 200, headers: { "Content-Type": "application/json" } }));
      }
      if (path === "/api/me/memories" && request?.method === "POST") {
        const body = JSON.parse(String(request.body)) as {
          key: string; value: string; tags: string;
        };
        return Promise.resolve(new Response(JSON.stringify(
          body.key === "preferred_name"
            ? { detail: "memory_already_exists" }
            : { ...body, created_at: "created", updated_at: "updated" },
        ), {
          status: body.key === "preferred_name" ? 409 : 201,
          headers: { "Content-Type": "application/json" },
        }));
      }
      if (path === memoryPath && request?.method === "PUT") {
        return Promise.resolve(new Response(JSON.stringify({
          ...firstMemory,
          value: "The user's timezone is America/Denver.",
          tags: "profile, corrected",
        }), { status: 200, headers: { "Content-Type": "application/json" } }));
      }
      if (path === memoryPath && request?.method === "DELETE") {
        return Promise.resolve(new Response(JSON.stringify({
          key: firstMemory.key,
          deleted: true,
        }), { status: 200, headers: { "Content-Type": "application/json" } }));
      }
      const payload = path === "/api/me"
        ? {
            id: "usr_example",
            email: "alice@example.com",
            display_name: "Alice Example",
            role: "user",
            status: "active",
            groups: ["users"],
            auth_provider: "cloudflare_access",
          }
        : path === "/api/me/preferences"
          ? DEFAULT_PREFERENCES
          : collectionPayload(path);
      return Promise.resolve(new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }));
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    fireEvent.click(await screen.findByRole("button", { name: "Open account settings" }));
    fireEvent.click(screen.getByRole("button", { name: "Manage saved memories" }));
    expect(await screen.findByText(firstMemory.value)).toBeInTheDocument();
    expect(screen.queryByText(secondMemory.value)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Load more memories" }));
    expect(await screen.findByText(secondMemory.value)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Add memory" }));
    fireEvent.change(screen.getByRole("textbox", { name: "New memory key" }), {
      target: { value: "preferred_name" },
    });
    fireEvent.change(screen.getByRole("textbox", { name: "New memory text" }), {
      target: { value: "The user prefers concise answers." },
    });
    fireEvent.change(screen.getByRole("textbox", { name: "New memory tags" }), {
      target: { value: "profile" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save memory" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "A memory with that key already exists. Edit it instead.",
    );
    expect(screen.getByText(secondMemory.value)).toBeInTheDocument();

    fireEvent.change(screen.getByRole("textbox", { name: "New memory key" }), {
      target: { value: "response_style" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save memory" }));
    await waitFor(() => expect(screen.queryByRole("textbox", { name: "New memory key" })).not.toBeInTheDocument());
    expect(screen.getByText("The user prefers concise answers.")).toBeInTheDocument();
    const create = fetchMock.mock.calls.find(
      ([path, request]) => path === "/api/me/memories"
        && request?.method === "POST"
        && JSON.parse(String(request.body)).key === "response_style",
    ) as [string, RequestInit] | undefined;
    expect(JSON.parse(String(create?.[1].body))).toEqual({
      key: "response_style",
      value: "The user prefers concise answers.",
      tags: "profile",
    });
    expect(create?.[1]).toEqual(expect.objectContaining({ credentials: "same-origin" }));

    fireEvent.click(screen.getByRole("button", { name: `Edit memory ${firstMemory.key}` }));
    fireEvent.change(screen.getByRole("textbox", { name: "Memory text" }), {
      target: { value: "The user's timezone is America/Denver." },
    });
    fireEvent.change(screen.getByRole("textbox", { name: "Memory tags" }), {
      target: { value: "profile, corrected" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save correction" }));
    await waitFor(() => expect(screen.queryByText("Saving…")).not.toBeInTheDocument());
    expect(await screen.findByText("The user's timezone is America/Denver.")).toBeInTheDocument();
    const update = fetchMock.mock.calls.find(
      ([path, request]) => path === memoryPath && request?.method === "PUT",
    ) as [string, RequestInit] | undefined;
    expect(update).toBeDefined();
    expect(JSON.parse(String(update?.[1].body))).toEqual({
      value: "The user's timezone is America/Denver.",
      tags: "profile, corrected",
    });

    fireEvent.click(screen.getByRole("button", { name: `Delete memory ${firstMemory.key}` }));
    expect(fetchMock.mock.calls.some(
      ([path, request]) => path === memoryPath && request?.method === "DELETE",
    )).toBe(false);
    const confirmDelete = screen.getByRole("button", { name: `Confirm delete memory ${firstMemory.key}` });
    expect(confirmDelete).toHaveTextContent("✓");
    fireEvent.click(confirmDelete);
    await waitFor(() => expect(
      screen.queryByText("The user's timezone is America/Denver."),
    ).not.toBeInTheDocument());
    expect(screen.getByText(secondMemory.value)).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledWith(
      memoryPath,
      expect.objectContaining({ method: "DELETE", credentials: "same-origin" }),
    );
  });

  it("downloads every chat-export page and confirms durable account deletion", async () => {
    const firstMessage = {
      message_id: "msg_export_1",
      conversation_id: "con_export",
      conversation_title: "Exported conversation",
      conversation_created_at: "2026-09-01T00:00:00+00:00",
      conversation_updated_at: "2026-09-01T00:01:00+00:00",
      role: "user",
      content: "First export page",
      created_at: "2026-09-01T00:00:00+00:00",
      archived_at: "2026-09-01T00:02:00+00:00",
      partial: false,
      virtual_model: "audrey_fast",
      concrete_model: "test-model",
      prompt_tokens: 12,
      completion_tokens: 0,
    };
    const completedPurge = {
      schema_version: 1,
      purge_id: "purge_browser",
      cutoff_at: "2026-09-09T00:00:00+00:00",
      requested_at: "2026-09-09T00:00:00+00:00",
      status: "completed",
      completed_at: "2026-09-09T00:00:01+00:00",
      files: { pending: 0, attempts: 1, with_error: 0, completed: 1 },
      paths: { pending: 0, attempts: 1, with_error: 0, completed: 1 },
      local_delivery: { completed: true, attempts: 1, with_error: false },
      sidecar: {
        acknowledged: true,
        completed: true,
        status: "completed",
        attempts: 1,
        with_error: false,
      },
    };
    const fetchMock = vi.fn().mockImplementation(
      (path: string, request?: RequestInit) => {
        if (path === "/api/me/chat-history/export?limit=200") {
          return Promise.resolve(new Response(JSON.stringify({
            schema_version: 1,
            items: [firstMessage],
            next_cursor: "next page",
          }), { status: 200, headers: { "Content-Type": "application/json" } }));
        }
        if (path === "/api/me/chat-history/export?limit=200&cursor=next+page") {
          return Promise.resolve(new Response(JSON.stringify({
            schema_version: 1,
            items: [{ ...firstMessage, message_id: "msg_export_2", content: "Second page" }],
            next_cursor: null,
          }), { status: 200, headers: { "Content-Type": "application/json" } }));
        }
        if (path === "/api/me/data-purge" && request?.method === "POST") {
          return Promise.resolve(new Response(JSON.stringify(completedPurge), {
            status: 202,
            headers: { "Content-Type": "application/json" },
          }));
        }
        const payload = path === "/api/me"
          ? {
              id: "usr_example",
              email: "alice@example.com",
              display_name: "Alice Example",
              role: "user",
              status: "active",
              groups: ["users"],
              auth_provider: "cloudflare_access",
            }
          : path === "/api/me/preferences"
            ? DEFAULT_PREFERENCES
            : collectionPayload(path);
        return Promise.resolve(new Response(JSON.stringify(payload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }));
      },
    );
    const createObjectURL = vi.fn().mockReturnValue("blob:audrey-export");
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    vi.stubGlobal("URL", { createObjectURL, revokeObjectURL });
    let downloadedName = "";
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(
      function captureDownload(this: HTMLAnchorElement) {
        downloadedName = this.download;
      },
    );

    render(<App />);

    fireEvent.click(await screen.findByRole("button", { name: "Open account settings" }));
    fireEvent.click(screen.getByRole("button", { name: "Download chat history" }));
    expect(await screen.findByText("Downloaded 2 archived messages.")).toBeInTheDocument();
    expect(createObjectURL).toHaveBeenCalledOnce();
    expect(downloadedName).toMatch(/^audrey-chat-history-\d{4}-\d{2}-\d{2}\.json$/u);
    const artifact = JSON.parse(
      await (createObjectURL.mock.calls[0][0] as Blob).text(),
    ) as {
      schema_version: number;
      audrey_user_id: string;
      account_email: string;
      items: Array<{ message_id: string }>;
    };
    expect(artifact.schema_version).toBe(1);
    expect(artifact.audrey_user_id).toBe("usr_example");
    expect(artifact.account_email).toBe("alice@example.com");
    expect(artifact.items.map(({ message_id }) => message_id)).toEqual([
      "msg_export_1",
      "msg_export_2",
    ]);
    await waitFor(() => expect(revokeObjectURL).toHaveBeenCalledWith("blob:audrey-export"));

    fireEvent.click(screen.getByRole("button", { name: "Delete Audrey data" }));
    const destructiveButton = screen.getByRole("button", { name: "Delete all Audrey data" });
    expect(destructiveButton).toBeDisabled();
    fireEvent.change(screen.getByRole("textbox", { name: "Deletion confirmation" }), {
      target: { value: "DELETE ALL MY AUDREY DATA" },
    });
    expect(destructiveButton).toBeEnabled();
    fireEvent.click(destructiveButton);

    expect(await screen.findByRole("heading", { name: "Deletion complete" })).toBeVisible();
    const purgeRequest = fetchMock.mock.calls.find(
      ([path, request]) => path === "/api/me/data-purge" && request?.method === "POST",
    ) as [string, RequestInit] | undefined;
    expect(JSON.parse(String(purgeRequest?.[1].body))).toEqual({
      confirmation: "DELETE ALL MY AUDREY DATA",
    });
    expect(new Headers(purgeRequest?.[1].headers).get("Idempotency-Key")).toMatch(
      /^native-ui-/u,
    );
    await waitFor(() => {
      expect(fetchMock.mock.calls.filter(([path]) => path === "/api/me")).toHaveLength(2);
    });
    expect(window.localStorage).toHaveLength(0);
    expect(window.sessionStorage).toHaveLength(0);
    click.mockRestore();
  });



  it("sends only the latest user action and captures the server run id", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(null, {
      status: 200,
      headers: { "X-Audrey-Run-ID": "run_server_owned" },
    }));
    const onRunId = vi.fn();
    vi.stubGlobal("fetch", fetchMock);

    await latestActionFetch(
      "/api/agent?mode=fast",
      {
        method: "POST",
        body: JSON.stringify({
          threadId: "con_example",
          runId: "run_example",
          messages: [
            { id: "prior-user", role: "user", content: "Prior question" },
            { id: "prior-assistant", role: "assistant", content: "Prior answer" },
            {
              id: "latest-user",
              role: "user",
              content: "Hello natively",
              attachments: [{ id: "file_notes", name: "notes.txt" }],
            },
          ],
          state: { browserOwned: false },
          tools: [{ name: "browser_tool" }],
        }),
      },
      ["file_notes"],
      onRunId,
    );

    expect(fetchMock).toHaveBeenCalledOnce();
    expect(onRunId).toHaveBeenCalledWith("run_server_owned");
    const [url, request] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/api/agent?mode=fast");
    expect(request.credentials).toBe("same-origin");
    const body = JSON.parse(String(request.body)) as {
      threadId: string;
      messages: Array<{ role: string; content: string }>;
      attachmentIds: string[];
    };
    expect(body.threadId).toBe("con_example");
    expect(body.messages).toHaveLength(1);
    expect(body.messages[0]).toEqual(
      expect.objectContaining({ role: "user", content: "Hello natively" }),
    );
    expect(body.messages[0]).not.toHaveProperty("attachments");
    expect(body.attachmentIds).toEqual(["file_notes"]);
    expect(body).not.toHaveProperty("state");
    expect(body).not.toHaveProperty("tools");
  });
});
