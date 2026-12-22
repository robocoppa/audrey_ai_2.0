import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { type ComponentProps, useState } from "react";
import { afterEach, expect, it, vi } from "vitest";
import { ChatWorkspace } from "./ChatWorkspace";
import * as api from "./api";
import type { Conversation, ConversationMessage } from "./api";

const timestamp = "2026-10-31T12:00:00Z";
const draft: Conversation = { id: "draft", title: "Draft conversation", default_mode: "auto", default_model_id: "auto", created_at: timestamp, updated_at: timestamp, last_message_at: null, archived_at: null };
const saved: Conversation = { ...draft, id: "saved", title: "Saved conversation", last_message_at: timestamp };
const archived: Conversation = { ...saved, id: "private", title: "Archived Private notes", default_mode: "local", default_model_id: "private", private_required: true, project_id: "private-project", archived_at: timestamp };
const userMessage: ConversationMessage = { id: "user-one", run_id: null, sequence: 1, role: "user", status: "completed", content: "Saved question", created_at: timestamp, updated_at: timestamp, attachments: [] };
const answerMessage: ConversationMessage = { ...userMessage, id: "answer-one", sequence: 2, role: "assistant", content: "Saved answer" };

function props(): ComponentProps<typeof ChatWorkspace> {
  return {
    visible: true, navigationOpen: false, onNavigationOpenChange: vi.fn(), mobileMenuHost: null,
    mobileNewChatHost: null, menuActions: null, menuFooter: null,
    user: { id: "owner", display_name: "Owner", email: "alice@example.com", role: "user", status: "active", groups: ["users"], auth_provider: "cloudflare_access" },
    preferences: { timezone: "UTC", persona: "", detail: "balanced", tone: "natural", show_progress: true, created_at: timestamp, updated_at: timestamp },
    models: [{ id: "auto", label: "Auto", description: "Choose automatically.", kind: "workflow", mode: "auto", presentation: "auto", capabilities: ["text", "files", "tools"], enabled: true, audience: "users", visibility: "public", roles: ["users"], portrait_url: "" }], skills: [],
  };
}

function mockApi(options: { delayedHistory?: boolean; initialDraft?: Conversation; history?: Conversation[] } = {}) {
  let finishHistory: ((value: Response) => void) | undefined;
  const requests = vi.fn(async (path: string, requestOptions?: RequestInit) => {
    if (requestOptions?.method && requestOptions.method !== "GET") throw new Error(`Unexpected mutation: ${requestOptions.method} ${path}`);
    const payload = path.startsWith("/api/conversations?")
      ? { items: options.history ?? [options.initialDraft ?? draft, saved], next_cursor: null }
      : path === "/api/conversations/draft/messages" ? { items: [] }
        : /\/api\/conversations\/(saved|private)\/messages/.test(path) ? { items: [userMessage, answerMessage] }
          : /\/api\/conversations\/[^/]+\/(tax-review|private-task)/.test(path) ? null
            : { items: [], next_cursor: null };
    if (options.delayedHistory && path.startsWith("/api/conversations?")) {
      return new Promise<Response>((done) => { finishHistory = done; });
    }
    return new Response(JSON.stringify(payload), { status: payload === null ? 404 : 200, headers: { "Content-Type": "application/json" } });
  });
  vi.stubGlobal("fetch", requests);
  return { requests, resolveHistory: (items: Conversation[]) => finishHistory?.(new Response(JSON.stringify({ items, next_cursor: null }), { headers: { "Content-Type": "application/json" } })) };
}

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

it("keeps creation and view controls before Projects and search while switching saved history", async () => {
  const { requests } = mockApi({ history: [saved] });
  render(<ChatWorkspace {...props()} />);
  await screen.findByRole("textbox", { name: "Ask Audrey" });
  const sidebar = within(screen.getByRole("complementary", { name: "Conversations" }));
  const create = sidebar.getByRole("button", { name: "New conversation" });
  const active = sidebar.getByRole("button", { name: "Active" });
  const archived = sidebar.getByRole("button", { name: "Archived" });
  const heading = sidebar.getByRole("heading", { name: "Chats", level: 2 });
  const projects = sidebar.getByRole("region", { name: "Projects" });
  const search = sidebar.getByRole("searchbox", { name: "Search titles" });
  expect(create.compareDocumentPosition(active) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(archived.compareDocumentPosition(heading) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(heading.compareDocumentPosition(projects) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(archived.compareDocumentPosition(search) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  fireEvent.click(archived);
  expect(archived).toHaveAttribute("aria-pressed", "true");
  await waitFor(() => expect(requests.mock.calls.some(([url]) => url.startsWith("/api/conversations?archived=true"))).toBe(true));
  fireEvent.click(active);
  expect(active).toHaveAttribute("aria-pressed", "true");
  await waitFor(() => expect(requests.mock.calls.filter(([url]) => url.startsWith("/api/conversations?archived=false")).length).toBeGreaterThan(1));
  expect(requests.mock.calls.some(([, init]) => init?.method && init.method !== "GET")).toBe(false);
});

const projects = ["Garden", "Workshop", "Travel", "Recipes", "Station"].map((name) => ({
  id: name.toLowerCase(), name, instructions: "", created_at: timestamp, updated_at: timestamp,
}));
const limits = { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 };

it("shows three chat sidebar projects and keeps the current chat's project visible when collapsed", async () => {
  mockApi();
  const list = vi.spyOn(api, "listProjects")
    .mockResolvedValueOnce({ items: projects.slice(0, 4), next_cursor: "next", limits })
    .mockResolvedValueOnce({ items: projects.slice(4), next_cursor: null, limits });
  const base = props();
  const { rerender } = render(<ChatWorkspace {...base} />);
  const sidebar = within(screen.getByRole("region", { name: "Projects" }));
  const toggle = await sidebar.findByRole("button", { name: "Show more" });
  const names = () => sidebar.getAllByRole("listitem").map((row) => within(row).getByTitle(/.+/).title);
  expect(names()).toEqual(["Garden", "Workshop", "Travel"]);
  expect(toggle).toHaveAttribute("aria-expanded", "false");
  expect(sidebar.queryByRole("button", { name: "Load more projects" })).toBeNull();
  fireEvent.click(toggle);
  expect(toggle).toHaveAttribute("aria-expanded", "true");
  expect(names()).toEqual(["Garden", "Workshop", "Travel", "Recipes"]);
  expect(list).toHaveBeenCalledTimes(1);
  fireEvent.click(sidebar.getByRole("button", { name: "Load more projects" }));
  await sidebar.findByRole("button", { name: "Station" });
  rerender(<ChatWorkspace {...base} conversationOpenRequest={{ conversation: { ...saved, project_id: "station" }, serial: 1 }} />);
  await sidebar.findByRole("button", { name: "Collapse project Station" });
  fireEvent.click(sidebar.getByRole("button", { name: "Show less" }));
  expect(names()).toEqual(["Garden", "Workshop", "Station"]);
  fireEvent.click(sidebar.getByRole("button", { name: "Show more" }));
  expect(names()).toEqual(projects.map(({ name }) => name));
  expect(list).toHaveBeenCalledTimes(2);
});

it("omits Show more when all three projects fit in the mobile chat menu", async () => {
  mockApi();
  vi.stubGlobal("matchMedia", vi.fn(() => ({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() })));
  vi.spyOn(api, "listProjects").mockResolvedValue({ items: projects.slice(0, 3), next_cursor: null, limits });
  render(<ChatWorkspace {...props()} navigationOpen />);
  const menu = within(screen.getByRole("dialog", { name: "Conversations" }));
  fireEvent.click(menu.getByRole("button", { name: "My projects" }));
  expect(await menu.findByRole("button", { name: "Travel" })).toBeVisible();
  expect(menu.queryByRole("button", { name: "Show more" })).toBeNull();
});

it("keeps history selection, title editing and delete confirmation separate", async () => {
  const { requests } = mockApi({ history: [{ ...saved, id: "other", title: "Another saved conversation" }, saved] });
  render(<ChatWorkspace {...props()} />);
  await screen.findByRole("textbox", { name: "Ask Audrey" });
  const history = within(screen.getByRole("navigation", { name: "Conversation history" }));
  const open = history.getByRole("button", { name: /^Saved conversation/ });
  fireEvent.click(open);
  expect(await screen.findByText(answerMessage.content)).toBeVisible();
  expect(open).toHaveAttribute("aria-current", "page");
  const title = screen.getByRole("heading", { name: saved.title, level: 1 });
  const header = within(title.closest("header")!);
  expect(title.compareDocumentPosition(header.getByText("Conversation")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(header.getByRole("button", { name: "Archive" })).toBeEnabled();
  expect(header.getByRole("button", { name: "Delete conversation" })).toBeEnabled();
  fireEvent.click(header.getByRole("button", { name: "Rename conversation" }));
  const input = header.getByRole("textbox", { name: "Conversation title" });
  expect(input).toHaveFocus();
  fireEvent.change(input, { target: { value: "Unsaved rename" } });
  fireEvent.click(header.getByRole("button", { name: "Cancel" }));
  expect(screen.getByRole("heading", { name: saved.title, level: 1 })).toBeVisible();
  fireEvent.click(history.getByRole("button", { name: `Delete conversation ${saved.title}` }));
  expect(history.getByRole("button", { name: `Confirm delete conversation ${saved.title}` })).toHaveAttribute("aria-pressed", "true");
  expect(open).toHaveAttribute("aria-current", "page");
  expect(requests.mock.calls.some(([, init]) => init?.method && init.method !== "GET")).toBe(false);
});

it("opens the exact saved message repeatedly while keeping an existing unsent draft mounted", async () => {
  const { requests } = mockApi();
  const base = props(); const { rerender, container } = render(<ChatWorkspace {...base} />);
  const composer = await screen.findByRole("textbox", { name: "Ask Audrey" });
  fireEvent.change(composer, { target: { value: "Keep this draft" } });
  rerender(<ChatWorkspace {...base} conversationOpenRequest={{ conversation: saved, messageId: answerMessage.id, serial: 1 }} />);
  const answer = await screen.findByText(answerMessage.content);
  const message = answer.closest("[data-message-id]")!;
  await waitFor(() => expect(message).toHaveFocus());
  expect(message).toHaveAttribute("data-message-id", answerMessage.id);
  expect(composer).toBeInTheDocument();
  expect(composer).toHaveValue("Keep this draft");
  expect(composer).not.toBeVisible();
  const runtime = message.closest(".conversation-thread-slot");
  rerender(<ChatWorkspace {...base} conversationOpenRequest={{ conversation: saved, messageId: userMessage.id, serial: 2 }} />);
  const question = await screen.findByText(userMessage.content);
  await waitFor(() => expect(question.closest("[data-message-id]")).toHaveFocus());
  expect(question.closest(".conversation-thread-slot")).toBe(runtime);
  expect(container.querySelectorAll(".conversation-thread-slot")).toHaveLength(2);
  const drafts = screen.getByRole("navigation", { name: "Draft conversations" });
  expect(within(drafts).getAllByRole("button")).toHaveLength(1);
  fireEvent.click(within(drafts).getByRole("button", { name: "Open draft conversation Draft conversation" }));
  expect(screen.getByRole("textbox", { name: "Ask Audrey" })).toBe(composer);
  expect(composer).toBeVisible(); expect(composer).toHaveValue("Keep this draft");
  expect(screen.queryByRole("navigation", { name: "Draft conversations" })).not.toBeInTheDocument();
  expect(requests.mock.calls.some(([, init]) => init?.method && init.method !== "GET")).toBe(false);
});

it("makes a retained Private draft reachable from the mobile Menu after Search navigation", async () => {
  vi.stubGlobal("matchMedia", vi.fn(() => ({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() })));
  const { requests } = mockApi({ initialDraft: { ...draft, private_required: true, default_model_id: "private", default_mode: "local" } });
  const base = props();
  function MobileWorkspace({ request }: { request?: ComponentProps<typeof ChatWorkspace>["conversationOpenRequest"] }) {
    const [open, setOpen] = useState(false);
    const [menuHost, setMenuHost] = useState<HTMLDivElement | null>(null);
    return <><div ref={setMenuHost} /><ChatWorkspace {...base} navigationOpen={open} onNavigationOpenChange={setOpen}
      mobileMenuHost={menuHost} conversationOpenRequest={request} /></>;
  }
  const { rerender } = render(<MobileWorkspace />);
  const composer = await screen.findByRole("textbox", { name: "Ask Audrey" });
  fireEvent.change(composer, { target: { value: "Keep this Private draft" } });
  rerender(<MobileWorkspace request={{ conversation: saved, messageId: answerMessage.id, serial: 5 }} />);
  expect(await screen.findByText(answerMessage.content)).toBeVisible();
  expect(screen.queryByRole("navigation", { name: "Draft conversations" })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Menu" }));
  const drawer = screen.getByRole("dialog", { name: "Conversations" });
  expect(within(drawer).getByRole("button", { name: "New conversation" })).toBeVisible();
  expect(within(drawer).getByRole("heading", { name: "Chats", level: 2 })).toBeVisible();
  const drafts = within(drawer).getByRole("navigation", { name: "Draft conversations" });
  const resume = within(drafts).getByRole("button", { name: "Open draft conversation Draft conversation" });
  expect(resume).toHaveAttribute("data-private", "true");
  fireEvent.click(resume);
  expect(screen.getByRole("textbox", { name: "Ask Audrey" })).toBe(composer);
  expect(composer).toBeVisible(); expect(composer).toHaveValue("Keep this Private draft");
  expect(screen.queryByRole("dialog", { name: "Conversations" })).not.toBeInTheDocument();
  expect(requests.mock.calls.some(([, init]) => init?.method && init.method !== "GET")).toBe(false);
});

it("waits until visible and keeps archived Private Project conversations read only", async () => {
  const { requests } = mockApi();
  const base = props(); const request = { conversation: archived, messageId: answerMessage.id, serial: 3 };
  const { rerender, container } = render(<ChatWorkspace {...base} visible={false} conversationOpenRequest={request} />);
  await screen.findByRole("textbox", { name: "Ask Audrey" });
  expect(container.querySelector('[data-message-id="answer-one"]')).not.toBeInTheDocument();
  rerender(<ChatWorkspace {...base} conversationOpenRequest={request} />);
  expect(await screen.findByText("This conversation is archived. Restore it to continue.")).toBeVisible();
  expect(screen.getByRole("button", { name: "Restore" })).toBeEnabled();
  fireEvent.focus(screen.getByRole("note", { name: "Private processing" }));
  expect(screen.getByRole("tooltip")).toHaveTextContent("Leave this Private project before choosing another processing mode.");
  await waitFor(() => expect(container.querySelector('[data-message-id="answer-one"]')).toHaveFocus());
  expect(requests.mock.calls.some(([, init]) => (init as RequestInit | undefined)?.method === "POST")).toBe(false);
});

it("does not let a late empty history page replace a Search selection or create a conversation", async () => {
  const api = mockApi({ delayedHistory: true });
  const base = props(); const { container } = render(<ChatWorkspace {...base} conversationOpenRequest={{ conversation: saved, messageId: userMessage.id, serial: 4 }} />);
  expect(await screen.findByText(userMessage.content)).toBeVisible();
  await act(async () => api.resolveHistory([]));
  await waitFor(() => expect(container.querySelector('[data-message-id="user-one"]')).toHaveFocus());
  expect(screen.getByRole("heading", { name: saved.title })).toBeVisible();
  expect(api.requests.mock.calls.some(([path]) => path === "/api/conversations")).toBe(false);
});

it("opens the bookmarked chat directly from the first page without starting a draft or pushing a route", async () => {
  const { requests } = mockApi();
  const onNavigate = vi.fn();
  render(<ChatWorkspace {...props()} routeRequest={{ page: "chat", id: saved.id, serial: 1 }} onNavigate={onNavigate} />);
  expect(await screen.findByRole("heading", { name: saved.title })).toBeVisible();
  expect(await screen.findByText(answerMessage.content)).toBeVisible();
  expect(requests.mock.calls.some(([path]) => [
    "/api/conversations", "/api/conversations/saved", "/api/conversations/draft/messages",
  ].includes(path))).toBe(false);
  expect(onNavigate).not.toHaveBeenCalled();
});

it("uses the canonical chat for an archived off-page bookmark even when active history is empty", async () => {
  const { requests } = mockApi({ history: [] });
  const read = vi.spyOn(api, "getConversation").mockResolvedValue(archived);
  const onNavigate = vi.fn();
  render(<ChatWorkspace {...props()} routeRequest={{ page: "chat", id: archived.id, serial: 1 }} onNavigate={onNavigate} />);
  expect(await screen.findByRole("heading", { name: archived.title })).toBeVisible();
  expect(screen.getByRole("button", { name: "Archived" })).toHaveAttribute("aria-pressed", "true");
  expect(screen.getByRole("button", { name: "Restore" })).toBeEnabled();
  expect(read).toHaveBeenCalledWith(archived.id, expect.any(AbortSignal));
  expect(requests.mock.calls.some(([, options]) => options?.method && options.method !== "GET")).toBe(false);
  expect(onNavigate).not.toHaveBeenCalled();
});

it("keeps a draft mounted through Back and Forward without writing to history or replaying a search", async () => {
  const { requests } = mockApi();
  vi.spyOn(api, "getConversation").mockImplementation(async (id) => id === draft.id ? draft : saved);
  const base = { ...props(), onNavigate: vi.fn() };
  const { rerender } = render(<ChatWorkspace {...base} />);
  const composer = await screen.findByRole("textbox", { name: "Ask Audrey" });
  fireEvent.change(composer, { target: { value: "My unsent message" } });
  expect(base.onNavigate).toHaveBeenCalledWith({ page: "chat", id: draft.id }, "default");
  base.onNavigate.mockClear();
  rerender(<ChatWorkspace {...base} routeRequest={{ page: "chat", id: saved.id, serial: 1 }} />);
  expect(await screen.findByRole("heading", { name: saved.title })).toBeVisible();
  expect(composer).not.toBeVisible();
  rerender(<ChatWorkspace {...base} routeRequest={{ page: "chat", id: draft.id, serial: 2 }} />);
  await waitFor(() => expect(composer).toBeVisible());
  expect(composer).toHaveValue("My unsent message");
  expect(base.onNavigate).not.toHaveBeenCalled();
  expect(requests.mock.calls.some(([, options]) => options?.method && options.method !== "GET")).toBe(false);
});

it("lets a manual conversation selection cancel an older bookmark read", async () => {
  mockApi({ history: [saved] });
  let finish!: (conversation: Conversation) => void;
  const read = vi.spyOn(api, "getConversation").mockImplementation(() => new Promise((done) => { finish = done; }));
  const onNavigate = vi.fn();
  render(<ChatWorkspace {...props()} routeRequest={{ page: "chat", id: archived.id, serial: 1 }} onNavigate={onNavigate} />);
  await waitFor(() => expect(read).toHaveBeenCalled());
  expect(screen.getByRole("status", { name: "Opening conversation" })).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: /^Saved conversation/ }));
  expect(await screen.findByRole("heading", { name: saved.title })).toBeVisible();
  expect(read.mock.calls[0][1]?.aborted).toBe(true);
  await act(async () => finish(archived));
  expect(screen.getByRole("heading", { name: saved.title })).toBeVisible();
  expect(onNavigate).toHaveBeenCalledExactlyOnceWith({ page: "chat", id: saved.id }, "push");
});

it("recovers a missing bookmark without selecting a different chat", async () => {
  mockApi({ history: [saved] });
  vi.spyOn(api, "getConversation").mockRejectedValue(new api.ApiError(404, "Conversation not found."));
  const onNavigate = vi.fn();
  render(<ChatWorkspace {...props()} routeRequest={{ page: "chat", id: "removed", serial: 1 }} onNavigate={onNavigate} />);
  expect(await screen.findByRole("alert")).toHaveTextContent("This conversation is unavailable.");
  expect(screen.queryByRole("heading", { name: saved.title })).not.toBeInTheDocument();
  expect(onNavigate).toHaveBeenCalledExactlyOnceWith({ page: "chat" }, "replace");
  fireEvent.click(screen.getByRole("button", { name: /^Saved conversation/ }));
  expect(await screen.findByRole("heading", { name: saved.title })).toBeVisible();
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
});

it("creates the first draft only when Chat opens and routes an explicit new chat to its saved ID", async () => {
  mockApi({ history: [] });
  const create = vi.spyOn(api, "createConversation").mockResolvedValueOnce(draft).mockResolvedValueOnce({ ...draft, id: "second" });
  vi.spyOn(api, "discardEmptyConversation").mockResolvedValue();
  const base = { ...props(), onNavigate: vi.fn() };
  const { rerender } = render(<ChatWorkspace {...base} visible={false} />);
  await act(async () => {});
  expect(create).not.toHaveBeenCalled();
  rerender(<ChatWorkspace {...base} />);
  await screen.findByRole("textbox", { name: "Ask Audrey" });
  expect(base.onNavigate).toHaveBeenCalledWith({ page: "chat", id: draft.id }, "default");
  fireEvent.click(screen.getByRole("button", { name: "New conversation" }));
  await waitFor(() => expect(base.onNavigate).toHaveBeenLastCalledWith({ page: "chat", id: "second" }, "replace"));
  expect(create).toHaveBeenCalledTimes(2);
});

it("ignores a late new chat response after leaving and preserves the current conversation", async () => {
  mockApi({ history: [saved] });
  let finish!: (conversation: Conversation) => void;
  vi.spyOn(api, "createConversation").mockImplementation(() => new Promise((done) => { finish = done; }));
  const discard = vi.spyOn(api, "discardEmptyConversation").mockResolvedValue();
  const base = { ...props(), onNavigate: vi.fn() };
  const { rerender } = render(<ChatWorkspace {...base} />);
  await screen.findByRole("heading", { name: saved.title });
  fireEvent.click(screen.getByRole("button", { name: "New conversation" }));
  rerender(<ChatWorkspace {...base} visible={false} />);
  await act(async () => finish(draft));
  expect(discard).toHaveBeenCalledExactlyOnceWith(draft.id);
  rerender(<ChatWorkspace {...base} />);
  expect(screen.getByRole("heading", { name: saved.title })).toBeVisible();
  expect(base.onNavigate.mock.calls.every(([{ id }]) => id === saved.id)).toBe(true);
});

it("reloads an interrupted history list when a bookmarked chat becomes visible again", async () => {
  mockApi();
  let fail!: (error: Error) => void;
  const list = vi.spyOn(api, "listConversations")
    .mockImplementationOnce(() => new Promise((_, reject) => { fail = reject; }))
    .mockResolvedValue({ items: [saved], next_cursor: null });
  const base = { ...props(), onNavigate: vi.fn(), routeRequest: { page: "chat" as const, id: saved.id, serial: 1 } };
  const { rerender } = render(<ChatWorkspace {...base} />);
  rerender(<ChatWorkspace {...base} visible={false} />);
  await act(async () => fail(new Error("Hidden request failed")));
  rerender(<ChatWorkspace {...base} />);
  expect(await screen.findByRole("heading", { name: saved.title })).toBeVisible();
  expect(list).toHaveBeenCalledTimes(2);
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  expect(base.onNavigate).not.toHaveBeenCalled();
});

it("resumes a pending history destination and rejects late reads from earlier navigation", async () => {
  mockApi({ history: [draft] });
  let finish!: (conversation: Conversation) => void;
  const read = vi.spyOn(api, "getConversation")
    .mockImplementationOnce(() => new Promise((done) => { finish = done; }))
    .mockResolvedValue(saved);
  const base = { ...props(), onNavigate: vi.fn() };
  const { rerender } = render(<ChatWorkspace {...base} routeRequest={{ page: "chat", id: archived.id, serial: 1 }} />);
  await waitFor(() => expect(read).toHaveBeenCalled());
  rerender(<ChatWorkspace {...base} visible={false} />);
  expect(read.mock.calls[0][1]?.aborted).toBe(true);
  rerender(<ChatWorkspace {...base} routeRequest={{ page: "chat", id: saved.id, serial: 2 }} />);
  expect(await screen.findByRole("heading", { name: saved.title })).toBeVisible();
  await act(async () => finish(archived));
  expect(screen.getByRole("heading", { name: saved.title })).toBeVisible();
  expect(base.onNavigate).not.toHaveBeenCalled();
});
