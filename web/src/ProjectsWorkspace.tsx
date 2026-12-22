import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";

import { ActionButton } from "./ActionButton";
import { NewProjectDialog, ProjectHome } from "./ProjectWorkspace";
import { SidebarCreateButton } from "./SidebarCreateButton";
import { SidebarHeader, SidebarHeading } from "./SidebarHeader";
import { SidebarItemButton } from "./SidebarItemButton";
import type { NavigateWorkspace, WorkspaceRouteRequest } from "./workspaceRoutes";
import {
  getProject, listProjects, listProjectConversations, listProjectFiles,
  type AudreyModel, type AudreyProject, type AudreyProjectFile, type Conversation,
  type ProjectLimits, type AgentTask, type PublicWatch,
} from "./api";
import "./ProjectsWorkspace.css";

const DEFAULT_LIMITS: ProjectLimits = { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 };

export function ProjectsWorkspace({ visible, models, openRequest, routeRequest, onNavigate, onDirectoryChange, onOpenConversation, onNewProjectAgent,
  onOpenProjectAgent, onNewProjectWatch, onOpenProjectWatch }: {
  visible: boolean;
  models: AudreyModel[];
  openRequest?: { project: AudreyProject; serial: number };
  routeRequest?: WorkspaceRouteRequest;
  onNavigate?: NavigateWorkspace;
  onDirectoryChange?: () => void;
  onOpenConversation: (conversation: Conversation) => void;
  onNewProjectAgent: (project: AudreyProject, signal?: AbortSignal) => void | Promise<void>;
  onOpenProjectAgent: (task: AgentTask, signal?: AbortSignal) => void | Promise<void>;
  onNewProjectWatch: (project: AudreyProject, signal?: AbortSignal) => void | Promise<void>;
  onOpenProjectWatch: (watch: PublicWatch, signal?: AbortSignal) => void | Promise<void>;
}) {
  const [projects, setProjects] = useState<AudreyProject[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(routeRequest?.id ?? null);
  const [project, setProject] = useState<AudreyProject | null>(null);
  const [files, setFiles] = useState<AudreyProjectFile[]>([]);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [limits, setLimits] = useState(DEFAULT_LIMITS);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [conversationCursor, setConversationCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [detailLoading, setDetailLoading] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const openedRequest = useRef<number | null>(null);
  const selection = useRef(selectedId);
  const openedRoute = useRef(routeRequest?.serial);
  const listGeneration = useRef(0);
  const summaryRequest = useRef<AbortController | null>(null);
  const lifetime = useRef(0);
  const active = useRef(visible);
  const defaultModelId = models.find(({ id }) => id === "auto")?.id ?? models[0]?.id ?? "auto";
  const selectedSummary = projects.find(({ id }) => id === selectedId);

  useEffect(() => { lifetime.current += 1; return () => { lifetime.current += 1; summaryRequest.current?.abort(); }; }, []);
  useLayoutEffect(() => { active.current = visible; }, [visible]);

  const changeSelection = useCallback((id: string | null) => {
    if (selection.current === id) return;
    summaryRequest.current?.abort();
    selection.current = id;
    setSelectedId(id);
    // A link can supply the next header before its conversations and files arrive.
    setProject(null);
    setConversations([]); setFiles([]); setConversationCursor(null);
    setError(""); setDetailLoading(Boolean(id));
  }, []);

  useEffect(() => {
    if (!visible) return;
    const controller = new AbortController();
    const generation = ++listGeneration.current;
    queueMicrotask(() => { if (!controller.signal.aborted && generation === listGeneration.current) { setLoading(true); setError(""); } });
    void listProjects(undefined, controller.signal).then((page) => {
      if (controller.signal.aborted || generation !== listGeneration.current) return;
      setProjects((current) => {
        const selected = current.find(({ id }) => id === selection.current);
        return selected && !page.items.some(({ id }) => id === selected.id) ? [...page.items, selected] : page.items;
      });
      setNextCursor(page.next_cursor);
      if (page.limits) setLimits(page.limits);
    }).catch((reason: unknown) => { if (!controller.signal.aborted && generation === listGeneration.current) setError(messageOf(reason)); })
      .finally(() => { if (!controller.signal.aborted && generation === listGeneration.current) setLoading(false); });
    return () => controller.abort();
  }, [visible, refresh]);

  useEffect(() => {
    if (!visible || !openRequest || openedRequest.current === openRequest.serial) return;
    let active = true;
    queueMicrotask(() => {
      if (!active) return;
      openedRequest.current = openRequest.serial;
      const next = openRequest.project;
      changeSelection(next.id);
      setProjects((current) => [next, ...current.filter(({ id }) => id !== next.id)]);
      setProject(next);
    });
    return () => { active = false; };
  }, [visible, openRequest, changeSelection]);

  useEffect(() => {
    if (!visible || !routeRequest || openedRoute.current === routeRequest.serial) return;
    let active = true;
    queueMicrotask(() => {
      if (!active) return;
      openedRoute.current = routeRequest.serial;
      setCreating(false);
      changeSelection(routeRequest.id ?? null);
    });
    return () => { active = false; };
  }, [visible, routeRequest, changeSelection]);

  useEffect(() => {
    if (!visible || !selectedId) return;
    if (openRequest && openedRequest.current !== openRequest.serial && openRequest.project.id !== selectedId) return;
    if (routeRequest && openedRoute.current !== routeRequest.serial && (routeRequest.id ?? null) !== selectedId) return;
    const controller = new AbortController();
    const generation = listGeneration.current;
    queueMicrotask(() => { if (!controller.signal.aborted && generation === listGeneration.current) { setDetailLoading(true); setError(""); } });
    void Promise.all([getProject(selectedId, controller.signal), listProjectConversations(selectedId), listProjectFiles(selectedId, controller.signal)])
      .then(([current, threads, linked]) => {
        if (controller.signal.aborted || generation !== listGeneration.current || selection.current !== selectedId) return;
        if (current.id !== selectedId) throw new Error("This project is unavailable.");
        setProject(current); setConversations(threads.items); setConversationCursor(threads.next_cursor); setFiles(linked.items);
        if (linked.limits) setLimits(linked.limits);
        setProjects((items) => items.some(({ id }) => id === current.id)
          ? items.map((item) => item.id === current.id ? { ...item, ...current } : item)
          : [current, ...items]);
      }).catch((reason: unknown) => {
        if (controller.signal.aborted || generation !== listGeneration.current || selection.current !== selectedId) return;
        setProject(null); setConversations([]); setFiles([]); setError(messageOf(reason));
      }).finally(() => { if (!controller.signal.aborted && generation === listGeneration.current) setDetailLoading(false); });
    return () => controller.abort();
  }, [visible, selectedId, refresh, openRequest, routeRequest]);

  useEffect(() => { if (!visible) queueMicrotask(() => setCreating(false)); }, [visible]);

  function select(id: string, mode: "push" | "replace" = "push") {
    changeSelection(id || null);
    onNavigate?.({ page: "projects", id: id || undefined }, mode);
  }

  function refreshProjectSummary(id: string) {
    summaryRequest.current?.abort();
    const controller = new AbortController();
    summaryRequest.current = controller;
    const generation = listGeneration.current;
    const mounted = lifetime.current;
    void getProject(id, controller.signal).then((updated) => {
      if (controller.signal.aborted || mounted !== lifetime.current || generation !== listGeneration.current || selection.current !== id || updated.id !== id) return;
      setProjects((current) => current.map((item) => item.id === id ? withProjectSummary(item, updated) : item));
      setProject((current) => current?.id === id ? withProjectSummary(current, updated) : current);
    }).catch(() => {
      // Keep the last saved summary; the next visible list/detail refresh retries it.
    }).finally(() => { if (summaryRequest.current === controller) summaryRequest.current = null; });
  }

  async function loadMoreProjects() {
    if (!nextCursor || loadingMore) return;
    const generation = listGeneration.current;
    const mounted = lifetime.current;
    setLoadingMore(true);
    try {
      const page = await listProjects(nextCursor);
      if (mounted !== lifetime.current || generation !== listGeneration.current) return;
      setProjects((current) => [...current, ...page.items.filter((item) => !current.some(({ id }) => id === item.id))]);
      setNextCursor(page.next_cursor);
    } catch (reason) { if (mounted === lifetime.current && generation === listGeneration.current) setError(messageOf(reason)); }
    finally { if (mounted === lifetime.current) setLoadingMore(false); }
  }

  async function loadMoreConversations() {
    if (!selectedId || !conversationCursor || detailLoading) return;
    const id = selectedId;
    const mounted = lifetime.current;
    setDetailLoading(true);
    try {
      const page = await listProjectConversations(id, { cursor: conversationCursor });
      if (mounted !== lifetime.current || selection.current !== id) return;
      setConversations((current) => [...current, ...page.items.filter((item) => !current.some(({ id: saved }) => saved === item.id))]);
      setConversationCursor(page.next_cursor);
    } catch (reason) { if (mounted === lifetime.current && selection.current === id) setError(messageOf(reason)); }
    finally { if (mounted === lifetime.current && selection.current === id) setDetailLoading(false); }
  }

  return <div className="projects-workspace">
    <aside className="projects-directory" aria-label="Projects" inert={creating ? true : undefined}>
      <SidebarHeader action={<SidebarCreateButton onClick={() => setCreating(true)}>New project</SidebarCreateButton>} />
      <SidebarHeading>Projects</SidebarHeading>
      <div className="projects-directory-scroll">
      <select className="projects-compact-picker" aria-label="Choose project" value={selectedId ?? ""} onChange={(event) => select(event.target.value)}>
        <option value="">Choose a project</option>{projects.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
      </select>
      {loading ? <p className="project-empty" role="status">Loading projects…</p> : null}
      <nav className="projects-directory-list" aria-label="Project list">
        {projects.map((item) => <SidebarItemButton key={item.id} className="projects-directory-item" aria-current={selectedId === item.id ? "page" : undefined}
          aria-labelledby={`project-directory-name-${item.id}`} aria-describedby={`project-directory-summary-${item.id}`}
          onClick={() => select(item.id)}>
          <span className="projects-directory-title sidebar-item-title"><span id={`project-directory-name-${item.id}`} title={item.name}>{item.name}</span>
            {item.private_required ? <small className="projects-directory-private">Private</small> : null}</span>
          <ProjectDirectorySummary project={item} id={`project-directory-summary-${item.id}`} />
        </SidebarItemButton>)}
      </nav>
      {selectedSummary ? <div className="projects-compact-summary">
        <ProjectDirectorySummary project={selectedSummary} />
      </div> : null}
      {!loading && projects.length === 0 ? <p className="project-empty">No projects yet.</p> : null}
      {nextCursor ? <ActionButton disabled={loadingMore} onClick={() => void loadMoreProjects()}>{loadingMore ? "Loading…" : "More projects"}</ActionButton> : null}
      </div>
    </aside>
    <section className="projects-selected" aria-label="Selected project" inert={creating ? true : undefined}>
      {error ? <div className="projects-workspace-error" role="alert"><p>{error}</p><ActionButton onClick={() => setRefresh((value) => value + 1)}>Retry</ActionButton></div> : null}
      {project && project.id === selectedId ? <ProjectHome key={project.id} visible={visible} project={project} conversations={conversations}
        files={files} filesLoading={detailLoading} limits={limits} defaultModelId={defaultModelId}
        onProjectChange={(updated) => {
          onDirectoryChange?.();
          if (selection.current === updated.id) {
            listGeneration.current += 1; setLoading(false); setDetailLoading(false);
            setProject(updated);
          }
          setProjects((current) => current.map((item) => item.id === updated.id ? { ...item, ...updated } : item));
        }}
        onProjectDeleted={(id) => {
          onDirectoryChange?.();
          if (selection.current === id) {
            listGeneration.current += 1; setLoading(false);
            select("", "replace");
          }
          setProjects((current) => current.filter((item) => item.id !== id));
        }}
        onConversationCreated={(conversation) => {
          if (selection.current !== project.id) return;
          listGeneration.current += 1; setLoading(false); setDetailLoading(false);
          setConversations((current) => [conversation, ...current.filter(({ id }) => id !== conversation.id)]);
          refreshProjectSummary(project.id);
          if (active.current) onOpenConversation(conversation);
        }}
        onConversationSelected={onOpenConversation}
        onLoadMoreConversations={conversationCursor ? loadMoreConversations : undefined}
        loadingMoreConversations={detailLoading}
        onFilesChange={(updated) => { if (selection.current === project.id) setFiles(updated); }}
        onNewProjectAgent={onNewProjectAgent} onOpenProjectAgent={onOpenProjectAgent}
        onNewProjectWatch={onNewProjectWatch} onOpenProjectWatch={onOpenProjectWatch} />
        : <div className="projects-workspace-empty"><h1 className="workspace-page-title">{detailLoading ? "Opening project…" : "Your projects"}</h1><p>{detailLoading ? "Loading saved conversations and files." : "Choose a project or create one to keep related work together."}</p></div>}
    </section>
    {creating && visible ? <NewProjectDialog limits={limits} privateAvailable={models.some(({ id }) => id === "private")}
      onClose={() => setCreating(false)} onCreated={(created) => {
        if (!active.current) return;
        onDirectoryChange?.();
        listGeneration.current += 1;
        setLoading(false); setCreating(false);
        setProjects((current) => [created, ...current.filter(({ id }) => id !== created.id)]);
        select(created.id);
        setProject(created);
      }} /> : null}
  </div>;
}

function validChatCount(value: unknown): value is number { return typeof value === "number" && Number.isSafeInteger(value) && value >= 0; }

function ProjectDirectorySummary({ project, id }: { project: AudreyProject; id?: string }) {
  const count = project.conversation_count;
  const activity = project.last_activity_at ? new Date(project.last_activity_at) : null;
  const validActivity = activity && !Number.isNaN(activity.valueOf());
  const countLabel = validChatCount(count) ? `${count} ${count === 1 ? "chat" : "chats"}` : "Chat count unavailable";
  const fullActivity = validActivity ? new Intl.DateTimeFormat(undefined, { dateStyle: "full", timeStyle: "long" }).format(activity) : null;
  return <span className="projects-directory-summary sidebar-item-meta" id={id}>
    <span className="projects-directory-accessible">{`${project.private_required ? "Private project. " : ""}${countLabel}. ${fullActivity ? `Last activity ${fullActivity}` : "Activity unavailable"}.`}</span>
    <span className="projects-directory-chat-count" aria-hidden="true">{countLabel}</span>
    <span className="projects-directory-activity" aria-hidden="true">{validActivity ? <>
      <span>Last activity </span><time dateTime={activity.toISOString()} title={fullActivity ?? undefined}>
        {new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }).format(activity)}
      </time>
    </> : "Activity unavailable"}</span>
  </span>;
}

function withProjectSummary(current: AudreyProject, updated: AudreyProject): AudreyProject {
  return {
    ...current,
    ...(validChatCount(updated.conversation_count) ? { conversation_count: updated.conversation_count } : {}),
    ...(updated.last_activity_at && !Number.isNaN(Date.parse(updated.last_activity_at)) ? { last_activity_at: updated.last_activity_at } : {}),
  };
}

function messageOf(reason: unknown) { return reason instanceof Error ? reason.message : "Project is unavailable. Try again."; }
