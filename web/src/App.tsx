import { lazy, Suspense, useCallback, useEffect, useRef, useState, type MouseEvent } from "react";

import { PlusIcon } from "./ActionButton";
import { AudreyLoader } from "./AudreyLoader";
import { PullToRefresh } from "./PullToRefresh";
import { AdminPanel } from "./AdminPanel";
import builtryteWordmark from "./assets/brand/builtryte-wordmark.png";
import { AccountSettings } from "./AccountSettings";
import { FileManager } from "./FileManager";
import { AgentsWorkspace } from "./AgentsWorkspace";
import { ProjectsWorkspace } from "./ProjectsWorkspace";
import { SearchSidebar } from "./SearchSidebar";
import { resolveSearchWorkspace } from "./searchNavigation";
import { useWorkspaceNavigation } from "./workspaceRoutes";
import "./App.css";
import "./TopbarFiles.css";
import {
  ApiError,
  getCapabilities,
  getCurrentUser,
  getCurrentUserPreferences,
  getAgentTask,
  getConversation,
  getProject,
  getProjectKnowledge,
  getWatch,
  listModels,
  listSkills,
  type AudreyModel,
  type AudreyProject,
  type AgentTask,
  type KnowledgeEntry,
  type PublicWatch,
  type Conversation,
  type SearchResult,
  type CapabilityHealth,
  type CurrentUser,
  type SkillSummary,
  type UserPreferences,
} from "./api";
import { canAssignKnowledge, type KnowledgeAgentRequest } from "./knowledgeAgents";

const ChatWorkspace = lazy(() =>
  import("./ChatWorkspace").then((module) => ({ default: module.ChatWorkspace })),
);

type SessionState =
  | { status: "loading" }
  | {
      status: "ready";
      user: CurrentUser;
      preferences: UserPreferences;
      models: AudreyModel[];
      skills: SkillSummary[];
    }
  | { status: "restricted"; user: CurrentUser }
  | { status: "unauthenticated" }
  | { status: "error"; message: string };

const ACCESS_BOOTSTRAP_DELAYS_MS = [
  0,
  500,
  1_000,
  2_000,
  4_000,
  7_500,
  15_000,
  7_500,
  7_500,
  10_000,
  10_000,
  10_000,
  10_000,
  10_000,
  10_000,
  10_000,
  5_000,
];
const ACCESS_BOOTSTRAP_WAIT_SECONDS = ACCESS_BOOTSTRAP_DELAYS_MS.reduce(
  (total, delay) => total + delay,
  0,
) / 1_000;

function clearCloudflareAccessMessage() {
  const search = new URLSearchParams(window.location.search);
  if (!search.has("__cf_access_message")) return;
  search.delete("__cf_access_message");
  const query = search.toString();
  window.history.replaceState(
    window.history.state,
    "",
    `${window.location.pathname}${query ? `?${query}` : ""}${window.location.hash}`,
  );
}

export function App() {
  const [session, setSession] = useState<SessionState>({ status: "loading" });
  const [capabilityHealth, setCapabilityHealth] = useState<CapabilityHealth | null>(null);
  const [healthUnavailable, setHealthUnavailable] = useState(false);
  const [workspaceRevision, setWorkspaceRevision] = useState(0);
  const [sessionRevision, setSessionRevision] = useState(0);
  const { activeWorkspace, href, panel, routeRequest, restoreLocation, openWorkspace, onNavigate,
    openPanel, closePanel, resetWorkspaces } = useWorkspaceNavigation();
  const [navigationOpen, setNavigationOpen] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const [compactSearch, setCompactSearch] = useState(() => window.matchMedia?.("(max-width: 1279px)").matches ?? false);
  const searchLauncher = useRef<HTMLButtonElement>(null);
  const [searchOpenRequest, setSearchOpenRequest] = useState<{ query: string; serial: number }>();
  const [activeAgentCount, setActiveAgentCount] = useState(0);
  const [mobileMenuHost, setMobileMenuHost] = useState<HTMLDivElement | null>(null);
  const [mobileNewChatHost, setMobileNewChatHost] = useState<HTMLDivElement | null>(null);
  const [showAccessHandoff, setShowAccessHandoff] = useState(true);
  const [projectLinkError, setProjectLinkError] = useState("");
  const [composerProjectRequest, setComposerProjectRequest] = useState<{ project: AudreyProject; serial: number; owner: string }>();
  const [composerKnowledgeRequest, setComposerKnowledgeRequest] = useState<KnowledgeAgentRequest & { owner: string }>();
  const [externalAgentRequest, setExternalAgentRequest] = useState<{ task: AgentTask; serial: number; owner: string }>();
  const [composerWatchProjectRequest, setComposerWatchProjectRequest] = useState<{ project: AudreyProject; serial: number; owner: string }>();
  const [externalWatchRequest, setExternalWatchRequest] = useState<{ watch: PublicWatch; serial: number; owner: string }>();
  const [projectOpenRequest, setProjectOpenRequest] = useState<{ project: AudreyProject; serial: number; owner: string }>();
  const [conversationOpenRequest, setConversationOpenRequest] = useState<{ conversation: Conversation; messageId?: string; serial: number; owner: string }>();
  const [projectDirectoryRevision, setProjectDirectoryRevision] = useState(0);
  const [fileOpenRequest, setFileOpenRequest] = useState<{ fileId: string; artifact: Extract<SearchResult["target"], { kind: "file" }>["artifact"]; initialPdfPage?: number; initialMediaSeconds?: number; owner: string }>();
  const [fileUploadRequest, setFileUploadRequest] = useState<{ files: File[]; owner: string }>();
  const projectNavigation = useRef<{ serial: number; controller: AbortController | null }>({ serial: 0, controller: null });
  const workspaceOwner = session.status === "ready" ? `${session.user.id}:${workspaceRevision}` : "";
  const cancelProjectNavigation = useCallback(() => {
    projectNavigation.current.controller?.abort();
    projectNavigation.current.controller = null;
    projectNavigation.current.serial += 1;
  }, []);
  useEffect(() => () => cancelProjectNavigation(), [workspaceOwner, cancelProjectNavigation]);

  async function readProjectLink(
    read: (signal: AbortSignal, serial: number) => Promise<void>,
    signal?: AbortSignal,
  ) {
    cancelProjectNavigation();
    const controller = new AbortController();
    const serial = projectNavigation.current.serial;
    projectNavigation.current.controller = controller;
    const abort = () => controller.abort();
    signal?.addEventListener("abort", abort, { once: true });
    if (signal?.aborted) controller.abort();
    setProjectLinkError("");
    try {
      if (!controller.signal.aborted) await read(controller.signal, serial);
    } catch (reason) {
      if (!controller.signal.aborted && projectNavigation.current.serial === serial) {
        setProjectLinkError(reason instanceof Error ? reason.message : "This Project link is unavailable. Refresh before trying again.");
      }
    } finally {
      signal?.removeEventListener("abort", abort);
      if (projectNavigation.current.controller === controller) projectNavigation.current.controller = null;
    }
  }

  async function newProjectAgent(project: AudreyProject, signal?: AbortSignal) {
    await readProjectLink(async (currentSignal, serial) => {
      const current = await getProject(project.id, currentSignal);
      if (currentSignal.aborted || projectNavigation.current.serial !== serial) return;
      if (current.id !== project.id) throw new Error("Agent tasks are unavailable for this Project.");
      setComposerProjectRequest({ project: current, serial, owner: workspaceOwner });
      setSearchOpen(false); setNavigationOpen(false); openWorkspace({ page: "agents", id: "new" });
    }, signal);
  }

  async function researchProjectKnowledge(project: AudreyProject, entry: KnowledgeEntry, signal?: AbortSignal) {
    await readProjectLink(async (currentSignal, serial) => {
      const [currentProject, currentEntry] = await Promise.all([
        getProject(project.id, currentSignal), getProjectKnowledge(project.id, entry.id, currentSignal),
      ]);
      if (currentSignal.aborted || projectNavigation.current.serial !== serial) return;
      if (currentProject.id !== project.id || currentEntry.id !== entry.id || currentEntry.revision !== entry.revision
        || !canAssignKnowledge(currentProject, currentEntry)) {
        throw new Error("This entry changed or is unavailable for an agent task. Refresh and review it before trying again.");
      }
      setComposerKnowledgeRequest({ project: currentProject, entry: currentEntry, serial, owner: workspaceOwner });
      setSearchOpen(false); setNavigationOpen(false); openWorkspace({ page: "agents", id: "new" });
    }, signal);
  }

  async function openProjectAgent(task: AgentTask, signal?: AbortSignal) {
    await readProjectLink(async (currentSignal, serial) => {
      const projectId = task.project_context?.project_id;
      if (!projectId) throw new Error("This saved agent is no longer linked to this Project.");
      const current = await getAgentTask(task.id, currentSignal);
      if (currentSignal.aborted || projectNavigation.current.serial !== serial) return;
      if (current.id !== task.id || current.project_context?.project_id !== projectId || !current.project_context.available) {
        throw new Error("This saved agent is no longer available in this Project. Refresh before trying again.");
      }
      setExternalAgentRequest({ task: current, serial, owner: workspaceOwner });
      setSearchOpen(false); setNavigationOpen(false); openWorkspace({ page: "agents", id: current.id });
    }, signal);
  }

  async function newProjectWatch(project: AudreyProject, signal?: AbortSignal) {
    await readProjectLink(async (currentSignal, serial) => {
      const current = await getProject(project.id, currentSignal);
      if (currentSignal.aborted || projectNavigation.current.serial !== serial) return;
      if (current.id !== project.id) throw new Error("Watches are unavailable for this Project.");
      setComposerWatchProjectRequest({ project: current, serial, owner: workspaceOwner });
      setSearchOpen(false); setNavigationOpen(false); openWorkspace({ page: "watches", id: "new" });
    }, signal);
  }

  async function openProjectWatch(watch: PublicWatch, signal?: AbortSignal) {
    await readProjectLink(async (currentSignal, serial) => {
      const projectId = watch.project?.id;
      if (!projectId) throw new Error("This saved watch is no longer linked to this Project.");
      const current = await getWatch(watch.id, currentSignal);
      if (currentSignal.aborted || projectNavigation.current.serial !== serial) return;
      if (current.id !== watch.id || current.project?.id !== projectId || !current.project.available) {
        throw new Error("This saved watch is no longer available in this Project. Refresh before trying again.");
      }
      if ((current.private_required || current.project.private_required)
          && (!current.private_required || current.source_kind !== "project_files" || !current.source_filename)) {
        throw new Error("This saved Private file watch is unavailable.");
      }
      setExternalWatchRequest({ watch: current, serial, owner: workspaceOwner });
      setSearchOpen(false); setNavigationOpen(false); openWorkspace({ page: "watches", id: current.id });
    }, signal);
  }

  async function openProjectById(projectId: string, requireOrdinary = false) {
    await readProjectLink(async (signal, serial) => {
      const project = await getProject(projectId, signal);
      if (signal.aborted || projectNavigation.current.serial !== serial) return;
      if (project.id !== projectId || (requireOrdinary && project.private_required)) throw new Error("This Project is unavailable.");
      setProjectOpenRequest({ project, serial, owner: workspaceOwner });
      setSearchOpen(false); setNavigationOpen(false); openWorkspace({ page: "projects", id: project.id });
    });
  }

  function openProjectPage(project: AudreyProject) {
    return openProjectById(project.id);
  }

  async function openProjectConversation(conversation: Conversation) {
    await readProjectLink(async (signal, serial) => {
      const current = await getConversation(conversation.id, signal);
      if (signal.aborted || projectNavigation.current.serial !== serial) return;
      if (current.id !== conversation.id || current.project_id !== conversation.project_id) {
        throw new Error("This conversation changed Projects. Refresh before opening it.");
      }
      setConversationOpenRequest({ conversation: current, serial, owner: workspaceOwner });
      setSearchOpen(false); setNavigationOpen(false); openWorkspace({ page: "chat", id: current.id });
    });
  }

  async function openSearchWorkspace(result: SearchResult, signal?: AbortSignal) {
    cancelProjectNavigation();
    const controller = new AbortController();
    const serial = projectNavigation.current.serial;
    projectNavigation.current.controller = controller;
    const abort = () => controller.abort();
    signal?.addEventListener("abort", abort, { once: true });
    if (signal?.aborted) controller.abort();
    try {
      if (controller.signal.aborted) return;
      const target = await resolveSearchWorkspace(result, controller.signal);
      if (controller.signal.aborted || projectNavigation.current.serial !== serial) return;
      switch (target.kind) {
        case "message":
          setConversationOpenRequest({ conversation: target.conversation, messageId: target.messageId, serial, owner: workspaceOwner });
          openWorkspace({ page: "chat", id: target.conversation.id });
          break;
        case "file":
          setFileOpenRequest({ fileId: target.file.id, artifact: target.artifact,
            initialPdfPage: target.initialPdfPage, initialMediaSeconds: target.initialMediaSeconds, owner: workspaceOwner });
          setFileUploadRequest(undefined);
          openPanel("files");
          break;
        case "agent":
          setExternalAgentRequest({ task: target.task, serial, owner: workspaceOwner });
          openWorkspace({ page: "agents", id: target.task.id });
          break;
        case "knowledge":
          setProjectOpenRequest({ project: target.project, serial, owner: workspaceOwner });
          openWorkspace({ page: "projects", id: target.project.id });
          break;
      }
      setSearchOpen(false); setNavigationOpen(false);
    } finally {
      signal?.removeEventListener("abort", abort);
      if (projectNavigation.current.controller === controller) projectNavigation.current.controller = null;
    }
  }

  useEffect(() => {
    const viewport = window.matchMedia?.("(max-width: 1279px)");
    if (!viewport) return;
    const update = (event: MediaQueryListEvent) => setCompactSearch(event.matches);
    viewport.addEventListener("change", update);
    return () => viewport.removeEventListener("change", update);
  }, []);

  const closeSearch = useCallback(() => {
    setSearchOpen(false);
    window.requestAnimationFrame(() => searchLauncher.current?.focus({ preventScroll: true }));
  }, []);

  const changeNavigation = useCallback((open: boolean) => {
    setNavigationOpen(open);
    if (open) setSearchOpen(false);
  }, []);

  useEffect(() => {
    let active = true;

    async function initializeSession() {
      let lastError: unknown;
      for (const delayMs of ACCESS_BOOTSTRAP_DELAYS_MS) {
        if (delayMs) {
          await new Promise((resolve) => window.setTimeout(resolve, delayMs));
        }
        if (!active) return;
        try {
          const user = await getCurrentUser();
          if (!active) return;
          clearCloudflareAccessMessage();
          setShowAccessHandoff(false);
          if (user.status !== "active") {
            if (active) setSession({ status: "restricted", user });
            return;
          }
          const [preferences, catalog, skillsCatalog] = await Promise.all([
            getCurrentUserPreferences(),
            listModels(),
            listSkills(),
          ]);
          if (active) {
            restoreLocation(user.groups.includes("admins"));
            setSession({
              status: "ready",
              user,
              preferences,
              models: catalog.items,
              skills: skillsCatalog.items,
            });
          }
          return;
        } catch (error) {
          lastError = error;
          const retryable = error instanceof ApiError
            && (error.status === 401 || error.status === 403);
          if (!retryable) break;
        }
      }

      if (!active) return;
      if (lastError instanceof ApiError
        && (lastError.status === 401 || lastError.status === 403)) {
        setSession({ status: "unauthenticated" });
        return;
      }
      setSession({
        status: "error",
        message: lastError instanceof Error
          ? lastError.message
          : "Audrey is unavailable.",
      });
    }

    void initializeSession();

    return () => {
      active = false;
    };
  }, [sessionRevision, restoreLocation]);

  const sessionReady = session.status === "ready";
  const isAdmin = session.status === "ready" && session.user.groups.includes("admins");
  const previousPanel = useRef(panel);
  useEffect(() => {
    const closed = previousPanel.current;
    previousPanel.current = panel;
    // Close may traverse history asynchronously. Restore focus only after
    // the dialog has gone and the header is interactive again.
    if (closed && !panel && sessionReady) restoreHeaderActionFocus(closed);
  }, [panel, sessionReady]);

  useEffect(() => {
    if (!sessionReady) return;
    function restore() {
      // Back must honor the same locks as Escape and Close (e.g. a one-time
      // token awaiting acknowledgement or a file upload in progress).
      if (panel && document.querySelector("[data-panel-close]:disabled")) {
        openPanel(panel);
        return;
      }
      cancelProjectNavigation();
      setProjectLinkError("");
      setNavigationOpen(false);
      setSearchOpen(false);
      setFileOpenRequest(undefined);
      setFileUploadRequest(undefined);
      setComposerProjectRequest(undefined);
      setComposerKnowledgeRequest(undefined);
      setExternalAgentRequest(undefined);
      setComposerWatchProjectRequest(undefined);
      setExternalWatchRequest(undefined);
      setProjectOpenRequest(undefined);
      setConversationOpenRequest(undefined);
      restoreLocation(isAdmin);
    }
    window.addEventListener("popstate", restore);
    return () => window.removeEventListener("popstate", restore);
  }, [cancelProjectNavigation, isAdmin, restoreLocation, sessionReady, panel, openPanel]);

  useEffect(() => {
    if (!sessionReady) return;
    let active = true;
    const refresh = () => {
      void getCapabilities().then((health) => {
        if (!active) return;
        if (!["ready", "degraded", "unavailable"].includes(health?.status)
          || !health?.chat?.status || !health?.tools?.status
          || !health?.knowledge?.status) {
          throw new Error("Invalid capability health response.");
        }
        setCapabilityHealth(health);
        setHealthUnavailable(false);
      }).catch(() => {
        if (!active) return;
        setCapabilityHealth(null);
        setHealthUnavailable(true);
      });
    };
    refresh();
    const timer = window.setInterval(refresh, 30_000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [sessionReady]);

  const retrySession = () => {
    setShowAccessHandoff(true);
    setSession({ status: "loading" });
    setSessionRevision((current) => current + 1);
  };

  if (session.status === "loading") {
    if (showAccessHandoff) {
      return (
        <AudreyLoader
          key="access"
          fullscreen
          rimPassSeconds={60}
          label="Processing Cloudflare Authentication"
          message="Processing Cloudflare Authentication"
          detail="Please wait..."
        />
      );
    }
    return <AudreyLoader key="loading" fullscreen />;
  }

  if (session.status === "restricted") {
    return <AccountAccessState user={session.user} onRetry={retrySession} />;
  }

  if (session.status !== "ready") {
    return <SessionTimeout session={session} onRetry={retrySession} />;
  }

  function switchWorkspace(workspace: typeof activeWorkspace) {
    cancelProjectNavigation();
    setProjectLinkError("");
    setNavigationOpen(false);
    openWorkspace(workspace);
  }

  function followLink(event: MouseEvent<HTMLAnchorElement>, workspace: typeof activeWorkspace) {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    switchWorkspace(workspace);
  }

  const selectedFileRequest = fileOpenRequest?.owner === workspaceOwner ? fileOpenRequest : undefined;
  const workspaceVisible = !panel && !(searchOpen && compactSearch);
  const sessionActions = {
    user: session.user,
    capabilityHealth,
    healthUnavailable,
    onOpenFiles: (files?: File[]) => {
      setNavigationOpen(false);
      setSearchOpen(false);
      setFileOpenRequest(undefined);
      setFileUploadRequest(files?.length ? { files, owner: workspaceOwner } : undefined);
      openPanel("files");
    },
    onOpenSettings: () => {
      setNavigationOpen(false);
      setSearchOpen(false);
      openPanel("settings");
    },
    onOpenAdministration: () => {
      setNavigationOpen(false);
      setSearchOpen(false);
      openPanel("admin");
    },
    onNavigate: () => setNavigationOpen(false),
  };

  return (
    <div className="app-shell app-shell-ready" onClickCapture={cancelProjectNavigation}>
      <svg className="brand-filter" aria-hidden="true">
        <filter id="light-wordmark-on-dark" colorInterpolationFilters="sRGB">
          <feColorMatrix
            type="matrix"
            values="0 0 0 0 0.843  0 0 0 0 0.886  0 0 0 0 0.945  -1.5 -1.5 -1.5 0 4.45"
          />
        </filter>
      </svg>
      <header className="topbar" inert={navigationOpen || !workspaceVisible ? true : undefined}>
        <div className="topbar-mobile-menu" ref={setMobileMenuHost}>
          {activeWorkspace !== "chat" ? <button className="workspace-header-button" type="button" onClick={() => switchWorkspace("chat")} aria-label="Back to Chat">←</button> : null}
        </div>
        <a className="brand" href="/" aria-label="Audrey home" onClick={(event) => {
          if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
          event.preventDefault();
          setSearchOpen(false);
          switchWorkspace("chat");
        }}>
          <span className="brand-wordmark" aria-hidden="true">
            <img src={builtryteWordmark} alt="" />
          </span>
          <span className="brand-product">
            <span><span className="brand-initial">A</span>udrey</span>
          </span>
        </a>
        <nav className="app-workspace-navigation" aria-label="Workspaces">
          <a href={href.chat} aria-current={activeWorkspace === "chat" ? "page" : undefined} onClick={(event) => followLink(event, "chat")}>Chat</a>
          <a href={href.agents} aria-current={activeWorkspace === "agents" ? "page" : undefined} onClick={(event) => followLink(event, "agents")}>
            Agents{activeAgentCount > 0 ? <span className="agents-active-count" aria-label={`${activeAgentCount} active agent tasks`}>{activeAgentCount}</span> : null}
          </a>
          <a href={href.projects} aria-current={activeWorkspace === "projects" ? "page" : undefined} onClick={(event) => followLink(event, "projects")}>Projects</a>
          <button type="button" ref={searchLauncher} aria-label={searchOpen ? "Collapse Search" : "Open Search"} aria-expanded={searchOpen} aria-controls="app-search-sidebar" title="Search saved content" onClick={() => {
            if (searchOpen) { closeSearch(); return; }
            setNavigationOpen(false);
            setSearchOpen(true);
            setSearchOpenRequest((previous) => ({ query: "", serial: (previous?.serial ?? 0) + 1 }));
          }}>Search</button>
        </nav>
        <div className="topbar-mobile-new-chat" ref={setMobileNewChatHost} />
        <div className="app-header-tools">
          <SessionActions key={workspaceOwner} {...sessionActions} variant="header" />
        </div>
      </header>

      {activeWorkspace === "chat" && !navigationOpen && !panel && !searchOpen ? <PullToRefresh /> : null}

      <main className="native-main app-main-with-search" inert={panel ? true : undefined}>
        {projectLinkError ? <div className="app-project-link-error" role="alert"><p>{projectLinkError}</p><button type="button" aria-label="Dismiss Project link error" onClick={() => setProjectLinkError("")}>×</button></div> : null}
        <div className="app-primary-workspaces" inert={searchOpen && compactSearch ? true : undefined}>
        <div className="app-workspace-view" hidden={activeWorkspace !== "chat"} inert={activeWorkspace !== "chat" ? true : undefined}>
          <Suspense fallback={<AudreyLoader fullscreen label="Loading Audrey workspace" />}>
            <ChatWorkspace
              key={`${session.user.id}:${workspaceRevision}`}
              visible={activeWorkspace === "chat" && workspaceVisible}
              user={session.user}
              preferences={session.preferences}
              models={session.models}
              skills={session.skills}
              navigationOpen={navigationOpen}
              onNavigationOpenChange={changeNavigation}
              mobileMenuHost={activeWorkspace === "chat" ? mobileMenuHost : null}
              mobileNewChatHost={activeWorkspace === "chat" ? mobileNewChatHost : null}
              menuActions={<SessionActions {...sessionActions} variant="drawer" />}
              menuFooter={<SessionActions {...sessionActions} variant="footer" />}
              routeRequest={routeRequest?.page === "chat" ? routeRequest : undefined}
              onNavigate={onNavigate}
              conversationOpenRequest={conversationOpenRequest?.owner === workspaceOwner ? conversationOpenRequest : undefined}
              projectDirectoryRevision={projectDirectoryRevision}
              onNewProjectAgent={newProjectAgent}
              onResearchProjectKnowledge={researchProjectKnowledge}
              onOpenProjectAgent={openProjectAgent}
              onNewProjectWatch={newProjectWatch}
              onOpenProjectWatch={openProjectWatch}
              onOpenProject={openProjectPage}
            />
          </Suspense>
        </div>
        <div className="app-workspace-view" hidden={activeWorkspace !== "agents"} inert={activeWorkspace !== "agents" ? true : undefined}>
          <AgentsWorkspace key={`${session.user.id}:${workspaceRevision}`} visible={activeWorkspace === "agents" && workspaceVisible} timezone={session.preferences.timezone} onActiveCountChange={setActiveAgentCount} navigationOpen={navigationOpen} onNavigationOpenChange={changeNavigation}
            routeRequest={routeRequest?.page === "agents" || routeRequest?.page === "watches" ? routeRequest : undefined}
            onNavigate={onNavigate}
            composerProjectRequest={composerProjectRequest?.owner === workspaceOwner ? composerProjectRequest : undefined}
            composerKnowledgeRequest={composerKnowledgeRequest?.owner === workspaceOwner ? composerKnowledgeRequest : undefined}
            externalAgentRequest={externalAgentRequest?.owner === workspaceOwner ? externalAgentRequest : undefined}
            composerWatchProjectRequest={composerWatchProjectRequest?.owner === workspaceOwner ? composerWatchProjectRequest : undefined}
            externalWatchRequest={externalWatchRequest?.owner === workspaceOwner ? externalWatchRequest : undefined}
            onOpenProject={(projectId) => void openProjectById(projectId, true)}
            onOpenWatchProject={(projectId) => void openProjectById(projectId)} />
        </div>
        <div className="app-workspace-view" hidden={activeWorkspace !== "projects"} inert={activeWorkspace !== "projects" ? true : undefined}>
          <ProjectsWorkspace key={workspaceOwner} visible={activeWorkspace === "projects" && workspaceVisible} models={session.models}
            onDirectoryChange={() => setProjectDirectoryRevision((revision) => revision + 1)}
            routeRequest={routeRequest?.page === "projects" ? routeRequest : undefined}
            onNavigate={onNavigate}
            openRequest={projectOpenRequest?.owner === workspaceOwner ? projectOpenRequest : undefined}
            onOpenConversation={(conversation) => void openProjectConversation(conversation)}
            onNewProjectAgent={newProjectAgent} onOpenProjectAgent={openProjectAgent}
            onNewProjectWatch={newProjectWatch} onOpenProjectWatch={openProjectWatch} />
        </div>
        </div>
        {searchOpen && compactSearch ? <button type="button" className="app-search-backdrop" tabIndex={-1} aria-label="Dismiss Search" onClick={closeSearch} /> : null}
        <SearchSidebar key={`${session.user.id}:${workspaceRevision}`} open={searchOpen} modal={compactSearch} openRequest={searchOpenRequest} onClose={closeSearch} onOpenWorkspace={openSearchWorkspace} />
      </main>
      {panel === "files" ? (
        <FileManager key={JSON.stringify([workspaceOwner, selectedFileRequest?.fileId, selectedFileRequest?.artifact, selectedFileRequest?.initialPdfPage, selectedFileRequest?.initialMediaSeconds])}
          initialFileId={selectedFileRequest?.fileId}
          initialArtifact={selectedFileRequest?.artifact}
          initialPdfPage={selectedFileRequest?.initialPdfPage}
          initialMediaSeconds={selectedFileRequest?.initialMediaSeconds}
          initialUploadFiles={fileUploadRequest?.owner === workspaceOwner ? fileUploadRequest.files : undefined}
          onClose={closePanel} />
      ) : null}
      {panel === "settings" ? (
        <AccountSettings
          user={session.user}
          preferences={session.preferences}
          onUserChange={(user) => {
            setSession((current) =>
              current.status === "ready" ? { ...current, user } : current,
            );
          }}
          onPreferencesChange={(preferences) => {
            setSession((current) =>
              current.status === "ready" ? { ...current, preferences } : current,
            );
          }}
          onDataPurgeAttempted={() => {
            cancelProjectNavigation();
            setSearchOpen(false);
            setSearchOpenRequest(undefined);
            resetWorkspaces();
            setWorkspaceRevision((current) => current + 1);
            void Promise.all([
              getCurrentUser(),
              getCurrentUserPreferences(),
              listModels(),
              listSkills(),
            ])
              .then(([user, preferences, catalog, skillsCatalog]) => {
                setSession({
                  status: "ready",
                  user,
                  preferences,
                  models: catalog.items,
                  skills: skillsCatalog.items,
                });
              })
              .catch(() => undefined);
          }}
          onClose={closePanel}
        />
      ) : null}
      {panel === "admin" && isAdmin ? (
        <AdminPanel
          currentUserId={session.user.id}
          onChanged={() => {
            void listModels().then(({ items }) => {
              setSession((current) =>
                current.status === "ready" ? { ...current, models: items } : current,
              );
            });
          }}
          onClose={closePanel}
        />
      ) : null}
    </div>
  );
}

function AccountAccessState({
  user,
  onRetry,
}: {
  user: CurrentUser;
  onRetry: () => void;
}) {
  const pending = user.status === "pending";
  return (
    <main className="session-timeout account-access" aria-labelledby="account-access-title">
      <div className="account-access-card">
        <div className="account-access-brand">
          <span className="session-timeout-mark" aria-hidden="true"><span /></span>
          <p className="session-timeout-kicker">Audrey account</p>
        </div>
        <div className="account-access-message">
          <h1 id="account-access-title">
            {pending ? "Approval is pending" : "This account is disabled"}
          </h1>
          <p className="session-timeout-detail" role="status">
            {pending
              ? "An Audrey administrator needs to approve your account before you can open the workspace."
              : "Your secure sign-in is valid, but this Audrey account no longer has application access."}
          </p>
        </div>
        <dl className="account-access-identity">
          <dt>Signed in as</dt>
          <dd>{user.email}</dd>
        </dl>
        <div className="session-timeout-actions">
          <button className="session-retry-button" type="button" onClick={onRetry}>
            Check again
          </button>
          <a className="logout-button" href="/cdn-cgi/access/logout">Log out</a>
        </div>
      </div>
    </main>
  );
}

function SessionTimeout({
  session,
  onRetry,
}: {
  session:
    | { status: "unauthenticated" }
    | { status: "error"; message: string };
  onRetry: () => void;
}) {
  const timedOut = session.status === "unauthenticated";
  const title = timedOut
    ? "Sign-in is taking longer than expected"
    : "Audrey could not finish opening";
  const detail = timedOut
    ? `Cloudflare Access did not establish this browser session within ${ACCESS_BOOTSTRAP_WAIT_SECONDS} seconds.`
    : `The session check ended early. ${session.message}`;

  return (
    <main className="session-timeout" aria-labelledby="session-timeout-title">
      <div className="session-timeout-body">
        <span className="session-timeout-mark" aria-hidden="true">
          <span />
        </span>
        <p className="session-timeout-kicker">Secure connection</p>
        <h1 id="session-timeout-title">{title}</h1>
        <p className="session-timeout-detail" role="alert">
          {detail}
        </p>
        <div className="session-timeout-actions">
          <button
            className="session-retry-button"
            type="button"
            onClick={onRetry}
          >
            Retry session
          </button>
          <a className="logout-button" href="/cdn-cgi/access/logout">
            Log out
          </a>
        </div>
      </div>
    </main>
  );
}

function SessionActions({
  user,
  capabilityHealth,
  healthUnavailable,
  variant,
  onOpenFiles,
  onOpenSettings,
  onOpenAdministration,
  onNavigate,
}: {
  user: CurrentUser;
  capabilityHealth: CapabilityHealth | null;
  healthUnavailable: boolean;
  variant: "header" | "drawer" | "footer";
  onOpenFiles: (files?: File[]) => void;
  onOpenSettings: () => void;
  onOpenAdministration: () => void;
  onNavigate: () => void;
}) {
  const idPrefix = variant === "header" ? "app" : "app-drawer";
  const healthDetails = capabilityHealth
    ? `Chat: ${capabilityHealth.chat.status} · Tools: ${capabilityHealth.tools.status} · Knowledge: ${capabilityHealth.knowledge.status}`
    : undefined;

  return (
    <div
      className={`session-controls${variant === "drawer" ? " session-controls-drawer" : variant === "footer" ? " mobile-menu-footer" : ""}`}
      role="group"
      aria-label={variant === "footer" ? "Account actions" : variant === "drawer" ? "Menu actions" : "Session controls"}
    >
      {variant !== "footer" && (capabilityHealth?.status === "unavailable" ? (
        <span className="capability-badge capability-badge-unavailable" role="status" title={healthDetails}>
          Models offline
        </span>
      ) : healthUnavailable ? (
        <span className="capability-badge" role="status">
          Status unavailable
        </span>
      ) : null)}
      {variant === "header" ? <TopbarFilesAction onOpenFiles={onOpenFiles} /> : null}
      {variant === "footer" ? <div className="topbar-files-action" role="group" aria-label="File actions">
        <button
          id={`${idPrefix}-my-files-action`}
          className="my-files-button menu-navigation-action"
          type="button"
          onClick={() => onOpenFiles()}
        >
          <FilesIcon />
          <span>My Files</span>
        </button>
      </div> : null}
      {variant !== "drawer" ? <div className="account-actions" role="group" aria-label="Signed in user">
        {variant === "header" ? <button
          id={`${idPrefix}-account-action`}
          className="session-name"
          type="button"
          aria-label="Open account settings"
          title={`${user.display_name || user.email} · Account settings`}
          onClick={onOpenSettings}
        >
          <span className="session-account-name">{firstName(user)}</span>
        </button> : null}
        {user.groups.includes("admins") ? (
          <button
            id={`${idPrefix}-administration-action`}
            className={`admin-button${variant === "footer" ? " menu-navigation-action" : ""}`}
            type="button"
            onClick={onOpenAdministration}
          >
            Admin Panel
          </button>
        ) : null}
        {user.auth_provider === "cloudflare_access" ? (
          <a className={`logout-button${variant === "footer" ? " menu-navigation-action" : ""}`} href="/cdn-cgi/access/logout" onClick={onNavigate}>Log out</a>
        ) : null}
      </div> : null}
    </div>
  );
}

function TopbarFilesAction({ onOpenFiles }: { onOpenFiles: (files?: File[]) => void }) {
  const [open, setOpen] = useState(false);
  const group = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const picker = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) return;

    const dismissOutside = (event: PointerEvent) => {
      if (event.target instanceof Node && !group.current?.contains(event.target)) setOpen(false);
    };
    const dismissOnEscape = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      event.stopPropagation();
      setOpen(false);
      trigger.current?.focus();
    };
    const desktop = window.matchMedia?.("(min-width: 1101px)");
    const dismissOnResize = (event: MediaQueryListEvent) => {
      if (!event.matches) setOpen(false);
    };

    document.addEventListener("pointerdown", dismissOutside);
    document.addEventListener("keydown", dismissOnEscape, true);
    desktop?.addEventListener("change", dismissOnResize);
    return () => {
      document.removeEventListener("pointerdown", dismissOutside);
      document.removeEventListener("keydown", dismissOnEscape, true);
      desktop?.removeEventListener("change", dismissOnResize);
    };
  }, [open]);

  function openFiles(files?: File[]) {
    setOpen(false);
    onOpenFiles(files);
  }

  return (
    <div className="topbar-files-action topbar-file-dropdown" role="group" aria-label="File actions"
      ref={group} onBlur={(event) => {
        if (event.relatedTarget instanceof Node && !event.currentTarget.contains(event.relatedTarget)) setOpen(false);
      }}>
      <button
        id="app-my-files-action"
        className="my-files-button"
        type="button"
        aria-label="Add files to My Files"
        aria-expanded={open}
        aria-controls="app-file-actions"
        ref={trigger}
        onClick={() => open ? openFiles() : setOpen(true)}
      >
        <PlusIcon />
        <span>Add files</span>
      </button>
      <div id="app-file-actions" className="topbar-file-options" role="group" aria-label="File shortcuts" hidden={!open}>
        <button className="topbar-quick-add" type="button" onClick={() => picker.current?.click()}>
          <PlusIcon /> Quick add files
        </button>
        <button type="button" onClick={() => openFiles()}><FilesIcon /> Open My Files</button>
        <input
          type="file"
          aria-label="Quick add files from your device"
          hidden
          multiple
          ref={picker}
          onChange={(event) => {
            const files = Array.from(event.currentTarget.files ?? []);
            event.currentTarget.value = "";
            if (files.length) openFiles(files);
          }}
        />
      </div>
    </div>
  );
}

function FilesIcon() {
  return (
    <svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M3 7.5h7l2 2h9v8.5a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7.5Z" />
      <path d="M3 7.5V6a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v1.5" />
    </svg>
  );
}

function restoreHeaderActionFocus(panel: "files" | "settings" | "admin") {
  const actions = { files: "app-my-files-action", settings: "app-account-action", admin: "app-administration-action" };
  const trigger = window.innerWidth <= 1100
    ? document.querySelector<HTMLButtonElement>(".topbar-mobile-menu button")
    : document.getElementById(actions[panel]);
  trigger?.focus({ preventScroll: true });
}

function firstName(user: CurrentUser): string {
  const displayName = user.display_name.trim();
  if (displayName) return displayName.split(/\s+/u)[0];
  return user.email.split("@", 1)[0] || "Account";
}
