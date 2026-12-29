import { Children, isValidElement, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type FormEvent, type ReactNode } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";

import { ActionButton } from "./ActionButton";
import {
  actOnAgentTask,
  answerAgentInput,
  ApiError,
  createAgentTask,
  deleteAgentTask,
  getAgentTask,
  getActivityUnreadCount,
  getProject,
  listAgentTasks,
  listProjects,
  type AgentAction,
  type AgentTask,
  validPythonReleaseFilename,
  type AgentTestIssue,
  type AgentTestResult,
  type AgentAcceptanceResult,
  type AgentInputRequest,
  type AudreyProject,
  type AudreyProjectFile,
  type PublicWatch,
  type WatchRun,
  type ProjectLimits,
} from "./api";
import "./AgentsWorkspace.css";
import { AgentOutputs, AgentReleaseDecision, AgentWorkspaceDownload } from "./AgentOutputs";
import { AgentCodingBadge, AgentCodingOptions, type AgentCodingDraft } from "./AgentCodingOptions";
import { AgentRecentActivity } from "./AgentRecentActivity";
import { agentStatusLabel, hasApprovalEvidence } from "./agentStatus";
import { AgentFileInputsView, AgentFilePicker } from "./AgentFileInputs";
import { WatchesWorkspace } from "./WatchesWorkspace";
import { ActivityWorkspace } from "./ActivityWorkspace";
import { canAssignKnowledge, knowledgeTaskObjective, type KnowledgeAgentRequest } from "./knowledgeAgents";
import { NewProjectDialog } from "./ProjectWorkspace";
import { SidebarCreateButton } from "./SidebarCreateButton";
import { SidebarHeader, SidebarHeading, SidebarSectionTabs } from "./SidebarHeader";
import { SidebarItemButton } from "./SidebarItemButton";
import { useCatalogSelection } from "./useCatalogSelection";
import type { NavigateWorkspace, WorkspaceRouteRequest } from "./workspaceRoutes";

const PROJECT_CONTEXT_HELP = "Uses Project instructions and knowledge. Select files separately when the agent needs to read their text.";

function stepLabel(step: AgentTask["steps"][number] | undefined): string | undefined {
  return step ? ({ plan: "Plan", research: "Work", review: "Review" }[step.id]) : undefined;
}

function isMoving(task: AgentTask) {
  return task.status === "queued" || task.status === "running";
}

function taskStage(task: AgentTask) {
  if (task.approval_pending) return "Review ZIP";
  if (task.status === "waiting_for_input") return "Your answer is needed to continue";
  return stepLabel(task.steps.find((step) => step.status === "running"))
    ?? (task.status === "paused" ? "Completed steps saved" : task.status === "queued" ? "Waiting to start" : "Saved progress");
}

function canRedirect(task: AgentTask) {
  return task.status === "paused" || task.status === "waiting_for_input";
}

function canRecoverWorkspace(task: AgentTask) {
  const stalled = task.status === "paused" && Boolean(task.error?.trim());
  return (task.status === "failed" || stalled) && task.coding_workspace === true
    && task.project_context?.available === true && !task.approval_pending
    && !task.input_requests?.some((request) => request.answer === null);
}

function agentTitle(task: AgentTask) {
  return task.title?.trim() || task.objective;
}

function isFinished(task: AgentTask) {
  return ["completed", "cancelled", "failed"].includes(task.status);
}

function agentContextBlocked(task: AgentTask) {
  return Boolean(task.project_context && (!task.project_context.available || !task.project_context.current))
    || task.file_inputs?.current === false;
}

// Polls can finish after a user action. A saved newer revision always wins.
function mergeTasks(current: AgentTask[], incoming: AgentTask[], deleted: ReadonlySet<string>): AgentTask[] {
  const tasks = new Map(current.map((task) => [task.id, task]));
  for (const task of incoming) {
    if (deleted.has(task.id)) continue;
    const saved = tasks.get(task.id);
    const privateRequired = task.private_required ?? saved?.private_required;
    if ((saved?.revision ?? -1) > task.revision) continue;
    if (task.summary && saved) {
      const sameRevision = task.revision === saved.revision;
      tasks.set(task.id, {
        ...task,
        ...(privateRequired !== undefined ? { private_required: privateRequired } : {}),
        result: saved.result,
        outputs: task.outputs ?? saved.outputs,
        // Summaries omit tests. Detail reads recheck the workspace even when the task revision stays the same.
        test_result: saved.test_result,
        acceptance_result: saved.acceptance_result,
        independent_acceptance: saved.independent_acceptance,
        independent_result: saved.independent_result,
        coding_workspace: task.coding_workspace ?? saved.coding_workspace,
        coding_permissions: task.coding_permissions ?? saved.coding_permissions,
        python_release: task.python_release ?? saved.python_release,
        require_release_approval: saved.require_release_approval,
        allow_fixture_repairs: saved.allow_fixture_repairs,
        allow_inline_fixture_repairs: saved.allow_inline_fixture_repairs,
        release_approval: sameRevision ? saved.release_approval : undefined,
        directions: saved.directions,
        file_inputs: task.file_inputs ?? saved.file_inputs,
        input_requests: sameRevision ? saved.input_requests : task.input_requests,
        steps: task.steps.map((step) => {
          const previous = saved.steps.find(({ id }) => id === step.id);
          // List polls omit Work details even when a live operation advances the revision.
          // A rerun can reset completed Work before the next attempt starts.
          const keepWork = sameRevision || (task.attempts === saved.attempts && saved.status !== "completed"
            && (previous?.status !== "completed" || step.status === "completed"));
          return {
            ...step, result: previous?.result ?? "",
            ...(keepWork && previous?.progress ? { progress: previous.progress } : {}),
            ...(keepWork && previous?.work_checkpoints ? { work_checkpoints: previous.work_checkpoints } : {}),
          };
        }),
        summary: sameRevision ? saved.summary : true,
      });
    } else tasks.set(task.id, privateRequired === undefined ? task : { ...task, private_required: privateRequired });
  }
  return [...tasks.values()].sort((a, b) => b.created_at.localeCompare(a.created_at));
}

function messageOf(reason: unknown): string {
  return reason instanceof Error ? reason.message : "The request could not be completed.";
}

function objectiveTooLong(value: string): boolean {
  const text = value.trim();
  return Array.from(text).length > 6000 || new TextEncoder().encode(text).byteLength > 8000;
}

function newRequestId(): string {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
  const values = crypto.getRandomValues(new Uint32Array(4));
  return `agent-ui-${Array.from(values, (value) => value.toString(16)).join("-")}`;
}

interface AgentsWorkspaceProps {
  visible?: boolean;
  routeRequest?: WorkspaceRouteRequest;
  onNavigate?: NavigateWorkspace;
  timezone?: string;
  onActiveCountChange?: (count: number) => void;
  navigationOpen?: boolean;
  onNavigationOpenChange?: (open: boolean) => void;
  composerProjectRequest?: { project: AudreyProject; serial: number };
  composerKnowledgeRequest?: KnowledgeAgentRequest;
  externalAgentRequest?: { task: AgentTask; serial: number };
  composerWatchProjectRequest?: { project: AudreyProject; serial: number };
  externalWatchRequest?: { watch: PublicWatch; serial: number };
  onOpenProject?: (projectId: string) => void;
  onOpenWatchProject?: (projectId: string) => void;
}

interface AnswerDraft { text: string; revision: number }
function inputDraftKey(taskId: string, requestId: string) { return JSON.stringify([taskId, requestId]); }

export function AgentsWorkspace(props: AgentsWorkspaceProps) {
  const [view, setView] = useState<"new" | "watches" | "agents">("agents");
  const [watchesOpened, setWatchesOpened] = useState(false);
  const [restoredSerial, setRestoredSerial] = useState<number>();
  const { routeRequest, onNavigate } = props;
  if (routeRequest && routeRequest.serial !== restoredSerial) {
    setRestoredSerial(routeRequest.serial);
    if (routeRequest.page === "watches") {
      setWatchesOpened(true);
      setView("watches");
    } else if (routeRequest.page === "agents") {
      setView(routeRequest.id === "new" ? "new" : "agents");
    }
  }
  const [watchHistoryRequest, setWatchHistoryRequest] = useState(0);
  const [updatesOpened, setUpdatesOpened] = useState(false);
  const [updatesOpen, setUpdatesOpen] = useState(false);
  const [internalNavigationOpen, setInternalNavigationOpen] = useState(false);
  const [agentRequest, setAgentRequest] = useState<{ task: AgentTask; serial: number }>();
  const [watchRequest, setWatchRequest] = useState<{ watch: PublicWatch; run: WatchRun; serial: number }>();
  const requestSerial = useRef(0);
  const hubRef = useRef<HTMLElement>(null);
  const externalSerial = useRef<number | null>(null);
  const composerSerial = useRef<number | null>(null);
  const watchComposerSerial = useRef<number | null>(null);
  const watchExternalSerial = useRef<number | null>(null);
  const taskRevisions = useRef(new Map<string, number>());
  const receiveTasks = useCallback((tasks: AgentTask[]) => {
    taskRevisions.current = new Map(tasks.map((task) => [task.id, task.revision]));
  }, []);
  const [unread, setUnread] = useState(0);
  const unreadGeneration = useRef(0);
  const visible = props.visible ?? true;
  const navigationOpen = props.navigationOpen ?? internalNavigationOpen;
  const onNavigationOpenChange = props.onNavigationOpenChange;
  const setNavigationOpen = useCallback((open: boolean) => {
    setInternalNavigationOpen(open);
    onNavigationOpenChange?.(open);
  }, [onNavigationOpenChange]);
  const receiveUnread = useCallback((count: number) => {
    unreadGeneration.current += 1;
    setUnread(count);
  }, []);
  useEffect(() => {
    const request = props.externalAgentRequest;
    if (!request || externalSerial.current === request.serial) return;
    externalSerial.current = request.serial;
    let current = true;
    queueMicrotask(() => {
      if (!current) return;
      setAgentRequest({ task: request.task, serial: ++requestSerial.current }); setView("agents");
    });
    return () => { current = false; };
  }, [props.externalAgentRequest]);
  useEffect(() => {
    const request = !props.composerKnowledgeRequest || (props.composerProjectRequest?.serial ?? -1) > props.composerKnowledgeRequest.serial
      ? props.composerProjectRequest : props.composerKnowledgeRequest;
    if (!request || composerSerial.current === request.serial) return;
    composerSerial.current = request.serial;
    let current = true;
    queueMicrotask(() => { if (current) setView("new"); });
    return () => { current = false; };
  }, [props.composerProjectRequest, props.composerKnowledgeRequest]);
  useEffect(() => {
    const request = props.composerWatchProjectRequest;
    if (!request || watchComposerSerial.current === request.serial) return;
    watchComposerSerial.current = request.serial;
    let current = true;
    queueMicrotask(() => { if (current) { setWatchesOpened(true); setView("watches"); } });
    return () => { current = false; };
  }, [props.composerWatchProjectRequest]);
  useEffect(() => {
    const request = props.externalWatchRequest;
    if (!request || watchExternalSerial.current === request.serial) return;
    watchExternalSerial.current = request.serial;
    let current = true;
    queueMicrotask(() => { if (current) { setWatchesOpened(true); setView("watches"); } });
    return () => { current = false; };
  }, [props.externalWatchRequest]);
  useEffect(() => {
    if (!visible) return;
    const controller = new AbortController();
    let inFlight = false;
    async function refreshCount() {
      if (inFlight || controller.signal.aborted || document.visibilityState === "hidden") return;
      inFlight = true;
      const generation = unreadGeneration.current;
      try {
        const result = await getActivityUnreadCount(controller.signal);
        if (!controller.signal.aborted && generation === unreadGeneration.current) setUnread(result.unread_count);
      } catch {
        // Retain the last known count when this small background read fails.
      } finally { inFlight = false; }
    }
    void refreshCount();
    const timer = window.setInterval(() => void refreshCount(), 15000);
    window.addEventListener("focus", refreshCount);
    document.addEventListener("visibilitychange", refreshCount);
    return () => {
      controller.abort();
      window.clearInterval(timer);
      window.removeEventListener("focus", refreshCount);
      document.removeEventListener("visibilitychange", refreshCount);
    };
  }, [visible]);
  function navigate(next: "agents" | "watches") {
    if (next === "watches") { setWatchesOpened(true); setWatchHistoryRequest((value) => value + 1); }
    if (next !== view) onNavigate?.({ page: next });
    const previousFocus = document.activeElement;
    setView(next);
    window.requestAnimationFrame(() => {
      if (document.activeElement !== previousFocus && document.activeElement !== document.body) return;
      hubRef.current?.querySelector<HTMLButtonElement>(
        '.agents-hub-view:not([hidden]) .agents-sidebar-tabs button[aria-current="page"]',
      )?.focus({ preventScroll: true });
    });
  }
  const sidebarTabs = <SidebarSectionTabs className="agents-sidebar-tabs" label="Agent sections">
    {([['agents', 'Agents'], ['watches', 'Watches']] as const).map(([tab, label]) => <button
      key={tab} type="button" aria-current={(tab === "agents" ? view !== "watches" : view === tab) ? "page" : undefined} onClick={() => navigate(tab)}
      aria-description={tab === "agents" && unread ? `${unread} unread updates` : undefined}
    >{label}{tab === "agents" && unread ? <span className="agents-active-count" aria-label={`${unread} unread notifications`}>{unread}</span> : null}</button>)}
  </SidebarSectionTabs>;
  const updates = <details className="agents-task-updates" open={updatesOpen} onToggle={(event) => {
    const open = event.currentTarget.open;
    setUpdatesOpen(open);
    if (open) setUpdatesOpened(true);
  }}><summary>Updates{unread ? <span className="agents-active-count">{unread}</span> : null}</summary>
    {updatesOpened ? <ActivityWorkspace compact visible={visible && view !== "watches" && updatesOpen} timezone={props.timezone} onUnreadChange={receiveUnread}
      isAgentResultCurrent={(task) => (taskRevisions.current.get(task.id) ?? -1) <= task.revision}
      onOpenAgent={(task) => {
        setAgentRequest({ task, serial: ++requestSerial.current }); setView("agents"); setNavigationOpen(false);
        onNavigate?.({ page: "agents", id: task.id });
      }}
      onOpenWatch={(watch, run) => {
        setWatchRequest({ watch, run, serial: ++requestSerial.current }); setWatchesOpened(true); setView("watches"); setNavigationOpen(false);
        onNavigate?.({ page: "watches", id: watch.id });
      }}
    /> : null}
  </details>;
  return <section className="agents-hub" aria-label="Agents workspace" ref={hubRef}>
    <div className="agents-hub-view" hidden={view === "watches"}><AgentTasksWorkspace {...props}
      navigationOpen={navigationOpen} onNavigationOpenChange={setNavigationOpen}
      mainMode={view === "new" ? "new" : "agents"} sidebarTabs={sidebarTabs} updates={updates}
      onMainModeChange={setView} onTasksChange={receiveTasks} openRequest={agentRequest} visible={visible && view !== "watches"} /></div>
    {watchesOpened ? <div className="agents-hub-view" hidden={view !== "watches"}><WatchesWorkspace
      visible={visible && view === "watches"}
      routeRequest={routeRequest}
      onNavigate={onNavigate}
      timezone={props.timezone}
      navigationOpen={navigationOpen}
      onNavigationOpenChange={setNavigationOpen}
      openRequest={watchRequest}
      composerProjectRequest={props.composerWatchProjectRequest}
      externalWatchRequest={props.externalWatchRequest}
      onOpenProject={props.onOpenWatchProject ?? props.onOpenProject}
      sidebarTabs={sidebarTabs}
      historyRequest={watchHistoryRequest}
    /></div> : null}
  </section>;
}

function AgentTasksWorkspace({
  visible = true,
  routeRequest,
  onNavigate,
  timezone,
  onActiveCountChange,
  navigationOpen,
  onNavigationOpenChange,
  openRequest,
  onTasksChange,
  mainMode,
  sidebarTabs,
  updates,
  onMainModeChange,
  composerProjectRequest,
  composerKnowledgeRequest,
  onOpenProject,
}: AgentsWorkspaceProps & {
  openRequest?: { task: AgentTask; serial: number };
  onTasksChange: (tasks: AgentTask[]) => void;
  mainMode: "new" | "agents";
  sidebarTabs: ReactNode;
  updates: ReactNode;
  onMainModeChange: (mode: "new" | "agents") => void;
}) {
  const [compactNavigation, setCompactNavigation] = useState(() =>
    window.matchMedia?.("(max-width: 760px)").matches ?? false);
  const [internalNavigationOpen, setInternalNavigationOpen] = useState(false);
  const [tasks, setTasks] = useState<AgentTask[]>([]);
  const [objective, setObjective] = useState("");
  const [loading, setLoading] = useState(true);
  const [manualRefreshPending, setManualRefreshPending] = useState(false);
  const [refreshToken, setRefreshToken] = useState(0);
  const [detailRefreshToken, setDetailRefreshToken] = useState(0);
  const [error, setError] = useState("");
  const [refreshIssue, setRefreshIssue] = useState<{ message: string; quiet: boolean } | null>(null);
  const [composerError, setComposerError] = useState("");
  const [composerNotice, setComposerNotice] = useState("");
  const [composerFocus, setComposerFocus] = useState<{ needsChoice: boolean } | null>(null);
  const [notice, setNotice] = useState<{ text: string; taskId: string; revision?: number } | null>(null);
  const [busy, setBusy] = useState(false);
  const [answerDrafts, setAnswerDrafts] = useState<Record<string, AnswerDraft>>({});
  const [directionTaskId, setDirectionTaskId] = useState<string | null>(null);
  const directionButton = useRef<HTMLButtonElement>(null);
  const [projects, setProjects] = useState<AudreyProject[]>([]);
  const [projectsCursor, setProjectsCursor] = useState<string | null>(null);
  const [projectsLoading, setProjectsLoading] = useState(false);
  const [projectsError, setProjectsError] = useState("");
  const [projectRefresh, setProjectRefresh] = useState(0);
  const [projectLimits, setProjectLimits] = useState<ProjectLimits>({ max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 });
  const [creatingProject, setCreatingProject] = useState(false);
  const [composerProject, setComposerProject] = useState<AudreyProject | null>(null);
  const [composerCoding, setComposerCoding] = useState<AgentCodingDraft | null>(null);
  const invalidRelease = composerCoding?.pythonRelease !== undefined && !validPythonReleaseFilename(composerCoding.pythonRelease);
  const [composerFiles, setComposerFiles] = useState<{ projectId: string; files: AudreyProjectFile[] } | null>(null);
  const [composerOrigin, setComposerOrigin] = useState<{ id: string; revision: number } | null>(null);
  const [pendingKnowledgeRequest, setPendingKnowledgeRequest] = useState<KnowledgeAgentRequest | null>(null);
  const [unavailableProjectId, setUnavailableProjectId] = useState<string | null>(null);
  const [filter, setFilter] = useState<"all" | "active" | "finished">("all");
  const deletedIds = useRef(new Set<string>());
  const knownIds = useRef<Set<string> | null>(null);
  const manualRefresh = useRef(false);
  const mutationGeneration = useRef(0);
  const navigationGeneration = useRef(0);
  const busyRef = useRef(false);
  const appliedComposerFocus = useRef<typeof composerFocus>(null);
  const objectiveRef = useRef<HTMLTextAreaElement>(null);
  const newProjectRef = useRef<HTMLButtonElement>(null);
  const detailRef = useRef<HTMLElement>(null);
  const detailScrollRef = useRef<HTMLDivElement>(null);
  const sidebarRef = useRef<HTMLElement>(null);
  const sidebarToggleRef = useRef<HTMLButtonElement>(null);
  const createRequest = useRef<{ key: string; requestId: string } | null>(null);
  const mounted = useRef(false);
  const openedRequest = useRef<number | null>(null);
  const openedComposerRequest = useRef<number | null>(null);
  const projectsRequest = useRef<AbortController | null>(null);
  const activeCount = tasks.filter(isMoving).length;
  const hasActive = activeCount > 0;
  const sidebarOpen = visible && compactNavigation && (navigationOpen ?? internalNavigationOpen);
  const composing = mainMode === "new";
  const { selectedId, unavailable, restoring, serial, reconcile, select, remove } = useCatalogSelection(
    "agents", visible && !composing, routeRequest, onNavigate,
  );
  if (restoring) {
    setError(""); setNotice(null); setFilter("all");
  }
  const selected = tasks.find((task) => task.id === selectedId);
  const detailId = selected?.id;
  const editingDirection = !composing && !!selected && canRedirect(selected) && directionTaskId === detailId;
  if (directionTaskId && !editingDirection) setDirectionTaskId(null);

  function toggleDirection() {
    if (!selected || !canRedirect(selected)) return;
    setDirectionTaskId(editingDirection ? null : selected.id);
    if (editingDirection) directionButton.current?.focus({ preventScroll: true });
    else if (detailScrollRef.current) detailScrollRef.current.scrollTop = 0;
  }

  const taskNotice = selected && notice?.taskId === selected.id && (!notice.revision || notice.revision === selected.revision) ? notice.text : "";
  const visibleError = error || (unavailable ? "This agent is unavailable." : refreshIssue && !refreshIssue.quiet ? refreshIssue.message : "");

  // A task action can finish after the user navigates to another pane.
  useLayoutEffect(() => { navigationGeneration.current += 1; }, [visible, mainMode, serial]);

  const setSidebarOpen = useCallback((open: boolean) => {
    setInternalNavigationOpen(open);
    onNavigationOpenChange?.(open);
  }, [onNavigationOpenChange]);

  const closeSidebar = useCallback(() => {
    setSidebarOpen(false);
    window.requestAnimationFrame(() => sidebarToggleRef.current?.focus({ preventScroll: true }));
  }, [setSidebarOpen]);

  const focusComposer = useCallback((needsChoice: boolean) => {
    if (compactNavigation) setSidebarOpen(false);
    setComposerFocus({ needsChoice });
  }, [compactNavigation, setSidebarOpen]);

  useEffect(() => {
    if (!visible || !composing || sidebarOpen || busy || !composerFocus || appliedComposerFocus.current === composerFocus) return;
    const frame = window.requestAnimationFrame(() => {
      appliedComposerFocus.current = composerFocus;
      if (detailScrollRef.current) detailScrollRef.current.scrollTop = 0;
      const target = composerFocus.needsChoice ? detailRef.current?.querySelector<HTMLButtonElement>(".agents-knowledge-confirm button") : objectiveRef.current;
      target?.focus();
    });
    return () => window.cancelAnimationFrame(frame);
  }, [visible, composing, sidebarOpen, busy, composerFocus]);

  useEffect(() => {
    const viewport = window.matchMedia?.("(max-width: 760px)");
    if (!viewport) return;
    const updateViewport = (event: MediaQueryListEvent) => {
      const focused = document.activeElement;
      const focusInSidebar = focused instanceof HTMLElement && sidebarRef.current?.contains(focused);
      const focusOnToggle = focused === sidebarToggleRef.current;
      setCompactNavigation(event.matches);
      // Chat and Agents share the app drawer state. A hidden workspace must not
      // dismiss the visible workspace's navigation when the viewport changes.
      if (!visible) return;
      setSidebarOpen(false);
      if (event.matches && focusInSidebar) {
        window.requestAnimationFrame(() => sidebarToggleRef.current?.focus({ preventScroll: true }));
      } else if (!event.matches && focusOnToggle) {
        window.requestAnimationFrame(() => {
          const target = composing ? objectiveRef.current
            : sidebarRef.current?.querySelector<HTMLButtonElement>('.agents-sidebar-tabs button[aria-current="page"]');
          target?.focus({ preventScroll: true });
        });
      }
    };
    viewport.addEventListener("change", updateViewport);
    return () => viewport.removeEventListener("change", updateViewport);
  }, [setSidebarOpen, visible, composing]);

  useEffect(() => {
    if (!sidebarOpen || creatingProject) return;
    sidebarRef.current?.querySelector<HTMLButtonElement>(".agents-sidebar-close")?.focus({ preventScroll: true });
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        closeSidebar();
      } else if (event.key === "Tab") {
        const controls = Array.from(sidebarRef.current?.querySelectorAll<HTMLElement>(
          'button:not([disabled]), textarea:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), summary, [tabindex="0"]',
        ) ?? []).filter((element) => !element.closest('[hidden], details:not([open]) > :not(summary)'));
        const first = controls[0];
        const last = controls[controls.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last?.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first?.focus();
        }
      }
    };
    document.addEventListener("keydown", handleKey);
    return () => document.removeEventListener("keydown", handleKey);
  }, [closeSidebar, sidebarOpen, creatingProject]);

  useEffect(() => {
    if (creatingProject && (!visible || !composing)) {
      queueMicrotask(() => setCreatingProject(false));
    }
  }, [creatingProject, visible, composing]);

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  useEffect(() => { onActiveCountChange?.(activeCount); }, [activeCount, onActiveCountChange]);
  useEffect(() => { onTasksChange(tasks); }, [tasks, onTasksChange]);

  useEffect(() => {
    if (!visible) return;
    const controller = new AbortController(); projectsRequest.current?.abort(); projectsRequest.current = controller;
    queueMicrotask(() => { if (!controller.signal.aborted) { setProjectsLoading(true); setProjectsError(""); } });
    void listProjects(undefined, controller.signal).then((page) => {
      if (!controller.signal.aborted) { setProjects(page.items); setProjectsCursor(page.next_cursor); setProjectLimits(page.limits); }
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setProjectsError(`Could not load Projects. ${messageOf(reason)}`);
    }).finally(() => { if (!controller.signal.aborted) setProjectsLoading(false); });
    return () => { controller.abort(); projectsRequest.current?.abort(); };
  }, [visible, projectRefresh]);

  useEffect(() => {
    const knowledgeRequest = composerKnowledgeRequest && composerKnowledgeRequest.serial >= (composerProjectRequest?.serial ?? -1) ? composerKnowledgeRequest : undefined;
    const request = knowledgeRequest ?? composerProjectRequest;
    if (!visible || !request || (openedComposerRequest.current ?? -1) >= request.serial) return;
    let current = true;
    queueMicrotask(() => {
      if (!current) return;
      openedComposerRequest.current = request.serial;
      navigationGeneration.current += 1;
      setComposerError(""); setComposerNotice("");
      let needsChoice = false;
      if (knowledgeRequest) {
        if (!canAssignKnowledge(knowledgeRequest.project, knowledgeRequest.entry)) {
          setComposerError("This entry is unavailable for an agent task. Refresh and review it before trying again.");
          focusComposer(false);
          return;
        }
        const nextObjective = knowledgeTaskObjective(knowledgeRequest.entry);
        if (objective.trim() && (objective !== nextObjective || composerProject?.id !== request.project.id)) {
          setPendingKnowledgeRequest(knowledgeRequest);
          needsChoice = true;
        } else {
          if (composerProject?.id !== request.project.id) setComposerFiles(null);
          setComposerCoding(null);
          setObjective(nextObjective); setComposerProject(request.project); setUnavailableProjectId(null);
          setComposerOrigin({ id: knowledgeRequest.entry.id, revision: knowledgeRequest.entry.revision }); setPendingKnowledgeRequest(null);
        }
      } else {
        if (composerProject?.id !== request.project.id) {
          setComposerFiles(null);
          setComposerCoding(null);
        }
        setComposerProject(request.project); setUnavailableProjectId(null); setComposerOrigin(null); setPendingKnowledgeRequest(null);
      }
      focusComposer(needsChoice);
    });
    return () => { current = false; };
  }, [visible, composerProjectRequest, composerKnowledgeRequest, focusComposer, objective, composerProject?.id]);

  useEffect(() => {
    if (!visible || !openRequest || openedRequest.current === openRequest.serial) return;
    openedRequest.current = openRequest.serial;
    mutationGeneration.current += 1;
    navigationGeneration.current += 1;
    knownIds.current?.add(openRequest.task.id);
    // The Activity reader has resolved the exact owned saved revision first.
    // Queue state updates so navigation effects can settle before focusing the result.
    const controller = new AbortController();
    queueMicrotask(() => {
      if (controller.signal.aborted) return;
      setTasks((current) => mergeTasks(current, [openRequest.task], deletedIds.current));
      select(openRequest.task.id); setFilter("all"); setError(""); setNotice(null);
      if (compactNavigation) setSidebarOpen(false);
      window.requestAnimationFrame(() => {
        if (detailScrollRef.current) detailScrollRef.current.scrollTop = 0;
        if (compactNavigation) detailRef.current?.focus({ preventScroll: true });
      });
    });
    return () => controller.abort();
  }, [visible, openRequest, compactNavigation, setSidebarOpen, select]);

  useEffect(() => {
    const controller = new AbortController();
    let inFlight = false;
    let retryTimer: number | undefined;
    async function refresh() {
      if (inFlight || controller.signal.aborted || document.visibilityState === "hidden") return;
      window.clearTimeout(retryTimer);
      inFlight = true;
      const generation = mutationGeneration.current;
      const manual = manualRefresh.current;
      manualRefresh.current = false;
      setManualRefreshPending(manual);
      try {
        const { items } = await listAgentTasks(controller.signal);
        if (controller.signal.aborted) return;
        setRefreshIssue(null);
        const incoming = items.filter((task) => !deletedIds.current.has(task.id));
        if (generation === mutationGeneration.current && !busyRef.current) {
          // This is the full retained catalog. Reconcile deletions from other sessions.
          const ids = new Set(incoming.map((task) => task.id));
          knownIds.current = ids;
          setTasks((current) => mergeTasks(current.filter((task) => ids.has(task.id)), incoming, deletedIds.current));
          reconcile(incoming);
        } else {
          setTasks((current) => mergeTasks(current, incoming, deletedIds.current));
          if (!busyRef.current) setRefreshToken((value) => value + 1);
        }
        setDetailRefreshToken((value) => value + 1);
      } catch (reason) {
        if (!controller.signal.aborted && generation === mutationGeneration.current && !busyRef.current) {
          const temporary = reason instanceof TypeError || reason instanceof ApiError && [502, 503, 504].includes(reason.status);
          setRefreshIssue({ message: `Could not refresh agents. ${messageOf(reason)}`,
            quiet: temporary && !manual && knownIds.current !== null });
          if (temporary && visible && !hasActive) retryTimer = window.setTimeout(() => void refresh(), 3000);
        }
      } finally {
        inFlight = false;
        if (!controller.signal.aborted) {
          setLoading(false);
          setManualRefreshPending(false);
        }
      }
    }
    void refresh();
    const timer = hasActive ? window.setInterval(() => void refresh(), 3000) : undefined;
    const onVisible = () => { if (visible || hasActive) void refresh(); };
    document.addEventListener("visibilitychange", onVisible);
    window.addEventListener("focus", onVisible);
    return () => {
      controller.abort();
      window.clearTimeout(retryTimer);
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisible);
      window.removeEventListener("focus", onVisible);
    };
  }, [visible, hasActive, refreshToken, serial, reconcile]);

  function refreshAgents() {
    manualRefresh.current = true;
    setError("");
    setRefreshIssue(null);
    setRefreshToken((value) => value + 1);
  }

  useEffect(() => {
    if (!detailId || !visible || composing) return;
    const controller = new AbortController();
    const generation = mutationGeneration.current;
    void getAgentTask(detailId, controller.signal).then((task) => {
      if (!controller.signal.aborted && task.id === detailId && (!knownIds.current || knownIds.current.has(task.id))) {
        setTasks((current) => mergeTasks(current, [task], deletedIds.current));
      }
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted && generation === mutationGeneration.current && !busyRef.current
        && !deletedIds.current.has(detailId) && (!knownIds.current || knownIds.current.has(detailId))) {
        setError(messageOf(reason));
      }
    });
    return () => controller.abort();
  }, [detailId, visible, composing, detailRefreshToken]);

  const dateFormatter = useMemo(() => {
    try {
      return new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short", timeZone: timezone });
    } catch {
      return new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });
    }
  }, [timezone]);

  function timestamp(value: string) {
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? "Time unavailable" : dateFormatter.format(date);
  }

  function showWorkflow(focus = false) {
    if (!visible) return;
    if (compactNavigation) setSidebarOpen(false);
    window.requestAnimationFrame(() => {
      if (detailScrollRef.current) detailScrollRef.current.scrollTop = 0;
      if (compactNavigation || focus) detailRef.current?.focus({ preventScroll: true });
    });
  }

  function selectTask(id: string) {
    navigationGeneration.current += 1;
    select(id);
    onNavigate?.({ page: "agents", id });
    onMainModeChange("agents");
    setError("");
    setNotice(null);
    showWorkflow();
  }

  async function loadMoreProjects() {
    if (!projectsCursor || projectsLoading) return;
    const controller = new AbortController(); projectsRequest.current?.abort(); projectsRequest.current = controller;
    setProjectsLoading(true); setProjectsError("");
    try {
      const page = await listProjects(projectsCursor, controller.signal);
      if (controller.signal.aborted || !mounted.current) return;
      setProjects((current) => [...new Map([...current, ...page.items].map((project) => [project.id, project])).values()]);
      setProjectsCursor(page.next_cursor);
    } catch (reason) { if (!controller.signal.aborted && mounted.current) setProjectsError(`Could not load more Projects. ${messageOf(reason)}`); }
    finally { if (!controller.signal.aborted && mounted.current) setProjectsLoading(false); }
  }

  async function startTask(text: string) {
    const trimmedObjective = text.trim();
    if (busyRef.current || invalidRelease || !trimmedObjective || objectiveTooLong(text) || pendingKnowledgeRequest || composerProject?.id === unavailableProjectId) return;
    const requestedProject = composerProject;
    const requestedOrigin = composerOrigin;
    const requestedFiles = composerFiles?.projectId === requestedProject?.id ? composerFiles?.files ?? [] : [];
    const requestedFileIds = requestedFiles.map(({ id }) => id);
    const coding = requestedProject ? composerCoding : null;
    const key = JSON.stringify([trimmedObjective, requestedProject?.id ?? null, requestedOrigin, requestedFileIds, coding]);
    const navigation = navigationGeneration.current;
    const draftSerial = openedComposerRequest.current;
    busyRef.current = true;
    mutationGeneration.current += 1;
    setBusy(true);
    setComposerError("");
    setComposerNotice("");
    let projectVerified = false;
    // Retain this identity after a lost response so Retry does not create duplicates.
    try {
      if (createRequest.current?.key !== key) {
        createRequest.current = { key, requestId: newRequestId() };
      }
      const { requestId } = createRequest.current;
      if (requestedProject) {
        const current = await getProject(requestedProject.id);
        if (!mounted.current) return;
        if (current.id !== requestedProject.id) throw new ApiError(404, "This Project is unavailable.");
        if (draftSerial === openedComposerRequest.current) setComposerProject(current);
        projectVerified = true;
      }
      let task: AgentTask;
      if (!requestedProject) {
        task = await createAgentTask(trimmedObjective, requestId);
      } else if (coding) {
        task = await createAgentTask(trimmedObjective, requestId, requestedProject.id, requestedOrigin ?? undefined,
          requestedFileIds.length ? requestedFileIds : undefined,
          {
            codingWorkspace: true,
            ...(coding.permissions.length < 3 ? { codingPermissions: coding.permissions } : {}),
            ...(coding.pythonRelease !== undefined ? { pythonRelease: coding.pythonRelease } : {}),
            ...(coding.requireReleaseApproval ? { requireReleaseApproval: true } : {}),
            ...(coding.allowFixtureRepairs ? { allowFixtureRepairs: true, allowInlineFixtureRepairs: true } : {}),
          });
      } else if (requestedFileIds.length) {
        task = await createAgentTask(trimmedObjective, requestId, requestedProject.id, requestedOrigin ?? undefined, requestedFileIds);
      } else if (requestedOrigin) {
        task = await createAgentTask(trimmedObjective, requestId, requestedProject.id, requestedOrigin);
      } else {
        task = await createAgentTask(trimmedObjective, requestId, requestedProject.id);
      }
      if (!mounted.current) return;
      createRequest.current = null;
      knownIds.current?.add(task.id);
      setTasks((current) => mergeTasks(current, [task], deletedIds.current));
      if (draftSerial === openedComposerRequest.current) {
        setObjective(""); setComposerOrigin(null); setComposerFiles(null); setComposerCoding(null);
      }
      if (navigation === navigationGeneration.current) {
        select(task.id);
        onNavigate?.({ page: "agents", id: task.id }, "replace");
        onMainModeChange("agents");
        setError(""); setNotice(null);
        setFilter("all");
        showWorkflow(true);
      }
    } catch (reason) {
      if (mounted.current && draftSerial === openedComposerRequest.current) {
        if (requestedProject && !projectVerified && reason instanceof ApiError && reason.status === 404) {
          setUnavailableProjectId(requestedProject.id);
        } else setComposerError(messageOf(reason));
      }
    } finally {
      busyRef.current = false;
      if (mounted.current) { setBusy(false); setRefreshToken((value) => value + 1); }
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void startTask(objective);
  }

  async function act(task: AgentTask, action: AgentAction) {
    const kind = typeof action === "string" ? action : action.action;
    if (busyRef.current || (["resume", "rerun", "redirect", "approve"].includes(kind) && agentContextBlocked(task))) return;
    if (action === "resume" && task.approval_pending) return;
    if (typeof action === "object") {
      if (task.summary || !canRedirect(task)) return;
      if (action.action !== "redirect" && (!task.approval_pending || task.release_approval?.id !== action.approval_id
        || task.release_approval.status !== "pending")) return;
      if (kind === "approve" && (!task.release_approval?.current || !hasApprovalEvidence(task))) return;
    }
    const navigation = navigationGeneration.current;
    busyRef.current = true;
    mutationGeneration.current += 1;
    setBusy(true);
    setError("");
    setNotice(null);
    try {
      const updated = await actOnAgentTask(task.id, action, task.revision);
      if (mounted.current) {
        setTasks((current) => mergeTasks(current, [updated], deletedIds.current));
        if (kind !== "rerun" && navigation === navigationGeneration.current) {
          const text = {
            pause: "Paused. Completed steps are saved.", cancel: "Cancelled. Saved files are kept.",
            resume: "Agent resumed.", redirect: "Direction saved. Replanning.",
            approve: "ZIP approved for My Files.", decline: "ZIP declined. Source kept.",
          }[kind];
          setNotice({ taskId: updated.id, revision: updated.revision, text });
        }
        if (action === "rerun" && navigation === navigationGeneration.current) {
          select(updated.id);
          onMainModeChange("agents");
          setFilter("all");
          showWorkflow(true);
        }
      }
    } catch (reason) {
      if (!mounted.current) return;
      if (reason instanceof ApiError && reason.status === 409) {
        try {
          const latest = await getAgentTask(task.id);
          if (mounted.current) {
            setTasks((current) => mergeTasks(current, [latest], deletedIds.current));
            setNotice({ taskId: task.id, text: "This agent changed while you were acting. Its latest saved state is shown; review it before trying again." });
          }
        } catch (reloadError) {
          if (mounted.current) setError(messageOf(reloadError));
        }
      } else setError(messageOf(reason));
    } finally {
      busyRef.current = false;
      if (mounted.current) { setBusy(false); setRefreshToken((value) => value + 1); }
    }
  }

  async function removeTask(task: AgentTask) {
    if (busyRef.current) return;
    busyRef.current = true;
    mutationGeneration.current += 1;
    setBusy(true);
    setError("");
    setNotice(null);
    try {
      await deleteAgentTask(task.id, task.revision);
      if (!mounted.current) return;
      deletedIds.current.add(task.id);
      knownIds.current?.delete(task.id);
      setTasks((current) => current.filter((item) => item.id !== task.id));
      remove(task.id);
      setAnswerDrafts((current) => Object.fromEntries(Object.entries(current).filter(([key]) => JSON.parse(key)[0] !== task.id)));
    } catch (reason) {
      if (!mounted.current) return;
      if (reason instanceof ApiError && reason.status === 409) {
        try {
          const latest = await getAgentTask(task.id);
          if (mounted.current) {
            setTasks((current) => mergeTasks(current, [latest], deletedIds.current));
            setNotice({ taskId: task.id, text: "This agent changed while you were acting. Its latest saved state is shown; review it before trying again." });
          }
        } catch (reloadError) {
          if (mounted.current) setError(messageOf(reloadError));
        }
      } else setError(messageOf(reason));
    } finally {
      busyRef.current = false;
      if (mounted.current) { setBusy(false); setRefreshToken((value) => value + 1); }
    }
  }

  async function answerInput(task: AgentTask, request: AgentInputRequest, draft: AnswerDraft) {
    if (busyRef.current || agentContextBlocked(task) || task.status !== "waiting_for_input" || draft.revision !== task.revision
      || request.answer !== null || task.input_requests?.find((item) => item.answer === null)?.id !== request.id) return;
    busyRef.current = true; mutationGeneration.current += 1;
    setBusy(true); setError(""); setNotice(null);
    try {
      const saved = await answerAgentInput(task.id, request.id, draft.revision, draft.text);
      if (!mounted.current) return;
      setTasks((current) => mergeTasks(current, [saved], deletedIds.current));
      setAnswerDrafts((current) => {
        const next = { ...current }; delete next[inputDraftKey(task.id, request.id)]; return next;
      });
      setNotice({ taskId: task.id, text: request.step_id === "research"
        ? "Answer saved. This agent will continue working with your answer."
        : "Answer saved. This agent will continue planning with your answer." });
    } catch (reason) {
      if (!mounted.current) return;
      if (reason instanceof ApiError && reason.status === 409) {
        try {
          const latest = await getAgentTask(task.id);
          if (!mounted.current) return;
          setTasks((current) => mergeTasks(current, [latest], deletedIds.current));
          setNotice({ taskId: task.id, text: "This agent changed while you were answering. Review its latest question and saved answers before continuing." });
        } catch (reloadError) { if (mounted.current) setError(messageOf(reloadError)); }
      } else setError(messageOf(reason));
    } finally {
      busyRef.current = false;
      if (mounted.current) { setBusy(false); setRefreshToken((value) => value + 1); }
    }
  }

  const selectedInput = selected?.input_requests?.find((request) => request.answer === null);
  const selectedInputKey = selected && selectedInput ? inputDraftKey(selected.id, selectedInput.id) : "";
  const selectedInputDraft = selected ? answerDrafts[selectedInputKey] ?? { text: "", revision: selected.revision } : undefined;
  const composerProjects = composerProject && !projects.some((project) => project.id === composerProject.id) ? [composerProject, ...projects] : projects;
  const shownTasks = tasks.filter((task) => filter === "all"
    || (filter === "finished" ? isFinished(task) : !isFinished(task)));
  const refreshButton = (
    <button type="button" className="agents-refresh" onClick={refreshAgents} disabled={manualRefreshPending}
      aria-label="Refresh agents" aria-busy={manualRefreshPending}>Refresh</button>
  );

  return (
    <section className="agents-workspace" aria-labelledby="agents-title" data-sidebar-open={sidebarOpen}>
      {compactNavigation ? <div className="agents-mobile-toolbar" inert={sidebarOpen ? true : undefined}>
        <button
          type="button"
          className="agents-secondary agents-sidebar-toggle"
          ref={sidebarToggleRef}
          aria-controls="agents-navigation"
          aria-expanded={sidebarOpen}
          onClick={() => setSidebarOpen(true)}
        >
          <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true"><path d="M4 5h16M4 12h16M4 19h16" /></svg>
          Agent controls
        </button>
        {composing ? <h2 className="workspace-page-title">New agent</h2> : <span>Workflow</span>}
      </div> : null}
      {sidebarOpen ? <button type="button" className="agents-sidebar-backdrop" tabIndex={-1} aria-label="Dismiss agent controls" onClick={closeSidebar} /> : null}
      <div className="agents-columns" inert={creatingProject ? true : undefined}>
        <aside
          className="agents-sidebar"
          id="agents-navigation"
          ref={sidebarRef}
          aria-label="Agents"
          role={compactNavigation ? "dialog" : undefined}
          aria-modal={sidebarOpen ? true : undefined}
          aria-hidden={compactNavigation && !sidebarOpen ? true : undefined}
          inert={compactNavigation && !sidebarOpen ? true : undefined}
        >
          {compactNavigation ? <header className="workspace-sidebar-mobile-heading">
            <h1 id="agents-title">Agents</h1>
            <button type="button" className="agents-secondary agents-sidebar-close" aria-label="Close agent controls" onClick={closeSidebar}>✕</button>
          </header> : null}
          <SidebarHeader action={<SidebarCreateButton className="agents-new-agent" disabled={busy} onClick={() => {
            onMainModeChange("new");
            onNavigate?.({ page: "agents", id: "new" });
            focusComposer(Boolean(pendingKnowledgeRequest));
          }}>New agent</SidebarCreateButton>}>{sidebarTabs}</SidebarHeader>
          {!compactNavigation ? <SidebarHeading id="agents-title" level={1} action={refreshButton}>
            Agents
          </SidebarHeading> : null}
          <div className="agents-sidebar-scroll">
            {(sidebarOpen || composing && !compactNavigation) && visibleError ? <p className="agents-error" role="alert">{visibleError}</p> : null}
            <div className="agents-history-toolbar">
              <div className="agents-filters" role="group" aria-label="Filter agents">
                {([['all', 'All'], ['active', 'Active'], ['finished', 'Finished']] as const).map(([value, label]) => (
                  <button key={value} type="button" aria-pressed={filter === value} onClick={() => setFilter(value)}>{label}</button>
                ))}
              </div>
              {compactNavigation ? refreshButton : null}
            </div>
            {refreshIssue?.quiet ? <p className="agents-empty" role="status">Showing saved agents. Retrying refresh…</p> : null}
            {loading ? <p className="agents-empty" role="status">Loading your agents…</p> : !shownTasks.length ? (
              <p className="agents-empty">{tasks.length ? "No agents in this view." : "No agents yet. Choose New agent to start."}</p>
            ) : (
              <ul className="agents-task-list">
                {shownTasks.map((task) => (
                  <li key={task.id}>
                    <SidebarItemButton className="agents-task-card" aria-pressed={!composing && selectedId === task.id} aria-label={`Open agent: ${agentTitle(task)}`} aria-description={agentStatusLabel(task)} onClick={() => selectTask(task.id)}>
                      <span className={`agents-status agents-status-${task.status}`}>{agentStatusLabel(task)}{task.private_required ? " · Private" : ""}</span>
                      <strong className="sidebar-item-title">{agentTitle(task)}</strong>
                      {task.project_context ? <span className="agents-project-badge sidebar-item-meta">Project: {task.project_context.project_name ?? "Unavailable"}</span> : null}
                      <span className="agents-task-stage sidebar-item-meta">{taskStage(task)}</span>
                      <time className="sidebar-item-meta" dateTime={task.updated_at}>Last activity {timestamp(task.updated_at)}</time>
                    </SidebarItemButton>
                  </li>
                ))}
              </ul>
            )}
            {updates}
          </div>
        </aside>

        <section className="agents-workflow chat-column" aria-label={composing ? "New agent" : "Selected agent"} ref={detailRef} tabIndex={-1} inert={sidebarOpen ? true : undefined}>
          {composing ? (!compactNavigation && (
            <div className="thread-header-shell">
              <header className="thread-header agents-detail-header">
                <h2 className="workspace-page-title">New agent</h2>
              </header>
            </div>
          )) : selected ? (
            <div className="thread-header-shell">
              <header className="thread-header agents-detail-header">
                <div className="thread-title agents-detail-title">
                  <div className="conversation-title-display agents-title-line">
                    <h2 className="workspace-page-title" title={agentTitle(selected)}>{agentTitle(selected)}</h2>
                    <span className={`agents-status agents-status-${selected.status}`}>{agentStatusLabel(selected)}</span>
                  </div>
                  {selected.private_required || selected.project_context || selected.coding_workspace || taskNotice || selected.status === "paused" ? (
                    <div className="agents-detail-meta">
                      {selected.private_required ? <span className="agents-status agents-private-badge" role="note" aria-label="Private agent">Private</span> : null}
                      {selected.project_context ? <AgentProjectContextBadge task={selected} onOpenProject={onOpenProject} /> : null}
                      {selected.coding_workspace === true ? <AgentCodingBadge permissions={selected.coding_permissions}
                        pythonRelease={selected.python_release} allowFixtureRepairs={selected.allow_fixture_repairs}
                        allowInlineFixtureRepairs={selected.allow_inline_fixture_repairs} /> : null}
                      {taskNotice ? <span className="agents-task-notice" role="status">{taskNotice}</span>
                        : selected.status === "paused" && !selected.approval_pending ? <span className="agents-task-notice">Completed steps are saved.</span> : null}
                    </div>
                  ) : null}
                </div>
                <AgentTaskControls
                  key={`${selected.id}:${isFinished(selected) ? selected.revision : "active"}:${visible}:${sidebarOpen}`}
                  task={selected}
                  busy={busy}
                  directionButton={directionButton}
                  editingDirection={editingDirection}
                  onToggleDirection={toggleDirection}
                  onAction={(action) => void act(selected, action)}
                  onDelete={() => void removeTask(selected)}
                />
              </header>
            </div>
          ) : null}
          {composing ? (
            <div className="agents-detail-scroll agents-draft-scroll" ref={detailScrollRef}>
              <form className="agents-composer agents-draft-form" onSubmit={submit}>
                <div className="agents-draft-objective">
                  <div className="agents-objective-heading">
                    <label htmlFor="agent-objective">Task objective</label>
                    <p id="agent-objective-help">Uses local models. Progress is saved while you’re away.</p>
                  </div>
                  <textarea
                    id="agent-objective"
                    ref={objectiveRef}
                    rows={4}
                    maxLength={6000}
                    value={objective}
                    onChange={(event) => setObjective(event.target.value)}
                    placeholder="Describe the task and desired result."
                    aria-describedby="agent-objective-help"
                    required
                    disabled={busy}
                  />
                  {objectiveTooLong(objective) ? <p role="alert" className="agents-error">Shorten the task objective to 6,000 characters and 8,000 UTF-8 bytes before starting. {composerOrigin ? "Your full entry remains saved in Project Knowledge." : "Your draft is kept."}</p> : null}
                </div>
                <div className="agents-draft-context">
                  <label htmlFor="agent-project">Project <span className="agents-optional">Optional</span></label>
                  <div className="agents-project-picker">
                    <select id="agent-project" aria-label="Project" value={composerProject?.id ?? ""} disabled={busy} onChange={(event) => {
                      setComposerProject(composerProjects.find((project) => project.id === event.target.value) ?? null); setUnavailableProjectId(null);
                      setComposerOrigin(null); setPendingKnowledgeRequest(null); setComposerFiles(null); setComposerCoding(null); setComposerError(""); setComposerNotice("");
                    }}>
                      <option value="">None</option>
                      {composerProjects.map((project) => <option key={project.id} value={project.id}>{project.name}{project.private_required ? " · Private" : ""}{project.id === unavailableProjectId ? " (unavailable)" : ""}</option>)}
                    </select>
                    <ActionButton ref={newProjectRef} size="md" plus disabled={busy} onClick={() => setCreatingProject(true)}>New project</ActionButton>
                  </div>
                  {composerProject?.private_required ? <p className="agents-private-help"><span className="agents-status agents-private-badge">Private</span> Local models and tools. Web access is unavailable.</p> : null}
                  {composerProject ? <p>{PROJECT_CONTEXT_HELP}</p> : null}
                  {projectsLoading ? <p role="status">Loading Projects…</p> : null}
                  {projectsError ? <div className="agents-project-error"><p role="alert">{projectsError}</p><button className="agents-secondary" type="button" disabled={projectsLoading} onClick={() => setProjectRefresh((value) => value + 1)}>Retry Projects</button></div> : null}
                  {projectsCursor ? <button className="agents-secondary" type="button" disabled={projectsLoading} onClick={() => void loadMoreProjects()}>Load more Projects</button> : null}
                  {composerProject?.id === unavailableProjectId ? <p className="agents-project-unavailable" role="alert">The selected Project is unavailable. Choose another Project or None.</p> : null}
                  {composerProject && composerProject.id !== unavailableProjectId ? <AgentCodingOptions
                    value={composerCoding} disabled={busy} onChange={setComposerCoding}
                  /> : null}
                  {composerProject && composerProject.id !== unavailableProjectId ? <AgentFilePicker key={composerProject.id}
                    projectId={composerProject.id} privateRequired={composerProject.private_required === true} selected={composerFiles?.projectId === composerProject.id ? composerFiles.files : []}
                    onChange={(files) => setComposerFiles({ projectId: composerProject.id, files })}
                    visible={visible && !sidebarOpen} disabled={busy} /> : null}
                  {pendingKnowledgeRequest ? <div className="agents-knowledge-confirm" role="group" aria-label="Use Project Knowledge entry">
                    <p>Your task draft is kept. Use this Project {pendingKnowledgeRequest.entry.kind} instead?</p>
                    <blockquote>{pendingKnowledgeRequest.entry.text}</blockquote>
                    <div><button className="agents-secondary" type="button" disabled={busy} onClick={() => {
                      if (composerProject?.id !== pendingKnowledgeRequest.project.id) setComposerFiles(null);
                      setComposerCoding(null);
                      setObjective(knowledgeTaskObjective(pendingKnowledgeRequest.entry)); setComposerProject(pendingKnowledgeRequest.project);
                      setComposerOrigin({ id: pendingKnowledgeRequest.entry.id, revision: pendingKnowledgeRequest.entry.revision });
                      setUnavailableProjectId(null); setPendingKnowledgeRequest(null); setComposerError(""); objectiveRef.current?.focus();
                    }}>Use entry</button><button className="agents-secondary" type="button" disabled={busy} onClick={() => { setPendingKnowledgeRequest(null); objectiveRef.current?.focus(); }}>Keep my draft</button></div>
                  </div> : null}
                  {composerOrigin ? <div className="agents-knowledge-origin"><p>From Project Knowledge · Revision {composerOrigin.revision}. Agent work keeps the entry open. Updating, closing or deleting it stops linked agents from continuing.</p>
                    <button className="agents-secondary" type="button" disabled={busy} onClick={() => { setComposerOrigin(null); objectiveRef.current?.focus(); }}>Remove entry link</button></div> : null}
                </div>
                {composerError ? <p className="agents-error" role="alert">{composerError}</p> : null}
                {composerNotice ? <p className="agents-notice" role="status">{composerNotice}</p> : null}
                <div className="agents-draft-actions">
                  {objective || composerOrigin || composerFiles?.files.length || composerCoding ? <ActionButton size="md" disabled={busy} onClick={() => { setObjective(""); setComposerOrigin(null); setComposerFiles(null); setComposerCoding(null); setPendingKnowledgeRequest(null); setComposerError(""); setComposerNotice(""); createRequest.current = null; objectiveRef.current?.focus(); }}>Clear draft</ActionButton> : null}
                  <ActionButton variant="create" size="md" type="submit" disabled={busy || invalidRelease || !objective.trim() || objectiveTooLong(objective) || Boolean(pendingKnowledgeRequest) || composerProject?.id === unavailableProjectId}>{busy ? "Saving…" : "Start agent"}</ActionButton>
                </div>
              </form>
            </div>
          ) : (
            <div className="agents-detail-scroll" role="region" aria-label="Agent progress and result" tabIndex={0} ref={detailScrollRef}>
              {!sidebarOpen && visibleError ? <p className="agents-error" role="alert">{visibleError}</p> : null}
              <div className="agents-detail">
                {selected ? (
                  <>
                    {canRedirect(selected) ? <AgentDirectionForm key={selected.id} revision={selected.revision}
                      open={editingDirection} onClose={toggleDirection}
                      disabled={busy || Boolean(selected.summary) || agentContextBlocked(selected)}
                      onSave={(instruction) => void act(selected, { action: "redirect", instruction })} /> : null}
                    <div className="agents-detail-disclosures">
                      <details className="agents-original-prompt">
                        <summary>Original prompt</summary>
                        <p tabIndex={0}>{selected.objective}</p>
                      </details>
                      {selected.directions?.length ? <details className="agents-input-history">
                        <summary>Directions ({selected.directions.length})</summary>
                        <ol tabIndex={0}>{selected.directions.map(({ instruction, created_at }, i) => <li key={i}>
                          <h3><time dateTime={created_at}>{timestamp(created_at)}</time></h3><p>{instruction}</p>
                        </li>)}</ol>
                      </details> : null}
                      {selected.input_requests?.some((request) => request.answer !== null) ? <details className="agents-input-history">
                        <summary aria-label="Questions and answers">Questions / answers</summary>
                        <ol tabIndex={0}>{selected.input_requests.filter((request) => request.answer !== null).map((request) => <li key={request.id}><h3>{request.step_id === "research" ? "Work question" : "Planning question"}</h3><p>{request.question}</p><h4>Your answer</h4><p>{request.answer}</p></li>)}</ol>
                      </details> : null}
                    </div>
                    {selected.project_context && (!selected.project_context.available || !selected.project_context.current) ? <p className="agents-project-context-notice">
                      {!selected.project_context.available ? "This Project is no longer available. Continuing or running this agent again is unavailable." : "The Project context has changed. Start a new agent to use its current instructions and knowledge."}
                    </p> : null}
                    <AgentFileInputsView inputs={selected.file_inputs} />
                    {selected.release_approval ? <AgentReleaseDecision
                      key={`${selected.id}:${selected.revision}:${selected.release_approval.id}:${visible}`}
                      task={selected} approval={selected.release_approval} busy={busy} blocked={agentContextBlocked(selected)}
                      onRefresh={refreshAgents} onDecide={(action, approval_id) => void act(selected, { action, approval_id })} />
                      : selected.approval_pending ? <p className="agents-notice" role="status">Loading ZIP approval…</p>
                      : selected.require_release_approval && !isFinished(selected) ? <p className="agents-input-help">Publishing the verified ZIP requires your approval.</p> : null}
                    {canRecoverWorkspace(selected)
                      ? <AgentWorkspaceDownload key={`${selected.id}:${selected.revision}:${visible}`} task={selected} />
                      : selected.error ? <p className="agents-error" role="alert">{selected.error}</p> : null}
                    {selected.status === "waiting_for_input" ? selectedInput && selectedInputDraft ? <AgentInputPanel request={selectedInput} revision={selected.revision} draft={selectedInputDraft} busy={busy} contextBlocked={agentContextBlocked(selected)}
                      onChange={(text) => setAnswerDrafts((current) => ({ ...current, [selectedInputKey]: { text, revision: current[selectedInputKey]?.revision ?? selected.revision } }))}
                      onUseLatest={() => setAnswerDrafts((current) => ({ ...current, [selectedInputKey]: { text: current[selectedInputKey]?.text ?? "", revision: selected.revision } }))}
                      onAnswer={() => void answerInput(selected, selectedInput, selectedInputDraft)} />
                      : <p className="agents-notice" role="status">{selected.summary ? "Loading the saved question…" : "The saved question is unavailable. Refresh this agent before answering."}</p> : null}
                    <div className="agents-progress-panels">
                      <section className="agents-plan agents-progress-panel" aria-labelledby="agent-plan-title">
                        <header className="agents-panel-header"><h3 id="agent-plan-title">Plan and progress</h3></header>
                        <div className="agents-plan-scroll" role="region" aria-label="Saved plan and progress" tabIndex={0}>
                          <ol className="agents-step-list">
                            {selected.steps.map((step) => <AgentStepProgress key={step.id} step={step} timestamp={timestamp} />)}
                          </ol>
                        </div>
                      </section>
                      <AgentRecentActivity key={selected.id} task={selected} visible={visible && !sidebarOpen} timezone={timezone} />
                    </div>
                    {selected.coding_workspace && selected.test_result ?
                      <AgentTests key={`${selected.id}:suite`} test={selected.test_result} timestamp={timestamp} release={Boolean(selected.python_release)} /> : null}
                    {selected.acceptance_result ?
                      <AgentTests key={`${selected.id}:acceptance`} test={selected.acceptance_result} timestamp={timestamp} release /> : null}
                    {selected.independent_result ?
                      <AgentTests key={`${selected.id}:independent`} test={selected.independent_result} timestamp={timestamp} release independent /> : null}
                    <AgentOutputs key={`${selected.id}:${visible}`} outputs={selected.outputs} />
                    <section className="agents-result" aria-labelledby="agent-result-title">
                      <h3 id="agent-result-title" className="message-label">Result</h3>
                      <div className="agents-result-body">
                        {selected.result ? <AgentMarkdown text={selected.result} /> : <p className="agents-result-empty">{selected.approval_pending ? "Waiting for your ZIP decision." : selected.summary && selected.status === "completed" ? "Loading the saved result…" : selected.status === "failed" ? "This task stopped before a final result was saved. Any completed steps are available above." : selected.status === "cancelled" ? "This task was cancelled. Any completed steps are available above." : "The result will appear here when Audrey completes its review."}</p>}
                      </div>
                    </section>
                  </>
                ) : (
                  <div className="agents-welcome">
                    <span className="agents-welcome-mark" aria-hidden="true">✦</span>
                    <h2>Work that continues while you’re away</h2>
                    <p>Choose New agent to start, or open a saved agent to see its prompt, progress and result.</p>
                    <ol><li>Plan the work</li><li>Work on the task</li><li>Review and save the result</li></ol>
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      </div>
      {creatingProject && visible && composing ? <NewProjectDialog limits={projectLimits} privateAvailable
        onClose={() => { setCreatingProject(false); window.requestAnimationFrame(() => newProjectRef.current?.focus()); }}
        onCreated={(project) => {
          projectsRequest.current?.abort();
          setProjects((current) => [project, ...current.filter((item) => item.id !== project.id)]);
          setProjectsLoading(false); setProjectsError(""); setProjectRefresh((value) => value + 1);
          setComposerProject(project); setComposerFiles(null); setComposerCoding(null); setComposerOrigin(null); setPendingKnowledgeRequest(null); setUnavailableProjectId(null);
          setCreatingProject(false); setComposerError(""); setComposerNotice("Project created and selected. Your task draft is kept.");
          window.requestAnimationFrame(() => objectiveRef.current?.focus());
        }} /> : null}
    </section>
  );
}

function testCounts(failures: number, errors: number) {
  return [
    failures ? `${failures} failure${failures === 1 ? "" : "s"}` : "",
    errors ? `${errors} error${errors === 1 ? "" : "s"}` : "",
  ].filter(Boolean).join(" · ");
}

function AgentTestIssues({ issues }: { issues: AgentTestIssue[] }) {
  const groups = new Map<string, AgentTestIssue[]>();
  for (const issue of issues) {
    // Without a workspace frame, two tests with the same exception may be unrelated.
    const key = JSON.stringify([issue.path ?? issue.test_id, issue.line, issue.exception, issue.in_setup]);
    const group = groups.get(key) ?? [];
    group.push(issue);
    groups.set(key, group);
  }
  return <div className="agents-test-issues" role="region" aria-label="Test failures and errors" tabIndex={0}>
    {Array.from(groups, ([key, group]) => {
      const first = group[0];
      const failures = group.filter((issue) => issue.kind === "failure").length;
      return <details key={key} className="agents-step-details">
        <summary>
          <code>{first.path ? `${first.path}:${first.line}` : first.test_id}</code>
          {first.in_setup && <code>setUp</code>}
          <bdi>{first.exception}</bdi>
          <span className="agents-step-save-action">{testCounts(failures, group.length - failures)}</span>
        </summary>
        <ul>
          {group.map((issue, index) => <li key={index}>
            {failures > 0 && failures < group.length ? <span>{issue.kind === "failure" ? "Failure" : "Error"}</span> : null}
            {first.path ? <code>{issue.test_id}</code> : null}
            <bdi>{issue.message || "No message recorded."}</bdi>
          </li>)}
        </ul>
      </details>;
    })}
  </div>;
}

function AgentTests({ test, timestamp, release, independent }: {
  test: AgentTestResult | AgentAcceptanceResult;
  timestamp: (value: string) => string;
  release: boolean;
  independent?: boolean;
}) {
  const label = independent ? "Independent checks" : test.preset === "python-acceptance" ? "Acceptance replay" : "Python tests";
  const warning = test.status === "passed" && (release && test.skipped > 0 ? "Passed with skips"
    : independent && test.tests_run < 2 ? "Insufficient checks" : "");
  const status = { passed: warning || "Passed", failed: "Failed", no_tests: "No tests ran", timeout: "Timed out", error: "Test error" }[test.status];
  const tone = !test.current || warning || test.status === "no_tests" ? "paused" : test.status === "passed" ? "completed" : "failed";
  const summary = [
    `Revision ${test.revision}`,
    test.current ? "" : status,
    test.tests_run ? `${test.tests_run} test${test.tests_run === 1 ? "" : "s"}` : "",
    testCounts(test.failures, test.errors),
    test.skipped ? `${test.skipped} skipped` : "",
  ].filter(Boolean).map((item) => item.replaceAll(" ", "\u00a0")).join(" · ");
  const output = test.output ? <pre aria-label="Test output" tabIndex={0}>{test.output}</pre> : null;
  return <details className="agents-tests agents-detail-summary agents-step-details" aria-label={label}>
    <summary>
      <strong>{label}</strong>
      <span className={`agents-status agents-status-${tone}`}>{test.current ? status : "Out of date"}</span>
      <span className="agents-test-summary">{summary}</span>
      <span className="agents-step-save-action">Details</span>
    </summary>
    <div className="agents-test-info">
      <time dateTime={test.tested_at} title={test.tested_at}>{timestamp(test.tested_at)}</time>
      {" · "}{test.duration_ms < 1000 ? `${test.duration_ms} ms` : `${(test.duration_ms / 1000).toFixed(1)} s`}
      {test.exit_code !== null ? ` · Exit code ${test.exit_code}` : null}
      {test.truncated ? " · Output\u00a0shortened" : null}
    </div>
    {independent ? <p className="agents-test-info">
      Here <code>test_acceptance.py</code> refers to the reviewer’s temporary tests. The ZIP keeps the original file.
    </p> : null}
    {test.issues?.length ? <AgentTestIssues issues={test.issues} /> : null}
    {test.omitted_issues ? <p className="agents-test-info">
      {test.omitted_issues} {test.omitted_issues === 1 ? "issue" : "issues"} omitted from the list.
    </p> : null}
    {output && test.issues?.length ? <details className="agents-test-console">
      <summary>Console output</summary>
      {output}
    </details> : output}
  </details>;
}

function AgentStepProgress({ step, timestamp }: { step: AgentTask["steps"][number]; timestamp: (value: string) => string }) {
  const label = stepLabel(step);
  const status = step.status === "completed" ? "Completed" : step.status === "running" ? "In progress" : "Pending";
  const saved = step.id === "plan" ? "plan" : step.id === "research" ? "work" : "review";
  const progress = <><span className="agents-step-mark" aria-hidden="true">{step.status === "completed" ? "✓" : step.status === "running" ? "●" : "○"}</span><strong>{label}</strong><span className="agents-step-status">{status}</span></>;
  const workingDraft = step.id === "research" ? step.progress : undefined;
  const checkpoints = step.id === "research" ? (step.work_checkpoints ?? []) : [];
  const lastCheckpoint = checkpoints.at(-1);
  return <li className={`agents-step agents-step-${step.status}`}>
    {step.result ? <details className="agents-step-details">
      <summary className="agents-step-summary" aria-label={`View saved ${saved}`} aria-description={`${label} · ${status}`}>{progress}<span className="agents-step-save-action">View</span></summary>
      <div className="agents-step-saved-text"><AgentMarkdown text={step.result} /></div>
    </details> : <div className="agents-step-summary">{progress}</div>}
    {workingDraft ? <details className="agents-work-progress">
      <summary aria-label="View saved Work progress"><span>Saved progress</span><time dateTime={workingDraft.saved_at} title={workingDraft.saved_at}>{timestamp(workingDraft.saved_at)}</time></summary>
      <div className="agents-step-saved-text"><p className="agents-work-progress-caption">Unverified working draft</p><AgentMarkdown text={workingDraft.note} /></div>
    </details> : null}
    {lastCheckpoint ? <details className="agents-work-progress">
      <summary aria-label="Work checkpoints"><span>Work checkpoints</span><small>{checkpoints.length} saved</small></summary>
      <div className="agents-step-saved-text">
        <ol className="agents-work-checkpoints">
          {checkpoints.map(({ number, label, summary, replanned, saved_at }) => <li key={number}>
            <div className="agents-work-checkpoint-header">
              <strong>{label}</strong>
              <time dateTime={saved_at} title={saved_at}>{timestamp(saved_at)}</time>
              {replanned ? <span>Next action revised</span> : null}
            </div>
            <AgentMarkdown text={summary} />
          </li>)}
        </ol>
        {step.status !== "completed" ? <p className="agents-work-checkpoint-next"><strong>Proposed next action</strong> {lastCheckpoint.next_step}</p> : null}
      </div>
    </details> : null}
  </li>;
}

function AgentProjectContextBadge({ task, onOpenProject }: { task: AgentTask; onOpenProject?: (projectId: string) => void }) {
  const context = task.project_context;
  if (!context) return null;
  const name = context.project_name ?? "Saved Project";
  const state = !context.available ? "Unavailable" : !context.current ? "Changed" : "";
  const description = [
    `Project: ${name}.`,
    state ? `Project context ${state.toLowerCase()}.` : "",
    context.instructions_included ? "Project instructions included." : "No Project instructions were selected.",
    `${context.knowledge.length} saved knowledge ${context.knowledge.length === 1 ? "revision" : "revisions"} pinned for this agent.`,
    context.origin_entry ? `Started from Project Knowledge · Revision ${context.origin_entry.revision}. Agent work does not complete or resolve the entry.` : "",
  ].filter(Boolean).join(" ");
  const contents = <><span className="agents-context-project-label">Project:</span><span className="agents-context-project-name">{name}</span>{state ? <span className="agents-context-project-state">{state}</span> : null}</>;
  const className = `agents-context-project${state ? " agents-context-project-changed" : ""}`;
  return context.available && onOpenProject
    ? <button type="button" className={className} title={description} aria-label={`Open Project: ${name}`} onClick={() => onOpenProject(context.project_id)}>{contents}</button>
    : <span className={className} title={description} aria-label={`Project: ${name}${state ? ` · ${state}` : ""}`}>{contents}</span>;
}

function AgentDirectionForm({ revision, open, disabled, onClose, onSave }: {
  revision: number;
  open: boolean;
  disabled: boolean;
  onClose: () => void;
  onSave: (instruction: string) => void;
}) {
  const [draft, setDraft] = useState<AnswerDraft>({ text: "", revision });
  const input = useRef<HTMLTextAreaElement>(null);
  useLayoutEffect(() => {
    if (open) input.current?.focus();
  }, [open]);
  const instruction = draft.text.trim();
  const bytes = new TextEncoder().encode(instruction).byteLength;
  const changed = Boolean(instruction) && draft.revision !== revision;
  const ready = !disabled && !changed && bytes > 0 && bytes <= 4000;
  return <div id="agent-direction-editor" className="agents-input-panel agents-direction" hidden={!open}>
    <form aria-label="Change direction" onSubmit={(event) => {
      event.preventDefault();
      if (ready) onSave(instruction);
    }} onKeyDown={(event) => {
      if (event.key === "Escape" && !event.nativeEvent.isComposing) {
        event.stopPropagation();
        onClose();
      }
    }}>
      <div className="agents-direction-heading">
        <label htmlFor="agent-direction">New instructions</label>
        <span id="agent-direction-size" className="agents-input-help">{bytes} / 4,000 bytes</span>
      </div>
      <textarea ref={input} id="agent-direction" rows={3} maxLength={4000} disabled={disabled} value={draft.text}
        aria-describedby="agent-direction-help agent-direction-size" aria-invalid={bytes > 4000}
        onChange={(event) => setDraft({ text: event.target.value, revision: instruction ? draft.revision : revision })} />
      {changed ? <div className="agents-input-conflict" role="alert">
        <p>This agent changed. Review the latest revision before applying these instructions.</p>
        <ActionButton disabled={disabled} onClick={() => setDraft({ ...draft, revision })}>Use with latest revision</ActionButton>
      </div> : null}
      <div className="agents-direction-footer">
        <p className="agents-input-help" id="agent-direction-help">
          Audrey keeps your answers and saved work. It replans and clears pending actions, questions, approvals and checks.
        </p>
        <div className="agents-direction-actions">
          <ActionButton onClick={onClose}>Close</ActionButton>
          <ActionButton variant="primary" type="submit" disabled={!ready}>Save and resume</ActionButton>
        </div>
      </div>
    </form>
  </div>;
}

function AgentInputPanel({ request, revision, draft, busy, contextBlocked, onChange, onUseLatest, onAnswer }: {
  request: AgentInputRequest;
  revision: number;
  draft: AnswerDraft;
  busy: boolean;
  contextBlocked: boolean;
  onChange: (text: string) => void;
  onUseLatest: () => void;
  onAnswer: () => void;
}) {
  const bytes = new TextEncoder().encode(draft.text.trim()).byteLength;
  const changed = draft.revision !== revision;
  return <section className="agents-input-panel" aria-labelledby="agent-input-title">
    <h3 id="agent-input-title">Agent needs your input</h3>
    <p className="agents-input-question" id="agent-input-question">{request.question}</p>
    <p className="agents-input-help">{request.step_id === "research"
      ? "The saved Plan is retained. Answer to continue Work on this same task."
      : "Answer to continue planning on this same task."}</p>
    <form aria-label="Answer agent question" onSubmit={(event) => { event.preventDefault(); if (!busy && !contextBlocked && !changed && bytes > 0 && bytes <= 8000) onAnswer(); }}>
      <label htmlFor="agent-input-answer">Your answer</label>
      <textarea id="agent-input-answer" rows={2} maxLength={8000} aria-describedby="agent-input-question agent-input-size" value={draft.text} disabled={busy} onChange={(event) => onChange(event.target.value)} />
      {bytes > 8000 ? <p className="agents-error" role="alert">Your answer exceeds the 8,000-byte limit. Shorten it before continuing.</p> : null}
      {changed ? <div className="agents-input-conflict"><p>This agent changed while you were answering. Review the current question before using your saved draft.</p><button className="agents-secondary" type="button" disabled={busy} onClick={onUseLatest}>Use my answer with this revision</button></div> : null}
      <div className="agents-input-footer">
        <p id="agent-input-size" className="agents-input-help">{bytes.toLocaleString()} / 8,000 UTF-8 bytes</p>
        <button className="agents-primary" type="submit" disabled={busy || contextBlocked || changed || bytes === 0 || bytes > 8000}>{busy ? "Saving answer…" : "Answer and continue"}</button>
      </div>
    </form>
  </section>;
}

function AgentTaskControls({ task, busy, directionButton, editingDirection, onToggleDirection, onAction, onDelete }: {
  task: AgentTask;
  busy: boolean;
  directionButton: React.Ref<HTMLButtonElement>;
  editingDirection: boolean;
  onToggleDirection: () => void;
  onAction: (action: "pause" | "resume" | "cancel" | "rerun") => void;
  onDelete: () => void;
}) {
  const [confirmingDelete, setConfirmingDelete] = useState(false);

  useEffect(() => {
    const resetConfirmation = () => setConfirmingDelete(false);
    const onVisibilityChange = () => {
      if (document.visibilityState === "hidden") resetConfirmation();
    };
    window.addEventListener("blur", resetConfirmation);
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      window.removeEventListener("blur", resetConfirmation);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, []);

  return (
    <div className="conversation-actions agents-detail-actions" role="group" aria-label="Agent controls">
      {isMoving(task) ? <ActionButton type="button" disabled={busy} onClick={() => onAction("pause")}>Pause</ActionButton> : null}
      {task.status === "paused" && !task.approval_pending ? <ActionButton type="button" disabled={busy || agentContextBlocked(task)} onClick={() => onAction("resume")}>Resume</ActionButton> : null}
      {canRedirect(task) ? <ActionButton ref={directionButton} aria-expanded={editingDirection} aria-controls="agent-direction-editor"
        disabled={busy || (!editingDirection && (Boolean(task.summary) || agentContextBlocked(task)))}
        onClick={onToggleDirection}>Change direction</ActionButton> : null}
      {!isFinished(task) ? <ActionButton type="button" disabled={busy} onClick={() => onAction("cancel")}>Cancel</ActionButton> : null}
      {isFinished(task) ? <>
        <ActionButton type="button" disabled={busy || agentContextBlocked(task)} onClick={() => { setConfirmingDelete(false); onAction("rerun"); }}>Run again</ActionButton>
        <ActionButton
          variant={confirmingDelete ? "confirm" : "danger"}
          type="button"
          className={`danger-button${confirmingDelete ? " confirming-delete" : ""}`}
          aria-label={confirmingDelete ? "Confirm delete task" : "Delete task"}
          aria-pressed={confirmingDelete}
          title={confirmingDelete ? "Click again to delete this saved task and its result. Created files stay in My Files." : "Delete saved task and result. Created files stay in My Files."}
          disabled={busy}
          onClick={() => {
            if (confirmingDelete) {
              setConfirmingDelete(false);
              onDelete();
            } else setConfirmingDelete(true);
          }}
          onBlur={() => setConfirmingDelete(false)}
          onKeyDown={(event) => {
            if (event.key === "Escape") setConfirmingDelete(false);
          }}
        >{confirmingDelete ? "✓" : "Delete task"}</ActionButton>
      </> : null}
    </div>
  );
}

function AgentMarkdown({ text }: { text: string }) {
  return <div className="markdown-content agents-markdown"><Markdown remarkPlugins={[remarkGfm]} skipHtml components={{
    a: ({ href, children }) => <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>,
    pre: ({ children }) => {
      const code = Children.toArray(children).find((child) => isValidElement(child));
      const language = isValidElement<{ className?: string }>(code)
        ? code.props.className?.match(/language-(\S+)/)?.[1]?.slice(0, 40) : undefined;
      return <div className="markdown-code-block agents-code-block" data-language={language}>
        <div className="code-block-header">{language || "Text"}</div>
        <pre tabIndex={0} aria-label={`${language || "Text"} code block`}>{children}</pre>
      </div>;
    },
    // A source can contain tracking images; reports show text and source links.
    img: ({ alt }) => <span>{alt}</span>,
  }}>{text}</Markdown></div>;
}
