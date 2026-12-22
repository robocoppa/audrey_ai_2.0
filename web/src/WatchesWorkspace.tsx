import { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  ApiError, actOnWatch, createWatch, deleteWatch, getWatch, getWatchRun,
  listWatchRuns, listWatches, updateWatch,
  type AudreyProject, type PublicWatch, type WatchDefinition, type WatchProject, type WatchRun, type WatchRunSummary, type WatchSourceResult,
} from "./api";
import { ActionButton } from "./ActionButton";
import { WatchForm } from "./WatchForm";
import { PriceGoal, PriceReport, PriceStores } from "./WatchPrice";
import { dollars, publicPriceTarget } from "./priceTarget";
import { WatchChangeEvidence } from "./WatchChangeEvidence";
import { WatchPageSnapshot } from "./WatchPageSnapshot";
import { SidebarCreateButton } from "./SidebarCreateButton";
import { SidebarHeader, SidebarHeading } from "./SidebarHeader";
import { SidebarItemButton } from "./SidebarItemButton";
import { useCatalogSelection } from "./useCatalogSelection";
import type { NavigateWorkspace, WorkspaceRouteRequest } from "./workspaceRoutes";
import "./WatchesWorkspace.css";

function messageOf(reason: unknown) { return reason instanceof Error ? reason.message : "The request could not be completed."; }
function pageUrls(source: { url: string | null; additional_urls?: string[] }) {
  return source.url ? [source.url, ...(source.additional_urls ?? [])] : [];
}
function sourceResultLabel(result?: WatchSourceResult) {
  if (!result) return "Not checked";
  if (result.outcome === "failed") return "Failed";
  if (result.outcome === "baseline") return "Baseline saved";
  if (result.outcome === "unchanged") return "Unchanged";
  return result.significant === true ? "Relevant change" : result.significant === false ? "Other page change" : "Changed";
}
function runLabel(run: WatchRunSummary, priceMode = Boolean(publicPriceTarget(run.definition))) {
  if (run.status !== "completed") {
    return { queued: "Queued", running: "Checking", failed: "Failed", cancelled: "Cancelled" }[run.status];
  }
  if (priceMode) {
    if (run.significant === true) return "Price alert";
    return run.outcome === null || run.source_results?.some((result) => result.outcome === "failed")
      ? "Partial coverage" : "No price alert";
  }
  if (run.source_results?.some((source) => source.outcome === "failed")
      || (run.definition?.additional_urls?.length && run.outcome === null)) return "Partial coverage";
  if (run.outcome === "changed") {
    if (run.definition?.source_kind === "project_files") return run.definition.source_filename ? "File text changed" : "Files changed";
    if (run.significant === true) return "Relevant change";
    if (run.significant === false) return "Other page change";
    return "Changed";
  }
  return run.outcome === "baseline" ? "Baseline saved" : run.outcome === "unchanged" ? "Unchanged" : "Completed";
}
function runTriggerLabel(run: WatchRunSummary, scheduledLabel = "Scheduled") {
  if (run.rebaseline) return "Baseline reset";
  if (run.kind === "catchup") return "Catch-up after downtime";
  return run.kind === "manual" ? "Run now" : scheduledLabel;
}
function watchStatus(watch: PublicWatch) {
  if (watch.price_summary?.expired) return "Expired";
  return watch.enabled ? "Scheduled" : "Paused";
}
function noMoreChecks(watch: PublicWatch) {
  return publicPriceTarget(watch) && watch.enabled && !watch.next_run_at;
}
function latestCheck(watch: PublicWatch) {
  const price = Boolean(publicPriceTarget(watch));
  if (watch.active_run_id) return "Check in progress";
  if (watch.latest_run) return runLabel(watch.latest_run, price);
  return price ? "No checks yet" : "Awaiting baseline";
}
function checkFinished(run: WatchRunSummary) {
  return run.status !== "queued" && run.status !== "running";
}
function mergeWatch(current: PublicWatch[], watch: PublicWatch) {
  const saved = current.find((item) => item.id === watch.id);
  if (saved && saved.revision > watch.revision) return current;
  // Check completion does not change the definition revision. A delayed
  // response from before the commit must not reopen the same check.
  if (saved?.latest_run && saved.revision === watch.revision
    && saved.latest_run.id === watch.active_run_id && checkFinished(saved.latest_run)) return current;
  return [watch, ...current.filter((item) => item.id !== watch.id)].sort((a, b) => b.created_at.localeCompare(a.created_at));
}
function scheduleLabel(watch: Pick<PublicWatch, "schedule">) {
  const { schedule } = watch;
  let cadence: string;
  if (schedule.kind === "interval") {
    cadence = schedule.interval_minutes === 60 ? "Hourly" : `Every ${schedule.interval_minutes} minutes`;
  } else if (schedule.kind === "daily") {
    cadence = `Daily at ${schedule.time}`;
  } else {
    const days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
    cadence = `${days[schedule.weekday ?? 0]} at ${schedule.time}`;
  }
  return `${cadence} · ${schedule.timezone}`;
}

export function WatchesWorkspace({ visible, timezone, navigationOpen, onNavigationOpenChange, openRequest, composerProjectRequest, externalWatchRequest, onOpenProject, sidebarTabs, historyRequest, routeRequest, onNavigate }: {
  visible: boolean;
  routeRequest?: WorkspaceRouteRequest;
  onNavigate?: NavigateWorkspace;
  timezone?: string;
  navigationOpen?: boolean;
  onNavigationOpenChange?: (open: boolean) => void;
  openRequest?: { watch: PublicWatch; run: WatchRun; serial: number };
  composerProjectRequest?: { project: AudreyProject; serial: number };
  externalWatchRequest?: { watch: PublicWatch; serial: number };
  onOpenProject?: (id: string) => void;
  sidebarTabs?: ReactNode;
  historyRequest?: number;
}) {
  const [watches, setWatches] = useState<PublicWatch[]>([]);
  const [runs, setRuns] = useState<WatchRun[]>([]);
  const [run, setRun] = useState<WatchRun | null>(null);
  const [runId, setRunId] = useState<string | null>(null);
  const [runError, setRunError] = useState<{ watchId: string; runId: string; message: string } | null>(null);
  const [editing, setEditing] = useState<PublicWatch | "new" | null>(null);
  const [formVisible, setFormVisible] = useState(false);
  const [formKey, setFormKey] = useState(0);
  const [formProjectRequest, setFormProjectRequest] = useState<typeof composerProjectRequest>();
  const [conflict, setConflict] = useState<PublicWatch>();
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState<string | { runId: string; text: string }>("");
  // History and detail can both finish ahead of the slower catalog poll.
  // Use the check ID to request one fresh server summary for that completion.
  const [finishedCheckId, setFinishedCheckId] = useState<string | null>(null);
  const [token, setToken] = useState(0);
  const [drawerOpen, setInternalDrawerOpen] = useState(false);
  const [compact, setCompact] = useState(() => window.matchMedia?.("(max-width: 760px)").matches ?? false);
  const sidebar = useRef<HTMLElement>(null);
  const sidebarButton = useRef<HTMLButtonElement>(null);
  const detail = useRef<HTMLElement>(null);
  const mounted = useRef(false);
  const busyRef = useRef(false);
  const generation = useRef(0);
  const deleted = useRef(new Set<string>());
  const createRequest = useRef<{ key: string; id: string } | null>(null);
  const openedRequest = useRef<number | null>(null);
  const openedComposerRequest = useRef<number | null>(null);
  const openedExternalRequest = useRef<number | null>(null);
  const openedHistoryRequest = useRef(historyRequest);
  const historyNavigationRequests = useRef({ visible, requests: [openRequest?.serial, composerProjectRequest?.serial, externalWatchRequest?.serial] });
  const externalRead = useRef<AbortController | null>(null);
  const formActive = Boolean(editing && formVisible);
  const { selectedId, unavailable, restoring, serial, reconcile, select, remove, invalidate } = useCatalogSelection(
    "watches", visible && !formActive, routeRequest, onNavigate,
  );
  if (restoring) {
    const id = routeRequest?.id;
    if (id === "new") {
      if (editing !== "new") {
        setFormKey((value) => value + 1); setFormProjectRequest(undefined);
        setEditing("new"); setConflict(undefined);
      }
      setFormVisible(true);
    } else {
      if (id && id !== selectedId) { setRunId(null); setRun(null); setRuns([]); }
      if (!editing || editing === "new" || editing.id !== id) setFormVisible(false);
    }
    setError(""); setNotice("");
  }
  useLayoutEffect(() => {
    generation.current += 1;
    externalRead.current?.abort();
  }, [serial, visible]);
  const hasScheduled = watches.some((watch) => (watch.enabled && !watch.price_summary?.expired) || watch.active_run_id);
  const selected = watches.find((watch) => watch.id === selectedId);
  const detailId = selected?.id;
  const projectFiles = selected?.source_kind === "project_files";
  const priceTarget = publicPriceTarget(selected);
  const sidebarOpen = visible && compact && (navigationOpen ?? drawerOpen);
  const setDrawerOpen = useCallback((open: boolean) => {
    setInternalDrawerOpen(open);
    onNavigationOpenChange?.(open);
  }, [onNavigationOpenChange]);

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  const dateFormatter = useMemo(() => {
    try { return new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short", timeZone: timezone }); }
    catch { return new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }); }
  }, [timezone]);
  function timestamp(value: string | null) {
    if (!value) return "Not scheduled";
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? "Time unavailable" : dateFormatter.format(date);
  }

  useEffect(() => {
    if (!visible) return;
    const controller = new AbortController();
    let inFlight = false;
    async function refresh() {
      if (inFlight || controller.signal.aborted || document.visibilityState === "hidden") return;
      inFlight = true;
      const started = generation.current;
      try {
        const catalog = await listWatches(controller.signal);
        if (controller.signal.aborted || started !== generation.current || busyRef.current) return;
        const items = catalog.items.filter((watch) => !deleted.current.has(watch.id));
        setWatches((current) => items.reduce(mergeWatch, current.filter((watch) => items.some((item) => item.id === watch.id))));
        reconcile(items);
      } catch (reason) {
        if (!controller.signal.aborted) setError(`Could not refresh watches. ${messageOf(reason)}`);
      } finally {
        inFlight = false;
        if (!controller.signal.aborted) setLoading(false);
      }
    }
    void refresh();
    const timer = hasScheduled ? window.setInterval(() => void refresh(), 15000) : undefined;
    const onVisible = () => { void refresh(); };
    document.addEventListener("visibilitychange", onVisible);
    window.addEventListener("focus", onVisible);
    return () => {
      controller.abort();
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisible);
      window.removeEventListener("focus", onVisible);
    };
  }, [visible, hasScheduled, token, serial, reconcile, finishedCheckId]);

  const activeRunId = selected?.active_run_id;
  const latestRunId = selected?.latest_run?.id;
  const selectedRevision = selected?.revision;
  const history = runs.filter((item) => item.watch_id === selectedId);
  // History includes saved check details, so selection can render immediately.
  // Polling either endpoint may provide a newer version of a running check.
  const listedRun = history.find((item) => item.id === runId);
  const fetchedRun = run?.id === runId && run.watch_id === selectedId ? run : null;
  const selectedRun = fetchedRun && (!listedRun || fetchedRun.updated_at >= listedRun.updated_at) ? fetchedRun : listedRun;
  const selectedRunError = runError?.watchId === selectedId && runError.runId === runId ? runError.message : null;
  useEffect(() => {
    if (!visible || !detailId || formActive) return;
    const controller = new AbortController();
    let inFlight = false;
    async function refreshHistory() {
      if (inFlight || controller.signal.aborted || document.visibilityState === "hidden") return;
      inFlight = true;
      try {
        const result = await listWatchRuns(detailId!, controller.signal);
        if (!controller.signal.aborted) {
          setRuns(result.items);
          setRunId((current) => current ?? result.items[0]?.id ?? null);
          if (activeRunId && result.items.some((item) => item.watch_id === detailId && item.id === activeRunId && checkFinished(item))) {
            setFinishedCheckId(activeRunId);
          }
        }
      } catch (reason) { if (!controller.signal.aborted) setError(messageOf(reason)); }
      finally { inFlight = false; }
    }
    void refreshHistory();
    const timer = activeRunId ? window.setInterval(() => void refreshHistory(), 3000) : undefined;
    return () => { controller.abort(); window.clearInterval(timer); };
  }, [visible, detailId, selectedRevision, activeRunId, latestRunId, token, formActive]);

  useEffect(() => {
    if (!visible || !detailId || !runId || formActive) return;
    const watchId = detailId;
    const checkId = runId;
    const controller = new AbortController();
    let inFlight = false;
    async function refreshRun() {
      if (inFlight || controller.signal.aborted || document.visibilityState === "hidden") return;
      inFlight = true;
      try {
        const saved = await getWatchRun(watchId, checkId, controller.signal);
        if (!controller.signal.aborted) {
          setRun(saved);
          setRunError(null);
          if (saved.watch_id === watchId && saved.id === activeRunId && checkFinished(saved)) {
            setFinishedCheckId(activeRunId);
          }
        }
      } catch (reason) {
        if (!controller.signal.aborted) setRunError({ watchId, runId: checkId, message: messageOf(reason) });
      } finally { inFlight = false; }
    }
    void refreshRun();
    const timer = activeRunId === runId ? window.setInterval(() => void refreshRun(), 3000) : undefined;
    return () => { controller.abort(); window.clearInterval(timer); };
  }, [visible, detailId, runId, activeRunId, selectedRevision, token, formActive]);

  const closeSidebar = useCallback(() => {
    setDrawerOpen(false);
    window.requestAnimationFrame(() => sidebarButton.current?.focus({ preventScroll: true }));
  }, [setDrawerOpen]);
  useEffect(() => {
    const query = window.matchMedia?.("(max-width: 760px)");
    if (!query) return;
    const update = (event: MediaQueryListEvent) => {
      const focused = document.activeElement;
      const focusInSidebar = focused instanceof HTMLElement && sidebar.current?.contains(focused);
      setCompact(event.matches);
      // Hidden workspaces share the app drawer state with Chat and Agents.
      if (!visible) return;
      setDrawerOpen(false);
      if (event.matches && focusInSidebar) window.requestAnimationFrame(() => sidebarButton.current?.focus());
      else if (!event.matches && focused === sidebarButton.current) {
        window.requestAnimationFrame(() => sidebar.current?.querySelector<HTMLButtonElement>(".sidebar-create-button")?.focus());
      }
    };
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, [setDrawerOpen, visible]);
  useEffect(() => {
    if (!sidebarOpen) return;
    sidebar.current?.querySelector<HTMLButtonElement>(".watch-sidebar-close")?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") { event.preventDefault(); closeSidebar(); }
      if (event.key !== "Tab") return;
      const controls = [...(sidebar.current?.querySelectorAll<HTMLElement>('button:not([disabled]), [tabindex="0"]') ?? [])];
      const first = controls[0], last = controls[controls.length - 1];
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus(); }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus(); }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [sidebarOpen, closeSidebar]);

  function showDetail() {
    setDrawerOpen(false);
    window.requestAnimationFrame(() => { if (detail.current) { detail.current.scrollTop = 0; if (compact) detail.current.focus({ preventScroll: true }); } });
  }

  useEffect(() => {
    const previous = historyNavigationRequests.current;
    const currentRequests = [openRequest?.serial, composerProjectRequest?.serial, externalWatchRequest?.serial];
    historyNavigationRequests.current = { visible, requests: currentRequests };
    if (!visible || historyRequest === undefined || openedHistoryRequest.current === historyRequest) return;
    openedHistoryRequest.current = historyRequest;
    // An explicit Project or saved-watch request takes precedence over a tab
    // history request delivered in the same render. Initial historyRequest is
    // already marked seen, so mounting cannot dismiss a requested composer.
    if (currentRequests.some((serial, index) => serial !== undefined && serial !== previous.requests[index])) return;
    const controller = new AbortController();
    queueMicrotask(() => {
      if (controller.signal.aborted) return;
      externalRead.current?.abort(); generation.current += 1;
      // Switching sections already pushed a history entry in AgentsWorkspace.
      if (previous.visible && formActive) onNavigate?.({ page: "watches", id: selectedId ?? undefined });
      setFormVisible(false); setError(""); setNotice("");
      window.requestAnimationFrame(() => {
        if (detail.current) detail.current.scrollTop = 0;
        if (compact && !sidebarOpen) detail.current?.focus({ preventScroll: true });
      });
    });
    return () => controller.abort();
  }, [visible, historyRequest, openRequest, composerProjectRequest, externalWatchRequest, compact, sidebarOpen, formActive, selectedId, onNavigate]);

  useEffect(() => {
    if (!visible || !openRequest || openedRequest.current === openRequest.serial) return;
    openedRequest.current = openRequest.serial;
    externalRead.current?.abort();
    generation.current += 1;
    const controller = new AbortController();
    queueMicrotask(() => {
      if (controller.signal.aborted) return;
      setWatches((current) => mergeWatch(current, openRequest.watch));
      select(openRequest.watch.id); setRunId(openRequest.run.id); setRun(openRequest.run);
      setFormVisible(false); setError(""); setNotice("");
      window.requestAnimationFrame(() => { if (detail.current) detail.current.scrollTop = 0; if (compact) detail.current?.focus({ preventScroll: true }); });
    });
    return () => controller.abort();
  }, [visible, openRequest, compact, select]);

  useEffect(() => {
    if (!visible || !composerProjectRequest || openedComposerRequest.current === composerProjectRequest.serial) return;
    const controller = new AbortController();
    queueMicrotask(() => {
      if (controller.signal.aborted) return;
      openedComposerRequest.current = composerProjectRequest.serial;
      externalRead.current?.abort(); generation.current += 1;
      setEditing("new"); setFormVisible(true); setFormProjectRequest(composerProjectRequest);
      setConflict(undefined); setError(""); setNotice(""); setDrawerOpen(false);
      window.requestAnimationFrame(() => { if (detail.current) detail.current.scrollTop = 0; detail.current?.querySelector<HTMLInputElement>('input')?.focus({ preventScroll: true }); });
    });
    return () => controller.abort();
  }, [visible, composerProjectRequest, setDrawerOpen]);

  useEffect(() => {
    if (!visible || !externalWatchRequest || openedExternalRequest.current === externalWatchRequest.serial) return;
    const controller = new AbortController();
    externalRead.current?.abort(); externalRead.current = controller;
    generation.current += 1;
    void getWatch(externalWatchRequest.watch.id, controller.signal).then((saved) => {
      if (controller.signal.aborted) return;
      if (saved.id !== externalWatchRequest.watch.id) throw new Error("This watch is no longer available.");
      if ((saved.project?.id ?? null) !== (externalWatchRequest.watch.project?.id ?? null) || (externalWatchRequest.watch.project && !saved.project?.available)) throw new Error("This watch's Project changed or is unavailable. Open it again from its current Project.");
      openedExternalRequest.current = externalWatchRequest.serial;
      setWatches((current) => mergeWatch(current, saved)); select(saved.id);
      setRunId(null); setRun(null); setRuns([]); setFormVisible(false); setError(""); setNotice(""); setDrawerOpen(false);
      window.requestAnimationFrame(() => { if (detail.current) detail.current.scrollTop = 0; if (compact) detail.current?.focus({ preventScroll: true }); });
    }).catch((reason: unknown) => {
      if (controller.signal.aborted) return;
      openedExternalRequest.current = externalWatchRequest.serial;
      invalidate(); setFormVisible(false); setError(messageOf(reason)); setNotice("");
    });
    return () => controller.abort();
  }, [visible, externalWatchRequest, compact, setDrawerOpen, select, invalidate]);

  function selectWatch(id: string) {
    externalRead.current?.abort();
    generation.current += 1;
    select(id); setRunId(null); setRun(null); setRuns([]); setFormVisible(false); setError(""); setNotice(""); showDetail();
    onNavigate?.({ page: "watches", id });
  }
  function newWatch() {
    externalRead.current?.abort();
    if (editing !== "new") { setFormKey((value) => value + 1); setFormProjectRequest(undefined); }
    setEditing("new"); setFormVisible(true); setConflict(undefined); setError(""); setNotice(""); showDetail();
    onNavigate?.({ page: "watches", id: "new" });
  }

  async function reloadConflict(id: string, expectedGeneration?: number) {
    try {
      const latest = await getWatch(id);
      if (!mounted.current) return;
      setWatches((current) => mergeWatch(current, latest));
      if (expectedGeneration !== undefined && expectedGeneration !== generation.current) return;
      setConflict(latest);
      setNotice("This watch changed. Review its latest saved state before trying again. Any edit draft is preserved.");
    } catch (reason) {
      if (mounted.current && (expectedGeneration === undefined || expectedGeneration === generation.current)) setError(messageOf(reason));
    }
  }

  async function save(definition: WatchDefinition, expectedRevision?: number) {
    if (busyRef.current) return;
    const started = ++generation.current;
    busyRef.current = true; setBusy(true); setError(""); setNotice("");
    const edit = editing && editing !== "new" ? editing : null;
    try {
      let saved: PublicWatch;
      if (edit) saved = await updateWatch(edit.id, definition, expectedRevision!);
      else {
        const key = JSON.stringify(definition);
        if (createRequest.current?.key !== key) createRequest.current = { key, id: crypto.randomUUID() };
        saved = await createWatch(definition, createRequest.current.id);
      }
      if (!mounted.current) return;
      setWatches((current) => mergeWatch(current, saved));
      if (started !== generation.current) return;
      createRequest.current = null;
      select(saved.id); setEditing(null); setConflict(undefined); setRunId(null); setRun(null); setRuns([]);
      onNavigate?.({ page: "watches", id: saved.id }, "replace");
      setNotice(edit ? "Watch saved. The edited definition applies to future checks."
        : definition.price_target ? "Price watch created. Use Run now to check offers immediately."
        : "Watch created. Its first scheduled check is in the future; use Run now for an immediate baseline.");
    } catch (reason) {
      if (!mounted.current || started !== generation.current) return;
      if (reason instanceof ApiError && reason.status === 409 && edit) await reloadConflict(edit.id, started);
      else setError(messageOf(reason));
    } finally { busyRef.current = false; if (mounted.current) { setBusy(false); setToken((value) => value + 1); } }
  }

  async function act(watch: PublicWatch, action: "pause" | "resume" | "run" | "rebaseline" | "delete") {
    const startsCheck = action === "run" || action === "rebaseline";
    if ((action !== "delete" && watch.price_summary?.expired) || (action === "rebaseline" && watch.price_target)) return;
    if (busyRef.current || (startsCheck && watch.active_run_id) || (watch.project && !watch.project.available && (startsCheck || action === "resume"))) return;
    if (action === "rebaseline") externalRead.current?.abort();
    const started = ++generation.current;
    busyRef.current = true; setBusy(true); setError(""); setNotice("");
    try {
      if (action === "delete") {
        await deleteWatch(watch.id, watch.revision);
        if (!mounted.current) return;
        deleted.current.add(watch.id); setWatches((current) => current.filter((item) => item.id !== watch.id)); remove(watch.id);
        if (started !== generation.current) return;
        setRunId(null); setRun(null); setRuns([]);
        setNotice("Watch and its saved history deleted.");
      } else {
        const updated = await actOnWatch(watch.id, action, watch.revision);
        if (!mounted.current) return;
        setWatches((current) => mergeWatch(current, updated));
        if (started !== generation.current) return;
        if (startsCheck) {
          const checkId = updated.active_run_id ?? updated.latest_run?.id ?? null;
          setRunId(checkId);
          setRun(null);
          if (checkId) setNotice({ runId: checkId, text: action === "rebaseline"
            ? "Baseline reset check requested." : "Check queued. The saved schedule is unchanged." });
        } else setNotice(action === "pause" ? "Watch paused. Queued or running checks cannot publish a result after this change." : "Watch resumed. Its next scheduled check is shown below.");
      }
    } catch (reason) {
      if (!mounted.current || started !== generation.current) return;
      if (reason instanceof ApiError && reason.status === 409) await reloadConflict(watch.id, started);
      else setError(messageOf(reason));
    } finally { busyRef.current = false; if (mounted.current) { setBusy(false); setToken((value) => value + 1); } }
  }

  const refreshWatches = <button className="agents-refresh" type="button" aria-label="Refresh watches" onClick={() => setToken((value) => value + 1)}>Refresh</button>;
  const visibleError = error || (!formActive && unavailable ? "This watch is unavailable." : "");
  const visibleNotice = typeof notice === "string" ? notice
    : notice.runId === activeRunId && notice.runId !== finishedCheckId ? notice.text : "";
  const messages = visibleError || visibleNotice ? <div className="watch-detail-messages">
    {visibleError ? <p className="agents-error" role="alert">{visibleError}</p> : null}
    {visibleNotice ? <p className="agents-notice" role="status">{visibleNotice}</p> : null}
  </div> : null;
  return <section className={`watches-workspace${sidebarTabs ? " watches-workspace-integrated" : ""}`} data-sidebar-open={sidebarOpen} aria-labelledby="watches-title">
    {compact ? <div className="agents-mobile-toolbar" inert={sidebarOpen ? true : undefined}><button className="agents-secondary" type="button" ref={sidebarButton} aria-controls="watches-navigation" aria-expanded={sidebarOpen} onClick={() => setDrawerOpen(true)}>Watch controls</button><span>Monitoring</span></div> : null}
    {sidebarOpen ? <button className="agents-sidebar-backdrop" type="button" tabIndex={-1} aria-label="Dismiss watch controls" onClick={closeSidebar} /> : null}
    <div className="watch-columns">
      <aside className="watch-sidebar" id="watches-navigation" ref={sidebar} aria-label="Saved watches" role={compact ? "dialog" : undefined} aria-modal={sidebarOpen ? true : undefined} aria-hidden={compact && !sidebarOpen ? true : undefined} inert={compact && !sidebarOpen ? true : undefined}>
        {compact ? <header className="workspace-sidebar-mobile-heading"><h1 id="watches-title">Watches</h1><button type="button" className="agents-secondary watch-sidebar-close" aria-label="Close watch controls" onClick={closeSidebar}>✕</button></header> : null}
        <SidebarHeader action={<SidebarCreateButton disabled={busy} onClick={newWatch}>New watch</SidebarCreateButton>}>{sidebarTabs}</SidebarHeader>
        {!compact ? <SidebarHeading id="watches-title" level={1} action={refreshWatches}>Watches</SidebarHeading> : null}
        <div className="watch-sidebar-scroll">
          <p className="watch-help">Scheduled checks continue while you’re away.</p>
          {compact ? refreshWatches : null}
          {loading ? <p role="status">Loading watches…</p> : !watches.length ? <p className="agents-empty">No watches yet. Create one to follow a public page or Project files.</p> : <ul className="agents-task-list">
            {watches.map((watch) => <li key={watch.id}>
              <SidebarItemButton className="agents-task-card" aria-pressed={!formActive && selectedId === watch.id} onClick={() => selectWatch(watch.id)} aria-label={`Open watch: ${watch.title}`}>
                <span className={`agents-status agents-status-${watch.enabled && !watch.price_summary?.expired ? "running" : "paused"}`}>{watchStatus(watch)}{watch.private_required ? " · Private" : ""}</span>
                <strong className="sidebar-item-title">{watch.title}</strong>
                <span className="agents-task-stage sidebar-item-meta">{publicPriceTarget(watch) ? "Price target · " : watch.additional_urls?.length ? `${watch.additional_urls.length + 1} pages · ` : ""}{latestCheck(watch)}</span>
                <span className="agents-task-stage sidebar-item-meta">{watch.price_summary?.expired ? `Ended ${timestamp(watch.price_summary.ends_at)}` : noMoreChecks(watch) ? "No checks due before expiry" : `Next: ${timestamp(watch.next_run_at)}`}</span>
              </SidebarItemButton>
            </li>)}
          </ul>}
        </div>
      </aside>
      <section className="watch-detail-scroll" aria-label="Selected watch" tabIndex={0} ref={detail} inert={sidebarOpen ? true : undefined}><div className="watch-detail" data-view={!formActive && selected ? "watch" : undefined}>
        {messages}
        {editing ? <div hidden={!formActive}><WatchForm key={formKey} watch={editing === "new" ? undefined : editing} timezone={timezone} busy={busy} conflict={conflict} visible={visible && formActive} projectRequest={formProjectRequest} onSave={save} onBack={() => {
          setFormVisible(false); setError(""); setNotice(""); showDetail();
          onNavigate?.({ page: "watches", id: selectedId ?? undefined });
          window.requestAnimationFrame(() => detail.current?.focus({ preventScroll: true }));
        }} onCancel={() => {
          setEditing(null); setFormVisible(false); setFormProjectRequest(undefined); setConflict(undefined);
          onNavigate?.({ page: "watches", id: selectedId ?? undefined }, "replace");
        }} /></div> : null}
        {!formActive && editing ? <ActionButton className="watch-resume-draft" disabled={busy} onClick={() => {
          externalRead.current?.abort(); setFormVisible(true); showDetail();
          onNavigate?.({ page: "watches", id: editing === "new" ? "new" : editing.id });
        }}>Resume draft</ActionButton> : null}
        {formActive ? null : selected ? <>
          <header className="agents-detail-toolbar watch-detail-header">
            <div className="agents-detail-heading">
              <h2 className="workspace-page-title">{selected.title}</h2>
              <div className="watch-schedule">
                <span className={`agents-status agents-status-${selected.enabled && !selected.price_summary?.expired ? "running" : "paused"}`}>{watchStatus(selected)}{selected.private_required ? " · Private" : ""}</span>
                <p>{scheduleLabel(selected)}</p>
                {selected.enabled && !selected.price_summary?.expired ? noMoreChecks(selected)
                  ? <p>No checks due before expiry. Use Run now to check prices.</p>
                  : <p>Next scheduled check: <strong>{timestamp(selected.next_run_at)}</strong></p> : null}
              </div>
            </div>
            <WatchControls key={`${selected.id}:${selected.revision}:${visible}`} watch={selected} busy={busy} onAction={(action) => void act(selected, action)} onEdit={() => { externalRead.current?.abort(); setNotice(""); setFormKey((value) => value + 1); setEditing(selected); setFormVisible(true); setFormProjectRequest(undefined); setConflict(undefined); }} />
          </header>
          <section className="agents-detail-summary watch-settings" aria-label="Watch settings">
            <div className="watch-source">
              {priceTarget ? <PriceGoal target={priceTarget} summary={selected.price_summary} timestamp={timestamp} /> : <>
              <h3>{selected.source_filename ? "Watched Project file" : projectFiles ? "Watched Project files" : selected.additional_urls?.length ? `Watched sites (${selected.additional_urls.length + 1})` : "Watched site"}</h3>
              {selected.source_filename ? <p className="watch-criterion" tabIndex={0}>{selected.source_filename}</p> : null}
              {!projectFiles && selected.url ? selected.additional_urls?.length ? <ul className="watch-url-list">{pageUrls(selected).map((url) => <li key={url}><a href={url} title={url} target="_blank" rel="noopener noreferrer">{url}</a></li>)}</ul> : <a href={selected.url} title={selected.url} target="_blank" rel="noopener noreferrer">{selected.url}</a> : null}
              </>}
              {selected.project ? <WatchProjectView project={selected.project} onOpenProject={onOpenProject} fixedProject={projectFiles} /> : null}
            </div>
            <div className="watch-prompt">
              {priceTarget ? <PriceStores urls={pageUrls(selected)} summary={selected.price_summary} timestamp={timestamp} /> : <>
                <h3>{projectFiles ? "Changes tracked" : "Watch prompt"}</h3>
                <p className="watch-criterion" tabIndex={0}>{selected.criterion}</p>
              </>}
            </div>
          </section>
          <div className="watch-checks">
            <section className="watch-history" aria-labelledby="watch-history-title">
              {priceTarget ? <h3 id="watch-history-title">Check history</h3> : <WatchHistoryHeader
                key={`${selected.id}:${selected.revision}:${visible}:${selected.active_run_id ?? ""}:${selected.project?.available ?? true}`}
                disabled={busy || Boolean(selected.active_run_id) || selected.project?.available === false}
                onReset={() => void act(selected, "rebaseline")}
              />}
              {history.length ? <ul aria-label="Saved checks" tabIndex={0}>{history.map((item) => <li key={item.id}>
                <button type="button" aria-pressed={runId === item.id} onClick={() => {
                  if (runId === item.id) return;
                  setRunId(item.id);
                  setRunError(null);
                }}>
                  <strong>{runLabel(item, Boolean(priceTarget))}</strong><span>{runTriggerLabel(item)}</span>
                  <time dateTime={item.scheduled_at}>{timestamp(item.scheduled_at)}</time>
                </button>
              </li>)}</ul> : <p className="agents-empty">{priceTarget ? "No saved price checks yet." : "No saved checks yet. Run now to establish a baseline, or wait for the first scheduled check."}</p>}
            </section>
            <section className="watch-check-panel" aria-label="Selected check" tabIndex={0}>
              {selectedRunError ? <p className="agents-error" role="alert">{selectedRunError}</p>
                : selectedRun ? <WatchRunDetail run={selectedRun} priceMode={Boolean(priceTarget)} timestamp={timestamp} onOpenProject={onOpenProject} snapshotVisible={visible && !sidebarOpen} />
                : !history.length ? <p className="agents-empty">Check details appear here after the first check.</p> : null}
            </section>
          </div>
        </> : <div className="agents-welcome"><span className="agents-welcome-mark" aria-hidden="true">◉</span><h2>Watch history</h2><p>Create a watch to follow a public page or Project files. Changes appear in Updates.</p><ActionButton variant="create" size="md" onClick={newWatch}>Create a watch</ActionButton></div>}
      </div></section>
    </div>
  </section>;
}

function WatchControls({ watch, busy, onAction, onEdit }: { watch: PublicWatch; busy: boolean; onAction: (action: "pause" | "resume" | "run" | "delete") => void; onEdit: () => void }) {
  const [confirming, setConfirming] = useState(false);
  useEffect(() => {
    const reset = () => setConfirming(false);
    const onVisible = () => { if (document.visibilityState === "hidden") reset(); };
    window.addEventListener("blur", reset); document.addEventListener("visibilitychange", onVisible);
    return () => { window.removeEventListener("blur", reset); document.removeEventListener("visibilitychange", onVisible); };
  }, []);
  const expired = Boolean(watch.price_summary?.expired);
  return <div className="agents-task-actions watch-controls" role="group" aria-label="Watch controls">
    <button type="button" className="agents-primary" disabled={busy || expired || Boolean(watch.active_run_id) || watch.project?.available === false} onClick={() => onAction("run")}>Run now</button>
    <button type="button" className="agents-secondary" disabled={busy || expired || (!watch.enabled && watch.project?.available === false)} onClick={() => onAction(watch.enabled ? "pause" : "resume")}>{watch.enabled ? "Pause" : "Resume"}</button>
    <button type="button" className="agents-secondary" disabled={busy || expired} onClick={onEdit}>Edit</button>
    <button type="button" className={`agents-secondary danger-button${confirming ? " confirming-delete" : ""}`} disabled={busy} aria-label={confirming ? "Confirm delete watch" : "Delete watch"} aria-pressed={confirming} title={confirming ? "Click again to delete this watch, snapshots and history." : "Delete watch and history"} onBlur={() => setConfirming(false)} onKeyDown={(event) => { if (event.key === "Escape") setConfirming(false); }} onClick={() => { if (confirming) { setConfirming(false); onAction("delete"); } else setConfirming(true); }}>{confirming ? "✓" : "Delete watch"}</button>
  </div>;
}

function WatchHistoryHeader({ disabled, onReset }: { disabled: boolean; onReset: () => void }) {
  const [confirming, setConfirming] = useState(false);
  const helpId = useId();
  useEffect(() => {
    if (!confirming) return;
    const reset = () => setConfirming(false);
    const onVisibilityChange = () => { if (document.visibilityState === "hidden") reset(); };
    window.addEventListener("blur", reset);
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      window.removeEventListener("blur", reset);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [confirming]);
  return <>
    <header className="watch-history-header">
      <h3 id="watch-history-title">Check history</h3>
      <ActionButton
        disabled={disabled}
        aria-describedby={confirming ? helpId : undefined}
        onBlur={() => setConfirming(false)}
        onKeyDown={(event) => { if (event.key === "Escape") setConfirming(false); }}
        onClick={() => {
          setConfirming(!confirming);
          if (confirming) onReset();
        }}
      >{confirming ? "Confirm baseline reset" : "Reset baseline"}</ActionButton>
    </header>
    {confirming ? <p id={helpId} className="watch-help">Run a check now. Its result becomes the new comparison point once the check succeeds.</p> : null}
  </>;
}

function WatchRunDetail({ run, priceMode, timestamp, onOpenProject, snapshotVisible }: { run: WatchRun; priceMode: boolean; timestamp: (value: string | null) => string; onOpenProject?: (id: string) => void; snapshotVisible: boolean }) {
  const projectFiles = run.definition?.source_kind === "project_files";
  const target = publicPriceTarget(run.definition);
  const multiplePages = !projectFiles && Boolean(run.definition?.additional_urls?.length);
  const reportTitle = run.outcome === "changed" ? (projectFiles ? "File changes" : "Local model assessment") : "Check result";
  return <section className="watch-run" aria-labelledby="watch-run-title">
    <h3 id="watch-run-title">{runLabel(run, priceMode)}</h3>
    <div className="watch-run-meta">
      <p>{runTriggerLabel(run, "Scheduled check")} · {timestamp(run.scheduled_at)}</p>
      <p>Watch revision {run.watch_revision}{run.completed_at ? ` · Finished ${timestamp(run.completed_at)}` : ""}</p>
      {priceMode && run.missed_checks ? <p>{run.missed_checks} scheduled {run.missed_checks === 1 ? "check" : "checks"} missed</p> : null}
    </div>
    <div className="watch-run-body">
      {run.definition ? <details className="watch-saved-inputs">
        <summary>Saved check inputs</summary>
        <dl>
          <dt>Title</dt><dd>{run.definition.title}</dd>
          {projectFiles ? <><dt>Source</dt><dd>{run.definition.private_required ? "Private · " : ""}{run.definition.source_filename ? "Project file text" : "Project files"}</dd></> : multiplePages ? <><dt>Public page URLs</dt><dd><ol className="watch-url-list">{pageUrls(run.definition).map((url) => <li key={url}>{url}</li>)}</ol></dd></> : <><dt>Public page URL</dt><dd>{run.definition.url}</dd></>}
          {run.definition.source_filename ? <><dt>Filename</dt><dd>{run.definition.source_filename}</dd></> : null}
          {target ? <><dt>Price target</dt><dd>{target.product} · Under {dollars(target.under_cents)} with shipping · {target.duration_days} {target.duration_days === 1 ? "day" : "days"}</dd></>
            : <><dt>Change criterion</dt><dd>{run.definition.criterion}</dd></>}
          <dt>Schedule</dt><dd>{scheduleLabel(run.definition)}</dd>
          <dt>Project at this check</dt><dd><WatchProjectView project={run.definition.project} onOpenProject={onOpenProject} historical /></dd>
        </dl>
      </details> : null}
      {run.error ? <p className="agents-error" role="alert">{run.error}</p> : null}
      {run.status === "queued" || run.status === "running" ? <p role="status">This check is {run.status === "queued" ? "queued" : "in progress"}. Saved results will appear here.</p> : null}
      {priceMode ? <PriceReport run={run} /> : multiplePages ? <MultiPageResults key={`${run.watch_id}:${run.id}`} run={run} snapshotVisible={snapshotVisible} /> : <>
      {!projectFiles && run.outcome === "changed" ? <p>{run.significant === true ? "The local model found a change relevant to your criterion." : run.significant === false ? "The page changed; the local model did not find a change relevant to your criterion." : "The page changed."}</p> : null}
      {run.report ? <section><h4>{reportTitle}</h4><p className="watch-plain-text">{run.report}</p></section> : null}
      {!projectFiles && run.diff ? <WatchChangeEvidence key={run.id} diff={run.diff} /> : !projectFiles && run.status === "completed" ? <section>
        <h4>Page changes</h4>
        {run.outcome === "baseline" ? <p>This successful check saved {run.rebaseline ? "a new baseline" : "the baseline"} for future comparisons.</p>
          : run.outcome === "unchanged" ? <p>The normalized page text is unchanged. No repeated notification was created.</p>
          : <p>Comparison excerpts are unavailable for this saved check.</p>}
      </section> : null}
      {!projectFiles && run.status === "completed" && snapshotVisible ? <WatchPageSnapshot key={`${run.watch_id}:${run.id}:${run.updated_at}`} watchId={run.watch_id} runId={run.id} /> : null}
      </>}
    </div>
  </section>;
}

function MultiPageResults({ run, snapshotVisible }: { run: WatchRun; snapshotVisible: boolean }) {
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const urls = run.definition ? pageUrls(run.definition) : [];
  // Match both the frozen order and URL. A mismatched result cannot lend another page its report.
  const results = urls.map((url, index) => run.source_results?.[index]?.url === url ? run.source_results[index] : undefined);
  const relevantIndex = results.findIndex((result) => result?.outcome === "changed" && result.significant === true);
  const sourceIndex = selectedIndex ?? (relevantIndex >= 0 ? relevantIndex : Math.max(0, results.findIndex((result) => result?.outcome === "changed")));
  const source = results[sourceIndex];
  const monitored = results.filter((result) => result && result.outcome !== "failed").length;
  const failed = results.filter((result) => result?.outcome === "failed").length;
  const terminal = run.status === "completed" || run.status === "failed" || run.status === "cancelled";
  return <section className="watch-source-results" aria-label="Results by page">
    {terminal ? <p className="watch-coverage" role="status">{monitored} of {urls.length} pages checked.{failed ? ` ${failed} ${failed === 1 ? "page failed" : "pages failed"}; changes on those pages are unknown.` : monitored < urls.length ? " Results are unavailable for the remaining pages." : " All pages were checked."}</p> : null}
    <label className="watch-source-picker">Page to inspect<select value={sourceIndex} onChange={(event) => setSelectedIndex(Number(event.target.value))}>
      {urls.map((url, index) => <option key={url} value={index}>{index + 1}. {url} · {sourceResultLabel(results[index])}</option>)}
    </select></label>
    <div className="watch-source-result" key={sourceIndex}>
      <h4>Page {sourceIndex + 1}: {sourceResultLabel(source)}</h4>
      <a href={urls[sourceIndex]} target="_blank" rel="noopener noreferrer">{urls[sourceIndex]}</a>
      {!source ? <p>{terminal ? "No result was saved for this page." : "This page has no saved result yet."}</p> : <>
        {source.report ? <section><h4>{source.outcome === "failed" ? "Page check failure" : source.outcome === "changed" ? "Local model assessment" : "Check result"}</h4><p className="watch-plain-text">{source.report}</p></section> : null}
        {source.outcome === "failed" ? <p>This page was not checked successfully. Its changes are unknown.</p> : <>
          {source.outcome === "changed" ? <p>{source.significant === true ? "The local model found a change relevant to your criterion." : source.significant === false ? "The page changed; the local model did not find a change relevant to your criterion." : "The page changed."}</p> : null}
          {source.diff ? <WatchChangeEvidence diff={source.diff} /> : <section><h4>Page changes</h4><p>{source.outcome === "baseline" ? `This successful check saved ${run.rebaseline ? "a new baseline" : "the baseline"} for this page.` : source.outcome === "unchanged" ? "The normalized page text is unchanged. No repeated notification was created." : "Comparison excerpts are unavailable for this saved page."}</p></section>}
          {snapshotVisible && run.status === "completed" ? <WatchPageSnapshot key={`${run.id}:${run.updated_at}:${sourceIndex}`} watchId={run.watch_id} runId={run.id} sourceIndex={sourceIndex} /> : null}
        </>}
      </>}
    </div>
  </section>;
}

function WatchProjectView({ project, onOpenProject, historical = false, fixedProject = false }: { project?: WatchProject | null; onOpenProject?: (id: string) => void; historical?: boolean; fixedProject?: boolean }) {
  const unavailable = historical ? "The Project linked to this saved check is unavailable."
    : fixedProject ? "This Project is unavailable."
      : "This Project is unavailable. Edit the watch to choose another Project or None before running or resuming it.";
  return <div className="watch-project"><span>Project: <strong>{project?.name ?? (project ? "Unavailable Project" : "None")}</strong>{project?.private_required ? " · Private" : ""}</span>{project?.available && onOpenProject ? <ActionButton onClick={() => onOpenProject(project.id)}>Open Project</ActionButton> : null}{project && !project.available ? <p className="watch-help">{unavailable}</p> : null}</div>;
}
