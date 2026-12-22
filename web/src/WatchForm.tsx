import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { ActionButton } from "./ActionButton";
import { priceLimitCents, publicPriceTarget } from "./priceTarget";
import { ApiError, listProjectFiles, listProjects, previewWatchSchedule, type AudreyProject, type AudreyProjectFile, type PublicWatch, type WatchDefinition, type WatchSchedule, type WatchSourceKind } from "./api";

type WatchCadence = WatchSchedule["kind"] | "hourly";
type WatchFormSource = WatchSourceKind | "project_file_text" | "price_target";
type FileChoices = { projectId: string; filenames: string[] } | { projectId: string; error: true };
type SchedulePreview = { schedule: WatchSchedule } & ({ occurrences: string[] } | { error: string });
const maxWatchedTextBytes = 64_000;
const minIntervalMinutes = 60;
const maxIntervalMinutes = 10_080;
const schedulePreviewDelayMs = 200;

function eligibleTextFilenames(files: AudreyProjectFile[]): string[] {
  const seen = new Set<string>();
  const filenames: string[] = [];
  // The Project listing returns the newest attachments first.
  for (const file of files) {
    const { filename } = file;
    if (seen.has(filename)) continue;
    seen.add(filename);
    if (file.status === "ready" && file.kind === "text" && file.bytes > 0 && file.bytes <= maxWatchedTextBytes
        && /^.+\.(txt|md|csv|tsv|json)$/iu.test(filename) && Array.from(filename).length <= 255
        && !["/", "\\", ":", "\0"].some((character) => filename.includes(character))) {
      filenames.push(filename);
    }
  }
  return filenames;
}

export function WatchForm({ watch, timezone, busy, conflict, visible = true, projectRequest, onSave, onBack, onCancel }: {
  watch?: PublicWatch;
  timezone?: string;
  busy: boolean;
  conflict?: PublicWatch;
  visible?: boolean;
  projectRequest?: { project: AudreyProject; serial: number };
  onSave: (definition: WatchDefinition, expectedRevision?: number) => Promise<void>;
  onBack?: () => void;
  onCancel: () => void;
}) {
  const savedTarget = publicPriceTarget(watch);
  const [sourceKind, setSourceKind] = useState<WatchFormSource>(watch?.private_required || watch?.source_filename ? "project_file_text"
    : savedTarget ? "price_target" : watch?.source_kind ?? "public_page");
  const priceMode = sourceKind === "price_target";
  const projectFiles = sourceKind === "project_files" || sourceKind === "project_file_text";
  const fileText = sourceKind === "project_file_text";
  const fixedProject = Boolean(watch && projectFiles);
  const [title, setTitle] = useState(watch?.title ?? "");
  const [url, setUrl] = useState(watch?.url ?? "");
  const [additionalUrls, setAdditionalUrls] = useState<string[]>(watch?.additional_urls ?? []);
  const [criterion, setCriterion] = useState(watch?.criterion ?? "");
  const [product, setProduct] = useState(savedTarget?.product ?? "");
  const [under, setUnder] = useState(savedTarget ? (savedTarget.under_cents / 100).toFixed(2) : "");
  const [days, setDays] = useState(String(savedTarget?.duration_days ?? 14));
  const [cadence, setCadence] = useState<WatchCadence>(
    watch?.schedule.kind === "interval" && watch.schedule.interval_minutes === 60
      ? "hourly"
      : watch?.schedule.kind ?? "daily",
  );
  const [zone, setZone] = useState(watch?.schedule.timezone ?? timezone ?? Intl.DateTimeFormat().resolvedOptions().timeZone ?? "UTC");
  const [minutes, setMinutes] = useState(String(watch?.schedule.interval_minutes ?? 1440));
  const [time, setTime] = useState(watch?.schedule.time ?? "09:00");
  const [weekday, setWeekday] = useState(watch?.schedule.weekday ?? 0);
  const [baseRevision, setBaseRevision] = useState(watch?.revision);
  const [enabled, setEnabled] = useState(watch?.enabled ?? true);
  const [projectId, setProjectId] = useState(watch?.project?.id ?? "");
  const [fileSelection, setFileSelection] = useState({ projectId: watch?.project?.id ?? "", filename: watch?.source_filename ?? "" });
  const [fileChoices, setFileChoices] = useState<FileChoices | null>(null);
  const [fileRefresh, setFileRefresh] = useState(0);
  const [selectedProjectName, setSelectedProjectName] = useState(watch?.project?.name ?? "");
  const [selectedProjectPrivate, setSelectedProjectPrivate] = useState(Boolean(watch?.private_required || watch?.project?.private_required));
  const [projects, setProjects] = useState<AudreyProject[]>([]);
  const [projectCursor, setProjectCursor] = useState<string | null>(null);
  const [projectsLoading, setProjectsLoading] = useState(false);
  const [projectsError, setProjectsError] = useState("");
  const [projectRefresh, setProjectRefresh] = useState(0);
  const projectRead = useRef<AbortController | null>(null);
  const appliedProject = useRef<number | null>(null);
  const [preview, setPreview] = useState<SchedulePreview | null>(null);
  const [error, setError] = useState("");
  const timezoneName = zone.trim();
  const schedule = useMemo<WatchSchedule>(() => cadence === "hourly" || cadence === "interval"
    ? { kind: "interval", timezone: timezoneName, interval_minutes: cadence === "hourly" ? 60 : Number(minutes) }
    : { kind: cadence, timezone: timezoneName, time, ...(cadence === "weekly" ? { weekday } : {}) },
  [cadence, minutes, time, timezoneName, weekday]);
  const intervalMinutes = schedule.interval_minutes ?? 0;
  const scheduleReady = timezoneName.length > 0 && timezoneName.length <= 100 && (
    schedule.kind === "interval"
      ? Number.isInteger(intervalMinutes) && intervalMinutes >= minIntervalMinutes && intervalMinutes <= maxIntervalMinutes
      : /^(?:[01]\d|2[0-3]):[0-5]\d$/.test(time)
  );
  const currentPreview = preview?.schedule === schedule ? preview : null;
  const needsRebase = Boolean(conflict && conflict.revision !== baseRevision);
  const projectPrivate = selectedProjectPrivate || Boolean(projects.find((project) => project.id === projectId)?.private_required);
  const eligibleProjects = projects.filter((project) => fileText || !project.private_required);
  const projectEligible = !projectPrivate || fileText;
  const projectUnavailable = Boolean(projectId && watch?.project?.id === projectId && !watch.project.available);
  const currentFileChoices = fileChoices?.projectId === projectId ? fileChoices : null;
  const filenames = currentFileChoices && "filenames" in currentFileChoices ? currentFileChoices.filenames : [];
  const sourceFilename = fileSelection.projectId === projectId ? fileSelection.filename : "";
  const fileReady = fixedProject ? Boolean(sourceFilename) : filenames.includes(sourceFilename);
  const cents = priceLimitCents(under);
  const duration = Number(days);
  const validDays = /^\d+$/u.test(days) && duration >= 1 && duration <= 365;
  const target = priceMode && product.trim() && Array.from(product.trim()).length <= 120 && cents !== null && validDays
    ? { product: product.trim(), under_cents: cents, duration_days: duration } : null;
  const sourceReady = projectFiles
    ? Boolean(projectId) && projectEligible && !projectUnavailable && (!fileText || fileReady)
    : Boolean((priceMode ? target : criterion.trim()) && url.trim()) && additionalUrls.every((value) => value.trim()) && projectEligible;
  useEffect(() => {
    if (!visible || !scheduleReady) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      void previewWatchSchedule(schedule, controller.signal).then(({ occurrences }) => {
        if (controller.signal.aborted) return;
        if (!Array.isArray(occurrences) || occurrences.length !== 3
          || occurrences.some((value) => typeof value !== "string" || !Number.isFinite(Date.parse(value)))) {
          throw new Error("Invalid schedule preview.");
        }
        setPreview({ schedule, occurrences });
      }).catch((reason: unknown) => {
        if (controller.signal.aborted) return;
        const error = reason instanceof ApiError && reason.status === 422
          ? reason.message : "Could not preview upcoming checks.";
        setPreview({ schedule, error });
      });
    }, schedulePreviewDelayMs);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [schedule, scheduleReady, visible]);

  useEffect(() => {
    if (!visible || fixedProject) return;
    const controller = new AbortController();
    projectRead.current?.abort(); projectRead.current = controller;
    queueMicrotask(() => { if (!controller.signal.aborted) { setProjectsLoading(true); setProjectsError(""); } });
    void listProjects(undefined, controller.signal).then((page) => {
      if (!controller.signal.aborted) { setProjects(page.items); setProjectCursor(page.next_cursor); }
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setProjectsError(reason instanceof Error ? reason.message : "Could not load Projects.");
    }).finally(() => { if (!controller.signal.aborted) setProjectsLoading(false); });
    return () => { controller.abort(); projectRead.current?.abort(); };
  }, [visible, fixedProject, projectRefresh]);

  useEffect(() => {
    if (!visible || !fileText || fixedProject || !projectId) return;
    const controller = new AbortController();
    queueMicrotask(() => {
      if (!controller.signal.aborted) setFileChoices(null);
    });
    void listProjectFiles(projectId, controller.signal).then(({ items }) => {
      if (!controller.signal.aborted) setFileChoices({ projectId, filenames: eligibleTextFilenames(items) });
    }).catch(() => {
      if (!controller.signal.aborted) setFileChoices({ projectId, error: true });
    });
    return () => controller.abort();
  }, [fileRefresh, fileText, fixedProject, projectId, visible]);

  useEffect(() => {
    if (!visible || !projectRequest || appliedProject.current === projectRequest.serial) return;
    const controller = new AbortController();
    queueMicrotask(() => {
      if (controller.signal.aborted) return;
      appliedProject.current = projectRequest.serial;
      if (projectRequest.project.private_required) setSourceKind("project_file_text");
      setProjectId(projectRequest.project.id);
      setSelectedProjectName(projectRequest.project.name);
      setSelectedProjectPrivate(Boolean(projectRequest.project.private_required));
    });
    return () => controller.abort();
  }, [visible, projectRequest]);

  async function loadMoreProjects() {
    if (!visible || !projectCursor || projectsLoading) return;
    const controller = new AbortController(); projectRead.current?.abort(); projectRead.current = controller;
    setProjectsLoading(true); setProjectsError("");
    try {
      const page = await listProjects(projectCursor, controller.signal);
      if (!controller.signal.aborted) {
        setProjects((current) => [...new Map([...current, ...page.items].map((project) => [project.id, project])).values()]);
        setProjectCursor(page.next_cursor);
      }
    } catch (reason) { if (!controller.signal.aborted) setProjectsError(reason instanceof Error ? reason.message : "Could not load more Projects."); }
    finally { if (!controller.signal.aborted) setProjectsLoading(false); }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    setError("");
    if (busy || !scheduleReady || !sourceReady || needsRebase || !title.trim()) return;
    const settings = { title: title.trim(), schedule, enabled: watch || priceMode ? enabled : true };
    if (projectFiles) {
      void onSave({
        ...settings, source_kind: "project_files", project_id: projectId,
        ...(fileText ? { source_filename: sourceFilename } : {}),
        ...(projectPrivate ? { private_required: true as const } : {}),
      }, baseRevision);
      return;
    }
    let pageUrls: string[];
    try {
      pageUrls = [url, ...additionalUrls].map((value) => {
        const enteredUrl = value.trim();
        const pageUrl = /^[a-z][a-z\d+.-]*:/i.test(enteredUrl) ? enteredUrl : `https://${enteredUrl}`;
        const address = new URL(pageUrl);
        if (!/^https?:\/\/[^/]/i.test(pageUrl) || !["http:", "https:"].includes(address.protocol) || address.username || address.password || /[?#]/.test(pageUrl)) {
          throw new Error("Use a public HTTP or HTTPS page without credentials, a query string or a fragment.");
        }
        return pageUrl;
      });
      if (new Set(pageUrls.map((value) => new URL(value).href)).size !== pageUrls.length) {
        throw new Error("Use a different public page for each source.");
      }
    } catch (reason) {
      setError(reason instanceof Error && reason.message.startsWith("Use a ") ? reason.message : "Enter a valid public HTTP or HTTPS URL.");
      return;
    }
    if (projectUnavailable) {
      setError("Choose an available Project or None before saving.");
      return;
    }
    void onSave({ ...settings, url: pageUrls[0],
      ...(additionalUrls.length || watch?.additional_urls?.length || conflict?.additional_urls?.length ? { additional_urls: pageUrls.slice(1) } : {}),
      ...(target ? { price_target: target } : { criterion: criterion.trim() }),
      ...(projectId ? { project_id: projectId } : watch?.project ? { project_id: null } : {}) }, baseRevision);
  }

  return <form className="watch-form" data-price={priceMode || undefined} onSubmit={submit} aria-label={watch ? "Edit watch" : "Create watch"}>
    <header className="agents-detail-toolbar">
      <h2 className="workspace-page-title">{watch ? "Edit watch" : "New watch"}</h2>
      {onBack && <ActionButton disabled={busy} onClick={onBack}>Back to watches</ActionButton>}
    </header>
    <div className="watch-form-body">
      <fieldset>
        <legend>Watch details</legend>
        <div className="watch-origin">
          <label>Watch source<select value={sourceKind} disabled={busy || Boolean(watch)} onChange={(event) => {
            const next = event.target.value as WatchFormSource;
            if (projectPrivate && next !== "project_file_text") {
              setProjectId(""); setSelectedProjectName(""); setSelectedProjectPrivate(false);
              setFileSelection({ projectId: "", filename: "" });
            }
            setSourceKind(next); setError("");
          }}>
            <option value="public_page">Public page</option><option value="price_target">Price target</option>
            <option value="project_files">Project files</option><option value="project_file_text">Project file text</option>
          </select></label>
          <label>Project<select value={projectEligible ? projectId : ""} disabled={busy || fixedProject} required={projectFiles} onChange={(event) => {
            const chosen = eligibleProjects.find((project) => project.id === event.target.value);
            setProjectId(chosen?.id ?? ""); setSelectedProjectName(chosen?.name ?? "");
            setSelectedProjectPrivate(Boolean(chosen?.private_required));
          }}><option value="" disabled={projectFiles}>{projectFiles ? "Choose a Project" : "None"}</option>{projectId && projectEligible && !eligibleProjects.some((project) => project.id === projectId) ? <option value={projectId}>{selectedProjectName || "Unavailable Project"}{projectPrivate ? " · Private" : ""}</option> : null}{eligibleProjects.map((project) => <option key={project.id} value={project.id}>{project.name}{project.private_required ? " · Private" : ""}</option>)}</select></label>
        </div>
        <div className="watch-form-notes">
          <p className="watch-help">{fileText ? "Audrey checks the newest Project attachment with the exact filename you choose. Keep the previous copy attached to compare versions. If that copy is removed, the next successful check starts a new baseline."
            : projectFiles ? "Audrey compares the Project’s attachment list and flags added or removed files."
            : savedTarget ? "The product, limit, duration and pages are fixed. Create a new watch to change them."
            : priceMode ? "Track up to three public product pages. Only new, in-stock items with known shipping qualify. Audrey alerts you in Updates only and never buys anything."
            : "Local models check up to three public pages for the same changes on one schedule."}</p>
          {fileText ? <p className="watch-help">TXT, MD, CSV, TSV, or JSON files up to 64,000 bytes. Checks run locally without a model, web access or saving file contents in watch history.</p> : null}
          {projectPrivate && fileText ? <p className="watch-help">Private · Checks follow the selected filename within this Project.</p> : null}
          {!projectFiles ? !priceMode && <p className="watch-help">Projects organize watches. Checks ignore Project instructions, notes and files.</p> : projectUnavailable ? <p className="agents-error" role="alert">This Project is unavailable. Create a new watch to monitor a different Project.</p> : null}
          {projectsLoading ? <p className="watch-help" role="status">Loading Projects…</p> : null}
          {projectsError ? <p className="agents-error" role="alert">Could not load Projects. {projectsError} <ActionButton disabled={busy || projectsLoading} onClick={() => setProjectRefresh((value) => value + 1)}>Retry Projects</ActionButton></p> : null}
          {projectCursor ? <ActionButton disabled={busy || projectsLoading} onClick={() => void loadMoreProjects()}>Load more Projects</ActionButton> : null}
        </div>
        {fileText ? <>
          <label>Filename<select required value={fileReady ? sourceFilename : ""} disabled={busy || fixedProject || !filenames.length} onChange={(event) => setFileSelection({ projectId, filename: event.target.value })}>
            <option value="" disabled>Choose a file</option>
            {fixedProject ? <option value={sourceFilename}>{sourceFilename}</option> : filenames.map((name) => <option key={name} value={name}>{name}</option>)}
          </select></label>
          {!fixedProject && projectId && !currentFileChoices ? <p className="watch-help" role="status">Loading Project files…</p> : null}
          {currentFileChoices && "error" in currentFileChoices ? <p className="agents-error" role="alert">Could not load Project files. <ActionButton disabled={busy} onClick={() => { setFileChoices(null); setFileRefresh((value) => value + 1); }}>Retry files</ActionButton></p> : null}
          {currentFileChoices && "filenames" in currentFileChoices && !filenames.length ? <p className="watch-help">Attach a ready TXT, MD, CSV, TSV, or JSON file of up to 64,000 bytes.</p> : null}
        </> : null}
        <div className="watch-origin">
          <label>Title<input required maxLength={100} value={title} disabled={busy} onChange={(event) => setTitle(event.target.value)} /></label>
          {priceMode ? <label>Product<input required value={product} maxLength={120} disabled={busy || Boolean(savedTarget)}
            placeholder="2 TB SSD" onChange={(event) => setProduct(event.target.value)} /></label> : null}
        </div>
        {priceMode ? <>
          <div className="watch-origin">
            <label>Under (USD)<input type="text" inputMode="decimal" value={under} placeholder="120.00" required
              disabled={busy || Boolean(savedTarget)} aria-invalid={Boolean(under && cents === null)} aria-describedby="price-limit-help"
              onChange={(event) => setUnder(event.target.value)} /></label>
            <label>Duration (days)<input type="number" min={1} max={365} step={1} value={days} required
              disabled={busy || Boolean(savedTarget)} aria-invalid={Boolean(days && !validDays)} onChange={(event) => setDays(event.target.value)} /></label>
          </div>
          {under && cents === null ? <p className="agents-error" role="alert">Enter $0.01 to $1,000,000 with at most two decimal places.</p> : null}
          {days && !validDays ? <p className="agents-error" role="alert">Enter 1 to 365 whole days.</p> : null}
        </> : null}
        {!projectFiles ? <>
          <div className="watch-url-row">
            <label>{priceMode ? "Product page URL" : "Public page URL"}<input type="text" inputMode="url" autoCapitalize="none" spellCheck={false} required maxLength={2048} value={url} disabled={busy || Boolean(savedTarget)} placeholder={priceMode ? "example.com/product" : "example.com/releases"} onChange={(event) => setUrl(event.target.value)} /></label>
            {!savedTarget && additionalUrls.length < 2 ? <ActionButton plus size="md" disabled={busy} onClick={() => setAdditionalUrls((current) => current.length < 2 ? [...current, ""] : current)}>Add another page</ActionButton> : null}
          </div>
          {additionalUrls.map((value, index) => <div className="watch-url-row" key={index}>
            <label>Additional page URL {index + 2}<input type="text" inputMode="url" autoCapitalize="none" spellCheck={false} required maxLength={2048} value={value} disabled={busy || Boolean(savedTarget)} placeholder={priceMode ? "store.com/product" : "example.com/announcements"} onChange={(event) => setAdditionalUrls((current) => current.map((saved, position) => position === index ? event.target.value : saved))} /></label>
            {!savedTarget ? <ActionButton size="md" aria-label={`Remove page ${index + 2}`} disabled={busy} onClick={() => setAdditionalUrls((current) => current.filter((_, position) => position !== index))}>Remove</ActionButton> : null}
          </div>)}
          {!savedTarget ? <p className="watch-help">HTTPS is the default. Use a public page without sign-in, a query string or a fragment.</p> : null}
          {!priceMode && <label>What changes matter?<textarea required maxLength={2000} rows={3} value={criterion} disabled={busy} placeholder="Tell me when a new stable release is announced." onChange={(event) => setCriterion(event.target.value)} /></label>}
        </> : null}
      </fieldset>
      <fieldset disabled={busy}>
        <legend>Schedule</legend>
        <div className="watch-time-row">
          <label>Cadence<select value={cadence} onChange={(event) => setCadence(event.target.value as WatchCadence)}>
            <option value="hourly">Hourly</option><option value="daily">Daily</option><option value="weekly">Weekly</option><option value="interval">Custom interval</option>
          </select></label>
          {priceMode ? <label>Schedule status<select value={enabled ? "enabled" : "paused"} onChange={(event) => setEnabled(event.target.value === "enabled")}>
            <option value="enabled">Scheduled</option><option value="paused">Paused</option>
          </select></label> : null}
        </div>
        {cadence === "interval" ? <label>Interval in minutes<input type="number" required min={minIntervalMinutes} max={maxIntervalMinutes} step={1} value={minutes} onChange={(event) => setMinutes(event.target.value)} /></label> : null}
        {cadence === "daily" || cadence === "weekly" ? <div className="watch-time-row">
          {cadence === "weekly" ? <label>Day<select value={weekday} onChange={(event) => setWeekday(Number(event.target.value))}>{["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].map((day, index) => <option key={day} value={index}>{day}</option>)}</select></label> : null}
          <label>Local time<input type="time" required value={time} onChange={(event) => setTime(event.target.value)} /></label>
        </div> : null}
        <label>Time zone<input required maxLength={100} value={zone} onChange={(event) => setZone(event.target.value)} placeholder="America/Denver" /></label>
        <div className="watch-schedule-preview" role="status">
          {currentPreview && "occurrences" in currentPreview ? <>
            <strong>{priceMode ? "Schedule preview (UTC)" : "Next three checks (UTC)"}</strong>
            <ol>{currentPreview.occurrences.map((value) => <li key={value}><time dateTime={value}>{new Date(value).toISOString().replace("T", " ").replace(".000Z", " UTC")}</time></li>)}</ol>
            {priceMode ? <p className="watch-help">Checks run only while scheduled and before expiry.</p> : null}
          </> : <p className="watch-help">{currentPreview?.error ?? (scheduleReady ? "Loading upcoming checks…" : "Complete the schedule to see upcoming checks.")}</p>}
        </div>
        {priceMode ? <p className="watch-help" id="price-limit-help">The total with shipping must be below your limit. Get an alert for the first match and later price drops.</p> : null}
      </fieldset>
    </div>
    {needsRebase ? <section className="watch-conflict" role="status"><strong>This watch changed in another session.</strong><p>Your draft is preserved. Compare the latest saved definition before applying your draft.</p><details><summary>Latest saved definition</summary><p>{conflict?.title}</p><p>{conflict?.source_filename ?? conflict?.url}</p>{conflict?.additional_urls?.map((value) => <p key={value}>{value}</p>)}<p>{conflict?.criterion}</p><p>Project: {conflict?.project?.name ?? (conflict?.project ? "Unavailable Project" : "None")}</p><p>{conflict?.enabled ? "Scheduled" : "Paused"}</p><pre>{JSON.stringify(conflict?.schedule, null, 2)}</pre></details><ActionButton onClick={() => { setBaseRevision(conflict?.revision); setEnabled(conflict?.enabled ?? enabled); }}>Use latest revision with my draft</ActionButton></section> : null}
    {error ? <p className="agents-error" role="alert">{error}</p> : null}
    <div className="watch-form-actions">
      <ActionButton size="md" disabled={busy} onClick={onCancel}>Cancel</ActionButton>
      <ActionButton variant={watch ? "primary" : "create"} size="md" type="submit" disabled={busy || !scheduleReady || needsRebase || !title.trim() || !sourceReady}>
        {busy ? "Saving…" : watch ? "Save watch" : "Create watch"}
      </ActionButton>
    </div>
  </form>;
}
