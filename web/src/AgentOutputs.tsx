import { useEffect, useRef, useState } from "react";

import { ActionButton } from "./ActionButton";
import { ApiError, isAgentOutput, type AgentOutput, type AgentReleaseApproval, type AgentTask } from "./api";
import { hasApprovalEvidence } from "./agentStatus";
import { downloadAgentWorkspace, downloadOwnedFile } from "./fileDownloads";

export function AgentOutputs({ outputs }: { outputs?: AgentOutput[] }) {
  const seen = new Set<string>();
  // The API validates metadata too; keep navigation/fixture payloads behind the same URL fence.
  const files = Array.isArray(outputs) ? outputs.filter((output) => {
    if (!isAgentOutput(output) || seen.has(output.file_id) || seen.size >= 8) return false;
    seen.add(output.file_id);
    return true;
  }) : [];
  if (!files.length) return null;
  const current = files.filter((output) => output.current === true);
  const previous = files.filter((output) => output.current === false);
  const unclassified = files.filter((output) => output.current == null);
  const repeatedNames = new Set(files.filter((output, index) => files.some((other, otherIndex) =>
    index !== otherIndex && other.filename === output.filename)).map((output) => output.filename));
  function renderFile(output: AgentOutput) {
    return <AgentOutputDownload key={output.file_id} output={output} distinguish={repeatedNames.has(output.filename)} />;
  }
  return <section className="agents-outputs" aria-labelledby="agent-files-title">
    <h3 id="agent-files-title">Files</h3>
    <p>Saved in My Files. Created files stay there if you delete this task.</p>
    {current.length ? <ul aria-label="Current files">{current.map(renderFile)}</ul> : null}
    {unclassified.length ? <div className="agents-output-unclassified">
      <p>Version information is unavailable for these saved files.</p>
      <ul aria-label="Saved files">{unclassified.map(renderFile)}</ul>
    </div> : null}
    {!current.length && !unclassified.length ? <p>No current file is available. Previous files are below.</p> : null}
    {previous.length ? <details className="agents-output-history">
      <summary>Previous files <span>({previous.length})</span></summary>
      <ul aria-label="Previous files">{previous.map(renderFile)}</ul>
    </details> : null}
  </section>;
}

function useAgentDownload(fetchFile: (signal: AbortSignal) => Promise<void>, errorFor: (status?: number) => string) {
  const request = useRef<AbortController | null>(null);
  const [downloading, setDownloading] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => () => request.current?.abort(), []);
  async function download() {
    if (request.current && !request.current.signal.aborted) return;
    const controller = new AbortController();
    request.current = controller;
    setDownloading(true); setError("");
    try { await fetchFile(controller.signal); }
    catch (reason) {
      if (!controller.signal.aborted) setError(errorFor(reason instanceof ApiError ? reason.status : undefined));
    } finally {
      if (request.current === controller) {
        request.current = null;
        if (!controller.signal.aborted) setDownloading(false);
      }
    }
  }
  return { download, downloading, error };
}

export function AgentReleaseDecision({ task, approval, busy, blocked, onDecide, onRefresh }: {
  task: AgentTask;
  approval: AgentReleaseApproval;
  busy: boolean;
  blocked: boolean;
  onDecide: (action: "approve" | "decline", id: string) => void;
  onRefresh: () => void;
}) {
  const [changed, setChanged] = useState(false);
  const { download, downloading, error } = useAgentDownload(
    (signal) => downloadAgentWorkspace(task.id, task.revision, signal, approval),
    (status) => {
      if (status === 404 || status === 409) {
        setChanged(true);
        onRefresh();
        return "The requested ZIP is no longer available for inspection.";
      }
      return "Could not download the tested ZIP. Try again.";
    },
  );
  const file = <><strong>{approval.filename}</strong> · Revision {approval.revision}</>;
  if (approval.status !== "pending") {
    const status = { approved: "ZIP approved", declined: "ZIP declined", invalidated: "Approval invalidated" }[approval.status];
    return <p className="agents-input-help agents-approval-history">{status} · {file}</p>;
  }
  const stale = changed || !approval.current || blocked;
  const verified = !stale && hasApprovalEvidence(task);
  const disabled = busy || downloading || task.summary || !task.approval_pending;
  return <section className="agents-input-panel agents-approval" aria-labelledby="agent-approval-title">
    <h3 id="agent-approval-title">{verified ? "Publish tested ZIP?" : "Review ZIP"}</h3>
    <p className="agents-input-question">{file}</p>
    <p className="agents-input-help">{verified && "Approval saves only this tested ZIP to My Files. "}Declining stops the agent and keeps the source in this Project.</p>
    <details><summary>ZIP fingerprint</summary><code>SHA-256 {approval.sha256}</code></details>
    {stale ? <p role="alert">This approval is out of date. Change direction to replan and test the latest source.</p>
      : !verified ? <p role="alert">All three checks must pass on this revision before publication. Refresh to check again.</p>
      : error ? <p role="alert">{error}</p> : null}
    <div className="agents-approval-actions">
      <ActionButton disabled={disabled || !verified} onClick={() => void download()}>{downloading ? "Downloading…" : "Inspect ZIP"}</ActionButton>
      <ActionButton variant="danger" disabled={disabled} onClick={() => onDecide("decline", approval.id)}>Decline</ActionButton>
      <ActionButton variant="primary" disabled={disabled || !verified} onClick={() => onDecide("approve", approval.id)}>Approve and save</ActionButton>
    </div>
  </section>;
}

export function AgentWorkspaceDownload({ task }: { task: AgentTask }) {
  const { download, downloading, error } = useAgentDownload(
    (signal) => downloadAgentWorkspace(task.id, task.revision, signal),
    (status) => {
      if (status === 404) return "This workspace is empty or no longer available.";
      if (status === 409) return "The agent or workspace changed. Refresh and try again.";
      return "Could not download the workspace ZIP. Try again.";
    },
  );
  return <div className="agents-error agents-workspace-recovery">
    <div>
      {task.error ? <div role="alert">{task.error}</div> : null}
      <small id="workspace-download-help">Unverified ZIP of the Project’s latest saved source, including any later edits. Downloading leaves the agent unchanged.</small>
      {error ? <div role="alert">{error}</div> : null}
    </div>
    <button className="agents-secondary" type="button" disabled={downloading}
      aria-describedby="workspace-download-help" onClick={() => void download()}>
      {downloading ? "Downloading…" : "Download workspace ZIP"}
    </button>
  </div>;
}

function AgentOutputDownload({ output, distinguish }: { output: AgentOutput; distinguish: boolean }) {
  const { download, downloading, error } = useAgentDownload(
    (signal) => downloadOwnedFile(output.download_url, signal),
    (status) => status === 404 ? "This file is no longer available. Check My Files." : "Could not download this file. Try again.",
  );
  const version = output.current === true ? "Current" : output.current === false ? "Previous" : "Saved";
  const revision = output.workspace_revision === undefined ? "" : `Revision ${output.workspace_revision}`;
  const savedAt = new Date(output.created_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "medium" });
  const downloadLabel = `${downloading ? "Downloading" : "Download"} ${output.filename}`
    + (revision ? `, ${revision}` : "")
    + (distinguish ? `, ${version.toLowerCase()} file, saved ${savedAt}, file ${output.file_id}` : "");
  return <li>
    <button className="agents-secondary agents-output-download" type="button" disabled={downloading}
      aria-label={downloadLabel} onClick={() => void download()}>
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5" /></svg>
      <span className="agents-output-name">{output.filename}<span className="agents-output-version">
        <span className={output.current === true ? "agents-output-current" : undefined}>{version}</span>
        {revision ? <><span aria-hidden="true"> · </span>{revision}</> : null}
        <span aria-hidden="true"> · </span><time dateTime={output.created_at}>{savedAt}</time>
      </span></span>
      <span className="agents-output-action">{downloading ? "Downloading…" : "Download"}</span>
    </button>
    {error ? <p className="agents-output-error" role="alert">{error}</p> : null}
  </li>;
}
