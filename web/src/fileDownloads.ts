import { apiResponse, type AgentReleaseApproval } from "./api";

export function nativeFileId(path: string | undefined): string | null {
  return path ? /^\/api\/files\/([a-zA-Z0-9_-]+)\/download$/u.exec(path)?.[1] ?? null : null;
}

export async function downloadOwnedFile(path: string, signal?: AbortSignal): Promise<void> {
  if (!nativeFileId(path)) throw new Error("Invalid file download path.");
  const response = await apiResponse(path, { signal });
  const disposition = response.headers.get("Content-Disposition") ?? "";
  if (!/^attachment(?:;|$)/iu.test(disposition)) throw new Error("Missing attachment");
  const encoded = /filename\*=UTF-8''([^;]+)/iu.exec(disposition)?.[1];
  let filename = /filename="([^"]+)"/iu.exec(disposition)?.[1] ?? "download";
  if (encoded) { try { filename = decodeURIComponent(encoded); } catch { /* Use plain name. */ } }
  filename = filename.split(/[\\/]/u).pop()!.replace(/\p{Cc}/gu, "") || "download";
  saveBlob(await response.blob(), filename, signal);
}

export async function downloadAgentWorkspace(taskId: string, taskRevision: number, signal?: AbortSignal, approval?: AgentReleaseApproval): Promise<void> {
  if (typeof taskId !== "string" || !/^[a-zA-Z0-9_-]+$/u.test(taskId) || !Number.isSafeInteger(taskRevision) || taskRevision < 1) {
    throw new Error("Invalid workspace download request.");
  }
  const scope = approval ? `&approval_id=${encodeURIComponent(approval.id)}` : "";
  const response = await apiResponse(`/api/agents/${taskId}/workspace.zip?expected_revision=${taskRevision}${scope}`, {
    signal, cache: "no-store", redirect: "error", headers: { Accept: "application/zip" },
  });
  const disposition = response.headers.get("Content-Disposition") ?? "";
  const filename = /^attachment;\s*filename="(workspace-r[1-9]\d*\.zip)"$/iu.exec(disposition)?.[1];
  if (!filename || (approval && filename !== `workspace-r${approval.revision}.zip`)
    || response.status !== 200 || response.headers.get("Content-Type")?.split(";")[0].trim() !== "application/zip") {
    throw new Error("Invalid workspace ZIP response.");
  }
  const blob = await response.blob();
  // Nonempty source archives start with a ZIP local file header.
  if (blob.size < 4 || new DataView(await blob.slice(0, 4).arrayBuffer()).getUint32(0) !== 0x504b0304) {
    throw new Error("Invalid workspace ZIP.");
  }
  saveBlob(blob, filename, signal);
}

function saveBlob(blob: Blob, filename: string, signal?: AbortSignal) {
  if (signal?.aborted) return;
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  try { anchor.click(); } finally {
    anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  }
}
