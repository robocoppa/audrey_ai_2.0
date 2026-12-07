import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent, type FormEvent } from "react";

import {
  deleteFile,
  fetchVideoFromUrl,
  getFileArtifact,
  getFileArtifactDownloadUrl,
  getFileDownloadUrl,
  getFileImageUrl,
  getFileText,
  isMediaTime,
  isPdfPageNumber,
  listFiles,
  uploadFile,
  uploadPrecheck,
  type AudreyFile,
  type AudreyFileArtifact,
  type AudreyFileArtifactKind,
  type AudreyFileText,
  type AudreyFileList,
} from "./api";

import { FilePreviewContent } from "./FilePreview";
import { PdfPreviewContent } from "./PdfPreview";
import { MediaFilePlayer } from "./MediaFilePlayer";
import { UploadProgress } from "./UploadProgress";

type FileKindFilter = "all" | AudreyFile["kind"];
type FileStatusFilter = "all" | "ready" | "active" | "failed";
type FileSort = "newest" | "oldest" | "name-asc" | "name-desc";

const fileNameCollator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });
const FILE_FOLDERS: ReadonlyArray<{
  kind: FileKindFilter;
  label: string;
  symbol: string;
}> = [
  { kind: "all", label: "All files", symbol: "▦" },
  { kind: "text", label: "Documents", symbol: "≡" },
  { kind: "image", label: "Images", symbol: "◫" },
  { kind: "audio", label: "Audio", symbol: "♪" },
  { kind: "video", label: "Videos", symbol: "▶" },
];

export function FileManager({ onClose, initialFileId, initialArtifact, initialPdfPage, initialMediaSeconds }: {
  onClose: () => void;
  initialFileId?: string;
  initialArtifact?: "text" | AudreyFileArtifactKind;
  initialPdfPage?: number;
  initialMediaSeconds?: number;
}) {
  const [listing, setListing] = useState<AudreyFileList | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [draggingFiles, setDraggingFiles] = useState(false);
  const [uploadResults, setUploadResults] = useState<string[]>([]);
  const [activeUpload, setActiveUpload] = useState("");
  const [videoUrl, setVideoUrl] = useState("");
  const [fetchingUrl, setFetchingUrl] = useState(false);
  const [queuedUrl, setQueuedUrl] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [confirmingId, setConfirmingId] = useState<string | null>(null);
  const [selectedFileId, setSelectedFileId] = useState<string | null>(initialFileId ?? null);
  const [initialSelection, setInitialSelection] = useState(Boolean(initialFileId));
  const [previewSelectedFile, setPreviewSelectedFile] = useState(false);
  const [fileSearch, setFileSearch] = useState("");
  const [kindFilter, setKindFilter] = useState<FileKindFilter>("all");
  const [statusFilter, setStatusFilter] = useState<FileStatusFilter>("all");
  const [fileSort, setFileSort] = useState<FileSort>("newest");
  const inputRef = useRef<HTMLInputElement>(null);
  const refreshInFlight = useRef<Promise<AudreyFileList> | null>(null);

  const refresh = useCallback(async () => {
    if (!refreshInFlight.current) {
      refreshInFlight.current = listFiles().finally(() => {
        refreshInFlight.current = null;
      });
    }
    const next = await refreshInFlight.current;
    setListing(next);
  }, []);

  useEffect(() => {
    let active = true;
    listFiles()
      .then((next) => {
        if (active) {
          setListing(next);
          if (initialFileId && !next.items.some(({ id }) => id === initialFileId)) {
            setError("This file is no longer available. Search again before opening it.");
          }
        }
      })
      .catch((reason: unknown) => {
        if (active) setError(messageOf(reason));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [refresh, initialFileId]);

  const hasMovingFiles = listing?.items.some((file) =>
    ["fetch_pending", "fetching", "pending", "processing"].includes(file.status),
  ) ?? false;

  useEffect(() => {
    if (!hasMovingFiles) return;
    const update = () => {
      if (document.visibilityState === "visible") {
        void refresh().catch((reason: unknown) => setError(messageOf(reason)));
      }
    };
    const timer = window.setInterval(update, 5000);
    document.addEventListener("visibilitychange", update);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", update);
    };
  }, [hasMovingFiles, refresh]);

  useEffect(() => {
    function closeOnEscape(event: KeyboardEvent) {
      if (event.key === "Escape" && !uploading && !fetchingUrl && deletingId === null) onClose();
    }
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [deletingId, fetchingUrl, onClose, uploading]);

  async function submitUpload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedFiles.length || !listing || uploading || fetchingUrl) return;
    setUploading(true);
    setProgress(0);
    setError("");
    setUploadResults([]);
    let uploaded = false;
    try {
      for (const file of selectedFiles) {
        const precheck = uploadPrecheck(file, listing.limits);
        if (precheck) {
          setUploadResults((results) => [...results, file.name + ": skipped — " + precheck]);
          continue;
        }
        setActiveUpload(file.name);
        setProgress(0);
        try {
          const result = await uploadFile(file, listing.limits, setProgress);
          setActiveUpload("");
          uploaded = true;
          setUploadResults((results) => [...results, file.name + ": " + (result.status === "ready" ? "uploaded" : "stored; processing")]);
        } catch (reason) {
          setUploadResults((results) => [...results, file.name + ": failed — " + messageOf(reason)]);
        }
      }
      setSelectedFiles([]);
      if (inputRef.current) inputRef.current.value = "";
      if (uploaded) await refresh();
    } catch (reason) {
      setError(messageOf(reason));
    } finally {
      setActiveUpload("");
      setProgress(0);
      setUploading(false);
    }
  }

  function selectFiles(files: FileList | File[]) {
    if (uploading || fetchingUrl || files.length === 0) return;
    setSelectedFiles(Array.from(files));
    setUploadResults([]);
    setError("");
  }

  function dropFiles(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDraggingFiles(false);
    if (event.dataTransfer.files.length) selectFiles(event.dataTransfer.files);
  }

  async function submitVideoUrl(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const url = videoUrl.trim();
    if (!url || fetchingUrl) return;
    setFetchingUrl(true);
    setQueuedUrl(false);
    setError("");
    try {
      await fetchVideoFromUrl(url);
      setVideoUrl("");
      setQueuedUrl(true);
      await refresh();
    } catch (reason) {
      setError(messageOf(reason));
    } finally {
      setFetchingUrl(false);
    }
  }

  async function remove(file: AudreyFile) {
    setDeletingId(file.id);
    setError("");
    try {
      await deleteFile(file.id);
      setConfirmingId(null);
      if (selectedFileId === file.id) setSelectedFileId(null);
      setLoading(true);
      await refresh();
    } catch (reason) {
      setError(messageOf(reason));
    } finally {
      setLoading(false);
      setDeletingId(null);
    }
  }

  const usage = listing && listing.limits.max_user_bytes > 0
    ? Math.min(100, (listing.total_bytes / listing.limits.max_user_bytes) * 100)
    : 0;
  const accept = listing?.limits.allowed_extensions.join(",") ?? undefined;
  const fetchHosts = listing?.limits.fetch_hosts ?? [];
  const selectedFile = listing?.items.find((file) => file.id === selectedFileId) ?? null;
  const openedFromSearch = initialSelection && selectedFileId === initialFileId;
  const selectedArtifact = openedFromSearch ? initialArtifact : undefined;
  const selectedPdfPage = openedFromSearch && selectedFile?.mime === "application/pdf"
    && selectedFile.origin !== "generated" && selectedFile.status === "ready"
    && !selectedFile.source_freed_at && isPdfPageNumber(initialPdfPage)
    ? initialPdfPage : undefined;
  const selectedMediaSeconds = selectedArtifact === "transcript" && selectedFile?.status === "ready"
    && !selectedFile.source_freed_at && isMediaTime(initialMediaSeconds) ? initialMediaSeconds : undefined;
  const initialDocumentView = selectedPdfPage !== undefined ? "pdf"
    : selectedArtifact === "text" || selectedArtifact === "transcript" ? "transcript"
      : selectedArtifact === "summary" ? "summary" : undefined;
  const visibleFiles = useMemo(() => {
    const search = fileSearch.trim().toLocaleLowerCase();
    return (listing?.items ?? [])
      .map((file, index) => ({ file, index, uploaded: Date.parse(file.uploaded_at) || 0 }))
      .filter(({ file }) => {
        if (search && !file.filename.toLocaleLowerCase().includes(search)
          && !file.source_url.toLocaleLowerCase().includes(search)) return false;
        if (kindFilter !== "all" && file.kind !== kindFilter) return false;
        if (statusFilter === "ready" && file.status !== "ready") return false;
        if (statusFilter === "failed" && file.status !== "failed") return false;
        if (statusFilter === "active" && !["fetch_pending", "fetching", "pending", "processing"].includes(file.status)) return false;
        return true;
      })
      .sort((left, right) => {
        if (fileSort === "name-asc" || fileSort === "name-desc") {
          const byName = fileNameCollator.compare(left.file.filename, right.file.filename);
          if (byName) return fileSort === "name-asc" ? byName : -byName;
        }
        const byDate = fileSort === "oldest"
          ? left.uploaded - right.uploaded
          : right.uploaded - left.uploaded;
        return byDate || left.index - right.index;
      })
      .map(({ file }) => file);
  }, [fileSearch, fileSort, kindFilter, listing, statusFilter]);
  const browseChanged = fileSearch.trim() !== "" || kindFilter !== "all"
    || statusFilter !== "all" || fileSort !== "newest";

  function backToFiles() {
    setSelectedFileId(null);
    setInitialSelection(false);
  }

  return (
    <div className="file-manager-backdrop" role="presentation" onMouseDown={(event) => {
      if (event.currentTarget === event.target && !uploading && !fetchingUrl && deletingId === null) onClose();
    }}>
      <section
        className="file-manager"
        role="dialog"
        aria-modal="true"
        aria-labelledby="file-manager-title"
      >
        <header className="file-manager-header">
          <div>
            <span>Knowledge and attachments</span>
            <h2 id="file-manager-title">Your files</h2>
          </div>
          <button
            className="file-manager-close"
            type="button"
            onClick={onClose}
            disabled={uploading || fetchingUrl || deletingId !== null}
            aria-label="Close files"
            autoFocus
          >
            ×
          </button>
        </header>

        {listing ? (
          <div className="file-quota" aria-label="Storage usage">
            <div>
              <span>{formatBytes(listing.total_bytes)} used</span>
              <span>{formatBytes(listing.limits.max_user_bytes)} limit</span>
            </div>
            <div className="file-quota-track" aria-hidden="true">
              <span style={{ width: `${usage}%` }} />
            </div>
          </div>
        ) : null}

        {selectedFile ? (
          ["video", "audio"].includes(selectedFile.kind) ? (
            <MediaArtifactViewer
              key={selectedFile.id}
              file={selectedFile}
              initialPreview={previewSelectedFile}
              initialArtifact={selectedArtifact === "text" ? "transcript" : selectedArtifact}
              initialMediaSeconds={selectedMediaSeconds}
              onBack={backToFiles}
            />
          ) : selectedFile.kind === "image" ? (
            <ImagePreviewViewer
              key={selectedFile.id}
              file={selectedFile}
              onBack={backToFiles}
            />
          ) : selectedFile.origin === "generated" ? (
            <div className="file-artifact-viewer">
              <div className="file-artifact-heading">
                <button type="button" onClick={backToFiles}>← All files</button>
                <div><h3>{selectedFile.filename}</h3><small>Created by Audrey · {formatBytes(selectedFile.bytes)}</small></div>
                <a className="file-artifact-download" href={getFileDownloadUrl(selectedFile.id)} download={selectedFile.filename}>Download</a>
              </div>
              <FilePreviewContent key={selectedFile.id} fileId={selectedFile.id} showName={false} />
            </div>
          ) : (
            <DocumentTextViewer
              key={selectedFile.id}
              file={selectedFile}
              initialView={initialDocumentView ?? (previewSelectedFile ? (selectedFile.mime === "application/pdf" && !selectedFile.source_freed_at ? "pdf" : "transcript") : "summary")}
              initialPdfPage={selectedPdfPage}
              onBack={backToFiles}
            />
          )
        ) : (
          <>
        <details className="file-add-panel">
          <summary>
            <span className="file-add-symbol" aria-hidden="true">＋</span>
            <span>
              <strong>Add files</strong>
              <small>Paste a video link or upload from your device</small>
            </span>
            <span className="file-add-chevron" aria-hidden="true">⌄</span>
          </summary>
          <div className="file-add-content">
            <form className="file-url-form file-add-card" onSubmit={(event) => void submitVideoUrl(event)}>
              <header className="file-add-heading">
                <span className="file-add-icon" aria-hidden="true">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M10 13a5 5 0 0 0 7 .1l3-3a5 5 0 0 0-7.1-7.1l-1.7 1.7M14 11a5 5 0 0 0-7-.1l-3 3a5 5 0 0 0 7.1 7.1l1.7-1.7" />
                  </svg>
                </span>
                <div>
                  <h3 id="file-video-url-label">Paste a video link</h3>
                  <p>Save a video to My Files, ready to ask Audrey about.</p>
                </div>
              </header>
              <div className="file-add-fields">
                <input
                  id="file-video-url"
                  aria-labelledby="file-video-url-label"
                  aria-describedby="file-video-url-help"
                  type="url"
                  inputMode="url"
                  autoComplete="off"
                  spellCheck={false}
                  value={videoUrl}
                  onChange={(event) => {
                    setVideoUrl(event.target.value);
                    setQueuedUrl(false);
                  }}
                  placeholder={fetchHosts.length ? "https://www.youtube.com/watch?v=…" : "Video links are unavailable"}
                  disabled={!listing || fetchHosts.length === 0 || fetchingUrl || uploading}
                  required
                />
                <p className="file-add-help" id="file-video-url-help">
                  {fetchHosts.length
                    ? "Supported sites: " + fetchHosts.join(", ") + ". Audrey prepares the summary and transcript."
                    : "Video links are not available right now. You can upload a file instead."}
                </p>
              </div>
              <button className="file-add-action" type="submit" disabled={!videoUrl.trim() || fetchingUrl || uploading || fetchHosts.length === 0}>
                {fetchingUrl ? "Adding video…" : "Add video"}
              </button>
            </form>

            <form className="file-upload file-add-card" onSubmit={(event) => void submitUpload(event)}>
              <header className="file-add-heading">
                <span className="file-add-icon" aria-hidden="true">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M12 15V3m-4 4 4-4 4 4M4 14v5a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-5" />
                  </svg>
                </span>
                <div>
                  <h3>Upload from your device</h3>
                  <p>Documents, images, audio or video.</p>
                </div>
              </header>
              <div className="file-add-fields">
                <div
                  className={draggingFiles ? "file-drop-zone dragging" : "file-drop-zone"}
                  role="region"
                  aria-label="Drop files to upload"
                  onDragOver={(event) => event.preventDefault()}
                  onDragEnter={(event) => {
                    event.preventDefault();
                    if (!uploading && !fetchingUrl && event.dataTransfer.types.includes("Files")) setDraggingFiles(true);
                  }}
                  onDragLeave={() => setDraggingFiles(false)}
                  onDrop={dropFiles}
                >
                  <input
                    ref={inputRef}
                    type="file"
                    aria-label="Choose files"
                    aria-describedby="file-device-help"
                    hidden
                    multiple
                    accept={accept}
                    disabled={uploading || fetchingUrl}
                    onChange={(event) => selectFiles(event.target.files ?? [])}
                  />
                  <button
                    className="file-picker-button"
                    type="button"
                    aria-label="Browse device files"
                    aria-describedby="file-device-help"
                    title="Browse device files"
                    disabled={uploading || fetchingUrl}
                    onClick={() => inputRef.current?.click()}
                  >
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true">
                      <path d="M12 5v14M5 12h14" />
                    </svg>
                  </button>
                  <span className="file-picker-name" title={selectedFiles.map((file) => file.name).join(", ")} aria-live="polite">
                    {selectedFiles.length === 1
                      ? selectedFiles[0].name
                      : selectedFiles.length > 1 ? selectedFiles.length + " files chosen" : "No file chosen"}
                  </span>
                </div>
                <p className="file-add-help" id="file-device-help">
                  {selectedFiles.length > 0
                    ? selectedFiles.length + " selected · " + formatBytes(selectedFiles.reduce((total, file) => total + file.size, 0))
                    : "Choose files with +, or drop them here."}
                </p>
              </div>
              <button className="file-add-action" type="submit" disabled={!selectedFiles.length || !listing || uploading || fetchingUrl}>
                {uploading
                  ? activeUpload ? progress >= 1 ? "Processing…" : "Uploading…" : "Updating files…"
                  : selectedFiles.length > 1 ? "Upload " + selectedFiles.length + " files" : "Upload"}
              </button>
            </form>
          </div>
          <div className="file-add-feedback">
            {uploading && activeUpload ? <UploadProgress filename={activeUpload} progress={progress} /> : null}
            {queuedUrl ? <p className="file-add-success" role="status">Video added. Follow download and processing progress in the list below.</p> : null}
            {uploadResults.length ? (
              <ul className="file-upload-results" aria-label="Upload results" aria-live="polite">
                {uploadResults.map((result, index) => <li key={index}>{result}</li>)}
              </ul>
            ) : null}
            {listing ? (
              <details className="file-upload-limits">
                <summary>File types and size limits</summary>
                <p className="file-upload-hint">
                  Up to {formatBytes(listing.limits.chunked_max_bytes || listing.limits.max_upload_bytes)} per file.
                  {" Supported: " + listing.limits.allowed_extensions.join(", ") + "."}
                  {" Scanned PDFs, audio, and videos become searchable after processing."}
                </p>
              </details>
            ) : null}
          </div>
        </details>

        {error ? <p className="file-manager-error" role="alert">{error}</p> : null}
        {loading ? <p className="file-manager-status" role="status">Loading files…</p> : null}
        {!loading && listing?.items.length === 0 ? (
          <p className="file-manager-empty">No files yet. Upload a document, image, audio recording, or video for Audrey to use.</p>
        ) : null}
        {!loading && listing?.items.length ? (
          <div className="file-explorer">
            <aside className="file-explorer-sidebar" aria-label="File folders">
              <span>Library</span>
              {FILE_FOLDERS.map((folder) => {
                const count = folder.kind === "all"
                  ? listing.items.length
                  : listing.items.filter(({ kind }) => kind === folder.kind).length;
                return (
                  <button
                    type="button"
                    key={folder.kind}
                    aria-label={`${folder.label} (${count})`}
                    aria-pressed={kindFilter === folder.kind}
                    onClick={() => setKindFilter(folder.kind)}
                  >
                    <span className="file-folder-symbol" aria-hidden="true">{folder.symbol}</span>
                    <span>{folder.label}</span>
                    <small>{count}</small>
                  </button>
                );
              })}
            </aside>
            <div className="file-explorer-content">
              <div className="file-browser">
                <div className="file-browser-controls">
                  <label>
                    <span>Search files</span>
                    <input
                      type="search"
                      value={fileSearch}
                      onChange={(event) => setFileSearch(event.target.value)}
                      placeholder="Filename or video link"
                    />
                  </label>
                  <label>
                    <span>Status</span>
                    <select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value as FileStatusFilter)}>
                      <option value="all">All statuses</option>
                      <option value="ready">Ready</option>
                      <option value="active">In progress</option>
                      <option value="failed">Failed</option>
                    </select>
                  </label>
                  <label>
                    <span>Sort by</span>
                    <select value={fileSort} onChange={(event) => setFileSort(event.target.value as FileSort)}>
                      <option value="newest">Newest</option>
                      <option value="oldest">Oldest</option>
                      <option value="name-asc">Name A–Z</option>
                      <option value="name-desc">Name Z–A</option>
                    </select>
                  </label>
                </div>
                <div className="file-browser-result">
                  <span role="status">Showing {visibleFiles.length} of {listing.items.length} files</span>
                  {browseChanged ? (
                    <button type="button" onClick={() => {
                      setFileSearch("");
                      setKindFilter("all");
                      setStatusFilter("all");
                      setFileSort("newest");
                    }}>Clear filters</button>
                  ) : null}
                </div>
              </div>

              {visibleFiles.length === 0 ? (
                <p className="file-manager-empty">No files match these filters.</p>
              ) : (
                <ul className="file-list">
                  {visibleFiles.map((file) => (
                    <li key={file.id}>
                      <div className="file-kind" aria-hidden="true">{kindSymbol(file.kind)}</div>
                      <div className="file-details">
                        <button className="file-filename-preview" type="button" title={file.filename}
                          aria-label={`Preview ${file.filename}`} disabled={file.status !== "ready"}
                          onClick={() => { setPreviewSelectedFile(true); setSelectedFileId(file.id); }}>
                          {file.filename}
                        </button>
                        <div className="file-row-meta">
                          <span className="file-status">{fileStatus(file, listing.server_time)}</span>
                          <span>
                            {kindLabel(file.kind)} · {file.bytes || !["fetch_pending", "fetching"].includes(file.status)
                              ? formatBytes(file.bytes)
                              : "Size pending"}
                            {file.origin === "generated" ? " · Created by Audrey" : file.status === "ready" ? ` · ${file.chunks} ${file.chunks === 1 ? "chunk" : "chunks"}` : ""}
                            {file.transcript_source ? ` · ${transcriptLabel(file.transcript_source)}` : ""}
                          </span>
                          <time dateTime={file.uploaded_at} title={file.uploaded_at}>
                            {formatFileTime(file.uploaded_at)}
                          </time>
                        </div>
                        {file.failure_reason ? <small className="file-failure">{file.failure_reason}</small> : null}
                        {file.source_freed_at ? <small>Original deleted · saved text retained</small> : null}
                      </div>
                      <div className="file-actions">
                        {file.source_url ? (
                          <a href={file.source_url} target="_blank" rel="noopener noreferrer">Source</a>
                        ) : null}
                        {!file.source_freed_at && !["fetch_pending", "fetching"].includes(file.status) ? (
                          <a
                            className="file-download"
                            href={getFileDownloadUrl(file.id)}
                            download={file.filename}
                            aria-label={`Download original ${file.filename}`}
                          >Download</a>
                        ) : null}
                        {file.status === "ready" ? (
                          <button
                            className="file-view"
                            type="button"
                            onClick={() => { setPreviewSelectedFile(false); setSelectedFileId(file.id); }}
                            aria-label={`View ${file.kind === "image" ? "image" : file.kind === "video" ? "video text" : file.kind === "audio" ? "audio text" : "document text"} for ${file.filename}`}
                          >Open</button>
                        ) : null}
                        <button
                          className={confirmingId === file.id ? "file-remove confirming-delete" : "file-remove"}
                          type="button"
                          aria-label={`${confirmingId === file.id ? "Confirm delete" : "Delete"} ${file.filename}`}
                          aria-pressed={confirmingId === file.id}
                          title={confirmingId === file.id ? "Click again to delete" : "Delete file"}
                          onClick={() => {
                            if (confirmingId === file.id) {
                              void remove(file);
                            } else {
                              setConfirmingId(file.id);
                            }
                          }}
                          onBlur={() => setConfirmingId((current) => current === file.id ? null : current)}
                          onKeyDown={(event) => {
                            if (event.key === "Escape") setConfirmingId(null);
                          }}
                          disabled={uploading || deletingId !== null}
                        >
                          {deletingId === file.id ? "Deleting…" : confirmingId === file.id ? "✓" : "Delete"}
                        </button>
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        ) : null}
          </>
        )}
      </section>
    </div>
  );
}

const artifactKinds: AudreyFileArtifactKind[] = ["summary", "transcript", "visual"];

function artifactLabel(artifact: AudreyFileArtifactKind): string {
  if (artifact === "visual") return "Visual notes";
  return artifact[0].toUpperCase() + artifact.slice(1);
}

function DocumentTextViewer({ file, onBack, initialView = "summary", initialPdfPage }: {
  file: AudreyFile; onBack: () => void; initialView?: "summary" | "transcript" | "pdf"; initialPdfPage?: number;
}) {
  const [view, setView] = useState<"summary" | "transcript" | "pdf">(initialView);

  return (
    <div className="file-artifact-viewer">
      <div className="file-artifact-heading">
        <button type="button" onClick={onBack}>← All files</button>
        <div>
          <h3>{file.filename}</h3>
          <small>Document text · {formatBytes(file.bytes)}</small>
        </div>
      </div>
      <div className="file-artifact-tabs" role="group" aria-label="Document text type">
        {file.mime === "application/pdf" && !file.source_freed_at ? <button type="button"
          aria-pressed={view === "pdf"} onClick={() => setView("pdf")}>Original PDF</button> : null}
        <button
          type="button"
          aria-pressed={view === "summary"}
          onClick={() => setView("summary")}
        >Summary</button>
        <button
          type="button"
          aria-pressed={view === "transcript"}
          onClick={() => setView("transcript")}
        >Transcript</button>
      </div>
      {view === "pdf" ? <PdfPreviewContent fileId={file.id} filename={file.filename} initialPdfPage={initialPdfPage} /> : <ArtifactPage
        key={file.id + ":" + view}
        file={file}
        artifact={view === "summary" ? "summary" : undefined}
      />}
    </div>
  );
}

function ImagePreviewViewer({ file, onBack }: { file: AudreyFile; onBack: () => void }) {
  const [failed, setFailed] = useState(false);
  return (
    <div className="file-artifact-viewer">
      <div className="file-artifact-heading">
        <button type="button" onClick={onBack}>← All files</button>
        <div>
          <h3>{file.filename}</h3>
          <small>Image preview · {formatBytes(file.bytes)}</small>
        </div>
      </div>
      <div className="file-artifact-body file-image-preview">
        {failed ? (
          <p className="file-manager-error" role="alert">Image preview is unavailable.</p>
        ) : (
          <img
            src={getFileImageUrl(file.id)}
            alt={`Preview of ${file.filename}`}
            onError={() => setFailed(true)}
          />
        )}
        {file.mime === "image/gif" ? <small>Animated images show their first frame.</small> : null}
      </div>
    </div>
  );
}

function MediaArtifactViewer({ file, onBack, initialPreview = false, initialArtifact, initialMediaSeconds }: {
  file: AudreyFile; onBack: () => void; initialPreview?: boolean; initialArtifact?: AudreyFileArtifactKind; initialMediaSeconds?: number;
}) {
  const [artifact, setArtifact] = useState<AudreyFileArtifactKind | "player">(
    initialMediaSeconds !== undefined ? "player" : initialArtifact ?? (initialPreview ? "player" : "summary"),
  );
  const availableKinds = file.kind === "audio"
    ? artifactKinds.filter((kind) => kind !== "visual")
    : artifactKinds;
  const mediaLabel = file.kind === "audio" ? "Audio" : "Video";

  return (
    <div className="file-artifact-viewer">
      <div className="file-artifact-heading">
        <button type="button" onClick={onBack}>← All files</button>
        <div>
          <h3>{file.filename}</h3>
          <small>{mediaLabel} · {formatBytes(file.bytes)}</small>
        </div>
      </div>
      {file.source_freed_at && artifact !== "player" ? <p className="file-original-reclaimed">The original file was removed to free storage. The saved summary and transcript are still available.</p> : null}
      <div className="file-artifact-tabs" role="group" aria-label={mediaLabel + " text type"}>
        <button type="button" aria-pressed={artifact === "player"}
          onClick={() => setArtifact("player")}>Player</button>
        {availableKinds.map((kind) => (
          <button
            key={kind}
            type="button"
            aria-pressed={artifact === kind}
            onClick={() => setArtifact(kind)}
          >{artifactLabel(kind)}</button>
        ))}
      </div>
      {artifact === "player" ? <MediaFilePlayer file={file} initialSeconds={initialMediaSeconds} />
        : <ArtifactPage key={file.id + ":" + artifact} file={file} artifact={artifact} />}
    </div>
  );
}

function ArtifactPage({ file, artifact }: { file: AudreyFile; artifact?: AudreyFileArtifactKind }) {
  const [page, setPage] = useState<AudreyFileArtifact | AudreyFileText | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    const readPage = artifact ? getFileArtifact(file.id, artifact) : getFileText(file.id);
    readPage
      .then((result) => {
        if (active) setPage(result);
      })
      .catch((reason: unknown) => {
        if (active) setError(messageOf(reason));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => { active = false; };
  }, [artifact, file.id]);

  async function loadMore() {
    if (loading || page?.next_offset == null) return;
    const nextOffset = page.next_offset;
    setLoading(true);
    setError("");
    try {
      const next = artifact
        ? await getFileArtifact(file.id, artifact, nextOffset)
        : await getFileText(file.id, nextOffset);
      setPage((current) => current && current.next_offset === next.offset
        ? { ...next, text: current.text + next.text, offset: 0 }
        : current);
    } catch (reason) {
      setError(messageOf(reason));
    } finally {
      setLoading(false);
    }
  }

  const fallbackSummary = artifact === "summary" && page?.total_chars === 0 && file.summary;
  const visibleText = fallbackSummary ? file.summary : page?.text;
  const downloadLabel = artifact && artifact !== "summary" && page && page.total_chars > 0
    ? artifactLabel(artifact)
    : "";

  return (
    <div className="file-artifact-body" aria-live="polite">
      {loading && !page ? <p role="status">Loading {artifact ?? "document text"}…</p> : null}
      {error ? <p className="file-manager-error" role="alert">{error}</p> : null}
      {artifact && downloadLabel ? (
        <a
          className="file-artifact-download"
          href={getFileArtifactDownloadUrl(file.id, artifact)}
          download
          aria-label={`Download ${downloadLabel.toLowerCase()} for ${file.filename}`}
        >Download {downloadLabel}</a>
      ) : null}
      {visibleText ? <div className="file-artifact-text">{visibleText}</div> : null}
      {!loading && !error && !visibleText ? (
        <p>{artifact === "visual"
          ? "No visual notes are available for this video."
          : artifact === "summary" && file.kind === "text"
            ? "No summary is available for this document."
            : artifact
              ? "No " + artifact + " is available for this "
                + (file.kind === "audio" ? "recording." : "video.")
              : "No extracted text is available for this document."}</p>
      ) : null}
      {fallbackSummary ? <small>Only the stored listing summary is available for this file.</small> : null}
      {page?.next_offset != null ? (
        <button type="button" onClick={() => void loadMore()} disabled={loading}>
          {loading ? "Loading more…" : "Load more"}
        </button>
      ) : null}
      {page && page.total_chars > 0 ? (
        <small>{Math.min(page.text.length, page.total_chars).toLocaleString()} of {page.total_chars.toLocaleString()} characters</small>
      ) : null}
    </div>
  );
}

function kindLabel(kind: AudreyFile["kind"]): string {
  if (kind === "text") return "Document";
  return kind[0].toUpperCase() + kind.slice(1);
}

function kindSymbol(kind: AudreyFile["kind"]): string {
  if (kind === "image") return "◫";
  if (kind === "video") return "▶";
  if (kind === "audio") return "♪";
  return "≡";
}

function fileStatus(file: AudreyFile, serverTime: string | undefined): string {
  // Both timestamps come from Audrey. Browser clock skew cannot invent a stalled job.
  const elapsed = elapsedSince(file.uploaded_at, serverTime);
  const age = elapsed === null ? "" : " · " + formatElapsed(elapsed) + " elapsed";
  if (file.status === "fetch_pending") return "Waiting to download" + age;
  if (file.status === "fetching") {
    const total = file.fetch_total_bytes;
    const done = file.fetch_downloaded_bytes;
    if (total > 0) return "Downloading " + Math.min(100, Math.round((done / total) * 100)) + "% (" + formatBytes(done) + " of " + formatBytes(total) + ")";
    if (done > 0) return "Downloading " + formatBytes(done) + " so far";
    return "Downloading" + age;
  }
  if (file.status === "pending" || file.status === "processing") {
    return (file.kind === "video"
      ? "Preparing summary"
      : file.kind === "audio" ? "Transcribing" : "Processing") + age;
  }
  return file.status.replaceAll("_", " ").replace(/^./, (letter) => letter.toUpperCase());
}

function elapsedSince(startedAt: string, serverTime: string | undefined): number | null {
  if (!serverTime) return null;
  const started = Date.parse(startedAt);
  const now = Date.parse(serverTime);
  if (!Number.isFinite(started) || !Number.isFinite(now)) return null;
  return Math.max(0, Math.round((now - started) / 1000));
}

function formatElapsed(seconds: number): string {
  if (seconds < 60) return seconds + "s";
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return minutes + "m " + String(seconds % 60).padStart(2, "0") + "s";
  return Math.floor(minutes / 60) + "h " + String(minutes % 60).padStart(2, "0") + "m";
}

function transcriptLabel(source: string): string {
  return source === "auto_captions" ? "auto-captions" : source;
}

function formatFileTime(value: string): string {
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return value || "unknown";
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(parsed);
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes / 1024;
  let unit = units[0];
  for (const next of units.slice(1)) {
    if (value < 1024) break;
    value /= 1024;
    unit = next;
  }
  return `${value < 10 ? value.toFixed(1) : Math.round(value)} ${unit}`;
}

function messageOf(reason: unknown): string {
  return reason instanceof Error ? reason.message : "The file operation did not complete.";
}
