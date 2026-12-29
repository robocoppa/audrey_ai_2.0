export type AccessGroup = string;

export interface CurrentUser {
  id: string;
  email: string;
  display_name: string;
  role: "admin" | "user";
  status: "pending" | "active" | "disabled";
  groups: AccessGroup[];
  auth_provider: string;
}

export type ModelCategory = "reasoning" | "writing" | "coding" | "mathematics" | "knowledge"
  | "research" | "instructions" | "agentic" | "vision" | "context";

export interface ModelScorecard {
  scores: Partial<Record<ModelCategory, { score: number; samples: number; as_of: string }>>;
  location: "local" | "cloud" | "mixed" | "adaptive";
  primary_benchmark?: "standard" | "paired" | "other";
  speed?: {
    first_text_seconds: number;
    total_seconds: number;
    tokens_per_second?: number | null;
    as_of: string;
  } | null;
}

export interface AudreyModel {
  id: string;
  label: string;
  description: string;
  blurb?: string;
  strengths?: string;
  scorecard?: ModelScorecard;
  kind: "workflow" | "direct";
  mode: AudreyMode;
  presentation: string;
  capabilities: string[];
  enabled: boolean;
  audience: AccessGroup;
  visibility: "public" | "restricted";
  roles: AccessGroup[];
  portrait_url: string;
}

export interface CapabilityHealth {
  status: "ready" | "degraded" | "unavailable";
  generated_at: string;
  chat: { status: "available" | "unavailable" };
  tools: { status: "available" | "degraded" | "unavailable" | "disabled" };
  knowledge: { status: "available" | "degraded" | "unavailable" };
  skills: { status: "available" | "degraded" | "unavailable" | "disabled" };
}

export interface SkillSummary {
  id: string;
  name: string;
  description: string;
  version: number;
  supported_modes: ("auto" | "fast" | "deep")[];
  availability: "available" | "degraded";
}

export interface SkillsCatalog {
  enabled: boolean;
  status: "disabled" | "ready" | "degraded" | "unavailable";
  items: SkillSummary[];
}

export interface AdminModel extends AudreyModel {
  concrete_model: string;
  policy_overridden: boolean;
}

export interface AdminRole {
  id: string;
  name: string;
  description: string;
  system: boolean;
  user_count: number;
}

export interface AdminModelCatalog {
  items: AdminModel[];
  source: "ollama" | "configuration";
  warning: string;
}

export interface AdminUser {
  id: string;
  email: string;
  display_name: string;
  role: "admin" | "user";
  status: "pending" | "active" | "disabled";
  groups: AccessGroup[];
  auth_provider: string;
  created_at: string;
  updated_at: string;
  last_seen_at: string;
  deletion_pending?: boolean;
}

export interface UserPreferences {
  timezone: string;
  persona: string;
  detail: "concise" | "balanced" | "detailed";
  tone: "natural" | "professional" | "casual";
  show_progress: boolean;
  created_at: string;
  updated_at: string;
}

export type UserPreferencesUpdate = Pick<
  UserPreferences,
  "timezone" | "persona" | "detail" | "tone" | "show_progress"
>;

export type PersonalTokenScope = "account:read" | "compat:full";

export interface PersonalTokenRecord {
  id: string;
  name: string;
  scopes: PersonalTokenScope[];
  created_at: string;
  expires_at: string | null;
  last_used_at: string | null;
  revoked_at: string | null;
}

export interface PersonalTokenCreated extends PersonalTokenRecord {
  token: string;
}

export interface PersonalTokenCreate {
  name: string;
  scopes: PersonalTokenScope[];
  expires_in_days: number;
}

export interface ChatExportMessage {
  message_id: string;
  conversation_id: string;
  conversation_title: string;
  conversation_created_at: string;
  conversation_updated_at: string;
  role: string;
  content: string;
  created_at: string;
  archived_at: string;
  partial: boolean;
  virtual_model: string;
  concrete_model: string;
  prompt_tokens: number;
  completion_tokens: number;
  skill_id: string;
  skill_version: number;
  skill_digest: string;
  skill_reason: string;
}

export interface ChatHistoryExport {
  schema_version: number;
  items: ChatExportMessage[];
}

export interface SavedMemory {
  key: string;
  value: string;
  tags: string;
  created_at: string;
  updated_at: string;
}

export interface PurgeQueueStatus {
  pending: number;
  attempts: number;
  with_error: number;
  completed: number;
}

export interface PurgeComponentStatus {
  completed: boolean;
  attempts: number;
  with_error: boolean;
}

export interface PurgeSidecarStatus extends PurgeComponentStatus {
  acknowledged: boolean;
  status: string;
}

export interface AccountPurgeStatus {
  schema_version: number;
  purge_id: string;
  cutoff_at: string;
  requested_at: string;
  status: string;
  completed_at: string;
  files: PurgeQueueStatus;
  paths: PurgeQueueStatus;
  local_delivery: PurgeComponentStatus;
  sidecar: PurgeSidecarStatus;
}

export type AudreyMode =
  | "auto"
  | "fast"
  | "deep"
  | "research"
  | "local"
  | "cloud"
  | "video"
  | "direct";

export interface Conversation {
  id: string;
  private_required?: boolean;
  project_id?: string | null;
  title: string;
  default_mode: AudreyMode;
  default_model_id: string;
  created_at: string;
  updated_at: string;
  last_message_at: string | null;
  archived_at: string | null;
}

export interface ConversationMessage {
  id: string;
  run_id: string | null;
  sequence: number;
  role: "user" | "assistant" | "tool";
  status: "in_progress" | "completed" | "incomplete";
  content: string;
  created_at: string;
  updated_at: string;
  attachments: MessageAttachment[];
  sources?: MessageSource[];
  models?: MessageModelUsage[];
  tool_calls?: MessageToolCall[];
}

export interface MessageModelUsage {
  model: string;
  calls: number;
}

export type JsonValue = null | boolean | number | string | JsonValue[] | {
  [key: string]: JsonValue;
};

export interface MessageToolCall {
  id: string;
  name: string;
  status: "succeeded" | "failed" | "incomplete";
  arguments: Record<string, JsonValue>;
  result: JsonValue;
  error_code: string;
}

export interface MessageSource {
  id: string;
  title: string;
  url: string;
}

export interface MessageAttachment {
  id: string;
  filename: string;
  mime: string;
  kind: "text" | "image" | "video" | "audio";
  bytes: number;
}

export interface ListResponse<T> {
  items: T[];
  next_cursor: string | null;
}

export interface ConversationListOptions {
  archived?: boolean;
  cursor?: string | null;
  search?: string;
}

export interface ConversationPatch {
  title?: string;
  default_mode?: AudreyMode;
  model_id?: string;
  archived?: boolean;
  project_id?: string | null;
}

export interface ProjectLimits {
  max_name_chars: number;
  max_instructions_chars: number;
  max_files: number;
}

export interface AudreyProject {
  id: string;
  readonly private_required?: boolean;
  name: string;
  instructions: string;
  created_at: string;
  updated_at: string;
  /** Canonical owned chat count, including archived chats. Older responses may omit summaries. */
  conversation_count?: number;
  last_activity_at?: string | null;
}

export interface AudreyProjectList extends ListResponse<AudreyProject> {
  limits: ProjectLimits;
}

export interface AudreyProjectFile {
  origin?: "upload" | "generated";
  private_required?: boolean;
  id: string;
  filename: string;
  mime: string;
  kind: "text" | "image" | "video" | "audio";
  bytes: number;
  status: string;
  uploaded_at: string;
  added_at: string;
}

export interface AudreyProjectFileList {
  items: AudreyProjectFile[];
  limits: ProjectLimits;
}

export type KnowledgeKind = "fact" | "decision" | "question" | "action";
export interface KnowledgeSourceRef {
  source_id: string;
  revision: string;
}

export interface KnowledgeSourceCandidate {
  source_id: string;
  kind: "file" | "message" | "agent";
  title: string;
  private_required: boolean;
}

export interface KnowledgeSourceCandidateList {
  items: KnowledgeSourceCandidate[];
  next_cursor: string | null;
}

export interface KnowledgeEntry {
  id: string;
  project_id: string;
  kind: KnowledgeKind;
  text: string;
  approval_state: "approved" | "proposed" | "rejected" | "superseded";
  work_status: "open" | "resolved" | "completed";
  revision: number;
  pinned: boolean;
  origin: "user" | "agent_report";
  sources: KnowledgeSourceRef[];
  source_task_id: string | null;
  created_at: string;
  updated_at: string;
  approved_at: string | null;
  stale: boolean;
  source_warnings: string[];
  replaces_id: string | null;
  base_revision: number | null;
}

export interface ProjectKnowledgeList {
  items: KnowledgeEntry[];
  next_cursor: string | null;
  limits: { max_entries: number; max_text_chars: number; max_sources: number };
}

export interface ProjectKnowledgeText {
  text: string;
  revision: string;
  max_text_chars: number;
}

export interface KnowledgeUpdate {
  expected_revision: number;
  kind?: KnowledgeKind;
  text?: string;
  pinned?: boolean;
  work_status?: KnowledgeEntry["work_status"];
  sources?: KnowledgeSourceRef[];
}

export interface AudreyFile {
  id: string;
  origin?: "upload" | "generated";
  private_required?: boolean;
  filename: string;
  mime: string;
  bytes: number;
  uploaded_at: string;
  kind: "text" | "image" | "video" | "audio";
  chunks: number;
  status: string;
  failure_reason: string;
  duration_s: number;
  summary: string;
  source_freed_at: string;
  leased_at: string;
  source_url: string;
  transcript_source: string;
  fetch_downloaded_bytes: number;
  fetch_total_bytes: number;
}

export interface AudreyFileLimits {
  max_upload_bytes: number;
  max_user_bytes: number;
  allowed_extensions: string[];
  chunked_max_bytes: number;
  part_size: number;
  fetch_hosts: string[];
  max_images_per_turn: number;
}

export interface AudreyFileList {
  items: AudreyFile[];
  total_bytes: number;
  server_time: string;
  limits: AudreyFileLimits;
}

export interface AudreyFileUpload {
  id: string;
  filename: string;
  mime: string;
  bytes: number;
  kind: "text" | "image" | "video" | "audio";
  chunks: number;
  status: string;
}

export type AudreyFileArtifactKind = "transcript" | "visual" | "summary";

export interface AudreyFileArtifact {
  id: string;
  artifact: AudreyFileArtifactKind;
  text: string;
  offset: number;
  next_offset: number | null;
  total_chars: number;
}

export interface AudreyFileText {
  id: string;
  text: string;
  offset: number;
  next_offset: number | null;
  total_chars: number;
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export type SearchKind = "all" | "message" | "file" | "agent" | "knowledge";
export type SearchArchiveFilter = "all" | "active" | "archived";
export type SearchMode = "exact" | "semantic";

export type SearchTarget =
  | { kind: "message"; conversation_id: string; message_id: string; sequence: number }
  | { kind: "file"; file_id: string; artifact: "text" | "transcript" | "visual" | "summary" }
  | { kind: "agent"; task_id: string; step_id?: "plan" | "research" | "review" }
  | { kind: "knowledge"; project_id: string; entry_id: string };

type SearchLocation =
  | { kind: "pdf_page"; page: number; offset: number }
  | { kind: "media_time"; seconds: number; offset: number };

export interface SearchResult {
  id: string;
  source_id: string;
  kind: Exclude<SearchKind, "all">;
  revision: string;
  title: string;
  excerpt: string;
  match_kind?: "semantic";
  highlights: Array<{ start: number; end: number }>;
  offset: number;
  updated_at: string;
  project_id: string | null;
  private_required: boolean;
  availability: "available" | "text_only";
  target: SearchTarget;
  location?: SearchLocation;
}

export interface SearchResponse extends ListResponse<SearchResult> {
  partial: boolean;
  indexing: boolean;
  warnings: string[];
  semantic_available?: boolean;
}

export interface SearchOptions {
  kind?: SearchKind;
  project_id?: string;
  archived?: SearchArchiveFilter;
  since?: string;
  until?: string;
  cursor?: string;
  mode?: SearchMode;
}

export interface SearchSource {
  source_id: string;
  revision: string;
  kind: Exclude<SearchKind, "all">;
  title: string;
  text: string;
  offset: number;
  next_offset: number | null;
  total_chars: number;
  target: SearchTarget;
  availability: "available" | "text_only";
  private_required: boolean;
  location?: SearchLocation;
}

export function searchContent(query: string, options: SearchOptions = {}, signal?: AbortSignal): Promise<SearchResponse> {
  return apiJson<SearchResponse>("/api/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      q: query,
      kind: options.kind ?? "all",
      archived: options.archived ?? "all",
      mode: options.mode === "semantic" ? options.mode : undefined,
      project_id: options.project_id || undefined,
      since: options.since || undefined,
      until: options.until || undefined,
      cursor: options.cursor || undefined,
    }),
    signal,
    cache: "no-store",
  });
}

export function getSearchSource(result: SearchResult, offset = result.offset, signal?: AbortSignal): Promise<SearchSource> {
  const params = new URLSearchParams({ source_id: result.source_id, revision: result.revision, offset: String(offset) });
  const location = searchSourceLocation(result);
  if (location) params.set("location_offset", String(location.offset));
  return apiJson<SearchSource>(`/api/search/source?${params}`, { signal, cache: "no-store" });
}

export function isPdfPageNumber(page: unknown): page is number {
  return typeof page === "number" && Number.isInteger(page) && page >= 1 && page <= 2000;
}

export function isMediaTime(seconds: unknown): seconds is number {
  return typeof seconds === "number" && Number.isFinite(seconds) && seconds >= 0;
}

export function searchSourceLocation(source: SearchResult | SearchSource): SearchLocation | undefined {
  const location = source.location;
  if (!location || source.kind !== "file" || source.target?.kind !== "file"
    || source.availability !== "available"
    || !Number.isInteger(location.offset) || location.offset < 0 || location.offset >= 500_000
    || ("total_chars" in source && location.offset >= source.total_chars)) return;
  if (location.kind === "pdf_page" && source.target.artifact === "text" && isPdfPageNumber(location.page)) return location;
  if (location.kind === "media_time" && source.target.artifact === "transcript" && isMediaTime(location.seconds)) return location;
}

export type AgentTaskStatus = "queued" | "running" | "paused" | "waiting_for_input" | "completed" | "cancelled" | "failed";

export interface AgentInputRequest {
  id: string;
  step_id: "plan" | "research";
  question: string;
  answer: string | null;
  created_at: string;
  answered_at: string | null;
}

export interface AgentProjectContext {
  project_id: string;
  project_name: string | null;
  available: boolean;
  current: boolean;
  instructions_included: boolean;
  knowledge: Array<{ id: string; revision: number }>;
  origin_entry?: { id: string; revision: number } | null;
}

export interface AgentKnowledgeSuggestion {
  kind: KnowledgeKind;
  text: string;
}

export interface AgentKnowledgeDrafts {
  task_id: string;
  task_revision: number;
  suggestions: AgentKnowledgeSuggestion[];
}

export async function generateAgentKnowledgeDrafts(taskId: string, expectedRevision: number, signal?: AbortSignal): Promise<AgentKnowledgeDrafts> {
  const result = await apiJson<AgentKnowledgeDrafts>(`/api/agents/${encodeURIComponent(taskId)}/knowledge-drafts`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ expected_revision: expectedRevision }), signal, cache: "no-store",
  });
  if (!result || typeof result !== "object" || result.task_id !== taskId || result.task_revision !== expectedRevision) {
    throw new ApiError(409, "The saved report changed. Reopen it before generating suggestions.");
  }
  if (!Array.isArray(result.suggestions) || result.suggestions.length > 3 || result.suggestions.some((suggestion) => (
    !suggestion || typeof suggestion !== "object" || !["fact", "decision", "question", "action"].includes(suggestion.kind)
    || typeof suggestion.text !== "string" || !suggestion.text.trim() || Array.from(suggestion.text).length > 1200
  ))) {
    throw new ApiError(502, "The generated suggestions could not be read. Try again.");
  }
  return { task_id: result.task_id, task_revision: result.task_revision,
    suggestions: result.suggestions.map(({ kind, text }) => ({ kind, text })) };
}

export interface AgentWorkProgress {
  note: string;
  saved_at: string;
}

export interface AgentWorkCheckpoint {
  number: number;
  label: string;
  summary: string;
  next_step: string;
  replanned: boolean;
  saved_at: string;
}

export interface AgentTestIssue {
  test_id: string;
  kind: "failure" | "error";
  in_setup?: true;
  exception: string;
  message: string;
  path: string | null;
  line: number | null;
}

export interface AgentTestResult {
  revision: number;
  preset: "python-unittest";
  status: "passed" | "failed" | "no_tests" | "timeout" | "error";
  exit_code: number | null;
  tests_run: number;
  failures: number;
  errors: number;
  issues?: AgentTestIssue[];
  omitted_issues?: number;
  skipped: number;
  duration_ms: number;
  output: string;
  truncated: boolean;
  tested_at: string;
  current: boolean;
}

export interface AgentAcceptanceResult extends Omit<AgentTestResult, "preset"> {
  preset: "python-acceptance";
}

const CODING_PERMISSIONS = ["edit", "test", "export"] as const;
export type CodingPermission = typeof CODING_PERMISSIONS[number];

export interface AgentReleaseApproval {
  id: string;
  status: "pending" | "approved" | "declined" | "invalidated";
  revision: number;
  filename: string;
  sha256: string;
  requested_at: string;
  decided_at?: string;
  current: boolean;
}

export type AgentAction = "pause" | "resume" | "cancel" | "rerun"
  | { action: "redirect"; instruction: string }
  | { action: "approve" | "decline"; approval_id: string };

export interface AgentTask {
  title?: string;
  summary?: boolean;
  private_required?: boolean;
  coding_workspace?: boolean;
  coding_permissions?: CodingPermission[];
  python_release?: string;
  require_release_approval?: true;
  allow_fixture_repairs?: true;
  allow_inline_fixture_repairs?: true;
  approval_pending?: true;
  release_approval?: AgentReleaseApproval;
  directions?: Array<{ instruction: string; created_at: string }>;
  test_result?: AgentTestResult;
  acceptance_result?: AgentAcceptanceResult;
  independent_acceptance?: true;
  independent_result?: AgentAcceptanceResult;
  id: string;
  objective: string;
  status: AgentTaskStatus;
  revision: number;
  created_at: string;
  updated_at: string;
  steps: Array<{
    id: "plan" | "research" | "review";
    label: string;
    status: "pending" | "running" | "completed";
    result: string;
    progress?: AgentWorkProgress;
    work_checkpoints?: AgentWorkCheckpoint[];
  }>;
  result: string;
  error: string;
  attempts: number;
  input_requests?: AgentInputRequest[];
  project_context?: AgentProjectContext | null;
  file_inputs?: AgentFileInputs;
  outputs?: AgentOutput[];
}

type WorkspaceCheck = Pick<AgentTestResult, "tests_run" | "failures" | "errors" | "skipped"> & {
  check: "suite" | "acceptance" | "independent";
};

export type AgentWorkspaceEvent = { revision: number } & (
  | { action: "edit"; outcome: "saved" | "unchanged" }
  | { action: "repair"; outcome: "discarded" }
  | ({ action: "repair"; outcome: "saved" } & WorkspaceCheck)
  | ({ action: "test"; outcome: "passed" | "failed" } & WorkspaceCheck)
);

export interface AgentEvent {
  seq: number;
  attempt: number;
  stage: "plan" | "research" | "review" | "title";
  kind: "stage" | "model" | "tool";
  state: "started" | "completed" | "failed" | "interrupted";
  model?: string | null;
  workspace?: AgentWorkspaceEvent;
  tool: "web_search" | "web_fetch" | "create_file" | "read_selected_file" | "search_selected_file" | "read_output_file" | "calculate" | "save_progress" | "coding_workspace" | null;
  created_at: string;
  finished_at: string | null;
  duration_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
}

export interface AgentEventsPage { items: AgentEvent[]; has_more: boolean; truncated: boolean }

function readWorkspaceEvent(event: AgentEvent): AgentWorkspaceEvent | undefined {
  const item = event.workspace;
  if (item === undefined) return undefined;
  const invalid = () => new ApiError(502, "This agent’s activity could not be read. Try again.");
  if (!item || typeof item !== "object" || event.tool !== "coding_workspace"
    || !Number.isSafeInteger(item.revision) || item.revision < 1
    || event.state !== (item.outcome === "discarded" ? "failed" : "completed")) throw invalid();
  const { revision, action, outcome } = item;
  if (action === "edit" || outcome === "discarded") {
    if (Object.keys(item).length !== 3) throw invalid();
    if (action === "edit" && (outcome === "saved" || outcome === "unchanged")) return { revision, action, outcome };
    if (action === "repair" && outcome === "discarded") return { revision, action, outcome };
    throw invalid();
  }
  const { check, tests_run, failures, errors, skipped } = item;
  if (Object.keys(item).length !== 8 || !["suite", "acceptance", "independent"].includes(check)
    || [tests_run, failures, errors, skipped].some((count) => !Number.isSafeInteger(count) || count < 0 || count > 2 ** 31 - 1)
    || (outcome !== "failed" && (skipped || tests_run < (check === "independent" ? 2 : 1)))
    || (outcome === "passed" && (failures || errors))) throw invalid();
  const checked = { revision, check, tests_run, failures, errors, skipped };
  if (action === "test" && (outcome === "passed" || outcome === "failed")) return { ...checked, action, outcome };
  if (action === "repair" && outcome === "saved") return { ...checked, action, outcome };
  throw invalid();
}

export async function listAgentEvents(taskId: string, signal?: AbortSignal, before?: number): Promise<AgentEventsPage> {
  if (before !== undefined && (!Number.isSafeInteger(before) || before < 1)) {
    throw new ApiError(422, "Choose a valid activity page.");
  }
  const query = new URLSearchParams({ limit: "50" });
  if (before !== undefined) query.set("before", String(before));
  const result = await apiJson<AgentEventsPage>(`/api/agents/${encodeURIComponent(taskId)}/events?${query}`, { signal, cache: "no-store" });
  const count = (value: unknown) => value === null || (typeof value === "number" && Number.isSafeInteger(value) && value >= 0);
  const date = (value: unknown) => typeof value === "string" && Number.isFinite(Date.parse(value));
  if (!result || typeof result !== "object" || typeof result.has_more !== "boolean" || typeof result.truncated !== "boolean"
    || !Array.isArray(result.items) || result.items.length > 50
    || result.items.some((event, index) => !event || typeof event !== "object"
      || !Number.isSafeInteger(event.seq) || event.seq < 1 || (before !== undefined && event.seq >= before)
      || (index > 0 && event.seq >= result.items[index - 1].seq)
      || !Number.isSafeInteger(event.attempt) || event.attempt < 1
      || !["plan", "research", "review", "title"].includes(event.stage)
      || !["stage", "model", "tool"].includes(event.kind)
      || !["started", "completed", "failed", "interrupted"].includes(event.state)
      || (event.model != null && (event.kind !== "model" || typeof event.model !== "string"
        || !/^[a-zA-Z0-9._:/-]{1,200}$/u.test(event.model)))
      || (event.kind === "tool" ? !["web_search", "web_fetch", "create_file", "read_selected_file", "search_selected_file", "read_output_file", "calculate", "save_progress", "coding_workspace"].includes(event.tool ?? "") : event.tool !== null)
      || (["calculate", "search_selected_file", "read_output_file", "coding_workspace"].includes(event.tool ?? "") && !["research", "review"].includes(event.stage))
      || (event.tool === "save_progress" && event.stage !== "research")
      || !date(event.created_at) || (event.finished_at !== null && !date(event.finished_at))
      || (event.state === "started" ? event.finished_at !== null : event.finished_at === null)
      || !count(event.duration_ms) || !count(event.input_tokens) || !count(event.output_tokens))) {
    throw new ApiError(502, "This agent’s activity could not be read. Try again.");
  }
  return { has_more: result.has_more, truncated: result.truncated,
    items: result.items.map((event) => {
      const { seq, attempt, stage, kind, state, model, tool, created_at, finished_at, duration_ms, input_tokens, output_tokens } = event;
      return { seq, attempt, stage, kind, state, model, tool, created_at, finished_at, duration_ms, input_tokens, output_tokens,
        workspace: readWorkspaceEvent(event) };
    }) };
}

export interface AgentFileInputs {
  current: boolean;
  files: Array<{
    file_id: string;
    filename: string;
    artifact: "text" | "transcript";
    chars: number;
    total_chars: number;
    truncated: boolean;
    origin: "upload" | "generated";
  }>;
}

export interface AgentOutput {
  file_id: string;
  filename: string;
  download_url: string;
  created_at: string;
  current?: boolean | null;
  workspace_revision?: number;
}

export function isAgentOutput(value: unknown): value is AgentOutput {
  if (!value || typeof value !== "object") return false;
  const output = value as Partial<AgentOutput>;
  return typeof output.file_id === "string" && /^[a-zA-Z0-9_-]+$/u.test(output.file_id)
    && output.download_url === `/api/files/${encodeURIComponent(output.file_id)}/download`
    && typeof output.filename === "string" && Boolean(output.filename.trim())
    && Array.from(output.filename).length <= 240 && !/[\p{Cc}\\/]/u.test(output.filename)
    && typeof output.created_at === "string" && Number.isFinite(Date.parse(output.created_at))
    && (output.workspace_revision === undefined || (output.filename.toLowerCase().endsWith(".zip")
      && Number.isSafeInteger(output.workspace_revision) && output.workspace_revision > 0))
    && (output.current === undefined || output.current === null || typeof output.current === "boolean");
}

function utcProgressTime(value: unknown): value is string {
  if (typeof value !== "string" || !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)$/u.test(value)) return false;
  const date = new Date(value);
  return Number.isFinite(date.getTime()) && date.getUTCFullYear() >= 1 && date.toISOString().slice(0, 19) === value.slice(0, 19);
}

function checkpointText(value: unknown, bytes: number): value is string {
  return typeof value === "string" && Boolean(value.trim()) && new TextEncoder().encode(value).byteLength <= bytes;
}

function issueText(value: unknown, limit: number): value is string {
  return typeof value === "string" && Array.from(value).length <= limit
    && !/[\p{Cc}\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069]/u.test(value);
}

function validTestIssues(test: AgentTestResult | AgentAcceptanceResult): boolean {
  const { issues, omitted_issues: omitted } = test;
  if (issues === undefined && omitted === undefined) return true; // Earlier test runs only saved the console.
  if (test.status !== "failed" || test.exit_code !== 1 || test.failures + test.errors === 0
    || !Array.isArray(issues) || issues.length > 32
    || omitted === undefined || !Number.isSafeInteger(omitted) || omitted < 0
    || issues.length + omitted !== test.failures + test.errors) return false;
  let failures = 0;
  for (const issue of issues) {
    if (!issue || typeof issue !== "object" || Object.keys(issue).length !== (issue.in_setup === true ? 7 : 6)
      || (issue.in_setup !== undefined && (issue.in_setup !== true || issue.kind !== "error" || issue.exception === "AssertionError"))
      || (issue.kind !== "failure" && issue.kind !== "error")
      || !issueText(issue.test_id, 300) || !issue.test_id.trim()
      || !issueText(issue.exception, 96) || !issue.exception.trim()
      || !issueText(issue.message, 240)) return false;
    if (issue.path === null) {
      if (issue.line !== null) return false;
    } else if (typeof issue.path !== "string" || issue.path.length > 200 || !issue.path.endsWith(".py")
      || !issue.path.split("/").every((part) => /^[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,79}$/u.test(part) && !part.endsWith("."))
      || issue.line === null || !Number.isSafeInteger(issue.line) || issue.line < 1 || issue.line > 65536) return false;
    if (issue.kind === "failure") failures++;
  }
  return failures <= test.failures && issues.length - failures <= test.errors
    && new TextEncoder().encode(JSON.stringify(issues)).byteLength <= 16384;
}

function validCodingPermissions(value: unknown): value is CodingPermission[] {
  return Array.isArray(value) && value.length <= CODING_PERMISSIONS.length
    && value.every((permission) => CODING_PERMISSIONS.includes(permission))
    && new Set(value).size === value.length;
}

// Match the workspace ZIP filename rules before submitting a draft.
export function validPythonReleaseFilename(name: unknown): name is string {
  return typeof name === "string" && [...name].length <= 180 && name === name.trim()
    && !name.startsWith(".") && /\.zip$/iu.test(name)
    && !/[<>:"/\\|?*\p{C}]/u.test(name) && !/^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])\./iu.test(name);
}

function validPythonRelease(filename: unknown, workspace?: boolean, permissions?: CodingPermission[]) {
  return workspace === true && (permissions === undefined || permissions.length === CODING_PERMISSIONS.length)
    && validPythonReleaseFilename(filename);
}

function validReleaseApproval(task: AgentTask) {
  if (task.require_release_approval !== undefined && (task.require_release_approval !== true || !task.python_release)) return false;
  if (task.approval_pending !== undefined && (task.approval_pending !== true || task.status !== "paused")) return false;
  const approval = task.release_approval;
  if (approval === undefined) return !task.approval_pending || task.summary === true;
  return Boolean(task.require_release_approval && approval
    && typeof approval.id === "string" && /^\S{1,100}$/u.test(approval.id)
    && ["pending", "approved", "declined", "invalidated"].includes(approval.status)
    && (approval.status === "pending") === Boolean(task.approval_pending)
    && Number.isSafeInteger(approval.revision) && approval.revision > 0
    && approval.filename === task.python_release
    && typeof approval.sha256 === "string" && /^[a-f0-9]{64}$/u.test(approval.sha256)
    && utcProgressTime(approval.requested_at)
    && (approval.decided_at === undefined || utcProgressTime(approval.decided_at))
    && typeof approval.current === "boolean");
}

function readAgentTaskFiles(task: AgentTask): AgentTask {
  if (task?.private_required !== undefined && typeof task.private_required !== "boolean") {
    throw new ApiError(502, "The saved agent's processing mode could not be read. Refresh this agent.");
  }
  if (task?.coding_permissions !== undefined && (task.coding_workspace !== true || !validCodingPermissions(task.coding_permissions))) {
    throw new ApiError(502, "The saved coding permissions could not be read. Refresh this agent.");
  }
  if (task?.python_release !== undefined && !validPythonRelease(task.python_release, task.coding_workspace, task.coding_permissions)) {
    throw new ApiError(502, "The saved Python ZIP request could not be read. Refresh this agent.");
  }
  if (task?.independent_acceptance !== undefined && (task.independent_acceptance !== true || !task.python_release || task.summary)) {
    throw new ApiError(502, "The independent check requirement could not be read. Refresh this agent.");
  }
  if ((task?.allow_fixture_repairs !== undefined && (task.allow_fixture_repairs !== true || !task.independent_acceptance))
    || (task?.allow_inline_fixture_repairs !== undefined && (task.allow_inline_fixture_repairs !== true || !task.allow_fixture_repairs))) {
    throw new ApiError(502, "The saved test setup permission could not be read. Refresh this agent.");
  }
  if (!validReleaseApproval(task)) {
    throw new ApiError(502, "The saved ZIP approval could not be read. Refresh this agent.");
  }
  if (task.directions !== undefined && (!Array.isArray(task.directions) || task.directions.some((entry) =>
    !checkpointText(entry?.instruction, 4000) || !utcProgressTime(entry.created_at)))) {
    throw new ApiError(502, "The saved directions could not be read. Refresh this agent.");
  }
  for (const [test, expectedPreset] of [
    [task?.test_result, "python-unittest"], [task?.acceptance_result, "python-acceptance"],
    [task?.independent_result, "python-acceptance"],
  ] as const) {
    if (test === undefined) continue;
    if (!test || typeof test !== "object" || task.coding_workspace !== true || task.summary
      || test.preset !== expectedPreset || !["passed", "failed", "no_tests", "timeout", "error"].includes(test.status)
      || !Number.isSafeInteger(test.revision) || test.revision < 1 || !utcProgressTime(test.tested_at)
      || typeof test.current !== "boolean" || typeof test.truncated !== "boolean"
      || typeof test.output !== "string" || new TextEncoder().encode(test.output).byteLength > 4096
      || (test.exit_code !== null && !Number.isSafeInteger(test.exit_code))
      || [test.tests_run, test.failures, test.errors, test.skipped, test.duration_ms].some((n) => !Number.isSafeInteger(n) || n < 0)
      || !validTestIssues(test)
      || (test.status === "passed" && (test.exit_code !== 0 || test.tests_run <= test.skipped || test.failures || test.errors))
      || (test.status === "no_tests" && (test.tests_run > test.skipped || test.failures || test.errors))) {
      throw new ApiError(502, "The saved test result could not be read. Refresh this agent.");
    }
  }
  if (task?.acceptance_result !== undefined) {
    const suite = task.test_result;
    if (!task.python_release || suite?.status !== "passed" || suite.skipped !== 0
      || suite.revision !== task.acceptance_result.revision || suite.current !== task.acceptance_result.current) {
      throw new ApiError(502, "The acceptance replay does not match the saved Python tests. Refresh this agent.");
    }
  }
  if (task.independent_result !== undefined) {
    const replay = task.acceptance_result;
    if (!task.independent_acceptance || replay?.status !== "passed" || replay.skipped !== 0
      || replay.revision !== task.independent_result.revision || replay.current !== task.independent_result.current) {
      throw new ApiError(502, "The independent checks do not match the acceptance replay. Refresh this agent.");
    }
  }
  if (Array.isArray(task?.steps)) {
    task = { ...task, steps: task.steps.map((step) => {
      const checkpoints = step?.work_checkpoints;
      if (checkpoints !== undefined && (
        task.summary === true || step.id !== "research" || !Array.isArray(checkpoints)
        || checkpoints.length < 1 || checkpoints.length > 5 || checkpoints.some((entry, index) => (
          !entry || typeof entry !== "object" || Object.keys(entry).length !== 6 || entry.number !== index + 1
          || !checkpointText(entry.label, 120) || !checkpointText(entry.summary, 1600)
          || !checkpointText(entry.next_step, 400) || typeof entry.replanned !== "boolean"
          || !utcProgressTime(entry.saved_at)
        ))
      )) throw new ApiError(502, "The saved Work checkpoints could not be read. Refresh this agent.");
      if (step?.progress === undefined) return step;
      const progress = step.progress;
      if (task.summary === true || step.id !== "research" || !progress || typeof progress !== "object"
        || Object.keys(progress).length !== 2 || typeof progress.note !== "string" || !progress.note.trim()
        || new TextEncoder().encode(progress.note).byteLength > 4000 || !utcProgressTime(progress.saved_at)) {
        throw new ApiError(502, "The saved Work progress could not be read. Refresh this agent.");
      }
      return { ...step, progress: { note: progress.note, saved_at: progress.saved_at } };
    }) };
  }
  if (task?.input_requests !== undefined) {
    const requests = task.input_requests;
    const bytes = (value: string) => new TextEncoder().encode(value).byteLength;
    if (!Array.isArray(requests) || requests.some((request) => (
      !request || typeof request !== "object" || typeof request.id !== "string" || !request.id.trim()
      || !["plan", "research"].includes(request.step_id)
      || typeof request.question !== "string" || !request.question.trim() || bytes(request.question) > 2000
      || (request.answer !== null && (typeof request.answer !== "string" || !request.answer.trim() || bytes(request.answer) > 8000))
      || typeof request.created_at !== "string" || !Number.isFinite(Date.parse(request.created_at))
      || (request.answer === null ? request.answered_at !== null
        : typeof request.answered_at !== "string" || !Number.isFinite(Date.parse(request.answered_at)))
    )) || requests.filter(({ answer }) => answer === null).length > 1
      || new Set(requests.map(({ id }) => id)).size !== requests.length) {
      throw new ApiError(502, "The saved agent questions could not be read. Refresh this agent.");
    }
    task = { ...task, input_requests: requests.map(({ id, step_id, question, answer, created_at, answered_at }) => (
      { id, step_id, question, answer, created_at, answered_at }
    )) };
  }
  if (task?.file_inputs !== undefined) {
    const inputs = task.file_inputs;
    if (!inputs || typeof inputs !== "object" || typeof inputs.current !== "boolean"
      || !Array.isArray(inputs.files) || inputs.files.length < 1 || inputs.files.length > 3
      || inputs.files.some((file) => !file || typeof file !== "object"
        || typeof file.file_id !== "string" || !/^[a-zA-Z0-9_-]+$/u.test(file.file_id)
        || typeof file.filename !== "string" || !file.filename.trim() || Array.from(file.filename).length > 1000 || /[\p{Cc}\\/]/u.test(file.filename)
        || !["text", "transcript"].includes(file.artifact) || !["upload", "generated"].includes(file.origin)
        || !Number.isSafeInteger(file.chars) || !Number.isSafeInteger(file.total_chars)
        || file.chars < 1 || file.total_chars < file.chars || typeof file.truncated !== "boolean")
      || new Set(inputs.files.map(({ file_id }) => file_id)).size !== inputs.files.length) {
      throw new ApiError(502, "The saved agent input files could not be read. Refresh this agent.");
    }
    task = { ...task, file_inputs: { current: inputs.current,
      files: inputs.files.map(({ file_id, filename, artifact, chars, total_chars, truncated, origin }) => ({ file_id, filename, artifact, chars, total_chars, truncated, origin })) } };
  }
  if (task?.outputs === undefined) return task;
  if (!Array.isArray(task.outputs) || task.outputs.length > 8 || task.outputs.some((output) => !isAgentOutput(output))
    || new Set(task.outputs.map(({ file_id }) => file_id)).size !== task.outputs.length) {
    throw new ApiError(502, "The saved agent files could not be read. Refresh this agent.");
  }
  return { ...task, outputs: task.outputs.map(({ file_id, filename, download_url, created_at, current, workspace_revision }) => ({
    file_id, filename, download_url, created_at, ...(current !== undefined ? { current } : {}),
    ...(workspace_revision !== undefined ? { workspace_revision } : {}),
  })) };
}

export function listAgentTasks(signal?: AbortSignal, projectId?: string): Promise<{ items: AgentTask[] }> {
  const query = projectId ? `?${new URLSearchParams({ project_id: projectId })}` : "";
  return apiJson<{ items: AgentTask[] }>(`/api/agents${query}`, { signal, cache: "no-store" })
    .then((result) => ({ ...result, items: result.items.map(readAgentTaskFiles) }));
}

export function getAgentTask(taskId: string, signal?: AbortSignal): Promise<AgentTask> {
  return apiJson<AgentTask>(`/api/agents/${encodeURIComponent(taskId)}`, { signal, cache: "no-store" }).then(readAgentTaskFiles);
}

export function createAgentTask(
  objective: string, requestId: string, projectId?: string | null, origin?: { id: string; revision: number },
  fileIds?: string[], options?: {
    codingWorkspace?: boolean;
    codingPermissions?: CodingPermission[];
    pythonRelease?: string;
    requireReleaseApproval?: boolean;
    allowFixtureRepairs?: boolean;
    allowInlineFixtureRepairs?: boolean;
  },
): Promise<AgentTask> {
  if (options?.codingWorkspace && !projectId) {
    return Promise.reject(new ApiError(422, "Choose a Project for the coding workspace."));
  }
  const permissions = options?.codingPermissions;
  if (permissions !== undefined && (!options?.codingWorkspace || !validCodingPermissions(permissions))) {
    return Promise.reject(new ApiError(422, "Choose valid coding workspace permissions."));
  }
  if (options?.pythonRelease !== undefined && !validPythonRelease(options.pythonRelease, options.codingWorkspace, permissions)) {
    return Promise.reject(new ApiError(422, "Choose a valid Python ZIP filename and allow editing, testing and file exports."));
  }
  if (options?.requireReleaseApproval && !options.pythonRelease) {
    return Promise.reject(new ApiError(422, "Enable Verify Python ZIP before requiring approval."));
  }
  if (options?.allowFixtureRepairs && !options.pythonRelease) {
    return Promise.reject(new ApiError(422, "Enable Verify Python ZIP before allowing test setup repairs."));
  }
  if (options?.allowInlineFixtureRepairs && options.allowFixtureRepairs !== true) {
    return Promise.reject(new ApiError(422, "Enable test setup repairs before allowing repairs in test methods."));
  }
  if (fileIds?.length && (!projectId || fileIds.length > 3 || new Set(fileIds).size !== fileIds.length
    || fileIds.some((id) => !/^[a-zA-Z0-9_-]+$/u.test(id)))) {
    return Promise.reject(new ApiError(422, "Choose up to three files from the selected Project."));
  }
  return apiJson<AgentTask>("/api/agents", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ objective, request_id: requestId, ...(projectId !== undefined ? { project_id: projectId } : {}),
      ...(origin ? { knowledge_entry_id: origin.id, knowledge_entry_revision: origin.revision } : {}),
      ...(fileIds?.length ? { file_ids: fileIds } : {}),
      ...(options?.codingWorkspace ? { coding_workspace: true } : {}),
      ...(options?.pythonRelease !== undefined ? { python_release: options.pythonRelease } : {}),
      ...(options?.requireReleaseApproval ? { require_release_approval: true } : {}),
      ...(options?.allowFixtureRepairs === true ? { allow_fixture_repairs: true } : {}),
      ...(options?.allowInlineFixtureRepairs === true ? { allow_inline_fixture_repairs: true } : {}),
      ...(permissions && permissions.length < CODING_PERMISSIONS.length ? { coding_permissions: permissions } : {}) }),
  }).then(readAgentTaskFiles);
}

export function answerAgentInput(taskId: string, requestId: string, expectedRevision: number, answer: string): Promise<AgentTask> {
  const text = answer.trim();
  if (!text || new TextEncoder().encode(text).byteLength > 8000) {
    return Promise.reject(new ApiError(422, "Enter an answer of up to 8,000 UTF-8 bytes."));
  }
  return apiJson<AgentTask>(`/api/agents/${encodeURIComponent(taskId)}/inputs/${encodeURIComponent(requestId)}/answer`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ expected_revision: expectedRevision, answer: text }),
  }).then(readAgentTaskFiles);
}

export function actOnAgentTask(
  taskId: string,
  action: AgentAction,
  expectedRevision: number,
): Promise<AgentTask> {
  const payload = typeof action === "string" ? { action } : action.action === "redirect"
    ? { action: action.action, instruction: action.instruction.trim() }
    : { action: action.action, approval_id: action.approval_id };
  if (payload.action === "redirect" && !checkpointText(payload.instruction, 4000)) {
    return Promise.reject(new ApiError(422, "Enter new directions of up to 4,000 UTF-8 bytes."));
  }
  return apiJson<AgentTask>(`/api/agents/${encodeURIComponent(taskId)}/actions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...payload, expected_revision: expectedRevision }),
  }).then(readAgentTaskFiles);
}

export async function deleteAgentTask(taskId: string, expectedRevision: number): Promise<void> {
  await apiResponse(`/api/agents/${encodeURIComponent(taskId)}?expected_revision=${expectedRevision}`, {
    method: "DELETE",
  });
}

export type WatchSchedule = {
  kind: "interval" | "daily" | "weekly";
  timezone: string;
  interval_minutes?: number;
  time?: string;
  weekday?: number;
};

export interface WatchProject {
  id: string;
  name: string | null;
  available: boolean;
  private_required?: true;
}

export type WatchSourceKind = "public_page" | "project_files";

export interface WatchPriceTarget {
  product: string;
  under_cents: number;
  duration_days: number;
}

export interface WatchPriceSummary {
  ends_at: string;
  expired: boolean;
  missed_checks: number;
  checks: number;
  alerts: number;
  stores: Array<{
    url: string;
    last_success_at: string | null;
    last_price_cents: number | null;
    best_offer_cents?: number | null;
    best_offer_at?: string | null;
    best_offer_report?: string;
    gaps: number;
    reason: string;
    product: string;
  }>;
}

export interface WatchSourceResult {
  url: string;
  outcome: "baseline" | "unchanged" | "changed" | "failed";
  significant: boolean | null;
  report: string;
  diff: string;
}

export interface WatchRunSummary {
  id: string;
  definition?: {
    title: string;
    source_kind?: WatchSourceKind;
    source_filename?: string;
    private_required?: true;
    url: string | null;
    additional_urls?: string[];
    criterion: string;
    price_target?: WatchPriceTarget;
    schedule: WatchSchedule;
    project?: WatchProject | null;
  };
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  outcome: "baseline" | "unchanged" | "changed" | null;
  kind: "scheduled" | "catchup" | "manual";
  rebaseline?: boolean;
  missed_checks?: number;
  created_at: string;
  scheduled_at: string;
  completed_at: string | null;
  report: string;
  diff: string;
  significant: boolean | null;
  error: string;
  source_results?: WatchSourceResult[];
}

export interface WatchRun extends WatchRunSummary {
  watch_id: string;
  watch_revision: number;
  updated_at: string;
  attempts: number;
}

export interface WatchRunSnapshotPage {
  watch_id: string;
  run_id: string;
  source_url: string;
  source_index?: number;
  start: number;
  end: number;
  total_chars: number;
  next_offset: number | null;
  text: string;
}

export const WATCH_SNAPSHOT_PAGE_SIZE = 4000;
export const WATCH_SNAPSHOT_QUERY_LIMIT = 160;
export const WATCH_SNAPSHOT_MATCH_LIMIT = 200;

export interface WatchSnapshotMatch {
  start: number;
  end: number;
}

export interface WatchSnapshotSearchResult {
  watch_id: string;
  run_id: string;
  source_index?: number;
  total_chars: number;
  matches: WatchSnapshotMatch[];
  truncated: boolean;
}

export interface PublicWatch {
  id: string;
  title: string;
  source_kind?: WatchSourceKind;
  source_filename?: string;
  private_required?: true;
  url: string | null;
  additional_urls?: string[];
  criterion: string;
  price_target?: WatchPriceTarget;
  price_summary?: WatchPriceSummary;
  project?: WatchProject | null;
  schedule: WatchSchedule;
  enabled: boolean;
  revision: number;
  next_run_at: string | null;
  active_run_id: string | null;
  latest_run: WatchRunSummary | null;
  created_at: string;
  updated_at: string;
}

export type WatchDefinition = Pick<PublicWatch, "title" | "schedule" | "enabled"> & (
  ({ source_kind?: "public_page"; url: string; additional_urls?: string[]; project_id?: string | null } &
    ({ criterion: string; price_target?: never } | { criterion?: never; price_target: WatchPriceTarget }))
  | { source_kind: "project_files"; project_id: string; source_filename?: string; private_required?: true; price_target?: never }
);

export interface WatchNotification {
  id: string;
  watch_id: string;
  run_id: string;
  kind: "change" | "failure";
  title: string;
  body: string;
  created_at: string;
  read_at: string | null;
}

export interface ActivityNotice {
  id: string;
  origin: "agent" | "watch";
  kind: "completed" | "change" | "failure" | "input_required" | "approval_required";
  title: string;
  body: string;
  created_at: string;
  read_at: string | null;
  target: { kind: "agent"; task_id: string; revision: number } | { kind: "watch"; watch_id: string; run_id: string };
}

export function listActivity(signal?: AbortSignal): Promise<{ items: ActivityNotice[]; unread_count: number }> {
  return apiJson("/api/activity", { signal, cache: "no-store" });
}

export function getActivityUnreadCount(signal?: AbortSignal): Promise<{ unread_count: number }> {
  return apiJson("/api/activity/unread", { signal, cache: "no-store" });
}

export function readActivity(origin: ActivityNotice["origin"], id: string, signal?: AbortSignal): Promise<ActivityNotice> {
  return apiJson(`/api/activity/${origin}/${encodeURIComponent(id)}/read`, { method: "POST", signal });
}

export function getActivityAgentTask(id: string, signal?: AbortSignal): Promise<AgentTask> {
  return apiJson<AgentTask>(`/api/activity/agent/${encodeURIComponent(id)}/task`, { signal, cache: "no-store" }).then(readAgentTaskFiles);
}

export function listWatches(signal?: AbortSignal, projectId?: string): Promise<{ items: PublicWatch[] }> {
  const query = projectId ? `?${new URLSearchParams({ project_id: projectId })}` : "";
  return apiJson(`/api/watches${query}`, { signal, cache: "no-store" });
}

export function getWatch(id: string, signal?: AbortSignal): Promise<PublicWatch> {
  return apiJson(`/api/watches/${encodeURIComponent(id)}`, { signal, cache: "no-store" });
}

export function previewWatchSchedule(schedule: WatchSchedule, signal?: AbortSignal): Promise<{ occurrences: string[] }> {
  return apiJson("/api/watches/preview", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ schedule }), signal });
}

export function createWatch(definition: WatchDefinition, requestId: string): Promise<PublicWatch> {
  return apiJson("/api/watches", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...definition, request_id: requestId }) });
}

export function updateWatch(id: string, definition: WatchDefinition, expectedRevision: number): Promise<PublicWatch> {
  const { source_kind, ...settings } = definition;
  const { title, schedule, enabled } = settings;
  const editable = source_kind === "project_files" ? { title, schedule, enabled }
    : settings.price_target ? { title, schedule, enabled, project_id: settings.project_id } : settings;
  return apiJson(`/api/watches/${encodeURIComponent(id)}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...editable, expected_revision: expectedRevision }) });
}

export function actOnWatch(id: string, action: "pause" | "resume" | "run" | "rebaseline", expectedRevision: number): Promise<PublicWatch> {
  return apiJson(`/api/watches/${encodeURIComponent(id)}/actions`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action, expected_revision: expectedRevision }) });
}

export async function deleteWatch(id: string, expectedRevision: number): Promise<void> {
  await apiResponse(`/api/watches/${encodeURIComponent(id)}?expected_revision=${expectedRevision}`, { method: "DELETE" });
}

export function listWatchRuns(id: string, signal?: AbortSignal): Promise<{ items: WatchRun[] }> {
  return apiJson(`/api/watches/${encodeURIComponent(id)}/runs`, { signal, cache: "no-store" });
}

export function getWatchRun(watchId: string, runId: string, signal?: AbortSignal): Promise<WatchRun> {
  return apiJson(`/api/watches/${encodeURIComponent(watchId)}/runs/${encodeURIComponent(runId)}`, { signal, cache: "no-store" });
}

export function getWatchRunSnapshot(watchId: string, runId: string, offset: number, signal?: AbortSignal, sourceIndex?: number): Promise<WatchRunSnapshotPage> {
  const query = new URLSearchParams({ offset: String(offset), limit: String(WATCH_SNAPSHOT_PAGE_SIZE) });
  if (sourceIndex !== undefined) query.set("source_index", String(sourceIndex));
  return apiJson(`/api/watches/${encodeURIComponent(watchId)}/runs/${encodeURIComponent(runId)}/snapshot?${query}`, { signal, cache: "no-store" });
}

export function searchWatchRunSnapshot(watchId: string, runId: string, text: string, signal?: AbortSignal, sourceIndex?: number): Promise<WatchSnapshotSearchResult> {
  const query = new URLSearchParams({ q: text });
  if (sourceIndex !== undefined) query.set("source_index", String(sourceIndex));
  return apiJson(`/api/watches/${encodeURIComponent(watchId)}/runs/${encodeURIComponent(runId)}/snapshot/search?${query}`, { signal, cache: "no-store" });
}

export function listWatchNotifications(signal?: AbortSignal): Promise<{ items: WatchNotification[]; unread_count: number }> {
  return apiJson("/api/notifications", { signal, cache: "no-store" });
}

export function getWatchUnreadCount(signal?: AbortSignal): Promise<{ unread_count: number }> {
  return apiJson("/api/notifications/unread", { signal, cache: "no-store" });
}

export function readWatchNotification(id: string): Promise<WatchNotification> {
  return apiJson(`/api/notifications/${encodeURIComponent(id)}/read`, { method: "POST" });
}

export async function apiJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await apiResponse(path, init);
  return (await response.json()) as T;
}

export async function apiResponse(path: string, init?: RequestInit): Promise<Response> {
  const { headers, ...options } = init ?? {};
  const response = await fetch(path, {
    ...options,
    credentials: "same-origin",
    headers: {
      Accept: "application/json",
      ...headers,
    },
  });

  if (!response.ok) {
    let detail = `Request failed with HTTP ${response.status}.`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (typeof payload.detail === "string" && payload.detail.trim()) {
        detail = payload.detail;
      }
    } catch {
      // Preserve the status-based message when the server did not return JSON.
    }
    throw new ApiError(response.status, detail);
  }
  return response;
}

export function getCurrentUser(): Promise<CurrentUser> {
  return apiJson<CurrentUser>("/api/me");
}

export function listModels(): Promise<{ items: AudreyModel[] }> {
  return apiJson<{ items: AudreyModel[] }>("/api/models");
}

export function getCapabilities(): Promise<CapabilityHealth> {
  return apiJson<CapabilityHealth>("/api/capabilities");
}

export function listSkills(): Promise<SkillsCatalog> {
  return apiJson<SkillsCatalog>("/api/skills");
}

export function listAdminUsers(): Promise<{ items: AdminUser[] }> {
  return apiJson<{ items: AdminUser[] }>("/api/admin/users", { cache: "no-store" });
}

export function createPendingAdminUser(
  email: string,
  displayName = "",
): Promise<AdminUser> {
  return apiJson<AdminUser>("/api/admin/users", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, display_name: displayName }),
  });
}

export function approveAdminUser(
  userId: string,
  role: "user" | "tester" | "bot",
): Promise<AdminUser> {
  return apiJson<AdminUser>(`/api/admin/users/${encodeURIComponent(userId)}/approve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ role }),
  });
}

export function denyAdminUser(userId: string): Promise<AdminUser> {
  return apiJson<AdminUser>(`/api/admin/users/${encodeURIComponent(userId)}/deny`, {
    method: "POST",
  });
}

export function updateAdminUser(
  userId: string,
  patch: { status?: "active" | "disabled"; groups?: AccessGroup[] },
): Promise<AdminUser> {
  return apiJson<AdminUser>(`/api/admin/users/${encodeURIComponent(userId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
}

export function deleteAdminUser(userId: string): Promise<{
  id: string;
  status: "deleting";
  purge_id: string;
}> {
  return apiJson(`/api/admin/users/${encodeURIComponent(userId)}`, {
    method: "DELETE",
  });
}

export function listAdminRoles(): Promise<{ items: AdminRole[] }> {
  return apiJson<{ items: AdminRole[] }>("/api/admin/roles", { cache: "no-store" });
}

export function createAdminRole(role: Pick<AdminRole, "id" | "name" | "description">): Promise<AdminRole> {
  return apiJson<AdminRole>("/api/admin/roles", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(role),
  });
}

export function updateAdminRole(
  roleId: string,
  patch: Pick<AdminRole, "name" | "description">,
): Promise<AdminRole> {
  return apiJson<AdminRole>(`/api/admin/roles/${encodeURIComponent(roleId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
}

export async function deleteAdminRole(roleId: string): Promise<void> {
  await apiResponse(`/api/admin/roles/${encodeURIComponent(roleId)}`, {
    method: "DELETE",
  });
}

export function listAdminModels(): Promise<AdminModelCatalog> {
  return apiJson<AdminModelCatalog>("/api/admin/models", { cache: "no-store" });
}

export function setAdminModelOrder(
  kind: "workflow" | "direct",
  modelIds: string[],
): Promise<{ model_ids: string[] }> {
  return apiJson<{ model_ids: string[] }>("/api/admin/model-order", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ kind, model_ids: modelIds }),
  });
}

export function updateAdminModel(
  modelId: string,
  patch: { enabled: boolean; audience: AccessGroup },
): Promise<AdminModel> {
  return apiJson<AdminModel>(`/api/admin/models/${encodeURIComponent(modelId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
}

export function updateAdminModelProfile(
  modelId: string,
  profile: { visibility: "public" | "restricted"; roles: AccessGroup[]; display_name: string; enabled?: boolean },
): Promise<AdminModel> {
  return apiJson<AdminModel>(`/api/admin/model-profiles/${encodeURIComponent(modelId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(profile),
  });
}

export function uploadAdminModelPortrait(modelId: string, file: File): Promise<AdminModel> {
  const body = new FormData();
  body.append("portrait", file);
  return apiJson<AdminModel>(`/api/admin/model-portraits/${encodeURIComponent(modelId)}`, {
    method: "PUT",
    body,
  });
}

export function removeAdminModelPortrait(modelId: string): Promise<AdminModel> {
  return apiJson<AdminModel>(`/api/admin/model-portraits/${encodeURIComponent(modelId)}`, {
    method: "DELETE",
  });
}

export function resetAdminModelPolicy(modelId: string): Promise<AdminModel> {
  return apiJson<AdminModel>(
    `/api/admin/model-policies/${encodeURIComponent(modelId)}`,
    { method: "DELETE" },
  );
}

export function updateCurrentUserDisplayName(
  displayName: string,
): Promise<CurrentUser> {
  return apiJson<CurrentUser>("/api/me", {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ display_name: displayName }),
  });
}

export function getCurrentUserPreferences(): Promise<UserPreferences> {
  return apiJson<UserPreferences>("/api/me/preferences");
}

export function updateCurrentUserPreferences(
  preferences: UserPreferencesUpdate,
): Promise<UserPreferences> {
  return apiJson<UserPreferences>("/api/me/preferences", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(preferences),
  });
}

export function listPersonalTokens(): Promise<{ items: PersonalTokenRecord[] }> {
  return apiJson<{ items: PersonalTokenRecord[] }>("/api/tokens");
}

export function createPersonalToken(
  token: PersonalTokenCreate,
): Promise<PersonalTokenCreated> {
  return apiJson<PersonalTokenCreated>("/api/tokens", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(token),
  });
}

export function revokePersonalToken(tokenId: string): Promise<{
  id: string;
  revoked: boolean;
}> {
  return apiJson(`/api/tokens/${encodeURIComponent(tokenId)}`, {
    method: "DELETE",
  });
}

export function listSavedMemories(cursor?: string): Promise<ListResponse<SavedMemory>> {
  const params = new URLSearchParams({ limit: "50" });
  if (cursor) params.set("cursor", cursor);
  return apiJson<ListResponse<SavedMemory>>(`/api/me/memories?${params}`);
}

export function createSavedMemory(
  key: string,
  value: string,
  tags: string,
): Promise<SavedMemory> {
  return apiJson<SavedMemory>("/api/me/memories", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ key, value, tags }),
  });
}

export function correctSavedMemory(
  key: string,
  value: string,
  tags: string,
): Promise<SavedMemory> {
  return apiJson<SavedMemory>(`/api/me/memories/${encodeURIComponent(key)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ value, tags }),
  });
}

export function deleteSavedMemory(key: string): Promise<{ key: string; deleted: boolean }> {
  return apiJson(`/api/me/memories/${encodeURIComponent(key)}`, {
    method: "DELETE",
  });
}

export async function exportChatHistory(): Promise<ChatHistoryExport> {
  const items: ChatExportMessage[] = [];
  const seenCursors = new Set<string>();
  let cursor: string | null = null;
  let schemaVersion: number | null = null;

  do {
    if (cursor) {
      if (seenCursors.has(cursor)) {
        throw new Error("Chat export returned a repeated pagination cursor.");
      }
      seenCursors.add(cursor);
    }
    const params = new URLSearchParams({ limit: "200" });
    if (cursor) params.set("cursor", cursor);
    const page = await apiJson<{
      schema_version: number;
      items: ChatExportMessage[];
      next_cursor: string | null;
    }>(`/api/me/chat-history/export?${params}`);
    if (schemaVersion !== null && page.schema_version !== schemaVersion) {
      throw new Error("Chat export schema changed between pages.");
    }
    schemaVersion = page.schema_version;
    items.push(...page.items);
    cursor = page.next_cursor;
  } while (cursor);

  return { schema_version: schemaVersion ?? 1, items };
}

export function requestAccountDataPurge(
  confirmation: string,
  idempotencyKey: string,
): Promise<AccountPurgeStatus> {
  return apiJson<AccountPurgeStatus>("/api/me/data-purge", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Idempotency-Key": idempotencyKey,
    },
    body: JSON.stringify({ confirmation }),
  });
}

export function getAccountDataPurge(purgeId: string): Promise<AccountPurgeStatus> {
  return apiJson<AccountPurgeStatus>(
    `/api/me/data-purge/${encodeURIComponent(purgeId)}`,
  );
}

export function listConversations(
  options: ConversationListOptions = {},
): Promise<ListResponse<Conversation>> {
  const params = new URLSearchParams({
    archived: String(Boolean(options.archived)),
    limit: "100",
  });
  const search = options.search?.trim();
  if (search) params.set("q", search);
  if (options.cursor) params.set("cursor", options.cursor);
  return apiJson<ListResponse<Conversation>>(`/api/conversations?${params}`);
}

export function createConversation(modelId: string): Promise<Conversation> {
  return apiJson<Conversation>("/api/conversations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_id: modelId }),
  });
}

export function listProjects(cursor?: string, signal?: AbortSignal): Promise<AudreyProjectList> {
  const params = new URLSearchParams({ limit: "100" });
  if (cursor) params.set("cursor", cursor);
  return apiJson<AudreyProjectList>(`/api/projects?${params}`, { signal, cache: "no-store" });
}

export function getProject(projectId: string, signal?: AbortSignal): Promise<AudreyProject> {
  return apiJson<AudreyProject>(`/api/projects/${encodeURIComponent(projectId)}`, { signal, cache: "no-store" });
}

export function createProject(
  name: string,
  instructions = "",
  modelId: "auto" | "private" = "auto",
): Promise<AudreyProject> {
  return apiJson<AudreyProject>("/api/projects", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, instructions, model_id: modelId }),
  });
}

export function updateProject(
  projectId: string,
  patch: { name?: string; instructions?: string },
): Promise<AudreyProject> {
  return apiJson<AudreyProject>(`/api/projects/${encodeURIComponent(projectId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
}

export async function deleteProject(projectId: string): Promise<void> {
  await apiResponse(`/api/projects/${encodeURIComponent(projectId)}`, {
    method: "DELETE",
  });
}

export function listProjectConversations(
  projectId: string,
  options: ConversationListOptions = {},
): Promise<ListResponse<Conversation>> {
  const params = new URLSearchParams({
    archived: String(Boolean(options.archived)),
    limit: "100",
  });
  const search = options.search?.trim();
  if (search) params.set("q", search);
  if (options.cursor) params.set("cursor", options.cursor);
  return apiJson<ListResponse<Conversation>>(
    `/api/projects/${encodeURIComponent(projectId)}/conversations?${params}`,
  );
}

export function createProjectConversation(
  projectId: string,
  modelId: string,
): Promise<Conversation> {
  return apiJson<Conversation>(
    `/api/projects/${encodeURIComponent(projectId)}/conversations`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId }),
    },
  );
}

export function listProjectFiles(projectId: string, signal?: AbortSignal): Promise<AudreyProjectFileList> {
  return apiJson<AudreyProjectFileList>(
    `/api/projects/${encodeURIComponent(projectId)}/files`,
    { signal, cache: "no-store" },
  );
}

function projectKnowledgePath(projectId: string, entryId?: string): string {
  const root = `/api/projects/${encodeURIComponent(projectId)}/knowledge`;
  return entryId ? `${root}/${encodeURIComponent(entryId)}` : root;
}

export function listProjectKnowledge(projectId: string, cursor?: string, signal?: AbortSignal): Promise<ProjectKnowledgeList> {
  const params = new URLSearchParams({ limit: "50" });
  if (cursor) params.set("cursor", cursor);
  return apiJson<ProjectKnowledgeList>(`${projectKnowledgePath(projectId)}?${params}`, { signal, cache: "no-store" });
}

export function getProjectKnowledge(projectId: string, entryId: string, signal?: AbortSignal): Promise<KnowledgeEntry> {
  return apiJson<KnowledgeEntry>(projectKnowledgePath(projectId, entryId), { signal, cache: "no-store" });
}

export function getProjectKnowledgeText(projectId: string, signal?: AbortSignal): Promise<ProjectKnowledgeText> {
  return apiJson<ProjectKnowledgeText>(`${projectKnowledgePath(projectId)}/text`, { signal, cache: "no-store" });
}

export function saveProjectKnowledgeText(projectId: string, text: string, expectedRevision: string, signal?: AbortSignal): Promise<ProjectKnowledgeText> {
  return apiJson<ProjectKnowledgeText>(`${projectKnowledgePath(projectId)}/text`, {
    method: "PUT", signal,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, expected_revision: expectedRevision }),
  });
}

export function listKnowledgeSourceCandidates(projectId: string, kind: KnowledgeSourceCandidate["kind"], cursor?: string, signal?: AbortSignal): Promise<KnowledgeSourceCandidateList> {
  const params = new URLSearchParams({ kind, limit: "20" });
  if (cursor) params.set("cursor", cursor);
  return apiJson<KnowledgeSourceCandidateList>(`${projectKnowledgePath(projectId)}/source-candidates?${params}`, { signal, cache: "no-store" });
}

export function getKnowledgeSourcePreview(projectId: string, sourceId: string, revision?: string, offset = 0, signal?: AbortSignal): Promise<SearchSource> {
  const params = new URLSearchParams({ source_id: sourceId, offset: String(offset) });
  if (revision !== undefined) params.set("revision", revision);
  return apiJson<SearchSource>(`${projectKnowledgePath(projectId)}/source-preview?${params}`, { signal, cache: "no-store" });
}

export function createProjectKnowledge(projectId: string, entry: { kind: KnowledgeKind; text: string; pinned?: boolean; sources?: KnowledgeSourceRef[]; request_id: string }): Promise<KnowledgeEntry> {
  return apiJson<KnowledgeEntry>(projectKnowledgePath(projectId), {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(entry),
  });
}

export function createKnowledgeProposal(projectId: string, proposal: {
  task_id: string; task_revision: number; kind: KnowledgeKind; text: string;
  pinned?: boolean; replaces_id?: string; base_revision?: number; request_id: string;
}): Promise<KnowledgeEntry> {
  return apiJson<KnowledgeEntry>(`${projectKnowledgePath(projectId)}/proposals`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(proposal),
  });
}

export function updateProjectKnowledge(projectId: string, entryId: string, patch: KnowledgeUpdate): Promise<KnowledgeEntry> {
  return apiJson<KnowledgeEntry>(projectKnowledgePath(projectId, entryId), {
    method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(patch),
  });
}

export function decideProjectKnowledge(projectId: string, entryId: string, decision: "approve" | "reject", expectedRevision: number): Promise<KnowledgeEntry> {
  return apiJson<KnowledgeEntry>(`${projectKnowledgePath(projectId, entryId)}/decision`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ decision, expected_revision: expectedRevision }),
  });
}

export async function deleteProjectKnowledge(projectId: string, entryId: string, expectedRevision: number): Promise<void> {
  await apiResponse(`${projectKnowledgePath(projectId, entryId)}?expected_revision=${expectedRevision}`, { method: "DELETE" });
}

export function getProjectKnowledgeHistory(projectId: string, entryId: string, signal?: AbortSignal): Promise<{ items: KnowledgeEntry[] }> {
  return apiJson<{ items: KnowledgeEntry[] }>(`${projectKnowledgePath(projectId, entryId)}/history`, { signal, cache: "no-store" });
}

export function getKnowledgeSource(projectId: string, entry: KnowledgeEntry, sourceIndex: number, offset = 0, signal?: AbortSignal): Promise<SearchSource> {
  const params = new URLSearchParams({ expected_revision: String(entry.revision), offset: String(offset) });
  return apiJson<SearchSource>(`${projectKnowledgePath(projectId, entry.id)}/sources/${sourceIndex}?${params}`, { signal, cache: "no-store" });
}

export function addProjectFile(
  projectId: string,
  fileId: string,
): Promise<AudreyProjectFile> {
  return apiJson<AudreyProjectFile>(
    `/api/projects/${encodeURIComponent(projectId)}/files`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ file_id: fileId }),
    },
  );
}

export async function removeProjectFile(
  projectId: string,
  fileId: string,
): Promise<void> {
  await apiResponse(
    `/api/projects/${encodeURIComponent(projectId)}/files/${encodeURIComponent(fileId)}`,
    { method: "DELETE" },
  );
}

export function getConversation(
  conversationId: string,
  signal?: AbortSignal,
): Promise<Conversation> {
  return apiJson<Conversation>(
    `/api/conversations/${encodeURIComponent(conversationId)}`,
    { signal, cache: "no-store" },
  );
}

export async function listMessages(
  conversationId: string,
): Promise<ListResponse<ConversationMessage>> {
  const items: ConversationMessage[] = [];
  let cursor: string | null = null;
  const seen = new Set<string>();
  do {
    const params = new URLSearchParams({ limit: "100" });
    if (cursor) params.set("cursor", cursor);
    const page: ListResponse<ConversationMessage> = await apiJson(
      `/api/conversations/${encodeURIComponent(conversationId)}/messages?${params}`,
    );
    items.push(...page.items);
    cursor = page.next_cursor;
    if (cursor && seen.has(cursor)) throw new Error("Message history cursor repeated.");
    if (cursor) seen.add(cursor);
  } while (cursor);
  return { items, next_cursor: null };
}

export interface AudreyRun {
  id: string;
  conversation_id: string;
  status: "running" | "succeeded" | "cancelled" | "failed";
  title_pending?: boolean;
  skill_id: string;
  skill_version: number;
  skill_digest: string;
  skill_reason: string;
}

export function getRun(runId: string, signal?: AbortSignal): Promise<AudreyRun> {
  return apiJson<AudreyRun>(`/api/runs/${encodeURIComponent(runId)}`, { signal });
}

export function cancelRun(runId: string): Promise<AudreyRun> {
  return apiJson<AudreyRun>(`/api/runs/${encodeURIComponent(runId)}/cancel`, {
    method: "POST",
  });
}

export function updateConversationMode(
  conversationId: string,
  mode: AudreyMode,
): Promise<Conversation> {
  return updateConversation(conversationId, { default_mode: mode });
}

export function updateConversationModel(
  conversationId: string,
  modelId: string,
): Promise<Conversation> {
  return updateConversation(conversationId, { model_id: modelId });
}

export function updateConversation(
  conversationId: string,
  patch: ConversationPatch,
): Promise<Conversation> {
  return apiJson<Conversation>(
    `/api/conversations/${encodeURIComponent(conversationId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    },
  );
}

export async function deleteConversation(conversationId: string): Promise<void> {
  try {
    await apiResponse(`/api/conversations/${encodeURIComponent(conversationId)}`, {
      method: "DELETE",
    });
  } catch (reason) {
    const interrupted = reason instanceof TypeError && reason.name !== "AbortError";
    const upstreamFailure = reason instanceof ApiError && reason.status >= 500 && reason.status < 600;
    if (interrupted || upstreamFailure) {
      // A proxy can lose the acknowledgement after the server commits deletion.
      // Verify the result once; never repeat the destructive request or infer
      // success from an unavailable check, a generic proxy 404, or an auth error.
      const verificationAbort = new AbortController();
      const deadline = globalThis.setTimeout(() => verificationAbort.abort(), 5_000);
      try {
        await getConversation(conversationId, verificationAbort.signal);
      } catch (verification) {
        if (
          verification instanceof ApiError
          && verification.status === 404
          && verification.message === "Conversation not found."
        ) return;
      } finally {
        globalThis.clearTimeout(deadline);
      }
    }
    throw reason;
  }
}

export async function discardEmptyConversation(conversationId: string): Promise<void> {
  await apiResponse(`/api/conversations/${encodeURIComponent(conversationId)}/empty`, {
    method: "DELETE",
  });
}

export function listFiles(): Promise<AudreyFileList> {
  return apiJson<AudreyFileList>("/api/files");
}

export function getFile(fileId: string, signal?: AbortSignal): Promise<AudreyFile> {
  return apiJson<AudreyFile>(`/api/files/${encodeURIComponent(fileId)}`, { signal, cache: "no-store" });
}

export function getFileArtifact(
  fileId: string,
  artifact: AudreyFileArtifactKind,
  offset = 0,
): Promise<AudreyFileArtifact> {
  return apiJson<AudreyFileArtifact>(
    `/api/files/${encodeURIComponent(fileId)}/artifacts/${artifact}?offset=${offset}`,
  );
}

export function getFileArtifactDownloadUrl(
  fileId: string,
  artifact: AudreyFileArtifactKind,
): string {
  return `/api/files/${encodeURIComponent(fileId)}/artifacts/${artifact}/download`;
}

export interface FilePreviewCellStyle {
  bold?: boolean;
  italic?: boolean;
  header?: boolean;
  banded?: boolean;
  display?: string;
}

export interface AudreyFilePreview {
  id: string;
  filename: string;
  format: "txt" | "md" | "csv" | "json" | "docx" | "xlsx" | "pdf";
  kind: "text" | "document" | "table" | "pdf";
  page_count?: number;
  text?: string;
  paragraphs?: string[];
  blocks?: import("./OfficeDocumentPreview").OfficeDocumentBlock[];
  formatting_truncated?: boolean;
  sheets?: {
    name: string;
    rows: (string | number | boolean | null)[][];
    cell_styles?: FilePreviewCellStyle[][];
    column_widths?: number[];
    truncated: boolean;
    sheet_index?: number;
    row_offset?: number;
    next_row_offset?: number | null;
    total_rows?: number | null;
    content_truncated?: boolean;
  }[];
  sheet_count?: number;
  offset?: number;
  next_offset?: number | null;
  total_chars?: number;
  content_truncated?: boolean;
  truncated: boolean;
  notice?: string;
}

export interface FilePreviewPosition { sheet?: number; row_offset?: number; text_offset?: number }

export function filePreviewQuery(position: FilePreviewPosition = {}): string {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(position)) {
    if (value !== undefined) query.set(key, String(value));
  }
  return query.size ? `?${query}` : "";
}

export function getFilePreview(fileId: string, signal?: AbortSignal, position?: FilePreviewPosition): Promise<AudreyFilePreview> {
  return apiJson<AudreyFilePreview>(`/api/files/${encodeURIComponent(fileId)}/preview${filePreviewQuery(position)}`, { signal });
}

export function getFileText(fileId: string, offset = 0): Promise<AudreyFileText> {
  return apiJson<AudreyFileText>(
    `/api/files/${encodeURIComponent(fileId)}/text?offset=${offset}`,
  );
}

export function getFileImageUrl(fileId: string): string {
  return `/api/files/${encodeURIComponent(fileId)}/image`;
}

export function getFileDownloadUrl(fileId: string): string {
  return `/api/files/${encodeURIComponent(fileId)}/download`;
}

export function fetchVideoFromUrl(url: string): Promise<AudreyFileUpload> {
  return apiJson<AudreyFileUpload>("/api/files/from-url", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url: url.trim() }),
  });
}

export const PRIVATE_DOCUMENT_EXTENSIONS = [".txt", ".md", ".csv", ".pdf", ".docx", ".xlsx", ".html", ".htm"];

export function uploadPrecheck(file: File, limits: AudreyFileLimits, privateMode = false): string | null {
  if (file.size === 0) return "the file is empty";
  const sizeLimit = privateMode ? limits.max_upload_bytes : limits.chunked_max_bytes;
  if (file.size > sizeLimit) {
    return "over the " + formatByteLimit(sizeLimit) + " per-file limit";
  }
  const dot = file.name.lastIndexOf(".");
  const extension = dot > 0 ? file.name.slice(dot).toLowerCase() : "";
  if (privateMode && !PRIVATE_DOCUMENT_EXTENSIONS.includes(extension)) {
    return "Private accepts documents only (TXT, Markdown, CSV, PDF, DOCX, XLSX or HTML)";
  }
  if (!limits.allowed_extensions.includes(extension)) {
    return extension ? "unsupported format " + extension : "a file extension is required";
  }
  // Listed historical video bytes can outlive the source; the server checks quota.
  return null;
}

export async function uploadFile(
  file: File,
  limits: AudreyFileLimits,
  onProgress: (fraction: number) => void = () => undefined,
  privateConversationId?: string,
): Promise<AudreyFileUpload> {
  if (privateConversationId !== undefined) {
    if (!privateConversationId.trim()) throw new Error("A Private conversation is required for this upload.");
    const issue = uploadPrecheck(file, limits, true);
    if (issue) throw new Error(file.name + ": " + issue);
  }
  if (file.size <= limits.max_upload_bytes) {
    const body = new FormData();
    body.append("file", file, file.name);
    onProgress(0);
    const path = privateConversationId === undefined ? "/api/files"
      : `/api/conversations/${encodeURIComponent(privateConversationId)}/files`;
    const result = await uploadMultipart<AudreyFileUpload>(path, body, onProgress);
    onProgress(1);
    return result;
  }
  if (file.size > limits.chunked_max_bytes) {
    throw new Error(
      `This file exceeds Audrey's ${formatByteLimit(limits.chunked_max_bytes)} upload limit.`,
    );
  }

  const session = await apiJson<{
    upload_id: string;
    part_size: number;
    parts_total: number;
    received_parts: number[];
  }>("/api/files/upload-sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filename: file.name, total_bytes: file.size }),
  });
  const received = new Set(session.received_parts);
  let completed = received.size;
  onProgress(completed / session.parts_total);
  for (let part = 0; part < session.parts_total; part += 1) {
    if (received.has(part)) continue;
    const start = part * session.part_size;
    const end = Math.min(file.size, start + session.part_size);
    await apiJson(`/api/files/upload-sessions/${encodeURIComponent(session.upload_id)}/parts/${part}`, {
      method: "PUT",
      headers: { "Content-Type": "application/octet-stream" },
      body: file.slice(start, end),
    });
    completed += 1;
    onProgress(completed / session.parts_total);
  }
  return apiJson<AudreyFileUpload>(
    `/api/files/upload-sessions/${encodeURIComponent(session.upload_id)}/complete`,
    { method: "POST" },
  );
}

export async function uploadPrivateProjectFile(
  projectId: string,
  file: File,
  limits: AudreyFileLimits,
  onProgress: (fraction: number) => void = () => undefined,
): Promise<AudreyFileUpload> {
  if (!projectId.trim()) throw new Error("A Private project is required for this upload.");
  const issue = uploadPrecheck(file, limits, true);
  if (issue) throw new Error(file.name + ": " + issue);
  const body = new FormData();
  body.append("file", file, file.name);
  onProgress(0);
  const result = await uploadMultipart<AudreyFileUpload>(
    `/api/projects/${encodeURIComponent(projectId)}/uploads`, body, onProgress,
  );
  onProgress(1);
  return result;
}

function uploadMultipart<T>(
  path: string,
  body: FormData,
  onProgress: (fraction: number) => void,
): Promise<T> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", path);
    request.withCredentials = true;
    request.setRequestHeader("Accept", "application/json");
    request.upload.addEventListener("progress", (event) => {
      if (event.lengthComputable && event.total > 0) {
        onProgress(Math.min(1, event.loaded / event.total));
      }
    });
    // Transfer completion can arrive without a computable final progress event.
    // Report it before the server finishes extracting or indexing the file.
    request.upload.addEventListener("load", () => onProgress(1));
    request.addEventListener("load", () => {
      let payload: unknown;
      try {
        payload = JSON.parse(request.responseText) as unknown;
      } catch {
        payload = null;
      }
      if (request.status >= 200 && request.status < 300 && payload !== null) {
        resolve(payload as T);
        return;
      }
      const detail = payload && typeof payload === "object" && "detail" in payload
        && typeof payload.detail === "string" && payload.detail.trim()
        ? payload.detail
        : `Request failed with HTTP ${request.status}.`;
      reject(new ApiError(request.status, detail));
    });
    request.addEventListener("error", () => {
      reject(new ApiError(0, "The upload connection failed."));
    });
    request.addEventListener("abort", () => {
      reject(new ApiError(0, "The upload was cancelled."));
    });
    request.send(body);
  });
}

export function deleteFile(fileId: string): Promise<{
  id: string;
  deleted: boolean;
  pending_cleanup: boolean;
}> {
  return apiJson(`/api/files/${encodeURIComponent(fileId)}`, {
    method: "DELETE",
  });
}

function formatByteLimit(bytes: number): string {
  const mebibytes = bytes / (1024 * 1024);
  if (mebibytes < 1024) return `${Math.round(mebibytes)} MB`;
  return `${(mebibytes / 1024).toFixed(1)} GB`;
}
