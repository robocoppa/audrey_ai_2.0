import type { AgentTask, AgentTaskStatus } from "./api";

const STATUS_LABELS: Record<AgentTaskStatus, string> = {
  queued: "Queued", running: "Running", paused: "Paused", completed: "Completed",
  cancelled: "Cancelled", failed: "Failed", waiting_for_input: "Waiting for input",
};

export function agentStatusLabel(task: AgentTask) {
  return task.approval_pending ? "Needs approval" : STATUS_LABELS[task.status];
}
