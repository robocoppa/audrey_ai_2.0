import type { AgentTask, AgentTaskStatus } from "./api";

const STATUS_LABELS: Record<AgentTaskStatus, string> = {
  queued: "Queued", running: "Running", paused: "Paused", completed: "Completed",
  cancelled: "Cancelled", failed: "Failed", waiting_for_input: "Waiting for input",
};

export function agentStatusLabel(task: AgentTask) {
  return task.approval_pending ? "Needs approval" : STATUS_LABELS[task.status];
}

export function hasApprovalEvidence(task: AgentTask) {
  if (!task.independent_acceptance) return true; // Older releases use the server's original approval decision.
  const revision = task.release_approval?.revision;
  return [task.test_result, task.acceptance_result, task.independent_result].every((test) =>
    test?.current && test.revision === revision && test.status === "passed" && test.skipped === 0)
    && (task.independent_result?.tests_run ?? 0) >= 2;
}
