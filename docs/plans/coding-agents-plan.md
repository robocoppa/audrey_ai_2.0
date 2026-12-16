# Audrey Coding Agents

A user starts a Coding project from Agents, gives it a library objective, and can return to the same source tree, milestones and test results across sessions. The Agent uses verified local Qwen. Start with a dependency-free Python library and a standard-library test suite.

## Build checklist

- [x] **Source snapshots.** Save an immutable multi-file source ZIP through the existing Agent file tool. Work and Review can reread its actual contents after a pause or worker restart. The user can download it from the Agent or My Files. Local checks cover round trips, owner access and immutable replacements. Tower model acceptance is pending.
- [ ] **Project workspace.** Give a Coding project an owned file tree and an atomic current revision. Add operations to list, read and apply batches of source changes against a specific revision. Retain prior milestone snapshots separately from the Agent's generated-file allowance. A replacement run continues the same workspace and can inspect earlier changes.
- [ ] **Test worker and receipts.** Run a fixed Python test preset on an immutable workspace revision in an isolated, disposable worker. Store the revision, preset, exit status, test counts and bounded output. Edits make results for older revisions visibly stale. Run Agent-written tests and an independently supplied acceptance suite for the pilot.
- [ ] **Milestone loop.** Implement a bounded build, test, inspect failure and repair loop that persists progress between claims. Retry interrupted tests safely, stop on Cancel, and let the user resume or refine the objective without losing the workspace. Surface actual test results alongside the file tree and milestones.
- [ ] **Export and live acceptance.** Download the runnable library, tests, example inputs and README. Tie the final verification state to the exact exported revision. On Tower, observe a failing test, a repair, a worker restart between milestones, and passing independent tests. Download and run the finished package independently.

## Test execution

Use a dedicated worker with a verified isolation runtime. Pass only the selected source revision and a trusted test preset. Use fresh bounded storage, an unprivileged identity, and limits on runtime, output, processes, CPU, memory and disk. Keep the job offline and outside Audrey's application data and credentials. Verify the runtime before accepting a test job. The evaluator's offline scorer provides a separation pattern. [Docker security](https://docs.docker.com/engine/security/) · [gVisor security model](https://gvisor.dev/docs/architecture_guide/security/)

## Pilot options

1. **CSV reconciliation library.** Compare two exports by a chosen key and classify added, removed, changed and duplicate rows. Provide a Python API and CLI, deterministic CSV and JSON reports, optional exact-decimal totals, example fixtures and tests for missing keys, malformed rows and quoted fields. Use this to reconcile inventory or transaction exports.
2. **JUnit report merger.** Read JUnit XML from multiple test jobs or attempts. Combine results by test identity, distinguish a retry that passed from a persistent failure, and produce Markdown and JSON summaries. Include a Python API, CLI, realistic fixtures and tests for malformed XML, missing attributes and overlapping reports. Use the summary in CI or local test reviews.

The CSV library is the default pilot. It has a concrete independent acceptance contract and a result that can be used outside Audrey.
