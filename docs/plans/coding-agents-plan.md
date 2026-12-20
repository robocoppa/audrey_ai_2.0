# Audrey Coding Agents

A user starts a Coding project from Agents, gives it a library objective, and can return to the same source tree, milestones and test results across sessions. The Agent uses verified local Qwen. Start with a dependency-free Python library and a standard-library test suite.

## Build checklist

- [x] **Source snapshots.** Save an immutable multi-file source ZIP through the existing Agent file tool. Work and Review can reread its actual contents after a pause or worker restart. Local checks cover round trips, owner access and immutable replacements. On December 16, the owner downloaded `ledger-demo.zip` after Tower activity recorded successful creation and rereading in Work.
- [x] **Project workspace.** Enable Coding workspace on a Project-linked Agent. Work and Review can list paths, read a retained revision and apply an atomic batch of source changes. The Project retains 16 revisions independently of task history and file downloads. A new Coding Agent on the same Project can continue editing that tree.
- [x] **Workspace ZIP and reply recovery.** Audrey packages the current saved revision directly. Coding Work and Review allow 16,384 generated tokens per call. Each Work segment and Review can retry one truncated reply with completed tool results intact. If Work reaches the limit again after saving a revision, it can use a remaining checkpoint to continue with a fresh history. Partial edits never reach the workspace.
- [x] **Resume an exhausted coding run.** Coding runs have 256 operations. Run again renews this allowance on the same Agent and keeps completed steps, files and cumulative active time. Tower completed Review after the earlier operation limit stopped it.
- [x] **Share local generation across accounts.** Up to four accounts can have active Agents, one per account. Calls share the existing GPU queue with chat. Each admitted call gets a fresh ten-minute stall timer. New Agents and explicit reruns have no lifetime deadline. The UI keeps saved checkpoints visible during refresh. Tower verification is pending.
- [x] **Continue after reading existing code.** Coding stages have 12 tool rounds per pass. Each source page fits the 6,000-character JSON response including its continuation offset. Local Qwen checks read-only Work, exhausted passes and final Review for outstanding deliverables. Work can continue from a bounded checkpoint. Repeated stalls and incomplete Reviews stop with a visible error. An isolated five-file exercise with real local Qwen passed both normally and after a forced interruption at the tool limit.
- [x] **Refresh an outdated ZIP.** Review refreshes an archive after a later edit, including on the last tool round. Earlier downloads remain immutable. A failed refresh prevents completion. Tower showed two versions of v2.1, but the report cited the previous ID. Audrey now records the exported workspace revision with each new ZIP and displays it in Files. Older archives have no recorded revision. Live verification of the labels is pending.
- [x] **Recover a missing ZIP.** When a single requested workspace export is the only remaining step, Audrey can create or verify the archive against the saved revision. On Tower, **Download workspace ZIP** retrieved all five files from revision 23 of the failed Agent. This direct download leaves the failed run and My Files unchanged. Automatic recovery still needs live verification.
- [x] **Resume unfinished edits.** Run again keeps the Plan and renews the checkpoint allowance for unfinished coding Work. Real Work edits renew it within the run's operation budget. Audrey keeps the five most recent checkpoints, checks complete saved Python files for syntax errors and distinguishes a partial read from the end of a file. Review can make one additional pass for a specific missing edit. Tower diagnosed the broken file at revision 23 but stopped without a new revision.
- [x] **Repair a stalled syntax error.** For a single required repair, Audrey can ask local Qwen for a small edit against the saved revision. It parses the full proposed file before saving and resumes ordinary verification. An isolated run with simulated stalled reports, live Qwen decisions and a real ZIP passed. The pilot still needs live verification.
- [x] **Test worker and receipts.** Work and Review can run Python unittest on an exact saved revision. The latest result shows the revision, status, exit code, test counts, duration and bounded output. Edits mark older results out of date. With disposable storage, Tower's local Qwen created a two-file library, observed two failures, fixed the implementation and got two passes on revision 2. Review reran both tests successfully. Deployment on Tower is pending.
- [ ] **Repair the pilot with a fresh Agent.** Leave the old Agent alone. The isolated laptop run passed 50 of 57 tests for v2 and 57 of 60 for v2.1. The revision 23 download has an unterminated docstring starting on line 483 of `tests.py` and three fixtures still place the obstacle one square too far away. Have a new local Agent inspect the latest source, finish the tests and correct the fixtures. Run the Agent's tests and an independent acceptance suite covering turn-by-turn replay, rewind, door timing and a winnable default map.
- [ ] **Milestone loop.** Implement a bounded build, test, inspect failure and repair loop that persists progress between claims. Retry interrupted tests safely, stop on Cancel, and let the user resume or refine the objective without losing the workspace. Surface actual test results alongside the file tree and milestones.
- [ ] **Export and live acceptance.** Download the runnable library, tests, example inputs and README. Tie the final verification state to the exact exported revision. On Tower, observe a failing test, a repair, a worker restart between milestones, and passing independent tests. Download and run the finished package independently.

## Test execution

The offline worker runs the pinned [CPython 3.14 WASI build](https://github.com/brettcannon/cpython-wasi-build/releases/tag/v3.14.11) in a fresh [Wasmtime sandbox](https://docs.wasmtime.dev/security.html) for each test job. The runner receives only the selected revision, its files and the fixed `python-unittest` preset over a Unix socket. It exposes the standard library and that disposable source tree read-only. It has no shell tool, package installer, network or access to Audrey's data. An interpreter check must pass before the worker listens.

The preset loads `test*.py` and `*_test.py` at any depth. Guest memory is capped at 128 MiB, wall time at 10 seconds and stored output at 4 KiB. There is one active job and room for four waiting. Cancellation closes the socket and stops the guest. Empty or entirely skipped runs cannot pass. Test counts reflect the suite supplied by the Project. Independent behavioral acceptance remains a separate milestone.

## Selected pilot

Audrey will build an original browser puzzle about restoring a stranded space station. Every rewind returns you to the start and adds an echo that replays the actions you took on the previous loop. Earlier echoes replay alongside it, so you can leave an echo on a pressure plate while you cross the door it powers. Audrey chooses the setting details, art style and level layouts.

1. **Simulation.** Build a reusable Python standard-library engine with deterministic turns, movement, doors, pressure plates, a bounded loop clock and a win condition. Record commands by turn and replay the same commands from the same initial state. Keep a way to simulate a level without the browser for test automation.
2. **Playable game.** Use that engine through a local browser interface with keyboard controls, a level view that distinguishes the player from the echoes, a visible clock, rewind and full-reset controls, and a victory screen. Ship two original levels and instructions to launch the Python server on loopback. The first level requires one echo. The second requires coordinating two.
3. **Iteration.** Save each milestone, run its tests, repair failures against the same workspace, and repeat. Export the engine, browser files, level data, tests and README together after independent verification.

### Pilot acceptance

- **Prove the mechanic on an independent level.** Use the small layout below with one pressure plate `P` linked to door `D`, spawn `S`, goal `G` and `#` walls. Give the loop six turns. Moving straight toward the goal on a fresh run leaves the player blocked by the door. In a fresh run, record `right, down, wait, wait, wait, wait` and rewind. Then `right, wait, right, right, right` must reach the goal. After turn two, the echo occupies the plate while the player waits in the corridor. The different outcome comes from the saved turn-by-turn input.

  ```text
  #######
  #S.D.G#
  ##P####
  #######
  ```

- **Check the boundaries.** Repeating the same commands produces the same states. A loop respects its turn limit, retains prior echoes, and restores the level's initial state. A full reset empties the recording history and makes the door block the solo route again. Check that clearing the plate closes the door and that a win is recorded only when the player reaches the goal.
- **Verify the product and the workflow.** Play both exported levels in a browser and see the echoes coordinate with the current player. On Tower, record a real failing test and a repair, restart the worker between milestones, and verify the final exported revision against the independent scenario as well as Audrey’s tests.
