# Long-running agents

**December 31, 2026 · Steps 1–3 and 8–12 complete · Steps 4–6 passed their main Tower checks · Step 7 partially verified on Tower**

An agent is a durable assignment. A user can give it a goal, leave for the
weekend, return with a correction and get a trustworthy account of what
changed. It can finish a project, maintain something over time, or wake only
when a condition changes.

The key design decision is to **separate the lifetime of the assignment from
the lifetime of every model call, worker and browser session**. Keep the work
on disk. Give the model the next decision. Give the system responsibility
for progress, permissions, scheduling and proof.

## The experience

The user describes an outcome in plain language. The agent starts useful
work immediately within its permissions. It shows a short, editable plan
and the criteria it will use to judge the result. Only consequential unknowns
or actions outside delegated authority need a decision.

A single screen should answer four questions at a glance.

| Question | Example from a running project |
| --- | --- |
| What has been proven? | Movement and reset pass. The new door puzzle still has no verified winning replay. |
| What is happening? | Running the full test suite on revision 31. The GPU is free for other work. |
| What happens next? | Replay the puzzle from a clean start, then verify the downloadable package. |
| Do I owe the agent anything? | Nothing. It will notify me when the package is ready or a decision is needed. |

Keep milestones, files and evidence visible. Put model calls and diagnostics
behind activity details. Show the last meaningful change separately from the
last sign of life. Use counts of satisfied criteria where meaningful. Avoid
invented completion percentages for open-ended work.

**Pause** stops new actions and preserves safe progress. **Resume** continues
the same run. **Change direction** records a new instruction and invalidates
only affected work. **Run again** starts a new attempt under the same agent,
reusing applicable plans, decisions and files. **Cancel** blocks further work
and reports any actions already taken. These controls survive a refresh.

## Architecture

Use a durable workflow engine with a model-driven decision loop. The engine
owns the rules for moving work forward. The model chooses a useful next
action within those rules.

```mermaid
flowchart TD
    U[User, timer or event] --> C[Durable coordinator]
    C <--> D[(Goals, decisions, work queue and receipts)]
    C --> S[Resource scheduler]
    S --> M[Local model inference]
    S --> T[Tools and isolated execution]
    S --> V[Independent checks]
    M -->|Proposed action| C
    T -->|Result and artifact versions| C
    V -->|Evidence or failed checks| C
    T <--> A[(Versioned workspace)]
    V --> A
    D --> H[Progress, decisions and delivery]
```

Start on one machine with a transactional database, persistent file storage,
a coordinator and isolated workers. Queued work and timers live in the
database. Workers can be replaced. A queue notification, model session or
open browser can disappear without losing the assignment. Split services
further only for isolation, capacity or deployment needs.

### How to add new kinds of work

Give the coordinator a small set of decisions it can recognize. A model
can request a tool, propose a change to a milestone, ask a question, wait
for an event or submit a result for checking. The coordinator validates
each request. Only the coordinator can authorize execution and close work.

Add capabilities as tools with defined inputs, required permissions, resource
needs, outputs, retry behavior and a way to verify the result. A new store
connector and a Python test runner both use this contract. They have
different permissions and checks, but share the scheduler and recovery logic.
Keep one accountable agent per assignment. Delegate independent subtasks
only when each has its own inputs and a result the parent can check.

### What survives a restart

| Record | What it owns |
| --- | --- |
| Assignment | Owner, goal, constraints, allowed data and actions, schedule, stop conditions and current instruction version |
| Run | One execution of a finite goal or one scheduled occurrence, with its inputs, status and next wake condition |
| Milestone | A useful result, dependencies, acceptance criteria and evidence required to close it |
| Work item | One actionable unit, its inputs, current worker, claim expiry, attempt history and next eligible time |
| Workspace | Versioned files, source snapshots, changes, generated outputs and the last verified revision |
| Decision | A user answer or approval, what it applies to, and what would invalidate it |
| Action receipt | What was requested, what actually happened, which versions changed and whether delivery is confirmed |
| Check result | The criterion, exact input versions, method, result, supporting evidence and any uncertainty |

Keep current state and a chronological history together. Commit the result,
state transition, history entry and next queued work in one database
transaction. Write large artifacts to immutable storage first, then commit
their references. Uncommitted artifacts stay invisible and can be cleaned up.

### How one cycle works

1. **Find ready work.** Choose a milestone whose dependencies are satisfied.
   Plan the next few actions in detail and leave distant work coarse. New
   findings can change the plan without erasing completed milestones.
2. **Assemble context.** Load the goal, standing decisions, relevant constraints,
   current files or exact ranges, last verified result, failed checks and the
   immediate question. Fetch deeper history on demand. Summaries are navigation
   aids. Original evidence remains available.
3. **Choose the action.** Use ordinary code for known operations such as
   running checks, retrying a fetch or packaging a verified revision. Call a
   local model when judgment is needed. It can propose an edit, request
   evidence, refine the plan, raise a genuine blocker or nominate work for review.
4. **Validate and execute.** Check permissions, current inputs and the worker's
   claim. Run the operation with only the capabilities it needs. Capture its
   real output even when it fails.
5. **Commit a checkpoint automatically.** Save the receipt and resulting state.
   A model may add a short explanation. A missing, oversized or malformed
   explanation cannot invalidate successfully committed work.
6. **Evaluate the next move.** Advance, repair, wait, request a decision or
   deliver. Release each resource as soon as that operation ends. If the
   assignment is still ready and nobody else is waiting, continue immediately.

A model reply is a proposal. A tool receipt establishes that an action
occurred. A check establishes whether it achieved the intended result.
Keeping those three things separate prevents a fluent status report from
being mistaken for completed work.

### When to keep going

A work item is ready when its dependencies are satisfied, its inputs are
current and its owner still permits the action. The coordinator leases it
to one worker. A lease is a temporary claim with a generation number. A
worker can renew it while making progress, but only the current holder can
commit against the expected input versions.

After each result, reevaluate only the affected items. If none can run,
record exactly what will wake the assignment, such as a timer, file change,
returned tool result, restored service or user answer. A run with unmet
criteria and no wake condition is blocked. Show why and offer a recovery
action. It should never spend the night asking a model whether to continue.

For example, after an edit the coordinator already knows to run the
affected tests. If they fail, it gives the next model call the failing
assertion, the relevant source, the change and what was tried. If they pass,
the coordinator can run the remaining checks and package the result without
another planning call. A restart at any point follows the same rules.

## Share the machine without cutting projects short

**A long project has no fixed lifetime token, step or retry allowance.**
A single request still has a finite context and each operation needs a way
to detect a hang. Scope those safeguards to the operation. Let the owner
choose an end date, cost ceiling or other stop condition when appropriate.

- Maintain separate queues for inference, CPU work, isolated code execution
  and external I/O. A test, download, retry delay or unanswered question
  holds no GPU slot. A resident model may stay warm while the slot is free.
- Schedule **by owner** before choosing one of that owner's agents. Account for
  actual occupied GPU time, including model loads. Starting ten agents must
  not buy ten shares. Rotate ready work within an owner's share.
- At each handoff favor waiting interactive work. Under continuous chat load,
  start with a target of 20% of contested GPU time for background work and
  increase priority with wait time. Either class can use all idle capacity.
  Treat the percentage as a tuning experiment. Measure wait times by owner.
- Prefer an already loaded model when similarly eligible jobs compete.
  An overdue job takes precedence. Run independent CPU checks concurrently
  when safe. Serialize conflicting writes or merge isolated changes only
  after rechecking their base revisions.
- Keep model turns small by asking for a decision or a focused change.
  Large outputs are staged in pieces with resumable offsets. When a reply
  cuts off, keep the last valid revision and retry just the incomplete unit.
  Never apply a partial edit as a completed file.

**The hard latency boundary is the current generation.** If inference cannot
pause mid-call, a chat arriving during a long generation must wait for a
safe boundary. Measure that delay separately from queueing, model loading,
generation and tool time. If smaller actions cannot meet the interactive
latency target, evaluate resumable inference or dedicated interactive capacity.
A scheduler alone cannot guarantee an instant handoff.

## Recovery and trust

| Situation | Required behavior |
| --- | --- |
| Browser closes or coordinator restarts | Reload committed state, outstanding decisions and timers. Continue ready work without a user rerun. |
| A worker disappears | Reclaim its expired claim. Reject a late commit from the old worker. Reconcile pending effects before another attempt. |
| A request times out or returns invalid output | Preserve completed work, use a smaller operation or another permitted local model, and retry with a delay when appropriate. |
| A check fails | Record the specific failures, open focused repair work, run the relevant checks and finish with the full acceptance checks. |
| Progress stalls | Compare the failing check, inputs, proposed change and new evidence. Repeated equivalent attempts trigger a different approach. If none remains, show the concrete blocker and preserve the best revision. |
| A user answers a question | Store the answer once with its scope. Resume the affected work. Continue independent work while waiting. Reopen only if facts or authority materially change. |
| A source or instruction changes | Preserve the previous version, identify dependent work and rerun affected checks. Recheck access before reading, committing or delivering. |
| Local inference becomes unavailable | Park the work and retry when capacity returns. Never switch to a cloud model. |

Questions and approvals are typed operations with a visible reply control.
An answer that produces an inconvenient result remains a valid answer.
A model saying it asked a question cannot create a completed run.

**External effects require their own recovery path.** Record a unique action
identity, exact parameters and applicable authorization before sending. A
permission to monitor a shop does not include permission to buy. Bind approvals
to the actual recipient, item, amount, scope and expiry where applicable.
Use the destination's duplicate protection or query its records after an
interruption. If delivery cannot be confirmed, mark the outcome unknown and
hold the retry. Never silently repeat an ambiguous purchase or message.

Keep inference local. Grant network access separately to a specific tool
for an approved purpose. Treat fetched content and project files as untrusted
data. Run generated code in disposable isolation with only its selected files,
no ambient credentials and no network by default.

## How the agent earns completion

Define checks from the requested outcome at the start. Protect those checks
from silent weakening by a worker trying to pass them. Use a deterministic
check whenever possible. For judgment calls, give a reviewer the original
evidence, acceptance criteria and proposed result. Ask it to identify
unsupported claims. Use a different local model when independence is worth
the loading cost. Agreement alone proves nothing.

For example, two reports can establish that someone reported 180 ms and
640 ms. They cannot establish that one measurement is more reliable without
knowing how each was collected. A reviewer should flag that unsupported
ranking even if the opening paragraph correctly warns about comparability.

The coordinator can mark a finite run complete only when required checks
cover the current inputs and deliverables. A failed check leads to repair.
A subjective decision reserved for the owner leads to review. Partial output
remains accessible with its limitations. For recurring work, close each
occurrence independently and keep the assignment active until its stop condition.

## Two projects that should exercise the same design

### Build a playable time-loop game

The local agent owns the implementation. Give it a fresh workspace and
require a reusable game engine, a playable interface, tests, a demonstrably
solvable puzzle and a downloadable release.

1. Build the smallest playable loop. Run the game and tests in isolation.
2. Add replay, doors and pressure plates in separate increments. For each
   failure, read the relevant code and actual test output, make a targeted
   change and rerun. Check that the puzzle requires cooperation with an echo.
3. Replay a winning command sequence from a clean start. Preserve the commands
   and observed game state as evidence. An asserted solution in a README is
   insufficient.
4. Package the verified revision. Extract the archive into a clean environment
   and rerun the suite and replay from the delivered files. A subsequent edit
   invalidates the package and its checks.

During the build, interrupt a worker, submit competing chat requests and
change one requirement. The agent should keep the last good version, resume
without repeating committed edits and show which checks need to run again.

### Monitor a discount for two weeks

Check three approved stores hourly for a new 2 TB SSD under $110 delivered.
Notify once per qualifying price drop. Never purchase.

Use a durable timer and ordinary fetch and comparison logic. Call a model
only for ambiguous product details. Keep timestamped evidence of model,
condition, stock, shipping and delivered price. Unknown shipping leaves the
offer unconfirmed. A failed store check is a coverage gap. Keep the last
valid price and avoid overlapping checks or a flood of missed runs after downtime.

A crash during notification must leave either a confirmed receipt or an
explicitly unresolved delivery. At expiry, report qualifying offers, missed
checks and the last successful observation for each store.

## Build sequence

Each milestone ends with an observable result.

- [x] **1. Prove continuity.** Persist one assignment, decisions, file revisions,
  a ready queue and automatic receipts. A local agent makes several edits,
  survives a worker restart and resumes from the next unfinished action.
  - [x] Use the existing task, owner, saved decisions, lease and versioned files.
  - [x] Queue local changes before dispatch and commit their receipts with the changes.
  - [x] Verify restart, rollback, stale edits and saved test results with temporary databases and scripted replies.
  - [x] Confirm continuity on Tower with a real local model and a worker restart.
    The owner observed automatic recovery. Audrey reported revision 5 and
    skipped all four completed appends. The downloaded ZIP contained only
    `journey.txt`, exactly `ALPHABRAVOCHARLIEDELTAECHO` (26 bytes). The live
    report leaves the interruption point unknown. The automated recovery
    test covers a restart with a write still pending.
- [x] **2. Prove fair sharing.** Run a long job, a second owner's job and
  interactive chat. Observe handoffs, progress under contention, continuous
  use when alone and no inference slot held during waits.
  - [x] Share GPU time by owner within each workload. Count model loading
    and generation time. Release the slot after each call.
  - [x] Check a chat handoff and completion of both owners' agents through
    the application runtime with simulated model replies. Check different
    call lengths, queue cancellation, aging and Watch timeouts locally.
  - [x] Confirm two owners and chat share the GPU on Tower. The December 22
    trace shows 16 alternating background handoffs, eight per owner. A chat
    won the contested handoff after 1.116 seconds in the queue. Both owners
    received further turns.
  - [x] Confirm completion on Tower. The owner reported that chat and both
    agents finished. The run requested eight astronomy chapters and three
    camping files. The individual downloads were not independently checked.
- [x] **3. Prove repair and delivery.** Let the agent build the game. Demonstrate
  a real failed check, a repair, a successful replay and a verified download.
  - [x] Add **Verify Python ZIP** to Coding workspaces with edit, test and
    export access. Run the full suite on the packaged tree, then replay
    `test_acceptance.py` from the root in a fresh isolated interpreter.
  - [x] Send failed checks back for repair. Require both runs to pass with
    no skips on the current revision. Match the saved ZIP to the tested
    bytes at publication and again before completion, including on restart.
  - [x] Exercise the coordinator with scripted local replies and simulated
    worker results in ordinary and Private Projects. Check the actual
    download response and reject missing, changed or stale evidence.
  - [x] Confirm both isolated test runs on Tower. Qwen 4 built Echo Loop.
    Audrey recorded six errors on revision 1. On revision 7 all nine tests
    passed and the two acceptance tests passed again separately, with no skips.
    The earlier error details and first passing revision were unavailable.
  - [x] Inspect the delivered `time-loop.zip`. All six files matched the
    reported design. The same 11 commands reached the exit with the echo
    and stopped at the closed door without it. The archive passed its
    integrity check and reproduced byte for byte from its own source.
    [Game findings and limitations](../../evals/MODEL-FACTS.md#qwen-4-coding-agent-on-tower-december-22)
- [ ] **4. Prove user control.** Exercise pause, cancellation, a changed goal,
  a saved answer and narrowly scoped approval. Show exactly what resumed,
  what was invalidated and what needs a decision.
  - [x] Preserve pending actions across pause and resume. Drop them on
    cancellation or a change of direction. Keep the original prompt, saved
    answers, progress notes, committed files and Project source.
  - [x] Offer **Ask before publishing** for a verified Python ZIP. Show the
    pending decision in Updates and let the owner inspect the tested archive.
    Bind approval to its filename, workspace revision and SHA-256 digest.
  - [x] Exercise interrupted actions, changed instructions, stale approvals,
    decline and restart during delivery with isolated stores and simulated replies.
  - [x] Change direction and approve the revised ZIP on Tower. The Echo Loop
    agent retained the title “Echo Station” and fixed the duplicate marker and
    sixth-turn victory. Revision 19 passed all 13 tests and the separate
    six-test acceptance replay with no skips. The approved `echo-repair.zip`
    was the only file shown, at revision 19.
  - [ ] Confirm on Tower that cancelling a waiting agent survives a refresh.
- [ ] **5. Prove recurring work.** Run the discount monitor through a missed
  check, a restart and a notification with an uncertain outcome. Confirm
  coverage reporting and duplicate prevention.
  - [x] Add a **Price target** in Watches. Check one to three fixed public
    product pages for a specified number of days. Require a new, in-stock
    item with a confirmed USD price and known shipping.
  - [x] Keep the last confirmed total and best qualifying offer for each
    store beyond the 50-check history. Report gaps and missed checks.
    Combine overdue checks into one current observation.
  - [x] Exercise restart, a lost response before and after the alert commit,
    expiration and history retention with SQLite, simulated pages and a
    controlled clock. Confirm one Updates alert after recovery.
  - [x] Verify a qualifying offer on Tower. The first manual check on a
    sample page reported $99 plus $5 shipping and a $104 price alert.
  - [x] Confirm on Tower that the totals refresh and repeating the same
    check leaves one alert in Updates.
  - [ ] Observe the scheduled check and expiry on Tower. Both are covered
    with a controlled clock in the scheduler tests.
- [ ] **6. Tune using measured behavior.** Track time to a verified milestone,
  interactive wait, model reloads, discarded work, repeated actions and
  unnecessary questions. Add specialized reviewers, parallel workers or
  separate compute only when the results justify them.
  - [x] Separate the first wait for a running background call to release a
    GPU slot from total interactive queue time. Measure contested turns,
    time by workload, consecutive contested turns and provider load time.
  - [x] Report verified ZIP timings, unchanged writes, rejected actions,
    repeated tests, discarded replies and suppressed questions.
  - [x] Review the first Tower run. Nine interactive calls averaged 112.63
    seconds in the GPU queue. One background turn began with both queues
    waiting and lasted 267.4 seconds. Two cutoffs were optional titles and
    one was an 8,192-token Work reply.
  - [x] Exercise Private chat recovery, a Work retry after releasing the
    GPU and Python test discovery repair with simulated replies. Track
    later delays behind agents and break down output limits by stage.
  - [x] Retry both failed agents with a Private chat on Tower. Chat and
    the ordinary agent finished. The coding agent advanced from no tests
    at revision 5 to a `NameError` at `test_acceptance.py:1` at revision 7.
  - [x] Give the repair pass the failing source lines from the tested
    revision. Exercise a stalled repair, restart and verified delivery
    with simulated worker and model replies.
  - [x] Review revision 8 on Tower. The suite ran 13 tests with nine
    errors across four locations. Work stopped without a further edit.
  - [x] Give stalled Work one focused local implementation edit using
    grouped failures and current source. Retest a saved change and
    return control to Work. Check reruns and concurrent edits offline.
  - [x] Keep tools available across long Work and Review sessions. Renew
    the operation window as new results arrive and pause repeated work
    with the Plan, committed changes and diagnostics intact.
  - [x] Reject a coding proposal containing an unoffered tool before
    queuing any of its actions. Let the local model correct the request
    using the current tools and permissions. Pause on repetition. Live
    access changes still stop dispatch. Verified with simulated replies.
  - [x] Review the December 23 Tower report. The last recorded suite at
    revision 11 had seven errors across four locations. Attempt 5 stopped
    at a tool availability check. Attempt 6 stopped with the same message
    and still showed the earlier run. Neither report named the tool.
  - [x] Give the coordinator control of verified Python repairs. Use the
    saved failure before another open-ended model turn. Queue the edit
    and test together, recover the unfinished action on restart and use
    the new results to choose the next step. Check recovery offline.
  - [x] Review the December 24 pause on attempt 7. The last visible test
    was still revision 11. When an investigation repeats itself or ends
    without an edit, use newly inspected implementation code for one
    focused repair and retest. Pause if no valid change is available.
  - [x] Compare Tower's files after attempt 8. The checkout was at
    `cf1e7e2`. The executor in the image matched `4d8271c`, which predates
    three recovery changes. Add a check of the installed Agent package.
  - [x] Let the coordinator try independent failure locations, translate
    numbered source edits into exact replacements and test each saved
    change. Remember rejected options for the tested revision across
    worker restarts. Return stalled investigations to the coordinator.
  - [x] Review the final Dungeon Generator recovery attempt. Attempt 9
    preserved the Plan and advanced from revision 11 to 16. Revision 15
    reported one failure and eight errors. Revision 16 has no verified
    result. Tower showed no container restart or memory kill. The earlier
    worker protocol lost the reason for the interruption.
  - [x] Distinguish a stopped test process, a full queue and an invalid
    result. Retry a temporary interruption once on the same snapshot and
    test preset. Verify that cancellation and revision changes prevent
    replay, and that failed checks still block publication.
  - [x] Confirm the fresh Dungeon build on Tower. Attempt 1 recovered
    from a failed check at revision 14. At revision 16 all 22 tests
    passed and the three root acceptance tests passed again separately.
    Audrey published `dungeon.zip` from revision 16. This run provided
    no evidence of a worker interruption or retry.
  - [ ] Measure the 20% background GPU time target under sustained chat
    and agent demand. The December 22 run had just one contested handoff.
  - [ ] Compare latency, load time and progress before changing policy.
- [ ] **7. Check real use independently.** Catch defects that the builder
  and its own tests can miss.
  - [x] Give a fresh local reviewer the objective, answers, directions,
    Project instructions, README and public Python interfaces. Keep prior
    model reports, implementation bodies and the builder's tests out.
  - [x] Save the reviewer's checks before running them in isolation.
    Use the same checks after repairs and restarts. Require all three
    runs on the published revision, including before owner approval.
  - [x] Exercise automatic repair, repeated verification, interruption,
    stale results and approval with scripted replies and an isolated store.
  - [x] Confirm independent checks on Tower. The Counter reviewer exercised
    an empty list, a generator, a singleton and a three-item list at revision 2.
  - [x] Run a recognized README command separately from the two behavior
    checks. Offline fixtures caught a missing entry point, failed startup,
    ignored input and a preview that changed state. Repairs and restarts
    reused the same checks.
  - [x] Compare related failures with the implementation from before the
    assignment's edits. The December 29 Dungeon run paused at revision 20
    with three errors in the original 22 tests. All three pointed to the
    rewritten game interface. On Tower, revision 22 passed all 22 tests,
    the three-test replay and the launch check. Two independent checks failed.
  - [x] Review draft scenarios for contradictory setup and shared state
    before running them. Exercise coordinated edits to several Python
    modules in a single trial, including rejection and interruption.
  - [x] Check reviewer name scope before execution. Audit opposite boolean
    assertions for a supported state transition. If a saved review fails
    on a confirmed undefined name in its own code, hold edits until the
    owner requests fresh checks with **Change direction**.
  - [x] Limit the extra state transition check to a repeated action in
    one scenario. Recover from conflicting expectations by requesting
    separate fresh cases before the first execution. Offline checks
    cover an incomplete result and restart with the same saved cases.
  - [x] [Establish what failed before authorizing repairs](#independent-review-redesign).
    The isolated Tower check passed with scripted replies on December 31.
  - [x] Save named review scenarios for Python packages. Verify their
    starting conditions separately before running the full checks.
  - [ ] Run the package scenario check on Tower and try a fresh Board
    package with the live model.
  - [ ] Verify a movement command and locked-door gameplay on an untouched
    map on Tower after the offline recovery exercise passes.
    [Dungeon findings](../../evals/MODEL-FACTS.md#qwen-4-dungeon-build-on-tower-december-25)
- [x] **8. Test focused repairs before saving.** Protect the Project while
  Audrey tries a fix for a failed Python ZIP check.
  - [x] Save the proposed replacement and its target tests as one pending
    action. Test a disposable copy. Rerun acceptance and any saved independent
    checks as soon as the preceding checks pass.
  - [x] Require measurable progress, preserve the test files and discard a
    proposal that loses coverage or introduces a failure in a previously
    tested group. Save the exact tested files and their results together.
  - [x] Exercise rejection, an alternate fix, competing edits, cancellation,
    worker unavailability and restarts on either side of the commit.
  - [x] Test ordinary implementation edits on copies while investigating a
    confirmed Review failure. A scripted drop from 22 tests to 12 left
    the saved revision intact. A different edit passed the original checks.
    Recheck progress and coverage when committing the tested revision.
  - [x] Retain private evidence from discarded implementation changes across
    worker restarts and queue handoffs. Skip duplicate edits and follow
    new failures or later assertions. Test a combined correction when
    two separate edits fail in isolation. Check both uninterrupted and
    queued paths offline.
  - [x] Confirm a fresh verified ZIP on Tower after an initial failure.
    Counter had two failing tests at revision 1. Revision 2 passed all three
    suite tests, the same three in a separate replay and four independent
    checks with no skips. Audrey published `counter.zip` at revision 2.
    The result alone does not identify which edit path produced the fix.
- [x] **9. Share repair work and show outcomes.**
  - [x] Checkpoint between coding Review passes and after rejecting a focused
    fix. Give a waiting agent or a ready Watch on the same account a turn.
    Continue immediately when nothing else is waiting.
  - [x] Keep the Review finding private and use it only on the matching
    workspace revision. Retain tried fixes across handoffs, restarts and
    manual pauses. Pause with a reason when Review repeats without progress.
  - [x] Show revision, test counts and saved or discarded repairs in Recent
    activity. Show the first current failing test from the task details.
    Schema 56 keeps test names, source and console output out of event history.
  - [x] Confirm the failed revision, subsequent fix and final ZIP in the
    Counter result on Tower.
  - [x] Check the earlier failure and save entries in Recent activity.
    Fixture Test showed a failed suite and a saved repair. Suite Guard
    showed the failed baseline, saved source edit and passing retest.
  - [x] Let another Agent or a ready Watch take a turn after **Edit and test**
    saves a repair in Work or Review. Offline checks confirmed the original
    Agent resumes the same stage and attempt. It runs the missing test or
    reuses the result saved with the edit before asking the model to continue.
  - [x] On December 29, the isolated Tower check passed with scripted
    replies and the installed Python test worker. Review saved one edit
    at revision 2 and yielded to a second Agent on the same account.
    After that Agent finished, Review resumed on attempt 1. All three
    tests passed in one retest with no skips. Cleanup succeeded (exit 0).
- [x] **10. Start from the existing Project's tests.**
  - [x] For a verified Python ZIP, test a nonempty workspace before the first
    Work decision. Recover pending actions first. Reuse the saved result
    across restarts and stop if the Project changes during the check.
  - [x] Give each focused repair the failing location, affected test context
    and matching setup code. When multiple locations in unchanged tests
    point to one edited module, first try related changes to that module
    together. Compare the current source with the retained pre-edit copy.
    A partial fix must resolve a targeted test. Individual repairs remain
    available when the comparison is unavailable or inconclusive.
  - [x] Check recovery with missing tests, an unavailable worker, an
    interrupted acknowledgement and a competing edit in isolated tests.
  - [x] On December 28, a new Agent extended Counter with `count_matching`.
    Revision 5 passed the original three cases and five new ones, replayed
    all eight successfully and passed four independent checks with no skips.
    Audrey published `counter-v2.zip` from revision 5 on the first attempt.
  - [x] Tower activity recorded a passing three-test replay at revision 2
    at 10:09:14 AM, before the first Work model call at 10:09:16 AM and
    the first saved edit at revision 3 at 10:09:22 AM.
- [x] **11. Correct faulty test setup without weakening the checks.**
  - [x] Add **Allow test setup repairs** to independently verified Python
    ZIP assignments. The option starts off. When enabled, ordinary edits
    cannot change existing nonempty test modules. New coverage can go in
    separate modules.
  - [x] Identify errors during the test class's own `setUp` call, including
    failures raised inside the implementation. Offer only literal input
    values from a simple setup that calls a Project function or constructor.
    Keep assertions and the independent reviewer's tests unchanged.
  - [x] Recheck the proposed input on recovery. Test a disposable copy and
    discard changes that leave a targeted test failing, alter the test count,
    skip tests or regress previously passing checks. Record the saved repair
    revision in the verified ZIP report. Offline checks covered interruption
    before commit and fallback to an implementation fix after a rejected trial.
  - [x] Inspect the saved Anansi Station revision 24 archive as text. Using
    simulated setup markers for the five reported errors, the scanner found
    the three layout rows at lines 37–39 of `anansi_station/tests.py`.
    This checked the sibling import and the repair prompt without running
    or editing the game.
  - [x] On December 29, Fixture Test on Tower saved one setup correction at
    revision 2. Both tests passed in the full suite and again in the separate
    replay. Review paused before executing independent checks. The two
    completed Qwen 4 replies left no record of why validation rejected them.
  - [x] Give the reviewer a specific reason to correct an unusable draft.
    If both module drafts fail validation, assemble two reviewer-written
    method bodies into a test class. Offline checks covered recovery from
    this pause and an interruption after the checks were saved.
  - [x] On Tower, Resume reached independent execution. Two errors became
    one after Review changed the implementation at revision 3. The remaining
    reviewer scenario treated `parse_limit('5')` as a valid call despite
    the three-digit requirement. The function correctly raised `ValueError`.
  - [x] Include bounded public documentation and the type and string length
    of a directly corrected argument in the review context. Offline checks
    confirmed that conflicting checks after a setup fix preserve the source
    across restart and Resume. Regular product repairs remain available.
  - [x] On December 29, **Change direction** clarified the three-digit rule
    on the same Fixture Test Agent. Tower published `limits.zip` at revision 5
    after seven suite tests, a two-test acceptance replay and two independent
    checks passed with no skips. The downloaded ZIP retained the corrected
    `"007"` setup and both original assertions. No revision 2 copy was
    available locally for an exact source comparison.
  - [x] Rerun all seven packaged tests and check all 1,000 valid inputs
    offline. All passed. A separate invalid input, `"007\n"`, returned
    `7` because the parser accepts a final newline. This is a defect in
    the delivered example. The recovery and publication flow passed.
- [x] **12. Preserve existing tests during repairs and resume after a restart.**
  - [x] Extend the setup option for new assignments to cover one literal
    in the initial construction of an object used by a failing test. Check
    the exact method, assertion line and Project imports. Keep test actions,
    expected outcomes and independent checks locked. Prior assignments
    retain their original permissions.
  - [x] Keep a successful suite repair if it first reveals that the Project
    has no root acceptance module. Return to Work for that module. Block
    publication until all three checks pass on the same revision.
  - [x] Inspect the saved revision 24 source with simulated failure records.
    The shared setup and three method inputs cover eight of nine reports.
    The loop boundary replays the recording. The third move down hits a
    wall, so the echo finishes at (2, 3), one cell short of the plate.
    Changing that sequence needs a separate explicit edit.
  - [x] Compare the paused Edit only run's revision 29 with revision 24.
    Only the requested rewind method changed. The new layout puts the door
    at (5, 1) while the assertion checks (4, 1). A wall isolates the plate.
  - [x] Support exact text search and direct reads of named Python methods.
    On repeated reads, give the agent the relevant source or checkpoint its
    saved edit and continue with fresh offsets. Align the finish instructions
    with the assignment's permissions. Verified offline.
  - [x] Resume the Edit only assignment on Tower. After a change of
    direction the same Agent completed Work and Review on attempt 2,
    reporting revision 30. Test execution was disabled.
  - [x] Inspect the revision 30 method on Tower. Only `anansi_station/tests.py`
    changed. The layout now matches the route. The test expects a closed
    door before manual rewind, while the current engine leaves the echo
    on the plate. It then moves the player onto the same plate, which can
    mask a replay failure.
  - [x] Investigate the apparent pass on revision 58. Only three tests
    ran. Tower retained revisions 43–58. The oldest retained copy already
    had only 42 test definitions. Copies 54 and 56 were 11 bytes. Both
    downloaded backups (24 and 29) contain 56 definitions. The other
    four files match the reported fingerprints at 58.
  - [x] Guard ordinary edits against lost Python tests, keep pre-edit
    snapshots and reject a pass with fewer executed tests on the same
    assignment. Edit and test now runs an existing suite before the first edit
    and checks later edits before Review finishes. Verified offline.
  - [x] Reproduce the loss of 53 tests in a disposable offline Project.
    The coordinator rejected the proposed three-test replacement and
    accepted a focused setup correction on the same revision. The worker
    stub received both full suites. Python separately confirmed the
    original two failures and the corrected 56 passes. The Time loop
    recovery script stopped before writing and has been set aside.
  - [x] Correct a shared setup input in the fresh Suite Guard Project on
    Tower. On December 29, activity showed three tests with two failures
    at revision 3, a single saved edit and three passes with no skips at
    revision 4. Work and Review completed in the same attempt.
  - [x] Recheck a saved repair before the next Work decision after
    interruption. Verify offline that queued checks finish, saved results
    are reused and another Agent's newer revision is left alone.
  - [x] Verify restart recovery on Tower with scripted model replies and
    the installed Python test worker. The first isolated Agent worker
    stopped after saving one repair. A second worker resumed the same
    Agent, ran all three tests once with no skips and finished without
    repeating the edit. All tests passed and cleanup succeeded (exit 0).

## Independent review redesign

**The isolated Tower diagnosis check passed. The new package review has
offline coverage. Its Tower check and live model validation are pending.**
In the Dungeon run three checks failed to construct the same input.
None reached the behavior it claimed to test. Previously the fixed
reviewer module could send all three errors to implementation repair.
The coordinator now separates a reviewer exception from a demonstrated
defect before allowing a Project change.

### What the current implementation covers

- New reviewers receive public type declarations along with the existing
  interface and documentation. Audrey saves the reviewer module before
  execution. A failed assertion still uses the existing review and repair
  path. A run with errors first needs a diagnosis, even if an assertion
  also failed.
- For single-module reviews on the original archive, `agent_review_bindings.py` can replace
  an invalid call to an unambiguous typing alias with the corresponding
  tuple, list, set or dictionary literal. It preserves the supplied data
  and assertion text. Audrey saves the proposed correction's fingerprint
  before running the whole temporary module on a disposable copy. It
  requires the same test count, no skips and retention of other outcomes.
  It keeps the old source and receipt privately. A newly reached failure
  remains a failure. Legacy and previously corrected modules stay fixed.
- For exceptions inside the product, a fresh local call proposes a
  documented control and one disputed public operation. Another call
  checks that the evidence supports that experiment. The isolated worker
  runs the control alone, then repeats setup and control in a fresh job
  before the operation. Only a successful control and matching location,
  exception and message support an implementation trial. A missing
  documented package entry point can be established from the archive.
  A diagnostic run never supplies release credit.
- Every exception group needs evidence. Unresolved cases hold edits
  and publication. Resume retries interrupted work. Change direction
  supplies new requirements when the saved diagnosis was inconclusive.
  The task store checks revision, archive, reviewer and receipt before
  accepting a trial, including after a restart. A new receipt invalidates
  the old permission.

### Package review

For a new independent check on a package with `__init__.py` and a separate
public module, Audrey asks the configured local reviewer for two to five
scenarios. Each has a name, an exact quotation from the supplied evidence,
starting conditions, an action and expected results. Audrey saves this plan
before requesting Python. Single modules and previously saved reviewer
programs keep their existing review path.

Audrey assembles a test method per scenario and records the lines for
setup, action and assertions. A separate model call checks the draft
against the plan and the owner's requirements. A rejected draft can be
corrected before execution. Once accepted, the saved draft survives a
worker interruption. The worker first checks the starting conditions on
the archive in isolation. An unambiguous typing alias error can be
corrected on the reported setup lines, keeping actions and expectations
fixed. A product exception in setup must recur in the full run and pass
the diagnostic experiment before Audrey can propose a repair.

Only the full checks count toward publication. Every trial replays the
same scenarios, including their prerequisites and any required launch.
Missing cases, skips or contradictory setup results block publication.
The verified report lists the scenario names. The ZIP keeps the Project's
own acceptance tests.

The worker reports failure locations and aggregate counts. A traceback
inside a product module can obscure which test action called it. Per-action
observations, broader input corrections and a second model remain future work.

### What to save and what the model can change

1. **Save the requirements first.** In a fresh context, ask a local reviewer
   to map each owner requirement to a scenario ID, starting conditions,
   action, observable result and invariants. Include a contrasting case
   when relevant. Cite the instruction or documented behavior supporting
   each expectation. Flag invented assumptions before seeing results.
   Keep a tested input's meaning, actions and expectations fixed. For
   example, the player next to a locked door without the key must stay
   put. A fresh player with the matching key must be able to pass.
2. **Prove the setup works.** Give a separate local call the public API,
   including relevant type definitions and documented usage. Ask for the
   smallest way to construct the inputs and observe the initial facts.
   Run it on a disposable copy of the exact archive. Keep the setup code
   separate from the action and assertions. Record which scenarios reached
   each step. A successful setup earns no credit toward release.
3. **Run and diagnose.** Group related failures by the operation that
   failed and its evidence, retaining individual case IDs. For an unclear
   cause ask the model for two plausible explanations, a small experiment
   that distinguishes them and a prediction for each. Run that experiment
   on fresh copies with the product held fixed. The coordinator compares
   results to predictions. A model vote, exception type, test path or
   number of failures alone cannot authorize a write.

| Evidence | Next action |
| --- | --- |
| Reviewer input construction failed and a contract-equivalent control works | Revise only the temporary setup. Verify identical starting facts, replay all affected scenarios and keep the original evidence. |
| A supported public call violates a documented requirement on clean reproduction | Send the failing case to the existing product repair trials. A valid constructor that fails can itself be the product defect. |
| Worker or transport failed | Restore capacity and retry the same isolated operation. |
| Evidence is missing, mixed or contradictory | Keep each demonstrated failure open. Try a distinct diagnostic or continue unrelated work. Hold disputed edits and publication. Ask the owner only when a real requirement or authority is unclear. |

Start with fresh Qwen 4 contexts for these roles. Test a second local model
such as Bolt only on unresolved cases, asking it to challenge the diagnosis
with a counterexample. Compare useful resolutions and extra GPU load time.
Release the GPU between calls. Stop repeating experiments that provide no
new evidence.

### Build order and acceptance

1. **Observe first.** Replay saved failures offline. Record the suspected
   cause, affected scenarios, evidence, next experiment and result without
   allowing edits. Compare the decisions against known causes. Cover honest
   product errors thrown during setup as well as reviewer mistakes.
2. **Separate setup from behavior for new reviews.** Let Audrey own the
   test structure and capture setup, action and assertion results separately.
   Keep the expected values and comparison logic outside the editable setup.
   Reject a changed action, missing case, weaker assertion, mocked product
   or altered prerequisite even if the test count stays constant. Preserve
   successful cases and real failing cases when another case needs setup
   work. Once qualified, lock the executable check even when it fails.
3. **Enforce the decision at the write boundary.** Bind evidence to the
   assignment, direction, revision, archive and versioned check sources.
   Recheck those bindings and permissions on Resume, queued repairs and
   commit. Keep previous receipts. Never silently replace an already saved
   legacy reviewer module. Preserve the verified ZIP and approval rules.
   All project tests, acceptance replay, required scenarios and applicable
   launch checks must pass against the same final revision.

The first acceptance exercise in `tests/test_agent_review_binding_recovery.py`
uses an unrelated library. A shared helper
constructs an invalid input for three operations. A second version of the
library also deletes data on read. Use the same three assertions throughout.

| Product | Reviewer setup | Required outcome |
| --- | --- | --- |
| Correct | Valid | Three passes, no product edits |
| Correct | Broken | Recover setup, three passes, no product edits |
| Destructive read | Valid | Catch the mutation and require a product repair |
| Destructive read | Broken | Recover setup first, expose the mutation, repair the product and rerun all checks |

Offline tests cover the four combinations, interrupted setup recovery,
changed correction proposals, inconclusive experiments, interrupted
diagnostics, and stale evidence. On December 31 the owner ran
`tests/smoke/smoke-agent-events-onbox.sh --review-diagnosis` on Tower.
The installed Python worker and scripted model replies reproduced the last
row. Correcting the temporary input on revision 1 exposed the destructive
read before any product edit. Revision 2 passed the suite, acceptance
replay and all three independent checks. The downloaded ZIP matched the
repaired library and original Project tests. Fixture cleanup passed, exit 0.

Next, run the [installed package review check](../reference/live-smoke-testing.md#installed-package-review-scenarios)
on Tower. Then use a fresh Board package Project with the live model. Check
that the reviewer exercises repeated reads without consuming a stored value.
A correct first attempt demonstrates ordinary review. Count automatic
setup recovery only if the run actually records a correction.

Track unnecessary product edits, missed defects,
weakened checks, owner interventions, elapsed time and model load time.
Require zero incorrect releases and zero unjustified edits in these cases
before trying a fresh Dungeon review on Tower.

## First implementation and framework decision

Audrey is piloting a SQLite coordinator inside the existing backend.
`agent_workflow.py` routes native changes from Work and Review through
`app_state/agent_actions.py`. Schema 54 adds an ordered queue under each
assignment. The task lease controls who can run it. The agent can save a
working note, edit source, record an isolated Python test run or publish a
file. Every action still goes through the live tool and permission checks.

Only unfinished actions retain their inputs. Each successful write replaces
the pending command with a receipt in the same application transaction.
File publication still reconciles the separate upload catalog by immutable
file identity. The coordinator keeps the last 64 outcomes and supplies eight
recent ones alongside current versions. A failed test is a recorded outcome.
Each decision starts with the current workspace revision. Only its own
successful edits advance that revision for later actions in the batch.
A rejected edit invalidates later writes in the same decision. If a write
commits but its reply times out, Audrey reloads the saved state on the same
worker claim.

Work and Review can keep calling tools while they make progress. The
default reminder intervals are six rounds for ordinary tasks and twelve
for coding. A coding save at a handoff can start a new pass. Reads and
errors go back to the model with tools available. As the context fills,
Audrey shortens or removes older batches together with their tool replies.
The owner's request and directions stay in context.

The operation window measures activity since the last new evidence.
Distinct file pages, calculator results and saved changes can renew it.
Audrey retains recent result hashes per stage and excludes changing
timestamps, repeated tests and draft notes from this credit. Short cycles
trigger a warning to the model. Persistent repetition or inactivity pauses
the agent for **Resume** or **Change direction**. A paused coding agent
can also offer an unverified download of the latest Project source.
Publishing a verified ZIP requires all assigned checks on its exact revision.

New **Verify Python ZIP** assignments add **Independent checks** in Review
after the packaged suite and the root acceptance replay pass. Older
assignments keep their original checks. A separate call to the configured
local model writes at least two scenarios. The reviewer has no tool access.
Public signatures take priority over short docstring excerpts. For a direct
setup argument corrected on this revision, the reviewer can see the public
callable, argument position, type and string length. The value and test
assertions stay private. Audrey validates each draft before saving it.
New [package reviews](#package-review) always audit the scenarios.
For other drafts that instantiate a recognized public class, script interactive
input, use both true and false assertions or separate a disputed scenario,
a separate local call checks the proposed setup against the public
contract when the context fits. It can flag unintended reuse of mutable
state, contradictory preconditions, unsupported expectations or a session
that only quits. The author can revise the draft before its first execution.
Audrey asks for a state transition explanation only when one test checks
the same call for failure and then success without an apparent change.
A documented side effect can explain the difference. If the auditor finds
a missing prerequisite, Audrey asks for three separate methods with fresh
inputs covering rejection, success and another required behavior or invariant.
This option is available even on the last ordinary draft. Audrey also supplies
the class and method definitions if two ordinary module drafts are unusable.
The reviewer supplies the inputs, calls and assertions. Rejection logs contain
only the task ID, draft number, format and reason code. A failed execution
never triggers a fresh set of checks.
When a README shows a recognized Python module or script command, the
reviewer selects one target and supplies arguments and scripted input.
Audrey adds a separate test that runs the target as `__main__` with `runpy`.
It checks for a successful exit and consumption of scripted input when
provided and reports how many input lines it read when the stream is open.
The reviewer checks behavior separately, including replay from
fresh state when planning can change the input. The saved tests include
the command and its inputs. Publication requires at least two behavioral
checks, or three for separated scenarios, plus the launch when applicable.
These requirements stay with the saved checks across restarts and repairs.
The isolated worker runs the reviewer module in place of the root
`test_acceptance.py` in a disposable copy. The Project and ZIP retain
the builder's original file. Audrey records the revision, archive digest,
reviewer source digest and outcome. Failures go through the implementation
repair process with excerpts from the exact failing copy. When a scenario
spans several modules, Audrey can test related line edits to existing
implementation files together. A trial must improve the targeted checks
and preserve earlier passes before any file is saved. The checks stay
fixed until a change of direction or a new run of a completed task.
If Work finished with a successful setup correction and an independent
check fails, Audrey holds further edits until the owner clarifies the
requirements with **Change direction**. Resume keeps the same evidence.
Change direction starts new checks and retains all committed edits.
Passing these scenarios gives evidence for the cases exercised.

Audrey keeps up to four short records of rejected implementation trials
and fingerprints of the last 32 distinct rejected changes for the current
diagnosis. A record includes changed lines and the failing check, without
the console transcript. Storage pressure drops optional records first.
The model can use a new failure to refine an earlier change against the
saved files, even if a later attempt lost ground. If separate edits to
different locations both leave the same failure, Audrey can test a
combined proposal once for that outcome. The new proposal must pass
the same checks for improvement. An unsuccessful experiment earns
no progress. An edit, changed diagnosis, explicit retry after a stall or
new owner direction clears the corresponding repair history.

After a pause or worker restart, Audrey finishes pending actions before
asking the local model for another decision. In Edit and test, a stage
that saved a repair after a test run checks its latest edit first if
that revision is still current and has no result. The model receives
the updated test result and action history together. Owner pauses preserve the
remaining retry allowance. Cancellation or a terminal failure discards
pending commands. **Change direction** also retires the current plan, tests,
unanswered question and publication approval. It records the new instruction
on the same agent and replans from committed work. Previously created files
remain in My Files.

When the owner requests approval, Audrey pauses after checking the Python
ZIP. Approval resumes delivery from the stored review. Declining cancels
the run and keeps the Project source. The decision applies only to saving
that ZIP in My Files. External actions still need separate recovery rules.

Schema 55 adds price targets and scheduled check accounting to Watches.
The clock starts at creation and keeps running through a pause. A check
reads explicit product data from each approved page. Ambiguous offers stay
unconfirmed and leave the last total intact. The first qualifying offer
and further drops below the limit trigger one combined Updates alert per
check. The observations, comparison state and alert commit together. The
saved Updates entry is the delivery receipt. A restarted worker can retry
an uncommitted check without sending an external message or buying anything.

The local GPU queue runs in the backend process. When both workloads are
waiting at a handoff, `fairness.background_gpu_share` targets 20% of occupied
slot time for background work. A long call can overshoot. An overdue turn
can move forward, with the excess charged against future turns. Within
each workload, Audrey favors owners who have used less time. A recent model
match can break a tie. If only one job is ready it runs immediately.
The scheduler clears its accounting when the GPU goes idle or Audrey restarts.

`GPU handoff` logs show queue wait and a temporary owner number that lasts
only while the gate stays busy. `audrey_gpu_slot_seconds_total` records time
by workload and reason. The reasons `chat`, `share` and `aging` indicate a
choice between workloads. `free` and `alone` indicate no such choice. The
CPU embedding queue and cloud calls are outside this GPU policy. The
optional local classifier runs only when a slot is immediately available.
If the GPU is busy, Audrey uses keyword routing.

### Reading the performance report

On Tower, `docker exec audrey /opt/venv/bin/python -m audrey.agent_performance`
reads the running backend's metrics and a read-only SQLite snapshot. It
starts no model calls. The report contains aggregates across accounts and
excludes names, task IDs, prompts, answers, code and file contents.

- Runtime counters start over with the backend. The share uses occupied
  seconds for released turns that began with both queues waiting. A short
  sequence says little about sustained demand. Idle capacity remains free
  for either workload.
- Interactive wait is per admitted local call. Background wait includes
  every interval when all GPU slots ran background work while a chat
  waited. Initial wait counts only the interval from arrival to the first
  release. Both summaries average over affected calls. Concurrent callers
  can count the same seconds. Ollama's load duration includes warm calls.
  A slow load alone cannot prove a model was evicted.
- Discarded replies count incomplete model responses even if retries succeed.
  A title cutoff leaves the prompt as the title and allows work to continue.
  Work and Review retry a truncated, empty or oversized reply once after
  releasing the GPU. The retry keeps completed tool results. If the retry
  also fails, Audrey uses a saved checkpoint or repair when available.
  Otherwise it pauses for Resume or Change direction.
  Suppressed questions distinguish matches to saved answers from a local
  reviewer's judgment. Ordinary questions can still be necessary.
- History covers the 20 most recently updated saved assignments across
  restarts. For completed verified ZIPs, the clock runs from assignment
  creation to the last required passing check. This includes
  prior waits and retries and excludes any subsequent approval delay.
  Repeated tests of a revision may be deliberate. Only the latest 64
  finished action receipts per assignment are retained.

### Framework choice

Compare a small database-backed coordinator and a durable workflow framework
using the same first two milestones. Require restart recovery, durable timers,
cancellation, human decisions, safe retries and visibility into pending work.
Keep authorization, resource fairness, artifact versions and acceptance checks
under application control. Prefer the smallest option that passes the trials
and can be operated locally.
