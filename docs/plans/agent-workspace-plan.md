# Audrey agent workspace, search, project knowledge and monitoring

**Build closed December 16, 2026.** Saved Agents, Private Agents, exact and
related Search, Project Knowledge, public-page Watches with multiple sources,
and ordinary and Private Project file Watches are implemented. The owner closed
the remaining acceptance checks and optional follow-up work.

The owner selected unified search, saved background tasks, project working
memory and scheduled monitoring. Background tasks mean a visible agentic
architecture: Agents should be a prominent part of Audrey's native UI.
Backups and disaster recovery are outside this plan. Agent restart recovery is
part of the requested background execution capability.

The owner closed the recent interactive acceptance document and requested its
removal on November 13 after confirming the scheduled Watch check at 16:12
America/Denver. Recorded receipts also cover title generation, saved Knowledge
answers and input-change blocks, public-page baseline creation and an unchanged
manual check that stayed paused. The implementation notes below record the
verification available when each slice shipped.
Work questions and the local calculator now pass the owner's live checks. The
saved Work draft retains useful intermediate work when an Agent pauses or asks a
question. Literal search locates passages in explicitly selected files, and Work
and Review can reopen an Agent's saved deliverables.

## Build checklist

- [x] **Saved Agents.** Save Plan, Work, Review, questions, results, files and
  activity. Use local Qwen for Agent model calls.
- [x] **Unified text search.** Search saved messages, file text, Agent results and
  Project Knowledge. Open the matching source.
- [x] **Project Knowledge.** Save a plain-text knowledge field and reuse it in
  Project conversations and new Agents.
- [x] **Public-page Watches.** Schedule checks, reset baselines, inspect before
  and after evidence, and find text in a saved capture. The owner verified a
  scheduled check, an unchanged check and saved-text display.
- [x] **Project file Watches.** Monitor additions and removals of attachments
  in one ordinary Project. Report counts through Watch history and Updates.
  Local API, runtime, migration, UI and browser checks passed.
- [x] **Project file text Watches.** Compare the newest attachment with an exact
  selected filename in one ordinary Project. Keep a comparison fingerprint while
  the baseline attachment remains available. Local comparisons, deletion fences,
  schema replay, UI and desktop/mobile browser checks passed.
- [x] **Private file Watches.** Compare the saved text of an explicitly selected
  filename in a Private Project using local fingerprints. Local runtime,
  migration and browser checks passed. Tower acceptance was dropped after
  feedback on the limited value of tracking manually uploaded revisions.
- [x] **Multiple-source Watches.** Follow up to three public pages on one
  schedule and criterion. Each page has its own baseline, result, and saved
  evidence.
- [x] **Adaptive Agents.** Work can save bounded checkpoints and revise its
  next action as it learns. Resume from the last saved checkpoint after a
  pause, question or worker restart. On November 28, the owner completed the
  Tower Work-question check. On December 1, the Tower rerun used the saved
  $100.00 ceiling from Plan and delivered `purchase-check.md`. The downloaded
  file confirms a $131.00 subtotal and $31.00 overage. The owner confirmed on
  December 9 that Tower worker restart verification was already complete.
- [x] **Private Agents.** Run general tasks against explicitly selected Private
  Project files with verified local processing. Generated files and saved reports
  retain their Private status. Local runtime, file, migration and browser checks
  passed. The owner confirmed the Private Agents Tower smoke test on December 2.
- [x] **New Agent workspace.** Drafts open in the main pane with history in the
  sidebar. Browser checks passed on laptop and phone widths.
- [x] **Related matches in Search.** Opt-in concept matching for recent ordinary
  chats, files, Agent reports and Project Knowledge. Results open the ranked text
  passage. The owner confirmed the Tower Project Knowledge related-match and
  exact-search check on December 2.
- [x] **PDF page navigation.** Open the matching page of a retained PDF with
  embedded text. The owner confirmed the updated Tower Search UI on December 6.
- [x] **Older related matches.** Multiword queries can surface older ordinary
  sources through shared words. Rank the matching passage alongside a sample
  of recent content. The owner confirmed the Tower Search check on December 7.
- [x] **Transcript playback navigation.** An exact saved transcript match can
  open its retained recording at the start of the matching speech segment.
  Local ingest, Search, playback and delayed-audio tests passed. The December 7
  Tower check showed Whisper joined two lines across a long pause and the later
  match opened at 0:00. The worker now splits such segments using word timing.
  The owner confirmed the Tower retest passed. The local fixture was removed.
- [x] **Private Project related matches.** Opt in with a Private Project
  selected. Ranking uses its current Private sources and verified local
  embedders. Local API and UI checks passed. The owner confirmed the Tower
  smoke test passed on December 8.
- [x] **Tower Agent recovery and Chat responsiveness.** The owner confirmed on
  December 9 that both live checks were already complete.
- [x] **Related matches in older indexed files.** Reuse the owner's existing
  ordinary-file embeddings to find passages across the saved file corpus,
  including paraphrases without shared query words.
- [x] **Scanned PDF page navigation.** New OCR results carry physical-page
  ranges. Click a PDF page match once to open the retained scan at that page.
  The owner confirmed the direct-open check on December 10. The local fixture
  was removed.
- [x] **Related matches in older native chats.** Search reuses the existing
  local archive embeddings for ordinary chats with verifiable saved turns.
  Related results link to the current canonical message and passage. Local
  checks passed.
- [x] **Related matches across a Project’s saved knowledge.** Choose Knowledge
  and one Project to rank passages across its full saved textbox. Results open
  at the matching passage in the current note. This works in ordinary and
  Private Projects.
- [x] **Related matches within long Agent reports.** Choose Agents to search
  more of each sampled saved report. The local ranking budget is shared across
  reports. Results open the ranked passage.
- [x] **Related matches in imported chats.** Search uses existing archive
  embeddings when both messages map to the same current owned imported turn.
  Results open the saved chat and its matching message.
- [x] **Related matches across ordinary Projects.** Select Knowledge and All
  Projects to find passages in older saved notes. A background worker builds a
  bounded local vector index. Results open the current saved text.
- [x] **Related matches across saved Agent reports.** Choose Agents or All to
  find relevant passages in older ordinary reports, including standalone reports.
  Search opens the matching passage in the current report.

### Closeout

- **Tower acceptance closed.** The owner closed outstanding checks for related
  Search, including saved Agent reports, the new Agent workspace, Agent and
  Watch header layouts, and Watch coverage for Project attachment changes, saved
  text, Find text and multiple sources. Tower results remain unverified for those
  checks. The controlled Watch alert was skipped on December 9. Local tests cover
  alert delivery.
- **Optional enhancements closed.** Broader checkpoint-age monitoring and
  additional Search enhancements were dropped from the build.

## Implementation notes

The native app has centered Chat, Agents, Projects and text-only Search buttons in the top
bar. Search toggles a right sidebar with its own
query, filters, results and source reader, while preserving the active workspace
and drafts. The panel shares Chat's 17rem (272px) sidebar width. At 1,280 pixels and above Search
is docked beside the workspace; smaller screens use an accessible overlay drawer.
Two small right-pointing chevrons collapse the panel. Collapse retains search
state, aborts hidden reads and revalidates the saved query
on reopening. Source text opens inside the panel with paging and Back to results.
Include related matches adds a bounded set of results after the first page of
literal matches. For multiword searches, up to half the source slots go to the
strongest partial word matches across indexed ordinary sources. Recent sources
fill the rest and can match by concept alone. On ordinary file searches, the
same verified Qwen query vector retrieves candidates across the owner's
existing scoped file index in Qdrant. Search opens a candidate only when its
text has a unique match in the current canonical file. For ordinary chats,
the verified Nomic query vector searches the existing archive. Chat hits must
identify a current native or imported turn and contain an exact passage from
it. Imported turns use the saved message mappings and matching archive timestamps.
Search uses that passage's position in the current message. Older unindexed sources
can still fall outside the sample. A word match in a long source can
prioritize its actual passage. Local ranking uses up to 16 passages per
embedding profile, using Nomic for Chat and Qwen for the other sources.
With Knowledge and one Project selected, overlapping passages cover the
8,000-character saved textbox within the same budget. Multiple legacy notes
share the passage budget and can yield partial results.
Knowledge searches across All Projects and searches for Agent reports also use
a local passage index. All sources searches can use both collections. A background
worker embeds ordinary notes and reports in bounded overlapping batches. Search
reuses the document query vector and checks each hit against the current owned
source and selected filters. Backfill and storage limits can leave some reports
or notes outside the index. Request-time sampling with Agents selected spreads
the 16-passage ranking budget across reports. Passages carry canonical character
offsets. Query embeddings and sampled passages stay in memory for the request.
Exact search covers Private sources and remains available during embedding outages.
Browser searches send the query in the request body. Selecting a Private
Project and opting into related matches ranks only its current Private passages.
The adapter checks the Project and sources after model admission and pin
verification, just before sending text, and checks authority again before
returning results. Searches across all Projects continue to rank ordinary
passages, with Private content available through exact matching.
Exact PDF matches use the physical page of the highlighted term. Related
matches offer the page when their whole passage falls on that page. The page
action verifies the locator against the current original and opens the PDF
preview directly. Files without verified page ranges retain saved-text
navigation. Canonical reads derive embedded-text page ranges directly from the
original. New OCR jobs record physical page spans as they recognize each page;
the backend binds the saved spans to the PDF and saved OCR text. Blank pages keep
their position. Earlier OCR results without span metadata open as saved text.
New media ingest saves speech offsets and worker start times in a bounded
timing sidecar tied to the saved transcript by its digest. The worker keeps
Whisper input aligned to the source timeline, including delayed audio, and
splits merged speech segments at pauses of at least two seconds when aligned
word times account for the full text. Caption tracks already use the source
timeline. Search confirms the locator against
the owned transcript and retained original before opening the paused player.
The time is the start of a speech segment. Earlier transcripts without a timing
sidecar, matches in generated notes and reclaimed originals use saved-text
navigation.
Agents save Plan, Work and Review. Users can create tasks, inspect
saved step results/reports, pause/resume/cancel, rerun the same agent and delete
terminal history. Run again preserves completed checkpoints on unfinished tasks;
completed tasks repeat Work/Review using the saved Plan. The agent ID and
selection stay the same. Lists return compact summaries and load the selected report separately.
Schema 40 tracks worker claims per run. Schema 50 tracks the clarification
allowance per run. Run again renews both allowances on the same Agent. Automatic
retry, restart, pause/resume and answering questions retain the current run's
usage. Lifetime attempt labels, operation/time charges, file limits, Plans and
source pins carry forward. Rebuild the backend and UI to deploy the clarification
reset and display the longer question history.
Review can now reread frozen selected-file ranges and save corrected deliverables
through the native tools. It has no web or personal-file tools. Successful file
publication records the current version per filename; Review corrections replace
that selection while retaining older immutable files under Previous files.
Legacy outputs without attribution remain labelled Saved. A repeated earlier file
identity can become current again; creation time does not determine the winner.
Agents uses a shared fixed sidebar header: New agent first, then the Agents and
Watches navigation row. Chat uses the same layout for New conversation followed
by Active/Archived; its Projects, drafts and search follow below. Projects uses
the same first-row New project button. Shared widths and insets keep the docked
creation buttons and segmented navigation aligned; the [style guide](../reference/style-guide.md)
owns these layout tokens. Agents opens
saved history by default, with status labels, active controls and an expandable
Updates inbox. New agent opens the prompt, Project picker and optional file
selection in the main pane. The sidebar keeps history available. Opening a saved
agent preserves the draft for the next time New agent is opened.
Watches also opens saved history, with New watch revealing its form and Back to
watches retaining the draft. Clicking either tab returns to its history; a
Project's New agent/New watch actions explicitly open the corresponding form. The New and Tasks tabs
are removed. Switching sections preserves drafts and saved workflow selection;
starting an Agent selects it in history. Workflow
and sidebar scroll independently. Small screens keep section switching inside the
controls drawer, closing it when opening a draft or saved work. Terminal
Run again and the red two-click Delete remain at the workflow card's top right.

Browser fixtures at 320, 390 and 1,366 pixels verify the main Agent draft,
retained Project and file selections, mobile focus, the Project shortcut,
submission and Watch navigation. This UI change deploys with `audrey-ui`.

Top-bar hover uses the filled, soft glow of My Files, with distinct keyboard focus
retained. Agent headings/history use a saved
short title, and the unchanged original objective is available in an expandable
Original prompt section. Original prompt and Questions and answers share one compact
row; the top Last activity line is removed while history keeps its timestamps.
Task confirmations and conflict notices appear compactly inside the matching
Agent's header, without a banner pushing the card down. Delayed responses cannot
show their confirmation on another task; Project creation feedback stays separate.
Plan and progress and Recent activity share equal-width, equal-height cards when
the workflow has enough width. Step names, status and saved-result controls share compact rows; both panels
have fixed headings and independent scrolling. Their height is now
`clamp(14rem, 32dvh, 18rem)`, with aligned header dividers. Show more activity /
Show recent only sits beside the Recent activity title, leaving the list more
room; Load older activity remains below the list only when needed. Controls wrap
within narrow panels and preserve keyboard focus and expansion state;
narrow workspaces, including Search-open views, stack them. Result uses a compact
header, restrained report headings and bounded, labeled code blocks. Saved report
text is preserved. The saved Agent's Project is a compact badge beside its status,
with visible changed/unavailable warnings instead of an expanded context dropdown.
The Agent composer offers New project through the existing ordinary Project
dialog. Creating selects the new Project and preserves the objective; it does
not start an Agent. Cancel and failure preserve the previous selection and draft.
Projects now has its own persistent workspace and compact Project directory.
Each directory card shows the canonical chat count and last activity, with Private
labels and full timestamps available accessibly. Counts include archived chats;
deleted/unlinked chats are excluded. Activity includes retained Project, chat,
Knowledge, Agent and Watch/check updates. One owner-scoped batch supplies each
page. Narrow layouts retain a summary for the selected Project below the picker.
Switching preserves mounted Chat/Agent drafts; Project conversations open canonically
in Chat. Agent Project links, Project breadcrumbs and Knowledge Search links open
Projects. One larger left panel switches between Chats, Agents and Watches; only
the selected tab is visible and reads. Separate Knowledge and Files cards sit on
the right, with independently scrolling lists and responsive stacking. Agent and
Watch rows use the shared card styling. Project headers put instructions/the empty hint beside the title, with Edit
and Delete together. New conversation belongs inside its conversations box; Upload
file stays on one line. Edit opens with the current saved name and instructions;
Close/Cancel discard unsaved form changes. Late initial details fill untouched
fields, background updates preserve active edits, and reopening after Save uses
the canonical response. The Knowledge textbox remains a separate draft.

Project knowledge is now one plain editable textbox with explicit Save. The entry
types, pin/approval/source controls, assignment buttons and Agent report proposal
UI have been removed. Existing approved notes appear in full as plain text; Save
consolidates them into one user-authored pinned note through the existing context
pipeline. Previous entries/history remain stored, and unapproved suggestions are
never imported. The 8,000-character editor permits clearing; longer legacy text
is shown without clipping and must be shortened before saving. Optimistic revision
checks preserve drafts on conflicts. Chats and newly started Agents reuse the saved
text within their existing bounded context; editing it fences previously pinned
work. Schema 38 widens revision identities so the document can be edited beyond
100 saves while keeping its latest 100 revisions. The older structured Knowledge
sections below describe retained compatibility behavior, not controls to restore.
Local UI/backend tests, typecheck, lint and the production build pass. Populated
upgrade tests retain saved notes, history, run pins and immutable triggers. Chromium
fixture checks cover independent panel scrolling, narrow Project controls, Project
creation and plain Knowledge save/conflict/clear behavior at desktop/mobile widths.
These supplement the owner-operated checks, without proving live model behavior.
Knowledge cards now grow for conflict/error controls, then return to compact
height on resolution. The latest saved-text preview remains bounded and scrollable;
both resolution choices and Save stay inside the card at laptop/mobile widths.
The November 5 owner receipt now confirms both supplied chat/Agent answers reused
the expected Fern Circle label, launch date, supply estimate, row count and review
label; the Agent completed Plan/Work/Review. The owner also confirms conflict
handling works and supplied correct empty-knowledge/unselected-file refusals.
The clipping correction needs an owner layout recheck; other live checks remain
unconfirmed. Its optional Title failed independently;
the raw cause is unverified, and no model/timeout change is inferred.

Application schema 26 introduced owner-bound tasks and operation reservations with
leases, fenced writes and cumulative limits. The lifecycle worker reuses committed
steps after interruption; uncommitted model/read work can repeat within the saved
allowance. Every provider/tool dispatch revalidates live task/account/model access.
Ordinary Agents offer web search/fetch when needed. Agents can create downloadable
files and use explicitly selected Project files as bounded local inputs. Work and
Review can read more pages of the same selected versions.
Automatic personal-memory recall and other write
tools remain pending. Every model step uses only verified local
`qwen4:latest`. The worker verifies
installed local weights before generation and pins their digest within each step;
missing or changed metadata stops execution. Public web tools still fetch source
material. Model calls share existing admission and generation limits. Account
purge removes the new task data and receipts.
Schema 28 adds persistent agent titles. One bounded local Qwen title call runs
before the first incomplete step, using the same verified client, model admission,
lease and cumulative operation allowance. A failed title leaves a short fallback
and does not block task execution. Rerun keeps a generated title; untitled legacy agents
receive a generation attempt on their next explicitly started run. The title call
has a 64-token allowance and thinking disabled. After the owner confirmed a
November 13 title `TimeoutError`, `agent_tasks.title_timeout_seconds` replaces the
hardcoded ten-second deadline with a configurable 60-second default (greater than
zero, at most 120 seconds). The timer starts after admission and covers
verification and generation. The HTTP request uses that configured timeout too.
A shorter parent budget still takes precedence. Timeout keeps the fallback
and any reserved charge, releases admission and allows useful work to proceed when parent
budgets remain. Local timeout/success/revocation checks pass; the owner confirmed the real local-model
title recheck passed on November 13. It uses no cloud fallback and does not alter the
objective or saved Plan.

Model failures identify the actual stage and distinguish output limits from empty
report text. Per-call logs retain only stop/usage counts and text lengths;
report and reasoning bodies are excluded. Truncated tool calls stop before dispatch.
Work and Review allow up to 8,192 generated tokens per call, including model
reasoning. Plan has a separate 2,048-token cap, bounded by the overall call limit.
This raises the original 2,048-token report allowance after a reported Research
output-limit failure; live acceptance of the larger allowance remains pending.
After the owner encountered the Plan limit during interactive file-input testing,
Plan now explicitly disables thinking and asks for at most six short steps and
200 words. Work and Review keep their previous reasoning policy. Length stops
still fail without saving a partial Plan. Local request-policy/executor checks
pass; rerunning the same failed Agent with its frozen inputs remains the real
model acceptance check.
The planner now also receives an authoritative description of Work's selected-file
paging capability only when its validated frozen selections support it. Omitted
appendix text is a planned Work lookup rather than missing user input. Essential
user choices can still ask questions; Plan itself gets no tools and all execution
budgets remain unchanged. Existing waiting tasks can answer with a directive to
read the selected appendix, or Cancel/Run again on that same Agent; neither path
replaces the selected versions. Local fixture recovery passes; real Qwen behavior
still needs the owner-operated file case.

Plan also receives a compact, server-derived list of Work and Review tools from
the same selection function used to execute those stages. It distinguishes
planning from later execution and tells the model that Audrey supplies argument
schemas during execution. It must not ask the user to confirm application tool
names, availability or syntax merely because Plan has no callable tools. Missing
storage, unavailable public tools and absent explicit file selections remain
absent from the corresponding stage list; the list grants no new authority.
This corrects the owner's saved-output test in which Plan asked whether
`read_output_file`, `calculate` and `create_file` would exist later. Genuine missing
user decisions can still ask questions. Local request/dispatch regressions use
scripted replies; a fresh real-model Plan without that question remains pending.
Only `audrey` needs rebuilding for this guidance change; no UI, schema or budget
change is required.

Agent response snapshots refresh ordinary progress committed by the worker between
an awaited route operation and its HTTP reply. They serialize final owner/body
checks and preserve compact summary responses. Successful writes are not replayed;
original optimistic-write checks, deletion/account fences and changed input metadata
remain strict. The UI also discards catalog/detail errors from reads invalidated
by a newer start/delete operation; genuine current failures still appear.

Agents use a fixed three-stage workflow and the existing bounded ReAct loop.

The first unified Search slice searches native completed/incomplete user and
assistant message bodies, saved agent reports and locally readable file text.
Supported file sources include documents, generated output text, cached image OCR,
media transcripts, generated visual notes and summaries. Existing retained text
works when original bytes are missing; Search labels that state explicitly.
Private files use their saved local text without model or remote processing.

Search has source, Project, chat archive and inclusive UTC update-date filters.
Results contain canonical IDs/revisions, plain-text snippets and Unicode character
highlights. Opening a match reads a fresh bounded text window from the canonical
message, report or file artifact; it does not infer PDF pages or media timestamps.
The viewer pages through that source and rejects deleted or changed revisions.

A dedicated local SQLite FTS5 projection uses bounded owner-scoped backfill and
periodic reconciliation. Unchanged sources avoid index rewrites; ownership,
deletion, Project membership and source/stat pins are checked after awaited reads
and immediately before returning text. Account purge clears projected text, and
pagination is bound to owner, query, filters and index generation. Search uses no
models, embeddings, sidecar history/memory or cloud calls. Unsupported/oversized
sources and incomplete backfill produce an explicit partial-results state.
Coverage notices now count genuine unreadable/oversized sources within the selected
filters, exclude unfinished/failed uploads, and avoid duplicate generic warnings.
Indexing has its own status; multiple coverage details can be expanded.
Current bounds include 256 query characters/12 literal terms, 500,000 characters
per source, 5,000 sources/10 million source characters per owner, and the first
200 matching source candidates per query. File input/expanded parsing is bounded
to 8 MiB; existing cached text can cover larger originals. Approved Project notes
are searchable, with source-review labels when references become stale. Canonical
source previews link into their owned
conversation, file, agent or Project workspace, as described below.
Local tests and mocked responsive browser checks verify mechanics;
real deployed file/content acceptance remains manual.
The Search sidebar's affected tests, production build and mocked browser checks at
1,440, 1,100, 768, 390 and 320 pixels pass, including focus, independent scrolling,
source revisions and retained drafts. The Search layout alone needs only the UI rebuild.

Project Knowledge now stores user-authored Facts, Decisions, Questions and Actions
in application schema 27, with immutable revisions, pinning, open/completed/resolved
states and optimistic concurrency. Project home supports editing, history, explicit
approval/rejection and deletion. A completed Agent report can open a proposal editor:
the user writes a statement or explicitly generates local-model suggestions, then
chooses the statement and Project; saving creates a pending report-linked proposal.
Neither generation nor saving approves a proposal automatically. Replacement
approval checks the original revision and supersedes it atomically. Approval records
what the user accepts, rather than independent verification.

Native Project conversations select bounded approved notes (at most 12 entries and
1,000 content tokens within the existing 3,000-token Project source allowance), with
pinned/relevant/open-work priority. Notes are quoted data below platform guidance;
pending, rejected, superseded and stale-source entries cannot ground a new run.
Each native run saves only its selected entry IDs/revisions; generation rechecks the
frozen knowledge/source proofs and fails if they change. Private Project chat and
Private Agents use verified local processing. Agents pin explicitly selected
files that match their Project's privacy boundary.

Source references contain canonical IDs/revisions only, with Project-scoped source
previews and local ownership/deletion/detachment checks. Explicit user notes and
report-linked user proposals retain their bodies with a source-review notice when
references disappear, while automatic grounding excludes them. Automatically extracted
source-derived notes, public-source snapshot references and automatic agent proposals
are later work. The source-reference editor is described below. Entry/Project deletion and account
purge erase the new rows/history/manifests and invalidate/remove search copies.
Limits are 200 entries per Project, 8,000 characters per entry, eight references and
100 revisions per entry. Context selection, source browsing and approval use no
models; the explicit report helper is described below. There are no global-memory writes or cloud
summaries. Local tests and mocked browser flows pass; real-model reuse
and deployed acceptance remain manual.

Public-page Watches use the Watches sidebar tab inside Agents; activity is in
Agents → Updates. Creating a
watch explicitly saves one public HTTP(S) URL, a criterion and a previewed interval,
daily or weekly schedule in an IANA timezone. Query parameters, URL credentials,
fragments, nonstandard ports and local destinations are excluded. Saving schedules
the first future check; Run now is separate and can check a paused watch without
resuming its schedule. A fresh deployment has no watch definitions and starts no page checks.

Schema 29 stores watch definitions, immutable run inputs/source snapshots, baselines,
operation receipts and in-app notices. The scheduler coalesces missed occurrences,
runs repeated DST times once and moves nonexistent wall clocks to the first valid
minute. Leases, revision fences, cumulative allowances and capped retry/backoff cover
restarts; agents and watches share the one-active-task-per-owner boundary.
Pause/edit/delete revoke earlier work. Owner purge removes all new derivatives.

The guarded fetcher authorizes every network hop and rejects incomplete/oversized
responses. Versioned deterministic extraction establishes the first baseline and
skips model calls for unchanged text. Changed text has exact Unicode-offset evidence
and a separate bounded significance assessment by verified local Qwen, without tools
or cloud fallback. Failed fetches, extraction, comparison or model assessment retain
the last valid baseline. The current bounds are 256 KiB downloaded, 64,000 UTF-8 bytes
of normalized text, and 16,000 bytes of complete changed-span evidence; larger work
fails visibly rather than silently truncating a comparison. Compatible criterion and
cadence edits retain the baseline; URL/redirect identity or extraction changes rebaseline.
History exposes each run's saved URL, criterion and schedule separately from the
current definition. Significant changes and persistent failures create deduplicated in-app Activity
notices linked to the exact saved check. Unchanged checks remain in history. There
are no external notifications.
Affected hermetic checks and mocked desktop/phone browser flows pass; real public
page changes, scheduled runtime and model-judgment acceptance remain manual.

Check history offers **Reset baseline**. Confirming queues one manual fetch of
the saved page. A successful run replaces the comparison baseline without a diff,
local model call or change notice. A failed or cancelled reset keeps the previous
baseline. The Watch retains its schedule and check history, and a paused Watch
stays paused. A queued or running check must finish before a reset can be queued.
Each reset is recorded in the run's existing saved definition, with no schema
migration.

Changed checks expose **Page changes** with the saved **Before** and **After**
excerpts. Highlights enclose the changed passage, with surrounding text available
for context. The history distinguishes **Relevant change** from **Other page
change** using the saved model judgment. Older saved comparisons remain readable
as plain text.

**Saved page text** opens the normalized text retained for the selected
completed check, including baseline and unchanged checks. Audrey reads it in
pages from that check's immutable snapshot and verifies the owner, check and
snapshot against current retention before returning it. Opening the viewer
uses the saved text without checking the live page or calling a model.

**Find text** searches the selected check's full saved capture for a literal
phrase, ignoring case. It returns bounded character ranges from the same
retained snapshot. The viewer jumps to the page containing the selected match
and highlights it, with controls to move between matches. This read uses the
same owner and retention checks as snapshot paging.

**Project files** is a Watch source for one ordinary Project. Each check reads
its attachment membership and saves the comparison in one transaction. History
reports the attachment count and any additions or removals. A changed inventory
creates one Update linked to that check. The schedule, Pause, Run now and Reset
baseline use the existing Watch workflow. Snapshots contain hashes of attachment
identities. The check uses application records without opening files or calling a
model. Schema 46 adds the source type and preserves existing public-page Watches.

**Project file text** follows one exact filename among attachments in an ordinary
Project. Select a ready TXT, Markdown, CSV, TSV or JSON file when creating the
Watch. Checks read up to 64,000 bytes of complete UTF-8 text from the newest
exact-name attachment. The comparison ignores a UTF-8 byte-order mark and line
ending differences. When the prior baseline attachment is still available, a
different fingerprint produces **File text changed** and one linked Update.
Detaching the baseline attachment clears its fingerprint. A successful check
then establishes a fresh baseline. Incomplete checks retain the last valid
baseline. Check history stores status and a short report. Schema 47 keeps the
current fingerprint linked to the attachment and applies at backend startup.

Schema 48 adds **Private Project file text Watches**. Open Watches from a
Private Project or choose a Private Project under **Project file text**.
Creation requires an exact selected filename and Private access. Checks read
the newest matching, ready Private attachment from Audrey's local storage.
The immutable Watch and check inputs bind the Private Project and filename.
The scheduler rechecks Private access, ownership, attachment membership and
source identity before updating the fingerprint. Only the current live
attachment's fingerprint and status history persist. Updates use a generic
Private label and open the exact owned check. The comparison needs no model,
network request or copied file text. Deletion or detachment clears dependent
fingerprints.

Schema 49 allows up to three public pages per Watch with a shared schedule and
criterion. Each occurrence freezes the ordered URLs and baseline references.
Successful pages publish their own comparisons and saved text. A failed page
keeps its prior baseline, and the check shows partial coverage when other pages
finish. Adding or removing URLs preserves the baselines for retained URLs.
Relevant changes raise one Update for the check. The check opens the first
relevant page by default, and Find text uses the selected page's saved capture.

Schema 30 unifies agent completion/failure notices and existing watch alerts in
Agents' Activity inbox. Terminal agent state and its deduplicated notice commit
together; retries, pauses and cancellations remain silent. Notices contain a
bounded display title and fixed status text, without copying reports or provider
errors. Agent targets bind the task ID and current terminal revision; watch targets
bind the owned watch and exact retained run. Resolving an item validates its target
before marking it read and opening the existing task/check, preserving drafts.
Run again removes the previous agent notice atomically because it replaces the saved
report; this adds no report history or backfill for already terminal tasks.

The inbox lists up to 50 current items, unread first, with a full count across both
origins. Older unread items surface as newer ones are read. Badge polling fetches
counts only; hidden reads abort and polling/read acknowledgments are fenced against
stale UI updates. Owner, target, revision and deletion checks also run after awaited
reads. Task/account deletion cascades notices; existing watch retention and legacy
watch-only notification routes remain intact. This slice adds no model calls or
external delivery. Affected storage/API/UI tests, lint, production build and mocked
desktop/phone browser flows pass; deployed acceptance remains manual. Rebuild both
backend and UI for this slice; the backend applies schema 30 automatically.

Schema 31 introduced durable planning questions. The same verified local planning call
can return one bounded question when an essential detail cannot reasonably be
inferred. A complete, validated request saves the question, releases the lease and
compute, and exposes Waiting for input plus a deduplicated Activity notice.
Further execution waits for an answer. The stored task remains paused internally;
the public waiting state comes from its pending question, avoiding a task-table
rewrite. Waiting time does not consume active execution allowance.

Clarification is for missing information that materially affects correct
completion. Agents follow a style supplied in the prompt and otherwise choose
a suitable tone, wording and presentation without asking routine preference
questions. Plan does not schedule those questions for Work. An explicit user
request to ask a question still applies; the tone questions in the interactive
checks below deliberately exercise that exception, rather than normal behavior.
For a normal live check, start a fresh Agent with “Write a short welcome message
for a new community member. Do not browse.” It should finish without asking for
a tone choice. The November 17 owner receipt confirms a completed welcome message
without a question, passing this normal default-choice check. The explicit
question/restart checks remain separate.

The owner answers inside the existing agent card. The answer transaction checks
question identity, current task revision, owner access, remaining cumulative limits
and queue capacity before queuing that same task. Dispatch revalidates model/tool
authority. Questions and answers survive restart, are supplied to subsequent steps,
and remain visible as saved history. Summary polls omit their bodies while retaining
the waiting state; the selected task loads them separately. Drafts survive tab/task
changes, and a changed revision requires review before using a retained draft.
Activity opens the exact waiting task and cannot reopen an answered/cancelled request.

Schema 41 extends the same flow to Work when execution reveals a required user
choice. Work first uses available source reads for facts it can retrieve, then
can return a complete standalone `{"input_request":"question"}` final response.
Ordinary JSON deliverables remain ordinary output. Recognized root question
candidates with invalid fields, duplicates, trailing content or truncation stop
before question creation or stage completion. Review cannot request input.
The selected stage stays unfinished while the task waits; answering starts that
same stage again with the saved Plan, answers and frozen source versions. There
is no persisted within-stage model/tool transcript. Earlier immutable file
publications and activity remain; repeated identical files use existing receipts.
The question's stage is saved and shown in pending help, answer notices and
Questions / answers history. The schema upgrade preserves existing Plan questions,
answers, revisions, read/dismissal state and ownership constraints.
Local executor, store/runtime/API, migration and UI regressions pass, including
selected-file read → Work question → restart → answer → owned download, with the
original Plan and source pins retained. Type checking, lint and the production UI
build pass. Scripted local replies verify this integration; the new Work-question
flow still needs the real-model/browser check below.

Plan and Work share at most three questions per run, with up to 2,000 UTF-8 bytes
per question and 8,000 per answer. Pending questions require an answer or Cancel.
Run again renews the question allowance, retains answered history, and dismisses
any cancelled run's unanswered question. Schema 50 preserves existing questions
and usage during upgrade. Task/account deletion erases these records. Strict
output/answer validation, idempotent queued-answer retries,
post-await ownership/deletion/revision fences and plain-text rendering cover stale or
invalid requests. After an answer is saved, the same local model checks whether a
proposed follow-up needs to interrupt the task. For an unnecessary question, the
Agent gets one pass to continue using the saved answers. Rebuild backend and UI.
Schema upgrades apply automatically.

#### Work-question interactive check

On Tower, sync the slice and rebuild `audrey` and `audrey-ui` from
`/mnt/user/appdata/audrey_ai_2.0` with
`docker compose up -d --build audrey audrey-ui`. No configuration edit or upload
is needed. In the real browser, start a fresh Agent without a Project using:

> Prepare a short welcome message. For Plan, describe the steps without asking
> questions. During Work, first ask whether the tone should be formal or casual
> and wait for my answer. Then write the message using that tone. Do not browse
> or create files.

Pass: Plan completes once, Work exposes Waiting for input with the saved Plan
retained, and Review has not started. Reload and reopen the same task; the Work
question must remain. Answer `Casual`. The same Agent resumes Work and completes
a casual welcome message without a new Plan or task. Questions / answers labels
it a Work question and retains the answer. Model activity uses only the local
model. If Plan asks instead, the deferred Work path has not been exercised.
The November 16 owner receipt passes the live Work-question continuation:
Work attempt 2 stopped for an answer, the header confirmed it would continue
working, and attempt 3 completed Work and Review without another Plan call.
The saved Plan stayed completed, and the final Result was the casual welcome
message itself. Browser-reload persistence was not separately reported; local
restart/persistence checks supplement the live continuation evidence.

Plan defers execution-only choices when a useful outline can already be formed.
Model context identifies the current stage and recorded question-stage metadata;
absent provenance is not inferred. Review uses observed stages and returns the
deliverable directly. Earlier planning-question and parser failures led to these
corrections; the rejected Plan response was not retained, so its exact shape is
unknown. The parser preserves ordinary Plan JSON/text and recognizes the root
question protocol. It also recovers an unindented reserved question paragraph
after an introduction and blank line. That paragraph is control data, not a place
for unfenced protocol examples; examples should be quoted, indented or fenced.
Root-key detection decodes escaped keys and skips nested or quoted examples.
The recovery scanner excludes code fences and unfinished structured data, and
does not extract inline JSON. Conflicting objects or trailing text fail existing
validation rather than silently choosing a question. It does not infer intent
from prose or manufacture questions from a plain-language report.
Only valid complete envelopes create questions. Rejection logs use fixed reason
codes without model bodies or unknown JSON field names. Parser/privacy and full
executor regressions pass. Run again reuses saved answers, so a future check of
a new missing-choice question requires a fresh task or a genuinely unanswered
choice within its existing scope.

### Local Agent calculations

Work and Review can use the existing bounded `calculate` implementation directly
in the backend. It supports decimal arithmetic, percentages, common unit
conversions and linear/quadratic equations. Plan remains tool-free. There is no
model-written Python execution, file or network access in this capability.
The calculator checks the expression it receives; it does not establish that
the model selected the correct source numbers or interpreted the task correctly.

A fresh native tool spec and task-scoped binding prevent Agent calls from falling
back to a discovered HTTP calculator or switching to Private handling after a
processing-mode change. Ordinary chat and Private calculator paths
retain their existing behavior. Each Agent invocation uses the existing
operation/round/time limits and validates the live owner, exact Work/Review
stage, lease, sources and local-model authority. Inherited callbacks expire when
the attempt ends. Calculator failures remain tool failures, not invented values.
The arithmetic engine's existing expression, syntax-node, precision, magnitude
and exponent limits remain unchanged.

Schema 42 preserves the event table and permits Calculate metadata during Work
and Review only. Recent activity shows the actual status, stage and duration;
arguments and tool replies remain transient, with no expressions or results added
to activity history. A generated report or explicitly requested file can include
the calculations as ordinary task output.

Local integration checks exercise real calculations during Work and Review, an
owned Markdown download with the 260.30 total and 212.05 remainder, division by
zero as a failed tool call, operation exhaustion and source/model/lease changes.
Native binding, executor, shared chat/Private dispatch, metadata/migration and
frontend checks pass, including preserved source-change diagnostics. Type
checking, lint and the UI production build pass. Model replies are scripted in
these regressions; live arithmetic/file/activity evidence is recorded below.

#### Calculator interactive check

On Tower, sync the slice and rebuild `audrey` and `audrey-ui` from
`/mnt/user/appdata/audrey_ai_2.0` with
`docker compose up -d --build audrey audrey-ui`. Schema 42 applies automatically;
no configuration change or upload is needed. Start a new Agent without a Project
or input files with:

> Use the local calculator to total these purchases: 8 at 12.50, 6 at 3.25,
> 4 at 7.75, 2 at 18.40, 5 at 9.60 and 4 at 6.25. Calculate the amount remaining
> from 472.35. Also try 1/0 and report its error honestly. Save calculator-check.md
> with the total, remaining amount and division-by-zero outcome. During Review,
> use the calculator to check both valid figures again. Do not browse.

Pass: the downloaded file and final Result show USD 260.30 total and USD 212.05
remaining. Division by zero is reported as undefined/an error, never zero or a
fabricated successful value. Recent activity has completed Calculate entries in
Work and Review, plus an expected failed Calculate entry for the requested 1/0.
Check older activity through Show more if needed. Reopen the Agent and download
the same saved file again. Isolated integration checks are supplemental evidence.

The November 16 owner-provided reports match all six line-item products, the
260.30 total and 212.05 remainder. They report the expected `invalid_calculation`
error for 1/0 with no numeric value, and link the same calculator-check.md output.
The arithmetic/error portion passes. The actual 1,234-byte downloaded
`/home/bart/Downloads/calculator-check.md` was then inspected directly; all six
line-item products, total, remainder and nonnumeric 1/0 error match the test.
The owner then supplied actual activity for attempt 1 at 14:28 America/Denver:
ten completed Work calculations, two completed Review calculations, one failed
Work calculation consistent with the requested 1/0 test, and successful file
creation. The live arithmetic/error/file/activity check passes. The receipt is
separate from the model's independent-check claims. A second download after
reopening and live conversion/equation cases were not separately reported;
restart/persistence and conversion/equation coverage remain local-test evidence.

### Saved Work progress

Work can call the native `save_progress` tool to replace one concise working
draft, up to 4,000 UTF-8 bytes. The server supplies its timestamp. Saving does
not complete Work. The latest note appears in a compact Saved progress disclosure
within the Work row, including while the Agent waits for an answer. It is generated
working data, separate from Project knowledge, source evidence and the final result.

The note survives questions, pause, restart and rerunning unfinished work. Running
a completed task again clears it while retaining the Plan. Work receives the note
on continuation only after the saved input and Project context pass their current
checks; current instructions and answers take precedence. Old tool transcripts
are not restored. A note cannot verify a fresh source read or calculation.

Every save uses existing operation, time, owner, source, lease and verified local
model checks. The final publication check runs inside the storage transaction,
including retries of an identical note. Identical text retains its original
timestamp; changed text replaces the note and advances the task revision. Native
bindings expire with the attempt, without an HTTP or Private fallback. Plan and
Review cannot save progress. Schema 43 preserves existing events and permits
metadata-only Save progress activity during Work.

Task summaries, Search and Project knowledge exclude the draft. It has the same
owner-readable retention as saved Plan/work output; changed sources block further
execution rather than turning the note into another source reader. Task/account
deletion removes it with the task. This does not add general memory or arbitrary
within-stage execution replay.

Local checks pass for persistence, questions/answers, restart, reruns, atomic
publication fences, bounded notes, metadata-only events and schema-42 upgrade
rollback. A real runtime/dispatcher regression saves a generated label, waits,
reopens storage, resumes Work with the note and server timestamp, and creates an
owned downloadable invitation without restoring the old tool transcript or
rerunning Plan. Model replies in that regression are scripted. Canonical-source
checks exclude the draft from Search and report-backed Knowledge. The full
existing executor suite, calculator/Private dispatch regressions, frontend tests,
type checking, changed-file lint and production build pass. Browser fixtures at
320, 390 and 1,366 pixels retain compact independently scrolling panels without
horizontal overflow. These checks supplement the owner-operated test below.

The November 17 live attempt saved `Event label: Autumn Social`, with two
completed Save progress calls, but failed the question handoff. Work prefaced its
valid final `input_request` object with an introduction and bold tone question.
The root-only parser treated that reply as completed Work; Review ran and the
task finished with a request to reply but no saved question or answer form. Draft
saving is observed; live continuation and restart acceptance remain unproven.
The parser correction above accepts that reserved standalone paragraph and the
Work prompt reinforces returning only the envelope after saving progress. Local
regressions reproduce the actual reply, ensure Review does not run while waiting,
reopen storage, answer through the native API and download an invitation using
the saved values. They also reject malformed questions without completing Work.
Model replies are scripted. This correction needs only a backend rebuild and no
migration. An already-completed task cannot gain a question by refreshing: Run
again keeps its Plan but creates a new Work draft/timestamp, as designed.

#### Saved-progress interactive check

On Tower, sync and rebuild `audrey` and `audrey-ui` from
`/mnt/user/appdata/audrey_ai_2.0` using
`docker compose up -d --build audrey audrey-ui`. Schema 43 applies automatically;
no configuration change or upload is needed. In the browser, start a fresh Agent
without a Project or input files:

> Prepare a short event invitation. Plan only the steps. During Work, invent a
> short event label and save it in your progress. Then ask whether the tone should
> be formal or casual without revealing the label in the question. Wait for my
> answer. After I answer, reuse the exact saved label and the server's saved-progress
> timestamp in invitation.md, and use my chosen tone. Do not overwrite the saved
> progress after my answer. Do not browse.

Before answering, check that Plan is completed, Work is waiting, Saved progress
contains the generated label and timestamp, and Recent activity has a completed
Save progress entry in Work. Record those two values; hovering the displayed
time shows the exact server timestamp. While it waits, run on Tower from the same
checkout:

```bash
docker compose restart audrey
```

Reload and reopen the same Agent. The note and question must remain. Answer
`Casual`, then open the downloaded invitation.md. It must reuse the exact saved
label and timestamp, use a casual tone and belong to the same Agent with the same
completed Plan. A question asked by Plan does not exercise this Work path. Live
local-model and actual service-restart acceptance remain pending until the owner
performs this check; storage-reopen regressions are separate evidence.

### Searching selected-file text

Work and Review can call native `search_selected_file` to locate literal text in
the same frozen file versions available to `read_selected_file`. Plan remains
tool-free and is told about the later capability. Selecting a Project alone does
not grant file access; only explicitly selected ordinary files qualify.

Arguments are a selected `file_id`, a nonblank literal query up to 160 Unicode
characters/640 UTF-8 bytes, an optional zero-based character offset, a match limit
from one to five (default three), and a boolean `case_sensitive` (default false).
Queries are escaped as literals, with original-string offsets preserved during
case-insensitive matching. No paths, URLs, regex syntax or alternative owners are
accepted. Each result includes bounded source excerpts with exact match/excerpt
ranges and a truthful continuation cursor. The complete JSON fits the existing
5,000-character page budget, including escaped content.

Search can locate later passages without sequentially reading every page. It does
not establish whole-file inspection, and no literal match does not prove that a
fact is absent under other wording. The Agent can inspect more context through
the existing reader, then save the assigned deliverable normally.

The same live owner/model/task/source checks run before and after local work;
changed, removed or detached inputs and expired bindings stop access. Execution
uses existing operation/time limits and verified local Qwen only, with no HTTP,
Private or ordinary-chat fallback. No durable query/snippet cache is added.
Schema 44 preserves prior activity and permits metadata-only Search selected file
events during Work/Review. The client accepts those labels without retaining
injected query or snippet fields. Source manifests, rerun and restart behavior
remain the existing frozen-input contract.

Local service, dispatcher, executor, migration, route and UI checks pass.
Rebuild `audrey` and `audrey-ui`; schema 44 applies automatically. Real local-model
and deployed browser acceptance remain pending until that check is performed.

### Project-linked Agents

Schema 32 links agents to ordinary Projects. The composer offers
an optional Project, and Project home lists its saved agents plus an explicit
New agent in Project action. Prefill preserves the objective and requires Start
agent. Saved task and Project links resolve current owned targets before navigating;
hidden or superseded reads abort, while mounted conversation and agent drafts stay intact.

Creation freezes up to 2,000 tokens of Project instructions and 1,000 text tokens
across at most 12 approved notes. Selection prioritizes
pinned, relevant and open work; newly added notes are not silently adopted. Current
message/report-backed and ordinary file-backed notes are supported as described
below; Private Projects remain outside automatic context. File excerpts require
the separate explicit selection described below.
Every step receives the selected context as quoted working data under platform
guidance. Approved notes do not verify truth or authorize new tools or actions.
All model calls remain verified local Qwen; only Work offers the available tools.

The additive manifest stores instruction hashes and note IDs/revisions/prefix lengths,
without copying input bodies or Project names. Canonical rows supply text afresh.
Ownership, context and deletion fences cover claims, dispatch, saved steps, questions,
completion, answers, Resume and Run again. Changed selected instructions/notes block
further work and require a new explicit agent; they cannot silently replace inputs or
replan the existing agent. A rename or unrelated file/note addition does not invalidate
the task. Cancel, deletion and saved-report access remain available.

Project deletion removes canonical context and leaves saved reports with an unavailable
Project label; task/account deletion removes the manifest. Agent reports participate
in the existing Search Project filter, with canonical revision fences when their
Project disappears. Existing agents remain unscoped after migration. Affected local
storage/runtime/API/UI checks, lint, TypeScript, build and mocked desktop/phone flows
pass; real model and deployed acceptance remain manual. Rebuild backend and UI;
schema 32 applies automatically with no configuration change or required upload.

Project home now puts conversations and files in the first row, with Knowledge and
Agents side by side below. Scoped spacing, smaller controls and bounded scrolling
keep all four panels within the checked laptop viewports. The available pane width
controls stacking on narrow screens. Full instructions and long lists remain scrollable;
Knowledge editing and the existing Private Tax section remain available.

Search's saved-source reader now offers explicit Open conversation/file/agent/Project
actions after a successful canonical read. Navigation reads the owned target and then
rechecks the original source revision and exact target identity. Deleted, detached or
replaced sources clear the displayed source and leave the reader open with an error.
Transient navigation failures retain the source for retry. Collapse, Back, owner reset and
superseding navigation abort pending links and ignore late replies.

Conversation links select and focus the matching saved message, including archived
Private conversations, while preserving mounted drafts and running threads. Retained empty
conversation drafts remain reachable from a compact Draft conversations list. Agent links
open the existing task without creating or rerunning it. File links select the current
owned file and supported matching text/artifact tab in My Files. Image OCR and retained
document text remain readable in Search when their native preview/original is unavailable;
this slice does not add missing bytes or expand file-reading endpoints. Knowledge links
open their owned Project. Search queries/filters and agent objectives survive navigation.
Local UI tests, lint, TypeScript/build and mocked laptop/phone browser checks pass;
deployed acceptance remains manual. This slice needs only an audrey-ui rebuild, with
no schema/configuration change or upload.

Shared local-model admission now distinguishes interactive work from Agent/Watch
generations. Interactive requests precede unaged background work in both the
per-user cap and GPU queue. Eligible GPU waiters retain per-user round robin;
older background work joins the interactive tier after the configured aging
threshold. Running generations finish without interruption, and cloud GPU bypass
and existing total concurrency caps remain unchanged.

Agent titles, Plan, each Work model call, Review and Watch significance checks
use the background path. Public tool reads hold neither queue. A background call
waiting for GPU can give its per-user permit back to later chat, including when
the per-user cap is one. Handoffs retain the original queue age, preventing chat
traffic from continually restarting the aging clock. Admission remains per-user
then GPU; cancellation returns queued or just-granted resources, and provider work
and its authority/usage scope stay in the original task. Title operations are
reserved after admission, avoiding charges for titles cancelled while queued.

The Agent dispatcher admits up to `agent_tasks.max_concurrent_users` accounts
(default four). Each account can run one Agent or watch at a time. When a
slot opens, an account's remaining backlog yields to other waiting accounts.
The GPU still serves one local generation at a time under the default settings.
The ten-minute stall timer pauses during admission and restarts on each
admitted call, successful tool or model result, and saved Work checkpoint.
Lease heartbeats alone cannot keep stalled work alive.

The shared `fairness.background_aging_seconds` setting defaults to 30 seconds and
accepts positive finite numbers up to 300. It is a priority threshold, not a
completion deadline: occupied generations and earlier eligible work still finish.
Workload/stage wait histograms and aggregate GPU workload/aging counts expose
queue pressure without owner IDs or content in metric labels. Dispatch still
revalidates account/model/Project/lease authority after waiting; only verified
local Qwen is available to agents, with no new model or cloud fallback.
Affected hermetic transport, queue, cancellation, lifecycle/configuration and
readiness checks pass. The owner confirmed live Chat responsiveness on December 9.
Rebuild and recreate audrey for the configuration addition. No schema migration
or upload is required.

The admission slice now has a short reusable installed-backend smoke. The Tower
wrapper streams it into the running container, imports the installed scheduling
code and reads the bound configuration. Five isolated cases check configured
capacity, cap-one chat priority, synthetic GPU-age promotion, running-call completion
and cancellation cleanup, with bounded waits and explicit exit codes. It needs no
credentials, accounts, model calls or network access. The runner and negative
failure detection pass locally; the deployed invocation is documented in
[live testing](../reference/live-smoke-testing.md#installed-admission-smoke).
The owner reported a Tower pass for all five cases with exit 0: configured GPU
capacity 1, per-user capacity 3 and background aging 30 seconds. Real GPU/HTTP
contention acceptance remains unrun.

### Project public-page watches

Schema 33 optionally associates a public-page Watch with an owned ordinary Project.
Project home lists its watches in a compact row below Knowledge/Agents. New watch
in Project opens the existing Watch composer with only the Project preselected;
the user still previews the schedule and presses Create watch. Existing links open
the same Watch even before its first check. Current definitions and saved checks
offer canonical Project navigation, while chat and unfinished Watch drafts remain
reachable. Private Projects are excluded.

This association organizes the public page; Project instructions, notes and files
are not check inputs. Each check records its original Project ID in its immutable
definition; names and availability come from fresh owned Project metadata. Edits
may reassign or explicitly unlink a Watch, cancelling old queued/running work.
An organizational change retains a URL-compatible baseline. Legacy unscoped
definitions, checks and creation retries remain compatible.

Project deletion or unavailability blocks dispatch, heartbeat and result commits
immediately. The next scheduler sweep pauses linked definitions and cancels
outstanding checks. Saved history stays readable; Pause/Edit/Delete and explicit
unlink remain available. Run now/Resume require an available Project. Synchronous
checks after awaited reads fence stale metadata and the final socket boundary.

Affected backend/UI tests, migration replay, model-response deletion boundaries
and responsive mocked browser checks verify this slice locally. The paused-watch
[native smoke](../reference/live-smoke-testing.md#project-watch-api-smoke) exercises
deployed Project/Watch API wiring without page fetches or model generation. The
owner reported a Tower pass for all six checks and disposable cleanup, exit 0:
paused creation/idempotency, Project filtering/canonical rename, unlink/reassignment,
deleted-Project Run/Resume rejection and unlink recovery. Actual scheduled page
comparisons and local-model acceptance remain unrun. Deployment uses backend/UI
rebuilds and automatic schema 33; no configuration change or upload is required.

### Knowledge source-reference editing

Knowledge's Add/Edit forms now let users browse saved Project messages (including
archived conversations), attached file text/artifacts and their owned Agent reports.
Canonical metadata listings are independent of Search backfill and never extract
file bodies. Signed keyset cursors bind the owner, namespace, Project version,
privacy and source type. Message labels include their role and sequence number.

The user previews local text before explicitly attaching its ID/revision. Preview
pages pin that revision; changed, detached or deleted sources cannot return stale
text. Missing originals can still offer retained text with the existing label.
Private sources remain inside an owned Private Project and use saved local text.
No models or external fetches are involved.

References can be removed or explicitly replaced with a reviewed current revision,
up to eight per entry. Text and reference drafts survive conflicts and rebasing;
text-only saves leave references alone. Revision history exposes saved reference
metadata without restoring historical source bodies. These remain user-authored
notes or user-reviewed report proposals, with existing stale-grounding restrictions.

Backend/UI tests and responsive mocked browser checks cover source editing and
its deletion/ownership boundaries. The reusable installed-backend
[source smoke](../reference/live-smoke-testing.md#installed-knowledge-source-smoke)
uses separate temporary SQLite/upload fixtures and an isolated ASGI application;
it needs no credentials, network, model or production-account writes. The local
smoke and its failure-detection harness pass. The owner reported all five installed
Tower checks passing with exit 0, including isolated fixture cleanup. Native-browser
acceptance with real sources remains pending. Deploy with
backend/UI rebuilds; no schema or configuration change is required.

### On-demand report suggestions

The report proposal dialog offers Generate suggestions for a completed owned
Agent report. One verified local `qwen4:latest` call returns up to three typed
suggestions, with no tools, classifier, cloud fallback or automatic retry. The
helper reads only that saved report; it does not send Project instructions,
notes, files or the browser's proposed text to the model. Report text is quoted
untrusted input, and suggestions preserve the report's uncertainty.

Suggestions are transient: generating them does not save Knowledge, change an
Agent/Plan/checkpoint, charge the completed task's saved allowance or create a
job. Use suggestion fills the editable proposal; replacing existing text requires
an explicit Replace draft action. Save proposal uses the existing report-revision
and idempotency guards, creates a pending entry, and still requires separate
approval before reuse. Generation and saving never start or complete an action.

The helper admits one request per account through shared background per-user/GPU
queues, with a 60-second total deadline. A complete prompt including schema must
fit 6,000 tokens; oversized reports remain available for manual proposals rather
than being silently truncated. Output is capped at 1,024 tokens (or the smaller
configured Agent call limit), three suggestions and 1,200 characters per statement.
Invalid, duplicate, incomplete, truncated or tool-bearing responses fail as a whole.

Live owner/model access and the exact completed report revision are checked after
waiting, before generation and before returning suggestions, including the route's
final synchronous response fence. Browser cancellation/disconnection releases
queued resources and closes the model client. Reopening or observing a report
rerun/deletion discards old suggestions. A deleted Project does not remove its
separately retained report or authorize new Project reads.

Hermetic transport/API/UI checks and mocked responsive browser acceptance verify
this slice. Its installed-backend [draft smoke](../reference/live-smoke-testing.md#installed-report-suggestion-smoke)
uses temporary canonical data and a mocked local provider, with no production
accounts, network or real model generation. The local six-case smoke and its
negative/cancellation harness pass. The owner reported all six installed Tower
checks and cleanup passing with exit 0. Real local-Qwen suggestion quality
remains pending. Deploy with backend/UI rebuilds; no schema
or configuration change is required.

### Message/report-backed Agent knowledge

The initial source-backed Agent context slice supports approved notes linked
to current ordinary messages in that Project or completed owned Agent reports.
Ordinary file-backed notes are supported by the further slice below.
This includes an explicitly saved report proposal after separate approval. Pending,
rejected, superseded, stale, foreign, Private and mixed unsupported
references are excluded. Unattached user notes remain eligible. Report references
identify generated provenance; approval and a live reference do not verify truth.

Selection keeps the existing pinned/relevant/open-work priorities and limits of
12 notes and 1,000 note tokens, alongside 2,000 instruction tokens. It examines at
most 12 source-backed candidates, checking up to eight references each; unsupported
reference kinds are filtered before that work. Later unattached notes can still
fill the remaining allowance. Repeated references share a capture-local metadata
cache. The model receives only the selected note text, never linked message/report
bodies, reference metadata or file content.

The existing schema32 manifest adds one aggregate source-metadata hash per selected
source-backed entry, within its existing 4,000-character bound. Canonical source
revisions are verified during capture; every later dispatch/commit fence compares
current ownership, scope, privacy, status and metadata against the frozen proof.
Shared SQLite row/digest helpers preserve Search's canonical revision identities.
No source body, title or preview is saved in the manifest, and proofs work after
restart without a resolver cache. Existing sourceless manifests remain compatible;
old agents do not silently adopt newly approved knowledge.

A changed or deleted selected message, detached conversation, or rerun/deleted
report invalidates the context and blocks further dispatch, checkpoints, questions,
completion, Resume and Run again. The agent must be recreated to use current
knowledge. Project renames, new turns and unrelated notes/files remain safe. Saved
reports and user-authored/reviewed notes retain their existing read/deletion behavior.

The focused [installed smoke](../reference/live-smoke-testing.md#installed-agent-project-knowledge-smoke)
uses temporary canonical data with no credentials, network, models or production
account access. Affected storage/executor/Knowledge/Search tests, UI checks and the
local six-case smoke pass. The owner reported all six installed Tower checks and
cleanup passing with exit 0. Deployment requires backend/UI rebuilds, without
schema/configuration changes or an upload. Real-model and deployed browser
acceptance remain separate.

### Assigning Project actions and questions to Agents

An approved open Action or Question in an ordinary Project can explicitly open
a task draft through Assign to agent. The browser rereads the canonical
Project and entry before prefilling the exact entry text and Project. Existing draft text
requires an explicit choice before replacement. Opening a draft never starts a
model or changes Knowledge; Start agent remains a separate action. Text is editable,
and the composer exposes the selected entry revision with an explicit unlink action.

Start supplies the entry identity/revision with the normal Agent creation request.
The repository atomically requires an owned approved open Action/Question and
current supported source references, then pins that entry first within the existing
12-note/1,000-token context allowance. Facts, Decisions, closed or inactive entries,
Private Projects and unsupported/stale sources cannot start this flow. The manifest
adds only an origin flag to the entry's existing metadata pin, without copying
note bodies into the manifest. The reviewed objective remains normal saved task
text. No new schema, configuration or separate job is introduced. Creation idempotency
includes the origin identity and revision.

Saved Agents expose the originating entry revision. Knowledge cards can load their
Assigned agents and open the same saved task. Agent completion and Run again
preserve the entry's approval/work state; the user still resolves a question or
completes an action explicitly. Editing, closing or deleting the pinned entry, or
changing its selected sources, blocks further work through the existing context
fences. A Project rename or unrelated new note leaves the saved origin intact.
Execution retains the same verified local Qwen model and available tools.

Agents handle tasks the user assigns, including drafting, planning, analysis and
tool-assisted work. Research mode remains a separate chat workflow. Generic
Plan/Work/Review prompts choose tools when useful; work on supplied text does not
require browsing, citations or an external-source appendix. Missing web tools no
longer block creating or running a model-only task. Actual tool calls still check
the live allowlist, endpoint, owner, lease, model and context authority. The current
tool set now also includes native file creation during Work, described below.
External actions such as purchases or messages remain outside the implemented tools.
Retained `research` checkpoint IDs keep saved
Plans/results and Run again compatible while their displayed stage reads Work.

### Resumable Work

For longer tasks, Work can commit a completed chunk, its findings and the
proposed next action, then continue under the same task. Findings can revise
that action within the saved objective and source scope. The top-level Plan
remains available, and Review still checks the finished Work. Short tasks can
finish Work in one pass.

The existing SQLite task record saves each checkpoint together with its
operation receipts. Resume reads those checkpoints and current file versions
before calling the local model. A worker restart can repeat an uncommitted
chunk. A finished task's **Run again** starts fresh Work and Review with the
same Plan. Unfinished reruns preserve their checkpoints. The Work view shows
the saved checkpoints and marks a revised next action.

Each saved Work checkpoint offers the worker slot to waiting Agents. A ready
Watch for the same account can also take a turn. With no contention, the Agent
continues immediately. A queued continuation keeps its attempt and Plan, gets a
fresh lease, and rechecks access and inputs. Each model call independently
releases its GPU slot. A running call finishes before the next turn.

`agent_tasks.max_work_checkpoints` defaults to three per progress window.
Zero disables checkpoints. The five latest checkpoints stay visible.
Ordinary Work starts a fresh operation window and counts a new finding as
checkpoint one. Audrey compares the words in the latest summaries and keeps
up to 32 private fingerprints of successful calculator and file results.
This lets another batch advance even when only its numbers change. Repeating
recent findings with a new label or counter consumes the remaining allowance.
Coding still requires a changed source tree for
automatic renewal. Audrey retains operation receipts and cumulative active
time. The default `max_active_seconds: null` allows long jobs. A numeric
setting limits time under lease and excludes time queued between claims.
The Work and Review stall timer follows streamed generation progress.

The focused [installed smoke](../reference/live-smoke-testing.md#installed-knowledge-agent-smoke)
uses a separate ASGI application and temporary canonical data, plus the real task
runtime/executor with mocked verified local-Qwen replies and no web tools. Its seven
checks require no credentials, live network/models or production-account writes.
Affected backend/UI checks and mocked browser acceptance at 1,366, 390 and 320 pixels
pass, including exact prefill, draft choices, explicit Start, origin payload, Work
labels and opening the same assigned Agent. Backend/UI rebuilds are required;
no schema/configuration change or upload was needed for that assignment slice.
The owner reports all seven installed Tower checks passed, exit 0. Real-model and
deployed browser acceptance remain separate.

### Agent file outputs

Work and Review can use the existing native `create_file` tool to produce TXT, Markdown, CSV,
JSON, DOCX or XLSX deliverables. Files are ordinary owned generated outputs in
My Files, with a Project attachment when the task belongs to an ordinary Project
and its file limit permits it. A full Project leaves the file in My Files with
a tool notice. Plan cannot write files. Review uses the same bounded native
publication to save a corrected requested deliverable, rather than presenting
an intended file body as a saved replacement. Selected ordinary file inputs
are described below; Private inputs, code execution and external write tools remain pending.

Each task has eight lifetime distinct output identities, counting pending attempts
and deleted files. Requests use the existing safe renderer, a 256 KiB argument
limit and its 4 MiB output limit, plus normal owner storage quotas. Rendered
spreadsheets do not introduce executable formulas. Owner, task and normalized
content determine the file identity: identical retries, restarts and Run again
reuse bytes, while changed content creates an immutable new file. Explicit file
deletion prevents recreation of that identity. Deleting task history removes
its receipts while retaining independently saved My Files outputs.

Application schema 34 stores reserved/ready output intents with owner/task identity,
filename and digest; receipts contain no file bodies or tool arguments. The final
publication holds application then upload locks, rechecks the live lease, owner,
model access, exact bound/live Work or Review stage, Project context and deletion tombstones, and commits the catalog
and ready receipt without awaiting. The upload database's shared commit helper
also preserves existing native chat behavior. These are separate databases: if
the catalog commits before a crash prevents the receipt commit, an authorized
retry adopts that exact file. Before starting the Agent worker, startup recovery
removes only exact unregistered pending source/sidecar paths and releases their
quota reservations; cataloged files are retained. Pending intents still count
toward the lifetime limit. Cancellation and revoked scope stop publication.

The task's Files panel exposes canonical authenticated downloads while working,
failed, cancelled, completed or rerunning. List summaries omit output metadata;
full task refreshes reconcile the panel. Work/Review checkpoints and final reports retain
current canonical file links even when Review omits them. Per-stage output IDs
live in existing private checkpoint metadata and update after successful creation
or identical reuse, replacing only the current selection for that filename.
Interrupted work retains the selection; a completed-task rerun clears the reset
stages' selections. All lifetime receipts and the eight-identity limit remain.
The API's `current` marker is true, false or null for unclassified legacy files.
Previous files are collapsed separately; deletion never promotes an older file.
Known superseded links in new reports become references to Previous files, while
saved older checkpoints and original file bytes remain. Downloads use normal ownership
and deletion checks, with a recoverable missing-file message. Generated working
outputs do not become independent evidence.

Affected backend tests, frontend checks and mocked browser acceptance at 1,366,
390 and 320 pixels pass. The focused
[installed Agent file smoke](../reference/live-smoke-testing.md#installed-agent-file-smoke)
uses isolated temporary canonical data and mocked verified local replies, without
production accounts, credentials, a live network or models. The owner reports all
seven installed Tower file-output checks passed, exit 0. Live worker/proxy wiring
and actual Qwen file quality remain unrun. Backend/UI
rebuilds are required; schema 34 applies automatically. No settings change or
upload is needed.

### Inspecting saved Agent outputs

Work and Review can call native `read_output_file` for a ready file generated by
the same Agent. Work receives the current saved output identifiers when it resumes
after a question or pause; Review receives them before checking the deliverable.
Those identifiers come from the canonical task under its live lease. A successful
`create_file` receipt also permits an immediate read in the same stage. Plan has no
tools. This adds no Project-wide, ordinary-chat, Private or personal-file reader.

The tool reads the actual saved download locally, without substituting its cached
text sidecar. TXT, Markdown, CSV and JSON return their decoded saved text. DOCX and
XLSX return extracted text from the document bytes, which does not verify visual
formatting, layout or spreadsheet behavior. Generated outputs remain working data,
never independent evidence or permission for further actions.

Arguments are `file_id`, optional zero-based Unicode `offset` (default zero),
`limit` (default 3,000, maximum 6,000) and optional `expected_revision`. Replies
contain their exact delivered range, full text length, continuation cursor,
representation and a SHA-256 revision of the downloaded bytes. Pass that revision
with subsequent pages to reject changed content. The complete JSON reply fits
5,000 characters, including escaping. There is no saved body or read-result cache.

Each read requires the same-task ready receipt and a ready, ordinary generated
upload owned by the active caller. Unknown, foreign, pending, deleted and missing
outputs fail without exposing content or falling back to an older file. Existing
source/model/owner/stage/lease/purge checks run before and after disk work; catalog,
receipt and physical-file checks discard late results. Calls use the existing
operation, round and time allowances and verified local models only.

Schema 45 preserves prior events and allows metadata-only Read output file
activity during Work/Review. No file text, identifiers, revision or tool arguments
are added to that history. Rebuild `audrey` and `audrey-ui`; the migration applies
automatically with no configuration change. Local regressions use scripted
provider replies. The owner-operated check used a deliberately incorrect draft
followed by a correction and inspection of the download.

The November 21 owner download was inspected directly: all six purchases and
line totals, total 260.30, ceiling 472.35 and remainder 212.05 are correct; neither
deliberate draft error appears. Supplied attempt 3 activity confirms successful
output reads in Work and Review, calculations in both stages and two Work file
publications. The current file's 09:55:42 timestamp matches the second Work
publication; Review then read an output and calculated without publishing another
file. One earlier failed Work read was followed by a successful read. This passes
current-download content and actual Work/Review read/calculator execution checks.
The prescribed Review correction/publication path, earlier draft's contents and
fresh-Plan behavior without the saved answer were not established by that receipt.

### Explicit Project file inputs for Agents

The Agent composer offers an optional file chooser after a Project is selected.
It loads ready file metadata only when opened. Up to three
files can be selected. Navigation and rejected starts preserve the draft and
selections. Changing Projects, Clear draft and successful creation clear selected
IDs. Hidden reads abort and reopening revalidates. Starting sends only file IDs,
with the reviewed objective and Project; it does not grant access to other files.

At Start, the server verifies the current owner, Project attachment, matching
privacy, ready catalog and deletion state, then reads canonical saved text locally.
Ordinary sources can use saved OCR or transcripts, including retained extracts
whose originals were reclaimed. Private inputs use ready Private documents with
retained local text. Empty, unreadable or oversized selections block creation.
The existing reader bounds disk/expanded inputs to 8 MiB and text to 500,000
characters. Each selected file initially supplies at most 1,500 tokens, up to 4,500 total;
the task detail shows the included/full character counts and shortened extracts.

Schema 35 persists only owner/task/Project identities and bounded metadata pins:
catalog and text digests, prefix length, chosen attachment timestamp/origin and
relative file stat proofs. It stores no source text or absolute paths. Each
Plan/Work/Review step rereads the pinned canonical text and verifies its digest.
Synchronous owner, catalog, attachment and disk checks guard model/tool admission,
checkpoint/final commits and generated-file publication. Publication uses a
shared locked catalog reader within the existing application→upload lock order,
so checking selected inputs does not reacquire the upload lock.

Restart and Run again preserve the same selected versions and completed Plan.
Changing, deleting, detaching or reattaching a selected source blocks new work;
the user starts a new task to select its current text. Project renaming, unrelated
file changes and membership in other Projects do not change the input selection.
Metadata remains visible with a stale-input notice; Resume, Run again and input
answers are blocked. Saved reports retain their normal history behavior. Task or
account deletion cascades input pins; this introduces no retained source-body copy.
Approved file-backed Knowledge notes use the separate provenance checks below.
Schema 51 records each Agent's immutable privacy from its owned Project. The
worker verifies the configured local Qwen model and binds the Private policy for
title generation, steps and follow-up checks. Private Agents use native local
tools for their selected text, calculations, progress and generated files.
Generated outputs are registered as Private and can be reopened during Review.
File excerpts are quoted data and confer no new tool authority.

Affected backend tests, frontend tests/typecheck/lint/build and mocked Chromium
checks at 1,366, 390 and 320 pixels pass. The
[installed file-input smoke](../reference/live-smoke-testing.md#installed-agent-file-input-smoke)
exercises real canonical storage, local extraction, task execution and generated
downloads with mocked verified-Qwen replies. The owner reports all seven installed
Tower checks passed, exit 0. Live worker/browser acceptance and actual model quality
remain pending. Rebuild backend/UI; schema 35 applies automatically.
No settings, credentials or upload are required for the isolated smoke.

### Observed Agent execution history

Each task now has Recent activity beside Plan and progress on wide workspaces,
stacking below it when space is narrow. Matching cards scroll independently. It shows actual local
model requests, allowed tool invocations and stage checkpoints, with attempt,
timestamp, outcome and measured duration/token counts when available. The compact
view shows six entries; users can expand its independently scrolling list and
load older pages. Active selected tasks refresh every three seconds. Collapsing,
hiding or changing tasks cancels reads, and reopening revalidates. New entries
preserve the visible history anchor, workflow scroll and keyboard focus.

Application schema 36 stores metadata-only events with per-task sequence numbers.
Only Plan/Work/Review/Title stages, model/stage/tool kinds and known allowlisted tool
names are accepted. There are no event fields for prompts, reasoning, search
queries, URLs, filenames, source/output bodies, raw exceptions or arbitrary
provider text. Model usage comes from accepted terminal measurements; missing or
unsafe counts remain unknown. These counts describe recent recorded calls,
not lifetime usage or the task's conservative reservation charges.

A model request starts after resource admission and live authorization, directly
before transport. Tool events wrap actual invocation after argument and policy
guards; a tool error is not reported as success. Started records are dispatch
intent, not proof of a completed effect. Successful stage events commit in the
same transaction as their saved checkpoint. Every callback rechecks the current
owner, lease, Project/file context and budget; inherited callbacks cannot outlive
their execution scope. Pause, Cancel, worker stop, failure and expired-lease
recovery mark unmatched starts Interrupted. This means no outcome/checkpoint was
recorded; it does not claim an external effect was undone. Known model/tool
failures retain their Failed outcome. A late callback cannot overwrite interruption.

History survives database reopening and Run again on the same task, with distinct
attempt labels and the existing saved Plan behavior. At most 200 recent entries
are retained per task; omitted older history is disclosed, and pruning cannot
prevent authorized work from completing. Legacy tasks have no invented historical
events. Event writes and reads leave task revisions, operation charges and
notification state unchanged. Task/account deletion cascades the rows. The
owner-only `/api/agents/{task_id}/events` endpoint returns newest-first pages of
at most 50 events with a before-sequence cursor and a final response fence;
events stay out of task responses and history-list summaries.

Affected backend tests, frontend tests/typecheck/lint/build and mocked responsive
browser checks at 1,366, 390 and 320 pixels pass. The
[installed event smoke](../reference/live-smoke-testing.md#installed-agent-event-smoke)
uses real temporary SQLite, owned API routes, task execution and file downloads,
with scripted local-model replies. Negative checks deliberately remove model
observations and disable interruption to confirm the probe fails. This is an
isolated integration check. The owner reports all seven installed Tower event
checks passed, exit 0; live worker/browser/Qwen acceptance remains unrun.
Backend/UI rebuilds are required; schema 36 applies automatically, without a
configuration change. No credentials or upload are required for the smoke.

### Reading further selected-file text

Work and Review offer a native `read_selected_file` tool when the task has explicit
ordinary Project file selections. Initial excerpts guide Plan; Work and Review
can request additional parts of the same frozen saved text, OCR or
transcript. Selecting a Project alone grants no file access. The reader accepts
only a selected file ID, a Unicode character offset and a bounded character limit;
it accepts no caller-supplied user, Project, path, URL or revision. Private,
unselected, newly added and newly generated output files are not automatically
eligible. A generated file explicitly selected before task creation keeps its
working-output provenance label.

Pages report their actual start/end, full character count, whether more remains
and the exact next offset. The default request is 3,000 characters, with a maximum
of 6,000; the complete serialized JSON is limited to 5,000 characters. Escaping
and metadata can therefore shorten a page. The next offset follows the text
actually returned, so continuation cannot silently skip a shortened tail. EOF
has an empty page and null continuation. Invalid offsets and arguments return
fixed content-free errors. The existing 8 MiB/500,000-character source limits
and task call/round/time budgets still apply. Availability does not imply that
the model inspected the whole source; both tool-using stages require honest coverage.

Each read parses only the requested selected source, checks the full saved-text
digest and revalidates owner, lease, context, attachment, deletion, local-model
access and purge state after awaited disk reads. Changed or unavailable inputs
stop execution before source delivery or a new model request. Read callbacks are
bound to one Work or Review attempt, require its exact live stage and expire on scope exit; escaped callbacks, unbound
chat/Private calls and forged remote specs have no HTTP fallback. The current
local Qwen weights are checked before dispatch, and reads use the existing
operation allowance. Page bodies are transient tool replies, with no new task
input copies or activity-body fields.

Schema 37 adds the read tool to the event allowlist by rebuilding the metadata
table transactionally, preserving existing sequences, outcomes, timestamps,
owners, constraints and task links. Upgrade and deliberate rollback tests verify
saved history remains intact. Recent activity labels reads as Read selected file;
input help distinguishes initial excerpts from later reads.

Schema 39 extends that event table to permit only native file reads/creation in
Review, preserving populated history and its existing ownership/retention rules.
Plan remains tool-free; public web tools remain Work-only. Review uses the existing
local-model admission, step timeout, round/operation/output limits and source fences.
Integration checks exercise an incorrect Work file, real later-page reads during
Review, a corrected owned download and unchanged original bytes. Scripted replies
verify this code path; real Qwen correction and same-Agent rerun acceptance remain
owner-operated. Rebuild backend/UI; schema 39 applies automatically at startup.

Affected service/executor/dispatch tests, migration/response tests and frontend
tests/typecheck/lint/build pass. The
[installed file-read smoke](../reference/live-smoke-testing.md#installed-agent-file-read-smoke)
uses real temporary files, canonical storage, task execution and native tool
dispatch with scripted local replies. It reads beyond an opening excerpt,
continues at the actual returned cursor and downloads a generated file containing
the later text. Negative probes detect omitted pages, broken cursors,
unselected-file reads and missing read events. This is isolated integration
evidence. The owner reports all seven installed Tower checks passed, exit 0;
real browser/worker/Qwen acceptance remains pending. Rebuild backend/UI;
schema 37 applies automatically, with no settings, credentials or upload needed
for the isolated smoke.

### File-backed approved Agent knowledge

Ordinary Project agents can now select approved notes linked to current saved
file text, image OCR, media transcripts, visual notes or summaries. Mixed notes
with supported file/message/report references qualify too. The model receives
the approved note text within the existing 12-note/1,000-token allowance; source
bodies are not added to context. Reading a file still requires the separate
explicit file selection. Approval accepts the note as working data, and fresh
references do not establish factual accuracy or independent evidence.

Before creation, a bounded local preparation reads canonical saved text to verify
the exact reference revisions for up to 12 sourced candidates and 96 references.
Repeated references share one read. The creation transaction verifies those
prepared proofs against current owner, namespace, ordinary Project attachment,
catalog metadata and canonical source/artifact stat pins. File parsing remains
outside the application transaction. Existing source size limits apply; no new
OCR, transcription, inference or network requests are introduced.

The existing manifest stores only an aggregate source-metadata hash per selected
note, within its 4,000-character bound. Later dispatch and commit fences rebuild
the same metadata proof without reading source bodies. Membership identity catches
detach/reattach, and canonical path selection catches an appearing or disappearing
OCR sidecar. Deleted, changed, foreign, Private, unavailable, unsupported and stale
file references cannot ground a new task. A selected source change blocks further
work, answers, Resume and Run again; saved reports and notes retain their existing
read/delete behavior. Runtime bindings are restored before worker startup, and a
missing binding fails closed after database reopening. No schema change is needed.

Eligible file-backed Actions and Questions offer the same explicit Assign to agent
flow, preserving drafts and requiring Start. Completion keeps the entry open;
editing, closing or deleting the entry or its pinned sources blocks later work.
Older tasks keep their original selected notes and never adopt newly eligible ones.

Affected service/store/API/executor tests and frontend tests/typecheck/lint/build
pass. The [installed Knowledge file smoke](../reference/live-smoke-testing.md#installed-agent-file-backed-knowledge-smoke)
passes locally through its exact stdin entry point, including a real native file
publication and owned download derived from the approved note. Its temporary
canonical storage, ASGI routes and local transport use scripted model replies;
there are no production accounts, network calls or live inference. Injected
failures verify detection of omitted notes and disabled file freshness checks.
The owner reports all seven installed Tower checks passed, exit 0. Live
browser/worker/Qwen acceptance remains pending. Rebuild backend/UI; no schema/settings
change, credentials or upload is needed for the smoke.

## Product outcome

A user can give Audrey an objective, choose its Project and sources, start an
agent, and return later to its plan, progress, questions and results. The agent
works on the assigned task within its available tools and context, checks progress
against the objective, and continues from committed steps after a backend restart.

The same workspace lets users find saved content, maintain approved Project
knowledge, and schedule recurring checks that produce meaningful change reports.
These are four connected capabilities with one execution foundation.

Example: start an agent to compare selected technical documents and produce a
cited report; find its evidence through Search; approve a proposed Project
decision; then schedule a weekly check of a selected public release page.

## Current foundations

| Area | Already present |
| --- | --- |
| Native runs | Saved agent objectives, Plans, bounded Work checkpoints, Review, activity, questions, native tools, owned downloads, leases and restart dispatch. Tower recovery confirmed. |
| Resource admission | Interactive preference, aged background fairness, cooperative queued handoffs and generation-boundary release. Tower concurrent Chat confirmed. |
| Private tasks | Private Tax reviews and general Private Project Agents with verified local processing, selected text and Private downloads. Owner confirmed the Private Agent smoke test. |
| Search | Local exact and opt-in related matches, including within a selected Private Project. Canonical reader and workspace links, exact message focus, PDF page links, transcript playback timestamps, bounded projection and Project filters. |
| Projects | Compact overview with plain-text Knowledge, Agents and Watches. Selected file inputs, fixed context and saved-work lists for ordinary and Private Agents. |
| Scheduling | Public-page Watches with up to three pages, ordinary Project inventory Watches, and exact-filename text Watches in ordinary and Private Projects. Tower baseline and scheduled checks confirmed. |

Code anchors:

- [Native run manager](../../src/audrey/routes/app/runs.py),
  [pipeline graph](../../src/audrey/pipeline/graph.py) and
  [startup](../../src/audrey/main.py).
- [Private task repository](../../src/audrey/app_state/private_tasks.py),
  [admission](../../src/audrey/private_task_admission.py),
  [step runner](../../src/audrey/private_task_runner.py) and
  [delivery](../../src/audrey/private_reviews.py).
- [Project repository](../../src/audrey/app_state/projects.py),
  [context snapshots](../../src/audrey/project_context.py),
  [history search](../../tools-server/chat_archive.py) and
  [guarded public fetch](../../tools-server/fetch.py).

Ordinary run history is durable, but its live execution/event buffer is not a
restartable agent. The existing pipeline compiles without a durable checkpointer;
interrupted ordinary runs become terminal failures on startup. Private tasks are
specialized around Tax cases and deliberately pause on restart. Exposing their
existing routes alone would not deliver the requested architecture.

## Main UI

Add **Agents** beside Chat and Projects in primary desktop/mobile navigation.
Keep an active-work count visible without requiring an open conversation.

The Agents home has New agent task and views for Running, Needs your input,
Scheduled and Finished. Paused/failed work remains accessible with its stop reason.
Cards identify the objective, Project, current stage, last real activity and result.

Each task opens a full workspace containing:

- Objective, success criteria, selected Project/sources and processing mode.
- A visible plan with pending/running/completed steps and bounded replanning.
- Observed activity, findings, source links and produced files.
- Questions that need the user's input, with answers saved against the task.
- Pause, Resume, Cancel and Run again. Run again keeps the same agent and its
  completed Plan, continuing unfinished work or refreshing a completed report.
- Results and proposed Project knowledge updates with links to their provenance.

The visible plan explains intended work; progress reflects observed actions.
Neither is a raw model reasoning transcript. Use stage/step status rather than
invented percentage completion.

Projects gain links to their agents, schedules and Knowledge panel. Search can
open matching messages, file passages, agent results and approved knowledge.
Chat and Project actions can prefill a new task; starting it remains explicit.

## Shared execution design

```mermaid
flowchart TD
    UI[Agents, Chat and Projects] --> API[Owner-bound native API]
    API --> DB[Canonical application SQLite]
    DB --> Worker[Agent dispatcher and coordinator]
    Worker --> Pipeline[Local Qwen 3.8 and permitted tools]
    Worker --> Context[Search and Project knowledge]
    Worker --> DB
    Schedule[Schedule dispatcher] --> DB
    DB --> Results[Saved results, events and notifications]
    Results --> UI
```

Start with a lifecycle-owned dispatcher inside Audrey. It must share the existing
GPU gate, per-user admission, discovery and processing policies. The current GPU
gate is process-local; moving work to a separate worker would first require
shared admission. No new orchestration service is required for the initial scope.

One coordinator owns each objective:

`admit -> plan -> execute bounded step -> commit result -> check objective`

The next action is another step, a bounded replan, a saved user question, or a
terminal result. Existing local generation and tool capabilities perform the actual
work. Trusted code validates the proposed steps, dependencies, tools and source
scope. Agent model work is local-only, currently restricted to `qwen4:latest`
for planning, execution and review. Cloud models and fallback are excluded.
All child work counts against the same allowance.

### Durable state and recovery

Keep task lifecycle and user-visible state in application SQLite. Proposed
entities, finalized during the first milestone:

| Entity | Purpose |
| --- | --- |
| Agent task | Owner, objective, accepted scope, Project, privacy, sources and limits |
| Agent run | One execution/retry, context manifest, status, usage and stop reason |
| Plan/step | Versioned work plan, dependencies, input identity and committed outcome |
| Attempt/operation | Lease, fencing generation, request identity and tool/output receipt |
| Event | Ordered public activity for reconnect and saved history |
| Input request | A specific question, expected revision and saved response |
| Delivery/notification | Durable result reference, deduplication key and read/delivery state |

Use separate task status and execution stage. Statuses include queued, running,
waiting for user, paused, completed, cancelled and failed; stages describe planning,
execution and checking. Waiting/paused tasks release compute and leases.

Persist explicit step inputs, selected source/context revisions, concise progress,
operation receipts and output references. Do not serialize live coroutine objects
or claim arbitrary instruction-level resumption. Resume at supported committed
step boundaries. A new attempt can repeat uncommitted read/model work within its
remaining allowance; committed outputs must be reused.

Use atomic claims, expiring leases and monotonically increasing fencing values.
Check the fence again before committing progress, attaching an output or delivering
a result. Commit checkpoint/result references and delivery intent together where
they share the application database; use durable receipts across storage boundaries.
Replay committed delivery after restart without duplicate files/messages/notices.

Record an operation identity before dispatching effects. An uncertain external
outcome without a safe idempotency/reconciliation path pauses for review instead
of being blindly repeated. Exactly-once external execution or model billing is
not promised.

The first implementation uses an explicit step controller around existing
pipelines. Evaluate a persistent LangGraph checkpointer where it adds useful
within-step recovery, after confirming installed-version compatibility. Task
state and Project knowledge remain different authorities: LangGraph likewise
distinguishes [thread checkpoints from cross-thread stores](https://docs.langchain.com/oss/python/langgraph/persistence).

### Scope, authority and resource use

Starting a task authorizes the selected read/research and generated-output work.
Routine work inside that scope proceeds without repeated confirmations. Missing
facts create saved input requests. Expanding the objective or performing a new
consequential external action requires a concrete user decision.

Revalidate the active owner, model/tool grants, Project membership, required
sources and processing mode on claim/resume, before each model/tool dispatch or
protected source read, and before committing outputs.
Never persist browser bearer credentials. Snapshot relevant inputs for each run;
material changes require revalidation/replanning, while a Project rename does not.

Bound queued/active work per user and globally, plan steps/replans, model/tool
calls, retries, active execution time, output bytes and event retention in
`config.yaml`. Start conservatively with one active agent task per user. Account
for all attempts and child calls. Resume preserves retry usage; explicit Run again
renews its bounded worker-claim allowance while retaining lifetime resource usage.
Reruns check current queue capacity and remaining operation/time allowances before changing
the task. Reserve resources
before dispatch and conservatively retain charges for unknown outcomes after a
crash until reconciled. User waiting time does not consume active execution allowance.

Extend existing admission to distinguish interactive and background calls, with
aging so neither is starved. Yield at model/step boundaries; do not interrupt an
active GPU generation to implement priority. Track queue wait, checkpoint age,
stops and retries through existing monitoring without private-content labels.

Private processing inherits canonical restrictions. Public web research/watches
are unavailable in Private mode; supported local source work can be enabled only
through verified local adapters. Keep the existing Private Tax task path intact
initially, then expose it through an Agents adapter once its behavior is preserved.

## Unified content search

Build a native Search view and an authenticated `/api/search` service. Derive
ownership from the principal; requests can filter source kind, Project, date and
archive state, but cannot select another user's namespace.

Return typed source IDs, source revision, title, matching excerpt/highlight ranges,
availability and an exact supported navigation target. Search messages and file
contents rather than only titles/filenames. Add agent results and approved Project
knowledge as those entities ship.

Use a dedicated, rebuildable local SQLite search projection for lexical content,
with bounded incremental indexing/backfill. Keep canonical application messages,
upload catalog records and retained artifacts authoritative. Changes and deletion
fences must be checked before backfill or returning any indexed snippet. Verify
FTS5 support in the runtime; explicit indexing/backfill and update/delete handling
are required for [SQLite full-text indexes](https://www.sqlite.org/fts5.html#external_content_tables).

Index completed/incomplete user and assistant messages directly by their native
IDs; exclude in-progress drafts and raw tool messages/results. The existing history archive
uses different derived IDs, so wrapping its search tool does not provide reliable
native message targets. File chunks retain file/artifact identity, content revision
and character offsets. Generated summaries/reports remain labeled as such.

Lexical search ships first. Add semantic candidates through scoped adapters once
canonical identity mapping and local processing are established. Preserve separate
document and history embedding profiles; merge retriever ranks rather than
comparing incompatible raw scores. Deduplicate chunks and limit domination by a
single long source. Exact search remains usable during semantic dependency failure,
with a clear partial-results state.

Results open a bounded native message window or the relevant file artifact and
highlight the match. Page numbers and media seek targets require real stored
locators; use text offsets when those locators do not exist. Do not infer them
from chunk order or generated prose.

All personal-content search is local. Private queries and snippets stay outside
ordinary sidecar history, memory and cloud paths. Private Project related
search uses a verified local adapter without retaining vectors. Persistent
Private embeddings would require an isolated collection. The internal helper
`search_private_file_text` serves ordinary per-user files and excludes
protected uploads.

Enforce live Project membership, deletion and source revision after awaited
retrieval. Removed originals can still have valid retained transcripts, but an
index cannot manufacture the missing original. Bound query syntax, candidate
work, pages and snippets; bind pagination to the owner/query/filters. Render
untrusted excerpts as text, never executable HTML.

## Project working memory

Add a canonical Project Knowledge repository with Facts, Decisions, Questions and
Actions, separate from global key/value memory and Tax case records.

Entries have owner/Project IDs, kind, text, approval state, current revision,
creation/edit/approval dates and typed source references. Questions/actions also
have open/resolved/completed state; approving an action does not complete it.
Revisions support corrections, superseding and concurrent-edit conflicts.

Users can create/edit approved entries directly. Agents propose entries or
replacements; only a user can activate them. Task completion never self-approves
memory. Show a conflicting proposal beside the existing entry and its evidence.
Approval records accepted Project knowledge, not independently verified truth.

Support user-authored statements, native messages, inspected file passages and
versioned public-source snapshots. A generated report can identify where a
proposal originated, but its underlying inspected sources supply evidence.
Unsupported inferred suggestions remain explicitly labeled.

Extend Project context snapshots with bounded selected approved entries and their
revisions. Prefer relevant/pinned decisions and open work; set a combined Project
context allowance so knowledge does not crowd out file evidence. Treat entries
as quoted data below platform instructions. Exclude pending/rejected/superseded
and source-dependent stale entries from automatic grounding.

Each agent run records the knowledge revisions it used. Material changes require
explicit revalidation/replanning; do not silently replace the context under an
active run. Agents can propose updates from results and link actions to tasks,
but an action entry does not itself start work or create a schedule.

Project home exposes edit, approve/reject, history, source viewing and stale/conflict
review. Agent results link to proposals; entries link to their producing task and
accessible evidence. Search defaults to current approved knowledge; proposals and
history require explicit filters.

Private knowledge stays within canonical protected storage and verified local
processing. It never enters ordinary global-memory recall or cloud summarization.
Project deletion removes its knowledge/proposals, revision bodies, retained
excerpts and search projections while retaining the established conversation/file
behavior. Account purge includes every new derivative.

Source detachment removes grounding and source-preview links within that Project;
it does not remove the owner's My Files access or previews elsewhere. Source
deletion immediately fences all source reads and dependent automatic grounding.
Remove automatically extracted proposal/entry bodies, revision excerpts, saved
task input copies and owned-file watch snapshots derived solely from that source;
retain only unavailable-source metadata. These copies cannot become alternate
source reads. Explicit user-authored notes and separately saved reports can remain
with a missing-source notice, but are not substitutes for the deleted source.
Deleting those records and account purge remove their bodies and search projections.

## Scheduled monitoring

A watch is an owned, versioned definition that creates agent runs. It records
what to inspect, what changes matter, the authorized source scope, cadence,
IANA timezone, enabled state and notification policy.

Initial watch types:

- Selected public HTML/text URLs through the existing guarded fetcher.
- Selected owned file revisions or additions/revisions within an explicitly
  selected Project file scope. Private file checks use only the local path.

Each occurrence snapshots the sources currently authorized by the saved watch
scope. A Project-file watch can intentionally include later matching additions;
a single agent run still retains its own fixed input manifest.

The first successful check establishes a baseline. Save immutable source snapshots,
checksums, extraction version, check time and per-source coverage. Normalize known
template noise deterministically. Unchanged normalized content can skip model
comparison; changed content receives a bounded diff and evidence-linked explanation
against the user's criterion. Distinguish an observed content change from the
model's judgment about its significance.

Compare only compatible source identities and extraction/normalization versions.
Replacing a source or changing extraction rules establishes a fresh baseline or
an explicit rebaseline; it cannot manufacture a content-change alert. A criterion-only
edit can retain compatible snapshots, bound to the new definition revision.

Failed, blocked, empty or partially read sources never become "no change" and do
not replace the previous valid baseline. Advance each baseline only after its
successful snapshot/report commit. Distinguish normal changes, no change, partial
coverage and degraded checks in the UI.

Schedule defaults:

- Offer daily/weekly wall-clock schedules and bounded intervals; use the user's
  selected IANA zone, with upcoming occurrences previewed. Store execution UTC.
- A nonexistent DST time runs at the first valid instant after the gap; a repeated
  local time runs once. Test the exact library behavior before enabling schedules.
- Coalesce missed occurrences during downtime into one labeled catch-up check.
- Permit one active run per watch and at most one coalesced pending occurrence.
- Use a unique `(watch, definition revision, scheduled occurrence)` identity;
  enqueue and advance the schedule transactionally.
- Pausing/editing/deleting a watch fences affected queued work. Current-definition
  checks prevent an older run from replacing a newer definition's baseline.
- Apply capped retry/backoff and a deduplicated notice for persistent failures.

Saved recurring definitions require an explicit Create watch action. Natural
language can prefill a definition and preview its cadence; casual discussion does
not silently create one. Watches appear in Agents and their Project, with Run now,
Pause, Edit, History and Delete.

Notifications begin with a durable in-app inbox/activity badge. Agent completion,
input requests, relevant watch changes and persistent failures link to the exact
run. Unchanged checks remain in history without repeated notices. External/push
channels are a later explicit opt-in; they carry no Private source content.

Search-query watches, authenticated websites, mailbox/calendar integrations and
arbitrary external actions are outside the initial release. They can later use
the same task/schedule contracts after their source/permission behavior is defined.

## Delivery milestones

| Milestone | Deliverable | Exit condition |
| --- | --- | --- |
| 0 — Shared contracts | Source references, context manifests, lifecycle/revision rules, bounded task schema and Agents navigation design | One agreed contract connects all four features; initial limits and supported step types are explicit |
| 1 — Agents first | Working prominent Agents UI plus one useful research/document workflow, persistent plan/steps, input requests, controls, results and in-app notices | Close browser and restart backend; the task retains committed work and completes without duplicate outputs |
| 2 — Unified search | Local content search, bounded index backfill, typed targets, snippets, filters and deep navigation; semantic enhancement after identity mapping | Find content absent from titles/filenames and open the real matching message/artifact |
| 3 — Project knowledge | Manual approved entries/revisions, bounded cross-chat context, agent proposals and source/stale handling | A decision carries into a later Project chat; an agent proposal stays inactive until approved |
| 4 — Scheduled agents | Watches, timezone-aware occurrence dispatch, snapshots/diffs, baseline management and change/failure notices | Initial baseline, real change, no change, failure, downtime and duplicate wakeups produce distinct correct outcomes |
| 5 — Integrated acceptance | End-to-end Project/Agents/Search/Knowledge/Watch flows and focused recovery/load checks | The user's native-browser workflow succeeds with real sources and preserves all ownership/Private boundaries |

After milestone 0, search and knowledge storage/UI work can proceed independently
while the Agents vertical slice is built. Watches depend on reliable agent runs,
not on completion of semantic search. Deliver each milestone as a reviewable slice;
do not postpone all useful UI until the infrastructure is finished.

## Implementation touchpoints

New module and route names below are proposed, not existing interfaces.

| Layer | Planned changes |
| --- | --- |
| Application state | Add agent/knowledge/watch/notification repositories beside `app_state/projects.py`; register them in `ApplicationStore` with additive migrations |
| Execution | Add an agent coordinator/dispatcher in Audrey's lifespan; use existing pipeline/tool execution and extend shared admission for background priority |
| Source context | Add shared typed source/context manifests; extend `project_context.py` and source resolution without using model-generated paths |
| Search | Add `content_search.py`, a configured rebuildable SQLite projection/indexer, owner-scoped adapters and native message-window resolution |
| Native routes | Add `/api/agents`, `/api/search`, `/api/projects/{id}/knowledge`, `/api/watches` and unified `/api/activity`; retain watch-only `/api/notifications` compatibility. Actions use expected revisions and creation idempotency keys |
| Browser | Add Agents workspace and global Search navigation, task detail/input/result views, in-app notification state and Project Knowledge/agent/watch links |
| Configuration | Add bounded agent/search/knowledge/watch settings to canonical `config.yaml`; retain existing model selection and Private policy authority |

## Verification and rollout

For each slice, run affected hermetic tests and changed-file lint. Key failure
boundaries are:

- Two claims for one step, stale leases, crash before/after commit, lost delivery
  acknowledgement, partial file/output handover and cancellation during completion.
- Waiting for input across restart; stale answers and concurrent edits; bounded
  planner loops, retries and usage across resumed attempts.
- Owner/model revocation, account purge, source deletion or Project changes while
  retrieval/model work is in flight; delayed index writers cannot resurrect access.
- Detach a still-owned file without removing My Files access; delete a source after
  task/watch snapshots exist; delete a Project with knowledge history. Derived
  copies and delayed writers cannot bypass the relevant deletion or scope change.
- Lexical indexing backfill/update/delete correctness, hostile query syntax,
  duplicate filenames, native message anchors, missing artifacts and semantic outage.
- Conflicting knowledge revisions, inactive proposals, stale sources, Project
  isolation and bounded context with large collections.
- DST transitions, downtime catch-up, overlapping checks, schedule edits, partial
  fetches, unchanged content and duplicate alerts.
- Interactive chat responsiveness during agent work, eventual background progress,
  and Private requests making no ordinary memory/history/cloud/web calls.

Native acceptance is manual-first: start real work, leave/reconnect, answer an
input request, inspect results, find evidence, approve a knowledge proposal and
observe a controlled watch change. Hermetic pass counts do not establish model
answer quality; use task-specific success criteria and inspect actual outputs.

Implement and verify on the laptop checkout. The owner pulls and deploys on Tower
from `/mnt/user/appdata/audrey_ai_2.0`; backend/UI slices require the appropriate
`audrey`/`audrey-ui` rebuilds, and changed bind-mounted configuration requires service
recreation. Provide exact per-slice commands and required real inputs with each
handoff. The implemented Agents/Search slices require backend/UI rebuilds and backend
recreation; public research needs no upload. Existing saved content can verify Search;
upload a real document only if no suitable readable file already exists. Check a
word present in a message/file/report body but absent from its title, open its
highlighted source, then delete the source and confirm it cannot be opened again.

## Initial implementation boundaries

Use existing identity, model policies, tool declarations, file/output ownership,
Private enforcement and native application infrastructure. Additive migrations
must preserve canonical data. Existing Tax reviews, ordinary chat and Hermes'
separate tool/document workspace retain their contracts.

The first code slice is milestone 0 plus the smallest complete milestone-1 agent
workflow. Choosing an external notification channel or adding a separate worker
service does not block that slice. This plan authorizes no deployment, schedule
activation, external messages or runtime source changes by itself.
