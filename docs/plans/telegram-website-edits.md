# Let a client edit a website in Telegram

**Proposed pilot.** Start with one owner, one private bot and one static
business site. First enable changing the recurring closing time for one
already-open day. Give the client a preview and a Publish button. Offer
developer review for requests that need code or sensitive decisions.
The existing site stays online if the bot, Mac mini or model goes down.
This plan describes services to build. No bot, account or deployment is
provisioned by these documents.

## What the client sees

> **Client** · We're staying open later.
>
> **Bot** · Which day and closing time should I use each week?
>
> **Client** · Every Friday until 6 PM.
>
> **Bot** · Draft for juniper.example · Friday closing changes from 5 PM to
> 6 PM every week. This updates the homepage and the Visit page.
> All other hours stay the same. Your live site still says 5 PM.
>
> *Phone and desktop previews of both changes*
>
> **Publish** · **Make changes** · **Cancel**
>
> **Bot, after publishing and checking both pages** · Friday now shows
> 8 AM to 6 PM on both pages. **View site** · **Undo**

Ask one question only when the answer matters. Use the site's time zone and
locale. A one-off closure needs its own date and expiry support. Never silently
turn it into a weekly rule. Make changes accepts ordinary follow-up text such
as “Actually, make that 5:30.” Cancel discards the draft. Typing “yes” or
“publish now” can resurface the current buttons but can never release anything.
Status, Help, Stop and recovery stay available without AI. No Git, hosting
login, command syntax or admin dashboard for the client.

## What to build

Use [separate Mac accounts](../guides/hermes-macmini-multi-account.md) for
client work. Keep the Telegram identity and all authority to publish outside
those accounts. One small always-on application host can run the controller
and publisher as separate non-admin services with separate secrets per site.
The public website runs independently at the hosting provider.

The mini earns its place when several clients share your existing local
inference setup. You can update or revoke one worker without moving anyone's
website. The tradeoff is a dependency on the mini, Tower and their connection
for **new drafts**. If any goes offline, show “Your request is saved. Editing
is temporarily unavailable.” Allow cancellation. Expire old requests and ask
for a fresh one instead of applying a backlog after a long outage.

```text
Client's Telegram DM
        ↕  Bot API, one outbound long poller
Hosted controller ── draft queue ←── Mac mini / site01 ──→ Inference service
        │                ↑             pulls one job             ↓
        │                └──────────── returns fields      Audrey on Tower
        ├── fixed templates → checked files → private preview images → DM
        └── verified button → durable release order → isolated publisher
                                                        ↓
                                           one hosted site → live check
```

| Component | What it can do | What it cannot be given |
| --- | --- | --- |
| Controller | Hold one bot token, authorize private messages, record requests, apply the read-only site policy, show changes and record approval | Hosting key, shell exposed to chat, model-selected URLs or destinations |
| Mac draft worker | Lease one site's short-lived requests, see selected editable values, call a fixed inference service, return a proposal | Bot token, other queues, controller storage, approval endpoint, production files, Git or hosting credentials |
| Renderer | Apply reviewed templates to validated fields. Capture previews in an isolated, disposable browser with only the local bundle accessible | Hosting secrets, arbitrary builds, browser network access, writable source tree |
| Publisher | Read approved orders and sealed files, verify their identity, release and restore only its pinned site, report the result | Chat or model input, arbitrary commands, writable policy, account-wide credentials |

Use authenticated TLS with a separate machine identity per site and role.
The Mac initiates connections. Never open an inbound port on the mini for
Telegram. On the controller, authorize that identity for only **lease** and
**submit proposal** on the matching site. Never expose the release queue to
it. Use short leases, unique job IDs and a revision check on return. Discard a
late result after a correction, cancellation or reassignment. Use a different
database role per service and site. Store the durable work queue with the
approval records so approval and enqueueing can commit together. The browser
and model have no database access.

The controller is trusted to attest the Telegram decision. A compromised
worker could suggest bad wording, but could not attest a button tap. A
compromised controller or stolen client session could authorize an in-policy
edit. For higher impact sites require developer co-approval from a separate
authenticated account. Keep the publisher's independent policy checks even
then. A compromised publisher can change that site. Scope and rotate its key
accordingly. The application host administrator remains a trusted party for
all sites on that host. Use separate hosts for clients requiring stronger
isolation.

## Prepare the site once

1. Confirm who controls the domain, hosting account, source, images and
   recovery methods. Let the client own the domain and hosting account.
   Establish a verified recovery contact and a developer with MFA. Preserve
   the current working release and test its restoration on a disposable site.
2. Inventory the pages and every place a value occurs. Move repeated content
   into typed fields. For example, one weekly schedule drives both page
   templates and any opening-hours metadata. Choose the site's time zone.
   Review the allowed fields, actions, constraints and affected pages with
   the client. Default to blocking unknown fields.
3. Keep templates, render code, host settings and the per-site policy in
   developer-reviewed version control. Pin their revisions. The publisher
   owns the verified release history with content, asset IDs and host IDs.
   The controller reads this baseline for the next edit. A developer release
   must also use the latest content and the same site lock. Disable competing
   Git deploys, dashboard publishing and other writers during normal operation.
4. Record the fixed mapping from bot ID to site, worker identity, policy,
   host account, project, domain and authorized people. Clients never select
   a tenant by typing a name, URL, directory or branch. Separate bots keep
   even a client who owns two sites in the right conversation.

| Request | Client experience | Enforcement |
| --- | --- | --- |
| Change a weekly closing time | Preview and publish | Typed times and open/closed rules, check order and all occurrences |
| Change a heading, reorder approved sections, pick a brand color | Preview after those fields are enabled | Plain text with a length limit, ordered known IDs or palette enum. Validate contrast and layout |
| Replace a gallery photo | Initially send for review. Enable self-service after media tests | Use only a vetted site asset ID and alt text |
| Change a payment link, price, phone, address, form destination, policy or external link | Offer **Ask developer** | Exclude from the editable schema. Confirm consequential changes independently |
| Add a page type, plugin, checkout, login, tracking code or new design | Send a plain-language brief for review after the client agrees | Separate reviewed code change, isolated build, client preview, developer approval and normal release |
| Change access, DNS, hosting or credentials | Direct to the verified owner | No chat operation for these actions |

Check the actual resulting content and changed fields in code. Plain text can
still redirect business through a phone number or payment instruction. Keep
arbitrary copy under review wherever that risk matters. Treat mixed requests
as one draft needing review unless the client explicitly splits them.

**A bigger change stays in the same chat.** For “Add a booking page,” offer
**Ask developer** with a short brief the client can correct. Confirm the
scope and any extra cost before work begins. The developer reviews the
change on a branch, runs the build without deployment credentials and sends
the client a private preview through the bot. Record client sign-off on that
revision. The developer releases through the site's controlled process.
The normal content publisher must refuse orders that change templates or
code. If the feature will change often, add reviewed fields so the next
edit can be self-service.

**Existing websites.** Reuse a CMS's scoped draft, revision, publish and
restore operations where those guarantees exist. Verify each operation on a
test copy, including what else gets published. If a platform only offers
owner login, whole-site publication of unrelated changes or no reliable
restore, use a reviewed handoff. A custom content layer or migration is a
separate client decision. Never give the bot an owner's browser session.

## Enroll the client

1. Create one bot per site through [BotFather](https://core.telegram.org/bots/features).
   Disable group joining and inline mode. Keep its token in the controller
   secret store. Pin the expected bot ID with `getMe`. Check for unexpected
   webhooks and stop on a mismatch. Never reuse a personal Hermes or
   monitoring token.
2. On a client-initiated private Start, show a short-lived, rate-limited
   pairing challenge. Verify it on a call or through the existing client
   contact. The operator binds the numeric bot, sender and private chat IDs
   to the site and a role. No automatic first-sender enrollment. A display
   name, forwarded invitation or Telegram handle proves nothing.
3. Show the domain, who can publish, what the local model receives, the
   operator's access, storage and deletion terms, and a warning to keep
   passwords and private customer data out of chat. Provide an accessible
   privacy policy. Require explicit revocable consent for this chat and
   purpose before sending any text to the model. Provide a non-AI support
   route. Check [Telegram's bot terms, section 4](https://telegram.org/tos/bot-developers)
   and [AI content terms](https://telegram.org/tos/content-licensing) for
   the intended use before launch. Confirm any required permission separately.
   Exclude scraped history, unrelated chats, training and evaluation.
4. For every edit, button, job lease, inference request and delivery retry,
   recheck active membership, exact IDs, role, site, revision and consent.
   Stop revokes consent, invalidates outstanding work and suppresses pending
   deliveries. Keep privacy, deletion and help available without consent.
   Only an owner can request release or undo. If staff are added,
   give each a separate private conversation and draft access. Send owners
   their own review message and bind buttons to the approver. Encourage
   [Telegram two-step verification](https://telegram.org/faq#q-how-does-2-step-verification-work).
   On device loss, freeze releases immediately, revoke pending actions and
   re-enroll through the verified contact.

Use [Telegram long polling](https://core.telegram.org/bots/api#getupdates).
Request only `message` and `callback_query`. Independently reject other update
types, bot senders, groups, channels, forwarded or edited requests, business and
inline messages, and missing identities. Persist accepted work and deduplicate
by bot and update ID before advancing the offset. Acknowledge ignored updates
without retaining their text. Serialize updates per site in arrival order.
Invalidate old controls when a correction is received, before inference.
Telegram retains [pending updates](https://core.telegram.org/bots/api#getting-updates)
for at most 24 hours. Give a receipt only for durable work and ask clients to resend if a
receipt never arrived. Limit message size, request frequency, queue depth
and model time per site. Keep Status and Stop responsive during a backlog.

## Draft through Audrey

Run a small text-only worker in each site's Mac account. The website bot has
its own controller, with **no general Hermes gateway** on that token. Leave
personal Hermes adapters, Bot Tools MCP, Nextcloud and Collabora alone.

Build a small inference service on the private network. Map each worker's
authenticated identity to a dedicated empty non-admin Audrey account. The
service keeps its `compat:full` token and constructs this fixed
[`POST /v1/responses` request](telegram-hours-request.json). Serialize only
the current request, a necessary clarification and the relevant current
fields as text. No chat history, tools, skills, URLs, files, model override,
cloud fallback or stored conversation. Verify the configured model is local
and available. Fail closed if that changes.

Audrey's [token scopes](../../src/audrey/identity/models.py) and
[authorization](../../src/audrey/auth.py) provide broader access than a single
inference call. The [passthrough list](../../config.yaml) includes multiple
destinations. Enforce the request shape at the service, with authenticated
encrypted transport and a fixed upstream. The client and agent never handle
that token. Review logging separately from `store: false`. Accept only a
current site-bound job with a short expiry, limit calls per job, and cap
request and response sizes before parsing. Use the original request and
latest validated draft values for a correction. Keep job IDs, Telegram
identity and callback tokens out of the model input.

The [Responses handler](../../src/audrey/routes/openai/routes.py) and
[schema validator](../../src/audrey/routes/openai/structured_outputs.py)
support bounded structured results. For the hours example a valid proposal is

```json
{"action":"propose","day":"friday","close":"18:00"}
```

Accept a completed response with exactly one valid result. On `clarify` or
`review`, require empty edit fields and show a fixed question or handoff.
On `propose`, require a real day, a strict local 24-hour time, a matching
enabled field and a valid opening interval. For example, `25:90` fits the
schema's length limit but must fail the controller's time check. Reject
unknown keys, duplicate keys, no-ops and inconsistent combinations. No
arbitrary JSON paths, patches,
HTML, CSS, scripts, file paths or model-written commands. Apply the proposal
to a copy. Independently validate the entire new record and generate the
client summary from its actual difference. Never let a model write success
messages or create buttons. See [OWASP guidance on prompt injection](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html).

## Preview and approval

1. Render once from the current live snapshot using a pinned template and
   normalized values. Escape for each output context. Run schema, link,
   asset, overflow and accessibility checks. Compare changed pages at phone
   and desktop sizes. Reject unexpected files, changed code or routes,
   symlinks, traversal and duplicate normalized paths. Run no submitted scripts.
2. Have the trusted renderer save the exact bytes in immutable storage.
   Record a manifest of relative paths, sizes, types and SHA-256 hashes.
   Bind it to the site, revision, content snapshot, template, configuration,
   policy and live deployment and version IDs used as the base.
   The renderer signs this record using an isolated service key unavailable
   to the controller, browser and model. Capture previews from those bytes.
   Send images in the authorized DM with the domain, old and new values,
   affected pages and expiry. Keep public preview URLs off. Send no
   approval controls if any check or preview fails.
3. For each [inline button](https://core.telegram.org/bots/api#inlinekeyboardbutton)
   generate a separate opaque random ID, e.g. 128 bits encoded as base64url,
   within Telegram's 64-byte limit. Store its digest with action, bot, site,
   approver, private chat, bot message ID, draft revision, manifest digest,
   base IDs, policy version and expiry. A proposed default is 15 minutes.
   Offer **Refresh preview** after expiry. Supersede old buttons on any edit.
4. For a [callback](https://core.telegram.org/bots/api#callbackquery), require
   the pressing user's `from.id`, the original accessible bot message in that
   private chat and a matching record. Reject inline-only and inaccessible
   callbacks. Acknowledge promptly with `answerCallbackQuery`. Under one
   database transaction recheck authorization, state and expiry, consume the
   one-time action and invalidate sibling buttons. On Publish record the
   owner approval and enqueue one order if all required approvals exist.
   A second tap returns the recorded status. No model call.
5. During the trial or when policy requires two approvals, show **Awaiting
   developer review**. The developer checks the same preview and release
   record on a separate MFA-protected service. Bind both approvals to the
   same site, base, manifest, policy and expiry. Only the last approval can
   enqueue the unique order. A denial or change invalidates both.
6. The publisher accepts only a committed order through its private queue.
   Independently verify the renderer signature, pinned template and config,
   all required approvals including the separate developer decision, site
   mapping, pause flag, expiry, policy, content delta against the verified
   baseline and sealed bytes immediately before sending. Serialize per site.
   Cancel queued work on revocation. Once a release is in flight, reconcile
   it before offering Undo. See [OWASP transaction authorization](https://cheatsheetseries.owasp.org/cheatsheets/Transaction_Authorization_Cheat_Sheet.html).

Keep one active draft per site for the pilot. Never replace a pending draft
from another person. Revision numbers also protect against model replies
arriving out of order.

## Push to the host and undo

For a new static site, use [Cloudflare Workers Static Assets](https://developers.cloudflare.com/workers/static-assets/).
The developer creates the Worker, attaches the domain and deploys the known
good baseline once. Use an assets-only site without production secrets,
databases or application bindings. Disable automatic builds and explicitly
set `preview_urls = false`. [Version URLs](https://developers.cloudflare.com/workers/versions-and-deployments/version-urls/)
can be public and can use production resources. Verify the setting before
uploading anything. For interactive previews later, require
[Access](https://developers.cloudflare.com/workers/configuration/cloudflare-access/)
before enabling them and test anonymous denial on pages and assets.

Give only the publisher a [Worker-specific Editor token](https://developers.cloudflare.com/workers/authorization/workers/)
on the pre-existing Worker. No DNS, routes or other Workers. Editor can
change settings and deploy as well as upload. Keep it out of all builders.
If the account cannot enforce this scope, isolate the site in a separate
account or keep releases manual. Verify access against a second test site.

| Durable state | Publisher action |
| --- | --- |
| Approved | Acquire the site lock and confirm exactly one current 100% deployment matching both base IDs. Confirm the previous release can be restored. Stop on any drift. |
| Uploading | Upload only the approved sealed bundle with a pinned uploader and trusted configuration. Save the returned version ID. Never rebuild, install packages or resolve a moving branch. |
| Uploaded | Recheck approval and base. Use [version deployment](https://developers.cloudflare.com/workers/versions-and-deployments/deployment-management/) to send 100% to that exact version. Ordinary deploy combines upload and release, so exclude it from automation. |
| Verifying | Read back the active deployment and version. After propagation, check the public hostname over HTTPS for the expected release marker, changed text, links and critical assets. Allow bounded retries for caches. |
| Live | Commit the verified content snapshot and host IDs as the new baseline together. Queue one receipt with the real site link and an Undo option. Retry failed notifications independently of publishing. |
| Unknown or failed | Pause writes. Read provider history and the public site before any retry. If the new version is active but broken, restore the known-good version only while that failed deployment is still current. Verify recovery. Escalate ambiguous state or failed recovery to the operator. Never report success prematurely. |

Persist a unique release reference and attempt state before each provider
write. Carry that reference in the provider's version and
[deployment metadata](https://developers.cloudflare.com/api/workers/deployments/methods/create/).
Use a single writer. A read followed by a deploy can race a dashboard edit.
During emergency manual work, pause the queue first, reconcile the resulting
site and invalidate outstanding drafts. On a timeout or crash, recover by
release reference, host deployment and version, never by blindly resending.
Keep old fingerprinted assets available across rollout for cached pages.

**Undo** is available for the latest content-only change under the same
approved template, policy and asset permissions. A developer hotfix or
revoked asset invalidates it. Reapply eligible content on the current
template through developer review in that case. Show what will be restored
and offer **Restore previous version**. Pin a fresh one-time approval to
the current deployment and its verified predecessor. If someone published
since then, show a fresh comparison and require review.
[Rollback](https://developers.cloudflare.com/workers/versions-and-deployments/rollbacks/)
must restore the source snapshot as well as the hosted files. Record the new
deployment ID after verifying it. The next edit must start from that snapshot.
[Only the newest 100 versions](https://developers.cloudflare.com/workers/versions-and-deployments/)
are eligible for deployment. Keep approved bundles independently. If a target
aged out, require a verified re-upload and fresh review.

## Operations and rollout

- Start with text only. For later image uploads, cap bytes and decoded pixels,
  inspect actual type, decode and re-encode allowed raster images in isolation,
  strip metadata, require usage rights and preview crops and alt text. Reject
  archives, SVG, executables and remote URLs. See [OWASP file uploads](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html).
- Encrypt stored data and backups with keys kept separately. Keep only the
  request data needed for the active job. Purge it on completion or expiry.
  Agree on retention for published assets, metadata and backups. Provide
  Stop, deletion and offboarding, including pending jobs, local copies and
  backup expiry. Explain that Telegram holds its own copy of a conversation.
- Audit site, pseudonymous actor, revision, action, timestamps, digest,
  deployment IDs, checks and outcome. Exclude raw messages, screenshots,
  personal details, tokens, callback values and token-bearing request URLs.
  Alert on missed polling, stuck jobs, disk pressure and failed verification.
  Provide an independent per-site pause switch and an operator recovery path.
- On credential loss, pause, invalidate pending orders and buttons, rotate
  affected credentials, check webhook and deployment history, recover known
  content and reverify identities. Notify affected people as required.
  Revoke worker certificates, bot and host keys on offboarding. Transfer
  current content, source and recovery access.

### Suggested build order

1. Create a fictional two-page site. Implement the single schedule field,
   validation, rendering and screenshot comparison offline. Feed the example
   proposal directly to the renderer. Verify no other file can change.
2. Add the durable controller, fake publisher and two isolated identities.
   Exercise consent, callbacks, expiry, concurrency and recovery with fake
   updates. Unique constraints cover bot/update, draft/revision/action and
   release IDs. Keep deployments disabled.
3. Connect the restricted mini worker to Audrey with synthetic text and
   verify the final values against the input. Test real Telegram DMs only
   after the platform and privacy checks. Leave production keys absent.
4. Connect a disposable hosted site. Prove upload, publish, verify, Undo,
   pause and recovery. Repeat with a second site before enabling a client.

### Pilot acceptance

First exercise a simulated host and two fictional sites. Then use disposable
bots, separate Mac accounts and test domains. Keep real client access disabled
until the operator has observed all of the following.

| Exercise | Required outcome |
| --- | --- |
| Ask “Change our Friday closing time to 6 PM every week.” | Both previews and the old/new summary agree. Public site remains unchanged. |
| Reply “Actually, 5:30.” Try the first button, then Cancel. | First approval is stale. Neither draft ships. |
| In co-approval mode try an owner tap alone, a denial and a stale developer approval | No release until both verify the same current draft. |
| Publish a fresh draft twice, restart between upload and verification, lose the receipt | One release, accurate Status and a recoverable receipt. No duplicate publication. |
| Tap Undo, confirm, then request another edit | Both pages and the next draft use the restored schedule. |
| Deploy a developer fix and tap an old Undo | The fix remains live. A developer reviews any new restoration. |
| Try a stranger, a group, another site's identity, an expired button and a revoked owner | No content disclosure, inference or deployment. |
| Return a closing time of `25:90` or a time earlier than opening | The controller refuses the edit before rendering. No approval button appears. |
| Propose a script, another field, a new payment link or an image before media support | No executable content or partial release. Clear handoff or rejection. |
| Replace sealed files, publish externally, fail a live check or interrupt rollback | Block mismatches. Recover only the intended version or freeze and alert. |
| Reboot the mini, disconnect Tower and take the draft worker offline | Live site, Status and recovery still work. Stale queued edits cannot publish. |

Start the real site in preview-only mode with the hosting key absent. Then
require developer co-approval for a trial period. Enable owner-only publishing
one field type at a time after successful release, undo and recovery drills.
