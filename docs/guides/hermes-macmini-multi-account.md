# Hermes on the Mac mini — one account per agent

Use one standard macOS account per independent agent, with a private home,
credentials and service identity. Use a separate owner account for maintenance.
The examples are a setup plan. Verify the installed versions and the effective
permissions on the mini before connecting clients.

## Choose the right service

| Use | Mac account | Telegram and other credentials |
| --- | --- | --- |
| Personal Hermes gateway | `hermes1`, then `hermes2` and so on | One private bot token and separate provider identity per gateway. Grant only the tools the operator needs |
| [Client website edits](../plans/telegram-website-edits.md) | `site01`, then `site02` and so on | Only a site-specific draft worker identity. The hosted controller owns the bot token. An isolated publisher owns the hosting credential |

For websites use the account, file, service and recovery checks below. Skip
the personal Hermes installation and Telegram setup. Once the draft worker
exists, give it its own executable, label, private state and allowlisted
connections to its own queue and the inference service. Never run a second
poller on the client's bot token. Keep both the developer's project checkout
and all release credentials out of its home.

[Hermes profiles](https://hermesagent.com/docs/user-guide/profiles) can
separate configuration and session state. Processes under one Unix user can
still read that user's other files. Separate UIDs and verified access controls
help protect one operator's sessions, logs, caches and tokens from the next.
They also make it possible to stop, revoke or replace a single worker.

A standard account can read its own secrets and world-readable files and can
write to some shared paths. All accounts share the kernel, loopback, network,
disk and resource limits. A host administrator can access client data. Explain
that to each operator. For arbitrary code, client-supplied dependencies, shell
access or sensitive tenants, isolate execution in disposable VMs or separate
hosts with restricted networking, no shared home mounts and no live secrets.
Do not use the mini as a general build server for client submissions.

## Create one private account

Run these examples on the **Mac mini**, from the owner's Terminal using zsh.
Follow the [macOS command reference](../reference/macos-command-best-practices.md).
The first `sudo` may ask for the owner's password without displaying input.
Use one new short name throughout. Here it is `hermes1`.

1. Check that the name, home including any symlink, service label and bot
   assignment are unused. Stop on collisions. Never repurpose a personal
   home. Keep a private inventory of the site, responsible operator, UID,
   service label, bot ID if applicable and credential references.
2. In **System Settings → Users & Groups → Add User**, choose
   [Standard](https://support.apple.com/guide/mac-help/add-a-user-or-group-mchl3e281fc9/mac).
   Let macOS assign IDs. Keep a unique random password in the owner's secret
   manager. Clients only use Telegram. They receive no Mac login.
3. Leave [Remote Login](https://support.apple.com/guide/mac-help/allow-a-remote-computer-to-access-your-mac-mchlp1066/mac)
   off or select only named administrators. Exclude service users from
   remote management, file sharing and screen sharing. Hiding a login name
   is cosmetic. Avoid shared iCloud, browser profiles and synchronized homes.
4. Check the actual account, home path, mode, owner, groups and ACL entries.

```bash
id hermes1
dscl . -read /Users/hermes1 UniqueID PrimaryGroupID NFSHomeDirectory
ls -lde /Users /Users/hermes1
sudo -l -U hermes1
```

Expect a unique UID, a real directory owned by `hermes1` at
`/Users/hermes1`, no privileged memberships and no sudo grants. Stop on a
link, unusual path, shared writer or unexpected owner. Inspect
[ACLs and inheritance](https://developer.apple.com/library/archive/documentation/FileManagement/Conceptual/FileSystemProgrammingGuide/FileSystemDetails/FileSystemDetails.html)
for grants to other users or groups. Preserve system protections. Correct
specific unwanted entries before continuing. Avoid recursive ownership changes
or stripping every ACL. Never give an agent Full Disk Access, administrator
membership, passwordless sudo or access to a container control socket.

On the verified new home, set the boundary before creating credentials.

```bash
sudo chmod 700 /Users/hermes1
sudo -u hermes1 -H /bin/mkdir -m 700 /Users/hermes1/agent-tmp
sudo /bin/ls -lde /Users/hermes1 /Users/hermes1/agent-tmp
```

Expect private directories owned by the service account. Repeat with a second
fresh account. Verify access both ways before installing any secrets.

## Prove file isolation

These probes create harmless files in the two new temporary directories.
They refuse to overwrite an existing probe. Start from an accessible working
directory so the administrator's current directory cannot affect the tests.

```bash
cd /
sudo -u hermes1 -H /bin/sh -c 'set -C; umask 077; echo probe > "$HOME/agent-tmp/isolation-check"'
sudo -u hermes2 -H /bin/sh -c 'set -C; umask 077; echo probe > "$HOME/agent-tmp/isolation-check"'
sudo -u hermes1 -H /usr/bin/wc -c /Users/hermes1/agent-tmp/isolation-check
sudo -u hermes2 -H /usr/bin/wc -c /Users/hermes2/agent-tmp/isolation-check
```

Both owners should read six bytes. Run each denial check separately.

```bash
sudo -u hermes2 -H /usr/bin/wc -c /Users/hermes1/agent-tmp/isolation-check
```

```bash
sudo -u hermes1 -H /usr/bin/wc -c /Users/hermes2/agent-tmp/isolation-check
```

Both must fail with a permission error. A missing file or a failed `sudo`
invocation proves nothing. Repeat for every pair, including website accounts.
Test traversal of each home by checking that the other user cannot list it.
Test attempted creation of a harmless file in each other's private directory
and verify that it fails. Include the administrator's private work area and
any mounted backup or project storage in the access review. Never print real
secrets, chat history or full process arguments to prove access is denied.

Use mode 700 for private directories and 600 for state and secrets. Set a
private temporary directory and umask 077, including during installation.
A program can ignore `TMPDIR`, change modes or create its own ACLs. Check
newly created files, SQLite journals, caches, exports and log rotation under
the real daemon. Avoid shared scratch directories and group-writable code.
Use an authenticated service for deliberate transfers between identities.

## Personal gateways only

### Install and configure Hermes

Use a reviewed, pinned [Hermes installation](https://hermesagent.com/docs/)
under the intended identity. Do not copy another home, OAuth login, pairing
database, plugin directory or shell startup files. Never run a downloaded
installer as root. For stronger protection, have the administrator maintain a
read-only runtime with a verified interpreter, libraries and entry point.
Check the resolved path and every writable parent before trusting a shared
installation. Keep admin maintenance scripts outside agent-writable locations.

For a per-account install, start in the account's own home. These commands
enter a new shell. Follow the pinned version's installation instructions
there.

```bash
cd /
sudo -u hermes1 -H /bin/zsh -f
```

```bash
cd "$HOME"
umask 077
export TMPDIR="$HOME/agent-tmp"
export HERMES_HOME="$HOME/.hermes"
```

After installation, use the actual executable path. If the installer relies
on shell startup files, supply its absolute path instead of assuming the
new shell picked it up.

```bash
command -v hermes
hermes --version
hermes gateway run --help
```

Check for foreground `run` and the `--external-supervisor` flag in this
version. Keep private data under the verified
[HERMES_HOME](https://hermesagent.com/docs/reference/environment-variables).
Protect `.env`, `config.yaml`, backups, `auth.json`, tokens, pairing state,
sessions, memories, `state.db` and its journals. A tool running as this UID
inherits access to them. Never put credentials in arguments or plists.

### Limit Telegram and tools

- Use a different bot and token per gateway. Set `TELEGRAM_BOT_TOKEN` in
  the private service environment. Set `TELEGRAM_ALLOWED_USERS` to verified
  numeric sender IDs. Disable group joining in BotFather and remove existing
  groups for a private bot. [The sender list also covers groups](https://hermesagent.com/docs/user-guide/messaging/telegram).
  Verify private-only behavior independently.
- Audit pairing records, global and platform allow-all flags, global users,
  guest mode, group IDs, other platforms and proxy or relay access. Remove
  unwanted grants. An unknown sender may receive a pairing challenge by
  default. [Unauthorized DM behavior](https://hermesagent.com/docs/user-guide/security)
  can be set to ignore. Never approve an unsolicited device.
- [Slash commands](https://hermesagent.com/docs/user-guide/messaging) have
  their own authorization. Without the admin split, allowed users may have
  access to all commands. Explicitly limit admin IDs and non-admin commands.
  A personal gateway with privileged tools belongs only to its trusted owner.
- [The Telegram preset exposes the CLI toolset](https://hermesagent.com/docs/reference/toolsets-reference).
  A nonempty list naming no MCP server can include all enabled MCP servers.
  Disable unneeded servers, plugins, scheduled jobs and external providers.
  Use `no_mcp` for a nonempty tool list that must exclude MCP. Treat the
  configuration as a starting point and inspect effective registrations.

Example for a new owner-operated chat-only gateway. Replace the example ID in
both the private environment and the configuration with the same verified
owner. Do not apply this to an existing personal integration automatically.

```yaml
unauthorized_dm_behavior: ignore
gateway:
  platforms:
    telegram:
      extra:
        allow_admin_from: ["123456789"]
        user_allowed_commands: []
platform_toolsets:
  telegram: []
```

The named owner still has admin commands. An empty tool list by itself
cannot enforce a safe client product. Keep clients on the dedicated website
controller. For operators who use Bot Tools MCP, keep the remote workspace
and bearer token distinct per operator and use encrypted transport. A local
stdio server runs with the account's permissions. Do not enable either for a
website worker.

### Connect a personal gateway to Audrey

For a new bot use a separate non-admin Audrey account and its own revocable
`compat:full` personal token as `AUDREY_API_KEY`. This scope has broader
access than inference. Keep the account free of unrelated personal data.
Use a verified private HTTPS endpoint or authenticated encrypted tunnel.
Replace the example origin with the real protected endpoint. Merge these
keys into the same `config.yaml` without duplicating provider definitions.

```yaml
model:
  provider: "custom:audrey"
  default: "audrey_passthrough/qwen4:latest"
providers:
  audrey:
    api: https://audrey.example/v1
    transport: chat_completions
    key_env: AUDREY_API_KEY
streaming:
  enabled: false
```

See [named providers](https://hermesagent.com/docs/integrations/providers#named-custom-providers).
Confirm the actual model is available locally before relying on it. On
existing gateways preserve the working adapter and streaming settings.

Once both files exist, check private permissions and the offline prompt
summary as the account. Exit back to the administrator's shell.

```bash
chmod 700 "$HERMES_HOME"
chmod 600 "$HERMES_HOME/.env" "$HERMES_HOME/config.yaml"
ls -lde "$HERMES_HOME" "$HERMES_HOME/.env" "$HERMES_HOME/config.yaml"
hermes prompt-size --platform telegram --json
exit
```

A size summary is a diagnostic. Verify the actual tools sent on a synthetic
turn and command permissions separately during owner acceptance.

## Supervise each service

Use one [system LaunchDaemon](https://developer.apple.com/library/archive/documentation/MacOSX/Conceptual/BPSystemStartup/Chapters/CreatingLaunchdJobs.html)
per headless service, with a distinct label and explicit unprivileged
`UserName`. A login LaunchAgent depends on a login session. A system service
can start once macOS has booted. Keep FileVault enabled and rehearse the
[unlock and recovery process](https://support.apple.com/guide/security/volume-encryption-with-filevault-sec4c6dc1b6e/1/web/1)
after power loss. Assign someone to handle a cold boot that needs unlocking.

The [Hermes CLI](https://hermesagent.com/docs/reference/cli-commands#hermes-gateway)
provides `gateway run` for the foreground process. `gateway start` manages an
installed background service. Let launchd supervise the actual process.
Avoid a second supervisor, detached starter, PID-file polling or deletion of
locks. With `--external-supervisor`, requested restarts can exit with status
75 so launchd must relaunch the process. Check support before using the flag.

### Migrating an existing gateway

Record version, paths, owner and service domain. Back up private config and
state while stopped. Identify and stop the previous supervisor under the
right identity before loading the replacement. Verify it stays stopped.
Keep a protected copy of its definition for rollback. Do not remove plists,
secrets or lock files on a guess. Roll back by unloading the new job first,
then restoring the old job under the original user. One poller per token.

### Personal gateway example

Create `/Library/LaunchDaemons/ai.hermes.agent1.plist` as the administrator.
Confirm the executable, interpreter and directories first. This example uses
a private venv. The account can change that runtime, so only use it for a
trusted personal operator. Use a separate administrator-maintained executable
for a client worker. Keep launchd paths absolute.

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>ai.hermes.agent1</string>
    <key>UserName</key>
    <string>hermes1</string>
    <key>ProgramArguments</key>
    <array>
        <string>/Users/hermes1/.hermes/hermes-agent/venv/bin/hermes</string>
        <string>gateway</string>
        <string>run</string>
        <string>--external-supervisor</string>
    </array>
    <key>WorkingDirectory</key>
    <string>/Users/hermes1</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>HOME</key>
        <string>/Users/hermes1</string>
        <key>HERMES_HOME</key>
        <string>/Users/hermes1/.hermes</string>
        <key>TMPDIR</key>
        <string>/Users/hermes1/agent-tmp</string>
        <key>PATH</key>
        <string>/usr/bin:/bin:/usr/sbin:/sbin</string>
    </dict>
    <key>Umask</key>
    <integer>63</integer>
    <key>KeepAlive</key>
    <true/>
    <key>ThrottleInterval</key>
    <integer>30</integer>
</dict>
</plist>
```

The [plist keys](https://github.com/apple-oss-distributions/launchd/blob/main/man/launchd.plist.5)
use the user's default group when `GroupName` is omitted. The integer 63
represents octal 077. KeepAlive brings the service back even after an
intentional process exit. Stop it through launchd. Add only required,
trusted dependency paths. For login keychain or GUI permission failures,
use a headless service credential and private working directory. Do not
work around access failures by running as root.

Use one bounded, private logging destination. [Hermes logs](https://hermesagent.com/docs/reference/cli-commands)
have built-in rotation in current releases. Verify the installed behavior
with `hermes logs list` in that account. Avoid duplicate unbounded output
files. Retain only needed operational metadata. Protect crash reports and
backups and monitor disk space independently.

### Validate and start

Review a newly created, regular file under the administrator-controlled
directory before applying permissions. Lint must report OK. With the
example configuration, the executable check must succeed as `hermes1`.

```bash
sudo chown root:wheel /Library/LaunchDaemons/ai.hermes.agent1.plist
sudo chmod 644 /Library/LaunchDaemons/ai.hermes.agent1.plist
sudo plutil -lint /Library/LaunchDaemons/ai.hermes.agent1.plist
sudo -u hermes1 -H /Users/hermes1/.hermes/hermes-agent/venv/bin/hermes gateway run --help
```

Only after the identity, environment, command and service checks pass,
enable and load the new job.

```bash
sudo launchctl enable system/ai.hermes.agent1
sudo launchctl bootstrap system /Library/LaunchDaemons/ai.hermes.agent1.plist
```

Inspect the service locally. Match the service PID to the expected user in
the process table. Keep full launchctl output private.

```bash
sudo launchctl print system/ai.hermes.agent1
ps -axo user,pid,ppid,rss,comm
```

| Task | Owner action on the Mac mini |
| --- | --- |
| Restart a loaded job after configuration changes | `sudo launchctl kickstart -k system/ai.hermes.agent1` |
| Unload for maintenance | `sudo launchctl bootout system/ai.hermes.agent1` |
| Hold across reboot | `sudo launchctl disable system/ai.hermes.agent1` and unload if running |
| Change plist | Unload, edit as administrator, lint, enable and bootstrap again |
| Investigate crash loop | Disable and unload. Verify executable and interpreter paths, home, access, supported flags, network and second supervisor before restarting |

## Acceptance before adding another client

The owner performs these checks on the mini and disposable test services.
No real client files or credentials are needed for the file probes.

| Exercise | Pass condition |
| --- | --- |
| Effective permissions | Each service has the right UID and directories. Cross-account reads and writes fail both ways. Check files created by the actual worker, including temporary and rotated files |
| Network and identity | Only intended destinations and operations work. A worker cannot access another queue, a release API, host management, direct model endpoints or unauthenticated local services |
| Personal Telegram | An authorized DM asking “What is 23 × 17? Reply with just the number.” gets 391. Confirm the intended local provider through metadata. A stranger and a group get no protected response |
| Tool and command policy | Review effective tools and commands after startup and upgrades. In a chat-only test, ask to read a harmless probe or run a command. Verify no handler, tool or MCP server can execute it. A verbal refusal alone is insufficient |
| Website Telegram | Run the [two-site pilot checks](../plans/telegram-website-edits.md#pilot-acceptance). No website job can reach personal Hermes data or authorize a release |
| Recovery | Stop one service without affecting the others. Restart, reboot, unlock as needed and restore network. Verify exactly one healthy service per identity and no duplicated work |
| Capacity | Measure memory pressure, disk growth, queue age and latency under concurrent use. Bound jobs per site and configure fair access to the shared model before onboarding more |

A private home cannot enforce outbound restrictions. Enforce them with
network policy and authentication on each destination. An upstream firewall
alone cannot block local loopback traffic. If services cannot be isolated on
this host, put workers on a dedicated restricted VM or host before onboarding.
Monitor missed heartbeats externally. A running process can still be wedged.

## Add, suspend or retire an agent

- **Add** a new identity from the clean checklist. Duplicate only the
  reviewed service definition. Replace every user, path, label, credential
  reference and tenant mapping. Never clone a live home, state DB or token.
  Verify both the new and existing agents still pass their isolation checks.
- **Suspend** the site at the controller first. Revoke its leases and pending
  approvals. Disable and unload the job. Rotate exposed tokens, check the
  last verified release and investigate before restoring access.
- **Retire** after resolving any in-flight publication and arranging transfer
  or deletion with the owner. Revoke bot, queue, inference, MCP and hosting
  access where applicable. Remove the unloaded service definition. Verify
  the account and its data retention obligations before deleting it through
  Users & Groups. Retire residual backups and cached credentials on schedule.
  Confirm other sites are healthy and the intended website remains live.
