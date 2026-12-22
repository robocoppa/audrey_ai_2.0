```text
###########*:    ::.     :--:......:     :*###################################
###########:     ..    .---:.           ::-+##################################
##########=           .:..:.              . :=################################
##########-         ..:--==-    .. ...        -*##############################
##########:         .:-+==-.    . ....         =##############################
#########*.       ..:==++=:..  ..:::...:....:::+##############################
##########+        .:-==-::---:...  .=***=:......+############################
##########-          .:-==------::::-=*###+:-.:- .############################
##########-         .-*##*+*##***#***######*+=:--+############################
##########+        .=*###++++=====*######+=-::.:*#############################
##########-       :+###**###***#*++#####+--===:-*#############################
##########+--:.   +######+=:.:--+#####+-:.::.::*##############################
##########*+*#=..-*######*-::.=+=+###*=:-.:+::=###############################
###########*#+=***###########*########**##*+*++###############################
###########*+****######################**####++###############################
############*+-:-=+################*+*#+=####=################################
#############*-. .-###############*#**=-=##*++################################
##############*+=--*##################*+****+*################################
#################-.-*###########*=--:.::-=+=*#################################
#################*+==+*#########*+++===-..:-+***##############################
###################+*++=+#########*++++-..-#*-**=-*###########################
###################*+##*+-:=++*####***+:.:-*#=##*=-++*++*#####################
###################+.+###**=-:-:----:=*+-=##*=##*-+*#*=++==**#################
###################=..+#####**=-....-##*-=##++##+***#*---=++++==+*############
##############+++#*=.-=+#######*+-:-*##*+###*###+*##+.     .:+***=--=++#######
###########*=:  -*=  ...=#######*++################=.   . .:----*##*++=-==*###
######*==:.    .-::    .:*####*++#############**#*-  .:-+****+**+=*######+==-=
###*++*.       .-.--.   .:-+*+=*#########****+=-:. .=+*#######***==*########**
#*+*##*        :-.:-.      .  =########***+-:.   .=*###########***=-##########
*=*####:         - .==:   ..:.=######**+=-     .-*#############***+:=#########
+*#####=.           :.=--:-:=-*######*+=.     .=*#############****+-:*########
+*#####*:       . -:     .:..-#######*+.      =*#############***+==:.+########
++#####*+.     .: .. -:     .+#######*+.     .**###########****+===  +########
*=######*-         :..-=.:: -########*+.     :**##########****+=+-.  +########
```

# Audrey AI 2.0

Self-hosted multi-model LangGraph orchestrator that exposes an OpenAI-compatible
`/v1/chat/completions` endpoint, runs on Unraid with dual RTX 3090 Ti GPUs, and
routes requests across local Ollama models + cloud-bridge models through a
classify → route → tool-call → reflect pipeline.

## High-level architecture

```
Browser ──[Cloudflare Access + Tunnel]──> audrey-ui ──> audrey ──> Ollama
                                                  │          │       local + cloud
                                                  │          ├─> custom-tools
                                                  │          ├─> Qdrant
                                                  │          └─> KB workers
                                                  │
                                                  └─ same-origin /api and /v1 proxy

Authenticated API clients ────────────────────────────────────> audrey /v1

                         + Prometheus + Grafana (metrics + alerts,
                           dashboards provisioned from monitoring/)
```

The native `audrey-ui` container is the intended browser surface. It serves the
compiled React application and proxies Audrey's `/api/*` and `/v1/*` routes on
the same origin, including streaming responses and Cloudflare Access identity.
Its host port is loopback-only for the host-network Cloudflare Tunnel. Audrey
remains published on LAN port 8000 for authenticated API clients; custom-tools and the remaining backends stay internal. The UI
and backend share the external Docker network `ollama-net`.

## Virtual models

`GET /v1/models` is the authoritative runtime inventory; it derives
pipeline models from `VIRTUAL_MODELS` and passthrough entries from
config.yaml.

| Model | Routing |
|---|---|
| `audrey_deep` | Always deep panel, mixed cloud and local pool. |
| `audrey_cloud` | Always deep panel, cloud-only pool. |
| `audrey_local` | Always deep panel, local-only pool. |
| `audrey_research` | Staged grounded research, verification, fact-checking, and writing. |
| `audrey_auto` | Adaptive: fast for short prompts, deep for complex or long prompts. |
| `audrey_fast` | Always fast path; never escalates, even on long prompts. |
| `audrey_video` | Adaptive like auto, with a task role that scopes work to uploaded video. |

Streaming responses (when the client sends `stream: true`) emit progress
banners during each phase (Thinking / Planning / Dispatching / Synthesizing)
and a per-worker tools-used footer after the answer.

## Chat Completions compatibility

Audrey implements a deliberate subset of the OpenAI Chat Completions contract.
OpenAI-compatible here means that supported request and response shapes use the
same wire format; it does not mean every OpenAI generation option has identical
semantics.

Message compatibility:

| Role | Support |
|---|---|
| `system` | Text or content parts; forwarded as an instruction. |
| `developer` | Text or content parts; translated to an Ollama `system` instruction. Put instruction messages before conversation turns. |
| `user` | Text or multimodal content parts, including inline images. |
| `assistant` | Text may be null or omitted when function `tool_calls` are present. Call ids and JSON-string arguments are validated. |
| `tool` | Requires `tool_call_id`; Audrey resolves it to the matching Ollama `tool_name`. |

Unknown message extensions are dropped with a warning; fields placed on the
wrong role and malformed tool histories are rejected. Per-message
`metadata` is retained through validation for archive identity, then explicitly
excluded at each model-provider boundary.

Top-level request compatibility:

| Field | Behavior |
|---|---|
| `model`, `messages`, `stream` | Supported. |
| `temperature`, `top_p`, `max_tokens` | Translated to Ollama generation options. |
| `tools` | Forwarded only for `audrey_passthrough/<concrete>`; pipeline models use Audrey-managed tools. |
| `user` | Accepted but never trusted for identity; the authenticated Audrey account wins. |
| `think` | Audrey passthrough extension; applied only when the concrete model declares thinking support. |
| `reasoning_effort` | Passthrough only; validated against Ollama model thinking values. Named values forward exactly; `none` requires advertised `false`. Cannot be combined with `think`. Unsupported values return 400 before generation. |
| `chat_id`, `conversation_id`, `metadata` | Retained for archive stitching, never forwarded to a model. Explicit ids win; otherwise user + first user turn forms a stable fallback. |
| `tool_choice`, `parallel_tool_calls`, `response_format`, `seed`, `stop`, penalties, `n`, `logprobs`, `stream_options`, and other unmodelled fields | Accepted for client forward-compatibility but currently ignored. Do not rely on them. |

Function tools are the supported tool type. Assistant call/result relationships
round-trip through passthrough in streaming and non-streaming mode; custom and
legacy function-call message forms are not implemented.

## Responses compatibility

`POST /v1/responses` supports completed and streamed output, JSON Schema,
inline/public images, uploaded/public documents, caller-executed functions on
permitted passthrough models, and owner-scoped storage/continuation. The bounded
contract is in [Phase 13](docs/campaign-4/phase-13-responses-multimodal-input.md).
Background execution and the Conversations API remain unsupported.

`reasoning.effort` uses the same model validation as Chat's `reasoning_effort`.
Omitted/null effort preserves defaults. Explicit effort applies to passthrough
models only; it must match a model's advertised thinking values. No effort is
inherited from a stored parent. Unsupported controls fail before fetching inputs
or opening SSE. The response echoes the requested reasoning object when supplied;
that echo does not measure reasoning tokens or prove a quality improvement.
See [Phase 17](docs/campaign-4/phase-17-operations-and-api.md).

## Pipeline shape

```
datetime injection
  → memory recall (per-user, semantic via custom-tools)
  → classify (keyword pre-filter + qwen3:4b router)
  → complexity gate (image handling → virtual-model force → token/depth signals)
  → fast path (single model + ReAct if tool-capable)
    | planner (optional sub-question decomposition)
    → deep panel (N parallel workers, all tool-capable)
    → synth (cloud or local, streamed)
  → reflect (non-streamed graph only: length + brevity-cue check)
  → bounded retry for a thin answer
```

`FairLocalGate` shares local GPU time by owner within each workload. Chat
gets first priority by default. When both queues stay busy the scheduler
targets 20% of occupied time for background work, with priority for older
waiters. Running calls finish uninterrupted and either queue can use idle
slots immediately. The per-user in-flight cap defaults to three requests.
Cloud calls bypass the gate. Every user-visible chat
is first committed to Audrey's local durable outbox; one bounded lifecycle-owned
worker delivers it to the per-user chat archive (SQLite source-of-truth + Qdrant
index) without putting remote embedding/indexing latency on the response. The model
can search prior conversations via `chat_history_search`.

## Documentation

- **`AGENTS.md`** — start here. Tool-agnostic agent guide: project shape,
  runtime rules, deploy boundaries, git/change hygiene.
- **`docs/lesson-ai/`** — codebase walk-through (maintainer course). Lesson 4
  is the end-to-end request lifecycle; later lessons drill into specific
  subsystems (model layer, classify+route, deep mode, ReAct, KB
  ingest/lifecycle, fair scheduling, the OpenAI-compatible routes, the
  custom-tools sidecar). `docs/lesson-python/` is a separate beginner course
  that teaches Python by reading the same real codebase.
- **`docs/campaign-1/README.md`** — closed orchestrator foundation contracts.
- **`docs/campaign-2/`** — post-1.0 feature work, phases 1–15
  (chat archive, prompt centralization, KB audit fixes, complexity-gate
  fixes, Thinking/Planning banners, Grafana dashboards, passthrough).
- **`docs/campaign-3/`** — phases 16–43 (optimization pass, research mode,
  web_fetch, video ingest, hybrid retrieval).
- **`docs/campaign-4/`** — closed native application, skills, file/media and
  Responses API contracts. Start at `docs/campaign-4/README.md`.
- **`docs/guides/unraid-ollama.md`** — clean Ollama container recreation on Unraid.
- **`monitoring/README.md`** — Prometheus + Grafana stack, including how to
  add a new dashboard via repo-managed provisioning.

## Dev workflow

```bash
# On the laptop
uv sync --extra dev          # install deps + pytest
.venv/bin/pytest tests/ -q   # run the hermetic test suite

# Manual run (rare — Unraid is the deploy target)
uv run audrey                # start FastAPI on :8000
uv run audrey-ingest --source /path/to/docs --topic geology
```

## Repo layout

```
src/audrey/         # orchestrator package (FastAPI + LangGraph)
tools-server/       # custom-tools FastAPI service (separate package)
web/                # native browser client (Vite + React), its own image
skills/             # built-in skill bundles
tests/              # pytest suite — hermetic, no Ollama/Qdrant needed
  smoke/            #   live smoke scripts against a running Audrey (not collected by pytest)
  fixtures/         #   test media (silent.mp4)
evals/              # live eval harness, on-box runner, cases/, fixtures/, results/
scripts/
  probes/           #   one-off measurements, and probe-onbox.sh to run them on the box
  analysis/         #   read eval answers/logs and summarise them
  ops/              #   pull-models.sh, check_model_inventory.py, migrate_bm25.py
  lessons/          #   lesson link and convention checkers
docker/             # Dockerfiles (audrey, custom-tools, media, eval; base images pinned to digest)
monitoring/         # prometheus + grafana compose, scrape config, alert rules, provisioned dashboards
docs/               # campaign histories, lessons, guides, reference, archive/
config.yaml         # model registry, fast_path, deep_panel*, fairness, KB, reconcile
.env.example        # BRAVE_API_KEY, GRAFANA_ADMIN_PASSWORD, etc.
compose.yaml        # Audrey backend, standalone UI, tools, and media sidecars
AGENTS.md           # canonical agent guide
```

## Status

Campaigns 1–4 are closed by the owner. Campaigns 1–3 and Campaign 4 phases 01–20
closed October 27, 2026; Campaign 4's subsequently requested identity cleanup
closed November 5. Their contracts and verification limits are indexed in
[docs/README.md](docs/README.md); no campaign implementation or acceptance queue
remains. New work starts from a new user request. Local working context lives in
the gitignored `docs/PROJECT_STATE.md`.
