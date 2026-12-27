#!/usr/bin/env bash
#
# eval-onbox.sh — run the live eval ON THE BOX and Telegram-notify on completion,
# in one command. See docs/campaign-3/phase-27-eval-on-box.md.
#
# Why this exists: the bare `docker run -d …` + a separately-pasted notify command
# is easy to half-forget (you get the run but no ping). This wraps both so the
# notification fires EVERY time, automatically — you only ever call this script.
#
# It:
#   - runs the audrey-eval image detached on ollama-net (immune to laptop net),
#   - waits for it to finish,
#   - pushes a Telegram message via the fleet-watchdog watcher bot,
#   - leaves the answers file in the mounted testing-out dir.
#
# Secrets are SOURCED at runtime, never baked in:
#   - the Audrey PAT from the eval env-file (EVAL_ENV below),
#   - the Telegram token/chat-id from the fleet-watchdog hub .env (WATCHDOG_ENV).
#
# USAGE (on the box):
#   evals/eval-onbox.sh                                   # research protocol (default)
#   evals/eval-onbox.sh audrey_deep eval_prompts_deep.json
#   evals/eval-onbox.sh --cloud-bakeoff --check
#   nohup evals/eval-onbox.sh --cloud-bakeoff > testing-out/cloud-bakeoff.log 2>&1 &
#   evals/eval-onbox.sh --qwen4-performance --check
#   evals/eval-onbox.sh --qwen4-performance               # self-detaching
#   evals/eval-onbox.sh --qwen4-code --check
#   evals/eval-onbox.sh --qwen4-code                      # local Python, Qwen 4 only
#   evals/eval-onbox.sh --qwen4-code --rescore YYYY-MM-DD-HHMMSS
#   evals/eval-onbox.sh --mistral5-nano --check
#   evals/eval-onbox.sh --mistral5-nano                   # self-detaching
#   evals/eval-onbox.sh --nemotron35 --check
#   evals/eval-onbox.sh --nemotron35                      # self-detaching, mixed local/cloud
#   evals/eval-onbox.sh --nemotron35-code --check
#   evals/eval-onbox.sh --nemotron35-code                 # harder Python, same six models
#   evals/eval-onbox.sh --nemotron35-code --rescore YYYY-MM-DD-HHMMSS
#   evals/eval-onbox.sh --flint11-code --check
#   evals/eval-onbox.sh --flint11-code                   # local Python, Flint vs Bolt and Qwen 3.8
#   evals/eval-onbox.sh --flint11-code --rescore YYYY-MM-DD-HHMMSS
#   evals/eval-onbox.sh --cloud-refresh-performance --check
#   evals/eval-onbox.sh --cloud-refresh-performance       # self-detaching
#   evals/eval-onbox.sh --cloud-refresh-quality --check
#   evals/eval-onbox.sh --cloud-refresh-quality           # self-detaching
#   MODEL=audrey_fast CASES=eval_prompts_fast.json evals/eval-onbox.sh
#
#   # Code / topics protocols (LABEL de-collides the answers file from a plain
#   # same-day deep run — without it both would be <date>-audrey_deep-onbox-…):
#   MODEL=audrey_deep CASES=eval_prompts_code.json LABEL=code evals/eval-onbox.sh
#   MODEL=audrey_deep CASES=eval_prompts_topics.json LABEL=topics evals/eval-onbox.sh
#
#   # ARGS= forwards any extra harness flag. Sampling ONE case many times is
#   # how a real change gets told apart from run-to-run variance — a 24-case
#   # run at n=1 cannot resolve the ±5 swing this suite has:
#   MODEL=audrey_auto CASES=eval_prompts_video.json LABEL=paging \
#     ARGS='--only video-long-transcript-paging --repeat 5' \
#     evals/eval-onbox.sh
#
#   # Per-model sweep (MODELS= adds --models + a results JSON next to the
#   # answers file; feed that JSON to evals/eval_compare.py afterwards):
#   CASES=eval_prompts_code_models.json LABEL=code-sweep \
#     MODELS='audrey_passthrough/qwen4:latest,audrey_passthrough/kimi-k3.1-pro:cloud' \
#     evals/eval-onbox.sh
#
# NOTE: harness + case files are MOUNTED from ./evals at run time, so editing
# or pulling them needs no rebuild. Rebuild only when the image's own contents
# change (the httpx pin, the base image):
#   docker compose --profile eval build audrey-eval
#
# ⚠️ NEVER `docker image prune -a` on this box. `-a` removes every image with
# no RUNNING container, and audrey-eval is build-only — so it is always
# "unused" and is always deleted, leaving `ERROR: image audrey-eval:latest not
# built` on the next run. Plain `docker image prune -f` (dangling only) is
# safe and is what compose.yaml's one-shot recipe uses.
#
# Run it detached so it survives a disconnect and still notifies:
#   nohup evals/eval-onbox.sh >/mnt/user/appdata/audrey_ai_2.0/testing-out/last-run.log 2>&1 &
#
set -uo pipefail

# ── config (override via env) ───────────────────────────────────────────────
APPDATA="${APPDATA:-/mnt/user/appdata/audrey_ai_2.0}"
IMAGE="${IMAGE:-audrey-eval:latest}"
NETWORK="${NETWORK:-ollama-net}"
EVAL_ENV="${EVAL_ENV:-${APPDATA}/eval.env}"                 # Audrey /v1 base + PAT
WATCHDOG_ENV="${WATCHDOG_ENV:-/mnt/user/appdata/fleet-watchdog/.env}"  # Telegram creds
OUT_DIR="${OUT_DIR:-${APPDATA}/testing-out}"
CONTAINER="${CONTAINER:-audrey-eval}"

# model + cases: first two positional args, or env, or the research defaults
MODEL="${MODEL:-${1:-audrey_research}}"
CASES="${CASES:-${2:-eval_prompts_protocol.json}}"
DIRECT_BAKEOFF=0
DIRECT_FOREGROUND=0
DETACHED_PRESET=""
DIRECT_ARGS=()
RESCORE_DIR=""
case "${1:-}" in
  --cloud-bakeoff|--qwen4-performance|--qwen4-code|--mistral5-nano|--nemotron35|--nemotron35-code|--flint11-code|--cloud-refresh-performance|--cloud-refresh-quality)
    DIRECT_BAKEOFF=1
    MODEL="${1#--}"
    shift
    DIRECT_ARGS=("$@")
    if [[ "${MODEL}" != "cloud-bakeoff" ]]; then
      DETACHED_PRESET="${MODEL}"
      DIRECT_ARGS+=(--preset "${DETACHED_PRESET}")
    fi
    for arg in "$@"; do
      if [[ "${arg}" == "--check" || "${arg}" == "--help" || "${arg}" == "-h" ]]; then
        DIRECT_FOREGROUND=1
      fi
      if [[ "${arg}" == --rescore* ]]; then
        if [[ "${MODEL}" != *-code || "$#" != 2 || "$1" != --rescore \
              || ! "${2:-}" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9]{6}$ ]]; then
          echo "Usage: evals/eval-onbox.sh {--qwen4-code|--nemotron35-code|--flint11-code} --rescore YYYY-MM-DD-HHMMSS" >&2
          exit 2
        fi
        RESCORE_DIR="${OUT_DIR}/${2}-${MODEL}/raw"
        MODEL="${MODEL}-rescore-${2}"
        LABEL="${MODEL}"
      fi
    done
    CASES=eval_prompts_cloud_models.json
    ;;
esac
# LABEL names the output files (default: the model — the historical naming).
# Set it when the model alone is ambiguous (code/topics both run audrey_deep).
LABEL="${LABEL:-${MODEL}}"
# STAMP is date + time (YYYY-MM-DD-HHMMSS) so re-running the same protocol/LABEL
# on the same day no longer overwrites the previous answers file (the old
# date-only stamp collided — e.g. three writer-glm-hedgefix runs in one day all
# wrote the same filename). Still date-first, so files sort chronologically and
# the paired <date>-<desc>-report.md convention still matches on the date prefix.
#
# ⚠️ Taken from the CONTAINER's clock, not the host's. There are three clocks
# on this box: the Unraid host is PDT, the containers log MDT, and `docker
# inspect` reports UTC. A host-stamped filename therefore read about an hour
# EARLIER than the log lines from its own run, so correlating an answers file
# against `docker logs` meant doing the arithmetic every time. Asking the
# container what time it is needs no hardcoded zone and cannot drift if either
# clock is changed later. Falls back to the host clock, loudly, if it is down.
STAMP_FROM="${STAMP_FROM:-audrey}"
STAMP="${_AUDREY_EVAL_STAMP:-$(docker exec "${STAMP_FROM}" date +%F-%H%M%S 2>/dev/null || true)}"
if [[ -z "${STAMP}" ]]; then
  STAMP="$(date +%F-%H%M%S)"
  echo "WARN: could not read ${STAMP_FROM}'s clock; stamping with the host's" \
       "(PDT — reads ~1h early against container logs)." >&2
fi
SAVE_FILE="${STAMP}-${LABEL}-onbox-answers.md"
REPORT_LABEL="comparison"
REPORT_FILE="${STAMP}-${LABEL}-onbox-compare.md"
if [[ "${DETACHED_PRESET}" == "cloud-refresh-quality" ]]; then
  REPORT_LABEL="review"
  REPORT_FILE="${STAMP}-${LABEL}-onbox-review.md"
fi

# The per-case results JSON (machine-readable: checks, latency, source stats) is
# written for EVERY run, not just sweeps — it's the input for eval_compare.py and
# lets any two runs be diffed programmatically (single-model research re-runs used
# to leave only the human .md, so run-over-run comparison was eyeball-only).
RESULTS_FILE="${STAMP}-${LABEL}-onbox-results.json"

# MODELS (comma-separated) turns the run into a per-model sweep: the harness runs
# every case once per model. Empty = normal single-model run. Either way we emit
# --save-json below.
MODELS="${MODELS:-}"
SWEEP_ARGS=()
if [[ -n "${MODELS}" ]]; then
  SWEEP_ARGS=(--models "${MODELS}")
fi

# THINK selects the passthrough thinking arm for this run: on | off | default.
# `eval.env` already targets Audrey directly; the harness refuses an OWUI URL
# when this vendor field is requested so the recorded arm cannot be a lie.
#   THINK=on CASES=eval_prompts_models_ab.json MODELS='...' evals/eval-onbox.sh
THINK_ARGS=()
if [[ -n "${THINK:-}" ]]; then
  THINK_ARGS=(--think "${THINK}")
fi

# ARGS forwards extra harness flags verbatim. Added 2026-08-12: without it
# `--only` and `--repeat` were unreachable through this runner, so the
# diagnostic protocol they exist for (sample ONE case enough times to tell a
# real change from run-to-run variance) could not actually be run on the box.
#   ARGS='--only video-long-transcript-paging --repeat 5'
# Word-splitting is intentional — this is a flag list, not a single argument.
EXTRA_ARGS=()
if [[ -n "${ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS=(${ARGS})
fi

# ── preflight ───────────────────────────────────────────────────────────────
# ⚠️ `die` EXITS BEFORE THE NOTIFY BLOCK AT THE END OF THIS SCRIPT. That was
# harmless while every `die` was an instant pre-flight check you would see in
# your own terminal — but the readiness gate below can fire after a 180s wait,
# on a run you launched with `nohup … &` and walked away from. On 2026-08-18
# that produced the worst possible outcome: no eval, no ping, and no signal at
# all until the failed run was noticed by hand.
# ▶ So a setup failure notifies too, matching `probe-onbox.sh`, which has always
# reported exit 2 as "❌ setup error — nothing probed".
notify_setup_failure() {
  local msg="$1"
  [[ "${NOTIFY:-1}" != "0" ]] || return 0
  [[ -f "${WATCHDOG_ENV}" ]] || return 0
  # shellcheck disable=SC1090
  set -a; . "${WATCHDOG_ENV}"; set +a
  [[ -n "${WATCHDOG_TOKEN:-}" && -n "${WATCHDOG_CHAT_ID:-}" ]] || return 0
  curl -fs --max-time 20 "https://api.telegram.org/bot${WATCHDOG_TOKEN}/sendMessage" \
    -d chat_id="${WATCHDOG_CHAT_ID}" \
    -d "text=❌ Audrey eval SETUP ERROR (exit 2) — nothing ran.
${msg}" >/dev/null || true
  if [[ -n "${_AUDREY_EVAL_LOG:-}" ]]; then
    send_eval_document "${_AUDREY_EVAL_LOG}"
  fi
}

send_eval_document() {
  local report_file="$1" upload_name="${2:-}"
  if [[ -f "${report_file}" ]]; then
    curl -fs --max-time 60 "https://api.telegram.org/bot${WATCHDOG_TOKEN}/sendDocument" \
      -F chat_id="${WATCHDOG_CHAT_ID}" \
      -F "document=@${report_file}${upload_name:+;filename=${upload_name}}" \
      >/dev/null || echo "WARN: Telegram document send failed (file still on box)." >&2
  fi
}

die() { echo "ERROR: $*" >&2; notify_setup_failure "$*"; exit 2; }
if [[ -n "${RESCORE_DIR}" && ! -s "${RESCORE_DIR}/responses.jsonl" ]]; then
  die "missing capture ${RESCORE_DIR}/responses.jsonl. No models will run."
fi
if [[ -n "${DETACHED_PRESET}" && "${DIRECT_FOREGROUND}" == "0" \
    && "${FOREGROUND:-0}" != "1" && -z "${_AUDREY_EVAL_LOG:-}" ]]; then
  command -v setsid >/dev/null && command -v nohup >/dev/null \
    || die "setsid and nohup are required for detached runs."
  mkdir -p -m 700 "${OUT_DIR}" || die "cannot create ${OUT_DIR}."
  launch_log="$(mktemp "${OUT_DIR}/${STAMP}-${DETACHED_PRESET}-XXXXXXXX.log")" \
    || die "cannot create the benchmark log in ${OUT_DIR}."
  _AUDREY_EVAL_LOG="${launch_log}" _AUDREY_EVAL_STAMP="${STAMP}" \
    setsid nohup bash "${BASH_SOURCE[0]}" "--${DETACHED_PRESET}" "$@" \
    </dev/null >>"${launch_log}" 2>&1 &
  case "${DETACHED_PRESET}" in
    qwen4-performance) run_name="Qwen 4 benchmark" ;;
    qwen4-code) run_name="Qwen 4 local Python benchmark" ;;
    mistral5-nano) run_name="Mistral 5 Nano benchmark" ;;
    nemotron35) run_name="Nemotron 3.5 benchmark" ;;
    nemotron35-code) run_name="Nemotron 3.5 advanced Python benchmark" ;;
    flint11-code) run_name="Flint 1.1 local Python benchmark" ;;
    cloud-refresh-quality) run_name="Cloud model quality review" ;;
    *) run_name="Cloud model benchmark" ;;
  esac
  if [[ -n "${RESCORE_DIR}" ]]; then run_name="Offline Python rescore (no model calls)"; fi
  echo ">> ${run_name} running detached. Safe to close this session."
  echo ">> log: ${launch_log}"
  exit 0
fi
command -v docker >/dev/null || die "docker not found — run this on the box, not the laptop."
if [[ "${DIRECT_BAKEOFF}" == "0" ]]; then
  [[ -f "${EVAL_ENV}" ]] || die "eval env-file missing: ${EVAL_ENV} (see phase-27 step 2)."
fi
docker image inspect "${IMAGE}" >/dev/null 2>&1 || die "image ${IMAGE} not built (see phase-27 step 1)."
mkdir -p "${OUT_DIR}"; chmod 700 "${OUT_DIR}"

# ── wait for the stack to be READY, not merely started ──────────────────────
# ⚠️ A CONTAINER THAT IS `Up` IS NOT A CONTAINER THAT IS LISTENING. On
# 2026-08-18 a run launched seconds after `up -d --force-recreate audrey`
# fired all twelve cases at 14:50:32 while uvicorn finished binding at
# 14:50:33.9. Every case returned `HTTP 400 {"detail":"Open WebUI: Server
# Connection Error"}` and the answers file led with **"12 cases, 0 passed"** —
# a total verdict, in the harness's normal voice, on a suite that never reached
# a model. That is the failure this whole script exists to prevent: a run that
# looks like a result.
# ⚠️ The STAMP step above does NOT cover this. `docker exec … date` succeeds the
# instant the container starts, which is why the run was stamped 14:50:32 and
# still had nothing to talk to.
# Native evals depend only on Audrey. Open WebUI is deliberately not part of
# this readiness gate.
READY_TIMEOUT="${READY_TIMEOUT:-180}"
READY_DEFAULT=audrey
if [[ "${DIRECT_BAKEOFF}" == "1" ]]; then
  READY_DEFAULT=ollama
fi
READY_CONTAINERS="${READY_CONTAINERS:-${READY_DEFAULT}}"

wait_ready() {
  local name="$1" deadline=$(( SECONDS + READY_TIMEOUT )) state health
  if ! docker inspect "${name}" >/dev/null 2>&1; then
    echo ">> ready   : ${name} — no such container, skipping" >&2
    return 0
  fi
  while :; do
    state="$(docker inspect -f '{{.State.Status}}' "${name}" 2>/dev/null || echo missing)"
    # ⚠️ `.State.Health` is ABSENT unless the image declares a HEALTHCHECK, and
    # the template prints an empty string rather than failing — so an empty
    # health field means "no healthcheck", not "unhealthy".
    health="$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{end}}' "${name}" 2>/dev/null || true)"
    if [[ "${state}" == "running" && ( -z "${health}" || "${health}" == "healthy" ) ]]; then
      echo ">> ready   : ${name} (${health:-no healthcheck})"
      return 0
    fi
    if (( SECONDS >= deadline )); then
      die "${name} not ready after ${READY_TIMEOUT}s (status=${state}, health=${health:-none}). Nothing ran — re-run when it is up, or SKIP_READY=1 to bypass."
    fi
    sleep 2
  done
}

if [[ -n "${RESCORE_DIR}" ]]; then
  echo ">> offline : scoring saved replies from ${RESCORE_DIR}"
elif [[ "${SKIP_READY:-0}" == "1" ]]; then
  echo ">> ready   : SKIPPED (SKIP_READY=1) — a 0/N run may mean the stack, not the model"
else
  for _c in ${READY_CONTAINERS}; do wait_ready "${_c}"; done
fi

# ── the harness comes from the REPO, not the image ──────────────────────────
#
# `docker/eval.Dockerfile` still COPYs the harness and case files in, so the image
# stays self-contained and runnable on its own. But mounting `evals/` over
# `/eval` means an edit to `eval_research.py` or a case file is live on the
# next run with no rebuild — which is the whole reason `LIVE_SCRIPTS` exists.
#
# ⚠️ The failure this removes was SILENT. Case files are baked, so a pulled
# change that was not followed by `docker compose --profile eval build` ran
# the OLD suite and reported a clean pass — the new checks simply were not
# there. Same trap in a different coat as the 2026-08-08 COPY-list omission.
# A stale image now cannot happen; a missing repo dir fails loudly instead.
#
# LIVE_SCRIPTS=0 falls back to the baked copy — for reproducing an older run
# against the image as it was built.
SCRIPT_DIR="${SCRIPT_DIR:-${APPDATA}/evals}"
SCRIPT_MOUNT=()
if [[ "${LIVE_SCRIPTS:-1}" == "1" ]]; then
  [[ -f "${SCRIPT_DIR}/eval_research.py" ]] \
    || die "LIVE_SCRIPTS=1 but ${SCRIPT_DIR}/eval_research.py is missing (set SCRIPT_DIR, or LIVE_SCRIPTS=0 to use the baked copy)."
  [[ -f "${SCRIPT_DIR}/cases/${CASES}" ]] \
    || die "case file ${SCRIPT_DIR}/cases/${CASES} not found — pulled it yet?"
  SCRIPT_MOUNT=(-v "${SCRIPT_DIR}:/eval:ro")
  echo ">> harness: ${SCRIPT_DIR} (live; LIVE_SCRIPTS=0 for the baked copy)"
else
  echo ">> harness: baked into ${IMAGE}"
fi

notify_direct_start() (
  [[ "${NOTIFY:-1}" != "0" ]] || return 0
  [[ -f "${WATCHDOG_ENV}" ]] || return 0
  # shellcheck disable=SC1090
  set -a; . "${WATCHDOG_ENV}"; set +a
  [[ -n "${WATCHDOG_TOKEN:-}" && -n "${WATCHDOG_CHAT_ID:-}" ]] || return 0
  curl -fs --max-time 20 "https://api.telegram.org/bot${WATCHDOG_TOKEN}/sendMessage" \
    -d chat_id="${WATCHDOG_CHAT_ID}" \
    -d "text=Audrey ${MODEL} started → ${RUN_DIR}" >/dev/null \
    || echo "WARN: Telegram start message failed." >&2
)

interrupt_benchmark() {
  trap - INT TERM
  local score_id="" benchmark_container
  if [[ -f "${RUN_DIR}/score.cid" ]]; then
    score_id="$(cat "${RUN_DIR}/score.cid")"
  fi
  for benchmark_container in "${collector_id:-}" "${score_id}"; do
    if [[ "${benchmark_container}" =~ ^[a-f0-9]+$ ]]; then
      docker stop -t 3 "${benchmark_container}" >/dev/null 2>&1 || true
    fi
  done
  echo ">> benchmark interrupted (exit 130)"
  if [[ "${NOTIFY:-1}" != "0" && -f "${WATCHDOG_ENV}" ]]; then
    # shellcheck disable=SC1090
    set -a; . "${WATCHDOG_ENV}"; set +a
    if [[ -n "${WATCHDOG_TOKEN:-}" && -n "${WATCHDOG_CHAT_ID:-}" ]]; then
      curl -fs --max-time 20 "https://api.telegram.org/bot${WATCHDOG_TOKEN}/sendMessage" \
        -d chat_id="${WATCHDOG_CHAT_ID}" \
        -d "text=⛔ Audrey ${MODEL} interrupted (exit 130) → ${RUN_DIR}" >/dev/null || true
      if [[ -n "${_AUDREY_EVAL_LOG:-}" ]]; then send_eval_document "${_AUDREY_EVAL_LOG}"; fi
    fi
  fi
  exit 130
}

SCORE_LOG=""
if [[ "${DIRECT_BAKEOFF}" == "1" ]]; then
  [[ "${LIVE_SCRIPTS:-1}" == "1" && -f "${SCRIPT_DIR}/eval_cloud_models.py" \
    && -f "${SCRIPT_DIR}/eval_compare.py" ]] \
    || die "direct bake-offs require the live eval scripts in ${SCRIPT_DIR}."
  DIRECT_RUNTIME=(--entrypoint python --read-only --cap-drop ALL
    --security-opt no-new-privileges "${SCRIPT_MOUNT[@]}")
  if [[ "${DIRECT_FOREGROUND}" == "1" ]]; then
    docker run --rm --network "${NETWORK}" "${DIRECT_RUNTIME[@]}" "${IMAGE}" \
      /eval/eval_cloud_models.py collect --capture /unused "${DIRECT_ARGS[@]}"
    exit "$?"
  fi

  # Keep the raw capture separate so the scorer sees it as read-only.
  RUN_DIR="${OUT_DIR}/${STAMP}-${LABEL}"
  OUT_DIR="${RUN_DIR}/reports"
  mkdir -m 700 "${RUN_DIR}" && mkdir -m 700 "${OUT_DIR}" \
    || die "cannot create new benchmark directory ${RUN_DIR}."
  collector_id=""
  RAW_DIR="${RESCORE_DIR:-${RUN_DIR}/raw}"
  if [[ -z "${RESCORE_DIR}" ]]; then
    mkdir -m 700 "${RAW_DIR}" || die "cannot create ${RAW_DIR}."
    docker rm "${CONTAINER}" >/dev/null 2>&1 || true
    collector_id="$(docker run -d --name "${CONTAINER}" --network "${NETWORK}" \
      "${DIRECT_RUNTIME[@]}" -v "${RAW_DIR}:/raw" "${IMAGE}" \
      /eval/eval_cloud_models.py collect "${DIRECT_ARGS[@]}" --capture /raw/responses.jsonl)" \
      || die "could not start the Ollama collector."
    echo ">> collecting Ollama replies → ${RAW_DIR}/responses.jsonl"
  fi
  if [[ -n "${DETACHED_PRESET}" ]]; then trap interrupt_benchmark INT TERM; fi
  notify_direct_start
  if [[ -n "${RESCORE_DIR}" ]]; then
    rc=0
  elif [[ -n "${DETACHED_PRESET}" ]]; then
    docker wait "${collector_id}" > "${RUN_DIR}/collect.status" &
    if wait "$!"; then
      read -r rc < "${RUN_DIR}/collect.status" || rc=3
    else
      rc=3
    fi
  else
    rc="$(docker wait "${CONTAINER}")" || rc=3
  fi
  if [[ "${rc}" == "0" ]]; then
    SCORE_LOG="${RUN_DIR}/score.log"
    echo ">> scoring recorded replies offline → ${OUT_DIR}"
    SCORE_ARGS=(--rm --init --network none --pids-limit 64 --memory 512m \
      "${DIRECT_RUNTIME[@]}" --tmpfs /tmp:rw,nosuid,nodev,size=64m \
      -v "${RAW_DIR}:/raw:ro" -v "${OUT_DIR}:/out" "${IMAGE}" \
      /eval/eval_cloud_models.py score --capture /raw/responses.jsonl \
      --answers "/out/${SAVE_FILE}" --results "/out/${RESULTS_FILE}" \
      --compare "/out/${REPORT_FILE}")
    if [[ -n "${DETACHED_PRESET}" ]]; then
      docker run --cidfile "${RUN_DIR}/score.cid" "${SCORE_ARGS[@]}" > "${SCORE_LOG}" 2>&1 &
      wait "$!"
      rc="$?"
    else
      docker run "${SCORE_ARGS[@]}" > "${SCORE_LOG}" 2>&1
      rc="$?"
    fi
  fi
  if [[ -n "${DETACHED_PRESET}" ]]; then trap - INT TERM; fi
else
  # Remove stopped containers. Docker refuses to remove an active run.
  docker rm "${CONTAINER}" >/dev/null 2>&1 || true
  echo ">> running ${MODEL} (${CASES}) think=${THINK:-config} → ${OUT_DIR}/${SAVE_FILE}"
  docker run -d --name "${CONTAINER}" --network "${NETWORK}" \
    --env-file "${EVAL_ENV}" \
    -v "${OUT_DIR}:/out" \
    "${SCRIPT_MOUNT[@]}" \
    "${IMAGE}" \
      --model "${MODEL}" \
      --cases "/eval/cases/${CASES}" \
      --save-file "/out/${SAVE_FILE}" \
      --save-json "/out/${RESULTS_FILE}" \
      "${SWEEP_ARGS[@]}" \
      "${THINK_ARGS[@]}" \
      "${EXTRA_ARGS[@]}" \
    || die "docker run failed."
  echo ">> waiting for ${CONTAINER} to finish…"
  rc="$(docker wait "${CONTAINER}")" || rc=3
fi

run_log() {
  if [[ -n "${SCORE_LOG}" ]]; then
    cat "${SCORE_LOG}"
  else
    docker logs "${CONTAINER}"
  fi
}

# ── notify after the last phase ─────────────────────────────────────────────
echo ">> ${CONTAINER} exited: ${rc}"

# A nonzero harness result is actionable only when its evidence is visible.
# The old wrapper printed just "exited: 1", forcing a second command to learn
# which structural check failed. Successful runs stay concise; failures print
# the evaluator output automatically and still preserve the answers/results
# artifacts below.
if [[ "${rc}" != "0" ]]; then
  echo ">> evaluator diagnostics (${CONTAINER}):" >&2
  run_log >&2 \
    || echo "WARN: could not read ${CONTAINER} logs." >&2
fi

# Telegram push via the fleet-watchdog watcher bot. Non-fatal throughout — the
# eval already ran and its answers are saved; a failed send shouldn't mask that.
#   1. a SUMMARY message (verdict + the harness's "N/N cases passed" line), and
#   2. review or comparison for detached presets, followed by the named answers.
if [[ "${NOTIFY:-1}" == "0" ]]; then
  :
elif [[ -f "${WATCHDOG_ENV}" ]]; then
  # shellcheck disable=SC1090
  set -a; . "${WATCHDOG_ENV}"; set +a
  if [[ -n "${WATCHDOG_TOKEN:-}" && -n "${WATCHDOG_CHAT_ID:-}" ]]; then
    # ⚠️ Exit 1 is NOT an error — it is the harness reporting that a case
    # failed a check, which is the normal result of a suite that measures
    # something. Flattening every non-zero code to one ⚠️ made "the eval keeps
    # exiting 1" read as a broken run for two days. Codes: 0 clean, 1 failed
    # checks, 2 setup, 3 crashed (see eval_research.py's EXIT CODES).
    case "${rc}" in
      0) verdict="✅ all checks passed" ;;
      1) verdict="⚠️ completed — some checks FAILED (read the [FAIL] blocks)" ;;
      2) verdict="❌ SETUP ERROR (exit 2) — nothing ran" ;;
      3) verdict="❌ HARNESS CRASHED (exit 3) — traceback in docker logs" ;;
      130|143) verdict="⛔ interrupted" ;;
      *) verdict="❌ exit ${rc}" ;;
    esac
    # Pull the harness's own pass/fail summary line from the container logs.
    summary="$(run_log 2>&1 | grep -E 'cases passed' | tail -1)"
    report_upload=""
    answers_upload=""
    if [[ -n "${RESCORE_DIR}" ]]; then
      # Telegram truncated the two long disk names before their distinguishing suffixes.
      report_upload="${STAMP}-${DETACHED_PRESET}-rescore-compare.md"
      answers_upload="${STAMP}-${DETACHED_PRESET}-rescore-answers.md"
    fi
    finished_file="${answers_upload:-${SAVE_FILE}}"
    if [[ ( "${DETACHED_PRESET}" == nemotron35 || "${DETACHED_PRESET}" == *-code ) \
          && -f "${OUT_DIR}/${REPORT_FILE}" ]]; then
      finished_file="${report_upload:-${REPORT_FILE}}"
      excluded="$(run_log 2>&1 | grep -E '^Warm-up failures: [0-9]+/[0-9]+ models excluded from scores$' | head -1)"
      if [[ -n "${excluded}" ]]; then
        verdict="⚠️ incomplete comparison"
        summary="${excluded}
${summary:-No measured cases}"
      fi
    fi
    if [[ "${DETACHED_PRESET}" == "cloud-refresh-quality" && -f "${OUT_DIR}/${REPORT_FILE}" ]]; then
      finished_file="${REPORT_FILE}"
      case "${rc}" in
        0) verdict="✅ anonymous review ready" ;;
        1) verdict="⚠️ anonymous review ready (automated checks flagged answers)" ;;
      esac
      summary="${summary:-Automated check summary unavailable}
Read the anonymous review before opening the model key in the answers."
    fi
    api="https://api.telegram.org/bot${WATCHDOG_TOKEN}"

    curl -fs --max-time 20 "${api}/sendMessage" \
      -d chat_id="${WATCHDOG_CHAT_ID}" \
      -d "text=${verdict} Audrey eval ${MODEL} finished (exit ${rc}) → ${finished_file}
${summary:-（summary unavailable）}" \
      >/dev/null || echo "WARN: Telegram summary send failed." >&2

    if [[ -n "${DETACHED_PRESET}" ]]; then
      send_eval_document "${OUT_DIR}/${REPORT_FILE}" "${report_upload}"
      if [[ ! -f "${OUT_DIR}/${REPORT_FILE}" && ! -f "${OUT_DIR}/${SAVE_FILE}" ]]; then
        send_eval_document "${_AUDREY_EVAL_LOG:-${SCORE_LOG}}"
      fi
    fi
    send_eval_document "${OUT_DIR}/${SAVE_FILE}" "${answers_upload}"
  else
    echo "WARN: WATCHDOG_TOKEN/CHAT_ID not in ${WATCHDOG_ENV}; skipped notify." >&2
  fi
else
  echo "WARN: ${WATCHDOG_ENV} not found; skipped Telegram notify." >&2
fi

echo ">> answers: ${OUT_DIR}/${SAVE_FILE}"
echo ">> results: ${OUT_DIR}/${RESULTS_FILE}  (feed to evals/eval_compare.py)"
if [[ "${DIRECT_BAKEOFF}" == "1" ]]; then
  echo ">> ${REPORT_LABEL}: ${OUT_DIR}/${REPORT_FILE}"
fi
exit "${rc}"
