#!/usr/bin/env bash
# One foreground trial in a separate project. Use Tower's existing local images.
set -euo pipefail
IFS=$'\n\t'
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

die() {
    printf 'FAIL %s\n' "$*" >&2
    exit 2
}

command -v docker >/dev/null || die 'Docker is required on Tower.'
[[ -r config.yaml && -r scripts/ops/check_cpu_embeddings.py ]] || die 'Missing pilot files.'
# The 10 GiB service ceiling plus headroom for the live machine, which has no swap.
available="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
[[ "$available" =~ ^[0-9]+$ ]] && (( available >= 12 * 1024 * 1024 )) || die 'Under 12 GiB RAM available. Wait until Tower is quieter.'
printf 'CPU trial on %s logical CPUs, %s GiB RAM available. Quota 12 CPUs, 10 GiB RAM.\n' "$(nproc)" "$(( available / 1024 / 1024 ))"
image="$(docker inspect --type container --format '{{.Image}}' audrey)"
[[ "$image" == sha256:* ]] || die 'Audrey image unavailable.'
docker image inspect ollama/ollama:latest >/dev/null || die 'Expected a local ollama/ollama:latest image.'
project="audrey-embed-check-$$-$RANDOM"
compose=(docker compose --project-name "$project" -f compose.yaml -f compose.cpu-embeddings.yaml)
"${compose[@]}" config --quiet
trial_diagnostics() {
    local id
    printf '\nCPU trial failed. Checking the disposable Ollama container before cleanup.\n' >&2
    if ! id="$("${compose[@]}" ps --all -q audrey-embeddings)" || [[ ! "$id" =~ ^[0-9a-f]{12,64}$ ]]; then
        printf 'No unique CPU trial container available for diagnostics.\n' >&2
        return 0
    fi
    docker inspect --type container --format \
        'State={{.State.Status}} exit={{.State.ExitCode}} OOMKilled={{.State.OOMKilled}} restarts={{.RestartCount}} {{.State.Error}}
{{with .State.Health}}Health={{.Status}}{{range .Log}}{{if .ExitCode}}
Health check exit={{.ExitCode}} {{printf "%.500s" .Output}}{{end}}{{end}}{{end}}' "$id" >&2 || true
    # Ollama also prints environment settings and a generated key at startup.
    # Keep only bounded diagnostics from this trial, never the host service.
    docker logs --tail 50 "$id" 2>&1 | awk '
        /server config|env=|ssh-ed25519|PRIVATE KEY/ {next}
        tolower($0) ~ /error|failed|fatal|panic|denied|read-only|level=warn|listening on|no such file|cannot|out of memory/ {
            print substr($0, 1, 500)
        }
    ' >&2 || true
}
cleanup() {
    local status=$?
    trap - EXIT
    if (( status != 0 )); then
        trial_diagnostics || true
    fi
    # The generated project name and the explicit service keep this scoped
    # to the one disposable runner. No live services or volumes are removed.
    if ! "${compose[@]}" down --timeout 5; then
        printf 'Could not stop trial project %s. Check docker compose ls.\n' "$project" >&2
        exit 2
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"${compose[@]}" --progress plain up --no-deps -d --wait --wait-timeout 30 audrey-embeddings
cpu_id="$("${compose[@]}" ps -q audrey-embeddings)"
[[ "$cpu_id" =~ ^[0-9a-f]{12,64}$ ]] || die 'CPU container unavailable.'
docker run --rm --pull never --no-healthcheck --read-only --cap-drop ALL \
    --security-opt no-new-privileges:true --network "container:$cpu_id" \
    --mount "type=bind,src=$PWD/config.yaml,dst=/app/config.yaml,readonly" \
    --mount "type=bind,src=$PWD/scripts/ops/check_cpu_embeddings.py,dst=/check.py,readonly" \
    --entrypoint /opt/venv/bin/python "$image" -I -B -u /check.py
