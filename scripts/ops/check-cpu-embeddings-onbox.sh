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
cleanup() {
    local status=$?
    trap - EXIT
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
"${compose[@]}" up --no-deps -d --wait --wait-timeout 30 audrey-embeddings
cpu_id="$("${compose[@]}" ps -q audrey-embeddings)"
[[ "$cpu_id" =~ ^[0-9a-f]{12,64}$ ]] || die 'CPU container unavailable.'
docker run --rm --pull never --no-healthcheck --read-only --cap-drop ALL \
    --security-opt no-new-privileges:true --network "container:$cpu_id" \
    --mount "type=bind,src=$PWD/config.yaml,dst=/app/config.yaml,readonly" \
    --mount "type=bind,src=$PWD/scripts/ops/check_cpu_embeddings.py,dst=/check.py,readonly" \
    --entrypoint /opt/venv/bin/python "$image" -I -B -u /check.py
