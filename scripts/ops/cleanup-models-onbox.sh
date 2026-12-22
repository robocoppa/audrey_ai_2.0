#!/usr/bin/env bash
# Tower only. Preview with no arguments. Pass --apply after deploying Audrey.
set -euo pipefail
IFS=$'\n\t'

# Explicit tags only. An unconfigured model may belong to another Ollama client.
retired=(
    muse-glimmer:latest
    glm-5.2:cloud glm-5.3:cloud glm-5.3-flash:cloud
    kimi-k2.6:cloud kimi-k2.7-code:cloud kimi-k3:cloud
    deepseek-v4-pro:cloud deepseek-v4-pro:0813 deepseek-v4-pro:0813-cloud
    deepseek-v4-flash:0731-cloud deepseek-v4.1-flash:cloud deepseek-v4.1-flash:1017-cloud
    qwen3.5:397b-cloud qwen3.8:16k qwen3.8:32k qwen3.8:q8-32k
    qwen3.8:27b-mtp-q4_K_M qwen3.8:27b-mtp-q8_0
    qwen3-embedding:0.6b qwen3-embedding:8b embeddinggemma-2:latest
)
keep=(
    muse-glimmer-1.5:latest mistral-5-nano:latest
    glm-5.4:cloud kimi-k3.1-pro:cloud deepseek-v4.1-flash:1214-cloud
    qwen3.8:latest qwen4:latest qwen3.5:4b qwen3-vl:32b
    qwen3-embedding:4b nomic-embed-text:latest
)

read_inventory() {
    local model
    inventory="$(docker exec ollama ollama list | awk 'NR > 1 {print $1}')"
    for model in "${keep[@]}"; do
        if ! grep -Fxq -- "$model" <<< "$inventory"; then
            echo "Missing required tag $model. Stopping." >&2
            return 1
        fi
    done
}

main() {
    local inventory model
    local -a matches=()
    if (( $# > 1 )) || [[ $# == 1 && $1 != --apply ]]; then
        echo "Usage: bash scripts/ops/cleanup-models-onbox.sh [--apply]" >&2
        return 2
    fi
    read_inventory
    for model in "${retired[@]}"; do
        if grep -Fxq -- "$model" <<< "$inventory"; then
            matches+=("$model")
        fi
    done
    if (( ${#matches[@]} == 0 )); then
        echo "All required tags present. No matching tags to remove."
        return 0
    fi
    printf 'Matched %s\n' "${matches[@]}"
    if [[ ${1:-} != --apply ]]; then
        echo "Preview only. No tags removed."
        return 0
    fi

    # Check the deployed configuration before the first deletion. A tag must
    # be retired explicitly and absent from every other configured role.
    docker exec -i audrey /opt/venv/bin/python - "${matches[@]}" <<'PY'
import sys
from audrey.config import get_config

def strings(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, str):
        yield value

config = get_config().raw
excluded = set(config["native_models"].pop("excluded_tags", []))
blocked = set(sys.argv[1:]) - (excluded - set(strings(config)))
if blocked:
    sys.exit("Deploy the updated Audrey config before removing " + ", ".join(sorted(blocked)))
PY
    for model in "${matches[@]}"; do
        docker exec ollama ollama rm "$model"
    done
    read_inventory
    for model in "${matches[@]}"; do
        if grep -Fxq -- "$model" <<< "$inventory"; then
            echo "Tag still present after removal: $model" >&2
            return 1
        fi
    done
    echo "Removed ${#matches[@]} obsolete tags. All required tags verified."
}

main "$@"
