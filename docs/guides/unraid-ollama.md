# Unraid — Ollama container (canonical reference)

This is the authoritative "how is Ollama configured" reference. Whenever you
recreate or edit the container, diff against this.

For the step-by-step first-time setup, see `phase-1-deploy.md`.

## Container

| | |
|---|---|
| Name | `ollama` |
| Image | `ollama/ollama:latest` |
| Network | `Custom: ollama-net` (resolvable as hostname `ollama`) |
| Port | `11434:11434/tcp` |
| Extra Parameters | `--gpus all --runtime=nvidia` |
| Device entries | **none** (adding any — even with a blank value — breaks startup) |

## Volumes

| Container path | Host path | Purpose |
|---|---|---|
| `/root/.ollama` | `/mnt/user/appdata/ollama` | All Ollama data: model weights (in `./models/`), cloud-bridge keypair (`id_ed25519*`), runtime state. **Weights are ~400 GB — never delete without backup.** |

Single bind mount. No separate `models` share.

## Environment

| Var | Value | Why |
|---|---|---|
| `OLLAMA_HOST` | `0.0.0.0:11434` | Listen on all interfaces inside the container network. |
| `OLLAMA_NUM_PARALLEL` | `1` | One request at a time per model. |
| `OLLAMA_MAX_LOADED_MODELS` | `3` | Tower setting confirmed December 21. This ceiling is independent of Audrey's generation concurrency. Residency also depends on available memory. |
| `NVIDIA_VISIBLE_DEVICES` | `all` | Both 3090 Ti GPUs visible inside the container. |
| `NVIDIA_DRIVER_CAPABILITIES` | `compute,utility` | Enough for inference + nvidia-smi. |

> `OLLAMA_MODELS` is **not** set — Ollama uses the default
> `/root/.ollama/models`, which resolves to `/mnt/user/appdata/ollama/models`
> via the bind mount. Setting it to anything else would orphan your existing
> weights.

## How Audrey reaches it

From inside `ollama-net` (Audrey, custom-tools, open-webui): `http://ollama:11434`.
From the Unraid host or LAN: `http://<unraid-ip>:11434`.

## Common ops

```bash
# Start / stop
docker start ollama
docker stop ollama

# List models
curl -s http://localhost:11434/api/tags | jq '.models[].name' | sort

# Pull a model manually
docker exec ollama ollama pull qwen3.6:35b

# See which model is currently resident in VRAM
docker exec ollama ollama ps

# Watch VRAM / GPU load in real time
watch -n 1 docker exec ollama nvidia-smi

# Tail logs
docker logs -f ollama
```

## Known quirks

- **Ollama Pro cloud models** count against your subscription's concurrent-run
  limit (3). Audrey's `MAX_DEEP_WORKERS_CLOUD=3` respects this.
- **First load of a large local model** (e.g. `llama4:latest` at 67 GB) takes
  longer than subsequent loads because Ollama is mapping it into GPU memory.
  Subsequent calls inside the same session are fast.
- **Switching between large local models** can force an eviction even
  below the configured model count. Tower has two 24 GiB RTX 3090 Ti cards.
  Audrey schedules one GPU generation at a time by default.

## GPU memory in Audrey

`gpu.residency` in `config.yaml` controls the idle time Audrey requests
on each local generation. Qwen 4 and Qwen 3.5 4B get 15 minutes. Other
local generators get one minute. Ollama can reclaim memory sooner.
These [keep-alive settings](https://docs.ollama.com/faq#how-do-i-keep-a-model-loaded-in-memory-or-make-it-unload-immediately)
leave the generation context, output allowance and CPU embedding timers alone.

Audrey samples [Ollama's running models](https://docs.ollama.com/api/ps)
before each preferred model call. If the model has some or all of its
reported size outside VRAM, Audrey requests release at the end of that
call. The next request can load it again. A per-model ten-minute cooldown
prevents repeated immediate releases under sustained pressure. These are
requests to Ollama. Other clients, active contexts and per-card capacity
can still affect placement.

`docker exec audrey /opt/venv/bin/python -m audrey.agent_performance`
shows counts since startup. An absent model is normal on the first call.
Repeated split placements or slow loads on consecutive calls warrant
checking `docker exec ollama ollama ps` and GPU use while the work is running.
The direct benchmark harness separately requests expiry on the last call
for local weights it identified as newly loaded during that run.

## Optional CPU embeddings

Tower has a 32-core Threadripper 7970X, one NUMA node, 62 GiB of visible
RAM and no swap. The separate CPU Ollama in `compose.cpu-embeddings.yaml`
gets 12 CPUs worth of time and 10 GiB of RAM. It has a private network,
no GPU access and read-only mounts for the blob store and the two pinned
tag manifests. Ollama 0.40.25 on Tower uses the Qwen 4B embedding tag
under `manifests-v2/ollama.com/library`. Its legacy file has a different
digest. Nomic's `manifests/registry.ollama.ai/library` file matches the pin.
The v2 tag can be a symlink to a manifest list. Compare the selected model
digest from `/api/tags` with `config.yaml` before changing any mount.
Recreate the service after replacing either manifest. Generation and offline
reindex migrations keep their existing endpoints.

Run `scripts/ops/check-cpu-embeddings-onbox.sh` before enabling this option.
The disposable project runs independently of the active deployment. Check
search speed again under live load. Finish pending Private tasks before
changing routes because they pin their processing policy.

To opt in, add `COMPOSE_FILE=compose.yaml:compose.cpu-embeddings.yaml` to
the project `.env` on Tower, preserving any existing Compose overrides.
Start `audrey-embeddings` with `docker compose up -d --wait audrey-embeddings`,
then rebuild `custom-tools` and `audrey`. The UI is unchanged. To roll back,
stop the embedding service while the overlay is active, restore the previous
Compose file selection and recreate `custom-tools` and `audrey`. The original
model digests and vector formats stay the same.
