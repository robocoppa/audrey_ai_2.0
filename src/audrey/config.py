"""Config loader.

Merges two sources (env wins):
  1. `config.yaml` at the repo root (or `AUDREY_CONFIG` env var)
  2. Environment variables listed in `EnvOverrides` (12-factor friendly)

config.yaml is the source of truth for the model registry and pipeline
knobs. Explicit environment overrides exist for deployment addresses and
short-lived experiments; every override that displaces YAML is recorded and
logged at startup.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from audrey.embedding_profile import CPU_EMBEDDING_URL


class EnvOverrides(BaseSettings):
    """Env-driven settings. These override `config.yaml` where they overlap."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    audrey_config: Path = Field(default=Path("config.yaml"), alias="AUDREY_CONFIG")

    # Ollama
    ollama_host: str = Field(default="http://ollama:11434", alias="OLLAMA_HOST")
    cpu_embeddings: bool = Field(default=False, alias="AUDREY_CPU_EMBEDDINGS")

    @property
    def embedding_host(self) -> str:
        return CPU_EMBEDDING_URL if self.cpu_embeddings else self.ollama_host

    # Qdrant
    qdrant_host: str = Field(default="qdrant", alias="QDRANT_HOST")
    qdrant_port: int = Field(default=6333, alias="QDRANT_PORT")
    chat_archive_collection: str = Field(default="kb_chat_archive", alias="CHAT_ARCHIVE_COLLECTION")

    # Tools (comma-separated URLs). Default None so YAML's `tools.servers`
    # wins when the env var is unset; setting TOOL_SERVERS overrides YAML.
    tool_servers: str | None = Field(default=None, alias="TOOL_SERVERS")

    # KB dataset paths (comma-separated). Default None so YAML's
    # `kb.dataset_paths` wins when KB_DATASET_PATHS is unset.
    kb_dataset_paths: str | None = Field(default=None, alias="KB_DATASET_PATHS")

    # Optional native-browser identity provider. Startup validates the provider
    # settings when enabled; personal tokens remain available independently.
    cloudflare_access_enabled: bool = Field(
        default=False,
        alias="CLOUDFLARE_ACCESS_ENABLED",
    )
    cloudflare_access_team_domain: str = Field(
        default="",
        alias="CLOUDFLARE_ACCESS_TEAM_DOMAIN",
    )
    cloudflare_access_audience: str = Field(
        default="",
        alias="CLOUDFLARE_ACCESS_AUDIENCE",
    )


    kb_service_token: str = Field(default="", alias="KB_SERVICE_TOKEN")

    # Pipeline tunables (override YAML)
    complexity_token_threshold: int | None = Field(default=None, alias="COMPLEXITY_TOKEN_THRESHOLD")
    gpu_concurrency: int | None = Field(default=None, alias="GPU_CONCURRENCY")
    tool_max_rounds: int | None = Field(default=None, alias="TOOL_MAX_ROUNDS")
    planning_min_tokens: int | None = Field(default=None, alias="PLANNING_MIN_TOKENS")
    max_deep_workers_cloud: int | None = Field(default=None, alias="MAX_DEEP_WORKERS_CLOUD")
    max_inflight_per_user: int | None = Field(default=None, alias="MAX_INFLIGHT_PER_USER")

    # Video job lease knobs (override `kb.video` in YAML). Env-overridable
    # specifically so the Phase 33 lease verification doesn't require editing
    # `config.yaml` on the box — that edit dirties the deployed working tree
    # and has to be reverted by hand afterwards, which is the kind of step
    # that gets forgotten and silently leaves production on a 1-minute lease.
    # Put VIDEO_LEASE_MINUTES=1 in `.env` (gitignored) instead, and delete the
    # line when the run is over.
    # Diagnostic traces. ⚠️ Here rather than only in `config.yaml` because they
    # are TEMPORARY toggles on a TRACKED file that is under active development:
    # flipping one in the yaml leaves a working-tree diff that every subsequent
    # `git pull` has to be worked around, and on 2026-08-12 an on-box `sed`
    # aimed at one of them overwrote the other and produced a duplicate key
    # (YAML keeps the LAST, so the flag read `false` while looking `true`).
    # `.env` is gitignored, so setting them there survives every pull untouched.
    debug_context_trace: bool | None = Field(default=None, alias="DEBUG_CONTEXT_TRACE")
    debug_research_trace: bool | None = Field(default=None, alias="DEBUG_RESEARCH_TRACE")
    debug_panel_drafts: bool | None = Field(default=None, alias="DEBUG_PANEL_DRAFTS")
    complexity_log_breakdown: bool | None = Field(
        default=None, alias="COMPLEXITY_LOG_BREAKDOWN")
    log_incoming_payload: bool | None = Field(
        default=None, alias="LOG_INCOMING_PAYLOAD")
    # ⚠️ PII-BEARING — logs the first 500 chars of every incoming message, and
    # `config.yaml` says to leave it off in normal operation. That makes it the
    # single toggle most worth having here rather than in a tracked file: it is
    # turned on for one debugging session and MUST come off again, and leaving
    # it as a yaml diff is how it survives a deploy unnoticed. Being an env
    # override also means it shows up in the startup ENV OVERRIDE warning.
    log_incoming_payload_content: bool | None = Field(
        default=None, alias="LOG_INCOMING_PAYLOAD_CONTENT")

    # The ReAct compaction dials. ⚠️ Env-overridable because the A-B-A rule
    # this repo runs on makes them THREE config edits per experiment (set,
    # revert, set again), each on a tracked file, each needing a
    # force-recreate. `compress_keep_last` alone was the subject of the
    # 2026-08-12 investigation into why paged answers lose their earlier
    # pages; running that A-B-A by editing `config.yaml` on the box is how the
    # working tree ends up dirty for days.
    #
    # ⚠️ NOT env-overridable, and deliberately: model pools, prompts, and the
    # registry. Those are settings rather than experiments, several are
    # cross-validated at load (`_validate_deep_panel_pools`), and every
    # override makes the committed config less true. `active_env_overrides` is
    # the mitigation, not a licence to override everything.
    react_compress_keep_last: int | None = Field(default=None, alias="REACT_COMPRESS_KEEP_LAST")
    react_compress_after_round: int | None = Field(default=None, alias="REACT_COMPRESS_AFTER_ROUND")
    react_max_tool_result_chars: int | None = Field(
        default=None, alias="REACT_MAX_TOOL_RESULT_CHARS")

    # Thinking for passthrough turns — an A-B knob for the eval sweeps, which
    # reach their models only through that route. Tri-state on purpose: unset
    # means "leave config alone", and config's own default is null, which
    # sends no `think` field. `bool | None` rather than `bool` so that
    # PASSTHROUGH_THINK=0 is a real "off" and not indistinguishable from
    # absence — the whole point is comparing off against the default.
    passthrough_think: bool | None = Field(default=None, alias="PASSTHROUGH_THINK")

    video_lease_minutes: int | None = Field(default=None, alias="VIDEO_LEASE_MINUTES")
    video_max_attempts: int | None = Field(default=None, alias="VIDEO_MAX_ATTEMPTS")

    # KB watcher toggle (Pydantic Settings parses 1/true/yes as True)
    kb_watcher_enabled: bool = Field(default=False, alias="KB_WATCHER_ENABLED")


class Config:
    """Merged YAML + env view. Access via `get_config()`."""

    def __init__(self, yaml_cfg: dict[str, Any], env: EnvOverrides) -> None:
        self._merged = yaml_cfg
        self.env = env
        # Which env vars actually displaced a YAML value this boot, as
        # {"ENV_NAME": value}. See `active_env_overrides`.
        self._applied: dict[str, Any] = {}
        self._apply_env_overrides()

    def _set(self, env_name: str, value: Any, *path: str) -> None:
        """Write `value` at `path` in the merged config and record that it was
        an override. Nested keys are created as needed."""
        node = self._merged
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = value
        self._applied[env_name] = value

    def _apply_env_overrides(self) -> None:
        if (v := self.env.complexity_token_threshold) is not None:
            self._set("COMPLEXITY_TOKEN_THRESHOLD", v, "complexity", "token_threshold")
        if (v := self.env.gpu_concurrency) is not None:
            self._set("GPU_CONCURRENCY", v, "gpu", "concurrency")
        if (v := self.env.tool_max_rounds) is not None:
            self._set("TOOL_MAX_ROUNDS", v, "tools", "max_rounds")
        if (v := self.env.planning_min_tokens) is not None:
            self._set("PLANNING_MIN_TOKENS", v, "agentic", "planning", "min_prompt_tokens")
        if (v := self.env.max_deep_workers_cloud) is not None:
            self._set("MAX_DEEP_WORKERS_CLOUD", v, "agentic", "max_deep_workers_cloud")
        if (v := self.env.max_inflight_per_user) is not None:
            self._set("MAX_INFLIGHT_PER_USER", v, "fairness", "max_inflight_per_user")
        if (v := self.env.tool_servers) is not None:
            self._set("TOOL_SERVERS",
                      [s.strip() for s in v.split(",") if s.strip()],
                      "tools", "servers")
        if (v := self.env.kb_dataset_paths) is not None:
            self._set("KB_DATASET_PATHS",
                      [p.strip() for p in v.split(",") if p.strip()],
                      "kb", "dataset_paths")
        if (v := self.env.debug_context_trace) is not None:
            self._set("DEBUG_CONTEXT_TRACE", v, "agentic", "debug_context_trace")
        if (v := self.env.debug_research_trace) is not None:
            self._set("DEBUG_RESEARCH_TRACE", v, "agentic", "debug_research_trace")
        if (v := self.env.debug_panel_drafts) is not None:
            self._set("DEBUG_PANEL_DRAFTS", v, "agentic", "debug_panel_drafts")
        if (v := self.env.complexity_log_breakdown) is not None:
            self._set("COMPLEXITY_LOG_BREAKDOWN", v, "complexity", "log_breakdown")
        if (v := self.env.log_incoming_payload) is not None:
            self._set("LOG_INCOMING_PAYLOAD", v, "debug", "log_incoming_payload")
        if (v := self.env.log_incoming_payload_content) is not None:
            self._set("LOG_INCOMING_PAYLOAD_CONTENT", v,
                      "debug", "log_incoming_payload_content")
        if (v := self.env.react_compress_keep_last) is not None:
            self._set("REACT_COMPRESS_KEEP_LAST", v, "agentic", "react", "compress_keep_last")
        if (v := self.env.react_compress_after_round) is not None:
            self._set("REACT_COMPRESS_AFTER_ROUND", v, "agentic", "react", "compress_after_round")
        if (v := self.env.react_max_tool_result_chars) is not None:
            self._set("REACT_MAX_TOOL_RESULT_CHARS", v, "agentic", "react", "max_tool_result_chars")
        if (v := self.env.passthrough_think) is not None:
            self._set("PASSTHROUGH_THINK", v, "passthrough", "think")
        if (v := self.env.video_lease_minutes) is not None:
            self._set("VIDEO_LEASE_MINUTES", v, "kb", "video", "lease_minutes")
        if (v := self.env.video_max_attempts) is not None:
            self._set("VIDEO_MAX_ATTEMPTS", v, "kb", "video", "max_attempts")

    @property
    def active_env_overrides(self) -> dict[str, Any]:
        """Every env var that displaced a YAML value this boot.

        ⚠️ This exists because env overrides have a real cost, and it is the
        one `config.yaml` already warns about for `VIDEO_LEASE_MINUTES`: "a
        forgotten override is invisible". The committed config stops describing
        what is running, and nothing in the file says so. Logged at startup so
        the answer to "what is this box actually doing" is one grep away
        instead of a deduction.
        """
        return dict(self._applied)

    # Convenient typed accessors — add more as needed in later phases.
    @property
    def version(self) -> str:
        return self._merged.get("version", "0.0.0")

    @property
    def router(self) -> dict[str, Any]:
        return self._merged.get("router", {})

    @property
    def model_registry(self) -> dict[str, list[dict[str, Any]]]:
        return self._merged.get("model_registry", {})

    @property
    def timeouts(self) -> dict[str, int]:
        return self._merged.get("timeouts", {})

    @property
    def tools(self) -> dict[str, Any]:
        return self._merged.get("tools", {})

    @property
    def skills(self) -> dict[str, Any]:
        return self._merged.get("skills", {})

    @property
    def thinking(self) -> dict[str, Any]:
        """Deep-panel thinking policy. ⚠️ Top-level, NOT under `deep_panel` —
        `_validate_deep_panel_pools` treats every key there as a task pool."""
        return self._merged.get("thinking", {})

    @property
    def raw(self) -> dict[str, Any]:
        return self._merged


def _load_yaml(path: Path) -> dict[str, Any]:
    # Intentional fast-fail: a missing or malformed config has no sensible
    # default, so we let the exception bubble out of lifespan and crash the
    # process. Asymmetric with the qdrant boot path, which degrades.
    if not path.exists():
        raise FileNotFoundError(
            f"config.yaml not found at {path}. Set AUDREY_CONFIG or run from repo root."
        )
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict at top level of {path}, got {type(data).__name__}")
    return data


def _validate_deep_panel_pools(merged: dict[str, Any]) -> None:
    """Reject deep-panel configs with a missing required role or an unknown
    model name in any model slot.

    Two pool shapes are validated:

    - **Flat pools** (`deep_panel`, `deep_panel_cloud`, `deep_panel_local`):
      require a `synthesizer`; name models in `workers` / `synthesizer` /
      `fallback_synth`.
    - **Staged pool** (`deep_panel_research`): a body carrying a
      `researchers` list is the staged `audrey_research` shape. It requires
      `researchers` (non-empty), `verifier`, and `writer`; names models in
      `researchers[*]` / `verifier` / `factchecker` / `fallback_factcheck` /
      `writer` / `fallback_synth`. It has no
      `synthesizer` — the writer produces the answer.

    Both shapes may name a separate `fallback_cloud_worker` for a cloud
    draft slot. This role is unavailable to local-only panels.

    Two failure modes this catches at boot instead of at request time:

    1. A pool/task missing its required role — the pipeline would `KeyError`
       (flat: `pick_synthesizer`) or have nothing to dispatch (staged) on the
       first request.
    2. A model name absent from `model_registry`. At request time an unknown
       model passes `HealthTracker.is_healthy` (unknown → True), then fails
       the Ollama call — wasting a GPU-gate slot on a model that can't load
       before degrading. Catching it here turns a silent dud-fallback into a
       loud boot failure.
       ⚠️ `ModelRegistry.location_of` falls back to "local" for such a name
       UNLESS its Ollama tag says `:cloud`; that inference keeps an off-box
       model off the GPU gate, but it is not a substitute for this check —
       an unregistered model is still a dud slot wherever it would run.

    Same fast-fail posture as `_load_yaml`.
    """
    registry_names: set[str] = set()
    cloud_names: set[str] = set()
    for specs in (merged.get("model_registry") or {}).values():
        if isinstance(specs, list):
            for spec in specs:
                if isinstance(spec, dict) and spec.get("name"):
                    registry_names.add(str(spec["name"]))
                    if spec.get("location") == "cloud":
                        cloud_names.add(str(spec["name"]))

    errors: list[str] = []
    for pool_key in (k for k in merged if k.startswith("deep_panel")):
        pool = merged.get(pool_key) or {}
        if not isinstance(pool, dict):
            errors.append(f"{pool_key}: expected dict, got {type(pool).__name__}")
            continue
        for task, body in pool.items():
            if not isinstance(body, dict):
                errors.append(f"{pool_key}/{task}: expected dict, got {type(body).__name__}")
                continue
            # A `researchers` key marks the staged `audrey_research` shape;
            # everything else is a flat panel. The two have different required
            # roles and different model-bearing slots.
            staged = "researchers" in body
            named: list[tuple[str, str]] = []
            if staged:
                researchers = body.get("researchers") or []
                if not researchers:
                    errors.append(f"{pool_key}/{task}: `researchers` must be non-empty")
                for slot in ("verifier", "writer"):
                    if not body.get(slot):
                        errors.append(f"{pool_key}/{task}: missing required `{slot}` key")
                for r in researchers:
                    named.append(("researcher", str(r)))
                # `factchecker` and its `fallback_factcheck` are optional
                # (omit both → stage skipped); validated only when present.
                for slot in ("verifier", "factchecker", "fallback_factcheck",
                             "writer", "fallback_synth"):
                    if body.get(slot):
                        named.append((slot, str(body[slot])))
            else:
                if not body.get("synthesizer"):
                    errors.append(f"{pool_key}/{task}: missing required `synthesizer` key")
                for w in (body.get("workers") or []):
                    named.append(("worker", str(w)))
                for slot in ("synthesizer", "fallback_synth"):
                    if body.get(slot):
                        named.append((slot, str(body[slot])))
            if "fallback_cloud_worker" in body:
                fallback = body["fallback_cloud_worker"]
                if (pool_key == "deep_panel_local" or not isinstance(fallback, str)
                        or fallback not in cloud_names):
                    errors.append(
                        f"{pool_key}/{task}: fallback_cloud_worker requires a registered cloud model "
                        "in a cloud-enabled pool"
                    )
                elif fallback in (body.get("researchers" if staged else "workers") or ()):
                    errors.append(f"{pool_key}/{task}: fallback_cloud_worker duplicates a primary worker")
            # Every named model must exist in the registry, or scheduling
            # (local vs cloud) and health checks operate on a phantom. Skip
            # this check entirely when no registry is present (stripped-down
            # configs have nothing to validate against).
            if not registry_names:
                continue
            for slot, name in named:
                if name not in registry_names:
                    errors.append(
                        f"{pool_key}/{task}: {slot} {name!r} is not in model_registry"
                    )
    if errors:
        bullets = "\n  - " + "\n  - ".join(errors)
        raise ValueError(f"Invalid deep-panel configuration:{bullets}")


def _validate_application(merged: dict[str, Any]) -> None:
    """Reject native application-state settings that cannot be opened safely."""

    application = merged.get("application")
    if application is None:
        return
    if not isinstance(application, dict):
        raise ValueError("Invalid application configuration: expected an object")
    sqlite_path = application.get("sqlite_path", "/data/audrey_app.sqlite")
    if not isinstance(sqlite_path, str) or not sqlite_path.strip():
        raise ValueError("Invalid application.sqlite_path: expected a path")


def _validate_native_models(merged: dict[str, Any]) -> None:
    """Keep the native catalog aligned with the passthrough allowlist."""

    native = merged.get("native_models")
    if native is None:
        return
    if not isinstance(native, dict):
        raise ValueError("Invalid native_models configuration: expected an object")
    defaults = native.get("direct_defaults", {}) or {}
    entries = native.get("entries", {}) or {}
    if not isinstance(defaults, dict) or not isinstance(entries, dict):
        raise ValueError(
            "Invalid native_models configuration: defaults and entries must be objects"
        )

    allowed_audiences = {"users", "testers", "bots", "admins"}
    allowed_direct_capabilities = {"text", "thinking"}
    allowed_presentations = {
        "auto",
        "fast",
        "deep",
        "research",
        "local",
        "cloud",
        "video",
    }
    errors: list[str] = []
    unknown_native_keys = sorted(set(native) - {"direct_defaults", "entries", "excluded_tags"})
    if unknown_native_keys:
        errors.append("unsupported fields: " + ", ".join(unknown_native_keys))
    excluded = native.get("excluded_tags", [])
    if not isinstance(excluded, list) or not all(
        isinstance(tag, str) and tag and tag == tag.strip() for tag in excluded
    ):
        errors.append("excluded_tags: expected a list of exact model tags")
    elif len(set(excluded)) != len(excluded):
        errors.append("excluded_tags: duplicate model tag")
    passthrough = merged.get("passthrough") or {}
    if not isinstance(passthrough, dict):
        errors.append("passthrough: expected an object")
        allowed_model_values: object = ()
    else:
        allowed_model_values = passthrough.get("allowed_models") or ()
    if isinstance(allowed_model_values, (str, bytes)) or not isinstance(
        allowed_model_values,
        (list, tuple),
    ):
        errors.append("passthrough.allowed_models: expected a list")
        allowed_model_values = ()
    allowed_models: set[str] = set()
    for value in allowed_model_values:
        if not isinstance(value, str) or not value.strip():
            errors.append("passthrough.allowed_models: model ids must be non-empty strings")
            continue
        if value != value.strip():
            errors.append(
                f"passthrough.allowed_models: model id {value!r} has surrounding whitespace"
            )
            continue
        if len(value) > 193:
            errors.append(
                f"passthrough.allowed_models: model id {value!r} is too long"
            )
            continue
        if value in allowed_models:
            errors.append(f"passthrough.allowed_models: duplicate model id {value!r}")
            continue
        allowed_models.add(value)

    valid_entries: set[str] = set()
    bodies: list[tuple[str, object]] = [("direct_defaults", defaults)]
    for model_id, body in entries.items():
        if not isinstance(model_id, str) or not model_id.strip():
            errors.append("entries: model ids must be non-empty strings")
            continue
        if model_id != model_id.strip():
            errors.append(f"entries: model id {model_id!r} has surrounding whitespace")
            continue
        if len(model_id) > 193:
            errors.append(f"entries: model id {model_id!r} is too long")
            continue
        valid_entries.add(model_id)
        bodies.append((model_id, body))

    for label, body in bodies:
        if not isinstance(body, dict):
            errors.append(f"{label}: expected an object")
            continue
        allowed_fields = {"enabled", "audience", "num_ctx", "max_tokens"}
        if label != "direct_defaults":
            allowed_fields |= {"label", "description", "presentation", "capabilities"}
        unknown_fields = sorted(set(body) - allowed_fields)
        if unknown_fields:
            errors.append(f"{label}: unsupported fields: " + ", ".join(unknown_fields))
        audience = body.get("audience")
        if audience is not None and audience not in allowed_audiences:
            errors.append(f"{label}: unsupported audience {audience!r}")
        enabled = body.get("enabled")
        if enabled is not None and not isinstance(enabled, bool):
            errors.append(f"{label}: enabled must be true or false")
        for key in ("num_ctx", "max_tokens"):
            value = body.get(key)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                errors.append(f"{label}: {key} must be a positive integer")
        if label == "direct_defaults":
            continue
        for key in ("label", "description"):
            value = body.get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                errors.append(f"{label}: {key} must be a non-empty string")
        presentation = body.get("presentation")
        if presentation is not None and presentation not in allowed_presentations:
            errors.append(f"{label}: unsupported presentation {presentation!r}")
        capabilities = body.get("capabilities")
        if capabilities is not None:
            if isinstance(capabilities, (str, bytes)) or not isinstance(
                capabilities,
                (list, tuple),
            ):
                errors.append(f"{label}: capabilities must be a list")
            elif not capabilities or any(
                not isinstance(capability, str) or not capability.strip()
                for capability in capabilities
            ):
                errors.append(
                    f"{label}: capabilities must contain non-empty strings"
                )
            else:
                normalized = [str(capability).strip() for capability in capabilities]
                unsupported = sorted(set(normalized) - allowed_direct_capabilities)
                if unsupported:
                    errors.append(
                        f"{label}: unsupported direct capabilities: "
                        + ", ".join(unsupported)
                    )
                if "text" not in normalized:
                    errors.append(f"{label}: direct capabilities must include text")
                if len(set(normalized)) != len(normalized):
                    errors.append(f"{label}: capabilities must not contain duplicates")

    unknown = sorted(valid_entries - allowed_models)
    if unknown:
        errors.append(
            "entries absent from passthrough.allowed_models: " + ", ".join(unknown)
        )
    if errors:
        bullets = "\n  - " + "\n  - ".join(errors)
        raise ValueError(f"Invalid native_models configuration:{bullets}")


def _validate_upload_limits(merged: dict[str, Any]) -> None:
    """Reject a per-user quota smaller than the largest permitted single upload.

    These are two independent numbers in two separate config blocks that have
    to agree, and nothing about editing either one prompts you to check the
    other. `max_user_bytes` was 1 GiB while `chunked.max_upload_mb` was 2048 —
    so the transport advertised a 2 GiB ceiling that the quota could never
    accept, and any upload over 1 GiB was refused no matter how empty the
    user's storage was.

    That failure is quiet in the worst way: the refusal is a correct-looking
    413 naming the quota, so it reads as "you are out of space" rather than
    "these limits contradict each other". A user with an empty account would
    be told to free some up.

    Checked at boot, alongside the deep-panel pools, for the same reason —
    both are configuration that cannot be wrong at request time without
    someone having already been told something false.
    """
    kb = merged.get("kb") or {}
    if not isinstance(kb, dict):
        return
    quota = kb.get("max_user_bytes")
    chunked = kb.get("chunked") or {}
    per_file_mb = chunked.get("max_upload_mb") if isinstance(chunked, dict) else None
    if not isinstance(quota, int) or not isinstance(per_file_mb, int):
        return

    per_file = per_file_mb * 1024 * 1024
    if quota < per_file:
        raise ValueError(
            "Invalid upload configuration:\n"
            f"  - kb.max_user_bytes ({quota} bytes) is below "
            f"kb.chunked.max_upload_mb ({per_file_mb} MB = {per_file} bytes), "
            "so the largest upload the transport accepts can never fit the "
            "quota. Raise max_user_bytes or lower chunked.max_upload_mb."
        )


def _validate_chat_archive(merged: dict[str, Any]) -> None:
    """Reject archive queue settings that cannot honor their contract."""
    archive = merged.get("chat_archive")
    if archive is None:
        return
    if not isinstance(archive, dict):
        raise ValueError("Invalid chat_archive configuration: expected an object")
    if not isinstance(archive.get("enabled", True), bool):
        raise ValueError("Invalid chat_archive.enabled: expected true or false")
    queue = archive.get("queue", {})
    if not isinstance(queue, dict):
        raise ValueError("Invalid chat_archive.queue configuration: expected an object")

    sqlite_path = queue.get("sqlite_path", "/data/chat_archive_outbox.sqlite")
    maxsize = queue.get("maxsize", 128)
    retry_interval = queue.get("retry_interval_s", 30.0)
    if not isinstance(sqlite_path, str) or not sqlite_path.strip():
        raise ValueError("Invalid chat_archive.queue.sqlite_path: expected a path")
    if isinstance(maxsize, bool) or not isinstance(maxsize, int) or maxsize < 1:
        raise ValueError("Invalid chat_archive.queue.maxsize: expected a positive integer")
    if (
        isinstance(retry_interval, bool)
        or not isinstance(retry_interval, (int, float))
        or retry_interval <= 0
    ):
        raise ValueError(
            "Invalid chat_archive.queue.retry_interval_s: expected a positive number"
        )


def _validate_file_deletion(merged: dict[str, Any]) -> None:
    kb = merged.get("kb", {}) or {}
    deletion = kb.get("file_deletion", {}) or {}
    if not isinstance(deletion, dict):
        raise ValueError("Invalid kb.file_deletion: expected a mapping")
    retry_interval = deletion.get("retry_interval_s", 30.0)
    batch_size = deletion.get("batch_size", 50)
    if (
        isinstance(retry_interval, bool)
        or not isinstance(retry_interval, (int, float))
        or retry_interval <= 0
    ):
        raise ValueError(
            "Invalid kb.file_deletion.retry_interval_s: expected a positive number"
        )
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(
            "Invalid kb.file_deletion.batch_size: expected a positive integer"
        )


_READINESS_COMPONENTS = {
    "ollama",
    "qdrant",
    "custom_tools",
    "chat_archive",
    "kb_watcher",
    "kb_reconciler",
    "skills",
}


_SKILLS_KEYS = {
    "enabled",
    "roots",
    "virtual_models",
    "auto_select",
    "max_active",
    "max_instruction_chars",
    "max_resource_chars",
    "max_bundle_chars",
}


def _validate_skills(merged: dict[str, Any]) -> None:
    """Keep declarative skill settings and native selection opt-in strict."""

    skills = merged.get("skills", {})
    if not isinstance(skills, dict):
        raise ValueError("Invalid skills configuration: expected a mapping")
    if unknown := sorted(set(skills) - _SKILLS_KEYS):
        raise ValueError("Invalid skills configuration: unknown " + ", ".join(unknown))
    if not isinstance(skills.get("enabled", False), bool):
        raise ValueError("Invalid skills.enabled: expected true or false")
    roots = skills.get("roots", ["/app/skills"])
    if (
        not isinstance(roots, list)
        or not roots
        or any(
            not isinstance(root, str)
            or not root.strip()
            or root != root.strip()
            or not Path(root).is_absolute()
            for root in roots
        )
        or len(set(map(Path, roots))) != len(roots)
    ):
        raise ValueError(
            "Invalid skills.roots: expected unique absolute paths"
        )
    virtual_models = skills.get("virtual_models", {})
    if (
        not isinstance(virtual_models, dict)
        or any(
            not isinstance(model, str)
            or model != model.strip()
            or not model.startswith("audrey_")
            or not isinstance(skill_id, str)
            or skill_id != skill_id.strip()
            or not skill_id
            for model, skill_id in virtual_models.items()
        )
    ):
        raise ValueError(
            "Invalid skills.virtual_models: expected model-to-skill mapping"
        )
    auto_select = skills.get("auto_select", False)
    if not isinstance(auto_select, bool):
        raise ValueError("Invalid skills.auto_select: expected true or false")
    max_active = skills.get("max_active", 1)
    if (
        isinstance(max_active, bool)
        or not isinstance(max_active, int)
        or max_active != 1
    ):
        raise ValueError("Invalid skills.max_active: expected exactly 1")
    sizes: dict[str, int] = {}
    for key, default in (
        ("max_instruction_chars", 12_000),
        ("max_resource_chars", 12_000),
        ("max_bundle_chars", 32_000),
    ):
        value = skills.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"Invalid skills.{key}: expected a positive integer")
        sizes[key] = value
    if sizes["max_bundle_chars"] < max(
        sizes["max_instruction_chars"],
        sizes["max_resource_chars"],
    ):
        raise ValueError(
            "Invalid skills.max_bundle_chars: must cover each individual limit"
        )


def _validate_readiness(merged: dict[str, Any]) -> None:
    readiness = merged.get("readiness", {}) or {}
    if not isinstance(readiness, dict):
        raise ValueError("Invalid readiness: expected a mapping")
    required = readiness.get("required_components", ["ollama"])
    if not isinstance(required, list) or any(
        not isinstance(item, str) for item in required
    ):
        raise ValueError(
            "Invalid readiness.required_components: expected a list of names"
        )
    unknown = sorted(set(required) - _READINESS_COMPONENTS)
    if unknown:
        raise ValueError(
            "Invalid readiness.required_components: unknown "
            + ", ".join(unknown)
        )
    for key, default in (("probe_timeout_s", 2.0), ("cache_ttl_s", 5.0)):
        value = readiness.get(key, default)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or value < 0
            or (key == "probe_timeout_s" and value == 0)
        ):
            qualifier = "positive" if key == "probe_timeout_s" else "non-negative"
            raise ValueError(
                f"Invalid readiness.{key}: expected a {qualifier} number"
            )


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Load config once per process. Tests can call `get_config.cache_clear()`."""
    env = EnvOverrides()
    # Resolve config path relative to CWD if not absolute
    cfg_path = env.audrey_config if env.audrey_config.is_absolute() else Path.cwd() / env.audrey_config
    yaml_cfg = _load_yaml(cfg_path)
    cfg = Config(yaml_cfg, env)
    _validate_deep_panel_pools(cfg.raw)
    _validate_application(cfg.raw)
    _validate_native_models(cfg.raw)
    _validate_upload_limits(cfg.raw)
    _validate_chat_archive(cfg.raw)
    _validate_file_deletion(cfg.raw)
    _validate_skills(cfg.raw)
    _validate_readiness(cfg.raw)
    return cfg


# Convenience for tests/REPL
def reload_config() -> Config:
    get_config.cache_clear()
    return get_config()


__all__ = [
    "Config",
    "EnvOverrides",
    "_validate_application",
    "_validate_native_models",
    "_validate_readiness",
    "_validate_skills",
    "get_config",
    "reload_config",
]
