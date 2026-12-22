"""Deployment-defined models filtered by Audrey-owned access groups.

The YAML defines what this deployment can run. SQLite policies define who may
see and invoke each entry. Keeping those responsibilities separate lets an
administrator change access without turning the database into a second model
registry.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import time
from dataclasses import dataclass, field, replace
from typing import Any, Literal
from urllib.parse import quote

from audrey.app_state import ApplicationStore, ModelAccessPolicy, ModelPublicationProfile
from audrey.config import Config
from audrey.identity import Principal
from audrey.models.ollama import OllamaError
from audrey.models.registry import ModelRegistry

ModelKind = Literal["workflow", "direct"]
ModelAudience = Literal["users", "testers", "bots", "admins"]
InventorySource = Literal["ollama", "configuration"]

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ServedModel:
    """One stable native model selection and its execution target."""

    id: str
    label: str
    description: str
    kind: ModelKind
    mode: str
    protocol_model: str
    concrete_model: str
    presentation: str
    capabilities: tuple[str, ...]
    enabled: bool
    audience: ModelAudience
    visibility: Literal["public", "restricted"] = "public"
    roles: tuple[str, ...] = ("users",)
    portrait_url: str = ""
    num_ctx: int | None = None
    max_tokens: int | None = None
    modified_at: dt.datetime | None = None
    # Keep the installed version internal so a changed tag can retire old scores.
    digest: str = ""


@dataclass(frozen=True, slots=True)
class ModelInventory:
    """Runtime model definitions plus the source used to build them."""

    models: tuple[ServedModel, ...]
    source: InventorySource
    warning: str = ""


_WORKFLOWS: tuple[ServedModel, ...] = (
    ServedModel(
        id="auto",
        label="Auto",
        description="Audrey chooses the right path for the request.",
        kind="workflow",
        mode="auto",
        protocol_model="audrey_auto",
        concrete_model="",
        presentation="auto",
        capabilities=("text", "files", "tools"),
        enabled=True,
        audience="users",
    ),
    ServedModel(
        id="fast",
        label="Fast",
        description="A quick answer from Audrey's fast path.",
        kind="workflow",
        mode="fast",
        protocol_model="audrey_fast",
        concrete_model="",
        presentation="fast",
        capabilities=("text", "files", "tools"),
        enabled=True,
        audience="users",
    ),
    ServedModel(
        id="deep",
        label="Deep",
        description="Planning, a model panel, and synthesis.",
        kind="workflow",
        mode="deep",
        protocol_model="audrey_deep",
        concrete_model="",
        presentation="deep",
        capabilities=("text", "files", "tools"),
        enabled=True,
        audience="users",
    ),
    ServedModel(
        id="research",
        label="Research",
        description="Grounded research with verification and sources.",
        kind="workflow",
        mode="research",
        protocol_model="audrey_research",
        concrete_model="",
        presentation="research",
        capabilities=("text", "files", "tools", "web"),
        enabled=True,
        audience="users",
    ),
    ServedModel(
        id="local",
        label="Local",
        description="Audrey's deep workflow using local models only.",
        kind="workflow",
        mode="local",
        protocol_model="audrey_local",
        concrete_model="",
        presentation="local",
        capabilities=("text", "files", "tools"),
        enabled=True,
        audience="users",
    ),
    ServedModel(
        id="cloud",
        label="Cloud",
        description="Audrey's deep workflow using cloud models only.",
        kind="workflow",
        mode="cloud",
        protocol_model="audrey_cloud",
        concrete_model="",
        presentation="cloud",
        capabilities=("text", "files", "tools"),
        enabled=True,
        audience="users",
    ),
    ServedModel(
        id="video",
        label="Video",
        description="Audrey's workflow for video questions.",
        kind="workflow",
        mode="video",
        protocol_model="audrey_video",
        concrete_model="",
        presentation="video",
        capabilities=("text", "files", "tools", "video"),
        enabled=True,
        audience="users",
    ),
)


def configured_models(cfg: Config) -> tuple[ServedModel, ...]:
    """Build the catalog from static workflows and allowed direct models."""

    native = cfg.raw.get("native_models") or {}
    direct_defaults = native.get("direct_defaults") or {}
    overrides = native.get("entries") or {}
    models = list(_WORKFLOWS)
    if (cfg.raw.get("private_processing") or {}).get("enabled") is True:
        # Keep Private beside the local workflow even when workflows reorder.
        private_position = next(
            index + 1 for index, model in enumerate(models) if model.id == "local"
        )
        models.insert(private_position, ServedModel(
            id="private", label="Private",
            description="Combines two local drafts with private document and calculation tools. No web or shared memory.",
            kind="workflow", mode="local", protocol_model="audrey_local", concrete_model="",
            presentation="local", capabilities=("text", "files", "tools", "private"),
            enabled=True, audience="users",
        ))
    passthrough = cfg.raw.get("passthrough") or {}
    if not passthrough.get("enabled", False):
        return tuple(models)

    registry = ModelRegistry(cfg)
    excluded = set(native.get("excluded_tags", ()))
    for concrete in passthrough.get("allowed_models") or ():
        if concrete in excluded:
            continue
        models.append(
            _direct_model(
                str(concrete),
                direct_defaults=direct_defaults,
                overrides=overrides,
                registry=registry,
            )
        )
    return tuple(models)


async def discover_models(cfg: Config, ollama: Any | None) -> ModelInventory:
    """Prefer Ollama's installed tags over the compatibility allowlist.

    `passthrough.allowed_models` remains the explicit contract for `/v1`
    compatibility clients. The native application is different: it discovers
    installed tags, removes excluded tags before policy overrides, then applies
    Audrey's enabled/audience policies. If discovery is unavailable, the configured
    catalog is retained so Audrey workflows and known recovery controls remain
    usable.
    """

    configured = configured_models(cfg)
    passthrough = cfg.raw.get("passthrough") or {}
    tags = getattr(ollama, "tags", None)
    if not passthrough.get("enabled", False) or not callable(tags):
        return ModelInventory(configured, "configuration")
    try:
        installed = await tags()
    except OllamaError as exc:
        log.warning("native model discovery failed; using configured fallback: %s", exc)
        return ModelInventory(
            configured,
            "configuration",
            "Ollama model discovery is unavailable; showing configured fallback models.",
        )

    native = cfg.raw.get("native_models") or {}
    direct_defaults = native.get("direct_defaults") or {}
    overrides = native.get("entries") or {}
    registry = ModelRegistry(cfg)
    tags_with_dates = _installed_tags(installed)
    excluded = set(native.get("excluded_tags", ()))
    workflows = tuple(model for model in configured if model.kind == "workflow")
    directs = tuple(
        _direct_model(
            concrete,
            direct_defaults=direct_defaults,
            overrides=overrides,
            registry=registry,
            modified_at=modified_at,
            digest=digest,
        )
        for concrete, modified_at, digest in tags_with_dates
        if concrete not in excluded
    )
    warning = ""
    if not directs:
        warning = ("All installed models are excluded from the catalog."
                   if tags_with_dates else "Ollama reported no installed models.")
    return ModelInventory(workflows + directs, "ollama", warning)


async def catalog_for_principal(
    cfg: Config,
    store: ApplicationStore,
    principal: Principal,
    *,
    include_hidden: bool = False,
    ollama: Any | None = None,
    inventory: tuple[ServedModel, ...] | None = None,
) -> tuple[ServedModel, ...]:
    """Return models this principal may invoke, with database policy overlays."""

    # Cache definitions and grants only. The current principal is filtered on
    # every call, so roles, account state and hidden access never cross users.
    if inventory is not None:
        models = await _ordered_models(store, inventory)
    else:
        models = await _cached_models(cfg, store, ollama)
    return tuple(
        model for model in models
        if (include_hidden and principal.is_admin)
        or (model.enabled and _model_allows(model, principal))
    )


_CATALOG_TTL_SECONDS = 30.0


@dataclass(slots=True)
class _CatalogCache:
    cfg: Config
    ollama: Any
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    revision: int = -1
    expires_at: float = 0.0
    models: tuple[ServedModel, ...] = ()


async def _cached_models(
    cfg: Config, store: ApplicationStore, ollama: Any | None,
) -> tuple[ServedModel, ...]:
    # The store belongs to one application instance. Do not use a module-global
    # cache: test/deployment instances can share model names but different grants.
    cache = getattr(store, "_model_catalog_cache", None)
    if not isinstance(cache, _CatalogCache) or cache.cfg is not cfg or cache.ollama is not ollama:
        cache = _CatalogCache(cfg, ollama)
        store._model_catalog_cache = cache
    async with cache.lock:
        while True:
            revision = store.model_catalog_revision
            if cache.revision == revision and time.monotonic() < cache.expires_at:
                return cache.models
            discovered = await discover_models(cfg, ollama)
            models = await _ordered_models(store, discovered.models)
            # A concurrent admin save must not publish a snapshot built partly
            # before its commit. Successful mutations increment under SQL's lock.
            if store.model_catalog_revision != revision:
                continue
            cache.models = models
            cache.revision = revision
            ttl = _CATALOG_TTL_SECONDS if discovered.source == "ollama" else 5.0
            cache.expires_at = time.monotonic() + ttl
            return models


async def _ordered_models(
    store: ApplicationStore, available: tuple[ServedModel, ...],
) -> tuple[ServedModel, ...]:
    policies, profiles, order = await asyncio.gather(
        store.list_model_access_policies(),
        store.list_model_publication_profiles(),
        store.list_model_display_order(),
    )
    policies_by_id = {policy.model_id: policy for policy in policies}
    profiles_by_id = {profile.model_id: profile for profile in profiles}

    def display_order(model: ServedModel) -> tuple[int, int, int]:
        kind, position = order.get(model.id, ("", 0))
        ranked = kind == model.kind
        if model.kind == "workflow":
            return (0, 0 if ranked else 1, position if ranked else 0)
        if ranked:
            return (1, 1, position)
        # Discovery already orders dated tags newest first. Put unranked pulls
        # above the saved order and keep undated entries after it.
        return (1, 0 if model.modified_at is not None else 2, 0)

    return tuple(
        _apply_profile(_apply_policy(model, policies_by_id.get(model.id)),
                       profiles_by_id.get(model.id))
        for model in sorted(available, key=display_order)
    )

async def resolve_model(
    cfg: Config,
    store: ApplicationStore,
    principal: Principal,
    model_id: str,
    *,
    ollama: Any | None = None,
) -> ServedModel | None:
    """Resolve an invokable model without revealing inaccessible entries."""

    model_id = str(model_id).strip()
    return next(
        (
            model
            for model in await catalog_for_principal(
                cfg,
                store,
                principal,
                ollama=ollama,
            )
            if model.id == model_id
        ),
        None,
    )


def _apply_policy(
    model: ServedModel,
    policy: ModelAccessPolicy | None,
) -> ServedModel:
    if policy is None:
        return model
    return replace(
        model,
        enabled=policy.enabled,
        audience=policy.audience,
        visibility="restricted" if policy.audience == "admins" else "public",
        roles=() if policy.audience == "admins" else (policy.audience,),
    )


def _apply_profile(
    model: ServedModel,
    profile: ModelPublicationProfile | None,
) -> ServedModel:
    if profile is None:
        return model
    portrait_url = (
        f"/api/model-portraits/{quote(model.id, safe='')}?v={quote(profile.updated_at)}"
        if profile.portrait_mime else ""
    )
    return replace(
        model,
        label=profile.display_name or model.label,
        visibility=profile.visibility,
        roles=profile.roles,
        portrait_url=portrait_url,
    )


def _direct_model(
    concrete: str,
    *,
    direct_defaults: dict[str, Any] | Any,
    overrides: dict[str, Any] | Any,
    registry: ModelRegistry,
    modified_at: dt.datetime | None = None,
    digest: str = "",
) -> ServedModel:
    entry = overrides.get(concrete) or {}
    location = registry.location_of(concrete)
    return ServedModel(
        id=f"direct/{concrete}",
        label=str(entry.get("label") or _model_label(concrete)),
        description=str(
            entry.get("description")
            or f"Talk directly to {concrete} without Audrey orchestration."
        ),
        kind="direct",
        mode="direct",
        protocol_model=f"audrey_passthrough/{concrete}",
        concrete_model=concrete,
        presentation=str(entry.get("presentation") or location),
        capabilities=tuple(entry.get("capabilities") or ("text",)),
        enabled=bool(entry.get("enabled", direct_defaults.get("enabled", True))),
        audience=str(entry.get("audience", direct_defaults.get("audience", "admins"))),
        visibility=(
            "restricted" if str(entry.get("audience", direct_defaults.get("audience", "admins")))
            == "admins" else "public"
        ),
        roles=(
            () if str(entry.get("audience", direct_defaults.get("audience", "admins")))
            == "admins" else (
                str(entry.get("audience", direct_defaults.get("audience", "admins"))),
            )
        ),
        num_ctx=_optional_positive_int(
            entry.get("num_ctx", direct_defaults.get("num_ctx"))
        ),
        max_tokens=_optional_positive_int(
            entry.get("max_tokens", direct_defaults.get("max_tokens"))
        ),
        modified_at=modified_at,
        digest=digest,
    )


def _tag_modified_at(value: object) -> dt.datetime | None:
    if not isinstance(value, str):
        return None
    try:
        modified = dt.datetime.fromisoformat(value)
    except ValueError:
        return None
    return modified if modified.tzinfo is not None else None


def _installed_tags(items: list[dict[str, Any]]) -> list[tuple[str, dt.datetime | None, str]]:
    names: dict[str, tuple[dt.datetime | None, str]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        raw = item.get("model") or item.get("name")
        if not isinstance(raw, str):
            continue
        name = raw.strip()
        if not name:
            continue
        modified = _tag_modified_at(item.get("modified_at"))
        previous, _ = names.get(name, (None, ""))
        if previous is None or (modified is not None and modified > previous):
            digest = item.get("digest")
            names[name] = modified, digest if isinstance(digest, str) else ""
    by_name = [(name, *names[name]) for name in sorted(names, key=lambda name: (name.casefold(), name))]
    earliest = dt.datetime.min.replace(tzinfo=dt.UTC)
    return sorted(by_name, key=lambda item: item[1] or earliest, reverse=True)


def _model_allows(model: ServedModel, principal: Principal) -> bool:
    if principal.status != "active":
        return False
    if principal.is_admin:
        return True
    if model.visibility == "restricted":
        return False
    return bool(set(model.roles) & principal.groups)


def _model_label(concrete: str) -> str:
    base = concrete.split(":", 1)[0]
    return base.replace("-", " ").replace("_", " ").title()


def _optional_positive_int(value: object) -> int | None:
    if value is None:
        return None
    parsed = int(value)
    return parsed if parsed > 0 else None


__all__ = [
    "InventorySource",
    "ModelInventory",
    "ModelAudience",
    "ModelKind",
    "ServedModel",
    "catalog_for_principal",
    "configured_models",
    "discover_models",
    "resolve_model",
]
