"""Server-owned verified runtime for protected native work.

Native Private operations use this runtime for verified local models, private
documents and owned reference tools. Unsupported operations remain unavailable;
ordinary workflow clients and configuration are never mutated.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from copy import copy, deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import httpx

from audrey.conversation_titles import ConversationTitleGenerator
from audrey.embedding_profile import CPU_EMBEDDING_URL
from audrey.kb.embed import text_embedder
from audrey.models.ollama import OllamaClient
from audrey.models.registry import ModelRegistry
from audrey.pipeline.graph import build_graph
from audrey.processing_policy import (
    ProcessingPolicy,
    ProcessingPolicyError,
    _model_name,
    processing_scope,
)
from audrey.references.embedding import reference_embedder
from audrey.references.search import ReferenceSearchService
from audrey.tools.discovery import ToolRegistry


async def _verify_models(ollama: OllamaClient, policy: ProcessingPolicy) -> None:
    """Read only names/metadata; no prompt, file or embedding input is sent."""
    try:
        installed = await ollama.tags()
        for model in policy.local_models:
            policy.assert_local_model_metadata(
                model, installed_models=installed, metadata=await ollama.show(model),
            )
    except ProcessingPolicyError:
        raise
    except Exception:  # noqa: BLE001 - provider diagnostics must not disclose content
        raise ProcessingPolicyError("private_model_unavailable") from None


async def prepare_processing_policy(
    *,
    ollama_base_url: str,
    model_names: Sequence[str],
    optional_model_names: frozenset[str] = frozenset(),
    expected_digests: Mapping[str, str] | None = None,
    allowed_tools: frozenset[str] = frozenset(),
    tool_servers: frozenset[str] = frozenset(),
    cpu_embedding_model: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ProcessingPolicy:
    """Verify a server-selected roster and snapshot its installed model digests.

    Callers supply trusted deployment endpoints and operation-specific names,
    never request-supplied provider settings. Optional configured digest pins
    must agree with the installed roster. Registry location hints do not prove
    the presence of local weights. Only absent, unpinned optional tags can
    be skipped. Every later content call verifies again.
    """
    if (
        isinstance(model_names, (str, bytes)) or not isinstance(model_names, Sequence)
        or any(not isinstance(name, str) for name in model_names)
        or not isinstance(optional_model_names, frozenset)
        or any(_model_name(name) != name for name in optional_model_names)
    ):
        raise ProcessingPolicyError("invalid_processing_policy")
    seed = ProcessingPolicy(
        local_models={name: "0" * 64 for name in (*model_names, *optional_model_names)},
        ollama_base_url=ollama_base_url,
        allowed_tools=allowed_tools,
        tool_servers=tool_servers,
        cpu_embedding_model=cpu_embedding_model,
    )
    if not model_names or len(seed.local_models) != len(model_names) + len(optional_model_names):
        raise ProcessingPolicyError("invalid_processing_policy")
    pins: Mapping[str, str] = {}
    if expected_digests is not None:
        if not isinstance(expected_digests, Mapping):
            raise ProcessingPolicyError("invalid_processing_policy")
        if expected_digests:
            pins = ProcessingPolicy(
                local_models=expected_digests, ollama_base_url=seed.ollama_base_url,
            ).local_models
            if not pins.keys() <= seed.local_models.keys():
                raise ProcessingPolicyError("invalid_processing_policy")

    ollama = OllamaClient(seed.ollama_base_url, trust_env=False, transport=transport)
    try:
        try:
            installed = await ollama.tags()
            digests: dict[str, str] = {}
            for model in seed.local_models:
                matches = []
                for row in installed:
                    if not isinstance(row, Mapping):
                        raise ProcessingPolicyError("local_model_metadata_invalid")
                    names = []
                    for key in ("name", "model"):
                        try:
                            names.append(_model_name(row.get(key)))
                        except ProcessingPolicyError:
                            continue
                    if model in names:
                        matches.append(row)
                if not matches:
                    if model in optional_model_names and model not in pins:
                        continue
                    raise ProcessingPolicyError("local_model_not_installed")
                if len(matches) != 1:
                    raise ProcessingPolicyError("local_model_metadata_invalid")
                digests[model] = matches[0].get("digest")
            policy = ProcessingPolicy(
                local_models=digests, ollama_base_url=seed.ollama_base_url,
                allowed_tools=seed.allowed_tools, tool_servers=seed.tool_servers,
                cpu_embedding_model=seed.cpu_embedding_model,
            )
            if any(policy.local_models[name] != digest for name, digest in pins.items()):
                raise ProcessingPolicyError("local_model_digest_mismatch")
            # A caller in a protected parent scope cannot prepare a weaker child.
            with processing_scope(policy):
                for model in policy.local_models:
                    policy.assert_local_model_metadata(
                        model, installed_models=installed, metadata=await ollama.show(model),
                    )
            return policy
        except ProcessingPolicyError:
            raise
        except Exception:  # noqa: BLE001 - redact untrusted metadata/transport diagnostics
            raise ProcessingPolicyError("private_model_unavailable") from None
    finally:
        await ollama.aclose()


def _private_drafts(raw: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """Resolve verified-role candidates in draft order, with the tool user last."""
    settings = raw["private_processing"]
    chat = _model_name(settings.get("chat_model"))
    code = _model_name(settings.get("code_model"))
    capable = (raw.get("fast_path") or {}).get("tool_capable_models") or []
    if not isinstance(capable, list) or chat not in capable or code not in capable:
        raise ProcessingPolicyError("private_processing_unavailable")
    if "peer_model" in settings:
        peer = _model_name(settings["peer_model"])
        # A verified router can contribute an independent text draft without
        # inheriting tool access. Merely being pinned never grants a role.
        router = (raw.get("router") or {}).get("model")
        if peer in (chat, code) or (peer != router and peer not in capable):
            raise ProcessingPolicyError("private_processing_unavailable")
        chat_drafts, code_drafts = (peer, chat), (peer, code)
    else:
        # Older configurations use each writer as the other's peer, or
        # explicitly select a single model for both roles.
        chat_drafts = (code, chat) if code != chat else (chat,)
        code_drafts = (chat, code) if code != chat else (code,)
    return {"general": chat_drafts, "reasoning": chat_drafts, "code": code_drafts}


def _private_task_peers(raw: Mapping[str, Any]) -> dict[str, str]:
    """Validate deployment-selected text peers separately from tool permissions."""
    settings = raw["private_processing"]
    overrides = settings.get("task_peers", {})
    if not isinstance(overrides, Mapping) or overrides.keys() - {"general", "reasoning", "code"}:
        raise ProcessingPolicyError("private_processing_unavailable")
    if not overrides:
        return {}
    if "peer_model" not in settings:
        raise ProcessingPolicyError("private_processing_unavailable")
    writers = {_model_name(settings[key]) for key in ("chat_model", "code_model")}
    known = (raw.get("passthrough") or {}).get("allowed_models") or []
    peers = {task: _model_name(name) for task, name in overrides.items()}
    if not isinstance(known, list) or any(
        model in writers or model not in known for model in peers.values()
    ):
        raise ProcessingPolicyError("private_processing_unavailable")
    return peers


def private_configuration(
    cfg: Any, policy: ProcessingPolicy, *, task_peers: Sequence[tuple[str, str]] = (),
) -> Any:
    """Copy routing configuration, removing every unverified generation target."""
    isolated = copy(cfg)
    raw = deepcopy(cfg.raw)
    if (raw.get("private_processing") or {}).get("enabled") is True:
        drafts = _private_drafts(raw)
        for task, peer in task_peers:
            drafts[task] = (peer, drafts[task][-1])
        # Even a peer that can use tools in other workflows stays text-only
        # here. A cooling writer must never delegate side effects to a peer.
        raw["fast_path"]["tool_capable_models"] = sorted({pair[-1] for pair in drafts.values()})
        # Only explicitly selected, verified models may draft or synthesize.
        # The separate Local panel cannot add models to this request.
        raw["model_registry"] = {
            task: [{"name": workers[-1], "location": "local"}] for task, workers in drafts.items()
        }
        for key in ("deep_panel", "deep_panel_cloud", "deep_panel_research"):
            raw.pop(key, None)
        panel = raw["deep_panel_local"] = {}
        for task, workers in drafts.items():
            for model in workers:
                policy.assert_model_allowed(model)
            # Queue the tool user last so synthesis can reuse its loaded weights.
            panel[task] = {
                "workers": list(workers),
                "synthesizer": workers[-1],
                "fallback_synth": workers[0],
            }
        # Both drafts need the complete request, including any file instructions.
        raw.setdefault("agentic", {}).setdefault("planning", {})["enabled"] = False
    else:
        # Explicitly scoped runtimes can also be used without native chat.
        def permitted(entry):
            try:
                return _model_name(entry["name"]) in policy.local_models
            except ProcessingPolicyError:
                return False

        raw["model_registry"] = {
            task: [{**entry, "location": "local"} for entry in entries if permitted(entry)]
            for task, entries in raw.get("model_registry", {}).items()
        }
        if "deep_panel_local" in raw:
            raw["deep_panel"] = deepcopy(raw["deep_panel_local"])
    agentic = raw.setdefault("agentic", {})
    agentic.setdefault("memory", {})["enabled"] = False
    for key in ("debug_context_trace", "debug_research_trace", "debug_panel_drafts"):
        agentic[key] = False
    raw.setdefault("debug", {}).update(log_incoming_payload=False, log_incoming_payload_content=False)
    raw.setdefault("complexity", {})["log_breakdown"] = False
    isolated._merged = raw
    return isolated


def _tax_review_configuration(cfg: Any) -> Any:
    """Use one existing verified tool writer, never a parallel tax case panel.

    cfg is already the per-operation deep copy. Ordinary Private and the shared
    configuration retain their existing pools, budgets and routing behavior.
    """
    raw = cfg.raw
    capable = set((raw.get("fast_path") or {}).get("tool_capable_models") or [])
    candidates = [entry for entry in (raw.get("model_registry") or {}).get("general", [])
                  if entry["name"] in capable]
    if not candidates:
        raise ProcessingPolicyError("private_processing_unavailable")
    writer = max(candidates, key=lambda entry: int(entry.get("priority", 0)))
    raw.pop("deep_panel_local", None)
    raw["model_registry"] = {task: [deepcopy(writer)] for task in ("code", "reasoning", "general", "vl")}
    raw.setdefault("agentic", {}).setdefault("react", {}).update(
        max_rounds=12, compress_after_round=4, compress_keep_last=8,
    )
    raw["agentic"].setdefault("escalation", {})["enabled"] = False
    raw["agentic"].setdefault("reflection", {})["enabled"] = False
    return cfg


async def prepare_native_private_runtime(
    app: Any, *, tax_review: bool = False, chat_panels: bool = False,
) -> PrivateProcessingRuntime:
    """Prepare the explicit native Private workflow from deployment settings."""
    cfg = app.state.cfg
    if (cfg.raw.get("private_processing") or {}).get("enabled") is not True:
        raise ProcessingPolicyError("private_processing_unavailable")
    names = {str(cfg.router.get("model") or "")}
    titles = cfg.raw.get("title_generation") or {}
    if titles.get("enabled", True):
        names.add(str(titles.get("model") or cfg.router.get("model") or ""))
    for workers in _private_drafts(cfg.raw).values():
        names.update(workers)
    summary = ((cfg.raw.get("kb") or {}).get("video") or {}).get("summarise_model")
    if summary:
        names.add(str(summary))
    profile = cfg.raw.get("text_embedding") or {}
    if not profile.get("model") or not profile.get("digest"):
        raise ProcessingPolicyError("private_processing_unavailable")
    names.add(profile["model"])
    names.discard("")
    # Uploads, Projects and durable Tax work must keep their original pins.
    peers = _private_task_peers(cfg.raw) if chat_panels and not tax_review else {}
    from audrey.tools.private_handlers import SUPPORTED_PRIVATE_TOOL_NAMES
    available = (frozenset(app.state.tools.names()) & SUPPORTED_PRIVATE_TOOL_NAMES) | {"create_file"}
    specs = app.state.tools.restrict(available).specs()
    if tax_review:
        if not specs:
            raise ProcessingPolicyError("private_processing_unavailable")
        available = available | {"tax_review"}
    policy = await prepare_processing_policy(
        ollama_base_url=cfg.env.ollama_host,
        model_names=sorted(names), expected_digests={profile["model"]: profile["digest"]},
        optional_model_names=frozenset(peers.values()).difference(names),
        cpu_embedding_model=profile["model"] if cfg.env.cpu_embeddings else None,
        allowed_tools=available, tool_servers=(frozenset(spec.server_url for spec in specs)
                                              | {cfg.env.ollama_host}),
    )
    return PrivateProcessingRuntime(
        policy, tax_review=tax_review,
        task_peers=tuple((task, name) for task, name in peers.items() if name in policy.local_models),
    )


# These services store owner-scoped state or coordinate local work. Content
# transports and model/tool dependencies must come from the verified overrides.
_SHARED_PRIVATE_SERVICES = frozenset({
    "application_store", "uploads_db", "file_operation_locks", "qdrant",
    "reference_libraries", "reference_releases", "gate", "health", "inflight",
})


@dataclass(frozen=True, slots=True)
class _ExecutionState:
    original: Any
    overrides: Mapping[str, Any]

    def __getattr__(self, name: str) -> Any:
        if name in self.overrides:
            return self.overrides[name]
        if name not in _SHARED_PRIVATE_SERVICES:
            raise ProcessingPolicyError("private_processing_unavailable")
        return getattr(self.original, name)


@dataclass(frozen=True, slots=True)
class _ExecutionApp:
    original: Any
    state: _ExecutionState

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)


@dataclass(frozen=True, slots=True)
class PrivateProcessingRuntime:
    """Exact policy plus owned transports for one complete async operation.

    Each scope owns its clients and graph, so concurrent ordinary/protected
    requests never replace application-wide clients or graph dependencies.
    The policy stays bound until the stream and its cleanup have completed.
    """

    policy: ProcessingPolicy
    tax_review: bool = field(default=False, kw_only=True)
    task_peers: tuple[tuple[str, str], ...] = field(default=(), kw_only=True)
    ollama_transport: httpx.AsyncBaseTransport | None = field(default=None, repr=False, compare=False)
    tool_transport: httpx.AsyncBaseTransport | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (not isinstance(self.policy, ProcessingPolicy)
                or type(self.tax_review) is not bool
                or (self.tax_review and "tax_review" not in self.policy.allowed_tools)):
            raise ProcessingPolicyError("invalid_processing_policy")

    @asynccontextmanager
    async def scope(self, app: Any) -> AsyncIterator[Any]:
        """Yield an isolated execution view only after every local pin verifies."""
        with processing_scope(self.policy):
            async with AsyncExitStack() as stack:
                cfg = private_configuration(
                    app.state.cfg, self.policy,
                    task_peers=[(task, name) for task, name in self.task_peers
                                if app.state.health.is_healthy(name)],
                )
                if self.tax_review:
                    cfg = _tax_review_configuration(cfg)
                timeout = float(cfg.timeouts.get("medium", 180))
                ollama = OllamaClient(
                    self.policy.ollama_base_url, default_timeout_s=timeout,
                    trust_env=False, transport=self.ollama_transport,
                    residency=getattr(app.state, "gpu_residency", None),
                )
                stack.push_async_callback(ollama.aclose)
                http = await stack.enter_async_context(httpx.AsyncClient(
                    timeout=10.0, trust_env=False, follow_redirects=False,
                    transport=self.tool_transport,
                ))
                await _verify_models(ollama, self.policy)
                tools: ToolRegistry = app.state.tools.restrict(self.policy.allowed_tools)
                if "create_file" in self.policy.allowed_tools:
                    from audrey.tools.native_files import with_create_file

                    tools = with_create_file(tools, server_url=sorted(self.policy.tool_servers)[0])
                if self.tax_review:
                    from audrey.tax_review import tax_review_spec

                    server = sorted(self.policy.tool_servers)[0]
                    tools.by_name["tax_review"] = tax_review_spec(server)
                else:
                    tools.by_name.pop("tax_review", None)
                for spec in tools.specs():
                    self.policy.assert_tool_allowed(spec.name, server_url=spec.server_url)
                    if spec.path != f"/{spec.name}":
                        raise ProcessingPolicyError("private_tool_not_allowed")
                registry = ModelRegistry(cfg)
                graph = build_graph(
                    cfg, ollama, registry, app.state.health,
                    app.state.gate, tools, http,
                )
                title = None
                title_cfg = cfg.raw.get("title_generation", {}) or {}
                title_model = str(title_cfg.get("model") or cfg.router.get("model") or "")
                if title_cfg.get("enabled", True) and title_model:
                    try:
                        self.policy.assert_model_allowed(title_model)
                    except ProcessingPolicyError:
                        # An optional label may keep its fallback; it must never
                        # expand the operation's verified model roster.
                        pass
                    else:
                        title = ConversationTitleGenerator(
                            ollama=ollama, registry=registry,
                            gate=app.state.gate, inflight=app.state.inflight,
                            model=title_model,
                            timeout_s=float(title_cfg.get("timeout_s", 10.0)),
                            max_prompt_chars=int(title_cfg.get("max_prompt_chars", 6000)),
                            max_tokens=int(title_cfg.get("max_tokens", 32)),
                            no_thinking=bool(title_cfg.get("no_thinking", True)),
                        )
                # Both servers read the same installed weights. Before any private
                # text leaves for embedding, the destination itself must also
                # satisfy the scoped tag, digest and local-weight checks.
                embedding_client = ollama
                if self.policy.cpu_embedding_model is not None:
                    embedding_client = OllamaClient(
                        CPU_EMBEDDING_URL, default_timeout_s=timeout,
                        trust_env=False, transport=self.ollama_transport,
                    )
                    stack.push_async_callback(embedding_client.aclose)
                embedder = text_embedder(embedding_client, cfg.raw) if "text_embedding" in cfg.raw else None
                reference_search = None
                original_search = getattr(app.state, "reference_search", None)
                if original_search is not None and embedder is not None:
                    reference_search = ReferenceSearchService(
                        original_search.registry, original_search.releases, original_search.qdrant,
                        reference_embedder(embedding_client, cfg.raw),
                        config={"min_dense_score": original_search.min_dense_score,
                                "min_term_overlap": original_search.min_term_overlap},
                    )
                overrides = MappingProxyType({
                    "cfg": cfg, "registry": registry, "text_embedder": embedder,
                    "reference_search": reference_search,
                    "ollama": ollama, "graph": graph, "archive_http": http,
                    "tools": tools, "conversation_titles": title,
                    "archive_client": None,
                })
                yield _ExecutionApp(app, _ExecutionState(app.state, overrides))


__all__ = ["PrivateProcessingRuntime", "prepare_processing_policy", "prepare_native_private_runtime"]
