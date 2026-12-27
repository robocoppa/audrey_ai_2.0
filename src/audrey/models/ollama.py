"""Async Ollama client.

Wraps Ollama's HTTP API: non-streaming + streaming `chat`, `tags`, and
`embed`. Supports tool-call payloads in chat requests. The client is
constructed once at app startup and shared across requests.

All public methods are async — do NOT call them from sync code.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Never

import httpx

from audrey.metrics import (
    model_load_seconds,
    model_seconds,
    model_tokens_total,
    model_usage_observations_total,
)
from audrey.models.registry import _location_from_tag
from audrey.models.residency import GpuResidency
from audrey.processing_policy import (
    ProcessingPolicyError,
    current_processing_policy,
)
from audrey.scheduling import current_local_workload

log = logging.getLogger(__name__)

_model_call_observer: ContextVar[Callable[[str], None] | None] = ContextVar(
    "audrey_model_call_observer",
    default=None,
)

#: Deadline for `/api/show`, independent of the client's chat timeout.
#: ⚠️ It is a metadata read that sits IN FRONT OF request work, so it must be
#: budgeted well below it — the client default is 120s, and inheriting that let
#: one unreachable-host lookup stall a whole turn. Callers already degrade
#: correctly on failure (`thinking_flag` returns None → omit the field), so a
#: short deadline costs nothing and a long one costs everything.
_SHOW_TIMEOUT_S = 5.0

#: `/api/tags` now feeds the signed-in native catalog, so it is also a metadata
#: lookup in front of UI and run authorization. It must never inherit the chat
#: generation timeout and hold the whole application shell for minutes.
_TAGS_TIMEOUT_S = 5.0


class OllamaError(Exception):
    """Raised for Ollama HTTP, transport, or response parsing failures."""


class GenerationUsageError(OllamaError):
    """A scoped task cannot establish generation authority or measured usage."""


@dataclass
class _GenerationBudget:
    check: Callable[[], Awaitable[int]]
    record: Callable[[int], Awaitable[None]]
    progress: Callable[[], Awaitable[None]] | None = None
    active: bool = True
    failure: GenerationUsageError | None = None

    def require_active(self) -> None:
        if not self.active:
            raise GenerationUsageError("generation_budget_scope_expired")
        if self.failure is not None:
            raise self.failure

    def mark_failure(self, reason: str) -> None:
        if self.failure is None:
            self.failure = GenerationUsageError(reason)

    def refuse(self, reason: str) -> Never:
        self.mark_failure(reason)
        assert self.failure is not None
        raise self.failure


_generation_budget: ContextVar[_GenerationBudget | None] = ContextVar(
    "audrey_generation_budget", default=None,
)


@contextmanager
def generation_budget(
    check: Callable[[], Awaitable[int]],
    record: Callable[[int], Awaitable[None]],
    *,
    progress: Callable[[], Awaitable[None]] | None = None,
) -> Iterator[None]:
    """Bind task authority and observed output usage to local generation only.

    ``check`` revalidates live authority and returns the remaining generated-token
    allowance immediately before each content request. ``record`` persists the
    provider's terminal ``eval_count`` before a result reaches its consumer.
    Missing usage is unknown, never an invented zero. Embedding requests and
    ordinary generation outside this scope retain their existing behavior.
    Optional ``progress`` reports actual streamed output at most once per second,
    plus its first output and terminal; it never estimates generated tokens.
    """
    if _generation_budget.get() is not None:
        raise GenerationUsageError("generation_budget_scope_already_bound")
    budget = _GenerationBudget(check, record, progress)
    token = _generation_budget.set(budget)
    try:
        yield
        # Existing model fallbacks may catch OllamaError. Unknown task usage
        # must still stop the step even if a caller substituted fallback text.
        if budget.failure is not None:
            raise budget.failure
    finally:
        # Child asyncio tasks inherit the same object. Resetting only this
        # context would leave their copied ContextVar authorized after exit.
        budget.active = False
        _generation_budget.reset(token)


async def _budget_options(options: dict[str, Any] | None) -> dict[str, Any] | None:
    budget = _generation_budget.get()
    if budget is None:
        return options
    budget.require_active()
    remaining = await budget.check()
    budget.require_active()
    if type(remaining) is not int or remaining <= 0:
        budget.refuse("generation_budget_exhausted")
    bounded = dict(options or {})
    requested = bounded.get("num_predict")
    bounded["num_predict"] = (
        min(requested, remaining)
        if type(requested) is int and requested > 0 else remaining
    )
    return bounded


class _BudgetObservation:
    """Account one terminal before a streaming consumer can close the iterator."""

    def __init__(self) -> None:
        self.budget = _generation_budget.get()
        self.recorded = False
        self.last_progress: float | None = None

    async def progress(self, body: dict[str, Any], *, terminal: bool = False) -> None:
        if self.budget is None or self.budget.progress is None:
            return
        self.budget.require_active()
        message = body.get("message")
        meaningful = isinstance(message, dict) and (
            any(isinstance(message.get(key), str) and message[key] for key in ("content", "thinking"))
            or (isinstance(message.get("tool_calls"), list) and bool(message["tool_calls"]))
        )
        if not terminal and not meaningful:
            return
        now = time.monotonic()
        if terminal or self.last_progress is None or now - self.last_progress >= 1:
            await self.budget.progress()
            self.budget.require_active()
            self.last_progress = now

    async def finish(self, body: dict[str, Any]) -> None:
        if self.budget is None or self.recorded:
            return
        self.budget.require_active()
        count = body.get("eval_count")
        if body.get("done") is not True or type(count) is not int or not 0 <= count <= 2**63 - 1:
            self.budget.refuse("generation_usage_unavailable")
        # If persistence fails the caller must stop; it cannot return uncounted
        # output as a successful step or retry this terminal as a second call.
        self.recorded = True
        try:
            await self.progress(body, terminal=True)
            await self.budget.record(count)
        except BaseException:
            self.budget.mark_failure("generation_usage_unavailable")
            raise

    def incomplete(self) -> None:
        if self.budget is not None and not self.recorded:
            # Preserve active provider errors/cancellation. If a fallback swallows
            # one, scope exit must still refuse to finish an uncounted task.
            self.budget.mark_failure("generation_usage_unavailable")

    def require_terminal(self) -> None:
        if self.budget is not None and not self.recorded:
            self.budget.refuse("generation_usage_unavailable")


@contextmanager
def observe_model_calls(observer: Callable[[str], None]) -> Iterator[None]:
    """Report generation model calls made in the current async run context."""

    token = _model_call_observer.set(observer)
    try:
        yield
    finally:
        _model_call_observer.reset(token)


def _report_model_call(model: str) -> None:
    observer = _model_call_observer.get()
    if observer is not None:
        observer(str(model))


def _data_uri_to_b64(url: str) -> str | None:
    """Strip a `data:image/...;base64,XXXX` URI down to its base64 payload.

    Ollama's `/api/chat` wants raw base64 in the per-message `images` list,
    not the full data-URI an OpenAI-compatible client sends. Returns None for
    anything that isn't an inline base64 data URI (e.g. an `http(s)://` URL),
    which the caller drops — Ollama can't fetch remote URLs on this path.
    """
    if not isinstance(url, str) or not url.startswith("data:"):
        return None
    marker = ";base64,"
    idx = url.find(marker)
    if idx == -1:
        return None
    return url[idx + len(marker) :] or None


def _merge_leading_system(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse a run of leading system messages into one.

    ⚠️ Ollama's qwen3-family renderer accepts a system message only as the
    FIRST message and raises on any later one — including a second consecutive
    system message at index 1. It fails the render, so the call returns
    `/api/chat -> 500 {"error":"system message must be at the beginning"}`
    before a single token is generated, and the worker looks like it produced
    nothing rather than like it errored.

    Audrey stacks these routinely and legitimately: `node_datetime` prepends
    one, `node_memory_recall` prepends the recall hint plus chat-history
    guidance, clients send their system instructions, and the deep panel prepends a
    worker/researcher role on top (`deep_panel._with_role_system`). Four is an
    ordinary request. Every one of those call sites is correct on its own — the
    constraint is a property of the wire format, so it is enforced here, at the
    one choke point every local call passes through, rather than asked of each.

    Found 2026-08-17: `qwen3.8:latest` returned zero usable drafts across two
    research runs and a code run — every panel and researcher call, dead on
    arrival, while the fast path worked. The asymmetry was the tell. Eval
    requests carry no persona (`eval_research.py` sends a bare user turn), so a
    fast-path turn holds exactly ONE system message and renders fine; a panel
    worker gets the role prompt on top of it, hits two, and dies. Client
    traffic arrives with a persona already, so the fast path is exposed there
    in a way no eval run can reproduce.

    Joins with a blank line, keeps the first message's other keys, and leaves
    the list alone when there is nothing to merge or when a leading system
    message carries `images` (never seen in practice, but merging would drop
    them). Non-leading system messages are NOT relocated: position can carry
    meaning, and the one path that produced them — react history compaction —
    now keeps its stubs as tool messages instead.
    """
    idx = 0
    for m in messages:
        if m.get("role") != "system":
            break
        idx += 1
    if idx < 2:
        return list(messages)
    lead = messages[:idx]
    if any(m.get("images") or isinstance(m.get("content"), list) for m in lead):
        return list(messages)
    bodies = [str(m.get("content") or "") for m in lead]
    merged = {**lead[0], "content": "\n\n".join(b for b in bodies if b.strip())}
    return [merged, *messages[idx:]]


def _to_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI Chat Completions messages to native Ollama messages.

    Besides flattening multimodal content, this translates the two tool-loop
    wire differences: OpenAI sends function arguments as a JSON string and
    links a tool result by `tool_call_id`; Ollama expects an arguments object
    and the matching `tool_name`. Assistant call ids are therefore resolved in
    conversation order before the result is forwarded. OpenAI `developer`
    instructions become Ollama `system` messages at the same position.

    Leading system messages are then collapsed into one — see
    `_merge_leading_system` for why that is a wire-format concern and not a
    caller concern. The merge runs after conversion so leading developer and
    system instructions compose before they reach qwen-family renderers.
    """
    out: list[dict[str, Any]] = []
    tool_names_by_id: dict[str, str] = {}
    for original in messages:
        m = dict(original)
        role = m.get("role")
        if role == "developer":
            m["role"] = "system"
            role = "system"

        raw_calls = m.get("tool_calls")
        if role == "assistant" and isinstance(raw_calls, list):
            native_calls: list[Any] = []
            for index, call in enumerate(raw_calls):
                if not isinstance(call, dict):
                    native_calls.append(call)
                    continue
                function = call.get("function")
                if not isinstance(function, dict):
                    native_calls.append(dict(call))
                    continue
                name = str(function.get("name") or "")
                raw_arguments = function.get("arguments")
                if isinstance(raw_arguments, str):
                    arguments = json.loads(raw_arguments)
                    if not isinstance(arguments, dict):
                        raise ValueError("tool-call arguments must decode to an object")
                elif isinstance(raw_arguments, dict):
                    arguments = dict(raw_arguments)
                elif raw_arguments is None:
                    arguments = {}
                else:
                    raise ValueError("tool-call arguments must be an object or JSON string")
                call_id = str(call.get("id") or "")
                if call_id and name:
                    tool_names_by_id[call_id] = name
                raw_index = function.get("index")
                native_calls.append({
                    "type": "function",
                    "function": {
                        "index": raw_index if isinstance(raw_index, int) else index,
                        "name": name,
                        "arguments": arguments,
                    },
                })
            m["tool_calls"] = native_calls

        if role == "tool":
            call_id = str(m.get("tool_call_id") or "")
            tool_name = m.get("tool_name") or m.get("name")
            if not tool_name and call_id:
                tool_name = tool_names_by_id.get(call_id)
            if tool_name:
                m["tool_name"] = str(tool_name)
                m.pop("name", None)
                m.pop("tool_call_id", None)

        content = m.get("content")
        if not isinstance(content, list):
            out.append(m)
            continue
        texts: list[str] = []
        images: list[str] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                texts.append(part.get("text", ""))
            elif part.get("type") == "image_url":
                url = (part.get("image_url") or {}).get("url", "")
                b64 = _data_uri_to_b64(url)
                if b64:
                    images.append(b64)
        m["content"] = "\n".join(texts)
        if images:
            m["images"] = images
        out.append(m)
    return _merge_leading_system(out)


class _GenerationObservation:
    """Record one provider terminal, independent of later consumer cleanup."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.workload = current_local_workload()
        self.started_at = time.perf_counter()
        self.recorded = False

    def finish(self, outcome: str, body: dict[str, Any] | None = None) -> None:
        if self.recorded:
            return
        self.recorded = True
        model_seconds.labels(model=self.model, outcome=outcome).observe(
            time.perf_counter() - self.started_at,
        )
        if body is None:
            return
        # Ollama reports nanoseconds for both warm and cold loads. Only use
        # provider metadata to exclude remote calls, never as a label.
        load_ns = body.get("load_duration")
        reported_model = body.get("model", self.model)
        if (
            outcome == "ok" and type(load_ns) is int and 0 <= load_ns <= 2**63 - 1
            and _location_from_tag(self.model.strip().lower()) == "local"
            and isinstance(reported_model, str)
            and _location_from_tag(reported_model.strip().lower()) == "local"
            and not body.get("remote_model") and not body.get("remote_host")
        ):
            model_load_seconds.labels(model=self.model, workload=self.workload).observe(
                load_ns / 1_000_000_000,
            )
        fields = (
            ("input", "prompt_eval_count"),
            ("output", "eval_count"),
            ("cached_input", "prompt_eval_cached_count"),
        )
        input_count = body.get("prompt_eval_count")
        for kind, field in fields:
            count = body.get(field)
            # JSON integers only: booleans, coerced strings, and missing usage
            # cannot become measured zeroes or overflow a Prometheus value.
            if type(count) is not int or not 0 <= count <= 2**63 - 1:
                continue
            if (
                kind == "cached_input"
                and type(input_count) is int
                and 0 <= input_count <= 2**63 - 1
                and count > input_count
            ):
                continue
            model_tokens_total.labels(model=self.model, kind=kind).inc(count)
            model_usage_observations_total.labels(model=self.model, kind=kind).inc()


class OllamaClient:
    """Thin async wrapper over the Ollama HTTP API.

    Uses httpx.AsyncClient with a default timeout from startup config. Per-call
    timeouts may override that default via the `timeout_s` kwarg.
    """

    def __init__(
        self,
        base_url: str,
        *,
        default_timeout_s: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
        trust_env: bool = True,
        residency: GpuResidency | None = None,
    ) -> None:
        self._residency = residency
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(default_timeout_s),
            headers={"Accept": "application/json"},
            transport=transport,
            trust_env=trust_env,
        )
        #: model -> declares `thinking`. See `thinking_flag`. Never negatively
        #: cached on failure, so a probe during an Ollama blip is retried
        #: rather than remembered as "cannot think".
        self._thinking_caps: dict[str, bool] = {}
        self._thinking_values_cache: dict[str, tuple[bool | str, ...]] = {}

    async def aclose(self) -> None:
        await self._client.aclose()

    # ─── Model discovery ────────────────────────────────────────────────

    async def tags(self) -> list[dict[str, Any]]:
        """Return the list of locally-available models (from /api/tags)."""
        try:
            r = await self._client.get("/api/tags", timeout=_TAGS_TIMEOUT_S)
        except httpx.HTTPError as e:
            if current_processing_policy() is not None:
                raise ProcessingPolicyError("private_model_unavailable") from None
            raise OllamaError(f"GET /api/tags transport error: {type(e).__name__}: {e}") from e
        self._raise_for_status(r, "/api/tags")
        body = self._json_object(r, "/api/tags")
        models = body.get("models", []) or []
        if not isinstance(models, list):
            raise OllamaError(f"/api/tags: expected 'models' list, got {type(models).__name__}")
        return models

    async def show(self, model: str) -> dict[str, Any]:
        """Model metadata from /api/show — capabilities, template, parameters.

        The field this exists for is `capabilities`, a list of strings such as
        `["completion", "tools", "thinking", "vision"]`. **`think` cannot be
        sent blind**: Ollama rejects the field outright for a model that does
        not declare `thinking`, rather than ignoring it, so anything deciding
        the flag per model has to ask first.

        Note what this does *not* tell you. A model declaring `thinking` says
        the field will be accepted, not that setting it `false` reduces
        anything — measured 2026-08-04, `qwen3-vl:32b` declares the capability
        and produces the same reasoning either way. Capability is a
        precondition for the setting mattering, never evidence that it does;
        `scripts/probes/thinking_probe.py` is what settles the second question.

        ⚠️ **This runs on the REQUEST path and needs its own short deadline.**
        It inherited the client's 120s default until 2026-08-17, which is the
        inverted-ladder shape: a metadata lookup budgeted at or above the work
        it precedes can stall the whole turn, and the caller's fallback
        (`thinking_flag` → `None` → omit the field) is both cheap and correct.
        `/api/show` reads local metadata — if it cannot answer in seconds it is
        not going to, so waiting is pure loss. Caught by a hermetic test
        blocking for two minutes against an unreachable host.
        """
        try:
            r = await self._client.post(
                "/api/show", json={"model": model}, timeout=_SHOW_TIMEOUT_S,
            )
        except httpx.HTTPError as e:
            if current_processing_policy() is not None:
                raise ProcessingPolicyError("private_model_unavailable") from None
            raise OllamaError(f"POST /api/show transport error: {type(e).__name__}: {e}") from e
        self._raise_for_status(r, "/api/show")
        return self._json_object(r, "/api/show")

    async def capabilities(self, model: str) -> list[str]:
        """Just the capability list from `show`, or `[]` if absent.

        Absent is not the same as empty in principle, but every caller here
        treats "did not say it can think" as "do not send the flag", which is
        the safe direction: omitting `think` works on every model, sending it
        to the wrong one is a hard error.
        """
        caps = (await self.show(model)).get("capabilities")
        return [str(c) for c in caps] if isinstance(caps, list) else []

    async def thinking_values(self, model: str) -> tuple[bool | str, ...]:
        """Return explicit thinking controls advertised by ``/api/show``.

        Named levels also require the thinking capability. A missing/null
        descriptor is unknown and exposes no effort controls. Successful
        metadata is cached for this client; malformed or failed reads are not.
        The descriptor is validated against Ollama's values/default contract,
        using exact types so JSON numbers cannot masquerade as booleans.
        Existing best-effort boolean callers keep ``thinking_flag`` semantics.
        """
        if model in self._thinking_values_cache:
            return self._thinking_values_cache[model]
        body = await self.show(model)
        descriptor = body.get("thinking")
        if descriptor is None:
            self._thinking_values_cache[model] = ()
            return ()
        if not isinstance(descriptor, dict):
            raise OllamaError("/api/show: invalid thinking descriptor")
        values = descriptor.get("values")
        if not isinstance(values, list) or not values:
            raise OllamaError("/api/show: thinking.values must be a non-empty list")
        distinct: list[bool | str] = []
        for value in values:
            if type(value) not in (bool, str) or value == "":
                raise OllamaError("/api/show: thinking.values must contain booleans or non-empty strings")
            if any(type(value) is type(prior) and value == prior for prior in distinct):
                raise OllamaError("/api/show: thinking.values contains duplicate controls")
            distinct.append(value)
        default = descriptor.get("default")
        if not any(type(default) is type(value) and default == value for value in distinct):
            raise OllamaError("/api/show: thinking.default must be an advertised control")
        capabilities = body.get("capabilities", [])
        if not isinstance(capabilities, list) or any(type(value) is not str for value in capabilities):
            raise OllamaError("/api/show: capabilities must be a list of strings")
        result = tuple(
            value for value in distinct if type(value) is bool or "thinking" in capabilities
        )
        self._thinking_values_cache[model] = result
        return result

    async def thinking_flag(self, model: str, want: bool) -> bool | None:
        """`want` if the model accepts `think`, else `None` (omit the field).

        Cached per model for the life of the process. Capabilities change only
        when a model is pulled again, and the alternative is an `/api/show`
        round trip in front of **every** chat call on the fast path — a request
        added to the hot path to save tokens on the hot path.

        **Any failure caches nothing and returns `None`.** Omitting the field
        works everywhere; guessing `False` on an unreachable probe would turn a
        transient Ollama blip into a hard rejection on the next chat call, so
        the safe direction is also the one that self-heals.
        """
        cached = self._thinking_caps.get(model)
        if cached is None:
            try:
                cached = "thinking" in await self.capabilities(model)
            except OllamaError as e:
                log.info("ollama: capability probe for %s failed (%s)", model, e)
                return None
            self._thinking_caps[model] = cached
        return want if cached else None

    async def _check_processing_policy(self, model: str, *, embedding: bool = False) -> None:
        """Refuse unverified providers/models before sending request content.

        Metadata reads carry only an already-allowlisted model name. They are
        deliberately uncached: an installed alias may have changed since the
        previous call. Ordinary requests make no additional metadata requests.
        """
        policy = current_processing_policy()
        if policy is None:
            return
        if embedding:
            policy.assert_embedding_endpoint(self._base_url, model)
        else:
            policy.assert_ollama_endpoint(self._base_url)
        if self._client.trust_env:
            raise ProcessingPolicyError("private_transport_not_allowed")
        policy.assert_model_allowed(model)
        try:
            installed = await self.tags()
            metadata = await self.show(model)
        except OllamaError:
            # Provider error bodies are not a safe private-mode diagnostic.
            raise ProcessingPolicyError("private_model_unavailable") from None
        policy.assert_local_model_metadata(
            model, installed_models=installed, metadata=metadata,
        )

    async def _generation_options(
        self, payload: dict[str, Any], options: dict[str, Any] | None,
    ) -> None:
        if self._residency is not None:
            seconds = await self._residency.keep_alive(self._client, payload["model"])
            if seconds is not None:
                payload["keep_alive"] = seconds
        bounded = await _budget_options(options)
        if bounded:
            payload["options"] = bounded

    # ─── Chat ───────────────────────────────────────────────────────────

    async def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        options: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        timeout_s: float | None = None,
        format: dict[str, Any] | str | None = None,
        think: bool | str | None = None,
    ) -> dict[str, Any]:
        """Non-streaming chat completion. Returns the full Ollama response dict.

        When `tools` is provided and the model is tool-capable, the response's
        `message.tool_calls` will list any tool invocations the model wants to
        make. Caller (the ReAct loop) is responsible for executing them and
        feeding results back as `role=tool` messages.

        `format` forwards Ollama's structured-output field: a JSON schema dict
        (constrains the reply to that shape) or the string `"json"`. Used by the
        research-ledger stages to get a parseable `ResearchResult`/`FactCheckResult`
        instead of prose. Note: Ollama applies `format` to the model's *reply*,
        so a `format`-pinned call should not also pass `tools` — run the tool
        loop first, then a separate `format` call to structure the result.

        `think` forwards a validated boolean or model-defined thinking level.
        Boolean toggles apply to models that declare the
        `thinking` capability. **`None` means "do not send the field at all"**,
        which is not the same as `False`: Ollama rejects the field outright for
        a model that cannot think, so a default of `False` here would break
        every non-thinking model in one edit. Callers opt in per path.

        Why any caller would: thinking tokens are counted in `eval_count` and
        billed in wall-clock, but they never reach `message.content`. Measured
        on the keyframe path (2026-08-04), six describe calls generated 9,486
        tokens to produce 12,490 characters — 1.3 chars per token against the
        ~4 that prose runs at, so roughly two thirds of the generation was
        reasoning that was then discarded.
        """
        await self._check_processing_policy(model)
        payload: dict[str, Any] = {
            "model": model,
            "messages": _to_ollama_messages(messages),
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        if format is not None:
            payload["format"] = format
        if think is not None:
            payload["think"] = think
        await self._generation_options(payload, options)
        _report_model_call(model)
        budget_observation = _BudgetObservation()
        observation = _GenerationObservation(model)
        try:
            try:
                r = await self._client.post(
                    "/api/chat",
                    json=payload,
                    timeout=httpx.Timeout(timeout_s) if timeout_s else httpx.USE_CLIENT_DEFAULT,
                )
            except httpx.HTTPError as e:
                if current_processing_policy() is not None:
                    raise ProcessingPolicyError("private_model_unavailable") from None
                # Preserve the exception boundary used by router fallbacks.
                raise OllamaError(f"POST /api/chat transport error: {type(e).__name__}: {e}") from e
            self._raise_for_status(r, "/api/chat")
            body = self._json_object(r, "/api/chat")
            await budget_observation.finish(body)
            if current_processing_policy() is not None and body.get("error"):
                raise ProcessingPolicyError("private_model_unavailable")
            confirmed = body.get("done") is True
            outcome = "ok" if confirmed and not body.get("error") else "error"
            observation.finish(outcome, body if confirmed else None)
            return body
        except asyncio.CancelledError:
            observation.finish("cancelled")
            raise
        finally:
            budget_observation.incomplete()
            observation.finish("error")

    async def chat_stream(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        options: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        format: dict[str, Any] | str | None = None,
        timeout_s: float | None = None,
        think: bool | str | None = None,
        strict_frames: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """Streaming chat completion. Yields each Ollama chunk as a dict.

        Each chunk has the shape `{"model": ..., "message": {"role": "assistant",
        "content": "..."}, "done": false}` until the final one with `done: true`.

        When `tools` is supplied, Ollama may populate `message.tool_calls`
        in chunks (typically the final one); the caller is responsible for
        executing them and feeding results back as `role=tool` messages.
        `strict_frames` rejects malformed JSON without logging its contents
        when dropping a frame could corrupt a buffered tool invocation.

        `think` behaves exactly as in `chat` — see there for why `None` must
        stay the default. ⚠️ It was missing here until 2026-08-12 while `chat`
        had it, and the asymmetry is worth naming: a caller that threads
        `think` through both paths raises `TypeError` on the streaming one
        only. Because the exception fires INSIDE the generator, after the
        response headers have gone out, FastAPI cannot turn it into a 500 —
        the socket just closes and the client reports
        `RemoteProtocolError: peer closed connection without sending complete
        message body`. Every passthrough turn failed that way for half an
        hour, and the error names neither the model, the parameter, nor this
        file. Keep the two signatures in step; `test_ollama_think_parity.py`
        now fails if they drift.
        """
        await self._check_processing_policy(model)
        payload: dict[str, Any] = {
            "model": model,
            "messages": _to_ollama_messages(messages),
            "stream": True,
        }
        if tools:
            payload["tools"] = tools
        if format is not None:
            payload["format"] = format
        if think is not None:
            payload["think"] = think
        timeout = httpx.Timeout(timeout_s) if timeout_s else httpx.USE_CLIENT_DEFAULT
        await self._generation_options(payload, options)
        _report_model_call(model)
        budget_observation = _BudgetObservation()
        observation = _GenerationObservation(model)
        try:
            async with self._client.stream("POST", "/api/chat", json=payload, timeout=timeout) as r:
                if r.status_code >= 400 or (
                    current_processing_policy() is not None and r.status_code >= 300
                ):
                    observation.finish("error")
                    if current_processing_policy() is not None:
                        raise ProcessingPolicyError("private_model_unavailable")
                    body = await r.aread()
                    raise OllamaError(f"POST /api/chat -> {r.status_code}: {body.decode('utf-8', 'replace')}")
                async for line in r.aiter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        if strict_frames:
                            # A missing frame may have contained a tool call.
                            # Never log a partial response or dispatch the rest.
                            raise OllamaError("Invalid Ollama stream frame") from None
                        if current_processing_policy() is not None:
                            raise ProcessingPolicyError("private_model_unavailable") from None
                        log.warning("Ollama returned non-JSON line: %r", line[:120])
                        continue
                    if isinstance(chunk, dict):
                        if chunk.get("done") is True:
                            await budget_observation.finish(chunk)
                        else:
                            await budget_observation.progress(chunk)
                    if current_processing_policy() is not None and (
                        not isinstance(chunk, dict) or chunk.get("error")
                    ):
                        raise ProcessingPolicyError("private_model_unavailable")
                    if isinstance(chunk, dict):
                        if chunk.get("error"):
                            observation.finish("error", chunk if chunk.get("done") is True else None)
                        elif chunk.get("done") is True:
                            # A provider terminal is already complete when it
                            # reaches the consumer, even if the consumer closes
                            # this iterator immediately afterward. Length limits
                            # are confirmed provider completions, not telemetry
                            # errors; higher layers own answer truncation status.
                            observation.finish("ok", chunk)
                    yield chunk
                budget_observation.require_terminal()
        except (asyncio.CancelledError, GeneratorExit):
            observation.finish("cancelled")
            raise
        except httpx.HTTPError as e:
            if current_processing_policy() is not None:
                raise ProcessingPolicyError("private_model_unavailable") from None
            raise OllamaError(f"POST /api/chat (stream) transport error: {type(e).__name__}: {e}") from e
        finally:
            # EOF without a terminal, transport failure, or an unhandled
            # exception cannot become a successful model call.
            budget_observation.incomplete()
            observation.finish("error")

    # ─── Embeddings ─────────────────────────────────────────────────────

    async def embed(
        self,
        *,
        model: str,
        texts: list[str],
        timeout_s: float | None = None,
        keep_alive: str | None = None,
        truncate: bool | None = None,
        authorize: Callable[[], bool] | None = None,
    ) -> list[list[float]]:
        """Return one embedding vector per input text.

        Uses `/api/embed` (batch form — `/api/embeddings` is the older
        single-input variant; `/api/embed` accepts `input: [str]` and
        returns `embeddings: [[float, ...]]`).

        `keep_alive` is how long Ollama keeps the embedder resident after the
        call. Omitted (None) it defaults to Ollama's 5 minutes, which is the
        wrong default for an embedder every request depends on: measured on the
        box 2026-08-10, a cold `nomic-embed-text` answered in 4.18s and a warm
        one in 0.059s — 70x, and the cold path was hit on effectively every
        turn because chat traffic is bursty and five minutes is short.
        """
        if not texts:
            return []
        await self._check_processing_policy(model, embedding=True)
        # Admission and model verification can outlive permission to send the inputs.
        if authorize is not None and not authorize():
            raise ProcessingPolicyError("private_processing_unavailable")
        payload: dict[str, Any] = {"model": model, "input": texts}
        if truncate is not None:
            payload["truncate"] = truncate
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        try:
            r = await self._client.post(
                "/api/embed",
                json=payload,
                timeout=httpx.Timeout(timeout_s) if timeout_s else httpx.USE_CLIENT_DEFAULT,
            )
        except httpx.HTTPError as e:
            if current_processing_policy() is not None:
                raise ProcessingPolicyError("private_model_unavailable") from None
            raise OllamaError(f"POST /api/embed transport error: {type(e).__name__}: {e}") from e
        self._raise_for_status(r, "/api/embed")
        body = self._json_object(r, "/api/embed")
        out = body.get("embeddings") or []
        if not isinstance(out, list):
            raise OllamaError(
                f"/api/embed: expected 'embeddings' list, got {type(out).__name__}"
            )
        if len(out) != len(texts):
            raise OllamaError(
                f"/api/embed: expected {len(texts)} vectors, got {len(out)}"
            )
        if not all(isinstance(vector, list) for vector in out):
            raise OllamaError("/api/embed: expected each embedding vector to be a list")
        return out

    # ─── Internals ──────────────────────────────────────────────────────

    @staticmethod
    def _raise_for_status(r: httpx.Response, op: str) -> None:
        if r.status_code >= 300 and current_processing_policy() is not None:
            raise ProcessingPolicyError("private_model_unavailable")
        if r.status_code >= 400:
            raise OllamaError(f"{op} -> {r.status_code}: {r.text}")

    @staticmethod
    def _json_object(r: httpx.Response, op: str) -> dict[str, Any]:
        try:
            body = r.json()
        except ValueError as e:
            if current_processing_policy() is not None:
                raise ProcessingPolicyError("private_model_unavailable") from None
            raise OllamaError(f"{op}: invalid JSON response: {e}") from e
        if not isinstance(body, dict):
            raise OllamaError(f"{op}: expected JSON object, got {type(body).__name__}")
        return body


__all__ = ["OllamaClient", "OllamaError", "observe_model_calls"]
