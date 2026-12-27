"""Deep panel — parallel worker dispatch + pool selection.

Picks the right worker pool from the YAML config based on virtual model:
  - audrey_deep   → deep_panel         (mixed local + cloud)
  - audrey_cloud  → deep_panel_cloud   (cloud-only)
  - audrey_local  → deep_panel_local   (local-only)

Each pool is keyed by task type (`code`, `reasoning`, `general`, `vl`) and
yields a list of worker model names plus a synthesizer (handled in `synthesize`).
Unhealthy or missing models are skipped; the panel keeps going as long as at
least one draft comes back.

Concurrency:
  - Cloud workers run via `asyncio.gather` (Ollama Pro caps at 3, configurable).
  - Local workers are submitted concurrently but serialize through
    `FairLocalGate` (default `GPU_CONCURRENCY=1`).

Workers are tool-capable: when a `ToolRegistry` is supplied and the worker
model is in `fast_path.tool_capable_models`, the worker runs a ReAct loop
(`pipeline/react.py`) with a tighter per-worker budget from
`agentic.react.deep_worker`. The GPU gate is acquired for each local model
call, allowing visual tools to acquire it between calls. Tool-grounded drafts
carry `tool_rounds` > 0 in their `WorkerDraft`.
Those workers also receive a draft role (see `_with_worker_system`). Private
assigns tools to one worker and asks its peer for an independent assessment.

If `state["subtasks"]` is non-empty, workers are assigned to subtasks
round-robin so each draft answers a different slice. Otherwise every worker
answers the full prompt — the synthesizer reconciles them.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator, Iterable
from contextlib import nullcontext
from typing import Any

from audrey.config import Config
from audrey.metrics import dispatch_total
from audrey.models.health import HealthTracker
from audrey.models.ollama import OllamaClient, OllamaError
from audrey.models.registry import ModelRegistry
from audrey.pipeline.fair_gate import FairLocalGate
from audrey.pipeline.ledger import (
    Claim,
    FactCheckResult,
    ResearchResult,
    Source,
    SourceType,
    backfill_supports,
    hedge_policy,
    inlined_schema,
    parse_factcheck_result,
    parse_research_result,
    usable_url,
)
from audrey.pipeline.messages import last_user_text
from audrey.pipeline.prompts import (
    DEEP_WORKER_SYSTEM,
    FACTCHECK_STRUCTURE_SYSTEM,
    FACTCHECK_SYSTEM,
    PRIVATE_CODE_PEER_SYSTEM,
    PRIVATE_DEEP_WORKER_SYSTEM,
    PRIVATE_PEER_SYSTEM,
    PRIVATE_REASONING_PEER_SYSTEM,
    RESEARCH_STRUCTURE_SYSTEM,
    RESEARCHER_SYSTEM,
    VERIFIER_SYSTEM,
    WRITER_SYSTEM,
    prompt_from_config,
)
from audrey.pipeline.react import ReactResult, run_react
from audrey.pipeline.run_observations import RunEventToolObserver
from audrey.pipeline.state import TaskType, WorkerDraft
from audrey.processing_policy import ProcessingPolicyError, current_processing_policy
from audrey.tools.discovery import ToolRegistry

log = logging.getLogger(__name__)


async def cancel_and_drain(tasks: Iterable[asyncio.Task[Any] | None]) -> None:
    """Cancel unfinished child tasks and retrieve every terminal result.

    Streaming generators call this from their owner finally block. Gathering
    completed tasks is intentional: it retrieves latent exceptions as well as
    waiting for cancellation cleanup such as GPU-gate context exits.
    """
    owned = [task for task in tasks if task is not None]
    for task in owned:
        if not task.done():
            task.cancel()
    if owned:
        await asyncio.gather(*owned, return_exceptions=True)



# Map virtual model → pool key in config.yaml
#
# The ADAPTIVE models are registered too, not just the forced-deep ones. They
# reach the panel by the token gate rather than by name, which is easy to forget
# when reading this map — and until 2026-08-09 they were absent, so every deep
# turn from `audrey_auto` logged "unknown virtual_model" and fell back to the
# pool it was going to get anyway. A warning that fires on correct behaviour
# stops being read, which is the whole cost: the case it exists to catch (a typo
# here, or a new model shipped without a pool) looks exactly the same.
_POOL_KEYS = {
    "audrey_auto": "deep_panel",
    "audrey_video": "deep_panel",
    "audrey_deep": "deep_panel",
    "audrey_cloud": "deep_panel_cloud",
    "audrey_local": "deep_panel_local",
    "audrey_research": "deep_panel_research",
}


def pool_key_for(virtual_model: str) -> str:
    pool = _POOL_KEYS.get(virtual_model)
    if pool is None:
        # Unknown virtual model — typo in config, or a new model added
        # without a pool registration. Fall back to the default pool so
        # something still answers, but log it so the operator notices.
        log.warning(
            "deep_panel: unknown virtual_model %r, falling back to default pool 'deep_panel'",
            virtual_model,
        )
        return "deep_panel"
    return pool


def pick_panel_timeout(cfg: Config, pool_key: str) -> float:
    """Pick the per-worker timeout for a deep-panel pool.

    `deep_panel_cloud` (cloud-only pool) uses `cfg.timeouts.cloud` because
    cloud workers run in parallel under Ollama Pro's concurrency cap.
    All other pools (`deep_panel`, `deep_panel_local`) use
    `cfg.timeouts.deep_worker` because at least one worker holds the local
    GPU gate and can't overlap with the others. Shared between
    `routes/openai.py` (streaming deep) and `pipeline/graph.py`
    (non-streaming deep) so the two paths can't drift.
    """
    cloud_timeout = float(cfg.timeouts.get("cloud", 120))
    deep_worker_timeout = float(cfg.timeouts.get("deep_worker", 240))
    return cloud_timeout if pool_key == "deep_panel_cloud" else deep_worker_timeout


def select_workers(
    cfg: Config,
    registry: ModelRegistry,
    health: HealthTracker,
    *,
    pool_key: str,
    task: TaskType,
    max_workers_cloud: int,
) -> list[tuple[str, str]]:
    """Return [(model_name, location), ...] for healthy workers in this pool/task.

    Cloud workers are capped at `max_workers_cloud` (Ollama Pro concurrency).
    Local workers are not capped here — the GPU semaphore serializes them.
    """
    pool = cfg.raw.get(pool_key, {}).get(task, {})
    role = "researchers" if pool_key == "deep_panel_research" else "workers"
    candidates = [(name, registry.location_of(name)) for name in pool.get(role) or ()]
    selected = _eligible_workers(
        candidates, health,
        pool_key=pool_key, task=task, max_workers_cloud=max_workers_cloud,
    )
    # Fill at most one unavailable cloud slot after all healthy primaries
    # have been considered. Losing a local worker never buys a cloud call.
    fallback = pool.get("fallback_cloud_worker")
    if not fallback or pool_key == "deep_panel_local" or current_processing_policy() is not None:
        return selected
    # An entirely unavailable flat panel still gets the two-draft registry
    # fallback in _prepare_workers. Staged research has no such fallback.
    if not selected and role == "workers":
        return selected
    cloud_slots = min(max_workers_cloud, sum(loc == "cloud" for _, loc in candidates))
    if (sum(loc == "cloud" for _, loc in selected) < cloud_slots
            and registry.location_of(fallback) == "cloud" and (fallback, "cloud") not in selected
            and health.is_healthy(fallback)):
        log.info("deep_panel: using cloud fallback %s for %s/%s", fallback, pool_key, task)
        selected.append((fallback, "cloud"))
    return selected


def _eligible_workers(
    candidates: Iterable[tuple[str, str]],
    health: HealthTracker,
    *,
    pool_key: str,
    task: TaskType,
    max_workers_cloud: int,
    limit: int | None = None,
) -> list[tuple[str, str]]:
    """Apply the same location and capacity rules to primary and fallback drafts."""
    required = {"deep_panel_local": "local", "deep_panel_cloud": "cloud"}.get(pool_key)
    out: list[tuple[str, str]] = []
    cloud_count = 0
    for name, loc in candidates:
        if required and loc != required:
            continue
        if not health.is_healthy(name):
            log.info("deep_panel: skipping unhealthy worker %s", name)
            continue
        if loc == "cloud":
            if cloud_count >= max_workers_cloud:
                if pool_key == "deep_panel_research":
                    log.warning("research: cloud researcher %s dropped by max_research_workers_cloud=%d",
                                name, max_workers_cloud)
                    continue
                # ⚠️ This used to `continue` in SILENCE, and that silence cost a
                # whole eval run on 2026-08-17: `deep_panel_cloud.code` was
                # given three cloud workers against an effective cap of 2, so
                # `deepseek-v4-pro` never drafted and the artifact simply showed
                # two drafts with nothing anywhere saying why. Dead config that
                # looks live is the worst kind, and the cap is set in TWO places
                # (`config.yaml` and `MAX_DEEP_WORKERS_CLOUD`), so the effective
                # value is worth printing rather than inferring.
                log.warning(
                    "deep_panel: DROPPING cloud worker %s — %s/%s already at the "
                    "max_deep_workers_cloud cap of %d (config.yaml can be "
                    "overridden by MAX_DEEP_WORKERS_CLOUD; this worker never runs)",
                    name, pool_key, task, max_workers_cloud,
                )
                continue
            cloud_count += 1
        out.append((name, loc))
        if limit is not None and len(out) >= limit:
            break
    return out


# A worker's inline thinking block. Ollama normally routes reasoning to a
# separate `thinking` field, but a cloud model has been observed emitting it
# in `content` — with the OPENING tag missing, i.e. `<reasoning>...</think>
# <final draft>` (2026-07-06 eval, glm on bio-euclid: the note carried its
# whole draft twice around a dangling `</think>`). Drafts feed structuring,
# the verifier, and the debug trace, so the leak doubles a worker's context
# contribution, not just its display.
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_think(content: str) -> str:
    """Drop inline thinking from a worker reply.

    Well-formed `<think>…</think>` blocks are removed; a dangling `</think>`
    means everything before it was reasoning, so keep only what follows. If
    stripping would leave nothing (a reply wrapped entirely in think tags),
    return the original — an empty draft reads as a dropped worker, which is
    worse than a tagged one.
    """
    s = _THINK_BLOCK.sub("", content)
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1]
    return s if s.strip() else content


# A draft that opens on one of these, with no fence anywhere, is code the model
# forgot to fence — not prose. Deliberately anchored and deliberately narrow:
# the point is to name a shape we have actually seen, not to classify text.
_OPENS_LIKE_CODE = re.compile(r"^(from|import|def|class|async\s+def)\s")


def _fence_anomaly(text: str) -> str:
    """Name how a draft's code fencing is malformed, or "" if it is fine.

    Two shapes, and they mean opposite things:

    `unterminated_fence` — an odd number of ``` runs. The draft opened a code
    block and never closed it, which is what a truncated generation looks like
    (pair it with `done_reason` to confirm).

    `unfenced_code` — no fence at all, on a draft that opens like source. The
    generation completed; the model simply never fenced. `nemotron-3.5-lightning`
    did this on the same case three runs running while fencing every other
    draft, which is what this detector exists to pin down.

    A synthesizer usually repairs both before the user sees anything, so
    neither shape reaches an eval check — the panel looks clean and the draft
    is still wrong.
    """
    fences = text.count("```")
    if fences % 2:
        return "unterminated_fence"
    if fences == 0 and _OPENS_LIKE_CODE.match(text.lstrip()):
        return "unfenced_code"
    return ""


async def think_for(ollama: OllamaClient, cfg: Any, *, role: str, model: str) -> bool | None:
    """`False` when this role+model should skip thinking, else `None` (omit).

    Tri-state, and the distinction is load-bearing: `None` omits the `think`
    field, which every model accepts, while `False` is a different request that
    Ollama REJECTS outright on a model lacking the `thinking` capability. The
    final answer therefore comes from `OllamaClient.thinking_flag`, which asks
    once per model per process and returns `None` whenever it cannot confirm —
    so a capability probe that fails degrades to today's behaviour rather than
    breaking every call.

    Two independent switches, OR'd:

    `thinking.no_thinking_models` names individual models. **Prefer it.** The
    probe that motivated this measured one model on one prompt, and the
    fabrication `think=false` bought in 2026-08-12 was a different model on a
    grounding task — so per-model keeps the change the size of the evidence.

    `thinking.deep_worker` / `.deep_synth` switch a whole role, across every
    pool. Research verification and writing share `deep_synth`, since both
    reason over the researchers' drafts. Wider blast radius, same warning.

    `thinking.ledger_structure` is the exception to "prefer per-model", and it
    is on by default: it covers the two schema-pinned structuring calls, whose
    product is a TRANSCRIPTION rather than a judgement. A model that thinks
    there spends the budget reasoning and returns zero bytes of JSON — measured
    at `thinking=273013 done_reason='length' eval_count=65536`, a whole 64k
    budget for an empty reply, and the fail-soft path made it a silent loss.

    `run_react` takes `think` per call rather than applying this policy itself.
    Workers and the prose factchecker use `deep_worker`; schema-pinned
    structuring calls separately use `ledger_structure`.
    """
    section = getattr(cfg, "thinking", None) or {}
    if not isinstance(section, dict):
        section = {}
    named = {str(m) for m in (section.get("no_thinking_models") or [])}
    role_off = bool(section.get(role, False))
    if model not in named and not role_off:
        return None
    return await ollama.thinking_flag(model, False)


def _log_draft_shape(
    model: str, *, raw: str, stripped: str, done_reason: str,
    eval_count: int, elapsed: float, subtask: str,
) -> tuple[str, float]:
    """Emit one line describing a draft's shape. Returns `(anomaly, chars_per_tok)`.

    ⚠️ This is the line that did not exist. `_run_one_worker` read
    `message.content` and threw `done_reason` away, so the signature
    `config.yaml` tells you to look for — `done_reason == "length"` with empty
    content — was **not observable on the path the warning is about**. Three
    eval runs could show a malformed draft without anything able to say why.

    `think_stripped` is the count `_strip_think` removed. A large value on a
    short draft means the stripper ate the answer, not that the model was terse
    — and those two have identical content.

    `chars_per_tok` is the one that diagnosed the 2026-08-17 unfenced draft.
    Tokens billed to `eval_count` that never reach `message.content` went to
    Ollama's separate `thinking` field, which `OllamaClient.chat` does not
    return — so a heavily-thinking call is invisible except as a low ratio.
    ⚠️ It is CRUDE (≈4 chars/token for English) and only ever a COMPARATOR:
    read it against the same model's other calls in the same run, never as an
    absolute. Nemotron logged 0.17 on the anomalous case against 0.35–0.48 on
    its four clean ones — roughly 5,900 tokens of the 6,172 produced no text.
    ▶ Read it BESIDE `think_stripped`, because the two anomalies look alike and
    are fixed differently: a low ratio at `think_stripped=0` is hidden thinking
    (a `thinking:` policy question); a healthy ratio with a large
    `think_stripped` is inline `<think>` TEXT the stripper removed (a prompt or
    stripper question, and thinking may already be off).
    """
    anomaly = _fence_anomaly(stripped)
    # ⚠️ RAW, not stripped — and the difference is a whole diagnosis. The
    # question this answers is "did the tokens billed become TEXT at all"; a
    # `<think>` block emitted inline DID become text, and `think_stripped`
    # already reports that the stripper then removed it. Dividing the stripped
    # length conflates the two failures into one number: on 2026-08-17 a local
    # draft read 1.73 (looks like heavy hidden thinking) when raw/tok was 3.94
    # (no hidden thinking at all — the stripper had eaten 56% of the draft,
    # opening fence included). ⚠️ Historical values are unaffected: every case
    # this metric has diagnosed had `think_stripped=0`, so raw == stripped.
    chars_per_tok = (len(raw) / eval_count) if eval_count > 0 else 0.0
    log_at = log.warning if (anomaly or done_reason == "length" or not stripped.strip()) else log.info
    log_at(
        "deep_panel: draft %s done_reason=%s eval_count=%d raw_len=%d "
        "content_len=%d think_stripped=%d chars_per_tok=%.2f anomaly=%s "
        "elapsed=%.2fs subtask=%r",
        model, done_reason or "?", eval_count, len(raw), len(stripped),
        max(0, len(raw) - len(stripped)), chars_per_tok, anomaly or "none",
        elapsed, subtask[:160],
    )
    return anomaly, round(chars_per_tok, 2)


async def _run_one_worker(
    ollama: OllamaClient,
    health: HealthTracker,
    gate: FairLocalGate,
    *,
    model: str,
    location: str,
    messages: list[dict[str, Any]],
    options: dict[str, Any],
    timeout_s: float,
    tools: ToolRegistry | None,
    tool_capable: bool,
    react_max_rounds: int,
    react_compress_after: int,
    react_max_tool_chars: int,
    react_dispatch_timeout_s: float,
    react_compress_keep_last: int = 1,
    react_max_web_searches: int = 0,
    user_id: str | None = None,
    cfg: Any = None,
    subtask: str = "",
    tool_observer: RunEventToolObserver | None = None,
) -> WorkerDraft:
    """Return a WorkerDraft for provider failures. Propagate policy refusals.

    If `tool_capable` is True and `tools` has entries, runs a ReAct loop;
    otherwise a single `ollama.chat`. ReAct acquires the GPU only for model
    calls; dispatch can run a visual tool through the same gate without
    deadlocking. A plain model call holds it for that generation.
    """
    start = time.monotonic()
    use_tools = bool(tool_capable and tools is not None and tools.by_name)
    try:
        # Inside the `try` but outside the gate, deliberately on both counts.
        # Outside the gate because first sight of a model can cost an
        # `/api/show`, and holding the GPU through a metadata round trip
        # serialises every other local worker behind it. A provider outage
        # here is handled like an outage during generation.
        think = await think_for(ollama, cfg, role="deep_worker", model=model)
        async with (nullcontext() if use_tools else
                    gate.acquire(model, location=location, user_id=user_id)):
            if use_tools:
                # A visual tool needs the GPU too. ReAct releases it between
                # model calls, keeping tool dispatch outside the held gate.
                react: ReactResult = await run_react(
                    ollama, health, tools,  # type: ignore[arg-type]
                    model=model,
                    messages=messages,
                    options=options,
                    timeout_s=timeout_s,
                    max_rounds=react_max_rounds,
                    compress_after_round=react_compress_after,
                    max_tool_result_chars=react_max_tool_chars,
                    tool_dispatch_timeout_s=react_dispatch_timeout_s,
                    compress_keep_last=react_compress_keep_last,
                    max_web_searches=react_max_web_searches,
                    user_id=user_id,
                    gate=gate,
                    location=location,
                    cfg=cfg,
                    think=think,
                    tool_observer=tool_observer,
                )
                elapsed = round(time.monotonic() - start, 2)
                stripped = _strip_think(react.content)
                anomaly, cpt = _log_draft_shape(
                    model, raw=react.content, stripped=stripped,
                    done_reason=react.done_reason, eval_count=react.eval_count,
                    elapsed=elapsed, subtask=subtask,
                )
                # run_react already records success/failure per chat call.
                return WorkerDraft(
                    model=model,
                    content=stripped,
                    elapsed_s=elapsed,
                    prompt_eval_count=react.prompt_eval_count,
                    eval_count=react.eval_count,
                    done_reason=react.done_reason,
                    raw_content_len=len(react.content),
                    subtask=subtask,
                    shape_anomaly=anomaly,
                    chars_per_tok=cpt,
                    tool_rounds=react.tool_rounds,
                    tool_calls=[
                        {"name": r.name, "elapsed_s": r.elapsed_s, "is_error": r.is_error}
                        for r in react.tool_calls
                    ],
                    web_search_chars=react.web_search_chars,
                    retrieved=react.retrieved,
                )

            resp = await ollama.chat(
                model=model,
                messages=messages,
                options=options or None,
                timeout_s=timeout_s,
                think=think,
            )
        elapsed = round(time.monotonic() - start, 2)
        msg = resp.get("message", {}) or {}
        content = msg.get("content", "") or ""
        stripped = _strip_think(content)
        eval_count = int(resp.get("eval_count", 0) or 0)
        done_reason = str(resp.get("done_reason") or "")
        health.record_success(model)
        anomaly, cpt = _log_draft_shape(
            model, raw=content, stripped=stripped, done_reason=done_reason,
            eval_count=eval_count, elapsed=elapsed, subtask=subtask,
        )
        return WorkerDraft(
            model=model,
            content=stripped,
            elapsed_s=elapsed,
            prompt_eval_count=int(resp.get("prompt_eval_count", 0) or 0),
            eval_count=eval_count,
            done_reason=done_reason,
            raw_content_len=len(content),
            subtask=subtask,
            shape_anomaly=anomaly,
            chars_per_tok=cpt,
            tool_rounds=0,
            tool_calls=[],
        )
    except (OllamaError, ProcessingPolicyError) as e:
        # Private transport outages use a redacted code. A changed model
        # identity or a forbidden endpoint must stop the whole panel.
        if isinstance(e, ProcessingPolicyError) and e.code != "private_model_unavailable":
            raise
        elapsed = round(time.monotonic() - start, 2)
        health.record_failure(model, str(e))
        log.warning("deep_panel: worker %s failed in %.2fs: %s", model, elapsed, e)
        return WorkerDraft(
            model=model, content="", error=str(e)[:300], elapsed_s=elapsed,
            tool_rounds=0, tool_calls=[],
        )
    except Exception as e:
        # ⚠️ "Always returns a WorkerDraft — never raises" was aspirational
        # until 2026-08-17: only `OllamaError` was caught, so anything else
        # escaped into `asyncio.gather` and, on the streaming path, DEADLOCKED
        # the response generator instead of failing it. The headers are already
        # sent by then, so the client cannot even be told — a raise here is
        # invisible twice over.
        #
        # Found by adding one kwarg to the chat call: a test double whose
        # signature had drifted narrower than the real client raised TypeError,
        # and the suite hung rather than failed. A panel that loses one worker
        # still has others; a panel that hangs has nothing.
        elapsed = round(time.monotonic() - start, 2)
        health.record_failure(model, str(e))
        log.exception("deep_panel: worker %s raised %s in %.2fs",
                      model, type(e).__name__, elapsed)
        return WorkerDraft(
            model=model, content="",
            error=f"{type(e).__name__}: {e}"[:300], elapsed_s=elapsed,
            tool_rounds=0, tool_calls=[],
        )


def _messages_for_subtask(base_messages: list[dict[str, Any]], subtask: str) -> list[dict[str, Any]]:
    """Replace the last user message with the subtask question.

    Keeps any prior system/assistant context intact so the worker still has
    conversation history — only the focal question changes.

    Multi-turn contract: in a multi-turn conversation, "the last user
    message" is this turn's question (the one the planner just decomposed),
    not an arbitrary earlier turn. Earlier user/assistant pairs stay in
    place as history so the worker sees the full thread, but the focal
    question becomes the subtask. If no user message exists at all
    (degenerate input), the subtask is appended as a fresh user turn.
    """
    out: list[dict[str, Any]] = []
    replaced = False
    for m in reversed(base_messages):
        if not replaced and m.get("role") == "user":
            out.append({"role": "user", "content": subtask})
            replaced = True
        else:
            out.append(m)
    out.reverse()
    if not replaced:
        out.append({"role": "user", "content": subtask})
    return out


def _with_worker_system(
    messages: list[dict[str, Any]], role_prompt: str
) -> list[dict[str, Any]]:
    """Insert the worker role prompt AFTER any leading system messages.

    Deliberately different from `_with_role_system`, which research mode uses to
    prepend. `prompts.compose_system_messages` fixes the canonical order —
    incoming system messages first, so the user's own persona wins on tone, then
    the task role — and this is the `task_role` slot that composer left open
    (see its docstring). Prepending would put the panel's role ahead of the
    user's persona and quietly invert that.

    Returns a new list; `messages` is never mutated, so the caller can keep
    sharing one list across workers that don't get a role.
    """
    idx = 0
    for m in messages:
        if m.get("role") != "system":
            break
        idx += 1
    return [*messages[:idx], {"role": "system", "content": role_prompt}, *messages[idx:]]


def _prepare_panel(
    cfg: Config,
    ollama: OllamaClient,
    registry: ModelRegistry,
    health: HealthTracker,
    gate: FairLocalGate,
    *,
    pool_key: str,
    task: TaskType,
    messages: list[dict[str, Any]],
    subtasks: list[str],
    options: dict[str, Any],
    timeout_s: float,
    max_workers_cloud: int,
    tools: ToolRegistry | None,
    tool_capable_models: set[str] | None,
    react_max_rounds: int,
    react_compress_after: int,
    react_max_tool_chars: int,
    react_dispatch_timeout_s: float,
    react_compress_keep_last: int,
    react_max_web_searches: int,
    user_id: str | None,
    tool_observer: RunEventToolObserver | None = None,
) -> tuple[list[tuple[str, str]], list[Any]]:
    """Select workers and build their coroutines — shared by both run_panel variants.

    Returns `(workers, coros)` where `workers` is `[(model, location), ...]`
    and `coros` is the matching list of unawaited `_run_one_worker` coroutines.
    Returns `([], [])` when no worker is available so callers can short-circuit.

    `run_panel` and `run_panel_streaming` differ only in how they await these
    coroutines (`gather` vs `as_completed`); everything up to that point —
    healthy-worker selection, the registry fallback, subtask assignment, the
    `dispatch_total` metric, and coro construction — lives here so the two
    paths can't drift.
    """
    workers = select_workers(
        cfg, registry, health,
        pool_key=pool_key, task=task, max_workers_cloud=max_workers_cloud,
    )
    # The registry mixes local and cloud models. Take at most two eligible
    # replacements in priority order, even when the configured pool is empty.
    if not workers:
        log.warning("deep_panel: no eligible pool workers for %s/%s; falling back to registry", pool_key, task)
        workers = _eligible_workers(
            ((spec.name, spec.location) for spec in registry.candidates(task)), health,
            pool_key=pool_key, task=task, max_workers_cloud=max_workers_cloud, limit=2,
        )
    if not workers:
        return [], []

    capable = tool_capable_models or set()
    have_tools = bool(tools is not None and tools.by_name)
    private = current_processing_policy() is not None
    if private:
        # Private queues the synthesizer last. Only one draft may issue local
        # calls, especially create_file. Text peers stay tool-free even when
        # they are the only healthy worker.
        eligible = [name for name, _ in workers if name in capable]
        capable = set(eligible[-1:])
    default_role = PRIVATE_DEEP_WORKER_SYSTEM if private else DEEP_WORKER_SYSTEM
    worker_role = prompt_from_config(cfg, "deep_worker", default_role)

    # Ordinary one-shot workers keep the original messages.
    per_worker_messages: list[list[dict[str, Any]]] = []
    # ⚠️ Kept alongside the messages because `_messages_for_subtask` REPLACES
    # the last user message — so a worker in a split panel never sees the
    # question the user asked, only the planner's decomposition of it. Any
    # instruction that lived in the original prompt ("reply with a single
    # complete Python code block") is gone by the time the worker reads it,
    # and until 2026-08-17 nothing recorded what each worker was actually
    # asked. Diagnosing a per-worker output oddity without this is guesswork.
    per_worker_subtask: list[str] = []
    for i, (name, _loc) in enumerate(workers):
        subtask = subtasks[i % len(subtasks)] if subtasks else ""
        msgs = _messages_for_subtask(messages, subtask) if subtasks else messages
        if have_tools and name in capable:
            msgs = _with_worker_system(msgs, worker_role)
        elif private:
            # A cooling writer can leave just the specialist in the panel.
            peer_role = {"code": PRIVATE_CODE_PEER_SYSTEM, "reasoning": PRIVATE_REASONING_PEER_SYSTEM}
            msgs = _with_worker_system(msgs, peer_role.get(task, PRIVATE_PEER_SYSTEM))
        per_worker_messages.append(msgs)
        per_worker_subtask.append(subtask)

    for name, _loc in workers:
        dispatch_total.labels(
            model=name,
            task_type=str(task),
            path="deep_react" if name in capable else "deep",
        ).inc()
    coros = [
        _run_one_worker(
            ollama, health, gate,
            model=name, location=loc,
            messages=per_worker_messages[i],
            options=options,
            timeout_s=timeout_s,
            tools=tools,
            tool_capable=(name in capable),
            react_max_rounds=react_max_rounds,
            react_compress_after=react_compress_after,
            react_max_tool_chars=react_max_tool_chars,
            react_dispatch_timeout_s=react_dispatch_timeout_s,
            react_compress_keep_last=react_compress_keep_last,
            react_max_web_searches=react_max_web_searches,
            user_id=user_id,
            cfg=cfg,
            subtask=per_worker_subtask[i],
            tool_observer=tool_observer,
        )
        for i, (name, loc) in enumerate(workers)
    ]
    return workers, coros


async def run_panel(
    cfg: Config,
    ollama: OllamaClient,
    registry: ModelRegistry,
    health: HealthTracker,
    gate: FairLocalGate,
    *,
    pool_key: str,
    task: TaskType,
    messages: list[dict[str, Any]],
    subtasks: list[str],
    options: dict[str, Any],
    timeout_s: float,
    max_workers_cloud: int,
    tools: ToolRegistry | None = None,
    tool_capable_models: set[str] | None = None,
    react_max_rounds: int = 2,
    react_compress_after: int = 2,
    react_max_tool_chars: int = 2000,
    react_dispatch_timeout_s: float = 30.0,
    react_compress_keep_last: int = 1,
    react_max_web_searches: int = 0,
    user_id: str | None = None,
    tool_observer: RunEventToolObserver | None = None,
) -> tuple[list[WorkerDraft], list[str]]:
    """Run the panel and return (drafts, attempted_models).

    `drafts` includes both successes and per-worker errors so callers can
    decide whether enough material exists to synthesize.

    Workers whose model name is in `tool_capable_models` and whose pool has
    a non-empty `ToolRegistry` run ReAct; others run a one-shot chat.
    """
    workers, coros = _prepare_panel(
        cfg, ollama, registry, health, gate,
        pool_key=pool_key, task=task, messages=messages, subtasks=subtasks,
        options=options, timeout_s=timeout_s, max_workers_cloud=max_workers_cloud,
        tools=tools, tool_capable_models=tool_capable_models,
        react_max_rounds=react_max_rounds, react_compress_after=react_compress_after,
        react_max_tool_chars=react_max_tool_chars,
        react_dispatch_timeout_s=react_dispatch_timeout_s,
        react_compress_keep_last=react_compress_keep_last,
        react_max_web_searches=react_max_web_searches, user_id=user_id,
        tool_observer=tool_observer,
    )
    if not coros:
        return [], []
    tasks = [asyncio.create_task(coro) for coro in coros]
    try:
        drafts = await asyncio.gather(*tasks)
    finally:
        # A policy refusal must not leave another worker running tools.
        await cancel_and_drain(tasks)
    attempted = [name for name, _ in workers]
    return list(drafts), attempted


async def run_panel_streaming(
    cfg: Config,
    ollama: OllamaClient,
    registry: ModelRegistry,
    health: HealthTracker,
    gate: FairLocalGate,
    *,
    pool_key: str,
    task: TaskType,
    messages: list[dict[str, Any]],
    subtasks: list[str],
    options: dict[str, Any],
    timeout_s: float,
    max_workers_cloud: int,
    tools: ToolRegistry | None = None,
    tool_capable_models: set[str] | None = None,
    react_max_rounds: int = 2,
    react_compress_after: int = 2,
    react_max_tool_chars: int = 2000,
    react_dispatch_timeout_s: float = 30.0,
    react_compress_keep_last: int = 1,
    react_max_web_searches: int = 0,
    user_id: str | None = None,
    tool_observer: RunEventToolObserver | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Streaming variant of `run_panel`.

    Yields one event per worker as it completes (in completion order, not
    submission order), then a final event carrying the full draft list.

    Workers run with the same scheduling as `run_panel` — `asyncio.as_completed`
    only changes *reception* order, not *execution* order. Local workers still
    serialize through the GPU gate; cloud workers still run concurrently up to
    `max_workers_cloud`. Total wall-clock time is identical to `run_panel`.

    Event shapes:
      {"type": "worker_done", "model": str, "ok": bool, "elapsed_s": float}
      {"type": "final", "drafts": list[WorkerDraft], "attempted": list[str]}

    The final event always fires last, even if zero workers were available
    (drafts=[], attempted=[]). Callers can rely on it as the end-of-stream
    sentinel.
    """
    workers, coros = _prepare_panel(
        cfg, ollama, registry, health, gate,
        pool_key=pool_key, task=task, messages=messages, subtasks=subtasks,
        options=options, timeout_s=timeout_s, max_workers_cloud=max_workers_cloud,
        tools=tools, tool_capable_models=tool_capable_models,
        react_max_rounds=react_max_rounds, react_compress_after=react_compress_after,
        react_max_tool_chars=react_max_tool_chars,
        react_dispatch_timeout_s=react_dispatch_timeout_s,
        react_compress_keep_last=react_compress_keep_last,
        react_max_web_searches=react_max_web_searches, user_id=user_id,
        tool_observer=tool_observer,
    )
    if not coros:
        yield {"type": "final", "drafts": [], "attempted": []}
        return

    tasks = [
        asyncio.create_task(coro, name=f"deep-panel:{name}")
        for (name, _location), coro in zip(workers, coros, strict=True)
    ]
    drafts: list[WorkerDraft] = []
    try:
        for completed in asyncio.as_completed(tasks):
            draft = await completed
            ok = bool((draft.get("content") or "").strip())
            drafts.append(draft)
            yield {
                "type": "worker_done",
                "model": draft.get("model", "?"),
                "ok": ok,
                "elapsed_s": float(draft.get("elapsed_s", 0.0) or 0.0),
            }

        attempted = [name for name, _ in workers]
        yield {"type": "final", "drafts": drafts, "attempted": attempted}
    finally:
        await cancel_and_drain(tasks)


# ─── Research mode (audrey_research) — staged pipeline ─────────────────
# A staged pipeline behind the `audrey_research` virtual model:
#   1  RESEARCH    — parallel fan-out of tool-capable researchers that ground
#                    with web_search/kb_search. Cloud researchers run concurrently
#                    (capped at max_research_workers_cloud); a local researcher
#                    serializes through the GPU gate. A second mechanical pass
#                    structures each draft's prose into the claim/source ledger
#                    (opt-in; see _ledger_enabled).
#   2  VERIFY      — one pass auditing the merged findings for unsupported /
#                    overconfident / anachronistic claims.
#   3  FACT-CHECK  — optional tool-using pass that web-confirms high-risk/dated
#                    claims; with a ledger, its prose becomes per-claim verdicts
#                    (drop/hedge/correct) the writer applies.
#   4  WRITE       — one pass turning verified, fact-checked findings into the
#                    answer. The pipeline then deterministically appends the
#                    Sources list and (opt-in) per-claim hedge dispositions.
# The Write stage output IS the final answer (no separate synthesizer). Each
# stage degrades gracefully; the pipeline never raises — like `run_panel`.


def select_researchers(
    cfg: Config,
    registry: ModelRegistry,
    health: HealthTracker,
    *,
    task: TaskType,
    max_researchers_cloud: int,
) -> list[tuple[str, str]]:
    """Return [(model, location), ...] for healthy Stage-1 researchers.

    Mirrors `select_workers` but reads the staged pool's `researchers` list
    and caps cloud researchers at `max_researchers_cloud` (research fans wider
    than normal deep, so it has its own ceiling). Local researchers are not
    capped here — the GPU gate serializes them.
    """
    return select_workers(
        cfg, registry, health, pool_key="deep_panel_research", task=task,
        max_workers_cloud=max_researchers_cloud,
    )


def _research_pool(cfg: Config, task: TaskType) -> dict[str, Any]:
    return cfg.raw.get("deep_panel_research", {}).get(task, {}) or {}


def _with_role_system(messages: list[dict[str, Any]], role_prompt: str) -> list[dict[str, Any]]:
    """Prepend a role system message ahead of the conversation."""
    return [{"role": "system", "content": role_prompt}, *messages]


def _format_findings(drafts: list[WorkerDraft]) -> str:
    """Merge successful researcher drafts into one findings block.

    Empty/errored drafts are skipped. Returns "" when nothing usable came
    back — the caller treats that as the no-grounding case.
    """
    parts: list[str] = []
    n = 0
    for d in drafts:
        content = (d.get("content") or "").strip()
        if not content:
            continue
        n += 1
        rounds = int(d.get("tool_rounds", 0) or 0)
        tag = f" (grounded: {rounds} tool rounds)" if rounds > 0 else " (no tools used)"
        parts.append(f"--- researcher {n}{tag} ---\n{content}")
    return "\n\n".join(parts)


def _ledger_enabled(cfg: Config) -> bool:
    """Whether the Phase 26 research ledger (Stage 1+) is on.

    Off by default — the ledger is opt-in via `agentic.research_ledger.enabled`
    so it can be toggled live (no rebuild) while we measure each stage against
    the prose baseline.
    """
    agentic = cfg.raw.get("agentic", {}) or {}
    rl = agentic.get("research_ledger", {}) or {}
    return bool(rl.get("enabled", False))


def _hedge_policy_enabled(cfg: Config) -> bool:
    """Whether Stage 4 deterministic hedging is on.

    Separate from `research_ledger.enabled` so the per-claim disposition guidance
    can be evaluated on/off against a ledger-on baseline (it changes writer
    wording — plain statement becomes explicitly allowed). Off by default; toggled
    live via `agentic.research_ledger.hedge_policy`.
    """
    agentic = cfg.raw.get("agentic", {}) or {}
    rl = agentic.get("research_ledger", {}) or {}
    return bool(rl.get("hedge_policy", False))


def _linkage_counts(r: ResearchResult) -> tuple[int, int]:
    """`(linked, dangling)` claims — linked means the ids RESOLVE.

    ⚠️ Counting "is `source_ids` non-empty" is worthless, and the 2026-08-14 runs
    are why. A draft emits its sources numbered `s1`, `s2`… and then cites
    `src-corrode` / `src_microsoft_phi4` — two id schemes inside one JSON object,
    zero overlap, so every claim in it is orphaned. The old counter reported those
    drafts as fully linked and looked healthy. Downstream is unharmed
    (`_surviving_source_ids` intersects against real ids), so the damage was to
    the INSTRUMENT, which is worse: it hid the exact failure it existed to find.

    Not rare, and not evenly spread. Swept over the three runs of 2026-08-14 (34
    drafts): qwen3.6:35b did it in 5 of 12 drafts, deepseek-v4-pro 1 of 11,
    glm-5.2 0 of 11. It is all-or-nothing when it happens — `linked` was 0 every
    time, never partial — which is the tell that the model has switched naming
    scheme mid-object rather than missed a citation.

    `dangling` is kept separate from an empty `source_ids` on purpose. Empty is
    an honest "the notes carried no source for this"; dangling is the model
    inventing a citation, which is what a schema that REQUIRES the field pressures
    it toward. They want different fixes, so they must not share a number."""
    real = {s.id for s in r.sources if s.id}
    linked = sum(1 for c in r.claims if any(sid in real for sid in c.source_ids))
    dangling = sum(1 for c in r.claims
                   if c.source_ids and not any(sid in real for sid in c.source_ids))
    return linked, dangling


def _source_catalogue(retrieved: list[dict[str, Any]]) -> str:
    """The numbered source list handed to the structuring pass, `""` if empty.

    Ids are `s1..sN` and WE assign them, which is the whole point: the model is
    citing keys it was given instead of minting its own for URLs it copied out of
    prose. Before this, the pipeline retrieved these URLs, threw them away at the
    end of the worker, and then asked a model to reconstruct them from its own
    notes — the structuring pass owned both the source ids and the claim
    references, so nothing could tell it when the two disagreed.
    """
    lines = []
    for i, row in enumerate(retrieved, start=1):
        title = str(row.get("title") or "").strip() or "(untitled)"
        lines.append(f"s{i}\t{row.get('url', '')}\t{title}")
    return "\n".join(lines)


def _reconcile_with_catalogue(
    result: ResearchResult, retrieved: list[dict[str, Any]],
) -> tuple[int, int]:
    """Make the catalogue the ONLY id authority. Returns `(dropped, notes_only)`.

    Mutates `result` in place: claim ids outside the catalogue are dropped, and
    `sources` is rebuilt from the catalogue rows a surviving claim actually cites.

    ⚠️⚠️ THIS EXISTS BECAUSE HANDING THE MODEL THE CATALOGUE WAS NOT ENOUGH, AND
    THE HALF-MEASURE WAS WORSE THAN THE ORIGINAL BUG. With the catalogue in the
    prompt but the model still emitting its own `sources`, there were two
    numbering schemes: the model cited CATALOGUE positions while its array was
    numbered from its own notes list. Run `220557`, `current-2025-recent`:
    qwen3.6 emitted 16 sources and cited ids up to `s33`. Ids past the array
    dangled (**37 out-of-range cites, against 0 in 249 sources across four
    pre-change runs**), and — far worse — ids that landed INSIDE the array
    attached the WRONG source silently: Alibaba's Qwen3 page recorded as
    supporting three NVIDIA Nemotron claims, an NVIDIA page supporting three
    DeepSeek claims. A dangling id renders unsourced and is honest; a wrong one
    reads as grounded and the hedge policy believes it.

    ⚠️ `linked` went UP (0% → 64%) on that run while correctness went DOWN,
    because wrong-but-resolvable beats dangling on a counter that only tests
    resolution. Do not read a link rate as a quality measure across this change.

    `notes_only` is the cost of the trade, logged rather than assumed: sources
    the model emitted whose URL is nowhere in the catalogue — a `memory_recall`
    hit, or a page it saw a snippet of and never fetched. They are dropped. If
    that number runs high, the rescue path is a second id namespace, NOT relaxing
    the single-authority rule that this whole function exists to establish.
    """
    if not retrieved:
        return 0, 0
    by_id = {f"s{i}": r for i, r in enumerate(retrieved, start=1)}
    cat_urls = {str(r.get("url") or "").strip().rstrip("/") for r in retrieved}
    cat_urls.discard("")
    # Keep the model's own `source_type` where it named the same URL: the
    # catalogue knows what was fetched, but only the model read the content, and
    # `official` vs `company_claim` drives the hedge policy downstream.
    typed = {(s.url or "").strip().rstrip("/"): s.source_type
             for s in result.sources if (s.url or "").strip()}
    notes_only = sum(1 for s in result.sources
                     if (s.url or "").strip()
                     and (s.url or "").strip().rstrip("/") not in cat_urls)
    dropped = 0
    cited: set[str] = set()
    for c in result.claims:
        keep = [sid for sid in c.source_ids if sid in by_id]
        dropped += len(c.source_ids) - len(keep)
        c.source_ids = keep
        cited.update(keep)
    result.sources = [
        Source(
            id=sid,
            title=str(by_id[sid].get("title") or ""),
            url=str(by_id[sid].get("url") or ""),
            source_type=typed.get(str(by_id[sid].get("url") or "").strip().rstrip("/"), "unknown"),
        )
        for sid in by_id
        if sid in cited
    ]
    # ⚠️ Re-derive the source→claim index. These are FRESH `Source` objects, so
    # they arrive with `supports=[]` and the parser's backfill — which ran before
    # reconciliation — is wiped. Run `065953` shipped exactly that: `supports:
    # none` on 47 of 47 rows across both cases, which is the identical symptom
    # `backfill_supports` was written for on 2026-07-09. Nothing user-facing broke
    # (both `_surviving_source_ids` and `_render_dispositions_block` read the two
    # directions with an OR, so the `claim.source_ids` leg carried it), and that
    # is the point: the redundancy hid a dead index, and the human reading the
    # rendered ledger saw no linkage at all.
    backfill_supports(result)
    return dropped, notes_only


def _linkage_lost(n_linked: int, n_sources: int) -> bool:
    """Did the structuring pass DROP linkage the researcher actually supplied?

    Distinguishes the pathology from the honest case, which the first version of
    this marker could not. 2026-08-13, `current-rust-async`: qwen3.6 returned
    `claims=16 linked=1 sources=1` and the marker stayed silent, because it
    tested `not n_linked` and one linked claim defeats a strict-equality cliff —
    the same shape as the over-hedge suppression guard. But widening it to catch
    that shape would have been wrong too: qwen3.6's notes for that case carried
    **no `SOURCES:` block at all**, so fifteen empty `source_ids` were correct.
    The same model on the sibling case, with a SOURCES block, linked 22 of 22.

    So the signal is not "few claims are linked" — it is "the ledger holds
    several sources and almost no claim uses any of them", which is the
    `claims=41 linked=0 sources=5` shape that started this. A ledger with one
    source and one link is a thin researcher, not lost linkage; chase that
    upstream in the researcher prompt, not here.

    Deliberately not a ratio: the linked/claims ratio swings run to run on an
    unchanged config, and a threshold on it would make the marker blink. This is
    a diagnostic and not a behaviour gate, so a looser rule is safe here in a way
    it is not for the hedge-suppression guard."""
    return n_sources >= 2 and n_linked <= 1


def _empty_content_diag(resp: dict[str, Any]) -> str:
    """Why a `format=`-pinned call came back with no content, as one log fragment.

    ⚠️ `len=0` on its own cannot tell a model that THOUGHT its whole budget away
    from one that genuinely returned nothing, and those need opposite fixes.
    Ollama puts reasoning in `message.thinking`, and `OllamaClient.chat` never
    folds it into `message.content` — its docstring says so outright: thinking
    tokens "are counted in `eval_count` and billed in wall-clock, but they never
    reach `message.content`". So a mechanical structuring call that thinks can
    answer 200 OK with zero bytes of JSON.

    Report the separate thinking length and finish reason even when the
    caller supplied `think`: capability checks can omit an unsupported flag,
    and a model can still spend its output budget without returning content.
    """
    msg = resp.get("message", {}) or {}
    thinking = msg.get("thinking") or ""
    return (
        f"thinking={len(thinking)} done_reason={resp.get('done_reason')!r} "
        f"eval_count={resp.get('eval_count')}"
    )


async def _structure_one_draft(
    ollama: OllamaClient,
    health: HealthTracker,
    gate: FairLocalGate,
    cfg: Config,
    *,
    model: str,
    location: str,
    prose: str,
    retrieved: list[dict[str, Any]],
    timeout_s: float,
    user_id: str | None,
    worker_idx: int,
) -> ResearchResult | None:
    """Convert one researcher's prose notes into a ResearchResult ledger.

    A second, mechanical pass (no tools) pinned to the ResearchResult JSON
    schema via Ollama `format`. Fail-soft: any tool/parse error returns None,
    and the caller keeps the prose findings unchanged. Claim/source ids are
    prefixed with the worker index so a later merge across workers can't collide.
    """
    if not prose.strip():
        return None
    catalogue = _source_catalogue(retrieved)
    # The catalogue goes BEFORE the notes. It is short, it is the thing the model
    # must copy ids out of, and the notes can run to 15k chars — burying a lookup
    # table under that is how the trailing-conditional bug in RESEARCHER_SYSTEM
    # happened. An empty catalogue (tool-free worker) falls back silently to the
    # prose-only form, which is the behaviour that shipped before this.
    user = f"RESEARCHER NOTES:\n{prose.strip()}\n\nReturn the ledger as JSON."
    if catalogue:
        user = (
            "SOURCES RETRIEVED THIS SESSION (id, url, title) — these are the "
            "real search results behind the notes below:\n"
            f"{catalogue}\n\n{user}"
        )
    msgs = [
        {"role": "system", "content": prompt_from_config(cfg, "research_structure", RESEARCH_STRUCTURE_SYSTEM)},
        {"role": "user", "content": user},
    ]
    # Resolved BEFORE the gate: `think_for` may cost one `/api/show`, and a
    # capability probe has no business holding a GPU slot.
    think = await think_for(ollama, cfg, role="ledger_structure", model=model)
    try:
        async with gate.acquire(model, location=location, user_id=user_id):
            resp = await ollama.chat(
                model=model,
                messages=msgs,
                options={"temperature": 0.0},
                timeout_s=timeout_s,
                format=inlined_schema(ResearchResult),
                think=think,
            )
        health.record_success(model)
    except OllamaError as e:
        health.record_failure(model, str(e))
        log.warning("research: structuring call for %s failed: %s", model, e)
        return None
    raw = (resp.get("message", {}) or {}).get("content", "") or ""
    result = parse_research_result(raw)
    if result is None:
        # Log a sample of what actually came back — empty / truncated / prose /
        # refusal each need a different fix, and we can't tell without seeing it.
        log.info(
            "research: structuring call for %s produced unusable JSON "
            "(len=%d, head=%r, tail=%r) %s",
            model, len(raw), raw[:200], raw[-120:], _empty_content_diag(resp),
        )
        return None
    if not result.claims:
        # Parsed fine but EMPTY — the model returned a valid but contentless
        # ledger. Show the raw so we can tell a literal {"claims":[]} reply
        # (prompt/schema issue) from anything else.
        log.info(
            "research: structuring call for %s parsed but empty "
            "(claims=0, len=%d, head=%r)",
            model, len(raw), raw[:300],
        )
    # Linkage shape, read AFTER the parser's repair chain so it reflects what
    # downstream actually gets. Read the triple directly — it separates the
    # different reasons a claim ends up unsourced.
    #
    # ⚠️ `linked` counts claims whose `source_ids` RESOLVE, not claims with a
    # non-empty list — see `_linkage_counts` for why the difference is the whole
    # point of the instrument. `dangling` is the invented-id shape.
    # ⚠️ Reconcile BEFORE reading the linkage triple. After this the catalogue is
    # the only id authority, so `dangling` can only mean "the model cited a
    # catalogue id it then never used" — a much narrower fault than the two
    # readings it carried before.
    n_dropped, n_notes_only = _reconcile_with_catalogue(result, retrieved)
    n_linked, n_dangling = _linkage_counts(result)
    # ⚠️ Test the marker against the CATALOGUE size, not the rebuilt `sources`.
    # Reconciliation builds `sources` from the rows a claim cites, so a draft
    # where nothing resolves now ends with `sources=0` — and `_linkage_lost`
    # requires `n_sources >= 2`, which would have muted the alarm in exactly the
    # case it exists to catch. The catalogue is what the worker HAD; that is the
    # right denominator for "held several sources and used none of them".
    n_had = len(retrieved) or len(result.sources)
    log.info(
        "research: structured %s — claims=%d linked=%d dangling=%d sources=%d "
        "catalogue=%d dropped=%d notes_only=%d%s",
        model, len(result.claims), n_linked, n_dangling, len(result.sources),
        len(retrieved), n_dropped, n_notes_only,
        "  UNLINKED-LEDGER" if _linkage_lost(n_linked, n_had) else "",
    )
    # Namespace ids per worker so cross-worker merge can't collide.
    prefix = f"w{worker_idx}_"
    return _prefix_ledger_ids(result, prefix)


def _prefix_ledger_ids(r: ResearchResult, prefix: str) -> ResearchResult:
    """Return a copy of `r` with claim/source ids (and cross-refs) prefixed."""
    claims = [
        Claim(
            id=prefix + c.id,
            text=c.text,
            source_ids=[prefix + s for s in c.source_ids],
            risk=c.risk,
            needs_hedge=c.needs_hedge,
            hedge_reason=c.hedge_reason,
        )
        for c in r.claims
    ]
    sources = [
        Source(
            id=prefix + s.id,
            title=s.title,
            url=s.url,
            source_type=s.source_type,
            supports=[prefix + c for c in s.supports],
        )
        for s in r.sources
    ]
    return ResearchResult(
        summary_notes=r.summary_notes,
        claims=claims,
        sources=sources,
        unresolved_questions=r.unresolved_questions,
    )


def _merge_ledgers(ledgers: list[ResearchResult]) -> ResearchResult:
    """Merge per-worker ledgers into one. Sources deduped by URL; claims
    concatenated (ids already worker-prefixed). Conflicting claims across
    workers are NOT reconciled here — they're surfaced as-is for the
    fact-check stage to flag.

    Dropping a duplicate-URL source must not orphan the claims that cite it
    (2026-07-07 eval, `tech-transformer-attention`: one worker's arXiv sources
    matched another's by URL, and its claims — citing the dropped ids — lost
    all backing, so `hedge_policy` hedged textbook facts). So on a URL hit we
    remap the dropped id to the canonical one, fold the dropped source's
    `supports` into it, and let a typed duplicate upgrade a canonical typed
    `unknown` — the surviving source carries the best of both copies."""
    seen_urls: dict[str, str] = {}  # url → canonical source id
    by_id: dict[str, Source] = {}  # canonical id → kept Source
    remap: dict[str, str] = {}  # dropped duplicate id → canonical id
    merged_sources: list[Source] = []
    for led in ledgers:
        for s in led.sources:
            key = s.url.strip().rstrip("/").lower()
            if key and key in seen_urls:
                canon = by_id[seen_urls[key]]
                remap[s.id] = canon.id
                canon.supports.extend(
                    c for c in s.supports if c not in canon.supports
                )
                if canon.source_type == "unknown" and s.source_type != "unknown":
                    canon.source_type = s.source_type
                continue
            if key:
                seen_urls[key] = s.id
            by_id[s.id] = s
            merged_sources.append(s)
    merged_claims: list[Claim] = []
    summaries: list[str] = []
    unresolved: list[str] = []
    for led in ledgers:
        for c in led.claims:
            if remap:
                c.source_ids = [remap.get(sid, sid) for sid in c.source_ids]
            merged_claims.append(c)
        if led.summary_notes.strip():
            summaries.append(led.summary_notes.strip())
        unresolved.extend(led.unresolved_questions)
    return ResearchResult(
        summary_notes="\n\n".join(summaries),
        claims=merged_claims,
        sources=merged_sources,
        unresolved_questions=unresolved,
    )


async def _single_chat_stage(
    ollama: OllamaClient,
    health: HealthTracker,
    gate: FairLocalGate,
    *,
    model: str,
    location: str,
    messages: list[dict[str, Any]],
    timeout_s: float,
    user_id: str | None,
    cfg: Config,
) -> str:
    """Run the non-tool research verifier, gate-held for local.

    Returns the content string, or "" on failure (the pipeline degrades
    rather than raising — same posture as `_run_one_worker`).
    """
    try:
        think = await think_for(ollama, cfg, role="deep_synth", model=model)
        async with gate.acquire(model, location=location, user_id=user_id):
            resp = await ollama.chat(
                model=model,
                messages=messages,
                options={"temperature": 0.2},
                timeout_s=timeout_s,
                think=think,
            )
        health.record_success(model)
        return (resp.get("message", {}) or {}).get("content", "") or ""
    except OllamaError as e:
        health.record_failure(model, str(e))
        log.warning("research: stage model %s failed: %s", model, e)
        return ""


def _verify_user_block(user_text: str, findings: str) -> str:
    return (
        f"ORIGINAL REQUEST:\n{user_text.strip()}\n\n"
        f"RESEARCHER FINDINGS:\n{findings}\n\n"
        "Audit the findings now. Output your flags."
    )


def _factcheck_user_block(user_text: str, findings: str, critique: str) -> str:
    parts = [
        f"ORIGINAL REQUEST:\n{user_text.strip()}\n",
        f"RESEARCHER FINDINGS:\n{findings}\n",
    ]
    if critique:
        parts.append(f"VERIFIER FLAGS:\n{critique}\n")
    parts.append(
        "Verify the most load-bearing checkable claims with web_search now, "
        "then output your corrections list."
    )
    return "\n".join(parts)


def _render_claims_for_factcheck(claims: list[Claim], sources: list[Source]) -> str:
    """A compact claim list (id, risk, text) for the fact-check structuring
    prompt to reference by claim_id. `claims` is the batch to verdict; `sources`
    is the FULL source set (a batch is judged against all sources, not just the
    ones its claims cite). Sources appended so the checker can judge support
    without re-fetching."""
    lines = [
        "CLAIMS:  ([sources: none] means THIS PIPELINE attached no source id to "
        "the claim. That is a fact about our own ledger's linkage, NOT a finding "
        "that no source supports the claim. Judge such a claim on your notes and "
        "the SOURCES list below, exactly as you would a linked one.)"
    ]
    for c in claims:
        # ⚠️ The empty case used to read `[no source]`, which is a claim about the
        # WORLD, and the structuring prompt defines `unsupported` as "no source
        # actually supports it" — so the two strings matched almost verbatim and
        # the model dropped the claim on our plumbing. Measured on run `103331`:
        # 12 of 13 DROP verdicts landed on `sources: none` claims, and the proof
        # it was linkage and not grounding is inside one case — `w0_c7` ("Llama 4
        # released April 5 2025", sourced) was CONFIRMED while `w1_c9`, the same
        # fact from another worker with the link lost, was DROPPED in the same
        # pass. The answer kept the fact only because the linked copy existed.
        # ▶ `[sources: none]` is deliberately the same wording the rendered
        # artifacts use, so the grep vocabulary does not fork.
        src = f" [sources: {', '.join(c.source_ids)}]" if c.source_ids else " [sources: none]"
        lines.append(f"- {c.id} (risk={c.risk}): {c.text}{src}")
    if sources:
        lines.append("\nSOURCES:")
        for s in sources:
            lines.append(f"- {s.id} ({s.source_type}): {s.title} — {s.url}")
    return "\n".join(lines)


# Claims per structuring call. A single call over a whole 75–95-claim ancient-bio
# ledger reliably collapsed to a near-empty `checks` array (2026-07-08 eval:
# euclid/pythagoras/archimedes returned zero verdicts, so the fact-checker's
# CORRECT/DROP judgments were lost and only the deterministic hedge path
# survived). Batching keeps each call small enough that the model fills every
# verdict, and a collapse in one batch can't zero the others.
_FACTCHECK_STRUCTURE_BATCH = 15


async def _structure_factcheck_batch(
    ollama: OllamaClient,
    health: HealthTracker,
    gate: FairLocalGate,
    cfg: Config,
    *,
    model: str,
    location: str,
    claims: list[Claim],
    sources: list[Source],
    fc_notes: str,
    timeout_s: float,
    user_id: str | None,
) -> FactCheckResult | None:
    """Structure one batch of claims into a FactCheckResult. Second mechanical
    pass (no tools), pinned to the FactCheckResult schema. Fail-soft: any error
    returns None so the chunked caller can keep the batches that succeeded."""
    if not claims:
        return None
    # ⚠️ Stamp every failure line with the claim-id span. The caller's summary can
    # say a batch FAILED but not why, and these two lines say why but not which —
    # so localising `[w1_c34..w1_c48 FAILED]` on run `173826` meant correlating by
    # timestamp across three log lines. One grep should be enough.
    span = f"{claims[0].id}..{claims[-1].id}"
    block = (
        f"{_render_claims_for_factcheck(claims, sources)}\n\n"
        f"FACT-CHECKER NOTES:\n{fc_notes.strip()}\n\n"
        "Return the per-claim verdict list as JSON."
    )
    msgs = [
        {"role": "system", "content": prompt_from_config(cfg, "factcheck_structure", FACTCHECK_STRUCTURE_SYSTEM)},
        {"role": "user", "content": block},
    ]
    # See `_structure_one_draft` — same role, same reason, resolved off the gate.
    think = await think_for(ollama, cfg, role="ledger_structure", model=model)
    try:
        async with gate.acquire(model, location=location, user_id=user_id):
            resp = await ollama.chat(
                model=model,
                messages=msgs,
                options={"temperature": 0.0},
                timeout_s=timeout_s,
                format=inlined_schema(FactCheckResult),
                think=think,
            )
        health.record_success(model)
    except OllamaError as e:
        health.record_failure(model, str(e))
        log.warning(
            "research: factcheck batch %s for %s FAILED (transport): %s", span, model, e
        )
        return None
    raw = (resp.get("message", {}) or {}).get("content", "") or ""
    result = parse_factcheck_result(raw)
    if result is None:
        log.info(
            "research: factcheck batch %s FAILED (unusable JSON) "
            "len=%d head=%r tail=%r %s",
            span, len(raw), raw[:200], raw[-120:], _empty_content_diag(resp),
        )
    return result


async def _structure_factcheck(
    ollama: OllamaClient,
    health: HealthTracker,
    gate: FairLocalGate,
    cfg: Config,
    *,
    model: str,
    location: str,
    ledger: ResearchResult,
    fc_notes: str,
    timeout_s: float,
    user_id: str | None,
) -> FactCheckResult | None:
    """Convert the fact-checker's prose notes into a FactCheckResult keyed to
    the claim ledger, structuring in `_FACTCHECK_STRUCTURE_BATCH`-claim chunks
    and merging the results (see the batch-size comment). Every batch sees the
    full source set. Fail-soft: returns None only if EVERY batch failed — a
    partial merge still reaches the writer. Order-preserving; `fatal_errors`
    concatenate across batches. Runs after the fact-checker's ReAct loop."""
    if not ledger.claims:
        return None
    batches = [
        ledger.claims[i:i + _FACTCHECK_STRUCTURE_BATCH]
        for i in range(0, len(ledger.claims), _FACTCHECK_STRUCTURE_BATCH)
    ]
    coros = [
        _structure_factcheck_batch(
            ollama, health, gate, cfg,
            model=model, location=location,
            claims=batch, sources=ledger.sources, fc_notes=fc_notes,
            timeout_s=timeout_s, user_id=user_id,
        )
        for batch in batches
    ]
    results = await asyncio.gather(*coros)
    # ⚠️ Log the PER-BATCH outcome, not just the merged total. Batching was added
    # on 2026-07-08 so one collapsed call could not zero the others — and it
    # worked, but it also hid how often a call collapses. Run `171922` reads as
    # "30 checks" on one case and "0 checks" on the other; the batch boundaries
    # say it was really 2 of 5 batches answering and 0 of 6. A batch that FAILED
    # already logged its reason (OllamaError, or unusable JSON); a batch that
    # parsed cleanly and returned an empty `checks` array logged NOTHING, which is
    # the case that needs naming. Include the claim-id span so a verdict list in
    # an answers file maps straight onto the batch that produced it.
    spans: list[str] = []
    for batch, r in zip(batches, results, strict=True):
        span = f"{batch[0].id}..{batch[-1].id}"
        if r is None:
            spans.append(f"[{span} FAILED]")
        elif not r.checks:
            spans.append(f"[{span} EMPTY fatal={len(r.fatal_errors)}]")
        else:
            spans.append(f"[{span} ok:{len(r.checks)}/{len(batch)}]")
    n_answered = sum(1 for r in results if r is not None and r.checks)
    log.info(
        "research: factcheck batches — %d/%d answered %s",
        n_answered, len(batches), " ".join(spans),
    )
    if all(r is None for r in results):
        return None
    merged = FactCheckResult()
    for r in results:
        if r is None:
            continue
        merged.checks.extend(r.checks)
        merged.fatal_errors.extend(r.fatal_errors)
    return merged


def _factcheck_result_to_corrections(fc: FactCheckResult, ledger: ResearchResult) -> str:
    """Render structured per-claim verdicts into the prose corrections string the
    writer already applies — so the ledger's verdicts reach the writer through the
    same channel the prose fact-checker used (no separate writer path). Lines mirror
    the prose fact-checker's vocabulary so `_has_corrections` and the writer prompt
    work unchanged:
      - unsupported  → DROP (writer omits)
      - conflicting  → UNVERIFIED (writer hedges)
      - needs_hedge  → CORRECT to corrected_text, or UNVERIFIED if none
      - supported    → CONFIRMED, but ONLY if `hedge_policy` would also state the
                       claim plainly (no action either way; kept for transparency)
    `irrelevant` claims are skipped. Returns _NO_CORRECTIONS when nothing
    actionable came back.

    ⚠️ **`supported` is not on its own enough to print CONFIRMED.** This block and
    `_render_dispositions_block` are two renderings of the same verdicts, and a
    claim that appears in both as `CONFIRMED` and `HEDGE` tells the writer two
    opposite things. Deferring to `hedge_policy` — the one place the precedence
    lives — makes that contradiction structurally impossible rather than merely
    unlikely. Run `132152` still produced three of them after the rule-3 fix, all
    via the paths a verdict deliberately does NOT override: a claim the
    researcher itself flagged `needs_hedge` ("from stored memory, not re-verified"
    — and the fact-checker called it supported anyway), and claims whose only
    grounding is a blog or nothing at all. In every one the HEDGE was right and
    the CONFIRMED was the wrong label.
    """
    by_id = {c.id: c for c in ledger.claims}
    lines: list[str] = []
    for chk in fc.checks:
        claim = by_id.get(chk.claim_id)
        claim_text = claim.text if claim is not None else chk.claim_id
        if chk.verdict == "unsupported":
            lines.append(f"DROP: {claim_text} — unsupported by sources ({chk.notes})".rstrip())
        elif chk.verdict == "conflicting":
            lines.append(f"UNVERIFIED: {claim_text} — sources conflict; HEDGE it ({chk.notes})".rstrip())
        elif chk.verdict == "needs_hedge":
            if chk.corrected_text:
                lines.append(f"CORRECT: use \"{chk.corrected_text}\" for: {claim_text}")
            else:
                lines.append(f"UNVERIFIED: {claim_text} — HEDGE it ({chk.notes})".rstrip())
        elif chk.verdict == "supported":
            # Only when the disposition side agrees the claim can stand plainly.
            # An unresolvable claim id (`claim is None`) has no grounding to check,
            # so it gets no CONFIRMED either.
            if claim is not None and hedge_policy(
                claim, _source_types_for_claim(claim, ledger), "supported"
            ) == "state_plainly":
                lines.append(f"CONFIRMED: {claim_text}")
        # irrelevant → skip
    if fc.fatal_errors:
        for fe in fc.fatal_errors:
            lines.append(f"UNVERIFIED: contradiction — {fe}; HEDGE the affected claims")
    body = "\n".join(lines).strip()
    # Actionable only if there's a DROP/CORRECT/UNVERIFIED (CONFIRMED-only is no-op).
    if not body or not any(k in body for k in ("DROP:", "CORRECT:", "UNVERIFIED:")):
        return _NO_CORRECTIONS
    return body


# A corrections payload that carries no real corrections — used to detect when
# the fact-check stage found nothing to fix (or could not run) so the writer
# block can omit the block entirely.
_NO_CORRECTIONS = "NO CORRECTIONS"

# Cap the user-facing Sources list — a research answer that drew on a dozen
# pages doesn't need to dump all of them.
#
# Which ones survive the cap is decided by AUTHORITY (`_source_rank`), not by how
# many claims cite them. That is deliberate but worth stating, because it is not
# what you'd guess: in run `113119` the single most-cited source on
# `current-rust-async` (corrode.dev, backing 13 claims) did not make the list,
# crowded out by `official` sources backing one claim each. Ranking by citation
# count instead would reopen the hole authority ranking was added to close — a
# heavily-cited scribd/facebook URL would win a slot.
_MAX_SOURCES_RENDERED = 8


# Source-type authority tiers for ranking the user-facing Sources list. When more
# sources survive than the cap, we keep the most authoritative — so a Wikipedia /
# Stanford / arXiv link isn't crowded out by a facebook-groups or scribd URL that
# SearXNG happened to surface (the +36 eval's "weak domains in Sources" finding).
# Mirrors the hedge_policy authoritative set. Ties keep ledger order (stable sort).
_SOURCE_RANK: dict[str, int] = {
    "official": 3,
    "primary_paper": 3,
    "scholarly": 3,
    "reference": 3,
    "news": 2,
    "company_claim": 1,
    "blog": 1,
    "unknown": 0,
}


def _source_rank(source_type: str) -> int:
    """Authority tier for sorting the Sources list (higher = preferred). Unknown
    or off-enum types sort to the bottom."""
    return _SOURCE_RANK.get(source_type, 0)


# A URL we're willing to show the user: http(s) with a host. Models emit bare
# titles, fragments, "", and the literal string "null" for sources they could
# not link — those get a backfilled id but no usable URL, and we don't list
# them. Shared with `_demote_urlless_authority`, which uses the same predicate
# to decide whether a source can confer authority; see `usable_url`.
_usable_url = usable_url


def _surviving_source_ids(ledger: ResearchResult, fc: FactCheckResult | None) -> set[str]:
    """Source ids that back at least one claim the fact-checker did NOT drop.

    A claim is "dropped" iff the fact-check verdict is `unsupported`. With no
    fact-check result every claim survives. A source backs a claim through either
    direction of the link (`claim.source_ids` or `source.supports`) since models
    populate one or the other inconsistently.

    Only ids that actually exist in `ledger.sources` count: models also emit
    unresolvable refs (titles, fragments — see `_repair_source_links` for the
    repairable shape), and keeping those would make the result non-empty-but-
    useless, silently defeating the caller's empty-linkage fallback."""
    dropped = {
        chk.claim_id for chk in (fc.checks if fc else [])
        if chk.verdict == "unsupported"
    }
    surviving_claims = {c.id for c in ledger.claims if c.id not in dropped}
    real_ids = {s.id for s in ledger.sources}
    keep: set[str] = set()
    for c in ledger.claims:
        if c.id in surviving_claims:
            keep.update(sid for sid in c.source_ids if sid in real_ids)
    for s in ledger.sources:
        if any(cid in surviving_claims for cid in s.supports):
            keep.add(s.id)
    return keep


def _render_sources_block(ledger: ResearchResult | None, fc: FactCheckResult | None) -> str:
    """The user-facing `## Sources` markdown, or "" to render nothing.

    Deterministic — built by us from the ledger, NOT asked of the writer. The
    +21 lesson: making the model emit citations degrades prose; the structure is
    internal, and we render the clean list ourselves after the prose is written.

    Returns "" (omit the block) when there's no ledger, or no surviving source
    has a usable URL — an ungrounded/creative answer must not sprout an empty
    Sources header. Sources are ranked by authority (see `_source_rank`), deduped
    by URL, and capped — so the most authoritative ones win the limited slots.
    """
    if ledger is None or not ledger.sources:
        return ""
    keep = _surviving_source_ids(ledger, fc)
    # Fall back to every source when the linkage yields nothing *renderable* —
    # better to show what was consulted than nothing. Two cases collapse to the
    # same fallback: (1) linkage is empty across the board (models didn't fill
    # source_ids/supports), and (2) linkage is non-empty but NO kept source has a
    # usable URL. Case 2 bit `tech-transformer-attention` (2026-07-15 trace run):
    # a claim linked the one URL-less "Search result" source, so `keep` was
    # non-empty and the fallback DIDN'T fire — even though the ledger also held
    # real arXiv/Wikipedia URLs that simply weren't linked to a surviving claim.
    # Result: `sources:0` on an answer that clearly had citable sources. Gating on
    # "no kept source is renderable" rescues those unlinked-but-usable URLs.
    keep_has_usable_url = any(
        s.id in keep and _usable_url(s.url) for s in ledger.sources
    )
    use_all = not keep or not keep_has_usable_url
    candidates = [s for s in ledger.sources if use_all or s.id in keep]
    # Most-authoritative first so the cap keeps the best sources, not whichever
    # the panel happened to list first. Stable sort → same-tier sources retain
    # ledger order; dedup below then keeps the higher-ranked of a shared URL.
    candidates.sort(key=lambda s: _source_rank(s.source_type), reverse=True)
    seen: set[str] = set()
    rendered: list[str] = []
    for s in candidates:
        if not _usable_url(s.url):
            continue
        key = s.url.strip().rstrip("/").lower()
        if key in seen:
            continue
        seen.add(key)
        title = s.title.strip() or s.url.strip()
        rendered.append(f"- [{title}]({s.url.strip()})")
        if len(rendered) >= _MAX_SOURCES_RENDERED:
            break
    if not rendered:
        return ""
    return "\n\n## Sources\n" + "\n".join(rendered) + "\n"


# How each disposition reads as one line of writer guidance. The writer prompt
# learns to apply these; the mapping is deterministic so the wording is stable.
_DISPOSITION_LABEL: dict[str, str] = {
    "state_plainly": "STATE PLAINLY",
    "attribute_to_company": "ATTRIBUTE TO SOURCE",
    "hedge": "HEDGE",
    "hedge_or_cite_strongly": "HEDGE (unless a strong source backs it)",
}


def _source_types_for_claim(claim: Claim, ledger: ResearchResult) -> set[SourceType]:
    """The source types backing `claim`, via either link direction.

    Models populate `claim.source_ids` or `source.supports` inconsistently, so we
    gather both — same dual-direction logic as `_surviving_source_ids`."""
    backing = {sid for sid in claim.source_ids}
    types: set[SourceType] = set()
    for s in ledger.sources:
        if s.id in backing or claim.id in s.supports:
            types.add(s.source_type)
    return types


def _render_dispositions_block(
    ledger: ResearchResult | None, fc: FactCheckResult | None
) -> str:
    """Per-claim hedging guidance for the writer, or "" to render nothing.

    Renders ONLY the action-bearing dispositions — `attribute_to_company`,
    `hedge`, `hedge_or_cite_strongly` — plus a single framing line that says
    everything else may be stated plainly. `state_plainly` claims are NOT
    enumerated: a dense 3-worker ledger produces dozens of claims, and listing a
    "STATE PLAINLY: <full sentence>" line for each one buried the few that
    actually constrain the writer and nudged it to restate the whole ledger
    verbatim (the bloated, near-duplicate Pythagoras answer). The one
    "state everything else plainly" line preserves the anti-over-hedge intent —
    plain IS the default — without the wall of redundant lines.

    Returns "" (omit the block) when there's no ledger, no surviving claim, no
    ACTION-bearing line (everything is `state_plainly` → the writer's default is
    already plain, nothing to instruct), OR when EVERY surviving claim is `hedge`
    (pure blanket caution — the over-hedge trap that turned a plain "explain
    recursion" into mush). A MIX — some plain, a few hedges/attributions — DOES
    render: that selective handling against a plain-by-default backdrop is exactly
    the point of the stage.

    When NO ledger source has a usable URL, "cite strongly" is an empty option,
    so `hedge_or_cite_strongly` degenerates to plain hedging and counts toward
    the all-hedge suppression — otherwise a search-starved run renders a wall
    of blanket-caution lines through that dodge (observed 2026-07-06: 44 HEDGE
    lines on `current-rust-async`, soaking the answer in "reportedly").

    Rendered lines are deduped by normalized claim text: three workers each
    contribute a near-identical claim ("Euclid flourished c. 300 BCE"), and a
    repeated instruction is pure wall-padding. First occurrence wins (its
    disposition included). Dedup affects the RENDERED lines only — the
    all-plain/all-hedge suppression counters still see every claim, so
    suppression semantics don't shift with worker overlap."""
    if ledger is None or not ledger.claims:
        return ""
    dropped = {
        chk.claim_id for chk in (fc.checks if fc else [])
        if chk.verdict == "unsupported"
    }
    # ⚠️ The verdicts have to reach `hedge_policy`, not just the drop set. The
    # corrections block renders `supported` as `CONFIRMED: <claim>`; if this block
    # independently renders `HEDGE` for the same sentence, the writer gets two
    # contradictory instructions and picks caution. See `hedge_policy` rule 3.
    verdicts = {chk.claim_id: chk.verdict for chk in (fc.checks if fc else [])}
    citable = any(_usable_url(s.url) for s in ledger.sources)
    lines: list[str] = []
    seen_texts: set[str] = set()
    n_surviving = 0
    n_hedge = 0
    for c in ledger.claims:
        if c.id in dropped or not (c.text or "").strip():
            continue
        n_surviving += 1
        disposition = hedge_policy(
            c, _source_types_for_claim(c, ledger), verdicts.get(c.id)
        )
        if disposition == "state_plainly":
            continue  # plain is the default; the framing line covers these
        if disposition == "hedge" or (
            disposition == "hedge_or_cite_strongly" and not citable
        ):
            n_hedge += 1
        norm = re.sub(r"[\W_]+", " ", c.text).casefold().strip()
        if norm in seen_texts:
            continue
        seen_texts.add(norm)
        lines.append(f"- {_DISPOSITION_LABEL[disposition]}: {c.text.strip()}")
    # No action lines → all-plain, nothing to instruct. Every claim a plain `hedge`
    # → blanket caution (the over-hedge trap). Both: the writer's defaults cover it.
    if not lines or n_hedge == n_surviving:
        return ""
    return (
        "State every claim plainly EXCEPT these, which need specific handling:\n"
        + "\n".join(lines)
    )


def _has_corrections(corrections: str) -> bool:
    """True when the fact-checker returned actionable corrections."""
    c = (corrections or "").strip()
    if not c:
        return False
    # The prompt's explicit "nothing to fix" sentinel, plus the case where every
    # line merely CONFIRMED a claim (no actionable verdict → nothing to apply).
    # DROP: comes from the Stage-2 claim-ledger checker (unsupported claim).
    if c == _NO_CORRECTIONS:
        return False
    return ("CORRECT:" in c) or ("UNVERIFIED:" in c) or ("DROP:" in c)


def _write_user_block(
    user_text: str, findings: str, critique: str, corrections: str = "",
    dispositions: str = "",
) -> str:
    parts = [f"ORIGINAL REQUEST:\n{user_text.strip()}\n"]
    if findings:
        parts.append(f"VERIFIED FINDINGS:\n{findings}\n")
    else:
        parts.append(
            "VERIFIED FINDINGS:\n[No grounding could be retrieved — the "
            "research stage produced no usable findings.]\n"
        )
    if critique:
        parts.append(f"VERIFIER FLAGS (apply these):\n{critique}\n")
    if _has_corrections(corrections):
        parts.append(f"FACT-CHECK CORRECTIONS (apply these):\n{corrections}\n")
    if dispositions.strip():
        parts.append(f"CLAIM DISPOSITIONS (apply these):\n{dispositions}\n")
    parts.append("Write the final answer for the user now.")
    return "\n".join(parts)


def _react_budget(cfg: Config, key: str, *, default_rounds: int) -> dict[str, int]:
    """Read `agentic.react.<key>`, falling back to the base `react` defaults."""
    react = (cfg.raw.get("agentic", {}) or {}).get("react", {}) or {}
    rw = react.get(key, {}) or {}
    return {
        "max_rounds": int(rw.get("max_rounds", react.get("max_rounds", default_rounds))),
        "compress_after": int(rw.get("compress_after_round", react.get("compress_after_round", 3))),
        "max_tool_chars": int(rw.get("max_tool_result_chars", react.get("max_tool_result_chars", 6000))),
        "compress_keep_last": int(rw.get("compress_keep_last", react.get("compress_keep_last", 1))),
        "dispatch_timeout_s": int(rw.get("dispatch_timeout_s", react.get("dispatch_timeout_s", 30))),
        # Per-worker cap on dispatched web_search calls (0 = unlimited).
        # Real provider quota (Brave) is spent per call and multiplied by
        # panel width, so the budget is enforced per worker in run_react.
        "max_web_searches": int(rw.get("max_web_searches", react.get("max_web_searches", 0))),
    }


def _research_react_budget(cfg: Config) -> dict[str, int]:
    """Stage-1 researcher ReAct budget (`agentic.react.research_worker`)."""
    return _react_budget(cfg, "research_worker", default_rounds=5)


def _factcheck_react_budget(cfg: Config) -> dict[str, int]:
    """Stage-3 fact-checker ReAct budget (`agentic.react.factcheck_worker`)."""
    return _react_budget(cfg, "factcheck_worker", default_rounds=3)


async def run_research_pipeline_streaming(
    cfg: Config,
    ollama: OllamaClient,
    registry: ModelRegistry,
    health: HealthTracker,
    gate: FairLocalGate,
    *,
    task: TaskType,
    messages: list[dict[str, Any]],
    options: dict[str, Any],
    timeout_s: float,
    max_researchers_cloud: int,
    tools: ToolRegistry | None = None,
    tool_capable_models: set[str] | None = None,
    user_id: str | None = None,
    tool_observer: RunEventToolObserver | None = None,
    response_format: dict[str, Any] | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Run the staged research pipeline, yielding stage events.

    Event shapes (in order):
      {"type": "researcher_done", "model": str, "ok": bool, "elapsed_s": float}
          One per researcher as Stage 1 completes (completion order).
      {"type": "findings_ready", "grounded": bool}
          Stage 1 merged; `grounded` False means no usable findings.
      {"type": "verify_done", "ok": bool}
          Stage 2 finished (skipped → not emitted when no grounding).
      {"type": "factcheck_done", "ok": bool}
          Stage 3 finished; `ok` True means actionable corrections were found.
          Emitted only when grounded (skipped → not emitted), and the stage
          itself only runs when a `factchecker` (or its `fallback_factcheck`)
          is configured, healthy and tool-capable.
      {"type": "write_delta", "text": str}
          A chunk of the Writer's answer (streamed live).
      {"type": "done", "content": str, "writer_model": str, "drafts": list,
       "findings": str, "critique": str, "corrections": str,
       "ledger": dict | None, "factcheck": dict | None, "dispositions": str,
       "error": str, "prompt_eval_count": int, "eval_count": int}
          Always emitted last. `error` is "" on success, or "no_writer" /
          "write_failed" when no answer was produced, or "write_truncated" when
          the active writer failed after sending part of the answer.
          `ledger`/`factcheck` are the structured intermediates as plain
          dicts (`.model_dump()`), None when the stage didn't run/parse;
          `dispositions` is the hedge-guidance block exactly as handed to
          the writer ("" when the flag is off or the block was suppressed).
          Carried so the route can render the opt-in research trace.

    Never raises — each stage degrades. The Write stage always runs (even
    with no findings) so the user gets a flagged answer rather than nothing.
    """
    pool = _research_pool(cfg, task)
    budget = _research_react_budget(cfg)
    capable = tool_capable_models or set()
    user_text = last_user_text(messages)

    # ── Stage 1: research fan-out ──────────────────────────────────────
    researchers = select_researchers(
        cfg, registry, health, task=task, max_researchers_cloud=max_researchers_cloud,
    )
    drafts: list[WorkerDraft] = []
    if researchers:
        researcher_msgs = _with_role_system(messages, prompt_from_config(cfg, "researcher", RESEARCHER_SYSTEM))
        for name, _loc in researchers:
            dispatch_total.labels(model=name, task_type=str(task), path="research").inc()
        coros = [
            _run_one_worker(
                ollama, health, gate,
                model=name, location=loc,
                messages=researcher_msgs,
                options=options,
                timeout_s=timeout_s,
                tools=tools,
                tool_capable=(name in capable),
                react_max_rounds=budget["max_rounds"],
                react_compress_after=budget["compress_after"],
                react_max_tool_chars=budget["max_tool_chars"],
                react_dispatch_timeout_s=float(budget["dispatch_timeout_s"]),
                react_compress_keep_last=budget["compress_keep_last"],
                react_max_web_searches=budget["max_web_searches"],
                user_id=user_id,
                cfg=cfg,
                tool_observer=tool_observer,
            )
            for name, loc in researchers
        ]
        tasks = [
            asyncio.create_task(coro, name=f"researcher:{name}")
            for (name, _location), coro in zip(researchers, coros, strict=True)
        ]
        try:
            for completed in asyncio.as_completed(tasks):
                draft = await completed
                ok = bool((draft.get("content") or "").strip())
                drafts.append(draft)
                yield {
                    "type": "researcher_done",
                    "model": draft.get("model", "?"),
                    "ok": ok,
                    "elapsed_s": float(draft.get("elapsed_s", 0.0) or 0.0),
                }
        finally:
            await cancel_and_drain(tasks)
    else:
        log.warning("research: no healthy researchers for task %s", task)

    # Surface worker drops. A researcher that returns empty content (an
    # OllamaError, a timeout, or a genuinely empty reply) contributes nothing
    # to grounding and is silently filtered out of the ledger downstream. When
    # that thins a 3-worker fan-out to 1, the answer loses sources without any
    # error — the bio-archimedes case (2026-06-30) lost 2/3 workers this way and
    # produced a sourceless answer. Log it loudly so the next drop is a one-line
    # find, not a forensic reconstruction.
    n_ok = sum(1 for d in drafts if (d.get("content") or "").strip())
    if researchers and n_ok < len(drafts):
        dropped = [
            f"{d.get('model', '?')} (err={d.get('error') or 'empty'}, {d.get('elapsed_s', 0)}s)"
            for d in drafts if not (d.get("content") or "").strip()
        ]
        log.warning(
            "research: %d/%d researchers produced content; dropped: %s",
            n_ok, len(drafts), ", ".join(dropped),
        )

    findings = _format_findings(drafts)
    grounded = bool(findings)

    # ── Stage 1 (cont.): structure the findings into a claim/source ledger ──
    # Opt-in (agentic.research_ledger.enabled). A second mechanical pass per
    # worker converts prose → ResearchResult; fail-soft, and the prose `findings`
    # is unchanged either way (the ledger is carried alongside it). The ledger is
    # then consumed downstream: the fact-check stage turns it into per-claim
    # verdicts, and the write stage uses it to render the Sources list and the
    # hedge dispositions. If structuring fails, those stages fall back to the
    # prose path.
    ledger: ResearchResult | None = None
    if grounded and _ledger_enabled(cfg):
        structure_coros = [
            _structure_one_draft(
                ollama, health, gate, cfg,
                model=d.get("model", "?"),
                location=registry.location_of(d.get("model", "")),
                prose=(d.get("content") or ""),
                retrieved=list(d.get("retrieved") or []),
                timeout_s=timeout_s,
                user_id=user_id,
                worker_idx=i,
            )
            for i, d in enumerate(drafts)
            if (d.get("content") or "").strip()
        ]
        try:
            structured = await asyncio.gather(*structure_coros)
            usable = [s for s in structured if s is not None]
            if usable:
                ledger = _merge_ledgers(usable)
                log.info(
                    "research: ledger built — %d claims, %d sources from %d/%d workers",
                    len(ledger.claims), len(ledger.sources), len(usable), len(structure_coros),
                )
        except Exception:
            # Structuring is additive and optional — never break the answer.
            log.exception("research: ledger structuring errored; continuing prose-only")
            ledger = None

    yield {"type": "findings_ready", "grounded": grounded}

    # ── Stage 2: verify (skipped when no grounding) ────────────────────
    critique = ""
    if grounded:
        verifier = pool.get("verifier")
        if verifier and health.is_healthy(verifier):
            dispatch_total.labels(model=verifier, task_type=str(task), path="research_verify").inc()
            v_msgs = [
                {"role": "system", "content": prompt_from_config(cfg, "verifier", VERIFIER_SYSTEM)},
                {"role": "user", "content": _verify_user_block(user_text, findings)},
            ]
            critique = await _single_chat_stage(
                ollama, health, gate,
                model=verifier, location=registry.location_of(verifier),
                messages=v_msgs, timeout_s=timeout_s, user_id=user_id, cfg=cfg,
            )
        yield {"type": "verify_done", "ok": bool(critique)}

    # ── Stage 3: fact-check (optional; skipped when no grounding, no
    # factchecker configured, or no tools) ─────────────────────────────
    # The fact-checker is a tool-using ReAct loop: it web_search-confirms the
    # high-risk/dated claims and returns a corrections block the writer applies.
    # Bounded + fail-soft like every stage — any problem returns "" and the
    # pipeline proceeds exactly as the verify→write flow did before.
    corrections = ""
    fc_result: FactCheckResult | None = None  # structured verdicts, for Stage-3 Sources
    # ⚠️ The primary and its fallback, tried in order. The fallback exists
    # because of ROLE-DOUBLING: the `factchecker` is also a `researcher` in
    # every shipped pool, so one transient upstream 503 during Stage 1 puts the
    # model into `HealthTracker` cooldown and this gate then deleted the ENTIRE
    # stage. Measured 2026-08-18: a single "temporarily overloaded" on
    # `deepseek-v4-pro:cloud` cost one case its verdicts with NO failure logged
    # anywhere, because the gate skips before any batch dispatches and so
    # neither fact-check failure path is reached.
    # ▶ A fallback only helps if it cannot be disqualified by the same event:
    # it must not appear in `researchers` for this pool, and should be a
    # different vendor from the primary.
    fc_candidates = [
        m for m in (pool.get("factchecker"), pool.get("fallback_factcheck")) if m
    ]
    # Both model preconditions now SELECT rather than veto: an unhealthy or
    # non-tool-capable primary falls through instead of cancelling the stage.
    factchecker = next(
        (m for m in fc_candidates if health.is_healthy(m) and m in capable), None
    )
    fc_can_run = bool(grounded and factchecker and tools is not None and tools.by_name)
    # Log the decision either way — when the stage silently skips, this is the
    # only way to see WHICH precondition failed (config vs health vs tools).
    if not fc_can_run:
        log.info(
            "research: fact-check SKIPPED — grounded=%s candidates=%s healthy=%s "
            "tool_capable=%s tools=%s",
            grounded, fc_candidates,
            [health.is_healthy(m) for m in fc_candidates],
            [m in capable for m in fc_candidates],
            bool(tools and tools.by_name),
        )
    elif factchecker != fc_candidates[0]:
        # The only record that the fallback fired: the rendered answer looks
        # identical either way, so without this line the primary could be
        # failing every single turn and nothing would say so. WARNING, not
        # INFO — a degraded stage that still produces verdicts is exactly the
        # kind of thing that stays broken for weeks.
        log.warning(
            "research: fact-check FELL BACK to %s — primary %s healthy=%s tool_capable=%s",
            factchecker, fc_candidates[0],
            health.is_healthy(fc_candidates[0]), fc_candidates[0] in capable,
        )
    else:
        log.info("research: fact-check stage running with %s", factchecker)
    if fc_can_run:
        fc_budget = _factcheck_react_budget(cfg)
        dispatch_total.labels(model=factchecker, task_type=str(task), path="research_factcheck").inc()
        fc_msgs = [
            {"role": "system", "content": prompt_from_config(cfg, "factchecker", FACTCHECK_SYSTEM)},
            {"role": "user", "content": _factcheck_user_block(user_text, findings, critique)},
        ]
        try:
            think = await think_for(ollama, cfg, role="deep_worker", model=factchecker)
            fc: ReactResult = await run_react(
                ollama, health, tools,  # type: ignore[arg-type]
                model=factchecker,
                messages=fc_msgs,
                think=think,
                options=options,
                timeout_s=timeout_s,
                max_rounds=fc_budget["max_rounds"],
                compress_after_round=fc_budget["compress_after"],
                max_tool_result_chars=fc_budget["max_tool_chars"],
                tool_dispatch_timeout_s=float(fc_budget["dispatch_timeout_s"]),
                compress_keep_last=fc_budget["compress_keep_last"],
                max_web_searches=fc_budget["max_web_searches"],
                user_id=user_id,
                gate=gate,  # release the GPU during evidence-tool dispatch
                location=registry.location_of(factchecker),
                cfg=cfg,
                tool_observer=tool_observer,
            )
            corrections = (fc.content or "").strip()
            # Structure the fact-check against the claim ledger.
            # When a ledger exists, convert the prose notes into per-claim
            # verdicts and render them back into the corrections string the
            # writer already applies. Catches the "unsupported claim" class
            # (a source that doesn't actually back the claim). Fail-soft: on any
            # problem, keep the prose corrections unchanged.
            if ledger is not None and ledger.claims:
                fc_struct = await _structure_factcheck(
                    ollama, health, gate, cfg,
                    model=factchecker, location=registry.location_of(factchecker),
                    ledger=ledger, fc_notes=corrections,
                    timeout_s=timeout_s, user_id=user_id,
                )
                if fc_struct is not None:
                    fc_result = fc_struct  # carried to the Sources renderer below
                    rendered = _factcheck_result_to_corrections(fc_struct, ledger)
                    n_drop = sum(1 for c in fc_struct.checks if c.verdict == "unsupported")
                    n_hedge = sum(1 for c in fc_struct.checks if c.verdict in ("needs_hedge", "conflicting"))
                    # ⚠️ Drops landing on claims OUR OWN structurer left unlinked.
                    # A DROP deletes the claim, and `[sources: none]` describes
                    # our ledger's plumbing rather than the world — so this is
                    # the rate at which we delete for the wrong reason, and it
                    # is the only way to tell whether the prompt rule landed.
                    # Baseline before the fix, run `103331`: 12 of 13. Near zero
                    # is healthy; tracking `n_drop` means the rule is not biting.
                    unlinked = {c.id for c in ledger.claims if not c.source_ids}
                    n_drop_unlinked = sum(
                        1 for c in fc_struct.checks
                        if c.verdict == "unsupported" and c.claim_id in unlinked
                    )
                    log.info(
                        "research: factcheck ledger — %d checks (%d drop [%d unlinked], "
                        "%d hedge), %d fatal",
                        len(fc_struct.checks), n_drop, n_drop_unlinked, n_hedge,
                        len(fc_struct.fatal_errors),
                    )
                    corrections = rendered
        except OllamaError as e:
            health.record_failure(factchecker, str(e))
            log.warning("research: fact-check stage failed: %s", e)
            corrections = ""
        except Exception:
            # The fact-check stage is optional — any unexpected error must
            # degrade to "no corrections", never break the answer.
            log.exception("research: fact-check stage errored; continuing without corrections")
            corrections = ""
    # Only signal the stage when it actually ran — a research request with no
    # factchecker configured (or no tools) skips it silently, so the route
    # doesn't render an empty Fact-checking banner.
    if fc_can_run:
        yield {"type": "factcheck_done", "ok": _has_corrections(corrections)}

    # ── Write stage (always runs) ──────────────────────────────────────
    writer = pool.get("writer")
    fallback = pool.get("fallback_synth")
    candidates = list(dict.fromkeys(m for m in (writer, fallback) if m))
    accumulated = ""
    writer_model = ""
    write_error = "no_writer" if not candidates else "write_failed"
    writer_prompt_tokens = 0
    writer_completion_tokens = 0

    # Stage 4: deterministic per-claim hedging guidance (opt-in, separate flag).
    # Computed from the ledger's surviving claims + their source types — empty
    # (and so omitted from the writer block) when the ledger/flag is off, or when
    # the block would be all-hedge (see _render_dispositions_block).
    dispositions = ""
    if _hedge_policy_enabled(cfg):
        dispositions = _render_dispositions_block(ledger, fc_result)

    w_msgs = [
        {"role": "system", "content": prompt_from_config(cfg, "writer", WRITER_SYSTEM)},
        {
            "role": "user",
            "content": _write_user_block(
                user_text, findings, critique, corrections, dispositions
            ),
        },
    ]
    for model in candidates:
        if not health.is_healthy(model):
            continue
        loc = registry.location_of(model)
        dispatch_total.labels(model=model, task_type=str(task), path="research_write").inc()
        started = False
        try:
            think = (
                await ollama.thinking_flag(model, False)
                if response_format is not None
                else await think_for(ollama, cfg, role="deep_synth", model=model)
            )
            async with gate.acquire(model, location=loc, user_id=user_id):
                stream_kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": w_msgs,
                    "options": {"temperature": 0.3},
                    "timeout_s": timeout_s,
                }
                if think is not None:
                    stream_kwargs["think"] = think
                if response_format is not None:
                    stream_kwargs["format"] = response_format
                async for chunk in ollama.chat_stream(**stream_kwargs):
                    text = (chunk.get("message", {}) or {}).get("content", "") or ""
                    if text:
                        started = True
                        accumulated += text
                        yield {"type": "write_delta", "text": text}
                    if chunk.get("done"):
                        writer_prompt_tokens = int(
                            chunk.get("prompt_eval_count", 0) or 0
                        )
                        writer_completion_tokens = int(
                            chunk.get("eval_count", 0) or 0
                        )
                        break
            health.record_success(model)
            if accumulated.strip():
                writer_model = model
                write_error = ""
                break
        except OllamaError as e:
            health.record_failure(model, str(e))
            log.warning("research: writer %s failed: %s", model, e)
            if started:
                # Partial answer already on the wire — can't fall back.
                write_error = "write_truncated"
                writer_model = model
                break

    # ── Stage 4 (cont.): append the deterministic Sources list ─────────
    # Built by us from the ledger (NOT asked of the writer — that pressure
    # degrades prose). Only on a clean answer, and only when a
    # grounded ledger yields surviving sources with usable URLs; an
    # ungrounded/creative answer renders nothing.
    if (
        response_format is None
        and write_error == ""
        and accumulated.strip()
    ):
        sources_block = _render_sources_block(ledger, fc_result)
        if sources_block:
            accumulated += sources_block
            yield {"type": "write_delta", "text": sources_block}
            log.info(
                "research: Sources block appended (%d entries)",
                sources_block.count("\n- "),
            )

    yield {
        "type": "done",
        "content": accumulated,
        "writer_model": writer_model or "none",
        "drafts": drafts,
        "findings": findings,
        "critique": critique,
        "corrections": corrections,
        "ledger": ledger.model_dump() if ledger is not None else None,
        "factcheck": fc_result.model_dump() if fc_result is not None else None,
        "dispositions": dispositions,
        "error": write_error,
        "prompt_eval_count": writer_prompt_tokens,
        "eval_count": writer_completion_tokens,
    }


async def run_research_pipeline(
    cfg: Config,
    ollama: OllamaClient,
    registry: ModelRegistry,
    health: HealthTracker,
    gate: FairLocalGate,
    *,
    task: TaskType,
    messages: list[dict[str, Any]],
    options: dict[str, Any],
    timeout_s: float,
    max_researchers_cloud: int,
    tools: ToolRegistry | None = None,
    tool_capable_models: set[str] | None = None,
    user_id: str | None = None,
    tool_observer: RunEventToolObserver | None = None,
    response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Non-streaming staged research pipeline. Returns a dict to merge into state.

    Keys: content, writer_model, drafts, research_findings, research_critique,
    research_factcheck, research_ledger, research_factcheck_ledger,
    research_dispositions, error, prompt_eval_count, eval_count. Drains the
    streaming variant so the two paths share one implementation and can't
    drift.
    """
    final: dict[str, Any] = {}
    async for evt in run_research_pipeline_streaming(
        cfg, ollama, registry, health, gate,
        task=task, messages=messages, options=options,
        timeout_s=timeout_s, max_researchers_cloud=max_researchers_cloud,
        tools=tools, tool_capable_models=tool_capable_models, user_id=user_id,
        tool_observer=tool_observer, response_format=response_format,
    ):
        if evt.get("type") == "done":
            final = evt
    return {
        "content": final.get("content", "") or "",
        "writer_model": final.get("writer_model", "none"),
        "drafts": final.get("drafts", []),
        "research_findings": final.get("findings", ""),
        "research_critique": final.get("critique", ""),
        "research_factcheck": final.get("corrections", ""),
        "research_ledger": final.get("ledger"),
        "research_factcheck_ledger": final.get("factcheck"),
        "research_dispositions": final.get("dispositions", ""),
        "error": final.get("error", ""),
        "prompt_eval_count": int(final.get("prompt_eval_count", 0) or 0),
        "eval_count": int(final.get("eval_count", 0) or 0),
    }


__all__ = [
    "cancel_and_drain",
    "pick_panel_timeout",
    "pool_key_for",
    "run_panel",
    "run_panel_streaming",
    "run_research_pipeline",
    "run_research_pipeline_streaming",
    "select_researchers",
    "select_workers",
]
