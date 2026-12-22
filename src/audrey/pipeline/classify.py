"""Classification — decides which task family a prompt belongs to.

Two-stage:
  1. **Keyword pre-filter** — cheap regex match on the last user message.
     Strong signals (e.g. triple-backtick code block, `def foo(`) pick a
     task directly. Weak signals are held in reserve as a router-failure
     fallback — they do not influence the router call itself.
  2. **Router model** — the configured small model produces a JSON verdict.
     If the GPU is busy, the router is unavailable or retries run out,
     use the best keyword signal, or "general" if nothing matched.

**Review override:** "review this code" / "analyze this snippet" → reasoning,
even though the message contains code. Reviewing code is an analytical task,
not a code-generation one.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from audrey.models.ollama import OllamaClient, OllamaError
from audrey.pipeline.fair_gate import FairLocalGate, GateBusyError
from audrey.pipeline.messages import conversation_has_image
from audrey.pipeline.prompts import CLASSIFIER_SYSTEM, prompt_from_config
from audrey.pipeline.state import TaskType
from audrey.processing_policy import ProcessingPolicyError

log = logging.getLogger(__name__)

DEFAULT_ROUTER_MODEL = "qwen3.5:4b"

# ─── Keyword signals ──────────────────────────────────────────────────

_CODE_STRONG = re.compile(
    r"```[a-zA-Z0-9_+-]*\n"                       # fenced code block
    # ⚠️ The python arm must tolerate an `async ` prefix and a base-less
    # `class Foo:`. Until 2026-08-17 it was `^\s*(def|class)\s+\w+\s*\(`,
    # which matched NEITHER — `^\s*` will not cross the `async` keyword, and
    # requiring `(` rejects the commonest class form of all. Unfenced pasted
    # Python therefore produced no strong signal, fell through to
    # `_REASONING_STRONG`, and any prompt saying "explain the…" was routed to
    # the reasoning panel at confidence 0.95 — ahead of the router, which
    # never got to see it. Found when `code-hard-debug-async` drew the
    # reasoning lineup in an eval suite named "code".
    # NOTE the sibling gap left in place: the js arm still requires `=`, so a
    # bare `function foo() {}` or `async function foo()` misses. Unfenced JS
    # has not been observed misrouting; widen it on evidence, not on symmetry.
    r"|^\s*(async\s+)?def\s+\w+\s*\("             # python def / async def
    r"|^\s*class\s+\w+\s*[(:]"                    # python class, bases optional
    r"|^\s*(public|private|protected)\s+\w"       # java/C# modifiers
    r"|^\s*(func|fn)\s+\w+\s*\("                  # go/rust
    r"|^\s*(const|let|var|function)\s+\w+\s*=",   # js
    re.MULTILINE,
)
_CODE_WEAK = re.compile(
    r"\b(bug|stack ?trace|traceback|exception|compile|syntax error|"
    r"python|javascript|typescript|rust|golang|kotlin|dockerfile|npm|pip install|uv add|"
    r"cargo|gradle|make|cmake|"
    r"pytest|unittest|mypy|ruff|eslint)\b",
    re.IGNORECASE,
)
_REASONING_STRONG = re.compile(
    r"\b(analy[sz]e|analysis|review|critique|evaluate|compare|tradeoff|"
    r"why (does|did|would|should)|explain (the|how|why)|prove|justify|reason(?:ing)?|"
    r"pros and cons)\b",
    re.IGNORECASE,
)
_VL_STRONG = re.compile(
    r"\b(image|photo|picture|screenshot|png|jpe?g|this rock|identify .* rock|"
    r"what (type|kind) of|what do you see)\b",
    re.IGNORECASE,
)

# "review this code" / "analyze this snippet" / "look at this function"
_REVIEW_OVERRIDE = re.compile(
    r"\b(review|analy[sz]e|look at|inspect|critique|audit|find (bugs|issues|problems))\b.*?"
    r"\b(code|snippet|function|class|method|script|implementation)\b",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(slots=True, frozen=True)
class KeywordSignal:
    task: TaskType
    strength: str  # "strong" | "weak"
    reason: str


def _tool_mention_signal(text: str, tool_names: set[str]) -> KeywordSignal | None:
    """If the prompt explicitly names a registered tool, classify as `general`.

    A prompt like "use kb_image_search to find …" would otherwise trip
    `_VL_STRONG` on the word "image" and route to a tool-blind vl model.
    Naming a tool is a stronger signal than the surrounding nouns: the
    user wants tool dispatch, so route through the tool-capable fast path.
    """
    if not tool_names:
        return None
    lowered = text.lower()
    for name in tool_names:
        # Word boundary so "memory" alone doesn't trigger "memory_store".
        if re.search(rf"\b{re.escape(name.lower())}\b", lowered):
            return KeywordSignal("general", "strong", f"tool_mention:{name}")
    return None


def keyword_classify(text: str, *, tool_names: set[str] | None = None) -> KeywordSignal | None:
    """Return the strongest keyword signal, or None if nothing matches."""
    # Tool-mention wins over everything else — the user is asking for
    # tool dispatch, which the deep / vl pools can't do in this phase.
    if tool_names:
        sig = _tool_mention_signal(text, tool_names)
        if sig is not None:
            return sig

    # Review-override wins unconditionally — reviewing code is reasoning.
    if _REVIEW_OVERRIDE.search(text):
        return KeywordSignal("reasoning", "strong", "review_override")

    if _VL_STRONG.search(text):
        return KeywordSignal("vl", "strong", "vl_strong")
    if _CODE_STRONG.search(text):
        return KeywordSignal("code", "strong", "code_strong")
    if _REASONING_STRONG.search(text):
        return KeywordSignal("reasoning", "strong", "reasoning_strong")
    if _CODE_WEAK.search(text):
        return KeywordSignal("code", "weak", "code_weak")
    return None


# ─── Router model ─────────────────────────────────────────────────────

# Prompt centralized in pipeline/prompts.py. `_ROUTER_SYSTEM` is kept as
# a local alias so the existing call site reads naturally; the source of
# truth is `prompts.CLASSIFIER_SYSTEM`.
_ROUTER_SYSTEM = CLASSIFIER_SYSTEM

_VALID_TASKS: set[TaskType] = {"code", "reasoning", "general", "vl"}


# Ollama structured-output schema for the router's reply. NOT used by default —
# see `response_format` on `router_classify`.
#
# The `enum` is the load-bearing part: it makes an out-of-vocabulary task
# impossible to emit, where today `_parse_router_output` has to catch one after
# the fact and throw the whole call away.
ROUTER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "task": {"type": "string", "enum": sorted(_VALID_TASKS)},
        "confidence": {"type": "number"},
    },
    "required": ["task", "confidence"],
}


async def router_classify(
    ollama: OllamaClient,
    *,
    router_model: str,
    user_text: str,
    timeout_s: float,
    cfg: Any = None,
    response_format: dict[str, Any] | str | None = None,
    no_thinking: bool = False,
) -> tuple[TaskType | None, float, str]:
    """Ask the router model. Returns (task | None, confidence, raw_body_or_error).

    `cfg` is optional. When supplied, `agentic.prompts.classifier` overrides
    the default system prompt; missing/empty falls back to `_ROUTER_SYSTEM`.

    `response_format` forwards Ollama's structured-output field (pass
    `ROUTER_SCHEMA`). ⚠️ **Defaults to None, so production behaviour is
    unchanged** — this exists so `scripts/probes/router_probe.py` can measure a
    candidate WITH and WITHOUT schema pinning on the same model before anyone
    puts it on the hot path.

    Why it is worth measuring: the router's practical size floor is set by
    "will this model emit clean JSON unprompted", not by "can it classify".
    4-way classification is easy for a 1B model; unprompted JSON is not.
    Pinning the schema moves that floor and widens the candidate pool.

    ⚠️ It is NOT free. `Standing gotchas` records thinking breaking `format=`
    JSON before, and a `format`-pinned structuring call in `deep_panel` has
    returned a 200 OK with zero bytes for what looks like that reason. Measure
    it on the actual candidate; do not assume the schema can only help.

    `no_thinking` asks the model not to reason before answering. ⚠️ Also
    defaults off, and also exists to be MEASURED first: `qwen3.5:4b` probed at a
    **4.8s median** for a 4-way classification on 2026-08-15, which is enormous
    for something on the hot path of every non-skipped turn, and the qwen3.5
    family declares `thinking`. Reasoning about `code` vs `general` is not the
    product here — the label is.

    ⚠️ Never sent raw. `ollama.thinking_flag` returns `None` for a model that
    does not declare `thinking`, and Ollama HARD ERRORS on the field rather than
    ignoring it — a flat `False` would break every turn on such a model.
    """
    system_prompt = prompt_from_config(cfg, "classifier", _ROUTER_SYSTEM)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text[:2000]},  # hard cap; routing is cheap
    ]
    think = await ollama.thinking_flag(router_model, False) if no_thinking else None
    try:
        resp = await ollama.chat(
            model=router_model,
            messages=messages,
            options={"temperature": 0.0},
            timeout_s=timeout_s,
            format=response_format,
            think=think,
        )
    except OllamaError as e:
        return None, 0.0, f"ollama_error:{e}"

    body = (resp.get("message", {}) or {}).get("content", "") or ""
    task, conf = _parse_router_output(body)
    if task is None:
        return None, 0.0, f"parse_error:{body[:200]}"
    return task, conf, body


def _parse_router_output(raw: str) -> tuple[TaskType | None, float]:
    raw = raw.strip()
    # Tolerate fences / surrounding prose — extract the first {...} block.
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None, 0.0
    try:
        obj = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None, 0.0
    task_raw = str(obj.get("task", "")).strip().lower()
    if task_raw not in _VALID_TASKS:
        return None, 0.0
    conf = obj.get("confidence", 0.5)
    try:
        conf = max(0.0, min(1.0, float(conf)))
    except (TypeError, ValueError):
        conf = 0.5
    return task_raw, conf  # type: ignore[return-value]


# ─── Top-level classify() ─────────────────────────────────────────────

def _short_prompt_tokens(user_text: str) -> int:
    """Token count of the routing text, using the same encoder as the
    complexity gate so 'short' means the same thing everywhere.

    Imported lazily to keep `classify` importable without tiktoken in the
    rare environments that stub it out; falls back to a coarse word count.
    """
    try:
        from audrey.pipeline.complexity import count_tokens

        return count_tokens([{"role": "user", "content": user_text}])
    except Exception:  # noqa: BLE001 — encoder optional; coarse fallback is fine for a length gate
        return len(user_text.split())


async def classify(
    ollama: OllamaClient,
    *,
    router_model: str,
    router_timeout_s: float,
    max_router_strikes: int,
    user_text: str,
    tool_names: set[str] | None = None,
    skip_llm_under_tokens: int = 0,
    cfg: Any = None,
    no_thinking: bool = False,
    pin_schema: bool = False,
    gate: FairLocalGate | None = None,
    user_id: str | None = None,
) -> tuple[TaskType, str, float]:
    """Classify with keyword short-circuit + router fallback.

    Returns `(task_type, reason, confidence)`.

    Decision order:
      1. Strong keyword signal → use it immediately.
      2. Short prompt + no strong keyword → skip the router LLM, route by
         the weak-keyword signal if any, else "general". (Gated by
         `skip_llm_under_tokens`; 0 disables.)
      3. On an idle slot, try the router up to `max_router_strikes` times
         within one shared deadline. Skip the router if it would queue.
      4. If router still failed, use weak-keyword signal if any.
      5. Default: "general", confidence 0.25.

    `tool_names`: the set of registered tool names (e.g. {"kb_search",
    "web_search", ...}). When the user prompt explicitly names one,
    we classify as `general` so the tool-capable fast path runs.

    `skip_llm_under_tokens`: when > 0, prompts at or below this token count
    that produced no *strong* keyword signal skip the router model entirely.
    Short plain prompts are almost always `general` (the tool-capable fast
    path), so the LLM round-trip is low-value — and on a busy GPU it's the
    main reason the fast-path Thinking banner used to lag. A weak keyword
    signal (e.g. `code_weak`) is still honored over the `general` default.
    """
    signal = keyword_classify(user_text, tool_names=tool_names)
    if signal is not None and signal.strength == "strong":
        return signal.task, f"keyword:{signal.reason}", 0.95

    # Cheap-route short, keyword-free prompts without paying for the router
    # LLM call. Strong signals already returned above; only weak/none remain.
    if skip_llm_under_tokens > 0 and _short_prompt_tokens(user_text) <= skip_llm_under_tokens:
        if signal is not None:  # weak signal
            return signal.task, f"short_skip_keyword:{signal.reason}", 0.6
        return "general", "short_skip:general", 0.5

    try:
        async with asyncio.timeout(router_timeout_s):
            for attempt in range(1, max_router_strikes + 1):
                # Release between strikes so actual answer generation takes precedence.
                async with (gate.acquire(router_model, location="local", user_id=user_id, wait=False)
                            if gate is not None else nullcontext()):
                    task, conf, info = await router_classify(
                        ollama, router_model=router_model, user_text=user_text,
                        timeout_s=router_timeout_s, cfg=cfg,
                        no_thinking=no_thinking,
                        response_format=ROUTER_SCHEMA if pin_schema else None,
                    )
                if task is not None:
                    return task, f"router:{task}", conf
                log.warning("router classify strike %d/%d: %s", attempt, max_router_strikes, info.partition(":")[0])
    except GateBusyError:
        log.info("classify: GPU busy, using keyword routing")
    except TimeoutError:
        log.warning("classify: router deadline reached, using keyword routing")
    except ProcessingPolicyError as exc:
        # Like optional planning, the protected client redacts transport errors.
        # Keep the same verified panel. Other policy refusals must propagate.
        if exc.code != "private_model_unavailable":
            raise
        log.warning("classify: local router unavailable, using keyword routing")

    if signal is not None:
        return signal.task, f"fallback_keyword:{signal.reason}", 0.6

    return "general", "fallback:general", 0.25


async def classify_with_registry(
    ollama: OllamaClient,
    *,
    user_text: str,
    messages: list[dict[str, Any]],
    router_cfg: dict[str, Any],
    cfg: Any = None,
    registry: Any = None,
    gate: FairLocalGate | None = None,
    user_id: str | None = None,
) -> tuple[TaskType, str, float]:
    """Run `classify(...)` with tool names threaded in and a `vl` sanity check.

    Both the non-streaming graph node and the streaming route need the same
    setup: read `router.*` config, extract `tool_names` from the live tool
    registry, call `classify(...)`. Inlining this in two places once silently
    diverged — the streaming path forgot the `tool_names` argument and lost
    the explicit-tool-mention routing override.

    `messages` is **required, with no default, for that same reason.** It is
    only used for the `vl` check below, so a default of `None` would work
    perfectly at every call site that forgot it — and the forgetting would show
    up as a bad answer on one path months later, which is precisely the bug
    this function was extracted to prevent. There are three call sites; make it
    four and the type checker asks you for this argument.

    `registry` is duck-typed against `ToolRegistry`: only `.names()` is
    used. `None` is fine — that path just produces an empty tool-name set,
    same as the previous inline code.
    """
    tool_names = set(registry.names()) if registry is not None else set()
    task, reason, conf = await classify(
        ollama,
        router_model=router_cfg.get("model", DEFAULT_ROUTER_MODEL),
        router_timeout_s=float(router_cfg.get("timeout_s", 20)),
        max_router_strikes=int(router_cfg.get("max_failures_before_fallback", 2)),
        user_text=user_text,
        tool_names=tool_names,
        skip_llm_under_tokens=int(router_cfg.get("skip_llm_under_tokens", 0)),
        cfg=cfg,
        gate=gate,
        user_id=user_id,
        # Both default TRUE in `config.yaml` but FALSE here, so a caller that
        # forgets to pass `router_cfg` gets the old, slower, always-worked
        # behaviour rather than a silently different one.
        no_thinking=bool(router_cfg.get("no_thinking", False)),
        pin_schema=bool(router_cfg.get("pin_schema", False)),
    )

    # A `vl` verdict with no image anywhere in the conversation is always
    # wrong, and wrong in the worst way available: the vl pool is not in
    # `fast_path.tool_capable_models`, so the chosen model has nothing to look
    # at AND no tools to find anything with. It cannot do better than refusing
    # or inventing.
    #
    # Measured on the box 2026-08-05. "what did they say about retirement in
    # jasonRetirement.mp4" classified `vl` — nothing in `_VL_STRONG` matches
    # that, so it was the router model reading `.mp4` as visual work — and
    # qwen3-vl:32b replied "no transcript, audio, or visual data of this video
    # is provided", trailing a `\boxed{}` from its maths training. The
    # transcript was in the KB the whole time; as `general` it takes one
    # `get_file_text` call.
    #
    # Checked against the WHOLE conversation rather than the latest turn: an
    # image attached earlier is still in the history a vision model receives,
    # so a follow-up like "what colour was it" must stay on `vl`.
    if task == "vl" and not conversation_has_image(messages):
        log.info(
            "classify: demoting vl -> general (was %s) — no image in the "
            "conversation, and the vl pool cannot call tools", reason,
        )
        return "general", f"vl_without_image:{reason}", conf
    return task, reason, conf


__all__ = ["classify", "keyword_classify", "router_classify", "classify_with_registry"]
