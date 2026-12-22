"""Pipeline request handling — non-streaming + streaming, incl. deep banners.

This is the engine room: it runs the compiled graph for non-streaming
requests (`_generate_via_pipeline`) and hand-rolls the streaming path
(`_stream_via_pipeline` + `_stream_deep_with_banners` + the phase/queue
helpers) so progress banners can interleave with SSE frames.

Depends on `responses` (envelope + tool_call conversion) and `schemas`; never
on `passthrough` (the route layer forks to passthrough before reaching here).
The streaming ordering contract (`first_token` precedes every `delta`) is
documented on `synthesize_stream`; preserve it if you refactor.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException

from audrey.metrics import pipeline_seconds, pipeline_total
from audrey.models.health import HealthTracker
from audrey.models.ollama import OllamaClient, OllamaError
from audrey.models.registry import ModelRegistry
from audrey.pipeline.banners import (
    BANNER_DISPATCHING,
    BANNER_FACTCHECKING,
    BANNER_PLANNING,
    BANNER_RESEARCHING,
    BANNER_SEPARATOR,
    BANNER_SYNTHESIZING,
    BANNER_THINKING,
    BANNER_VERIFYING,
    BANNER_WRITING,
    PhaseTicker,
    panel_drafts_block,
    research_trace_block,
    tool_summary_block,
    worker_fail,
    worker_ok,
)
from audrey.pipeline.chat_archive import (
    ChatArchiveQueue,
    StreamCollector,
)
from audrey.pipeline.classify import DEFAULT_ROUTER_MODEL, classify_with_registry
from audrey.pipeline.complexity import (
    count_last_user_tokens,
    count_tokens_by_role,
    has_deep_intent,
    is_complex,
)
from audrey.pipeline.context import datetime_system_message
from audrey.pipeline.deep_panel import (
    pick_panel_timeout,
    pool_key_for,
    run_panel_streaming,
    run_research_pipeline_streaming,
)
from audrey.pipeline.fast_path import (
    FastStreamEventType,
    pick_fast_model,
    resolve_no_thinking_prose,
    stream_fast_path,
)
from audrey.pipeline.memory import (
    MEMORY_STORE_TOOL,
    memory_system_message,
    recall_for_request,
)
from audrey.pipeline.messages import has_image_part, last_user_text
from audrey.pipeline.planner import plan as planner_plan
from audrey.pipeline.prompts import (
    compose_system_messages,
    without_skill_instruction,
)
from audrey.pipeline.run_events import RunEventContext
from audrey.pipeline.run_observations import RunEventToolObserver
from audrey.pipeline.streaming import (
    StreamArchiveTarget,
    StreamQueueWake,
    StreamSignalQueue,
    StreamStageRunner,
    wait_for_stream_activity,
)
from audrey.pipeline.synthesize import synthesize_stream
from audrey.pipeline.vision import describe_enabled, describe_for_text_model
from audrey.processing_policy import ProcessingPolicyError, current_processing_policy
from audrey.routes.openai.responses import _to_openai_response
from audrey.routes.openai.schemas import ChatCompletionRequest
from audrey.routes.openai.streaming import (
    OpenAIStreamSession,
    StreamOutcome,
)
from audrey.skills.models import ResolvedSkill
from audrey.tools.discovery import ToolRegistry

log = logging.getLogger(__name__)


def _skill_provenance(resolved: ResolvedSkill | None) -> dict[str, Any]:
    if resolved is None:
        return {
            "skill_id": "",
            "skill_version": 0,
            "skill_digest": "",
            "skill_reason": "",
        }
    return {
        "skill_id": resolved.spec.id,
        "skill_version": resolved.spec.version,
        "skill_digest": resolved.spec.digest,
        "skill_reason": resolved.reason,
    }


def _event_session_kwargs(context: RunEventContext | None) -> dict[str, Any]:
    if context is None:
        return {}
    return {
        "run_id": context.run_id,
        "conversation_id": context.conversation_id,
        "assistant_message_id": context.assistant_message_id,
        "mode": context.mode,
        "event_sink": context.sink,
        "event_emitter": context.emitter,
    }


async def _run_graph_with_metrics(graph, state: dict[str, Any]) -> dict[str, Any]:
    """Invoke the graph and emit pipeline_seconds + pipeline_total.

    Labels read from the final state (mode/task_type) so the histogram bucket
    matches the path actually taken. On OllamaError we still observe latency
    against the requested virtual model with mode=unknown — the error happened
    before classify could pin a real mode.
    """
    t0 = time.perf_counter()
    try:
        final = await graph.ainvoke(state)
    except OllamaError:
        elapsed = time.perf_counter() - t0
        pipeline_seconds.labels(mode="unknown", task_type="unknown").observe(elapsed)
        pipeline_total.labels(mode="unknown", task_type="unknown", outcome="error").inc()
        raise
    elapsed = time.perf_counter() - t0
    mode = str(final.get("mode") or "unknown")
    task_type = str(final.get("task_type") or "unknown")
    pipeline_seconds.labels(mode=mode, task_type=task_type).observe(elapsed)
    pipeline_total.labels(mode=mode, task_type=task_type, outcome="ok").inc()
    return final


async def _generate_via_pipeline(
    app, payload: ChatCompletionRequest, messages, options,
    *, user_id: str, conversation_id: str, user_turn_text: str,
    skill_instruction: str | None = None,
    resolved_skill: ResolvedSkill | None = None,
    model_tools: ToolRegistry | None = None,
    response_format: dict[str, Any] | None = None,
):
    """Non-streaming path: invoke the compiled LangGraph and format the result."""
    graph = app.state.graph
    inflight = app.state.inflight
    model_tools = model_tools or app.state.tools
    state = {
        "virtual_model": payload.model,
        "skill_instruction": skill_instruction,
        "resolved_skill": resolved_skill,
        "model_tools": model_tools,
        "messages": messages,
        "temperature": payload.temperature,
        "top_p": payload.top_p,
        "max_tokens": payload.max_tokens,
        "response_format": response_format,
        "user_id": user_id,
    }
    async with inflight.slot(user_id):
        try:
            final = await _run_graph_with_metrics(graph, state)
        except OllamaError as e:
            raise HTTPException(status_code=502, detail=f"Ollama error: {e}") from e

    # A previous fast attempt may remain in state after deep escalation.
    # Only the final fast answer inherits that attempt's token-limit stop.
    finish_reason = (
        "length"
        if final.get("mode") == "fast" and final.get("fast_done_reason") == "length"
        else "stop"
    )

    # Commit the compact local outbox row after generation. Remote HTTP,
    # embedding, and Qdrant indexing belong to the lifecycle-owned worker.
    archive_client: ChatArchiveQueue | None = getattr(
        app.state,
        "archive_client",
        None,
    )
    if archive_client is not None:
        await archive_client.archive_turn(
            registry=app.state.tools,
            user_id=user_id,
            conversation_id=conversation_id,
            user_content=user_turn_text,
            assistant_content=str(final.get("content", "") or ""),
            partial=finish_reason == "length",
            virtual_model=payload.model,
            concrete_model=str(final.get("concrete_model", "?")),
            prompt_tokens=int(final.get("prompt_eval_count", 0)),
            completion_tokens=int(final.get("eval_count", 0)),
            **_skill_provenance(resolved_skill),
        )

    extra = ""
    if final.get("mode") == "deep":
        drafts = final.get("drafts") or []
        ok = sum(1 for d in drafts if (d.get("content") or "").strip())
        extra = (
            f" pool={final.get('panel_pool')} workers={len(drafts)} ok={ok}"
            f" reflect={final.get('reflect_reason', '?')}"
            f"/attempts={final.get('reflect_attempts', 0)}"
            f" escalated={bool(final.get('escalated_from_fast'))}"
        )
    else:
        rounds = int(final.get("tool_rounds", 0))
        if rounds:
            calls = final.get("tool_calls_log") or []
            names = ",".join(c.get("name", "?") for c in calls) or "-"
            extra = f" tool_rounds={rounds} tool_calls=[{names}]"
    log.info(
        "chat.completions model=%s task=%s(%s, conf=%.2f) mode=%s -> %s%s finish=%s",
        payload.model,
        final.get("task_type"),
        final.get("classify_reason"),
        final.get("classify_confidence", 0.0),
        final.get("mode"),
        final.get("concrete_model"),
        extra,
        finish_reason,
    )
    content = final.get("content", "") or ""
    # Debug/eval parity with the streaming path: append the debug block when
    # its flag is on. After the archive write above, so chat history never
    # carries either block. Two mode-specific views: deep panel gets the
    # drafts block (workers write competing answers — draft-vs-synth is the
    # comparison); research gets the staged trace (notes → ledger →
    # fact-check → writer guidance), since its drafts are researcher notes,
    # not candidate answers.
    if response_format is None and final.get("mode") == "deep":
        agentic_cfg = app.state.cfg.raw.get("agentic", {}) or {}
        if final.get("panel_pool") == "deep_panel_research":
            if bool(agentic_cfg.get("debug_research_trace", False)):
                content += research_trace_block(
                    drafts=list(final.get("drafts") or []),
                    ledger=final.get("research_ledger"),
                    factcheck=final.get("research_factcheck_ledger"),
                    critique=str(final.get("research_critique") or ""),
                    corrections=str(final.get("research_factcheck") or ""),
                    dispositions=str(final.get("research_dispositions") or ""),
                )
        elif bool(agentic_cfg.get("debug_panel_drafts", False)):
            content += panel_drafts_block(list(final.get("drafts") or []))
    return _to_openai_response(
        virtual=payload.model,
        concrete=final.get("concrete_model", "?"),
        content=content,
        prompt_tokens=int(final.get("prompt_eval_count", 0)),
        completion_tokens=int(final.get("eval_count", 0)),
        finish_reason=finish_reason,
    )



async def _stream_via_pipeline(
    app, payload: ChatCompletionRequest, messages, options,
    *, user_id: str, conversation_id: str, user_turn_text: str,
    event_context: RunEventContext | None = None,
    routing_messages: list[dict[str, Any]] | None = None,
    skill_instruction: str | None = None,
    resolved_skill: ResolvedSkill | None = None,
    model_tools: ToolRegistry | None = None,
    stream_session_factory: Callable[..., Any] = OpenAIStreamSession,
    response_format: dict[str, Any] | None = None,
):
    """Streaming path.

    Routing is fixed by the virtual model:
      audrey_deep / audrey_cloud / audrey_local — always deep (banner stream)
      audrey_fast — always fast (token stream from the picked model)
      audrey_auto — adaptive: deep when prompt is complex, fast otherwise

    Deep requests run through `_stream_deep_with_banners`. Fast
    requests stream a single model token-by-token; if the chosen model is
    tool-capable, the request goes through the graph for a ReAct loop and
    is emitted as one chunk on completion.

    Compatibility capture: every emitted SSE frame is passed through
    `StreamCollector` so assistant-content deltas accumulate for the
    post-completion archive write. `_stream_deep_with_banners` does its own
    narrower capture (only synth deltas) so progress banners stay out. Native
    runs bypass both hooks because their terminal database transaction creates
    the durable canonical projection receipt.
    """
    cfg = app.state.cfg
    ollama: OllamaClient = app.state.ollama
    registry: ModelRegistry = app.state.registry
    health: HealthTracker = app.state.health
    inflight = app.state.inflight
    router_cfg = cfg.router
    model_tools = model_tools or app.state.tools

    # Native runs persist one canonical projection receipt with terminal state.
    # Reusing the compatibility hook here would index the same turn twice.
    archive_client: ChatArchiveQueue | None = (
        None
        if event_context is not None
        else getattr(app.state, "archive_client", None)
    )
    collector = StreamCollector()
    chosen_concrete: str = "?"
    is_deep_branch = False  # deep handles its own archive write to skip banners
    decision_messages = messages if routing_messages is None else routing_messages

    try:
        async with inflight.slot(user_id):
            user_text = last_user_text(decision_messages)
            # The deep-vs-fast decision uses only cheap local signals — it
            # does NOT need the classifier LLM. (`task` selects the model;
            # the route mode doesn't.) Deciding mode first lets the fast
            # branch put its Thinking banner on the wire *before* paying for
            # classification, so the user sees an ack immediately instead of
            # staring at nothing while the router model runs under GPU load.
            complexity_cfg = cfg.raw.get("complexity", {}) or {}
            # Gate on the request, not Audrey's own injected instruction. Use
            # the exact carried text so rediscovery cannot change this request.
            gate_messages = without_skill_instruction(
                decision_messages, skill_instruction
            )
            complex_, n = is_complex(gate_messages, threshold=int(complexity_cfg.get("token_threshold", 500)))
            deep_intent = has_deep_intent(decision_messages, complexity_cfg.get("deep_intent_phrases") or [])
            forced_deep = payload.model in ("audrey_deep", "audrey_cloud", "audrey_local", "audrey_research")
            forced_fast = payload.model == "audrey_fast"
            image_turn = has_image_part(decision_messages)
            if image_turn and not (forced_deep and describe_enabled(cfg)):
                # An attached image must reach a vision model — force fast.
                # (See the classify branch below: `task` is pinned to "vl".)
                #
                # The exception is an explicit deep/research pick: there the
                # caller named the model they want, so honour it. The image
                # gets transcribed below and the panel they chose reasons
                # over the text instead of being overridden by the vl pool.
                use_deep = False
            elif forced_deep:
                use_deep = True
            elif forced_fast:
                use_deep = False
            else:
                # audrey_auto: deep if the prompt is long OR explicitly asks for
                # depth (short-but-demanding prompts the length gate misses).
                use_deep = complex_ or deep_intent

            if use_deep and image_turn:
                # Transcribe before the panel runs: every worker and the
                # synthesizer rebuild prompts from `messages`, and none of
                # the text pools can read an `image_url` part. Done after
                # the mode decision so the complexity gate still judges the
                # user's own words, not the description's length.
                messages, _n_described = await describe_for_text_model(
                    messages,
                    ollama=ollama, registry=registry, health=health,
                    gate=app.state.gate, cfg=cfg,
                    target_model="", user_question=user_text, user_id=user_id,
                )

            if use_deep:
                # Select the panel before starting the deep stream. Classification
                # uses keyword routing when the GPU is busy.
                task, reason, conf = await classify_with_registry(
                    ollama, user_text=user_text, messages=decision_messages, router_cfg=router_cfg,
                    cfg=cfg, registry=model_tools, gate=app.state.gate, user_id=user_id,
                )
                log.info(
                    "chat.completions (stream) model=%s task=%s(%s, conf=%.2f) tokens=%d mode=deep%s",
                    payload.model, task, reason, conf, n,
                    " deep_intent=1" if (deep_intent and not complex_) else "",
                )
                if complexity_cfg.get("log_breakdown", False):
                    by_role = count_tokens_by_role(decision_messages)
                    last_user = count_last_user_tokens(decision_messages)
                    parts = " ".join(f"{r}={by_role[r]}" for r in sorted(by_role))
                    log.info("complexity.breakdown: %s last_user=%d", parts, last_user)
                is_deep_branch = True
                if payload.model == "audrey_research":
                    async for frame in _stream_research_with_banners(
                        app, payload, messages, options, task=task, conf=conf, user_id=user_id,
                        conversation_id=conversation_id, user_turn_text=user_turn_text,
                        event_context=event_context,
                        routing_messages=decision_messages,
                        resolved_skill=resolved_skill,
                        model_tools=model_tools,
                        stream_session_factory=stream_session_factory,
                        response_format=response_format,
                    ):
                        yield frame
                    return
                async for frame in _stream_deep_with_banners(
                    app, payload, messages, options, task=task, conf=conf, user_id=user_id,
                    conversation_id=conversation_id, user_turn_text=user_turn_text,
                    event_context=event_context,
                    routing_messages=decision_messages,
                    resolved_skill=resolved_skill,
                    model_tools=model_tools,
                    stream_session_factory=stream_session_factory,
                    response_format=response_format,
                ):
                    yield frame
                return

            # ─── Fast branch: banner first, classify second ───────────────
            # Emit the role frame + Thinking header now, using a
            # model-independent fingerprint (the concrete model isn't known
            # until classification picks it). The model name lands on the
            # closing banner line after classify — same as the deep / tool
            # paths. This is the latency fix: the ack is on the wire before
            # the (possibly slow) router call.
            fast_pipeline_started_at = time.perf_counter()
            fast_stream = stream_session_factory(
                virtual_model=payload.model,
                fingerprint_model=payload.model,
                **_event_session_kwargs(event_context),
            )
            tool_observer = (
                RunEventToolObserver(fast_stream.run_event_emitter)
                if event_context is not None
                else None
            )
            yield fast_stream.role_frame()
            fast_stream.stage_started("thinking", label="Thinking")
            yield fast_stream.status_frame(BANNER_THINKING, stage="thinking")

            # Now classify (model selection). Image turns are pinned to vl
            # regardless of wording — the text classifier can't see the image.
            if image_turn:
                task, reason, conf = "vl", "image_turn", 1.0
            else:
                task, reason, conf = await classify_with_registry(
                    ollama, user_text=user_text, messages=decision_messages, router_cfg=router_cfg,
                    cfg=cfg, registry=model_tools, gate=app.state.gate, user_id=user_id,
                )
            log.info(
                "chat.completions (stream) model=%s task=%s(%s, conf=%.2f) tokens=%d mode=fast%s",
                payload.model, task, reason, conf, n,
                " image=1" if image_turn else "",
            )
            if complexity_cfg.get("log_breakdown", False):
                by_role = count_tokens_by_role(decision_messages)
                last_user = count_last_user_tokens(decision_messages)
                parts = " ".join(f"{r}={by_role[r]}" for r in sorted(by_role))
                log.info("complexity.breakdown: %s last_user=%d", parts, last_user)

            try:
                spec = pick_fast_model(registry, health, task=task)
            except OllamaError:
                # An empty registry retains the normal Fast terminal error.
                spec = None
            if spec is not None:
                chosen_concrete = spec.name

            # If the chosen model is tool-capable and tools are registered, route
            # the streaming request through the graph so the ReAct loop can fire.
            # Mid-stream tool dispatch isn't supported — we emit one chunk after
            # the loop completes, rather than streaming tokens during ReAct rounds.
            tool_capable = set(cfg.raw.get("fast_path", {}).get("tool_capable_models", []) or [])
            tools_active = (
                response_format is None
                and spec is not None
                and bool(model_tools.by_name)
                and spec.name in tool_capable
            )
            if tools_active:
                # Tool-capable path can take 1-3s on a `kb_search` round, so
                # use a full PhaseTicker that emits dots while the graph runs.
                # The Thinking header is already on the wire (emit_header=False)
                # — the ticker just dots the open line and closes it.
                graph = app.state.graph
                state = {
                    "virtual_model": payload.model,
                    "skill_instruction": skill_instruction,
                    "resolved_skill": resolved_skill,
                    "model_tools": model_tools,
                    "messages": messages,
                    "routing_messages": decision_messages,
                    "temperature": payload.temperature,
                    "top_p": payload.top_p,
                    "max_tokens": payload.max_tokens,
                    "user_id": user_id,
                    "tool_observer": tool_observer,
                }
                if current_processing_policy() is not None:
                    # Protected single-writer runs such as Tax review can reuse
                    # this classification without a second router call.
                    state.update(task_type=task, classify_reason=reason, classify_confidence=conf)
                banner_q: StreamSignalQueue[str | None] = StreamSignalQueue(maxsize=128)

                async def _banner_emit(text: str) -> None:
                    await banner_q.put(text)

                graph_task: asyncio.Task[Any] | None = None
                try:
                    async with PhaseTicker(
                        BANNER_THINKING, _banner_emit, emit_header=False,
                    ) as ticker:
                        graph_task = asyncio.create_task(
                            _run_graph_with_metrics(graph, state)
                        )
                        async for frame in _drain_q_until_task(
                            banner_q,
                            graph_task,
                            lambda text: fast_stream.status_frame(
                                text,
                                stage="thinking",
                            ),
                        ):
                            yield frame
                        final = graph_task.result()
                        # Surface the model on the Thinking line, right before
                        # the ticker's closing ✅ — mirrors the deep panel's
                        # per-worker name. The graph's `concrete_model` is the
                        # model that actually ran (health rerouting may differ
                        # from the initial pick); fall back to `spec.name`.
                        ticker.append_tail(f"  {final.get('concrete_model', spec.name)}")
                except OllamaError as e:
                    # The role frame + Thinking header are already on the wire,
                    # and PhaseTicker's __aexit__ queued a closing ❌. Drain it,
                    # then deliver the error as content under the SAME stream
                    # identity (a fresh _emit_single_message would emit a second
                    # role frame and break the chunk sequence).
                    async for frame in _drain_q_now(
                        banner_q,
                        lambda text: fast_stream.status_frame(text, stage="thinking"),
                    ):
                        yield frame
                    fast_stream.stage_finished(
                        "thinking",
                        status="failed",
                        detail="model request failed",
                    )
                    yield fast_stream.status_frame(BANNER_SEPARATOR)
                    yield fast_stream.content_frame(f"[ollama error: {e}]")
                    fast_stream.terminal.finish(
                        StreamOutcome.ERROR, finish_reason="stop",
                    )
                    yield fast_stream.terminal_frame()
                    yield fast_stream.done_frame()
                    return
                finally:
                    # The graph belongs to this stream. Join cancellation
                    # cleanup before the caller closes its request clients or
                    # leaves a protected processing scope. Provider failures
                    # are still observed by graph_task.result() above.
                    if graph_task is not None:
                        if not graph_task.done():
                            graph_task.cancel()
                        await asyncio.gather(graph_task, return_exceptions=True)
                # Drain the closing ✅\n that PhaseTicker pushed on exit.
                async for frame in _drain_q_now(
                    banner_q,
                    lambda text: fast_stream.status_frame(text, stage="thinking"),
                ):
                    yield frame
                fast_stream.stage_finished("thinking")

                concrete = final.get("concrete_model", spec.name)
                chosen_concrete = concrete
                fast_stream.set_concrete_model(str(concrete))
                answer_content = str(final.get("content", "") or "[empty]")
                # Per-worker tool-usage footer. Fast path is one worker —
                # `tool_calls_log` is its full call list. Skipped when the ReAct
                # loop ran zero tool calls.
                #
                # ⚠️ …AND the deep workers', because THIS BRANCH CAN GO DEEP.
                # `route_after_fast_path` escalates fast→deep INSIDE the graph,
                # so `final` here may be a synthesized panel answer. It escalates
                # only when `tool_rounds == 0` (graph.py:146), which means
                # `tool_calls_log` is empty by construction on exactly those
                # turns — while the workers that produced the answer did call
                # tools, into `drafts`. Reading only the fast log therefore
                # rendered NO footer at all for every escalated turn:
                # `video-two-file-compare` lost it 53 times out of 53 across the
                # archive, taking `grounded`, `_ungrounded_content` and
                # `no_reasoning_leak` blind with it — all three parse the footer,
                # on the one case built to catch two files being conflated.
                footer = tool_summary_block(
                    [(concrete, list(final.get("tool_calls_log") or []))]
                    + [(str(d.get("model") or "?"), list(d.get("tool_calls") or []))
                       for d in (final.get("drafts") or [])]
                )
                # Debug/eval: an ESCALATED turn was answered by the panel, not
                # by the fast model — `node_mark_escalated` sets `mode: deep`.
                # Both other paths already append the drafts block behind
                # `agentic.debug_panel_drafts`; this branch never checked, so a
                # fast→deep turn produced NO trace of the panel anywhere on the
                # wire. Parity, not a new surface: same existing flag, off by
                # default, nothing user-facing added.
                #
                # ⚠️ Appended to `content` AFTER `collector.feed_text` below
                # takes the raw answer, so the chat archive never carries it —
                # same contract as the footer above and as the deep branch.
                drafts_debug = ""
                if final.get("mode") == "deep":
                    agentic_cfg = cfg.raw.get("agentic", {}) or {}
                    if bool(agentic_cfg.get("debug_panel_drafts", False)):
                        drafts_debug = panel_drafts_block(list(final.get("drafts") or []))
                # Separator between banner and answer body — matches deep.
                yield fast_stream.status_frame(BANNER_SEPARATOR)
                # Tool-capable fast path emits the answer in one chunk under the
                # already-open stream identity (the role frame went out before
                # classify). Feed the answer text directly into the collector —
                # the SSE-frame parser would also catch it, but feeding text is
                # cheaper and unambiguous.
                collector.feed_text(str(final.get("content", "") or ""))
                yield fast_stream.content_frame(answer_content)
                if footer:
                    yield fast_stream.status_frame(footer)
                if drafts_debug:
                    yield fast_stream.status_frame(drafts_debug)
                fast_stream.usage_reported(
                    prompt_tokens=int(final.get("prompt_eval_count", 0) or 0),
                    completion_tokens=int(final.get("eval_count", 0) or 0),
                )
                fast_stream.terminal.finish(
                    StreamOutcome.OK, finish_reason="stop",
                )
                yield fast_stream.terminal_frame()
                yield fast_stream.done_frame()
                return

            # Plain-chat Fast consumes client-neutral model events and renders
            # them under the same identity as the already-emitted banner. The
            # success marker waits for the upstream stream to actually start;
            # a pre-token Ollama failure may safely fall back once.
            # Plain Fast still needs server-owned context. Recall uses the
            # platform registry, while no model tools are offered on this
            # branch: recalled facts are useful, tool-calling guidance is not.
            memory_cfg = (cfg.raw.get("agentic", {}) or {}).get("memory", {}) or {}
            messages_with_context = await _prepare_stream_context(
                tools=app.state.tools,
                http=app.state.archive_http,
                user_id=user_id,
                messages=messages,
                memory_enabled=bool(memory_cfg.get("enabled", True)),
                memory_top_k=int(memory_cfg.get("top_k", 3)),
                memory_timeout_s=float(memory_cfg.get("timeout_s", 5)),
                cfg=cfg,
            )
            fast_cfg = cfg.raw.get("fast_path", {}) or {}
            no_thinking = bool(fast_cfg.get("no_thinking", False))
            no_thinking_prose = resolve_no_thinking_prose(
                no_thinking,
                fast_cfg.get("no_thinking_prose"),
            )
            timeout = float(cfg.timeouts.get("fast_path", 180))
            banner_open = True
            async for event in stream_fast_path(
                ollama,
                registry,
                health,
                app.state.gate,
                task=task,
                messages=messages_with_context,
                options=options,
                timeout_s=timeout,
                user_id=user_id,
                pipeline_started_at=fast_pipeline_started_at,
                no_thinking_prose=no_thinking_prose,
                response_format=response_format,
                terminal=fast_stream.terminal,
            ):
                if event.type == FastStreamEventType.ATTEMPT:
                    chosen_concrete = event.model
                elif event.type == FastStreamEventType.STARTED:
                    chosen_concrete = event.model
                    if banner_open:
                        yield fast_stream.status_frame(
                            worker_ok(event.model) + "\n",
                            stage="thinking",
                        )
                        fast_stream.stage_finished("thinking")
                        yield fast_stream.status_frame(BANNER_SEPARATOR)
                        banner_open = False
                elif event.type == FastStreamEventType.TEXT:
                    collector.feed_text(event.text)
                    yield fast_stream.content_frame(event.text)
                elif event.type == FastStreamEventType.USAGE:
                    fast_stream.usage_reported(
                        prompt_tokens=event.prompt_tokens,
                        completion_tokens=event.completion_tokens,
                    )
                elif event.type == FastStreamEventType.ERROR:
                    if event.model:
                        chosen_concrete = event.model
                    if banner_open:
                        failed = worker_fail(event.model) if event.model else "  ❌"
                        yield fast_stream.status_frame(
                            failed + "\n",
                            stage="thinking",
                        )
                        fast_stream.stage_finished(
                            "thinking",
                            status="failed",
                            detail="model stream failed",
                        )
                        yield fast_stream.status_frame(BANNER_SEPARATOR)
                        banner_open = False
                    yield fast_stream.content_frame(event.text)

            if fast_stream.terminal.outcome != StreamOutcome.OK:
                collector.mark_partial()
            if banner_open:
                yield fast_stream.status_frame("  ❌\n", stage="thinking")
                fast_stream.stage_finished(
                    "thinking",
                    status="failed",
                    detail="model stream did not start",
                )
                yield fast_stream.status_frame(BANNER_SEPARATOR)
            fast_stream.set_concrete_model(chosen_concrete)
            yield fast_stream.terminal_frame()
            yield fast_stream.done_frame()
    except asyncio.CancelledError:
        # Client disconnect mid-stream. Mark partial; archive what we
        # captured before we re-raise. The deep branch handles its own
        # cancellation accounting inside _stream_deep_with_banners.
        if not is_deep_branch:
            collector.mark_partial()
        raise
    finally:
        # Archive only the fast/tool-capable branches here; deep branch
        # owns its own archive write because banner frames must not be
        # included in the captured assistant text.
        if not is_deep_branch and archive_client is not None:
            await archive_client.archive_turn(
                registry=app.state.tools,
                user_id=user_id,
                conversation_id=conversation_id,
                user_content=user_turn_text,
                assistant_content=collector.text,
                partial=collector.partial,
                virtual_model=payload.model,
                concrete_model=chosen_concrete,
                **_skill_provenance(resolved_skill),
            )



async def _stream_deep_with_banners(
    app, payload: ChatCompletionRequest, messages, options,
    *, task: str, conf: float, user_id: str,
    conversation_id: str = "",
    user_turn_text: str = "",
    event_context: RunEventContext | None = None,
    routing_messages: list[dict[str, Any]] | None = None,
    resolved_skill: ResolvedSkill | None = None,
    model_tools: ToolRegistry | None = None,
    stream_session_factory: Callable[..., Any] = OpenAIStreamSession,
    response_format: dict[str, Any] | None = None,
):
    """Streaming deep path with progress banners.

    Bypasses the compiled graph for streaming so we can emit progress banners
    between pipeline phases. Workers run with the same scheduling as the
    non-streaming graph (parallel, gate-bounded for local) — `as_completed`
    just changes reception order so we can banner per-completion.

    Flow:
      Planning phase   → memory recall + planner (already classified upstream)
      Dispatching      → run_panel_streaming, banner per worker
      Synthesizing     → synth (non-streamed in phase 18; streams in phase 19)
      separator + answer

    The `is_complex` / classify decisions happened in the caller; we receive
    the task type as an arg.
    """
    cfg = app.state.cfg
    ollama: OllamaClient = app.state.ollama
    registry: ModelRegistry = app.state.registry
    health: HealthTracker = app.state.health
    gate = app.state.gate
    platform_tools = app.state.tools
    tools = model_tools or platform_tools
    router_cfg = cfg.router
    agentic = cfg.raw.get("agentic", {}) or {}

    concrete = "deep_panel"
    runner = StreamStageRunner(
        mode="deep",
        task_type=task,
        archive=StreamArchiveTarget(
            client=(
                None
                if event_context is not None
                else getattr(app.state, "archive_client", None)
            ),
            registry=platform_tools,
            user_id=user_id,
            conversation_id=conversation_id,
            user_content=user_turn_text,
            virtual_model=payload.model,
            **_skill_provenance(resolved_skill),
        ),
    )
    session = stream_session_factory(
        virtual_model=payload.model,
        fingerprint_model=concrete,
        terminal=runner.terminal,
        **_event_session_kwargs(event_context),
    )
    tool_observer = (
        RunEventToolObserver(session.run_event_emitter)
        if event_context is not None
        else None
    )
    _delta_frame = session.content_frame

    # The banner emitter routes string fragments through a queue so the
    # ticker's background task is decoupled from the route generator's
    # frame emission. Bounded queue: slow consumer backpressures the ticker,
    # never the model.
    banner_q: StreamSignalQueue[str | None] = StreamSignalQueue(maxsize=128)

    async def emit(text: str) -> None:
        await banner_q.put(text)

    drafts: list[dict[str, Any]] = []
    final_content = ""
    synth_model = concrete

    try:
        yield session.role_frame()
        session.stage_started("planning", label="Planning")
        # ── Stage 1: Planning (memory recall + planner) ─────────────────
        memory_cfg = agentic.get("memory", {}) or {}
        memory_enabled = bool(memory_cfg.get("enabled", True))
        memory_top_k = int(memory_cfg.get("top_k", 3))
        memory_timeout_s = float(memory_cfg.get("timeout_s", 5))
        planning_cfg = agentic.get("planning", {}) or {}
        planning_enabled = bool(planning_cfg.get("enabled", True))
        planning_min_tokens = int(planning_cfg.get("min_prompt_tokens", 40))
        planning_max_subtasks = int(planning_cfg.get("max_subtasks", 3))
        complexity_threshold = int(cfg.raw.get("complexity", {}).get("token_threshold", 500))
        prompt_messages = messages if routing_messages is None else routing_messages
        _, prompt_tokens = is_complex(prompt_messages, threshold=complexity_threshold)

        async with PhaseTicker(BANNER_PLANNING, emit):
            think_task = runner.own(
                _phase_thinking(
                    ollama=ollama, tools=platform_tools, http=app.state.archive_http,
                    model_tools=tools,
                    user_id=user_id, messages=messages,
                    memory_enabled=memory_enabled, memory_top_k=memory_top_k,
                    memory_timeout_s=memory_timeout_s,
                    planning_enabled=planning_enabled,
                    planning_min_tokens=planning_min_tokens,
                    planning_max_subtasks=planning_max_subtasks,
                    prompt_tokens=prompt_tokens,
                    router_cfg=router_cfg,
                    cfg=cfg,
                    gate=gate,
                ),
                name="deep-planning",
            )
            async for frame in _drain_q_until_task(
                banner_q,
                think_task,
                lambda text: session.status_frame(text, stage="planning"),
            ):
                yield frame
            messages_with_memory, subtasks = think_task.result()
        async for frame in _drain_q_now(
            banner_q,
            lambda text: session.status_frame(text, stage="planning"),
        ):
            yield frame
        session.stage_finished("planning")

        # ── Stage 2: Dispatching panel ──────────────────────────────────
        pool_key = pool_key_for(payload.model)
        timeout_s = pick_panel_timeout(cfg, pool_key)
        max_workers_cloud = int(agentic.get("max_deep_workers_cloud", 3))
        fast_path_cfg = cfg.raw.get("fast_path", {}) or {}
        tool_capable_models = set(fast_path_cfg.get("tool_capable_models", []) or [])
        react_cfg = agentic.get("react", {}) or {}
        deep_react_cfg = react_cfg.get("deep_worker", {}) or {}
        deep_react_max_rounds = int(deep_react_cfg.get("max_rounds", 2))
        deep_react_compress_after = int(deep_react_cfg.get("compress_after_round",
            int(react_cfg.get("compress_after_round", 2))))
        deep_react_max_tool_chars = int(deep_react_cfg.get("max_tool_result_chars",
            int(react_cfg.get("max_tool_result_chars", 2000))))
        deep_react_dispatch_timeout = float(deep_react_cfg.get("dispatch_timeout_s",
            float(react_cfg.get("dispatch_timeout_s", 30))))
        deep_react_compress_keep_last = int(deep_react_cfg.get("compress_keep_last",
            int(react_cfg.get("compress_keep_last", 1))))
        deep_react_max_web_searches = int(deep_react_cfg.get("max_web_searches",
            int(react_cfg.get("max_web_searches", 0))))

        session.stage_started("dispatching", label="Dispatching panel")
        async with PhaseTicker(BANNER_DISPATCHING, emit) as ticker:
            panel_task = runner.own(
                _phase_dispatch(
                    cfg=cfg, ollama=ollama, registry=registry, health=health, gate=gate,
                    pool_key=pool_key, task=task, messages=messages_with_memory,
                    subtasks=subtasks, options=options,
                    timeout_s=timeout_s, max_workers_cloud=max_workers_cloud,
                    tools=tools, tool_capable_models=tool_capable_models,
                    react_max_rounds=deep_react_max_rounds,
                    react_compress_after=deep_react_compress_after,
                    react_max_tool_chars=deep_react_max_tool_chars,
                    react_dispatch_timeout_s=deep_react_dispatch_timeout,
                    react_compress_keep_last=deep_react_compress_keep_last,
                    react_max_web_searches=deep_react_max_web_searches,
                    user_id=user_id or None,
                    tool_observer=tool_observer,
                    ticker=ticker,
                ),
                name="deep-panel",
            )
            async for frame in _drain_q_until_task(
                banner_q,
                panel_task,
                lambda text: session.status_frame(text, stage="dispatching"),
            ):
                yield frame
            drafts = panel_task.result()
        async for frame in _drain_q_now(
            banner_q,
            lambda text: session.status_frame(text, stage="dispatching"),
        ):
            yield frame
        session.stage_finished("dispatching")

        # ── Stage 3: Synthesizing (streaming) ───────────────────────────
        # Synth tokens stream live. The Synthesizing banner runs while we
        # wait for the first token; on first_token we close the banner with
        # ✅, emit the separator, and then forward each delta straight to
        # the client. Mid-stream errors are surfaced inline.
        session.stage_started("synthesizing", label="Synthesizing")
        synth_done: dict[str, Any] = {}
        synth_events = runner.start_events(
            synthesize_stream(
                cfg, ollama, registry, health, gate,
                pool_key=pool_key, task=task,
                messages=messages_with_memory, drafts=drafts,
                # Pool-aware, matching the panel (`timeout_s` above):
                # cloud-only pools get `timeouts.cloud` rather than the
                # longer `deep_worker` budget.
                subtasks=subtasks, timeout_s=timeout_s,
                user_id=user_id or None,
                response_format=response_format,
            ),
            maxsize=128,
            name="deep-synthesis",
        )
        synth_task = synth_events.producer_task
        first_token_seen = False
        try:
            async with PhaseTicker(BANNER_SYNTHESIZING, emit):
                # Pre-first-token: drain banner dots; consume events; on
                # first_token we exit this `async with` so the ticker emits
                # its closing ✅, then we move to raw delta forwarding.
                while not first_token_seen:
                    drained = False
                    while not banner_q.empty():
                        item = banner_q.get_nowait()
                        if item is not None:
                            yield session.status_frame(
                                item,
                                stage="synthesizing",
                            )
                            drained = True
                    try:
                        evt = await synth_events.poll(wake_queue=banner_q)
                    except StreamQueueWake:
                        if not drained and synth_task.done():
                            # Generator finished without ever yielding
                            # first_token (shouldn't happen — generator
                            # always emits one — but guard anyway).
                            break
                        continue
                    if evt is None:
                        # Generator finished pre-first-token.
                        break
                    etype = evt.get("type")
                    if etype == "first_token":
                        first_token_seen = True
                        synth_model = str(evt.get("model") or synth_model)
                        break
                    if etype == "fallback_attempt":
                        log.info("synth: falling back to %s after %s",
                                 evt.get("model"), evt.get("error"))
                        continue
                    if etype == "delta":
                        # Unreachable safety net: `synthesize_stream` documents
                        # `first_token` as preceding every `delta` and enforces
                        # the ordering structurally. We keep this branch so a
                        # future refactor that violates the contract degrades
                        # to text-loss rather than dropping content silently —
                        # the resulting "missing banner ✅" is the visible
                        # symptom that points back to the broken invariant.
                        first_token_seen = True
                        text = evt.get("text", "") or ""
                        if text:
                            final_content += text
                        break
                    if etype == "done":
                        synth_done = evt
                        break
            # Banner exited with ✅. Drain the closing fragment.
            async for frame in _drain_q_now(
                banner_q,
                lambda text: session.status_frame(text, stage="synthesizing"),
            ):
                yield frame

            # Separator goes between banner and answer body.
            yield session.status_frame(BANNER_SEPARATOR)

            # If a delta was consumed pre-first-token (defensive path),
            # emit it now so we don't drop content.
            if first_token_seen and final_content and not synth_done:
                yield _delta_frame(final_content)

            # If first_token actually arrived, the event we consumed above
            # was just the marker — the next events on the queue are the
            # deltas. Stream them through.
            if first_token_seen and not synth_done:
                while True:
                    evt = await synth_events.receive()
                    if evt is None:
                        break
                    etype = evt.get("type")
                    if etype == "delta":
                        text = evt.get("text", "") or ""
                        if text:
                            final_content += text
                            yield _delta_frame(text)
                    elif etype == "done":
                        synth_done = evt
                    elif etype == "fallback_attempt":
                        # Can't happen post-first-token (synth_stream only
                        # falls back before any tokens), but log defensively.
                        log.warning("synth: unexpected fallback_attempt mid-stream: %r", evt)

            # Make sure the producer task is finished.
            await synth_task

            if synth_done:
                synth_model = str(synth_done.get("synthesizer_model") or synth_model)
                if not final_content:
                    final_content = synth_done.get("content", "") or "[empty]"
                outcome = (
                    StreamOutcome.ERROR
                    if synth_done.get("synth_error")
                    else StreamOutcome.OK
                )
            elif final_content:
                outcome = StreamOutcome.TRUNCATED
            else:
                final_content = "[empty]"
                outcome = StreamOutcome.ERROR
            session.stage_finished(
                "synthesizing",
                status="succeeded" if outcome is StreamOutcome.OK else "failed",
                detail="" if outcome is StreamOutcome.OK else outcome.value,
            )

            # Per-worker tool-usage footer. Only renders rows for workers
            # that actually called tools; empty when no tools fired.
            footer = tool_summary_block([
                (str(d.get("model") or "?"), list(d.get("tool_calls") or []))
                for d in drafts
            ])
            if footer:
                yield session.status_frame(footer)

            # Debug/eval: append every worker's full draft (opt-in via
            # `agentic.debug_panel_drafts`) so draft-vs-synth quality can be
            # compared from the answer artifact alone. Yielded but NOT folded
            # into `final_content` — the chat archive never carries it.
            if bool(agentic.get("debug_panel_drafts", False)):
                drafts_debug = panel_drafts_block(drafts)
                if drafts_debug:
                    yield session.status_frame(drafts_debug)

            session.usage_reported(
                prompt_tokens=int(synth_done.get("prompt_eval_count", 0) or 0),
                completion_tokens=int(synth_done.get("eval_count", 0) or 0),
            )

            # Only send server-defined codes to the native conversation history.
            # Raw worker errors and partial drafts can contain private data.
            error_code = {
                "no_drafts": "no_usable_drafts",
                "all_synth_failed": "synthesis_failed",
                "stream_truncated": "stream_truncated",
            }.get(synth_done.get("synth_error"), "")
            runner.terminal.finish(outcome, finish_reason="stop", error_code=error_code)
            session.set_concrete_model(synth_model)
            yield session.terminal_frame()
            yield session.done_frame()
        finally:
            await runner.cancel_and_drain()

    except (asyncio.CancelledError, GeneratorExit):
        # A cancelled response task and an explicitly closed async generator
        # are both client-abandoned streams. No more frames may be yielded.
        runner.terminal.finish_if_unset(StreamOutcome.CANCELLED)
        raise
    except ProcessingPolicyError as exc:
        runner.terminal.finish_if_unset(StreamOutcome.ERROR, finish_reason="stop", error_code=exc.code)
        yield session.status_frame("\n\n[local processing unavailable]")
        yield session.terminal_frame()
        yield session.done_frame()
    except OllamaError as e:
        runner.terminal.finish_if_unset(StreamOutcome.ERROR, finish_reason="stop")
        log.warning("stream deep: ollama error: %s", e)
        yield session.status_frame(f"\n\n[ollama error: {e}]")
        yield session.terminal_frame()
        yield session.done_frame()
    except Exception:
        runner.terminal.finish_if_unset(StreamOutcome.ERROR, finish_reason="stop")
        log.exception("stream deep: unexpected error")
        yield session.status_frame("\n\n[internal error]")
        yield session.terminal_frame()
        yield session.done_frame()
    finally:
        # The runner archives only `final_content`, which is built from synth
        # deltas rather than progress banners or debug/footer material.
        elapsed = await runner.finalize(
            assistant_content=final_content,
            concrete_model=synth_model,
        )
        pipeline_outcome = runner.terminal.outcome.value
        # `workers/ok/tool_grounded` mirror `graph.py`'s `deep_panel:` line so
        # one grep covers both pipelines. Without them the streaming path —
        # the path used by native chat — reported nothing about
        # the panel at all, and "did the workers use tools" could only be
        # answered by attributing `react:` lines to turns via
        # timestamp-minus-elapsed. Count WORKERS, not zero-tool rounds: the
        # final round of every ReAct loop has `tool_calls=0` by construction.
        ok = sum(1 for d in drafts if (d.get("content") or "").strip())
        grounded = sum(1 for d in drafts if int(d.get("tool_rounds", 0) or 0) > 0)
        log.info(
            "stream deep done model=%s task=%s synth=%s outcome=%s elapsed=%.2fs"
            " workers=%d ok=%d tool_grounded=%d",
            payload.model, task, synth_model, pipeline_outcome, elapsed,
            len(drafts), ok, grounded,
        )


async def _stream_research_with_banners(
    app, payload: ChatCompletionRequest, messages, options,
    *, task: str, conf: float, user_id: str,
    conversation_id: str = "",
    user_turn_text: str = "",
    event_context: RunEventContext | None = None,
    routing_messages: list[dict[str, Any]] | None = None,
    resolved_skill: ResolvedSkill | None = None,
    model_tools: ToolRegistry | None = None,
    stream_session_factory: Callable[..., Any] = OpenAIStreamSession,
    response_format: dict[str, Any] | None = None,
):
    """Streaming `audrey_research` path: Planning → Researching → Verifying → Writing.

    Same banner machinery as `_stream_deep_with_banners` (PhaseTicker + the
    queue/drain helpers) with two extra stages. The single staged pipeline
    (`run_research_pipeline_streaming`) runs as one background task; its events
    drive the three phase banners and stream the Writer's tokens live as the
    answer. Mirrors the non-streaming `node_research` in `pipeline/graph.py` —
    keep the two in sync. Graph reflection/retries are not run by this driver.
    """
    cfg = app.state.cfg
    ollama: OllamaClient = app.state.ollama
    registry: ModelRegistry = app.state.registry
    health: HealthTracker = app.state.health
    gate = app.state.gate
    platform_tools = app.state.tools
    tools = model_tools or platform_tools
    router_cfg = cfg.router
    agentic = cfg.raw.get("agentic", {}) or {}

    concrete = "deep_panel_research"
    runner = StreamStageRunner(
        mode="deep",
        task_type=task,
        archive=StreamArchiveTarget(
            client=(
                None
                if event_context is not None
                else getattr(app.state, "archive_client", None)
            ),
            registry=platform_tools,
            user_id=user_id,
            conversation_id=conversation_id,
            user_content=user_turn_text,
            virtual_model=payload.model,
            **_skill_provenance(resolved_skill),
        ),
    )
    session = stream_session_factory(
        virtual_model=payload.model,
        fingerprint_model=concrete,
        terminal=runner.terminal,
        **_event_session_kwargs(event_context),
    )
    tool_observer = (
        RunEventToolObserver(session.run_event_emitter)
        if event_context is not None
        else None
    )
    _delta_frame = session.content_frame

    banner_q: StreamSignalQueue[str | None] = StreamSignalQueue(maxsize=128)

    async def emit(text: str) -> None:
        await banner_q.put(text)

    drafts: list[dict[str, Any]] = []
    final_content = ""
    writer_model = concrete

    try:
        yield session.role_frame()
        session.stage_started("planning", label="Planning")
        # ── Stage 0: Context preparation (memory recall, no unused planner call) ──
        memory_cfg = agentic.get("memory", {}) or {}
        memory_enabled = bool(memory_cfg.get("enabled", True))
        planning_cfg = agentic.get("planning", {}) or {}
        complexity_threshold = int(cfg.raw.get("complexity", {}).get("token_threshold", 500))
        prompt_messages = messages if routing_messages is None else routing_messages
        _, prompt_tokens = is_complex(prompt_messages, threshold=complexity_threshold)

        async with PhaseTicker(BANNER_PLANNING, emit):
            think_task = runner.own(
                _phase_thinking(
                    ollama=ollama, tools=platform_tools, http=app.state.archive_http,
                    model_tools=tools,
                    user_id=user_id, messages=messages,
                    memory_enabled=memory_enabled,
                    memory_top_k=int(memory_cfg.get("top_k", 3)),
                    memory_timeout_s=float(memory_cfg.get("timeout_s", 5)),
                    planning_enabled=False,
                    planning_min_tokens=int(planning_cfg.get("min_prompt_tokens", 40)),
                    planning_max_subtasks=int(planning_cfg.get("max_subtasks", 3)),
                    prompt_tokens=prompt_tokens,
                    router_cfg=router_cfg,
                    cfg=cfg,
                    gate=gate,
                ),
                name="research-planning",
            )
            async for frame in _drain_q_until_task(
                banner_q,
                think_task,
                lambda text: session.status_frame(text, stage="planning"),
            ):
                yield frame
            # Research workers answer the full prompt; planner subtasks are not
            # used (the research fan-out grounds the whole question).
            messages_with_memory, _subtasks = think_task.result()
        async for frame in _drain_q_now(
            banner_q,
            lambda text: session.status_frame(text, stage="planning"),
        ):
            yield frame
        session.stage_finished("planning")

        # Drive the whole staged pipeline as one background task; its events
        # feed the three phase banners and the live answer stream.
        timeout_s = pick_panel_timeout(cfg, "deep_panel_research")
        max_researchers_cloud = int(agentic.get("max_research_workers_cloud", 2))
        fast_path_cfg = cfg.raw.get("fast_path", {}) or {}
        tool_capable_models = set(fast_path_cfg.get("tool_capable_models", []) or [])

        research_events = runner.start_events(
            run_research_pipeline_streaming(
                cfg, ollama, registry, health, gate,
                task=task, messages=messages_with_memory, options=options,
                timeout_s=timeout_s, max_researchers_cloud=max_researchers_cloud,
                tools=tools, tool_capable_models=tool_capable_models,
                user_id=user_id or None,
                tool_observer=tool_observer,
                response_format=response_format,
            ),
            maxsize=256,
            name="research-pipeline",
        )
        pipe_task = research_events.producer_task

        # ── Stage 1: Researching (banner; tails per researcher) ───────────
        session.stage_started("researching", label="Researching")
        async with PhaseTicker(BANNER_RESEARCHING, emit) as ticker:
            while True:
                # Surface any banner dots queued by the ticker.
                while not banner_q.empty():
                    item = banner_q.get_nowait()
                    if item is not None:
                        yield session.status_frame(item, stage="researching")
                try:
                    evt = await research_events.poll(wake_queue=banner_q)
                except StreamQueueWake:
                    continue
                if evt is None:
                    break
                etype = evt.get("type")
                if etype == "researcher_done":
                    ticker.append_tail(
                        worker_ok(evt["model"]) if evt["ok"] else worker_fail(evt["model"])
                    )
                elif etype == "findings_ready":
                    break
        async for frame in _drain_q_now(
            banner_q,
            lambda text: session.status_frame(text, stage="researching"),
        ):
            yield frame
        session.stage_finished("researching")

        # ── Stage 2: Verifying → Stage 3: Fact-checking → Stage 4: Writing ─
        # Event order after findings_ready is: optionally `verify_done`,
        # optionally `factcheck_done`, then zero+ `write_delta`, then `done`.
        # Each banner stays open until the next stage's event arrives. A
        # helper waits through dots until it gets the next "real" event,
        # returning it so the caller can decide which banner to open next.
        # `pending` carries the event that ended a wait so we never drop it.
        done_evt: dict[str, Any] = {}

        async def _next_event():
            """Drain banner dots, return the next pipeline event (or None at end)."""
            while True:
                while not banner_q.empty():
                    item = banner_q.get_nowait()
                    if item is not None:
                        return ("banner", item)
                try:
                    evt = await research_events.poll(wake_queue=banner_q)
                except StreamQueueWake:
                    continue
                return ("event", evt)

        # Verifying: open until we see factcheck_done, the first write_delta,
        # or done. verify_done just confirms the stage finished (keep waiting).
        pending: dict[str, Any] | None = None
        session.stage_started("verifying", label="Verifying")
        async with PhaseTicker(BANNER_VERIFYING, emit):
            while True:
                kind, item = await _next_event()
                if kind == "banner":
                    yield session.status_frame(item, stage="verifying")
                    continue
                if item is None:
                    break
                if item.get("type") == "verify_done":
                    continue
                pending = item
                break
        async for frame in _drain_q_now(
            banner_q,
            lambda text: session.status_frame(text, stage="verifying"),
        ):
            yield frame
        session.stage_finished("verifying")

        # Fact-checking: only if the verify wait ended on `factcheck_done`.
        # Otherwise the stage was skipped (no grounding / no factchecker) and
        # `pending` is already the first write_delta or done — skip the banner.
        first_write: dict[str, Any] | None = None
        if pending is not None and pending.get("type") == "factcheck_done":
            session.stage_started("fact_checking", label="Fact-checking")
            async with PhaseTicker(BANNER_FACTCHECKING, emit):
                while True:
                    kind, item = await _next_event()
                    if kind == "banner":
                        yield session.status_frame(item, stage="fact_checking")
                        continue
                    if item is None:
                        break
                    first_write = item  # first write_delta or done
                    break
            async for frame in _drain_q_now(
                banner_q,
                lambda text: session.status_frame(text, stage="fact_checking"),
            ):
                yield frame
            session.stage_finished("fact_checking")
        else:
            first_write = pending

        # Writing banner: it closes as soon as we have the first answer token.
        session.stage_started("writing", label="Writing")
        async with PhaseTicker(BANNER_WRITING, emit):
            # `first_write` already in hand — close immediately. A brief tick
            # may queue; drain it after exit.
            pass
        async for frame in _drain_q_now(
            banner_q,
            lambda text: session.status_frame(text, stage="writing"),
        ):
            yield frame
        yield session.status_frame(BANNER_SEPARATOR)

        # Emit the first write chunk (if any), then stream the rest.
        def _consume(evt: dict[str, Any]) -> str:
            nonlocal done_evt
            if evt.get("type") == "write_delta":
                return evt.get("text", "") or ""
            if evt.get("type") == "done":
                done_evt = evt
            return ""

        if first_write is not None:
            text = _consume(first_write)
            if text:
                final_content += text
                yield _delta_frame(text)
        if not done_evt:
            while True:
                evt = await research_events.receive()
                if evt is None:
                    break
                text = _consume(evt)
                if text:
                    final_content += text
                    yield _delta_frame(text)

        await pipe_task

        if done_evt:
            writer_model = str(done_evt.get("writer_model") or writer_model)
            drafts = list(done_evt.get("drafts") or [])
            if not final_content:
                final_content = done_evt.get("content", "") or "[empty]"
            outcome = (
                StreamOutcome.ERROR
                if done_evt.get("error")
                else StreamOutcome.OK
            )
        elif final_content:
            outcome = StreamOutcome.TRUNCATED
        else:
            final_content = "[empty]"
            outcome = StreamOutcome.ERROR
        session.stage_finished(
            "writing",
            status="succeeded" if outcome is StreamOutcome.OK else "failed",
            detail="" if outcome is StreamOutcome.OK else outcome.value,
        )

        footer = tool_summary_block([
            (str(d.get("model") or "?"), list(d.get("tool_calls") or []))
            for d in drafts
        ])
        if footer:
            yield session.status_frame(footer)

        # Debug/eval: append the staged-pipeline trace (researcher notes,
        # ledger, verifier critique, fact-check verdicts, writer guidance) —
        # opt-in via `agentic.debug_research_trace`, the research counterpart
        # of the deep panel-drafts block. Yielded but NOT folded into
        # `final_content` — the chat archive never carries it.
        if bool(agentic.get("debug_research_trace", False)):
            trace = research_trace_block(
                drafts=drafts,
                ledger=done_evt.get("ledger"),
                factcheck=done_evt.get("factcheck"),
                critique=str(done_evt.get("critique") or ""),
                corrections=str(done_evt.get("corrections") or ""),
                dispositions=str(done_evt.get("dispositions") or ""),
            )
            if trace:
                yield session.status_frame(trace)

        session.usage_reported(
            prompt_tokens=int(done_evt.get("prompt_eval_count", 0) or 0),
            completion_tokens=int(done_evt.get("eval_count", 0) or 0),
        )

        runner.terminal.finish(outcome, finish_reason="stop")
        session.set_concrete_model(writer_model)
        yield session.terminal_frame()
        yield session.done_frame()

    except (asyncio.CancelledError, GeneratorExit):
        runner.terminal.finish_if_unset(StreamOutcome.CANCELLED)
        raise
    except OllamaError as e:
        runner.terminal.finish_if_unset(StreamOutcome.ERROR, finish_reason="stop")
        log.warning("stream research: ollama error: %s", e)
        yield session.status_frame(f"\n\n[ollama error: {e}]")
        yield session.terminal_frame()
        yield session.done_frame()
    except Exception:
        runner.terminal.finish_if_unset(StreamOutcome.ERROR, finish_reason="stop")
        log.exception("stream research: unexpected error")
        yield session.status_frame("\n\n[internal error]")
        yield session.terminal_frame()
        yield session.done_frame()
    finally:
        elapsed = await runner.finalize(
            assistant_content=final_content,
            concrete_model=writer_model,
        )
        pipeline_outcome = runner.terminal.outcome.value
        # Same fields as the deep path — `drafts` here are the Stage-1
        # researcher notes, which is where research-mode grounding lives.
        ok = sum(1 for d in drafts if (d.get("content") or "").strip())
        grounded = sum(1 for d in drafts if int(d.get("tool_rounds", 0) or 0) > 0)
        log.info(
            "stream research done model=%s task=%s writer=%s outcome=%s elapsed=%.2fs"
            " workers=%d ok=%d tool_grounded=%d",
            payload.model, task, writer_model, pipeline_outcome, elapsed,
            len(drafts), ok, grounded,
        )


async def _drain_q_until_task(
    q: StreamSignalQueue[str | None],
    task: asyncio.Task[Any],
    delta_frame: Callable[[str], str],
):
    """Yield SSE frames built from queued strings while `task` runs.

    Stops yielding when the task is done AND the queue is empty. Callers
    should run this *inside* the `async with PhaseTicker(...)` block, then
    drain once more *after* the block exits — the ticker's __aexit__ pushes
    the closing fragment (✓/✗ + newline) onto the queue, which lands after
    this generator returns.
    """
    while not task.done() or not q.empty():
        await wait_for_stream_activity((q,), task)
        while not q.empty():
            item = q.get_nowait()
            if item is not None:
                yield delta_frame(item)


async def _drain_q_now(
    q: asyncio.Queue[str | None],
    delta_frame: Callable[[str], str],
):
    """Yield any remaining frames currently in the queue, then return.

    Used right after a PhaseTicker exits to surface the closing ✓/✗ + newline
    that __aexit__ pushed onto the queue.
    """
    while not q.empty():
        item = q.get_nowait()
        if item is None:
            continue
        yield delta_frame(item)


async def _prepare_stream_context(
    *, tools, http, user_id: str, messages,
    memory_enabled, memory_top_k, memory_timeout_s,
    model_tools: ToolRegistry | None = None, cfg=None,
):
    """Add server time and best-effort owner recall to graph-free streams.

    The platform registry supplies server-owned recall. Only tools actually
    offered to the answering model may contribute tool-calling guidance;
    plain Fast passes no model registry because it cannot dispatch tools.
    Original messages and multimodal parts are preserved without mutation.
    The graph has its own date and recall nodes, so its branch must not call
    this helper as well.
    """
    # Datetime first so it sits at the top of the system-message stack.
    # Mirrors what node_datetime does for the non-streaming graph.
    msgs = [datetime_system_message(), *messages]
    if memory_enabled and user_id.strip():
        hits = await recall_for_request(
            tools, http=http, user_id=user_id, messages=messages,
            top_k=memory_top_k, timeout_s=memory_timeout_s,
        )
        include_store_hint = (
            model_tools is not None and MEMORY_STORE_TOOL in model_tools.by_name
        )
        sys_msg = memory_system_message(
            hits, user_id=user_id, include_store_hint=include_store_hint, cfg=cfg,
        )
        chat_history_available = (
            model_tools is not None and "chat_history_search" in model_tools.by_name
        )
        composed = compose_system_messages(
            memory_hint=sys_msg,
            chat_history_guidance=chat_history_available,
        )
        if composed:
            msgs = [msgs[0], *composed, *messages]

    return msgs


async def _phase_thinking(
    *, ollama, tools, http, model_tools, user_id: str, messages,
    memory_enabled, memory_top_k, memory_timeout_s,
    planning_enabled, planning_min_tokens, planning_max_subtasks,
    prompt_tokens, router_cfg, cfg=None, gate=None,
):
    """Run datetime injection + memory recall + planner. Returns (messages_with_context, subtasks).

    Used by streaming Deep and Research. Context preparation is shared
    with plain Fast streams. Mirrors the non-streaming graph's
    `node_datetime` → `node_memory_recall` → planner sequence in
    `pipeline/graph.py`. Both paths call the same underlying helpers
    (`datetime_system_message`, `recall_for_request`, `memory_system_message`,
    `compose_system_messages`, `planner_plan`) in the same order; only the
    orchestration shape differs (graph nodes pass state in/out, this returns
    a tuple). If you add a new context-injection step here, add the matching
    node in `pipeline/graph.py` too — otherwise streaming-deep and
    non-streaming runs will silently disagree.
    """
    msgs = await _prepare_stream_context(
        tools=tools, http=http, model_tools=model_tools,
        user_id=user_id, messages=messages,
        memory_enabled=memory_enabled, memory_top_k=memory_top_k,
        memory_timeout_s=memory_timeout_s, cfg=cfg,
    )

    subtasks: list[str] = []
    if planning_enabled and prompt_tokens >= planning_min_tokens:
        user_text = last_user_text(messages)
        subtasks = await planner_plan(
            ollama,
            planner_model=router_cfg.get("model", DEFAULT_ROUTER_MODEL),
            user_text=user_text,
            timeout_s=float(router_cfg.get("timeout_s", 20)),
            max_subtasks=planning_max_subtasks,
            cfg=cfg,
            gate=gate,
            user_id=user_id or None,
        )
    return msgs, subtasks


async def _phase_dispatch(
    *, cfg, ollama, registry, health, gate,
    pool_key, task, messages, subtasks, options,
    timeout_s, max_workers_cloud,
    tools, tool_capable_models,
    react_max_rounds, react_compress_after,
    react_max_tool_chars, react_dispatch_timeout_s,
    react_compress_keep_last, react_max_web_searches,
    user_id, tool_observer, ticker: PhaseTicker,
):
    """Run the panel and feed per-worker results to the ticker. Returns drafts."""
    drafts: list[dict[str, Any]] = []
    async for evt in run_panel_streaming(
        cfg, ollama, registry, health, gate,
        pool_key=pool_key, task=task, messages=messages,
        subtasks=subtasks, options=options,
        timeout_s=timeout_s, max_workers_cloud=max_workers_cloud,
        tools=tools, tool_capable_models=tool_capable_models,
        react_max_rounds=react_max_rounds,
        react_compress_after=react_compress_after,
        react_max_tool_chars=react_max_tool_chars,
        react_dispatch_timeout_s=react_dispatch_timeout_s,
        react_compress_keep_last=react_compress_keep_last,
        react_max_web_searches=react_max_web_searches,
        user_id=user_id,
        tool_observer=tool_observer,
    ):
        if evt["type"] == "worker_done":
            ticker.append_tail(worker_ok(evt["model"]) if evt["ok"] else worker_fail(evt["model"]))
        elif evt["type"] == "final":
            drafts = list(evt["drafts"])
    return drafts
