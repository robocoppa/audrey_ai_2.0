"""Tests for the ReAct helper bits (history compression).

The `run_react` loop itself is integration-shaped (network, model,
gate) and would need heavy mocking. The helpers it uses are pure
functions — that's what we pin here.

What this file covers:
  - `_compress_history(keep_last_round=N)` keeps N tool messages verbatim,
    favoring usable evidence before recency, and stubs the remainder. Pins behavior across
    multiple values of N so a future tuning change to the
    `agentic.react.compress_keep_last` knob is testable in code.
  - The stub names the tool and reads as a *compaction*, not a failed or
    empty search (a model that quotes it must not narrate a grounding failure).
  - Non-tool messages (user, assistant, system) are preserved as-is.
"""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from audrey.pipeline.react import (
    _MAX_RETRIEVED,
    _WEB_SEARCH_BUDGET_STUB,
    _compress_history,
    _context_census,
    _dispatch_observed,
    _observed_evidence,
    _retrieved_sources,
    _summarize_tool_message,
    _without_web_search,
    run_react,
)
from audrey.pipeline.run_events import RunEvent, RunEventEmitter, dump_run_event
from audrey.pipeline.run_observations import RunEventToolObserver
from audrey.tools.discovery import ToolRegistry, ToolSpec
from audrey.tools.dispatch import ToolResult


def _tool_msg(name: str, content: str) -> dict:
    return {"role": "tool", "name": name, "content": content}


# ─── _compress_history ────────────────────────────────────────────────


def test_compress_history_keeps_only_last_n_tool_messages():
    convo = [
        {"role": "user", "content": "hi"},
        _tool_msg("web_search", "old1"),
        _tool_msg("kb_search", "old2"),
        _tool_msg("memory_search", "newest"),
        {"role": "assistant", "content": "thinking..."},
    ]
    out = _compress_history(convo, keep_last_round=1)
    # The two older tool messages become summary stubs, still role=tool —
    # a stub with role=system is a mid-conversation system message, which
    # Ollama's qwen3-family renderer rejects outright (2026-08-17).
    assert out[0] == {"role": "user", "content": "hi"}
    assert out[1]["role"] == "tool" and "web_search" in out[1]["content"]
    assert out[2]["role"] == "tool" and "kb_search" in out[2]["content"]
    # The newest tool message is preserved verbatim.
    assert out[3] == {"role": "tool", "name": "memory_search", "content": "newest"}
    # Non-tool tail stays as-is.
    assert out[4] == {"role": "assistant", "content": "thinking..."}


def test_compress_history_keep_last_round_two():
    """When keep_last_round=2, the two most recent tool messages stay
    verbatim. Pins the config knob `compress_keep_last` to actually
    change behavior."""
    convo = [
        _tool_msg("web_search", "old"),
        _tool_msg("kb_search", "mid"),
        _tool_msg("memory_search", "newest"),
    ]
    out = _compress_history(convo, keep_last_round=2)
    # Old → stub; mid + newest → verbatim.
    assert out[0]["role"] == "tool" and "web_search" in out[0]["content"]
    assert out[1] == {"role": "tool", "name": "kb_search", "content": "mid"}
    assert out[2] == {"role": "tool", "name": "memory_search", "content": "newest"}


def test_compress_history_keep_zero_is_a_no_op_today():
    """Regression-only test: `keep_last_round=0` is not a recommended value.
    It no-ops via an explicit `<= 0` guard in the helper. (Before the
    2026-07-21 rewrite this fell out *accidentally* from `tool_indices[-0]`
    evaluating to `tool_indices[0]`; the guard makes it intentional.)
    Sensible values are ≥1; to wipe tool history aggressively, lower
    `compress_after_round` instead.

    This test exists as a tripwire — if someone drops the guard while
    refactoring, 0 would start stubbing *every* tool message, and the config
    doc note in `config.yaml` should be revisited."""
    convo = [
        _tool_msg("web_search", "a"),
        _tool_msg("kb_search", "b"),
    ]
    out = _compress_history(convo, keep_last_round=0)
    assert out == convo  # current behavior: no compression at 0


def test_compress_history_evicts_failures_before_successful_searches():
    """A failed tool call must never displace a successful `web_search`.

    The failures here are the two MOST RECENT messages, so a purely
    recency-based policy would keep them and stub both searches — exactly the
    2026-07-21 production failure, where a worker kept two failed `web_fetch`
    calls, lost all four of its searches, and then reported that its searches
    "returned empty results"."""
    err = json.dumps({"error": "http_502", "detail": "bad gateway"})
    convo = [
        _tool_msg("web_search", "grounding one"),
        _tool_msg("web_search", "grounding two"),
        _tool_msg("web_fetch", err),
        _tool_msg("web_fetch", err),
    ]
    out = _compress_history(convo, keep_last_round=2)
    # Both successful searches survive verbatim despite being oldest.
    assert out[0] == convo[0]
    assert out[1] == convo[1]
    # Both failures are stubbed despite being newest.
    assert out[2]["role"] == "tool" and "web_fetch" in out[2]["content"]
    assert out[3]["role"] == "tool" and "web_fetch" in out[3]["content"]


def test_compress_history_keeps_real_results_ahead_of_newer_budget_notes():
    convo = [
        {**_tool_msg("web_search", f"evidence {i}"), "tool_call_id": f"call-{i}"}
        for i in range(3)
    ] + [
        {**_tool_msg("web_search", _WEB_SEARCH_BUDGET_STUB), "tool_call_id": f"budget-{i}"}
        for i in range(2)
    ]
    out = _compress_history(convo, keep_last_round=4)

    assert out[:3] == convo[:3]
    assert out[3]["content"].startswith("[history compacted:")
    assert out[4] == convo[4]  # The kept note retains its exact safe wording.
    assert [m["tool_call_id"] for m in out] == [m["tool_call_id"] for m in convo]
    assert all(m["role"] == "tool" and m["name"] == "web_search" for m in out)
    assert convo[3]["content"] == _WEB_SEARCH_BUDGET_STUB  # Input unchanged.


def test_repeated_compaction_never_promotes_prior_stubs_above_real_results():
    convo = [
        _tool_msg("web_search", f"evidence {i}") for i in range(3)
    ] + [
        _tool_msg("web_search", _WEB_SEARCH_BUDGET_STUB),
        _tool_msg("web_fetch", json.dumps({"error": "http_502"})),
    ]
    first = _compress_history(convo, keep_last_round=3)
    assert first[:3] == convo[:3]
    assert all(m["content"].startswith("[history compacted:") for m in first[3:])
    assert _compress_history(first, keep_last_round=3) == first

    # A later small budget or final-answer pass still favors actual evidence.
    smaller = _compress_history(first, keep_last_round=2)
    assert smaller[1:3] == convo[1:3]
    assert _compress_history(smaller, keep_last_round=2) == smaller


def test_existing_stubs_do_not_displace_failure_details_either():
    failed = _tool_msg("web_fetch", json.dumps({"error": "http_502"}))
    stub = _tool_msg("web_fetch", _summarize_tool_message(failed))
    assert _compress_history([failed, stub], keep_last_round=1) == [failed, stub]


def test_compress_history_recency_still_decides_among_successes():
    """The error tier must not disturb ordinary recency behavior when every
    tool message succeeded — pins that the new tier is additive."""
    convo = [
        _tool_msg("web_search", "oldest"),
        _tool_msg("kb_search", "middle"),
        _tool_msg("memory_search", "newest"),
    ]
    out = _compress_history(convo, keep_last_round=2)
    assert out[0]["role"] == "tool"            # oldest stubbed
    assert out[1] == convo[1]
    assert out[2] == convo[2]


def test_compress_history_does_nothing_when_count_below_threshold():
    """When the number of tool messages is at or below `keep_last_round`,
    no compression happens — the convo is returned unchanged."""
    convo = [
        {"role": "user", "content": "hi"},
        _tool_msg("web_search", "a"),
    ]
    out = _compress_history(convo, keep_last_round=1)
    assert out == convo


def test_compress_history_preserves_message_order():
    convo = [
        {"role": "system", "content": "context"},
        _tool_msg("web_search", "old"),
        {"role": "assistant", "content": "after old"},
        _tool_msg("kb_search", "newest"),
    ]
    out = _compress_history(convo, keep_last_round=1)
    # Order preserved; only the old tool message is stubbed.
    assert [m["role"] for m in out] == ["system", "tool", "assistant", "tool"]
    assert out[1]["content"].startswith("[history compacted:")


def test_a_stub_never_introduces_a_mid_conversation_system_message():
    """⚠️ The 2026-08-17 regression, pinned. The stub used to carry
    `role: "system"`, which put a system message after a user turn — and
    Ollama's qwen3-family renderer rejects that at render time with
    `500 {"error":"system message must be at the beginning"}`. Nothing is
    generated, so the worker reads as silent rather than broken: it cost
    `qwen3.8:latest` every draft it attempted across three eval runs.

    Asserted on the ROLE rather than on the error, because the error only
    appears against a real Ollama and only for models whose renderer enforces
    it — the ones that tolerate it today are free to stop tomorrow."""
    convo = [
        {"role": "system", "content": "you are a worker"},
        {"role": "user", "content": "question"},
        _tool_msg("web_search", "old"),
        _tool_msg("web_search", "newer"),
    ]
    out = _compress_history(convo, keep_last_round=1)
    assert any(m["content"].startswith("[history compacted:") for m in out)
    for i, m in enumerate(out):
        if m["role"] == "system":
            assert i == 0, f"system message at index {i}: {m}"


def test_a_stub_keeps_the_tool_name_it_replaced():
    """`{**m}` carries `name`/`tool_call_id` through, so the stub stays a
    well-formed tool message — Ollama pairs tool replies to their calls."""
    convo = [_tool_msg("get_file_text", "page one"),
             _tool_msg("get_file_text", "page two")]
    stub = _compress_history(convo, keep_last_round=1)[0]
    assert stub["role"] == "tool" and stub["name"] == "get_file_text"


# ─── _summarize_tool_message ──────────────────────────────────────────


# ─── _context_census (the diagnostic, 2026-08-12) ──────────────────────
#
# ⚠️ Written because fourteen A-B runs were diagnosed entirely from ANSWERS,
# and an answer cannot distinguish a model inventing "I only have a partial
# excerpt" from a model correctly describing a context compaction had already
# thinned. This line settles that in one run.


def test_context_census_counts_live_results_and_stubs():
    """The shape a paging turn actually arrives in: three `get_file_text`
    calls, one surviving. That is what the model writes its answer from."""
    convo = [
        {"role": "user", "content": "give me the transcript"},
        _tool_msg("get_file_text", "page one"),
        _tool_msg("get_file_text", "page two"),
        _tool_msg("get_file_text", "page three"),
    ]
    census = _context_census(_compress_history(convo, keep_last_round=1))
    assert "compacted_out=2" in census
    assert census.count("get_file_text:") == 1     # one live result left
    assert "get_file_text:10" in census            # len("page three")


def test_context_census_reports_total_conversation_size():
    """⚠️ Nothing in this repo sets `num_ctx`, so Ollama's per-model default
    applies and an over-long conversation is truncated FROM THE FRONT, taking
    the system prompt with it. Raising `compress_keep_last` trades one failure
    for that one, so the census has to make the size visible."""
    convo = [{"role": "system", "content": "x" * 100},
             _tool_msg("kb_search", "y" * 250)]
    assert "convo_chars=350" in _context_census(convo)


def test_context_census_survives_an_empty_conversation():
    census = _context_census([])
    assert "live_tool_results=[-]" in census and "compacted_out=0" in census


def test_the_stub_is_what_the_census_counts():
    """Coupled on purpose: the census identifies a compacted message by the
    stub's opening text, so a reworded stub must not silently zero the count."""
    stub = _summarize_tool_message(_tool_msg("get_file_text", "x"))
    assert stub.startswith("[history compacted:")
    assert "compacted_out=1" in _context_census(
        [{"role": "system", "content": stub}])


async def test_the_trace_fires_on_the_path_almost_every_turn_takes(
        fake_dispatch, caplog):
    """⚠️ The placement bug, caught live on 2026-08-12: the first census went
    only after the loop, on the `max_rounds`-exhausted path. That path is RARE
    — the normal exit is the model stopping tool calls and returning from
    INSIDE the loop — so a correctly instrumented run produced no `FINAL` line
    at all and looked broken.

    The `ANSWERED` census sits on that normal return, and its `convo` is
    exactly what produced the prose: compaction ran at the top of the
    iteration and nothing was appended after it.
    """
    ollama = _FakeOllama([
        {"message": {"tool_calls": [_call("kb_search", "a")]}},
        {"message": {"content": "done"}, "prompt_eval_count": 1, "eval_count": 1},
    ])
    with caplog.at_level(logging.INFO, logger="audrey.pipeline.react"):
        out = await run_react(
            ollama, _FakeHealth(), _registry_ws_kb(),
            model="m", messages=[{"role": "user", "content": "q"}],
            options={}, timeout_s=5, max_rounds=3, compress_after_round=99,
            max_tool_result_chars=1000, tool_dispatch_timeout_s=5,
            location="cloud", max_web_searches=3,
            cfg=SimpleNamespace(raw={"agentic": {"debug_context_trace": True}}),
        )
    assert out.content == "done"
    answered = [r.message for r in caplog.records if "ANSWERED" in r.message]
    assert len(answered) == 1, [r.message for r in caplog.records]
    # It reports the tool result that was live when the answer was written.
    assert "kb_search:" in answered[0]
    assert "compacted_out=0" in answered[0]
    # And no FINAL line, because max_rounds was never exhausted — the exact
    # shape that made the first version look like it had failed.
    assert not [r for r in caplog.records if "FINAL" in r.message]


async def test_the_trace_stays_silent_when_the_flag_is_off(fake_dispatch, caplog):
    """It ships dark. A diagnostic that logs unconditionally becomes noise
    nobody greps."""
    ollama = _FakeOllama([
        {"message": {"content": "done"}, "prompt_eval_count": 1, "eval_count": 1},
    ])
    with caplog.at_level(logging.INFO, logger="audrey.pipeline.react"):
        await run_react(
            ollama, _FakeHealth(), _registry_ws_kb(),
            model="m", messages=[{"role": "user", "content": "q"}],
            options={}, timeout_s=5, max_rounds=3, compress_after_round=99,
            max_tool_result_chars=1000, tool_dispatch_timeout_s=5,
            location="cloud", max_web_searches=3,
        )
    assert not [r for r in caplog.records if "context-trace" in r.message]


def test_summarize_tool_message_names_the_tool():
    msg = _tool_msg("kb_search", "x" * 7500)
    out = _summarize_tool_message(msg)
    assert "kb_search" in out


def test_summarize_tool_message_reads_as_compaction_not_failure():
    """The stub must not look like a failed/empty/elided search. A research
    worker that quotes its own compacted history narrated the old stub as
    "searches returned elided results" (the current-2025-recent regression).
    Pin the wording so that can't recur: it says "compacted", carries no
    misleading char count, and uses none of the failure-flavored words."""
    out = _summarize_tool_message(_tool_msg("web_search", "x" * 7500)).lower()
    assert "compact" in out
    assert "7500" not in out  # no count to misread as "thin results"
    for bad in ("elided", "error", "failed", "empty", "sparse"):
        assert bad not in out


def test_summarize_tool_message_handles_missing_fields():
    """Defensive against malformed history. Should not raise."""
    out = _summarize_tool_message({"role": "tool"})
    assert "?" in out  # falls back to "?" for missing name


# ─── web_search budget (max_web_searches) ─────────────────────────────
#
# Every dispatched web_search spends real provider quota (Brave), so the
# loop enforces a per-worker cap: over-budget calls get a budget-note tool
# message instead of a dispatch, and web_search stops being offered in
# later rounds. These tests drive run_react with a fake Ollama and a fake
# dispatcher — no network.


def _registry_ws_kb() -> ToolRegistry:
    mk = lambda n: ToolSpec(name=n, description=n,  # noqa: E731
                            parameters={"type": "object", "properties": {}},
                            server_url="http://unused", path=f"/{n}")
    return ToolRegistry(by_name={"web_search": mk("web_search"), "kb_search": mk("kb_search")})


def _call(name: str, cid: str) -> dict:
    return {"id": cid, "function": {"name": name, "arguments": {}}}


class _FakeHealth:
    def record_success(self, model): pass
    def record_failure(self, model, err): pass


class _FakeOllama:
    """Returns queued chat responses; records the kwargs of every call."""
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    async def chat(self, *, model, messages, options=None, tools=None, timeout_s=0, think=None):
        self.calls.append({"messages": list(messages), "tools": tools})
        return self.responses.pop(0)


@pytest.fixture
def fake_dispatch(monkeypatch):
    """Replace the real HTTP dispatcher; records dispatched tool names."""
    dispatched: list[str] = []

    async def _fake(http, registry, tc, *, max_result_chars, timeout_s, user_id=None):
        name = ((tc.get("function") or {}).get("name")) or "?"
        dispatched.append(name)
        return ToolResult(name=name, call_id=tc.get("id"),
                          content='{"ok": true}', elapsed_s=0.01, is_error=False)

    monkeypatch.setattr("audrey.pipeline.react.dispatch_one", _fake)
    return dispatched


async def test_continuation_retains_early_sources_and_keeps_the_search_quota(fake_dispatch):
    ollama = _FakeOllama([
        {"message": {"tool_calls": [_call("web_search", "source")]}},
        *({"message": {"tool_calls": [_call("kb_search", str(i))]}} for i in range(70)),
        {"message": {"tool_calls": [_call("web_search", "retry")]}},
        {"message": {"content": "done"}},
    ])
    body = json.dumps({"results": [{"title": "First source", "url": "https://example.org/first"}]})

    async def coordinate(batch, dispatch):
        if batch[0]["id"] == "source":
            return [ToolResult("web_search", "source", body, 0, False)]
        return [await dispatch(batch[0])]

    async def continue_tools(messages, tools, calls, results):
        return [messages[0], *messages[-2:]]

    out = await run_react(
        ollama, _FakeHealth(), _registry_ws_kb(),
        model="m", messages=[{"role": "user", "content": "q"}],
        options={}, timeout_s=5, max_rounds=2, compress_after_round=1,
        max_tool_result_chars=1000, tool_dispatch_timeout_s=5,
        max_web_searches=1, dispatch_batch=coordinate, continue_tools=continue_tools,
    )
    assert out.content == "done" and out.tool_rounds == 72
    assert out.retrieved == [{"title": "First source", "url": "https://example.org/first", "tool": "web_search"}]
    assert out.web_search_chars == len(body)
    assert fake_dispatch == ["kb_search"] * 70
    assert [r.call_id for r in out.tool_calls] == [str(i) for i in range(6, 70)]
    assert ollama.calls[-1]["messages"][-1]["content"] == _WEB_SEARCH_BUDGET_STUB
    assert [tool["function"]["name"] for tool in ollama.calls[-1]["tools"]] == ["kb_search"]


async def test_dispatch_batch_receives_only_allowed_calls_and_returns_results_to_the_model(fake_dispatch):
    calls = [_call("kb_search", "a"), _call("web_search", "b"), _call("web_search", "c")]
    ollama = _FakeOllama([
        {"message": {"tool_calls": calls}},
        {"message": {"tool_calls": [_call("web_search", "d")]}},
        {"message": {"content": "done"}},
    ])
    saved = ToolResult(name="kb_search", call_id="a", content='{"saved": true}', elapsed_s=0.1, is_error=False)

    async def coordinate(batch, dispatch):
        assert batch == calls[:2]
        return [saved, await dispatch(batch[1])]

    out = await run_react(
        ollama, _FakeHealth(), _registry_ws_kb(),
        model="m", messages=[{"role": "user", "content": "q"}],
        options={}, timeout_s=5, max_rounds=3, compress_after_round=99,
        max_tool_result_chars=1000, tool_dispatch_timeout_s=5,
        max_web_searches=1, dispatch_batch=coordinate,
    )
    assert fake_dispatch == ["web_search"]
    assert [r.call_id for r in out.tool_calls] == ["a", "b"]
    assert out.web_search_chars == len('{"ok": true}')
    messages = [m for m in ollama.calls[-1]["messages"] if m["role"] == "tool"]
    assert [(m["tool_call_id"], m["content"]) for m in messages] == [
        ("a", saved.content), ("b", '{"ok": true}'),
        ("c", _WEB_SEARCH_BUDGET_STUB), ("d", _WEB_SEARCH_BUDGET_STUB),
    ]


@pytest.mark.parametrize("handoff", [True, False])
async def test_partial_batch_never_replays_calls_or_continues_with_missing_results(fake_dispatch, handoff):
    ollama = _FakeOllama([{"message": {"tool_calls": [_call("kb_search", "a"), _call("web_search", "b")]}}])

    async def coordinate(batch, dispatch):
        first = await dispatch(batch[0])
        if handoff:
            raise RuntimeError("handoff")
        return [first]

    with pytest.raises(RuntimeError if handoff else ValueError, match="handoff" if handoff else "one result"):
        await run_react(
            ollama, _FakeHealth(), _registry_ws_kb(),
            model="m", messages=[{"role": "user", "content": "q"}],
            options={}, timeout_s=5, max_rounds=2, compress_after_round=99,
            max_tool_result_chars=1000, tool_dispatch_timeout_s=5,
            dispatch_batch=coordinate,
        )
    assert fake_dispatch == ["kb_search"]
    assert len(ollama.calls) == 1


async def test_default_dispatch_still_runs_tools_concurrently_in_call_order(monkeypatch):
    ollama = _FakeOllama([
        {"message": {"tool_calls": [_call("kb_search", "a"), _call("kb_search", "b")]}},
        {"message": {"content": "done"}},
    ])
    second_done = asyncio.Event()

    async def dispatch_one(http, registry, call, **kwargs):
        if call["id"] == "a":
            await asyncio.wait_for(second_done.wait(), timeout=1)
        else:
            second_done.set()
        return ToolResult(name="kb_search", call_id=call["id"], content="{}", elapsed_s=0, is_error=False)

    monkeypatch.setattr("audrey.pipeline.react.dispatch_one", dispatch_one)
    out = await run_react(
        ollama, _FakeHealth(), _registry_ws_kb(),
        model="m", messages=[{"role": "user", "content": "q"}],
        options={}, timeout_s=5, max_rounds=2, compress_after_round=99,
        max_tool_result_chars=1000, tool_dispatch_timeout_s=5,
    )
    assert [r.call_id for r in out.tool_calls] == ["a", "b"]


async def test_real_dispatch_projects_sanitized_tool_and_source_events(monkeypatch):
    result_body = json.dumps({
        "results": [{
            "title": "Coffee history",
            "url": "https://example.com/coffee",
            "snippet": "private-result-body",
        }],
        "provider_debug": "bearer secret-token",
    })

    async def _search(http, registry, tc, *, max_result_chars, timeout_s, user_id=None):
        return ToolResult(
            name="web_search",
            call_id=tc.get("id"),
            content=result_body,
            elapsed_s=0.01,
            is_error=False,
        )

    monkeypatch.setattr("audrey.pipeline.react.dispatch_one", _search)
    ollama = _FakeOllama([
        {"message": {"tool_calls": [{
            "id": "model-call-id",
            "function": {
                "name": "web_search",
                "arguments": {
                    "query": "coffee history",
                    "user": "forged@example.com",
                    "api_key": "secret-argument",
                },
            },
        }]}},
        {"message": {"content": "grounded answer"}},
    ])
    events: list[RunEvent] = []
    emitter = RunEventEmitter(
        run_id="run-react",
        conversation_id="conversation-react",
        assistant_message_id="message-react",
        mode="fast",
        virtual_model="audrey_fast",
        sink=events.append,
    )
    emitter.run_started()
    emitter.message_started()

    out = await run_react(
        ollama,
        _FakeHealth(),
        _registry_ws_kb(),
        model="m",
        messages=[{"role": "user", "content": "q"}],
        options={},
        timeout_s=5,
        max_rounds=2,
        compress_after_round=99,
        max_tool_result_chars=1000,
        tool_dispatch_timeout_s=5,
        location="cloud",
        max_web_searches=1,
        tool_observer=RunEventToolObserver(emitter),
    )
    emitter.message_finished(status="completed")
    emitter.run_finished(status="succeeded", concrete_model="m")

    assert out.content == "grounded answer"
    tool_types = [
        event.type for event in events
        if event.type.startswith("tool.") or event.type == "source.observed"
    ]
    assert tool_types == [
        "tool.started",
        "tool.arguments",
        "tool.finished",
        "source.observed",
    ]
    arguments = next(event for event in events if event.type == "tool.arguments")
    assert arguments.arguments == {
        "query": "coffee history",
        "user": "[redacted]",
        "api_key": "[redacted]",
    }
    source = next(event for event in events if event.type == "source.observed")
    assert (source.title, source.url, source.source_type) == (
        "Coffee history",
        "https://example.com/coffee",
        "web_search",
    )
    # ReAct still gives the model the complete tool body. Only the UI event
    # projection is redacted; observation must never weaken grounding.
    assert result_body in [
        message["content"]
        for message in ollama.calls[1]["messages"]
        if message.get("role") == "tool"
    ]
    wire = json.dumps([dump_run_event(event) for event in events])
    assert "private-result-body" not in wire
    assert "secret-token" not in wire
    assert "secret-argument" not in wire
    assert "forged@example.com" not in wire


async def test_web_search_cap_stubs_overflow_and_stops_offering(fake_dispatch):
    # Round 1: two web searches (budget 3 → both dispatch).
    # Round 2: two more web searches + one kb_search → one web dispatches
    #          (3rd), one is stubbed; kb_search always dispatches.
    # Round 3: model answers. Its chat call must no longer offer web_search.
    ollama = _FakeOllama([
        {"message": {"tool_calls": [_call("web_search", "a"), _call("web_search", "b")]}},
        {"message": {"tool_calls": [_call("web_search", "c"), _call("web_search", "d"),
                                    _call("kb_search", "e")]}},
        {"message": {"content": "final answer"}, "prompt_eval_count": 1, "eval_count": 1},
    ])
    out = await run_react(
        ollama, _FakeHealth(), _registry_ws_kb(),
        model="m", messages=[{"role": "user", "content": "q"}],
        options={}, timeout_s=5, max_rounds=3, compress_after_round=99,
        max_tool_result_chars=1000, tool_dispatch_timeout_s=5,
        location="cloud", max_web_searches=3,
    )
    assert out.content == "final answer"
    assert fake_dispatch == ["web_search", "web_search", "web_search", "kb_search"]
    # Footer data counts real dispatches only — the stub is not in tool_calls.
    assert len(out.tool_calls) == 4
    # web_search_chars sums ONLY successful web_search bodies (11 chars each,
    # '{"ok": true}'), not kb_search and not the budget-stubbed 4th web call:
    # 3 dispatched web_search × 11 = 33.
    assert out.web_search_chars == 3 * len('{"ok": true}')
    # The stubbed call got a budget-note tool message in the convo.
    round3_msgs = ollama.calls[2]["messages"]
    stubs = [m for m in round3_msgs if m.get("role") == "tool"
             and m.get("content") == _WEB_SEARCH_BUDGET_STUB]
    assert len(stubs) == 1
    # And round 3 no longer offers web_search (kb_search still offered).
    round3_tools = ollama.calls[2]["tools"]
    names = {((t.get("function") or {}).get("name")) for t in round3_tools}
    assert names == {"kb_search"}


async def test_web_search_cap_zero_means_unlimited(fake_dispatch):
    ollama = _FakeOllama([
        {"message": {"tool_calls": [_call("web_search", str(i)) for i in range(5)]}},
        {"message": {"content": "done"}},
    ])
    out = await run_react(
        ollama, _FakeHealth(), _registry_ws_kb(),
        model="m", messages=[{"role": "user", "content": "q"}],
        options={}, timeout_s=5, max_rounds=2, compress_after_round=99,
        max_tool_result_chars=1000, tool_dispatch_timeout_s=5,
        location="cloud", max_web_searches=0,
    )
    assert out.content == "done"
    assert fake_dispatch.count("web_search") == 5
    # Both rounds still offered the full toolset.
    for call in ollama.calls:
        names = {((t.get("function") or {}).get("name")) for t in call["tools"]}
        assert "web_search" in names


async def test_web_search_chars_excludes_failed_searches(monkeypatch):
    # A web_search that errors carried NO grounding to the model, so it must
    # not inflate web_search_chars — otherwise "retrieved but thin" and
    # "search failed" read the same in the trace. Here every dispatch errors.
    async def _fail(http, registry, tc, *, max_result_chars, timeout_s, user_id=None):
        name = ((tc.get("function") or {}).get("name")) or "?"
        return ToolResult(name=name, call_id=tc.get("id"),
                          content='{"error": "boom"}', elapsed_s=0.01, is_error=True)

    monkeypatch.setattr("audrey.pipeline.react.dispatch_one", _fail)
    ollama = _FakeOllama([
        {"message": {"tool_calls": [_call("web_search", "a"), _call("web_search", "b")]}},
        {"message": {"content": "done"}},
    ])
    out = await run_react(
        ollama, _FakeHealth(), _registry_ws_kb(),
        model="m", messages=[{"role": "user", "content": "q"}],
        options={}, timeout_s=5, max_rounds=2, compress_after_round=99,
        max_tool_result_chars=1000, tool_dispatch_timeout_s=5,
        location="cloud", max_web_searches=0,
    )
    assert out.web_search_chars == 0


def test_web_search_budget_stub_reads_as_limit_not_failure():
    """Same wording discipline as the compaction stub: a model quoting this
    must not narrate a FAILED search."""
    low = _WEB_SEARCH_BUDGET_STUB.lower()
    assert "limit" in low
    for bad in ("elided", "error", "failed", "empty", "sparse", "unavailable"):
        assert bad not in low


def test_without_web_search_filters_and_none_when_empty():
    ws = {"function": {"name": "web_search"}}
    kb = {"function": {"name": "kb_search"}}
    assert _without_web_search([ws, kb]) == [kb]
    assert _without_web_search([ws]) is None   # nothing left → None, not []
    assert _without_web_search(None) is None


def _tr(name, body, is_error=False):
    return ToolResult(name=name, call_id=None, content=json.dumps(body),
                      elapsed_s=0.1, is_error=is_error)


class TestRetrievedSources:
    """The URLs a worker actually fetched, carried out of the loop.

    These used to be discarded: `WorkerDraft.tool_calls` kept only
    `{name, elapsed_s, is_error}`, so the structuring pass had to recover them
    from the researcher's prose and models answered that by inventing ids.
    """

    def test_web_search_rows_are_collected_in_call_order(self):
        got = _retrieved_sources([
            _tr("web_search", {"results": [
                {"title": "A", "url": "https://a.example/"},
                {"title": "B", "url": "https://b.example/"},
            ]}),
            _tr("kb_search", {"results": [{"title": "C", "url": "kb://c"}]}),
        ])
        assert [r["url"] for r in got] == ["https://a.example/", "https://b.example/", "kb://c"]
        assert got[0] == {"title": "A", "url": "https://a.example/", "tool": "web_search"}

    def test_duplicate_urls_collapse(self):
        # Three researchers running near-identical queries is the normal case,
        # and a catalogue that repeats a URL invites two ids for one source —
        # which is the ambiguity this whole change exists to remove.
        got = _retrieved_sources([
            _tr("web_search", {"results": [{"title": "A", "url": "https://a.example/"}]}),
            _tr("web_search", {"results": [{"title": "A again", "url": "https://a.example/"}]}),
        ])
        assert len(got) == 1

    def test_failed_calls_contribute_nothing(self):
        assert _retrieved_sources([
            _tr("web_search", {"results": [{"title": "A", "url": "https://a.example/"}]},
                is_error=True),
        ]) == []

    def test_non_retrieval_tools_are_ignored(self):
        # ⚠️ Deliberate. A user's own files and memories are not citable sources,
        # and widening this would surface private content in an answer's Sources
        # list — a much worse failure than the one being fixed.
        assert _retrieved_sources([
            _tr("list_my_files", {"results": [{"title": "notes", "url": "file://notes"}]}),
            _tr("memory_recall", {"results": [{"title": "m", "url": "mem://1"}]}),
        ]) == []

    def test_unparseable_body_is_skipped_not_raised(self):
        # A body cut at `max_tool_result_chars` arrives as invalid JSON. The rest
        # of the catalogue is still worth having.
        bad = ToolResult(name="web_search", call_id=None, content='{"results": [{"url"',
                         elapsed_s=0.1, is_error=False)
        got = _retrieved_sources([
            bad,
            _tr("web_search", {"results": [{"title": "B", "url": "https://b.example/"}]}),
        ])
        assert [r["url"] for r in got] == ["https://b.example/"]

    def test_rows_without_a_url_are_dropped(self):
        got = _retrieved_sources([
            _tr("web_search", {"results": [{"title": "no url"}, {"title": "ok", "url": "https://o.example/"}]}),
        ])
        assert [r["url"] for r in got] == ["https://o.example/"]

    def test_catalogue_is_capped(self):
        rows = [{"title": f"t{i}", "url": f"https://e.example/{i}"} for i in range(_MAX_RETRIEVED + 25)]
        assert len(_retrieved_sources([_tr("web_search", {"results": rows})])) == _MAX_RETRIEVED


class TestRetrievedSourcesWebFetch:
    """A page the researcher FETCHED is stronger grounding than a search snippet.

    Leaving `web_fetch` out of the catalogue meant run `065953` dropped
    `rustsec.org` and the Tokio releases page from a ledger whose claims plainly
    rested on them — a search-only catalogue quietly punishes the worker that did
    the most thorough job."""

    def test_a_fetched_page_enters_the_catalogue(self):
        got = _retrieved_sources([
            _tr("web_fetch", {"url": "https://rustsec.org/advisories/RUSTSEC-2025-0052",
                              "text": "async-std has been discontinued"}),
        ])
        assert got == [{"title": "", "url": "https://rustsec.org/advisories/RUSTSEC-2025-0052",
                        "tool": "web_fetch"}]

    def test_the_final_url_after_redirects_is_what_counts(self):
        # web_fetch answers with the URL it landed on, which is the one the
        # researcher actually read and the one a reader should be sent to.
        got = _retrieved_sources([_tr("web_fetch", {"url": "https://example.com/final", "text": "x"})])
        assert got[0]["url"] == "https://example.com/final"

    def test_a_fetch_of_an_already_searched_url_does_not_duplicate(self):
        got = _retrieved_sources([
            _tr("web_search", {"results": [{"title": "A", "url": "https://a.example/"}]}),
            _tr("web_fetch", {"url": "https://a.example/", "text": "body"}),
        ])
        assert len(got) == 1
        assert got[0]["title"] == "A", "the search row's title must survive"

    def test_a_failed_fetch_contributes_nothing(self):
        assert _retrieved_sources([
            _tr("web_fetch", {"url": "https://a.example/", "text": ""}, is_error=True),
        ]) == []

    def test_a_fetch_with_no_url_is_skipped(self):
        assert _retrieved_sources([_tr("web_fetch", {"text": "orphan body"})]) == []


@pytest.mark.asyncio
async def test_observed_dispatch_emits_private_file_evidence(monkeypatch):
    async def fake_dispatch(*_args, **_kwargs):
        return _tr("get_file_text", {
            "filename": "inspection.pdf",
            "artifact": "document",
            "text": "private inspection contents",
            "offset": 0,
            "next_offset": None,
            "total_chars": 27,
        })

    monkeypatch.setattr("audrey.pipeline.react.dispatch_one", fake_dispatch)
    events: list[RunEvent] = []
    emitter = RunEventEmitter(
        run_id="run-file-evidence",
        conversation_id="conversation-file-evidence",
        assistant_message_id="message-file-evidence",
        mode="fast",
        virtual_model="audrey_fast",
        sink=events.append,
    )
    emitter.run_started()
    emitter.message_started()
    observer = RunEventToolObserver(emitter)

    await _dispatch_observed(
        http=object(),
        registry=object(),
        tool_call={
            "function": {
                "name": "get_file_text",
                "arguments": {"filename": "inspection.pdf", "artifact": "document"},
            },
        },
        max_result_chars=6_000,
        timeout_s=10,
        user_id="usr_owner",
        observer=observer,
    )

    sources = [event for event in events if event.type == "source.observed"]
    assert len(sources) == 1
    assert sources[0].title == "inspection.pdf · Document"
    assert sources[0].url == ""
    assert "private inspection contents" not in json.dumps(
        [dump_run_event(event) for event in events]
    )


class TestObservedEvidence:
    def test_kb_hits_emit_deduplicated_file_and_artifact_identities(self):
        got = _observed_evidence([_tr("kb_search", {"results": [
            {
                "filename": "Retirement meeting.opus",
                "artifact": "transcript",
                "text": "private first passage",
                "source": "/private/storage/file.transcript.txt",
            },
            {
                "filename": "Retirement meeting.opus",
                "artifact": "transcript",
                "text": "private second passage",
            },
            {
                "filename": "Retirement meeting.opus",
                "artifact": "summary",
                "text": "private summary",
            },
        ]})])

        assert got == [
            {
                "title": "Retirement meeting.opus · Transcript",
                "url": "",
                "tool": "kb_search",
                "identity": "file:retirement meeting.opus:transcript",
            },
            {
                "title": "Retirement meeting.opus · Summary",
                "url": "",
                "tool": "kb_search",
                "identity": "file:retirement meeting.opus:summary",
            },
        ]
        wire = json.dumps(got)
        assert "private first passage" not in wire
        assert "/private/storage" not in wire

    def test_file_reader_emits_the_exact_file_page_identity(self):
        got = _observed_evidence([_tr("get_file_text", {
            "filename": "inspection.pdf",
            "artifact": "document",
            "text": "private page contents",
            "offset": 0,
            "next_offset": None,
            "total_chars": 21,
        })])

        assert got == [{
            "title": "inspection.pdf · Document",
            "url": "",
            "tool": "get_file_text",
            "identity": "file:inspection.pdf:document",
        }]

    def test_catalogue_rows_and_global_kb_paths_are_not_evidence(self):
        got = _observed_evidence([
            _tr("list_my_files", {"files": [{"filename": "not-read.txt"}]}),
            _tr("kb_search", {"results": [{
                "source": "/internal/global/path.md",
                "text": "global passage without a public identity",
            }]}),
        ])

        assert got == []

    def test_web_sources_keep_the_existing_public_url_envelope(self):
        got = _observed_evidence([_tr("web_search", {"results": [{
            "title": "Official release",
            "url": "https://example.org/releases/latest",
            "snippet": "Version details",
        }]})])

        assert got == [{
            "title": "Official release",
            "url": "https://example.org/releases/latest",
            "tool": "web_search",
        }]


@pytest.mark.parametrize("tool", ["read_reference", "reference_search"])
@pytest.mark.parametrize("url", [
    "https://example.org/p17.pdf",
    "https://www.irs.gov.evil.example/p17.pdf",
    "http://www.irs.gov/pub/irs-pdf/p17.pdf",
])
def test_reference_provenance_keeps_official_https_source_restriction(tool, url):
    row = {"source_url": url, "page": 2, "text": "public passage"}
    body = {"results": [row]} if tool == "reference_search" else row
    assert _observed_evidence([_tr(tool, body)]) == []


@pytest.mark.parametrize("tool", ["read_reference", "reference_search"])
@pytest.mark.parametrize("page", [None, 0, -1, True, "2"])
def test_reference_provenance_requires_a_positive_integer_page(tool, page):
    row = {
        "source_url": "https://www.irs.gov/pub/irs-pdf/p17.pdf",
        "page": page,
        "text": "public passage",
    }
    body = {"results": [row]} if tool == "reference_search" else row
    assert _observed_evidence([_tr(tool, body)]) == []
