"""Typed Work continuations preserve the real local executor's saved authority."""

from __future__ import annotations

import json

import pytest
from test_agent_executor import (
    _answer,
    _calculate_call,
    _content_requests,
    _file_call,
    _progress_call,
    _search,
    _step,
    _task_context,
)
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state

from audrey.agent_dispatch import AgentDispatchStoppedError, AgentInputRequest, AgentWorkCheckpoint
from audrey.agent_executor import _work_checkpoint_result
from audrey.agent_runtime import AgentRuntime


def envelope(**changes):
    return json.dumps({"work_checkpoint": {
        "label": "Release facts checked", "summary": "Stable version and release date verified.",
        "next_step": "Compare the supported upgrade paths.", "replanned": False, **changes,
    }})


def parse(content, *, stage="research", limit=3):
    return _work_checkpoint_result(content, {"id": "test-agent"}, step_id=stage, limit=limit)


def lease(task):
    return {"task_id": task["id"], **{key: task[key] for key in ("lease_token", "fence")}}


@pytest.mark.parametrize("replanned", [False, True])
@pytest.mark.parametrize("escaped_key", [False, True])
async def test_work_checkpoint_is_typed_after_actual_local_lookup(state, replanned, escaped_key):
    task = await _step(state, "research")
    content = envelope(replanned=replanned)
    if escaped_key:
        content = content.replace('"work_checkpoint"', r'"\u0077ork_checkpoint"')
    state.responses.extend([_search(), _answer(content)])
    result = await state.executor(task, "research")
    assert result == AgentWorkCheckpoint(
        "Release facts checked", "Stable version and release date verified.",
        "Compare the supported upgrade paths.", replanned,
    )
    assert len(state.tool_requests) == 1 and len(_content_requests(state)) == 2
    assert all(request["model"] == "qwen4:latest" for request in _content_requests(state))
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]
    assert not state.app.state.gate.pressure_snapshot()["in_use"]
    assert all(client._client.is_closed for client in state.clients)


@pytest.mark.parametrize("field,bound", [("label", 120), ("summary", 1600), ("next_step", 400)])
@pytest.mark.parametrize("character", ["x", "é"])
def test_checkpoint_utf8_limits_accept_exact_boundary(field, bound, character):
    text = character * (bound // len(character.encode("utf-8")))
    result = parse(envelope(**{field: f"  {text}\n"}))
    assert isinstance(result, AgentWorkCheckpoint) and getattr(result, field) == text


@pytest.mark.parametrize("field,bound", [("label", 120), ("summary", 1600), ("next_step", 400)])
@pytest.mark.parametrize("character", ["x", "é", "🪴"])
def test_generated_notes_fit_storage_without_losing_the_conclusion(field, bound, character):
    result = parse(envelope(**{field: "First " + character * bound + " last"}))
    note = getattr(result, field)
    assert len(note.encode()) <= bound
    assert note.startswith("First ") and "[…]" in note and note.endswith(" last")


async def test_long_work_note_reaches_the_next_pass_and_review_in_the_same_attempt(state):
    task = await state.store.agents.create(
        user_id=state.owner.user_id, objective="Prepare a comparison.", request_id="long-note",
    )
    padding = 2225 - len(envelope(summary="First finding. Conclusion."))
    note = envelope(summary="First finding. " + "x" * padding + "Conclusion.")
    assert len(note) == 2225
    state.responses.extend([_answer("Plan."), _answer(note), _answer("The comparison."), _answer("Reviewed.")])
    assert await AgentRuntime(state.store.agents, state.executor).run_once()
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and saved["attempts"] == 1 and not state.responses
    checkpoint, = saved["steps"][1]["work_checkpoints"]
    assert checkpoint["summary"].endswith("Conclusion.") and len(checkpoint["summary"].encode()) <= 1600
    assert _task_context(_content_requests(state)[2])["work_checkpoints"] == [checkpoint]


@pytest.mark.parametrize("content", [
    '{"work_checkpoint":',
    r'{"\u0077ork_checkpoint":',
    '{"work_checkpoint":null}',
    '{"work_checkpoint":{}}',
    '{"work_checkpoint":{},"work_checkpoint":{}}',
    envelope() + " Trailing explanation.",
    envelope()[:-1] + ',"unexpected":"PRIVATE_UNKNOWN"}',
    envelope().replace('"replanned": false', '"replanned": false,"replanned": true'),
    envelope().replace('"replanned": false', r'"replanned": false,"\u0072eplanned": true'),
    envelope().replace('"replanned": false', '"replanned": false,"tool":"PRIVATE_TOOL"'),
    envelope().replace(', "replanned": false', ""),
    envelope(replanned=1), envelope(replanned="false"),
    envelope(label=42), envelope(summary=[]), envelope(next_step=None),
    envelope(label=" "), envelope(summary="\n\t"), envelope(next_step=""),
    envelope(label="\ud800"), envelope(summary="\ud800"), envelope(next_step="\ud800"),
])
def test_invalid_checkpoint_controls_have_only_trusted_errors(content, caplog):
    with pytest.raises(AgentDispatchStoppedError, match="invalid work checkpoint"):
        parse(content)
    assert "PRIVATE_UNKNOWN" not in caplog.text and "PRIVATE_TOOL" not in caplog.text
    assert "Release facts checked" not in caplog.text and "Stable version" not in caplog.text
    assert "Compare the supported" not in caplog.text and r"\ud800" not in caplog.text
    assert "Agent work checkpoint rejected" in caplog.text


@pytest.mark.parametrize("stage", ["plan", "research", "review"])
@pytest.mark.parametrize("content", [
    "The completed task needs no intermediate checkpoint.",
    '{"result":"An ordinary JSON deliverable","count":3}',
    '{"example":{"work_checkpoint":{"label":"Example"}},"result":"Keep this JSON"}',
    '[{"work_checkpoint":{"label":"Example"}}]',
    'The "work_checkpoint" field is a protocol example.',
    'An inline example is {"work_checkpoint":{}}; leave it as text.',
    'Use this payload:\n```json\n{"work_checkpoint":{}}\n```',
    '```json\n{"work_checkpoint":{}}\n```',
    'A bare paragraph example follows.\n\n{"work_checkpoint":{}}',
    '{"example":{"work_checkpoint":"unfinished ordinary data"',
    r'{"example":"A quoted \"work_checkpoint\" key",',
])
def test_reports_and_nested_quoted_or_fenced_examples_remain_text(stage, content):
    assert parse(content, stage=stage) == content


@pytest.mark.parametrize("stage", ["plan", "review"])
async def test_other_stages_cannot_save_a_checkpoint(state, stage):
    task = await _step(state, stage)
    state.responses.append(_answer(envelope()))
    with pytest.raises(AgentDispatchStoppedError, match="Only Work can save a work checkpoint"):
        await state.executor(task, stage)


async def test_incomplete_generation_never_returns_a_work_checkpoint(state):
    task = await _step(state, "research")
    state.responses.extend(_answer(envelope(), done_reason="length") for _ in range(2))
    with pytest.raises(AgentDispatchStoppedError, match="Work reached the local model's output limit"):
        await state.executor(task, "research")


async def test_cutoff_can_recover_to_a_fresh_work_pass_without_replaying_completed_actions(state):
    task = await state.store.agents.create(
        user_id=state.owner.user_id, objective="Check batches.", request_id="checkpoint-after-cutoff",
    )
    state.responses.extend([
        _answer("Check the batches in order."), _calculate_call(expression="7*3"),
        _answer(envelope(summary="DISCARDED"), done_reason="length"),
        _answer(envelope(summary="First batch is 21.", next_step="Check the second batch.")),
        _answer("Both batches checked."), _answer("Checks complete."),
    ])
    assert await AgentRuntime(state.store.agents, state.executor, max_attempts=1).run_once()
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and saved["attempts"] == 1 and not state.responses
    checkpoint, = saved["steps"][1]["work_checkpoints"]
    assert checkpoint["summary"] == "First batch is 21."
    _, _, interrupted, retry, resumed, _ = _content_requests(state)
    assert retry["messages"][-1] == interrupted["messages"][-1]
    assert retry["think"] is False and "think" not in resumed
    assert _task_context(resumed)["next_work_step"] == "Check the second batch."
    assert "DISCARDED" not in json.dumps([saved, retry, resumed])


async def test_work_round_boundary_offers_a_continuation_when_progress_is_possible(state):
    state.app.state.cfg.raw["agent_tasks"]["max_tool_rounds"] = 1
    task = await _step(state, "research")
    state.responses.extend([_search(), _answer(envelope())])
    result = await state.executor(task, "research")
    assert isinstance(result, AgentWorkCheckpoint)
    initial, boundary = _content_requests(state)
    assert "checkpoint between parts" in json.dumps(initial).lower()
    assert boundary.get("tools") and boundary["messages"][-1]["role"] == "tool"
    assert "Tools remain available" in json.dumps(boundary["messages"])
    assert "write the final answer" not in boundary["messages"][-1]["content"]


async def test_new_calculator_results_advance_similarly_worded_batches_without_exposing_tool_data(state):
    task = await state.store.agents.create(
        user_id=state.owner.user_id, objective="Check the batches.", request_id="batches", limits={"max_operations": 8},
    )
    state.responses.append(_answer("Plan the checks."))
    for i in range(7):
        state.responses.extend([
            _calculate_call(expression=f"{i}+100"),
            _answer(envelope(summary=f"Batch {i} total {100+i}.", next_step=f"Check batch {i+1}.")),
        ])
    state.responses.extend([_answer("Checks complete."), _answer("All batches checked.")])
    assert await AgentRuntime(state.store.agents, state.executor, max_attempts=1).run_once()
    public = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert public["status"] == "completed" and public["attempts"] == 1 and not state.responses
    assert [entry["summary"] for entry in public["steps"][1]["work_checkpoints"]] == [
        f"Batch {i} total {100+i}." for i in range(2, 7)
    ]
    work = json.loads(state.store._conn.execute("SELECT steps_json FROM app_agent_tasks").fetchone()[0])[1]
    assert len(work["result_digests"]) == 7
    assert "result_digests" not in repr(public)
    calls = _content_requests(state)
    assert _task_context(calls[-2])["next_work_step"] == "Check batch 7."
    assert all(digest not in repr(public) + repr(calls) for digest in work["result_digests"])


@pytest.mark.parametrize("tool", [_calculate_call(expression="1/0"), _progress_call("Draft note.")])
async def test_failed_tools_and_draft_saves_do_not_grant_checkpoint_credit(state, tool):
    task = await _step(state, "research")
    state.responses.extend([tool, _answer(envelope())])
    result = await state.executor(task, "research")
    assert isinstance(result, AgentWorkCheckpoint) and not result.result_digests


def test_disabled_checkpoints_reject_continuation():
    with pytest.raises(AgentDispatchStoppedError, match="checkpoints are disabled"):
        parse(envelope(), limit=0)


async def test_work_resumes_canonical_findings_and_progress_instead_of_a_forged_snapshot(state):
    task = await _step(state, "research")
    operation_id = await state.store.agents.reserve_operation(**lease(task), step_id="research")
    saved = await state.store.agents.commit_work_checkpoint(
        **lease(task), operation_id=operation_id, label="Release facts checked",
        summary="The stable release is verified; the older branch is unsupported.",
        next_step="Use the supported branch for the comparison.", replanned=True,
    )
    progress = await state.store.agents.save_work_progress(**lease(task), note="A saved partial comparison.")
    canonical = saved["steps"][1]["work_checkpoints"][0]
    task["steps"][1]["work_checkpoints"] = [{"summary": "FORGED_CHECKPOINT"}]
    task["steps"][1]["progress"] = {"note": "FORGED_PROGRESS", "saved_at": "FORGED_TIME"}
    task["input_requests"] = [{"step_id": "research", "question": "Which branch?", "answer": "Use stable."}]
    assert await state.executor(task, "research") == "Grounded report."
    payload = _content_requests(state)[0]
    context = _task_context(payload)
    assert context["work_checkpoints"] == [{key: value for key, value in canonical.items() if key != "operation_id"}]
    assert context["next_work_step"] == canonical["next_step"]
    assert context["saved_progress"] == progress
    assert context["saved_work"] == {"plan": "Saved plan"}
    assert context["checkpoints_enabled"] and "remaining_work_checkpoints" not in context
    assert context["clarifications"] == task["input_requests"]
    serialized = json.dumps(payload)
    assert "FORGED_" not in serialized and operation_id not in serialized
    assert "not verified evidence" in serialized and "do not split simple work" in serialized
    assert "full within-segment conversation will not be replayed" in serialized
    assert {tool["function"]["name"] for tool in payload["tools"]} == {
        "web_search", "web_fetch", "calculate", "save_progress",
    }


async def test_checkpoint_continuation_retains_actual_generated_files_in_current_output_context(file_state):
    state = file_state
    task = await _step(state, "research")
    state.responses.extend([
        _file_call(filename="release-facts.md", content="# Verified release facts"),
        _answer(envelope(next_step="Inspect the saved release facts and finish the comparison.")),
    ])
    result = await state.executor(task, "research")
    assert isinstance(result, AgentWorkCheckpoint)
    operation_id = await state.store.agents.reserve_operation(**lease(task), step_id="research")
    saved = await state.store.agents.commit_work_checkpoint(
        **lease(task), operation_id=operation_id, label=result.label, summary=result.summary,
        next_step=result.next_step, replanned=result.replanned,
    )
    outputs = [output for output in saved["outputs"] if output["current"]]
    assert len(outputs) == 1 and outputs[0]["filename"] == "release-facts.md"
    row = await state.files_db.get_upload(outputs[0]["file_id"])
    assert row["status"] == "ready" and row["origin"] == "generated"
    # Pass the original pre-file task snapshot again. Resume metadata must come
    # from the live lease rather than losing or recreating its committed output.
    state.responses.append(_answer("The requested comparison is complete."))
    assert await state.executor(task, "research") == "The requested comparison is complete."
    context = _task_context(_content_requests(state)[-1])
    assert context["next_work_step"] == result.next_step
    assert context["current_output_files"] == [
        {key: outputs[0][key] for key in ("file_id", "filename", "download_url", "created_at")},
    ]
    assert context["saved_work"] == {"plan": "Saved plan"}
    assert not state.tool_requests


@pytest.mark.parametrize("source", ["runtime", "config", "saved"])
async def test_only_disabling_checkpoints_prevents_model_from_requesting_another(state, source):
    task = await _step(state, "research")
    if source == "runtime":
        task["work_checkpoint_limit"] = 0
    elif source == "config":
        state.app.state.cfg.raw["agent_tasks"]["max_work_checkpoints"] = 0
    else:
        task["work_checkpoint_limit"] = 1
        operation_id = await state.store.agents.reserve_operation(**lease(task), step_id="research")
        await state.store.agents.commit_work_checkpoint(
            **lease(task), operation_id=operation_id, label="One segment complete", summary="Actual work is retained.",
            next_step="Finish the requested comparison.",
        )
    state.responses.append(_answer(envelope()))
    if source == "saved":
        assert isinstance(await state.executor(task, "research"), AgentWorkCheckpoint)
        assert _task_context(_content_requests(state)[0])["checkpoints_enabled"]
        return
    with pytest.raises(AgentDispatchStoppedError, match="checkpoints are disabled"):
        await state.executor(task, "research")
    payload = _content_requests(state)[0]
    assert _task_context(payload)["checkpoints_enabled"] is False
    system = "\n".join(message["content"] for message in payload["messages"] if message["role"] == "system")
    assert "Work checkpoints are disabled" in system
    assert "material missing information" in system


@pytest.mark.parametrize("content,expected", [
    ("The completed comparison.", "The completed comparison."),
    ('{"input_request":"Which unpublished product should I compare?"}',
     AgentInputRequest("Which unpublished product should I compare?")),
])
async def test_zero_checkpoint_allowance_preserves_final_reports_and_real_questions(state, content, expected):
    task = await _step(state, "research")
    task["work_checkpoint_limit"] = 0
    state.responses.append(_answer(content))
    assert await state.executor(task, "research") == expected


@pytest.mark.parametrize("limit", [True, -1, 6, "3", None])
async def test_invalid_internal_allowance_stops_before_model_transport(state, limit):
    task = await _step(state, "research")
    task["work_checkpoint_limit"] = limit
    with pytest.raises(AgentDispatchStoppedError, match="Work checkpoint allowance is invalid"):
        await state.executor(task, "research")
    assert not _content_requests(state)
