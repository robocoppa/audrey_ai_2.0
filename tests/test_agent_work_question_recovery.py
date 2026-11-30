"""A reported execution blocker becomes a saved question without trusting its claims."""

from __future__ import annotations

import json

import pytest
from test_agent_executor import _answer, _content_requests, _step, _task_context
from test_agent_executor import state as state

from audrey.agent_dispatch import AgentDispatchStoppedError, AgentInputRequest
from audrey.agent_executor import _reported_work_question
from audrey.agent_runtime import AgentRuntime
from audrey.pipeline.prompts import AGENT_PLAN_SYSTEM, AGENT_REVIEW_SYSTEM

QUESTION = "What is your approved spending ceiling for this purchase?"
OBJECTIVE = (
    "Check the supplied purchase subtotal. If it exceeds $130, save a Work checkpoint "
    "and ask for my approved spending ceiling before completing purchase-check.md."
)
REPORTED_BLOCKER = """**Subtotal: $131.00** — verified with the local calculator.

| Item         | Qty | Unit Price | Line Total  |
| :----------- | :-- | :--------- | :---------- |
| Soil         | 8   | $12.50     | $100.00     |
| Gloves       | 4   | $7.75      | $31.00      |
| **Subtotal** |     |            | **$131.00** |

The subtotal exceeds the $130 threshold, so the correct workflow triggered the conditional path:

1. ✅ Checkpoint **"Subtotal verified"** saved with the exact subtotal ($131.00) and the next action.
2. ✅ Question asked: *"What is your approved spending ceiling for this purchase?"*

**Remaining limitation:** `purchase-check.md` cannot be completed until you provide the approved spending ceiling. Once you reply with that figure, I will:

- Calculate the remaining budget (`ceiling − $131.00`) using the local calculator.
- Create `purchase-check.md` with the item totals, subtotal, ceiling, and remainder.

Please share the approved spending ceiling and I'll finalize the file."""


@pytest.mark.parametrize("marked_question", [
    f'2. ✅ Question asked: *"{QUESTION}"*',
    f'**Question:** {QUESTION}',
    f'- Question: **“{QUESTION}”**',
])
def test_exact_reported_blocker_recovers_one_marked_question(marked_question):
    content = REPORTED_BLOCKER.replace(f'2. ✅ Question asked: *"{QUESTION}"*', marked_question)
    assert _reported_work_question(content) == QUESTION


@pytest.mark.parametrize("content", [
    REPORTED_BLOCKER.replace(f'2. ✅ Question asked: *"{QUESTION}"*', QUESTION),
    REPORTED_BLOCKER.replace(f'2. ✅ Question asked: *"{QUESTION}"*', f'An inline Question asked: "{QUESTION}"'),
    REPORTED_BLOCKER.replace("cannot be completed until you provide", "will include"),
    REPORTED_BLOCKER.replace("Please share the approved spending ceiling and I'll finalize the file.", "This is the completed deliverable."),
    REPORTED_BLOCKER.replace(f'2. ✅ Question asked: *"{QUESTION}"*', f'2. Question: "{QUESTION}"\n3. Question: "Which purchase is this?"'),
    "A finished comparison. Would you like a shorter version?",
    f"## Draft email\n{REPORTED_BLOCKER}",
    f"## Example workflow\n{REPORTED_BLOCKER}",
    f"The following is a quoted example:\n\n{REPORTED_BLOCKER}",
    "\n".join(f"> {line}" for line in REPORTED_BLOCKER.splitlines()),
    "\n".join(f"    {line}" for line in REPORTED_BLOCKER.splitlines()),
    f"```markdown\n{REPORTED_BLOCKER}\n```",
    f"~~~text\n{REPORTED_BLOCKER}\n~~~",
    REPORTED_BLOCKER.replace(f'2. ✅ Question asked: *"{QUESTION}"*', f'```\nQuestion: "{QUESTION}"\n```'),
    json.dumps({"report": REPORTED_BLOCKER}),
    json.dumps({"input_request": QUESTION}),
    '{"example": {\n' + REPORTED_BLOCKER,
])
def test_reports_examples_and_ambiguous_or_incomplete_handoffs_stay_ordinary(content):
    assert _reported_work_question(content) is None


@pytest.mark.parametrize("question", [
    "Would you prefer a formal or casual tone?",
    "What wording style would you prefer?",
    "Which presentation format do you prefer?",
])
def test_routine_preferences_do_not_become_saved_blockers(question):
    content = (
        f'Question: "{question}"\n\n'
        "I cannot finish until you provide your preference.\n\n"
        "Please share your preference and I'll finalize the draft."
    )
    assert _reported_work_question(content) is None


@pytest.mark.parametrize("stage", ["plan", "review"])
async def test_prose_recovery_is_work_only(state, stage):
    current = await _step(state, stage, objective=OBJECTIVE)
    state.responses.append(_answer(REPORTED_BLOCKER))
    assert await state.executor(current, stage) == REPORTED_BLOCKER


async def test_reported_work_blocker_returns_a_typed_question_not_a_finished_report(state):
    current = await _step(state, "research", objective=OBJECTIVE)
    state.responses.append(_answer(REPORTED_BLOCKER))
    assert await state.executor(current, "research") == AgentInputRequest(QUESTION)
    assert not state.tool_requests
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]
    assert not state.app.state.gate.pressure_snapshot()["in_use"]
    assert all(client._client.is_closed for client in state.clients)


@pytest.mark.parametrize("real_checkpoint", [False, True])
async def test_reported_work_blocker_waits_then_continues_same_agent_without_inventing_checkpoints(state, real_checkpoint):
    created = await state.store.agents.create(
        user_id=state.owner.user_id, objective=OBJECTIVE, request_id="reported-work-question",
    )
    plan = "Calculate the subtotal; ask for the approved ceiling if required; complete the comparison."
    state.responses.append(_answer(plan))
    if real_checkpoint:
        state.responses.append(_answer(json.dumps({"work_checkpoint": {
            "label": "Subtotal verified", "summary": "The supplied subtotal is $131.00.",
            "next_step": "Ask for the approved spending ceiling before completing the comparison.", "replanned": False,
        }})))
    state.responses.append(_answer(REPORTED_BLOCKER))
    runtime = AgentRuntime(state.store.agents, state.executor)
    assert await runtime.run_once()
    waiting = await state.store.agents.get(user_id=state.owner.user_id, task_id=created["id"])
    assert waiting["id"] == created["id"] and waiting["status"] == "waiting_for_input"
    assert waiting["steps"][0]["status"] == "completed" and waiting["steps"][0]["result"] == plan
    assert waiting["steps"][1]["status"] != "completed" and not waiting["steps"][1]["result"]
    assert waiting["steps"][2]["status"] == "pending"
    saved_checkpoints = waiting["steps"][1].get("work_checkpoints", [])
    assert len(saved_checkpoints) == int(real_checkpoint)
    if real_checkpoint:
        assert saved_checkpoints[0]["label"] == "Subtotal verified"
    assert len(waiting["input_requests"]) == 1
    pending = waiting["input_requests"][0]
    assert pending["step_id"] == "research" and pending["question"] == QUESTION and pending["answer"] is None
    assert not waiting["result"] and not state.tool_requests
    assert not await runtime.run_once()
    before_answer = len(_content_requests(state))
    assert not any(payload["messages"][0]["content"].startswith(AGENT_REVIEW_SYSTEM)
                   for payload in _content_requests(state))
    queued = await state.store.agents.answer_input(
        user_id=state.owner.user_id, task_id=created["id"], request_id=pending["id"],
        expected_revision=waiting["revision"], answer="The approved spending ceiling is $200.00.",
    )
    assert queued["id"] == created["id"]
    repeated = (json.dumps({"input_request": QUESTION.upper().replace(" ", "  ").rstrip("?")})
                if real_checkpoint else REPORTED_BLOCKER)
    state.responses.extend([_answer(repeated), _answer("The $131.00 purchase is within the approved $200.00 ceiling."),
                            _answer("The purchase has $69.00 remaining against the approved ceiling.")])
    assert await AgentRuntime(state.store.agents, state.executor).run_once()
    completed = await state.store.agents.get(user_id=state.owner.user_id, task_id=created["id"])
    assert completed["id"] == created["id"] and completed["status"] == "completed"
    assert completed["steps"][0]["result"] == plan
    assert completed["steps"][1].get("work_checkpoints", []) == saved_checkpoints
    assert completed["result"] == "The purchase has $69.00 remaining against the approved ceiling."
    assert len(completed["input_requests"]) == 1
    payloads = _content_requests(state)
    assert sum(payload["messages"][0]["content"].startswith(AGENT_PLAN_SYSTEM) for payload in payloads) == 1
    resumed = payloads[before_answer:]
    assert len(resumed) == 3
    assert any("use the answer and skip that question" in message["content"] for message in resumed[0]["messages"])
    assert any("The last reply repeated an answered question" in message["content"]
               for message in resumed[1]["messages"])
    for payload in resumed:
        context = _task_context(payload)
        assert context["clarifications"] == [{
            "step_id": "research", "question": QUESTION, "answer": "The approved spending ceiling is $200.00.",
        }]
        assert context["saved_work"]["plan"] == plan
        if context["current_stage"] == "Review" and real_checkpoint:
            assert context["saved_work_checkpoint_labels"] == ["Subtotal verified"]
        else:
            assert "saved_work_checkpoint_labels" not in context


async def test_question_limit_allows_one_correction_and_reuses_answers_on_rerun(state):
    user_id = state.owner.user_id
    created = await state.store.agents.create(
        user_id=user_id, objective=OBJECTIVE, request_id="exhausted-questions",
    )
    task_id = created["id"]
    runtime = AgentRuntime(state.store.agents, state.executor)
    plan = "Check the line items and prepare the purchasing summary."
    state.responses.append(_answer(plan))
    questions = [
        ("Which line items are approved?", "Both line items."),
        ("What is the approved spending ceiling?", "$180.00."),
        ("When should delivery take place?", "Wednesday."),
    ]
    for question, answer in questions:
        state.responses.append(_answer(json.dumps({"input_request": question})))
        assert await runtime.run_once()
        waiting = await state.store.agents.get(user_id=user_id, task_id=task_id)
        pending = waiting["input_requests"][-1]
        assert waiting["status"] == "waiting_for_input" and pending["question"] == question
        await state.store.agents.answer_input(
            user_id=user_id, task_id=task_id, request_id=pending["id"],
            expected_revision=waiting["revision"], answer=answer,
        )

    fourth = _answer('{"input_request":"What is the delivery address?"}')
    state.responses.extend([fourth, fourth])
    before = len(_content_requests(state))
    assert await runtime.run_once()
    failed = await state.store.agents.get(user_id=user_id, task_id=task_id)
    assert failed["status"] == "failed" and "three-question clarification limit" in failed["error"]
    assert len(failed["input_requests"]) == 3 and len(_content_requests(state)[before:]) == 2

    await state.store.agents.control(
        user_id=user_id, task_id=task_id, expected_revision=failed["revision"], action="rerun",
    )
    partial = "Approved subtotal is $131.00. Delivery address remains unspecified."
    state.responses.extend([fourth, _answer(partial), _answer(partial)])
    assert await runtime.run_once()
    completed = await state.store.agents.get(user_id=user_id, task_id=task_id)
    assert completed["status"] == "completed" and completed["result"] == partial
    assert completed["steps"][0]["result"] == plan
    assert completed["input_requests"] == failed["input_requests"]
    corrected = _content_requests(state)[-2]
    assert any("All clarification slots have been used" in message["content"] for message in corrected["messages"])
    assert [item["answer"] for item in _task_context(corrected)["clarifications"]] == [
        answer for _, answer in questions
    ]


async def test_plan_rerun_counts_dismissed_questions_before_requesting_input(state):
    user_id = state.owner.user_id
    repository = state.store.agents
    created = await repository.create(
        user_id=user_id, objective="Draft a project kickoff agenda.", request_id="dismissed-questions",
    )
    task_id = created["id"]
    runtime = AgentRuntime(repository, state.executor)
    questions = [
        "What is the project name?",
        "Who is facilitating?",
        "What is the team's time zone?",
    ]
    for index, question in enumerate(questions):
        state.responses.append(_answer(json.dumps({"input_request": question})))
        assert await runtime.run_once()
        waiting = await repository.get(user_id=user_id, task_id=task_id)
        pending = waiting["input_requests"][-1]
        assert waiting["status"] == "waiting_for_input" and pending["question"] == question
        assert pending["step_id"] == "plan"
        if index == 0:
            await repository.answer_input(
                user_id=user_id, task_id=task_id, request_id=pending["id"],
                expected_revision=waiting["revision"], answer="Riverside",
            )
        else:
            cancelled = await repository.control(
                user_id=user_id, task_id=task_id, expected_revision=waiting["revision"], action="cancel",
            )
            queued = await repository.control(
                user_id=user_id, task_id=task_id, expected_revision=cancelled["revision"], action="rerun",
            )
            assert [item["answer"] for item in queued["input_requests"]] == ["Riverside"]
            assert "input_request_count" not in queued

    state.responses.extend([
        _answer('{"input_request":"When does the meeting start?"}'),
        _answer("Plan the Riverside agenda around the known topics."),
        _answer("Riverside kickoff: introductions, priorities, and next steps."),
        _answer("Riverside kickoff: introductions, priorities, and next steps."),
    ])
    before = len(_content_requests(state))
    assert await runtime.run_once()
    completed = await repository.get(user_id=user_id, task_id=task_id)
    assert completed["status"] == "completed"
    assert [item["answer"] for item in completed["input_requests"]] == ["Riverside"]
    assert len(_content_requests(state)[before:]) == 4
    initial, corrected = _content_requests(state)[before:before + 2]
    for payload in (initial, corrected):
        context = _task_context(payload)
        assert context["current_stage"] == "Plan" and context["remaining_clarifications"] == 0
        assert context["clarifications"] == [{"step_id": "plan", "question": questions[0], "answer": "Riverside"}]
        assert all(question not in json.dumps(payload) for question in questions[1:])
    assert any("All clarification slots have been used" in message["content"] for message in corrected["messages"])


@pytest.mark.parametrize("failure", ["output-limit", "question-limit"])
async def test_prose_recovery_preserves_existing_output_and_question_limits(state, failure):
    current = await _step(state, "research", objective=OBJECTIVE)
    if failure == "question-limit":
        current["input_requests"] = [{"question": f"Earlier question {number}?", "answer": "Answered"} for number in range(3)]
    state.responses.append(_answer(REPORTED_BLOCKER, **({"done_reason": "length"} if failure == "output-limit" else {})))
    with pytest.raises(AgentDispatchStoppedError, match="output limit" if failure == "output-limit" else "three-question"):
        await state.executor(current, "research")
    assert not state.tool_requests
