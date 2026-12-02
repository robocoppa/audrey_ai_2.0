"""Private Agent execution uses only its verified local model and native tools."""

import json

import pytest
from test_agent_executor import (
    _answer,
    _calculate_call,
    _content_requests,
    _progress_call,
    _search,
    _step,
)
from test_agent_executor import state as state

from audrey.agent_dispatch import AgentDispatchStoppedError
from audrey.agent_runtime import AgentRuntime
from audrey.processing_policy import current_processing_policy


@pytest.fixture
async def private_project(state):
    state.app.state.cfg.raw["private_processing"] = {"enabled": True}
    return await state.store.projects.create(
        user_id=state.owner.user_id, name="Private planning", private_required=True,
    )


async def test_private_model_scope_covers_title_work_review_and_follow_up(state, private_project, caplog):
    objective = "CONFIDENTIAL_MARKER. Calculate 12 times 7 and save an intermediate note."
    created = await state.store.agents.create(
        user_id=state.owner.user_id, objective=objective, request_id="private-planning",
        project_id=private_project.project_id,
    )
    runtime = AgentRuntime(state.store.agents, state.executor)
    policies = []

    async def observe_policy():
        policies.append(current_processing_policy())

    state.on_chat = observe_policy
    state.on_follow_up = observe_policy
    state.responses.append(_answer(json.dumps({"input_request": "Which review period should I use?"})))
    assert await runtime.run_once()
    waiting = await state.store.agents.get(user_id=state.owner.user_id, task_id=created["id"])
    assert waiting["status"] == "waiting_for_input"
    await state.store.agents.answer_input(
        user_id=state.owner.user_id, task_id=created["id"], expected_revision=waiting["revision"],
        request_id=waiting["input_requests"][0]["id"], answer="November",
    )

    state.responses.extend([
        _answer("Calculate and save the November note."),
        _progress_call("November review uses 12 units."),
        _calculate_call(expression="12*7"),
        _answer(json.dumps({"input_request": "Can I proceed with the November review?"})),
        _answer("The November calculation is 84."),
        _answer("The checked result is 84."),
    ])
    state.follow_up_responses.append(_answer("CONTINUE"))
    with caplog.at_level("INFO"):
        assert await runtime.run_once()
    completed = await state.store.agents.get(user_id=state.owner.user_id, task_id=created["id"])
    assert completed["status"] == "completed" and completed["result"] == "The checked result is 84."
    assert completed["steps"][1]["progress"]["note"] == "November review uses 12 units."
    assert len(completed["input_requests"]) == 1
    payloads = _content_requests(state, include_titles=True, include_follow_ups=True)
    assert len(payloads) == len(policies) and len(policies) >= 7
    for payload, policy in zip(payloads, policies, strict=True):
        assert policy is not None and policy.ollama_base_url == "http://ollama.test"
        assert dict(policy.local_models) == {payload["model"]: "a" * 64}
        names = {tool["function"]["name"] for tool in payload.get("tools", [])}
        assert names <= {"calculate", "save_progress"}
    assert all(endpoint == "http://ollama.test" and options == {"trust_env": False}
               for endpoint, options in state.client_options)
    assert all(client._client.is_closed for client in state.clients)
    assert not state.tool_requests and current_processing_policy() is None
    assert objective not in caplog.text


async def test_private_agent_refuses_even_a_model_invented_web_call(state, private_project):
    task = await _step(state, "research", project_id=private_project.project_id)
    state.responses.append(_search())
    with pytest.raises(AgentDispatchStoppedError, match="unavailable to the agent"):
        await state.executor(task, "research")
    assert len(_content_requests(state)) == 1 and not state.tool_requests


async def test_private_mode_revocation_stops_late_model_results(state, private_project):
    task = await _step(state, "research", project_id=private_project.project_id)

    async def revoke_private_mode():
        state.app.state.cfg.raw["private_processing"]["enabled"] = False

    state.on_chat = revoke_private_mode
    state.responses.append(_calculate_call(expression="12*7"))
    with pytest.raises(AgentDispatchStoppedError, match=r"Private .*unavailable"):
        await state.executor(task, "research")
    assert len(_content_requests(state)) == 1 and not state.tool_requests
    events = await state.store.agents.events(user_id=state.owner.user_id, task_id=task["id"])
    assert not any(event["kind"] == "tool" for event in events["items"])


@pytest.mark.parametrize("boundary", ["disabled", "forged_scope", "remote_alias", "changed_digest"])
async def test_private_agent_stops_before_sending_content(state, private_project, boundary):
    task = await _step(state, "plan", project_id=private_project.project_id)
    if boundary == "disabled":
        state.app.state.cfg.raw["private_processing"]["enabled"] = False
    elif boundary == "forged_scope":
        task["private_required"] = False
    elif boundary == "remote_alias":
        state.metadata["remote_host"] = "https://remote.invalid"
    else:
        async def replace_pin():
            if state.tag_reads == 2:
                state.installed[0]["digest"] = "b" * 64

        state.on_tags = replace_pin
    with pytest.raises(AgentDispatchStoppedError):
        await state.executor(task, "plan")
    assert not _content_requests(state, include_titles=True, include_follow_ups=True)
    assert not state.tool_requests and current_processing_policy() is None
