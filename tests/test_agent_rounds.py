"""Exercise renewable tool rounds through the real agent, store and dispatch path."""
import json

import pytest
from test_agent_executor import (
    _answer,
    _calculate_call,
    _coding_call,
    _coding_status,
    _content_requests,
    _step,
)
from test_agent_executor import state as state

from audrey.agent_executor import AgentSettings
from audrey.agent_runtime import AgentRuntime
from audrey.app_state.transactions import write_transaction


def test_old_round_settings_are_reminder_intervals():
    settings = AgentSettings(max_tool_rounds=2, max_coding_tool_rounds=3)
    assert settings.checkpoint_interval_rounds == 2
    assert settings.coding_checkpoint_interval_rounds == 3


@pytest.mark.parametrize("stage", ["research", "review"])
async def test_long_calculation_keeps_tools_and_renews_operations_on_each_new_result(state, stage):
    task = await _step(state, stage, max_operations=7)
    state.responses.extend(_calculate_call(expression=f"{value}+1") for value in range(20, 38))
    state.responses.append(_answer("Final value 38."))
    assert await state.executor(task, stage) == "Final value 38."
    calls = _content_requests(state)
    assert len(calls) == 19 and not state.responses
    assert all(call.get("tools") for call in calls)
    assert all(call["messages"][-1]["role"] == "tool" for call in calls[1:])
    assert not state.app.state.gate.pressure_snapshot()["in_use"]
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]


async def test_reading_many_files_can_lead_straight_to_a_saved_edit(state):
    state.app.state.cfg.raw["agent_tasks"]["coding_checkpoint_interval_rounds"] = 12
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    owner = {"user_id": state.owner.user_id, "project_id": project.project_id}
    files = {f"part_{i}.py": f"VALUE = {i}\n" for i in range(15)}
    with state.store._lock, write_transaction(state.store._conn):
        state.store.coding_workspaces.apply_locked(**owner, expected_revision=0, changes=files)
    task = await _step(state, "research", max_operations=8, project_id=project.project_id,
                       coding_workspace=True, objective="Read each part and save the total.")
    state.responses.extend(_coding_call(action="read", path=path, revision=1) for path in files)
    state.responses.extend([
        _coding_call(action="apply", expected_revision=1, changes=[{"path": "total.py", "content": "TOTAL = 105\n"}]),
        _answer("Saved the total."), _coding_status(),
    ])
    assert await state.executor(task, "research") == "Saved the total."
    calls = _content_requests(state)
    assert len(calls) == 18 and not state.responses
    assert all(call.get("tools") for call in calls[:-1])
    assert json.loads(calls[12]["messages"][-1]["content"])["path"] == "part_11.py"
    with state.store._lock:
        snapshot = state.store.coding_workspaces.snapshot_locked(**owner)
    assert snapshot["revision"] == 2 and snapshot["files"]["total.py"] == "TOTAL = 105\n"


@pytest.mark.parametrize("expressions", [("2+2",), ("3+4", "9-3"), ("1/0",)])
async def test_short_tool_cycle_warns_then_pauses_with_a_resumable_plan(state, expressions):
    agents = state.store.agents
    task = await agents.create(user_id=state.owner.user_id, objective="Check this.", request_id="cycle")
    owner = {"user_id": state.owner.user_id, "task_id": task["id"]}
    state.responses.append(_answer("Saved plan."))
    for i in range(12):
        state.responses.append(_calculate_call(expression=expressions[i % len(expressions)]))
    runtime = AgentRuntime(agents, state.executor, max_attempts=1)
    assert await runtime.run_once()
    paused = await agents.get(**owner)
    assert paused["status"] == "paused" and "repeated" in paused["error"]
    assert paused["steps"][0]["result"] == "Saved plan."
    assert state.responses and "will pause the agent" in json.dumps(_content_requests(state)[-1])
    assert not state.app.state.gate.pressure_snapshot()["in_use"]
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]
    await agents.control(**owner, action="resume", expected_revision=paused["revision"])
    state.responses[:] = [_answer("Done."), _answer("Reviewed.")]
    assert await runtime.run_once()
    done = await agents.get(**owner)
    assert done["status"] == "completed" and not state.responses
    assert done["steps"][0] == paused["steps"][0]
    assert done["result"] == "Reviewed."


async def test_rewording_the_same_calculation_after_a_checkpoint_cannot_renew_the_run(state):
    agents = state.store.agents
    task = await agents.create(user_id=state.owner.user_id, objective="Compare the totals.", request_id="repeat")
    state.responses.append(_answer("Check the numbers."))
    for summary in ("Computed the total.", "The sum is ready.", "Addition is complete."):
        state.responses.extend([_calculate_call(expression="6+7"), _answer(json.dumps({"work_checkpoint": {
            "label": "Checked", "summary": summary, "next_step": "Compare the results.", "replanned": False,
        }}))])
    assert await AgentRuntime(agents, state.executor, max_work_checkpoints=2).run_once()
    paused = await agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert paused["status"] == "paused" and not state.responses
    assert len(paused["steps"][1]["work_checkpoints"]) == 2
