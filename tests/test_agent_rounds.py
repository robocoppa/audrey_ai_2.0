"""Exercise renewable tool rounds through the real agent, store and dispatch path."""
import json

import pytest
from test_agent_executor import (
    _answer,
    _calculate_call,
    _coding_call,
    _coding_status,
    _content_requests,
    _revoke,
    _search,
    _step,
    _task_context,
)
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_independent_acceptance import _BUILDER, _CHALLENGE, _failure, _independent
from test_agent_independent_acceptance import _create as _create_release
from test_agent_python_release import _line_proposal, _proposal, _result
from test_agent_store import _create
from test_agent_test_worker import _worker
from test_coding_workspaces import _edit, _snapshot

from audrey.agent_code_repair import named_source_locations
from audrey.agent_coding_context import refocus_workspace
from audrey.agent_dispatch import AgentDispatchStoppedError, AgentStalledError
from audrey.agent_executor import AgentSettings
from audrey.agent_rounds import AgentRounds
from audrey.agent_runtime import AgentRuntime
from audrey.app_state.transactions import write_transaction
from audrey.tools.dispatch import ToolResult


def test_old_round_settings_are_reminder_intervals():
    settings = AgentSettings(max_tool_rounds=2, max_coding_tool_rounds=3)
    assert settings.checkpoint_interval_rounds == 2
    assert settings.coding_checkpoint_interval_rounds == 3


async def test_review_hands_failed_edits_and_repeated_reads_back_to_repair(file_state, tmp_path, monkeypatch):
    s = file_state
    owner = await _create_release(s, private=True)
    s.responses.extend([_CHALLENGE, _proposal(action="skip"),
                        _coding_call(action="read", path="counter.py", revision=1)])
    for offset in range(AgentRounds.STALL_THRESHOLD):
        batch = _coding_call(action="replace", path="counter.py", expected_revision=1,
                             old_text=f"missing_{offset}", new_text="incorrect")
        read = _coding_call(action="read", path="counter.py", revision=1, offset=offset)
        batch["message"]["tool_calls"].extend(read["message"]["tool_calls"])
        s.responses.append(batch)
    s.responses.extend([_line_proposal(), _answer("Corrections reviewed."), _coding_status()])

    async def answer(job):
        if job["files"]["test_acceptance.py"] == _BUILDER:
            return _result(job)
        return _failure(job) if job["revision"] == 1 else _independent(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, saved["error"]
    assert saved["outputs"][0]["workspace_revision"] == 2
    assert [job["revision"] for job in jobs] == [1, 1, 1, 2, 2, 2]
    assert jobs[2]["files"]["test_acceptance.py"] == jobs[5]["files"]["test_acceptance.py"]
    requests = _content_requests(s)
    index, = [i for i, r in enumerate(requests) if r.get("format", {}).get("title") == "_LineEdit"]
    assert "coding_workspace" in {t["function"]["name"] for t in requests[index - 1]["tools"]}
    assert not requests[index].get("tools")


@pytest.mark.parametrize("investigating", [True, False])
async def test_only_an_investigation_discounts_already_covered_source_ranges(investigating):
    credited = []

    async def record(*, stage, digests):
        assert stage == "review"
        credited.extend(digests)
        return True

    rounds = AgentRounds(record=record, lease={}, stage="review", interval=2)

    async def read(start, end, *, path="lib.py", revision=1):
        args = {"action": "read", "path": path, "revision": revision, "offset": start}
        page = {"path": path, "revision": revision, "start": start, "end": end,
                "text": "abcdefghijklmnopqrstuvwxyz"[start:end]}
        calls = _coding_call(**args)["message"]["tool_calls"]
        result = ToolResult("coding_workspace", None, json.dumps(page), 0, False)
        assert await rounds.after_tools([], [], calls, [result], yield_on_cycle=True,
                                        investigating=investigating) is not None

    await read(2, 8)
    await read(8, 15)
    await read(5, 12)  # A new offset spans two pages, both already observed.
    assert rounds.repeated == int(investigating)
    await read(10, 18)  # Partial overlap still exposes new characters.
    assert rounds.repeated == 0
    await read(3, 17)
    assert rounds.repeated == int(investigating)
    await read(3, 17, path="other.py")
    await read(3, 17, revision=2)
    assert rounds.repeated == 0
    assert len(credited) == (5 if investigating else 7)


def test_named_definitions_use_owner_text_and_unicode_offsets():
    prefix = '# 🟢 def total()\r\nclass Library:\r\n'
    source = prefix + '    def total(self): return 1\r\n    def count(self): return 2\r\n'
    context = {"objective": "Inspect lib.py.", "saved_progress": {"note": "Library.count"},
               "directions": [{"instruction": "Only check Library.total."}]}
    files = {"lib.py": source, "notes.txt": source}
    locations = named_source_locations({"files": files}, context)
    assert locations == [{"path": "lib.py", "name": "Library.total", "read_offset": len(prefix)}]
    assert not named_source_locations({"files": files}, {"objective": "Inspect lib.py and Wrong.total"})
    files["other.py"] = source
    assert len(named_source_locations({"files": files}, context)) == 2
    files["pkg/lib.py"] = "async def fetch(): pass\n"
    assert named_source_locations({"files": files}, {"objective": "lib.Library.total and pkg.lib.fetch()"}) == [
        *locations, {"path": "pkg/lib.py", "name": "fetch", "read_offset": 0},
    ]


def test_reset_keeps_mixed_tool_batches_intact():
    def call(action):
        return {"function": {"name": "coding_workspace", "arguments": {"action": action}}}
    user = {"role": "user", "content": "Fix this."}
    mixed = [{"role": "assistant", "tool_calls": [call("list"), call("replace")]},
             {"role": "tool", "content": "listing"}, {"role": "tool", "content": "failed"}]
    read = [{"role": "assistant", "tool_calls": [call("read")]}, {"role": "tool", "content": "page"}]
    listing = [{"role": "assistant", "tool_calls": [
        {"function": {"name": "coding_workspace", "arguments": '{"action":"list"}'}},
    ]}, {"role": "tool", "content": "files"}]
    original = [user, *listing, *mixed, *read, *listing]
    assert refocus_workspace(original, "page") == [user, *listing, *mixed]


@pytest.mark.parametrize("edit", [False, True])
async def test_cycle_refocuses_on_named_method_through_scoped_read_without_adding_access(state, edit):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    scope = {"user_id": state.owner.user_id, "project_id": project.project_id}
    prefix = "# Earlier material\n" * 1200 + "class Inventory:\n"
    method = "    def total(self):\n        return 11\n"
    _edit(state.store, **scope, expected_revision=0, changes={"lib.py": prefix + method})
    task = await _create(state, **scope, coding_workspace=True, coding_permissions=["edit"] if edit else [],
                         objective=("Fix" if edit else "Inspect") + " Inventory.total in lib.py.")
    state.responses.append(_answer("Find the requested method."))
    state.responses.extend(_coding_call(action="read", path="lib.py") for _ in range(3))
    if edit:
        state.responses.append(_coding_call(action="replace", path="lib.py", expected_revision=1,
                                            old_text="return 11", new_text="return 12"))
    state.responses.append(_answer("Finished the requested work."))
    if not edit:
        state.responses.append(_coding_status())
    state.responses.extend([_answer("Review finished."), _coding_status()])
    agents = state.store.agents
    assert await AgentRuntime(agents, state.executor).run_once()
    owner = {"user_id": state.owner.user_id, "task_id": task["id"]}
    saved = await agents.get(**owner)
    assert saved["status"] == "completed" and not state.responses, saved["error"]
    focused = _content_requests(state)[4]
    prompt = " ".join(item["content"] for item in focused["messages"] if item["role"] == "system")
    assert "When asked to test Python" not in prompt and "Audrey attaches the current download" not in prompt
    if edit:
        assert "read back only the affected section once" in prompt
    location, = _task_context(focused)["current_workspace"]["named_definitions"]
    assert location["read_offset"] == len(prefix)
    call, result = focused["messages"][-2:]
    assert call["tool_calls"][0]["function"]["arguments"] == {
        "action": "read", "revision": 1, "path": "lib.py", "offset": len(prefix),
    }
    assert result["role"] == "tool" and json.loads(result["content"])["text"] == method
    assert sum("Earlier material" in m["content"] for m in focused["messages"]) == 1
    tool, = [t["function"] for t in focused["tools"] if t["function"]["name"] == "coding_workspace"]
    actions = tool["parameters"]["properties"]["action"]["enum"]
    assert ("replace" in actions) is edit and "test" not in actions
    assert _snapshot(state.store, **scope) == {
        "revision": 2 if edit else 1, "files": {"lib.py": prefix + (method.replace("11", "12") if edit else method)},
    }


async def test_repeated_workspace_reads_still_pause_if_refocusing_does_not_help(state):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    scope = {"user_id": state.owner.user_id, "project_id": project.project_id}
    source = {"lib.py": "class Library:\n    def total(self): return 11\n"}
    _edit(state.store, **scope, expected_revision=0, changes=source)
    task = await _step(state, "research", project_id=project.project_id, coding_workspace=True,
                       objective="Inspect Library.total in lib.py.")
    state.responses.extend(_coding_call(action="read", path="lib.py") for _ in range(6))
    with pytest.raises(AgentStalledError, match="repeated workspace reads"):
        await state.executor(task, "research")
    assert len(_content_requests(state)) == 5 and len(state.responses) == 1
    assert _snapshot(state.store, **scope) == {"revision": 1, "files": source}


async def test_cycle_after_committed_edit_yields_saved_revision_instead_of_pausing(state):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    scope = {"user_id": state.owner.user_id, "project_id": project.project_id}
    _edit(state.store, **scope, expected_revision=0, changes={"lib.py": "def total(): return 1\n"})
    task = await _create(state, **scope, coding_workspace=True, coding_permissions=["edit"],
                         objective="Update lib.total to return 2.")
    state.responses.extend([
        _answer("Change only the requested function."),
        _coding_call(action="replace", path="lib.py", expected_revision=1,
                     old_text="def total(): return 1", new_text="# New\ndef total(): return 2"),
        *[_coding_call(action="read", path="lib.py") for _ in range(3)],
        _coding_call(action="read", path="lib.py", revision=2),
        _answer("Revision 2 is correct."), _coding_status(), _answer("Review finished."), _coding_status(),
    ])
    agents = state.store.agents
    assert await AgentRuntime(agents, state.executor, max_attempts=1).run_once()
    saved = await agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and saved["attempts"] == 1 and not state.responses
    checkpoint, = saved["steps"][1]["work_checkpoints"]
    assert checkpoint["summary"] == "Saved workspace revision 2."
    current = _task_context(_content_requests(state)[5])["current_workspace"]
    assert current["revision"] == 2 and current["named_definitions"][0]["read_offset"] == len("# New\n")
    assert _snapshot(state.store, **scope) == {"revision": 2, "files": {"lib.py": "# New\ndef total(): return 2\n"}}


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


async def test_invalid_coding_decisions_pause_then_resume_without_replaying_the_plan(state):
    agents = state.store.agents
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Read only")
    task = await agents.create(
        user_id=state.owner.user_id, project_id=project.project_id, coding_workspace=True,
        coding_permissions=[], objective="Inspect the workspace.", request_id="read-only",
    )
    owner = {"user_id": state.owner.user_id, "task_id": task["id"]}
    state.responses.extend([_answer("Inspect the saved tree."), _coding_call(action="list")])
    state.responses.extend(_coding_call(f"made_up_{index}", marker=index) for index in range(8))
    runtime = AgentRuntime(agents, state.executor, max_attempts=1)
    assert await runtime.run_once()
    paused = await agents.get(**owner)
    assert paused["status"] == "paused" and "repeatedly requested unavailable tools" in paused["error"]
    assert len(state.responses) == 4 and not state.tool_requests
    assert paused["steps"][0]["result"] == "Inspect the saved tree."
    correction = _content_requests(state)[-1]["messages"][0]["content"]
    assert "Available tools are calculate, coding_workspace, save_progress, web_fetch, web_search." in correction
    assert "call coding_workspace with an action from list, read." in correction
    assert not state.app.state.gate.pressure_snapshot()["in_use"]
    assert not state.app.state.inflight.pressure_snapshot()["in_use"]
    await agents.control(**owner, action="resume", expected_revision=paused["revision"])
    state.responses[:] = [
        _coding_call(action="list"), _answer("The workspace is empty."), _coding_status(),
        _coding_call("save_progress", note="Review cannot save progress."),
        _answer("No source files were present."), _coding_status(),
    ]
    assert await runtime.run_once()
    completed = await agents.get(**owner)
    assert completed["status"] == "completed" and not state.responses
    assert completed["steps"][0] == paused["steps"][0]
    review_feedback = _content_requests(state)[-2]["messages"][0]["content"]
    assert "Available tools are calculate, coding_workspace." in review_feedback
    assert "call coding_workspace with an action from list, read." in review_feedback


async def test_coding_tool_revocation_still_stops_without_retry(state):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Library")
    task = await _step(state, "research", project_id=project.project_id, coding_workspace=True)
    state.responses.extend([_search(), _answer("Do not retry a revoked request.")])

    async def revoke():
        await _revoke(state, task, "tool")

    state.on_chat = revoke
    with pytest.raises(AgentDispatchStoppedError, match="web tool changed"):
        await state.executor(task, "research")
    assert len(_content_requests(state)) == 1 and len(state.responses) == 1 and not state.tool_requests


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
