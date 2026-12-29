"""Dispatch Python tests only from an authorized Agent's live, saved revision."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import pytest
from test_agent_executor import (
    _activity,
    _answer,
    _coding_call,
    _coding_status,
    _content_requests,
    _task_context,
)
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_test_receipts import _failed, _issue, _receipt
from test_coding_workspaces import _coding_task, _edit, _snapshot

from audrey import agent_test_worker
from audrey.agent_runtime import AgentRuntime
from audrey.tools.agent_coding_workspace import coding_workspace_handler, coding_workspace_scope


@asynccontextmanager
async def _worker(tmp_path, monkeypatch, answer):
    path = tmp_path / "worker.sock"
    received = []
    closed = asyncio.Event()

    async def handle(reader, writer):
        try:
            request = json.loads(await reader.readline())
            received.append(request)
            response = await answer(request)
            if response == b"":
                return  # Close without replying, as on a broker restart.
            if response is not None:
                writer.write(json.dumps(response).encode() + b"\n")
                await writer.drain()
            await reader.read()
        finally:
            writer.close()
            closed.set()

    monkeypatch.setattr(agent_test_worker, "SOCKET", str(path))
    async with await asyncio.start_unix_server(handle, path=path, limit=2**21):
        yield received, closed


@pytest.mark.parametrize("response", [b"", {"error": "busy"}, {"error": "unavailable"}, {"error": "runner_stopped"}])
async def test_interruption_replays_only_the_same_worker_request(tmp_path, monkeypatch, response, caplog):
    monkeypatch.setattr(agent_test_worker, "_RETRY_DELAY", 0)
    snapshot = {"revision": 1, "files": {"test_a.py": "# private source"}}
    failed = _receipt(status="failed", failures=1, exit_code=1, output="private diagnostic")

    async def answer(_):
        return response if len(jobs) == 1 else failed

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await agent_test_worker.run_workspace_tests(snapshot, lambda: None) == failed
    assert len(jobs) == 2 and jobs[0] == jobs[1]
    assert "retry=True" in caplog.text and "private" not in caplog.text


@pytest.mark.parametrize(("response", "reason"), [
    ({"error": "invalid_result"}, "invalid_result"),
    ({"error": "invalid"}, "invalid"),
    ({"error": "private data"}, "invalid_reply"),
    ({"error": "busy", "output": "private data"}, "invalid_reply"),
    (_receipt(revision=2), "mismatch"),
    (_receipt(preset="python-acceptance"), "mismatch"),
    (_receipt(tests_run=0, output="private data"), "invalid_reply"),
])
async def test_untrusted_or_unrelated_worker_reply_is_never_retried(tmp_path, monkeypatch, response, reason, caplog):
    async def answer(_):
        return response

    snapshot = {"revision": 1, "files": {"test_a.py": "# private source"}}
    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        with pytest.raises(agent_test_worker.TestWorkerUnavailableError) as exc:
            await agent_test_worker.run_workspace_tests(snapshot, lambda: None)
    assert len(jobs) == 1 and exc.value.reason == reason
    assert "retry=False" in caplog.text and "private" not in str(exc.value) + caplog.text


async def test_worker_retry_drops_stale_revision_before_reconnecting(state, tmp_path, monkeypatch):
    app, task, owner = await _coding_task(state, "print(123)")
    monkeypatch.setattr(agent_test_worker, "_RETRY_DELAY", 0)

    async def answer(_):
        _edit(state.store, **owner, expected_revision=1, changes={"pkg/data.py": "print(456)"})
        return {"error": "busy"}

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        with coding_workspace_scope(app=app, principal=state.owner, task=task):
            handle = coding_workspace_handler(user_id=state.owner.storage_namespace)
            result = await handle({"action": "test", "revision": 1})
    assert result["error"] == "workspace_changed" and len(jobs) == 1


@pytest.mark.parametrize(("path", "line", "valid"), [
    ("lib.py", 3, True), ("lib.py", 4, False), ("tests.py", 1, True), ("tests.py", 2, False),
    (None, None, True), ("external.py", 1, False), ("empty.py", 1, False),
])
async def test_diagnostic_location_must_exist_in_submitted_tree(tmp_path, monkeypatch, path, line, valid):
    snapshot = {"revision": 1, "files": {
        "lib.py": "# comment\r\n# second\rpass\n", "tests.py": "import unittest", "empty.py": "",
    }}
    receipt = _receipt(**_failed(issues=[_issue(path=path, line=line)]))

    async def answer(_):
        return receipt

    async with _worker(tmp_path, monkeypatch, answer):
        if valid:
            assert await agent_test_worker.run_workspace_tests(snapshot, lambda: None) == receipt
        else:
            with pytest.raises(agent_test_worker.TestWorkerUnavailableError):
                await agent_test_worker.run_workspace_tests(snapshot, lambda: None)


@pytest.mark.parametrize("private", [False, True])
async def test_agent_runs_current_revision_reviews_recorded_outcome_and_retests(file_state, tmp_path, monkeypatch, private):
    s = file_state
    if private:
        s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Counter", private_required=private)
    task = await s.store.agents.create(
        user_id=s.owner.user_id, project_id=project.project_id, coding_workspace=True,
        objective="Test and fix the library.", request_id="run-tests",
    )
    original = {"lib.py": "def count(xs): return 0", "tests.py": "import unittest"}
    updated = {**original, "lib.py": "def count(xs): return len(xs)"}
    s.responses.extend([
        _answer("Write, run and fix tests."),
        _coding_call(action="apply", expected_revision=0,
                     changes=[{"path": k, "content": v} for k, v in original.items()]),
        _coding_call(action="test", revision=1),
        _coding_call(action="replace", expected_revision=1, path="lib.py", old_text="0", new_text="len(xs)"),
        _answer("Fixed failing test."),
        _coding_call(action="test", revision=2), _answer("The tests now pass."), _coding_status(),
    ])

    async def answer(request):
        assert not s.app.state.gate.pressure_snapshot()["in_use"]
        if request["revision"] == 1:
            return _receipt(status="failed", exit_code=1, failures=1, output="DIAGNOSTIC " + '"' * 4080)
        return _receipt(revision=2, output="FRESH_RESULT")

    async with _worker(tmp_path, monkeypatch, answer) as (received, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    assert received == [
        {"preset": "python-unittest", "revision": 1, "files": original},
        {"preset": "python-unittest", "revision": 2, "files": updated},
    ]
    saved = await s.store.agents.get(user_id=s.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and not s.responses and not s.tool_requests
    receipt = saved["test_result"]
    assert receipt["current"] and receipt["status"] == "passed" and receipt["revision"] == 2
    plan, _, _, fix, _, review, report, check = _content_requests(s)
    assert "action=test" in json.dumps(plan["messages"])
    failure = json.loads(fix["messages"][-1]["content"])
    assert failure["status"] == "failed" and failure["truncated"]
    prior = _task_context(review)["current_workspace"]["test_result"]
    assert prior["status"] == "failed" and not prior["current"]
    assert json.loads(report["messages"][-1]["content"])["status"] == "passed"
    confirmed = _task_context(check)["current_workspace"]["test_result"]
    assert confirmed["current"] and confirmed["status"] == "passed" and "output" not in confirmed
    events = await _activity(s, task)
    assert "DIAGNOSTIC" not in str(events) and "FRESH_RESULT" not in str(events)


@pytest.mark.parametrize("malformed", [False, True])
async def test_test_only_pass_can_handoff_once_without_an_edit_or_a_valid_note(state, tmp_path, monkeypatch, malformed):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Counter")
    owner = {"user_id": state.owner.user_id, "project_id": project.project_id}
    _edit(state.store, **owner, expected_revision=0, changes={"tests.py": "import unittest\n"})
    task = await state.store.agents.create(
        **owner, coding_workspace=True, objective="Run tests twice and report both failures.", request_id="test-only",
    )
    state.app.state.cfg.raw["agent_tasks"]["coding_checkpoint_interval_rounds"] = 2 if malformed else 1
    state.responses.extend([_answer("Run the tests twice."), _coding_call(action="test", revision=1)])
    if malformed:
        state.responses.append(_answer('{"work_checkpoint":{"summary":"NEVER_STORE_THIS"}}'))
    state.responses.extend([
        _coding_call(action="test", revision=1), _answer("Both runs failed."), _coding_status(),
        _answer("Two runs both failed on revision 1."), _coding_status(),
    ])

    async def answer(_):
        return _receipt(status="failed", exit_code=1, failures=1, output="SECRET_DIAGNOSTIC", duration_ms=len(received))

    async with _worker(tmp_path, monkeypatch, answer) as (received, _):
        assert await AgentRuntime(state.store.agents, state.executor).run_once()
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and not state.responses and saved["attempts"] == 1
    assert [call["revision"] for call in received] == [1, 1]
    checkpoint, = saved["steps"][1]["work_checkpoints"]
    assert "revision 1" in checkpoint["summary"] and "failed" in checkpoint["summary"]
    assert "SECRET_DIAGNOSTIC" not in str(checkpoint) and "NEVER_STORE_THIS" not in str(saved)
    calls = _content_requests(state)
    resumed_at = 3 if malformed else 2
    assert all("coding_workspace" in {tool["function"]["name"] for tool in call["tools"]}
               for call in calls[1:resumed_at + 2])
    resumed = _task_context(calls[resumed_at])
    assert resumed["work_checkpoints"] == [checkpoint]
    assert resumed["current_workspace"]["test_result"]["status"] == "failed"


@pytest.mark.parametrize("explicit", [False, True])
async def test_edit_and_test_uses_the_saved_suite_before_work_and_after_review_edits(
    state, tmp_path, monkeypatch, explicit,
):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Small patch")
    owner = {"user_id": state.owner.user_id, "project_id": project.project_id}
    _edit(state.store, **owner, expected_revision=0, changes={
        "lib.py": "value=1", "pkg/values_test.py": "import unittest",
    })
    task = await state.store.agents.create(
        **owner, coding_workspace=True, objective="Fix the value. Keep other tests intact.", request_id="before-after",
    )
    state.responses.extend([
        _answer("Inspect, fix, verify."),
        *([_coding_call(action="test", revision=1)] if explicit else []),
        _coding_call(action="replace", expected_revision=1, path="lib.py", old_text="1", new_text="2"),
        *([_coding_call(action="test", revision=2)] if explicit else []),
        _answer("Saved the change."),
        _coding_call(action="replace", expected_revision=2, path="lib.py", old_text="2", new_text="3"),
        *([_coding_call(action="test", revision=3)] if explicit else []),
        _answer("Reviewed and saved."), _coding_status(),
    ])

    async def answer(request):
        return _receipt(revision=request["revision"], skipped=0)

    async with _worker(tmp_path, monkeypatch, answer) as (received, _):
        assert await AgentRuntime(state.store.agents, state.executor).run_once()
    assert [job["revision"] for job in received] == [1, 2, 3]
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["status"] == "completed" and not state.responses, saved["error"]
    assert saved["test_result"]["revision"] == 3 and saved["test_result"]["current"]
    assert received[0]["files"]["lib.py"] == "value=1"


async def test_missing_worker_pauses_before_the_first_untested_edit(state, tmp_path, monkeypatch):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Offline")
    owner = {"user_id": state.owner.user_id, "project_id": project.project_id}
    before = _edit(state.store, **owner, expected_revision=0, changes={"tests.py": "import unittest", "lib.py": "N=1"})
    task = await state.store.agents.create(
        **owner, coding_workspace=True, objective="Test and repair.", request_id="offline",
    )
    state.responses.extend([
        _answer("Check and fix."), _coding_call(action="replace", expected_revision=1, path="lib.py",
                                              old_text="1", new_text="2"),
    ])
    monkeypatch.setattr(agent_test_worker, "SOCKET", str(tmp_path / "missing.sock"))
    assert await AgentRuntime(state.store.agents, state.executor).run_once()
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["status"] == "paused" and "test worker" in saved["error"]
    assert _snapshot(state.store, **owner) == before


@pytest.mark.parametrize("available", [True, False])
async def test_batched_first_edit_requires_one_recorded_baseline(state, tmp_path, monkeypatch, available):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Batch")
    owner = {"user_id": state.owner.user_id, "project_id": project.project_id}
    _edit(state.store, **owner, expected_revision=0, changes={"tests.py": "import unittest", "lib.py": "N=1"})
    await state.store.agents.create(
        **owner, coding_workspace=True, objective="Check and repair.", request_id="batch",
    )
    batch = _coding_call(action="test", revision=1)
    change = _coding_call(action="replace", expected_revision=1, path="lib.py", old_text="1", new_text="2")
    batch["message"]["tool_calls"].extend(change["message"]["tool_calls"])
    state.responses.extend([
        _answer("Run the suite first."), batch, _answer("Report."),
        *([] if available else [_coding_status()]), _answer("Review."), _coding_status(),
    ])

    async def answer(request):
        if not available:
            return {"error": "busy"}
        if request["revision"] == 1:
            return _receipt(status="failed", failures=1, exit_code=1)
        return _receipt(revision=2)

    async with _worker(tmp_path, monkeypatch, answer) as (received, _):
        assert await AgentRuntime(state.store.agents, state.executor).run_once()
    assert _snapshot(state.store, **owner)["revision"] == (2 if available else 1)
    if available:
        assert [job["revision"] for job in received] == [1, 2]
    else:
        assert received and all(job["revision"] == 1 for job in received)
        assert "prior_test_rejected" in str(_content_requests(state))


async def test_rejected_suite_truncation_can_be_repaired_without_losing_the_baseline(state, tmp_path, monkeypatch):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Basket")
    owner = {"user_id": state.owner.user_id, "project_id": project.project_id}
    path = "test_basket.py"
    first_three = """import unittest

class Basket(unittest.TestCase):
    def setUp(self):
        self.items = [2, 3]

    def test_count(self):
        self.assertEqual(len(self.items), 3)

    def test_sum(self):
        self.assertEqual(sum(self.items), 10)

    def test_first(self):
        self.assertEqual(self.items[0], 2)
"""
    other_tests = "".join(
        f"    def test_absent_{n}(self):\n        self.assertNotIn({n}, self.items)\n" for n in range(10, 63)
    )
    original = first_three + other_tests
    short = first_three.replace("[2, 3]", "[2, 3, 5]")
    _edit(state.store, **owner, expected_revision=0, changes={path: original})
    task = await state.store.agents.create(
        **owner, coding_workspace=True, coding_permissions=["edit", "test"],
        objective="Fix only the basket setup. Preserve every test.", request_id="basket",
    )
    state.responses.extend([
        _answer("Correct the shared setup."),
        _coding_call(action="apply", expected_revision=1, changes=[{"path": path, "content": short}]),
        _coding_call(action="replace", expected_revision=1, path=path, old_text="[2, 3]", new_text="[2, 3, 5]"),
        _answer("Corrected the setup."), _answer("Reviewed."), _coding_status(),
    ])

    async def answer(job):
        source = job["files"][path]
        broken = "self.items = [2, 3]" in source
        return _receipt(
            revision=job["revision"], tests_run=source.count("def test_"), skipped=0,
            status="failed" if broken else "passed", exit_code=int(broken), failures=2 if broken else 0, output="",
        )

    async with _worker(tmp_path, monkeypatch, answer) as (received, _):
        assert await AgentRuntime(state.store.agents, state.executor).run_once()
    rejection = json.loads(_content_requests(state)[2]["messages"][-1]["content"])
    assert rejection["error"] == "test_protected" and rejection["revision"] == 1
    fixed = {path: original.replace("[2, 3]", "[2, 3, 5]")}
    assert [(job["revision"], job["files"]) for job in received] == [(1, {path: original}), (2, fixed)]
    assert _snapshot(state.store, **owner) == {"revision": 2, "files": fixed}
    saved = await state.store.agents.get(user_id=owner["user_id"], task_id=task["id"])
    assert saved["status"] == "completed" and not state.responses, saved["error"]
    assert saved["test_result"]["current"] and saved["test_result"]["tests_run"] == 56


async def test_review_cannot_complete_on_a_smaller_green_run(state, tmp_path, monkeypatch):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Discovery")
    owner = {"user_id": state.owner.user_id, "project_id": project.project_id}
    _edit(state.store, **owner, expected_revision=0, changes={
        "lib.py": "N=56", "tests.py": "from lib import N",
    })
    task = await state.store.agents.create(
        **owner, coding_workspace=True, coding_permissions=["edit", "test"],
        objective="Test and repair the library.", request_id="discovery",
    )
    state.responses.extend([
        _answer("Run tests, then edit."),
        _coding_call(action="replace", expected_revision=1, path="lib.py", old_text="56", new_text="3"),
        _answer("Updated."), _answer("All fixed."), _coding_status(),
    ])

    async def answer(request):
        if request["revision"] == 1:
            return _receipt(status="failed", exit_code=1, tests_run=56, failures=1, skipped=0)
        return _receipt(revision=2, tests_run=3, skipped=0)

    async with _worker(tmp_path, monkeypatch, answer) as (received, _):
        assert await AgentRuntime(state.store.agents, state.executor).run_once()
    assert [job["revision"] for job in received] == [1, 2]
    _, _, _, review, *_ = _content_requests(state)
    assert received[0]["files"]["lib.py"] == "N=56"
    assert _task_context(review)["current_workspace"]["test_result"]["tests_run"] == 3
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["status"] == "paused" and "down from 56" in saved["error"]
    assert saved["test_result"]["status"] == "error" and saved["test_result"]["tests_run"] == 3
    assert not saved["result"]


async def test_failed_suite_gives_review_a_targeted_pass_even_without_a_model_finding(state, tmp_path, monkeypatch):
    project = await state.store.projects.create(user_id=state.owner.user_id, name="Totals")
    task = await state.store.agents.create(
        user_id=state.owner.user_id, project_id=project.project_id, coding_workspace=True,
        objective="Test and repair the module.", request_id="test-gap",
    )
    state.responses.extend([
        _answer("Test and repair."), _coding_call(action="apply", expected_revision=0, changes=[
            {"path": "pkg/test_totals.py", "content": "import unittest\n# second line\n"},
        ]), _answer("Added tests."),
        _coding_call(action="test", revision=1), _answer("More work remains."), _coding_status("edits_missing"),
        _answer("Still unfinished."), _coding_status("edits_missing"),
    ])

    async def answer(_request):
        return _receipt(status="failed", exit_code=1, failures=1,
                        output='  File "/workspace/pkg/test_totals.py", line 2, in setUp\nUNTRUSTED_OUTPUT')

    async with _worker(tmp_path, monkeypatch, answer) as (received, _):
        assert await AgentRuntime(state.store.agents, state.executor).run_once()
    assert len(received) == 1 and not state.responses
    _, _, _, _, first, check, retry, final = _content_requests(state)
    locations = [{"path": "pkg/test_totals.py", "line": 2, "read_offset": 0}]
    assert json.loads(first["messages"][-1]["content"])["failure_locations"] == locations
    assert _task_context(retry)["failure_locations"] == locations
    assert "Python tests failed on revision 1" in _task_context(retry)["previous_review_finding"]
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert saved["status"] == "paused" and "Review stopped at workspace revision 1" in saved["error"]
    assert not saved.get("outputs") and not saved["result"]
    assert "1 failure, 0 errors" in saved["error"]
    assert "failure_locations" not in saved["test_result"]
    assert "UNTRUSTED_OUTPUT" not in str([check, final, saved["error"], await _activity(state, task)])


async def test_worker_requires_revision_and_refuses_extra_arguments_and_unavailable_socket(state, tmp_path, monkeypatch):
    app, task, _ = await _coding_task(state, "print(123)")
    monkeypatch.setattr(agent_test_worker, "SOCKET", str(tmp_path / "absent.sock"))
    with coding_workspace_scope(app=app, principal=state.owner, task=task):
        handle = coding_workspace_handler(user_id=state.owner.storage_namespace)
        for args in ({}, {"revision": 0}, {"revision": True}, {"revision": 1, "command": "anything"},
                     {"revision": 1, "path": "pkg/data.py"}, {"revision": 1, "files": {}}):
            assert (await handle({"action": "test", **args}))["error"] == "arguments_invalid"
        assert (await handle({"action": "test", "revision": 2}))["error"] == "workspace_changed"
        assert (await handle({"action": "test", "revision": 1}))["error"] == "test_worker_unavailable"
    saved = await state.store.agents.get(user_id=state.owner.user_id, task_id=task["id"])
    assert not saved.get("test_result")


@pytest.mark.parametrize("case", ["edit", "mismatch", "malformed", "cancel"])
async def test_worker_rejects_unconfirmed_or_stale_results_and_disconnects(state, tmp_path, monkeypatch, case):
    app, task, owner = await _coding_task(state, "print(123)")
    key = {"user_id": owner["user_id"], "task_id": task["id"]}

    async def answer(_request):
        if case == "edit":
            _edit(state.store, **owner, expected_revision=1, changes={"pkg/data.py": "print(456)"})
            return _receipt()
        if case == "mismatch":
            return _receipt(revision=2)
        if case == "cancel":
            current = await state.store.agents.get(**key)
            await state.store.agents.control(**key, action="cancel", expected_revision=current["revision"])
            return None
        return {"status": "passed", "revision": 1}

    async with _worker(tmp_path, monkeypatch, answer) as (_, closed):
        with coding_workspace_scope(app=app, principal=state.owner, task=task):
            handle = coding_workspace_handler(user_id=state.owner.storage_namespace)
            async with asyncio.timeout(3):
                if case == "cancel":
                    from audrey.agent_dispatch import AgentDispatchStoppedError
                    with pytest.raises(AgentDispatchStoppedError):
                        await handle({"action": "test", "revision": 1})
                else:
                    result = await handle({"action": "test", "revision": 1})
                    assert result["error"] == ("workspace_changed" if case == "edit" else "test_worker_unavailable")
                await closed.wait()
    assert not (await state.store.agents.get(**key)).get("test_result")
