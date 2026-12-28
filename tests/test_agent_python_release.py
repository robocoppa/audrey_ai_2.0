"""Coordinator decisions, archive bytes and isolated job boundaries for verified Python releases."""
from __future__ import annotations

import asyncio
import json
import zipfile
from pathlib import Path

import httpx
import pytest
from test_agent_executor import (
    _answer,
    _coding_call,
    _coding_status,
    _content_requests,
    _task_context,
)
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_test_receipts import _receipt
from test_agent_test_worker import _worker
from test_coding_workspaces import _edit, _snapshot

from audrey.agent_dispatch import MAX_WORK_CHECKPOINTS, AgentDispatchStoppedError
from audrey.agent_rounds import AgentRounds
from audrey.agent_runtime import AgentRuntime
from audrey.app_state import ApplicationStore
from audrey.kb.user_store import sanitize_user

_FILES = {
    "counter.py": "def count(items): return 0\n",
    "test_acceptance.py": (
        "import unittest\nfrom counter import count\n"
        "class Scenario(unittest.TestCase):\n"
        "    def test_sequence(self):\n"
        "        self.assertEqual(count([1, 2]), 2)\n"
        "        print('counted two')\n"
    ),
}


async def _create(s, *, private=False, files=None):
    if private:
        s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Library", private_required=private)
    task = await s.store.agents.create(
        user_id=s.owner.user_id, project_id=project.project_id, coding_workspace=True,
        python_release="library.zip", objective="Count items. Supply a tested Python library.", request_id="release-1",
    )
    s.responses.extend([
        _answer("Build the library, check the behavior and deliver."),
        _coding_call(action="apply", expected_revision=0, changes=[
            {"path": path, "content": content} for path, content in (files or _FILES).items()
        ]),
    ])
    return {"user_id": s.owner.user_id, "task_id": task["id"]}


def _output(s, file_id):
    return Path(s.app.state.cfg.raw["kb"]["upload_root"]) / sanitize_user(s.owner.storage_namespace) / f"{file_id}.zip"


def _result(job, *, tests_run=1, **changes):
    return _receipt(revision=job["revision"], preset=job["preset"], tests_run=tests_run, skipped=0, **changes)


async def test_worker_cannot_confirm_acceptance_for_a_missing_root_test(tmp_path, monkeypatch):
    from audrey.agent_test_worker import TestWorkerUnavailableError, run_workspace_tests

    async def answer(job):
        return _result(job)

    snapshot = {"revision": 1, "files": {"pkg/test_acceptance.py": "pass"}}
    async with _worker(tmp_path, monkeypatch, answer):
        with pytest.raises(TestWorkerUnavailableError):
            await run_workspace_tests(snapshot, lambda: None, acceptance=True)


def test_checkpoint_after_an_acceptance_failure_points_to_the_replay():
    from audrey.agent_coding_context import coding_handoff

    current = {
        "outputs": [], "python_release": "library.zip", "test_result": _receipt(current=True, skipped=0),
        "acceptance_result": _receipt(preset="python-acceptance", status="failed", exit_code=1, skipped=0, failures=1),
    }
    context = {"current_workspace": {"revision": 1}, "current_output_files": []}
    checkpoint = coding_handoff(context, current, snapshot={"revision": 1, "files": _FILES}, edited_revision=None)
    assert "still needs verification" in checkpoint.summary
    assert "Separate acceptance run" in checkpoint.next_step
    assert "retest" in checkpoint.next_step


@pytest.mark.parametrize("root, skipped, expected", [
    (None, 0, "Create the missing test_acceptance.py"),
    ("   \n", 0, "empty test_acceptance.py"),
    ("# private source", 0, "fix test discovery"),
    ("# private source", 2, "skipped 2 checks"),
])
@pytest.mark.parametrize("acceptance", [True, False])
def test_zero_runnable_cases_explain_the_exact_failed_check(root, skipped, expected, acceptance):
    from audrey.agent_dispatch import WORK_CHECKPOINT_NEXT_STEP_BYTES
    from audrey.agent_python_release import repair_advice

    files = {"pkg/test_acceptance.py": "private nested source"}
    if root is not None:
        files["test_acceptance.py"] = root
    result = _receipt(status="no_tests", tests_run=skipped, skipped=skipped, exit_code=5,
                      preset="python-acceptance" if acceptance else "python-unittest", output="private output")
    advice = repair_advice(_receipt(skipped=0) if acceptance else result, result if acceptance else None,
                           snapshot={"revision": 1, "files": files})
    assert advice.startswith("Separate acceptance run" if acceptance else "Python suite")
    assert expected in advice and "private" not in advice
    assert ("test_*" in advice) == (skipped == 0)
    assert len(f"Revision {2**63-1} needs repair. {advice}".encode()) <= WORK_CHECKPOINT_NEXT_STEP_BYTES


@pytest.mark.parametrize(("nested_tests", "resume"), [(False, False), (True, False), (False, True)],
                         ids=["empty-suite", "missing-root", "paused-then-resumed"])
async def test_missing_root_acceptance_returns_to_work_and_rechecks_both_runs(
    file_state, tmp_path, monkeypatch, nested_tests, resume,
):
    s = file_state
    files = {"counter.py": "def count(items): return len(items)\n"}
    if nested_tests:
        files["pkg/tests.py"] = _FILES["test_acceptance.py"]
    owner = await _create(s, files=files)
    s.responses.extend([
        _coding_call(action="test", revision=1),
        _answer("The suite passed."),  # Only the worker result counts.
    ])
    if resume:
        s.responses.append(_answer("No edits needed."))
    s.responses.extend([
        _coding_call(action="apply", expected_revision=1, changes=[
            {"path": "test_acceptance.py", "content": _FILES["test_acceptance.py"]},
        ]),
        _answer("Saved root acceptance tests."), _answer("Reviewed."), _coding_status(),
    ])

    async def answer(job):
        if "test_acceptance.py" not in job["files"] and (not nested_tests or job["preset"] == "python-acceptance"):
            return _receipt(preset=job["preset"], status="no_tests", tests_run=0, skipped=0, exit_code=5)
        return _result(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        runtime = AgentRuntime(s.store.agents, s.executor)
        assert await runtime.run_once()
        if resume:
            stopped = await s.store.agents.get(**owner)
            assert stopped["status"] == "paused" and not stopped.get("outputs")
            assert "left the source unchanged" in stopped["error"]
            assert stopped["test_result"]["status"] == "no_tests" and "acceptance_result" not in stopped
            assert not await runtime.run_once()
            queued = await s.store.agents.control(**owner, action="resume", expected_revision=stopped["revision"])
            assert queued["status"] == "queued" and not queued["error"]
            assert queued["steps"][0] == stopped["steps"][0]
            assert queued["steps"][1]["work_checkpoints"] == stopped["steps"][1]["work_checkpoints"]
            restart = len(_content_requests(s))
            assert await runtime.run_once()
            resumed = _task_context(_content_requests(s)[restart])
            assert resumed["current_stage"] == "Work"
            assert "Create the missing test_acceptance.py" in resumed["next_work_step"]
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed", (saved["error"], s.responses)
    requests = _content_requests(s)
    diagnostic = next(json.loads(m["content"]) for request in requests for m in request["messages"]
                      if m["role"] == "tool" and "release_next_step" in m["content"])
    repair = next(context for context in map(_task_context, requests)
                  if "Create the missing test_acceptance.py" in context.get("next_work_step", ""))
    assert repair["current_stage"] == "Work"
    assert ("acceptance_run" in repair) == nested_tests
    assert ("Separate acceptance run" if nested_tests else "Python suite") in repair["next_work_step"]
    assert diagnostic["release_verified"] is False
    assert diagnostic["release_next_step"] == repair["next_work_step"]
    assert [(job["revision"], job["preset"]) for job in jobs] == [
        (1, "python-unittest"), *([(1, "python-acceptance")] if nested_tests else []),
        (2, "python-unittest"), (2, "python-acceptance"),
    ]
    assert [item["workspace_revision"] for item in saved["outputs"]] == [2]
    assert not s.responses


async def test_failed_module_load_keeps_exact_source_for_repair_on_resume(file_state, tmp_path, monkeypatch):
    s = file_state
    broken = "setting = missing_default\n" + _FILES["test_acceptance.py"]
    owner = await _create(s, files={
        "counter.py": "def count(items): return len(items)\n", "test_acceptance.py": broken,
    })
    s.responses.extend([_coding_call(action="test", revision=1), _answer("No change.")])

    async def answer(job):
        if job["revision"] == 1:
            return _receipt(
                status="failed", tests_run=0, skipped=0, errors=1, exit_code=1, omitted_issues=0,
                issues=[{"kind": "error", "test_id": "test_acceptance.py::discovery", "exception": "NameError",
                         "message": "name 'missing_default' is not defined", "path": "test_acceptance.py", "line": 1}],
                output="Untrusted console text",
            )
        return _result(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
        paused = await s.store.agents.get(**owner)
        assert paused["status"] == "paused" and not paused.get("outputs")
        assert "1 error before any tests ran" in paused["error"]
        assert "left the source unchanged" in paused["error"]
        assert "Check module loading" not in paused["error"]
        assert "Check module loading" in paused["steps"][1]["work_checkpoints"][-1]["next_step"]
        assert "repair_source" not in paused["test_result"]
        for value in (paused["error"], str(paused["steps"][1]["work_checkpoints"])):
            assert "missing_default" not in value and "Untrusted console" not in value
        calls = _content_requests(s)
        # The committed failure immediately ends this conversation. The
        # next model turn gets only the fresh, revision-bound diagnosis.
        assert len(calls) == 4 and not s.responses
        assert not any(m["role"] == "tool" for m in calls[-1]["messages"])
        source = _task_context(calls[-1])["repair_source"]
        assert source["revision"] == 1 and source["path"] == "test_acceptance.py"
        assert source["line"] == 1 and source["text"] == broken
        await s.store.agents.control(**owner, action="resume", expected_revision=paused["revision"])
        s.responses.extend([
            _coding_call(action="replace", expected_revision=1, path="test_acceptance.py",
                         old_text="setting = missing_default", new_text="setting = 1"),
            _answer("Fixed the module."), _coding_status(), _answer("Reviewed."), _coding_status(),
        ])
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    requests = _content_requests(s)
    assert _task_context(requests[len(calls)])["repair_source"] == source
    assert "repair_source" not in _task_context(requests[-2])
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses
    assert [output["workspace_revision"] for output in saved["outputs"]] == [2]
    assert [(job["revision"], job["preset"]) for job in jobs] == [
        (1, "python-unittest"), (2, "python-unittest"), (2, "python-acceptance"),
    ]
    assert jobs[-1]["files"]["test_acceptance.py"] == "setting = 1\n" + _FILES["test_acceptance.py"]


def _implementation_failure(job, **changes):
    issue = {"kind": "error", "test_id": "test_acceptance.py::Scenario.test_sequence", "exception": "RuntimeError",
             "message": "private failure", "path": "counter.py", "line": 1}
    return _result(job, status="failed", errors=1, exit_code=1, omitted_issues=0,
                   issues=[issue], output="guest console", **changes)


@pytest.mark.parametrize("private", [False, True])
async def test_unoffered_tool_discards_whole_batch_then_repairs_failed_revision(
    file_state, tmp_path, monkeypatch, caplog, private,
):
    s = file_state
    owner = await _create(s, private=private)
    mixed = _coding_call(action="append", path="counter.py", expected_revision=1, new_text="# wrong change\n")
    mixed["message"]["tool_calls"].append(
        {"function": {"name": "invented_secret_tool", "arguments": {"body": "confidential-argument"}}}
    )
    s.responses.extend([
        _coding_call(action="test", revision=1),
        _proposal(action="skip", old_text="", new_text="", path=""),
        _coding_call(action="read", path="counter.py", revision=1),
        mixed,
        _coding_call(action="replace", path="counter.py", expected_revision=1, old_text="0", new_text="len(items)"),
        _answer("Fixed the implementation."), _coding_status(), _answer("Reviewed."), _coding_status(),
    ])

    async def answer(job):
        return _implementation_failure(job) if job["revision"] == 1 else _result(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses and not s.tool_requests
    assert [(job["revision"], job["preset"]) for job in jobs] == [
        (1, "python-unittest"), (2, "python-unittest"), (2, "python-acceptance"),
    ]
    assert jobs[-1]["files"] == jobs[-2]["files"] == {**_FILES, "counter.py": "def count(items): return len(items)\n"}
    assert [output["workspace_revision"] for output in saved["outputs"]] == [2]
    requests = _content_requests(s)
    retry, = [r for r in requests if "Nothing in that batch ran" in r["messages"][0]["content"]]
    assert "coding_workspace" in retry["messages"][0]["content"]
    assert "replace" in retry["messages"][0]["content"]
    assert "private failure" in json.dumps(retry)
    assert json.loads(retry["messages"][-1]["content"])["text"] == _FILES["counter.py"]
    events = (await s.store.agents.events(**owner))["items"]
    failed = [e for e in events if e["state"] == "failed"]
    assert len(failed) == 1 and failed[0]["kind"] == "model" and failed[0]["output_tokens"] == 7
    assert ("reason=unoffered" in caplog.text) is not private
    for marker in ("wrong change", "invented_secret_tool", "confidential-argument"):
        assert marker not in caplog.text + json.dumps([requests, saved, events])


def _proposal(**changes):
    return _answer(json.dumps({"action": "replace", "path": "counter.py", "old_text": "return 0",
                               "new_text": "return len(items)", **changes}))


def _line_proposal(**changes):
    return _answer(json.dumps({"action": "replace", "path": "counter.py", "start_line": 1, "end_line": 1,
                               "new_text": "def count(items): return len(items)", **changes}))


@pytest.mark.parametrize("stop", ["unoffered", "cycle", "length"])
async def test_coordinator_tests_saved_source_when_the_first_test_was_never_requested(
    file_state, tmp_path, monkeypatch, stop,
):
    s = file_state
    owner = await _create(s)
    if stop == "cycle":
        s.responses.extend(_coding_call(action="read", path="counter.py", revision=1)
                           for _ in range(AgentRounds.STALL_THRESHOLD + 1))
    elif stop == "unoffered":
        s.responses.extend(_coding_call("unavailable") for _ in range(AgentRounds.STALL_THRESHOLD))
    else:
        s.responses.extend([_answer("partial", done_reason="length")] * 2)
    s.responses.extend([_proposal(), _answer("Fixed."), _coding_status(), _answer("Reviewed."), _coding_status()])

    async def answer(job):
        return _implementation_failure(job) if job["revision"] == 1 else _result(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses and not s.tool_requests, saved["error"]
    assert [j["revision"] for j in jobs] == [1, 2, 2]
    assert jobs[0]["files"] == _FILES
    assert saved["outputs"][0]["workspace_revision"] == 2


@pytest.mark.parametrize("ending", ["unoffered", "malformed", "length", "bad_reads", "checkpoint", "report"])
async def test_unproductive_investigation_returns_to_host_for_a_tested_edit(
    file_state, tmp_path, monkeypatch, ending,
):
    s = file_state
    owner = await _create(s, private=True)
    s.responses.extend([_coding_call(action="test", revision=1), _proposal(action="skip")])
    if ending in {"unoffered", "malformed"}:
        for i in range(AgentRounds.STALL_THRESHOLD if ending == "unoffered" else 1):
            mixed = _coding_call(action="append", path="counter.py", expected_revision=1, new_text="# unsafe\n")
            call = ({"name": f"unavailable_{i}", "arguments": {}} if ending == "unoffered"
                    else {"name": "coding_workspace", "arguments": "{"})
            mixed["message"]["tool_calls"].append({"function": call})
            s.responses.append(mixed)
    elif ending == "length":
        s.responses.extend([_answer("partial", done_reason="length")] * 2)
    elif ending == "bad_reads":
        s.responses.extend(_coding_call(action="read", path=f"missing{i}.py", revision=1)
                           for i in range(AgentRounds.STALL_THRESHOLD))
    elif ending == "checkpoint":
        s.responses.append(_answer('{"work_checkpoint":{"summary":"Read the failure."}}'))
    else:
        s.responses.append(_answer("No change needed."))
    s.responses.extend([_line_proposal(), _answer("Fixed."), _coding_status(), _answer("Reviewed."), _coding_status()])

    async def answer(job):
        return _implementation_failure(job) if job["revision"] == 1 else _result(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses and not s.tool_requests, saved["error"]
    decision, = [r for r in _content_requests(s) if r.get("format", {}).get("title") == "_LineEdit"]
    assert not decision.get("tools")
    assert _task_context(decision)["implementation"] == {"counter.py": ["1 | def count(items): return 0"]}
    assert [j["revision"] for j in jobs] == [1, 2, 2]
    assert jobs[-1]["files"] == jobs[-2]["files"] == {**_FILES, "counter.py": "def count(items): return len(items)\n"}
    assert [output["workspace_revision"] for output in saved["outputs"]] == [2]


async def test_restart_skips_rejected_strategies_and_repairs_other_failure_first(file_state, tmp_path, monkeypatch):
    s = file_state
    files = {**_FILES, "formatter.py": "def label(n): return n\n"}
    owner = await _create(s, private=True, files=files)
    s.responses.extend([
        _coding_call(action="test", revision=1), _proposal(action="skip"),
        _line_proposal(path="test_acceptance.py", new_text="pass"),
        _line_proposal(path="formatter.py", new_text="def label(n): return str(n)"), _proposal(),
        _answer("Ready."), _coding_status(), _answer("Reviewed."), _coding_status(),
    ])
    record = s.store.agents.record_repair_rejection
    rejected = []

    async def interrupt(**kwargs):
        await record(**kwargs)
        rejected.append(kwargs["key"])
        if len(rejected) == 2:
            raise asyncio.CancelledError

    async def answer(job):
        if job["revision"] == 3:
            return _result(job, tests_run=3)
        if job["revision"] == 2:
            return _implementation_failure(job, tests_run=3)
        issue = _implementation_failure(job)["issues"][0]
        issues = [{**issue, "path": "formatter.py", "test_id": "test_acceptance.py::Scenario.test_label"},
                  issue, {**issue, "test_id": "test_acceptance.py::Scenario.test_other"}]
        return _receipt(revision=1, tests_run=3, skipped=0, status="failed", exit_code=1,
                        errors=3, issues=issues, omitted_issues=0)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        with monkeypatch.context() as scoped:
            scoped.setattr(s.store.agents, "record_repair_rejection", interrupt)
            with pytest.raises(asyncio.CancelledError):
                await AgentRuntime(s.store.agents, s.executor).run_once()
        path = s.store.path
        s.store.close()
        s.store = s.app.state.application_store = ApplicationStore(path)
        queued = await s.store.agents.get(**owner)
        assert queued["status"] == "queued" and not queued.get("outputs")
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses and not s.tool_requests, saved["error"]
    assert saved["steps"][0] == queued["steps"][0]
    edits = [_task_context(r) for r in _content_requests(s)
             if r.get("format", {}).get("title") in {"_ReleaseEdit", "_LineEdit"}]
    assert [(item["revision"], [group["example"]["path"] for group in item["failures"]]) for item in edits] == [
        (1, ["counter.py"]), (1, ["counter.py"]), (1, ["formatter.py"]), (2, ["counter.py"]),
    ]
    assert [j["revision"] for j in jobs] == [1, 2, 3, 3]
    assert jobs[1]["files"] == {**files, "formatter.py": "def label(n): return str(n)\n"}
    assert jobs[2]["files"] == jobs[3]["files"] == {**jobs[1]["files"], "counter.py": "def count(items): return len(items)\n"}
    assert [output["workspace_revision"] for output in saved["outputs"]] == [3]


@pytest.mark.parametrize("failed_preset", ["python-unittest", "python-acceptance"])
async def test_failed_release_goes_directly_to_local_repair_and_fresh_verification(
    file_state, tmp_path, monkeypatch, failed_preset,
):
    s = file_state
    owner = await _create(s, private=True)
    s.responses.extend([
        _coding_call(action="test", revision=1), _proposal(),
        _answer("Verified the repair."), _coding_status(), _answer("Reviewed."), _coding_status(),
    ])

    async def answer(job):
        assert s.app.state.gate.pressure_snapshot()["in_use"] == 0
        if job["revision"] == 1 and job["preset"] == failed_preset:
            return _implementation_failure(job)
        return _result(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed", (saved["error"], s.responses)
    assert not s.responses and not s.tool_requests
    calls = _content_requests(s)
    focused = [call for call in calls if call.get("format", {}).get("title") == "_ReleaseEdit"]
    assert len(focused) == 1
    assert calls[3] == focused[0]  # Plan, apply, test, repair. No narrative or reads in between.
    assert focused[0]["model"] == calls[0]["model"] and not focused[0].get("tools")
    focus = _task_context(focused[0])
    assert focus["revision"] == 1 and focus["preset"] == failed_preset
    assert focus["implementation"] == {"counter.py": [_FILES["counter.py"]]}
    assert focus["tests"] == {"test_acceptance.py": [_FILES["test_acceptance.py"]]}
    assert "guest console" not in str(focus) and "Source inspected" not in str(focus)
    assert [(j["revision"], j["preset"]) for j in jobs] == [
        (1, "python-unittest"), *([(1, "python-acceptance")] if failed_preset == "python-acceptance" else []),
        (2, "python-unittest"), (2, "python-acceptance"),
    ]
    assert jobs[-1]["files"] == jobs[-2]["files"] == {**_FILES, "counter.py": "def count(items): return len(items)\n"}
    assert [output["workspace_revision"] for output in saved["outputs"]] == [2]
    checkpoints = saved["steps"][1]["work_checkpoints"]
    assert checkpoints[-1]["label"] == "Python repair verified"
    assert "private failure" not in str(checkpoints) and "return len(items)" not in str(checkpoints)


@pytest.mark.parametrize("proposal", [
    _proposal(path="test_acceptance.py", old_text="2)", new_text="0)"),
    _proposal(new_text="return 0"), _proposal(new_text="return ("), _proposal(old_text="not present"),
    _proposal(action="skip"), _answer("I already fixed it."),
])
async def test_unsupported_stall_edit_never_retests_or_publishes(file_state, tmp_path, monkeypatch, proposal):
    s = file_state
    owner = await _create(s)
    s.responses.extend([_answer("Done."), proposal, _answer("Inspected.")])

    async def answer(job):
        return _implementation_failure(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "paused" and "left the source unchanged" in saved["error"]
    assert len(jobs) == 1 and not s.responses and not saved.get("outputs")
    assert saved["test_result"]["current"] and saved["test_result"]["revision"] == 1


@pytest.mark.parametrize("ending", ["cycle", "report", "unoffered", "restart"])
async def test_investigation_returns_new_source_to_repair_before_pausing(
    file_state, tmp_path, monkeypatch, ending,
):
    s = file_state
    files = {**_FILES, "counter.py": "import helper\ndef count(items): return helper.size(items)\n",
             "helper.py": "def size(items): return 0\n"}
    owner = await _create(s, private=True, files=files)
    s.responses.extend([
        _coding_call(action="test", revision=1),
        _proposal(action="skip", path="", old_text="", new_text=""),
        _coding_call(action="read", path="helper.py", revision=1),
    ])
    if ending == "cycle":
        s.responses.extend(_coding_call(action="read", path="counter.py", revision=1)
                           for _ in range(AgentRounds.STALL_THRESHOLD + 1))
    elif ending == "unoffered":
        s.responses.extend(_coding_call("unavailable") for _ in range(AgentRounds.STALL_THRESHOLD))
    else:
        s.responses.append(_answer("Inspected source."))
    s.responses.extend([
        _proposal(path="helper.py"), _answer("Verified."), _coding_status(), _answer("Reviewed."), _coding_status(),
    ])

    async def answer(job):
        assert s.app.state.gate.pressure_snapshot()["in_use"] == 0
        if job["files"]["helper.py"] == files["helper.py"]:
            return _implementation_failure(job)
        return _result(job)

    async def interrupt_inspected_repair():
        requests = _content_requests(s)
        if requests and requests[-1].get("format", {}).get("title") == "_ReleaseEdit":
            if "helper.py" in _task_context(requests[-1])["implementation"]:
                raise asyncio.CancelledError

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        if ending == "restart":
            s.on_chat = interrupt_inspected_repair
            with pytest.raises(asyncio.CancelledError):
                await AgentRuntime(s.store.agents, s.executor).run_once()
            path = s.store.path
            s.store.close()
            s.store = s.app.state.application_store = ApplicationStore(path)
            s.on_chat = None
            s.responses[:0] = [_coding_call(action="read", path="helper.py", revision=1), _answer("Inspected.")]
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed", saved["error"]
    assert not s.responses and not s.tool_requests
    first, second, *resumed = [_task_context(r) for r in _content_requests(s)
                               if r.get("format", {}).get("title") == "_ReleaseEdit"]
    assert resumed == ([second] if ending == "restart" else [])
    assert first["implementation"] == {"counter.py": [files["counter.py"]]}
    assert second["implementation"] == {**first["implementation"], "helper.py": [files["helper.py"]]}
    assert [(j["revision"], j["preset"]) for j in jobs] == [
        (1, "python-unittest"), (2, "python-unittest"), (2, "python-acceptance"),
    ]
    assert jobs[-1]["files"] == jobs[-2]["files"] == {**files, "helper.py": "def size(items): return len(items)\n"}
    assert [output["workspace_revision"] for output in saved["outputs"]] == [2]


@pytest.mark.parametrize("read", ["counter.py", "test_acceptance.py", "missing.py", "helper.py"])
async def test_stalled_investigation_pauses_without_a_valid_repair_and_resumes_on_saved_failure(
    file_state, tmp_path, monkeypatch, read,
):
    s = file_state
    owner = await _create(s, files={**_FILES, "helper.py": "value = 0\n"})
    s.responses.extend([_coding_call(action="test", revision=1), _proposal(action="skip")])
    s.responses.extend(_coding_call(action="read", path=read, revision=1)
                       for _ in range(AgentRounds.STALL_THRESHOLD + 1))
    if read == "helper.py":
        s.responses.append(_proposal(path="test_acceptance.py", old_text="2)", new_text="0)"))

    async def answer(job):
        return _implementation_failure(job) if job["revision"] == 1 else _result(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        runtime = AgentRuntime(s.store.agents, s.executor)
        assert await runtime.run_once()
        paused = await s.store.agents.get(**owner)
        assert paused["status"] == "paused" and "Revision 1 needs repair" in paused["error"]
        assert "repeated" in paused["error"] and "private failure" not in paused["error"]
        assert not s.responses and not paused.get("outputs")
        assert [j["revision"] for j in jobs] == [1]
        proposals = [r for r in _content_requests(s) if r.get("format", {}).get("title") == "_ReleaseEdit"]
        assert len(proposals) == (2 if read == "helper.py" else 1)
        if read != "helper.py":
            return
        await s.store.agents.control(**owner, action="resume", expected_revision=paused["revision"])
        s.responses.extend([_proposal(), _answer("Verified."), _coding_status(), _answer("Reviewed."), _coding_status()])
        assert await runtime.run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and saved["steps"][0] == paused["steps"][0]
    assert [j["revision"] for j in jobs] == [1, 2, 2]
    assert jobs[-1]["files"]["test_acceptance.py"] == _FILES["test_acceptance.py"]


async def test_unsuccessful_focused_edit_allows_work_but_cannot_loop(file_state, tmp_path, monkeypatch):
    s = file_state
    owner = await _create(s)
    s.responses.extend([_answer("Done."), _proposal(), _answer("Still blocked."), _line_proposal(action="skip")])

    async def answer(job):
        return _implementation_failure(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "paused" and "Revision 1 needs repair" in saved["error"]
    assert "The same tests still fail. The proposed edit was discarded." in saved["error"]
    assert [j["revision"] for j in jobs] == [1, 2] and not saved.get("outputs") and not s.responses
    assert saved["test_result"]["revision"] == 1 and saved["test_result"]["current"]
    investigation, alternative = _content_requests(s)[-2:]
    assert _task_context(investigation)["current_workspace"]["revision"] == 1
    assert "same tests still fail" in _task_context(investigation)["repair_investigation"]
    assert alternative["format"]["title"] == "_LineEdit" and _task_context(alternative)["revision"] == 1


async def test_resume_rebuilds_grouped_repair_from_the_current_revision(file_state, tmp_path, monkeypatch):
    s = file_state
    owner = await _create(s, files={**_FILES, "formatter.py": "def label(n): return n\n"})
    s.responses.extend([_answer("Done."), _proposal(action="skip"), _line_proposal(action="skip"),
                        _line_proposal(action="skip"), _answer("Investigated.")])

    async def answer(job):
        if job["revision"] == 3:
            return _result(job, tests_run=3)
        issue = _implementation_failure(job)["issues"][0]
        issues = [{**issue, "path": "formatter.py", "test_id": "test_acceptance.py::Scenario.test_label"}]
        if job["revision"] == 1:
            issues.extend([issue, {**issue, "test_id": "test_acceptance.py::Scenario.test_other"}])
        return _receipt(revision=job["revision"], tests_run=3, skipped=0, status="failed", exit_code=1,
                        errors=len(issues), issues=issues, omitted_issues=0)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        runtime = AgentRuntime(s.store.agents, s.executor)
        assert await runtime.run_once()
        stopped = await s.store.agents.get(**owner)
        assert stopped["status"] == "paused" and not stopped.get("outputs")
        queued = await s.store.agents.control(**owner, action="resume", expected_revision=stopped["revision"])
        assert queued["steps"][0] == stopped["steps"][0]
        s.responses.extend([
            _proposal(),
            _proposal(path="formatter.py", old_text="return n", new_text="return str(n)"),
            _answer("Ready."), _coding_status(), _answer("Reviewed."), _coding_status(),
        ])
        assert await runtime.run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, (saved["error"], s.responses)
    focused = [_task_context(call) for call in _content_requests(s)
               if call.get("format", {}).get("title") == "_ReleaseEdit"]
    assert [item["revision"] for item in focused] == [1, 1, 2]
    assert [group["count"] for group in focused[1]["failures"]] == [2]
    assert list(focused[1]["implementation"]) == ["counter.py"]
    assert focused[1]["failures"][0]["example"]["path"] == "counter.py"
    assert list(focused[2]["implementation"]) == ["formatter.py"]
    assert [j["revision"] for j in jobs] == [1, 2, 3, 3]
    assert [output["workspace_revision"] for output in saved["outputs"]] == [3]
    assert jobs[-1]["files"]["test_acceptance.py"] == _FILES["test_acceptance.py"]


@pytest.mark.parametrize("investigate", [False, True])
async def test_late_repair_cannot_overwrite_a_newer_workspace(file_state, tmp_path, monkeypatch, investigate):
    s = file_state
    owner = await _create(s, files={**_FILES, "helper.py": "value = 0\n"})
    task = await s.store.agents.get(**owner)
    project = {"user_id": owner["user_id"], "project_id": task["project_context"]["project_id"]}
    s.responses.append(_answer("Done."))
    if investigate:
        s.responses.extend([
            _proposal(action="skip"), _coding_call(action="read", path="helper.py", revision=1),
            _answer("Inspected the helper."),
        ])
    s.responses.append(_proposal())

    async def concurrent_edit():
        if (requests := _content_requests(s)) and requests[-1].get("format", {}).get("title") == "_ReleaseEdit":
            if investigate and "helper.py" not in _task_context(requests[-1])["implementation"]:
                return
            _edit(s.store, **project, expected_revision=1, changes={"counter.py": "newer = True\n"})

    async def answer(job):
        return _implementation_failure(job)

    s.on_chat = concurrent_edit
    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "failed" and "changed before the repair" in saved["error"]
    assert not saved.get("outputs") and len(jobs) == 1
    head = _snapshot(s.store, **project)
    assert head["revision"] == 2 and head["files"]["counter.py"] == "newer = True\n"


@pytest.mark.parametrize("interrupt", ["cancel", "workspace_edit"])
async def test_late_trial_cannot_commit_over_cancel_or_other_edits(file_state, tmp_path, monkeypatch, interrupt):
    s = file_state
    owner = await _create(s)
    task = await s.store.agents.get(**owner)
    project = {"user_id": owner["user_id"], "project_id": task["project_context"]["project_id"]}
    s.responses.extend([_coding_call(action="test", revision=1), _proposal()])

    async def answer(job):
        if job["revision"] == 1:
            return _implementation_failure(job)
        if job["preset"] == "python-acceptance":
            assert _snapshot(s.store, **project)["files"] == _FILES
            if interrupt == "cancel":
                live = await s.store.agents.get(**owner)
                await s.store.agents.control(**owner, expected_revision=live["revision"], action="cancel")
            else:
                _edit(s.store, **project, expected_revision=1, changes={"counter.py": "newer = True\n"})
        return _result(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert [job["revision"] for job in jobs] == [1, 2, 2]
    assert saved["test_result"]["revision"] == 1 and not saved.get("outputs")
    head = _snapshot(s.store, **project)
    if interrupt == "cancel":
        assert saved["status"] == "cancelled"
        assert head["revision"] == 1 and head["files"] == _FILES
    else:
        assert saved["status"] == "failed" and "changed before the repair" in saved["error"]
        assert head["revision"] == 2 and head["files"]["counter.py"] == "newer = True\n"


@pytest.mark.parametrize("interrupted", ["before_commit", "after_commit"])
async def test_worker_restart_finishes_repair_before_another_model_call(
    file_state, tmp_path, monkeypatch, interrupted,
):
    s = file_state
    owner = await _create(s)
    s.responses.extend([
        _coding_call(action="test", revision=1), _proposal(),
        _answer("Rechecked the source."), _coding_status(), _answer("Reviewed."), _coding_status(),
    ])
    commit = s.store.agents.commit_workspace_repair_locked
    reconcile = s.store.agents.actions.reconcile
    task = await s.store.agents.get(**owner)
    project = {"user_id": owner["user_id"], "project_id": task["project_context"]["project_id"]}

    def interrupt_transaction(*args, **kwargs):
        commit(*args, **kwargs)
        raise asyncio.CancelledError

    async def crash(lease, action, *, failed):
        result = await reconcile(lease, action, failed=failed)
        if action.command.kind == "workspace_repair":
            assert result
            raise asyncio.CancelledError
        return result

    async def answer(job):
        assert len(_content_requests(s)) == (3 if job["revision"] == 1 else 4)
        assert _snapshot(s.store, **project)["files"] == _FILES
        return _implementation_failure(job) if job["revision"] == 1 else _result(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        with monkeypatch.context() as scoped:
            if interrupted == "before_commit":
                scoped.setattr(s.store.agents, "commit_workspace_repair_locked", interrupt_transaction)
            else:
                scoped.setattr(s.store.agents.actions, "reconcile", crash)
            with pytest.raises(asyncio.CancelledError):
                await AgentRuntime(s.store.agents, s.executor).run_once()
        path = s.store.path
        s.store.close()
        s.store = s.app.state.application_store = ApplicationStore(path)
        queued = await s.store.agents.get(**owner)
        assert queued["status"] == "queued" and not queued.get("outputs")
        rows = s.store._conn.execute(
            "SELECT kind,base_revision FROM app_agent_actions WHERE task_id=? AND state='pending'",
            (owner["task_id"],),
        ).fetchall()
        retry = interrupted == "before_commit"
        assert [tuple(row) for row in rows] == ([("workspace_repair", 1)] if retry else [])
        assert queued["test_result"]["current"]
        assert queued["test_result"]["revision"] == _snapshot(s.store, **project)["revision"] == (1 if retry else 2)
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, (saved["error"], s.responses)
    assert saved["steps"][0] == queued["steps"][0]
    assert [j["revision"] for j in jobs] == ([1, 2, 2, 2, 2] if retry else [1, 2, 2])
    assert _task_context(_content_requests(s)[4])["current_workspace"]["test_result"]["status"] == "passed"
    assert [output["workspace_revision"] for output in saved["outputs"]] == [2]


@pytest.mark.parametrize("waiting", [False, True])
async def test_regressing_repair_is_discarded_before_alternate_patch(
    file_state, tmp_path, monkeypatch, waiting,
):
    s = file_state
    owner = await _create(s)
    task = await s.store.agents.get(**owner)
    project = {"user_id": owner["user_id"], "project_id": task["project_context"]["project_id"]}
    s.responses.extend([
        _coding_call(action="test", revision=1), _proposal(),
        _answer("Try a different fix."), _line_proposal(new_text="def count(items): return sum(1 for _ in items)"),
        _answer("Fixed."), _coding_status(), _answer("Reviewed."), _coding_status(),
    ])

    async def answer(job):
        assert _snapshot(s.store, **project)["files"] == _FILES
        if job["revision"] == 1:
            return _implementation_failure(job)
        if "return len(items)" in job["files"]["counter.py"]:
            if waiting:
                await s.store.agents.create(
                    user_id=owner["user_id"], objective="Other work", request_id="other-owner-task",
                )
            result = _implementation_failure(job)
            result["issues"][0].update(path="test_acceptance.py", line=5, exception="TypeError")
            return result
        return _result(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        runtime = AgentRuntime(s.store.agents, s.executor, max_attempts=1)
        assert await runtime.run_once()
        if waiting:
            queued = await s.store.agents.get(**owner)
            assert queued["status"] == "queued" and queued["test_result"]["revision"] == 1
            assert [job["revision"] for job in jobs] == [1, 2]
            other_stages = []

            async def other(current, stage):
                assert current["objective"] == "Other work"
                other_stages.append(stage)
                return "Done."

            assert await AgentRuntime(s.store.agents, other).run_once()
            assert other_stages == ["plan", "research", "review"]
            assert await runtime.run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, (saved["error"], s.responses)
    assert saved["attempts"] == 1
    assert [j["revision"] for j in jobs] == [1, 2, 2, 2]
    assert all(job["files"]["test_acceptance.py"] == _FILES["test_acceptance.py"] for job in jobs)
    assert "sum(1 for _ in items)" in jobs[2]["files"]["counter.py"]
    assert _snapshot(s.store, **project)["files"] == jobs[2]["files"] == jobs[3]["files"]
    assert saved["outputs"][0]["workspace_revision"] == 2
    rows = s.store._conn.execute(
        "SELECT state,arguments_json FROM app_agent_actions WHERE task_id=? AND kind='workspace_repair' "
        "ORDER BY action_id", (owner["task_id"],),
    ).fetchall()
    assert [tuple(row) for row in rows] == [("rejected", None), ("committed", None)]
    activity = await s.store.agents.events(**owner)
    repairs = [event for event in reversed(activity["items"]) if event.get("workspace", {}).get("action") == "repair"]
    discarded, accepted = repairs
    assert discarded["state"] == "failed"
    assert discarded["workspace"] == {"action": "repair", "outcome": "discarded", "revision": 1}
    assert accepted["state"] == "completed"
    assert accepted["workspace"]["revision"] == 2 and accepted["workspace"]["outcome"] == "saved"
    assert "private failure" not in str(activity)


async def test_rerun_of_tool_failure_uses_legacy_test_receipt_before_open_work(
    file_state, tmp_path, monkeypatch,
):
    s = file_state
    owner = await _create(s)
    s.responses.extend([_coding_call(action="test", revision=1)])

    async def answer(job):
        return _implementation_failure(job) if job["revision"] == 1 else _result(job)

    async def old_executor(task, stage):
        outcome = await s.executor(task, stage)
        if stage == "research":
            raise AgentDispatchStoppedError("This tool is unavailable to the agent.")
        return outcome

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, old_executor).run_once()
        failed = await s.store.agents.get(**owner)
        assert failed["status"] == "failed" and failed["test_result"]["errors"] == 1
        with s.store._lock, s.store._conn:
            s.store._conn.execute(
                "UPDATE app_agent_tasks SET steps_json=json_remove(steps_json,"
                "'$[1].release_check.outcomes','$[1].release_check.repeats') WHERE task_id=?",
                (owner["task_id"],),
            )
        queued = await s.store.agents.control(**owner, action="rerun", expected_revision=failed["revision"])
        assert queued["steps"][0] == failed["steps"][0]
        start = len(_content_requests(s))
        s.responses.extend([_proposal(), _answer("Fixed."), _coding_status(), _answer("Reviewed."), _coding_status()])
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    first = _content_requests(s)[start]
    assert first["format"]["title"] == "_ReleaseEdit" and not first.get("tools")
    assert _task_context(first)["revision"] == 1
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses
    assert [j["revision"] for j in jobs] == [1, 2, 2]


@pytest.mark.parametrize("preset", ["python-unittest", "python-acceptance"])
async def test_transient_worker_loss_retries_only_the_interrupted_check(file_state, tmp_path, monkeypatch, preset):
    s = file_state
    owner = await _create(s)
    s.responses.extend([
        _coding_call(action="test", revision=1), _proposal(),
        _answer("Verified."), _coding_status(), _answer("Reviewed."), _coding_status(),
    ])

    async def answer(job):
        if job["revision"] == 1:
            return _implementation_failure(job)
        # There are no new model calls, source edits or GPU reservations between attempts.
        assert len(_content_requests(s)) == 4 and s.app.state.gate.pressure_snapshot()["in_use"] == 0
        if job["preset"] == preset and jobs.count(job) == 1:
            return {"error": "runner_stopped"}
        return _result(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, saved["error"]
    assert [(job["revision"], job["preset"]) for job in jobs] == [
        (1, "python-unittest"), (2, "python-unittest"), (2, preset), (2, "python-acceptance"),
    ]
    assert jobs[1]["files"] == jobs[2]["files"] == jobs[3]["files"]
    assert [output["workspace_revision"] for output in saved["outputs"]] == [2]


async def test_unavailable_worker_retries_saved_repair_without_rewriting(file_state, tmp_path, monkeypatch):
    s = file_state
    owner = await _create(s)
    s.responses.extend([_coding_call(action="test", revision=1), _proposal()])

    async def answer(job):
        if job["revision"] == 1:
            return _implementation_failure(job)
        assert len(_content_requests(s)) == 4
        return {"error": "unavailable"} if len(jobs) <= 3 else _result(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        runtime = AgentRuntime(s.store.agents, s.executor)
        assert await runtime.run_once()
        paused = await s.store.agents.get(**owner)
        assert paused["status"] == "paused" and "Revision 1 is unchanged" in paused["error"]
        assert "Python suite could not be verified" in paused["error"]
        assert not paused.get("outputs") and paused["test_result"]["current"]
        assert paused["test_result"]["revision"] == 1
        assert [j["revision"] for j in jobs] == [1, 2, 2]
        await s.store.agents.control(**owner, action="resume", expected_revision=paused["revision"])
        s.responses.extend([_answer("Fixed."), _coding_status(), _answer("Reviewed."), _coding_status()])
        assert await runtime.run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses
    assert [j["revision"] for j in jobs] == [1, 2, 2, 2, 2]
    assert saved["outputs"][0]["workspace_revision"] == 2


async def test_invalid_acceptance_result_names_the_check_and_withholds_zip(file_state, tmp_path, monkeypatch):
    s = file_state
    owner = await _create(s)
    s.responses.append(_answer("Done."))

    async def answer(job):
        return {"error": "invalid_result"} if job["preset"] == "python-acceptance" else _result(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    paused = await s.store.agents.get(**owner)
    assert paused["status"] == "paused" and "Separate acceptance run" in paused["error"]
    assert "worker rejected" in paused["error"]
    assert not paused.get("outputs") and not paused.get("test_result")
    assert [job["preset"] for job in jobs] == ["python-unittest", "python-acceptance"]


async def test_failed_revisions_cannot_fund_an_endless_edit_cycle(file_state, tmp_path, monkeypatch):
    s = file_state
    owner = await _create(s)
    limit = AgentRounds.STALL_THRESHOLD
    s.responses.extend([_coding_call(action="test", revision=1), _proposal(action="skip")])
    for revision in range(1, limit + 1):
        s.responses.append(_coding_call(action="append", expected_revision=revision,
                                        path="counter.py", new_text=f"# try {revision}\n"))

    async def answer(job):
        result = _implementation_failure(job)
        result["issues"][0]["message"] = f"Different console text {job['revision']}"
        return result

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "paused" and "same failing tests" in saved["error"]
    assert not saved.get("outputs") and not s.responses
    assert [j["revision"] for j in jobs] == list(range(1, limit + 2))
    assert all("repair_investigation" in _task_context(r) for r in _content_requests(s)[4:])


async def test_progress_continues_past_the_checkpoint_history_window(file_state, tmp_path, monkeypatch):
    s = file_state
    names = [f"count_{i}" for i in range(MAX_WORK_CHECKPOINTS + 2)]
    source = "".join(f"def {name}(xs): return 0\n" for name in names)
    tests = "import counter, unittest\nclass Counts(unittest.TestCase):\n" + "".join(
        f"    def test_{name}(self): self.assertEqual(counter.{name}([1]), 1)\n" for name in names
    )
    owner = await _create(s, files={"counter.py": source, "test_acceptance.py": tests})
    s.responses.append(_coding_call(action="test", revision=1))
    for name in names:
        s.responses.append(_proposal(old_text=f"{name}(xs): return 0", new_text=f"{name}(xs): return len(xs)"))
    s.responses.extend([_answer("Fixed."), _coding_status(), _answer("Reviewed."), _coding_status()])

    async def answer(job):
        assert job["files"]["test_acceptance.py"] == tests
        issues = [
            {"kind": "failure", "test_id": f"test_acceptance.py::Counts.test_{name}",
             "exception": "AssertionError", "message": "0 != 1", "path": "counter.py", "line": line}
            for line, name in enumerate(names, 1) if f"{name}(xs): return 0" in job["files"]["counter.py"]
        ]
        if issues:
            return _receipt(revision=job["revision"], tests_run=len(names), skipped=0, exit_code=1,
                            status="failed", failures=len(issues), issues=issues, omitted_issues=0)
        return _receipt(revision=job["revision"], preset=job["preset"], tests_run=len(names), skipped=0)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, saved["error"]
    assert len(saved["steps"][1]["work_checkpoints"]) == MAX_WORK_CHECKPOINTS
    final = len(names) + 1
    assert [job["revision"] for job in jobs] == [*range(1, final + 1), final]
    assert saved["outputs"][0]["workspace_revision"] == final
    assert jobs[-1]["files"]["counter.py"] == source.replace("return 0", "return len(xs)")


@pytest.mark.parametrize("private", [False, True])
async def test_failed_test_overrides_success_claim_then_retests_and_publishes_exact_bytes(
    file_state, tmp_path, monkeypatch, private,
):
    s = file_state
    owner = await _create(s, private=private)
    s.responses.extend([
        _coding_call("create_file", format="zip", filename="library.zip", workspace_revision=1),
        _answer("All checks passed."),  # no manual test, force Audrey's own check
        _coding_call(action="replace", expected_revision=1, path="counter.py", old_text="0", new_text="len(items)"),
        _answer("Corrected the count implementation."), _coding_status(),
        _answer("The corrected release is ready."), _coding_status("zip_missing"),
    ])

    async def answer(job):
        assert s.app.state.gate.pressure_snapshot()["in_use"] == 0
        if job["revision"] == 1:
            return _result(job, status="failed", failures=1, exit_code=1, output="count failed")
        return _result(job, output="counted two" if job["preset"] == "python-acceptance" else "suite")

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed", (saved["error"], jobs, s.responses)
    assert not s.responses
    assert [(j["revision"], j["preset"]) for j in jobs] == [
        (1, "python-unittest"), (2, "python-unittest"), (2, "python-acceptance"),
    ]
    assert jobs[0]["files"] == _FILES
    assert len(saved["outputs"]) == 1
    output = saved["outputs"][0]
    assert output["filename"] == "library.zip" and output["workspace_revision"] == 2
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        download = await client.get(output["download_url"])
        detail = await client.get(f"/api/agents/{owner['task_id']}")
        listing = await client.get("/api/agents")
    assert detail.status_code == listing.status_code == 200
    assert detail.json()["acceptance_result"] == {
        **_result(jobs[2], output="counted two"), "tested_at": saved["test_result"]["tested_at"], "current": True,
    }
    assert "acceptance_result" not in listing.json()["items"][0]
    assert "counted two" not in listing.text
    assert download.status_code == 200 and download.content == _output(s, output["file_id"]).read_bytes()
    with zipfile.ZipFile(_output(s, output["file_id"])) as archive:
        tree = {path: archive.read(path).decode() for path in archive.namelist()}
    assert tree == jobs[1]["files"] == jobs[2]["files"] == {**_FILES, "counter.py": "def count(items): return len(items)\n"}
    assert "Verified Python ZIP" in saved["result"] and "counted two" in saved["result"]
    assert "failed at revision 1 (1 failed, 0 errors)" in saved["result"] and output["download_url"] in saved["result"]
    assert saved["test_result"]["preset"] == "python-unittest"
    assert all("release_check" not in step and "release_download" not in step for step in saved["steps"])
    assert any("count failed" in json.dumps(_task_context(r)) for r in _content_requests(s))


@pytest.mark.parametrize("outcome", ["skip", "empty", "failed", "wrong_preset", "stale_revision"])
async def test_release_does_not_accept_missing_skipped_failed_or_unrelated_evidence(
    file_state, tmp_path, monkeypatch, outcome,
):
    s = file_state
    owner = await _create(s)
    s.responses.extend([_answer("The project is done."), _answer("It is already tested.")])

    async def answer(job):
        if outcome == "skip":
            return _receipt(tests_run=2, skipped=1)
        if job["preset"] == "python-unittest":
            return _result(job)
        if outcome == "empty":
            return _receipt(preset="python-acceptance", status="no_tests", tests_run=0, skipped=0, exit_code=5)
        if outcome == "failed":
            return _result(job, status="failed", failures=1, exit_code=1, output="hidden guest message")
        if outcome == "wrong_preset":
            return _receipt(skipped=0)
        return _receipt(preset="python-acceptance", revision=2, skipped=0)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    expected_status = "paused" if outcome in {"skip", "empty", "failed"} else "failed"
    assert saved["status"] == expected_status and not saved.get("outputs") and not saved["result"]
    assert "hidden guest message" not in saved["error"]
    with s.store._lock:
        work = next(item for item in s.store.agents._load(**owner)["steps"] if item["id"] == "research")
        assert ("failure" in work.get("release_check", {})) == (outcome == "failed")
    assert len(jobs) == (1 if outcome == "skip" else 2)
    if outcome in {"empty", "failed"}:
        assert saved["test_result"]["preset"] == "python-unittest"
        assert saved["acceptance_result"]["status"] == ("no_tests" if outcome == "empty" else "failed")
        assert "needs repair" in saved["error"] and not s.responses
        repair = _task_context(_content_requests(s)[-1])
        assert repair["acceptance_run"]["preset"] == "python-acceptance"
    if outcome == "skip":
        assert "skipped" in saved["error"] and "acceptance_result" not in saved


async def test_review_edit_invalidates_green_suite_and_requires_repair(file_state, tmp_path, monkeypatch):
    s = file_state
    owner = await _create(s)
    s.responses.extend([
        _coding_call(action="test", revision=1), _answer("Initial tests complete."),
        _coding_call("create_file", format="zip", filename="library.zip", workspace_revision=1),
        _coding_call(action="append", expected_revision=1, path="counter.py", new_text="# more work\n"),
        _answer("Revised the library in review."),
        _coding_call(action="replace", expected_revision=2, path="counter.py", old_text="0", new_text="len(items)"),
        _answer("I fixed the implementation."), _coding_status(),
    ])

    async def answer(job):
        if job["revision"] == 2:
            return _result(job, status="failed", errors=1, exit_code=1, output="fresh finding")
        return _result(job, output="accepted")

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed", saved["error"]
    assert [j["revision"] for j in jobs] == [1, 1, 2, 3, 3]
    assert saved["outputs"][0]["workspace_revision"] == 3 and "failed at revision 2" in saved["result"]
    assert len(saved["outputs"]) == 1 and not s.responses


async def test_review_rechecks_each_new_failure_even_after_a_previous_repair(file_state, tmp_path, monkeypatch):
    s = file_state
    owner = await _create(s, files={**_FILES, "counter.py": "def count(items): return len(items)\n"})
    s.responses.extend([
        _answer("Ready for review."),
        _coding_call(action="replace", path="counter.py", expected_revision=1, old_text="len(items)", new_text="0"),
        _coding_call(action="test", revision=2), _proposal(),
        _coding_call(action="append", path="counter.py", expected_revision=3, new_text="def size(xs): return -1\n"),
        _coding_call(action="test", revision=4), _proposal(old_text="return -1", new_text="return count(xs)"),
        _answer("Reviewed both fixes."), _coding_status(),
    ])

    async def answer(job):
        if job["revision"] in {2, 4}:
            result = _implementation_failure(job)
            result["issues"][0]["line"] = 1 if job["revision"] == 2 else 2
            return result
        return _result(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, saved["error"]
    assert [j["revision"] for j in jobs] == [1, 1, 2, 3, 3, 4, 5, 5]
    assert [output["workspace_revision"] for output in saved["outputs"]] == [5]
    assert "return count(xs)" in jobs[-1]["files"]["counter.py"]


async def test_rerun_of_completed_release_keeps_plan_and_rechecks_unchanged_archive(file_state, tmp_path, monkeypatch):
    s = file_state
    owner = await _create(s)
    s.responses.extend([_answer("Work done."), _answer("Ready."), _coding_status()])

    async def answer(job):
        return _result(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        runtime = AgentRuntime(s.store.agents, s.executor)
        assert await runtime.run_once()
        first = await s.store.agents.get(**owner)
        queued = await s.store.agents.control(**owner, action="rerun", expected_revision=first["revision"])
        assert queued == await s.store.agents.get(**owner)
        assert queued["steps"][0] == first["steps"][0] and queued["python_release"] == "library.zip"
        assert not queued["outputs"][0]["current"]
        assert "test_result" not in queued and "acceptance_result" not in queued
        s.responses.extend([_answer("No changes needed."), _coding_status(), _answer("Reviewed."), _coding_status()])
        assert await runtime.run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed", (saved["error"], s.responses)
    assert saved["outputs"] == first["outputs"] and not s.responses
    assert [job["preset"] for job in jobs] == ["python-unittest", "python-acceptance"] * 2


async def test_disk_tampering_before_publication_does_not_create_a_download(file_state, tmp_path, monkeypatch):
    from audrey import agent_files

    s = file_state
    owner = await _create(s)
    s.responses.extend([_answer("Work done."), _answer("Review done."), _coding_status()])
    write = agent_files._write_new
    changed = []

    def corrupt(path, data):
        if path.suffix == ".zip":
            changed.append(path)
            # A valid ZIP with extra bytes still decodes to the same source.
            data += b"unexpected"
        write(path, data)

    monkeypatch.setattr(agent_files, "_write_new", corrupt)

    async def answer(job):
        return _result(job)

    async with _worker(tmp_path, monkeypatch, answer):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "failed" and not saved.get("outputs")
    assert "differ" in saved["error"]
    assert changed and not changed[0].exists()


@pytest.mark.parametrize("change", ["none", "disk", "catalog", "workspace"])
async def test_recovery_after_review_verifies_the_original_download(file_state, tmp_path, monkeypatch, change):
    from test_coding_workspaces import _edit

    s = file_state
    owner = await _create(s)
    s.responses.extend([_answer("Work done."), _answer("Reviewed."), _coding_status()])

    async def answer(job):
        return _result(job)

    async def interrupted(**_):
        raise asyncio.CancelledError

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        with monkeypatch.context() as scoped:
            scoped.setattr(s.store.agents, "complete", interrupted)
            with pytest.raises(asyncio.CancelledError):
                await AgentRuntime(s.store.agents, s.executor).run_once()
        queued = await s.store.agents.get(**owner)
        assert queued["status"] == "queued" and queued["steps"][-1]["status"] == "completed"
        file_id = queued["outputs"][0]["file_id"]
        if change == "disk":
            _output(s, file_id).write_bytes(b"replacement")
        if change == "catalog":
            with s.files_db._lock, s.files_db._transaction_locked():
                s.files_db._conn.execute("DELETE FROM uploads WHERE file_id=?", (file_id,))
        if change == "workspace":
            _edit(s.store, user_id=s.owner.user_id, project_id=queued["project_context"]["project_id"],
                  expected_revision=1, changes={"other.py": "# new state"})
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert len(jobs) == 2 and not s.responses
    if change == "none":
        assert saved["status"] == "completed" and file_id in saved["result"]
    else:
        assert saved["status"] == "failed" and not saved["result"]
        assert "verified" in saved["error"]
    assert saved["acceptance_result"]["current"] == saved["test_result"]["current"] == (change != "workspace")


def test_console_cannot_close_markdown_or_exhaust_the_result_space():
    from audrey.agent_python_release import verification_report

    suite = _receipt(current=True, skipped=0)
    check = {"revision": 1, "acceptance": _receipt(preset="python-acceptance", skipped=0, output=chr(96) * 4096)}
    record = {"python_release": "library.zip", "test_result": suite,
              "steps": [{"id": "research", "release_check": check}]}
    report = verification_report(record, 1, "x" * 60000)
    assert len(report.encode()) <= 64000 and report.count(chr(96) * 3) == 2
    assert "Acceptance console (shortened)" in report
    long = verification_report(record, 1, "🌲" * 16000)
    assert len(long.encode()) <= 64000 and long.endswith("retain verification results.]")
