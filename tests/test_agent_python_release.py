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

from audrey.agent_runtime import AgentRuntime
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


async def _create(s, *, private=False):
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
            {"path": path, "content": content} for path, content in _FILES.items()
        ]),
    ])
    return {"user_id": s.owner.user_id, "task_id": task["id"]}


def _output(s, file_id):
    return Path(s.app.state.cfg.raw["kb"]["upload_root"]) / sanitize_user(s.owner.storage_namespace) / f"{file_id}.zip"


def _result(job, **changes):
    return _receipt(revision=job["revision"], preset=job["preset"], tests_run=1, skipped=0, **changes)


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
    checkpoint = coding_handoff(context, current, revision=1, edited_revision=None)
    assert "still needs verification" in checkpoint.summary
    assert "Separate acceptance run" in checkpoint.next_step
    assert "retest" in checkpoint.next_step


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
        _answer("Corrected the count implementation."),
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
    assert saved["status"] == "failed" and not saved.get("outputs") and not saved["result"]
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
