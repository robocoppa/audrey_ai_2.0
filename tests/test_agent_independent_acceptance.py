"""A real Agent lease, local transport fixture, worker socket, SQLite checkpoints and ZIP publication."""
from __future__ import annotations

import json
import zipfile

import httpx
import pytest
from test_agent_executor import _answer, _coding_call, _coding_status, _content_requests
from test_agent_executor import file_state as file_state
from test_agent_executor import state as state
from test_agent_python_release import _output, _proposal, _result
from test_agent_release_approval import _restart, _unpublished
from test_agent_test_receipts import _issue, _receipt
from test_agent_test_worker import _worker
from test_coding_workspaces import _edit, _snapshot

from audrey.agent_independent_author import AUDIT_FORMAT, AUTHOR_FORMAT, CASE_FORMAT, SPLIT_FORMAT
from audrey.agent_runtime import AgentRuntime

# The builder's passing test misses the zero-only implementation.
_BUILDER = """import unittest
from counter import count

class BuilderOnly(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(count([]), 0)
"""
_REVIEWER = """import unittest
from counter import count

class IndependentUse(unittest.TestCase):
    def test_repetition(self):
        self.assertEqual(count(['a', 'a']), 2)
    def test_unchanged(self):
        items = [3, 4]
        count(items)
        self.assertEqual(items, [3, 4])
"""
_CHALLENGE = _answer(json.dumps({"source": _REVIEWER}))
_FILES = {
    "counter.py": "def count(items): return 0\n",
    "test_acceptance.py": _BUILDER,
    "README.md": "Call counter.count(items).",
}


async def _create(s, *, private=False, approval=False, files=None, objective=None):
    s.app.state.cfg.raw["private_processing"] = {"enabled": True}
    project = await s.store.projects.create(user_id=s.owner.user_id, name="Counter", private_required=private)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        response = await client.post("/api/agents", json={
            "objective": objective or "Count all items including repetitions. Never modify the input.",
            "project_id": project.project_id, "coding_workspace": True, "python_release": "library.zip",
            "require_release_approval": approval, "request_id": "independent",
        })
        assert response.status_code == 201, response.text
        task = response.json()
        assert task["independent_acceptance"] and "independent_result" not in task
    s.responses.extend([
        _answer("Builder plan marker"),
        _coding_call(action="apply", expected_revision=0,
                     changes=[{"path": key, "content": text} for key, text in (files or _FILES).items()]),
        _coding_call(action="test", revision=1),
        _answer("Builder report marker"),
    ])
    return {"user_id": s.owner.user_id, "task_id": task["id"]}


def _authors(s):
    return [payload for payload in _content_requests(s) if payload.get("format") == AUTHOR_FORMAT]


def _independent(job, **changes):
    return _receipt(**{
        "revision": job["revision"], "preset": job["preset"], "tests_run": 2, "skipped": 0,
        "output": "independent output", **changes,
    })


def _failure(job):
    return _independent(job, status="failed", failures=1, exit_code=1, omitted_issues=0, issues=[_issue(
        test_id="test_acceptance.py::IndependentUse.test_repetition", path="test_acceptance.py", line=6,
        message="0 != 2",
    )])


@pytest.mark.parametrize("scope_first", [False, True])
async def test_reviewer_repairs_scope_and_state_before_first_run(file_state, tmp_path, monkeypatch, scope_first):
    s = file_state
    owner = await _create(s, files={**_FILES, "counter.py": "def count(items): return len(items)\n"})
    local_import = _REVIEWER.replace("from counter import count", "import counter").replace(
        "        self.assertEqual(count", "        from counter import count\n        self.assertEqual(count",
    )
    bad_sequence = _REVIEWER.replace(
        "        count(items)", "        self.assertFalse(count(items))\n        self.assertTrue(count(items))",
    )
    if scope_first:
        s.responses.append(_answer(json.dumps({"source": local_import})))
    s.responses.extend([
        _answer(json.dumps({"source": bad_sequence})),
        _answer('{"transition":"missing_change","verdict":"consistent"}'),
        _answer(json.dumps({
            "blocked": ["from counter import count", "self.assertFalse(count([]))"],
            "allowed": ["from counter import count", "self.assertTrue(count([3, 4]))"],
            "other_behavior": ["from counter import count", "self.assertEqual(count([2, 2]), 2)"],
        })),
        _answer('{"verdict":"consistent"}'),
        _answer("Confirmed."), _coding_status(),
    ])

    async def answer(job):
        return _result(job) if job["files"]["test_acceptance.py"] == _BUILDER else _independent(job, tests_run=3)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, saved["error"]
    assert [job["revision"] for job in jobs] == [1, 1, 1]
    assert "self.assertFalse(count([]))" in jobs[-1]["files"]["test_acceptance.py"]
    if scope_first:
        _, second = _authors(s)
        assert "undefined name" in second["messages"][0]["content"]
        assert json.loads(second["messages"][-1]["content"])["previous_draft"]["source"] == local_import
    else:
        assert len(_authors(s)) == 1
    final, = [p for p in _content_requests(s) if p.get("format") == SPLIT_FORMAT]
    assert "opposite results" in final["messages"][0]["content"]
    assert json.loads(final["messages"][-1]["content"])["previous_draft"]["source"] == bad_sequence
    assert "test_blocked(self)" in jobs[-1]["files"]["test_acceptance.py"]
    assert "test_allowed(self)" in jobs[-1]["files"]["test_acceptance.py"]
    assert "test_other_behavior(self)" in jobs[-1]["files"]["test_acceptance.py"]
    assert "including the documented launch" not in saved["result"]


async def test_persistent_transition_rejections_never_run_or_replace_product_tests(
    file_state, tmp_path, monkeypatch, caplog,
):
    s = file_state
    owner = await _create(s)
    repeated = ["self.assertFalse(count([]))", "self.assertTrue(count([]))"]
    module = _REVIEWER.replace("count(items)", "\n        ".join(repeated))
    split = {
        "blocked": ["from counter import count", *repeated],
        "allowed": ["from counter import count", "self.assertTrue(count([1]))"],
        "other_behavior": ["from counter import count", "self.assertEqual(count([1, 1]), 2)"],
    }
    for draft in ({"source": module}, split, split):
        s.responses.extend([
            _answer(json.dumps(draft)), _answer('{"transition":"missing_change","verdict":"setup"}'),
        ])

    async def answer(job):
        assert job["files"]["test_acceptance.py"] == _BUILDER
        return _result(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "paused" and "before execution" in saved["error"]
    assert len(jobs) == 2 and not s.responses and not saved.get("independent_result")
    assert caplog.text.count("reason=transition format=module") == 1
    assert caplog.text.count("reason=transition format=split") == 2
    assert "assertFalse(count" not in caplog.text
    _unpublished(s, saved)


async def test_last_draft_transition_recovers_without_losing_launch_or_rewriting_saved_work(
    file_state, tmp_path, monkeypatch,
):
    s = file_state
    owner = await _create(s, files={
        **_FILES, "README.md": "Run `python -m counter`.", "counter.py": "def count(items): return len(items)",
    })
    launch = {"target": "counter", "argv": [], "stdin": "count\nquit\n"}
    bodies = {
        "blocked": ["from counter import count", "self.assertFalse(count([]))"],
        "allowed": ["from counter import count", "self.assertTrue(count([1]))"],
        "other_behavior": ["from counter import count", "self.assertEqual(count([1, 1]), 2)"],
        "launch": launch,
    }
    invalid = _answer(json.dumps({"source": "pass", "launch": launch}))
    s.responses.extend([
        invalid, invalid,
        _answer(json.dumps({
            "scenario": ["from counter import count", "self.assertFalse(count([]))", "self.assertTrue(count([]))"],
            "edge_case": bodies["other_behavior"], "launch": launch,
        })),
        _answer('{"transition":"missing_change","verdict":"setup"}'),
        _answer(json.dumps(bodies)), _answer('{"verdict":"consistent"}'),
    ])

    async def answer(job):
        if job["files"]["test_acceptance.py"] == _BUILDER:
            return _result(job, tests_run=22 if job["preset"] == "python-unittest" else 3)
        # Even a success receipt missing one of these four checks must block publication.
        return _independent(job, tests_run=3 if len(jobs) == 3 else 4)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
        paused = await s.store.agents.get(**owner)
        assert paused["status"] == "paused" and "At least 4 checks" in paused["error"], paused["error"]
        assert len(jobs) == 3 and not s.responses
        _unpublished(s, paused)
        source = jobs[-1]["files"]["test_acceptance.py"]
        assert all(f"def test_{name}(self)" in source for name in (*SPLIT_FORMAT["required"], "documented_launch"))
        assert "self.assertTrue(count([]))" not in source
        with _restart(s) as runtime:
            await s.store.agents.control(**owner, expected_revision=paused["revision"], action="resume")
            s.responses.extend([_answer("Reviewed."), _coding_status()])
            assert await runtime.run_once()
            saved = await s.store.agents.get(**owner)
            assert saved["status"] == "completed" and not s.responses, saved["error"]
            assert [job["revision"] for job in jobs] == [1, 1, 1, 1]
            assert jobs[2] == jobs[3]
            assert "4 independent checks passed including the documented launch" in saved["result"]
            assert saved["test_result"] == paused["test_result"]
            assert saved["acceptance_result"] == paused["acceptance_result"]
            with zipfile.ZipFile(_output(s, saved["outputs"][0]["file_id"])) as archive:
                assert archive.read("test_acceptance.py").decode() == _BUILDER


async def test_legacy_reviewer_name_error_holds_product_edits_and_pin_until_redirect(
    file_state, tmp_path, monkeypatch,
):
    from audrey import agent_independent_acceptance as review

    s = file_state
    owner = await _create(s)
    broken = _REVIEWER.replace("        count(items)", "        missing_helper(items)")
    s.responses.append(_CHALLENGE)
    line = next(n for n, text in enumerate(broken.splitlines(), 1) if "missing_helper" in text)

    async def answer(job):
        if job["files"]["test_acceptance.py"] == _BUILDER:
            return _result(job)
        assert job["files"]["test_acceptance.py"] == broken
        return _independent(job, status="failed", errors=1, failures=1, exit_code=1, omitted_issues=0, issues=[
            *_failure(job)["issues"],
            _issue(kind="error", exception="NameError", test_id="test_acceptance.py::IndependentUse.test_unchanged",
                   path="test_acceptance.py", line=line, message="private missing name"),
        ])

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        # Simulate a reviewer module accepted before the lexical scope check existed.
        with monkeypatch.context() as old:
            old.setattr(review, "parse_challenge", lambda *a, **kw: broken)
            assert await AgentRuntime(s.store.agents, s.executor).run_once()
        paused = await s.store.agents.get(**owner)
        assert paused["status"] == "paused" and "undefined name" in paused["error"]
        assert "missing_helper" not in paused["error"] and "Change direction" in paused["error"]
        assert paused["independent_result"]["failures"] == paused["independent_result"]["errors"] == 1
        calls = len(s.model_admissions)
        with _restart(s) as runtime:
            await s.store.agents.control(**owner, expected_revision=paused["revision"], action="resume")
            assert await runtime.run_once()
            stopped = await s.store.agents.get(**owner)
            assert stopped["status"] == "paused" and stopped["error"] == paused["error"]
            assert len(jobs) == 3 and len(s.model_admissions) == calls
            assert stopped["independent_result"] == paused["independent_result"]
            _unpublished(s, stopped)
            redirected = await s.store.agents.control(
                **owner, expected_revision=stopped["revision"], action="redirect",
                instruction="Check the same cases with imports in scope.",
            )
            assert "independent_result" not in redirected


async def test_check_stateful_draft_before_pinning_and_never_change_it_after_failure(file_state, tmp_path, monkeypatch):
    s = file_state
    owner = await _create(s, files={**_FILES, "README.md": "Interactive mode\npython -m counter\n"})
    launch = {"target": "counter", "argv": [], "stdin": "q\n"}
    draft = _REVIEWER.replace("count(items)", "items.pop()\n        count(items)")
    s.responses.extend([
        _answer(json.dumps({"source": draft, "launch": launch})),
        _answer('{"verdict":"shared_state"}'),
        _answer(json.dumps({"source": _REVIEWER, "launch": {**launch, "stdin": "count\nq\n"}})),
        _answer('{"verdict":"consistent"}'),
        _proposal(), _answer("Both checks reviewed."), _coding_status(),
    ])

    async def answer(job):
        if job["files"]["test_acceptance.py"] == _BUILDER:
            return _result(job)
        receipt = _failure(job) if job["revision"] == 1 else _independent(job)
        return {**receipt, "tests_run": 3}

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses
    audits = [p for p in _content_requests(s) if p.get("format") == AUDIT_FORMAT]
    assert len(audits) == 2 and all("BuilderOnly" not in str(p) for p in audits)
    assert "items.pop()" in str(audits[0]) and "items.pop()" not in str(audits[1])
    correction = next(p for p in _content_requests(s) if "previous_draft" in str(p))
    assert "Isolate mutable inputs" in correction["messages"][0]["content"]
    assert len(jobs) == 6
    source = jobs[2]["files"]["test_acceptance.py"]
    assert source == jobs[5]["files"]["test_acceptance.py"] and source.startswith(_REVIEWER)
    assert "items.pop()" not in source and "count\\nq\\n" in source


async def test_missing_documented_entry_point_returns_to_editing_and_creates_new_file(
    file_state, tmp_path, monkeypatch,
):
    s = file_state
    owner = await _create(s, files={
        "counter/__init__.py": "def count(items): return len(items)\n",
        "test_acceptance.py": _BUILDER, "README.md": "Run the command\npython -m counter a b\n",
    }, objective="Supply a command line tool and a library for counting items.")
    launch = {"target": "counter", "argv": ["a", "b"], "stdin": ""}
    s.responses.extend([
        _CHALLENGE,  # This would pass, but it ignored the launch example.
        _answer(json.dumps({"source": _REVIEWER, "launch": launch})),
        _proposal(action="skip", old_text="", new_text="", path=""),
        _coding_call(action="apply", expected_revision=1, changes=[{
            "path": "counter/__main__.py", "content": "import sys\nfrom counter import count\nprint(count(sys.argv[1:]))\n",
        }]),
        _answer("Checked the new entry point."), _coding_status(),
    ])

    async def answer(job):
        if job["files"]["test_acceptance.py"] == _BUILDER:
            return _result(job)
        if "counter/__main__.py" in job["files"]:
            return _independent(job, tests_run=3)
        lines = job["files"]["test_acceptance.py"].splitlines()
        line = next(i for i, text in enumerate(lines, 1) if "runpy.run_module(" in text)
        return _independent(job, tests_run=3, status="failed", errors=1, exit_code=1, omitted_issues=0, issues=[_issue(
            kind="error", exception="ImportError", test_id="test_acceptance.py::AudreyCommand.test_documented_launch",
            path="test_acceptance.py", line=line, message="No module named counter.__main__",
        )])

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed", (saved["error"], s.responses)
    assert len(jobs) == 6 and jobs[2]["files"]["test_acceptance.py"] == jobs[5]["files"]["test_acceptance.py"]
    assert jobs[2]["files"]["test_acceptance.py"].startswith(_REVIEWER)
    assert saved["independent_result"]["tests_run"] == 3
    assert "3 independent checks passed including the documented launch" in saved["result"]
    with zipfile.ZipFile(_output(s, saved["outputs"][0]["file_id"])) as archive:
        assert archive.read("test_acceptance.py").decode() == _BUILDER
    assert "counter/__main__.py" not in jobs[0]["files"] and "counter/__main__.py" in jobs[5]["files"]
    authors = [p for p in _content_requests(s) if "launch" in p.get("format", {}).get("required", [])]
    assert len(authors) == 2 and not s.responses
    assert authors[0]["format"]["properties"]["launch"]["properties"]["target"]["enum"] == ["counter"]
    investigation, = [json.loads(msg["content"])["independent_checks"]
                      for req in _content_requests(s) for msg in req["messages"]
                      if msg["role"] == "user" and '"failed_excerpt"' in msg["content"]]
    assert "runpy.run_module" in investigation["failed_excerpt"]["text"]
    assert not investigation["failure_locations"]
    assert "outside the Project" in investigation["test_origin"]


async def test_launch_and_two_behavioral_checks_are_required_across_restart(file_state, tmp_path, monkeypatch):
    s = file_state
    owner = await _create(s, approval=True, files={
        "README.md": "Run `python -m counter`.", "counter.py": "def count(items): return len(items)",
        "test_acceptance.py": _BUILDER,
    })
    launch = {"target": "counter", "argv": [], "stdin": ""}
    s.responses.append(_answer(json.dumps({"source": _REVIEWER, "launch": launch})))

    async def answer(job):
        if job["files"]["test_acceptance.py"] == _BUILDER:
            return _result(job)
        return _independent(job, tests_run=2 if len(jobs) == 3 else 3)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
        stopped = await s.store.agents.get(**owner)
        assert stopped["status"] == "paused" and "At least 3 checks" in stopped["error"]
        assert stopped["independent_result"]["status"] == "error" and "release_approval" not in stopped
        _unpublished(s, stopped)
        with _restart(s) as runtime:
            await s.store.agents.control(**owner, expected_revision=stopped["revision"], action="resume")
            s.responses.extend([_answer("Reviewed."), _coding_status()])
            assert await runtime.run_once()
            saved = await s.store.agents.get(**owner)
            assert saved["approval_pending"] and saved["independent_result"]["tests_run"] == 3
            assert len(jobs) == 4 and jobs[2] == jobs[3] and not s.responses


@pytest.mark.parametrize("private", [False, True])
async def test_fresh_role_catches_uncovered_behavior_repairs_then_replays_same_checks(
    file_state, tmp_path, monkeypatch, private,
):
    s = file_state
    owner = await _create(s, private=private)
    s.responses.extend([_CHALLENGE, _proposal(), _answer("Corrections reviewed."), _coding_status()])

    async def answer(job):
        assert not s.app.state.gate.pressure_snapshot()["in_use"]
        if job["files"]["test_acceptance.py"] == _BUILDER:
            return _result(job, output="original test console")
        return _failure(job) if "return 0" in job["files"]["counter.py"] else _independent(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed", (saved["error"], s.responses)
    assert not s.responses
    reviewer, = _authors(s)
    prompt = json.dumps(reviewer["messages"])
    assert "including repetitions" in prompt and "counter.count" in prompt
    assert all(text not in prompt for text in (
        "BuilderOnly", "Builder report marker", "Builder plan marker", "original test console", "return 0",
    ))
    assert reviewer["model"] == "qwen4:latest" and not reviewer.get("tools") and not s.tool_requests
    repair = next(payload for payload in _content_requests(s) if "old_text" in payload.get("format", {}).get("properties", {}))
    assert "IndependentUse" in str(repair) and "BuilderOnly" not in str(repair)
    assert [(job["revision"], job["preset"]) for job in jobs] == [
        (rev, preset) for rev in (1, 2) for preset in ("python-unittest", "python-acceptance", "python-acceptance")
    ]
    for full, replay, independent in (jobs[:3], jobs[3:]):
        assert full["files"] == replay["files"]
        assert independent["files"] == {**full["files"], "test_acceptance.py": _REVIEWER}
    assert "2 independent checks passed" in saved["result"]
    assert "Independent checks failed at revision 1" in saved["result"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app), base_url="http://test") as client:
        detail = await client.get(f"/api/agents/{owner['task_id']}")
        listing = await client.get("/api/agents")
        activity = await client.get(f"/api/agents/{owner['task_id']}/events")
    assert detail.status_code == listing.status_code == 200
    assert activity.status_code == 200
    assert all(sensitive not in activity.text for sensitive in (
        "BuilderOnly", "counter.py", "return 0", "IndependentUse", "test_acceptance.py", "0 != 2",
        "original test console", "independent output",
    ))
    workspace = [event["workspace"] for event in reversed(activity.json()["items"]) if "workspace" in event]
    assert workspace == [
        {"action": "edit", "revision": 1, "outcome": "saved"},
        {"action": "test", "revision": 1, "outcome": "passed", "check": "acceptance",
         "tests_run": 1, "failures": 0, "errors": 0, "skipped": 0},
        {"action": "test", "revision": 1, "outcome": "failed", "check": "independent",
         "tests_run": 2, "failures": 1, "errors": 0, "skipped": 0},
        {"action": "repair", "revision": 2, "outcome": "saved", "check": "independent",
         "tests_run": 2, "failures": 0, "errors": 0, "skipped": 0},
    ]
    assert "independent output" not in listing.text and "IndependentUse" not in detail.text
    assert detail.json()["independent_result"]["revision"] == 2 and detail.json()["independent_result"]["current"]
    output, = saved["outputs"]
    assert output["workspace_revision"] == 2
    with zipfile.ZipFile(_output(s, output["file_id"])) as archive:
        tree = {path: archive.read(path).decode() for path in archive.namelist()}
    assert tree == jobs[3]["files"] == {**_FILES, "counter.py": "def count(items): return len(items)\n"}


async def test_reviewer_gets_specific_feedback_then_recovers_with_separate_cases(file_state, tmp_path, monkeypatch, caplog):
    s = file_state
    owner = await _create(s, files={**_FILES, "counter.py": "def count(items): return len(items)\n"})
    cases = {
        "scenario": ["from counter import count", "self.assertEqual(count([4, 4, 7]), 3)"],
        "edge_case": ["from counter import count", "self.assertEqual(count([]), 0)"],
    }
    s.responses.extend([
        _answer(json.dumps({"source": "broken(  # discarded private content"})),
        _answer(json.dumps({"source": _REVIEWER.replace("self.assertEqual(items, [3, 4])", "pass")})),
        _answer(json.dumps(cases)), _answer("Reviewed."), _coding_status(),
    ])

    async def answer(job):
        return _result(job) if job["files"]["test_acceptance.py"] == _BUILDER else _independent(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed" and not s.responses, saved["error"]
    assert [job["revision"] for job in jobs] == [1, 1, 1]
    original, retry = _authors(s)
    fallback, = [r for r in _content_requests(s) if r.get("format") == CASE_FORMAT]
    assert "invalid Python syntax" in retry["messages"][0]["content"]
    assert "direct self.assert" in fallback["messages"][0]["content"]
    assert original["messages"][-1] == retry["messages"][-1] == fallback["messages"][-1]
    assert "reason=syntax" in caplog.text and "reason=assertions" in caplog.text
    assert "discarded private content" not in str([retry, fallback, caplog.text])
    assert "BuilderOnly" not in str(fallback) and "IndependentUse" not in str(fallback)
    assert not fallback.get("tools") and fallback["model"] == original["model"]
    source = jobs[-1]["files"]["test_acceptance.py"]
    assert "class IndependentChecks(unittest.TestCase)" in source
    assert all(line in source for lines in cases.values() for line in lines)
    assert saved["independent_result"]["tests_run"] == 2
    with zipfile.ZipFile(_output(s, saved["outputs"][0]["file_id"])) as archive:
        assert archive.read("test_acceptance.py").decode() == _BUILDER


@pytest.mark.parametrize("outcome", ["skipped", "one", "timeout", "mismatched", "malformed"])
async def test_unverified_challenge_never_reaches_approval_or_publication(file_state, tmp_path, monkeypatch, outcome):
    s = file_state
    owner = await _create(s, approval=True)
    if outcome == "malformed":
        s.responses.extend([
            _answer("partial", done_reason="length"), _answer('{"source":"pass"}'),
            _answer('{"scenario":["pass"], "edge_case":["pass"]}'),
        ])
    else:
        s.responses.append(_CHALLENGE)

    async def answer(job):
        if job["files"]["test_acceptance.py"] == _BUILDER:
            return _result(job)
        return _independent(job, **{
            "skipped": {"skipped": 1}, "one": {"tests_run": 1},
            "timeout": {"status": "timeout", "exit_code": None, "tests_run": 0},
            "mismatched": {"revision": 5},
        }[outcome])

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    stopped = await s.store.agents.get(**owner)
    assert stopped["status"] == "paused" and "independent" in stopped["error"].lower(), stopped["error"]
    assert len(jobs) == (2 if outcome == "malformed" else 3)
    assert len(_authors(s)) == (2 if outcome == "malformed" else 1)
    assert sum(r.get("format") == CASE_FORMAT for r in _content_requests(s)) == int(outcome == "malformed")
    if outcome == "malformed":
        assert "direct self.assert" in stopped["error"]
    assert "release_approval" not in stopped
    _unpublished(s, stopped)


async def test_retry_after_worker_interruption_uses_pin_and_approval_requires_rechecked_archive(
    file_state, tmp_path, monkeypatch,
):
    s = file_state
    owner = await _create(s, approval=True)
    s.responses.extend([_answer("empty", done_reason="length"), _CHALLENGE])

    async def answer(job):
        if job["files"]["test_acceptance.py"] == _BUILDER:
            return _result(job)
        if len(jobs) == 3:
            return {"error": "invalid_result"}
        return _failure(job) if job["revision"] == 1 else _independent(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
        stopped = await s.store.agents.get(**owner)
        assert stopped["status"] == "paused" and "independent_result" not in stopped
        assert "release_approval" not in stopped and len(jobs) == 3
        _unpublished(s, stopped)
        with _restart(s) as runtime:
            await s.store.agents.control(**owner, expected_revision=stopped["revision"], action="resume")
            s.responses.extend([_proposal(), _answer("Reviewed."), _coding_status()])
            assert await runtime.run_once()
            pending = await s.store.agents.get(**owner)
            assert pending["status"] == "paused" and pending["approval_pending"], pending["error"]
            assert pending["release_approval"]["revision"] == 2
            assert jobs[2] == jobs[3] and len(jobs) == 7
            assert jobs[-1]["files"]["test_acceptance.py"] == _REVIEWER
            assert len(_authors(s)) == 2 and not s.responses
            _unpublished(s, pending)
            await s.store.agents.control(**owner, expected_revision=pending["revision"], action="approve",
                                         approval_id=pending["release_approval"]["id"])
            calls = len(_content_requests(s))
            assert await runtime.run_once()
            saved = await s.store.agents.get(**owner)
            assert saved["status"] == "completed" and len(saved["outputs"]) == 1
            assert len(_content_requests(s)) == calls and len(jobs) == 7


async def test_ordinary_review_edit_replays_fixed_checks_and_failure_requires_another_repair(
    file_state, tmp_path, monkeypatch,
):
    s = file_state
    owner = await _create(s)
    s.responses.extend([
        _CHALLENGE, _coding_call(action="replace", expected_revision=1, path="counter.py",
                                 old_text="return 0", new_text="return 1"),
        _answer("Revised."), _proposal(old_text="return 1"), _answer("Rechecked."), _coding_status(),
    ])

    async def answer(job):
        if job["files"]["test_acceptance.py"] == _BUILDER:
            return _result(job)
        return _failure(job) if job["revision"] == 2 else _independent(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert saved["status"] == "completed", (saved["error"], s.responses)
    assert [job["revision"] for job in jobs if job["files"]["test_acceptance.py"] == _REVIEWER] == [1, 2, 3]
    assert len(jobs) == 9 and len(_authors(s)) == 1
    assert [output["workspace_revision"] for output in saved["outputs"]] == [3]


@pytest.mark.parametrize("interrupt", ["cancel", "workspace_edit"])
async def test_late_independent_receipt_cannot_publish(file_state, tmp_path, monkeypatch, interrupt):
    s = file_state
    owner = await _create(s)
    s.responses.append(_CHALLENGE)

    async def answer(job):
        if job["files"]["test_acceptance.py"] == _BUILDER:
            return _result(job)
        task = await s.store.agents.get(**owner)
        if interrupt == "cancel":
            await s.store.agents.control(**owner, expected_revision=task["revision"], action="cancel")
        else:
            _edit(s.store, user_id=owner["user_id"], project_id=task["project_context"]["project_id"],
                  expected_revision=1, changes={"counter.py": "other = 1"})
        return _independent(job)

    async with _worker(tmp_path, monkeypatch, answer) as (jobs, _):
        assert await AgentRuntime(s.store.agents, s.executor).run_once()
    saved = await s.store.agents.get(**owner)
    assert len(jobs) == 3 and "independent_result" not in saved
    assert saved["status"] == ("cancelled" if interrupt == "cancel" else "failed")
    project = _snapshot(s.store, user_id=owner["user_id"], project_id=saved["project_context"]["project_id"])
    assert project["files"]["test_acceptance.py"] == _BUILDER
    _unpublished(s, saved)
