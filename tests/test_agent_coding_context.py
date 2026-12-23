"""Coding history pressure must leave the next model call usable."""

import json

from audrey.agent_code_repair import (
    release_repair_context,
    release_repair_request,
    validated_release_edit,
)
from audrey.agent_coding_context import (
    AGENT_TOOL_RESULT_CHARS,
    coding_stop_detail,
    failure_locations,
    release_repair_source,
    stage_messages,
)
from audrey.agent_coding_context import (
    test_result_context as result_context,
)
from audrey.app_state.agent_projects import token_count
from audrey.tools.dispatch import ToolResult


async def test_focused_repair_only_edits_exact_current_implementation_windows():
    text = "first = 0\n" + "x = 1\n" * 1800 + "last = 0\n"
    files = {"lib.py": text, "helper.py": "value = 0\n", "test_acceptance.py": "assert answer() == 1\n",
             "private.py": "hidden = 0\n", "tests/tools.py": "tools = 0\n"}
    snapshot = {"revision": 4, "files": files}
    issue = {"path": "lib.py", "line": 1, "test_id": "test_acceptance.py::Scenario.test_first"}
    receipt = {"revision": 4, "current": True, "status": "failed", "preset": "python-unittest",
               "issues": [issue, {**issue, "line": 1802}]}

    def read(path, **changes):
        page = {"path": path, "start": 0, "end": len(files[path]), "text": files[path], "revision": 4, **changes}
        return ToolResult("coding_workspace", None, json.dumps(page), 0, False)

    calls = [read("helper.py"), read("tests/tools.py"), read("private.py", revision=3),
             read("private.py", text="fake"), read("test_acceptance.py")]
    assert not release_repair_context(snapshot, {**receipt, "current": False}, calls)
    assert not release_repair_context(snapshot, {**receipt, "revision": 3}, calls)
    evidence = release_repair_context(snapshot, receipt, calls)
    assert set(evidence["implementation"]) == {"lib.py", "helper.py"}
    first, last = evidence["implementation"]["lib.py"]
    assert first.startswith("first = 0") and last.endswith("last = 0\n")
    assignment = {"objective": "Fix the library.", "directions": [{"instruction": "Keep the API."}],
                  "clarifications": [{"question": "Default?", "answer": "One."}], "saved_work": "stale"}
    data = json.loads(release_repair_request(assignment, evidence, [])["messages"][-1]["content"])
    assert data["directions"] == assignment["directions"] and data["clarifications"] == assignment["clarifications"]
    assert "saved_work" not in data and "private.py" not in str(data)

    async def validate(path, old_text):
        edit = {"action": "replace", "path": path, "old_text": old_text, "new_text": "1"}
        reply = {"done": True, "done_reason": "stop", "message": {"content": json.dumps(edit)}}
        return await validated_release_edit(reply, snapshot, evidence)

    assert not await validate("lib.py", "x = 1")  # ambiguous
    assert not await validate("private.py", "0")
    assert not await validate("tests/tools.py", "0")
    assert (await validate("helper.py", "0"))["expected_revision"] == 4


def test_traceback_hints_resolve_only_to_this_revision_and_actual_workspace_lines():
    prefix = "# é\r\n" * 140
    snapshot = {"revision": 8, "files": {"pkg/tests.py": prefix + "assert False\n"}}
    receipt = {
        "revision": 8, "status": "failed", "current": True,
        "output": '\n'.join([
            '  File "/workspace/pkg/tests.py", line 141, in setUp',
            '  File "/workspace/pkg/tests.py", line 141, in setUp',
            '  File "/workspace/pkg/tests.py", line 142, in unknown',
            '  File "/workspace/missing.py", line 1',
            '  File "/workspace/../pkg/tests.py", line 1',
            '  File "/host/pkg/tests.py", line 1',
        ]),
    }
    assert failure_locations(snapshot, receipt) == [
        {"path": "pkg/tests.py", "line": 141, "read_offset": len(prefix) - 500},
    ]
    for change in ({"revision": 7}, {"current": False}, {"status": "passed"}):
        assert not failure_locations(snapshot, {**receipt, **change})


def test_repair_excerpt_uses_the_failed_check_and_never_a_stale_or_invented_location():
    prefix = "# é\r\n" + "x" * 2000 + "\r"
    source = prefix + "total += item\n" + "# next\n" * 40
    snapshot = {"revision": 3, "files": {"pkg/totals.py": source}}
    suite = dict(revision=3, current=True, status="passed", tests_run=4, exit_code=0, failures=0, errors=0, skipped=0)
    replay = {
        "preset": "python-acceptance", "revision": 3, "status": "failed",
        "issues": [{"path": "pkg/totals.py", "line": 3}], "output": "irrelevant",
    }
    excerpt = release_repair_source(snapshot, suite, replay)
    assert excerpt["preset"] == "python-acceptance" and excerpt["line_offset"] == len(prefix)
    assert excerpt["text"] == source[excerpt["start"]:excerpt["end"]]
    assert "total += item" in excerpt["text"] and len(excerpt["text"]) <= 1200 and not excerpt["eof"]
    assert release_repair_source(snapshot, {**suite, "current": False}, replay) is None
    assert release_repair_source(snapshot, suite, {**replay, "revision": 2}) is None
    for path, line in (("pkg/totals.py", 5000), ("absent.py", 1), (None, None)):
        assert release_repair_source(snapshot, suite, {**replay, "issues": [{"path": path, "line": line}]}) is None


def test_repair_excerpt_and_issue_survive_noisy_output_in_bounded_tool_result():
    snapshot = {"revision": 1, "files": {"lib.py": "x" * 5000}}
    result = {
        "preset": "python-unittest", "revision": 1, "current": True, "status": "failed",
        "issues": [{"path": "lib.py", "line": 1, "exception": "ImportError", "kind": "error"}],
        "output": "noise" * 1200, "omitted_issues": 0,
    }
    result["repair_source"] = release_repair_source(snapshot, result, None)
    view = result_context(snapshot, result)
    assert view["truncated"] and len(json.dumps(view)) <= AGENT_TOOL_RESULT_CHARS
    assert view["repair_source"]["text"].startswith("x") and not view["repair_source"]["eof"]
    assert view["issues"] == result["issues"]
    assert "repair_source" not in result_context({**snapshot, "revision": 2}, result)


def test_coding_stop_distinguishes_absent_stale_and_current_tests_without_guest_text():
    evidence = {"revision": 3}
    assert "no recorded Python" in coding_stop_detail("Work", evidence)
    evidence["test_result"] = {"revision": 2, "current": False, "status": "passed", "output": "SECRET"}
    assert "revision 2 is out of date" in coding_stop_detail("Review", evidence)
    evidence["test_result"].update(revision=3, current=True, status="failed", failures=1, errors=2)
    detail = coding_stop_detail("Review", evidence)
    assert "Review stopped at workspace revision 3" in detail
    assert "1 failure, 2 errors" in detail and "SECRET" not in detail


def _read(index: int) -> list[dict]:
    path = f"part_{index}.py"
    content = "".join(f"n_{i} = {i}\n" for i in range(380)) + f"END = {index}"
    return [
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": str(index), "function": {"name": "coding_workspace", "arguments": {
                "action": "read", "path": path, "revision": 8,
            }},
        }]},
        {"role": "tool", "name": "coding_workspace", "tool_call_id": str(index),
         "content": json.dumps({"path": path, "revision": 8, "text": content, "next_offset": None})},
    ]


def test_read_heavy_context_preserves_latest_page_pairs_and_final_instruction():
    messages = [{"role": "system", "content": "Inspect only."}, {"role": "user", "content": "Review."}]
    for i in range(12):
        messages.extend(_read(i))
    messages.append({"role": "user", "content": "Finish without more tools."})
    original = json.dumps(messages)
    prompt = stage_messages(messages, None, retry=False)
    retry = stage_messages(messages, None, retry=True)
    assert token_count(json.dumps(retry)) < token_count(json.dumps(prompt)) < 16_384
    assert json.dumps(messages) == original
    for compact in (prompt, retry):
        assert compact[1:3] == messages[:2] and compact[-3:] == messages[-3:]
        assert "END = 11" in compact[-2]["content"]
        assert "source omitted" in compact[4]["content"]
        for i in range(12):
            call, result = compact[3 + i * 2:5 + i * 2]
            assert call["tool_calls"][0]["id"] == result["tool_call_id"] == str(i)
            assert json.loads(result["content"])["path"] == f"part_{i}.py"


def test_retry_keeps_the_only_source_even_when_pinned_input_is_large():
    messages = [{"role": "system", "content": "Project guidance. " * 2500}, *_read(1)]
    assert stage_messages(messages, [], retry=True)[-2:] == messages[-2:]


def test_review_compacts_generated_work_without_changing_user_answers_or_plan():
    task = {
        "objective": "Inspect the source.", "current_stage": "Review",
        "clarifications": [{"question": "Which version?", "answer": "Latest"}],
        "saved_work": {"plan": "Read and compare.", "research": "First. " + "foo=1\n" * 9000 + "Last."},
    }
    message = {"role": "user", "content": json.dumps(task)}
    compact = stage_messages([message], [], retry=False)
    saved = json.loads(compact[-1]["content"])
    report = saved["saved_work"].pop("research")
    assert report.startswith("First.") and report.endswith("Last.") and "shortened" in report
    assert len(report) < 6500 and json.loads(message["content"]) == task
    assert saved == {**task, "saved_work": {"plan": task["saved_work"]["plan"]}}
