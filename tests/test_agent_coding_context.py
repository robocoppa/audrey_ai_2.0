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
    needs_edit_retest,
    release_repair_source,
    renew_agent_context,
    stage_messages,
)
from audrey.agent_coding_context import (
    test_result_context as result_context,
)
from audrey.agent_independent_acceptance import independent_context, independent_snapshot
from audrey.agent_independent_author import MAX_CHALLENGE_BYTES
from audrey.app_state.agent_projects import token_count
from audrey.tools.dispatch import ToolResult


def test_retest_uses_only_the_active_runs_results_and_latest_owned_revision():
    work = {"pre_edit_revision": 4, "coding_edit_revision": 6}
    review = {}
    task = {"steps": [{}, work, review], "test_result": {"revision": 4, "current": False}}
    # Run again can keep an older result for display.
    assert not needs_edit_retest(task, "research", 6)
    task["test_result"]["revision"] = 5
    assert needs_edit_retest(task, "research", 6)
    work["baseline_revision"] = 4
    assert needs_edit_retest(task, "review", 6)
    review["coding_edit_revision"] = 7
    assert needs_edit_retest(task, "review", 7)
    assert not needs_edit_retest(task, "review", 8)
    task["test_result"] = {"revision": 7, "current": True, "status": "failed"}
    assert not needs_edit_retest(task, "review", 7)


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


def test_failed_independent_context_shows_all_scenarios_without_changing_project_or_receipt():
    project = {"revision": 4, "files": {"test_acceptance.py": "# Original suite", "lib.py": "value = 1"}}
    source = "import lib\nassert lib.value == 2\n" + "# spacing\n" * 20 + "assert lib.value > 1\n"
    overlay = independent_snapshot(project, source)
    receipt = {
        "preset": "python-acceptance", "revision": 4, "current": True, "status": "failed",
        "issues": [
            {"path": path, "line": line, "kind": "failure", "exception": "AssertionError"}
            for path, line in [("test_acceptance.py", 2), ("test_acceptance.py", 23), ("lib.py", 1)]
        ],
        "output": "", "omitted_issues": 0,
    }
    record = {"steps": [{}, {"independent_check": {"source": source}}], "independent_result": receipt}
    checks = independent_context(record, overlay)
    assert "untrusted" in checks["test_origin"]
    assert checks["reviewer_source"] == source
    assert checks["reviewer_failure_lines"] == [2, 23]
    assert "assert lib.value > 1" not in checks["failed_excerpt"]["text"]
    assert checks["failure_locations"] == [{"path": "lib.py", "line": 1, "read_offset": 0}]
    assert "reviewer_source" not in receipt and project["files"]["test_acceptance.py"] == "# Original suite"
    green = {"status": "passed", "exit_code": 0, "tests_run": 3, "failures": 0, "errors": 0, "skipped": 0, "issues": []}
    for change in ({"current": False}, {"revision": 3}, green):
        changed = {**record, "independent_result": {**receipt, **change}}
        assert "reviewer_source" not in independent_context(changed, overlay)
    assert "reviewer_source" not in independent_context(record, project)
    large = source + "#" + "é" * (MAX_CHALLENGE_BYTES // 2)
    record["steps"][1]["independent_check"]["source"] = large
    bounded = independent_context(record, independent_snapshot(project, large))
    assert "reviewer_source" not in bounded and bounded["failed_excerpt"] == checks["failed_excerpt"]


def test_independent_context_drops_only_optional_module_under_pressure():
    required = {
        "status": "failed", "reviewer_failure_lines": [2, 79],
        "failed_excerpt": {"line": 2, "text": "assert lib.value == 2"},
        "issues": [{"line": 2}, {"line": 79}], "test_origin": "Untrusted reviewer module.",
    }
    task = {
        "current_stage": "Review", "directions": ["Keep all assertions."], "saved_work": {},
        "independent_checks": {**required, "reviewer_source": "x = 0\n" * 1600},
    }
    message = {"role": "user", "content": json.dumps(task)}
    assert stage_messages([message], [], retry=False) == [message]
    messages = [{"role": "system", "content": "Project guidance. " * 5000}, message]
    for compact in (renew_agent_context(messages, []), stage_messages(messages, [], retry=True)):
        assert json.loads(compact[-1]["content"]) == {
            **task, "independent_checks": {**required, "reviewer_source_omitted": True},
        }
    assert json.loads(message["content"]) == task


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


def test_discarded_trials_yield_space_to_the_actual_failure_and_owner_directions():
    for stage in ("Work", "Review"):
        required = {
            "objective": "Correct the implementation.", "current_stage": stage,
            "directions": ["Retain all tests."], "saved_work": {"plan": "Preserve assertions."},
            "failure_locations": [{"line": 7, "path": "test_case.py"}],
        }
        payload = {**required, "discarded_trials": [{"attempted_excerpt": "x = 0\n" * 7000}]}
        message = {"role": "user", "content": json.dumps(payload)}
        compact = stage_messages([message], [], retry=False)
        assert json.loads(compact[-1]["content"]) == required
        assert json.loads(message["content"]) == payload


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


def _batch(index, name, arguments, body):
    call_id = str(index)
    return [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "function": {"name": name, "arguments": arguments}},
        ]},
        {"role": "tool", "name": name, "tool_call_id": call_id, "content": json.dumps(body)},
    ]


def _check_pairs(messages):
    expected = []
    for item in messages:
        if item["role"] == "assistant":
            assert expected == []
            expected = [call["id"] for call in item["tool_calls"]]
        if item["role"] == "tool":
            assert item["tool_call_id"] == expected.pop(0)
    assert expected == []


def test_rolling_history_keeps_recent_pages_and_cursors_across_renewals():
    pinned = [
        {"role": "system", "content": "Never publish."},
        {"role": "user", "content": json.dumps({"objective": "Review", "directions": ["Summarize only"],
                                               "clarifications": [{"question": "Which?", "answer": "Selected"}]})},
    ]
    messages = list(pinned)
    tools = [{"function": {"description": "Read the next slice. " * 150}}]
    assert renew_agent_context(messages, tools) is messages
    for i in range(30):
        page = _batch(i, "read_selected_file", {"file_id": "a", "offset": i * 5000},
                      {"file_id": "a", "text": "1+2+3+4+" * 550, "next_offset": i * 5000 + 4400})
        incoming = [*messages, *page]
        original = json.dumps(incoming)
        messages = renew_agent_context(incoming, tools)
        assert json.dumps(incoming) == original
        assert messages[-2:] == page
        _check_pairs(messages)
        assert token_count(json.dumps([messages, tools])) < 16384
    assert messages[1:3] == pinned and messages[0]["role"] == "system"
    assert sum(m["role"] == "system" for m in messages) == 2
    prior = [m for m in messages if m["role"] == "tool" and "omitted for space" in m["content"]]
    assert prior
    for result in prior:
        body = json.loads(result["content"])
        assert body["file_id"] == "a"
        assert body["next_offset"] == int(result["tool_call_id"]) * 5000 + 4400


def test_rolling_history_drops_old_tiny_calls_but_keeps_saved_note_and_directions():
    saved = _batch("saved", "save_progress", {"note": "Carry this sum."}, {"saved": True})
    messages = [{"role": "system", "content": "Follow the objective."}, *saved]
    for i in range(650):
        messages.extend(_batch(i, "calculate", {"expression": str(i)}, {"result": str(i)}))
    messages.append({"role": "user", "content": "Use the final sum."})
    messages.extend(_batch("rejected", "save_progress", {"note": ""}, {"error": "invalid_progress"}))
    compact = renew_agent_context(messages, None)
    assert compact[2:4] == saved and compact[-5:] == messages[-5:]
    assert len(compact) < len(messages) // 2
    assert token_count(json.dumps(compact)) < 16384
    assert renew_agent_context(compact, None) is compact
    _check_pairs(compact)


def test_rolling_history_preserves_latest_batch_and_discards_duplicate_write_bodies():
    messages = [{"role": "user", "content": "Keep all tests."}]
    for i in range(4):
        messages.extend(_batch(i, "coding_workspace", {
            "action": "apply", "expected_revision": i, "changes": [{"path": "lib.py", "content": "x = 1\n" * 2800}],
        }, {"revision": i + 1, "changed": True}))
    first, second = _read(5), _read(6)
    latest = [{**first[0], "tool_calls": first[0]["tool_calls"] + second[0]["tool_calls"]}, first[1], second[1]]
    compact = renew_agent_context([*messages, *latest], [])
    _check_pairs(compact)
    assert compact[-3:] == latest
    assert compact[2]["tool_calls"][0]["function"]["arguments"]["changes"] == [{"path": "lib.py"}]
    assert json.loads(compact[3]["content"]) == {"revision": 1, "changed": True}
    assert token_count(json.dumps(compact)) < 16384


def test_rolling_history_will_not_discard_owner_inputs_to_fit_the_latest_tool():
    pinned = {"role": "user", "content": "Keep all instructions. " * 4000}
    messages = [pinned, *_read(1), *_read(2)]
    compact = renew_agent_context(messages, [])
    assert compact[1:] == [pinned, *_read(2)]
    _check_pairs(compact)


def test_rolling_history_keeps_last_useful_read_even_when_an_error_follows_it():
    first, second = _read(2), _read(3)
    error = _batch("failed", "coding_workspace", {"action": "read"}, {"error": "arguments_invalid"})
    calls = [call for pair in (first, second, error) for call in pair[0]["tool_calls"]]
    latest = [{**first[0], "tool_calls": calls}, first[1], second[1], error[1]]
    pinned = {"role": "user", "content": "Keep all instructions. " * 4000}
    compact = renew_agent_context([pinned, *latest], [])
    _check_pairs(compact)
    assert compact[-2:] == latest[-2:]
    assert "source omitted" in compact[-3]["content"]
    assert json.loads(compact[-3]["content"])["path"] == "part_2.py"
