"""Coding history pressure must leave the next model call usable."""

import json

from audrey.agent_coding_context import coding_messages
from audrey.app_state.agent_projects import token_count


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
    prompt = coding_messages(messages, None, retry=False)
    retry = coding_messages(messages, None, retry=True)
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
    assert coding_messages(messages, [], retry=True)[-2:] == messages[-2:]


def test_review_compacts_generated_work_without_changing_user_answers_or_plan():
    task = {
        "objective": "Inspect the source.", "current_stage": "Review",
        "clarifications": [{"question": "Which version?", "answer": "Latest"}],
        "saved_work": {"plan": "Read and compare.", "research": "First. " + "foo=1\n" * 9000 + "Last."},
    }
    message = {"role": "user", "content": json.dumps(task)}
    compact = coding_messages([message], [], retry=False)
    saved = json.loads(compact[-1]["content"])
    report = saved["saved_work"].pop("research")
    assert report.startswith("First.") and report.endswith("Last.") and "shortened" in report
    assert len(report) < 6500 and json.loads(message["content"]) == task
    assert saved == {**task, "saved_work": {"plan": task["saved_work"]["plan"]}}
