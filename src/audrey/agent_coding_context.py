"""Fit coding tool history alongside the next reply without changing saved files."""

from __future__ import annotations

import json
from typing import Any

from audrey.app_state.agent_projects import token_count

# The local worker has been observed stopping at 32K total tokens. Leave
# room for a 16K generation, chat framing and differences between tokenizers.
_PROMPT_TARGET = 14_000
_RETRY_TARGET = 9_000
_NOTICE = (
    "Earlier tool inputs or source pages were shortened to fit. Tool results record "
    "which operations succeeded. Read the current workspace for exact text before "
    "editing. Never copy an omission marker into a file."
)


def _cost(value: Any) -> int:
    # count_tokens on a plain message list ignores tool arguments. They often
    # contain most of the source tree, including rejected ZIP requests.
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return sum(token_count(text[i:i + 4096]) for i in range(0, len(text), 4096))


def _short_call(call: dict) -> dict:
    """Keep the function, call ID, paths and revision alongside its actual result."""
    if not isinstance(call, dict):
        return call
    fn = call.get("function")
    if not isinstance(fn, dict) or fn.get("name") not in {"coding_workspace", "create_file"}:
        return call
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (ValueError, RecursionError):
            return call
    if not isinstance(args, dict):
        return call
    keys = ("action", "path", "expected_revision", "revision", "offset", "format", "filename", "workspace_revision")
    short = {key: args[key] for key in keys if key in args}
    if isinstance(args.get("changes"), list):
        short["changes"] = [
            {"path": edit.get("path")} for edit in args["changes"] if isinstance(edit, dict)
        ]
    return {**call, "function": {**fn, "arguments": short}}


def _short_result(message: dict) -> dict:
    if message.get("name") in {"create_file", "save_progress", "calculate"}:
        return message
    try:
        result = json.loads(message["content"])
    except (KeyError, TypeError, ValueError, RecursionError):
        result = None
    if isinstance(result, dict) and result.get("error"):
        return message
    if message.get("name") == "coding_workspace":
        # Retain list and edit receipts. A shortened read still identifies
        # precisely which path and revision were inspected.
        if not isinstance(result, dict) or "text" not in result:
            return message
        content = json.dumps({**result, "text": "[source omitted for space]"}, ensure_ascii=False)
    else:
        content = "[older tool result omitted for space]"
    return {**message, "content": content}


def _short_work(message: dict) -> dict:
    """On a large Review input, shorten only the model's saved Work narrative."""
    try:
        task = json.loads(message["content"])
        if task["current_stage"] != "Review":
            return message
        report = task["saved_work"]["research"]
    except (KeyError, TypeError, ValueError, RecursionError):
        return message
    if not isinstance(report, str) or len(report) <= 6000:
        return message
    task["saved_work"]["research"] = (
        report[:3000] + "\n[Work report shortened for space. Inspect saved source for details.]\n" + report[-3000:]
    )
    return {**message, "content": json.dumps(task, ensure_ascii=False)}


def coding_messages(messages: list[dict], tools: list[dict] | None, *, retry: bool) -> list[dict]:
    """Shorten only the transport copy. Preserve instructions, IDs and tool pairing."""
    costs = [_cost(item) for item in messages]
    excess = sum(costs) + _cost(tools) - (_RETRY_TARGET if retry else _PROMPT_TARGET)
    if excess <= 0:
        return messages
    excess += _cost(_NOTICE)
    result = list(messages)
    # Never trim away the only copy of the latest read. A model would just
    # ask for it again on every round, with the same page repeatedly omitted.
    reads = {i: _short_result(item) for i, item in enumerate(messages)
             if item.get("role") == "tool" and costs[i] >= 128}
    reads = {i: short for i, short in reads.items() if short is not messages[i]}
    if reads:
        reads.popitem()
    # Shed duplicate write bodies first, then the oldest bulky reads. Keep
    # whole recent pages whenever possible and never slice JSON mid-result.
    for role in ("assistant", "tool", "user"):
        for i, item in enumerate(messages):
            if excess <= 0:
                break
            if item.get("role") != role or costs[i] < 128:
                continue
            if role == "assistant":
                short = {**item, "content": ""}
                if calls := item.get("tool_calls"):
                    short["tool_calls"] = [_short_call(call) for call in calls]
            elif role == "tool":
                if i not in reads:
                    continue
                short = reads[i]
            else:
                short = _short_work(item)
            saved = costs[i] - _cost(short)
            if saved > 0:
                result[i] = short
                excess -= saved
    return [{"role": "system", "content": _NOTICE}, *result] if result != messages else messages
