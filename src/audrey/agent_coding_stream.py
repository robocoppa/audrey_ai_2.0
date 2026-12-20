"""Observe a coding generation without exposing partial edits to the tool loop."""

from __future__ import annotations

import json
from contextlib import aclosing

from audrey.models.ollama import OllamaClient, OllamaError


def _validate_call(call: dict) -> None:
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
        raise OllamaError("Invalid coding tool call.")
    args = function.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (ValueError, RecursionError):
            raise OllamaError("Invalid coding tool arguments.") from None
    if not isinstance(args, dict):
        raise OllamaError("Invalid coding tool arguments.")


async def coding_reply(client: OllamaClient, **kwargs) -> tuple[dict, int]:
    """Return a single measured turn and a count of discarded thinking characters."""
    parts: list[str] = []
    calls: list[dict] = []
    thinking_chars = 0
    async with aclosing(client.chat_stream(strict_frames=True, **kwargs)) as stream:
        async for frame in stream:
            if not isinstance(frame, dict) or type(frame.get("done")) is not bool or frame.get("error"):
                raise OllamaError("Invalid coding response stream.")
            msg = frame.get("message", {})
            if not isinstance(msg, dict):
                raise OllamaError("Invalid coding response message.")
            text, thinking = msg.get("content", ""), msg.get("thinking", "")
            tools = msg.get("tool_calls", [])
            if not isinstance(text, str) or not isinstance(thinking, str) or not isinstance(tools, list):
                raise OllamaError("Invalid coding response fields.")
            if text:
                parts.append(text)
            thinking_chars += len(thinking)
            calls.extend(tools)
            if frame.get("done") is not True:
                continue
            # The client has validated terminal usage. Reject the entire batch
            # if even one call is malformed. Length goes to the retry path.
            if frame.get("done_reason") == "length":
                calls.clear()
            elif frame.get("done_reason") != "stop":
                raise OllamaError("Unexpected coding response termination.")
            for call in calls:
                _validate_call(call)
            return {**frame, "message": {"content": "".join(parts), "tool_calls": calls}}, thinking_chars
    raise OllamaError("Coding response stream ended before completion.")
