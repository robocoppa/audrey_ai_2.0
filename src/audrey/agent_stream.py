"""Observe Agent Work and Review without exposing partial replies to the tool loop."""

from __future__ import annotations

import json
from contextlib import aclosing

from audrey.agent_dispatch import AgentDispatchStoppedError
from audrey.metrics import agent_discarded_replies
from audrey.models.ollama import OllamaClient, OllamaError


class InvalidAgentCallError(OllamaError):
    """A complete model response contained an unusable batch. No call was dispatched."""


def _validate_call(call: dict) -> None:
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
        raise InvalidAgentCallError("Invalid agent tool call.")
    args = function.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (ValueError, RecursionError):
            raise InvalidAgentCallError("Invalid agent tool arguments.") from None
    if not isinstance(args, dict):
        raise InvalidAgentCallError("Invalid agent tool arguments.")


async def agent_reply(client: OllamaClient, *, step_id: str, **kwargs) -> tuple[dict, int]:
    """Return a single measured turn and a count of discarded thinking characters."""
    parts: list[str] = []
    calls: list[dict] = []
    thinking_chars = 0
    async with aclosing(client.chat_stream(strict_frames=True, **kwargs)) as stream:
        async for frame in stream:
            if not isinstance(frame, dict) or type(frame.get("done")) is not bool or frame.get("error"):
                raise OllamaError("Invalid agent response stream.")
            msg = frame.get("message", {})
            if not isinstance(msg, dict):
                raise OllamaError("Invalid agent response message.")
            text, thinking = msg.get("content", ""), msg.get("thinking", "")
            tools = msg.get("tool_calls", [])
            if not isinstance(text, str):
                # An invalid frame never reaches the completed-reply validator.
                agent_discarded_replies.labels(reason="invalid", stage=step_id).inc()
                label = "Work" if step_id == "research" else "Review"
                raise AgentDispatchStoppedError(f"{label} returned invalid report text.")
            if not isinstance(thinking, str) or not isinstance(tools, list):
                raise OllamaError("Invalid agent response fields.")
            if text:
                parts.append(text)
            thinking_chars += len(thinking)
            calls.extend(tools)
            if frame.get("done") is not True:
                continue
            # The client has validated terminal usage. Reject the entire batch
            # if even one call is malformed. Let the stage handle truncation.
            if frame.get("done_reason") == "length":
                calls.clear()
            elif frame.get("done_reason") != "stop":
                raise OllamaError("Unexpected agent response termination.")
            for call in calls:
                _validate_call(call)
            return {**frame, "message": {"content": "".join(parts), "tool_calls": calls}}, thinking_chars
    raise OllamaError("Agent response stream ended before completion.")
