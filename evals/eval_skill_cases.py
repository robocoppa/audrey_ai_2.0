"""Deterministic, synthetic prompts shared by native Ollama and Audrey scorecards."""
from __future__ import annotations

import hashlib


def _tool(name, arg, description):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {arg: {"type": "string"}},
                       "required": [arg], "additionalProperties": False},
    }}


STOCK_TOOLS = [
    _tool("find_part", "name", "Look up a part ID by its exact product name."),
    _tool("read_stock", "part_id", "Read inventory by part ID."),
]
STOCK_PROMPT = (
    "Find current stock for the product named 'moon clamp'. Call one tool at a time. "
    "Follow any replacement ID when an ID is retired. Return only the current part ID "
    "and available quantity separated by a space."
)
STOCK_STEPS = (
    ("lookup", "find_part", {"name": "moon clamp"}, {"part_id": "MC-482"}),
    ("stock", "read_stock", {"part_id": "MC-482"}, {"error": "retired", "replacement_id": "MC-914"}),
    ("recovery", "read_stock", {"part_id": "MC-914"}, {"available": 7, "reserved": 4}),
)
STOCK_ANSWER = "MC-914 7"


def dock_seals():
    # Approximately 4,000 cl100k tokens. Adjacent events use unrelated codes.
    seals = {i: hashlib.sha256(f"dock-code-{i}".encode()).hexdigest()[:6].upper() for i in range(1, 276)}
    log = "\n".join(f"Event {i:03d} | dock {i % 11:02d} | seal {seal}" for i, seal in seals.items())
    prompt = log + "\nReturn only the seal codes of events 003, 139 and 273 in that order, separated by spaces."
    return prompt, {f"event_{i}": seals[i] for i in (3, 139, 273)}
