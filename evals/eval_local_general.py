"""General model comparison using public prompts and synthetic skill cases."""
from __future__ import annotations

import json
import re
import time
from typing import TYPE_CHECKING

import httpx
from eval_skill_cases import STOCK_ANSWER, STOCK_PROMPT, STOCK_STEPS, STOCK_TOOLS, dock_seals

if TYPE_CHECKING:
    from eval_research import CaseResult

PRESET = "mistral5-nano"
MODELS = ("mistral-5-nano:latest", "qwen4:latest", "qwen3.8:latest", "muse-glimmer-1.5:latest")
TOOLS = "Tool use"
TOOL_TURNS = len(STOCK_STEPS) + 1
_UNSUPPORTED = "Ollama reports tools unsupported"
_CATEGORIES = {
    "reasoning": "Reasoning", "writing": "Writing", "code": "Coding",
    "gk": "Factual accuracy", "science": "Scientific explanation",
    "ground": "Grounding", "synth": "Synthesis", "context": "Context recall", "tools": TOOLS,
}


def verify_tags(client: httpx.Client, rows: list[dict], models: tuple[str, ...], *, allow_cloud: bool) -> None:
    """Require local weights unless the preset and the exact tag both opt into cloud."""
    for model in models:
        cloud = model.lower().endswith((":cloud", "-cloud"))
        kind = "cloud" if cloud and allow_cloud else "local"
        matches = [row for row in rows if model in (row.get("name"), row.get("model"))]
        if len(matches) != 1 or (cloud and not allow_cloud):
            raise ValueError(f"expected one installed {kind} tag for {model}")
        row = matches[0]
        if row.get("model", model) != model or not re.fullmatch(r"(?:sha256:)?[a-f0-9]{64}", row.get("digest") or ""):
            raise ValueError(f"invalid {kind} tag identity for {model}")
        if cloud:
            continue
        metadata = client.post("/api/show", json={"model": model}, timeout=30).raise_for_status().json()
        if not isinstance(metadata, dict) or any(
            entry.get(key) is not None and entry[key] is not False
            for entry in (row, metadata) for key in ("remote_host", "remote_model")
        ):
            raise ValueError(f"cannot verify local execution for {model}")
        info = metadata.get("model_info")
        details = metadata.get("details")
        if (not isinstance(info, dict) or not isinstance(details, dict) or details.get("format") != "gguf"
                or not isinstance(info.get("general.architecture"), str) or not info["general.architecture"].strip()
                or type(info.get("general.parameter_count")) is not int or info["general.parameter_count"] <= 0):
            raise ValueError(f"missing local weight metadata for {model}")


def general_cases(text_cases: list[dict]) -> list[dict]:
    prompt, seals = dock_seals()
    cases = [
        *text_cases,
        {"name": "context-dock-seals", "prompt": prompt, "answer_contains": list(seals.values())},
        {"name": "tools-stock-recovery", "prompt": STOCK_PROMPT, "answer_contains": [STOCK_ANSWER]},
    ]
    return [{**case, "category": _CATEGORIES[case["name"].split("-")[0]]} for case in cases]


def fetch_stock(client: httpx.Client, model: str, *, release: bool = False) -> dict:
    """Return canned data only for the three exact calls. Never dispatch requested tools."""
    messages = [{"role": "user", "content": STOCK_PROMPT}]
    start = time.monotonic()
    steps = []
    error = answer = reason = ""
    try:
        for index in range(TOOL_TURNS):
            body = {"model": model, "messages": messages, "tools": STOCK_TOOLS, "stream": False}
            if release and index == TOOL_TURNS - 1:
                body["keep_alive"] = 0
            response = client.post("/api/chat", json=body)
            if response.status_code == 400 and "does not support tools" in response.text.lower():
                error = _UNSUPPORTED
                break
            data = response.raise_for_status().json()
            message = data.get("message") or {}
            reason = data.get("done_reason") or ""
            if data.get("error") or data.get("done") is not True or message.get("role") != "assistant":
                raise ValueError("missing completed assistant turn")
            content = message.get("content") or ""
            if not isinstance(content, str):
                raise ValueError("assistant content is not text")
            answer = content
            calls = message.get("tool_calls") or []
            if reason == "length":
                break
            if index == len(STOCK_STEPS):
                if not calls and answer.strip() == STOCK_ANSWER:
                    steps.append("answer")
                break
            step, name, arguments, receipt = STOCK_STEPS[index]
            if not isinstance(calls, list) or len(calls) != 1:
                break
            function = calls[0].get("function") or {}
            if function.get("name") != name or function.get("arguments") != arguments:
                break
            steps.append(step)
            messages.extend([
                {"role": "assistant", "content": answer, "tool_calls": calls},
                {"role": "tool", "tool_name": name, "content": json.dumps(receipt)},
            ])
            answer = ""
    except httpx.HTTPStatusError as exc:
        error = f"HTTP {exc.response.status_code} from Ollama"
    except (httpx.RequestError, ValueError, TypeError, AttributeError) as exc:
        error = f"Ollama tool turn failed ({type(exc).__name__})"
    return {"answer": answer, "error": error, "tool_steps": steps,
            "timing": {"total_s": time.monotonic() - start, "done_reason": reason}}


def check_skills(case: dict, reply: dict, result: CaseResult) -> None:
    """Grade the full tool sequence and ordered recall, including short exact replies."""
    if case["category"] == TOOLS:
        steps = reply["tool_steps"]
        result.ollama["tool_steps"] = steps
        for index, step in enumerate(("lookup", "stock", "recovery", "answer")):
            result.checks[step] = len(steps) > index and steps[index] == step
        result.checks["answer"] = result.checks["answer"] and reply["answer"].strip() == STOCK_ANSWER
    elif case["category"] == "Context recall":
        result.checks["ordered_codes"] = reply["answer"].upper().split() == case["answer_contains"]
    result.ok = result.ok and all(value is not False for value in result.checks.values())


def overview(records: list[dict], models: list[str], *, title: str) -> str:
    lines = [
        f"# {title}", "",
        "Cells count attempts that met every automated check. Read the matched answers to judge "
        "accuracy, clarity and usefulness. A format or keyword check alone cannot establish answer quality.", "",
        "| Category | " + " | ".join(f"`{model}`" for model in models) + " |",
        "|---" + "|---:" * len(models) + "|",
    ]
    for category in _CATEGORIES.values():
        rows = [row for row in records if row["skill"] == category]
        if not rows:
            continue
        cells = []
        for model in models:
            samples = [row for row in rows if row["model"] == model]
            if all(row["error"] == _UNSUPPORTED for row in samples):
                cells.append("Unsupported")
            else:
                cells.append(f"{sum(row['ok'] for row in samples)}/{len(samples)}")
        lines.append(f"| {category} | " + " | ".join(cells) + " |")
    tools = [row for row in records if row["skill"] == TOOLS]
    if tools:
        lines.extend([
            "", "## Simulated inventory lookup", "",
            "Each attempt takes up to four turns. The single-request speed comparison excludes these turns. "
            "An unsupported tool interface counts as an unsuccessful attempt in the run total.", "",
            "| Attempt | Last successful step | Seconds | Outcome |", "|---|---|---:|---|",
        ])
        for row in tools:
            steps = row["ollama"]["tool_steps"]
            outcome = row["error"] or ("Passed" if row["ok"] else "Failed")
            lines.append(f"| {row['name']} | {steps[-1] if steps else '—'} | {row['total_s']:.2f} | {outcome} |")
    return "\n".join(lines)
