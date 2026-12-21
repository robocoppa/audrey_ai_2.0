"""Short synthetic skill probes for Audrey /v1 passthrough. No tools are executed.

Run on the laptop against the same config.yaml deployed on Tower. The compatibility
API lists allowed tags but does not advertise the vision sidecar configuration.
Unknown or unmeasured capabilities have no points in the result.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import yaml
from eval_research import REPO_ROOT, _connection_setup_error, load_dotenv
from eval_skill_cases import STOCK_ANSWER, STOCK_PROMPT, STOCK_STEPS, STOCK_TOOLS, dock_seals
from PIL import Image, ImageDraw

from audrey.pipeline.vision import vision_capable_models

CASES = {"agentic": "stock-recovery", "context": "dock-seals", "vision": "shape-grid"}
_TAG = re.compile(r"(?:[\w.-]+/)*[\w.-]+:[\w.-]+", re.ASCII)


class UnmeasuredError(Exception):
    """Safe diagnostic without server text, request data or credentials."""


def _chat(client, model, messages, tools=None):
    target = f"audrey_passthrough/{model}"
    body = {"model": target, "stream": False, "messages": messages, "temperature": 0, "max_tokens": 1536}
    if tools:
        body["tools"] = tools
    data = client.post("chat/completions", json=body).raise_for_status().json()
    if data["model"] != target or data["system_fingerprint"].partition("/")[2] != model:
        raise UnmeasuredError("model_mismatch")
    choice, = data["choices"]
    msg = choice["message"]
    if choice["finish_reason"] != ("tool_calls" if msg.get("tool_calls") else "stop"):
        raise UnmeasuredError("incomplete_response")
    if msg.get("role") != "assistant" or not (msg.get("tool_calls") or (msg.get("content") or "").strip()):
        raise UnmeasuredError("empty_response")
    return msg


def _agentic(client, model):
    messages = [{"role": "user", "content": STOCK_PROMPT}]
    checks = dict.fromkeys(("lookup", "stock", "recovery", "answer"), False)
    # Only these precise transitions can receive a canned result. Model-supplied
    # names never resolve to functions or resources on this machine.
    for check, name, args, reply in STOCK_STEPS:
        msg = _chat(client, model, messages, STOCK_TOOLS)
        calls = msg.get("tool_calls") or []
        if len(calls) != 1:
            return checks
        call = calls[0]
        function = call["function"]
        try:
            actual = json.loads(function["arguments"])
        except json.JSONDecodeError:
            return checks
        if call["type"] != "function" or not call["id"] or function["name"] != name or actual != args:
            return checks
        checks[check] = True
        messages.extend([msg, {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(reply)}])
    msg = _chat(client, model, messages, STOCK_TOOLS)
    checks["answer"] = not msg.get("tool_calls") and msg["content"].strip() == STOCK_ANSWER
    return checks


def _vision():
    image = Image.new("RGB", (360, 360), "white")
    pen = ImageDraw.Draw(image)
    for pos in (120, 240):
        pen.line((pos, 0, pos, 360), "black", 3)
        pen.line((0, pos, 360, pos), "black", 3)
    pen.ellipse((260, 20, 340, 100), "red")
    pen.rectangle((140, 260, 220, 340), "blue")
    pen.polygon([(60, 16), (104, 60), (60, 104), (16, 60)], "green")
    pen.polygon([(60, 136), (106, 220), (14, 220)], "yellow")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    question = ("Rows A B C run top to bottom, columns 1 2 3 left to right. Give the circle color, the cell "
                "of the blue shape, the diamond color and the cell of the yellow shape. Use only four "
                "space-separated answers in order. Cell format is row letter followed by column number.")
    return ([{"type": "text", "text": question}, {"type": "image_url", "image_url": {"url": url}}],
            {"circle": "red", "blue": "C2", "diamond": "green", "yellow": "B1"})


def _vision_answers(text: str) -> list[str]:
    # Some models restate all four field names. Require their exact order so
    # that a quoted question or unrelated color words can't earn points.
    labels = ("circle color", "cell of the blue shape", "diamond color", "cell of the yellow shape")
    lines = text.strip().splitlines()
    if len(lines) == len(labels):
        fields = [line.partition(":") for line in lines]
        if all(title.strip().casefold() == label and sep
               for (title, sep, _), label in zip(fields, labels, strict=True)):
            text = " ".join(value for _, _, value in fields)
    tokens = re.findall(r"\b[a-zA-Z]+\d*\b", text)
    # A full color / cell pair for each requested item is also unambiguous
    # when the second and fourth pairs identify the requested colors.
    if (len(tokens) == 8 and tokens[2].casefold() == "blue" and tokens[6].casefold() == "yellow"
            and all(re.fullmatch(r"[A-Ca-c][1-3]", token) for token in tokens[1::2])):
        return [tokens[0], tokens[3], tokens[4], tokens[7]]
    return tokens


def _probe(client, model, skill):
    if skill == "agentic":
        return _agentic(client, model)
    content, expected = dock_seals() if skill == "context" else _vision()
    msg = _chat(client, model, [{"role": "user", "content": content}])
    # Do not mistake punctuation or a preamble for a failure to read an
    # image or log. Keep ambiguous replies out of the numeric score.
    text = msg.get("content") or ""
    answers = _vision_answers(text) if skill == "vision" else re.findall(r"\b[a-zA-Z0-9]{6}\b", text)
    if msg.get("tool_calls") or len(answers) != len(expected):
        raise UnmeasuredError("unexpected_answer_format")
    return {key: value.casefold() == answer.casefold()
            for (key, value), answer in zip(expected.items(), answers, strict=True)}


def _measure(client, model, skill, allowed, cfg):
    row = {"model": model, "skill": skill, "case": CASES[skill]}
    if f"audrey_passthrough/{model}" not in allowed:
        return dict(row, status="skipped", reason="not_listed")
    if skill == "vision" and model not in vision_capable_models(cfg):
        return dict(row, status="skipped", reason="no_direct_pixels")
    if skill == "agentic" and model not in cfg.raw["fast_path"]["tool_capable_models"]:
        return dict(row, status="skipped", reason="tools_unconfirmed")
    try:
        checks = _probe(client, model, skill)
    except UnmeasuredError as exc:
        return dict(row, status="error", reason=str(exc))
    except httpx.HTTPStatusError as exc:
        return dict(row, status="error", reason=f"http_{exc.response.status_code}")
    except httpx.HTTPError as exc:
        return dict(row, status="error", reason=type(exc).__name__)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError):
        return dict(row, status="error", reason="invalid_response")
    return dict(row, status="scored", samples=1, points=[sum(checks.values()), len(checks)], checks=checks)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, help="Comma-separated exact model:tag names")
    parser.add_argument("--skills", default=",".join(CASES), help="Subset of agentic,context,vision")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path")
    args = parser.parse_args(argv)
    models = [tag.strip() for tag in args.models.split(",")]
    skills = [name.strip() for name in args.skills.split(",")]
    if len(models) != len(set(models)) or any(
        not _TAG.fullmatch(tag) or tag.startswith("audrey_passthrough/") or len(tag) > 128 for tag in models
    ):
        parser.error("Use distinct concrete model:tag names")
    if len(skills) != len(set(skills)) or not set(skills) <= CASES.keys():
        parser.error("Use distinct skills from agentic,context,vision")

    try:
        load_dotenv()
        base, key = os.getenv("AUDREY_EVAL_BASE_URL", ""), os.getenv("AUDREY_EVAL_API_KEY", "")
        if error := _connection_setup_error(base, key):
            print(error, file=sys.stderr)
            return 2
        raw = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
        cfg = SimpleNamespace(raw=raw, model_registry=raw["model_registry"])
        rows = []
        with httpx.Client(base_url=base, headers={"Authorization": f"Bearer {key}"},
                          timeout=180, trust_env=False) as client:
            data = client.get("models").raise_for_status().json()
            allowed = {entry["id"] for entry in data["data"]}
            with args.output.open("x", encoding="utf-8") as out:
                for model in models:
                    for skill in skills:
                        row = _measure(client, model, skill, allowed, cfg)
                        rows.append(row)
                        print(model, skill, row["status"], row.get("reason", row.get("points")), flush=True)
                json.dump({"schema": 1, "as_of": dt.datetime.now(dt.UTC).date().isoformat(), "results": rows},
                          out, indent=2)
                out.write("\n")
    except (OSError, ValueError, TypeError, KeyError, httpx.HTTPError, httpx.InvalidURL, yaml.YAMLError) as exc:
        print(f"Scorecard probe unavailable ({type(exc).__name__}). Check configuration, access and output path.",
              file=sys.stderr)
        return 2
    return int(any(row["status"] != "scored" or not all(row["checks"].values()) for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
