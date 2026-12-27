#!/usr/bin/env python3
"""Collect native Ollama replies, then score the saved replies offline."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import median

import eval_coding as coding
import eval_local_general as local
import httpx
from eval_cloud_quality import load_quality_rubrics, render_quality_review
from eval_compare import build_table
from eval_research import (
    StreamTiming,
    _expand_repeats,
    _expand_sweep,
    evaluate_case,
    render,
    save_json,
    save_results,
)

SUITE = Path(__file__).with_name("cases") / "eval_prompts_cloud_models.json"
_DEEPSEEK_FLASH = "deepseek-v4.1-flash:1214-cloud"
_GLM = "glm-5.4:cloud"
CANDIDATES = ("kimi-k3.1-pro:cloud", "hy4:cloud")
BASELINES = (
    "ergo:cloud",
    _GLM,
    _DEEPSEEK_FLASH,
    "minimax-m3.1-flash:cloud",
)
MODELS = CANDIDATES + BASELINES
NEMOTRON_PRESET = "nemotron35"
NEMOTRON_MODELS = (
    "nemotron-3.5-bolt:latest",
    "nemotron-3.5-lightning:latest",
    "qwen4:latest",
    "qwen3.8:latest",
    "kimi-k3.1-pro:cloud",
    "nemotron-3.5-super:cloud",
)
FLINT_MODELS = ("flint-1.1:latest", "nemotron-3.5-bolt:latest", "qwen3.8:latest")
_MIXED_PRESETS = (NEMOTRON_PRESET, coding.PRESET)
_RESIDENCY_PRESETS = (NEMOTRON_PRESET, *coding.PRESETS)
_GENERAL_PRESETS = (local.PRESET, *_RESIDENCY_PRESETS)
QWEN4_PRESET = "qwen4-performance"
CLOUD_REFRESH_PRESET = "cloud-refresh-performance"
CLOUD_QUALITY_PRESET = "cloud-refresh-quality"
_CLOUD_REFRESH_MODELS = (_DEEPSEEK_FLASH, _GLM, "ergo:cloud")
QWEN4_MODELS = (
    "qwen4:latest",
    "qwen3.8:latest",
    "muse-glimmer-1.5:latest",
    "kimi-k3.1-pro:cloud",
    _DEEPSEEK_FLASH,
    _GLM,
    "minimax-m3.1-flash:cloud",
    "hy4:cloud",
)
PERFORMANCE_MODELS = {
    local.PRESET: local.MODELS,
    NEMOTRON_PRESET: NEMOTRON_MODELS,
    coding.PRESET: NEMOTRON_MODELS,
    coding.FLINT_PRESET: FLINT_MODELS,
    coding.QWEN4_PRESET: ("qwen4:latest",),
    QWEN4_PRESET: QWEN4_MODELS,
    CLOUD_REFRESH_PRESET: _CLOUD_REFRESH_MODELS,
}
_PERFORMANCE_TITLES = {
    local.PRESET: "Mistral 5 Nano and local alternatives",
    NEMOTRON_PRESET: "Nemotron 3.5, Qwen and Kimi",
    coding.PRESET: "Advanced Python comparison · Nemotron 3.5, Qwen and Kimi",
    coding.FLINT_PRESET: "Advanced local Python comparison · Flint 1.1, Nemotron 3.5 Bolt and Qwen 3.8",
    coding.QWEN4_PRESET: "Qwen 4 · Advanced local Python",
    QWEN4_PRESET: "Qwen 4",
    CLOUD_REFRESH_PRESET: "DeepSeek 1214, GLM 5.4, and Ergo",
}
_COMPACT_CASES = frozenset({
    "code-hard-tokenizer",
    "code-word-frequency",
    "reasoning-markup-discount",
    "reasoning-decimal-compare",
    "ground-fact-present",
    "ground-fact-absent",
    "writing-eli5-rewrite",
    "synth-conflicting-drafts",
})
# Size matched samples for roughly an hour on Tower. Keep two independent
# attempts on coding tasks. The six-model run includes the much slower Lightning.
_DEFAULT_SAMPLES = {
    QWEN4_PRESET: _COMPACT_CASES,
    CLOUD_REFRESH_PRESET: _COMPACT_CASES,
    coding.PRESET: {"code-regression-tests", "code-batch-fetch"},
    coding.FLINT_PRESET: {
        "code-regression-tests", "code-profile-merge", "code-wire-resync", "code-reversible-circuit",
    },
}
_TAG_PART = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
_MODEL_TAG = re.compile(rf"{_TAG_PART}(?:/{_TAG_PART})*(?::{_TAG_PART})?")
_MAX_MODELS = 12
_MAX_BENCHMARK_REQUESTS = 1024
_WARMUP_PROMPT = "Reply with only the word ready."
_NATIVE_DURATIONS = {
    "load_duration": "load_s",
    "prompt_eval_duration": "prompt_eval_s",
    "eval_duration": "eval_s",
    "total_duration": "provider_total_s",
}


def _selected_models(override: str | None, *, preset: str) -> tuple[str, ...]:
    if override is None:
        if preset == CLOUD_QUALITY_PRESET:
            return _CLOUD_REFRESH_MODELS
        return PERFORMANCE_MODELS.get(preset, MODELS)
    tags = tuple(tag.strip() for tag in override.split(","))
    if len(tags) > _MAX_MODELS or any(len(tag) > 128 or not _MODEL_TAG.fullmatch(tag) for tag in tags):
        raise ValueError(f"--models requires a list of at most {_MAX_MODELS} valid Ollama tags")
    if len(tags) != len(set(tags)):
        raise ValueError("--models must not contain duplicate tags")
    return tags


def inventory(client: httpx.Client, models: tuple[str, ...] = MODELS, *, preset: str = "") -> dict[str, str]:
    response = client.get("/api/tags", timeout=10)
    response.raise_for_status()
    rows = response.json()["models"]
    tags = {entry["name"]: entry.get("digest") or "" for entry in rows}
    missing = [tag for tag in models if tag not in tags]
    if missing:
        raise ValueError(f"missing Ollama tags: {', '.join(missing)}")
    if preset in _GENERAL_PRESETS:
        local.verify_tags(client, rows, models, allow_cloud=preset in _MIXED_PRESETS)
    return {tag: tags[tag] for tag in models}


def _residency(
    client: httpx.Client, model: str, digest: str, *, timeout: float = 1.0,
) -> tuple[bool | None, dict[str, int]]:
    """True for one exact resident, False for absent, None for unknown or shared weights."""
    digest = digest.removeprefix("sha256:")
    try:
        running = client.get("/api/ps", timeout=timeout).raise_for_status().json()["models"]
        if not isinstance(running, list):
            return None, {}
        matches = []
        for row in running:
            name = row["name"]
            identity = row["digest"].removeprefix("sha256:")
            if (not isinstance(name, str) or not name or row.get("model", name) != name
                    or not re.fullmatch("[a-f0-9]{64}", identity)):
                return None, {}
            if name == model or identity == digest:
                matches.append(row)
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
        return None, {}
    if not matches:
        return False, {}
    for row in matches:
        if row["name"] == model and row["digest"].removeprefix("sha256:") == digest:
            stats = {
                key: row[key] for key in ("size", "size_vram", "context_length")
                if type(row.get(key)) is int and row[key] >= 0
            }
            unique = len(matches) == 1 and not (row.get("remote_host") or row.get("remote_model"))
            return (True if unique and stats.get("size") else None), stats
    return None, {}


def _wait_for_release(client: httpx.Client, model: str, digest: str) -> None:
    """Allow asynchronous unload to settle. Never send a second unload request."""
    deadline = time.monotonic() + 3.0
    while (remaining := deadline - time.monotonic()) > 0:
        loaded, _ = _residency(client, model, digest, timeout=min(1.0, remaining))
        if loaded is False:
            return
        if loaded is None:
            break
        time.sleep(min(0.15, max(0.0, deadline - time.monotonic())))
    print(f"Warning: could not confirm GPU release for {model}.", file=sys.stderr)


def _placement_warning(model: str, stats: dict[str, int]) -> str:
    if "size_vram" in stats and stats["size_vram"] < stats.get("size", 0):
        return (f"Warning: {model} was only partly GPU resident after warm-up "
                f"({stats['size_vram']/2**30:.2f} of {stats['size']/2**30:.2f} GiB). "
                "CPU work can distort timing comparisons.")
    return ""


def fetch(client: httpx.Client, model: str, prompt: str, *, release: bool = False) -> dict:
    """Record visible content and native stream termination without retaining thinking."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True}
    if release:
        body["keep_alive"] = 0
    timing = StreamTiming()
    native: dict = {}
    parts: list[str] = []
    error = ""
    start = time.monotonic()
    try:
        with client.stream("POST", "/api/chat", json=body) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                frame = json.loads(line)
                if frame.get("error"):
                    error = f"Ollama stream error: {str(frame['error'])[:240]}"
                    break
                content = (frame.get("message") or {}).get("content") or ""
                if content:
                    if not isinstance(content, str):
                        raise ValueError("assistant content is not text")
                    if timing.ttft_s is None:
                        timing.ttft_s = time.monotonic() - start
                    parts.append(content)
                if frame.get("done") is True:
                    timing.done_reason = frame.get("done_reason") or ""
                    native = {
                        "prompt_tokens": frame.get("prompt_eval_count"),
                        "output_tokens": frame.get("eval_count"),
                    }
                    for reported, field in _NATIVE_DURATIONS.items():
                        value = frame.get(reported)
                        if type(value) in (int, float) and 0 <= value <= (1 << 63) - 1:
                            native[field] = value / 1_000_000_000
                    break
            else:
                error = "Ollama stream ended before its done frame"
    except httpx.HTTPStatusError as exc:
        error = f"HTTP {exc.response.status_code} from Ollama"
    except (httpx.RequestError, ValueError, TypeError, AttributeError) as exc:
        error = f"Ollama stream {type(exc).__name__}: {str(exc)[:240]}"
    timing.total_s = time.monotonic() - start
    return {"answer": "".join(parts), "error": error, "timing": asdict(timing), **native}


def _prime(client: httpx.Client, model: str, digest: str) -> tuple[dict, bool]:
    """Only request expiry for exact weights absent before this benchmark block."""
    if (model.lower().endswith((":cloud", "-cloud")) or not isinstance(digest, str)
            or not re.fullmatch(r"(?:sha256:)?[a-f0-9]{64}", digest)):
        return fetch(client, model, _WARMUP_PROMPT), False
    before, _ = _residency(client, model, digest)
    response = fetch(client, model, _WARMUP_PROMPT)
    if response["error"]:
        return response, False
    after, stats = _residency(client, model, digest)
    response["residency"] = stats
    if warning := _placement_warning(model, stats):
        print(warning, file=sys.stderr)
    return response, before is False and after is True


def collect(args: argparse.Namespace) -> int:
    benchmark = args.preset in PERFORMANCE_MODELS
    quality = args.preset == CLOUD_QUALITY_PRESET
    general = args.preset in _GENERAL_PRESETS
    default_repeat = 2 if quality or general else 3 if benchmark else 1
    if args.preset == coding.QWEN4_PRESET:
        # Match the first pass of the full Flint suite without rerunning other models.
        default_repeat = 1
    elif args.preset == NEMOTRON_PRESET and not args.full and not args.only:
        default_repeat = 1
    elif args.preset == coding.FLINT_PRESET and args.full:
        default_repeat = 3
    repeat = args.repeat if args.repeat is not None else default_repeat
    if repeat < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("--repeat must be positive and --timeout must be positive and finite")
    if quality and args.full:
        raise ValueError("the quality preset already includes every rubric case; omit --full")
    models = _selected_models(args.models, preset=args.preset)
    programming = args.preset in coding.PRESETS
    cases = coding.load_cases(args.preset) if programming else json.loads(SUITE.read_text())
    quality_rubrics = {}
    if programming:
        quality_rubrics = {case["name"]: case["rubric"] for case in cases}
    elif general:
        cases = local.general_cases(cases)
        quality_rubrics = load_quality_rubrics()
    elif quality:
        quality_rubrics = load_quality_rubrics()
        cases = [case for case in cases if case["name"] in quality_rubrics]
        if len(cases) != len(quality_rubrics) or {case["name"] for case in cases} != quality_rubrics.keys():
            raise ValueError("the quality suite must include each rubric case exactly once")
    sample = _DEFAULT_SAMPLES.get(args.preset)
    if sample and not args.full and not args.only:
        cases = [case for case in cases if case["name"] in sample]
        if {case["name"] for case in cases} != sample:
            raise ValueError("the compact benchmark suite is missing required cases")
    if args.only:
        filter_text = args.only.lower()
        cases = [case for case in cases if filter_text in case["name"].lower()]
    if not cases:
        raise ValueError(f"no cases match --only {args.only!r}")
    # The inventory exercise takes three tool calls and one final reply.
    turns = sum(local.TOOL_TURNS if case.get("category") == local.TOOLS else 1 for case in cases)
    planned_requests = turns * len(models) * repeat
    if benchmark:
        planned_requests += len(models)
    if (benchmark or quality) and planned_requests > _MAX_BENCHMARK_REQUESTS:
        raise ValueError(f"benchmark exceeds {_MAX_BENCHMARK_REQUESTS} requests; narrow the cases, models or repeats")
    if quality or general:
        quality_rubrics = {case["name"]: quality_rubrics[case["name"]] for case in cases
                           if case["name"] in quality_rubrics}
    cases = _expand_repeats(cases, repeat)
    requests = _expand_sweep(cases, list(models))
    with httpx.Client(base_url=args.ollama_url, timeout=args.timeout, trust_env=False) as client:
        tags = inventory(client, models, preset=args.preset)
        for tag, digest in tags.items():
            print(f">> {tag} ({digest or 'no digest reported'})")
        if general:
            warmups = "1 warm-up" if len(models) == 1 else f"{len(models)} warm-ups"
            plan = (f"{len(requests)} planned cases · up to {planned_requests} calls "
                    f"including {warmups}")
        else:
            warmups = f" · {len(models)} additional priming requests" if benchmark else ""
            plan = f"{len(requests)} planned requests{warmups}"
        print(f">> inventory OK · {plan} · provider defaults", flush=True)
        if args.check:
            return 0
        # Flush each response so an interrupted collection still leaves the raw evidence.
        with args.capture.open("x") as out:
            manifest = {"cases": cases, "tags": tags}
            if benchmark:
                manifest.update(preset=args.preset, warmups=True)
            if quality or general:
                manifest.update(preset=args.preset, quality_rubrics=quality_rubrics)
            out.write(json.dumps(manifest) + "\n")
            out.flush()
            previous_model = None
            loaded_here = False
            skipped = set()
            for index, case in enumerate(requests):
                model = case["model"]
                if benchmark and model != previous_model:
                    if general and inventory(client, (model,), preset=args.preset)[model] != tags[model]:
                        kind = "cloud" if model.endswith((":cloud", "-cloud")) else "local"
                        raise ValueError(f"{kind} tag changed since preflight: {model}")
                    print(f"priming: {model}…", file=sys.stderr)
                    response, loaded_here = _prime(client, model, tags[model])
                    if args.preset in _RESIDENCY_PRESETS and response["error"]:
                        skipped.add(model)
                        print(f"Skipping {model} after warm-up failed: {response['error']}", file=sys.stderr)
                    out.write(json.dumps({"model": model, "warmup": True, **response}) + "\n")
                    out.flush()
                previous_model = model
                if model in skipped:
                    continue
                print(f"running: {case['name']}…", file=sys.stderr)
                last = index + 1 == len(requests) or requests[index + 1]["model"] != model
                # Check aliases again in case the model changed during a long run.
                release = loaded_here and last and _residency(client, model, tags[model])[0] is True
                if general and case["category"] == local.TOOLS:
                    response = local.fetch_stock(client, model, release=release)
                    # Early tool failures may never reach the final request.
                    release = release and len(response["tool_steps"]) >= local.TOOL_TURNS - 1
                else:
                    response = fetch(client, model, case["prompt"], release=release)
                out.write(json.dumps({"name": case["name"], **response}) + "\n")
                out.flush()
                if release:
                    _wait_for_release(client, model, tags[model])
    return 0


def comparison(records: list[dict], tags: dict[str, str]) -> str:
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[record["model"]].append(record)
    lines = [
        "# Kimi K3.1 Pro and Hy4 cloud bake-off",
        "",
        "Each model ran the same text prompts through Ollama using its provider defaults.",
        "TTFT measures the first visible answer token. The matrix includes service errors.",
        "",
        "| Model | Role | Completed streams | Python assertion passes / checked | Ollama tag digest |",
        "|---|---|---:|---:|---|",
    ]
    for model, rows in groups.items():
        completed = [row for row in rows if not row["error"]]
        python_checks = [
            row["checks"]["code_runs"] for row in completed
            if row["checks"].get("code_runs") is not None
        ]
        role = "Candidate" if model in CANDIDATES else "Baseline"
        code = f"{sum(python_checks)}/{len(python_checks)}" if python_checks else "—"
        lines.append(
            f"| `{model}` | {role} | {len(completed)}/{len(rows)} | {code} "
            f"| `{tags[model] or 'unavailable'}` |"
        )
    lines += [
        "",
        "Read the saved answers for proof validity, evidence handling, factual accuracy, "
        "and writing quality. The automated checks measure only the criteria in each case.",
        "",
        build_table(records),
    ]
    return "\n".join(lines)


def _sample(value: object) -> float | None:
    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
        return float(value)
    return None


def _rate(row: dict, count_key: str, duration_key: str) -> float | None:
    telemetry = row["ollama"]
    count = _sample(telemetry.get(count_key))
    duration = _sample(telemetry.get(duration_key))
    return count / duration if count and duration else None


def _distribution(samples: list[float | None]) -> str:
    values = sorted(sample for sample in samples if sample is not None)
    if not values:
        return "— (n=0)"
    p95 = values[math.ceil(0.95 * len(values)) - 1]
    return f"{median(values):.2f} / {p95:.2f} (n={len(values)})"


def _shown_seconds(value: object) -> str:
    seconds = _sample(value)
    return f"{seconds:.2f}" if seconds is not None else "—"


def performance_comparison(records: list[dict], tags: dict[str, str], warmups: dict[str, dict], *, title: str) -> str:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        groups[row["model"]].append(row)

    lines = [
        f"# {title} performance",
        "",
        "Every model received the same text cases and used its Ollama defaults. "
        "Requests ran sequentially in model order. Each model's first request is shown separately.",
        "",
        "| Model | Location by tag | Cases passed / measured | Completed streams | Stream errors | "
        "Truncated answers | Python cases passed / checked | Ollama tag digest |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    latency_rows = []
    first_rows = []
    for model, rows in groups.items():
        completed = [row for row in rows if not row["error"]]
        backend = "Cloud" if model.endswith(":cloud") or model.endswith("-cloud") else "Local"
        code = [
            row["checks"]["code_runs"] for row in completed if row["checks"].get("code_runs") is not None
        ]
        assertions = f"{sum(code)}/{len(code)}" if code else "—"
        passed = sum(row["ok"] for row in rows)
        truncated = sum(row["checks"].get("not_truncated") is False for row in completed)
        lines.append(f"| `{model}` | {backend} | {passed}/{len(rows)} | {len(completed)} | "
                     f"{len(rows) - len(completed)} | {truncated} | {assertions} | `{tags[model] or 'unavailable'}` |")

        first_text = _distribution([_sample(row["ttft_s"]) for row in completed])
        wall = _distribution([_sample(row["total_s"]) for row in completed])
        prefill = _distribution([_rate(row, "prompt_tokens", "prompt_eval_s") for row in completed])
        generation = _distribution([_rate(row, "output_tokens", "eval_s") for row in completed])
        latency_rows.append(f"| `{model}` | {first_text} | {wall} | {prefill} | {generation} |")

        first = warmups[model]
        timing = first["timing"]
        status = "Stream error" if first["error"] else "Completed"
        first_rows.append(
            f"| `{model}` | {status} | {_shown_seconds(timing.get('ttft_s'))} | "
            f"{_shown_seconds(timing.get('total_s'))} | {_shown_seconds(first.get('load_s'))} |"
        )

    lines += [
        "",
        "## Measured requests",
        "",
        "Cells show p50 (median), nearest-rank p95 and sample count. Latencies use completed streams. "
        "First visible text may arrive after a reasoning delay. End-to-end wall time includes the "
        "provider and network on cloud calls. Stream errors are counted in the results above.",
        "",
        "Native rates use matching positive token counts and Ollama durations. Generation counts can "
        "include reasoning tokens. A cell with n=0 had no usable samples.",
        "",
        "| Model | First visible text (s) | Total (s) | Prompt (tokens/s) | Generation (tokens/s) |",
        "|---|---:|---:|---:|---:|",
        *latency_rows,
        "",
        "## First request per model",
        "",
        "The warm-up is excluded from measured timings and quality scores. Ollama can start with the "
        "model already loaded and can evict it during the run. The reported load times reflect these "
        "specific first requests.",
        "",
        "| Model | Outcome | First visible text (s) | Total (s) | Reported load (s) |",
        "|---|---|---:|---:|---:|",
        *first_rows,
        "",
        "The case matrix includes stream failures and their observed durations. The paired answers "
        "show the evidence and writing that the automated checks only partly assess.",
        "",
        build_table(records),
    ]
    return "\n".join(lines)


def _memory_report(records: list[dict], warmups: dict[str, dict]) -> str:
    snapshots = {model: row["residency"] for model, row in warmups.items() if "residency" in row}
    if not snapshots:
        return ""
    lines = [
        "## Local memory after warm-up", "",
        "Ollama reports one snapshot per local model. Load times include warm calls during single-request cases.", "",
        "| Model | Resident GiB | GPU GiB | Context tokens | Load p50 / p95 (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    warnings = []
    for model, stats in snapshots.items():
        if warning := _placement_warning(model, stats):
            warnings.append(warning)
        memory = [f"{stats[key] / 2**30:.2f}" if key in stats else "—" for key in ("size", "size_vram")]
        times = [_sample(r["ollama"].get("load_s")) for r in records if r["model"] == model and not r["error"]]
        lines.append(
            f"| `{model}` | {memory[0]} | {memory[1]} | {stats.get('context_length', '—')} | {_distribution(times)} |"
        )
    return "\n".join([*lines, "", *warnings]).rstrip()


def _match_capture(
    cases: list[dict], replies: list[dict], *, performance: bool, skipped: set[str],
) -> tuple[list[dict], dict[str, dict]]:
    expected: list[tuple[str, str]] = []
    seen_models: set[str] = set()
    for case in cases:
        model = case["model"]
        if performance and model not in seen_models:
            expected.append(("warmup", model))
            seen_models.add(model)
        if model not in skipped:
            expected.append(("case", case["name"]))
    actual = [
        ("warmup", reply.get("model")) if reply.get("warmup") is True else ("case", reply.get("name"))
        for reply in replies
    ]
    if actual != expected:
        raise ValueError("capture is incomplete or does not match the run manifest")
    measured = [reply for reply in replies if reply.get("warmup") is not True]
    warmups = {reply["model"]: reply for reply in replies if reply.get("warmup") is True}
    return measured, warmups


def score(args: argparse.Namespace) -> int:
    with args.capture.open() as capture:
        manifest = json.loads(capture.readline())
        replies = [json.loads(line) for line in capture]
    tags = manifest["tags"]
    cases = _expand_sweep(manifest["cases"], list(tags))
    preset = manifest.get("preset")
    quality = preset == CLOUD_QUALITY_PRESET
    general = preset in _GENERAL_PRESETS
    performance_title = _PERFORMANCE_TITLES.get(preset)
    performance = performance_title is not None
    if performance and manifest.get("warmups") is not True:
        raise ValueError("performance capture manifest is missing the warm-up policy")
    skipped = {
        row["model"] for row in replies
        if preset in _RESIDENCY_PRESETS and row.get("warmup") is True and row.get("error")
    }
    measured, warmups = _match_capture(cases, replies, performance=performance, skipped=skipped)
    warning = ""
    if skipped:
        print(f"Warm-up failures: {len(skipped)}/{len(tags)} models excluded from scores")
        cases = [case for case in cases if case["model"] not in skipped]
        tags = {model: digest for model, digest in tags.items() if model not in skipped}
        warning = "**Warm-up failed. These models were excluded from all scores.**\n\n" + "\n".join(
            f"- `{model}` — {warmups[model]['error']} ({_shown_seconds(warmups[model]['timing']['total_s'])} s)"
            for model in sorted(skipped)
        )
        print(warning)
        if not cases:
            args.results.write_text("[]\n")
            args.answers.write_text(warning + "\n")
            args.compare.write_text(warning + "\n")
            return 1
    results = []
    for case, reply in zip(cases, measured, strict=True):
        timing = StreamTiming(**reply["timing"])
        result = evaluate_case(
            case, case["model"], reply["answer"], [], reply["error"], timing, direct_ollama=True,
            skill=case["category"] if general else "",
        )
        result.ollama = {
            "tag_digest": tags[result.model] or None,
            "done_reason": timing.done_reason or None,
            "prompt_tokens": reply.get("prompt_tokens"),
            "output_tokens": reply.get("output_tokens"),
        }
        if performance:
            result.ollama.update({
                field: reply.get(field) for field in ("load_s", "prompt_eval_s", "eval_s", "provider_total_s")
            })
        if preset in coding.PRESETS:
            coding.assess(case, result)
        elif general:
            local.check_skills(case, reply, result)
        results.append(result)
    reveal_key = ""
    if quality:
        title = "Audrey cloud model quality review diagnostics"
        report, reveal_key = render_quality_review(cases, results, manifest["quality_rubrics"])
    elif performance:
        title = f"Audrey {performance_title} performance benchmark"
    else:
        title = "Audrey cloud model bake-off"
    render(results, show_answers=False, verbose=False, title=title)
    save_results(results, args.answers)
    save_json(results, args.results)
    if general:
        records = json.loads(args.results.read_text())
        overview = coding.overview if preset in coding.PRESETS else local.overview
        parts = [overview(records, list(tags), title=_PERFORMANCE_TITLES[preset])]
        if preset in coding.EXTENDED_PRESETS:
            parts.append(coding.series_summary(records, cases))
        single = [row for row in records if row["skill"] != local.TOOLS]
        if memory := _memory_report(single, warmups):
            parts.append(memory)
        if single:
            parts.append(performance_comparison(single, tags, warmups, title="Single-request"))
        rubrics = manifest["quality_rubrics"]
        if rubrics:
            review_cases, review_results = [], []
            for case, result in zip(cases, results, strict=True):
                name = result.name.removesuffix(f" [{result.model}]").partition("#")[0]
                if name in rubrics:
                    review_cases.append(case)
                    review_results.append(result)
            review, reveal_key = render_quality_review(review_cases, review_results, rubrics)
            parts.append(review)
        report = "\n\n".join(parts)
    elif not quality:
        records = json.loads(args.results.read_text())
        report = (
            performance_comparison(records, tags, warmups, title=performance_title)
            if performance_title is not None else comparison(records, tags)
        )
        if memory := _memory_report(records, warmups):
            report += f"\n\n{memory}"
    if reveal_key:
        with args.answers.open("a") as answers:
            answers.write(f"\n{reveal_key.rstrip()}\n")
    if warning:
        report = f"{warning}\n\n{report}"
        with args.answers.open("a") as answers:
            answers.write(f"\n{warning}\n")
    args.compare.write_text(report)
    return 0 if not skipped and all(result.ok for result in results) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collector = commands.add_parser("collect")
    collector.add_argument("--ollama-url", default="http://ollama:11434")
    collector.add_argument("--capture", type=Path, required=True)
    collector.add_argument(
        "--preset", choices=("cloud-bakeoff", *PERFORMANCE_MODELS, CLOUD_QUALITY_PRESET), default="cloud-bakeoff",
    )
    collector.add_argument("--models", help="comma-separated installed Ollama tags")
    collector.add_argument("--full", action="store_true", help="run the full benchmark schedule, which may take several hours")
    collector.add_argument("--only", default="", help="case name substring")
    collector.add_argument("--repeat", type=int, help="override the number of passes per model for the selected cases")
    collector.add_argument("--timeout", type=float, default=600)
    collector.add_argument("--check", action="store_true", help="check inventory without inference")
    scorer = commands.add_parser("score")
    for option in ("capture", "answers", "results", "compare"):
        scorer.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "collect":
        try:
            return collect(args)
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            performance_title = _PERFORMANCE_TITLES.get(args.preset)
            label = "cloud quality review" if args.preset == CLOUD_QUALITY_PRESET else "cloud bake-off"
            if performance_title is not None:
                label = f"{performance_title} benchmark"
            print(f"error: {label} collection: {exc}", file=sys.stderr)
            return 2
    return score(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception:  # noqa: BLE001 — reserve exit 3 for unexpected harness failures
        traceback.print_exc()
        sys.exit(3)
