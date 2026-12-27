"""Direct programming benchmark. Only the offline scorer executes submissions."""
from __future__ import annotations

import contextlib
import io
import os
import re
import signal
import subprocess
import sys
import tempfile
import tokenize
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from eval_research import CaseResult

PRESET = "nemotron35-code"
FLINT_PRESET = "flint11-code"
QWEN4_PRESET = "qwen4-code"
EXTENDED_PRESETS = (FLINT_PRESET, QWEN4_PRESET)
PRESETS = (PRESET, *EXTENDED_PRESETS)
_FILE = re.compile(r"[a-z][a-z0-9_]*\.py")
_HEADER = re.compile(r"#\s*(?:file:\s*)?(\S+\.py)\s*", re.I)
_BLOCK = re.compile(r"^[ \t]*```(?:py(?:thon3?)?)?[ \t]*\n(.*?)^[ \t]*```[ \t]*$", re.M | re.S | re.I)
_GROUP = "test_"
_TIMEOUT = 8


def load_cases(preset: str = PRESET) -> list[dict]:
    from cases import coding_algorithms, coding_library, coding_repair, coding_state

    if preset not in PRESETS:
        raise ValueError(f"unknown programming preset: {preset}")
    originals = (coding_algorithms, coding_library, coding_repair, coding_state)
    modules = originals
    if preset in EXTENDED_PRESETS:
        from cases import coding_maintenance, coding_systems

        modules += (coding_maintenance, coding_systems)

    cases = []
    for module in modules:
        if len(module.CASES) != 2:
            raise ValueError(f"expected two coding challenges in {module.__name__}")
        for case in module.CASES:
            files = case["files"]
            if (not files or len(files) != len(set(files)) or not all(_FILE.fullmatch(f) for f in files)
                    or len(case["checks"]) != 4 or len(case["rubric"]) != 3):
                raise ValueError(f"invalid coding case {case['name']}")
            for name, source in case["checks"].items():
                compile(source, name, "exec")
            prompt = (
                case["prompt"].strip() + "\n\nUse only the Python 3.12 standard library. "
                "Return one complete fenced Python code block per file in this order: " + ", ".join(files)
                + ". Begin each block with a filename comment such as '# " + files[0]
                + "'. Use ordinary imports between files. Return only the requested code."
            )
            cases.append({**case, "category": "Coding", "prompt": prompt, "allow_user_attribution": True})
            if preset in EXTENDED_PRESETS:
                cases[-1]["series"] = "Original" if module in originals else "New"
    if len({case["name"] for case in cases}) != len(cases):
        raise ValueError("coding challenges must have distinct names")
    return cases


def _labelled_sources(text: str) -> list[str]:
    """Split unfenced Python only at explicit filename comments outside strings."""
    starts = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.COMMENT and token.start[1] == 0 and _HEADER.fullmatch(token.string):
                starts.append(token.start[0] - 1)
    except (SyntaxError, tokenize.TokenError) as exc:
        raise ValueError("cannot identify Python file boundaries") from exc
    if not starts or starts[0] != 0:
        return []
    lines = text.split("\n")
    return ["\n".join(lines[i:j]) for i, j in zip(starts, [*starts[1:], len(lines)], strict=True)]


def extract_files(answer: str, names: list[str]) -> dict[str, str]:
    """Accept fenced blocks or explicitly labelled Python files without fences."""
    text = answer.strip().replace("\r\n", "\n")
    blocks = _BLOCK.findall(text)
    if text.count("```") != 2 * len(blocks):
        raise ValueError("malformed or unexpected code fences")
    if not blocks and "```" not in text:
        blocks = [text] if len(names) == 1 else _labelled_sources(text)
    if len(blocks) != len(names):
        raise ValueError(f"expected {len(names)} source blocks, received {len(blocks)}")
    files = {}
    for name, block in zip(names, blocks, strict=True):
        block = block.lstrip("\n")
        header = _HEADER.fullmatch(block.partition("\n")[0])
        if header:
            name = header[1]
        if name not in names or name in files or not (block.partition("\n")[2] if header else block).strip():
            raise ValueError("unexpected, empty or duplicate file")
        files[name] = block
    return files


# The launcher isolates the entire scorer from the network and credentials.
# Each check gets fresh files, imports, and interpreter state. Require positive
# evidence of return from the assertions, even for code calling exit(0).
_BOOTSTRAP = """\
import os, resource, runpy, sys
resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
resource.setrlimit(resource.RLIMIT_AS, (256 * 1024**2, 256 * 1024**2))
sys.path.insert(0, os.getcwd())
runpy.run_path('_check.py', run_name='__main__')
os.write(2, b'\\nCHECK_COMPLETED\\n')
"""


def _run_group(files: dict[str, str], source: str) -> str:
    with tempfile.TemporaryDirectory(prefix="audrey-code-") as td, tempfile.TemporaryFile() as errors:
        for filename, content in files.items():
            (Path(td) / filename).write_text(content, encoding="utf-8")
        (Path(td) / "_check.py").write_text(source, encoding="utf-8")
        with subprocess.Popen(
            [sys.executable, "-ISB", "-c", _BOOTSTRAP],
            cwd=td, env={}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=errors, start_new_session=True,
        ) as proc:
            try:
                returncode = proc.wait(timeout=_TIMEOUT)
            except subprocess.TimeoutExpired:
                return f"timeout after {_TIMEOUT}s"
            finally:
                # Do not leave children behind if the submission spawned workers.
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
        errors.seek(0)
        lines = errors.read().decode("utf-8", "replace").strip().splitlines()
        if returncode == 0 and "CHECK_COMPLETED" in lines:
            return ""
        if returncode == 0:
            return "exited before checks completed"
        return " ".join(line.strip() for line in lines[-2:])[-240:] or f"exit {returncode}"


def run_checks(case: dict, files: dict[str, str]) -> dict[str, str]:
    """Return a diagnostic for every failed group, even after an earlier failure."""
    if set(files) != set(case["files"]) or not all(_FILE.fullmatch(f) for f in files):
        raise ValueError("invalid submission filenames")
    return {label: _run_group(files, source) for label, source in case["checks"].items()}


def assess(case: dict, result: CaseResult) -> None:
    result.checks.update({_GROUP + label: None for label in case["checks"]})
    if result.error or result.checks.get("not_truncated") is False or not result.answer.strip():
        result.code_detail = "No complete submission to test"
        result.ok = False
        return
    try:
        files = extract_files(result.answer, case["files"])
    except ValueError as exc:
        result.checks["code_block"] = False
        result.code_detail = str(exc)
        result.ok = False
        return
    result.checks["code_block"] = True
    diagnostics = run_checks(case, files)
    for label, detail in diagnostics.items():
        result.checks[_GROUP + label] = not detail
    failed = [f"{label}: {detail}" for label, detail in diagnostics.items() if detail]
    result.checks["code_runs"] = not failed
    result.code_detail = f"{len(diagnostics) - len(failed)}/{len(diagnostics)} groups passed"
    if len(files) > 1 and "```" not in result.answer:
        result.code_detail += " · split by filename comments"
    if failed:
        result.code_detail += " · " + " · ".join(failed)
    result.ok = result.ok and not failed


def series_summary(records: list[dict], cases: list[dict]) -> str:
    """Use the captured task split even if the live suite changes before a rescore."""
    groups = defaultdict(list)
    for row, case in zip(records, cases, strict=True):
        groups[row["model"], case["series"]].append(row)
    lines = [
        "## Original and new challenges", "",
        "Seconds per pass divides all measured request time in each set by its full passes. "
        "It includes failed attempts and excludes warm-ups and offline checks.", "",
        "| Model | Set | Full passes | Groups passed | Total seconds | Seconds per pass |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (model, series), rows in groups.items():
        passes = sum(row["ok"] for row in rows)
        seconds = sum(row["total_s"] for row in rows)
        checks = [v for row in rows for k, v in row["checks"].items() if k.startswith(_GROUP)]
        per_pass = f"{seconds / passes:.1f}" if passes else "—"
        lines.append(f"| {model} | {series} | {passes}/{len(rows)} | {checks.count(True)}/{len(checks)} | "
                     f"{seconds:.1f} | {per_pass} |")
    return "\n".join(lines)


def overview(records: list[dict], models: list[str], *, title: str) -> str:
    lines = [
        f"# {title}", "",
        "Each fresh submission gets four independent groups of hidden Python checks. "
        "Consistency requires two or more attempts with every attempt passing. "
        "A dash means there were no repeated tasks. "
        "Missing, ambiguous or incomplete replies earn zero groups. "
        "Unfenced multi-file replies need a filename comment for every file. "
        "These are direct model responses with no agent tools or test feedback.", "",
        "| Model | Full passes | Consistent tasks | Groups passed | Untested replies | Worst request |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model in models:
        rows = [row for row in records if row["model"] == model]
        tasks = defaultdict(list)
        groups = []
        for row in rows:
            tasks[row["name"].removesuffix(f" [{model}]").partition("#")[0]].append(row["ok"])
            groups.extend(v for k, v in row["checks"].items() if k.startswith(_GROUP))
        successful = sum(row["ok"] for row in rows)
        repeated = [attempts for attempts in tasks.values() if len(attempts) > 1]
        consistent = f"{sum(map(all, repeated))}/{len(repeated)}" if repeated else "—"
        untested = sum(row["checks"].get("code_runs") is None for row in rows)
        worst = max(row["total_s"] for row in rows)
        lines.append(f"| {model} | {successful}/{len(rows)} | {consistent} | "
                     f"{groups.count(True)}/{len(groups)} | {untested} | {worst:.2f}s |")
    return "\n".join(lines)
