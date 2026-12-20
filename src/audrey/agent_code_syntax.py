"""Check complete saved Python sources without running them or creating files."""
from __future__ import annotations

import asyncio
import json
import re
import sys
from contextlib import suppress

_TIMEOUT_SECONDS = 4
_PROBLEMS = {
    "triple": "Unterminated triple-quoted string",
    "string": "Unterminated string",
    "open": "Unclosed bracket, brace or parenthesis",
    "close": "Unmatched closing bracket, brace or parenthesis",
    "indent": "Invalid indentation",
    "block": "Expected an indented block",
    "colon": "Missing colon",
    "syntax": "Invalid Python syntax",
}


def _problem(error: SyntaxError) -> str:
    # Parser messages and exception text can quote source. Only send fixed codes.
    message = error.msg
    if message.startswith("unterminated triple-quoted"):
        return "triple"
    if message.startswith("unterminated"):
        return "string"
    if message.endswith("was never closed"):
        return "open"
    if message.startswith(("unmatched", "closing parenthesis")):
        return "close"
    if isinstance(error, IndentationError):
        return "block" if message.startswith("expected an indented block") else "indent"
    if message == "expected ':'":
        return "colon"
    return "syntax"


def _parse(source: str) -> tuple[int, int, str] | None:
    import ast

    try:
        ast.parse(source)
    except SyntaxError as error:
        # The parser counts logical lines, workspace reads use the original
        # Unicode string. Count CRLF as one newline but retain both characters.
        starts = [0, *(m.end() for m in re.finditer(r"\r\n?|\n", source))]
        line = min(error.lineno or 1, len(starts))
        offset = starts[line - 1] + max(0, (error.offset or 1) - 1)
        return line, min(offset, len(source)), _problem(error)
    return None


def _worker() -> None:
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (128 * 1024 * 1024,) * 2)
    sources = json.load(sys.stdin.buffer)
    print(json.dumps([_parse(source) for source in sources]))


async def python_syntax_issues(files: dict[str, str]) -> list[dict] | None:
    """Return the first parse error per .py path, or None if the check was unavailable."""
    from audrey.agent_code_snapshots import MAX_CODE_SNAPSHOT_FILE_BYTES, MAX_CODE_SNAPSHOT_FILES
    from audrey.file_rendering import MAX_INPUT_BYTES

    paths = sorted(path for path in files if path.lower().endswith(".py"))
    if not paths:
        return []
    try:
        if len(paths) > MAX_CODE_SNAPSHOT_FILES or any(
            len(files[path].encode()) > MAX_CODE_SNAPSHOT_FILE_BYTES for path in paths
        ):
            return None
        payload = json.dumps([files[path] for path in paths], ensure_ascii=False).encode()
        if len(payload) > MAX_INPUT_BYTES:
            return None
        # Isolate even parser stack exhaustion from the application. Never pass
        # user paths, import submitted modules or place source on the command line.
        async with asyncio.timeout(_TIMEOUT_SECONDS):
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-I", "-S", "-B", "-W", "ignore", __file__, cwd="/", env={},
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                output, _ = await process.communicate(payload)
            finally:
                if process.returncode is None:
                    with suppress(ProcessLookupError):
                        process.kill()
                    await process.wait()
        if process.returncode:
            return None
        results = json.loads(output)
    except (OSError, TimeoutError, ValueError, RecursionError):
        return None
    if not isinstance(results, list) or len(results) != len(paths):
        return None
    issues = []
    for path, result in zip(paths, results, strict=True):
        if result is None:
            continue
        if not isinstance(result, list) or len(result) != 3:
            return None
        line, offset, code = result
        if (type(line) is not int or not 1 <= line <= len(files[path]) + 1
                or type(offset) is not int or not 0 <= offset <= len(files[path])
                or not isinstance(code, str) or code not in _PROBLEMS):
            return None
        issues.append({"path": path, "line": line, "offset": offset, "problem": _PROBLEMS[code]})
    return issues


if __name__ == "__main__":
    _worker()
