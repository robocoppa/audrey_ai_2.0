"""Offline, one-shot Python test jobs over a private Unix socket."""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path

SOCKET = Path("/run/audrey-tests/worker.sock")
RUNTIME = Path(__file__).resolve().with_name("runtime.py")
PRESET = "python-unittest"
ACCEPTANCE = "python-acceptance"
REQUEST_LIMIT = 2 * 1024 * 1024
RESULT_LIMIT = 64 * 1024
JOB_SECONDS = 10
MAX_QUEUED = 4
_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_UNSAFE_TEXT = re.compile(r"[\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069]")
_COUNTS = ("tests_run", "failures", "errors", "skipped")
_CANARY = {"test_canary.py": (
    "import unittest\n"
    "class Canary(unittest.TestCase):\n"
    "    def test_runtime(self):\n"
    "        self.assertEqual(sum([4, 7]), 11)\n"
)}


class _RunnerStoppedError(RuntimeError):
    """The runtime process exited without confirming a guest outcome."""


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def _request(raw: bytes) -> dict:
    if len(raw) > REQUEST_LIMIT or not raw.endswith(b"\n"):
        raise ValueError
    job = json.loads(raw.decode(), object_pairs_hook=_unique)
    if not isinstance(job, dict) or job.keys() != {"revision", "preset", "files"}:
        raise ValueError
    revision, files = job["revision"], job["files"]
    if (job["preset"] not in (PRESET, ACCEPTANCE) or type(revision) is not int or not 1 <= revision < 2**63
            or not isinstance(files, dict) or not 1 <= len(files) <= 32):
        raise ValueError
    total = 0
    names = {name.lower() for name in files}
    if len(names) != len(files):
        raise ValueError
    for name, text in files.items():
        parts = name.split("/")
        if (len(name) > 200 or any(not _PART.fullmatch(p) or p.endswith(".") for p in parts)
                or any("/".join(parts[:i]).lower() in names for i in range(1, len(parts)))
                or not isinstance(text, str) or _CONTROL.search(text)):
            raise ValueError
        size = len(text.encode())
        total += size
        if size > 65536 or total > 512 * 1024:
            raise ValueError
    return job


def _check_issues(result: dict, files: dict[str, str]) -> None:
    """Guest test names, errors and traceback paths are untrusted."""
    issues, omitted = result["issues"], result["omitted_issues"]
    if (result["status"] != "failed" or not isinstance(issues, list) or len(issues) > 32
            or type(omitted) is not int or omitted < 0
            or len(issues) + omitted != result["failures"] + result["errors"]
            or len(json.dumps(issues, ensure_ascii=False, separators=(",", ":")).encode()) > 16384):
        raise ValueError
    remaining = {"failure": result["failures"], "error": result["errors"]}
    fields = {"test_id", "kind", "exception", "message", "path", "line"}
    for issue in issues:
        if not isinstance(issue, dict) or issue.keys() not in (fields, fields | {"in_setup"}):
            raise ValueError
        kind = issue["kind"]
        if kind not in ("failure", "error") or not remaining[kind]:
            raise ValueError
        if "in_setup" in issue and (issue["in_setup"] is not True or kind != "error" or issue["exception"] == "AssertionError"):
            raise ValueError
        remaining[kind] -= 1
        for field, limit in (("test_id", 300), ("exception", 96), ("message", 240)):
            value = issue[field]
            if (not isinstance(value, str) or len(value) > limit or _UNSAFE_TEXT.search(value)
                    or (field != "message" and not value.strip())):
                raise ValueError
        path, line = issue["path"], issue["line"]
        if path is None and line is None:
            continue
        if not isinstance(path, str) or type(line) is not int:
            raise ValueError
        # Syntax errors at EOF can point past the final physical line. Keep
        # the diagnostic but never return a location outside the tested tree.
        source = files.get(path, "").replace("\r\n", "\n").replace("\r", "\n")
        lines = source.count("\n") + int(bool(source) and not source.endswith("\n"))
        if not path.endswith(".py") or not 1 <= line <= min(lines, 65536):
            issue["path"] = issue["line"] = None


def _result(raw: bytes, files: dict[str, str]) -> dict:
    result = json.loads(raw.decode(), object_pairs_hook=_unique)
    required = {*_COUNTS, "status", "exit_code", "output", "truncated"}
    if not isinstance(result, dict) or result.keys() not in (required, required | {"issues", "omitted_issues"}):
        raise ValueError
    status, code, output = result["status"], result["exit_code"], result["output"]
    if (status not in ("passed", "failed", "no_tests", "timeout", "error")
            or any(type(result[k]) is not int or not 0 <= result[k] <= 2**31 - 1 for k in _COUNTS)
            or (code is not None and (type(code) is not int or not 0 <= code <= 255))
            or type(result["truncated"]) is not bool
            or not isinstance(output, str) or len(output.encode()) > 4096 or _CONTROL.search(output)):
        raise ValueError
    if status == "passed" and (code != 0 or result["tests_run"] <= result["skipped"]
                               or result["errors"] or result["failures"]):
        raise ValueError
    if status == "failed" and (code != 1 or not (result["failures"] or result["errors"])):
        raise ValueError
    if status == "no_tests" and (code != 5 or result["tests_run"] > result["skipped"]
                                or result["errors"] or result["failures"]):
        raise ValueError
    if status == "timeout" and (code is not None or any(result[k] for k in _COUNTS)):
        raise ValueError
    if "issues" in result:
        _check_issues(result, files)
    return result


async def run_job(files: dict[str, str], *, preset: str = PRESET) -> dict:
    """Only launch the trusted runtime. Project text is stdin data, never argv or host Python."""
    if preset not in (PRESET, ACCEPTANCE):
        raise ValueError
    payload = json.dumps({"files": files, "preset": preset}, ensure_ascii=False, separators=(",", ":")).encode()
    with tempfile.TemporaryDirectory(prefix="job-") as directory:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-I", "-B", str(RUNTIME), cwd=directory, env={},
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, limit=RESULT_LIMIT,
        )
        try:
            async with asyncio.timeout(JOB_SECONDS):
                proc.stdin.write(payload)
                proc.stdin.close()
                try:
                    await proc.stdout.readexactly(RESULT_LIMIT + 1)
                except asyncio.IncompleteReadError as eof:
                    raw = eof.partial
                else:
                    raise ValueError
                code = await proc.wait()
                if code == -signal.SIGXCPU:
                    raise TimeoutError
                if code != 0:
                    raise _RunnerStoppedError
                result = _result(raw, files)
                if preset == ACCEPTANCE and result["status"] == "passed" and result["skipped"]:
                    # unittest can exit zero when only some tests ran. Keep
                    # the actual counts and exit code, but withhold acceptance.
                    result.update(status="error", output="One or more acceptance tests were skipped.")
                return result
        except TimeoutError:
            return {
                "status": "timeout", "exit_code": None, **dict.fromkeys(_COUNTS, 0),
                "output": "The test time limit was reached.", "truncated": False,
            }
        finally:
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.kill()
            # A full pipe can keep asyncio's process wait pending until it drains.
            while await proc.stdout.read(RESULT_LIMIT):
                pass
            await proc.wait()


async def _run_serial(job: dict, slot: asyncio.Lock, disconnect: asyncio.Task) -> dict:
    async with slot:
        # Avoid spawning a child for a request already abandoned or pipelined.
        if disconnect.done():
            return {"error": "invalid"}
        started = time.monotonic_ns()
        result = await run_job(job["files"], preset=job["preset"])
        duration = (time.monotonic_ns() - started) // 1_000_000
        return {**result, "revision": job["revision"], "preset": job["preset"], "duration_ms": duration}


async def _reply(reader: asyncio.StreamReader, slot: asyncio.Lock) -> dict:
    try:
        async with asyncio.timeout(2):
            job = _request(await reader.readline())
    except (ValueError, TimeoutError, RecursionError):
        return {"error": "invalid"}

    # The client holds its end open until the reply. Drop queued and running work
    # immediately if the task is cancelled or a second request arrives.
    disconnect = asyncio.create_task(reader.read(1))
    execution = asyncio.create_task(_run_serial(job, slot, disconnect))
    try:
        await asyncio.wait((disconnect, execution), return_when=asyncio.FIRST_COMPLETED)
        if disconnect.done():
            return {"error": "invalid"}
        return execution.result()
    # Only fixed categories cross the socket. Never include child output,
    # exception strings or submitted file names in a broker error.
    except _RunnerStoppedError:
        return {"error": "runner_stopped"}
    except (ValueError, RecursionError):
        return {"error": "invalid_result"}
    except OSError:
        return {"error": "unavailable"}
    finally:
        disconnect.cancel()
        execution.cancel()
        await asyncio.gather(disconnect, execution, return_exceptions=True)


async def _client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, slot: asyncio.Lock) -> None:
    try:
        result = await _reply(reader, slot)
        writer.write(json.dumps(result, ensure_ascii=False).encode() + b"\n")
        async with asyncio.timeout(2):
            await writer.drain()
    except OSError:
        pass  # Client disconnected. Never log request or output text.
    finally:
        writer.close()


async def serve(socket_path: Path = SOCKET) -> None:
    """Prove a fresh guest can run a real test before making the socket available."""
    canary = await run_job(_CANARY)
    if canary["status"] != "passed" or canary["tests_run"] != 1:
        raise RuntimeError("Python test runtime failed its startup check.")
    slot = asyncio.Lock()
    clients: dict[asyncio.Task, asyncio.StreamWriter] = {}
    closing = False

    def accept(reader, writer):
        if closing:
            writer.close()
            return
        if len(clients) >= MAX_QUEUED + 1:
            writer.write(b'{"error":"busy"}\n')
            writer.close()
            return
        client = asyncio.create_task(_client(reader, writer, slot))
        clients[client] = writer
        client.add_done_callback(clients.pop)

    server = await asyncio.start_unix_server(
        accept, path=socket_path, limit=REQUEST_LIMIT, start_serving=False,
    )
    try:
        await asyncio.to_thread(socket_path.chmod, 0o660)
        await server.start_serving()
        await asyncio.Event().wait()
    finally:
        # Python 3.12 wait_closed also waits for clients. Cancel them first so
        # a shutdown need not wait for all queued jobs and their deadlines.
        closing = True
        server.close()
        for client, writer in clients.items():
            writer.close()
            client.cancel()
        await asyncio.gather(*clients, return_exceptions=True)
        await server.wait_closed()
        await asyncio.to_thread(socket_path.unlink, missing_ok=True)


async def main() -> None:
    if os.geteuid() == 0:
        raise SystemExit("Run the Python test worker as an unprivileged user.")
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    with suppress(asyncio.CancelledError):
        await serve()


if __name__ == "__main__":
    asyncio.run(main())
