"""Local test preset client. Only the immutable source tree crosses the socket."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from contextlib import suppress

from audrey.app_state.agents import AgentTaskError, validate_test_receipt

SOCKET = "/run/audrey-tests/worker.sock"
PRESET = "python-unittest"
ACCEPTANCE_PRESET = "python-acceptance"
PRESET_TIMEOUT_SECONDS = 55

logger = logging.getLogger(__name__)
# Never copy a worker reply, test output or exception string into a status or log.
_PROBLEMS = {
    "busy": "the worker queue was full",
    "unavailable": "the worker could not start or finish the job",
    "disconnected": "the connection to the worker was lost",
    "deadline": "the worker did not reply in time",
    "invalid": "the worker rejected the job request",
    "runner_stopped": "the test process stopped without a result",
    "invalid_result": "the worker rejected the test process's result",
    "invalid_reply": "Audrey could not validate the worker's reply",
    "mismatch": "the result was for a different revision or test suite",
}
_RETRYABLE = {"busy", "unavailable", "disconnected", "runner_stopped"}
_RETRY_DELAY = 0.5


def worker_problem(reason: str, *, acceptance: bool) -> str:
    check = "Separate acceptance run" if acceptance else "Python suite"
    detail = _PROBLEMS.get(reason, _PROBLEMS["invalid_reply"]) if isinstance(reason, str) else _PROBLEMS["invalid_reply"]
    return f"{check} could not be verified because {detail}."


class TestWorkerUnavailableError(Exception):
    def __init__(self, reason: str, *, acceptance: bool = False):
        self.reason = reason
        self.acceptance = acceptance
        super().__init__(worker_problem(reason, acceptance=acceptance))


async def _exchange(request: bytes, check_current: Callable[[], None]) -> bytes:
    """Closing the connection removes a queued job or stops its running guest."""
    reader, writer = await asyncio.open_unix_connection(SOCKET, limit=65536)
    try:
        check_current()
        writer.write(request)
        await writer.drain()
        read = asyncio.create_task(reader.readline())
        try:
            while not read.done():
                await asyncio.wait((read,), timeout=0.5)
                if not read.done():
                    check_current()
            return read.result()
        finally:
            if not read.done():
                read.cancel()
                await asyncio.gather(read, return_exceptions=True)
    finally:
        writer.close()
        with suppress(OSError):
            await writer.wait_closed()


def _receipt(raw: bytes, snapshot: dict, *, acceptance: bool) -> dict:
    if not raw:
        raise TestWorkerUnavailableError("disconnected", acceptance=acceptance)
    try:
        if not raw.endswith(b"\n"):
            raise ValueError
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError
        if result.keys() == {"error"} and result["error"] in (
            "busy", "unavailable", "runner_stopped", "invalid", "invalid_result",
        ):
            raise TestWorkerUnavailableError(result["error"], acceptance=acceptance)
        if "preset" in result and result["preset"] != (ACCEPTANCE_PRESET if acceptance else PRESET):
            raise TestWorkerUnavailableError("mismatch", acceptance=acceptance)
        receipt = validate_test_receipt(result, acceptance=acceptance)
        if receipt["revision"] != snapshot["revision"]:
            raise TestWorkerUnavailableError("mismatch", acceptance=acceptance)
        if acceptance and "test_acceptance.py" not in snapshot["files"] and receipt["status"] == "passed":
            raise ValueError
        # A guest can forge traceback locations. Only accept lines that exist
        # in the exact submitted tree, using Python's universal newline rules.
        line_counts = {}
        for issue in receipt.get("issues", ()):
            path = issue["path"]
            if path is None:
                continue
            if path not in line_counts:
                text = snapshot["files"].get(path)
                if not text:
                    raise ValueError
                text = text.replace("\r\n", "\n").replace("\r", "\n")
                line_counts[path] = text.count("\n") + int(not text.endswith("\n"))
            if issue["line"] > line_counts[path]:
                raise ValueError
        return receipt
    except (ValueError, TypeError, RecursionError):
        raise TestWorkerUnavailableError("invalid_reply", acceptance=acceptance) from None


async def _attempt(request: bytes, snapshot: dict, check_current: Callable[[], None], *, acceptance: bool) -> dict:
    check_current()
    try:
        raw = await _exchange(request, check_current)
    except AgentTaskError:
        raise  # Workspace authority changes must propagate.
    except OSError:
        raise TestWorkerUnavailableError("disconnected", acceptance=acceptance) from None
    except ValueError:
        raise TestWorkerUnavailableError("invalid_reply", acceptance=acceptance) from None
    return _receipt(raw, snapshot, acceptance=acceptance)


async def run_workspace_tests(snapshot: dict, check_current: Callable[[], None], *, acceptance: bool = False) -> dict:
    """Retry only an interrupted worker exchange, inside the original time allowance."""
    preset = ACCEPTANCE_PRESET if acceptance else PRESET
    request = json.dumps({
        "preset": preset, "revision": snapshot["revision"], "files": snapshot["files"],
    }, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
    try:
        # Up to four short jobs may already be waiting on the single runner.
        async with asyncio.timeout(PRESET_TIMEOUT_SECONDS):
            retry = False
            while True:
                try:
                    return await _attempt(request, snapshot, check_current, acceptance=acceptance)
                except TestWorkerUnavailableError as error:
                    again = not retry and error.reason in _RETRYABLE
                    logger.warning("Agent Python worker preset=%s revision=%d reason=%s retry=%s",
                                   preset, snapshot["revision"], error.reason, again)
                    if not again:
                        raise
                    retry = True
                    await asyncio.sleep(_RETRY_DELAY)
    except TimeoutError:
        logger.warning("Agent Python worker preset=%s revision=%d reason=deadline", preset, snapshot["revision"])
        raise TestWorkerUnavailableError("deadline", acceptance=acceptance) from None
