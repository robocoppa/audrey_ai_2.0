"""Local test preset client. Only the immutable source tree crosses the socket."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from contextlib import suppress

from audrey.app_state.agents import AgentTaskError, validate_test_receipt

SOCKET = "/run/audrey-tests/worker.sock"
PRESET = "python-unittest"


class TestWorkerUnavailableError(Exception):
    pass


async def run_workspace_tests(snapshot: dict, check_current: Callable[[], None]) -> dict:
    """Closing the connection removes a queued job or stops its running guest."""
    request = json.dumps({
        "preset": PRESET, "revision": snapshot["revision"], "files": snapshot["files"],
    }, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
    try:
        # Up to four short jobs may already be waiting on the single runner.
        async with asyncio.timeout(55):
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
                    raw = read.result()
                finally:
                    if not read.done():
                        read.cancel()
                        await asyncio.gather(read, return_exceptions=True)
            finally:
                writer.close()
                with suppress(OSError):
                    await writer.wait_closed()
    except AgentTaskError:
        raise  # Workspace authority changes must propagate.
    except (OSError, TimeoutError, ValueError):
        raise TestWorkerUnavailableError from None
    try:
        if not raw.endswith(b"\n"):
            raise ValueError
        receipt = validate_test_receipt(json.loads(raw))
        if receipt["revision"] != snapshot["revision"]:
            raise ValueError
        return receipt
    except (ValueError, TypeError, RecursionError):
        raise TestWorkerUnavailableError from None
