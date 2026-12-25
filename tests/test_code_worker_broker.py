"""Exercise the worker's actual socket and process lifetime with a fake runtime."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "broker", Path(__file__).resolve().parents[1] / "code-worker" / "broker.py",
)
broker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(broker)


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    child = tmp_path / "runtime.py"
    child.write_text('''
import json, os, sys, time
from pathlib import Path

assert sys.flags.isolated and sys.dont_write_bytecode
assert "PARENT_SECRET" not in os.environ
assert sys.argv == [__file__]
job = json.load(sys.stdin)
assert set(job) == {"files", "preset"}
files = job["files"]
if job["preset"] == "python-acceptance":
    assert files["test_acceptance.py"] == "entry"
    assert files["pkg/helper.py"] == "dependency"
    assert files["pkg/test_acceptance.py"] == "nested"
else:
    assert job["preset"] == "python-unittest"
mode = "canary" if set(files) == {"test_canary.py"} else files["pkg/tests.py"]
home = Path(__file__).parent
(home / mode).write_text(json.dumps([os.getpid(), os.getcwd()]))
print("SECRET ON STDERR", file=sys.stderr)
if mode.startswith("hang"):
    time.sleep(30)
if mode == "flood":
    sys.stdout.buffer.write(b"X" * 2**21)
    time.sleep(30)
if mode == "crash-once" and not (home / "stopped-child").exists():
    (home / "stopped-child").write_text(json.dumps([os.getpid(), os.getcwd()]))
    sys.exit(1)
if mode == "crash":
    sys.exit(1)
if mode in ("signal", "cpu-limit"):
    import resource, signal
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.kill(os.getpid(), signal.SIGTERM if mode == "signal" else signal.SIGXCPU)
if mode == "malformed":
    print("SECRET NOT JSON")
    sys.exit()
receipt = dict(status="passed", exit_code=0, tests_run=1, failures=0, errors=0, skipped=0,
               output="", truncated=False)
if mode == "extra":
    receipt["revision"] = 999
if mode == "oversize":
    receipt["output"] = "🌲" * 1025
if mode == "false-pass" or (mode == "canary" and (home / "bad-canary").exists()):
    receipt["tests_run"] = 0
if mode == "failed":
    receipt.update(status="failed", failures=1, exit_code=1, output="an assertion failed")
if mode == "mixed":
    receipt.update(tests_run=2, skipped=1)
if mode == "false-empty":
    receipt.update(status="no_tests", exit_code=5)
if mode == "skipped":
    receipt.update(status="no_tests", exit_code=5, skipped=1)
if mode == "false-timeout":
    receipt.update(status="timeout", exit_code=None)
if mode == "fuel":
    receipt.update(status="timeout", exit_code=None, tests_run=0)
print(json.dumps(receipt))
''')
    monkeypatch.setenv("PARENT_SECRET", "sensitive")
    monkeypatch.setattr(broker, "RUNTIME", child)
    return tmp_path


def _request(mode="ok"):
    return {"preset": "python-unittest", "revision": 12, "files": {"pkg/tests.py": mode}}


def _line(request):
    return json.dumps(request).encode() + b"\n"


@pytest.mark.parametrize("files", [
    {}, {f"{i}.py": "" for i in range(33)}, {"test.py": True}, {"../tests.py": ""},
    {"a/../b.py": ""}, {"a//b.py": ""}, {"/pkg/tests.py": ""}, {"sub\\path": ""},
    {"a\x00.py": ""}, {"a.py": "\x00"}, {"test.py": "\ud800"}, {"a" * 201: ""},
    {"pkg": "", "Pkg/test.py": ""}, {"UP.py": "", "up.py": ""}, {"a.py": "🌲" * 16385},
    {f"{i}.py": "x" * 65536 for i in range(9)},
])
def test_broker_rejects_invalid_trees(files):
    with pytest.raises(ValueError):
        broker._request(_line({**_request(), "files": files}))


@pytest.mark.parametrize("raw", [
    b'{"preset":"python-unittest","revision":1,"files":{"t.py":"x","t.py":"y"}}\n',
    _line({**_request(), "command": "shell"}), _line({**_request(), "preset": "other"}),
    _line({**_request(), "preset": "python-acceptance", "tests": ["other.py"]}),
    _line({**_request(), "preset": "python-acceptance", "argv": ["other.py"]}),
    _line({**_request(), "preset": "python-acceptance:other.py"}),
    _line({**_request(), "revision": True}), _line({**_request(), "revision": 0}),
    _line({**_request(), "revision": 2**63}), _line(_request())[:-1], b"\xff\n",
    b" " * (2 * 1024 * 1024) + b"\n",
])
def test_broker_rejects_invalid_envelopes(raw):
    with pytest.raises(ValueError):
        broker._request(raw)


def test_acceptance_discovery_only_selects_exact_root_entry(monkeypatch):
    # Import just the trusted selection logic, without the image's Wasmtime dependency.
    monkeypatch.setitem(sys.modules, "wasmtime", object())
    spec = importlib.util.spec_from_file_location("worker_runtime", broker.RUNTIME)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    files = {"pkg/test_acceptance.py": "", "Test_acceptance.py": "", "tests.py": "", "pkg/unit_test.py": ""}
    assert module.discover(files, "python-acceptance") == []
    files["test_acceptance.py"] = ""
    assert module.discover(files, "python-acceptance") == ["test_acceptance.py"]
    assert module.discover(files, "python-unittest") == [
        "pkg/test_acceptance.py", "pkg/unit_test.py", "test_acceptance.py", "tests.py",
    ]
    with pytest.raises(ValueError):
        module.discover(files, "test_acceptance.py")


_ISSUE = {"test_id": "pkg/tests.py::Tests.test_data", "kind": "error", "exception": "ValueError",
          "message": "bad fixture", "path": "pkg/tests.py", "line": 2}
_FAILED = {"status": "failed", "exit_code": 1, "failures": 0, "errors": 2, "tests_run": 2,
           "skipped": 0, "output": "", "truncated": True, "issues": [_ISSUE], "omitted_issues": 1}
_SOURCES = {"pkg/tests.py": "class Tests:\r\n    pass\r", "notes.txt": "a\nb"}


def test_diagnostics_have_their_own_budget_and_allow_legacy_results():
    assert broker._result(_line(_FAILED), _SOURCES) == _FAILED
    legacy = {k: v for k, v in _FAILED.items() if k not in ("issues", "omitted_issues")}
    assert broker._result(_line(legacy), _SOURCES) == legacy
    for field in ("issues", "omitted_issues"):
        with pytest.raises(ValueError):
            broker._result(_line({**legacy, field: _FAILED[field]}), _SOURCES)


@pytest.mark.parametrize("edit", [
    {"status": "passed"}, {"status": "timeout"}, {"exit_code": 0},
    {"omitted_issues": -1}, {"omitted_issues": True}, {"omitted_issues": 0},
    {"errors": 0, "failures": 2}, {"issues": [_ISSUE] * 33, "errors": 34},
    {"issues": [{**_ISSUE, "message": "🌲" * 240}] * 16, "errors": 17},
    {"issues": "secret"}, {"issues": [None]},
])
def test_broker_rejects_inconsistent_or_oversized_diagnostics(edit):
    with pytest.raises(ValueError):
        broker._result(_line({**_FAILED, **edit}), _SOURCES)


@pytest.mark.parametrize("edit", [
    {"test_id": ""}, {"test_id": " "}, {"test_id": "x" * 301}, {"exception": "x" * 97},
    {"message": "x" * 241}, {"message": "\x1b[34m"}, {"message": "first\nsecond"},
    {"exception": "\ud800"}, {"test_id": "\u202e"}, {"kind": "oops"}, {"kind": []},
    {"path": None}, {"line": None}, {"line": True}, {"path": []}, {"extra": "invalid"},
])
def test_broker_rejects_invalid_issue_fields(edit):
    with pytest.raises(ValueError):
        broker._result(_line({**_FAILED, "issues": [{**_ISSUE, **edit}]}), _SOURCES)


@pytest.mark.parametrize("edit", [
    {"line": 0}, {"line": 3}, {"path": "notes.txt"}, {"path": "../outside.py"},
    {"path": "missing.py"}, {"path": None, "line": None},
])
def test_broker_keeps_diagnostic_without_untrusted_location(edit):
    receipt = broker._result(_line({**_FAILED, "issues": [{**_ISSUE, **edit}]}), _SOURCES)
    assert receipt["issues"] == [{**_ISSUE, "path": None, "line": None}]


async def _connect(path):
    async with asyncio.timeout(3):
        while True:
            try:
                return await asyncio.open_unix_connection(path)
            except (ConnectionRefusedError, FileNotFoundError):
                await asyncio.sleep(.01)


@asynccontextmanager
async def _serving(home):
    path = home / "broker.sock"
    server = asyncio.create_task(broker.serve(path))
    try:
        yield path
    finally:
        server.cancel()
        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(server, 3)


async def _submit(path, mode):
    reader, writer = await _connect(path)
    writer.write(_line(_request(mode)))
    await writer.drain()
    return reader, writer


async def _receive(reader, writer):
    try:
        async with asyncio.timeout(3):
            return json.loads(await reader.readline())
    finally:
        writer.close()
        await writer.wait_closed()


async def _marker(path):
    async with asyncio.timeout(2):
        while True:
            try:
                return json.loads(await asyncio.to_thread(path.read_text))
            except (FileNotFoundError, ValueError):
                await asyncio.sleep(.01)


def _assert_reaped(pid, cwd):
    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)
    assert not Path(cwd).exists()


async def test_socket_canary_isolation_and_actual_result(runtime, capfd):
    async with _serving(runtime) as path:
        result = await _receive(*await _submit(path, "failed"))
        assert result == {
            "preset": "python-unittest", "revision": 12, "status": "failed", "exit_code": 1,
            "tests_run": 1, "errors": 0, "failures": 1, "skipped": 0, "truncated": False,
            "output": "an assertion failed", "duration_ms": result["duration_ms"],
        }
        assert 0 <= result["duration_ms"] <= 3000
        assert (await asyncio.to_thread(path.stat)).st_mode & 0o777 == 0o660
        canary = await _marker(runtime / "canary")
        job = await _marker(runtime / "failed")
        assert canary[0] != job[0] and canary[1] != job[1]
        _assert_reaped(*canary)
        _assert_reaped(*job)
        reader, writer = await _connect(path)
        writer.write(b"not-json\n")
        assert await _receive(reader, writer) == {"error": "invalid"}
        reader, writer = await _connect(path)
        writer.write(_line(_request("first")) + _line(_request("second")))
        assert await _receive(reader, writer) == {"error": "invalid"}
        assert not await asyncio.to_thread((runtime / "first").exists)
        assert not await asyncio.to_thread((runtime / "second").exists)
    assert "SECRET" not in str(capfd.readouterr())
    assert not await asyncio.to_thread(path.exists)


async def test_startup_requires_a_real_passing_canary(runtime):
    await asyncio.to_thread((runtime / "bad-canary").touch)
    path = runtime / "broker.sock"
    with pytest.raises(ValueError):
        await asyncio.wait_for(broker.serve(path), 2)
    assert not await asyncio.to_thread(path.exists)


@pytest.mark.parametrize(("mode", "status"), [("good", "passed"), ("failed", "failed"), ("mixed", "error")])
async def test_acceptance_round_trip_uses_separate_guest_and_same_files(runtime, mode, status):
    request = _request(mode)
    request["files"].update({
        "test_acceptance.py": "entry", "pkg/helper.py": "dependency", "pkg/test_acceptance.py": "nested",
    })
    async with _serving(runtime) as path:
        async def submit(preset):
            reader, writer = await _connect(path)
            writer.write(_line({**request, "preset": preset}))
            await writer.drain()
            result = await _receive(reader, writer)
            assert result["preset"] == preset and result["revision"] == request["revision"]
            child = await _marker(runtime / mode)
            _assert_reaped(*child)
            return result, child

        full, first = await submit("python-unittest")
        replay, second = await submit("python-acceptance")
        assert first[0] != second[0] and first[1] != second[1]
        assert full["status"] == ("failed" if mode == "failed" else "passed")
        assert replay["status"] == status
        if mode == "mixed":
            assert replay["tests_run"] == 2 and replay["skipped"] == 1
            assert "skipped" in replay["output"]


@pytest.mark.parametrize("mode", [
    "flood", "malformed", "extra", "false-pass", "oversize", "false-empty", "false-timeout",
])
async def test_child_failure_cannot_forge_or_flood_receipts(runtime, mode, capfd):
    async with _serving(runtime) as path:
        assert await _receive(*await _submit(path, mode)) == {"error": "invalid_result"}
        _assert_reaped(*await _marker(runtime / mode))
    assert "SECRET" not in str(capfd.readouterr())


@pytest.mark.parametrize("mode", ["crash", "signal"])
async def test_child_exit_is_distinct_from_a_guest_test_failure(runtime, mode, capfd):
    async with _serving(runtime) as path:
        assert await _receive(*await _submit(path, mode)) == {"error": "runner_stopped"}
        _assert_reaped(*await _marker(runtime / mode))
        assert (await _receive(*await _submit(path, "failed")))["status"] == "failed"
    assert "SECRET" not in str(capfd.readouterr())


async def test_backend_recovers_a_lost_runner_through_the_real_broker(runtime, monkeypatch, caplog):
    from audrey import agent_test_worker

    async with _serving(runtime) as path:
        # Wait until the broker has finished its own startup test.
        assert (await _receive(*await _submit(path, "ready")))["status"] == "passed"
        monkeypatch.setattr(agent_test_worker, "SOCKET", str(path))
        monkeypatch.setattr(agent_test_worker, "_RETRY_DELAY", 0)
        result = await agent_test_worker.run_workspace_tests(_request("crash-once"), lambda: None)
        assert result["status"] == "passed" and result["revision"] == 12
        assert "reason=runner_stopped retry=True" in caplog.text
        assert "SECRET" not in caplog.text and "crash-once" not in caplog.text
        first = await _marker(runtime / "stopped-child")
        second = await _marker(runtime / "crash-once")
        assert first[0] != second[0]
        _assert_reaped(*first)
        _assert_reaped(*second)


@pytest.mark.parametrize("mode, status", [("cpu-limit", "timeout"), ("fuel", "timeout"), ("skipped", "no_tests")])
async def test_expected_guest_limits_keep_their_receipts(runtime, mode, status):
    async with _serving(runtime) as path:
        result = await _receive(*await _submit(path, mode))
        assert result["status"] == status and result["revision"] == 12
        _assert_reaped(*await _marker(runtime / mode))


async def test_transient_os_failure_preserves_unavailable_response(runtime, monkeypatch, capfd):
    async def unavailable(files, *, preset):
        raise OSError("SECRET OS ERROR")

    async with _serving(runtime) as path:
        reader, writer = await _connect(path)  # Wait for the startup canary first.
        monkeypatch.setattr(broker, "run_job", unavailable)
        writer.write(_line(_request()))
        assert await _receive(reader, writer) == {"error": "unavailable"}
    assert "SECRET" not in str(capfd.readouterr())


async def test_hard_timeout_reaps_process_and_frees_slot(runtime, monkeypatch):
    monkeypatch.setattr(broker, "JOB_SECONDS", .5)
    async with _serving(runtime) as path:
        result = await _receive(*await _submit(path, "hang"))
        assert result["status"] == "timeout" and result["exit_code"] is None
        _assert_reaped(*await _marker(runtime / "hang"))
        assert (await _receive(*await _submit(path, "next")))["status"] == "passed"


async def test_disconnect_drops_active_and_queued_work_and_excess_is_rejected(runtime, monkeypatch):
    monkeypatch.setattr(broker, "MAX_QUEUED", 1)
    async with _serving(runtime) as path:
        _, active = await _submit(path, "hang")
        pid, cwd = await _marker(runtime / "hang")
        _, queued = await _submit(path, "cancelled")
        assert await _receive(*await _connect(path)) == {"error": "busy"}
        queued.close()
        await queued.wait_closed()
        async with asyncio.timeout(2):
            while True:
                reader, waiting = await _connect(path)
                waiting.write(_line(_request("next")))
                try:
                    message = await asyncio.wait_for(reader.readline(), .05)
                except TimeoutError:
                    break
                except ConnectionResetError:
                    message = b""
                assert not message or json.loads(message) == {"error": "busy"}
                waiting.close()
                await asyncio.sleep(.01)
        assert not await asyncio.to_thread((runtime / "next").exists)
        active.close()
        await active.wait_closed()
        assert (await _receive(reader, waiting))["status"] == "passed"
        _assert_reaped(pid, cwd)
        assert not await asyncio.to_thread((runtime / "cancelled").exists)


async def test_shutdown_cancels_current_worker_and_drains_queue(runtime):
    async with _serving(runtime) as path:
        _, active = await _submit(path, "hang")
        child = await _marker(runtime / "hang")
        _, queued = await _submit(path, "cancelled")
    active.close()
    queued.close()
    _assert_reaped(*child)
    assert not await asyncio.to_thread((runtime / "cancelled").exists)
