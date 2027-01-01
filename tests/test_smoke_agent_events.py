"""The installed event probe exercises canonical sources and detects regressions."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location("agent_events_smoke", Path(__file__).parent / "smoke" / "smoke_agent_events.py")
smoke = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(smoke)


@pytest.fixture
def confined(tmp_path, monkeypatch):
    temporary = tempfile.TemporaryDirectory
    monkeypatch.setattr(smoke.tempfile, "TemporaryDirectory", lambda **kwargs: temporary(dir=tmp_path, **kwargs))
    return tmp_path


async def test_installed_event_smoke_uses_real_canonical_storage_without_external_http_and_cleans_fixtures(confined, monkeypatch):
    import httpx

    async def forbidden(*_args, **_kwargs):
        pytest.fail("The isolated Agent event smoke attempted external HTTP.")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", forbidden)
    checks = await smoke.run(smoke.load_runtime(), 10)
    assert checks == [name for name, _ in smoke.CASES] + ["isolated_fixture_cleanup"]
    assert list(confined.iterdir()) == []


async def test_probe_detects_missing_model_observations(confined, monkeypatch):
    runtime = smoke.load_runtime()
    original_start = runtime.AgentsRepository.start_event
    original_finish = runtime.AgentsRepository.finish_event

    async def without_models(repository, **kwargs):
        return 0 if kwargs["kind"] == "model" else await original_start(repository, **kwargs)

    async def finish(repository, **kwargs):
        if kwargs["seq"]:
            await original_finish(repository, **kwargs)

    monkeypatch.setattr(runtime.AgentsRepository, "start_event", without_models)
    monkeypatch.setattr(runtime.AgentsRepository, "finish_event", finish)
    monkeypatch.setattr(smoke, "CASES", (("model_events", smoke.real_execution_events_and_metadata_only),))
    with pytest.raises(smoke.SmokeFailureError, match="Model calls were missing"):
        await smoke.run(runtime, 10)
    assert list(confined.iterdir()) == []


@pytest.fixture
def basket_worker(confined, monkeypatch):
    from test_agent_test_receipts import _receipt

    from audrey import agent_test_worker

    async def worker(request, check_current):
        check_current()
        job = json.loads(request)
        source = job["files"]["test_basket.py"]
        assert job["preset"] == "python-unittest" and source.count("def test_") == 3
        expected = "[2, 3]" if job["revision"] == 1 else "[2, 3, 5]"
        assert f"self.items = {expected}" in source
        failed = job["revision"] == 1 or not settings["passes"]
        result = _receipt(revision=job["revision"], tests_run=3, skipped=0, failures=2 if failed else 0,
                          exit_code=int(failed), status="failed" if failed else "passed")
        return json.dumps(result).encode() + b"\n"

    path = confined / "test.sock"
    settings = {"passes": True}
    monkeypatch.setattr(agent_test_worker, "SOCKET", str(path))
    monkeypatch.setattr(agent_test_worker, "_exchange", worker)
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(path))
        yield settings
    assert list(confined.iterdir()) == [path]


@pytest.mark.parametrize("option,checks", [
    ("--repair-restart", ["interrupted_after_saved_repair", "resumed_after_retest_3_passed"]),
    ("--repair-handoff", ["waiting_agent_between_repair_and_review"]),
])
@pytest.mark.parametrize("passes", [True, False])
def test_installed_repair_checks_require_a_passing_retest(basket_worker, capsys, option, checks, passes):
    basket_worker["passes"] = passes
    code = smoke.main(["--json", option])
    output = json.loads(capsys.readouterr().out)
    assert code == (0 if passes else 1), output
    if passes:
        assert output["checks"] == [*checks, "isolated_fixture_cleanup"]
    else:
        assert "passing result" in output["message"]


def test_repair_handoff_detects_a_worker_that_keeps_the_turn(basket_worker, monkeypatch, capsys):
    monkeypatch.setattr(smoke.load_runtime().AgentsRepository, "_yield_at_checkpoint", lambda *_args, **_kwargs: None)
    assert smoke.main(["--json", "--repair-handoff"]) == 1
    assert "did not yield" in json.loads(capsys.readouterr().out)["message"]


def _check_board_review(confined, monkeypatch, capsys, *, option, answer, passed, check):
    import httpx

    from audrey import agent_test_worker

    async def forbidden(*_args, **_kwargs):
        pytest.fail("The isolated review attempted external HTTP.")

    async def worker(request, check_current):
        check_current()
        result = await answer(json.loads(request))
        return json.dumps(result).encode() + b"\n"

    path = confined / "test.sock"
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", forbidden)
    monkeypatch.setattr(agent_test_worker, "SOCKET", str(path))
    monkeypatch.setattr(agent_test_worker, "_exchange", worker)
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(path))
        code = smoke.main([option, "--json"])
    output = json.loads(capsys.readouterr().out)
    assert code == (0 if passed else 1), output
    assert output["checks"] == ([check, "isolated_fixture_cleanup"] if passed else [])
    assert list(confined.iterdir()) == [path]


@pytest.mark.parametrize("reports_defect", [True, False])
def test_review_diagnosis_requires_a_real_failure_after_setup_recovery(
    confined, monkeypatch, capsys, reports_defect,
):
    from test_agent_review_binding_recovery import _answer_job
    from test_agent_test_receipts import _receipt

    async def answer(job):
        result = await _answer_job(job)
        if result["failures"] and not reports_defect:
            return _receipt(revision=job["revision"], preset=job["preset"], tests_run=3, skipped=0)
        return result

    _check_board_review(confined, monkeypatch, capsys, option="--review-diagnosis", answer=answer,
                        passed=reports_defect, check="review_setup_then_product_repair_and_zip")


@pytest.mark.parametrize("outcome", ["success", "setup_failed", "missed_defect", "wrong_id"])
def test_review_scenarios_require_setup_and_the_planned_failure_before_repair(
    confined, monkeypatch, capsys, outcome,
):
    from test_agent_test_receipts import _failed, _issue, _receipt

    phases = []

    async def answer(job):
        revision = job["revision"]
        assert (".pop(pos)" in job["files"]["board/cells.py"]) == (revision == 1)
        source = job["files"][smoke._TEST]
        if source == smoke._BUILDER:
            return _receipt(revision=revision, preset=job["preset"], tests_run=1, skipped=0)
        assert job["preset"] == "python-acceptance"
        assert source.count("self.assertTrue(board.contains(pos))") >= 2
        assert all(f"def test_{name}(self)" in source for name in smoke._PLAN)
        setup_only = "board.read(pos)" not in source
        assert ("board.remove(pos)" not in source) == setup_only
        phases.append((revision, "setup" if setup_only else "full"))
        if revision == 2:
            assert phases == [(1, "setup"), (1, "full"), (2, "full")]
        failure = (setup_only and outcome == "setup_failed") or (
            not setup_only and revision == 1 and outcome != "missed_defect"
        )
        result = _receipt(revision=revision, preset=job["preset"], tests_run=2, skipped=0)
        if failure:
            name = "remove_value" if outcome == "wrong_id" else "read_value"
            first = source.partition("def test_remove_value(")[0]
            line = max(index for index, row in enumerate(first.splitlines(), 1)
                       if "self.assertTrue(board.contains(pos))" in row)
            result.update(_failed(issues=[_issue(test_id=f"test_acceptance.py::IndependentChecks.test_{name}",
                                                path=smoke._TEST, line=line)]))
        return result

    _check_board_review(confined, monkeypatch, capsys, option="--review-scenarios", answer=answer,
                        passed=outcome == "success", check="review_scenarios_then_product_repair_and_zip")


@pytest.mark.parametrize("option", ["--repair-restart", "--repair-handoff", "--review-diagnosis", "--review-scenarios"])
def test_repair_checks_require_a_test_worker_socket(confined, monkeypatch, capsys, option):
    from audrey import agent_test_worker

    monkeypatch.setattr(agent_test_worker, "SOCKET", str(confined / "missing"))
    assert smoke.main(["--json", option]) == 2
    assert "audrey-code-worker" in json.loads(capsys.readouterr().out)["message"]
    assert list(confined.iterdir()) == []


def test_repair_modes_are_mutually_exclusive():
    with pytest.raises(SystemExit) as error:
        smoke.main(["--repair-restart", "--repair-handoff"])
    assert error.value.code == 2


async def test_probe_detects_cancelled_calls_still_shown_running(confined, monkeypatch):
    runtime = smoke.load_runtime()
    monkeypatch.setattr(runtime.AgentsRepository, "_interrupt_events", lambda *_args: None)
    monkeypatch.setattr(smoke, "CASES", (("interruption", smoke.cancel_fences_late_outcomes),))
    with pytest.raises(smoke.SmokeFailureError, match="left running"):
        await smoke.run(runtime, 10)
    assert list(confined.iterdir()) == []


async def test_case_timeout_removes_disposable_storage(confined, monkeypatch):
    async def hang(_scenario):
        await asyncio.Event().wait()

    monkeypatch.setattr(smoke, "CASES", (("timeout", hang),))
    with pytest.raises(smoke.SmokeFailureError, match="deadline exceeded"):
        await smoke.run(smoke.load_runtime(), 0.02)
    assert list(confined.iterdir()) == []


@pytest.mark.parametrize("blocking_thread", [False, True])
def test_cli_watchdog_stops_lock_deadlocks_and_cleans_parent_owned_fixtures(tmp_path, blocking_thread):
    command = textwrap.dedent("""\
        import asyncio
        import importlib.util
        import multiprocessing
        import sys
        import tempfile
        import threading
        import time
        from pathlib import Path

        spec = importlib.util.spec_from_file_location("isolated_event_smoke", sys.argv[1])
        smoke = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(smoke)
        root, mode = Path(sys.argv[2]), sys.argv[3]
        temporary = tempfile.TemporaryDirectory
        smoke.tempfile.TemporaryDirectory = lambda **kwargs: temporary(dir=root, **kwargs)
        runtime = smoke.load_runtime()
        smoke.load_runtime = lambda: runtime

        async def deadlock(scenario):
            def block():
                (root / "entered").write_text(str(scenario.root))
                (scenario.root / "unfinished-output.bin").write_bytes(b"fixture")
                lock = threading.Lock()
                lock.acquire()
                lock.acquire()
            if mode == "thread":
                await asyncio.to_thread(block)
            else:
                block()

        smoke.CASES = (("locked_case", deadlock),)
        started = time.monotonic()
        code = smoke.main(["--json", "--timeout-seconds", "1"])
        assert time.monotonic() - started < 4
        assert not multiprocessing.active_children()
        sys.exit(code)
    """)
    process = subprocess.Popen(
        [sys.executable, "-c", command, str(_SPEC.origin), str(tmp_path),
         "thread" if blocking_thread else "event_loop"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=12)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        pytest.fail("The CLI watchdog did not stop its isolated deadlocked case.")
    assert process.returncode == 1, stderr
    result = json.loads(stdout)
    assert result == {"exit_code": 1, "checks": [], "message": "locked_case deadline exceeded."}
    entered = tmp_path / "entered"
    assert entered.is_file(), "The case never reached the synchronous lock wait."
    assert not Path(entered.read_text()).parent.exists()
    assert str(tmp_path) not in stdout
    entered.unlink()
    assert list(tmp_path.iterdir()) == []


def test_cli_child_crashes_are_sanitized_and_disposable_data_is_removed(confined, monkeypatch, capsys):
    async def crash(_scenario):
        raise RuntimeError("private filename or credential value")

    monkeypatch.setattr(smoke, "CASES", (("crash", crash),))
    assert smoke.main(["--json"]) == 3
    output = capsys.readouterr().out
    assert json.loads(output) == {"exit_code": 3, "checks": [], "message": "Agent event smoke harness crashed."}
    assert "private filename" not in output and "credential value" not in output
    assert list(confined.iterdir()) == []


def test_older_backend_is_rejected_before_creating_fixture_data(monkeypatch):
    from audrey.routes.app.agents import AgentEventsResponse

    monkeypatch.setattr(AgentEventsResponse, "model_fields", {name: value for name, value in AgentEventsResponse.model_fields.items() if name != "items"})
    with pytest.raises(smoke.SmokeSetupError, match="rebuild audrey"):
        smoke.load_runtime()


@pytest.mark.parametrize("value", ["0", "nan", "inf", "11"])
def test_invalid_deadline_does_not_load_runtime(monkeypatch, capsys, value):
    monkeypatch.setattr(smoke, "load_runtime", lambda: pytest.fail("Invalid options loaded the runtime."))
    assert smoke.main(["--json", "--timeout-seconds", value]) == 2
    assert json.loads(capsys.readouterr().out)["checks"] == []


@pytest.mark.parametrize("error,code", [
    (smoke.SmokeSetupError("Installed support is missing."), 2),
    (smoke.SmokeFailureError("A fixed contract failed."), 1),
    (RuntimeError("private filename or credential value"), 3),
    (KeyboardInterrupt(), 130),
])
def test_terminal_errors_are_sanitized_and_keep_exit_meanings(monkeypatch, capsys, error, code):
    def fail():
        raise error

    monkeypatch.setattr(smoke, "load_runtime", fail)
    assert smoke.main(["--json"]) == code
    output = capsys.readouterr().out
    assert json.loads(output)["exit_code"] == code and "private filename" not in output and "credential value" not in output
