"""Exercise the Tower launcher without Docker, Ollama, or Telegram access."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_RUNNER = _ROOT / "evals" / "eval-onbox.sh"
_QUALITY_PRESET = "cloud-refresh-quality"
_CODING_PRESETS = ("qwen4-code", "nemotron35-code", "flint11-code")
_DETACHED_PRESETS = ("qwen4-performance", "mistral5-nano", "nemotron35", *_CODING_PRESETS,
                     "cloud-refresh-performance", _QUALITY_PRESET)

_FAKE_DOCKER = """
import json
import os
import sys
import time
from pathlib import Path

args = sys.argv[1:]
root = Path(os.environ["TEST_RUNNER_ROOT"])
with (root / "docker.jsonl").open("a") as stream:
    stream.write(json.dumps(args) + "\\n")

if args[0] == "exec":
    print("2026-12-06-143012")
elif args[0] == "inspect" and ".State.Status" in " ".join(args):
    print("running")
elif args[0] == "run" and "collect" in args:
    if "--check" in args:
        print(">> inventory OK")
    else:
        print("ae01bbc")
elif args[0] == "wait":
    (root / "waiting").touch()
    deadline = time.monotonic() + 10
    while not (root / "release").exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    print("0" if (root / "release").exists() else "3")
elif args[0] == "stop":
    (root / "release").touch()
elif args[0] == "run" and "score" in args:
    mount = next(args[i + 1] for i, arg in enumerate(args) if arg == "-v" and args[i + 1].endswith(":/out"))
    report_dir = Path(mount.removesuffix(":/out"))
    quality = args[args.index("--compare") + 1].endswith("-onbox-review.md")
    for flag, content in {
        "--answers": "# Fixture answers\\n" + ("## Anonymous response key\\n" if quality else ""),
        "--results": "[]\\n",
        "--compare": "# Fixture anonymous review\\n" if quality else "# Fixture performance comparison\\n",
    }.items():
        (report_dir / Path(args[args.index(flag) + 1]).name).write_text(content)
    if "nemotron35" in str(report_dir):
        print("Warm-up failures: 1/6 models excluded from scores")
    if "flint11-code" in str(report_dir):
        print("Warm-up failures: 1/3 models excluded from scores")
    if "qwen4-code" in str(report_dir) and os.environ.get("TEST_WARMUP_FAILURE"):
        print("Warm-up failures: 1/1 models excluded from scores")
        sys.exit(1)
    print("1/2 cases passed all applicable checks")
    sys.exit(1)
elif args[0] == "logs":
    print("Fixture collector log")
"""

_FAKE_CURL = """
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
url = next(arg for arg in args if arg.startswith("https://"))
row = {"method": url.rsplit("/", 1)[-1]}
for arg in args:
    if arg.startswith("text="):
        row["message"] = arg.removeprefix("text=")
    elif arg.startswith("document=@"):
        source, _, upload_name = arg.removeprefix("document=@").partition(";filename=")
        document = Path(source)
        row["source"] = document.name
        row["document"] = upload_name or document.name
        row["content"] = document.read_text()
with (Path(os.environ["TEST_RUNNER_ROOT"]) / "telegram.jsonl").open("a") as stream:
    stream.write(json.dumps(row) + "\\n")
"""


@pytest.fixture
def runner_env(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in {"docker": _FAKE_DOCKER, "curl": _FAKE_CURL}.items():
        path = bin_dir / name
        path.write_text(f"#!{sys.executable}\n{body}")
        path.chmod(0o700)
    watchdog = tmp_path / "watchdog.env"
    watchdog.write_text("WATCHDOG_TOKEN=fake-token\nWATCHDOG_CHAT_ID=fake-chat\n")
    env = {
        "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
        "APPDATA": str(tmp_path),
        "SCRIPT_DIR": str(_ROOT / "evals"),
        "WATCHDOG_ENV": str(watchdog),
        "TEST_RUNNER_ROOT": str(tmp_path),
    }
    return tmp_path, env


def _calls(path: Path) -> list:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _wait_for_file(path: Path) -> None:
    deadline = time.monotonic() + 8
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert path.exists(), f"launcher did not reach {path.name}"


@pytest.mark.parametrize("preset", [*_DETACHED_PRESETS, "cloud-bakeoff"])
def test_preflight_foreground_skips_scoring_and_notifications(runner_env, preset):
    root, env = runner_env
    result = subprocess.run(
        ["bash", str(_RUNNER), f"--{preset}", "--check"],
        env=env, capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 0, result.stderr
    assert "inventory OK" in result.stdout
    assert "running detached" not in result.stdout
    [check] = [call for call in _calls(root / "docker.jsonl") if call[0] == "run"]
    assert "--rm" in check and "-d" not in check
    assert "--read-only" in check and "--env-file" not in check
    assert "collect" in check and "score" not in check and "--check" in check
    if preset in _DETACHED_PRESETS:
        assert check[check.index("--preset") + 1] == preset
    else:
        assert "--preset" not in check
    assert not _calls(root / "telegram.jsonl")


@pytest.mark.parametrize("preset", _DETACHED_PRESETS)
def test_detached_benchmark_scores_offline_and_sends_report_before_answers(runner_env, preset):
    root, env = runner_env
    quality = preset == _QUALITY_PRESET
    report_label = "review" if quality else "comparison"
    result = subprocess.run(
        ["bash", str(_RUNNER), f"--{preset}", "--repeat", "2"],
        env=env, capture_output=True, text=True, timeout=5,
    )
    try:
        assert result.returncode == 0, result.stderr
        assert "Safe to close this session." in result.stdout
        if preset == "mistral5-nano":
            assert "Mistral 5 Nano benchmark running detached." in result.stdout
        if preset == "nemotron35":
            assert "Nemotron 3.5 benchmark running detached." in result.stdout
        if preset == "nemotron35-code":
            assert "Nemotron 3.5 advanced Python benchmark running detached." in result.stdout
        if preset == "flint11-code":
            assert "Flint 1.1 local Python benchmark running detached." in result.stdout
        if preset == "qwen4-code":
            assert "Qwen 4 local Python benchmark running detached." in result.stdout
        launch_log = Path(next(
            line.removeprefix(">> log: ") for line in result.stdout.splitlines()
            if line.startswith(">> log: ")
        ))
        assert preset in launch_log.name
        _wait_for_file(root / "waiting")
        assert not any("score" in call for call in _calls(root / "docker.jsonl"))
        [started] = _calls(root / "telegram.jsonl")
        assert f"{preset} started" in started["message"]
    finally:
        (root / "release").touch()

    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        if _calls(root / "telegram.jsonl") and f">> {report_label}:" in launch_log.read_text():
            break
        time.sleep(0.01)
    assert f">> {report_label}:" in launch_log.read_text(), launch_log.read_text()
    operations = _calls(root / "docker.jsonl")
    [collect, score] = [call for call in operations if call[0] == "run"]
    assert collect[collect.index("--network") + 1] == "ollama-net"
    assert collect[collect.index("--preset") + 1] == preset
    assert collect[collect.index("--repeat") + 1] == "2"
    assert score[score.index("--network") + 1] == "none"
    assert any(mount.endswith(":/raw:ro") for mount in score)
    assert all("--env-file" not in command for command in (collect, score))
    assert sum(call[0] == "exec" and "date" in call for call in operations) == 1
    sends = _calls(root / "telegram.jsonl")
    finished = next(row for row in sends if "finished" in row.get("message", ""))
    assert "finished (exit 1)" in finished["message"]
    assert "1/2 cases passed" in finished["message"]
    report, answers = (row for row in sends if row["method"] == "sendDocument")
    assert report["document"] == report["source"] and answers["document"] == answers["source"]
    assert report["document"].endswith("-onbox-review.md" if quality else "-onbox-compare.md")
    assert answers["document"].endswith("-onbox-answers.md")
    if quality:
        assert "automated checks flagged answers" in finished["message"]
        assert "Read the anonymous review before opening the model key" in finished["message"]
        assert report["document"] in finished["message"]
        assert report["content"] == "# Fixture anonymous review\n"
        assert "Anonymous response key" in answers["content"]
    elif preset.startswith("nemotron35") or preset == "flint11-code":
        assert report["document"] in finished["message"]
        assert "incomplete comparison" in finished["message"]
        count = 3 if preset == "flint11-code" else 6
        assert f"1/{count} models excluded from scores" in finished["message"]
        assert report["content"] == "# Fixture performance comparison\n"
    elif preset == "qwen4-code":
        assert report["document"] in finished["message"]
        assert "incomplete comparison" not in finished["message"]
        assert report["content"] == "# Fixture performance comparison\n"
    else:
        assert answers["document"] in finished["message"]
        assert report["content"] == "# Fixture performance comparison\n"
    assert "fake-token" not in launch_log.read_text()


def test_qwen4_code_failed_warmup_reports_no_measured_cases(runner_env):
    root, env = runner_env
    (root / "release").touch()
    result = subprocess.run(
        ["bash", str(_RUNNER), "--qwen4-code"],
        env={**env, "FOREGROUND": "1", "TEST_WARMUP_FAILURE": "1"}, capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 1
    started, finished, report, answers = _calls(root / "telegram.jsonl")
    assert "qwen4-code started" in started["message"]
    assert "incomplete comparison" in finished["message"]
    assert "1/1 models excluded from scores" in finished["message"]
    assert "No measured cases" in finished["message"]
    assert report["document"] in finished["message"]
    assert answers["document"].endswith("-qwen4-code-onbox-answers.md")


@pytest.mark.parametrize("preset", _CODING_PRESETS)
def test_coding_rescore_uses_only_saved_capture_and_sends_new_reports(runner_env, preset):
    root, env = runner_env
    stamp = "2026-12-24-195601"
    original = root / "testing-out" / f"{stamp}-{preset}"
    raw = original / "raw"
    raw.mkdir(parents=True)
    (raw / "responses.jsonl").write_text("fixture\n")
    result = subprocess.run(
        ["bash", str(_RUNNER), f"--{preset}", "--rescore", stamp],
        env=env, capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 0 and "no model calls" in result.stdout and "detached" in result.stdout
    log = Path(result.stdout.split(">> log: ")[1].strip())
    deadline = time.monotonic() + 8
    while ">> comparison:" not in log.read_text() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ">> comparison:" in log.read_text(), log.read_text()
    operations = _calls(root / "docker.jsonl")
    assert not any(call[0] in {"inspect", "wait", "rm", "stop"} or "collect" in call for call in operations)
    [score] = [call for call in operations if call[0] == "run"]
    assert "score" in score and score[score.index("--network") + 1] == "none"
    assert f"{raw}:/raw:ro" in score and "--env-file" not in score and "--read-only" in score
    assert list(original.iterdir()) == [raw]
    assert (raw / "responses.jsonl").read_text() == "fixture\n"
    started, finished, compare, answers = _calls(root / "telegram.jsonl")
    assert f"rescore-{stamp} started" in started["message"]
    assert "finished (exit 1)" in finished["message"]
    assert compare["document"] in finished["message"]
    for report, kind in ((compare, "compare"), (answers, "answers")):
        assert report["source"] == f"2026-12-06-143012-{preset}-rescore-{stamp}-onbox-{kind}.md"
        assert report["document"] == f"2026-12-06-143012-{preset}-rescore-{kind}.md"
    assert compare["content"] == "# Fixture performance comparison\n"
    assert answers["content"] == "# Fixture answers\n"


@pytest.mark.parametrize("args", [[], ["../../other"], ["2026-01-01-100000"], ["2026-01-01-100000", "--check"]])
def test_invalid_or_missing_rescore_never_runs_collection(runner_env, args):
    root, env = runner_env
    result = subprocess.run(
        ["bash", str(_RUNNER), "--nemotron35-code", "--rescore", *args],
        env=env, capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 2
    assert not any(call[0] == "run" for call in _calls(root / "docker.jsonl"))


@pytest.mark.parametrize("preset", _DETACHED_PRESETS)
def test_interrupt_stops_only_the_collector_and_reports_exit_130(runner_env, preset):
    root, env = runner_env
    with subprocess.Popen(
        ["bash", str(_RUNNER), f"--{preset}"],
        env={**env, "FOREGROUND": "1"}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as process:
        try:
            _wait_for_file(root / "waiting")
            process.send_signal(signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=5)
        finally:
            (root / "release").touch()
            if process.poll() is None:
                process.kill()
    assert process.returncode == 130, (stdout, stderr)
    operations = _calls(root / "docker.jsonl")
    assert [call for call in operations if call[0] == "stop"] == [["stop", "-t", "3", "ae01bbc"]]
    assert not any("score" in call for call in operations)
    started, interrupted = _calls(root / "telegram.jsonl")
    assert "started" in started["message"]
    assert "interrupted (exit 130)" in interrupted["message"]
