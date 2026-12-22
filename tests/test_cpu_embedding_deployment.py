"""Exercise Tower's opt-in embedding service and disposable pilot without Docker."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from audrey.embedding_profile import CPU_EMBEDDING_URL

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "scripts/ops/check-cpu-embeddings-onbox.sh"
OVERLAY = "compose.cpu-embeddings.yaml"


def test_overlay_reuses_pinned_weights_without_gpu_host_ports_or_account_files():
    base = yaml.safe_load((ROOT / "compose.yaml").read_text())
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    overlay = yaml.safe_load((ROOT / OVERLAY).read_text())
    services = overlay["services"]
    assert set(services) == {"audrey", "custom-tools", "audrey-embeddings"}
    assert "audrey-embeddings" not in base["services"]
    assert overlay["networks"] == {"embedding-net": {"internal": True}}
    for name in ("audrey", "custom-tools"):
        assert "AUDREY_CPU_EMBEDDINGS" not in base["services"][name]["environment"]
        assert services[name]["environment"] == {"AUDREY_CPU_EMBEDDINGS": "true"}
        assert set(services[name]["networks"]) == {"embedding-net"}
    cpu = services["audrey-embeddings"]
    assert CPU_EMBEDDING_URL == "http://audrey-embeddings:11434"
    assert cpu["networks"] == ["embedding-net"]
    assert cpu["runtime"] == "runc" and cpu["read_only"] and cpu["pull_policy"] == "never"
    assert not {"ports", "env_file", "devices", "gpus", "deploy", "privileged", "container_name"} & cpu.keys()
    assert cpu["mem_limit"] == "10g" and cpu["cpus"] == 12
    env = cpu["environment"]
    assert env["OLLAMA_MAX_LOADED_MODELS"] == "2"
    assert env["NVIDIA_VISIBLE_DEVICES"] == "void"
    assert env["OLLAMA_NO_CLOUD"] == env["OLLAMA_NOPRUNE"] == "1"
    assert env["OLLAMA_MODELS"] == "/models"
    assert cpu["healthcheck"]["test"] == [
        "CMD", "env", "OLLAMA_HOST=127.0.0.1:11434", "ollama", "list",
    ]
    # The list call creates both manifest paths. A parent tmpfs could obscure
    # the host's weights and legacy manifests.
    assert [mount for mount in cpu["tmpfs"] if mount.startswith("/models")] == [
        "/models/manifests-v2:rw,nosuid,nodev,noexec,size=16m",
    ]
    paths = {"/models/blobs"}
    for section in ("text_embedding", "history_embedding"):
        name, tag = config[section]["model"].split(":")
        paths.add(f"/models/manifests/registry.ollama.ai/library/{name}/{tag}")
    assert {m["target"] for m in cpu["volumes"]} == paths
    for mount in cpu["volumes"]:
        assert mount["read_only"] and not mount["bind"]["create_host_path"]
        assert mount["source"] == "/mnt/user/appdata/ollama" + mount["target"]


@pytest.mark.parametrize("result", ["pass", "fail", "boot", "missing", "inspect_error", "low_memory"])
def test_pilot_is_scoped_and_propagates_errors(tmp_path, result):
    for command in ("bash", "dirname", "nproc"):
        (tmp_path / command).symlink_to(shutil.which(command))
    available = 1024 if result == "low_memory" else 48 * 1024 * 1024
    for command, body in {
        "awk": f"""
import os, sys
if sys.argv[-1] == '/proc/meminfo':
    print({available})
else:
    os.execv({shutil.which('awk')!r}, sys.argv)
""",
        "docker": """
import json, os, sys
args = sys.argv[1:]
with open(os.environ['CALLS'], 'a') as stream:
    print(json.dumps(args), file=stream)
if args[0] == 'inspect' and args[-1] == 'audrey':
    print('sha256:' + 'a' * 64)
elif args[0] == 'inspect':
    assert args[-1] == 'b' * 64
    assert '.State.Health' in args[-2] and '.Output' in args[-2] and '.State.OOMKilled' in args[-2]
    if os.environ['RESULT'] == 'inspect_error':
        sys.exit(44)
    print('Health=unhealthy, health check exited 1')
if args[0] == 'logs':
    assert args == ['logs', '--tail', '50', 'b' * 64]
    print('server config env=SECRET ERROR')
    print('Error: mkdir /models/manifests-v2: read-only file system')
if 'up' in args and os.environ['RESULT'] in ('boot', 'missing', 'inspect_error'):
    sys.exit(3)
if 'ps' in args:
    if os.environ['RESULT'] == 'missing':
        sys.exit(0)
    print('b' * 64)
if args[0] == 'run' and os.environ['RESULT'] == 'fail':
    sys.exit(1)
""",
    }.items():
        path = tmp_path / command
        path.write_text(f"#!{sys.executable}\n{body}\n")
        path.chmod(0o700)
    trace = tmp_path / "calls"
    done = subprocess.run(
        [str(PILOT)], cwd=tmp_path, timeout=10, capture_output=True, text=True,
        env={"PATH": str(tmp_path), "CALLS": str(trace), "RESULT": result},
    )
    assert done.returncode == {"pass": 0, "fail": 1, "low_memory": 2}.get(result, 3), done.stderr
    if result == "low_memory":
        assert not trace.exists()
        return
    calls = [json.loads(line) for line in trace.read_text().splitlines()]
    compose = [c for c in calls if c[0] == "compose"]
    project = compose[0][2]
    assert re.fullmatch(r"audrey-embed-check-\d+-\d+", project)
    prefix = ["compose", "--project-name", project, "-f", "compose.yaml", "-f", OVERLAY]
    assert all(c[:len(prefix)] == prefix for c in compose)
    assert compose[1][-1] == "audrey-embeddings" and "--no-deps" in compose[1]
    assert compose[-1] == [*prefix, "down", "--timeout", "5"]
    assert calls[-1] == compose[-1]
    if result == "missing":
        assert "No unique CPU trial container" in done.stderr
    if result in ("pass", "missing"):
        assert not any(c[0] == "logs" for c in calls)
    else:
        assert [*prefix, "ps", "--all", "-q", "audrey-embeddings"] in calls
        assert "read-only file system" in done.stderr
        assert "SECRET" not in done.stderr
        if result != "inspect_error":
            assert "Health=unhealthy" in done.stderr
    run = [c for c in calls if c[0] == "run"]
    if result in ("boot", "missing", "inspect_error"):
        assert not run
        return
    assert len(run) == 1 and "--rm" in run[0]
    assert run[0][run[0].index("--network") + 1] == "container:" + "b" * 64
    assert not {"--env-file", "--gpus", "--privileged"} & set(run[0])
    assert run[0][-5:] == ["sha256:" + "a" * 64, "-I", "-B", "-u", "/check.py"]
