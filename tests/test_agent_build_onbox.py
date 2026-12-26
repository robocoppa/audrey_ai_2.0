"""Compare temporary trees using the actual on-box script and a local Docker stand-in."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/ops/check-agent-build-onbox.sh"


@pytest.fixture
def tower(tmp_path):
    checkout = tmp_path / "checkout" / "src" / "audrey"
    script = tmp_path / "checkout" / "scripts" / "ops" / SCRIPT.name
    script.parent.mkdir(parents=True)
    shutil.copy(SCRIPT, script)
    for name in ("agent_executor.py", "agent_new.py", "app_state/agents.py",
                 "app_state/agent_actions.py", "tools/agent_new.py", "routes/app/agents.py"):
        file = checkout / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("secret checkout source")
    installed = shutil.copytree(checkout, tmp_path / "audrey")
    (installed / "__init__.py").write_text("raise RuntimeError('must never import')")
    (installed / "other.py").write_text("unrelated")
    docker = tmp_path / "docker"
    docker.write_text(f"#!{sys.executable}\n" + """
import os, sys
assert sys.argv[1:6] == ["exec", "-i", "audrey", "/opt/venv/bin/python", "-B"]
os.chdir(os.path.dirname(sys.argv[0]))
os.execv(sys.executable, [sys.executable, *sys.argv[5:]])
""")
    docker.chmod(0o700)
    for utility in ("bash", "dirname", "sha256sum"):
        (tmp_path / utility).symlink_to(shutil.which(utility))

    def check():
        return subprocess.run([script], cwd=tmp_path, capture_output=True, text=True,
                              env={"PATH": str(tmp_path)}, timeout=10)

    return installed, check


def test_agent_build_matches_without_loading_audrey(tower):
    installed, check = tower
    result = check()
    assert result.returncode == 0 and "PASS 6 Agent files" in result.stdout
    assert not (installed / "__pycache__").exists()


def test_agent_build_lists_only_differences(tower):
    installed, check = tower
    (installed / "app_state/agent_actions.py").write_text("secret installed source")
    (installed / "routes/app/agents.py").write_text("stale route")
    (installed / "tools/agent_new.py").unlink()
    (installed / "agent_obsolete.py").touch()
    result = check()
    assert result.returncode == 1 and "FAIL" in result.stderr
    assert "Changed: app_state/agent_actions.py" in result.stderr
    assert "Changed: routes/app/agents.py" in result.stderr
    assert "Missing in container: tools/agent_new.py" in result.stderr
    assert "Only in container: agent_obsolete.py" in result.stderr
    assert "secret" not in result.stdout + result.stderr
    assert "agent_executor" not in result.stderr


def test_agent_build_fails_on_docker_error(tower, tmp_path):
    _, check = tower
    (tmp_path / "docker").write_text("#!/bin/bash\nexit 1\n")
    result = check()
    assert result.returncode == 2 and "FAIL" in result.stderr
