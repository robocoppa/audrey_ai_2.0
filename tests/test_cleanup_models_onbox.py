"""Exercise the Tower cleanup script against a disposable inventory, without Docker."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/ops/cleanup-models-onbox.sh"
REQUIRED = {
    "muse-glimmer-1.5:latest", "mistral-5-nano:latest",
    "qwen3.8:latest", "qwen4:latest", "qwen3.5:4b", "qwen3-vl:32b",
    "qwen3-embedding:4b", "nomic-embed-text:latest",
    "kimi-k3.1-pro:cloud", "glm-5.4:cloud", "deepseek-v4.1-flash:1214-cloud",
}


@pytest.fixture
def tower(tmp_path):
    # Run the actual config check in the test interpreter. Treat all model IDs
    # as identical so removing by digest instead of exact tag cannot succeed.
    docker = tmp_path / "docker"
    docker.write_text(f"#!{sys.executable}\n" + """
import os, sys
from pathlib import Path

tags = Path(__file__).parent / "tags"
args = sys.argv[1:]
if args == ["exec", "ollama", "ollama", "list"]:
    print("NAME ID SIZE MODIFIED")
    for tag in tags.read_text().splitlines():
        print(tag, "22130167c4c2 17 GB now")
elif args[:5] == ["exec", "-i", "audrey", "/opt/venv/bin/python", "-"]:
    os.execv(sys.executable, [sys.executable, *args[4:]])
elif args[:4] == ["exec", "ollama", "ollama", "rm"] and len(args) == 5:
    names = tags.read_text().splitlines()
    names.remove(args[4])
    tags.write_text("\\n".join(names))
else:
    sys.exit("unexpected docker call")
""")
    docker.chmod(0o700)
    # Never fall through to a host Docker executable, even on a noexec tmpfs.
    for utility in ("bash", "awk", "grep"):
        (tmp_path / utility).symlink_to(shutil.which(utility))
    inventory = tmp_path / "tags"
    config = tmp_path / "config.yaml"
    config.write_bytes((ROOT / "config.yaml").read_bytes())

    def run(*args):
        return subprocess.run(
            ["bash", str(SCRIPT), *args], capture_output=True, text=True, cwd=ROOT,
            env={**os.environ, "PATH": str(tmp_path), "AUDREY_CONFIG": str(config)},
        )

    return run, inventory, config


def test_cleanup_preview_apply_and_repeat(tower):
    run, inventory, config = tower
    retired = set(yaml.safe_load(config.read_text())["native_models"]["excluded_tags"])
    hidden = {"muse-spark-open:cloud", "nemotron-3-super:cloud"}  # Outside this cleanup.
    retired -= hidden
    keep = REQUIRED | hidden | {"ergo:cloud", "custom:latest", "qwen3.8:32k-custom"}
    inventory.write_text("\n".join(sorted(keep | retired)))
    preview = run()
    assert preview.returncode == 0, preview.stderr
    assert "Preview only" in preview.stdout
    assert set(inventory.read_text().splitlines()) == keep | retired
    applied = run("--apply")
    assert applied.returncode == 0, applied.stderr
    assert set(inventory.read_text().splitlines()) == keep
    repeated = run("--apply")
    assert repeated.returncode == 0 and "No matching tags" in repeated.stdout


@pytest.mark.parametrize("failure", [
    "missing_mainline", "missing_muse", "missing_mistral", "old_config", "in_use", "invalid_argument",
])
def test_cleanup_fails_before_first_removal(tower, failure):
    run, inventory, config = tower
    tags = REQUIRED | {"glm-5.3:cloud", "kimi-k3:cloud", "muse-glimmer:latest"}
    if failure == "missing_mainline":
        tags.remove("qwen3.8:latest")
    if failure == "missing_muse":
        tags.remove("muse-glimmer-1.5:latest")
    if failure == "missing_mistral":
        tags.remove("mistral-5-nano:latest")
    data = yaml.safe_load(config.read_text())
    if failure == "old_config":
        data["native_models"].pop("excluded_tags")
    if failure == "in_use":
        data["passthrough"]["allowed_models"].append("kimi-k3:cloud")
    config.write_text(yaml.safe_dump(data))
    inventory.write_text("\n".join(sorted(tags)))
    result = run("--all" if failure == "invalid_argument" else "--apply")
    assert result.returncode != 0
    assert set(inventory.read_text().splitlines()) == tags
