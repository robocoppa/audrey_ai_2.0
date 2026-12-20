"""The syntax check parses complete sources and never executes a Project."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from audrey import agent_code_syntax as syntax


async def test_syntax_reads_whole_files_and_reports_sorted_unicode_positions():
    source = "# first\r\n'🌿'; name = \"\"\"private value"
    files = {
        "z.py": source,
        "pkg/valid.py": "raise RuntimeError('must not run')\n" + 'note = """' + "x" * 18000 + '"""',
        "a.py": "def run(",
        "invalid.pyi": "if broken:",
    }
    assert await syntax.python_syntax_issues(files) == [
        {"path": "a.py", "line": 1, "offset": 7, "problem": "Unclosed bracket, brace or parenthesis"},
        {"path": "z.py", "line": 2, "offset": source.index('"""'), "problem": "Unterminated triple-quoted string"},
    ]
    assert await syntax.python_syntax_issues({"module.py": "import nonexistent_project_module"}) == []


async def test_syntax_uses_private_stdin_and_fixed_diagnostics(monkeypatch, caplog, capfd):
    path = "private_path.py"
    source = "if 'PRIVATE_MARKER':\n"
    spawn = AsyncMock(wraps=asyncio.create_subprocess_exec)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    issues = await syntax.python_syntax_issues({path: source})
    assert issues == [{"path": path, "line": 1, "offset": len(source) - 1, "problem": "Expected an indented block"}]
    assert spawn.call_args.kwargs["env"] == {}
    assert spawn.call_args.kwargs["stderr"] == asyncio.subprocess.DEVNULL
    exposed = repr((spawn.call_args, caplog.text, capfd.readouterr()))
    assert path not in exposed and "PRIVATE_MARKER" not in exposed


async def test_syntax_skips_non_python_and_distinguishes_unavailable_from_clean(monkeypatch):
    spawn = AsyncMock(side_effect=OSError("unavailable"))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    assert await syntax.python_syntax_issues({"demo.js": "(", "stub.pyi": "(", "notes.txt": "("}) == []
    assert await syntax.python_syntax_issues({"too_big.py": "x" * 65537}) is None
    spawn.assert_not_called()
    assert await syntax.python_syntax_issues({"module.py": "pass"}) is None


@pytest.mark.parametrize("status,output", [(1, b"[null]"), (0, b"[]"), (0, b'[[1,0,"raw source"]]')])
async def test_syntax_rejects_incomplete_or_unrecognized_results(monkeypatch, status, output):
    worker = SimpleNamespace(returncode=status, communicate=AsyncMock(return_value=(output, None)))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=worker))
    assert await syntax.python_syntax_issues({"module.py": "pass"}) is None


@pytest.mark.parametrize("cancel", [True, False])
async def test_syntax_reaps_the_parser_on_timeout_or_cancellation(monkeypatch, cancel):
    started = asyncio.Event()

    async def hold(payload):
        assert payload == b'["pass"]'
        started.set()
        await asyncio.Event().wait()

    worker = SimpleNamespace(returncode=None, communicate=hold, kill=Mock(), wait=AsyncMock())
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=worker))
    monkeypatch.setattr(syntax, "_TIMEOUT_SECONDS", 1 if cancel else 0.01)
    task = asyncio.create_task(syntax.python_syntax_issues({"module.py": "pass"}))
    await asyncio.wait_for(started.wait(), 1)
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        assert await task is None
    worker.kill.assert_called_once()
    worker.wait.assert_awaited_once()
