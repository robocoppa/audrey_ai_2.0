"""Code snapshots preserve source text in bounded, portable archives."""
from __future__ import annotations

import hashlib
import io
import json
import stat
import zipfile

import pytest
from pydantic import ValidationError

from audrey.agent_code_snapshots import (
    MAX_CODE_SNAPSHOT_FILE_BYTES,
    MAX_CODE_SNAPSHOT_FILES,
    CodeSnapshotRequest,
    read_code_snapshot,
    render_code_snapshot,
    requested_workspace_zip,
)


def _request(*members: tuple[str, str], filename: str = "library.zip") -> CodeSnapshotRequest:
    return CodeSnapshotRequest(format="zip", filename=filename,
                               files=[{"path": path, "content": content} for path, content in members])


@pytest.mark.parametrize("objective,answers,expected", [
    ("Export all sources as `library-v1.2.zip`.", [], "library-v1.2.zip"),
    ('Package the workspace as "Source files.ZIP".', [], "Source files.ZIP"),
    ("Create a downloadable ZIP.", ["library.zip"], "library.zip"),
    ("Export the workspace as a ZIP without edits.", [], ""),
    ("Use create_file with format=zip and filename=source.zip.", [], "source.zip"),
    ("Zip it as library.zip.", [], "library.zip"),
    ("Inspect library.zip.", [], None),
    ("Is existing.zip the correct version?", [], None),
    ("Describe the library.", [], None),
    ("Do not create any ZIP.", [], None),
    ("Export this ZIP if tests pass.", [], None),
    ("Save only tests.py as checks.zip.", [], None),
    ("Save a ZIP excluding draft.py.", [], None),
    ("Export old.zip and new.zip.", [], None),
    ("Export as ../escape.zip.", [], None),
    ("Provide `other/folder.zip`.", [], None),
    ("Export as CON.zip.", [], None),
    ("Export a ZIP.", ["Don't create a ZIP."], None),
])
def test_workspace_zip_recovery_uses_only_a_clear_user_request(objective, answers, expected):
    assert requested_workspace_zip(objective, answers) == expected


def test_render_and_read_source_is_deterministic_and_preserves_utf8(monkeypatch):
    def no_open(*_args, **_kwargs):
        pytest.fail("Source snapshot opened a host path")

    monkeypatch.setattr("builtins.open", no_open)
    files = [("src/library/core.py", "name = 'Café'\r\n"), ("README.md", "# Library\n"),
             ("src/library/__init__.py", "")]
    request = _request(*files, filename="Library.ZIP")
    sorted_files = sorted(files)
    assert [member.path for member in request.files] == [path for path, _ in sorted_files]
    artifact = render_code_snapshot(request)
    assert artifact == render_code_snapshot(_request(*reversed(files)))
    assert artifact.mime_type == "application/zip"
    assert artifact.sha256 == hashlib.sha256(artifact.data).hexdigest()
    assert artifact.text == "README.md\nsrc/library/__init__.py\nsrc/library/core.py\n"
    with zipfile.ZipFile(io.BytesIO(artifact.data)) as archive:
        assert archive.namelist() == [path for path, _ in sorted_files]
        for info, (_, content) in zip(archive.infolist(), sorted_files, strict=True):
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert info.external_attr >> 16 == stat.S_IFREG | 0o644
            assert archive.read(info) == content.encode("utf-8")
    assert json.loads(read_code_snapshot(artifact.data)) == {
        "files": [{"path": path, "content": content} for path, content in sorted_files],
    }


@pytest.mark.parametrize("path", [
    "/main.py", "../main.py", "lib/../main.py", "./main.py", "lib//main.py", "lib\\main.py",
    "C:/main.py", "lib/main.py/", "lib./main.py", "lib/.env.json", "lib/CON.txt", "LPT1/main.py",
    "lib/é.py", "lib/main.py\x00", "project.exe", "data.bin", "archive.zip",
])
def test_nonportable_or_unsupported_member_paths_are_rejected(path):
    with pytest.raises(ValidationError):
        _request((path, "text"))


@pytest.mark.parametrize("paths", [
    ("main.py", "main.py"), ("main.py", "Main.PY"), ("Pkg/one.py", "pkg/two.py"),
    ("lib.py", "lib.py/core.py"), ("lib.py/core.py", "lib.py"),
])
def test_conflicting_file_and_directory_names_are_rejected(paths):
    with pytest.raises(ValidationError, match="duplicate or conflicting"):
        _request(*((path, "text") for path in paths))


def test_request_bounds_use_utf8_and_escaped_json_bytes():
    with pytest.raises(ValidationError, match="64 KiB"):
        _request(("data.txt", "é" * (MAX_CODE_SNAPSHOT_FILE_BYTES // 2 + 1)))
    with pytest.raises(ValidationError, match="total input limit"):
        _request(*((f"file{i}.txt", "\n" * MAX_CODE_SNAPSHOT_FILE_BYTES) for i in range(3)))
    with pytest.raises(ValidationError):
        _request(*((f"file{i}.py", "") for i in range(MAX_CODE_SNAPSHOT_FILES + 1)))
    with pytest.raises(ValidationError):
        _request(("data.txt", "text\x00binary"))
    with pytest.raises(ValidationError):
        _request(("data.txt", "text"), filename="../project.zip")
    with pytest.raises(ValidationError):
        _request(("data.txt", "text"), filename="main.py")


def test_renderer_revalidates_unchecked_model_updates():
    request = _request(("main.py", ""))
    request.files[0].path = "../main.py"
    with pytest.raises(ValidationError):
        render_code_snapshot(request)


def _raw_archive(entries: list[tuple[str, bytes, int, int]]) -> bytes:
    target = io.BytesIO()
    with zipfile.ZipFile(target, "w") as archive:
        for path, content, mode, compression in entries:
            info = zipfile.ZipInfo(path)
            info.create_system = 3
            info.external_attr = mode << 16
            archive.writestr(info, content, compress_type=compression)
    return target.getvalue()


@pytest.mark.parametrize("entries", [
    [("../main.py", b"", stat.S_IFREG, zipfile.ZIP_STORED)],
    [("source.py", b"target.py", stat.S_IFLNK, zipfile.ZIP_STORED)],
    [("main.py", b"text", stat.S_IFREG, zipfile.ZIP_DEFLATED)],
    [("main.py", b"x" * (MAX_CODE_SNAPSHOT_FILE_BYTES + 1), stat.S_IFREG, zipfile.ZIP_STORED)],
    [(f"file{i}.py", b"", stat.S_IFREG, zipfile.ZIP_STORED) for i in range(MAX_CODE_SNAPSHOT_FILES + 1)],
])
def test_reader_validates_member_table_before_reading_content(entries, monkeypatch):
    data = _raw_archive(entries)

    def no_read(*_args, **_kwargs):
        pytest.fail("An invalid archive member was opened")

    monkeypatch.setattr(zipfile.ZipFile, "open", no_read)
    with pytest.raises(ValueError):
        read_code_snapshot(data)


def test_reader_rejects_invalid_utf8_and_malformed_archives():
    with pytest.raises(ValueError):
        read_code_snapshot(_raw_archive([("main.py", b"\xff", stat.S_IFREG, zipfile.ZIP_STORED)]))
    with pytest.raises(ValueError):
        read_code_snapshot(b"not a zip file")
