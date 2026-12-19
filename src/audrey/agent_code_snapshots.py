"""Bounded source archives for saved Agents."""
from __future__ import annotations

import hashlib
import io
import json
import re
import stat
import zipfile
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from audrey.file_rendering import MAX_INPUT_BYTES, MAX_OUTPUT_BYTES, CreateFileRequest, RenderedFile

MAX_CODE_SNAPSHOT_FILES = 32
MAX_CODE_SNAPSHOT_FILE_BYTES = 64 * 1024
_MAX_PATH_CHARS = 200
_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}")
_SOURCE_SUFFIXES = frozenset({".py", ".pyi", ".toml", ".md", ".txt", ".rst", ".json", ".csv",
                              ".html", ".css", ".js", ".mjs"})
_INVALID_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

# Only used when the local completion check identifies a missing full-workspace
# export. Never turn a name in a tool response, source file or report into a write.
_ZIP_NAME = re.compile(
    r"""(?P<quote>[`"']) (?P<quoted>[^\n`"']{1,176}\.zip) (?P=quote)"""
    r"""|(?:^|[\s(*:=]) (?P<plain>\w[\w.-]{0,175}\.zip) (?=$|[\s)*,;:!?]|\.(?:\s|$))""",
    re.IGNORECASE | re.VERBOSE,
)
_EXPORT = re.compile(
    r"\b(?:export|package|save|create(?:_file)?|generate|provide|supply|produce|deliver(?:ables?)?|attach|return|make|give|build)\b"
    r"[^\n!?;]{0,200}?\bzip\b|(?<!\.)\bzip (?:up|it|the|this|all)\b", re.IGNORECASE,
)
_RESTRICTED_EXPORT = re.compile(
    r"\b(?:no|not|never|without(?! edit| chang| modif)|unless|if|exclude|except|excluding|omit|subset|only|"
    r"don['’]t|can['’]t|shouldn['’]t)\b", re.IGNORECASE,
)


def requested_workspace_zip(objective: str, answers: list[str]) -> str | None:
    """Bound automatic recovery to a single clear user request. Empty means unnamed."""
    text = "\n".join([objective, *answers])
    instructions = [s for s in re.split(r"(?<=[.!?])\s+|[\n;]", text) if re.search(r"\bzip\b", s, re.I)]
    if not any(_EXPORT.search(s) for s in instructions) or any(_RESTRICTED_EXPORT.search(s) for s in instructions):
        return None
    matches = list(_ZIP_NAME.finditer(text))
    # Reject paths, invalid basenames and competing versions instead of
    # guessing a name or silently substituting the default.
    if len(matches) != len(re.findall(r"\.zip\b", text, re.I)):
        return None
    names = {match["quoted"] or match["plain"] for match in matches}
    if not names:
        return ""
    if len(names) != 1:
        return None
    try:
        return CodeSnapshotRequest.check_filename(names.pop())
    except ValueError:
        return None


def _check_path(path: str) -> None:
    components = path.split("/")
    if len(path) > _MAX_PATH_CHARS or any(not _COMPONENT.fullmatch(part) for part in components):
        raise ValueError("Use portable relative source paths with forward slashes.")
    for part in components:
        CreateFileRequest.check_filename(part)
    name = components[-1].casefold()
    if name != "license" and not any(name.endswith(suffix) for suffix in _SOURCE_SUFFIXES):
        raise ValueError("A source path has an unsupported file extension.")


def _check_tree(paths: list[str]) -> None:
    known: dict[str, tuple[str, bool]] = {}
    for path in paths:
        _check_path(path)
        parts = path.split("/")
        for index in range(1, len(parts) + 1):
            entry = "/".join(parts[:index])
            is_file = index == len(parts)
            folded = entry.casefold()
            if folded in known and (is_file or known[folded] != (entry, False)):
                raise ValueError("Source paths contain a duplicate or conflicting file or directory.")
            known[folded] = entry, is_file


class CodeSnapshotMember(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    path: str = Field(min_length=1, max_length=_MAX_PATH_CHARS)
    content: str = Field(max_length=MAX_CODE_SNAPSHOT_FILE_BYTES)

    @field_validator("content")
    @classmethod
    def check_content(cls, value: str) -> str:
        if _INVALID_TEXT.search(value) or len(value.encode("utf-8")) > MAX_CODE_SNAPSHOT_FILE_BYTES:
            raise ValueError("A source file contains unsupported text or exceeds 64 KiB.")
        return value


class CodeSnapshotRequest(BaseModel):
    """A complete tree of Python source and text files for archival."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    format: Literal["zip"]
    filename: str = Field(min_length=1, max_length=180)
    files: list[CodeSnapshotMember] = Field(min_length=1, max_length=MAX_CODE_SNAPSHOT_FILES)

    @classmethod
    def from_workspace(cls, files: dict[str, str], *, filename: str = "workspace.zip") -> Self:
        return cls.model_validate({
            "format": "zip", "filename": filename,
            "files": [{"path": path, "content": content} for path, content in files.items()],
        })

    @field_validator("filename")
    @classmethod
    def check_filename(cls, value: str) -> str:
        CreateFileRequest.check_filename(value)
        if not value.casefold().endswith(".zip") or not value[:-4].strip(" ."):
            raise ValueError("Use a filename ending in .zip.")
        return value

    @model_validator(mode="after")
    def check_tree_and_size(self) -> Self:
        _check_tree([member.path for member in self.files])
        self.files = sorted(self.files, key=lambda member: member.path)
        size = len(json.dumps(self.model_dump(), ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        if size > MAX_INPUT_BYTES:
            raise ValueError("The source snapshot exceeds the total input limit.")
        return self


def render_code_snapshot(request: CodeSnapshotRequest) -> RenderedFile:
    """Store literal UTF-8 member bytes as non-executable regular ZIP entries."""
    request = CodeSnapshotRequest.model_validate(request.model_dump())
    target = io.BytesIO()
    with zipfile.ZipFile(target, "w") as archive:
        for member in request.files:
            info = zipfile.ZipInfo(member.path)
            info.create_system = 3  # Unix file type and mode.
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, member.content.encode("utf-8"))
    data = target.getvalue()
    if len(data) > MAX_OUTPUT_BYTES:
        raise ValueError("The source snapshot exceeds the output limit.")
    return RenderedFile(data=data, mime_type="application/zip",
                        text="\n".join(member.path for member in request.files) + "\n",
                        sha256=hashlib.sha256(data).hexdigest())


def read_code_snapshot(data: bytes) -> str:
    """Decode a bounded Agent archive into its ordered, literal source tree."""
    if not isinstance(data, bytes) or len(data) > MAX_OUTPUT_BYTES:
        raise ValueError("Invalid source snapshot.")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
            if not 1 <= len(members) <= MAX_CODE_SNAPSHOT_FILES:
                raise ValueError("Invalid source snapshot member count.")
            _check_tree([member.orig_filename for member in members])
            if sum(member.file_size for member in members) > MAX_INPUT_BYTES or any(
                member.orig_filename != member.filename or member.flag_bits != 0
                or member.create_system != 3 or not stat.S_ISREG(member.external_attr >> 16)
                or member.compress_type != zipfile.ZIP_STORED
                or not 0 <= member.file_size == member.compress_size <= MAX_CODE_SNAPSHOT_FILE_BYTES
                for member in members
            ):
                raise ValueError("Invalid source snapshot member.")
            files = []
            for member in members:
                with archive.open(member) as stream:
                    content = stream.read(MAX_CODE_SNAPSHOT_FILE_BYTES + 1)
                if len(content) != member.file_size:
                    raise ValueError("Invalid source snapshot member size.")
                files.append({"path": member.filename, "content": content.decode("utf-8")})
        request = CodeSnapshotRequest.model_validate({"format": "zip", "filename": "x.zip", "files": files})
    except (RuntimeError, NotImplementedError, UnicodeError, zipfile.BadZipFile) as error:
        raise ValueError("Invalid source snapshot.") from error
    return json.dumps(request.model_dump(include={"files"}), ensure_ascii=False, indent=2) + "\n"
