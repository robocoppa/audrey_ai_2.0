"""One job, one Wasmtime store. Host Python never imports Project source."""

from __future__ import annotations

import hashlib
import json
import os
import re
import resource
import sys
from pathlib import Path

import wasmtime as wasm

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / "cpython"
MODULE = PYTHON / "python.cwasm"
DIGEST = PYTHON / "module.sha256"
MAX_OUTPUT = 4096
MAX_SUMMARY = 17 * 1024  # 16 KiB of structured failures plus counts and framing
FUEL = 25_000_000_000


def engine():
    config = wasm.Config()
    config.consume_fuel = True
    config.parallel_compilation = False
    return wasm.Engine(config)


def compile_runtime():
    # Build-time only. Deserializing arbitrary native artifacts is unsafe.
    # Use only our pinned interpreter and the image's immutable build output.
    source = (PYTHON / "python.wasm").read_bytes()
    if hashlib.sha256(source).hexdigest() != "00805eb5041171135caa2f6b1412312f90f20649c9175004aba6e34c4445368f":
        raise ValueError("Unexpected interpreter")
    data = wasm.Module(engine(), source).serialize()
    MODULE.write_bytes(data)
    DIGEST.write_text(hashlib.sha256(data).hexdigest())


def discover(files: dict[str, str], preset: str) -> list[str]:
    """Choose guest entry points. Both presets still mount the full source tree."""
    if preset == "python-acceptance":
        return ["test_acceptance.py"] if "test_acceptance.py" in files else []
    if preset != "python-unittest":
        raise ValueError("Unknown test preset")
    return [
        path for path in sorted(files)
        if Path(path).match("test*.py") or Path(path).match("*_test.py")
    ]


def execute(files: dict[str, str], preset: str) -> dict:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (8, 9))
    resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
    # The broker provides a fresh, private directory and validates all paths
    # before spawning this process. Never mount its socket or the host cwd.
    tree = Path.cwd() / "source"
    tree.mkdir(mode=0o700)
    tests = discover(files, preset)
    for path, body in sorted(files.items()):
        destination = tree / path
        if not destination.is_relative_to(tree) or ".." in destination.parts:
            raise ValueError("Invalid source path")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as target:
            target.write(body.encode())

    with MODULE.open("rb") as binary:
        if hashlib.file_digest(binary, "sha256").hexdigest() != DIGEST.read_text():
            raise ValueError("Unverified runtime")
    vm = engine()
    module = wasm.Module.deserialize_file(vm, str(MODULE))
    output, report = bytearray(), bytearray()
    truncated = False

    def diagnostic(chunk):
        nonlocal truncated
        # Retain the end, including assertion failures after large prints.
        truncated |= len(output) + len(chunk) > MAX_OUTPUT
        output.extend(chunk[-MAX_OUTPUT:])
        del output[:-MAX_OUTPUT]

    def summary(chunk):
        report.extend(chunk[:max(0, MAX_SUMMARY - len(report))])

    wasi = wasm.WasiConfig()
    wasi.argv = ["python", "-I", "-S", "-B", "-u", "-c", (ROOT / "preset.py").read_text(), *tests]
    wasi.stdout_custom = summary
    wasi.stderr_custom = diagnostic
    wasi.preopen_dir(str(PYTHON / "lib"), "/usr/local/lib", fs_mutable=False)
    wasi.preopen_dir(str(tree), "/workspace", fs_mutable=False)
    code = 0
    timed_out = False
    with wasm.Store(vm) as store, wasm.Linker(vm) as linker:
        store.set_limits(memory_size=128 << 20, instances=1, memories=1, tables=1)
        store.set_fuel(FUEL)
        store.set_wasi(wasi)
        linker.define_wasi()
        guest = linker.instantiate(store, module)
        try:
            guest.exports(store)["_start"](store)
        except wasm.ExitTrap as exit_trap:
            code = exit_trap.code
        except wasm.Trap as trap:
            code = None
            timed_out = trap.trap_code == wasm.TrapCode.OUT_OF_FUEL

    status = "timeout" if timed_out else "error"
    total = failed = errors = skipped = 0
    diagnostics = {}
    if code in (0, 1, 5) and len(report) < MAX_SUMMARY:
        try:
            result = json.loads(report)
        except (ValueError, RecursionError):
            result = None
        if (isinstance(result, list) and len(result) == 5 and isinstance(result[4], list)
                and all(type(n) is int and 0 <= n <= 2**31 - 1 for n in result[:4])):
            total, failed, errors, skipped, issues = result
            expected = 1 if failed or errors else (5 if total <= skipped else 0)
            if code == expected and (code == 1 or not issues):
                status = {0: "passed", 1: "failed", 5: "no_tests"}[code]
                if code == 1:
                    diagnostics = {"issues": issues, "omitted_issues": failed + errors - len(issues)}
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", output.decode("utf-8", "replace"))
    if status == "timeout":
        text = "The Python execution budget was reached."
    if status == "error" and not text:
        text = "The test process stopped without a valid unittest result."
    return {
        "status": status, "exit_code": code if code is not None and 0 <= code <= 255 else None,
        "tests_run": total, "failures": failed, "errors": errors, "skipped": skipped,
        "output": text.encode()[-MAX_OUTPUT:].decode("utf-8", "ignore"),
        "truncated": truncated or len(text.encode()) > MAX_OUTPUT,
        **diagnostics,
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["--compile"]:
        compile_runtime()
    elif len(sys.argv) == 1 and os.geteuid() != 0:
        job = json.load(sys.stdin.buffer)
        result = execute(job["files"], job["preset"])
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    else:
        raise SystemExit(2)
