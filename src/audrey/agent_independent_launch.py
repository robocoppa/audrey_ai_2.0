"""Prepare a fixed terminal check for the disposable Python acceptance suite."""
from __future__ import annotations

_MAX_ARGS = 32
_MAX_ARG_CHARS = 256
_MAX_STDIN_CHARS = 2048


def launch_schema(targets: dict[str, list[str]]) -> dict:
    return {
        "type": "object",
        "properties": {
            "target": {"type": "string", "enum": sorted(t for options in targets.values() for t in options)},
            "argv": {"type": "array", "items": {"type": "string", "maxLength": _MAX_ARG_CHARS}, "maxItems": _MAX_ARGS},
            "stdin": {"type": "string", "maxLength": _MAX_STDIN_CHARS},
        },
        "required": ["target", "argv", "stdin"], "additionalProperties": False,
    }


def launch_test(spec: dict, targets: dict[str, list[str]]) -> str:
    """Use only recognized Project targets. Arguments and input are Python literals, never shell text."""
    if not isinstance(spec, dict) or set(spec) != {"target", "argv", "stdin"}:
        raise ValueError
    target, argv, stdin = spec["target"], spec["argv"], spec["stdin"]
    if (not isinstance(target, str) or not isinstance(argv, list) or len(argv) > _MAX_ARGS
            or any(not isinstance(arg, str) or len(arg) > _MAX_ARG_CHARS or "\0" in arg for arg in argv)
            or not isinstance(stdin, str) or len(stdin) > _MAX_STDIN_CHARS):
        raise ValueError
    if target in targets.get("run_module", ()):
        call = f'runpy.run_module({target!r}, run_name="__main__", alter_sys=True)'
        search_path = "list(sys.path)"
    elif target in targets.get("run_path", ()):
        call = f'runpy.run_path({target!r}, run_name="__main__")'
        search_path = f"[{target.rsplit('/', 1)[0]!r}, *sys.path]"
    else:
        raise ValueError
    # Pinned with the reviewer's tests before the first run. Only the WASI
    # worker executes this code. A broken entry point must reach unittest
    # even if a reviewer method would catch the exception or never run it.
    return f'''

import unittest as _audrey_unittest

class AudreyCommand(_audrey_unittest.TestCase):
    def test_documented_launch(self):
        import contextlib, io, runpy, sys
        saved = sys.argv, sys.stdin, sys.path
        inputs = io.StringIO({stdin!r})
        output = io.StringIO()
        try:
            sys.argv = {[target, *argv]!r}
            sys.stdin = inputs
            sys.path = {search_path}
            with contextlib.redirect_stdout(output):
                try:
                    {call}
                except SystemExit as exc:
                    if exc.code is not None:
                        self.assertIsInstance(exc.code, int, "Command exited unsuccessfully")
                        self.assertEqual(exc.code, 0, "Command exited unsuccessfully")
        finally:
            sys.argv, sys.stdin, sys.path = saved
        if {bool(stdin)!r} and not inputs.closed:
            self.assertGreater(inputs.tell(), 0, "Command ignored scripted input")
            # Report how much of the session ran without echoing its contents.
            consumed = len(inputs.getvalue()[:inputs.tell()].splitlines())
            print("Scripted input lines read:", consumed, "of", {len(stdin.splitlines())})
        print("Launch", {target!r} + ": exit 0", len(output.getvalue()), "stdout characters")
'''
