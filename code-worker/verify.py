"""Exercise the actual guest in the worker image before shipping it."""

import asyncio
import os

from broker import run_job

SOURCE = """import unittest
from widget import twice

class WidgetTests(unittest.TestCase):
    def test_value(self):
        self.assertEqual(twice(4), 8)

    def test_guest(self):
        import os
        self.assertFalse(os.environ)
        self.assertFalse(os.path.exists('/run/audrey-tests'))
        self.assertFalse(os.path.exists('/etc/passwd'))
        self.assertFalse(hasattr(os, 'fork'))
        with self.assertRaises(OSError):
            open('/workspace/new-file', 'w')
"""

async def verify():
    assert os.geteuid() != 0
    files = {"pkg/tests.py": SOURCE, "pkg/widget.py": "def twice(n): return n + 1"}
    bad = await run_job(files)
    assert (bad["status"], bad["tests_run"], bad["failures"], bad["errors"]) == ("failed", 2, 1, 0), bad
    assert "AssertionError" in bad["output"]
    files["pkg/widget.py"] = "def twice(n): return n * 2"
    good = await run_job(files)
    assert (good["status"], good["tests_run"]) == ("passed", 2), good
    empty = await run_job({"tests.py": "print('OK')"})
    assert empty["status"] == "no_tests", empty
    print("Verified isolated Python test preset")


if __name__ == "__main__":
    asyncio.run(verify())
