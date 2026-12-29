"""Exercise the actual guest in the worker image before shipping it."""

import asyncio
import os

from broker import ACCEPTANCE, run_job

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

async def verify_acceptance():
    # Nested and unrelated modules must never run in the replay job, but
    # the root acceptance test must be able to import the delivered package.
    files = {
        "libdata/__init__.py": "",
        "libdata/engine.py": "def play(commands): return sum(commands)",
        "libdata/test_acceptance.py": "raise AssertionError('nested acceptance')",
        "tests.py": "raise AssertionError('unrelated suite')",
    }
    absent = await run_job(files, preset=ACCEPTANCE)
    assert (absent["status"], absent["tests_run"], absent["exit_code"]) == ("no_tests", 0, 5), absent
    files["test_acceptance.py"] = """import unittest
from libdata.engine import play

class Replay(unittest.TestCase):
    def test_replay(self):
        self.assertEqual(play([3, 4]), 7)
        print("Reached state 7")
"""
    full = await run_job(files)
    assert (full["status"], full["tests_run"], full["errors"]) == ("failed", 1, 2), full
    replay = await run_job(files, preset=ACCEPTANCE)
    assert (replay["status"], replay["tests_run"], replay["skipped"]) == ("passed", 1, 0), replay
    assert "Reached state 7" in replay["output"]
    files["test_acceptance.py"] += """
    @unittest.skip("incomplete")
    def test_missing(self): pass
"""
    partial = await run_job(files, preset=ACCEPTANCE)
    assert (partial["status"], partial["tests_run"], partial["skipped"]) == ("error", 2, 1), partial
    files["test_acceptance.py"] = files["test_acceptance.py"].replace(
        "class Replay", '@unittest.skip("incomplete")\nclass Replay',
    )
    skipped = await run_job(files, preset=ACCEPTANCE)
    assert (skipped["status"], skipped["tests_run"], skipped["skipped"]) == ("no_tests", 2, 2), skipped


async def verify():
    assert os.geteuid() != 0
    files = {"pkg/tests.py": SOURCE, "pkg/widget.py": "def twice(n): return n + 1"}
    bad = await run_job(files)
    assert (bad["status"], bad["tests_run"], bad["failures"], bad["errors"]) == ("failed", 2, 1, 0), bad
    assert "AssertionError" in bad["output"]
    assert bad["omitted_issues"] == 0
    issue, = bad["issues"]
    assert issue["test_id"] == "pkg/tests.py::WidgetTests.test_value"
    assert issue["path"] == "pkg/tests.py" and issue["line"] == 6, issue
    files["pkg/widget.py"] = "def twice(n): return n * 2"
    good = await run_job(files)
    assert (good["status"], good["tests_run"]) == ("passed", 2), good
    empty = await run_job({"tests.py": "print('OK')"})
    assert empty["status"] == "no_tests", empty
    noisy = await run_job({"tests.py": """import unittest
class Example(unittest.TestCase):
    def setUp(self):
        raise ValueError("bad shared data")
    def test_one(self): pass
    def test_two(self): pass

class Later(unittest.TestCase):
    def test_large(self):
        self.fail("x" * 6000)
"""})
    assert noisy["truncated"] and "bad shared data" not in noisy["output"]
    assert (noisy["errors"], noisy["failures"], noisy["omitted_issues"]) == (2, 1, 0)
    assert [row["line"] for row in noisy["issues"]] == [4, 4, 10]
    assert noisy["issues"][0]["message"] == "bad shared data"
    assert [row.get("in_setup") for row in noisy["issues"]] == [True, True, None]
    other = await run_job({
        "a_test.py": "import missing_dependency",
        "loader_test.py": "def load_tests(*args): raise ValueError('discovery failed')",
        "pkg/__init__.py": "",
        "pkg/helper.py": "def bad():\n    return 1 / 0",
        "pkg/test_more.py": """import unittest
from .helper import bad
class BrokenClass(unittest.TestCase):
    @classmethod
    def setUpClass(cls): bad()
    def test_blocked(self): pass

class Methods(unittest.TestCase):
    @unittest.expectedFailure
    def test_surprise(self): pass
    def test_table(self):
        with self.subTest(row=1): self.fail('invalid row')
        with self.subTest(row=2): bad()
""",
    })
    assert (other["errors"], other["failures"], other["omitted_issues"]) == (4, 2, 0), other
    assert [(row["test_id"], row["path"]) for row in other["issues"]] == [
        ("a_test.py::discovery", "a_test.py"),
        ("loader_test.py::discovery", "loader_test.py"),
        ("pkg/test_more.py::BrokenClass.setUpClass", "pkg/helper.py"),
        ("pkg/test_more.py::Methods.test_surprise", None),
        ("pkg/test_more.py::Methods.test_table (row=1)", "pkg/test_more.py"),
        ("pkg/test_more.py::Methods.test_table (row=2)", "pkg/helper.py"),
    ], other
    assert all("in_setup" not in issue for issue in other["issues"])
    fixtures = await run_job({
        "lib.py": "def build(): raise ValueError('invalid data')",
        "tests.py": """import unittest
from lib import build
class Fixture(unittest.TestCase):
    def setUp(self): self.obj = build()
    def test_value(self): pass
class Direct(unittest.TestCase):
    def setUp(self):
        if hasattr(self, 'ready'): build()
        self.ready = True
    def test_repeat(self): self.setUp()
class Assertion(unittest.TestCase):
    def setUp(self): self.fail("unexpected")
    def test_fail(self): pass
""",
    })
    assert (fixtures["errors"], fixtures["failures"], fixtures["omitted_issues"]) == (2, 1, 0), fixtures
    assert [issue["test_id"] for issue in fixtures["issues"] if issue.get("in_setup")] == [
        "tests.py::Fixture.test_value",
    ], fixtures
    many = await run_job({"test_many.py": """import unittest
class Many(unittest.TestCase):
    def test_table(self):
        for row in range(35):
            with self.subTest(row=row): self.fail('bad row')
"""})
    assert len(many["issues"]) == 32 and many["omitted_issues"] == 3, many
    wide = await run_job({"test_many.py": r"""import unittest
class Many(unittest.TestCase):
    def test_table(self):
        for row in range(20):
            with self.subTest(row=row): self.fail('\x1b[31m\u202e\n' + '🌲' * 260)
"""})
    assert 0 < wide["omitted_issues"] < 20 and wide["failures"] == 20, wide
    assert len(wide["issues"]) + wide["omitted_issues"] == 20
    assert wide["issues"][0]["message"] == "🌲" * 240
    await verify_acceptance()
    print("Verified isolated Python test and acceptance presets")


if __name__ == "__main__":
    asyncio.run(verify())
