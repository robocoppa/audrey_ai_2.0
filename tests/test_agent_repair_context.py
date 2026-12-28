"""Calling test and setup evidence comes only from the failed workspace revision."""

import pytest

from audrey.agent_code_repair import release_repair_context, release_repair_targets

_TEST = "pkg/test_library.py"
_PAD = "    # unrelated helper details\n" * 120


def _context(source, *names, path="pkg/library.py", line=1, **changes):
    snapshot = {"revision": 7, "files": {
        "pkg/library.py": "def build(items): raise ValueError('bad input')\n", _TEST: source,
    }}
    receipt = {
        "revision": 7, "current": True, "status": "failed", "preset": "python-unittest", "tests_run": len(names),
        "issues": [{"test_id": f"{_TEST}::{name}", "path": path, "line": line} for name in names],
        **changes,
    }
    return snapshot, receipt


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_implementation_error_includes_distant_setup_in_the_calling_class(newline):
    source = (
        "import unittest\nfrom pkg.library import build\nraise RuntimeError('never import me')\n"
        "class Other(unittest.TestCase):\n"
        "    def setUp(self): self.bad = 1\n"
        "    def test_one(self): self.fail('wrong method')\n"
        + _PAD +
        "class Example(unittest.TestCase):\n"
        "    def setUp(self):\n"
        "        self.value = build(['é', '🌱'])\n"
        "    def helper(self): pass\n"
        + _PAD +
        "    def test_one(self): self.assertTrue(self.value)\n"
        "    def test_two(self): self.assertEqual(len(self.value), 2)\n"
        "    def test_three(self): self.assertIn('é', self.value)\n"
    ).replace("\n", newline)
    snapshot, receipt = _context(source, "Example.test_one (key='a.b')", "Example.test_two", "Example.test_three")
    focus, = release_repair_targets(snapshot, receipt, [])
    windows = focus["tests"][_TEST]
    assert len(windows) == 3
    assert all(window in source and len(window) <= 1600 for window in windows)
    assert any("def setUp(self):" + newline + "        self.value = build(" in window for window in windows)
    assert any("def test_one(self): self.assertTrue" in window for window in windows)
    assert any("def test_two(self): self.assertEqual" in window for window in windows)
    assert "wrong method" not in str(windows) and "self.bad" not in str(windows)
    assert focus["failures"][0]["count"] == 3
    assert list(focus["implementation"]) == ["pkg/library.py"]


def test_test_frame_keeps_failure_line_and_setup_without_matching_a_docstring():
    source = (
        "from pkg.library import build\n"
        "class Example(unittest.TestCase):\n"
        "    def setUp(self): self.actual = build([1])\n"
        "    def helper(self): pass\n"
        + _PAD +
        "    def test_long(self):\n"
        + _PAD +
        "        self.assertEqual(self.actual, 4)\n"
        + _PAD +
        "    text = '''\n"
        "    def setUp(self): self.invalid = 2\n"
        "    def test_long(self): self.fail('invalid')\n"
        "    '''\n"
    )
    line = source[:source.index("self.assertEqual")].count("\n") + 1
    snapshot, receipt = _context(source, "Example.test_long [row 3] (index=0)", path=_TEST, line=line)
    windows = release_repair_context(snapshot, receipt, [])["tests"][_TEST]
    assert 1 <= len(windows) <= 3 and all(len(window) <= 1600 and window in source for window in windows)
    assert "self.assertEqual" in windows[0]
    assert any("self.actual = build([1])" in window for window in windows)
    assert "invalid" not in str(windows)


def test_setup_class_error_uses_qualified_name():
    source = (
        "class First(unittest.TestCase):\n"
        "    def setUpClass(cls): cls.wrong = 1\n"
        + _PAD +
        "class Second(unittest.TestCase):\n"
        "    @classmethod\n"
        "    def setUpClass(cls): cls.right = build([1])\n"
        "    def test_one(self): pass\n"
    )
    snapshot, receipt = _context(source, "Second.setUpClass")
    windows = release_repair_context(snapshot, receipt, [])["tests"][_TEST]
    assert windows == ["    def setUpClass(cls): cls.right = build([1])\n"]


def test_module_conditional_after_class_does_not_shadow_the_real_caller():
    source = (
        "class Example(unittest.IsolatedAsyncioTestCase):\n"
        + _PAD +
        "    async def asyncSetUp(self): self.value = build([2])\n"
        "    async def test_one(self): self.assertTrue(self.value)\n"
        "if something:\n"
        "    def test_one(): raise RuntimeError('unrelated')\n"
    )
    snapshot, receipt = _context(source, "Example.test_one")
    windows = release_repair_context(snapshot, receipt, [])["tests"][_TEST]
    assert any("async def asyncSetUp" in window for window in windows)
    assert any("self.assertTrue" in window for window in windows)
    assert "unrelated" not in str(windows)


@pytest.mark.parametrize("stale", [{"revision": 6}, {"current": False}])
def test_stale_test_names_do_not_select_calling_source(stale):
    snapshot, receipt = _context(_PAD + "class Old:\n    def test_one(self): pass\n", "Old.test_one", **stale)
    assert release_repair_context(snapshot, receipt, []) is None
    assert not list(release_repair_targets(snapshot, receipt, []))


@pytest.mark.parametrize("source", [
    _PAD + "class Other:\n    def test_one(self): pass\n",
    _PAD + "class Example:\n    def test_one(self): return '''unfinished",
])
def test_unknown_or_unreadable_method_does_not_quote_an_unrelated_class(source):
    snapshot, receipt = _context(source, "Example.test_one")
    focus = release_repair_context(snapshot, receipt, [])
    assert focus["tests"] == {}
    assert "pkg/library.py" in focus["implementation"]
