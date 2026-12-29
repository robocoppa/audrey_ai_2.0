"""The fixture scanner returns data offsets only. It never loads project Python."""
import subprocess
from textwrap import indent

import pytest

from audrey.agent_fixture_source import setup_inputs

_PREFIX = """\
import unittest
from product import build
class Sample(unittest.TestCase):
    def setUp(self):
"""
_TEST = """
    def test_output(self):
        self.assertEqual(self.obj.size(), 123)
"""


def _source(body: str) -> str:
    return _PREFIX + indent(body, " " * 8) + _TEST


def test_unicode_offsets_and_original_line_breaks():
    source = _source(
        '"""An uneditable docstring."""\n'
        "rows = [('🟢', 123), ('🟢',\n"
        '        "blue")]\n'
        'self.obj = build("header", rows, 0)'
    ).replace("\n", "\r\n")
    candidates = setup_inputs(source, "Sample")
    assert [c["line"] for c in candidates] == [6, 6, 6, 7, 8, 8]
    assert [c["value"] for c in candidates] == ["🟢", 123, "🟢", "blue", "header", 0]
    assert [source[c["start"]:c["end"]] for c in candidates] == [
        "'🟢'", "123", "'🟢'", '"blue"', '"header"', "0",
    ]
    assert candidates[1]["start"] == source.index("123")
    assert candidates[-1]["end"] < source.index("def test_output")
    assert candidates[0]["argument"] is None
    assert candidates[-1]["argument"] == {"module": "product", "name": "build", "position": 3}


def test_aliased_imports_and_class_selection(tmp_path):
    marker = tmp_path / "must-not-exist"
    source = f"""\
from unittest import TestCase as Case
import product as lib
open({str(marker)!r}, 'w').close()
class Other(Case):
    def setUp(self):
        self.obj = lib.Build(999)
class Sample(Case):
    def setUp(self):
        self.obj = lib.Build([4, 5])
    def test_use(self):
        self.assertEqual(self.obj.size(), 123)
"""
    assert [c["value"] for c in setup_inputs(source, "Sample")] == [4, 5]
    assert setup_inputs(source, "Missing") == []
    assert not marker.exists()


def test_exact_project_module_required_when_supplied():
    source = _source("self.obj = build(1)").replace("from product", "from app.product")
    assert setup_inputs(source, "Sample", product_modules=set()) == []
    assert setup_inputs(source, "Sample", product_modules={"app", "product"}) == []
    assert [c["value"] for c in setup_inputs(source, "Sample", product_modules={"app.product"})] == [1]


_INLINE = """\
from unittest import TestCase
from product import build
from clients import Client
class Sample(TestCase):
    def test_reject(self):
        obj = build(["green", "yellow"])
        with self.assertRaises(ValueError):
            obj.add((0, 1), "blue")
        self.assertEqual(obj.size, 2)

    def test_state(self):
        "Uneditable documentation"
        client = Client(store=build([4, 8]))
        client.add(4)
        self.assertEqual(client.calls, 1)
        self.assertEqual(client.size(), 3)
"""


def _inline(source=_INLINE, method="test_reject", line=7, modules=None):
    return setup_inputs(source, "Sample", test_method=method, failure_line=line,
                        product_modules=modules if modules is not None else {"product", "clients"})


def test_initial_factory_in_same_failing_method_only():
    assert [(i["value"], i["line"]) for i in _inline()] == [("green", 6), ("yellow", 6)]
    assert [(i["value"], i["line"]) for i in _inline(method="test_state", line=16)] == [(4, 13), (8, 13)]
    positional = _INLINE.replace("store=", "")
    assert [i["value"] for i in _inline(positional, "test_state", 16)] == [4, 8]
    assert not _inline(positional, "test_state", 16, {"product"})
    for line in (None, True, 0, 6, 8, 9, 16):
        assert not _inline(line=line)
    assert not _inline(method="test_renamed")
    assert not _inline(method=None)
    assert not _inline(method="test_state", line=16, modules={"product"})
    assert not _inline(method="test_state", line=16, modules={"clients"})
    assert not setup_inputs(_INLINE, "Sample", test_method="test_reject", failure_line=7)


@pytest.mark.parametrize(("old", "new"), [
    ("obj =", "self.obj ="),
    ("obj =", "other ="),
    ("obj =", "obj = other ="),
    ("obj =", "obj = build(3); obj ="),
    ("obj.", "other."),
    ("obj", "expected_value"),
    ("obj.add", "obj.assert_state"),
    ("obj.add", "self.add"),
    ("obj.add", "check"),
    ("obj.add", "if flag: obj.add"),
    ("obj.add", "obj.add(1); obj.add"),
    ('"blue"', 'transform("blue")'),
    ("self.assertRaises(ValueError)", "context()"),
    ("self.assertRaises(ValueError)", "self.assertRaises(ValueError) as err"),
    ("obj.size, 2", "obj.size, other.expected"),
    ("from product", "from unittest"),
    ("build", "oracle"),
    ("build([", "build(*["),
    ("def test_reject(self)", "def test_reject(self, build)"),
])
def test_ambiguous_or_unrelated_test_scenarios_have_no_repair_inputs(old, new):
    assert not _inline(_INLINE.replace(old, new))


@pytest.mark.parametrize("body", [
    "self.expected = build('abc')",
    "expected_value = 4\nself.obj = build(expected_value)",
    "self.assertEqual(build(4), 3)",
    "self.obj = build(4)\nself.assertEqual(self.obj.size(), 1)",
    "self.obj = self.build(4)",
    "self.obj = build.new(4)",
    "self.obj = build(make_value(4))",
    "self.obj = build([4] if enabled else [])",
    "if enabled:\n    self.obj = build(4)",
    "self.obj = build(count=4)",
    "values = [4]\nself.obj = build(*values)",
    "values = [4]\nself.obj = build(values, values)",
    "values = [4]\nself.obj = build(5)",
    "self.obj = build([4, True])",
    "self.obj = build(-4)",
    "self.obj = build(2147483648)",
    "self.obj = build('a' 'b')",
    "self.obj = build(f'abc')",
    "self.obj = build('" + "a" * 257 + "')",
    "self.obj = build([" + "1," * 65 + "])",
    "self.obj = build([[[[[1]]]]])",
])
def test_non_fixture_or_ambiguous_data_offers_no_edits(body):
    assert setup_inputs(_source(body), "Sample") == []


@pytest.mark.parametrize(("needle", "replacement"), [
    ("from product import build", ""),
    ("from product import build", "from helpers import build"),
    ("from product import build", "from product import *"),
    ("from product import build", "from product import build\nfrom other import build"),
    ("from product import build", "from product import build\nbuild = custom"),
    ("import unittest", "import unittest\nunittest.TestCase = OtherCase"),
    ("from product import build", "from product import build\ndef build(x): pass"),
    ("from product import build", "from os import system as build"),
    ("import unittest", "import custom as unittest"),
    ("class Sample", "class Sample: pass\nclass Sample"),
    ("class Sample", "@decorate\nclass Sample"),
    ("def setUp", "def setUp(self): pass\n    def setUp"),
    ("def setUp", "async def setUp"),
    ("def setUp", "@classmethod\n    def setUp"),
    ("def setUp(self)", "def setUp(self, x=1)"),
    ("def setUp(self)", "def setUp("),
])
def test_unsupported_or_ambiguous_declarations(needle, replacement):
    source = _source("self.obj = build(1)").replace(needle, replacement)
    assert setup_inputs(source, "Sample") == []


def test_rebound_setup_and_imported_module_attribute():
    source = _source("self.obj = build(1)")
    assert setup_inputs(source + "\nSample.setUp = alternate\n", "Sample") == []
    module = source.replace("from product import build", "import product\nproduct.build = custom")
    assert setup_inputs(module.replace("build(1)", "product.build(1)"), "Sample") == []


@pytest.mark.parametrize("payload", [
    b"not JSON", b"null", b"[{}]", b'[{"start":1,"end":2,"line":1,"value":true}]',
    b'[{"start":2,"end":1,"line":1,"value":3,"argument":null}]',
    b'[{"start":1,"end":2,"line":1,"value":3,"argument":{"module":"product","name":"build","position":true}}]',
])
def test_unexpected_parser_result_fails_closed(payload, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 0, payload))
    assert setup_inputs(_source("self.obj = build(1)"), "Sample") == []


def test_size_guard_and_unavailable_parser_fail_closed(monkeypatch):
    calls = []

    def unavailable(*args, **kwargs):
        calls.append((args, kwargs))
        raise subprocess.TimeoutExpired("parser", 4)

    monkeypatch.setattr(subprocess, "run", unavailable)
    source = _source("self.obj = build(1)")
    assert setup_inputs(source + "#" + "ü" * 32768, "Sample") == []
    assert not calls
    assert setup_inputs(source, "Sample") == []
    assert len(calls) == 1
    (command,), kwargs = calls[0]
    assert "-I" in command and "-S" in command
    assert kwargs["cwd"] == "/" and kwargs["env"] == {}
    assert b"self.obj = build(1)" in kwargs["input"]
    assert all("build(1)" not in arg for arg in command)
