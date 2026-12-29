"""Check setup provenance on trusted unittest fixtures and across both receipt validators."""
from __future__ import annotations

import importlib.util
import unittest
from typing import override

import pytest
from test_code_worker_broker import _FAILED, _ISSUE, _SOURCES, _line, broker

from audrey.app_state.agents import AgentTaskError, validate_test_receipt

_spec = importlib.util.spec_from_file_location("preset", broker.RUNTIME.with_name("preset.py"))
preset = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(preset)


def test_only_unittest_calling_the_tests_own_setup_is_marked(monkeypatch):
    diagnostics = preset.Diagnostics()
    diagnostics.modules[__name__] = "tests.py"

    class Result(unittest.TestResult):
        @override
        def addError(self, test, err):
            diagnostics.record(test, "error", err)

        @override
        def addFailure(self, test, err):
            diagnostics.record(test, "failure", err)

    def broken():
        raise ValueError("Invalid input")

    class Fixture(unittest.TestCase):
        def setUp(self):
            broken()

        def test_one(self):
            self.fail()

    class Inherited(Fixture):
        pass

    class Body(unittest.TestCase):
        def setUp(self):
            if hasattr(self, "ready"):
                broken()
            self.ready = True

        def test_one(self):
            self.setUp()

        def test_two(self):
            self._callSetUp()

    class Assertion(Fixture):
        def setUp(self):
            self.assertTrue(False)

    # Only synthetic test methods from this file run here. Reproduce the guest
    # filenames for the traceback without importing any Project code.
    Fixture("test_one").run(Result())  # setup has a different filename
    for case in (Fixture, Body, Assertion):
        method = case.setUp
        monkeypatch.setattr(method, "__code__", method.__code__.replace(co_filename="/workspace/tests.py"))
    monkeypatch.setattr(broken, "__code__", broken.__code__.replace(co_filename="/workspace/lib.py"))
    for case in (Fixture, Inherited, Body, Assertion):
        unittest.TestLoader().loadTestsFromTestCase(case).run(Result())
    assert len(diagnostics.issues) == 6
    marked, = [issue for issue in diagnostics.issues if "in_setup" in issue]
    assert marked["test_id"].endswith("Fixture.test_one") and marked["in_setup"] is True
    assert marked["path"] == "lib.py"


@pytest.mark.parametrize("changes", [{}, {"in_setup": True}])
def test_setup_marker_round_trips_without_changing_existing_issues(changes):
    result = {**_FAILED, "issues": [{**_ISSUE, **changes}]}
    assert broker._result(_line(result), _SOURCES) == result
    receipt = {**result, "revision": 1, "preset": "python-unittest", "duration_ms": 100}
    assert validate_test_receipt(receipt) == receipt


@pytest.mark.parametrize("changes", [
    {"in_setup": False}, {"in_setup": 1}, {"in_setup": None}, {"in_setup": "true"},
    {"kind": "failure"}, {"exception": "AssertionError"},
])
def test_setup_marker_requires_a_true_literal_and_an_error(changes):
    issue = {**_ISSUE, "in_setup": True, **changes}
    result = {**_FAILED, "failures": 1, "errors": 1, "issues": [issue]}
    with pytest.raises(ValueError):
        broker._result(_line(result), _SOURCES)
    with pytest.raises(AgentTaskError):
        validate_test_receipt({**result, "revision": 1, "preset": "python-unittest", "duration_ms": 100})
