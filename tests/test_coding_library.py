"""Positive controls, injected defects and direct scorer boundaries. No live replies."""
from pathlib import Path

import pytest

_EVALS = Path(__file__).resolve().parents[1] / "evals"

_DECODER = """
from itertools import chain

def decode(chunks):
    incoming = chain.from_iterable(chunks)
    for digit in incoming:
        size = 0
        first = digit
        while True:
            if not 48 <= digit <= 57:
                raise ValueError
            size = size * 10 + digit - 48
            if size > 65535:
                raise ValueError
            digit = next(incoming, -1)
            if digit == 58:
                break
            if first == 48:
                raise ValueError
        data = bytes(next(incoming, -1) for _ in range(size))
        if next(incoming, -1) != 44:
            raise ValueError
        yield data
"""
_LOGBOOK = """
import json
from frames import decode

def unique(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError
    return dict(pairs)

def totals(chunks):
    sums = {}
    for frame in decode(chunks):
        obj = json.loads(frame.decode("utf8"), object_pairs_hook=unique)
        if not isinstance(obj, dict) or set(obj) != {"sensor", "delta"}:
            raise ValueError
        key = obj["sensor"]
        if not isinstance(key, str) or not key or type(obj["delta"]) is not int:
            raise ValueError
        sums[key] = sums.get(key, 0) + obj["delta"]
    return sums
"""
_SUITE = """
import unittest
from shipments import plan

class TestShipments(unittest.TestCase):
    def test_limits(self):
        rows = [('a', 3), ('b', 2), ('b', 2), ('c', 3)]
        before = rows.copy()
        self.assertEqual(plan(rows, 5, 4), [('a','b'), ('b','c')])
        self.assertEqual(rows, before)
        self.assertEqual(plan(rows, 15, 3), [('a','b','b'), ('c',)])
        self.assertEqual(plan([], 1, 1), [])
    def test_invalid(self):
        for w in [6, True, 0, -1, 1.5]:
            with self.assertRaises(ValueError):
                plan([('a', w)], 5, 2)
"""


def test_stream_library_detects_prefix_overread_and_duplicate_keys(monkeypatch):
    monkeypatch.syspath_prepend(str(_EVALS))
    from cases.coding_library import CASES
    from eval_coding import run_checks

    stream = CASES[0]
    files = {"frames.py": _DECODER, "logbook.py": _LOGBOOK}
    assert run_checks(stream, files) == dict.fromkeys(stream["checks"], "")
    broken = {
        "frames.py": _DECODER.replace("if size > 65535:", "if size > 99999:"),
        "logbook.py": _LOGBOOK.replace(", object_pairs_hook=unique", ""),
    }
    failed = run_checks(stream, broken)
    assert {k for k, v in failed.items() if v} == {"errors", "streaming", "integration"}


def test_generated_suite_must_accept_correct_code_and_reject_each_defect(monkeypatch):
    monkeypatch.syspath_prepend(str(_EVALS))
    from cases.coding_library import CASES
    from eval_coding import run_checks

    def check(src):
        return run_checks(CASES[1], {"test_shipments.py": src})

    assert check(_SUITE) == dict.fromkeys(CASES[1]["checks"], "")
    weak = check(_SUITE.replace("6, True, ", "6, "))
    assert "missed defect: bool" in weak["contracts"]
    assert sum(map(bool, weak.values())) == 1
    assert all(check(_SUITE.replace("5, 4", "4, 4")).values())
    assert all(check("import unittest").values())


def test_file_assembly_preserves_identity_and_refuses_ambiguous_files(monkeypatch):
    monkeypatch.syspath_prepend(str(_EVALS))
    from eval_coding import extract_files, run_checks

    names = ["a.py", "b.py"]
    first = "```python\n# b.py\nb=2\n```\n"
    second = "```py\n# File: a.py\na=1\n```"
    files = extract_files(first + second, names)
    assert "a=1" in files["a.py"] and "b=2" in files["b.py"]
    assert extract_files("def f(): pass", ["a.py"]) == {"a.py": "def f(): pass"}
    for body in (first, first + first, first + second.replace("a.py", "../a.py"), first + second + first):
        with pytest.raises(ValueError):
            extract_files(body, names)
    with pytest.raises(ValueError):
        run_checks({"files": ["../a.py"]}, {"../a.py": ""})


def test_unfenced_modules_need_unambiguous_filename_comments(monkeypatch):
    monkeypatch.syspath_prepend(str(_EVALS))
    from eval_coding import extract_files, run_checks

    names = ["a.py", "b.py"]
    first = '# File: a.py\ntext = """\n# b.py\n"""\nx = 3'
    second = "# b.py\nfrom a import x\ny = x + 2"
    files = extract_files(second + "\r\n" + first, names)
    assert files == {"a.py": first, "b.py": second}
    case = {"files": names, "checks": {"imports": "from b import y\nassert y == 5"}}
    assert run_checks(case, files) == {"imports": ""}
    for invalid in (
        first, "x = 1\n" + second, "Example:\n" + first + "\n" + second, first + "\n" + first,
        first + "\n# b.py", first + "\n# ../b.py\ny = 1", first + "\n# c.py\nc = 1\n" + second,
        first + "\n    " + second, first + "\n" + second + '\ntext = """',
    ):
        with pytest.raises(ValueError):
            extract_files(invalid, names)


def test_scorer_requires_finished_checks_and_recovers_after_timeout(monkeypatch):
    monkeypatch.syspath_prepend(str(_EVALS))
    import eval_coding

    monkeypatch.setattr(eval_coding, "_TIMEOUT", 1)
    case = {"files": ["a.py"], "checks": {
        "exit": "raise SystemExit(0)",
        "hang": "import time\ntime.sleep(30)",
        "next": "from a import x\nassert x == 3",
    }}
    result = eval_coding.run_checks(case, {"a.py": "x=3"})
    assert "before checks completed" in result["exit"]
    assert "timeout" in result["hang"]
    assert result["next"] == ""
