"""Exercise the maintenance benchmark with trusted local controls only."""

from pathlib import Path

_EVALS = Path(__file__).resolve().parents[1] / "evals"

_ROWS = '''import csv
import re

def events(lines):
    reader = csv.reader(lines, strict=True)
    try:
        if next(reader, None) != ["event", "sku", "delta"]:
            raise ValueError
        for event, sku, delta in reader:
            if not event or not sku or not re.fullmatch("[+-]?[0-9]{1,6}", delta) or not int(delta):
                raise ValueError
            yield event, sku, int(delta)
    except csv.Error as exc:
        raise ValueError from exc
'''

_STOCK = '''from rows import events

def ingest(db, lines):
    count = 0
    db.execute("SAVEPOINT batch")
    try:
        for event, sku, delta in events(lines):
            old = db.execute("SELECT sku, delta FROM log WHERE event=?", (event,)).fetchone()
            if old is not None:
                if old != (sku, delta):
                    raise ValueError
                continue
            row = db.execute("SELECT qty FROM stock WHERE sku=?", (sku,)).fetchone()
            qty = (row[0] if row else 0) + delta
            if qty < 0:
                raise ValueError
            db.execute("INSERT INTO log VALUES (?, ?, ?)", (event, sku, delta))
            db.execute("INSERT OR REPLACE INTO stock VALUES (?, ?)", (sku, qty))
            count += 1
    except BaseException:
        db.execute("ROLLBACK TO batch")
        raise
    finally:
        db.execute("RELEASE batch")
    return count
'''

_TESTS = '''import unittest
from cache import Cache

class TestCache(unittest.TestCase):
    def test_expiry(self):
        c = Cache()
        self.assertEqual(c.put("a", "x", 5, None, 0), 1)
        self.assertEqual(c.get("a", 4), (1, "x"))
        self.assertIsNone(c.get("a", 5))
        self.assertEqual(c.put("a", "y", 2, None, 6), 2)

    def test_overwrite(self):
        c = Cache()
        self.assertEqual(c.put("a", "x", 10, None, 0), 1)
        self.assertIsNone(c.put("a", "y", 1, 3, 0))
        self.assertEqual(c.put("a", "z", 2, 1, 1), 2)
        self.assertIsNone(c.get("a", 4))

    def test_contract(self):
        c = Cache()
        self.assertEqual(c.put("a", "x", 3, None, 0), 1)
        self.assertEqual(c.put("b", None, 3, None, 0), 1)
        self.assertEqual(c.get("b", 0), (1, None))
        class Tick(int):
            pass
        for invalid in (0, -1, True, Tick(1)):
            with self.assertRaises(ValueError):
                c.put("c", 1, invalid, None, 1)
'''


def test_stock_import_distinguishes_correct_repair_and_partial_repairs(monkeypatch):
    monkeypatch.syspath_prepend(str(_EVALS))
    from cases import coding_maintenance
    from eval_coding import run_checks

    repair = coding_maintenance.CASES[0]
    starter_rows, starter_stock = coding_maintenance._ROWS, coding_maintenance._STOCK

    def failures(rows, stock):
        result = run_checks(repair, {"rows.py": rows, "stock.py": stock})
        return {k for k, v in result.items() if v}

    assert starter_rows in repair["prompt"] and starter_stock in repair["prompt"]
    assert failures(starter_rows, starter_stock) == repair["checks"].keys()
    assert not failures(_ROWS, _STOCK)
    assert failures(_ROWS, _STOCK.replace("in events(lines)", "in list(events(lines))")) == {"stream-failure"}
    assert failures(_ROWS, _STOCK.replace("return count", "db.commit(); return count")) == {"nested-rollback"}
    assert failures(_ROWS, _STOCK.replace("if old != (sku, delta)", "if old[1] != delta")) == {"replays"}
    assert failures(_ROWS.replace("[0-9]", r"\\d"), _STOCK) == {"csv"}


def test_cache_tests_need_correctness_and_mutation_coverage(monkeypatch):
    monkeypatch.syspath_prepend(str(_EVALS))
    from cases.coding_maintenance import CASES
    from eval_coding import run_checks

    case = CASES[1]

    def check(tests):
        return run_checks(case, {"test_cache.py": tests})

    assert check(_TESTS) == dict.fromkeys(case["checks"], "")
    assert all(check("import unittest").values())
    assert all(check(_TESTS.replace("(1, None)", "(2, None)")).values())
    no_bool = check(_TESTS.replace("0, -1, True", "0, -1"))
    assert "missed defect: bool" in no_bool["contracts"]
    no_boundary = check(_TESTS.replace('self.assertIsNone(c.get("a", 5))', ""))
    assert "missed defect: boundary" in no_boundary["expiry"]
