"""Repair a streaming import and catch defects in a versioned cache."""

_ROWS = '''def events(lines):
    next(lines)
    for line in lines:
        event, sku, change = line.strip().split(",")
        yield event, sku, int(change)
'''

_STOCK = '''from rows import events

def ingest(db, lines):
    count = 0
    with db:
        for event, sku, change in events(iter(lines)):
            db.execute("INSERT OR IGNORE INTO log VALUES (?, ?, ?)", (event, sku, change))
            db.execute("UPDATE stock SET qty=qty+? WHERE sku=?", (change, sku))
            count += 1
    return count
'''

_DB = r'''import sqlite3
from stock import ingest

db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE log(event TEXT PRIMARY KEY, sku TEXT, delta INTEGER);
CREATE TABLE stock(sku TEXT PRIMARY KEY, qty INTEGER);
INSERT INTO stock VALUES ('A', 4);
""")
def snapshot():
    return (db.execute("SELECT * FROM log ORDER BY event").fetchall(),
            db.execute("SELECT * FROM stock ORDER BY sku").fetchall())

def load(*rows):
    return ingest(db, iter(["event,sku,delta\n", *(r + "\n" for r in rows)]))

def set_quantity(qty):
    db.execute("UPDATE stock SET qty=? WHERE sku='A'", (qty,))
'''


_CACHE = """
import importlib
import sys
import types
import unittest

def check(fault=None):
    class Cache:
        def __init__(self):
            self.entries = {}
            self.versions = {}

        def get(self, key, now):
            if key not in self.entries:
                return None
            version, value, deadline, ttl = self.entries[key]
            if now > deadline or (now == deadline and fault != "boundary"):
                del self.entries[key]
                if fault == "recycle":
                    del self.versions[key]
                return None
            if fault == "refresh":
                self.entries[key] = (version, value, now + ttl, ttl)
            if fault == "falsy" and not value:
                return None
            return version, value

        def put(self, key, value, ttl, expected, now):
            allowed = (int, bool) if fault == "bool" else (int,)
            if type(ttl) not in allowed or ttl <= 0:
                raise ValueError
            current = self.get(key, now)
            version = current[0] if current else None
            if expected != version and fault != "ignore":
                if fault == "burn":
                    self.versions[key] = self.versions.get(key, 0) + 1
                return None
            if fault == "global":
                new = max(self.versions.values(), default=0) + 1
            else:
                new = self.versions.get(key, 0) + 1
            self.versions[key] = new
            if fault == "old-ttl" and current:
                ttl = self.entries[key][3]
            self.entries[key] = (new, value, now + ttl, ttl)
            return new

    api = types.ModuleType("cache")
    api.Cache = Cache
    sys.modules["cache"] = api
    sys.modules.pop("test_cache", None)
    suite = unittest.defaultTestLoader.loadTestsFromModule(importlib.import_module("test_cache"))
    result = unittest.TestResult()
    suite.run(result)
    assert result.testsRun and not (result.skipped or result.expectedFailures or result.unexpectedSuccesses)
    if fault is None:
        assert result.wasSuccessful(), "suite rejected the correct cache"
    else:
        assert result.failures or result.errors, f"missed defect: {fault}"

check()
"""


def _variants(*faults: str) -> str:
    return _CACHE + "".join(f"check({name!r})\n" for name in faults) + "check()\n"


CASES = [
    {
        "name": "code-stock-import",
        "files": ["rows.py", "stock.py"],
        "prompt": """Repair both modules for an inventory service. Keep the public APIs.
rows.events(lines) yields (event, sku, delta) tuples from a one-shot iterable of CSV text
lines with line endings. Parse with the standard excel dialect in strict mode, including
quoted commas and multiline fields. Require the header event,sku,delta in that order and
exactly three fields per record. Preserve event and sku verbatim as nonempty strings.
Delta is an optional + or - followed by 1 to 6 ASCII digits. Leading zeros are fine.
Yield it as a nonzero integer. Raise ValueError for any malformed CSV or invalid record,
including a missing header. Yield each row before reading the next record.

stock.ingest(db, lines) uses events to apply each record before reading the next.
db is a sqlite3 connection with default settings and these existing tables
    log(event TEXT PRIMARY KEY, sku TEXT, delta INTEGER)
    stock(sku TEXT PRIMARY KEY, qty INTEGER)
For each new event, record it in log and add delta to the sku's quantity (initially
zero if absent). Keep zero balances. If the result would be negative raise ValueError.
Ignore any replay of an event with the same sku and numeric delta, even within a batch.
A conflicting replay raises ValueError. Return the number of newly recorded events.

Make each import atomic. With no active transaction commit on success and leave no open
transaction on failure. Inside an existing transaction preserve the caller's pending
changes and leave it open on either outcome. On any error undo the whole import and
propagate the exception, including producer and database exceptions. Keep db usable.
Do not collect the input or copy the tables. Use parameterized SQL for data values.

Existing rows.py
""" + _ROWS + "\nExisting stock.py\n" + _STOCK,
        "checks": {
            "csv": r'''from rows import events

header = "event,sku,delta\r\n"
def source():
    yield header
    yield 'e1,"a,\n'
    yield 'b",+00012\r\n'
    yield 'bad,"open,2\n'

stream = iter(events(source()))
assert next(stream) == ("e1", "a,\nb", 12)
try:
    next(stream)
except ValueError:
    pass
else:
    raise AssertionError("accepted unterminated quote")
assert list(events([header])) == []
assert list(events([header, ' a ,"b""c",-999999\n'])) == [(' a ', 'b"c', -999999)]
for lines in ([], ["sku,event,delta\n"], *([header, row + "\n"] for row in (
    "", "a,b", "a,b,1,d", "a,,1", ",b,1", "a,b,+0", "a,b,0000001",
    "a,b,1_2", "a,b, 3", "a,b,\u0662", "a,b,3.0",
))):
    try:
        list(events(iter(lines)))
    except ValueError:
        continue
    raise AssertionError(lines)
''',
            "replays": _DB + r'''
assert load() == 0 and not db.in_transaction
assert load("a,A,-4", "a,A,-04", 'b,"B\'s,bin",+3') == 2
assert load('b,"B\'s,bin",3', "a,A,-4") == 0
assert snapshot() == ([("a","A",-4), ("b","B's,bin",3)], [("A",0), ("B's,bin",3)])
assert not db.in_transaction
before = snapshot()
for invalid in ("a,A,4", "b,C,3", "c,A,-1", "d,C,-1"):
    try:
        load(invalid, "e,A,8")
    except ValueError:
        assert snapshot() == before and not db.in_transaction
    else:
        raise AssertionError(invalid)
''',
            "nested-rollback": _DB + '''
original = snapshot()
set_quantity(6)
pending = snapshot()
for invalid in ("f,A,3", "bad", "g,A,-9"):
    try:
        load("f,A,2", invalid)
    except ValueError:
        assert db.in_transaction and snapshot() == pending
    else:
        raise AssertionError(invalid)
assert load("f,A,2") == 1
assert db.in_transaction and snapshot() == ([("f","A",2)], [("A",8)])
db.rollback()
assert snapshot() == original
''',
            "stream-failure": _DB + r'''
before = snapshot()
def source():
    yield "event,sku,delta\n"
    yield "f,B,3\n"
    assert snapshot() == ([("f","B",3)], [("A",4), ("B",3)]), "read ahead or lost update"
    raise OSError("feed unavailable")

try:
    ingest(db, source())
except OSError as exc:
    assert str(exc) == "feed unavailable"
else:
    raise AssertionError("lost producer exception")
assert snapshot() == before and not db.in_transaction
db.execute("""CREATE TRIGGER reject BEFORE INSERT ON log WHEN NEW.event='bad'
              BEGIN SELECT RAISE(ABORT,'feed rejected'); END""")
try:
    load("f,A,3", "bad,A,2")
except sqlite3.IntegrityError:
    assert snapshot() == before and not db.in_transaction
else:
    raise AssertionError("lost database exception")
assert load("f,A,3") == 1
''',
        },
        "rubric": [
            "Reads strict CSV lazily, preserving quoted text and validating exact integer syntax.",
            "Distinguishes no-op replays from conflicts and prevents overdraw in arrival order.",
            "Isolates rollback from caller transactions even on late feed and database errors.",
        ],
    },
    {
        "name": "code-cache-tests",
        "files": ["test_cache.py"],
        "prompt": """Write a black-box unittest suite in test_cache.py for cache.Cache.
Import the class and call only its public API. Do not implement or inspect the cache.
Define discoverable unittest.TestCase methods without skips or expected failures.
They must pass on correct implementations and catch subtle defects in the contract.

Each Cache() starts empty and independent. Keys are strings, values may be any Python
value including None. Explicit now arguments are nondecreasing integer ticks per
instance. get(key, now) returns None for absent or expired keys and (version, value)
otherwise. Reading never changes the expiry time.
put(key, value, ttl, expected, now) first validates ttl. It must be a positive built-in
integer excluding booleans. Invalid ttl raises ValueError without changing state.
Expected is either a positive version integer or None. A write succeeds only when
expected equals the current live version, or when expected is None and no live entry
exists. Otherwise it returns None and changes nothing. Success returns a new version,
starting at 1 and advancing by exactly one per successful write to that key, even
across expiry. Each success replaces the value and sets expiry to now + ttl.
At the expiry tick itself the entry is already absent. Exercise interactions between
expiry, overwrites, conditional writes, validation, falsy values and different keys.""",
        "checks": {
            "expiry": _variants("boundary", "refresh"),
            "overwrite": _variants("old-ttl", "ignore"),
            "versions": _variants("burn", "recycle"),
            "contracts": _variants("global", "falsy", "bool"),
        },
        "rubric": [
            "Checks exact deadlines, reads near expiry and writes that replace the prior TTL.",
            "Pins per-key version sequences across stale writes, expiration and recreation.",
            "Covers independent keys, falsy values and invalid TTLs without inspecting internals.",
        ],
    },
]
