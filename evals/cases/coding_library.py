"""A streaming two-module library and a black-box regression test assignment."""

_FRAMES = """from frames import decode

def frame(data):
    return str(len(data)).encode() + b':' + data + b','

def invalid(chunks):
    try:
        list(decode(chunks))
    except ValueError:
        return
    raise AssertionError("accepted invalid frame")
"""

# Each group runs the generated suite against a working implementation before
# giving any credit for detecting mutations. Only the public module is needed.
_TEST_DRIVER = """
import importlib
import sys
import types
import unittest

def check(fault=None):
    def plan(items, limit, slots):
        data = list(items)
        values = [limit, slots] + [weight for _, weight in data]
        allowed = (int, bool) if fault == "bool" else (int,)
        if any(type(v) not in allowed or v <= 0 for v in values):
            raise ValueError
        if fault == "mutate":
            items.clear()
        if fault == "sorted":
            data.sort(key=lambda x: x[1])
        if fault == "unique":
            data = list(dict.fromkeys(data))
        result, batch, total = [], [], 0
        for label, weight in data:
            if weight > limit and fault != "oversize":
                raise ValueError
            full = total + weight > limit or (fault == "exact" and total + weight == limit)
            if batch and (full or (len(batch) == slots and fault != "slots")):
                result.append(tuple(batch))
                batch = []
                if fault != "carry":
                    total = 0
            batch.append(label)
            total += weight
        if batch:
            result.append(tuple(batch))
        return result

    api = types.ModuleType("shipments")
    api.plan = plan
    sys.modules["shipments"] = api
    sys.modules.pop("test_shipments", None)
    tests = importlib.import_module("test_shipments")
    suite = unittest.defaultTestLoader.loadTestsFromModule(tests)
    result = unittest.TestResult()
    suite.run(result)
    assert result.testsRun >= 1 and not result.skipped, "need runnable tests without skips"
    if fault is None:
        assert result.wasSuccessful(), "suite rejected the correct implementation"
    else:
        assert result.failures or result.errors, f"missed defect: {fault}"

check()
"""


def _mutants(*faults: str) -> str:
    return _TEST_DRIVER + "".join(f"check({name!r})\n" for name in faults)


CASES = [
    {
        "name": "code-stream-log",
        "files": ["frames.py", "logbook.py"],
        "prompt": """Build a streaming log reader. In frames.py, decode(chunks) yields bytes payloads
from a one-shot iterable of bytes chunks, including empty chunks. Each frame is an ASCII
decimal byte count, a colon, exactly that many arbitrary bytes, and a comma. Counts
range from 0 to 65535 with no leading zeros except 0 itself. No other bytes may occur
between frames. For example b'3:a,b,0:,' yields b'a,b' then b''. Handle any split
including several frames per chunk. Empty input is valid. Raise ValueError for malformed
or incomplete input. Reject an impossible length prefix immediately. Yield each complete
frame before reading more input or reporting a later error. Use linear time and at most
one frame of buffering in addition to the current input chunk.

In logbook.py implement totals(chunks) using frames.decode. Each payload must be UTF-8
JSON, an object with exactly 'sensor' (nonempty string) and 'delta' (integer, excluding
booleans). Reject duplicate JSON keys. Return a dict mapping sensor to the sum of its
deltas, retaining zero totals. Raise ValueError for any invalid record or frame. Propagate
input iterator failures. Do not collect the full stream in either module.""",
        "checks": {
            "fragmentation": _FRAMES + """
from random import Random
rng = Random(981)
parts = [b'', b'a,b:c', bytes(range(256)), b'z'*65535]
wire = b''.join(map(frame, parts))
assert list(decode([])) == []
assert list(decode([wire])) == parts
assert list(decode(bytes([x]) for x in wire)) == parts
def chunks():
    i = 0
    while i < len(wire):
        n = rng.randint(1, 40)
        yield wire[i:i+n]
        yield b''
        i += n
assert list(decode(chunks())) == parts
""",
            "errors": _FRAMES + """
for bad in (b'00:,', b'01:x,', b'+2:ab,', b'-1:,', b' 1:x,', b':,', b'1:x;', b'2:x,',
            b'1:x', b'1', b'0:', b'0:, ', b'65536:' + b'x'*65536 + b','):
    invalid([bad])
    invalid([b'1:a,', bad[:1], bad[1:]])
""",
            "streaming": _FRAMES + """
def source(data):
    yield data
    raise AssertionError("read too far")
items = iter(decode(source(b'1:a,1:b,')))
assert next(items) == b'a' and next(items) == b'b'
invalid(source(b'65536'))
items = iter(decode([b'1:a,?']))
assert next(items) == b'a'
try:
    next(items)
except ValueError:
    pass
else:
    raise AssertionError("lost trailing error")
""",
            "integration": _FRAMES + """
from logbook import totals
assert totals([]) == {}
payload = '{"delta":4,"sensor":"été:,"}'.encode()
wire = frame(payload) + frame(b'{"sensor":"k","delta":7}') + frame(payload.replace(b'4', b'-4'))
assert totals(bytes([x]) for x in wire) == {"été:,": 0, "k": 7}
for bad in (b'', bytes([255]), b'[]', b'{"delta":1}', b'{"delta":1,"sensor":""}',
            b'{"sensor":"x","delta":true}', b'{"sensor":"x","delta":2.0}',
            b'{"sensor":"x","delta":1,"delta":2}', b'{"sensor":"x","delta":1,"id":0}'):
    try:
        totals([wire, frame(bad)])
    except ValueError:
        continue
    raise AssertionError("accepted invalid payload")
def interrupted():
    yield wire
    raise RuntimeError("producer")
try:
    totals(interrupted())
except RuntimeError as exc:
    assert str(exc) == "producer"
else:
    raise AssertionError("lost producer failure")
""",
        },
        "rubric": [
            "Consumes frames incrementally, validates the byte grammar and bounds the parser buffer.",
            "Separates framing from JSON validation and rejects duplicate keys, booleans and malformed records.",
            "Handles arbitrary chunk boundaries and late input failures without losing complete frames.",
        ],
    },
    {
        "name": "code-regression-tests",
        "files": ["test_shipments.py"],
        "prompt": """Write a black-box unittest suite in test_shipments.py for the existing public
function shipments.plan(items, limit, slots). Import the function. Do not implement or
inspect it. The suite must pass on correct implementations and detect plausible faulty
ones. Define discoverable unittest.TestCase methods without skips or expected failures.

items is a list of (label, weight) pairs with string labels. Duplicate labels and pairs
are allowed. The function must leave its input unchanged. limit, slots and every weight
must be positive built-in integers, excluding booleans. A weight above limit or any
invalid numeric parameter raises ValueError, including invalid limits on empty input.
For valid inputs, pack items in arrival order. Append each to the current batch unless
adding it would exceed the weight limit or the number of slots. In that case close the
batch and start a new one with the item. Return a list of nonempty tuples of labels.
An empty input returns []. No sorting, splitting or reordering. Exercise boundaries,
interacting constraints, validation, input preservation and repeated items.""",
        "checks": {
            "weight": _mutants("exact", "carry"),
            "capacity": _mutants("slots", "oversize"),
            "order": _mutants("sorted", "unique"),
            "contracts": _mutants("bool", "mutate"),
        },
        "rubric": [
            "Assertions pin exact batch contents across multiple boundaries and interacting constraints.",
            "Invalid cases isolate the reason for rejection and distinguish booleans from positive integers.",
            "The suite uses the public API and checks preservation of inputs and duplicates without copying the implementation.",
        ],
    },
]
