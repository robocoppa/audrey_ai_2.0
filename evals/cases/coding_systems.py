"""Incremental binary decoding and reversible graph constraints."""

_WIRE = """from wire import Decoder

def raw(data):
    body = len(data).to_bytes(2, 'little') + data
    return body + bytes([-sum(body) % 256])

def stuff(body):
    return body.replace(b'}', b'}]').replace(b'~', b'}^')

def frame(data):
    return stuff(raw(data))
"""

CASES = [
    {
        "name": "code-wire-resync",
        "files": ["wire.py"],
        "prompt": """Implement wire.Decoder() for a continuous byte stream from a noisy sensor.
feed(chunk) takes bytes and returns a list of bytes payloads completed in this call,
in order. Accept arbitrary splits, empty inputs and multiple frames per chunk.
Instances are independent.

Discard everything before the first 0x7E delimiter. Each pair of consecutive
delimiters bounds one candidate. The closing delimiter doubles as the next opening
delimiter, even after invalid data. An empty candidate is ignored. A delimiter
ALWAYS takes priority, even immediately after an escape byte.

Within a candidate, decode the byte pairs 7D 5D and 7D 5E (hex) as single bytes
7D and 7E respectively. A dangling 7D or any other escape is invalid. Unescaped
5D and 5E are ordinary data. After unescaping, require exactly two little-endian
length bytes, that many arbitrary payload bytes (0 through 4096), then one checksum
byte. The sum of all unescaped bytes including length and checksum must be divisible
by 256. Drop invalid candidates silently and recover at the next delimiter.

Emit nothing for a candidate until its closing delimiter arrives. Retain partial
state across calls. Process in linear time with bounded buffering even for an
endless malformed candidate (under 1 MiB retained Python allocations per decoder).""",
        "checks": {
            "fragmentation": _WIRE + """
data = [b'', b'~}]^', bytes(range(256)), b'q'*125, b'~'*126]
wire = b'~' + b'~'.join(map(frame, data)) + b'~'
for split in range(len(wire)+1):
    d = Decoder()
    out = d.feed(wire[:split])
    completed = max(wire[:split].count(b'~') - 1, 0)
    assert isinstance(out, list) and out == data[:completed]
    assert d.feed(b'') == []
    payloads = out + d.feed(wire[split:])
    assert payloads == data and all(isinstance(payload, bytes) for payload in payloads)
a, b = Decoder(), Decoder()
assert a.feed(b'~' + frame(b'a')) == []
assert b.feed(wire) == data
assert a.feed(b'~') == [b'a']
""",
            "corruption-and-recovery": _WIRE + """
good = frame(b'OK')
# A permissive XOR decoder would treat 7D 61 as 'A' and accept a valid checksum.
bad = [b'', b'}', b'abc}', b'}~', b'}a', frame(b'A').replace(b'A', b'}a'),
       good[:-1], good+b'x', good+b'}', stuff(raw(b'OK')[:-1]+b'!'), frame(b'x'*4097)]
for part in bad:
    d = Decoder()
    assert d.feed(good+b'~'+part) == []
    assert d.feed(b'~'+good+b'~') == [b'OK'], part[:30]
assert Decoder().feed(b'~'+frame(b'~'*4096)+b'~') == [b'~'*4096]
""",
            "noisy-stream": _WIRE + """
import re
from random import Random

def reference(candidate):
    if re.search(rb'}(?!\\x5d|\\x5e)', candidate):
        return []
    packet = candidate.replace(b'}^', b'~').replace(b'}]', b'}')
    if (3 <= len(packet) <= 4099 and sum(packet) % 256 == 0
            and int.from_bytes(packet[:2], 'little') == len(packet)-3):
        return [packet[2:-1]]
    return []

rng = Random(1486)
parts = []
for _ in range(500):
    packet = bytearray(frame(rng.randbytes(rng.randrange(250))))
    if rng.randrange(2):
        packet[rng.randrange(len(packet))] = rng.randrange(256)
    parts.append(bytes(packet))
stream = b'~'.join(parts)
d, pos, pending = Decoder(), 0, None
while pos < len(stream):
    size = rng.randrange(1, 560)
    chunk = stream[pos:pos+size]
    pos += size
    split = chunk.split(b'~')
    expected = []
    if pending is not None:
        pending += split[0]
    for fragment in split[1:]:
        if pending is not None:
            expected.extend(reference(pending))
        pending = fragment
    assert d.feed(chunk) == expected
""",
            "bounded-recovery": _WIRE + """
import tracemalloc

tracemalloc.start()
d = Decoder()
assert d.feed(b'~') == []
for _ in range(256):
    assert d.feed(bytes(8192)) == []
assert tracemalloc.get_traced_memory()[0] < 1024**2, "retained unbounded input"
tracemalloc.stop()
assert d.feed(b'~'+frame(b'back')+b'~') == [b'back']
""",
        },
        "rubric": [
            "Tracks synchronization, escapes and completion across chunk boundaries.",
            "Rejects invalid encodings, length mismatches and damaged checksums without losing the next frame.",
            "Keeps bounded state and processes each byte in amortized constant time.",
        ],
    },
    {
        "name": "code-reversible-circuit",
        "files": ["circuit.py"],
        "prompt": """Implement circuit.Circuit(n) for interactive debugging of n binary signals
numbered 0 through n-1. Start with no constraints. Provide three instance methods.
Inputs always have valid indices and bits. Operations arrive online.

push(a, b, bit) records a wire requiring signal[a] XOR signal[b] == bit.
Record every wire, including redundant, parallel, contradictory and self wires.
pop() removes exactly the most recently pushed remaining wire. Raise IndexError
if none remain. Both update methods return None on success.

relation(a, b) queries the current undirected graph of wires. Return None if a and b
are disconnected, even if one or both components are inconsistent. Otherwise return
-1 if their connected component has no assignment satisfying every wire. In a
consistent component return the implied XOR, 0 or 1. Include self queries.

Support up to 100,000 signals and 200,000 operations in O(log n) amortized time
per operation or better and O(n + active wires) storage. Undo must work across
interleaved queries, conflicts and new branches of edits.""",
        "checks": {
            "local-conflicts": """from circuit import Circuit
c = Circuit(5)
assert c.relation(2, 2) == 0
assert c.push(1, 0, 1) is None
c.push(1, 2, 1)
assert c.relation(2, 0) == 0
c.push(0, 2, 1)
assert c.relation(0, 1) == c.relation(2, 2) == -1
c.push(3, 4, 1)
assert c.relation(3, 4) == 1
assert c.relation(1, 3) is None
c.push(4, 4, 1)
assert c.relation(1, 3) is None
c.push(3, 0, 0)
assert c.relation(2, 4) == -1
assert c.pop() is None
assert c.relation(2, 4) is None and c.relation(3, 4) == -1
""",
            "undo-and-branch": """from circuit import Circuit
c = Circuit(4)
for bit in (0, 0, 1, 1, 0):
    c.push(0, 1, bit)
assert c.relation(1, 0) == -1
for expected in (-1, -1, 0, 0, None):
    c.pop()
    assert c.relation(1, 0) == expected
try:
    c.pop()
except IndexError:
    pass
else:
    raise AssertionError('empty stack')
c.push(0, 1, 0)
c.push(2, 3, 1)
for bit in range(2):
    c.push(0, 2, bit)
    assert c.relation(1, 3) == 1-bit
    c.pop()
    assert c.relation(1, 3) is None
""",
            "graph-oracle": """from circuit import Circuit
from random import Random

def oracle(start, end):
    # Enumerate assignments only on the queried component.
    component = {start}
    for _ in range(n):
        for a, b, _ in active:
            if a in component or b in component:
                component.update((a, b))
    if end not in component:
        return None
    for mask in range(1 << n):
        def diff(a, b):
            return ((mask >> a) ^ (mask >> b)) & 1
        if all(diff(a,b) == bit for a,b,bit in active if a in component):
            return diff(start, end)
    return -1

n = 6
rng, c, active = Random(524), Circuit(n), []
for i in range(800):
    if not active or (len(active) < 12 and rng.randrange(2)):
        wire = rng.randrange(n), rng.randrange(n), rng.randrange(2)
        active.append(wire)
        c.push(*wire)
    else:
        active.pop()
        c.pop()
    for _ in range(3):
        x, y = rng.randrange(n), rng.randrange(n)
        assert c.relation(x, y) == oracle(x, y), (active, x, y)
""",
            "large-branches": """from circuit import Circuit
n = 24000
c = Circuit(n)
for i in range(1, n):
    c.push(i, i-1, 1)
for i in range(n):
    c.push(i, 0, (i & 1) ^ 1)
    assert c.relation(n-1, 1) == -1
    c.pop()
    assert c.relation(i, n-1) == 1 - (i & 1)
""",
        },
        "rubric": [
            "Maintains XOR relationships and isolates contradictions to connected components.",
            "Restores prior state on every pop, including redundant and conflicting wires.",
            "Handles deep online edit histories without rebuilding or traversing the graph per operation.",
        ],
    },
]
