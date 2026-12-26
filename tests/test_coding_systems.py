"""Verify the new systems challenges against trusted solutions and single defects."""

from pathlib import Path

import pytest

_WIRE = """class Decoder:
    def __init__(self):
        self.partial = None
        self.escape = False

    def feed(self, chunk):
        out = []
        for b in chunk:
            packet = self.partial
            if b == 126:
                if packet is not None and not self.escape and len(packet) >= 3:
                    size = packet[0] + 256 * packet[1]
                    if size == len(packet)-3 and sum(packet) % 256 == 0:
                        out.append(bytes(packet[2:-1]))
                self.partial = bytearray()
                self.escape = False
            elif packet is None:
                continue
            elif self.escape:
                if b not in (93, 94):
                    self.partial = None
                else:
                    packet.append(b ^ 32)
                self.escape = False
            elif b == 125:
                self.escape = True
            else:
                packet.append(b)
            if packet is not None and len(packet) > 4099:
                self.partial = None
        return out
"""

_CIRCUIT = """class Circuit:
    def __init__(self, n):
        self.links = [(x, 0) for x in range(n)]
        self.state = [(1, False)] * n
        self.history = []

    def root(self, x):
        parity = 0
        while self.links[x][0] != x:
            x, bit = self.links[x]
            parity ^= bit
        return x, parity

    def push(self, a, b, bit):
        x, left = self.root(a)
        y, right = self.root(b)
        if self.state[x][0] < self.state[y][0]:
            x, y = y, x
        self.history.append((x, y, self.state[x]))
        size, bad = self.state[x]
        delta = left ^ right ^ bit
        if x == y:
            self.state[x] = size, bad or delta
        else:
            self.links[y] = x, delta
            self.state[x] = size + self.state[y][0], bad or self.state[y][1]

    def pop(self):
        x, y, self_state = self.history.pop()
        self.state[x] = self_state
        self.links[y] = y, 0

    def relation(self, a, b):
        x, left = self.root(a)
        y, right = self.root(b)
        if x != y:
            return None
        return -1 if self.state[x][1] else left ^ right
"""


@pytest.mark.parametrize(("name", "source", "defect", "groups"), [
    ("wire.py", _WIRE, ("sum(packet) % 256 == 0", "True"),
     {"corruption-and-recovery", "noisy-stream"}),
    ("wire.py", _WIRE, ("len(packet) > 4099", "False"),
     {"corruption-and-recovery", "bounded-recovery"}),
    ("wire.py", _WIRE, ("out = []", "self.escape = False; out = []"), {"fragmentation"}),
    ("wire.py", _WIRE, ("bytes(packet[2:-1])", "packet[2:-1]"), {"fragmentation"}),
    ("circuit.py", _CIRCUIT, ("bad or delta", "False"),
     {"local-conflicts", "graph-oracle", "large-branches"}),
    ("circuit.py", _CIRCUIT, ("bad or delta", "delta"), {"undo-and-branch"}),
], ids=["checksum", "unbounded", "split-escape", "mutable-output", "ignored-conflict", "lost-conflict"])
def test_systems_checks(monkeypatch, name, source, defect, groups):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "evals"))
    from cases.coding_systems import CASES
    from eval_coding import run_checks

    case, = [item for item in CASES if item["files"] == [name]]
    assert run_checks(case, {name: source}) == {key: "" for key in case["checks"]}
    observed = run_checks(case, {name: source.replace(*defect)})
    assert groups <= {key for key, problem in observed.items() if "AssertionError" in problem}
