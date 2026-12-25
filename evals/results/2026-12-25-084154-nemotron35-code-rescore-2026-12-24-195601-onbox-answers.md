# eval run — 2026-12-25-084154-nemotron35-code-rescore-2026-12-24-195601-onbox-answers

96 cases, 56 passed all applicable checks. Each section is one case (structural header + answer body).

---

## code-chip-maze [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  total:295.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:—  test_ties-and-validation:—  test_exhaustive-routes:—  test_large-maps:—
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=length, prompt_tokens=283, output_tokens=32485, load_s=0.00229027, prompt_eval_s=0.440222, eval_s=294.440846, provider_total_s=294.99809208
- code: No complete submission to test

(no answer body)

---

## code-build-schedule [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:120.9s  total:124.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=321, output_tokens=18301, load_s=0.002906619, prompt_eval_s=0.454307, eval_s=123.62788, provider_total_s=124.316180955
- code: 4/4 groups passed

# scheduler.py
import heapq
from collections import deque


def schedule(jobs, workers):
    if workers < 1:
        raise ValueError("workers must be a positive integer")

    # Validate that every prerequisite exists (do not mutate jobs).
    for name, (_, prereqs) in jobs.items():
        for p in prereqs:
            if p not in jobs:
                raise ValueError(f"Missing dependency: {p}")

    # Build graph structures.
    duration = {}
    dependents = {name: [] for name in jobs}
    in_degree = {name: 0 for name in jobs}

    for name, (dur, pre_list) in jobs.items():
        duration[name] = dur
        seen = set()
        for p in pre_list:
            if p not in seen:
                seen.add(p)
                dependents[p].append(name)
                in_degree[name] += 1

    # Topological sort (Kahn's algorithm) to detect cycles and order nodes.
    topo_order = []
    queue = deque(name for name in jobs if in_degree[name] == 0)
    remaining = in_degree.copy()

    while queue:
        node = queue.popleft()
        topo_order.append(node)
        for dep in dependents[node]:
            remaining[dep] -= 1
            if remaining[dep] == 0:
                queue.append(dep)

    if len(topo_order) != len(jobs):
        raise ValueError("Cycle detected in job dependencies")

    # Static priority: longest path to a sink, computed in reverse topo order.
    priority = {}
    for node in reversed(topo_order):
        best = 0
        for dep in dependents[node]:
            if priority[dep] > best:
                best = priority[dep]
        priority[node] = duration[node] + best

    # Event-driven simulation.
    ready = []  # min-heap of (-priority, name)
    prereq_count = in_degree.copy()

    for name in jobs:
        if prereq_count[name] == 0:
            heapq.heappush(ready, (-priority[name], name))

    worker_job = [None] * workers
    free_workers = list(range(workers))
    heapq.heapify(free_workers)

    running = []  # min-heap of (finish_time, job_name, worker_id)
    results = []
    time = 0

    while ready or running:
        if running:
            time = running[0][0]

        # Process ALL completions at the current time.
        while running and running[0][0] == time:
            _, job_name, worker_id = heapq.heappop(running)
            worker_job[worker_id] = None
            heapq.heappush(free_workers, worker_id)
            for dep in dependents[job_name]:
                prereq_count[dep] -= 1
                if prereq_count[dep] == 0:
                    heapq.heappush(ready, (-priority[dep], dep))

        # Fill free workers in increasing ID order, best ready job each.
        while free_workers and ready:
            worker_id = heapq.heappop(free_workers)
            _, job_name = heapq.heappop(ready)
            start_time = time
            finish_time = time + duration[job_name]
            worker_job[worker_id] = job_name
            heapq.heappush(running, (finish_time, job_name, worker_id))
            results.append((job_name, worker_id, start_time, finish_time))

    return results

---

## code-stream-log [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:215.4s  total:220.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_errors:✅  test_streaming:✅  test_integration:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=353, output_tokens=32389, load_s=0.002918897, prompt_eval_s=0.476519, eval_s=219.398135, provider_total_s=220.054869668
- code: 4/4 groups passed · split by filename comments

# frames.py
def decode(chunks):
    """Yield payload bytes from a one-shot iterable of bytes chunks.

    Each frame is an ASCII decimal byte count, a colon, exactly that many
    arbitrary bytes, and a comma. Counts range from 0 to 65535 with no
    leading zeros except ``0`` itself.
    """
    buf = bytearray()
    pos = 0
    state = "LEN"  # "LEN", "PAY", or "COMMA"
    count = 0
    payload = b""
    iterator = iter(chunks)

    while True:
        # Compact consumed prefix to keep memory bounded.
        if pos > 0 and pos > len(buf) // 2:
            buf = buf[pos:]
            pos = 0

        while True:
            if state == "LEN":
                colon_idx = buf.find(b":", pos)
                if colon_idx != -1:
                    digits = bytes(buf[pos:colon_idx])
                    if not digits:
                        raise ValueError("empty length prefix")
                    if any(c < 48 or c > 57 for c in digits):
                        raise ValueError("non-digit in length prefix")
                    if len(digits) > 5:
                        raise ValueError("length prefix too long")
                    if digits[0] == 48 and len(digits) > 1:
                        raise ValueError("leading zero in length prefix")
                    count = int(digits)
                    if count > 65535:
                        raise ValueError("length out of range")
                    pos = colon_idx + 1
                    state = "PAY"
                    continue
                # No colon yet: validate whatever digits are present.
                segment = bytes(buf[pos:])
                if segment:
                    if any(c < 48 or c > 57 for c in segment):
                        raise ValueError("non-digit in length prefix")
                    if len(segment) > 5:
                        raise ValueError("length prefix too long")
                    if segment[0] == 48 and len(segment) > 1:
                        raise ValueError("leading zero in length prefix")
                    if len(segment) == 5:
                        value = int(segment)
                        if value > 65535:
                            raise ValueError("length out of range")
                # Incomplete length prefix: wait for more input.
                break
            elif state == "PAY":
                if len(buf) - pos >= count:
                    payload = bytes(buf[pos:pos + count])
                    pos += count
                    state = "COMMA"
                    continue
                # Incomplete payload: wait for more input.
                break
            else:  # state == "COMMA"
                if pos < len(buf):
                    if buf[pos] == 44:  # ","
                        pos += 1
                        state = "LEN"
                        yield payload
                        continue
                    raise ValueError("missing comma after payload")
                # Incomplete frame: wait for the comma.
                break

        # Need more input to continue.
        try:
            chunk = next(iterator)
        except StopIteration:
            if state in ("PAY", "COMMA"):
                raise ValueError("incomplete payload")
            if state == "LEN":
                if pos == len(buf):
                    return  # clean end of input
                raise ValueError("incomplete length prefix")
            raise ValueError("unknown parse state")
        buf.extend(chunk)

# logbook.py
import json

from frames import decode


def _reject_duplicate_keys(pairs):
    seen = set()
    for key, _value in pairs:
        if key in seen:
            raise ValueError("duplicate JSON key")
        seen.add(key)
    return dict(pairs)


def totals(chunks):
    """Return a dict mapping sensor names to the sum of their deltas.

    Each frame payload must be UTF-8 JSON with exactly the keys ``sensor``
    (nonempty string) and ``delta`` (integer, not bool).
    """
    result = {}
    for payload in decode(chunks):
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("payload is not valid UTF-8") from exc
        record = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
        if not isinstance(record, dict):
            raise ValueError("JSON payload is not an object")
        if set(record.keys()) != {"sensor", "delta"}:
            raise ValueError("JSON object must have exactly 'sensor' and 'delta'")
        sensor = record["sensor"]
        delta = record["delta"]
        if not isinstance(sensor, str) or len(sensor) == 0:
            raise ValueError("'sensor' must be a nonempty string")
        if not isinstance(delta, int) or isinstance(delta, bool):
            raise ValueError("'delta' must be an integer, not a boolean")
        result[sensor] = result.get(sensor, 0) + delta
    return result

---

## code-regression-tests [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:68.5s  total:75.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:✅  test_capacity:✅  test_order:✅  test_contracts:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=303, output_tokens=13415, load_s=0.00225655, prompt_eval_s=0.309317, eval_s=74.466196, provider_total_s=75.009212922
- code: 4/4 groups passed

# test_shipments.py
import unittest
from shipments import plan


class TestShipmentsPlan(unittest.TestCase):

    def test_empty_input_returns_empty_list(self):
        self.assertEqual(plan([], 10, 3), [])

    def test_empty_input_invalid_limit_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([], 0, 3)
        with self.assertRaises(ValueError):
            plan([], -1, 3)
        with self.assertRaises(ValueError):
            plan([], 10.5, 3)
        with self.assertRaises(ValueError):
            plan([], True, 3)
        with self.assertRaises(ValueError):
            plan([], "10", 3)

    def test_empty_input_invalid_slots_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([], 10, 0)
        with self.assertRaises(ValueError):
            plan([], 10, -1)
        with self.assertRaises(ValueError):
            plan([], 10, 2.5)
        with self.assertRaises(ValueError):
            plan([], 10, False)
        with self.assertRaises(ValueError):
            plan([], 10, "3")

    def test_single_item_returns_one_batch(self):
        self.assertEqual(plan([("A", 3)], 10, 5), [("A",)])

    def test_multiple_items_fit_single_batch(self):
        self.assertEqual(
            plan([("A", 2), ("B", 3), ("C", 4)], 10, 5),
            [("A", "B", "C")]
        )

    def test_weight_limit_forces_new_batch(self):
        self.assertEqual(
            plan([("A", 2), ("B", 3), ("C", 2)], 5, 10),
            [("A", "B"), ("C",)]
        )

    def test_slots_limit_forces_new_batch(self):
        self.assertEqual(
            plan([("A", 1), ("B", 1), ("C", 1)], 10, 2),
            [("A", "B"), ("C",)]
        )

    def test_weight_fits_but_slots_full_forces_new_batch(self):
        self.assertEqual(
            plan([("A", 2), ("B", 2), ("C", 1)], 5, 2),
            [("A", "B"), ("C",)]
        )

    def test_weight_exceeds_but_slots_available_forces_new_batch(self):
        self.assertEqual(
            plan([("A", 3), ("B", 3)], 5, 10),
            [("A",), ("B",)]
        )

    def test_weight_exactly_equal_to_limit_fits(self):
        self.assertEqual(
            plan([("A", 5), ("B", 5)], 5, 5),
            [("A",), ("B",)]
        )

    def test_item_weight_above_limit_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("A", 6)], 5, 10)

    def test_duplicate_labels_preserved(self):
        self.assertEqual(
            plan([("A", 2), ("A", 2), ("B", 2)], 6, 5),
            [("A", "A", "B")]
        )

    def test_duplicate_pairs_preserved(self):
        self.assertEqual(
            plan([("A", 2), ("A", 2)], 5, 5),
            [("A", "A")]
        )

    def test_arrival_order_preserved(self):
        self.assertEqual(
            plan([("C", 1), ("A", 1), ("B", 1)], 10, 5),
            [("C", "A", "B")]
        )

    def test_input_list_unchanged(self):
        items = [("A", 2), ("B", 3), ("C", 1)]
        original = list(items)
        plan(items, 10, 5)
        self.assertEqual(items, original)
        self.assertEqual(len(items), len(original))

    def test_limit_must_be_positive_int_not_bool(self):
        with self.assertRaises(ValueError):
            plan([], True, 3)
        with self.assertRaises(ValueError):
            plan([("A", 1)], True, 3)

    def test_slots_must_be_positive_int_not_bool(self):
        with self.assertRaises(ValueError):
            plan([], 10, True)
        with self.assertRaises(ValueError):
            plan([("A", 1)], 10, True)

    def test_weight_must_be_positive_int_not_bool(self):
        with self.assertRaises(ValueError):
            plan([("A", True)], 10, 3)
        with self.assertRaises(ValueError):
            plan([("A", False)], 10, 3)

    def test_numeric_parameters_must_be_ints(self):
        with self.assertRaises(ValueError):
            plan([], 5.0, 3)
        with self.assertRaises(ValueError):
            plan([], 10, 3.0)
        with self.assertRaises(ValueError):
            plan([("A", 1.5)], 10, 3)

    def test_zero_or_negative_limit_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([], 0, 3)
        with self.assertRaises(ValueError):
            plan([], -1, 3)

    def test_zero_or_negative_slots_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([], 10, 0)
        with self.assertRaises(ValueError):
            plan([], 10, -5)

    def test_zero_or_negative_weight_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("A", 0)], 10, 3)
        with self.assertRaises(ValueError):
            plan([("A", -1)], 10, 3)

    def test_returns_list_of_nonempty_tuples(self):
        result = plan([("A", 1), ("B", 2), ("C", 3)], 10, 5)
        self.assertIsInstance(result, list)
        for batch in result:
            self.assertIsInstance(batch, tuple)
            self.assertGreater(len(batch), 0)

    def test_slots_of_one_puts_each_item_in_own_batch(self):
        self.assertEqual(
            plan([("A", 1), ("B", 1), ("C", 1)], 10, 1),
            [("A",), ("B",), ("C",)]
        )

    def test_interacting_constraints_sequential_packing(self):
        self.assertEqual(
            plan([("A", 2), ("B", 1), ("C", 2), ("D", 1)], 4, 2),
            [("A", "B"), ("C", "D")]
        )

    def test_large_limit_keeps_all_items_in_one_batch(self):
        self.assertEqual(
            plan([("A", 1), ("B", 2), ("C", 3)], 100, 10),
            [("A", "B", "C")]
        )


if __name__ == "__main__":
    unittest.main()

---

## code-batch-fetch [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:138.8s  total:140.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:❌
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=328, output_tokens=19337, load_s=0.00341852, prompt_eval_s=0.325954, eval_s=139.784416, provider_total_s=140.292592027
- code: 3/4 groups passed · cancellation: raise TimeoutError from exc_val TimeoutError

# batch.py
import asyncio

async def load_many(fetch, keys, limit=4):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    keys = list(keys)

    distinct_keys = []
    positions = {}
    for index, key in enumerate(keys):
        if key not in positions:
            positions[key] = []
            distinct_keys.append(key)
        positions[key].append(index)

    semaphore = asyncio.Semaphore(limit)

    async def fetch_key(key):
        async with semaphore:
            try:
                return await fetch(key)
            except TimeoutError:
                return await fetch(key)

    tasks = {key: asyncio.create_task(fetch_key(key)) for key in distinct_keys}

    try:
        await asyncio.gather(*tasks.values(), return_exceptions=True)
    except asyncio.CancelledError:
        for task in tasks.values():
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
        raise

    for task in tasks.values():
        if task.cancelled():
            for remaining in tasks.values():
                if not remaining.done():
                    remaining.cancel()
            await asyncio.gather(*tasks.values(), return_exceptions=True)
            raise task.exception()

    values = {}
    for key, task in tasks.items():
        if task.exception() is None:
            values[key] = task.result()
        else:
            values[key] = None

    output = [None] * len(keys)
    for key, indices in positions.items():
        value = values[key]
        for index in indices:
            output[index] = value
    return output

---

## code-profile-merge [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  total:234.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:—  test_inheritance:—  test_graph-errors:—  test_deep-chain:—
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=length, prompt_tokens=497, output_tokens=32271, load_s=0.002480297, prompt_eval_s=0.603212, eval_s=233.666574, provider_total_s=234.449788055
- code: No complete submission to test

(no answer body)

---

## code-reservation-ledger [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:134.7s  total:138.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:✅  test_rollback:✅  test_validation:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=360, output_tokens=20260, load_s=0.002448359, prompt_eval_s=0.35718, eval_s=138.157878, provider_total_s=138.76762756
- code: 4/4 groups passed

# inventory.py

class Ledger:
    def __init__(self, stock):
        if not isinstance(stock, dict):
            raise ValueError("stock must be a dict")
        self._skus = []
        self._sku_set = set()
        self._free = {}
        for sku, count in stock.items():
            if not isinstance(sku, str):
                raise ValueError("SKU must be a string")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("stock count must be a nonnegative integer")
            self._skus.append(sku)
            self._sku_set.add(sku)
            self._free[sku] = count
        self._holds = {}
        self._active_holds = set()
        self._replay_history = {}

    def available(self):
        return {sku: self._free.get(sku, 0) for sku in self._skus}

    def apply(self, commands):
        # Work on deep copies so any failure leaves self untouched.
        free = dict(self._free)
        holds = {hid: dict(units) for hid, units in self._holds.items()}
        active = set(self._active_holds)
        replay = dict(self._replay_history)

        for cmd in commands:
            self._process_command(cmd, free, holds, active, replay)

        # Commit only if every command succeeded.
        self._free = free
        self._holds = holds
        self._active_holds = active
        self._replay_history = replay

        return {sku: free.get(sku, 0) for sku in self._skus}

    def _process_command(self, cmd, free, holds, active, replay):
        try:
            op_id, action, hold_id, items = cmd
        except Exception:
            raise ValueError("command must be a (operation_id, action, hold_id, items) tuple")

        if not isinstance(op_id, str) or op_id == "":
            raise ValueError("operation_id must be a nonempty string")
        if not isinstance(hold_id, str) or hold_id == "":
            raise ValueError("hold_id must be a nonempty string")
        if action not in ("hold", "cancel", "ship"):
            raise ValueError("action must be 'hold', 'cancel', or 'ship'")
        if not isinstance(items, dict):
            raise ValueError("items must be a dict")

        # Validate item contents before replay classification so that an
        # invalid replay is rejected rather than silently treated as a no-op.
        if action == "hold":
            if not items:
                raise ValueError("hold items must be nonempty")
            for sku, count in items.items():
                if sku not in self._sku_set:
                    raise ValueError(f"unknown SKU: {sku!r}")
                if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                    raise ValueError(f"invalid quantity for {sku!r}: {count!r}")
        elif items:
            raise ValueError(f"{action} items must be empty")

        normalized_items = tuple(sorted(items.items()))

        # Replay: identical payload is a no-op; different payload is a conflict.
        if op_id in replay:
            if replay[op_id] == (action, hold_id, normalized_items):
                return
            raise ValueError("conflict: operation_id replay with different payload")

        if action == "hold":
            if hold_id in holds:
                raise ValueError("hold_id already used")
            for sku, count in items.items():
                if free.get(sku, 0) < count:
                    raise ValueError(f"insufficient stock for {sku!r}")
            for sku, count in items.items():
                free[sku] -= count
            holds[hold_id] = dict(items)
            active.add(hold_id)
            replay[op_id] = (action, hold_id, normalized_items)

        elif action == "cancel":
            if hold_id not in active:
                raise ValueError("hold is not active")
            for sku, count in holds[hold_id].items():
                free[sku] = free.get(sku, 0) + count
            active.discard(hold_id)
            replay[op_id] = (action, hold_id, normalized_items)

        elif action == "ship":
            if hold_id not in active:
                raise ValueError("hold is not active")
            active.discard(hold_id)
            replay[op_id] = (action, hold_id, normalized_items)

---

## code-priority-timeline [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:109.1s  total:113.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:✅  test_boundaries:✅  test_differential:✅  test_nested:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=348, output_tokens=16281, load_s=0.002893429, prompt_eval_s=0.360989, eval_s=112.549602, provider_total_s=113.097443157
- code: 4/4 groups passed · split by filename comments

# revisions.py


def resolve(feed):
    """Resolve a feed to the highest-revision payload per job.

    A delete event has (None, None, None) for (start, end, priority).
    Conflicting payloads for the same (job, revision) raise ValueError.
    """
    payloads = {}
    latest = {}

    for job, revision, start, end, priority in feed:
        payload = (start, end, priority)
        key = (job, revision)

        if key in payloads and payloads[key] != payload:
            raise ValueError(
                f"Conflicting payloads for {key!r}: "
                f"{payloads[key]!r} vs {payload!r}"
            )
        payloads[key] = payload

        current = latest.get(job)
        if current is None or revision > current[0]:
            latest[job] = (revision, payload)

    result = {}
    for job, (revision, payload) in latest.items():
        if payload == (None, None, None):
            continue
        result[job] = payload
    return result

# timeline.py
import heapq

from revisions import resolve


def assign(feed):
    """Assign winning jobs to time spans based on priority and job name.

    Higher priority wins; ties break by lexicographically smallest job.
    Adjacent spans with the same winner are coalesced.
    """
    resolved = resolve(feed)
    if not resolved:
        return []

    intervals = [
        (start, end, job, priority)
        for job, (start, end, priority) in resolved.items()
    ]

    events = []
    for idx, (start, end, job, priority) in enumerate(intervals):
        events.append((start, 1, idx))   # start event
        events.append((end, 0, idx))     # end event

    # Sort by time; at equal times process ends before starts because
    # intervals are half-open [start, end).
    events.sort(key=lambda e: (e[0], e[1]))

    active_heap = []   # entries: (-priority, job, idx)
    ended = set()
    result = []

    last_t = None
    last_winner = None

    i = 0
    n = len(events)
    while i < n:
        t = events[i][0]
        # Process every event at time t (ends first, then starts).
        j = i
        while j < n and events[j][0] == t:
            _, typ, idx = events[j]
            if typ == 0:          # end
                ended.add(idx)
            else:                 # start
                _, _, job, priority = intervals[idx]
                heapq.heappush(active_heap, (-priority, job, idx))
            j += 1
        i = j

        # Drop ended intervals that have risen to the top of the heap.
        while active_heap and active_heap[0][2] in ended:
            heapq.heappop(active_heap)

        winner = active_heap[0][1] if active_heap else None

        if winner is None:
            # Close any open span because the timeline goes idle.
            if last_winner is not None:
                result.append((last_t, t, last_winner))
                last_t = t
                last_winner = None
        else:
            if last_winner is None:
                last_t = t
                last_winner = winner
            elif winner != last_winner:
                result.append((last_t, t, last_winner))
                last_t = t
                last_winner = winner
            # else: same winner continues; coalesce by doing nothing.

    # Close a span that reaches the final event time.
    if last_winner is not None:
        result.append((last_t, events[-1][0], last_winner))

    return result

---

## code-chip-maze#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  total:250.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:—  test_ties-and-validation:—  test_exhaustive-routes:—  test_large-maps:—
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=length, prompt_tokens=283, output_tokens=32485, load_s=0.002600057, prompt_eval_s=0.310275, eval_s=249.793382, provider_total_s=250.274886186
- code: No complete submission to test

(no answer body)

---

## code-build-schedule#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:129.6s  total:132.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=321, output_tokens=20202, load_s=0.003246582, prompt_eval_s=0.329832, eval_s=132.156805, provider_total_s=132.758891843
- code: 4/4 groups passed

# scheduler.py
import heapq
from collections import deque


def schedule(jobs, workers):
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer")

    # --- Build dependency graph without mutating jobs ---
    durations = {}
    dependents = {name: set() for name in jobs}
    remaining = {}

    for name, (duration, prereqs) in jobs.items():
        durations[name] = duration
        unique_prereqs = set(prereqs)
        remaining[name] = len(unique_prereqs)
        for p in unique_prereqs:
            if p not in jobs:
                raise ValueError(f"missing dependency: {p!r}")
            dependents[p].add(name)

    # --- Cycle detection via Kahn's topological sort ---
    indeg = remaining.copy()
    queue = deque(name for name in jobs if indeg[name] == 0)
    topo_order = []
    while queue:
        node = queue.popleft()
        topo_order.append(node)
        for dependent in dependents[node]:
            indeg[dependent] -= 1
            if indeg[dependent] == 0:
                queue.append(dependent)

    if len(topo_order) != len(jobs):
        raise ValueError("cycle detected in dependencies")

    # --- Static priority: longest path to a sink ---
    priority = {name: durations[name] for name in jobs}
    for name in reversed(topo_order):
        max_dep = 0
        for dependent in dependents[name]:
            if priority[dependent] > max_dep:
                max_dep = priority[dependent]
        priority[name] = durations[name] + max_dep

    # --- Event-driven simulation ---
    time = 0
    completed = 0
    total = len(jobs)
    running = {}            # name -> (worker_id, finish_time)
    ready = []              # heap of (-priority, name)
    free_workers = list(range(workers))
    heapq.heapify(free_workers)
    pending = []            # heap of (finish_time, name)
    results = []
    remaining_sim = remaining.copy()

    for name in jobs:
        if remaining_sim[name] == 0:
            heapq.heappush(ready, (-priority[name], name))

    while completed < total:
        # Fill free workers in increasing ID order
        while free_workers and ready:
            worker = heapq.heappop(free_workers)
            _, name = heapq.heappop(ready)
            dur = durations[name]
            start = time
            finish = start + dur
            running[name] = (worker, finish)
            heapq.heappush(pending, (finish, name))
            results.append((name, worker, start, finish))

        if not pending:
            break  # cannot happen for a valid DAG

        # Advance to the next completion time and process all finishes there
        time = pending[0][0]
        while pending and pending[0][0] == time:
            _, name = heapq.heappop(pending)
            worker, _ = running.pop(name)
            completed += 1
            heapq.heappush(free_workers, worker)
            for dependent in dependents[name]:
                remaining_sim[dependent] -= 1
                if remaining_sim[dependent] == 0:
                    heapq.heappush(ready, (-priority[dependent], dependent))

    return results

---

## code-stream-log#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  total:236.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:—  test_errors:—  test_streaming:—  test_integration:—
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=length, prompt_tokens=353, output_tokens=32415, load_s=0.002909183, prompt_eval_s=0.352443, eval_s=236.006229, provider_total_s=236.540586771
- code: No complete submission to test

(no answer body)

---

## code-regression-tests#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:63.1s  total:70.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:✅  test_capacity:✅  test_order:✅  test_contracts:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=303, output_tokens=12419, load_s=0.002132803, prompt_eval_s=0.332211, eval_s=70.135992, provider_total_s=70.715305471
- code: 4/4 groups passed

# test_shipments.py

import unittest

from shipments import plan


class TestShipmentsPlan(unittest.TestCase):
    def test_empty_input_returns_empty_list(self):
        self.assertEqual(plan([], 10, 5), [])

    def test_empty_input_still_validates_limit(self):
        invalid_limits = (0, -1, True, False, 10.5, "10", None)
        for limit in invalid_limits:
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    plan([], limit, 5)

    def test_empty_input_still_validates_slots(self):
        invalid_slots = (0, -1, True, False, 5.5, "5", None)
        for slots in invalid_slots:
            with self.subTest(slots=slots):
                with self.assertRaises(ValueError):
                    plan([], 10, slots)

    def test_invalid_limit_raises_value_error(self):
        invalid_limits = (0, -1, True, False, 10.5, "10", None, [10])
        for limit in invalid_limits:
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    plan([("a", 1)], limit, 5)

    def test_invalid_slots_raises_value_error(self):
        invalid_slots = (0, -1, True, False, 5.5, "5", None, [5])
        for slots in invalid_slots:
            with self.subTest(slots=slots):
                with self.assertRaises(ValueError):
                    plan([("a", 1)], 10, slots)

    def test_invalid_weight_raises_value_error(self):
        invalid_weights = (0, -1, True, False, 1.5, "1", None, [1])
        for weight in invalid_weights:
            with self.subTest(weight=weight):
                with self.assertRaises(ValueError):
                    plan([("a", weight)], 10, 5)

    def test_weight_above_limit_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", 11)], 10, 5)
        with self.assertRaises(ValueError):
            plan([("a", 11), ("b", 1)], 10, 5)

    def test_valid_positive_integers_accepted(self):
        self.assertEqual(plan([("a", 1)], 1, 1), [("a",)])
        self.assertEqual(plan([("a", 1), ("b", 1)], 2, 2), [("a", "b")])

    def test_single_item_returns_single_batch(self):
        self.assertEqual(plan([("a", 5)], 10, 5), [("a",)])

    def test_item_weight_equals_limit_fits_alone(self):
        self.assertEqual(plan([("a", 10)], 10, 5), [("a",)])

    def test_multiple_items_fit_one_batch(self):
        self.assertEqual(
            plan([("a", 3), ("b", 4), ("c", 2)], 10, 5),
            [("a", "b", "c")]
        )

    def test_new_batch_when_weight_would_exceed_limit(self):
        self.assertEqual(
            plan([("a", 3), ("b", 4), ("c", 5)], 10, 5),
            [("a", "b"), ("c",)]
        )

    def test_new_batch_when_slots_would_be_exceeded(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1)], 10, 2),
            [("a", "b"), ("c",)]
        )

    def test_interacting_constraints_weight_and_slots(self):
        self.assertEqual(
            plan([("a", 3), ("b", 3), ("c", 1)], 5, 2),
            [("a",), ("b", "c")]
        )

    def test_slots_constraint_forces_new_batch(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1)], 100, 1),
            [("a",), ("b",)]
        )

    def test_weight_constraint_forces_new_batch(self):
        self.assertEqual(
            plan([("a", 3), ("b", 3)], 5, 100),
            [("a",), ("b",)]
        )

    def test_preserves_arrival_order_no_sorting(self):
        self.assertEqual(
            plan([("b", 1), ("a", 1), ("c", 1)], 10, 10),
            [("b", "a", "c")]
        )

    def test_duplicate_labels_are_distinct_items(self):
        self.assertEqual(
            plan([("a", 1), ("a", 2), ("a", 3)], 6, 3),
            [("a", "a", "a")]
        )

    def test_duplicate_pairs_are_distinct_items(self):
        self.assertEqual(
            plan([("a", 1), ("a", 1)], 2, 2),
            [("a", "a")]
        )

    def test_result_contains_only_nonempty_tuples(self):
        result = plan([("a", 1), ("b", 2), ("c", 3), ("d", 4)], 10, 10)
        self.assertIsInstance(result, list)
        for batch in result:
            self.assertIsInstance(batch, tuple)
            self.assertGreater(len(batch), 0)

    def test_all_items_returned_exactly_once(self):
        items = [("a", 1), ("b", 2), ("c", 3), ("d", 4), ("e", 5)]
        result = plan(items, 100, 100)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0], ("a", "b", "c", "d", "e"))

    def test_input_list_unchanged_after_call(self):
        items = [("a", 1), ("b", 2), ("c", 3)]
        snapshot = list(items)
        plan(items, 10, 10)
        self.assertEqual(items, snapshot)

    def test_input_list_length_unchanged(self):
        items = [("a", 1), ("b", 2)]
        original_length = len(items)
        plan(items, 10, 10)
        self.assertEqual(len(items), original_length)

    def test_slots_boundary_exactly_full(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1)], 10, 2),
            [("a", "b")]
        )

    def test_slots_boundary_one_over_forces_new_batch(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1)], 10, 2),
            [("a", "b"), ("c",)]
        )

    def test_weight_boundary_exactly_limit(self):
        self.assertEqual(
            plan([("a", 2), ("b", 3)], 5, 10),
            [("a", "b")]
        )

    def test_weight_boundary_one_over_forces_new_batch(self):
        self.assertEqual(
            plan([("a", 3), ("b", 3)], 5, 10),
            [("a",), ("b",)]
        )

    def test_large_input_maintains_order_and_batching(self):
        items = [(f"item_{i}", 1) for i in range(100)]
        result = plan(items, 50, 50)
        self.assertEqual(len(result), 2)
        self.assertEqual(
            result[0],
            tuple(f"item_{i}" for i in range(50)),
        )
        self.assertEqual(
            result[1],
            tuple(f"item_{i}" for i in range(50, 100)),
        )


if __name__ == "__main__":
    unittest.main()

---

## code-batch-fetch#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:73.4s  total:74.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=328, output_tokens=10217, load_s=0.002956554, prompt_eval_s=0.323356, eval_s=74.008131, provider_total_s=74.505799819
- code: 4/4 groups passed

# batch.py
import asyncio


async def load_many(fetch, keys, limit=4):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    key_list = list(keys)

    if not key_list:
        return []

    distinct_keys = list(dict.fromkeys(key_list))
    semaphore = asyncio.Semaphore(limit)

    async def _fetch_one(key):
        try:
            return await fetch(key)
        except TimeoutError:
            try:
                return await fetch(key)
            except Exception:
                return None
        except Exception:
            return None

    async def _bounded(key):
        async with semaphore:
            return await _fetch_one(key)

    tasks = {key: asyncio.create_task(_bounded(key)) for key in distinct_keys}

    try:
        results = await asyncio.gather(*tasks.values())
    except asyncio.CancelledError:
        for task in tasks.values():
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
        raise

    key_to_result = dict(zip(distinct_keys, results))
    return [key_to_result[key] for key in key_list]

---

## code-profile-merge#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:158.4s  total:160.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:✅  test_inheritance:❌  test_graph-errors:✅  test_deep-chain:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=497, output_tokens=22382, load_s=0.003300642, prompt_eval_s=0.418296, eval_s=159.834236, provider_total_s=160.409828234
- code: 3/4 groups passed · inheritance: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError

```python
# layers.py
import copy


def overlay(base, changes):
    out = copy.deepcopy(base)
    for key, value in changes.items():
        if (
            isinstance(value, dict)
            and len(value) == 1
            and "$delete" in value
            and value["$delete"] is True
        ):
            out.pop(key, None)
        elif isinstance(value, dict):
            existing = out.get(key)
            if isinstance(existing, dict):
                out[key] = overlay(existing, value)
            else:
                out[key] = overlay({}, value)
        elif isinstance(value, list):
            out[key] = copy.deepcopy(value)
        else:
            out[key] = value
    return out
```

```python
# profiles.py
from layers import overlay


def resolve(profiles, name):
    resolved = {}
    active_set = set()
    active_path = []
    stack = [(name, False)]

    while stack:
        node, processed = stack.pop()

        if processed:
            if node in resolved:
                continue
            spec = profiles[node]
            extends = spec.get("extends")

            if extends is None:
                parents = []
            elif isinstance(extends, str):
                parents = [extends]
            elif isinstance(extends, list):
                parents = extends
            else:
                parents = []

            base = {}
            for parent in parents:
                base = overlay(base, resolved[parent])

            settings = spec.get("settings", {})
            resolved[node] = overlay(base, settings)

            active_set.discard(node)
            active_path.pop()
            continue

        if node in resolved:
            continue

        if node not in profiles:
            raise KeyError(node)

        if node in active_set:
            idx = active_path.index(node)
            raise ValueError(tuple(active_path[idx:] + [node]))

        active_set.add(node)
        active_path.append(node)
        stack.append((node, True))

        spec = profiles[node]
        extends = spec.get("extends")

        if extends is None:
            parents = []
        elif isinstance(extends, str):
            parents = [extends]
        elif isinstance(extends, list):
            parents = extends
        else:
            parents = []

        for parent in reversed(parents):
            if parent not in resolved:
                stack.append((parent, False))

    return resolved[name]
```

---

## code-reservation-ledger#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:192.4s  total:196.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:✅  test_rollback:✅  test_validation:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=360, output_tokens=25229, load_s=0.002903484, prompt_eval_s=0.362625, eval_s=195.863666, provider_total_s=196.424919087
- code: 4/4 groups passed

# inventory.py


class Ledger:
    """Single-threaded warehouse ledger with idempotent, atomic batches."""

    def __init__(self, stock):
        if not isinstance(stock, dict):
            raise ValueError("stock must be a dict")
        skus = []
        stock_copy = {}
        for sku, count in stock.items():
            if not isinstance(sku, str):
                raise ValueError("SKU must be a string")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("count must be a nonnegative integer")
            skus.append(sku)
            stock_copy[sku] = count
        self._skus = skus
        self._sku_set = frozenset(skus)
        self._stock = stock_copy
        self._holds = {}
        self._used_hold_ids = set()
        self._history = {}

    def available(self):
        """Fresh snapshot of free units for every original SKU."""
        return {sku: self._stock[sku] for sku in self._skus}

    def apply(self, commands):
        """Apply an ordered batch of commands atomically."""
        stock = dict(self._stock)
        holds = {hid: dict(units) for hid, units in self._holds.items()}
        used_hold_ids = set(self._used_hold_ids)
        history = dict(self._history)

        for cmd in commands:
            self._apply_one(cmd, stock, holds, used_hold_ids, history)

        self._stock = stock
        self._holds = holds
        self._used_hold_ids = used_hold_ids
        self._history = history
        return {sku: self._stock[sku] for sku in self._skus}

    def _apply_one(self, cmd, stock, holds, used_hold_ids, history):
        try:
            operation_id, action, hold_id, items = cmd
        except Exception:
            raise ValueError("command must be a (operation_id, action, hold_id, items) tuple")

        if not isinstance(operation_id, str) or not operation_id:
            raise ValueError("operation_id must be a nonempty string")
        if not isinstance(hold_id, str) or not hold_id:
            raise ValueError("hold_id must be a nonempty string")
        if action not in ("hold", "cancel", "ship"):
            raise ValueError("action must be 'hold', 'cancel', or 'ship'")
        if not isinstance(items, dict):
            raise ValueError("items must be a dict")

        # Validate item structure/types for every command, replays included.
        if action == "hold":
            if not items:
                raise ValueError("hold items must be nonempty")
            for sku, qty in items.items():
                if sku not in self._sku_set:
                    raise ValueError("unknown SKU")
                if isinstance(qty, bool) or not isinstance(qty, int) or qty <= 0:
                    raise ValueError("item quantity must be a positive integer")
        else:
            if items:
                raise ValueError("cancel and ship require empty items")

        canonical = tuple(sorted(items.items()))

        if operation_id in history:
            recorded_action, recorded_hold_id, recorded_canonical = history[operation_id]
            if (recorded_action == action
                    and recorded_hold_id == hold_id
                    and recorded_canonical == canonical):
                return  # idempotent replay: no-op
            raise ValueError("operation_id replay with a different payload")

        history[operation_id] = (action, hold_id, canonical)

        if action == "hold":
            if hold_id in used_hold_ids:
                raise ValueError("hold_id has already been used")
            for sku, qty in items.items():
                if stock[sku] < qty:
                    raise ValueError("insufficient stock")
            for sku, qty in items.items():
                stock[sku] -= qty
            holds[hold_id] = dict(items)
            used_hold_ids.add(hold_id)
        elif action == "cancel":
            if hold_id not in holds:
                raise ValueError("no active hold for hold_id")
            units = holds.pop(hold_id)
            for sku, qty in units.items():
                stock[sku] += qty
        elif action == "ship":
            if hold_id not in holds:
                raise ValueError("no active hold for hold_id")
            holds.pop(hold_id)

---

## code-priority-timeline#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:74.4s  total:77.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:✅  test_boundaries:✅  test_differential:✅  test_nested:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=348, output_tokens=12138, load_s=0.003369236, prompt_eval_s=0.340061, eval_s=77.118332, provider_total_s=77.673788984
- code: 4/4 groups passed · split by filename comments

# revisions.py

def resolve(feed):
    """Resolve a feed to the latest payload per job by highest revision.

    Returns a dict mapping each job to (start, end, priority) at its highest
    revision, omitting jobs whose latest event deletes them. Raises ValueError
    if any (job, revision) has two different payloads.
    """
    jobs = {}
    for event in feed:
        job, rev, start, end, priority = event
        if job not in jobs:
            jobs[job] = {}
        revs = jobs[job]
        if start is None:
            current = None
        else:
            current = (start, end, priority)

        if rev in revs:
            if revs[rev] != current:
                raise ValueError(
                    f"Conflicting payloads for job {job!r} at revision {rev}"
                )
        else:
            revs[rev] = current

    result = {}
    for job, revs in jobs.items():
        max_rev = max(revs)
        payload = revs[max_rev]
        if payload is not None:
            result[job] = payload
    return result


# timeline.py
import heapq

from revisions import resolve


def assign(feed):
    """Return occupied spans with the winning job for each span.

    Higher priority wins; ties break by lexicographically smallest job.
    Adjacent spans with the same winner are coalesced; idle gaps are omitted.
    Conflicts from resolve are propagated.
    """
    resolved = resolve(feed)

    if not resolved:
        return []

    events = []
    for job, (start, end, priority) in resolved.items():
        events.append((start, 1, job, priority))  # 1 = start
        events.append((end, 0, job, priority))    # 0 = end

    # Sort by time; at equal times process ends (0) before starts (1)
    events.sort(key=lambda e: (e[0], e[1]))

    heap = []          # min-heap of (-priority, job)
    active = set()
    spans = []
    i = 0
    n = len(events)

    while i < n:
        t = events[i][0]

        ends = []
        starts = []
        while i < n and events[i][0] == t:
            if events[i][1] == 0:
                ends.append(events[i][2])
            else:
                starts.append((events[i][2], events[i][3]))
            i += 1

        for job in ends:
            active.discard(job)

        for job, priority in starts:
            active.add(job)
            heapq.heappush(heap, (-priority, job))

        # Drop stale entries from the top of the heap
        while heap and heap[0][1] not in active:
            heapq.heappop(heap)

        if i < n:
            next_t = events[i][0]
            if heap:
                spans.append((t, next_t, heap[0][1]))

    # Coalesce adjacent spans with the same winner
    result = []
    for start, end, job in spans:
        if result and result[-1][2] == job and result[-1][1] == start:
            result[-1] = (result[-1][0], end, job)
        else:
            result.append((start, end, job))

    return result

---

## code-chip-maze [nemotron-3.5-lightning:latest]

- model: `nemotron-3.5-lightning:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:529.6s  total:551.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:❌  test_ties-and-validation:❌  test_exhaustive-routes:❌  test_large-maps:❌
- Ollama: tag_digest=e6905fffe2e2d9bbe325a9a2d2e074e3bd32683721bc6dfba409dede2f17f4dc, done_reason=stop, prompt_tokens=283, output_tokens=44537, load_s=0.002441658, prompt_eval_s=0.507883, eval_s=550.984649, provider_total_s=551.53527742
- code: 0/4 groups passed · consumables: raise ValueError("Expected 6 chips") ValueError: Expected 6 chips · ties-and-validation: raise ValueError("Expected 6 chips") ValueError: Expected 6 chips · exhaustive-routes: raise ValueError("Expected 6 chips") ValueError: Expected 6 chips · large-maps: raise ValueError("Expected 6 chips") ValueError: Expected 6 chips

```python
from collections import deque

def escape(rows):
    """Return the lexicographically smallest shortest move string from S to G.
    
    Moves: D, L, R, U (tie-breaking order D < L < R < U).
    Chips: up to 6 lowercase 'a'/'b' that can be picked up.
    Scanners: 'A' and 'B' require a chip to enter and are then passable.
    '#' are walls.
    """
    if not rows or not rows[0]:
        raise ValueError("Empty map")
    n = len(rows)
    m = len(rows[0])
    for row in rows:
        if len(row) != m:
            raise ValueError("Non-rectangular map")
    
    allowed = set('SG#.abAB')
    start = None
    goal = None
    chips = []
    for r in range(n):
        for c in range(m):
            ch = rows[r][c]
            if ch not in allowed:
                raise ValueError(f"Invalid symbol {ch!r}")
            if ch == 'S':
                if start is not None:
                    raise ValueError("Multiple S")
                start = (r, c)
            elif ch == 'G':
                if goal is not None:
                    raise ValueError("Multiple G")
                goal = (r, c)
            elif ch in 'ab':
                chips.append((r, c, ch))
    
    if start is None or goal is None:
        raise ValueError("Missing S or G")
    if len(chips) != 6:
        raise ValueError("Expected 6 chips")
    
    pos_to_idx = {}
    chip_types = []
    for idx, (r, c, t) in enumerate(chips):
        pos_to_idx[(r, c)] = idx
        chip_types.append(t)
    
    # ---- move helper ----
    def move(r, c, mask, inv_a, inv_b, direction):
        dr, dc = {'D': (1, 0), 'U': (-1, 0), 'L': (0, -1), 'R': (0, 1)}[direction]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < n and 0 <= nc < m):
            return None
        cell = rows[nr][nc]
        if cell == '#':
            return None
        if cell in 'SG.':
            return (nr, nc, mask, inv_a, inv_b)
        if cell in 'ab':
            idx = pos_to_idx[(nr, nc)]
            if not (mask & (1 << idx)):
                if cell == 'a':
                    new_inv_a = inv_a + 1
                    new_inv_b = inv_b
                else:
                    new_inv_a = inv_a
                    new_inv_b = inv_b + 1
                new_mask = mask | (1 << idx)
            else:
                new_inv_a = inv_a
                new_inv_b = inv_b
                new_mask = mask
            return (nr, nc, new_mask, new_inv_a, new_inv_b)
        if cell == 'A':
            if inv_a > 0:
                return (nr, nc, mask, inv_a - 1, inv_b)
            return None
        if cell == 'B':
            if inv_b > 0:
                return (nr, nc, mask, inv_a, inv_b - 1)
            return None
    
    # ---- forward BFS ----
    start_state = (start[0], start[1], 0, 0, 0)
    dist_start = {start_state: 0}
    q = deque([start_state])
    while q:
        r, c, mask, inv_a, inv_b = q.popleft()
        cur_d = dist_start[(r, c, mask, inv_a, inv_b)]
        for d in ('D', 'L', 'R', 'U'):
            ns = move(r, c, mask, inv_a, inv_b, d)
            if ns is None:
                continue
            nr, nc, nmask, nia, nib = ns
            nstate = (nr, nc, nmask, nia, nib)
            if nstate not in dist_start:
                dist_start[nstate] = cur_d + 1
                q.append(nstate)
    
    goal_states = [s for s in dist_start if s[:2] == goal]
    if not goal_states:
        return None
    min_dist = min(dist_start[s] for s in goal_states)
    
    # ---- reverse BFS ----
    dist_goal = {}
    q = deque()
    for st in goal_states:
        dist_goal[st] = 0
        q.append(st)
    while q:
        r, c, mask, inv_a, inv_b = q.popleft()
        d = dist_goal[(r, c, mask, inv_a, inv_b)]
        cell = rows[r][c]
        if cell in 'SG.':
            for dirc in ('D', 'L', 'R', 'U'):
                dr, dc = {'D': (1, 0), 'U': (-1, 0), 'L': (0, -1), 'R': (0, 1)}[dirc]
                Sr, Sc = r - dr, c - dc
                if not (0 <= Sr < n and 0 <= Sc < m) or rows[Sr][Sc] == '#':
                    continue
                Sstate = (Sr, Sc, mask, inv_a, inv_b)
                if Sstate not in dist_goal:
                    dist_goal[Sstate] = d + 1
                    q.append(Sstate)
        elif cell in 'ab':
            idx = pos_to_idx[(r, c)]
            tchip = chip_types[idx]
            for dirc in ('D', 'L', 'R', 'U'):
                dr, dc = {'D': (1, 0), 'U': (-1, 0), 'L': (0, -1), 'R': (0, 1)}[dirc]
                Sr, Sc = r - dr, c - dc
                if not (0 <= Sr < n and 0 <= Sc < m) or rows[Sr][Sc] == '#':
                    continue
                # chip already picked up before this move
                Sstate1 = (Sr, Sc, mask, inv_a, inv_b)
                if Sstate1 not in dist_goal:
                    dist_goal[Sstate1] = d + 1
                    q.append(Sstate1)
                # chip just picked up by this move
                if tchip == 'a':
                    if inv_a > 0:
                        Smask2 = mask ^ (1 << idx)
                        Sinva2 = inv_a - 1
                        Sinvb2 = inv_b
                        Sstate2 = (Sr, Sc, Smask2, Sinva2, Sinvb2)
                        if Sstate2 not in dist_goal:
                            dist_goal[Sstate2] = d + 1
                            q.append(Sstate2)
                else:  # 'b'
                    if inv_b > 0:
                        Smask2 = mask ^ (1 << idx)
                        Sinva2 = inv_a
                        Sinvb2 = inv_b - 1
                        Sstate2 = (Sr, Sc, Smask2, Sinva2, Sinvb2)
                        if Sstate2 not in dist_goal:
                            dist_goal[Sstate2] = d + 1
                            q.append(Sstate2)
        elif cell == 'A':
            for dirc in ('D', 'L', 'R', 'U'):
                dr, dc = {'D': (1, 0), 'U': (-1, 0), 'L': (0, -1), 'R': (0, 1)}[dirc]
                Sr, Sc = r - dr, c - dc
                if not (0 <= Sr < n and 0 <= Sc < m) or rows[Sr][Sc] == '#':
                    continue
                Sstate = (Sr, Sc, mask, inv_a + 1, inv_b)
                if Sstate not in dist_goal:
                    dist_goal[Sstate] = d + 1
                    q.append(Sstate)
        elif cell == 'B':
            for dirc in ('D', 'L', 'R', 'U'):
                dr, dc = {'D': (1, 0), 'U': (-1, 0), 'L': (0, -1), 'R': (0, 1)}[dirc]
                Sr, Sc = r - dr, c - dc
                if not (0 <= Sr < n and 0 <= Sc < m) or rows[Sr][Sc] == '#':
                    continue
                Sstate = (Sr, Sc, mask, inv_a, inv_b + 1)
                if Sstate not in dist_goal:
                    dist_goal[Sstate] = d + 1
                    q.append(Sstate)
    
    # ---- reconstruct lexicographically smallest shortest path ----
    path = []
    cur = start_state
    while cur[:2] != goal:
        r, c, mask, inv_a, inv_b = cur
        for dirc in ('D', 'L', 'R', 'U'):          # D < L < R < U
            ns = move(r, c, mask, inv_a, inv_b, dirc)
            if ns is None:
                continue
            nr, nc, nmask, nia, nib = ns
            nkey = (nr, nc, nmask, nia, nib)
            if nkey in dist_start and dist_start[nkey] == dist_start[cur] + 1:
                if nkey in dist_goal and dist_start[nkey] + dist_goal[nkey] == min_dist:
                    path.append(dirc)
                    cur = nkey
                    break
    return ''.join(path)
```

---

## code-build-schedule [nemotron-3.5-lightning:latest]

- model: `nemotron-3.5-lightning:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  total:3405.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:—  test_invalid-graphs:—  test_tick-simulation:—  test_deep-and-wide:—
- Ollama: tag_digest=e6905fffe2e2d9bbe325a9a2d2e074e3bd32683721bc6dfba409dede2f17f4dc, done_reason=length, prompt_tokens=321, output_tokens=327680, load_s=0.003045788, prompt_eval_s=0.465161, eval_s=3404.981186, provider_total_s=3405.632702106
- code: No complete submission to test

(no answer body)

---

## code-stream-log [nemotron-3.5-lightning:latest]

- model: `nemotron-3.5-lightning:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:361.3s  total:370.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:❌  test_errors:✅  test_streaming:❌  test_integration:❌
- Ollama: tag_digest=e6905fffe2e2d9bbe325a9a2d2e074e3bd32683721bc6dfba409dede2f17f4dc, done_reason=stop, prompt_tokens=353, output_tokens=29633, load_s=0.003154064, prompt_eval_s=0.468812, eval_s=369.684961, provider_total_s=370.258248074
- code: 1/4 groups passed · split by filename comments · fragmentation: raise ValueError("incomplete input") ValueError: incomplete input · streaming: raise AssertionError("read too far") AssertionError: read too far · integration: raise ValueError("incomplete input") ValueError: incomplete input

# frames.py

def decode(chunks):
    """Decode a one-shot iterable of bytes chunks into frame payloads.

    Each frame: ASCII decimal byte count, colon, exactly that many arbitrary bytes, comma.
    Counts 0-65535, no leading zeros except 0 itself.
    Yields each complete frame payload as bytes.
    Raises ValueError for malformed or incomplete input.
    """
    state = 'LENGTH'
    length_str = b''
    remaining = 0  # bytes left to read for payload; 0 means expecting comma
    payload_buf = bytearray()

    for chunk in chunks:
        i = 0
        while i < len(chunk):
            byte = chunk[i]
            if state == 'LENGTH':
                if 48 <= byte <= 57:  # '0'-'9'
                    # reject leading zero immediately
                    if length_str and length_str[0] == 48:
                        raise ValueError("leading zero in length prefix")
                    length_str += bytes([byte])
                elif byte == 58:  # ':'
                    if len(length_str) == 0:
                        raise ValueError("missing length prefix")
                    # redundant leading zero check for safety
                    if len(length_str) > 1 and length_str[0] == 48:
                        raise ValueError("leading zero in length prefix")
                    L = int(length_str)
                    if L > 65535:
                        raise ValueError("length prefix out of range")
                    state = 'PAYLOAD'
                    remaining = L
                    payload_buf = bytearray()
                    length_str = b''
                else:
                    raise ValueError("malformed length prefix")
            elif state == 'PAYLOAD':
                if remaining > 0:
                    payload_buf.append(byte)
                    remaining -= 1
                    if remaining == 0:
                        state = 'COMMA'
                else:
                    # remaining == 0, expecting comma
                    if byte == 44:  # ','
                        payload = bytes(payload_buf)
                        yield payload
                        state = 'LENGTH'
                        payload_buf = bytearray()
                    else:
                        raise ValueError("expected comma after payload")
            i += 1

    # end of input
    if state == 'PAYLOAD' or state == 'COMMA':
        raise ValueError("incomplete input")
    if state == 'LENGTH':
        if length_str != b'':
            raise ValueError("incomplete input")


# logbook.py

import json
from frames import decode


def totals(chunks):
    """Return a dict mapping sensor to the sum of its deltas.

    Each payload must be UTF-8 JSON: {"sensor": <nonempty string>, "delta": <int, not bool>}.
    Rejects duplicate JSON keys, invalid records, and frames.
    Propagates input iterator failures.
    """
    result = {}
    for payload in decode(chunks):
        try:
            text = payload.decode('utf-8')
        except UnicodeDecodeError:
            raise ValueError("payload not valid UTF-8")

        found_pairs = None

        def pairs_hook(pairs):
            nonlocal found_pairs
            found_pairs = pairs
            keys = [k for k, v in pairs]
            if len(keys) != len(set(keys)):
                raise ValueError("duplicate JSON keys")
            return dict(pairs)

        try:
            data = json.loads(text, object_pairs_hook=pairs_hook)
        except ValueError:
            raise

        if not isinstance(data, dict):
            raise ValueError("payload is not a JSON object")

        if set(data.keys()) != {'sensor', 'delta'}:
            raise ValueError("JSON object must have exactly 'sensor' and 'delta' keys")

        sensor = data['sensor']
        delta = data['delta']

        if not isinstance(sensor, str) or sensor == '':
            raise ValueError("sensor must be a nonempty string")

        if not isinstance(delta, int) or isinstance(delta, bool):
            raise ValueError("delta must be an integer excluding booleans")

        result[sensor] = result.get(sensor, 0) + delta

    return result

---

## code-regression-tests [nemotron-3.5-lightning:latest]

- model: `nemotron-3.5-lightning:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:129.6s  total:143.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:❌  test_capacity:✅  test_order:❌  test_contracts:✅
- Ollama: tag_digest=e6905fffe2e2d9bbe325a9a2d2e074e3bd32683721bc6dfba409dede2f17f4dc, done_reason=stop, prompt_tokens=303, output_tokens=12672, load_s=0.002364714, prompt_eval_s=0.465087, eval_s=143.157394, provider_total_s=143.775316072
- code: 2/4 groups passed · weight: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: missed defect: carry · order: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: missed defect: unique

# test_shipments.py
import unittest
from shipments import plan


class TestShipmentsPlan(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(plan([], 10, 2), [])

    def test_single_item(self):
        self.assertEqual(plan([("A", 5)], 10, 1), [("A",)])

    def test_multiple_items_one_batch(self):
        self.assertEqual(plan([("A", 3), ("B", 2)], 10, 2), [("A", "B")])

    def test_items_exceed_limit_new_batch(self):
        self.assertEqual(plan([("A", 6), ("B", 5)], 10, 2), [("A",), ("B",)])

    def test_items_exceed_slots_new_batch(self):
        self.assertEqual(plan([("A", 3), ("B", 3)], 10, 1), [("A",), ("B",)])

    def test_weight_equal_limit(self):
        self.assertEqual(plan([("A", 10)], 10, 1), [("A",)])

    def test_weight_equal_limit_multiple(self):
        self.assertEqual(plan([("A", 10), ("B", 1)], 10, 2), [("A",), ("B",)])

    def test_weight_above_limit(self):
        with self.assertRaises(ValueError):
            plan([("A", 11)], 10, 1)
        with self.assertRaises(ValueError):
            plan([("A", 5), ("B", 11)], 10, 1)

    def test_non_integer_weight(self):
        with self.assertRaises(ValueError):
            plan([("A", 3.5)], 10, 1)
        with self.assertRaises(ValueError):
            plan([("A", "w")], 10, 1)

    def test_boolean_weight(self):
        with self.assertRaises(ValueError):
            plan([("A", True)], 10, 1)
        with self.assertRaises(ValueError):
            plan([("A", False)], 10, 1)

    def test_negative_weight(self):
        with self.assertRaises(ValueError):
            plan([("A", -1)], 10, 1)

    def test_zero_weight(self):
        with self.assertRaises(ValueError):
            plan([("A", 0)], 10, 1)

    def test_invalid_limit(self):
        with self.assertRaises(ValueError):
            plan([("A", 5)], -1, 1)
        with self.assertRaises(ValueError):
            plan([("A", 5)], 0, 1)
        with self.assertRaises(ValueError):
            plan([("A", 5)], 1.5, 1)

    def test_boolean_limit(self):
        with self.assertRaises(ValueError):
            plan([("A", 5)], True, 1)

    def test_negative_limit(self):
        with self.assertRaises(ValueError):
            plan([("A", 5)], -5, 1)

    def test_zero_limit(self):
        with self.assertRaises(ValueError):
            plan([("A", 5)], 0, 1)

    def test_invalid_slots(self):
        with self.assertRaises(ValueError):
            plan([("A", 5)], 10, -1)
        with self.assertRaises(ValueError):
            plan([("A", 5)], 10, 0)
        with self.assertRaises(ValueError):
            plan([("A", 5)], 10, 1.5)

    def test_boolean_slots(self):
        with self.assertRaises(ValueError):
            plan([("A", 5)], 10, True)

    def test_negative_slots(self):
        with self.assertRaises(ValueError):
            plan([("A", 5)], 10, -1)

    def test_zero_slots(self):
        with self.assertRaises(ValueError):
            plan([("A", 5)], 10, 0)

    def test_input_preservation(self):
        items = [("A", 3), ("B", 5)]
        before = list(items)
        plan(items, 10, 2)
        self.assertEqual(items, before)

    def test_repeated_labels(self):
        self.assertEqual(plan([("A", 2), ("A", 3)], 10, 2), [("A", "A")])

    def test_mixed_constraints(self):
        self.assertEqual(plan([("A", 4), ("B", 3), ("C", 5)], 10, 1), [("A",), ("B",), ("C",)])

    def test_slots_stricter_than_limit(self):
        self.assertEqual(plan([("A", 3), ("B", 3), ("C", 3)], 100, 2), [("A", "B"), ("C",)])

    def test_invalid_limit_on_empty_items(self):
        with self.assertRaises(ValueError):
            plan([], -1, 1)
        with self.assertRaises(ValueError):
            plan([], 0, 1)

    def test_return_type(self):
        result = plan([("A", 1)], 1, 1)
        self.assertIsInstance(result, list)
        self.assertIsInstance(result[0], tuple)

    def test_preserves_arrival_order(self):
        items = [("A", 1), ("B", 1), ("C", 1)]
        result = plan(items, 3, 3)
        self.assertEqual(result, [("A", "B", "C")])

    def test_alt_order_slots_limit(self):
        self.assertEqual(plan([("A", 4), ("B", 4), ("C", 4)], 10, 2), [("A", "B"), ("C",)])

    def test_single_item_at_limit(self):
        self.assertEqual(plan([("A", 1)], 1, 1), [("A",)])

    def test_two_items_at_limit_one_slot(self):
        self.assertEqual(plan([("A", 5), ("B", 5)], 5, 1), [("A",), ("B",)])

    def test_items_with_weight_one(self):
        self.assertEqual(plan([("A", 1), ("B", 1), ("C", 1)], 1, 3), [("A",), ("B",), ("C",)])


if __name__ == "__main__":
    unittest.main()

---

## code-batch-fetch [nemotron-3.5-lightning:latest]

- model: `nemotron-3.5-lightning:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:246.8s  total:254.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:❌  test_failure-isolation:❌  test_parallelism:✅  test_cancellation:❌
- Ollama: tag_digest=e6905fffe2e2d9bbe325a9a2d2e074e3bd32683721bc6dfba409dede2f17f4dc, done_reason=stop, prompt_tokens=328, output_tokens=20752, load_s=0.002425456, prompt_eval_s=0.470139, eval_s=253.40207, provider_total_s=253.959883332
- code: 1/4 groups passed · coalescing: ^^^^^^^^^ TypeError: object of type 'list_iterator' has no len() · failure-isolation: ^^^^^^^^^^^^^^ NameError: name 'CancelledError' is not defined · cancellation: ^^^^^^^^^^^^^^ NameError: name 'CancelledError' is not defined

# batch.py
import asyncio


async def load_many(fetch, keys, limit=4):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError(f"limit must be a positive integer, got {limit!r}")

    if not keys:
        return []

    # Deduplicate keys while preserving input order and mapping to original indices
    key_to_indices = {}
    distinct_keys = []
    for idx, key in enumerate(keys):
        if key not in key_to_indices:
            key_to_indices[key] = []
            distinct_keys.append(key)
        key_to_indices[key].append(idx)

    n = len(keys)
    results = [None] * n

    # Sentinel to distinguish "fetch raised an exception" from "fetch returned None"
    _SENTINEL = object()

    async def _fetch_one(key):
        try:
            value = await fetch(key)
        except TimeoutError:
            # Retry once on TimeoutError
            try:
                value = await fetch(key)
            except Exception as e:
                if isinstance(e, CancelledError):
                    raise
                value = _SENTINEL
            except TimeoutError:
                value = _SENTINEL
        except CancelledError:
            raise
        except Exception:
            value = _SENTINEL

        if value is _SENTINEL:
            value = None

        return value

    # Semaphore to limit concurrent fetches, including retries
    sem = asyncio.Semaphore(limit)

    async def _bounded_fetch(key):
        async with sem:
            return await _fetch_one(key)

    # Create one task per distinct key
    tasks = [asyncio.create_task(_bounded_fetch(key)) for key in distinct_keys]

    try:
        fetched_values = await asyncio.gather(*tasks, return_exceptions=False)
    except asyncio.CancelledError:
        # Cancel all tasks owned by this batch
        for t in tasks:
            t.cancel()
        # Await remaining work to let tasks clean up cancellation
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        # Propagate CancelledError
        raise

    # Map fetched values back to original key positions, coalescing duplicates
    for key, value in zip(distinct_keys, fetched_values):
        for idx in key_to_indices[key]:
            results[idx] = value

    return results

---

## code-profile-merge [nemotron-3.5-lightning:latest]

- model: `nemotron-3.5-lightning:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:669.4s  total:682.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:❌  test_inheritance:✅  test_graph-errors:✅  test_deep-chain:✅
- Ollama: tag_digest=e6905fffe2e2d9bbe325a9a2d2e074e3bd32683721bc6dfba409dede2f17f4dc, done_reason=stop, prompt_tokens=497, output_tokens=53997, load_s=0.002078373, prompt_eval_s=0.495474, eval_s=681.351233, provider_total_s=681.970857674
- code: 3/4 groups passed · overlay: ^^^^^^^^^^^^^ TypeError: argument of type 'int' is not iterable

We need to implement two modules: `layers.py` (with an `overlay` function that handles a `$delete` marker) and `profiles.py` (with a `resolve` function that performs an iterative DFS, detects cycles, and applies settings in the correct order).

### `layers.py`
This module provides `overlay(base, settings)` and a helper `_deep_copy`. The overlay applies `settings` on top of `base`. If a value in `settings` is the special dict `{"$delete": True}`, the corresponding key is removed from the result.

```python
# layers.py

def _deep_copy(x):
    """Recursively deep copy a dict or list; other types are returned as-is."""
    if isinstance(x, dict):
        return {k: _deep_copy(v) for k, v in x.items()}
    elif isinstance(x, list):
        return [_deep_copy(v) for v in x]
    else:
        return x


def is_delete_marker(val):
    """Check if val is the $delete marker: {"$delete": True}."""
    return (isinstance(val, dict) and
            len(val) == 1 and
            list(val.keys())[0] == "$delete" and
            type(list(val.values())[0]) is bool and
            list(val.values())[0] is True)


def overlay(base, settings):
    """Merge settings on top of base.
    
    - $delete marker in settings removes that key from result.
    - Regular dict values trigger recursive overlay.
    - Other values set the key directly.
    Input dicts are never mutated; new dicts are returned.
    """
    result = _deep_copy(base)
    settings = _deep_copy(settings)
    for key, val in settings.items():
        if is_delete_marker(val):
            if key in result:
                del result[key]
        elif isinstance(val, dict):
            result[key] = overlay(result.get(key, {}), val)
        else:
            result[key] = val
    return result
```

### `profiles.py`
This module provides `resolve(profiles, name)`. It performs an iterative DFS from `name` through each profile's `extends` (normalized to a list). It detects true cycles (profile repeated on the current active path) and handles diamonds (profile reached via another path) by only adding each profile's settings once. The resulting `order` list is then overlay‑applied to produce the final merged settings.

```python
# profiles.py

from layers import overlay


def _get_extends_list(spec):
    """Normalize a profile's 'extends' field to a list of strings."""
    extends = spec.get("extends")
    if extends is None:
        return []
    if isinstance(extends, str):
        return [extends]
    return list(extends)


def resolve(profiles, name):
    """Return the merged settings for *name* by walking the extends graph.
    
    - KeyError if *name* is not in *profiles*.
    - ValueError if a true cycle is detected on the active DFS path.
    - No profile is added to the resolution order more than once (diamonds handled).
    - The named profile's own settings are applied last.
    """
    if name not in profiles:
        raise KeyError(name)

    def get_extends(pname):
        return _get_extends_list(profiles[pname])

    # Iterative DFS with explicit stack, index tracking, and path for cycle detection
    stack = [name]
    idx_stack = [0]
    path = [name]
    order = []
    seen = set()

    while stack:
        current = stack[-1]
        current_idx = idx_stack[-1]
        extends = get_extends(current)

        if current_idx < len(extends):
            next_parent = extends[current_idx]
            idx_stack[-1] += 1

            if next_parent in path:
                # True cycle: profile appears again on the current active path
                first_idx = path.index(next_parent)
                raise ValueError(tuple(path[first_idx:] + [next_parent]))
            elif next_parent in seen:
                # Diamond: already fully processed via another branch; skip
                continue
            else:
                stack.append(next_parent)
                idx_stack.append(0)
                path.append(next_parent)
        else:
            # All extends of *current* have been processed; exit it
            profile = stack.pop()
            path.pop()
            if profile not in seen:
                order.append(profile)
                seen.add(profile)

    # Apply overlay in the resolved order (first = innermost, last = outermost)
    result = {}
    for profile_name in order:
        result = overlay(result, profiles[profile_name].get("settings", {}))
    return result
```

---

## code-reservation-ledger [nemotron-3.5-lightning:latest]

- model: `nemotron-3.5-lightning:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:498.4s  total:513.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:❌  test_rollback:✅  test_validation:✅
- Ollama: tag_digest=e6905fffe2e2d9bbe325a9a2d2e074e3bd32683721bc6dfba409dede2f17f4dc, done_reason=stop, prompt_tokens=360, output_tokens=42277, load_s=0.002433408, prompt_eval_s=0.475608, eval_s=513.337296, provider_total_s=513.943846415
- code: 3/4 groups passed · replay: raise ValueError(f"overdraw of SKU {sku}") ValueError: overdraw of SKU milk

# inventory.py

```python
# inventory.py

class Ledger:
    def __init__(self, stock: dict[str, int]):
        for k, v in stock.items():
            if not isinstance(k, str):
                raise ValueError(f"SKU key must be string, got {type(k)}")
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise ValueError(f"Stock count must be non-negative integer, got {v} for key {k}")
        self._stock = dict(stock)
        self._free = dict(stock)
        self._hold_items = {}          # hold_id -> dict of SKU -> count
        self._active_hold_ids = set()
        self._used_hold_ids = set()
        self._replay_keys = set()      # set of (op_id, action, hold_id, frozenset of (sku, count))
        self._op_id_payload = {}       # op_id -> (action, hold_id, frozenset of (sku, count))

    def available(self) -> dict[str, int]:
        return {sku: self._free[sku] for sku in self._stock}

    def apply(self, commands):
        # Snapshot state for atomicity rollback
        _free_snapshot = {sku: self._free[sku] for sku in self._stock}
        _hold_items_snapshot = {hid: dict(items) for hid, items in self._hold_items.items()}
        _active_hold_snapshot = set(self._active_hold_ids)
        _used_hold_snapshot = set(self._used_hold_ids)
        _replay_snapshot = set(self._replay_keys)
        _op_id_payload_snapshot = {opid: payload for opid, payload in self._op_id_payload.items()}

        try:
            for cmd in commands:
                if not isinstance(cmd, tuple) or len(cmd) != 4:
                    raise ValueError(f"Invalid command format: {cmd}")
                op_id, action, hold_id, items = cmd

                if not isinstance(op_id, str) or not op_id:
                    raise ValueError(f"operation_id must be nonempty string, got {op_id}")
                if not isinstance(hold_id, str) or not hold_id:
                    raise ValueError(f"hold_id must be nonempty string, got {hold_id}")

                # Validate items is a dict and compute replay key fingerprint
                if not isinstance(items, dict):
                    raise ValueError(f"items must be a dict, got {type(items)}")
                items_frozenset = frozenset(items.items())
                key = (op_id, action, hold_id, items_frozenset)

                # Step 1: Validate items types according to the action
                if action == 'hold':
                    if not isinstance(items, dict) or len(items) == 0:
                        raise ValueError(f"hold requires nonempty dict of items, got {items}")
                    for sku, count in items.items():
                        if not isinstance(sku, str):
                            raise ValueError(f"SKU must be string, got {type(sku)}")
                        if not isinstance(count, int) or isinstance(count, bool):
                            raise ValueError(f"count must be positive integer, not boolean, got {count}")
                        if count <= 0:
                            raise ValueError(f"count must be positive, got {count}")
                        if sku not in self._stock:
                            raise ValueError(f"unknown SKU {sku}")
                        if count > self._free[sku]:
                            raise ValueError(f"overdraw of SKU {sku}")
                elif action == 'cancel':
                    if not isinstance(items, dict) or len(items) != 0:
                        raise ValueError(f"cancel requires empty items, got {items}")
                elif action == 'ship':
                    if not isinstance(items, dict) or len(items) != 0:
                        raise ValueError(f"ship requires empty items, got {items}")
                else:
                    raise ValueError(f"unknown action {action}")

                # Step 2: Check if this op_id was previously used with a different payload
                if op_id in self._op_id_payload:
                    stored_action, stored_hold_id, stored_frozenset = self._op_id_payload[op_id]
                    if (action, hold_id, items_frozenset) == (stored_action, stored_hold_id, stored_frozenset):
                        # Same payload → idempotent no-op
                        continue
                    else:
                        raise ValueError(f"operation_id {op_id} already used with different payload")

                # Step 3: For a new op_id (or first time with this op_id), enforce never-used hold_id
                if action == 'hold' and hold_id in self._used_hold_ids:
                    raise ValueError(f"hold_id {hold_id} already used")

                # Step 4: Execute the action
                if action == 'hold':
                    # Deduct from free stock
                    for sku, count in items.items():
                        self._free[sku] -= count
                    # Store hold reference
                    self._hold_items[hold_id] = dict(items)
                    self._used_hold_ids.add(hold_id)
                    self._active_hold_ids.add(hold_id)
                    # Record replay fingerprint
                    self._replay_keys.add(key)
                    # Remember this op_id's payload for future conflict detection
                    self._op_id_payload[op_id] = (action, hold_id, items_frozenset)

                elif action == 'cancel':
                    if hold_id not in self._active_hold_ids:
                        raise ValueError(f"hold {hold_id} is not active")
                    # Restore units consumed by the hold
                    held = self._hold_items.get(hold_id, {})
                    for sku, count in held.items():
                        self._free[sku] += count
                    self._active_hold_ids.discard(hold_id)
                    self._replay_keys.add(key)
                    self._op_id_payload[op_id] = (action, hold_id, items_frozenset)

                elif action == 'ship':
                    if hold_id not in self._active_hold_ids:
                        raise ValueError(f"hold {hold_id} is not active")
                    self._active_hold_ids.discard(hold_id)
                    self._replay_keys.add(key)
                    self._op_id_payload[op_id] = (action, hold_id, items_frozenset)

        except Exception:
            # Rollback all mutable state to the snapshot taken before the batch
            self._free = {sku: v for sku, v in _free_snapshot.items()}
            self._hold_items = {hid: dict(items) for hid, items in _hold_items_snapshot.items()}
            self._active_hold_ids = set(_active_hold_snapshot)
            self._used_hold_ids = set(_used_hold_snapshot)
            self._replay_keys = set(_replay_snapshot)
            self._op_id_payload = {opid: payload for opid, payload in _op_id_payload_snapshot.items()}
            raise

        return {sku: self._free[sku] for sku in self._stock}
```

---

## code-priority-timeline [nemotron-3.5-lightning:latest]

- model: `nemotron-3.5-lightning:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:553.5s  total:568.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:❌  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:—  test_boundaries:—  test_differential:—  test_nested:—
- Ollama: tag_digest=e6905fffe2e2d9bbe325a9a2d2e074e3bd32683721bc6dfba409dede2f17f4dc, done_reason=stop, prompt_tokens=348, output_tokens=46121, load_s=0.002233937, prompt_eval_s=0.490936, eval_s=567.764305, provider_total_s=568.415717572
- code: expected 2 source blocks, received 1

```python
from __future__ import annotations
from collections import defaultdict
import heapq


def resolve(feed):
    """
    Given an iterable of (job, revision, start, end, priority) tuples,
    return a dictionary mapping each surviving job to its (start, end, priority)
    from the highest revision that is not a delete.
    
    Delete events have start=None, end=None, priority=None.
    If the highest revision for a job is a delete, that job is omitted.
    If any (job, revision) group contains two different payloads, ValueError is raised.
    Identical events may repeat without error.
    """
    # Group events by (job, revision)
    groups = defaultdict(list)
    for job, revision, start, end, priority in feed:
        groups[(job, revision)].append((start, end, priority))

    # Validate: within each (job, revision) all payloads must be identical
    for key, events in groups.items():
        first_payload = events[0][:3]  # (start, end, priority)
        for ev in events[1:]:
            if ev[:3] != first_payload:
                raise ValueError(
                    f"Different payloads for ({key[0]}, {key[1]})"
                )

    # Collect all revisions per job
    job_revs = defaultdict(list)  # job -> list of (revision, start, end, priority)
    for (job, rev), events in groups.items():
        # All events in the group share the same payload; take the first
        start, end, priority = events[0]
        job_revs[job].append((rev, start, end, priority))

    # For each job, keep the payload from the highest revision
    result = {}
    for job, revs in job_revs.items():
        max_rev = max(rev for rev, _, _, _ in revs)
        # There is exactly one entry per revision per job (validated above)
        max_entry = next(e for e in revs if e[0] == max_rev)
        rev, start, end, priority = max_entry
        # If the highest revision is a delete (all three payload fields are None),
        # omit the job
        if start is None and end is None and priority is None:
            continue
        result[job] = (start, end, priority)

    return result


def assign(feed):
    """
    Given an iterable of (job, revision, start, end, priority) tuples,
    return a list of (start, end, job) tuples describing the schedule
    of the winning job at every occupied time span.
    
    - Higher priority wins.
    - Ties in priority are broken by lexicographically smallest job name.
    - Adjacent spans with the same winner are merged.
    - Idle gaps (time with no active job) are omitted from the output.
    - O(n log n) time, O(n) space independent of the time range.
    """
    jobs = resolve(feed)
    if not jobs:
        return []

    # Build events: for each surviving job interval (start, end, priority, job)
    events_at_time = defaultdict(list)
    all_times = set()
    for job, (start, end, priority) in jobs.items():
        all_times.add(start)
        all_times.add(end)
        events_at_time[start].append((priority, job, "add"))
        events_at_time[end].append((priority, job, "remove"))

    # At each time, process 'remove' before 'add' to correctly model
    # half-open intervals [start, end).
    for t in events_at_time:
        events_at_time[t].sort(key=lambda x: 0 if x[2] == "remove" else 1)

    unique_times = sorted(all_times)

    # Active interval tracking: max-heap via min-heap of (-priority, job)
    active = []          # min-heap of (-priority, job)
    active_count = defaultdict(int)  # (priority, job) -> count of active intervals

    prev_winner = None
    prev_time = None
    output = []

    # Sweep over every interval between consecutive unique event times
    for i in range(len(unique_times) - 1):
        t = unique_times[i]
        next_t = unique_times[i + 1]

        # Apply all events happening exactly at time t
        for priority, job, typ in events_at_time[t]:
            key = (priority, job)
            if typ == "add":
                active_count[key] += 1
                heapq.heappush(active, (-priority, job))
            else:  # "remove"
                active_count[key] -= 1

        # Determine current winner (highest priority, then smallest job name)
        curr_winner = None
        while active:
            neg_p, j = active[0]
            p = -neg_p
            if active_count[(p, j)] > 0:
                curr_winner = j
                break
            else:
                heapq.heappop(active)

        if curr_winner is not None:
            if prev_winner is None:
                prev_time = t
                prev_winner = curr_winner
            elif prev_winner == curr_winner:
                # Same winner continues; do nothing, span extends
                pass
            else:
                # Winner changed – close the previous span
                output.append((prev_time, t, prev_winner))
                prev_time = t
                prev_winner = curr_winner
        else:  # curr_winner is None (idle)
            if prev_winner is not None:
                output.append((prev_time, t, prev_winner))
                prev_winner = None
                prev_time = t  # idle gap starts here, but we omit it

    # Close the very last span if it is still occupied
    if prev_winner is not None:
        output.append((prev_time, unique_times[-1], prev_winner))

    # Coalesce adjacent spans with the same winner (if they touch in time)
    if not output:
        return []
    merged = [output[0]]
    for span in output[1:]:
        prev = merged[-1]
        curr = span
        if prev[2] == curr[2] and prev[1] == curr[0]:
            merged[-1] = (prev[0], curr[1], prev[2])
        else:
            merged.append(curr)

    return merged
```

---

## code-chip-maze#2 [nemotron-3.5-lightning:latest]

- model: `nemotron-3.5-lightning:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:380.3s  total:394.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:✅  test_ties-and-validation:✅  test_exhaustive-routes:✅  test_large-maps:✅
- Ollama: tag_digest=e6905fffe2e2d9bbe325a9a2d2e074e3bd32683721bc6dfba409dede2f17f4dc, done_reason=stop, prompt_tokens=283, output_tokens=30501, load_s=0.002610904, prompt_eval_s=0.446693, eval_s=393.764743, provider_total_s=394.377082771
- code: 4/4 groups passed

# escape.py

```python
from collections import deque


def escape(rows):
    """
    Find a shortest route through a chip factory.
    
    rows: list of strings representing the factory map.
    Returns the shortest move string ending at G, breaking ties
    lexicographically with D < L < R < U. Returns None if G is unreachable.
    Raises ValueError for any malformed map.
    """
    # ---- validation ----
    if not rows or not rows[0]:
        raise ValueError("Map is empty")
    n = len(rows)
    m = len(rows[0])
    if n * m > 6400:
        raise ValueError("Map exceeds maximum cell count (6400)")
    for row in rows:
        if len(row) != m:
            raise ValueError("Map is not a nonempty rectangle")
        for ch in row:
            if ch not in "SG#.abAB":
                raise ValueError(f"Invalid symbol '{ch}' in map")
    s_count = sum(row.count('S') for row in rows)
    g_count = sum(row.count('G') for row in rows)
    if s_count != 1 or g_count != 1:
        raise ValueError("Map must have exactly one start S and one goal G")
    chip_total = sum(row.count('a') + row.count('b') for row in rows)
    if chip_total > 6:
        raise ValueError("Map has more than six lowercase chips total")

    # ---- locate S, G, and chip positions ----
    start = goal = None
    chip_types = []          # chip_types[i] is 'a' or 'b'
    chip_idx_map = {}        # (r, c) -> index for chip cells
    for i in range(n):
        for j in range(m):
            ch = rows[i][j]
            if ch == 'S':
                start = (i, j)
            elif ch == 'G':
                goal = (i, j)
            elif ch in 'ab':
                chip_idx_map[(i, j)] = len(chip_types)
                chip_types.append(ch)

    sr, sc = start
    gr, gc = goal
    K = len(chip_types)          # total number of chip cells (≤ 6)

    # ---- BFS over state space ----
    # state: (row, col, carried_a, carried_b, mask)
    #   carried_a / carried_b : number of 'a' / 'b' chips currently held
    #   mask : bitmask (≤ 6 bits) of chip cells that have been stepped on
    #           (once a bit is set, that cell becomes floor permanently)
    q = deque()
    start_state = (sr, sc, 0, 0, 0)   # carried_a, carried_b, mask
    q.append((sr, sc, 0, 0, 0, ""))
    visited = set()
    visited.add((sr, sc, 0, 0, 0))

    # directions in the required lexicographic tie-breaking order:
    # D < L < R < U
    dirs = [('D', 1, 0), ('L', 0, -1), ('R', 0, 1), ('U', -1, 0)]

    while q:
        r, c, ca, cb, mask, path = q.popleft()

        # reached the goal – first time is shortest + lexicographically smallest
        if r == gr and c == gc:
            return path

        for move, dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < n and 0 <= nc < m):
                continue
            if rows[nr][nc] == '#':
                continue

            cell = rows[nr][nc]
            new_ca = ca
            new_cb = cb
            new_mask = mask

            if cell == 'A':
                if new_ca == 0:
                    continue          # cannot enter without a chip
                new_ca -= 1
            elif cell == 'B':
                if new_cb == 0:
                    continue
                new_cb -= 1
            elif cell == 'a':
                if (nr, nc) in chip_idx_map:
                    idx = chip_idx_map[(nr, nc)]
                    if not (mask & (1 << idx)):
                        new_mask = mask | (1 << idx)
                        new_ca += 1
                    # if bit already set, cell is floor – do nothing
            elif cell == 'b':
                if (nr, nc) in chip_idx_map:
                    idx = chip_idx_map[(nr, nc)]
                    if not (mask & (1 << idx)):
                        new_mask = mask | (1 << idx)
                        new_cb += 1
                # else: should not happen due to validation

            state = (nr, nc, new_ca, new_cb, new_mask)
            if state not in visited:
                visited.add(state)
                q.append((nr, nc, new_ca, new_cb, new_mask, path + move))

    # goal unreachable
    return None
```

---

## code-build-schedule#2 [nemotron-3.5-lightning:latest]

- model: `nemotron-3.5-lightning:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:323.4s  total:334.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=e6905fffe2e2d9bbe325a9a2d2e074e3bd32683721bc6dfba409dede2f17f4dc, done_reason=stop, prompt_tokens=321, output_tokens=27378, load_s=0.002235349, prompt_eval_s=0.46244, eval_s=333.760934, provider_total_s=334.386770101
- code: 4/4 groups passed

# scheduler.py

```python
import heapq
from collections import deque


def schedule(jobs, workers):
    """
    Schedule jobs on parallel workers using a critical-path priority
    estimate. Returns a list of (job_name, worker_id, start_tick,
    finish_tick) tuples in start order, then worker ID order.

    Args:
        jobs: dict mapping job name to (duration, prerequisites list).
        workers: integer number of workers (0-based IDs).

    Raises:
        ValueError if workers < 1, a prerequisite name is missing from jobs,
        or a dependency cycle exists (even in disconnected components).
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")

    # ------------------------------------------------------------------
    # 1. Validation & graph construction (do not mutate `jobs`)
    # ------------------------------------------------------------------
    prereqs = {}
    for job, (duration, deps) in jobs.items():
        # repeated names in a list count once
        unique_deps = list(set(deps))
        for d in unique_deps:
            if d not in jobs:
                raise ValueError(f"Missing dependency: {d}")
        prereqs[job] = unique_deps

    # build reverse adjacency: who depends on whom
    dependents = {job: [] for job in jobs}
    for job, pre in prereqs.items():
        for p in pre:
            dependents[p].append(job)

    # ------------------------------------------------------------------
    # 2. Cycle detection & topological sort (Kahn's algorithm)
    # ------------------------------------------------------------------
    in_degree = {job: len(prereqs[job]) for job in jobs}
    queue = deque([job for job in jobs if in_degree[job] == 0])
    topo = []
    while queue:
        node = queue.popleft()
        topo.append(node)
        for dep in dependents[node]:
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                queue.append(dep)

    if len(topo) != len(jobs):
        raise ValueError("Cycle detected in job dependencies")

    # ------------------------------------------------------------------
    # 3. Compute static critical-path priority for each job
    #    priority(job) = duration(job) + max(priority of dependents, else 0)
    # ------------------------------------------------------------------
    priority = {}
    for job in reversed(topo):
        if dependents[job]:
            max_dep_pri = max(priority[dep] for dep in dependents[job])
        else:
            max_dep_pri = 0
        priority[job] = jobs[job][0] + max_dep_pri

    # ------------------------------------------------------------------
    # 4. Event-driven simulation
    # ------------------------------------------------------------------
    remaining_prereq = {job: len(prereqs[job]) for job in jobs}
    ready = set(job for job in jobs if remaining_prereq[job] == 0)

    avail = list(range(workers))
    heapq.heapify(avail)          # min-heap of free worker IDs

    busy = []                      # min-heap of (finish_tick, worker_id, job_name)

    output = []
    t = 0
    total_jobs = len(jobs)

    while len(output) < total_jobs:
        # --- process ALL finishes that occur at time t ---
        while busy and busy[0][0] == t:
            ft, wid, jname = heapq.heappop(busy)
            heapq.heappush(avail, wid)
            for dep in dependents[jname]:
                remaining_prereq[dep] -= 1
                if remaining_prereq[dep] == 0:
                    ready.add(dep)

        # --- fill free workers in increasing ID order ---
        while avail and ready:
            w = heapq.heappop(avail)                      # smallest free ID
            # highest priority first, ties broken by lex smallest name
            best_job = min(ready, key=lambda j: (-priority[j], j))
            ready.remove(best_job)

            dur = jobs[best_job][0]
            start_t = t
            finish_t = t + dur
            output.append((best_job, w, start_t, finish_t))
            heapq.heappush(busy, (finish_t, w, best_job))

        if len(output) == total_jobs:
            break

        # --- advance time to the next job completion ---
        if not busy:
            # should not happen for a valid DAG with remaining work,
            # but guard against infinite loops
            break
        t = busy[0][0]

    # --- return in start order, then worker ID order ---
    output.sort(key=lambda x: (x[2], x[1]))
    return output
```

---

## code-stream-log#2 [nemotron-3.5-lightning:latest]

- model: `nemotron-3.5-lightning:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:448.6s  total:458.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:❌  test_errors:✅  test_streaming:❌  test_integration:✅
- Ollama: tag_digest=e6905fffe2e2d9bbe325a9a2d2e074e3bd32683721bc6dfba409dede2f17f4dc, done_reason=stop, prompt_tokens=353, output_tokens=36903, load_s=0.00237537, prompt_eval_s=0.469364, eval_s=457.511522, provider_total_s=458.136271954
- code: 2/4 groups passed · fragmentation: raise ValueError("incomplete frame: expected more data bytes") ValueError: incomplete frame: expected more data bytes · streaming: raise AssertionError("read too far") AssertionError: read too far

# frames.py

```python
# frames.py
def decode(chunks):
    """Decode frames from an iterable of bytes chunks. Yield payload bytes."""
    it = iter(chunks)
    state = 'LEN_DIGIT'
    remaining = 0
    payload = bytearray()
    digits = b''
    
    chunk_iter = it
    cur_chunk = b''
    cur_idx = 0
    
    def refill():
        nonlocal cur_chunk, cur_idx
        if cur_idx < len(cur_chunk):
            return
        try:
            cur_chunk = next(chunk_iter)
            cur_idx = 0
        except StopIteration:
            cur_chunk = b''
    
    def consume():
        nonlocal cur_idx
        if cur_idx < len(cur_chunk):
            b = cur_chunk[cur_idx]
            cur_idx += 1
            return b
        refill()
        if cur_idx < len(cur_chunk):
            b = cur_chunk[cur_idx]
            cur_idx += 1
            return b
        return None  # EOF
    
    refill()
    
    while True:
        if state == 'LEN_DIGIT':
            b = consume()
            if b is None:
                if not digits:
                    # No digits read, input ended. Empty input or end after last frame.
                    return
                else:
                    raise ValueError("incomplete frame")
            if 0x30 <= b <= 0x39:
                digits += bytes([b])
                # Immediate leading zero rejection
                if len(digits) > 1 and digits[0] == 0x30:
                    raise ValueError("leading zero in length prefix")
            elif b == 0x3A:  # ':'
                if not digits:
                    raise ValueError("missing length prefix")
                if len(digits) > 5:
                    raise ValueError("length prefix exceeds 65535")
                val = int(digits)
                if val > 65535:
                    raise ValueError("length prefix exceeds 65535")
                remaining = val
                payload = bytearray()
                state = 'DATA_REMAIN'
            else:
                raise ValueError("malformed length prefix")
        
        elif state == 'DATA_REMAIN':
            while remaining > 0:
                b = consume()
                if b is None:
                    raise ValueError("incomplete frame: expected more data bytes")
                payload.append(b)
                remaining -= 1
            state = 'COMMA'
        
        elif state == 'COMMA':
            b = consume()
            if b is None or b != 0x2C:
                raise ValueError("expected comma after frame payload")
            yield bytes(payload)
            payload = bytearray()
            remaining = 0
            digits = b''
            state = 'LEN_DIGIT'
```

# logbook.py

```python
# logbook.py
import json
from frames import decode


def totals(chunks):
    """Return a dict mapping sensor to the sum of its deltas, retaining zero totals."""
    result = {}
    for payload in decode(chunks):
        try:
            text = payload.decode('utf-8')
        except UnicodeDecodeError:
            raise ValueError("payload not valid UTF-8")
        
        def pairs_hook(pairs):
            keys = [k for k, v in pairs]
            if len(keys) != len(set(keys)):
                raise ValueError("duplicate JSON keys")
            return dict(pairs)
        
        try:
            obj = json.loads(text, object_pairs_hook=pairs_hook)
        except json.JSONDecodeError as e:
            raise ValueError(f"invalid JSON: {e}")
        
        if not isinstance(obj, dict):
            raise ValueError("JSON payload is not an object")
        keys = set(obj.keys())
        if keys != {'sensor', 'delta'}:
            raise ValueError("JSON object must have exactly 'sensor' and 'delta' keys")
        
        sensor = obj['sensor']
        delta = obj['delta']
        
        if not isinstance(sensor, str) or sensor == "":
            raise ValueError("sensor must be a nonempty string")
        if not (isinstance(delta, int) and not isinstance(delta, bool)):
            raise ValueError("delta must be an integer excluding booleans")
        
        if sensor in result:
            result[sensor] += delta
        else:
            result[sensor] = delta
    
    return result
```

---

## code-regression-tests#2 [nemotron-3.5-lightning:latest]

- model: `nemotron-3.5-lightning:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:112.7s  total:126.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:❌  test_capacity:✅  test_order:❌  test_contracts:✅
- Ollama: tag_digest=e6905fffe2e2d9bbe325a9a2d2e074e3bd32683721bc6dfba409dede2f17f4dc, done_reason=stop, prompt_tokens=303, output_tokens=10463, load_s=0.002478946, prompt_eval_s=0.464933, eval_s=126.162086, provider_total_s=126.748650328
- code: 2/4 groups passed · weight: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: missed defect: carry · order: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: missed defect: sorted

# test_shipments.py
```python
import unittest
from shipments import plan


class TestShipmentsPlan(unittest.TestCase):
    def test_empty_input_returns_empty_list(self):
        self.assertEqual(plan([], 10, 5), [])

    def test_empty_input_invalid_limit_raises_valueerror(self):
        with self.assertRaises(ValueError):
            plan([], 0, 5)
        with self.assertRaises(ValueError):
            plan([], -1, 5)
        with self.assertRaises(ValueError):
            plan([], True, 5)

    def test_empty_input_invalid_slots_raises_valueerror(self):
        with self.assertRaises(ValueError):
            plan([], 10, 0)
        with self.assertRaises(ValueError):
            plan([], 10, -1)
        with self.assertRaises(ValueError):
            plan([], 10, True)

    def test_single_item_within_limit_and_slots(self):
        self.assertEqual(plan([("a", 3)], 10, 1), [("a",)])

    def test_multiple_items_single_batch(self):
        self.assertEqual(plan([("a", 2), ("b", 3)], 10, 5), [("a", "b")])

    def test_split_by_weight_limit(self):
        self.assertEqual(plan([("a", 3), ("b", 3)], 5, 10), [("a",), ("b",)])

    def test_split_by_slots_limit(self):
        self.assertEqual(plan([("a", 2), ("b", 2)], 10, 1), [("a",), ("b",)])

    def test_interacting_splits_limit_and_slots(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1)], 10, 2),
            [("a", "b"), ("c",)],
        )

    def test_weight_above_limit_raises_valueerror(self):
        with self.assertRaises(ValueError):
            plan([("a", 6)], 5, 10)

    def test_limit_zero_raises_valueerror(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 0, 1)

    def test_negative_limit_raises_valueerror(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], -1, 1)

    def test_boolean_limit_raises_valueerror(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], True, 1)
        with self.assertRaises(ValueError):
            plan([("a", 1)], False, 1)

    def test_boolean_slots_raises_valueerror(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 1, True)
        with self.assertRaises(ValueError):
            plan([("a", 1)], 1, False)

    def test_zero_weight_raises_valueerror(self):
        with self.assertRaises(ValueError):
            plan([("a", 0)], 5, 10)

    def test_negative_weight_raises_valueerror(self):
        with self.assertRaises(ValueError):
            plan([("a", -1)], 5, 10)

    def test_float_weight_raises_valueerror(self):
        with self.assertRaises(ValueError):
            plan([("a", 1.5)], 5, 10)

    def test_input_preservation(self):
        items = [("a", 1), ("b", 2)]
        original = [("a", 1), ("b", 2)]
        plan(items, 10, 5)
        self.assertEqual(items, original)

    def test_repeated_labels_preserved(self):
        self.assertEqual(plan([("a", 1), ("a", 1)], 5, 5), [("a", "a")])

    def test_boundary_weight_equal_to_limit(self):
        self.assertEqual(plan([("a", 5)], 5, 2), [("a",)])
        self.assertEqual(plan([("a", 2), ("b", 3)], 5, 10), [("a", "b")])

    def test_slots_one_each_item_separate(self):
        self.assertEqual(
            plan([("a", 1), ("b", 2), ("c", 3)], 10, 1),
            [("a",), ("b",), ("c",)],
        )

    def test_interacting_constraints_batch_formed_by_limit_then_slots(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1)], 10, 2),
            [("a", "b"), ("c",)],
        )

    def test_multiple_batches_due_to_both_constraints(self):
        self.assertEqual(
            plan([("a", 2), ("b", 2), ("c", 2)], 3, 2),
            [("a",), ("b",), ("c",)],
        )

    def test_order_preserved(self):
        items = [("z", 1), ("a", 1), ("m", 1)]
        result = plan(items, 5, 2)
        self.assertEqual(result, [("z", "a"), ("m",)])


if __name__ == "__main__":
    unittest.main()
```

---

## code-batch-fetch#2 [nemotron-3.5-lightning:latest]

- model: `nemotron-3.5-lightning:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:178.5s  total:184.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:❌  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:❌
- Ollama: tag_digest=e6905fffe2e2d9bbe325a9a2d2e074e3bd32683721bc6dfba409dede2f17f4dc, done_reason=stop, prompt_tokens=328, output_tokens=15141, load_s=0.002351995, prompt_eval_s=0.470737, eval_s=183.712942, provider_total_s=184.270741298
- code: 2/4 groups passed · coalescing: ^^^^^^^^^ TypeError: object of type 'list_iterator' has no len() · cancellation: raise TimeoutError from exc_val TimeoutError

# batch.py
import asyncio
from collections import defaultdict


async def load_many(fetch, keys, limit=4):
    # Validate limit: must be a positive integer, excluding bool (since bool is a subclass of int)
    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    # Map each key to all its positions in the input, preserving input order
    # Keys are hashable and the iterable is finite (possibly one-shot)
    key_indices = defaultdict(list)
    for i, key in enumerate(keys):
        key_indices[key].append(i)

    distinct_keys = list(key_indices.keys())

    # Early return for empty input
    if not distinct_keys:
        return []

    # Semaphore to cap concurrent fetches (including retries) at `limit`
    _semaphore = asyncio.Semaphore(limit)

    # Fetch a single distinct key, with TimeoutError retry and exception mapping
    async def _fetch_key(key):
        async with _semaphore:
            try:
                result = await fetch(key)
            except TimeoutError:
                # Retry once on TimeoutError
                try:
                    result = await fetch(key)
                except Exception:
                    # Failed retry or any other Exception from retry -> None
                    return None
                except asyncio.CancelledError:
                    # Propagate CancelledError to cancel the batch
                    raise
            except asyncio.CancelledError:
                # Propagate CancelledError from the initial fetch
                raise
            except Exception:
                # Map any other raised Exception to None (no retry)
                return None
            # Preserve all successful values, even if the returned value is an Exception instance
            return result

    # Launch one task per distinct key; TaskGroup ensures CancelledError cancels the whole batch
    tasks = []
    async with asyncio.TaskGroup() as tg:
        for key in distinct_keys:
            tasks.append(tg.create_task(_fetch_key(key)))

    # Collect results mapping each distinct key to its fetched value
    results_dict = {}
    for key, task in zip(distinct_keys, tasks):
        results_dict[key] = task.result()

    # Build the output list in input order, coalescing duplicate keys to the same result object
    output = [None] * len(keys)
    for key, indices in key_indices.items():
        result = results_dict[key]
        for i in indices:
            output[i] = result

    return output

---

## code-profile-merge#2 [nemotron-3.5-lightning:latest]

- model: `nemotron-3.5-lightning:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:553.1s  total:570.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:❌  test_inheritance:❌  test_graph-errors:❌  test_deep-chain:❌
- Ollama: tag_digest=e6905fffe2e2d9bbe325a9a2d2e074e3bd32683721bc6dfba409dede2f17f4dc, done_reason=stop, prompt_tokens=497, output_tokens=45060, load_s=0.00231618, prompt_eval_s=0.494457, eval_s=570.306714, provider_total_s=570.908483995
- code: 0/4 groups passed · overlay: ^^^^^^^^^ TypeError: 'int' object is not iterable · inheritance: ^^^^^^^ NameError: name 'overlay' is not defined · graph-errors: ^^^^^^^ NameError: name 'overlay' is not defined · deep-chain: ^^^^^^^ NameError: name 'overlay' is not defined

# `layers.py` — recursive merge of profile settings

```python
def overlay(base, changes):
    """Recursively merge *changes* into *base*, returning a new dict.

    Only the exact dict ``{"$delete": True}`` as a value deletes a key.
    Lists and scalar values (including ``False``, ``None``) replace wholesale;
    lists are shallow-copied so the returned dict never shares mutable objects
    with the inputs.

    Does **not** modify *base* or *changes*.
    """
    def _is_marker(v):
        return (isinstance(v, dict) and len(v) == 1 and
                "$delete" in v and v["$delete"] is True)

    def _copy_val(v):
        return v.copy() if isinstance(v, list) else v

    def _copy_dict(d):
        if not isinstance(d, dict):
            return _copy_val(d)
        out = {}
        for k, v in d.items():
            out[k] = _copy_dict(v)
        return out

    def _merge(base_dict, changes_dict):
        out = {}
        deleted = set()
        for k, v in changes_dict.items():
            if _is_marker(v):
                deleted.add(k)
            elif isinstance(v, dict):
                out[k] = _merge(base_dict.get(k, {}), v)
            else:
                out[k] = _copy_val(v)
        for k in base_dict:
            if k not in deleted and k not in changes_dict:
                out[k] = _copy_dict(base_dict[k])
        return out

    if not isinstance(base, dict) or not isinstance(changes, dict):
        # Per spec inputs are dict trees; return empty dict for safety.
        return {}

    return _merge(base, changes)
```

# `resolve.py` — iterative profile inheritance resolution

```python
def resolve(profiles, name):
    """Resolve profile inheritance starting from *name*.

    Returns the fully merged settings dict.
    Raises ``KeyError`` if a profile name is not found.
    Raises ``ValueError`` if a cycle is detected, with the active‑path tuple
    as described in the specification.

    Uses no recursion, so chains of 5000+ profiles never hit Python's
    recursion limit.
    """
    if name not in profiles:
        raise KeyError(name)

    # 0 = unvisited, 1 = in current DFS stack, 2 = fully resolved
    state = {}
    # memoised fully‑resolved merged dict per profile name
    resolved = {}

    # Each frame simulates one call of the recursive resolver.
    #   'prof'      – profile name
    #   'path'      – tuple of ancestors from the original ``name`` down to
    #                 the parent of this ``prof`` (used for cycle detection)
    #   'parents'   – list of parent profile names (in the order given by ``extends``)
    #   'idx'       – next parent index to process
    #   'merged'    – accumulated merged dict so far for this profile
    #   'stage'     – 0 = validate/setup, 1 = processing parents,
    #                 2 = apply own ``settings``, 3 = done, returning result
    stack = []

    # --- initial frame ---
    init = {
        'prof': name,
        'path': (),          # path before this prof (empty at root)
        'parents': None,
        'idx': 0,
        'merged': {},
        'stage': 0
    }
    stack.append(init)

    while stack:
        frame = stack[-1]
        prof = frame['prof']

        # --------------------------------------------------------------
        # stage 0 : validate and set up the current profile
        # --------------------------------------------------------------
        if frame['stage'] == 0:
            if prof not in profiles:
                raise KeyError(prof)
            if prof in frame['path']:
                idx = list(frame['path']).index(prof)
                raise ValueError(tuple(list(frame['path'])[idx:] + [prof]))

            spec = profiles[prof]
            extends = spec.get("extends")
            if extends is None:
                parents_list = []
            elif isinstance(extends, str):
                parents_list = [extends]
            else:
                parents_list = extends          # already ordered list

            frame['parents'] = parents_list
            frame['idx'] = 0
            frame['merged'] = {}
            frame['stage'] = 1                # move to parent processing

        # --------------------------------------------------------------
        # stage 1 : resolve every parent (left‑to‑right), overlay results
        # --------------------------------------------------------------
        elif frame['stage'] == 1:
            parents = frame['parents']
            idx = frame['idx']

            if idx < len(parents):
                parent = parents[idx]

                if parent not in profiles:
                    raise KeyError(parent)

                # ----- diamond memoisation -----
                p_state = state.get(parent, 0)

                if p_state == 2:                      # already fully resolved
                    merged_result = resolved[parent]
                    frame['merged'] = overlay(frame['merged'], merged_result)
                    frame['idx'] += 1
                    continue                            # process next parent

                if p_state == 1:                      # cycle (should be caught by stage‑0,
                    # but kept as a safety net)
                    cycle_path = frame['path'] + (prof,)
                    idx2 = list(cycle_path).index(parent)
                    raise ValueError(tuple(list(cycle_path)[idx2:] + [parent]))

                # unvisited parent → push new frame
                state[parent] = 1
                child_path = frame['path'] + (prof,)

                new_frame = {
                    'prof': parent,
                    'path': child_path,
                    'parents': None,
                    'idx': 0,
                    'merged': {},
                    'stage': 0
                }
                stack.append(new_frame)
                continue                            # dive into child

            # all parents processed → apply this profile's own ``settings``
            frame['stage'] = 2

        # --------------------------------------------------------------
        # stage 2 : apply this profile's own ``settings`` dict
        # --------------------------------------------------------------
        elif frame['stage'] == 2:
            own = profiles[prof].get("settings", {})
            frame['merged'] = overlay(frame['merged'], own)
            frame['stage'] = 3                  # mark ready to return

        # --------------------------------------------------------------
        # stage 3 : this profile is done; propagate result upward
        # --------------------------------------------------------------
        elif frame['stage'] == 3:
            if len(stack) == 1:                 # the initial ``name`` frame
                return frame['merged']

            completed = stack.pop()
            state[completed['prof']] = 2
            resolved[completed['prof']] = completed['merged']

            top = stack[-1]
            # overlay the child's resolved dict into the parent's accumulating merge
            top['merged'] = overlay(top['merged'], completed['merged'])
            top['idx'] += 1
            # top stays in stage 1; the next loop iteration will handle the next parent

    # control never reaches here
```

---

## code-reservation-ledger#2 [nemotron-3.5-lightning:latest]

- model: `nemotron-3.5-lightning:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:333.3s  total:348.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:❌  test_replay:❌  test_rollback:❌  test_validation:❌
- Ollama: tag_digest=e6905fffe2e2d9bbe325a9a2d2e074e3bd32683721bc6dfba409dede2f17f4dc, done_reason=stop, prompt_tokens=360, output_tokens=28492, load_s=0.002393347, prompt_eval_s=0.471568, eval_s=348.159963, provider_total_s=348.791865148
- code: 0/4 groups passed · lifecycle: ^^^^^^^^ IndentationError: expected an indented block after 'if' statement on line 98 · replay: ^^^^^^^^ IndentationError: expected an indented block after 'if' statement on line 98 · rollback: ^^^^^^^^ IndentationError: expected an indented block after 'if' statement on line 98 · validation: ^^^^^^^^ IndentationError: expected an indented block after 'if' statement on line 98

# inventory.py

```python
class Ledger:
    def __init__(self, stock: dict[str, int]):
        self._original = dict(stock)
        self._free = dict(stock)
        self._holds: dict[str, dict] = {}
        self._all_hold_ids: set[str] = set()
        self._history: dict[str, tuple] = {}  # op_id -> (action, hold_id, items_key)

    def available(self) -> dict[str, int]:
        return dict(self._free)

    def apply(self, commands):
        # Snapshot state for atomic rollback
        snapshot_free = dict(self._free)
        snapshot_holds = {k: dict(v) for k, v in self._holds.items()}
        snapshot_all_hold_ids = set(self._all_hold_ids)
        snapshot_history = dict(self._history)

        try:
            for command in commands:
                op_id, action, hold_id, items = command

                # Validate operation_id
                if not isinstance(op_id, str) or op_id == '':
                    raise ValueError(f"Invalid operation_id: {op_id!r}")

                # Validate action
                if action not in ('hold', 'cancel', 'ship'):
                    raise ValueError(f"Invalid action: {action!r}")

                # Validate items is a dict
                if not isinstance(items, dict):
                    raise ValueError("Items must be a dict")

                if action == 'hold':
                    # Validate items nonempty
                    if len(items) == 0:
                        raise ValueError("hold requires nonempty items")

                    # Validate item types and known SKUs
                    for sku, qty in items.items():
                        if sku not in self._original:
                            raise ValueError(f"Unknown SKU: {sku!r}")
                        if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
                            raise ValueError(
                                f"Invalid quantity for SKU {sku!r}: {qty!r}. "
                                "Must be positive int, not bool."
                            )

                    # Compute replay key (key order ignored)
                    items_key = frozenset(items.items())

                    # Check replay
                    if op_id in self._history:
                        prev_action, prev_hold_id, prev_items_key = self._history[op_id]
                        if (action == prev_action and
                            hold_id == prev_hold_id and
                            items_key == prev_items_key):
                            # Replay no-op; invalid item types already rejected above
                            continue
                        else:
                            raise ValueError("Conflict: operation_id already used with different payload")

                    # Validate hold_id never used before
                    if hold_id in self._all_hold_ids:
                        raise ValueError(f"Hold ID {hold_id!r} has already been used")

                    # Check overdraw: for each sku, qty <= free[sku]
                    for sku, qty in items.items():
                        if qty > self._free.get(sku, 0):
                            raise ValueError(
                                f"Overdraw on SKU {sku!r}: requested {qty}, available {self._free.get(sku, 0)}"
                            )

                    # Deduct from free stock
                    for sku, qty in items.items():
                        self._free[sku] -= qty

                    # Create hold record
                    total_units = sum(items.values())
                    self._holds[hold_id] = {"items": dict(items), "units": total_units, "active": True}
                    self._all_hold_ids.add(hold_id)

                    # Record in history
                    self._history[op_id] = ('hold', hold_id, items_key)

                elif action == 'cancel':
                    if len(items) != 0:
                        raise ValueError("cancel requires empty items")

                    if hold_id not in self._holds or not self._holds[hold_id]["active"]:
                        raise ValueError(f"Hold {hold_id!r} is not active")

                    # Check replay
                    items_key = frozenset()
                    if op_id in self._history:
                        prev_action, prev_hold_id, prev_items_key = self._history[op_id]
                        if (action == prev_action and
                            hold_id == prev_hold_id and
                            items_key == prev_items_key):
                        continue
                    else:
                        raise ValueError("Conflict: operation_id already used with different payload")

                    # Restore units to free stock
                    hold_info = self._holds[hold_id]
                    for sku, qty in hold_info["items"].items():
                        self._free[sku] = self._free.get(sku, 0) + qty

                    # Close hold permanently
                    hold_info["active"] = False

                    # Record in history
                    self._history[op_id] = ('cancel', hold_id, frozenset())

                elif action == 'ship':
                    if len(items) != 0:
                        raise ValueError("ship requires empty items")

                    if hold_id not in self._holds or not self._holds[hold_id]["active"]:
                        raise ValueError(f"Hold {hold_id!r} is not active")

                    # Check replay
                    items_key = frozenset()
                    if op_id in self._history:
                        prev_action, prev_hold_id, prev_items_key = self._history[op_id]
                        if (action == prev_action and
                            hold_id == prev_hold_id and
                            items_key == prev_items_key):
                        continue
                    else:
                        raise ValueError("Conflict: operation_id already used with different payload")

                    # Close hold permanently, no unit restoration
                    self._holds[hold_id]["active"] = False

                    # Record in history
                    self._history[op_id] = ('ship', hold_id, frozenset())

        except Exception:
            # Atomic rollback: restore all mutable state to pre-batch snapshot
            self._free.clear()
            self._free.update(snapshot_free)
            self._holds.clear()
            self._holds.update(snapshot_holds)
            self._all_hold_ids.clear()
            self._all_hold_ids.update(snapshot_all_hold_ids)
            self._history.clear()
            self._history.update(snapshot_history)
            raise

        return self.available()
```

---

## code-priority-timeline#2 [nemotron-3.5-lightning:latest]

- model: `nemotron-3.5-lightning:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:314.2s  total:323.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:✅  test_boundaries:✅  test_differential:✅  test_nested:✅
- Ollama: tag_digest=e6905fffe2e2d9bbe325a9a2d2e074e3bd32683721bc6dfba409dede2f17f4dc, done_reason=stop, prompt_tokens=348, output_tokens=27065, load_s=0.002380066, prompt_eval_s=0.467782, eval_s=322.739255, provider_total_s=323.357403599
- code: 4/4 groups passed · split by filename comments

# revisions.py
def resolve(feed):
    """
    Given a feed of (job, revision, start, end, priority) tuples,
    return a dict mapping each job to (start, end, priority) at its
    highest revision, omitting jobs whose latest event deletes them.
    Raises ValueError if any (job, revision) has two different payloads.
    """
    payload_map = {}
    for job, rev, start, end, priority in feed:
        payload = (start, end, priority)
        key = (job, rev)
        if key in payload_map:
            existing = payload_map[key]
            if existing != payload:
                raise ValueError(
                    f"Conflict at ({job}, {rev}): existing payload {existing} "
                    f"differs from new {payload}"
                )
        else:
            payload_map[key] = payload

    # Find the highest revision event for each job
    job_latest = {}
    for (job, rev), payload in payload_map.items():
        if job not in job_latest or rev > job_latest[job][0]:
            job_latest[job] = (rev, payload)

    # Build result, omitting jobs whose latest event is a delete
    result = {}
    for job, (rev, payload) in job_latest.items():
        if payload != (None, None, None):
            result[job] = payload
    return result


# timeline.py
from revisions import resolve
import heapq


def assign(feed):
    """
    Given a feed, call resolve to propagate conflicts, then return a list
    of (start, end, job) tuples in time order showing the winner for every
    occupied span. Higher priority wins; ties broken by lexicographically
    smallest job. Adjacent spans of the same winner are coalesced and idle
    gaps are omitted.
    """
    schedule = resolve(feed)
    if not schedule:
        return []

    intervals = []
    job_priority = {}
    for job, (start, end, priority) in schedule.items():
        intervals.append((start, end, job))
        job_priority[job] = priority

    # Create sweep events: (time, type, job)
    # type=0 for end, type=1 for start; sorted so ends process before starts
    events = []
    for s, e, job in intervals:
        events.append((s, 1, job))   # start
        events.append((e, 0, job))   # end
    events.sort(key=lambda x: (x[0], x[1]))

    active = set()
    heap = []  # min-heap of (-priority, job)
    i, n = 0, len(events)
    prev_time = None
    prev_winner = None
    spans = []

    while i < n:
        t = events[i][0]
        # Process all events at time t
        while i < n and events[i][0] == t:
            _, typ, job = events[i]
            if typ == 0:  # end
                active.discard(job)
            else:  # start
                active.add(job)
                p = job_priority[job]
                heapq.heappush(heap, (-p, job))
            i += 1

        # Clean heap top from inactive jobs
        while heap and heap[0][1] not in active:
            heapq.heappop(heap)
        current_winner = heap[0][1] if heap else None

        # Output span from prev_time to t with prev_winner
        if prev_time is not None and prev_winner is not None:
            spans.append((prev_time, t, prev_winner))

        prev_time = t
        prev_winner = current_winner

    # Coalesce adjacent spans of the same winner
    if not spans:
        return []

    coalesced = []
    cur_start, cur_end, cur_job = spans[0]
    for start, end, job in spans[1:]:
        if job == cur_job and start == cur_end:
            cur_end = end
        else:
            coalesced.append((cur_start, cur_end, cur_job))
            cur_start, cur_end, cur_job = start, end, job
    coalesced.append((cur_start, cur_end, cur_job))

    return coalesced

---

## code-chip-maze [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:176.3s  total:187.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:❌  test_ties-and-validation:❌  test_exhaustive-routes:❌  test_large-maps:❌
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=287, output_tokens=22352, load_s=0.003046281, prompt_eval_s=0.197759, eval_s=187.089292, provider_total_s=187.338444038
- code: 0/4 groups passed · consumables: ^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: revisit the junction carrying a chip · ties-and-validation: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError · exhaustive-routes: ^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: ('SBAb#b.#G', None) · large-maps: ^^^^^^^^^^^^^^^^ OverflowError: cannot fit 'int' into an index-sized integer

```python
# escape.py
"""Shortest escape route through a chip factory.

Grid legend
    '#'            wall
    '.'  / 'S'     floor ('S' is the single start cell)
    'G'             the single goal cell
    'a' / 'b'       chips: a chip is picked up the first time its cell is
                     stepped on, after which the cell is permanent floor
    'A' / 'B'       scanners: every entry into one spends one chip of the
                     matching colour, so the cell is only passable while a
                     matching chip is carried

``escape(rows)`` returns the shortest move string built from 'D', 'L', 'R',
'U' (ties broken lexicographically, D < L < R < U) that walks from 'S' to
'G', or ``None`` when 'G' cannot be reached.  A malformed map raises
``ValueError``.  The caller's data is never modified.
"""

from array import array
from collections import deque

__all__ = ["escape"]

_ALLOWED = frozenset("SG#.abAB")


def _validate(rows):
    """Return (height, width) or raise ValueError for a malformed map."""
    if not isinstance(rows, (list, tuple)):
        raise ValueError("map must be given as a list of strings")
    height = len(rows)
    if height == 0:
        raise ValueError("map must contain at least one row")
    width = -1
    for row in rows:
        if not isinstance(row, str):
            raise ValueError("every map row must be a string")
        if width < 0:
            width = len(row)
        elif len(row) != width:
            raise ValueError("map must be a rectangle of equal-width rows")
    if width == 0:
        raise ValueError("map must have positive width")
    return height, width


def _trail(start_code, end_code, back, width):
    """Walk parent links back to the start and build the move string."""
    codes = []
    code = end_code
    while code != start_code:
        codes.append(code)
        code = back[code]
    codes.reverse()
    out = []
    prev_row = codes[0] // width
    prev_col = codes[0] % width
    for code in codes[1:]:
        row = code // width
        col = code % width
        if row != prev_row:
            out.append('D' if row > prev_row else 'U')
        elif col != prev_col:
            out.append('L' if col < prev_col else 'R')
        prev_row = row
        prev_col = col
    return ''.join(out)


def escape(rows):
    height, width = _validate(rows)
    cells = height * width

    wall = bytearray(cells)
    chip_bit = [0] * cells      # 0: no chip here, else the bit of this chip
    chip_kind = [0] * cells     # 0: 'a' chip, 1: 'b' chip
    scanner = [0] * cells       # 0: none, 1: 'A' scanner, 2: 'B' scanner
    start = -1
    goal = -1
    n_start = 0
    n_goal = 0
    n_chip = 0
    n_a = 0
    n_b = 0

    for y in range(height):
        row = rows[y]
        base = y * width
        for x in range(width):
            ch = row[x]
            if ch not in _ALLOWED:
                raise ValueError("unexpected map character %r" % (ch,))
            pos = base + x
            if ch == '#':
                wall[pos] = 1
            elif ch == 'S':
                n_start += 1
                start = pos
            elif ch == 'G':
                n_goal += 1
                goal = pos
            elif ch == 'A':
                scanner[pos] = 1
            elif ch == 'B':
                scanner[pos] = 2
            else:  # 'a' or 'b'
                chip_bit[pos] = 1 << n_chip
                chip_kind[pos] = 1 if ch == 'b' else 0
                n_chip += 1
                if ch == 'b':
                    n_b += 1
                else:
                    n_a += 1

    if n_start != 1:
        raise ValueError("map must contain exactly one start 'S'")
    if n_goal != 1:
        raise ValueError("map must contain exactly one goal 'G'")

    # Ordered neighbours in the tie-break order D, L, R, U (which is also
    # alphabetical), walls already removed so the search loop stays tight.
    moves = [()] * cells
    for y in range(height):
        base = y * width
        for x in range(width):
            pos = base + x
            if wall[pos]:
                continue
            cand = []
            if y + 1 < height:                      # D
                nxt = pos + width
                if not wall[nxt]:
                    cand.append((nxt, chip_bit[nxt], chip_kind[nxt], scanner[nxt]))
            if x:                                    # L
                nxt = pos - 1
                if not wall[nxt]:
                    cand.append((nxt, chip_bit[nxt], chip_kind[nxt], scanner[nxt]))
            if x + 1 < width:                          # R
                nxt = pos + 1
                if not wall[nxt]:
                    cand.append((nxt, chip_bit[nxt], chip_kind[nxt], scanner[nxt]))
            if y:                                       # U
                nxt = pos - width
                if not wall[nxt]:
                    cand.append((nxt, chip_bit[nxt], chip_kind[nxt], scanner[nxt]))
            moves[pos] = tuple(cand)

    # State space: (cell, set of chips already lifted, carried 'a', carried 'b').
    masks = 1 << n_chip
    cap_a = n_a + 1
    cap_b = n_b + 1
    stride = masks * cap_a * cap_b
    total = cells * stride

    seen = bytearray(total)
    back = array('i', [0]) * total

    start_code = start * stride          # mask/carry counters all zero
    seen[start_code] = 1
    queue = deque([start_code])
    pop = queue.popleft
    push = queue.append

    while queue:
        code = pop()
        cb = code % cap_b
        rest = code // cap_b
        ca = rest % cap_a
        rest //= cap_a
        mask = rest % masks
        pos = rest // masks

        for target, bit, kind, gate in moves[pos]:
            new_mask = mask
            new_a = ca
            new_b = cb
            if bit and not mask & bit:      # first visit: lift the chip
                new_mask = mask | bit
                if kind:
                    new_b += 1
                else:
                    new_a += 1
            if gate:                        # scanner spends one chip
                if gate == 1:
                    if new_a == 0:
                        continue
                    new_a -= 1
                else:
                    if new_b == 0:
                        continue
                    new_b -= 1
            new_code = ((target * masks + new_mask) * cap_a + new_a) * cap_b + new_b
            if not seen[new_code]:
                seen[new_code] = 1
                back[new_code] = code
                if target == goal:
                    return _trail(start_code, new_code, back, width)
                push(new_code)

    return None
```

---

## code-build-schedule [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:110.1s  total:121.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=328, output_tokens=14518, load_s=0.002571786, prompt_eval_s=0.183921, eval_s=120.440639, provider_total_s=121.063164798
- code: 4/4 groups passed

```python
# scheduler.py
"""Deterministic list scheduler for a parallel build system.

Scheduling model implemented by :func:`schedule`
------------------------------------------------
* A job runs uninterruptibly for ``duration`` ticks on exactly one worker.
* A job may start only at the tick at which its last prerequisite finishes.
* Priority of a job = its own duration + the largest priority among the jobs
  that *directly* depend on it (zero when nothing depends on it).  This is a
  static "longest weighted path to a sink" estimate that ignores worker limits.
* At tick 0 and at every tick at which some job finishes, *all* finishes at that
  tick are processed first (workers released, dependents made ready), and only
  then are idle workers -- visited in increasing worker-id order -- filled with
  the highest priority ready job, ties broken by the lexicographically smallest
  job name.

Complexity: O((V + E) log V) time and O(V + E) memory, which comfortably covers
4,000 jobs / 20,000 edges, long chains and large numbers of independent jobs.
Only the Python 3.12 standard library is used and ``jobs`` is never mutated.
"""

from __future__ import annotations

import heapq
from collections import deque
from typing import Dict, List, Mapping, Sequence, Tuple

__all__ = ["schedule"]

JobSpec = Tuple[int, Sequence[str]]
ScheduleEntry = Tuple[str, int, int, int]


def schedule(jobs: Mapping[str, JobSpec], workers: int) -> List[ScheduleEntry]:
    """Schedule ``jobs`` on ``workers`` parallel workers.

    Parameters
    ----------
    jobs:
        Mapping of job name -> ``(duration, prerequisites)``.  ``duration`` is a
        positive number of ticks; ``prerequisites`` lists job names that must
        complete first (repeated names count once).
    workers:
        Number of parallel workers (must be >= 1).

    Returns
    -------
    list of ``(job_name, worker_id, start_tick, finish_tick)`` tuples ordered by
    start tick and then by worker id.

    Raises
    ------
    ValueError
        If ``workers`` is below 1, if a prerequisite names an unknown job, or if
        the dependency graph contains a cycle (anywhere, including in a
        disconnected component).
    """
    # ------------------------------------------------------------------ #
    # 1. Validate the worker pool.
    # ------------------------------------------------------------------ #
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise ValueError("workers must be an integer >= 1")
    if workers < 1:
        raise ValueError("workers must be an integer >= 1")

    names = list(jobs)  # snapshot of the keys; `jobs` itself is never touched
    total = len(names)
    if total == 0:
        return []

    duration: Dict[str, int] = {}
    dependents: Dict[str, List[str]] = {name: [] for name in names}
    indegree: Dict[str, int] = {}

    # ------------------------------------------------------------------ #
    # 2. De-duplicate prerequisite lists and verify every dependency exists.
    # ------------------------------------------------------------------ #
    for name in names:
        spec = jobs[name]
        try:
            dur, prereqs = spec
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"job {name!r} must map to a (duration, prerequisites) pair"
            ) from exc

        duration[name] = dur

        seen = set()
        incoming = 0
        for prereq in prereqs:
            if prereq in seen:          # repeated names count once
                continue
            seen.add(prereq)
            if prereq not in jobs:      # missing dependency
                raise ValueError(
                    f"job {name!r} depends on unknown job {prereq!r}"
                )
            dependents[prereq].append(name)
            incoming += 1
        indegree[name] = incoming

    # ------------------------------------------------------------------ #
    # 3. Kahn topological sort over *all* jobs (catches cycles anywhere,
    #    including inside disconnected components).
    # ------------------------------------------------------------------ #
    remaining = dict(indegree)
    queue = deque(name for name in names if remaining[name] == 0)
    order: List[str] = []
    while queue:
        name = queue.popleft()
        order.append(name)
        for nxt in dependents[name]:
            remaining[nxt] -= 1
            if remaining[nxt] == 0:
                queue.append(nxt)

    if len(order) != total:             # some jobs never reached in-degree 0
        raise ValueError("dependency cycle detected")

    # ------------------------------------------------------------------ #
    # 4. Static priorities: own duration + best priority among direct users.
    #    Reverse topological order guarantees users come before their users'
    #    prerequisites, so every required value is already known.
    # ------------------------------------------------------------------ #
    priority: Dict[str, int] = {}
    for name in reversed(order):
        best = 0
        for nxt in dependents[name]:
            value = priority[nxt]
            if value > best:
                best = value
        priority[name] = duration[name] + best

    # ------------------------------------------------------------------ #
    # 5. Discrete-event simulation.
    # ------------------------------------------------------------------ #
    # Ready set: max-heap on priority, ties by smallest name.
    ready: List[Tuple[int, str]] = [
        (-priority[name], name) for name in names if indegree[name] == 0
    ]
    heapq.heapify(ready)

    # Idle worker ids.  Never more than `total` jobs can ever run at once, so
    # ids >= total would never be handed out; clamping keeps the pool small even
    # when `workers` is enormous, without changing any assignment.
    pool = workers if workers < total else total
    free: List[int] = list(range(pool))

    finishing: List[Tuple[int, int, str]] = []  # (finish tick, worker id, job)
    result: List[ScheduleEntry] = []

    now = 0
    while len(result) < total:
        # (a) process *all* completions happening at this tick first
        while finishing and finishing[0][0] <= now:
            _finish_tick, worker_id, name = heapq.heappop(finishing)
            heapq.heappush(free, worker_id)          # worker becomes idle again
            for nxt in dependents[name]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:               # newly ready at this tick
                    heapq.heappush(ready, (-priority[nxt], nxt))

        # (b) fill idle workers in increasing id order, best job each time
        while ready and free:
            _neg_priority, name = heapq.heappop(ready)
            worker_id = heapq.heappop(free)
            start = now
            finish = now + duration[name]
            heapq.heappush(finishing, (finish, worker_id, name))
            result.append((name, worker_id, start, finish))

        # (c) advance to the next completion tick (strictly later)
        if not finishing:
            break  # defensive; unreachable for an acyclic graph with workers >= 1
        now = finishing[0][0]

    result.sort(key=lambda entry: (entry[2], entry[1]))  # start tick, then worker
    return result
```

---

## code-stream-log [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:113.4s  total:121.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:❌  test_errors:✅  test_streaming:❌  test_integration:❌
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=346, output_tokens=14705, load_s=0.002660389, prompt_eval_s=0.191378, eval_s=120.652893, provider_total_s=121.149755516
- code: 1/4 groups passed · fragmentation: raise ValueError( ValueError: malformed frame: expected ',' terminator, got 0x35 · streaming: raise ValueError( ValueError: malformed frame: expected ',' terminator, got 0x31 · integration: raise ValueError("incomplete input: stream ended mid-frame") ValueError: incomplete input: stream ended mid-frame

```python
# frames.py
"""Streaming reader for length-prefixed binary frames.

Wire format: each frame is  count ':' payload ','  where count is an
ASCII decimal integer in 0..65535 with no leading zeros (the single digit
"0" being allowed) and payload is exactly count arbitrary bytes. Frames
are concatenated back to back; nothing may appear between frames.
"""

_DIGIT0 = 0x30
_DIGIT9 = 0x39
_COLON = 0x3A
_COMMA = 0x2C
_MAX_COUNT = 65535

# Parser states.
_S_FIRST = 0    # expecting the first digit of a length count
_S_ZERO = 1     # count began with "0"; only ":" may follow
_S_COUNT = 2    # reading further count digits
_S_PAYLOAD = 3  # reading exactly _need payload bytes
_S_COMMA = 4    # expecting the terminating comma

_END = object()


def decode(chunks):
    """Yield each frame payload as bytes from an iterable of byte chunks.

    Each payload is yielded as soon as its frame is complete, before any
    further input is consumed. Raises ValueError for malformed, out of
    range, or incomplete input; failures of the input iterator itself
    propagate unchanged. Empty input yields nothing.
    """
    it = iter(chunks)
    buf = bytearray()
    pos = 0  # index of the first unprocessed byte in buf
    eof = False
    state = _S_FIRST
    count = 0
    need = 0
    payload = bytearray()

    while True:
        # Ensure at least one input byte is available.
        while pos == len(buf):
            del buf[:pos]
            pos = 0
            if eof:
                break
            chunk = next(it, _END)
            if chunk is _END:
                eof = True
                break
            buf += chunk

        # End of input is valid only while awaiting a fresh count.
        if pos == len(buf):
            if state == _S_FIRST:
                return
            raise ValueError("incomplete input: stream ended mid-frame")

        byte = buf[pos]
        pos += 1

        if state == _S_FIRST:
            if _DIGIT0 <= byte <= _DIGIT9:
                if byte == _DIGIT0:
                    state = _S_ZERO
                else:
                    count = byte - _DIGIT0
                    state = _S_COUNT
            else:
                raise ValueError(
                    f"malformed frame: expected a length digit, got 0x{byte:02x}"
                )
        elif state == _S_ZERO:
            if byte == _COLON:
                need = 0
                state = _S_PAYLOAD
            else:
                raise ValueError("malformed frame: leading zero in length prefix")
        elif state == _S_COUNT:
            if _DIGIT0 <= byte <= _DIGIT9:
                count = count * 10 + (byte - _DIGIT0)
                if count > _MAX_COUNT:
                    raise ValueError("malformed frame: length prefix out of range")
            elif byte == _COLON:
                need = count
                state = _S_PAYLOAD
            else:
                raise ValueError("malformed frame: expected digit or ':'")
        elif state == _S_PAYLOAD:
            if need:
                avail = len(buf) - pos
                take = avail if avail < need else need
                payload += buf[pos:pos + take]
                pos += take
                need -= take
                if need:
                    continue
            state = _S_COMMA
        else:  # _S_COMMA
            if byte == _COMMA:
                yield bytes(payload)
                payload.clear()
                count = 0
                need = 0
                state = _S_FIRST
            else:
                raise ValueError(
                    f"malformed frame: expected ',' terminator, got 0x{byte:02x}"
                )
```

```python
# logbook.py
"""Aggregate sensor deltas from a frame log produced by frames.py."""

import json

import frames


def _object_without_duplicates(pairs):
    """json.loads object hook that rejects duplicate keys."""
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def totals(chunks):
    """Sum deltas per sensor from a stream of frame payloads.

    Each frame payload must be UTF-8 encoded JSON: an object with exactly
    the keys 'sensor' (nonempty string) and 'delta' (integer, excluding
    booleans). Returns a dict mapping sensor name to the total of its
    deltas, retaining sensors whose total is zero. Raises ValueError for
    any invalid record or frame; failures of the input iterator itself
    propagate unchanged. The stream is consumed lazily.
    """
    sums = {}
    for payload in frames.decode(chunks):
        text = payload.decode("utf-8")  # UnicodeDecodeError is a ValueError
        record = json.loads(text, object_pairs_hook=_object_without_duplicates)
        if not isinstance(record, dict):
            raise ValueError("invalid record: JSON value must be an object")
        if len(record) != 2 or "sensor" not in record or "delta" not in record:
            raise ValueError(
                "invalid record: must have exactly the keys 'sensor' and 'delta'"
            )
        sensor = record["sensor"]
        delta = record["delta"]
        if not isinstance(sensor, str) or not sensor:
            raise ValueError("invalid record: 'sensor' must be a nonempty string")
        if isinstance(delta, bool) or not isinstance(delta, int):
            raise ValueError("invalid record: 'delta' must be an integer")
        if sensor in sums:
            sums[sensor] += delta
        else:
            sums[sensor] = delta
    return sums
```

---

## code-regression-tests [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:58.8s  total:78.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:❌  test_capacity:❌  test_order:❌  test_contracts:❌
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=301, output_tokens=9995, load_s=0.002406507, prompt_eval_s=0.167061, eval_s=78.074368, provider_total_s=78.51873435
- code: 0/4 groups passed · weight: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation · capacity: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation · order: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation · contracts: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation

```python
# test_shipments.py
"""Black-box unit tests for the public function ``shipments.plan``.

The tests exercise only the documented, observable contract of
``shipments.plan(items, limit, slots)``:

* validation of ``limit``, ``slots`` and every weight,
* arrival-order, greedy batching under a weight limit and a slot count,
* preservation of the caller's input,
* the shape of the returned container.
"""

import copy
import unittest

from shipments import plan

# Values that must be rejected wherever a count is required (limit / slots):
# non-positive numbers, non built-in-int types and the boolean subclass.
BAD_COUNTS = [0, -1, -7, 1.0, 2.5, float("inf"), True, False, "1", "", None, [], {}, (1,)]

# Values that must be rejected as a weight, whatever the limit happens to be.
BAD_WEIGHTS = [0, -1, -7, 1.0, 2.0, True, False, "1", None, [], {}]


class ValidationTests(unittest.TestCase):
    """Every numeric parameter is validated before anything is packed."""

    def test_invalid_limit_raises_on_nonempty_input(self):
        for bad in BAD_COUNTS:
            with self.subTest(limit=bad):
                with self.assertRaises(ValueError):
                    plan([("a", 1)], bad, 2)

    def test_invalid_slots_raises_on_nonempty_input(self):
        for bad in BAD_COUNTS:
            with self.subTest(slots=bad):
                with self.assertRaises(ValueError):
                    plan([("a", 1)], 5, bad)

    def test_invalid_limit_raises_even_for_empty_input(self):
        # An empty item list must not short-circuit validation.
        for bad in BAD_COUNTS:
            with self.subTest(limit=bad):
                with self.assertRaises(ValueError):
                    plan([], bad, 2)

    def test_invalid_slots_raises_even_for_empty_input(self):
        for bad in BAD_COUNTS:
            with self.subTest(slots=bad):
                with self.assertRaises(ValueError):
                    plan([], 5, bad)

    def test_invalid_weight_raises(self):
        for bad in BAD_WEIGHTS:
            with self.subTest(weight=bad):
                with self.assertRaises(ValueError):
                    plan([("a", bad)], 10, 3)

    def test_invalid_weight_raises_anywhere_in_items(self):
        good = [("a", 1), ("b", 2), ("c", 3)]
        for bad in BAD_WEIGHTS:
            with self.subTest(weight=bad):
                with self.assertRaises(ValueError):
                    plan(good + [("d", bad)], 10, 3)

    def test_boolean_weight_is_rejected_even_when_it_equals_one(self):
        # True == 1 and would fit the limit, but booleans are not allowed.
        for bad in (True, False):
            with self.subTest(weight=bad):
                with self.assertRaises(ValueError):
                    plan([("a", bad)], 1, 1)

    def test_boolean_counts_are_rejected_even_when_positive(self):
        for bad in (True, False):
            with self.subTest(count=bad):
                with self.assertRaises(ValueError):
                    plan([("a", 1)], bad, 2)
                with self.assertRaises(ValueError):
                    plan([("a", 1)], 2, bad)

    def test_weight_above_limit_raises(self):
        for limit in (1, 2, 5, 10, 100):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    plan([("a", limit + 1)], limit, 3)
                with self.assertRaises(ValueError):
                    plan([("a", 1), ("b", limit + 1)], limit, 3)

    def test_weight_equal_to_limit_is_accepted(self):
        self.assertEqual(plan([("a", 5)], 5, 1), [("a",)])
        self.assertEqual(plan([("a", 5)], 5, 4), [("a",)])

    def test_empty_input_with_valid_parameters_returns_empty_list(self):
        for limit, slots in ((1, 1), (5, 3), (10 ** 12, 7)):
            with self.subTest(limit=limit, slots=slots):
                result = plan([], limit, slots)
                self.assertIsInstance(result, list)
                self.assertEqual(result, [])


class PackingTests(unittest.TestCase):
    """Greedy, arrival-order packing under two interacting constraints."""

    def test_limit_constraint_splits_batches(self):
        items = [("a", 2), ("b", 2), ("c", 2)]
        self.assertEqual(plan(items, 5, 10), [("a", "b"), ("c",)])

    def test_slots_constraint_splits_batches(self):
        items = [("a", 1), ("b", 1), ("c", 1), ("d", 1), ("e", 1)]
        self.assertEqual(plan(items, 10 ** 6, 2), [("a", "b"), ("c", "d"), ("e",)])

    def test_single_slot_puts_each_item_in_its_own_batch(self):
        items = [("a", 1), ("b", 2), ("c", 3)]
        self.assertEqual(plan(items, 10 ** 6, 1), [("a",), ("b",), ("c",)])

    def test_slots_boundary_is_exact(self):
        items = [("i0", 1), ("i1", 1), ("i2", 1)]
        self.assertEqual(plan(items, 1000, 3), [("i0", "i1", "i2")])
        self.assertEqual(
            plan(items + [("i3", 1)], 1000, 3),
            [("i0", "i1", "i2"), ("i3",)],
        )
        self.assertEqual(
            plan(items + [("i3", 1), ("i4", 1)], 1000, 3),
            [("i0", "i1", "i2"), ("i3", "i4")],
        )

    def test_limit_boundary_is_exact(self):
        items = [("a", 1)] * 10
        self.assertEqual(len(plan(items, 10, 100)[0]), 10)
        batches = plan(items + [("a", 1)], 10, 100)
        self.assertEqual([len(batch) for batch in batches], [10, 1])

    def test_each_single_item_batch_when_weight_equals_limit(self):
        self.assertEqual(plan([("a", 4), ("b", 4), ("c", 4)], 4, 3),
                         [("a",), ("b",), ("c",)])

    def test_constraints_interact_limit_binds_first_then_slots(self):
        # a+b fill the slots, then c starts a new batch and joins with d.
        items = [("a", 1), ("b", 1), ("c", 1), ("d", 3)]
        self.assertEqual(plan(items, 4, 2), [("a", "b"), ("c", "d")])

    def test_constraints_interact_slots_bind_first_then_limit(self):
        items = [("a", 2), ("b", 2), ("c", 1), ("d", 1)]
        self.assertEqual(plan(items, 3, 3), [("a",), ("b", "c"), ("d",)])

    def test_no_backfill_after_a_batch_is_closed(self):
        items = [("a", 2), ("b", 2), ("c", 3), ("d", 3)]
        self.assertEqual(plan(items, 5, 2), [("a", "b"), ("c",), ("d",)])

    def test_exact_fit_is_kept_in_one_batch(self):
        items = [("a", 3), ("b", 2), ("c", 2)]
        self.assertEqual(plan(items, 5, 10), [("a", "b"), ("c",)])

    def test_no_sorting_or_reordering_of_arrival_order(self):
        items = [("a", 5), ("b", 4), ("c", 1), ("d", 4), ("e", 1)]
        self.assertEqual(plan(items, 6, 4), [("a",), ("b", "c"), ("d", "e")])

    def test_ascending_weights_pack_tightly(self):
        items = [("a", 1), ("b", 1), ("c", 2), ("d", 2), ("e", 3)]
        self.assertEqual(plan(items, 4, 10), [("a", "b", "c"), ("d",), ("e",)])

    def test_duplicate_labels_are_kept_and_counted_separately(self):
        items = [("a", 1), ("a", 1), ("a", 1)]
        self.assertEqual(plan(items, 2, 3), [("a", "a"), ("a",)])

    def test_duplicate_identical_pairs_are_preserved(self):
        items = [("x", 2), ("x", 2), ("x", 2)]
        self.assertEqual(plan(items, 4, 10), [("x", "x"), ("x",)])

    def test_repeated_items_with_limit_one(self):
        items = [("a", 1), ("b", 1), ("a", 1), ("b", 1)]
        self.assertEqual(plan(items, 1, 10), [("a",), ("b",), ("a",), ("b",)])

    def test_large_weights_and_limits(self):
        big = 10 ** 12
        items = [("a", big), ("b", big), ("c", big)]
        self.assertEqual(plan(items, big, 10), [("a",), ("b",), ("c",)])
        self.assertEqual(plan([("a", 1), ("b", 1)], big, 10), [("a", "b")])

    def test_batch_invariants_across_a_grid_of_parameters(self):
        weights = [3, 1, 4, 1, 5, 9, 2, 6]
        labels = ["a", "b", "c", "d", "e", "f", "g", "h"]
        for limit in range(1, 12):
            for slots in range(1, 5):
                with self.subTest(limit=limit, slots=slots):
                    items = list(zip(labels, weights))
                    result = plan(items, limit, slots)
                    self.assertIsInstance(result, list)
                    self.assertGreaterEqual(len(result), 1)
                    flattened = []
                    for batch in result:
                        self.assertGreaterEqual(len(batch), 1)
                        self.assertLessEqual(len(batch), slots)
                        total = 0
                        for label in batch:
                            total += dict(zip(labels, weights))[label]
                        self.assertLessEqual(total, limit)
                        flattened.extend(batch)
                    self.assertEqual(flattened, labels)


class ResultShapeTests(unittest.TestCase):
    """The returned container is a list of non-empty tuples of labels."""

    def test_result_is_a_list_of_nonempty_tuples(self):
        result = plan([("a", 1), ("b", 2), ("c", 3)], 4, 2)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)
        for batch in result:
            self.assertIsInstance(batch, tuple)
            self.assertGreater(len(batch), 0)
            for label in batch:
                self.assertIsInstance(label, str)

    def test_flattened_result_matches_original_label_order(self):
        items = [("z", 2), ("y", 1), ("z", 2), ("w", 5), ("y", 1)]
        result = plan(items, 4, 2)
        flattened = [label for batch in result for label in batch]
        self.assertEqual(flattened, [label for label, _ in items])


class InputPreservationTests(unittest.TestCase):
    """The caller's data must never be modified."""

    def test_items_list_is_left_unchanged(self):
        items = [("b", 2), ("a", 1), ("b", 2), ("c", 5), ("a", 1)]
        original = copy.deepcopy(items)
        plan(items, 5, 2)
        self.assertEqual(items, original)
        self.assertIsInstance(items, list)
        self.assertEqual(len(items), 5)
        self.assertEqual(items[0], ("b", 2))
        self.assertEqual(items[-1], ("a", 1))

    def test_items_list_is_not_sorted_or_reordered(self):
        items = [("c", 9), ("a", 1), ("b", 4)]
        plan(items, 10, 3)
        self.assertEqual([label for label, _ in items], ["c", "a", "b"])

    def test_repeated_calls_give_stable_results_and_keep_input_intact(self):
        items = [("a", 2), ("b", 3), ("a", 2), ("c", 1)]
        original = copy.deepcopy(items)
        first = plan(items, 5, 2)
        second = plan(items, 5, 2)
        self.assertEqual(first, second)
        self.assertEqual(items, original)

    def test_different_parameters_do_not_leak_between_calls(self):
        items = [("a", 1), ("b", 1), ("c", 1)]
        original = copy.deepcopy(items)
        self.assertEqual(plan(items, 10, 2), [("a", "b"), ("c",)])
        self.assertEqual(plan(items, 10, 1), [("a",), ("b",), ("c",)])
        self.assertEqual(plan(items, 2, 10), [("a", "b"), ("c",)])
        self.assertEqual(items, original)


if __name__ == "__main__":
    unittest.main()
```

---

## code-batch-fetch [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:242.4s  total:249.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=329, output_tokens=31042, load_s=0.002852499, prompt_eval_s=0.170327, eval_s=249.218702, provider_total_s=249.597125867
- code: 4/4 groups passed

```python
# batch.py
"""Concurrent batch fetching with coalescing, one timeout retry and clean cancellation.

Only the tasks owned by a single ``load_many`` call are ever cancelled, so
unrelated tasks keep running.
"""

import asyncio

__all__ = ["load_many"]


def _validate_limit(limit):
    """Accept only a real positive ``int``; ``bool`` is rejected on purpose."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError(f"limit must be a positive integer, got {limit!r}")


def _completed_when_all(tasks):
    """Return a future resolved once every task in *tasks* has finished."""
    future = asyncio.get_running_loop().create_future()
    remaining = len(tasks)
    if remaining == 0:
        future.set_result(None)
        return future

    def _finished(_task):
        nonlocal remaining
        remaining -= 1
        if remaining == 0 and not future.done():
            future.set_result(None)

    for task in tasks:
        task.add_done_callback(_finished)
    return future


async def _drain(tasks):
    """Cancel and await every unfinished task in *tasks*.

    Repeated cancellation of the awaiting task is tolerated so that all work
    owned by this batch is really finished before we propagate.
    """
    pending = [task for task in tasks if not task.done()]
    while pending:
        for task in pending:
            task.cancel()
        waiter = _completed_when_all(pending)
        try:
            await waiter
        except asyncio.CancelledError:
            # We were cancelled again while cleaning up: keep draining.
            continue
        pending = [task for task in pending if not task.done()]


async def load_many(fetch, keys, limit=4):
    """Fetch *keys* concurrently and return one result per key, in input order.

    *limit* is validated (positive ``int``, ``bool`` excluded) before *keys* is
    touched, and bounds how many fetches are in flight at once, retries included.
    Equal keys within this call are coalesced: each distinct key is fetched once
    and duplicate positions share that identical result object.  A ``TimeoutError``
    from ``fetch`` is retried once; other ``Exception`` instances and a failed
    retry become ``None``.  A ``CancelledError`` raised by ``fetch`` or a
    cancellation of the caller cancels this batch: the tasks owned by this call
    are cancelled and awaited before ``CancelledError`` is propagated.
    """
    _validate_limit(limit)

    requested = list(keys)  # consume the (possibly one-shot) iterable exactly once
    if not requested:
        return []

    # First-occurrence de-duplication: slot_of[key] -> index into `distinct`,
    # positions[i] -> slot of requested[i].
    positions = []
    slot_of = {}
    distinct = []
    for key in requested:
        slot = slot_of.get(key)
        if slot is None:
            slot = len(distinct)
            slot_of[key] = slot
            distinct.append(key)
        positions.append(slot)

    loop = asyncio.get_running_loop()
    gate = asyncio.Semaphore(limit)
    aborted = False

    # One future that fires when the batch must stop: either every worker is
    # done, or a worker saw a CancelledError from `fetch`.
    settled = loop.create_future()
    remaining = len(distinct)

    def _settle():
        if not settled.done():
            settled.set_result(None)

    def _abort():
        nonlocal aborted
        if not aborted:
            aborted = True
            _settle()

    def _worker_finished(_task):
        nonlocal remaining
        remaining -= 1
        if remaining == 0:
            _settle()

    async def _attempt(key):
        # Each attempt, retries included, occupies one concurrency slot.
        async with gate:
            return await fetch(key)

    async def _one(key):
        try:
            return await _attempt(key)
        except asyncio.CancelledError:
            _abort()
            raise
        except TimeoutError:
            pass  # exactly one retry for this key
        except Exception:
            return None
        try:
            return await _attempt(key)
        except asyncio.CancelledError:
            _abort()
            raise
        except Exception:
            return None

    workers = [asyncio.create_task(_one(key)) for key in distinct]
    for task in workers:
        task.add_done_callback(_worker_finished)

    cancelled = False
    try:
        await settled
    except asyncio.CancelledError:
        # The caller cancelled us; tear the batch down before propagating.
        cancelled = True

    if cancelled or aborted:
        await _drain(workers)
        raise asyncio.CancelledError()

    # Every worker finished normally: failures are already None, successes are
    # kept exactly as returned, and duplicates share the same object.
    values = [task.result() for task in workers]
    return [values[slot] for slot in positions]
```

---

## code-profile-merge [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  total:278.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:—  test_inheritance:—  test_graph-errors:—  test_deep-chain:—
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=length, prompt_tokens=508, output_tokens=32258, load_s=0.00301835, prompt_eval_s=0.214811, eval_s=277.54971, provider_total_s=278.232874543
- code: No complete submission to test

(no answer body)

---

## code-reservation-ledger [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:57.5s  total:65.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:✅  test_rollback:✅  test_validation:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=364, output_tokens=8460, load_s=0.00306521, prompt_eval_s=0.18235, eval_s=64.62195, provider_total_s=65.460534876
- code: 4/4 groups passed

# inventory.py
"""Single-threaded warehouse inventory ledger with atomic, replay-safe applies."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

__all__ = ["Ledger"]

_ACTIONS = frozenset({"hold", "cancel", "ship"})


class Ledger:
    """Track free stock, active holds and operation replay history.

    All caller-supplied objects are copied on the way in, and every successful
    :meth:`apply` is committed atomically: if any part of the batch fails, the
    ledger is left exactly as it was before the batch began.
    """

    def __init__(self, stock: Mapping[str, int]) -> None:
        free: dict[str, int] = {}
        for sku, count in dict(stock).items():
            if not isinstance(sku, str):
                raise ValueError("SKU keys must be strings")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"stock counts must be nonnegative integers (SKU {sku!r})")
            free[sku] = count
        self._free: dict[str, int] = free
        # hold_id -> {SKU: held quantity} for currently active holds
        self._active: dict[str, dict[str, int]] = {}
        # Every hold_id ever accepted, used once and never again.
        self._used_holds: set[str] = set()
        # operation_id -> (action, hold_id, items) canonical replay record
        self._history: dict[str, tuple[str, str, dict[str, int]]] = {}

    def available(self) -> dict[str, int]:
        """Return a fresh {SKU: free units} snapshot, including zero-count SKUs."""
        return dict(self._free)

    def apply(
        self, commands: Iterable[tuple[str, str, str, dict[str, Any]]]
    ) -> dict[str, int]:
        """Apply an ordered, possibly one-shot sequence of commands atomically."""
        # Work entirely on private copies so failures (including errors raised
        # while iterating `commands`) leave the committed state untouched.
        free = dict(self._free)
        active = {hold_id: dict(items) for hold_id, items in self._active.items()}
        used = set(self._used_holds)
        history = {
            op_id: (action, hold_id, dict(items))
            for op_id, (action, hold_id, items) in self._history.items()
        }

        for command in commands:
            self._apply_one(command, free, active, used, history)

        self._free = free
        self._active = active
        self._used_holds = used
        self._history = history
        return dict(self._free)

    def _apply_one(
        self,
        command: Any,
        free: dict[str, int],
        active: dict[str, dict[str, int]],
        used: set[str],
        history: dict[str, tuple[str, str, dict[str, int]]],
    ) -> None:
        try:
            op_id, action, hold_id, items = command
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "command must be an (operation_id, action, hold_id, items) tuple"
            ) from exc

        if not isinstance(op_id, str) or not op_id:
            raise ValueError("operation_id must be a nonempty string")
        if not isinstance(action, str) or action not in _ACTIONS:
            raise ValueError(f"unknown action: {action!r}")
        if not isinstance(hold_id, str) or not hold_id:
            raise ValueError("hold_id must be a nonempty string")
        if not isinstance(items, dict):
            raise ValueError("items must be a dict")

        # Replay of a previously accepted operation. Item types are still
        # validated here (e.g. booleans that compare equal to ints) so an
        # invalid payload can never slip through as a no-op.
        if op_id in history:
            past_action, past_hold, past_items = history[op_id]
            if action != past_action or hold_id != past_hold or items != past_items:
                raise ValueError(f"operation_id replay conflict: {op_id!r}")
            if action == "hold":
                self._check_hold_items(items, free)
            elif items:
                raise ValueError("cancel and ship require empty items")
            return

        if action == "hold":
            self._check_hold_items(items, free)
            if hold_id in used:
                raise ValueError(f"hold_id has already been used: {hold_id!r}")
            for sku, qty in items.items():
                if qty > free[sku]:
                    raise ValueError(f"hold would overdraw free stock for SKU {sku!r}")
            for sku, qty in items.items():
                free[sku] -= qty
            active[hold_id] = dict(items)
            used.add(hold_id)
        else:  # cancel or ship
            if items:
                raise ValueError(f"{action} requires empty items")
            if hold_id not in active:
                raise ValueError(f"no active hold: {hold_id!r}")
            counts = active.pop(hold_id)
            if action == "cancel":
                for sku, qty in counts.items():
                    free[sku] += qty

        history[op_id] = (action, hold_id, dict(items))

    @staticmethod
    def _check_hold_items(items: dict[Any, Any], free: dict[str, int]) -> None:
        if not items:
            raise ValueError("hold requires a nonempty items dict")
        for sku, qty in items.items():
            if not isinstance(sku, str) or sku not in free:
                raise ValueError(f"unknown SKU in hold items: {sku!r}")
            if isinstance(qty, bool) or not isinstance(qty, int) or qty <= 0:
                raise ValueError(f"hold quantities must be positive integers (SKU {sku!r})")

---

## code-priority-timeline [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:95.8s  total:105.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:✅  test_boundaries:✅  test_differential:✅  test_nested:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=354, output_tokens=13858, load_s=0.002080204, prompt_eval_s=0.188524, eval_s=105.492173, provider_total_s=105.865115211
- code: 4/4 groups passed

```python
# revisions.py
"""Highest-revision resolution for unordered, possibly one-shot job feeds.

A feed is a finite iterable of ``(job, revision, start, end, priority)`` tuples
in arbitrary order, where ``job`` is a nonempty string, ``revision`` is a
nonnegative integer, and ``start``/``end``/``priority`` are integers (possibly
negative) describing a half-open interval ``[start, end)`` with ``start < end``.
A delete event stores ``None`` in all three payload fields.

Shapes are assumed valid, so the only thing enforced here is the rule the data
cannot state for itself: a given ``(job, revision)`` key must not carry two
different payloads.
"""

from __future__ import annotations

from typing import Iterable, TypeAlias

__all__ = ["resolve", "Event", "Feed", "Job", "Payload", "Revision"]

Job: TypeAlias = str
Revision: TypeAlias = int
Payload: TypeAlias = tuple[int, int, int]
Event: TypeAlias = tuple[Job, Revision, int | None, int | None, int | None]
Feed: TypeAlias = Iterable[Event]

_UNSET = object()  # sentinel; never equal to any event payload


def _is_delete(payload: tuple) -> bool:
    """True when an event carries ``None`` for all three payload fields."""
    start, end, priority = payload
    return start is None and end is None and priority is None


def resolve(feed: Feed) -> dict[Job, Payload]:
    """Collapse ``feed`` into ``{job: (start, end, priority)}``.

    For every job the event at its highest revision wins.  Jobs whose highest
    revision is a delete event are omitted, and a job deleted at revision ``r``
    may reappear at some revision ``> r``.  Repeated, byte-identical events are
    harmless.  Two events sharing a ``(job, revision)`` key but carrying
    different payloads raise ``ValueError`` even when that revision is later
    superseded.

    The feed is traversed exactly once (so one-shot feeds are fine) and is never
    mutated.  Work is O(n) expected time and O(n) space, independent of the
    numeric range of the times.
    """
    best: dict[Job, tuple[Revision, Payload]] = {}
    seen: dict[tuple[Job, Revision], Payload] = {}

    for job, revision, start, end, priority in feed:
        payload: Payload = (start, end, priority)

        key = (job, revision)
        known = seen.get(key, _UNSET)
        if known is _UNSET:
            seen[key] = payload
        elif known != payload:
            raise ValueError(
                f"job {job!r} has two different payloads at revision {revision!r}: "
                f"{known!r} and {payload!r}"
            )

        current = best.get(job, _UNSET)
        if current is _UNSET or revision > current[0]:
            best[job] = (revision, payload)

    return {
        job: payload
        for job, (_, payload) in best.items()
        if not _is_delete(payload)
    }
```

```python
# timeline.py
"""Collapse a resolved job state into the winning occupancy timeline.

``assign`` delegates to :func:`revisions.resolve` (so revision conflicts surface
as ``ValueError``) and then answers a single question per occupied instant of
time: which job holds the floor?  The holder is the live job with the highest
priority, ties broken by the lexicographically smallest job name.  Idle gaps are
dropped and neighbouring stretches owned by the same job are merged.

The sweep uses only sorted endpoints and a lazy-deletion heap: O(n log n) time
and O(n) space for n events, independent of how large or sparse the timestamps
are.
"""

from __future__ import annotations

import heapq

from revisions import Feed, Job, Payload, resolve

__all__ = ["assign"]

Span = tuple[int, int, Job]


def assign(feed: Feed) -> list[Span]:
    """Return ``[(start, end, job), ...]`` in ascending time order.

    Each tuple covers a maximal span of the timeline owned by ``job``; spans are
    half-open, time-ordered, non-overlapping, never adjacent unless they belong
    to different jobs, and never touch an idle gap.  The feed is consumed once
    and never mutated.
    """
    resolved = resolve(feed)
    if not resolved:
        return []

    # One interval per surviving job, ordered by start time.  Priorities are
    # negated so that the min-heap orders by (-priority, job): highest priority
    # first, then lexicographically smallest job name.
    intervals: list[tuple[int, int, int, Job]] = [
        (start, end, -priority, job)
        for job, (start, end, priority) in resolved.items()
    ]
    intervals.sort(key=lambda item: item[0])

    # Every elementary cell of the timeline is bracketed by two endpoints.
    bounds = sorted(
        {point for start, end, _, _ in intervals for point in (start, end)}
    )
    last_index = len(bounds) - 1

    live: list[tuple[int, Job, int]] = []  # (-priority, job, end)
    pending = 0
    total = len(intervals)
    spans: list[Span] = []

    for index, start_of_cell in enumerate(bounds):
        # Intervals starting at or before this cell boundary are now in play.
        while pending < total and intervals[pending][0] <= start_of_cell:
            _, end, negated_priority, job = intervals[pending]
            heapq.heappush(live, (negated_priority, job, end))
            pending += 1

        # Lazy expiry: [start, end) no longer covers this boundary once end <= t.
        while live and live[0][2] <= start_of_cell:
            heapq.heappop(live)

        if not live:
            continue  # idle cell, omitted

        if index == last_index:
            # The largest endpoint is always an interval end for valid input
            # (start < end), so the live set is empty here; this guards the
            # malformed case instead of indexing past the end.
            continue

        end_of_cell = bounds[index + 1]
        winner = live[0][1]

        if spans and spans[-1][1] == start_of_cell and spans[-1][2] == winner:
            spans[-1] = (spans[-1][0], end_of_cell, winner)
        else:
            spans.append((start_of_cell, end_of_cell, winner))

    return spans
```

---

## code-chip-maze#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:197.0s  total:202.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:✅  test_ties-and-validation:✅  test_exhaustive-routes:✅  test_large-maps:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=287, output_tokens=23957, load_s=0.002745538, prompt_eval_s=0.156233, eval_s=201.564635, provider_total_s=202.019741264
- code: 4/4 groups passed

```python
# escape.py
from collections import deque


def escape(rows):
    if not isinstance(rows, list):
        raise ValueError("rows must be a list of strings")
    h = len(rows)
    if h == 0:
        raise ValueError("map must be nonempty")
    w = len(rows[0])
    if w == 0:
        raise ValueError("map must have positive width")

    allowed = set("SG#.abAB")
    chip_bit = {}
    n = 0
    s_count = 0
    g_count = 0
    start = None
    goal = None

    for r, row in enumerate(rows):
        if not isinstance(row, str):
            raise ValueError("rows must be a list of strings")
        if len(row) != w:
            raise ValueError("map must be a rectangle")
        base = r * w
        for c, ch in enumerate(row):
            if ch not in allowed:
                raise ValueError("invalid symbol in map")
            if ch == 'S':
                s_count += 1
                start = (r, c)
            elif ch == 'G':
                g_count += 1
                goal = (r, c)
            elif ch == 'a' or ch == 'b':
                chip_bit[base + c] = n
                n += 1

    if s_count != 1 or g_count != 1:
        raise ValueError("map needs exactly one S and one G")

    sr, sc = start
    gr, gc = goal

    # Moves are explored in the required tie order: D < L < R < U.
    dirs = ((1, 0, 'D'), (0, -1, 'L'), (0, 1, 'R'), (-1, 0, 'U'))

    start_state = (sr, sc, 0, 0, 0)
    parent = {start_state: None}
    q = deque([start_state])
    found = None

    while q:
        r, c, ca, cb, mask = q.popleft()
        if r == gr and c == gc:
            found = (r, c, ca, cb, mask)
            break

        for dr, dc, move in dirs:
            nr = r + dr
            nc = c + dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            nch = rows[nr][nc]
            if nch == '#':
                continue

            nca = ca
            ncb = cb
            nmask = mask
            if nch == 'a':
                bit = 1 << chip_bit[nr * w + nc]
                if not (mask & bit):
                    nmask = mask | bit
                    nca = ca + 1
            elif nch == 'b':
                bit = 1 << chip_bit[nr * w + nc]
                if not (mask & bit):
                    nmask = mask | bit
                    ncb = cb + 1
            elif nch == 'A':
                if ca == 0:
                    continue
                nca = ca - 1
            elif nch == 'B':
                if cb == 0:
                    continue
                ncb = cb - 1

            state = (nr, nc, nca, ncb, nmask)
            if state not in parent:
                parent[state] = ((r, c, ca, cb, mask), move)
                q.append(state)

    if found is None:
        return None

    out = []
    state = found
    link = parent[state]
    while link is not None:
        prev, move = link
        out.append(move)
        state = prev
        link = parent[state]
    out.reverse()
    return ''.join(out)
```

---

## code-build-schedule#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:59.1s  total:68.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:❌  test_invalid-graphs:✅  test_tick-simulation:❌  test_deep-and-wide:❌
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=328, output_tokens=9036, load_s=0.003082436, prompt_eval_s=0.167045, eval_s=67.365299, provider_total_s=68.237301676
- code: 1/4 groups passed · priorities-and-ties: raise ValueError("dependency cycle detected") ValueError: dependency cycle detected · tick-simulation: raise ValueError("dependency cycle detected") ValueError: dependency cycle detected · deep-and-wide: raise ValueError("dependency cycle detected") ValueError: dependency cycle detected

```python
# scheduler.py
"""Deterministic parallel scheduler for a build dependency graph.

Model
-----
``jobs`` maps a job name to ``(duration, prerequisites)``.  A prerequisite
must finish before its dependent job may start; duplicate names inside a
prerequisite list are counted once.

Priority of a job (a purely static estimate, worker limits ignored):
``priority(j) = duration(j) + max(priority(k) for k directly depending on j)``
contributing ``0`` when nothing depends on ``j``.

Simulation rule
--------------
At tick 0 and at every completion tick, *all* jobs finishing at that tick are
processed first (their workers are released, their dependents may become ready),
then the free workers, in increasing worker-id order, each take the highest
priority ready job, ties broken by lexicographically smallest job name.
Running jobs are never interrupted.
"""

from __future__ import annotations

import heapq
from collections import deque
from typing import Any, Dict, List, Mapping, Set, Tuple

__all__ = ["schedule"]


def _normalise(jobs: Mapping[Any, Any]) -> Tuple[Dict[str, int], Dict[str, Tuple[str, ...]]]:
    """Copy ``jobs`` into local structures (the caller's data is never touched)."""
    durations: Dict[str, int] = {}
    prerequisites: Dict[str, Tuple[str, ...]] = {}

    for name, spec in jobs.items():
        try:
            dur, pre = spec
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"job {name!r}: expected a (duration, prerequisites) pair"
            ) from None
        durations[name] = dur

        unique: Set[Any] = set()
        for dep in pre:
            unique.add(dep)
        prerequisites[name] = tuple(unique)

    # Every prerequisite must name an existing job.
    for name, deps in prerequisites.items():
        for dep in deps:
            if dep not in durations:
                raise ValueError(f"job {name!r} has unknown prerequisite {dep!r}")

    return durations, prerequisites


def _topological_order(
    durations: Mapping[str, int], prerequisites: Mapping[str, Tuple[str, ...]]
) -> List[str]:
    """Kahn's algorithm over the whole graph (detects cycles in every component)."""
    dependents: Dict[str, List[str]] = {name: [] for name in durations}
    pending: Dict[str, int] = {name: len(deps) for name, deps in prerequisites.items()}

    for name in durations:
        for dep in prerequisites[name]:
            dependents[dep].append(name)

    queue = deque(sorted(pending))
    order: List[str] = []
    while queue:
        name = queue.popleft()
        order.append(name)
        for nxt in dependents[name]:
            pending[nxt] -= 1
            if pending[nxt] == 0:
                queue.append(nxt)

    if len(order) != len(durations):
        raise ValueError("dependency cycle detected")

    return order


def _priorities(
    durations: Mapping[str, int],
    order: List[str],
    dependents: Mapping[str, List[str]],
) -> Dict[str, int]:
    """priority(j) = duration(j) + max priority of jobs directly depending on j."""
    priority: Dict[str, int] = {}
    for name in reversed(order):  # successors always come later in topological order
        best = 0
        for nxt in dependents[name]:
            value = priority[nxt]
            if value > best:
                best = value
        priority[name] = durations[name] + best
    return priority


def schedule(jobs: Mapping[Any, Any], workers: Any) -> List[Tuple[str, int, int, int]]:
    """Return ``(job_name, worker_id, start_tick, finish_tick)`` for every job.

    The result is ordered by start tick and then by worker id.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be an integer >= 1")
    if not isinstance(jobs, Mapping):
        raise ValueError("jobs must map job name -> (duration, prerequisites)")

    durations, prerequisites = _normalise(jobs)
    total = len(durations)
    if total == 0:
        return []

    order = _topological_order(durations, prerequisites)

    dependents: Dict[str, List[str]] = {name: [] for name in durations}
    for name in durations:
        for dep in prerequisites[name]:
            dependents[dep].append(name)

    priority = _priorities(durations, order, dependents)

    # --- event driven simulation -------------------------------------------
    remaining = {name: len(deps) for name, deps in prerequisites.items()}
    ready: List[Tuple[int, str]] = [(-priority[n], n) for n in durations if remaining[n] == 0]
    heapq.heapify(ready)                       # highest priority, then smallest name

    free_workers: List[int] = list(range(workers))
    heapq.heapify(free_workers)                 # increasing worker id

    running: List[Tuple[int, int, str]] = []   # (finish_tick, worker_id, job)
    result: List[Tuple[str, int, int, int]] = []

    done = 0
    tick = 0
    while done < total:
        # 1) process every completion at this tick
        while running and running[0][0] == tick:
            finish_tick, worker_id, name = heapq.heappop(running)
            for nxt in dependents[name]:
                remaining[nxt] -= 1
                if remaining[nxt] == 0:
                    heapq.heappush(ready, (-priority[nxt], nxt))
            heapq.heappush(free_workers, worker_id)

        # 2) fill every free worker with the best ready job
        while free_workers and ready:
            worker_id = heapq.heappop(free_workers)
            _neg_priority, name = heapq.heappop(ready)
            start = tick
            finish = tick + durations[name]
            result.append((name, worker_id, start, finish))
            heapq.heappush(running, (finish, worker_id, name))
            done += 1

        if not running:
            break  # cannot happen for an acyclic graph with >= 1 worker
        tick = running[0][0]  # jump straight to the next completion time

    return result
```

---

## code-stream-log#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:133.8s  total:143.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:❌  test_errors:✅  test_streaming:✅  test_integration:❌
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=346, output_tokens=18926, load_s=0.002563584, prompt_eval_s=0.166956, eval_s=143.398806, provider_total_s=143.747466883
- code: 2/4 groups passed · fragmentation: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError · integration: raise AssertionError("accepted invalid payload") AssertionError: accepted invalid payload

```python
# frames.py
"""Streaming decoder for length-prefixed log frames.

Frame grammar (ASCII)::

    frame   = count ":" payload ","
    count   = "0" | ("1".."9") ("0".."9")*     # 0..65535, no leading zeros
    payload = exactly `count` arbitrary bytes

Nothing else may appear between frames.  ``decode`` consumes a one-shot
iterable of bytes chunks and yields each payload as ``bytes``.  It is a
generator: a frame reaches the caller the instant its terminating comma is
seen, before any further chunk is pulled from the source iterator, so a
well-framed prefix is always delivered even when the rest of the input is
broken or never arrives.  Only the incomplete tail of the frame currently
being read is buffered, so work and memory stay linear / bounded.
"""

__all__ = ["decode", "MAX_FRAME_SIZE"]

MAX_FRAME_SIZE = 65535          # largest length prefix that can appear

_COUNT = 0                      # reading the decimal length prefix
_BODY = 1                       # reading exactly `count` payload bytes
_COMMA = 2                      # expecting the terminating ','

_ZERO = 0x30                    # b'0'
_NINE = 0x39                    # b'9'
_COLON = 0x3A                   # b':'
_COMMA_BYTE = 0x2C              # b','


def decode(chunks):
    """Yield every frame payload found in *chunks* as :class:`bytes`.

    *chunks* is a one-shot iterable of bytes-like objects; empty chunks are
    fine and frames may be split across chunk boundaries anywhere, or several
    frames may share one chunk.  :class:`ValueError` is raised as soon as the
    input is provably malformed (bad byte, leading zero, prefix over 65535,
    missing comma) or when the input ends inside a frame.  Exceptions raised
    by the *chunks* iterator itself propagate unchanged.
    """
    state = _COUNT
    value = 0            # magnitude of the prefix digits seen so far
    digits = 0           # how many prefix digits have been seen
    leading_zero = False  # a '0' opened the prefix, so any more digit is bad
    need = 0             # payload bytes still outstanding for this frame
    buf = bytearray()    # partial payload; never exceeds one frame

    for chunk in chunks:
        if type(chunk) is not bytes:
            chunk = bytes(chunk)
        end = len(chunk)
        pos = 0
        while pos < end:
            if state == _COUNT:
                while pos < end:
                    c = chunk[pos]
                    if c < _ZERO or c > _NINE:
                        break
                    if leading_zero:
                        raise ValueError("frame length has a leading zero")
                    if c == _ZERO:
                        leading_zero = True
                    value = value * 10 + (c - _ZERO)
                    if value > MAX_FRAME_SIZE:
                        # Impossible prefix: reject without reading further.
                        raise ValueError("frame length exceeds 65535")
                    digits += 1
                    pos += 1
                if pos == end:
                    continue          # prefix may continue in the next chunk
                if chunk[pos] != _COLON:
                    raise ValueError("expected ':' after the frame length")
                if digits == 0:
                    raise ValueError("empty frame length prefix")
                need = value
                value = 0
                digits = 0
                leading_zero = False
                pos += 1
                state = _BODY if need else _COMMA
            elif state == _BODY:
                missing = need - len(buf)
                if missing:
                    avail = end - pos
                    take = missing if missing < avail else avail
                    buf += chunk[pos:pos + take]
                    pos += take
                    if len(buf) < need:
                        continue      # payload continues in the next chunk
                payload = bytes(buf)
                del buf[:]
                state = _COMMA
                yield payload          # delivered before any later error
            else:                      # state == _COMMA
                if chunk[pos] != _COMMA_BYTE:
                    raise ValueError("expected ',' after the frame payload")
                pos += 1
                state = _COUNT

    if state != _COUNT or digits:
        raise ValueError("input ended inside a frame")
```

```python
# logbook.py
"""Per-sensor totals for a length-prefixed streaming log.

Every frame payload produced by :mod:`frames` must be UTF-8 encoded JSON:
an object with exactly two members, ``"sensor"`` (non-empty string) and
``"delta"`` (integer; booleans are not integers).  ``totals`` folds the
stream into ``{sensor: sum of deltas}``, keeping sensors whose total is
zero.  Records are consumed one at a time, so the stream itself is never
buffered.
"""

import json

from frames import decode

__all__ = ["totals"]

_KEYS = frozenset(("sensor", "delta"))


def _unique_object(pairs):
    """object_pairs_hook that rejects duplicate member names."""
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key: %s" % (key,))
        obj[key] = value
    return obj


def totals(chunks):
    """Return ``{sensor: sum(deltas)}`` for the frames in *chunks*.

    *chunks* is a one-shot iterable of bytes-like objects (see
    :func:`frames.decode`).  Raises :class:`ValueError` for any malformed,
    truncated, non-UTF-8, non-object, mis-keyed or wrongly-typed record;
    failures of the *chunks* iterator propagate untouched.
    """
    sums = {}
    for payload in decode(chunks):
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("payload is not valid UTF-8") from exc

        try:
            record = json.loads(text, object_pairs_hook=_unique_object)
        except json.JSONDecodeError as exc:
            raise ValueError("payload is not valid JSON") from exc

        if not isinstance(record, dict):
            raise ValueError("record is not a JSON object")
        if set(record) != _KEYS:
            raise ValueError("record must have exactly 'sensor' and 'delta'")

        sensor = record["sensor"]
        delta = record["delta"]
        if not isinstance(sensor, str) or not sensor:
            raise ValueError("'sensor' must be a non-empty string")
        if isinstance(delta, bool) or not isinstance(delta, int):
            raise ValueError("'delta' must be an integer")

        sums[sensor] = sums.get(sensor, 0) + delta
    return sums
```

---

## code-regression-tests#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:57.6s  total:78.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:❌  test_capacity:❌  test_order:❌  test_contracts:❌
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=301, output_tokens=10958, load_s=0.00363628, prompt_eval_s=0.162146, eval_s=77.445673, provider_total_s=77.961226145
- code: 0/4 groups passed · weight: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation · capacity: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation · order: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation · contracts: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation

```python
# test_shipments.py
"""Black-box unittest suite for the public function ``shipments.plan``.

The suite only exercises the documented, observable behaviour of
``plan(items, limit, slots)``:

* validation of ``limit``, ``slots`` and every weight (positive built-in
  integers, booleans excluded, weights never above ``limit``, invalid limits
  rejected even for empty input);
* arrival-order greedy packing where a batch closes when the weight limit or
  the slot count would be exceeded, and the offending item starts a new batch;
* the shape of the result (a list of nonempty tuples of labels);
* the input collection being left untouched.
"""

import random
import unittest

from shipments import plan


def reference_plan(items, limit, slots):
    """Plain, independent model of the documented greedy behaviour."""
    batches = []
    current = []
    current_weight = 0
    for label, weight in items:
        if current and (current_weight + weight > limit or len(current) >= slots):
            batches.append(tuple(current))
            current = []
            current_weight = 0
        current.append(label)
        current_weight += weight
    if current:
        batches.append(tuple(current))
    return batches


NON_INTEGER_VALUES = (1.0, 2.5, -1.5, "5", "", None, (5,), [5], {})


class ValidationTests(unittest.TestCase):
    def test_limit_zero_or_negative_raises(self):
        for limit in (0, -1, -100):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    plan([("a", 1), ("b", 2)], limit, 2)

    def test_limit_bool_raises(self):
        for limit in (True, False):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    plan([("a", 1)], limit, 2)

    def test_limit_non_integer_raises(self):
        for limit in NON_INTEGER_VALUES:
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    plan([("a", 1)], limit, 2)

    def test_invalid_limit_raises_even_for_empty_input(self):
        for limit in (0, -1, True, False, 1.0, "1"):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    plan([], limit, 1)

    def test_slots_zero_or_negative_raises(self):
        for slots in (0, -1, -7):
            with self.subTest(slots=slots):
                with self.assertRaises(ValueError):
                    plan([("a", 1), ("b", 1)], 5, slots)

    def test_slots_bool_raises(self):
        for slots in (True, False):
            with self.subTest(slots=slots):
                with self.assertRaises(ValueError):
                    plan([("a", 1)], 5, slots)

    def test_slots_non_integer_raises(self):
        for slots in NON_INTEGER_VALUES:
            with self.subTest(slots=slots):
                with self.assertRaises(ValueError):
                    plan([("a", 1)], 5, slots)

    def test_weight_zero_or_negative_raises(self):
        for weight in (0, -1, -5):
            with self.subTest(weight=weight):
                with self.assertRaises(ValueError):
                    plan([("a", weight)], 5, 2)

    def test_bool_weight_raises(self):
        for limit in (1, 5):
            for weight in (True, False):
                with self.subTest(limit=limit, weight=weight):
                    with self.assertRaises(ValueError):
                        plan([("a", weight)], limit, 2)

    def test_non_integer_weight_raises(self):
        for weight in NON_INTEGER_VALUES:
            with self.subTest(weight=weight):
                with self.assertRaises(ValueError):
                    plan([("a", 1), ("b", weight)], 5, 2)

    def test_weight_above_limit_raises(self):
        cases = (
            [("a", 6)],
            [("a", 1), ("b", 6)],
            [("a", 6), ("b", 1)],
            [("a", 2), ("b", 3), ("c", 6), ("d", 1)],
            [("a", 5), ("b", 6)],
        )
        for items in cases:
            with self.subTest(items=items):
                with self.assertRaises(ValueError):
                    plan(items, 5, 3)

    def test_weight_above_limit_raises_for_every_item_position(self):
        for position in range(4):
            with self.subTest(position=position):
                items = [("a", 1), ("b", 1), ("c", 1), ("d", 1)]
                label, weight = items.pop(position)
                items.insert(position, (label, 9))
                with self.assertRaises(ValueError):
                    plan(items, 5, 3)

    def test_weight_above_limit_raises_with_single_slot(self):
        with self.assertRaises(ValueError):
            plan([("a", 1), ("b", 4)], 3, 1)

    def test_value_error_does_not_mutate_input(self):
        items = [("a", 1), ("b", 9), ("c", 2)]
        snapshot = list(items)
        with self.assertRaises(ValueError):
            plan(items, 5, 2)
        self.assertEqual(items, snapshot)
        self.assertEqual(len(items), 3)


class PackingTests(unittest.TestCase):
    def test_empty_input_returns_empty_list(self):
        result = plan([], 5, 1)
        self.assertIsInstance(result, list)
        self.assertEqual(result, [])

    def test_empty_input_with_various_valid_parameters(self):
        for limit, slots in ((1, 1), (1, 10 ** 6), (10 ** 9, 1), (10 ** 9, 10 ** 9)):
            with self.subTest(limit=limit, slots=slots):
                self.assertEqual(plan([], limit, slots), [])

    def test_single_item(self):
        self.assertEqual(plan([("a", 3)], 3, 1), [("a",)])

    def test_all_items_fit_in_one_batch(self):
        items = [("a", 1), ("b", 2), ("c", 3)]
        self.assertEqual(plan(items, 10, 5), [("a", "b", "c")])

    def test_weight_limit_splits_batches(self):
        items = [("a", 2), ("b", 2), ("c", 2), ("d", 2)]
        self.assertEqual(plan(items, 5, 10), [("a", "b"), ("c", "d")])

    def test_slot_limit_splits_batches(self):
        items = [("a", 1), ("b", 1), ("c", 1), ("d", 1), ("e", 1)]
        self.assertEqual(plan(items, 10, 2), [("a", "b"), ("c", "d"), ("e",)])

    def test_single_slot_gives_one_batch_per_item(self):
        items = [("a", 1), ("b", 2), ("a", 1)]
        self.assertEqual(plan(items, 10, 1), [("a",), ("b",), ("a",)])

    def test_single_weight_with_limit_one(self):
        items = [("a", 1), ("b", 1), ("c", 1)]
        self.assertEqual(plan(items, 1, 10), [("a",), ("b",), ("c",)])

    def test_weight_equal_to_limit_forces_split(self):
        items = [("a", 5), ("b", 5), ("c", 5)]
        self.assertEqual(plan(items, 5, 3), [("a",), ("b",), ("c",)])

    def test_both_constraints_interact(self):
        items = [("a", 1), ("b", 1), ("c", 1), ("d", 3), ("e", 1)]
        expected = [("a", "b"), ("c", "d"), ("e",)]
        self.assertEqual(plan(items, 4, 2), expected)

    def test_both_constraints_interact_varying_weights(self):
        items = [("a", 3), ("b", 1), ("c", 3), ("d", 1), ("e", 2), ("f", 2)]
        expected = reference_plan(items, 4, 2)
        self.assertEqual(plan(items, 4, 2), expected)
        self.assertEqual(plan(items, 4, 2), [("a", "b"), ("c",), ("d", "e"), ("f",)])

    def test_arrival_order_is_kept_not_sorted_by_weight(self):
        items = [("c", 5), ("a", 1), ("b", 3)]
        self.assertEqual(plan(items, 5, 3), [("c",), ("a", "b")])

    def test_arrival_order_is_kept_not_sorted_alphabetically(self):
        items = [("z", 1), ("y", 1), ("x", 1)]
        self.assertEqual(plan(items, 10, 10), [("z", "y", "x")])

    def test_arrival_order_with_duplicate_labels(self):
        items = [("b", 1), ("a", 1), ("b", 1), ("a", 1)]
        self.assertEqual(plan(items, 10, 10), [("b", "a", "b", "a")])

    def test_identical_pairs_repeated(self):
        items = [("x", 2)] * 5
        self.assertEqual(plan(items, 4, 3), [("x", "x"), ("x", "x"), ("x",)])

    def test_duplicate_labels_are_not_deduplicated(self):
        items = [("a", 1), ("a", 1), ("a", 1)]
        self.assertEqual(plan(items, 10, 5), [("a", "a", "a")])

    def test_closed_batch_is_not_reopened(self):
        items = [("a", 3), ("b", 1), ("c", 3), ("d", 1)]
        self.assertEqual(plan(items, 4, 10), [("a", "b"), ("c", "d")])

    def test_every_item_appears_exactly_once_in_order(self):
        items = [("a", 2), ("b", 3), ("a", 2), ("c", 1), ("b", 4)]
        result = plan(items, 4, 2)
        flat = [label for batch in result for label in batch]
        self.assertEqual(flat, [label for label, _ in items])

    def test_large_weights_are_supported(self):
        items = [("a", 10 ** 12), ("b", 1), ("c", 10 ** 12)]
        self.assertEqual(plan(items, 10 ** 12, 2), [("a",), ("b",), ("c",)])

    def test_slots_larger_than_item_count(self):
        items = [("a", 1), ("b", 1)]
        self.assertEqual(plan(items, 100, 10 ** 6), [("a", "b")])

    def test_result_is_list_of_nonempty_tuples_of_labels(self):
        items = [("a", 2), ("b", 3), ("a", 2), ("c", 1)]
        result = plan(items, 4, 2)
        self.assertIsInstance(result, list)
        self.assertGreater(len(result), 0)
        for batch in result:
            self.assertIsInstance(batch, tuple)
            self.assertGreater(len(batch), 0)
            for label in batch:
                self.assertIsInstance(label, str)

    def test_batches_respect_limit_and_slots(self):
        items = [("a", 3), ("b", 2), ("c", 4), ("d", 1), ("e", 3), ("f", 1)]
        limit, slots = 5, 3
        for batch in plan(items, limit, slots):
            self.assertLessEqual(len(batch), slots)

    def test_repeated_calls_are_stable(self):
        items = [("a", 2), ("b", 3), ("a", 1), ("c", 5)]
        snapshot = list(items)
        first = plan(items, 5, 2)
        second = plan(items, 5, 2)
        self.assertEqual(first, second)
        self.assertEqual(items, snapshot)


class RandomisedAgreementTests(unittest.TestCase):
    def test_matches_greedy_model_on_random_cases(self):
        rng = random.Random(20240517)
        labels = ["a", "b", "c", "duplicate-label"]
        for case in range(200):
            limit = rng.randint(1, 12)
            slots = rng.randint(1, 5)
            count = rng.randint(0, 25)
            items = [
                (rng.choice(labels), rng.randint(1, limit))
                for _ in range(count)
            ]
            snapshot = list(items)
            with self.subTest(case=case, limit=limit, slots=slots, count=count):
                result = plan(items, limit, slots)
                self.assertIsInstance(result, list)
                self.assertEqual([tuple(batch) for batch in result],
                                 reference_plan(items, limit, slots))
                flat = [label for batch in result for label in batch]
                self.assertEqual(flat, [label for label, _ in items])
                for batch in result:
                    self.assertIsInstance(batch, tuple)
                    self.assertGreater(len(batch), 0)
                    self.assertLessEqual(len(batch), slots)
                self.assertEqual(items, snapshot)


class InputPreservationTests(unittest.TestCase):
    def test_items_list_is_unchanged(self):
        items = [("b", 3), ("a", 1), ("b", 3), ("c", 2)]
        snapshot = list(items)
        plan(items, 4, 2)
        self.assertEqual(items, snapshot)
        self.assertEqual(len(items), 4)

    def test_pair_objects_are_not_replaced(self):
        pair = ("a", 2)
        items = [pair, pair, ("a", 2)]
        plan(items, 5, 2)
        self.assertEqual(len(items), 3)
        self.assertEqual([label for label, _ in items], ["a", "a", "a"])
        self.assertEqual([weight for _, weight in items], [2, 2, 2])
        self.assertIs(items[0], pair)
        self.assertIs(items[1], pair)

    def test_returned_batches_are_independent_of_input(self):
        items = [("a", 1)]
        result = plan(items, 5, 1)
        result.append(("zz",))
        del result[0]
        self.assertEqual(items, [("a", 1)])

    def test_input_unchanged_for_many_random_calls(self):
        rng = random.Random(987654321)
        for _ in range(50):
            limit = rng.randint(1, 6)
            slots = rng.randint(1, 4)
            items = [
                ("label-%d" % rng.randint(0, 3), rng.randint(1, limit))
                for _ in range(rng.randint(0, 10))
            ]
            snapshot = list(items)
            with self.subTest(limit=limit, slots=slots):
                plan(items, limit, slots)
                self.assertEqual(items, snapshot)


if __name__ == "__main__":
    unittest.main()
```

---

## code-batch-fetch#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:220.1s  total:226.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:❌
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=329, output_tokens=29910, load_s=0.003018829, prompt_eval_s=0.162524, eval_s=225.925551, provider_total_s=226.314459529
- code: 3/4 groups passed · cancellation: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError

```python
# batch.py
"""Bounded-concurrency batch loader.

Public API (unchanged):  ``values = await load_many(fetch, keys, limit=4)``

Behaviour:
  * ``limit`` is validated first (positive ``int``, ``bool`` rejected) so a bad
    limit never consumes the keys iterable.
  * ``keys`` may be any finite, possibly one-shot, iterable of hashable values;
    it is drained exactly once.
  * The result has one entry per requested key, in input order; equal keys share
    one result object (coalescing is per call only).
  * ``fetch`` runs once per distinct key; at most ``limit`` fetch calls are in
    flight at any moment, retries included.
  * ``TimeoutError`` is retried once; other ``Exception``s and a failed retry
    become ``None``.  Exception objects that are *returned* are kept as values.
  * A ``CancelledError`` from ``fetch``, or cancellation of the caller, cancels
    the batch: every task owned by this call is cancelled and awaited before
    ``CancelledError`` propagates.  Unrelated tasks are untouched.
"""

import asyncio

__all__ = ["load_many"]


def _check_limit(limit):
    """Accept only a positive int; bool is explicitly not an int here."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")


def _was_cancelled(task):
    """True when *task* finished through cancellation."""
    if not task.done():
        return False
    try:
        exc = task.exception()  # raises CancelledError for a cancelled task
    except asyncio.CancelledError:
        return True
    return isinstance(exc, asyncio.CancelledError)


async def _resolve(fetch, key, semaphore):
    """Fetch one key: one call, or two when the first raises TimeoutError.

    CancelledError is a BaseException, so it is never mapped to a value here --
    it must tear the whole batch down.
    """
    async with semaphore:
        try:
            return await fetch(key)
        except TimeoutError:
            pass
        except Exception:
            return None
        try:
            return await fetch(key)
        except Exception:
            return None


async def _cancel_and_await(tasks):
    """Cancel anything still running and wait for all of this batch's work."""
    for task in tasks:
        if not task.done():
            task.cancel()
    for task in tasks:
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass


async def load_many(fetch, keys, limit=4):
    _check_limit(limit)

    # Validation happened first; now drain the (possibly one-shot) iterable once.
    requested = list(keys)
    if not requested:
        return []

    # First occurrence of each equal key owns the single fetch slot, so every
    # duplicate position can share that one result object.
    slots = {}
    distinct = []
    for key in requested:
        if key not in slots:
            slots[key] = len(distinct)
            distinct.append(key)

    # Every distinct key becomes a task before anything is awaited: no request
    # is awaited in order, so stalled requests cannot hold back the rest.  The
    # semaphore only caps how many fetch calls are actually in flight.
    semaphore = asyncio.Semaphore(limit)
    tasks = [asyncio.create_task(_resolve(fetch, key, semaphore))
             for key in distinct]

    loop = asyncio.get_running_loop()
    settled = loop.create_future()
    outstanding = len(tasks)
    cancelled = False

    def _child_done(task):
        nonlocal outstanding, cancelled
        outstanding -= 1
        if not cancelled and _was_cancelled(task):
            cancelled = True
            for other in tasks:  # one cancelled record cancels the whole batch
                if not other.done():
                    other.cancel()
        if (cancelled or outstanding <= 0) and not settled.done():
            settled.set_result(None)

    for task in tasks:
        task.add_done_callback(_child_done)

    try:
        await settled
    except asyncio.CancelledError:
        # Caller cancelled us: cancel and await this batch's own work first.
        await _cancel_and_await(tasks)
        raise

    if cancelled:
        # A fetch raised CancelledError: the batch is cancelled too.
        await _cancel_and_await(tasks)
        raise asyncio.CancelledError

    values = [task.result() for task in tasks]
    return [values[slots[key]] for key in requested]
```

---

## code-profile-merge#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  total:253.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:—  test_inheritance:—  test_graph-errors:—  test_deep-chain:—
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=length, prompt_tokens=508, output_tokens=32260, load_s=0.003370209, prompt_eval_s=0.204019, eval_s=252.677576, provider_total_s=253.559894966
- code: No complete submission to test

(no answer body)

---

## code-reservation-ledger#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:110.6s  total:123.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:✅  test_rollback:✅  test_validation:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=364, output_tokens=16703, load_s=0.002836955, prompt_eval_s=0.205828, eval_s=122.47738, provider_total_s=123.411971577
- code: 4/4 groups passed

```python
# inventory.py
"""A strict, replay-safe inventory ledger for a single-threaded warehouse.

The :class:`Ledger` owns *all* of its state:

* the free count of every SKU it was constructed with,
* the holds that are currently open,
* every ``hold_id`` ever consumed by an accepted hold,
* the replay log mapping ``operation_id`` -> accepted payload.

Caller objects are copied on the way in and caller-visible objects are copied on
the way out, so nothing an outside reference points at can reach the ledger's
state and the ledger never hands out an object it keeps.  :meth:`Ledger.apply`
is atomic: if any command is invalid -- or if merely iterating ``commands``
raises -- the balances, the open holds and the replay log are left exactly as
they were before the batch.
"""

from __future__ import annotations

from typing import Any, Iterable

__all__ = ["Ledger", "HOLD", "CANCEL", "SHIP"]

HOLD = "hold"
CANCEL = "cancel"
SHIP = "ship"

_ACTIONS = frozenset((HOLD, CANCEL, SHIP))

#: One command: ``(operation_id, action, hold_id, items)``.
Command = tuple[str, str, str, dict[str, int]]

#: Canonical identity of a command, used only for replay detection.
_Payload = tuple[str, str, dict[str, int]]


class Ledger:
    """Free stock, open holds and a replay log for one warehouse."""

    __slots__ = ("_stock", "_active", "_used_holds", "_log")

    def __init__(self, stock: dict[str, int]) -> None:
        if not isinstance(stock, dict):
            raise ValueError("stock must be a dict mapping SKU -> nonnegative int")

        free: dict[str, int] = {}
        for sku, count in stock.items():
            if not isinstance(sku, str):
                raise ValueError(f"SKU keys must be strings, got {sku!r}")
            if not _is_int(count):
                raise ValueError(
                    f"count for SKU {sku!r} must be an int (bools excluded), got {count!r}"
                )
            if count < 0:
                raise ValueError(f"count for SKU {sku!r} must be nonnegative, got {count!r}")
            free[sku] = count

        self._stock = free                          # private copy, never the caller's dict
        self._active: dict[str, dict[str, int]] = {}  # hold_id -> reserved quantities
        self._used_holds: set[str] = set()            # hold_ids an accepted hold consumed
        self._log: dict[str, _Payload] = {}           # operation_id -> payload

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Ledger(skus={len(self._stock)}, open_holds={len(self._active)})"

    # ------------------------------------------------------------------ reads

    def available(self) -> dict[str, int]:
        """Return a fresh snapshot of free units for every known SKU (zeros included)."""
        return dict(self._stock)

    # ----------------------------------------------------------------- writes

    def apply(self, commands: Iterable[Command]) -> dict[str, int]:
        """Apply ``commands`` in order, atomically, and return the new snapshot.

        Raises ``ValueError`` for any invalid operation (including a replay under
        an already used ``operation_id`` carrying a different payload), and lets
        any other exception -- such as one raised while iterating ``commands`` --
        propagate.  In every failure case the ledger is untouched.
        """
        # Work exclusively on private copies; publish them only once the whole
        # batch has been accepted.
        free = dict(self._stock)
        active = dict(self._active)
        used = set(self._used_holds)
        log = dict(self._log)

        for command in commands:
            operation_id, action, hold_id, items = _unpack(command)
            _check_id(operation_id, "operation_id")
            _check_action(action)
            _check_id(hold_id, "hold_id")
            if not isinstance(items, dict):
                raise ValueError(
                    f"operation {operation_id!r}: items must be a dict, got {items!r}"
                )

            # Item payloads are validated *before* replay detection so that a
            # replay carrying invalid item types is rejected, not silently waved
            # through as a no-op (bools would otherwise compare equal to 1/0).
            if action == HOLD:
                quantities = _hold_quantities(operation_id, hold_id, items, free)
            else:
                _require_empty_items(operation_id, action, items)
                quantities = {}

            payload: _Payload = (action, hold_id, dict(items))
            recorded = log.get(operation_id)
            if recorded is not None:
                if recorded == payload:
                    continue  # exact replay: already applied, do nothing at all
                raise ValueError(
                    f"operation_id {operation_id!r} is a replay with a different payload"
                )

            if action == HOLD:
                if hold_id in used:
                    raise ValueError(f"hold_id {hold_id!r} has already been used")
                for sku, count in quantities.items():
                    if free[sku] < count:
                        raise ValueError(
                            f"hold {hold_id!r} would overdraw SKU {sku!r}: "
                            f"{free[sku]} free, {count} requested"
                        )
                for sku, count in quantities.items():
                    free[sku] -= count
                used.add(hold_id)
                active[hold_id] = quantities
            else:
                reserved = active.pop(hold_id, None)
                if reserved is None:
                    raise ValueError(
                        f"{action} {operation_id!r}: hold_id {hold_id!r} is not an active hold"
                    )
                if action == CANCEL:
                    for sku, count in reserved.items():
                        free[sku] += count
                # SHIP: units were taken at hold time, free counts stay put.

            log[operation_id] = payload

        # Whole batch accepted: publish the staged state.
        self._stock = free
        self._active = active
        self._used_holds = used
        self._log = log
        return dict(self._stock)


# --------------------------------------------------------------------- helpers

def _is_int(value: Any) -> bool:
    """True for real integers; booleans are rejected everywhere."""
    return isinstance(value, int) and not isinstance(value, bool)


def _unpack(command: Any) -> tuple[str, str, str, dict[str, int]]:
    """Split one command into its four fields, rejecting malformed shapes."""
    if isinstance(command, (str, bytes, bytearray)):
        raise ValueError(
            "each command must be a (operation_id, action, hold_id, items) tuple"
        )
    try:
        operation_id, action, hold_id, items = command
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "each command must be a (operation_id, action, hold_id, items) tuple"
        ) from exc
    return operation_id, action, hold_id, items


def _check_id(value: Any, what: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a non-empty string, got {value!r}")


def _check_action(action: Any) -> None:
    if not isinstance(action, str) or action not in _ACTIONS:
        raise ValueError(
            "action must be one of 'hold', 'cancel', 'ship', got {0!r}".format(action)
        )


def _hold_quantities(
    operation_id: str,
    hold_id: str,
    items: dict[str, int],
    free: dict[str, int],
) -> dict[str, int]:
    """Validate a hold's items and return a private copy of them."""
    if not items:
        raise ValueError(f"hold {operation_id!r} ({hold_id!r}) requires non-empty items")

    quantities: dict[str, int] = {}
    for sku, count in items.items():
        if not isinstance(sku, str):
            raise ValueError(f"hold {operation_id!r} has a non-string SKU key: {sku!r}")
        if sku not in free:
            raise ValueError(f"hold {operation_id!r} references unknown SKU {sku!r}")
        if not _is_int(count):
            raise ValueError(
                f"hold {operation_id!r}: count for SKU {sku!r} must be an int "
                f"(bools excluded), got {count!r}"
            )
        if count < 1:
            raise ValueError(
                f"hold {operation_id!r}: count for SKU {sku!r} must be positive, got {count!r}"
            )
        quantities[sku] = count
    return quantities


def _require_empty_items(operation_id: str, action: str, items: dict[str, int]) -> None:
    if items:
        raise ValueError(f"{action} {operation_id!r} requires empty items, got {items!r}")
```

---

## code-priority-timeline#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:106.9s  total:114.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:❌  test_boundaries:❌  test_differential:❌  test_nested:❌
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=354, output_tokens=15142, load_s=0.002904928, prompt_eval_s=0.168404, eval_s=113.727095, provider_total_s=114.298073302
- code: 0/4 groups passed · split by filename comments · revisions: ^^^^^^^^ NameError: name 'Iterable' is not defined · boundaries: ^^^^^^^^ NameError: name 'Iterable' is not defined · differential: ^^^^^^^^ NameError: name 'Iterable' is not defined · nested: ^^^^^^^^ NameError: name 'Iterable' is not defined

# revisions.py
"""Collapse an unordered feed of schedule events down to current job state."""

from collections.abc import Iterable

__all__ = ["resolve"]


def resolve(feed: Iterable[tuple]) -> dict[str, tuple[int, int, int]]:
    """Resolve *feed* to ``{job: (start, end, priority)}``.

    *feed* is any finite, possibly one-shot, iterable of
    ``(job, revision, start, end, priority)`` tuples in arbitrary order;
    a delete event carries ``None`` in all three payload fields.  The feed
    is consumed exactly once.

    For each job the highest revision present wins, and jobs whose winning
    event is a delete are absent from the result (a job may reappear at a
    higher revision after being deleted).  Identical events may repeat.
    Two different payloads sharing one ``(job, revision)`` key are
    contradictory even when that revision is superseded later, and raise
    ``ValueError``.

    Runs in expected O(n) time and O(n) space, independent of the time range.
    """
    # (job, revision) -> payload, and job -> highest revision seen.
    payloads: dict[tuple[str, int], tuple] = {}
    top_revision: dict[str, int] = {}

    for event in feed:
        job, revision, start, end, priority = event
        key = (job, revision)
        record = (start, end, priority)

        known = payloads.get(key)
        if known is None:
            payloads[key] = record
        elif known != record:
            raise ValueError(
                f"conflicting payloads for job {job!r} at revision {revision!r}: "
                f"{known!r} vs {record!r}"
            )

        best = top_revision.get(job)
        if best is None or revision > best:
            top_revision[job] = revision

    current: dict[str, tuple[int, int, int]] = {}
    for job, revision in top_revision.items():
        record = payloads[(job, revision)]
        if record[0] is not None:  # a live event, not the all-None delete
            current[job] = record
    return current

# timeline.py
"""Build the occupancy timeline of a feed: who wins each occupied span."""

import heapq

from revisions import resolve

__all__ = ["assign"]


def assign(feed: Iterable[tuple]) -> list[tuple[int, int, str]]:
    """Return ``[(start, end, job), ...]`` describing who occupies each instant.

    The feed is resolved with :func:`revisions.resolve`, so payload conflicts
    on a ``(job, revision)`` key propagate out as ``ValueError``.

    Every occupied instant is attributed to the active job with the highest
    priority, ties broken by the lexicographically smallest job name.  The
    result is in time order, with adjacent spans of the same winner merged and
    idle gaps omitted.  Inputs are never mutated.

    Time is O(n log n) and space is O(n) in the number of feed events, with no
    dependence on the magnitude of the timestamps.
    """
    resolved = resolve(feed)
    if not resolved:
        return []

    # Ordering key: highest priority first, then lexicographically smallest job.
    begins: list[tuple[int, tuple[int, str]]] = []
    closes: list[tuple[int, tuple[int, str]]] = []
    for job, (start, end, priority) in resolved.items():
        order = (-priority, job)
        begins.append((start, order))
        closes.append((end, order))
    begins.sort()
    closes.sort()

    n_begins = len(begins)
    n_closes = len(closes)

    heap: list[tuple[int, str]] = []  # min-heap of active ordering keys
    retired: set[str] = set()          # jobs whose interval has already ended
    spans: list[tuple[int, int, str]] = []

    i = 0
    j = 0
    winner = None
    span_start = 0

    while i < n_begins or j < n_closes:
        if i < n_begins and (j >= n_closes or begins[i][0] <= closes[j][0]):
            now = begins[i][0]
        else:
            now = closes[j][0]

        # Retirements first: intervals are half-open, so a job closing at `now`
        # is not active at `now`, while one starting at `now` is.
        while j < n_closes and closes[j][0] == now:
            retired.add(closes[j][1][1])
            j += 1
        while i < n_begins and begins[i][0] == now:
            heapq.heappush(heap, begins[i][1])
            i += 1
        # Lazy deletion: each entry is pushed once and popped at most once.
        while heap and heap[0][1] in retired:
            heapq.heappop(heap)

        active = heap[0][1] if heap else None
        if active == winner:
            continue  # same winner: the current span simply extends
        if winner is not None:
            spans.append((span_start, now, winner))
        winner = active
        span_start = now

    return spans

---

## code-chip-maze [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:65.4s  total:72.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:✅  test_ties-and-validation:✅  test_exhaustive-routes:❌  test_large-maps:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=275, output_tokens=7342, load_s=0.031968359, prompt_eval_s=0.411198, eval_s=72.33859, provider_total_s=72.894705233
- code: 3/4 groups passed · exhaustive-routes: ^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: ('S.A.BBbAG', None)

```python
# escape.py
from collections import deque


def escape(rows):
    # --- Validation ---
    if not isinstance(rows, list) or len(rows) == 0:
        raise ValueError("rows must be a nonempty list of strings")
    for row in rows:
        if not isinstance(row, str) or len(row) == 0:
            raise ValueError("each row must be a nonempty string")
    width = len(rows[0])
    for row in rows:
        if len(row) != width:
            raise ValueError("rows must all have the same length (rectangle)")
    height = len(rows)
    if height * width > 6400:
        raise ValueError("map exceeds 6400 cells")

    valid = set('SG#.abAB')
    s_count = g_count = 0
    a_cells = []
    b_cells = []

    for r in range(height):
        for c in range(width):
            ch = rows[r][c]
            if ch not in valid:
                raise ValueError(f"invalid symbol {ch!r}")
            if ch == 'S':
                s_count += 1
            elif ch == 'G':
                g_count += 1
            elif ch == 'a':
                a_cells.append((r, c))
            elif ch == 'b':
                b_cells.append((r, c))

    if s_count != 1:
        raise ValueError("exactly one 'S' required")
    if g_count != 1:
        raise ValueError("exactly one 'G' required")
    if len(a_cells) + len(b_cells) > 6:
        raise ValueError("at most six lowercase chips allowed")

    # Locate start and goal
    start = goal = None
    for r in range(height):
        for c in range(width):
            if rows[r][c] == 'S':
                start = (r, c)
            elif rows[r][c] == 'G':
                goal = (r, c)

    # Index chip cells for bitmask
    chip_index = {}
    for i, cell in enumerate(a_cells):
        chip_index[cell] = i
    for i, cell in enumerate(b_cells):
        chip_index[cell] = len(a_cells) + i

    # --- BFS ---
    # State: (row, col, a_inv, b_inv, collected_mask)
    start_state = (start[0], start[1], 0, 0, 0)

    # Directions: D < L < R < U (lexicographic priority)
    dirs = ((1, 0, 'D'), (0, -1, 'L'), (0, 1, 'R'), (-1, 0, 'U'))

    visited = {start_state}
    parent = {start_state: None}
    queue = deque([start_state])

    while queue:
        r, c, a_inv, b_inv, mask = queue.popleft()

        for dr, dc, move in dirs:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= height or nc < 0 or nc >= width:
                continue
            nch = rows[nr][nc]
            if nch == '#':
                continue

            na, nb, nm = a_inv, b_inv, mask

            if nch == 'a':
                idx = chip_index[(nr, nc)]
                if not (nm >> idx) & 1:
                    na += 1
                    nm |= (1 << idx)
            elif nch == 'b':
                idx = chip_index[(nr, nc)]
                if not (nm >> idx) & 1:
                    nb += 1
                    nm |= (1 << idx)
            elif nch == 'A':
                if na == 0:
                    continue
                na -= 1
            elif nch == 'B':
                if nb == 0:
                    continue

            new_state = (nr, nc, na, nb, nm)
            if new_state in visited:
                continue
            visited.add(new_state)
            parent[new_state] = ((r, c, a_inv, b_inv, mask), move)

            if (nr, nc) == goal:
                path = []
                s = new_state
                while parent[s] is not None:
                    prev, mv = parent[s]
                    path.append(mv)
                    s = prev
                return ''.join(reversed(path))

            queue.append(new_state)

    return None
```

---

## code-build-schedule [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:57.2s  total:63.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=316, output_tokens=6887, load_s=0.029115841, prompt_eval_s=0.337408, eval_s=63.030975, provider_total_s=63.812212842
- code: 4/4 groups passed

```python
# scheduler.py

import heapq
from collections import deque


def schedule(jobs, workers):
    if workers < 1:
        raise ValueError("workers must be >= 1")

    if not jobs:
        return []

    # Validate: check for missing dependencies
    for name, (duration, prereqs) in jobs.items():
        for prereq in prereqs:
            if prereq not in jobs:
                raise ValueError(f"Missing dependency: {prereq}")

    # Build reverse adjacency (job -> jobs that depend on it) and in-degrees
    dependents = {name: [] for name in jobs}
    in_degree = {name: 0 for name in jobs}

    for name, (duration, prereqs) in jobs.items():
        unique_prereqs = set(prereqs)
        in_degree[name] = len(unique_prereqs)
        for prereq in unique_prereqs:
            dependents[prereq].append(name)

    # Topological sort via Kahn's algorithm (also detects cycles in any component)
    work_degree = dict(in_degree)
    queue = deque(name for name in jobs if work_degree[name] == 0)
    topo_order = []

    while queue:
        node = queue.popleft()
        topo_order.append(node)
        for dep in dependents[node]:
            work_degree[dep] -= 1
            if work_degree[dep] == 0:
                queue.append(dep)

    if len(topo_order) != len(jobs):
        raise ValueError("Cycle detected in job dependencies")

    # Compute static priority in reverse topological order (sinks first)
    priority = {}
    for node in reversed(topo_order):
        duration = jobs[node][0]
        max_dep_priority = 0
        for dep in dependents[node]:
            if priority[dep] > max_dep_priority:
                max_dep_priority = priority[dep]
        priority[node] = duration + max_dep_priority

    # --- Scheduling simulation ---
    remaining_deps = dict(in_degree)
    started = set()
    completed_count = 0
    total = len(jobs)

    # Min-heap keyed by (-priority, name) → highest priority first, then lex-smallest
    ready_heap = []
    for name in jobs:
        if remaining_deps[name] == 0:
            heapq.heappush(ready_heap, (-priority[name], name))

    # Completion event heap: (finish_time, worker_id, job_name)
    event_heap = []

    # Track which workers are currently busy
    busy = set()

    results = []
    time = 0

    while completed_count < total:
        # Process ALL completions at current time
        while event_heap and event_heap[0][0] == time:
            _, wid, jname = heapq.heappop(event_heap)
            busy.discard(wid)
            completed_count += 1
            for dep in dependents[jname]:
                if dep not in started:
                    remaining_deps[dep] -= 1
                    if remaining_deps[dep] == 0:
                        heapq.heappush(ready_heap, (-priority[dep], dep))

        # Assign ready jobs to free workers in increasing worker ID order
        for wid in range(workers):
            if wid in busy:
                continue
            if not ready_heap:
                break
            _, jname = heapq.heappop(ready_heap)
            started.add(jname)
            start_tick = time
            finish_tick = time + jobs[jname][0]
            busy.add(wid)
            heapq.heappush(event_heap, (finish_tick, wid, jname))
            results.append((jname, wid, start_tick, finish_tick))

        # Advance to next completion time
        if event_heap:
            time = event_heap[0][0]
        else:
            break

    # Sort by start_tick, then worker_id
    results.sort(key=lambda x: (x[2], x[1]))

    return results
```

---

## code-stream-log [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:134.5s  total:142.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_errors:✅  test_streaming:❌  test_integration:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=334, output_tokens=14367, load_s=0.031683099, prompt_eval_s=0.343413, eval_s=142.138401, provider_total_s=142.904767552
- code: 3/4 groups passed · streaming: raise AssertionError("read too far") AssertionError: read too far

```python
# frames.py

def decode(chunks):
    """Decode framed byte payloads from a one-shot iterable of bytes chunks.

    Each frame is: <count>:<payload>,
      - count: ASCII decimal, 0–65535, no leading zeros (except "0" itself)
      - payload: exactly ``count`` arbitrary bytes
      - a trailing comma separates frames; no other bytes may appear between them

    Yields one bytes payload per complete frame, in order.
    Raises ValueError for malformed or incomplete input.
    """
    buf = bytearray()
    it = iter(chunks)
    exhausted = False

    def refill():
        nonlocal exhausted
        if exhausted:
            return False
        try:
            chunk = next(it)
        except StopIteration:
            exhausted = True
            return False
        buf.extend(chunk)
        return True

    while True:
        frame_produced = False
        while not frame_produced:
            if not buf:
                if not refill():
                    return  # stream exhausted, nothing pending → done
                continue

            colon_pos = buf.find(b':')

            if colon_pos == -1:
                # Bytes so far must all be ASCII digits (partial count)
                for b in buf:
                    if b < 48 or b > 57:
                        raise ValueError(
                            f"Invalid byte {b:#x} in count field"
                        )
                if not refill():
                    raise ValueError("Incomplete input: expected ':'")
                continue

            # --- validate count ---
            count_part = buf[:colon_pos]
            if len(count_part) == 0:
                raise ValueError("Empty count field")
            if len(count_part) > 1 and count_part[0] == 48:
                raise ValueError("Leading zero in count")
            for b in count_part:
                if b < 48 or b > 57:
                    raise ValueError(
                        f"Invalid byte {b:#x} in count field"
                    )

            count = int(count_part)
            if count > 65535:
                raise ValueError(f"Count {count} exceeds 65535")

            # --- ensure full frame (count + ':' + payload + ',') is present ---
            needed = colon_pos + 1 + count + 1
            if len(buf) < needed:
                if not refill():
                    raise ValueError("Incomplete input: frame not complete")
                continue

            # --- validate trailing comma ---
            if buf[colon_pos + 1 + count] != 44:  # ','
                raise ValueError(
                    f"Expected ',' at offset {colon_pos + 1 + count}"
                )

            # --- extract payload, advance buffer, yield ---
            payload = bytes(buf[colon_pos + 1: colon_pos + 1 + count])
            del buf[:needed]
            yield payload
            frame_produced = True
```

```python
# logbook.py

import json

from frames import decode


def _reject_duplicates(pairs):
    seen = set()
    for key, _ in pairs:
        if key in seen:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        seen.add(key)
    return dict(pairs)


def totals(chunks):
    """Stream-decode framed JSON records and return {sensor: sum_of_deltas}.

    Each payload must be a UTF-8 JSON object with exactly two keys:
      - "sensor": a nonempty string
      - "delta":  an integer (booleans excluded)
    Duplicate JSON keys are rejected.
    Raises ValueError for any invalid record or frame.
    """
    result = {}
    for payload in decode(chunks):
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Payload is not valid UTF-8: {exc}") from exc

        obj = json.loads(text, object_pairs_hook=_reject_duplicates)

        if not isinstance(obj, dict):
            raise ValueError("JSON payload must be an object")

        if set(obj) != {"sensor", "delta"}:
            raise ValueError(
                "Object must have exactly 'sensor' and 'delta' keys"
            )

        sensor = obj["sensor"]
        if not isinstance(sensor, str) or not sensor:
            raise ValueError("'sensor' must be a nonempty string")

        delta = obj["delta"]
        if isinstance(delta, bool) or not isinstance(delta, int):
            raise ValueError("'delta' must be an integer (booleans excluded)")

        result[sensor] = result.get(sensor, 0) + delta

    return result
```

---

## code-regression-tests [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:28.8s  total:51.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:❌  test_capacity:❌  test_order:❌  test_contracts:❌
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=289, output_tokens=6371, load_s=0.029787252, prompt_eval_s=0.326191, eval_s=50.705555, provider_total_s=51.737398829
- code: 0/4 groups passed · weight: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation · capacity: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation · order: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation · contracts: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation

```python
# test_shipments.py

import unittest
from shipments import plan


class TestEmptyInput(unittest.TestCase):
    def test_empty_items_returns_empty_list(self):
        self.assertEqual(plan([], 10, 5), [])

    def test_empty_items_with_minimum_valid_params(self):
        self.assertEqual(plan([], 1, 1), [])

    def test_empty_items_invalid_limit_zero(self):
        with self.assertRaises(ValueError):
            plan([], 0, 5)

    def test_empty_items_invalid_limit_negative(self):
        with self.assertRaises(ValueError):
            plan([], -3, 5)

    def test_empty_items_invalid_limit_bool(self):
        with self.assertRaises(ValueError):
            plan([], True, 5)

    def test_empty_items_invalid_limit_bool_false(self):
        with self.assertRaises(ValueError):
            plan([], False, 5)

    def test_empty_items_invalid_limit_float(self):
        with self.assertRaises(ValueError):
            plan([], 2.0, 5)

    def test_empty_items_invalid_limit_string(self):
        with self.assertRaises(ValueError):
            plan([], "10", 5)

    def test_empty_items_invalid_slots_zero(self):
        with self.assertRaises(ValueError):
            plan([], 10, 0)

    def test_empty_items_invalid_slots_negative(self):
        with self.assertRaises(ValueError):
            plan([], 10, -1)

    def test_empty_items_invalid_slots_bool(self):
        with self.assertRaises(ValueError):
            plan([], 10, True)

    def test_empty_items_invalid_slots_float(self):
        with self.assertRaises(ValueError):
            plan([], 10, 3.0)


class TestBasicPacking(unittest.TestCase):
    def test_single_item_single_batch(self):
        self.assertEqual(plan([("a", 5)], 10, 3), [("a",)])

    def test_multiple_items_single_batch(self):
        items = [("a", 2), ("b", 3), ("c", 4)]
        self.assertEqual(plan(items, 10, 5), [("a", "b", "c")])

    def test_exact_weight_fill(self):
        items = [("a", 3), ("b", 7)]
        self.assertEqual(plan(items, 10, 5), [("a", "b")])

    def test_exact_slot_fill(self):
        items = [("a", 1), ("b", 1), ("c", 1)]
        self.assertEqual(plan(items, 100, 3), [("a", "b", "c")])

    def test_minimum_params(self):
        self.assertEqual(plan([("a", 1)], 1, 1), [("a",)])


class TestBatchSplittingByWeight(unittest.TestCase):
    def test_second_item_exceeds_weight(self):
        items = [("a", 6), ("b", 5)]
        self.assertEqual(plan(items, 10, 5), [("a",), ("b",)])

    def test_cumulative_weight_exceeds(self):
        items = [("a", 4), ("b", 4), ("c", 4)]
        self.assertEqual(plan(items, 10, 5), [("a",), ("b",), ("c",)])

    def test_third_item_triggers_split(self):
        items = [("a", 3), ("b", 3), ("c", 5)]
        self.assertEqual(plan(items, 10, 5), [("a", "b"), ("c",)])

    def test_multiple_splits(self):
        items = [("a", 6), ("b", 3), ("c", 3), ("d", 7), ("e", 2)]
        self.assertEqual(plan(items, 10, 5), [("a",), ("b", "c"), ("d",), ("e",)])


class TestBatchSplittingBySlots(unittest.TestCase):
    def test_third_item_exceeds_slots(self):
        items = [("a", 1), ("b", 1), ("c", 1)]
        self.assertEqual(plan(items, 100, 2), [("a", "b"), ("c",)])

    def test_single_slot_forces_all_separate(self):
        items = [("a", 1), ("b", 2), ("c", 3)]
        self.assertEqual(plan(items, 100, 1), [("a",), ("b",), ("c",)])

    def test_two_slots_multiple_batches(self):
        items = [("a", 1), ("b", 1), ("c", 1), ("d", 1)]
        self.assertEqual(plan(items, 100, 2), [("a", "b"), ("c", "d")])


class TestInteractingConstraints(unittest.TestCase):
    def test_weight_and_slots_both_constrain(self):
        items = [("a", 4), ("b", 4), ("c", 4)]
        self.assertEqual(plan(items, 10, 2), [("a", "b"), ("c",)])

    def test_slots_constrain_before_weight(self):
        items = [("a", 2), ("b", 2), ("c", 2)]
        self.assertEqual(plan(items, 100, 2), [("a", "b"), ("c",)])

    def test_weight_constrain_before_slots(self):
        items = [("a", 6), ("b", 5), ("c", 1)]
        self.assertEqual(plan(items, 10, 5), [("a",), ("b", "c")])

    def test_tight_both(self):
        items = [("a", 3), ("b", 3), ("c", 3), ("d", 3)]
        self.assertEqual(plan(items, 9, 2), [("a", "b"), ("c", "d")])


class TestDuplicateLabels(unittest.TestCase):
    def test_duplicate_labels_same_batch(self):
        items = [("x", 2), ("x", 2), ("x", 2)]
        self.assertEqual(plan(items, 10, 5), [("x", "x", "x")])

    def test_duplicate_labels_across_batches(self):
        items = [("x", 3), ("x", 3)]
        self.assertEqual(plan(items, 5, 2), [("x",), ("x",)])

    def test_duplicate_full_pairs(self):
        items = [("y", 1), ("y", 1), ("y", 1)]
        self.assertEqual(plan(items, 3, 2), [("y", "y"), ("y",)])


class TestInputPreservation(unittest.TestCase):
    def test_items_list_not_mutated(self):
        items = [("a", 2), ("b", 3)]
        original = list(items)
        plan(items, 10, 5)
        self.assertEqual(items, original)

    def test_items_elements_intact(self):
        items = [("a", 2), ("b", 3)]
        plan(items, 10, 5)
        self.assertEqual(items[0], ("a", 2))
        self.assertEqual(items[1], ("b", 3))

    def test_items_order_preserved(self):
        items = [("z", 1), ("a", 1), ("m", 1)]
        plan(items, 10, 5)
        self.assertEqual(items, [("z", 1), ("a", 1), ("m", 1)])

    def test_input_preserved_even_with_split(self):
        items = [("a", 7), ("b", 5)]
        original = list(items)
        plan(items, 10, 5)
        self.assertEqual(items, original)


class TestValidationWeights(unittest.TestCase):
    def test_weight_zero(self):
        with self.assertRaises(ValueError):
            plan([("a", 0)], 10, 5)

    def test_weight_negative(self):
        with self.assertRaises(ValueError):
            plan([("a", -2)], 10, 5)

    def test_weight_bool_true(self):
        with self.assertRaises(ValueError):
            plan([("a", True)], 10, 5)

    def test_weight_bool_false(self):
        with self.assertRaises(ValueError):
            plan([("a", False)], 10, 5)

    def test_weight_float(self):
        with self.assertRaises(ValueError):
            plan([("a", 2.0)], 10, 5)

    def test_weight_string(self):
        with self.assertRaises(ValueError):
            plan([("a", "3")], 10, 5)

    def test_weight_exceeds_limit(self):
        with self.assertRaises(ValueError):
            plan([("a", 11)], 10, 5)

    def test_weight_exceeds_limit_among_valid(self):
        with self.assertRaises(ValueError):
            plan([("a", 2), ("b", 25)], 10, 5)

    def test_weight_none(self):
        with self.assertRaises(ValueError):
            plan([("a", None)], 10, 5)


class TestValidationLimit(unittest.TestCase):
    def test_limit_zero(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 0, 5)

    def test_limit_negative(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], -5, 5)

    def test_limit_bool(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], True, 5)

    def test_limit_float(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 1.0, 5)

    def test_limit_string(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], "10", 5)


class TestValidationSlots(unittest.TestCase):
    def test_slots_zero(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, 0)

    def test_slots_negative(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, -1)

    def test_slots_bool(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, True)

    def test_slots_float(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, 1.0)

    def test_slots_string(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, "5")


class TestReturnTypeAndStructure(unittest.TestCase):
    def test_result_is_list(self):
        result = plan([("a", 1)], 10, 5)
        self.assertIsInstance(result, list)

    def test_batches_are_tuples(self):
        result = plan([("a", 1), ("b", 2)], 10, 5)
        for batch in result:
            self.assertIsInstance(batch, tuple)

    def test_batch_labels_are_strings(self):
        result = plan([("a", 1), ("b", 2)], 10, 5)
        for batch in result:
            for label in batch:
                self.assertIsInstance(label, str)

    def test_no_empty_batches(self):
        items = [("a", 1), ("b", 2), ("c", 3)]
        result = plan(items, 4, 2)
        for batch in result:
            self.assertGreater(len(batch), 0)

    def test_all_items_present(self):
        items = [("a", 1), ("b", 2), ("c", 1), ("d", 3)]
        result = plan(items, 5, 3)
        flat = [label for batch in result for label in batch]
        self.assertEqual(flat, ["a", "b", "c", "d"])

    def test_no_reordering(self):
        items = [("z", 1), ("m", 1), ("a", 1)]
        result = plan(items, 10, 5)
        flat = [label for batch in result for label in batch]
        self.assertEqual(flat, ["z", "m", "a"])


class TestBoundaryInteractions(unittest.TestCase):
    def test_weight_equal_limit_single_item(self):
        self.assertEqual(plan([("a", 10)], 10, 1), [("a",)])

    def test_weight_equal_limit_then_next(self):
        self.assertEqual(plan([("a", 10), ("b", 1)], 10, 5), [("a",), ("b",)])

    def test_slot_one_weight_allows_one(self):
        self.assertEqual(plan([("a", 5)], 100, 1), [("a",)])

    def test_consecutive_exactly_fitting(self):
        items = [("a", 5), ("b", 5), ("c", 5)]
        self.assertEqual(plan(items, 5, 1), [("a",), ("b",), ("c",)])

    def test_large_weights(self):
        items = [("a", 999), ("b", 999)]
        self.assertEqual(plan(items, 1000, 5), [("a",), ("b",)])

    def test_weight_just_over_limit(self):
        with self.assertRaises(ValueError):
            plan([("a", 1001)], 1000, 5)


if __name__ == "__main__":
    unittest.main()
```

---

## code-batch-fetch [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:62.5s  total:65.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=317, output_tokens=6843, load_s=0.029913492, prompt_eval_s=0.327732, eval_s=64.409623, provider_total_s=65.102735304
- code: 4/4 groups passed

```python
# batch.py
import asyncio


async def load_many(fetch, keys, limit=4):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    keys_list = list(keys)

    if not keys_list:
        return []

    # Deduplicate while preserving first-occurrence order
    key_to_idx = {}
    distinct_keys = []
    position_map = []
    for k in keys_list:
        if k not in key_to_idx:
            key_to_idx[k] = len(distinct_keys)
            distinct_keys.append(k)
        position_map.append(key_to_idx[k])

    sem = asyncio.Semaphore(limit)

    async def _do_fetch(key):
        # First attempt
        async with sem:
            try:
                return await fetch(key)
            except TimeoutError:
                pass  # fall through to retry
            except Exception:
                return None
        # Retry (only reached when first attempt raised TimeoutError)
        async with sem:
            try:
                return await fetch(key)
            except Exception:
                return None
        return None

    tasks = [asyncio.create_task(_do_fetch(key)) for key in distinct_keys]

    try:
        results = await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise

    # Map deduplicated results back to original positions (same object shared)
    return [results[i] for i in position_map]
```

---

## code-profile-merge [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:97.4s  total:101.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:✅  test_inheritance:✅  test_graph-errors:✅  test_deep-chain:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=496, output_tokens=10760, load_s=0.027815279, prompt_eval_s=0.444019, eval_s=100.329281, provider_total_s=101.181574894
- code: 4/4 groups passed

```python
# layers.py
import copy


def _is_delete_marker(value):
    return (
        isinstance(value, dict)
        and len(value) == 1
        and "$delete" in value
        and value["$delete"] is True
    )


def overlay(base, changes):
    out = {}
    for key, value in base.items():
        if isinstance(value, (list, dict)):
            out[key] = copy.deepcopy(value)
        else:
            out[key] = value

    for key, value in changes.items():
        if _is_delete_marker(value):
            out.pop(key, None)
        elif isinstance(value, dict):
            existing = out.get(key)
            if isinstance(existing, dict):
                out[key] = overlay(existing, value)
            else:
                out[key] = overlay({}, value)
        else:
            if isinstance(value, (list, dict)):
                out[key] = copy.deepcopy(value)
            else:
                out[key] = value

    return out
```

```python
# profiles.py
from layers import overlay


def _get_parents(spec):
    extends = spec.get("extends")
    if extends is None:
        return []
    if isinstance(extends, str):
        return [extends]
    return list(extends)


def resolve(profiles, name):
    if name not in profiles:
        raise KeyError(name)

    result = {}
    visited = set()
    path = [name]
    stack = [[name, _get_parents(profiles[name]), 0]]

    while stack:
        frame = stack[-1]
        current = frame[0]
        idx = frame[2]

        if idx < len(frame[1]):
            parent = frame[1][idx]
            frame[2] = idx + 1

            if parent not in profiles:
                raise KeyError(parent)

            if parent in visited:
                continue

            if parent in path:
                i = path.index(parent)
                raise ValueError(tuple(path[i:] + [parent]))

            new_parents = _get_parents(profiles[parent])
            path.append(parent)
            stack.append([parent, new_parents, 0])
        else:
            settings = profiles[current].get("settings", {})
            if settings:
                result = overlay(result, settings)
            visited.add(current)
            path.pop()
            stack.pop()

    return result
```

---

## code-reservation-ledger [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:70.8s  total:78.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:❌  test_replay:❌  test_rollback:❌  test_validation:❌
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=352, output_tokens=8599, load_s=0.030587167, prompt_eval_s=0.370222, eval_s=77.539456, provider_total_s=78.466191498
- code: 0/4 groups passed · lifecycle: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError · replay: ^^^^^^^^^^^^^^ AttributeError: 'NoneType' object has no attribute 'clear' · rollback: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError · validation: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError

```python
# inventory.py


class Ledger:
    def __init__(self, stock):
        if not isinstance(stock, dict):
            raise TypeError("stock must be a dict")
        self._original_skus = list(stock.keys())
        self._stock = {}
        for sku, count in stock.items():
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"Invalid stock count for SKU {sku!r}: {count!r}")
            self._stock[sku] = count
        self._holds = {}
        self._used_hold_ids = set()
        self._history = {}

    def available(self):
        return {sku: self._stock[sku] for sku in self._original_skus}

    def apply(self, commands):
        # Snapshot all mutable state
        stock_snap = dict(self._stock)
        holds_snap = {k: dict(v) for k, v in self._holds.items()}
        used_snap = set(self._used_hold_ids)
        history_snap = {
            k: (v[0], v[1], dict(v[2])) for k, v in self._history.items()
        }

        try:
            cmds = list(commands)
            for entry in cmds:
                op_id, action, hold_id, items = entry
                self._process(op_id, action, hold_id, items)
        except Exception:
            self._stock = stock_snap
            self._holds = holds_snap
            self._used_hold_ids = used_snap
            self._history = history_snap
            raise

    def _process(self, op_id, action, hold_id, items):
        if not isinstance(op_id, str) or not op_id:
            raise ValueError("operation_id must be a nonempty string")
        if not isinstance(hold_id, str) or not hold_id:
            raise ValueError("hold_id must be a nonempty string")
        if not isinstance(items, dict):
            raise ValueError("items must be a dict")

        # Replay check
        if op_id in self._history:
            stored_action, stored_hold_id, stored_items = self._history[op_id]
            self._reject_bools(items)
            if (
                action == stored_action
                and hold_id == stored_hold_id
                and items == stored_items
            ):
                return
            raise ValueError(
                f"Conflict: operation_id {op_id!r} replayed with a different payload"
            )

        # New operation
        if action == 'hold':
            self._do_hold(hold_id, items)
            self._history[op_id] = ('hold', hold_id, dict(items))
        elif action in ('cancel', 'ship'):
            self._do_close(action, hold_id, items)
            self._history[op_id] = (action, hold_id, dict(items))
        else:
            raise ValueError(f"Unknown action: {action!r}")

    def _reject_bools(self, items):
        for v in items.values():
            if isinstance(v, bool):
                raise ValueError("Item values must not be booleans")

    def _do_hold(self, hold_id, items):
        if not items:
            raise ValueError("hold requires a nonempty items dict")
        self._reject_bools(items)
        for sku, count in items.items():
            if not isinstance(count, int):
                raise ValueError(
                    f"Value for SKU {sku!r} must be a positive integer, got {type(count).__name__}"
                )
            if count <= 0:
                raise ValueError(
                    f"Value for SKU {sku!r} must be positive, got {count}"
                )
            if sku not in self._stock:
                raise ValueError(f"Unknown SKU: {sku!r}")
        if hold_id in self._used_hold_ids:
            raise ValueError(f"hold_id {hold_id!r} has already been used")
        for sku, count in items.items():
            if self._stock[sku] < count:
                raise ValueError(
                    f"Insufficient stock for {sku!r}: need {count}, have {self._stock[sku]}"
                )
        for sku, count in items.items():
            self._stock[sku] -= count
        self._holds[hold_id] = dict(items)
        self._used_hold_ids.add(hold_id)

    def _do_close(self, action, hold_id, items):
        if items:
            raise ValueError(f"{action} requires an empty items dict")
        if hold_id not in self._holds:
            raise ValueError(f"No active hold with id {hold_id!r}")
        if action == 'cancel':
            for sku, count in self._holds[hold_id].items():
                self._stock[sku] += count
        del self._holds[hold_id]
```

---

## code-priority-timeline [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:43.5s  total:47.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:✅  test_boundaries:✅  test_differential:✅  test_nested:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=342, output_tokens=5085, load_s=0.032810597, prompt_eval_s=0.352571, eval_s=47.068643, provider_total_s=47.92320172
- code: 4/4 groups passed

```python
# revisions.py


def resolve(feed):
    payloads = {}
    latest = {}

    for event in feed:
        job, revision, start, end, priority = event
        key = (job, revision)
        payload = (start, end, priority)

        if key in payloads:
            if payloads[key] != payload:
                raise ValueError(
                    f"Conflicting payloads for job {job!r} at revision {revision}"
                )
        else:
            payloads[key] = payload

        if job not in latest or revision > latest[job]:
            latest[job] = revision

    result = {}
    for job, rev in latest.items():
        start, end, priority = payloads[(job, rev)]
        if start is None:
            continue
        result[job] = (start, end, priority)

    return result
```

```python
# timeline.py

import heapq

from revisions import resolve


def assign(feed):
    resolved = resolve(feed)

    if not resolved:
        return []

    # Build sweep events: (time, order, job, priority)
    # order 0 = end (processed first at same time), 1 = start (processed second)
    events = []
    for job, (start, end, priority) in resolved.items():
        events.append((start, 1, job, priority))
        events.append((end, 0, job, priority))

    events.sort()

    active = set()
    heap = []  # entries: (-priority, job) — min-heap gives highest priority, then smallest job

    result = []
    i = 0
    n = len(events)

    while i < n:
        time = events[i][0]

        # Process all events at this time
        while i < n and events[i][0] == time:
            _, order, job, priority = events[i]
            if order == 0:
                active.discard(job)
            else:
                active.add(job)
                heapq.heappush(heap, (-priority, job))
            i += 1

        # Lazy-delete stale heap entries
        while heap and heap[0][1] not in active:
            heapq.heappop(heap)

        if not heap:
            continue  # idle gap — omit

        winner = heap[0][1]

        if i >= n:
            break
        next_time = events[i][0]

        # Coalesce adjacent spans of the same winner
        if result and result[-1][2] == winner and result[-1][1] == time:
            result[-1] = (result[-1][0], next_time, winner)
        else:
            result.append((time, next_time, winner))

    return result
```

---

## code-chip-maze#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:21.8s  total:26.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:❌  test_ties-and-validation:✅  test_exhaustive-routes:❌  test_large-maps:❌
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=275, output_tokens=2972, load_s=0.025351816, prompt_eval_s=0.323383, eval_s=26.222413, provider_total_s=26.869274052
- code: 1/4 groups passed · consumables: ^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: one chip cannot pay for two scanners · exhaustive-routes: timeout after 8s · large-maps: ^^^^^^^^^^^^^^^^^^^^ AssertionError

```python
# escape.py
from collections import deque


def escape(rows):
    # Validate structure
    if not isinstance(rows, list) or len(rows) == 0:
        raise ValueError("Map must be a nonempty list of strings")
    for r in rows:
        if not isinstance(r, str) or len(r) == 0:
            raise ValueError("Each row must be a nonempty string")
    width = len(rows[0])
    for r in rows:
        if len(r) != width:
            raise ValueError("All rows must have the same length (rectangle)")
    height = len(rows)

    valid_chars = frozenset('SG#.abAB')
    s_pos = None
    g_pos = None
    s_count = 0
    g_count = 0

    for i in range(height):
        for j in range(width):
            c = rows[i][j]
            if c not in valid_chars:
                raise ValueError(f"Invalid character {c!r} in map")
            if c == 'S':
                s_count += 1
                s_pos = (i, j)
            elif c == 'G':
                g_count += 1
                g_pos = (i, j)

    if s_count != 1:
        raise ValueError("Map must contain exactly one S")
    if g_count != 1:
        raise ValueError("Map must contain exactly one G")

    # Directions in lexicographic order: D < L < R < U
    dirs = [(1, 0, 'D'), (0, -1, 'L'), (0, 1, 'R'), (-1, 0, 'U')]

    # BFS over state (row, col, chips_a, chips_b)
    start_state = (s_pos[0], s_pos[1], 0, 0)
    visited = set()
    visited.add(start_state)

    queue = deque()
    queue.append((s_pos[0], s_pos[1], 0, 0, ""))

    while queue:
        r, c, ca, cb, path = queue.popleft()

        if (r, c) == g_pos:
            return path

        for dr, dc, ch in dirs:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= height or nc < 0 or nc >= width:
                continue
            cell = rows[nr][nc]
            if cell == '#':
                continue

            nca, ncb = ca, cb
            if cell == 'a':
                nca += 1
            elif cell == 'b':
                ncb += 1
            elif cell == 'A':
                if nca <= 0:
                    continue
                nca -= 1
            elif cell == 'B':
                if ncb <= 0:
                    continue
                ncb -= 1

            state = (nr, nc, nca, ncb)
            if state in visited:
                continue
            visited.add(state)
            queue.append((nr, nc, nca, ncb, path + ch))

    return None
```

---

## code-build-schedule#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:55.8s  total:63.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=316, output_tokens=6792, load_s=0.03062962, prompt_eval_s=0.34363, eval_s=62.815943, provider_total_s=63.436755268
- code: 4/4 groups passed

```python
# scheduler.py

import heapq
from collections import defaultdict, deque


def schedule(jobs, workers):
    """Schedule jobs across parallel workers.

    Args:
        jobs: dict mapping job name -> (duration, prerequisites_list)
        workers: number of parallel workers (>= 1)

    Returns:
        list of (job_name, worker_id, start_tick, finish_tick) tuples
        sorted by start_tick then worker_id.

    Raises:
        ValueError: if workers < 1, a prerequisite is missing, or a cycle exists.
    """
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer >= 1")

    if not jobs:
        return []

    # --- Validation: missing dependencies ---
    for name, (duration, prereqs) in jobs.items():
        for p in prereqs:
            if p not in jobs:
                raise ValueError(f"Missing dependency: {p!r}")

    # --- Build unique prerequisite sets and reverse adjacency ---
    unique_prereqs = {}
    adj = defaultdict(set)  # prerequisite -> set of jobs that depend on it

    for name, (duration, prereqs) in jobs.items():
        s = set(prereqs)
        unique_prereqs[name] = s
        for p in s:
            adj[p].add(name)

    # --- Topological sort (Kahn's) to detect cycles in ALL components ---
    in_degree = {name: len(s) for name, s in unique_prereqs.items()}
    queue = deque(name for name in jobs if in_degree[name] == 0)
    topo_order = []
    while queue:
        node = queue.popleft()
        topo_order.append(node)
        for dep in adj[node]:
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                queue.append(dep)

    if len(topo_order) != len(jobs):
        raise ValueError("Cycle detected in job dependencies")

    # --- Compute static priority (critical path to leaf) ---
    # priority(J) = duration(J) + max(priority of direct dependents, default 0)
    # Process in reverse topological order so dependents are computed first.
    priority = {}
    for name in reversed(topo_order):
        duration = jobs[name][0]
        max_dep = 0
        for dep in adj.get(name, ()):
            p = priority[dep]
            if p > max_dep:
                max_dep = p
        priority[name] = duration + max_dep

    # --- Event-driven simulation ---
    remaining = {name: len(s) for name, s in unique_prereqs.items()}

    # Max-priority heap via (-priority, name); ties broken by lexicographic name.
    ready = []
    for name in jobs:
        if remaining[name] == 0:
            heapq.heappush(ready, (-priority[name], name))

    free_workers = list(range(workers))
    running = {}  # worker_id -> (job_name, finish_time)
    results = []
    current_time = 0

    while ready or running:
        # 1) Process ALL completions at current_time
        if running:
            to_remove = [wid for wid, (jname, ftime) in running.items()
                         if ftime == current_time]
            for wid in to_remove:
                jname = running[wid][0]
                del running[wid]
                free_workers.append(wid)
                for dep in adj.get(jname, ()):
                    remaining[dep] -= 1
                    if remaining[dep] == 0:
                        heapq.heappush(ready, (-priority[dep], dep))

        # 2) Fill free workers in increasing worker-ID order
        if free_workers:
            free_workers.sort()
            while ready and free_workers:
                wid = free_workers.pop(0)
                _neg_prio, name = heapq.heappop(ready)
                start_tick = current_time
                finish_tick = current_time + jobs[name][0]
                running[wid] = (name, finish_tick)
                results.append((name, wid, start_tick, finish_tick))

        # 3) Advance to next completion time
        if running:
            current_time = min(ftime for (_n, ftime) in running.values())
        else:
            break

    # Sort by start tick, then worker ID
    results.sort(key=lambda x: (x[2], x[1]))
    return results
```

---

## code-stream-log#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:114.8s  total:120.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_errors:✅  test_streaming:❌  test_integration:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=334, output_tokens=12390, load_s=0.030743161, prompt_eval_s=0.331509, eval_s=120.079064, provider_total_s=120.928660252
- code: 3/4 groups passed · streaming: raise AssertionError("read too far") AssertionError: read too far

```python
# frames.py
def decode(chunks):
    """Yield bytes payloads from a stream of framed bytes chunks.

    Frame format: <count>:<count bytes>,<count>:<count bytes>,...
    count is ASCII decimal 0..65535, no leading zeros (except "0" itself).
    """
    buf = b''
    state = 'count'
    count = 0
    payload = b''

    for chunk in chunks:
        buf += chunk
        while buf:
            if state == 'count':
                idx = buf.find(b':')
                if idx == -1:
                    if len(buf) > 5:
                        raise ValueError("impossible length prefix")
                    for b in buf:
                        if b < 48 or b > 57:
                            raise ValueError("invalid character in length prefix")
                    if buf[0:1] == b'0' and len(buf) > 1:
                        raise ValueError("leading zero in length prefix")
                    break
                else:
                    count_part = buf[:idx]
                    if not count_part:
                        raise ValueError("missing length prefix")
                    for b in count_part:
                        if b < 48 or b > 57:
                            raise ValueError("invalid character in length prefix")
                    if count_part[0:1] == b'0' and len(count_part) > 1:
                        raise ValueError("leading zero in length prefix")
                    count = int(count_part)
                    if count > 65535:
                        raise ValueError("impossible length prefix")
                    buf = buf[idx + 1:]
                    payload = b''
                    state = 'comma' if count == 0 else 'payload'
            elif state == 'payload':
                need = count - len(payload)
                if len(buf) < need:
                    payload += buf
                    buf = b''
                    break
                else:
                    payload += buf[:need]
                    buf = buf[need:]
                    state = 'comma'
            elif state == 'comma':
                if buf[0] == 0x2C:
                    yield payload
                    buf = buf[1:]
                    state = 'count'
                else:
                    raise ValueError("expected comma after payload")

    if state != 'count' or buf:
        raise ValueError("incomplete frame")
```

```python
# logbook.py
import json
from frames import decode


def _reject_duplicate_keys(pairs):
    d = {}
    for key, value in pairs:
        if key in d:
            raise ValueError("duplicate JSON key")
        d[key] = value
    return d


def totals(chunks):
    """Sum deltas per sensor from a stream of framed JSON records."""
    result = {}
    for payload in decode(chunks):
        text = payload.decode('utf-8')
        obj = json.loads(text, object_pairs_hook=_reject_duplicate_keys)

        if not isinstance(obj, dict):
            raise ValueError("record must be a JSON object")
        if set(obj.keys()) != {'sensor', 'delta'}:
            raise ValueError("record must have exactly 'sensor' and 'delta'")
        sensor = obj['sensor']
        delta = obj['delta']
        if not isinstance(sensor, str) or not sensor:
            raise ValueError("'sensor' must be a nonempty string")
        if isinstance(delta, bool) or not isinstance(delta, int):
            raise ValueError("'delta' must be an integer (not a boolean)")

        result[sensor] = result.get(sensor, 0) + delta

    return result
```

---

## code-regression-tests#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:42.1s  total:64.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:✅  test_capacity:✅  test_order:✅  test_contracts:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=289, output_tokens=7741, load_s=0.031409956, prompt_eval_s=0.310703, eval_s=63.479226, provider_total_s=64.556923476
- code: 4/4 groups passed

```python
# test_shipments.py
import unittest
from shipments import plan


class TestPlanValidation(unittest.TestCase):
    """Validate that invalid numeric parameters raise ValueError."""

    def test_limit_zero_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 0, 1)

    def test_limit_negative_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], -5, 1)

    def test_limit_bool_true_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], True, 1)

    def test_limit_bool_false_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], False, 1)

    def test_limit_float_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 1.0, 1)

    def test_limit_string_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], "10", 1)

    def test_limit_none_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], None, 1)

    def test_slots_zero_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, 0)

    def test_slots_negative_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, -3)

    def test_slots_bool_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, True)

    def test_slots_float_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, 2.0)

    def test_slots_none_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, None)

    def test_weight_zero_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 0)], 10, 5)

    def test_weight_negative_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", -1)], 10, 5)

    def test_weight_bool_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", True)], 10, 5)

    def test_weight_float_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1.0)], 10, 5)

    def test_weight_string_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", "1")], 10, 5)

    def test_weight_above_limit_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 6)], 5, 10)

    def test_weight_far_above_limit_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1000)], 10, 10)

    def test_second_weight_above_limit_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1), ("b", 99)], 10, 10)

    def test_empty_items_invalid_limit_raises(self):
        with self.assertRaises(ValueError):
            plan([], 0, 5)

    def test_empty_items_negative_limit_raises(self):
        with self.assertRaises(ValueError):
            plan([], -1, 5)

    def test_empty_items_bool_limit_raises(self):
        with self.assertRaises(ValueError):
            plan([], True, 5)

    def test_empty_items_invalid_slots_raises(self):
        with self.assertRaises(ValueError):
            plan([], 10, 0)

    def test_empty_items_negative_slots_raises(self):
        with self.assertRaises(ValueError):
            plan([], 10, -2)

    def test_empty_items_bool_slots_raises(self):
        with self.assertRaises(ValueError):
            plan([], 10, False)


class TestPlanEmptyInput(unittest.TestCase):
    """Empty input with valid parameters returns an empty list."""

    def test_empty_returns_empty_list(self):
        self.assertEqual(plan([], 10, 5), [])

    def test_empty_returns_list_type(self):
        self.assertIsInstance(plan([], 10, 5), list)

    def test_empty_no_batches(self):
        self.assertEqual(len(plan([], 100, 100)), 0)


class TestPlanBasicPacking(unittest.TestCase):
    """Core packing behaviour in arrival order."""

    def test_single_item(self):
        self.assertEqual(plan([("a", 3)], 10, 5), [("a",)])

    def test_all_fit_one_batch(self):
        self.assertEqual(plan([("a", 2), ("b", 3), ("c", 4)], 10, 5), [("a", "b", "c")])

    def test_weight_exactly_fills_limit(self):
        self.assertEqual(plan([("a", 5), ("b", 5)], 10, 5), [("a", "b")])

    def test_weight_over_limit_splits(self):
        self.assertEqual(plan([("a", 6), ("b", 6)], 10, 5), [("a",), ("b",)])

    def test_slot_boundary_exact(self):
        self.assertEqual(plan([("a", 1), ("b", 1), ("c", 1)], 100, 3), [("a", "b", "c")])

    def test_slot_exceeded_splits(self):
        self.assertEqual(plan([("a", 1), ("b", 1), ("c", 1)], 100, 2), [("a", "b"), ("c",)])

    def test_single_slot_forces_separate_batches(self):
        self.assertEqual(plan([("a", 1), ("b", 1), ("c", 1)], 100, 1), [("a",), ("b",), ("c",)])

    def test_weight_equals_limit_each_owns_batch(self):
        self.assertEqual(plan([("a", 5), ("b", 5), ("c", 5)], 5, 10), [("a",), ("b",), ("c",)])

    def test_one_item_fills_limit_and_slot(self):
        self.assertEqual(plan([("a", 10)], 10, 1), [("a",)])


class TestPlanOrdering(unittest.TestCase):
    """Items must appear in arrival order; no sorting or reordering."""

    def test_preserves_arrival_order(self):
        self.assertEqual(plan([("z", 1), ("a", 1), ("m", 1)], 100, 10), [("z", "a", "m")])

    def test_no_sorting_by_weight(self):
        self.assertEqual(plan([("heavy", 9), ("light", 1), ("mid", 5)], 15, 10), [("heavy", "light", "mid")])

    def test_order_across_multiple_batches(self):
        self.assertEqual(plan([("c", 6), ("a", 6), ("b", 6)], 10, 10), [("c",), ("a",), ("b",)])


class TestPlanDuplicates(unittest.TestCase):
    """Duplicate labels and identical pairs are handled correctly."""

    def test_duplicate_labels_same_batch(self):
        self.assertEqual(plan([("x", 1), ("x", 1), ("x", 1)], 5, 10), [("x", "x", "x")])

    def test_duplicate_pairs_split(self):
        self.assertEqual(plan([("a", 2), ("a", 2), ("b", 1)], 4, 10), [("a", "a"), ("b",)])

    def test_duplicate_labels_different_batches(self):
        self.assertEqual(plan([("a", 3), ("a", 3)], 5, 10), [("a",), ("a",)])

    def test_many_duplicates(self):
        self.assertEqual(plan([("d", 1)] * 7, 3, 10), [("d", "d", "d"), ("d", "d", "d"), ("d",)])


class TestPlanInputPreservation(unittest.TestCase):
    """The input list and its contents must not be mutated."""

    def test_items_list_not_mutated(self):
        items = [("a", 1), ("b", 2), ("c", 3)]
        snapshot = list(items)
        plan(items, 10, 5)
        self.assertEqual(items, snapshot)

    def test_item_pairs_not_mutated(self):
        items = [("a", 4), ("b", 6)]
        snapshot = list(items)
        plan(items, 10, 5)
        self.assertEqual(items, snapshot)
        for i in range(len(items)):
            self.assertEqual(items[i], snapshot[i])

    def test_empty_list_stays_empty(self):
        items = []
        plan(items, 10, 5)
        self.assertEqual(items, [])

    def test_no_reordering_of_input(self):
        items = [("c", 1), ("a", 1), ("b", 1)]
        snapshot = list(items)
        plan(items, 100, 10)
        self.assertEqual(items, snapshot)


class TestPlanInteractingConstraints(unittest.TestCase):
    """Weight and slot limits interact; either one can trigger a split."""

    def test_weight_triggers_before_slots(self):
        # limit=4, slots=5: a(3)+b(2)=5 > 4
        self.assertEqual(plan([("a", 3), ("b", 2)], 4, 5), [("a",), ("b",)])

    def test_slots_trigger_before_weight(self):
        # limit=100, slots=2: a,b fill slots; c must start new
        self.assertEqual(plan([("a", 1), ("b", 1), ("c", 1)], 100, 2), [("a", "b"), ("c",)])

    def test_both_tight(self):
        # limit=6, slots=2
        self.assertEqual(
            plan([("a", 4), ("b", 3), ("c", 2), ("d", 1)], 6, 2),
            [("a",), ("b", "c"), ("d",)],
        )

    def test_mixed_constrained_batches(self):
        # limit=10, slots=3
        self.assertEqual(
            plan([("a", 5), ("b", 5), ("c", 1), ("d", 9), ("e", 1)], 10, 3),
            [("a", "b"), ("c", "d"), ("e",)],
        )


class TestPlanReturnType(unittest.TestCase):
    """Return value must be a list of nonempty tuples of string labels."""

    def test_returns_list(self):
        self.assertIsInstance(plan([("a", 1)], 10, 5), list)

    def test_batches_are_tuples(self):
        result = plan([("a", 1), ("b", 1)], 10, 1)
        for batch in result:
            self.assertIsInstance(batch, tuple)

    def test_no_empty_batches(self):
        result = plan([("a", 5), ("b", 5), ("c", 5)], 5, 10)
        for batch in result:
            self.assertGreater(len(batch), 0)

    def test_labels_are_strings(self):
        result = plan([("hello", 1), ("world", 2)], 10, 5)
        for batch in result:
            for label in batch:
                self.assertIsInstance(label, str)


class TestPlanEdgeCases(unittest.TestCase):
    """Additional edge cases and boundary interactions."""

    def test_item_weight_one_limit_one(self):
        self.assertEqual(plan([("a", 1), ("b", 1)], 1, 10), [("a",), ("b",)])

    def test_item_weight_one_limit_one_single_slot(self):
        self.assertEqual(plan([("a", 1), ("b", 1)], 1, 1), [("a",), ("b",)])

    def test_large_values(self):
        self.assertEqual(plan([("a", 10**6), ("b", 10**6)], 10**6, 2), [("a",), ("b",)])

    def test_many_small_items_fill_slots(self):
        items = [(f"item{i}", 1) for i in range(20)]
        result = plan(items, 100, 4)
        self.assertEqual(len(result), 5)
        for batch in result:
            self.assertEqual(len(batch), 4)

    def test_labels_with_special_characters(self):
        self.assertEqual(plan([("a-b", 1), ("c_d", 2), ("e f", 3)], 10, 5), [("a-b", "c_d", "e f")])


if __name__ == "__main__":
    unittest.main()
```

---

## code-batch-fetch#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:55.4s  total:57.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=317, output_tokens=6167, load_s=0.031864461, prompt_eval_s=0.35051, eval_s=56.353279, provider_total_s=57.914448021
- code: 4/4 groups passed

```python
# batch.py
import asyncio


async def load_many(fetch, keys, limit=4):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    keys_list = list(keys)

    distinct_keys = []
    key_index = {}
    for k in keys_list:
        if k not in key_index:
            key_index[k] = len(distinct_keys)
            distinct_keys.append(k)

    n = len(distinct_keys)
    if n == 0:
        return []

    results = [None] * n
    semaphore = asyncio.Semaphore(limit)

    async def worker(key, idx):
        async with semaphore:
            try:
                val = await fetch(key)
                results[idx] = val
                return
            except asyncio.CancelledError:
                raise
            except TimeoutError:
                pass
            except Exception:
                results[idx] = None
                return
            try:
                val = await fetch(key)
                results[idx] = val
            except asyncio.CancelledError:
                raise
            except Exception:
                results[idx] = None

    tasks = [asyncio.create_task(worker(k, i)) for i, k in enumerate(distinct_keys)]

    try:
        await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        for t in tasks:
            t.cancel()
        for t in tasks:
            try:
                await t
            except BaseException:
                pass
        raise

    return [results[key_index[k]] for k in keys_list]
```

---

## code-profile-merge#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:84.6s  total:88.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:✅  test_inheritance:✅  test_graph-errors:✅  test_deep-chain:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=496, output_tokens=9036, load_s=0.02991984, prompt_eval_s=0.418633, eval_s=87.315582, provider_total_s=88.202501263
- code: 4/4 groups passed

```python
# layers.py
import copy


def _is_delete_marker(value):
    return (
        isinstance(value, dict)
        and len(value) == 1
        and "$delete" in value
        and value["$delete"] is True
    )


def overlay(base, changes):
    out = copy.deepcopy(base)
    for key, value in changes.items():
        if _is_delete_marker(value):
            out.pop(key, None)
        elif isinstance(value, dict):
            existing = out.get(key)
            base_for_merge = existing if isinstance(existing, dict) else {}
            out[key] = overlay(base_for_merge, value)
        else:
            out[key] = copy.deepcopy(value)
    return out
```

```python
# profiles.py
from layers import overlay


def _get_parents(spec):
    ext = spec.get("extends")
    if ext is None:
        return []
    if isinstance(ext, str):
        return [ext]
    return list(ext)


def resolve(profiles, name):
    if name not in profiles:
        raise KeyError(name)

    result = {}
    visited = set()
    on_path = {}
    path = []

    stack = [[name, 0]]
    on_path[name] = 0
    path.append(name)

    while stack:
        frame = stack[-1]
        current_name = frame[0]
        next_idx = frame[1]
        spec = profiles[current_name]
        parents = _get_parents(spec)

        if next_idx < len(parents):
            parent_name = parents[next_idx]
            frame[1] = next_idx + 1

            if parent_name not in profiles:
                raise KeyError(parent_name)

            if parent_name in visited:
                continue

            if parent_name in on_path:
                idx = on_path[parent_name]
                cycle_path = tuple(path[idx:]) + (parent_name,)
                raise ValueError(cycle_path)

            on_path[parent_name] = len(path)
            path.append(parent_name)
            stack.append([parent_name, 0])
        else:
            settings = spec.get("settings", {})
            result = overlay(result, settings)
            stack.pop()
            path.pop()
            del on_path[current_name]
            visited.add(current_name)

    return result
```

---

## code-reservation-ledger#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:50.0s  total:57.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:✅  test_rollback:✅  test_validation:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=352, output_tokens=6416, load_s=0.032348062, prompt_eval_s=0.35993, eval_s=56.93408, provider_total_s=57.855746939
- code: 4/4 groups passed

# inventory.py

```python
class Ledger:
    def __init__(self, stock):
        self._original_skus = list(stock.keys())
        self._free = {sku: count for sku, count in stock.items()}
        self._holds = {}
        self._used_hold_ids = set()
        self._op_history = {}

    def available(self):
        return {sku: self._free[sku] for sku in self._original_skus}

    def _check_item_types(self, items):
        if not isinstance(items, dict):
            raise ValueError("items must be a dict")
        for sku, count in items.items():
            if not isinstance(sku, str):
                raise ValueError("SKU keys must be strings")
            if isinstance(count, bool):
                raise ValueError("counts must not be booleans")
            if not isinstance(count, int):
                raise ValueError("counts must be integers")
            if count <= 0:
                raise ValueError("counts must be positive")

    def _validate_hold(self, items):
        if not isinstance(items, dict):
            raise ValueError("items must be a dict")
        if not items:
            raise ValueError("hold requires nonempty items")
        for sku, count in items.items():
            if not isinstance(sku, str):
                raise ValueError("SKU keys must be strings")
            if sku not in self._original_skus:
                raise ValueError(f"unknown SKU: {sku!r}")
            if isinstance(count, bool):
                raise ValueError("counts must not be booleans")
            if not isinstance(count, int):
                raise ValueError("counts must be integers")
            if count <= 0:
                raise ValueError("counts must be positive")

    def _validate_empty_items(self, items):
        if not isinstance(items, dict):
            raise ValueError("items must be a dict")
        if items:
            raise ValueError("items must be empty for this action")

    def apply(self, commands):
        # Work on copies for atomicity
        free = dict(self._free)
        holds = {k: dict(v) for k, v in self._holds.items()}
        used = set(self._used_hold_ids)
        op_hist = {k: (a, h, dict(i)) for k, (a, h, i) in self._op_history.items()}

        for op in commands:
            operation_id, action, hold_id, items = op

            if not isinstance(operation_id, str) or not operation_id:
                raise ValueError("operation_id must be a nonempty string")
            if not isinstance(hold_id, str) or not hold_id:
                raise ValueError("hold_id must be a nonempty string")

            # Replay detection
            if operation_id in op_hist:
                prev_action, prev_hold_id, prev_items = op_hist[operation_id]
                # Still reject invalid item types on replay
                self._check_item_types(items)
                if action != prev_action or hold_id != prev_hold_id:
                    raise ValueError("operation_id payload conflict")
                if items != prev_items:
                    raise ValueError("operation_id payload conflict")
                # No-op: skip
                continue

            # New operation
            if action == 'hold':
                self._validate_hold(items)
                if hold_id in used:
                    raise ValueError("hold_id has already been used")
                for sku, count in items.items():
                    if free[sku] < count:
                        raise ValueError(f"insufficient stock for SKU {sku!r}")
                for sku, count in items.items():
                    free[sku] -= count
                holds[hold_id] = dict(items)
                used.add(hold_id)

            elif action == 'cancel':
                self._validate_empty_items(items)
                if hold_id not in holds:
                    raise ValueError("hold_id is not an active hold")
                for sku, count in holds[hold_id].items():
                    free[sku] += count
                del holds[hold_id]

            elif action == 'ship':
                self._validate_empty_items(items)
                if hold_id not in holds:
                    raise ValueError("hold_id is not an active hold")
                del holds[hold_id]

            else:
                raise ValueError(f"unknown action: {action!r}")

            # Record in replay history
            op_hist[operation_id] = (action, hold_id, dict(items))

        # Commit (all succeeded)
        self._free = free
        self._holds = holds
        self._used_hold_ids = used
        self._op_history = {k: (a, h, dict(i)) for k, (a, h, i) in op_hist.items()}

        return self.available()
```

---

## code-priority-timeline#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:52.8s  total:58.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:❌  test_boundaries:✅  test_differential:❌  test_nested:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=342, output_tokens=6265, load_s=0.030092671, prompt_eval_s=0.352724, eval_s=57.2644, provider_total_s=58.142630736
- code: 2/4 groups passed · revisions: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError · differential: events.sort(key=lambda e: (e[0], e[1])) TypeError: '<' not supported between instances of 'int' and 'NoneType'

```python
# revisions.py


def resolve(feed):
    payloads = {}
    latest = {}

    for event in feed:
        job, revision, start, end, priority = event
        key = (job, revision)
        payload = (start, end, priority)

        if key in payloads:
            if payloads[key] != payload:
                raise ValueError(
                    f"Conflicting payloads for job {job!r} at revision {revision}"
                )
        else:
            payloads[key] = payload

        if job not in latest or revision > latest[job]:
            latest[job] = revision

    result = {}
    for job, rev in latest.items():
        payload = payloads[(job, rev)]
        if payload is not (None, None, None):
            result[job] = payload
    return result
```

```python
# timeline.py

import heapq

from revisions import resolve


def assign(feed):
    resolved = resolve(feed)

    if not resolved:
        return []

    # Build sweep events: (time, order, job, priority)
    # order 0 = removal (end), 1 = addition (start)
    # At the same time, removals are processed before additions (half-open intervals)
    events = []
    for job, (start, end, priority) in resolved.items():
        events.append((start, 1, job, priority))
        events.append((end, 0, job, priority))

    events.sort(key=lambda e: (e[0], e[1]))

    heap = []       # min-heap of (-priority, job) → top is max priority, then min job
    active = set()
    result = []

    # Process the first time point
    i = 0
    n = len(events)
    t = events[0][0]
    while i < n and events[i][0] == t:
        _, order, job, priority = events[i]
        if order == 0:
            active.discard(job)
        else:
            active.add(job)
            heapq.heappush(heap, (-priority, job))
        i += 1

    # Sweep through remaining time points
    while i < n:
        next_t = events[i][0]

        # Determine winner for span [t, next_t)
        winner = None
        while heap:
            neg_prio, job = heap[0]
            if job in active:
                winner = job
                break
            heapq.heappop(heap)

        if winner is not None and t < next_t:
            if result and result[-1][2] == winner and result[-1][1] == t:
                result[-1] = (result[-1][0], next_t, winner)
            else:
                result.append((t, next_t, winner))

        # Process all events at next_t
        while i < n and events[i][0] == next_t:
            _, order, job, priority = events[i]
            if order == 0:
                active.discard(job)
            else:
                active.add(job)
                heapq.heappush(heap, (-priority, job))
            i += 1

        t = next_t

    return result
```

---

## code-chip-maze [kimi-k3.1-pro:cloud]

- model: `kimi-k3.1-pro:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:107.2s  total:110.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:✅  test_ties-and-validation:✅  test_exhaustive-routes:✅  test_large-maps:✅
- Ollama: tag_digest=f9d7b437bb5a35bfa7eb046527b99b662a6bf826d5be107d144d0564610d7e3e, done_reason=stop, prompt_tokens=398, output_tokens=13776, provider_total_s=110.111985113
- code: 4/4 groups passed

```python
# escape.py
from collections import deque


def escape(rows):
    """Return a shortest route to G, breaking ties in D, L, R, U order."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("malformed map")
    if any(not isinstance(row, str) for row in rows):
        raise ValueError("malformed map")

    width = len(rows[0])
    if width == 0 or any(len(row) != width for row in rows):
        raise ValueError("malformed map")

    height = len(rows)
    grid = "".join(rows)
    allowed = frozenset("SG#.abAB")
    if any(cell not in allowed for cell in grid):
        raise ValueError("malformed map")
    if grid.count("S") != 1 or grid.count("G") != 1:
        raise ValueError("malformed map")

    size = len(grid)
    start = grid.index("S")

    chip_bits = {}
    for position, cell in enumerate(grid):
        if cell == "a" or cell == "b":
            chip_bits[position] = 1 << len(chip_bits)

    # Neighbors are stored in the required lexicographic move order.
    adjacent = []
    for position in range(size):
        row, column = divmod(position, width)
        exits = []
        if row + 1 < height:
            exits.append((position + width, "D"))
        if column > 0:
            exits.append((position - 1, "L"))
        if column + 1 < width:
            exits.append((position + 1, "R"))
        if row > 0:
            exits.append((position - width, "U"))
        adjacent.append(tuple(exits))

    # State: position, collected-chip bitmask, carried a chips, carried b chips.
    initial = (start, 0, 0, 0)
    parents = {initial: None}
    pending = deque([initial])

    def path_to(state):
        moves = []
        while parents[state] is not None:
            previous, move = parents[state]
            moves.append(move)
            state = previous
        moves.reverse()
        return "".join(moves)

    while pending:
        state = pending.popleft()
        position, collected, chips_a, chips_b = state

        for next_position, move in adjacent[position]:
            cell = grid[next_position]
            if cell == "#":
                continue
            if cell == "G":
                return path_to(state) + move

            next_collected = collected
            next_a = chips_a
            next_b = chips_b

            if cell == "a" or cell == "b":
                bit = chip_bits[next_position]
                if not (collected & bit):
                    next_collected = collected | bit
                    if cell == "a":
                        next_a += 1
                    else:
                        next_b += 1
            elif cell == "A":
                if next_a == 0:
                    continue
                next_a -= 1
            elif cell == "B":
                if next_b == 0:
                    continue
                next_b -= 1

            next_state = (
                next_position,
                next_collected,
                next_a,
                next_b,
            )
            if next_state in parents:
                continue

            parents[next_state] = (state, move)
            pending.append(next_state)

    return None
```

---

## code-build-schedule [kimi-k3.1-pro:cloud]

- model: `kimi-k3.1-pro:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:42.6s  total:45.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=f9d7b437bb5a35bfa7eb046527b99b662a6bf826d5be107d144d0564610d7e3e, done_reason=stop, prompt_tokens=433, output_tokens=5966, provider_total_s=45.159268818
- code: 4/4 groups passed

```python
# scheduler.py
from collections import deque
import heapq


def schedule(jobs, workers):
    """Return a non-preemptive critical-path-priority schedule."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if not jobs:
        return []

    durations = {}
    prerequisite_sets = {}

    for name, (duration, prerequisites) in jobs.items():
        durations[name] = duration
        unique_prerequisites = set(prerequisites)
        for prerequisite in unique_prerequisites:
            if prerequisite not in jobs:
                raise ValueError(
                    f"job {name!r} has missing prerequisite {prerequisite!r}"
                )
        prerequisite_sets[name] = unique_prerequisites

    dependents = {name: [] for name in jobs}
    indegree = {}

    for name, prerequisites in prerequisite_sets.items():
        indegree[name] = len(prerequisites)
        for prerequisite in prerequisites:
            dependents[prerequisite].append(name)

    # Kahn's algorithm also detects cycles in disconnected components.
    topological_indegree = indegree.copy()
    queue = deque(
        name for name, degree in topological_indegree.items() if degree == 0
    )
    topological_order = []

    while queue:
        name = queue.popleft()
        topological_order.append(name)
        for dependent in dependents[name]:
            topological_indegree[dependent] -= 1
            if topological_indegree[dependent] == 0:
                queue.append(dependent)

    if len(topological_order) != len(jobs):
        raise ValueError("job dependencies contain a cycle")

    # Every dependent follows its prerequisites in topological order, so all
    # dependent priorities are available when processing in reverse.
    priorities = {}
    for name in reversed(topological_order):
        largest_dependent_priority = 0
        for dependent in dependents[name]:
            largest_dependent_priority = max(
                largest_dependent_priority, priorities[dependent]
            )
        priorities[name] = durations[name] + largest_dependent_priority

    remaining_prerequisites = indegree.copy()
    ready = [
        (-priorities[name], name)
        for name, degree in remaining_prerequisites.items()
        if degree == 0
    ]
    heapq.heapify(ready)

    # More than len(jobs) workers can never receive distinct additional IDs.
    free_workers = list(range(min(workers, len(jobs))))
    heapq.heapify(free_workers)

    running = []  # (finish_tick, worker_id, job_name)
    result = []
    now = 0

    while ready or running:
        while ready and free_workers:
            worker_id = heapq.heappop(free_workers)
            _, name = heapq.heappop(ready)
            finish = now + durations[name]
            result.append((name, worker_id, now, finish))
            heapq.heappush(running, (finish, worker_id, name))

        if not running:
            break

        now = running[0][0]

        # Release every job finishing at this tick before starting any job.
        while running and running[0][0] == now:
            _, worker_id, finished_job = heapq.heappop(running)
            heapq.heappush(free_workers, worker_id)

            for dependent in dependents[finished_job]:
                remaining_prerequisites[dependent] -= 1
                if remaining_prerequisites[dependent] == 0:
                    heapq.heappush(
                        ready, (-priorities[dependent], dependent)
                    )

    return result
```

---

## code-stream-log [kimi-k3.1-pro:cloud]

- model: `kimi-k3.1-pro:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:137.9s  total:140.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_errors:✅  test_streaming:✅  test_integration:✅
- Ollama: tag_digest=f9d7b437bb5a35bfa7eb046527b99b662a6bf826d5be107d144d0564610d7e3e, done_reason=stop, prompt_tokens=467, output_tokens=15686, provider_total_s=139.896843516
- code: 4/4 groups passed

```python
# frames.py

_PREFIX = 0
_PAYLOAD = 1
_COMMA = 2


def decode(chunks):
    state = _PREFIX
    prefix_value = 0
    prefix_digits = 0
    remaining = 0
    body = None

    for chunk in chunks:
        if not isinstance(chunk, bytes):
            raise ValueError("chunks must be bytes")

        index = 0
        size = len(chunk)

        while index < size:
            if state == _PREFIX:
                byte = chunk[index]
                index += 1

                if 48 <= byte <= 57:
                    if prefix_digits and prefix_value == 0:
                        raise ValueError("leading zero in frame length")

                    prefix_value = prefix_value * 10 + byte - 48
                    prefix_digits += 1

                    if prefix_value > 65535:
                        raise ValueError("frame length exceeds 65535")
                elif byte == 58:  # colon
                    if prefix_digits == 0:
                        raise ValueError("missing frame length")

                    remaining = prefix_value
                    body = bytearray()
                    state = _PAYLOAD if remaining else _COMMA
                else:
                    raise ValueError("malformed frame length")

            elif state == _PAYLOAD:
                body.append(chunk[index])
                index += 1
                remaining -= 1

                if remaining == 0:
                    state = _COMMA

            else:
                if chunk[index] != 44:  # comma
                    raise ValueError("missing frame terminator")
                index += 1

                result = bytes(body)
                body = None
                state = _PREFIX
                prefix_value = 0
                prefix_digits = 0
                remaining = 0

                yield result
                result = None

    if state != _PREFIX or prefix_digits != 0:
        raise ValueError("incomplete frame")
```

```python
# logbook.py

import json

import frames


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def totals(chunks):
    sums = {}

    for payload in frames.decode(chunks):
        try:
            record = json.loads(
                payload.decode("utf-8"),
                object_pairs_hook=_unique_object,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError("invalid JSON record") from exc

        if type(record) is not dict or set(record) != {"sensor", "delta"}:
            raise ValueError("invalid record")

        sensor = record["sensor"]
        delta = record["delta"]

        if type(sensor) is not str or not sensor:
            raise ValueError("invalid sensor")
        if type(delta) is not int:
            raise ValueError("invalid delta")

        sums[sensor] = sums.get(sensor, 0) + delta

    return sums
```

---

## code-regression-tests [kimi-k3.1-pro:cloud]

- model: `kimi-k3.1-pro:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:68.2s  total:71.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:✅  test_capacity:✅  test_order:✅  test_contracts:✅
- Ollama: tag_digest=f9d7b437bb5a35bfa7eb046527b99b662a6bf826d5be107d144d0564610d7e3e, done_reason=stop, prompt_tokens=417, output_tokens=9846, provider_total_s=71.479173707
- code: 4/4 groups passed

```python
# test_shipments.py
import unittest

from shipments import plan


INVALID_NUMERIC_VALUES = (0, -1, True, False, 1.0, 1.5, "1", None)


class PlanPackingTests(unittest.TestCase):
    def test_empty_input_returns_empty_list(self):
        items = []
        self.assertEqual(plan(items, 1, 1), [])
        self.assertEqual(plan(items, 10, 3), [])
        self.assertEqual(items, [])

    def test_weight_limit_boundary(self):
        items = [("a", 2), ("b", 3), ("c", 5), ("d", 1)]
        self.assertEqual(
            plan(items, 5, 3),
            [("a", "b"), ("c",), ("d",)],
        )

    def test_slot_limit_boundary(self):
        items = [("a", 1), ("b", 1), ("c", 1), ("d", 1)]
        self.assertEqual(
            plan(items, 100, 2),
            [("a", "b"), ("c", "d")],
        )
        self.assertEqual(
            plan([("a", 1), ("b", 1)], 1, 1),
            [("a",), ("b",)],
        )

    def test_weight_and_slot_constraints_interact_greedily(self):
        items = [
            ("a", 6),
            ("b", 3),
            ("c", 2),
            ("d", 1),
            ("e", 1),
            ("f", 1),
            ("g", 9),
            ("h", 1),
        ]
        self.assertEqual(
            plan(items, 10, 3),
            [
                ("a", "b"),
                ("c", "d", "e"),
                ("f", "g"),
                ("h",),
            ],
        )

    def test_arrival_order_is_preserved_without_sorting(self):
        items = [("z", 3), ("a", 1), ("m", 2), ("b", 2)]
        self.assertEqual(
            plan(items, 4, 2),
            [("z", "a"), ("m", "b")],
        )

    def test_repeated_labels_and_identical_pairs_are_retained(self):
        items = [
            ("x", 2),
            ("x", 2),
            ("x", 1),
            ("x", 2),
            ("x", 2),
        ]
        self.assertEqual(
            plan(items, 4, 2),
            [("x", "x"), ("x", "x"), ("x",)],
        )


class PlanValidationTests(unittest.TestCase):
    def test_invalid_limits_are_rejected_even_for_empty_input(self):
        for bad_limit in INVALID_NUMERIC_VALUES:
            for empty in (False, True):
                items = [] if empty else [("a", 1)]
                with self.subTest(limit=bad_limit, empty=empty):
                    with self.assertRaises(ValueError):
                        plan(items, bad_limit, 2)

    def test_invalid_slots_are_rejected_even_for_empty_input(self):
        for bad_slots in INVALID_NUMERIC_VALUES:
            for empty in (False, True):
                items = [] if empty else [("a", 1)]
                with self.subTest(slots=bad_slots, empty=empty):
                    with self.assertRaises(ValueError):
                        plan(items, 10, bad_slots)

    def test_every_weight_is_validated(self):
        for bad_weight in INVALID_NUMERIC_VALUES:
            items = [("before", 1), ("bad", bad_weight), ("after", 1)]
            with self.subTest(weight=bad_weight):
                with self.assertRaises(ValueError):
                    plan(items, 10, 3)

    def test_items_above_the_weight_limit_are_rejected(self):
        cases = [
            [("heavy", 11)],
            [("ok", 10), ("heavy", 11)],
        ]
        for items in cases:
            with self.subTest(items=items):
                with self.assertRaises(ValueError):
                    plan(items, 10, 2)


class PlanInputPreservationTests(unittest.TestCase):
    def test_successful_call_leaves_input_unchanged(self):
        items = [("z", 3), ("a", 1), ("z", 2), ("b", 2)]
        original = items[:]

        result = plan(items, 5, 3)

        self.assertEqual(result, [("z", "a"), ("z", "b")])
        self.assertEqual(items, original)
        for current_pair, original_pair in zip(items, original):
            self.assertIs(current_pair, original_pair)

    def test_failed_call_leaves_input_unchanged(self):
        items = [("b", 2), ("a", 1), ("c", 4)]
        original = items[:]

        with self.assertRaises(ValueError):
            plan(items, 3, 2)

        self.assertEqual(items, original)
        for current_pair, original_pair in zip(items, original):
            self.assertIs(current_pair, original_pair)


if __name__ == "__main__":
    unittest.main()
```

---

## code-batch-fetch [kimi-k3.1-pro:cloud]

- model: `kimi-k3.1-pro:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:201.9s  total:203.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:✅
- Ollama: tag_digest=f9d7b437bb5a35bfa7eb046527b99b662a6bf826d5be107d144d0564610d7e3e, done_reason=stop, prompt_tokens=441, output_tokens=25092, provider_total_s=203.210542897
- code: 4/4 groups passed

```python
# batch.py
import asyncio


async def load_many(fetch, keys, limit=4):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    distinct_keys = []
    indices = {}
    order = []

    for key in keys:
        try:
            index = indices[key]
        except KeyError:
            index = len(distinct_keys)
            indices[key] = index
            distinct_keys.append(key)
        order.append(index)

    if not distinct_keys:
        return []

    results = [None] * len(distinct_keys)
    next_index = 0
    stopping = False

    async def fetch_with_retry(key):
        try:
            return await fetch(key)
        except TimeoutError:
            pass
        except Exception:
            return None

        try:
            return await fetch(key)
        except Exception:
            return None

    async def worker():
        nonlocal next_index
        while not stopping and next_index < len(distinct_keys):
            index = next_index
            next_index += 1
            results[index] = await fetch_with_retry(distinct_keys[index])

    workers = [
        asyncio.create_task(worker())
        for _ in range(min(limit, len(distinct_keys)))
    ]

    group = asyncio.gather(*workers)
    try:
        # Keep caller cancellation from bypassing the cleanup below.
        await asyncio.shield(group)
    except BaseException:
        stopping = True
        for task in workers:
            if not task.done():
                task.cancel()

        cleanup = asyncio.gather(*workers, return_exceptions=True)
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                # Even repeated cancellation must not abandon owned workers.
                pass
        cleanup.result()
        raise

    return [results[index] for index in order]
```

---

## code-profile-merge [kimi-k3.1-pro:cloud]

- model: `kimi-k3.1-pro:cloud`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:127.3s  total:128.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:✅  test_inheritance:❌  test_graph-errors:✅  test_deep-chain:✅
- Ollama: tag_digest=f9d7b437bb5a35bfa7eb046527b99b662a6bf826d5be107d144d0564610d7e3e, done_reason=stop, prompt_tokens=605, output_tokens=15786, provider_total_s=128.729997449
- code: 3/4 groups passed · inheritance: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError

```python
# layers.py
from copy import deepcopy


def _is_deletion(value):
    return (
        isinstance(value, dict)
        and len(value) == 1
        and value.get("$delete") is True
    )


def overlay(base, changes):
    out = deepcopy(base)

    for key, value in changes.items():
        if _is_deletion(value):
            out.pop(key, None)
        elif isinstance(value, dict):
            current = out.get(key)
            if not isinstance(current, dict):
                current = {}
            out[key] = overlay(current, value)
        else:
            out[key] = deepcopy(value)

    return out
```

```python
# profiles.py
from layers import overlay


def _parent_names(spec):
    extends = spec.get("extends")
    if extends is None:
        return ()
    if isinstance(extends, list):
        return extends
    return (extends,)


def resolve(profiles, name):
    if name not in profiles:
        raise KeyError(name)

    resolved = {}
    active = []
    active_positions = {}

    spec = profiles[name]
    stack = [[name, spec, _parent_names(spec), 0]]
    active.append(name)
    active_positions[name] = 0

    while stack:
        frame = stack[-1]
        node, spec, parents, next_parent = frame

        if next_parent < len(parents):
            parent = parents[next_parent]
            frame[3] += 1

            if parent in resolved:
                continue

            if parent in active_positions:
                start = active_positions[parent]
                raise ValueError(tuple(active[start:] + [parent]))

            if parent not in profiles:
                raise KeyError(parent)

            parent_spec = profiles[parent]
            stack.append(
                [parent, parent_spec, _parent_names(parent_spec), 0]
            )
            active_positions[parent] = len(active)
            active.append(parent)
            continue

        if parents:
            base = resolved[parents[0]]
            for parent in parents[1:]:
                base = overlay(base, resolved[parent])
        else:
            base = {}

        resolved[node] = overlay(base, spec.get("settings", {}))

        stack.pop()
        active.pop()
        del active_positions[node]

    return resolved[name]
```

---

## code-reservation-ledger [kimi-k3.1-pro:cloud]

- model: `kimi-k3.1-pro:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:143.7s  total:146.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:✅  test_rollback:✅  test_validation:✅
- Ollama: tag_digest=f9d7b437bb5a35bfa7eb046527b99b662a6bf826d5be107d144d0564610d7e3e, done_reason=stop, prompt_tokens=472, output_tokens=17010, provider_total_s=146.370426737
- code: 4/4 groups passed

```python
# inventory.py


class Ledger:
    def __init__(self, stock):
        if not isinstance(stock, dict):
            raise ValueError("stock must be a dict")

        free = dict(stock)
        for sku, count in free.items():
            if not isinstance(sku, str):
                raise ValueError("SKUs must be strings")
            if (
                isinstance(count, bool)
                or not isinstance(count, int)
                or count < 0
            ):
                raise ValueError("stock counts must be nonnegative integers")

        self._free = free
        self._holds = {}
        self._used_hold_ids = set()
        self._history = {}

    def available(self):
        return dict(self._free)

    @staticmethod
    def _validate_hold_items(items, free):
        if not items:
            raise ValueError("a hold requires nonempty items")

        for sku, quantity in items.items():
            if not isinstance(sku, str) or sku not in free:
                raise ValueError("hold items contain an unknown SKU")
            if (
                isinstance(quantity, bool)
                or not isinstance(quantity, int)
                or quantity <= 0
            ):
                raise ValueError("hold quantities must be positive integers")

    def apply(self, commands):
        # Work exclusively on copies so any failure leaves the ledger untouched.
        free = dict(self._free)
        holds = {
            hold_id: dict(held_items)
            for hold_id, held_items in self._holds.items()
        }
        used_hold_ids = set(self._used_hold_ids)
        history = {
            operation_id: (
                record[0],
                record[1],
                dict(record[2]),
            )
            for operation_id, record in self._history.items()
        }

        for command in commands:
            try:
                operation_id, action, hold_id, items = command
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid command") from exc

            if not isinstance(operation_id, str) or not operation_id:
                raise ValueError("operation_id must be a nonempty string")
            if not isinstance(hold_id, str) or not hold_id:
                raise ValueError("hold_id must be a nonempty string")
            if not isinstance(action, str) or action not in (
                "hold",
                "cancel",
                "ship",
            ):
                raise ValueError("unknown action")
            if not isinstance(items, dict):
                raise ValueError("items must be a dict")

            # Retain no reference to a caller-owned items dictionary.
            payload = dict(items)

            # Validate item contents before replay comparison. In particular,
            # True and 1.0 must not compare equal to a previously stored 1 and
            # thereby make an invalid replay a no-op.
            if action == "hold":
                self._validate_hold_items(payload, free)
            elif payload:
                raise ValueError("cancel and ship require empty items")

            previous = history.get(operation_id)
            if previous is not None:
                if (
                    previous[0] != action
                    or previous[1] != hold_id
                    or previous[2] != payload
                ):
                    raise ValueError("conflicting operation_id replay")
                continue

            if action == "hold":
                if hold_id in used_hold_ids:
                    raise ValueError("hold_id has already been used")

                for sku, quantity in payload.items():
                    if quantity > free[sku]:
                        raise ValueError("insufficient free stock")

                for sku, quantity in payload.items():
                    free[sku] -= quantity

                holds[hold_id] = dict(payload)
                used_hold_ids.add(hold_id)
            else:
                if hold_id not in holds:
                    raise ValueError("hold is not active")

                if action == "cancel":
                    for sku, quantity in holds[hold_id].items():
                        free[sku] += quantity

                # Shipping also closes the hold, but restores nothing.
                del holds[hold_id]

            history[operation_id] = (action, hold_id, dict(payload))

        snapshot = dict(free)
        self._free = free
        self._holds = holds
        self._used_hold_ids = used_hold_ids
        self._history = history
        return snapshot
```

---

## code-priority-timeline [kimi-k3.1-pro:cloud]

- model: `kimi-k3.1-pro:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:59.4s  total:60.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:✅  test_boundaries:✅  test_differential:✅  test_nested:✅
- Ollama: tag_digest=f9d7b437bb5a35bfa7eb046527b99b662a6bf826d5be107d144d0564610d7e3e, done_reason=stop, prompt_tokens=461, output_tokens=8386, provider_total_s=60.589244742
- code: 4/4 groups passed

```python
# revisions.py

_DELETE = (None, None, None)


def resolve(feed):
    histories = {}

    for job, revision, start, end, priority in feed:
        payload = (start, end, priority)
        revisions = histories.setdefault(job, {})

        if revision in revisions:
            if revisions[revision] != payload:
                raise ValueError(
                    f"conflicting payloads for job {job!r}, revision {revision}"
                )
        else:
            revisions[revision] = payload

    resolved = {}
    for job, revisions in histories.items():
        payload = revisions[max(revisions)]
        if payload != _DELETE:
            resolved[job] = payload

    return resolved
```

```python
# timeline.py

import heapq

from revisions import resolve


def assign(feed):
    intervals = resolve(feed)
    events = []

    for job, (start, end, priority) in intervals.items():
        events.append((start, True, job, priority))
        events.append((end, False, job, priority))

    events.sort(key=lambda event: event[0])

    active = set()
    heap = []
    result = []

    i = 0
    while i < len(events):
        time = events[i][0]
        j = i + 1
        while j < len(events) and events[j][0] == time:
            j += 1

        for k in range(i, j):
            _, is_start, job, _ = events[k]
            if not is_start:
                active.remove(job)

        for k in range(i, j):
            _, is_start, job, priority = events[k]
            if is_start:
                active.add(job)
                heapq.heappush(heap, (-priority, job))

        while heap and heap[0][1] not in active:
            heapq.heappop(heap)

        if heap and j < len(events):
            job = heap[0][1]
            end = events[j][0]

            if result and result[-1][1] == time and result[-1][2] == job:
                result[-1] = (result[-1][0], end, job)
            else:
                result.append((time, end, job))

        i = j

    return result
```

---

## code-chip-maze#2 [kimi-k3.1-pro:cloud]

- model: `kimi-k3.1-pro:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:82.1s  total:83.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:✅  test_ties-and-validation:✅  test_exhaustive-routes:✅  test_large-maps:✅
- Ollama: tag_digest=f9d7b437bb5a35bfa7eb046527b99b662a6bf826d5be107d144d0564610d7e3e, done_reason=stop, prompt_tokens=398, output_tokens=10277, provider_total_s=83.821355856
- code: 4/4 groups passed

```python
# escape.py
from collections import deque


_DIRECTIONS = (
    (1, 0, "D"),
    (0, -1, "L"),
    (0, 1, "R"),
    (-1, 0, "U"),
)


def escape(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("malformed map")
    if any(not isinstance(row, str) for row in rows):
        raise ValueError("malformed map")

    width = len(rows[0])
    if width == 0 or any(len(row) != width for row in rows):
        raise ValueError("malformed map")

    grid = "".join(rows)
    allowed = frozenset("SG#.abAB")
    if any(symbol not in allowed for symbol in grid):
        raise ValueError("malformed map")
    if grid.count("S") != 1 or grid.count("G") != 1:
        raise ValueError("malformed map")

    start = grid.index("S")
    goal = grid.index("G")
    height = len(rows)

    chip_indices = {}
    for position, symbol in enumerate(grid):
        if symbol == "a" or symbol == "b":
            chip_indices[position] = len(chip_indices)

    # A state contains the position, the set of collected chip cells, and
    # the numbers of carried a and b chips.
    initial = (start, 0, 0, 0)
    queue = deque([initial])
    parents = {initial: None}

    while queue:
        state = queue.popleft()
        position, collected, carried_a, carried_b = state

        if position == goal:
            moves = []
            cursor = state
            while parents[cursor] is not None:
                previous, move = parents[cursor]
                moves.append(move)
                cursor = previous
            return "".join(reversed(moves))

        row, column = divmod(position, width)

        for row_delta, column_delta, move in _DIRECTIONS:
            next_row = row + row_delta
            next_column = column + column_delta
            if not (
                0 <= next_row < height
                and 0 <= next_column < width
            ):
                continue

            next_position = next_row * width + next_column
            symbol = grid[next_position]
            if symbol == "#":
                continue

            next_collected = collected
            next_a = carried_a
            next_b = carried_b

            if symbol == "a" or symbol == "b":
                bit = 1 << chip_indices[next_position]
                if not (collected & bit):
                    next_collected |= bit
                    if symbol == "a":
                        next_a += 1
                    else:
                        next_b += 1
            elif symbol == "A":
                if next_a == 0:
                    continue
                next_a -= 1
            elif symbol == "B":
                if next_b == 0:
                    continue
                next_b -= 1

            next_state = (
                next_position,
                next_collected,
                next_a,
                next_b,
            )
            if next_state in parents:
                continue

            parents[next_state] = (state, move)
            queue.append(next_state)

    return None
```

---

## code-build-schedule#2 [kimi-k3.1-pro:cloud]

- model: `kimi-k3.1-pro:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:46.4s  total:48.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=f9d7b437bb5a35bfa7eb046527b99b662a6bf826d5be107d144d0564610d7e3e, done_reason=stop, prompt_tokens=433, output_tokens=6685, provider_total_s=48.713670372
- code: 4/4 groups passed

```python
# scheduler.py
import heapq
from collections import deque


def schedule(jobs, workers):
    if workers < 1:
        raise ValueError("workers must be at least 1")

    durations = {}
    prerequisites = {}
    indegree = {}
    dependents = {name: [] for name in jobs}

    for name, (duration, prereqs) in jobs.items():
        unique_prereqs = set(prereqs)
        durations[name] = duration
        prerequisites[name] = unique_prereqs
        indegree[name] = len(unique_prereqs)

    for name, prereqs in prerequisites.items():
        for prerequisite in prereqs:
            if prerequisite not in jobs:
                raise ValueError(
                    f"job {name!r} has missing prerequisite {prerequisite!r}"
                )
            dependents[prerequisite].append(name)

    # Produce a topological order iteratively, also checking every component
    # for cycles.
    queue = deque(name for name in jobs if indegree[name] == 0)
    topological_order = []

    while queue:
        name = queue.popleft()
        topological_order.append(name)
        for dependent in dependents[name]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                queue.append(dependent)

    if len(topological_order) != len(jobs):
        raise ValueError("job dependencies contain a cycle")

    # Every direct dependent follows this job in topological order, so all
    # required dependent priorities are available in reverse order.
    priorities = {}
    for name in reversed(topological_order):
        priorities[name] = durations[name] + max(
            (priorities[dependent] for dependent in dependents[name]),
            default=0,
        )

    remaining = {
        name: len(prereqs) for name, prereqs in prerequisites.items()
    }
    ready = [
        (-priorities[name], name)
        for name in jobs
        if remaining[name] == 0
    ]
    heapq.heapify(ready)

    # More workers than jobs cannot affect the schedule.
    free_workers = list(range(min(workers, len(jobs))))
    running = []  # (finish_tick, worker_id, job_name)
    records = []
    current_time = 0
    completed = 0
    job_count = len(jobs)

    while completed < job_count:
        while free_workers and ready:
            worker_id = heapq.heappop(free_workers)
            _, name = heapq.heappop(ready)
            start = current_time
            finish = start + durations[name]
            records.append((name, worker_id, start, finish))
            heapq.heappush(running, (finish, worker_id, name))

        # For a valid, unfinished acyclic graph, either work is running or
        # the assignment loop above has started ready work.
        if not running:
            raise RuntimeError("scheduler stalled")

        current_time = running[0][0]

        # Process every finish at this tick before assigning any worker.
        while running and running[0][0] == current_time:
            _, worker_id, finished_name = heapq.heappop(running)
            heapq.heappush(free_workers, worker_id)
            completed += 1

            for dependent in dependents[finished_name]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    heapq.heappush(
                        ready,
                        (-priorities[dependent], dependent),
                    )

    records.sort(key=lambda record: (record[2], record[1]))
    return records
```

---

## code-stream-log#2 [kimi-k3.1-pro:cloud]

- model: `kimi-k3.1-pro:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:141.4s  total:143.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_errors:✅  test_streaming:✅  test_integration:✅
- Ollama: tag_digest=f9d7b437bb5a35bfa7eb046527b99b662a6bf826d5be107d144d0564610d7e3e, done_reason=stop, prompt_tokens=467, output_tokens=14924, provider_total_s=143.52012648
- code: 4/4 groups passed

```python
# frames.py

def decode(chunks):
    state = "length"
    number = 0
    digits = 0
    remaining = 0
    payload = None

    for chunk in chunks:
        if not isinstance(chunk, bytes):
            raise ValueError("chunks must contain bytes")

        for byte in chunk:
            if state == "length":
                if 48 <= byte <= 57:
                    if digits == 1 and number == 0:
                        raise ValueError("leading zero in frame length")
                    number = number * 10 + (byte - 48)
                    if number > 65535:
                        raise ValueError("frame length exceeds 65535")
                    digits += 1
                elif byte == 58:
                    if digits == 0:
                        raise ValueError("missing frame length")
                    remaining = number
                    payload = bytearray()
                    state = "payload" if remaining else "comma"
                else:
                    raise ValueError("malformed frame length")

            elif state == "payload":
                payload.append(byte)
                remaining -= 1
                if remaining == 0:
                    state = "comma"

            else:
                if byte != 44:
                    raise ValueError("missing frame terminator")

                result = bytes(payload)
                payload = None
                state = "length"
                number = 0
                digits = 0
                remaining = 0
                yield result
                result = None

    if state != "length" or digits != 0:
        raise ValueError("incomplete frame")
```

```python
# logbook.py

import json

import frames


def _object_without_duplicates(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def _reject_json_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def totals(chunks):
    sensor_totals = {}

    for payload in frames.decode(chunks):
        try:
            record = json.loads(
                payload.decode("utf-8"),
                object_pairs_hook=_object_without_duplicates,
                parse_constant=_reject_json_constant,
            )
        except (ValueError, RecursionError) as exc:
            raise ValueError("invalid JSON record") from exc

        if not isinstance(record, dict) or set(record) != {"sensor", "delta"}:
            raise ValueError("record must contain exactly sensor and delta")

        sensor = record["sensor"]
        delta = record["delta"]

        if not isinstance(sensor, str) or not sensor:
            raise ValueError("sensor must be a nonempty string")
        if type(delta) is not int:
            raise ValueError("delta must be an integer")

        sensor_totals[sensor] = sensor_totals.get(sensor, 0) + delta

    return sensor_totals
```

---

## code-regression-tests#2 [kimi-k3.1-pro:cloud]

- model: `kimi-k3.1-pro:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:97.3s  total:101.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:✅  test_capacity:✅  test_order:✅  test_contracts:✅
- Ollama: tag_digest=f9d7b437bb5a35bfa7eb046527b99b662a6bf826d5be107d144d0564610d7e3e, done_reason=stop, prompt_tokens=417, output_tokens=12947, provider_total_s=101.372815743
- code: 4/4 groups passed

```python
# test_shipments.py
import copy
import unittest

from shipments import plan


class ShipmentsPlanTests(unittest.TestCase):
    INVALID_NUMERIC_VALUES = (
        0,
        -1,
        True,
        False,
        1.0,
        2.5,
        "1",
        None,
        1 + 0j,
    )

    def assertPlan(self, items, limit, slots, expected):
        before = copy.deepcopy(items)
        actual = plan(items, limit, slots)

        self.assertEqual(items, before, "plan mutated its items argument")
        self.assertIsInstance(actual, list)
        self.assertEqual(actual, expected)
        for batch in actual:
            self.assertIsInstance(batch, tuple)
            self.assertTrue(batch, "plan returned an empty batch")

    def assertValueError(self, items, limit, slots):
        before = copy.deepcopy(items)
        with self.assertRaises(ValueError):
            plan(items, limit, slots)
        self.assertEqual(items, before, "plan mutated items before raising")

    def test_empty_input_and_minimal_valid_boundaries(self):
        self.assertPlan([], 1, 1, [])
        self.assertPlan([], 17, 4, [])
        self.assertPlan([("only", 1)], 1, 1, [("only",)])

    def test_weight_boundaries_and_batch_closure(self):
        items = [
            ("a", 2),
            ("b", 3),
            ("c", 5),
            ("d", 1),
            ("e", 4),
        ]
        self.assertPlan(
            items,
            limit=5,
            slots=5,
            expected=[("a", "b"), ("c",), ("d", "e")],
        )

        large = 10**40
        self.assertPlan(
            [("a", large), ("b", 1), ("c", large - 1)],
            limit=large,
            slots=2,
            expected=[("a",), ("b", "c")],
        )

    def test_slot_boundaries(self):
        items = [
            ("a", 1),
            ("b", 1),
            ("c", 1),
            ("d", 1),
            ("e", 1),
        ]
        self.assertPlan(
            items,
            limit=100,
            slots=5,
            expected=[("a", "b", "c", "d", "e")],
        )
        self.assertPlan(
            items,
            limit=100,
            slots=2,
            expected=[("a", "b"), ("c", "d"), ("e",)],
        )
        self.assertPlan(
            items,
            limit=100,
            slots=1,
            expected=[("a",), ("b",), ("c",), ("d",), ("e",)],
        )

    def test_interacting_weight_and_slot_constraints(self):
        items = [
            ("a", 4),
            ("b", 3),
            ("c", 2),
            ("d", 1),
            ("e", 4),
            ("f", 1),
            ("g", 5),
            ("h", 1),
        ]
        self.assertPlan(
            items,
            limit=6,
            slots=2,
            expected=[
                ("a",),
                ("b", "c"),
                ("d", "e"),
                ("f", "g"),
                ("h",),
            ],
        )

    def test_arrival_order_and_repeated_items(self):
        self.assertPlan(
            [("b", 1), ("a", 1), ("b", 1)],
            limit=3,
            slots=3,
            expected=[("b", "a", "b")],
        )

        items = [
            ("z", 3),
            ("a", 2),
            ("z", 3),
            ("a", 2),
            ("z", 1),
            ("z", 1),
        ]
        self.assertPlan(
            items,
            limit=5,
            slots=3,
            expected=[("z", "a"), ("z", "a"), ("z", "z")],
        )

    def test_input_is_unchanged_on_success_and_failure(self):
        items = [("b", 2), ("a", 3), ("b", 2)]
        before = copy.deepcopy(items)
        result = plan(items, 5, 2)
        self.assertEqual(result, [("b", "a"), ("b",)])
        self.assertEqual(items, before)
        self.assertEqual(
            [id(pair) for pair in items],
            [id(pair) for pair in before] if items is before else [id(pair) for pair in items],
        )

        invalid_items = [("a", 2), ("bad", 0)]
        invalid_before = copy.deepcopy(invalid_items)
        with self.assertRaises(ValueError):
            plan(invalid_items, 5, 2)
        self.assertEqual(invalid_items, invalid_before)

    def test_invalid_limit_and_slots_are_rejected_even_when_empty(self):
        for value in self.INVALID_NUMERIC_VALUES:
            with self.subTest(parameter="limit", value=value):
                self.assertValueError([], value, 1)
            with self.subTest(parameter="slots", value=value):
                self.assertValueError([], 1, value)

        self.assertValueError([("a", 1)], 0, 1)
        self.assertValueError([("a", 1)], 1, 0)
        self.assertValueError([("a", 1)], True, 1)
        self.assertValueError([("a", 1)], 1, True)

    def test_invalid_weights_are_rejected_at_any_position(self):
        for value in self.INVALID_NUMERIC_VALUES:
            with self.subTest(weight=value, position="first"):
                self.assertValueError([("bad", value)], 5, 2)
            with self.subTest(weight=value, position="later"):
                self.assertValueError(
                    [("good", 1), ("bad", value)],
                    5,
                    2,
                )

    def test_overweight_items_are_rejected_at_any_position(self):
        cases = [
            [("heavy", 6)],
            [("ok", 1), ("heavy", 6)],
            [("ok", 5), ("also_ok", 5), ("heavy", 6)],
        ]
        for index, items in enumerate(cases):
            with self.subTest(case=index):
                self.assertValueError(items, 5, 1)


if __name__ == "__main__":
    unittest.main()
```

---

## code-batch-fetch#2 [kimi-k3.1-pro:cloud]

- model: `kimi-k3.1-pro:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:96.1s  total:97.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:✅
- Ollama: tag_digest=f9d7b437bb5a35bfa7eb046527b99b662a6bf826d5be107d144d0564610d7e3e, done_reason=stop, prompt_tokens=441, output_tokens=10001, provider_total_s=97.15084979
- code: 4/4 groups passed

```python
# batch.py
import asyncio


async def load_many(fetch, keys, limit=4):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    key_indexes = {}
    unique_keys = []
    input_order = []

    for key in keys:
        if key not in key_indexes:
            key_indexes[key] = len(unique_keys)
            unique_keys.append(key)
        input_order.append(key_indexes[key])

    if not unique_keys:
        return []

    results = [None] * len(unique_keys)
    next_index = 0

    async def fetch_one(key):
        try:
            return await fetch(key)
        except TimeoutError:
            try:
                return await fetch(key)
            except asyncio.CancelledError:
                raise
            except Exception:
                return None
        except asyncio.CancelledError:
            raise
        except Exception:
            return None

    async def worker():
        nonlocal next_index

        while next_index < len(unique_keys):
            index = next_index
            next_index += 1
            results[index] = await fetch_one(unique_keys[index])

    workers = [
        asyncio.create_task(worker())
        for _ in range(min(limit, len(unique_keys)))
    ]

    try:
        await asyncio.gather(*workers)
    except BaseException:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        raise

    return [results[index] for index in input_order]
```

---

## code-profile-merge#2 [kimi-k3.1-pro:cloud]

- model: `kimi-k3.1-pro:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:111.5s  total:112.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:✅  test_inheritance:✅  test_graph-errors:✅  test_deep-chain:✅
- Ollama: tag_digest=f9d7b437bb5a35bfa7eb046527b99b662a6bf826d5be107d144d0564610d7e3e, done_reason=stop, prompt_tokens=605, output_tokens=12342, provider_total_s=112.366080727
- code: 4/4 groups passed

```python
# layers.py
from copy import deepcopy


def _is_deletion(value):
    return (
        isinstance(value, dict)
        and len(value) == 1
        and "$delete" in value
        and value["$delete"] is True
    )


def overlay(base, changes):
    out = deepcopy(base)

    for key, value in changes.items():
        if _is_deletion(value):
            out.pop(key, None)
        elif isinstance(value, dict):
            existing = out.get(key)
            if not isinstance(existing, dict):
                existing = {}
            out[key] = overlay(existing, value)
        else:
            out[key] = deepcopy(value)

    return out
```

```python
# profiles.py
from layers import overlay


def resolve(profiles, name):
    merged = {}
    completed = set()
    active = {}
    path = []
    stack = [(name, False)]

    while stack:
        current, exiting = stack.pop()

        if exiting:
            settings = profiles[current].get("settings", {})
            merged = overlay(merged, settings)
            completed.add(current)
            del active[current]
            path.pop()
            continue

        if current in completed:
            continue

        if current in active:
            start = active[current]
            cycle_path = tuple(path[start:] + [current])
            raise ValueError(cycle_path)

        if current not in profiles:
            raise KeyError(current)

        extends = profiles[current].get("extends")
        if extends is None:
            parents = ()
        elif isinstance(extends, str):
            parents = (extends,)
        else:
            parents = extends

        active[current] = len(path)
        path.append(current)
        stack.append((current, True))

        for parent in reversed(parents):
            stack.append((parent, False))

    return merged
```

---

## code-reservation-ledger#2 [kimi-k3.1-pro:cloud]

- model: `kimi-k3.1-pro:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:106.8s  total:109.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:✅  test_rollback:✅  test_validation:✅
- Ollama: tag_digest=f9d7b437bb5a35bfa7eb046527b99b662a6bf826d5be107d144d0564610d7e3e, done_reason=stop, prompt_tokens=472, output_tokens=12338, provider_total_s=109.258647067
- code: 4/4 groups passed

```python
# inventory.py

class Ledger:
    def __init__(self, stock):
        self._free = dict(stock)
        self._skus = frozenset(self._free)
        self._active_holds = {}
        self._used_hold_ids = set()
        self._history = {}

    def available(self):
        return dict(self._free)

    def _validated_items(self, action, items):
        if not isinstance(items, dict):
            raise ValueError("items must be a dict")

        copied = dict(items)

        if action == "hold":
            if not copied:
                raise ValueError("a hold requires nonempty items")
            for sku, quantity in copied.items():
                if not isinstance(sku, str) or sku not in self._skus:
                    raise ValueError("unknown SKU")
                if (
                    isinstance(quantity, bool)
                    or not isinstance(quantity, int)
                    or quantity <= 0
                ):
                    raise ValueError("hold quantities must be positive integers")
        elif copied:
            raise ValueError("cancel and ship require empty items")

        return copied

    def apply(self, commands):
        free = dict(self._free)
        active_holds = {
            hold_id: dict(units)
            for hold_id, units in self._active_holds.items()
        }
        used_hold_ids = set(self._used_hold_ids)
        history = dict(self._history)

        for command in commands:
            try:
                operation_id, action, hold_id, items = command
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid command") from exc

            if not isinstance(operation_id, str) or not operation_id:
                raise ValueError("operation_id must be a nonempty string")
            if not isinstance(hold_id, str) or not hold_id:
                raise ValueError("hold_id must be a nonempty string")
            if not isinstance(action, str) or action not in {
                "hold",
                "cancel",
                "ship",
            }:
                raise ValueError("unknown action")

            # Validate and copy before replay handling so malformed items cannot
            # become no-ops merely because their operation_id was used before.
            copied_items = self._validated_items(action, items)
            payload = (action, hold_id, copied_items)

            if operation_id in history:
                if history[operation_id] == payload:
                    continue
                raise ValueError("operation_id payload conflict")

            if action == "hold":
                if hold_id in used_hold_ids:
                    raise ValueError("hold_id has already been used")

                for sku, quantity in copied_items.items():
                    if quantity > free[sku]:
                        raise ValueError("insufficient free stock")

                for sku, quantity in copied_items.items():
                    free[sku] -= quantity

                active_holds[hold_id] = copied_items
                used_hold_ids.add(hold_id)
            else:
                if hold_id not in active_holds:
                    raise ValueError("hold is not active")

                held_units = active_holds.pop(hold_id)
                if action == "cancel":
                    for sku, quantity in held_units.items():
                        free[sku] += quantity

            history[operation_id] = (
                action,
                hold_id,
                dict(copied_items),
            )

        snapshot = dict(free)
        self._free = free
        self._active_holds = active_holds
        self._used_hold_ids = used_hold_ids
        self._history = history
        return snapshot
```

---

## code-priority-timeline#2 [kimi-k3.1-pro:cloud]

- model: `kimi-k3.1-pro:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:41.4s  total:44.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:✅  test_boundaries:✅  test_differential:✅  test_nested:✅
- Ollama: tag_digest=f9d7b437bb5a35bfa7eb046527b99b662a6bf826d5be107d144d0564610d7e3e, done_reason=stop, prompt_tokens=461, output_tokens=5371, provider_total_s=44.425895415
- code: 4/4 groups passed

```python
# revisions.py
"""Resolve job revisions and detect conflicting events."""


def resolve(feed):
    """Return the latest non-deleted payload for each job."""
    seen = {}
    latest = {}
    missing = object()

    for job, revision, start, end, priority in feed:
        key = (job, revision)
        payload = (start, end, priority)
        previous = seen.get(key, missing)

        if previous is missing:
            seen[key] = payload
        elif previous != payload:
            raise ValueError(
                f"conflicting payloads for job {job!r}, revision {revision}"
            )

        if job not in latest or revision > latest[job]:
            latest[job] = revision

    resolved = {}
    for (job, revision), payload in seen.items():
        if revision == latest[job] and payload[0] is not None:
            resolved[job] = payload

    return resolved
```

```python
# timeline.py
"""Sweep resolved job intervals to produce a priority timeline."""

from heapq import heappop, heappush

from revisions import resolve


def assign(feed):
    """Return maximal occupied spans labeled with their winning job."""
    schedule = resolve(feed)
    events = []

    for job, (start, end, _priority) in schedule.items():
        events.append((start, 1, job))
        events.append((end, 0, job))

    events.sort()

    active = set()
    heap = []
    result = []
    index = 0

    while index < len(events):
        time = events[index][0]
        next_index = index

        # Endings sort before beginnings, but the winner is selected only after
        # every event at this coordinate has been applied.
        while next_index < len(events) and events[next_index][0] == time:
            _, kind, job = events[next_index]

            if kind == 0:
                active.remove(job)
            else:
                active.add(job)
                priority = schedule[job][2]
                heappush(heap, (-priority, job))

            next_index += 1

        if next_index < len(events):
            next_time = events[next_index][0]

            # Discard lazy-deleted entries until the best active job is on top.
            while heap and heap[0][1] not in active:
                heappop(heap)

            if heap:
                winner = heap[0][1]

                if (
                    result
                    and result[-1][1] == time
                    and result[-1][2] == winner
                ):
                    result[-1] = (result[-1][0], next_time, winner)
                else:
                    result.append((time, next_time, winner))

        index = next_index

    return result
```

---

## code-chip-maze [nemotron-3.5-super:cloud]

- model: `nemotron-3.5-super:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:112.1s  total:115.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:✅  test_ties-and-validation:✅  test_exhaustive-routes:✅  test_large-maps:✅
- Ollama: tag_digest=fa8199a1ecf9c22adb289822c52f8f8b7c3820a1ad23b581c53278997dd801be, done_reason=stop, prompt_tokens=283, output_tokens=24253, provider_total_s=115.030653232
- code: 4/4 groups passed

# escape.py
def escape(rows):
    """Shortest route through a chip factory.

    rows: nonempty rectangular list of strings over SG#.abAB with exactly
    one S and one G. Returns the shortest move string from S to G, ties
    broken lexicographically with D < L < R < U, or None if unreachable.
    Raises ValueError for a malformed map. The input is left untouched.
    """
    if rows is None or len(rows) == 0:
        raise ValueError("malformed map: empty")

    height = len(rows)
    width = None
    for row in rows:
        if not isinstance(row, str):
            raise ValueError("malformed map: rows must be strings")
        if width is None:
            width = len(row)
            if width == 0:
                raise ValueError("malformed map: width must be positive")
        elif len(row) != width:
            raise ValueError("malformed map: not a rectangle")

    allowed = set("SG#.abAB")
    start = None
    goal = None
    chip_cells = []
    n_start = 0
    n_goal = 0
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch not in allowed:
                raise ValueError("malformed map: invalid symbol %r" % (ch,))
            if ch == 'S':
                n_start += 1
                start = (r, c)
            elif ch == 'G':
                n_goal += 1
                goal = (r, c)
            elif ch in ('a', 'b'):
                chip_cells.append((r, c, ch))

    if n_start != 1 or n_goal != 1:
        raise ValueError("malformed map: need exactly one S and one G")

    # Index each chip cell so we can record exactly which ones have been
    # collected (a collected chip cell becomes floor forever).
    chip_index = {}
    for idx, (r, c, t) in enumerate(chip_cells):
        chip_index[(r, c)] = (idx, t)

    grid = rows
    sr, sc = start
    gr, gc = goal

    # Moves in lexicographic order: D < L < R < U.
    moves = (("D", 1, 0), ("L", 0, -1), ("R", 0, 1), ("U", -1, 0))

    # State = (row, col, collected_mask, held_a, held_b).
    # bit i of collected_mask == 1  => chip cell i already picked up.
    start_state = (sr, sc, 0, 0, 0)
    visited = {start_state}
    frontier = [(start_state, "")]

    while frontier:
        next_level = {}
        for (r, c, mask, held_a, held_b), path in frontier:
            for mv, dr, dc in moves:
                nr = r + dr
                nc = c + dc
                if nr < 0 or nr >= height or nc < 0 or nc >= width:
                    continue
                ch = grid[nr][nc]
                if ch == '#':
                    continue

                new_mask = mask
                new_held_a = held_a
                new_held_b = held_b

                if ch == 'a' or ch == 'b':
                    idx, t = chip_index[(nr, nc)]
                    bit = 1 << idx
                    if not (mask & bit):
                        new_mask = mask | bit
                        if t == 'a':
                            new_held_a = held_a + 1
                        else:
                            new_held_b = held_b + 1
                elif ch == 'A':
                    if held_a == 0:
                        continue
                    new_held_a = held_a - 1
                elif ch == 'B':
                    if held_b == 0:
                        continue
                    new_held_b = held_b - 1
                # '.', 'S', 'G' are floor; nothing changes.

                new_state = (nr, nc, new_mask, new_held_a, new_held_b)
                if new_state in visited or new_state in next_level:
                    continue
                new_path = path + mv
                if nr == gr and nc == gc:
                    return new_path
                next_level[new_state] = new_path

        visited.update(next_level.keys())
        frontier = list(next_level.items())

    return None

---

## code-build-schedule [nemotron-3.5-super:cloud]

- model: `nemotron-3.5-super:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:31.2s  total:33.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=fa8199a1ecf9c22adb289822c52f8f8b7c3820a1ad23b581c53278997dd801be, done_reason=stop, prompt_tokens=321, output_tokens=10930, provider_total_s=33.032080912
- code: 4/4 groups passed

# scheduler.py

import heapq
from collections import deque


def schedule(jobs, workers):
    if workers < 1:
        raise ValueError("workers must be at least 1")

    if not jobs:
        return []

    job_names = set(jobs.keys())

    # Build reverse dependency graph and validate prerequisites.
    # Repeated prerequisite names are collapsed by using a set.
    dependents = {name: [] for name in jobs}
    unique_prereqs = {}
    for name, (duration, prereqs) in jobs.items():
        ups = set(prereqs)
        unique_prereqs[name] = ups
        for p in ups:
            if p not in job_names:
                raise ValueError(f"missing dependency: {p!r}")
            dependents[p].append(name)

    # Topological sort (Kahn) to detect cycles and obtain a valid order.
    in_degree = {name: len(unique_prereqs[name]) for name in jobs}
    ready_queue = deque(name for name in jobs if in_degree[name] == 0)
    topo_order = []
    while ready_queue:
        node = ready_queue.popleft()
        topo_order.append(node)
        for dependent in dependents[node]:
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:
                ready_queue.append(dependent)

    if len(topo_order) != len(jobs):
        raise ValueError("cycle detected in job dependencies")

    # Static priority: own duration + max priority of direct dependents (0 if none).
    # Process in reverse topological order so dependents are computed first.
    priority = {}
    for name in reversed(topo_order):
        duration = jobs[name][0]
        if dependents[name]:
            priority[name] = duration + max(priority[dep] for dep in dependents[name])
        else:
            priority[name] = duration

    # Event-driven simulation.
    remaining = {name: len(unique_prereqs[name]) for name in jobs}
    ready_heap = []
    for name in jobs:
        if remaining[name] == 0:
            # Heap ordered by (-priority, name): highest priority first,
            # ties broken by lexicographically smallest job name.
            heapq.heappush(ready_heap, (-priority[name], name))

    worker_free = [True] * workers
    events = []  # (finish_tick, job_name, worker_id)
    results = []

    time = 0
    while ready_heap or events:
        # 1. Process ALL finishes at the current time.
        while events and events[0][0] == time:
            _, finished_job, worker_id = heapq.heappop(events)
            worker_free[worker_id] = True
            for dependent in dependents[finished_job]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    heapq.heappush(ready_heap, (-priority[dependent], dependent))

        # 2. Fill free workers in increasing worker ID order.
        for worker_id in range(workers):
            if not worker_free[worker_id]:
                continue
            if not ready_heap:
                break
            _, job_name = heapq.heappop(ready_heap)
            duration = jobs[job_name][0]
            start_tick = time
            finish_tick = time + duration
            worker_free[worker_id] = False
            heapq.heappush(events, (finish_tick, job_name, worker_id))
            results.append((job_name, worker_id, start_tick, finish_tick))

        # 3. Advance to the next completion time.
        if events:
            time = events[0][0]
        else:
            break

    results.sort(key=lambda item: (item[2], item[1]))
    return results

---

## code-stream-log [nemotron-3.5-super:cloud]

- model: `nemotron-3.5-super:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:58.2s  total:59.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_errors:✅  test_streaming:✅  test_integration:✅
- Ollama: tag_digest=fa8199a1ecf9c22adb289822c52f8f8b7c3820a1ad23b581c53278997dd801be, done_reason=stop, prompt_tokens=353, output_tokens=25249, provider_total_s=59.210655686
- code: 4/4 groups passed · split by filename comments

# frames.py
def decode(chunks):
    """Yield payload bytes from a stream of length-prefixed frames.

    Each frame is: <ASCII decimal count>:<payload>,
    where count is 0..65535 with no leading zeros except for 0 itself.
    """
    it = iter(chunks)
    buf = bytearray()
    pos = 0

    mode = 'len'
    length = 0
    length_digits = bytearray()
    payload = b''

    def refill(need=1):
        nonlocal pos, buf
        if pos > 0:
            del buf[:pos]
            pos = 0
        while len(buf) < need:
            try:
                chunk = next(it)
            except StopIteration:
                return False
            if chunk:
                buf.extend(chunk)
        return True

    while True:
        if mode == 'len':
            i = pos
            while i < len(buf) and 48 <= buf[i] <= 57:
                i += 1
            if i > pos:
                length_digits.extend(buf[pos:i])
                pos = i
                # Reject impossible prefixes as soon as they are known.
                if (len(length_digits) > 1 and length_digits[0] == 48
                        or len(length_digits) > 5
                        or (len(length_digits) == 5
                            and length_digits > b'65535')):
                    raise ValueError("invalid length prefix")

            if pos < len(buf):
                if buf[pos] == 58:  # ':'
                    if not length_digits:
                        raise ValueError("missing length prefix")
                    pos += 1
                    length = 0
                    for b in length_digits:
                        length = length * 10 + (b - 48)
                    length_digits.clear()
                    mode = 'payload'
                    continue
                else:
                    raise ValueError("expected ':' after length prefix")
            else:
                if not refill(1):
                    if length_digits:
                        raise ValueError("incomplete length prefix")
                    return

        elif mode == 'payload':
            if len(buf) - pos >= length:
                payload = bytes(buf[pos:pos + length])
                pos += length
                mode = 'comma'
                continue
            if not refill(length):
                raise ValueError("incomplete payload")

        elif mode == 'comma':
            if pos < len(buf):
                if buf[pos] == 44:  # ','
                    pos += 1
                    yield payload
                    mode = 'len'
                    continue
                else:
                    raise ValueError("expected ',' after payload")
            if not refill(1):
                raise ValueError("incomplete input: missing ','")

# logbook.py
import json

from frames import decode


def _object_no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def totals(chunks):
    """Return sensor -> sum of deltas from a stream of JSON records."""
    result = {}
    for payload in decode(chunks):
        try:
            text = payload.decode('utf-8')
        except UnicodeDecodeError as exc:
            raise ValueError("payload is not valid UTF-8") from exc

        try:
            obj = json.loads(text, object_pairs_hook=_object_no_duplicates)
        except json.JSONDecodeError as exc:
            raise ValueError("payload is not valid JSON") from exc

        if not isinstance(obj, dict):
            raise ValueError("payload is not a JSON object")
        if set(obj) != {'sensor', 'delta'}:
            raise ValueError("payload must have exactly 'sensor' and 'delta'")

        sensor = obj['sensor']
        delta = obj['delta']

        if not isinstance(sensor, str) or sensor == '':
            raise ValueError("'sensor' must be a nonempty string")
        if isinstance(delta, bool) or not isinstance(delta, int):
            raise ValueError("'delta' must be an integer")

        result[sensor] = result.get(sensor, 0) + delta

    return result

---

## code-regression-tests [nemotron-3.5-super:cloud]

- model: `nemotron-3.5-super:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:15.2s  total:17.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:✅  test_capacity:✅  test_order:✅  test_contracts:✅
- Ollama: tag_digest=fa8199a1ecf9c22adb289822c52f8f8b7c3820a1ad23b581c53278997dd801be, done_reason=stop, prompt_tokens=303, output_tokens=10713, provider_total_s=17.059885116
- code: 4/4 groups passed

```python
# test_shipments.py

import unittest

from shipments import plan


class TestPlan(unittest.TestCase):
    def test_empty_input_returns_empty_list(self):
        self.assertEqual(plan([], 10, 3), [])

    def test_empty_input_validates_limit(self):
        for limit in (0, -1, True, False, 1.5, "10", None):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    plan([], limit, 1)

    def test_empty_input_validates_slots(self):
        for slots in (0, -1, True, False, 1.5, "3", None):
            with self.subTest(slots=slots):
                with self.assertRaises(ValueError):
                    plan([], 10, slots)

    def test_invalid_weights_raise_value_error(self):
        cases = [
            ([("a", 0)], 10, 1),
            ([("a", -1)], 10, 1),
            ([("a", True)], 10, 1),
            ([("a", False)], 10, 1),
            ([("a", 1.5)], 10, 1),
            ([("a", "2")], 10, 1),
            ([("a", None)], 10, 1),
            ([("a", 11)], 10, 1),
        ]
        for items, limit, slots in cases:
            with self.subTest(items=items, limit=limit, slots=slots):
                with self.assertRaises(ValueError):
                    plan(items, limit, slots)

    def test_invalid_limit_raises_value_error(self):
        for limit in (0, -1, True, False, 1.5, "10", None):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    plan([("a", 1)], limit, 1)

    def test_invalid_slots_raises_value_error(self):
        for slots in (0, -1, True, False, 1.5, "3", None):
            with self.subTest(slots=slots):
                with self.assertRaises(ValueError):
                    plan([("a", 1)], 10, slots)

    def test_single_item_equals_limit(self):
        self.assertEqual(plan([("a", 10)], 10, 5), [("a",)])

    def test_single_item_single_batch(self):
        self.assertEqual(plan([("sole", 7)], 10, 5), [("sole",)])

    def test_all_items_fit_one_batch_preserves_order(self):
        items = [("first", 1), ("second", 2), ("third", 3)]
        self.assertEqual(plan(items, 100, 100), [("first", "second", "third")])

    def test_weight_limit_exact_still_fits(self):
        self.assertEqual(plan([("a", 5), ("b", 5)], 10, 10), [("a", "b")])

    def test_weight_limit_exceeds_starts_new_batch(self):
        self.assertEqual(plan([("a", 6), ("b", 5)], 10, 10), [("a",), ("b",)])

    def test_slot_limit_exact_still_fits(self):
        self.assertEqual(plan([("a", 1), ("b", 1)], 100, 2), [("a", "b")])

    def test_slot_limit_exceeds_starts_new_batch(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1)], 100, 2),
            [("a", "b"), ("c",)],
        )

    def test_weight_limit_triggers_before_slot_limit(self):
        self.assertEqual(
            plan([("a", 6), ("b", 6), ("c", 6)], 10, 5),
            [("a",), ("b",), ("c",)],
        )

    def test_slot_limit_triggers_before_weight_limit(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1)], 100, 2),
            [("a", "b"), ("c",)],
        )

    def test_interacting_constraints(self):
        self.assertEqual(
            plan([("a", 5), ("b", 5), ("c", 1), ("d", 1)], 10, 2),
            [("a", "b"), ("c", "d")],
        )

    def test_duplicate_labels_are_distinct_items(self):
        self.assertEqual(
            plan([("a", 1), ("a", 1), ("a", 1)], 10, 2),
            [("a", "a"), ("a",)],
        )

    def test_duplicate_pairs_are_allowed(self):
        self.assertEqual(
            plan([("a", 1), ("a", 1)], 10, 10),
            [("a", "a")],
        )

    def test_slots_one_means_one_item_per_batch(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1)], 100, 1),
            [("a",), ("b",), ("c",)],
        )

    def test_limit_one_means_one_weight_per_batch(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1)], 1, 100),
            [("a",), ("b",), ("c",)],
        )

    def test_weight_equal_to_limit_forces_next_item_into_new_batch(self):
        self.assertEqual(
            plan([("a", 5), ("b", 1)], 5, 10),
            [("a",), ("b",)],
        )

    def test_return_is_list_of_nonempty_tuples(self):
        result = plan([("a", 1), ("b", 2), ("c", 3)], 10, 10)
        self.assertIsInstance(result, list)
        self.assertTrue(all(isinstance(batch, tuple) for batch in result))
        self.assertTrue(all(len(batch) > 0 for batch in result))
        self.assertTrue(
            all(isinstance(label, str) for batch in result for label in batch)
        )

    def test_input_list_is_not_mutated(self):
        items = [("a", 3), ("b", 4), ("c", 5)]
        snapshot = list(items)
        plan(items, 10, 2)
        self.assertEqual(items, snapshot)

    def test_input_pairs_are_not_mutated(self):
        items = [("a", 3), ("b", 4)]
        snapshot = list(items)
        plan(items, 10, 1)
        self.assertEqual(items, snapshot)


if __name__ == "__main__":
    unittest.main()
```

---

## code-batch-fetch [nemotron-3.5-super:cloud]

- model: `nemotron-3.5-super:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:9.6s  total:10.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:✅
- Ollama: tag_digest=fa8199a1ecf9c22adb289822c52f8f8b7c3820a1ad23b581c53278997dd801be, done_reason=stop, prompt_tokens=328, output_tokens=5604, provider_total_s=9.901149921
- code: 4/4 groups passed

# batch.py
import asyncio

async def load_many(fetch, keys, limit=4):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")
    keys_list = list(keys)
    positions_by_key = {}
    for index, key in enumerate(keys_list):
        positions_by_key.setdefault(key, []).append(index)
    distinct_keys = list(positions_by_key)
    semaphore = asyncio.Semaphore(limit)

    async def fetch_one(key):
        async with semaphore:
            try:
                return await fetch(key)
            except TimeoutError:
                try:
                    return await fetch(key)
                except Exception:
                    return None
            except Exception:
                return None

    tasks = {key: asyncio.create_task(fetch_one(key)) for key in distinct_keys}
    try:
        values = await asyncio.gather(*tasks.values(), return_exceptions=False)
    except BaseException:
        for task in tasks.values():
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
        raise

    result_by_key = dict(zip(distinct_keys, values))
    return [result_by_key[key] for key in keys_list]

---

## code-profile-merge [nemotron-3.5-super:cloud]

- model: `nemotron-3.5-super:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:23.2s  total:23.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:✅  test_inheritance:✅  test_graph-errors:✅  test_deep-chain:✅
- Ollama: tag_digest=fa8199a1ecf9c22adb289822c52f8f8b7c3820a1ad23b581c53278997dd801be, done_reason=stop, prompt_tokens=497, output_tokens=14818, provider_total_s=23.829917556
- code: 4/4 groups passed · split by filename comments

# layers.py

def _json_copy(value):
    if isinstance(value, dict):
        return {key: _json_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_copy(item) for item in value]
    return value


def _is_delete_marker(value):
    return (
        isinstance(value, dict)
        and len(value) == 1
        and "$delete" in value
        and value["$delete"] is True
    )


def overlay(base, changes):
    out = {}
    for key, value in base.items():
        out[key] = _json_copy(value)

    for key, value in changes.items():
        if _is_delete_marker(value):
            out.pop(key, None)
        elif isinstance(value, dict):
            base_value = out.get(key)
            if isinstance(base_value, dict):
                out[key] = overlay(base_value, value)
            else:
                out[key] = overlay({}, value)
        else:
            out[key] = _json_copy(value)

    return out

# profiles.py
from layers import overlay


def resolve(profiles, name):
    if name not in profiles:
        raise KeyError(name)

    state = {}
    order = []
    active_path = []

    stack = [(name, 0)]
    state[name] = 1
    active_path.append(name)

    while stack:
        current, idx = stack[-1]
        spec = profiles[current]
        extends = spec.get("extends")

        if isinstance(extends, str):
            parents = [extends]
        elif extends is None:
            parents = []
        else:
            parents = list(extends)

        if idx < len(parents):
            stack[-1] = (current, idx + 1)
            parent = parents[idx]
            if parent not in profiles:
                raise KeyError(parent)

            parent_state = state.get(parent, 0)
            if parent_state == 1:
                pos = active_path.index(parent)
                raise ValueError(tuple(active_path[pos:] + [parent]))

            if parent_state == 0:
                state[parent] = 1
                active_path.append(parent)
                stack.append((parent, 0))
        else:
            stack.pop()
            state[current] = 2
            active_path.pop()
            order.append(current)

    result = {}
    for profile_name in order:
        spec = profiles[profile_name]
        result = overlay(result, spec.get("settings", {}))

    return result

---

## code-reservation-ledger [nemotron-3.5-super:cloud]

- model: `nemotron-3.5-super:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:26.7s  total:27.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:✅  test_rollback:✅  test_validation:✅
- Ollama: tag_digest=fa8199a1ecf9c22adb289822c52f8f8b7c3820a1ad23b581c53278997dd801be, done_reason=stop, prompt_tokens=360, output_tokens=14465, provider_total_s=27.60038437
- code: 4/4 groups passed

# inventory.py


class Ledger:
    """Single-threaded warehouse ledger tracking free stock and holds."""

    def __init__(self, stock):
        if not isinstance(stock, dict):
            raise ValueError("stock must be a dict of SKU strings to counts")

        free = {}
        for sku, count in stock.items():
            if not isinstance(sku, str):
                raise ValueError("SKUs must be strings")
            if isinstance(count, bool) or not isinstance(count, int):
                raise ValueError("stock counts must be integers")
            if count < 0:
                raise ValueError("stock counts must be nonnegative")
            free[sku] = count

        self._free = free
        self._holds = {}
        self._used_hold_ids = set()
        self._history = {}

    def available(self):
        """Return a fresh snapshot of free units for every original SKU."""
        return dict(self._free)

    def apply(self, commands):
        # Work on private copies so a failed batch leaves everything unchanged.
        free = dict(self._free)
        holds = {hid: dict(units) for hid, units in self._holds.items()}
        used_hold_ids = set(self._used_hold_ids)
        history = dict(self._history)

        for command in commands:
            self._apply_command(command, free, holds, used_hold_ids, history)

        self._free = free
        self._holds = holds
        self._used_hold_ids = used_hold_ids
        self._history = history
        return dict(free)

    def _apply_command(self, command, free, holds, used_hold_ids, history):
        if not isinstance(command, tuple) or len(command) != 4:
            raise ValueError("each command must be a 4-tuple")
        op_id, action, hold_id, items = command

        if not isinstance(op_id, str) or not op_id:
            raise ValueError("operation_id must be a nonempty string")
        if not isinstance(hold_id, str) or not hold_id:
            raise ValueError("hold_id must be a nonempty string")
        if action not in ("hold", "cancel", "ship"):
            raise ValueError("unknown action")
        if not isinstance(items, dict):
            raise ValueError("items must be a dict")

        # Item types are validated even when this is a replay.
        for sku, qty in items.items():
            if not isinstance(sku, str):
                raise ValueError("SKUs must be strings")
            if isinstance(qty, bool) or not isinstance(qty, int):
                raise ValueError("quantities must be integers")

        normalized = tuple(sorted(items.items()))

        if op_id in history:
            if history[op_id] == (action, hold_id, normalized):
                return  # exact replay: no-op
            raise ValueError("operation_id replayed with a different payload")

        if action == "hold":
            if not items:
                raise ValueError("hold requires a nonempty items dict")
            if hold_id in used_hold_ids:
                raise ValueError("hold_id has already been used")
            for sku, qty in items.items():
                if sku not in free:
                    raise ValueError("unknown SKU")
                if qty <= 0:
                    raise ValueError("quantities must be positive")
                if free[sku] < qty:
                    raise ValueError("insufficient free stock")
            for sku, qty in items.items():
                free[sku] -= qty
            holds[hold_id] = dict(items)
            used_hold_ids.add(hold_id)
            history[op_id] = ("hold", hold_id, normalized)
        else:  # cancel or ship
            if items:
                raise ValueError("cancel and ship require empty items")
            if hold_id not in holds:
                raise ValueError("no active hold")
            if action == "cancel":
                for sku, qty in holds[hold_id].items():
                    free[sku] += qty
            del holds[hold_id]
            history[op_id] = (action, hold_id, normalized)

---

## code-priority-timeline [nemotron-3.5-super:cloud]

- model: `nemotron-3.5-super:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:10.3s  total:11.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:✅  test_boundaries:✅  test_differential:✅  test_nested:✅
- Ollama: tag_digest=fa8199a1ecf9c22adb289822c52f8f8b7c3820a1ad23b581c53278997dd801be, done_reason=stop, prompt_tokens=348, output_tokens=7241, provider_total_s=11.015672205
- code: 4/4 groups passed · split by filename comments

# revisions.py

def resolve(feed):
    seen = {}
    latest = {}
    for job, revision, start, end, priority in feed:
        key = (job, revision)
        payload = (start, end, priority)
        if key in seen:
            if seen[key] != payload:
                raise ValueError(
                    f"conflicting payloads for job {job!r} at revision {revision}"
                )
        else:
            seen[key] = payload
        if job not in latest or revision > latest[job]:
            latest[job] = revision

    result = {}
    for job, revision in latest.items():
        payload = seen[(job, revision)]
        if payload == (None, None, None):
            continue
        result[job] = payload
    return result

# timeline.py
import heapq

from revisions import resolve


def assign(feed):
    resolved = resolve(feed)

    if not resolved:
        return []

    events = []
    for job, (start, end, priority) in resolved.items():
        events.append((start, 1, job, priority))  # start event
        events.append((end, 0, job, priority))    # end event

    # At the same timestamp, process ends (0) before starts (1)
    # because intervals are half-open [start, end).
    events.sort(key=lambda e: (e[0], e[1]))

    active = {}   # job -> priority
    heap = []     # (-priority, job); min-heap yields max priority, then min job
    result = []

    i = 0
    n = len(events)
    while i < n:
        t = events[i][0]
        while i < n and events[i][0] == t:
            _, typ, job, priority = events[i]
            if typ == 0:
                active.pop(job, None)
            else:
                active[job] = priority
                heapq.heappush(heap, (-priority, job))
            i += 1

        while heap and heap[0][1] not in active:
            heapq.heappop(heap)

        next_t = events[i][0] if i < n else None

        if heap and next_t is not None:
            best_job = heap[0][1]
            if result and result[-1][2] == best_job and result[-1][1] == t:
                result[-1] = (result[-1][0], next_t, best_job)
            else:
                result.append((t, next_t, best_job))

    return result

---

## code-chip-maze#2 [nemotron-3.5-super:cloud]

- model: `nemotron-3.5-super:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:39.3s  total:41.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:✅  test_ties-and-validation:✅  test_exhaustive-routes:✅  test_large-maps:✅
- Ollama: tag_digest=fa8199a1ecf9c22adb289822c52f8f8b7c3820a1ad23b581c53278997dd801be, done_reason=stop, prompt_tokens=283, output_tokens=20945, provider_total_s=41.025387914
- code: 4/4 groups passed

# escape.py


def escape(rows):
    if not isinstance(rows, (list, tuple)) or len(rows) == 0:
        raise ValueError("malformed map")
    if not all(isinstance(row, str) for row in rows):
        raise ValueError("malformed map")

    height = len(rows)
    width = len(rows[0])
    if width == 0 or any(len(row) != width for row in rows):
        raise ValueError("malformed map")

    allowed = set("SG#.abAB")
    start = goal = None
    n_start = n_goal = 0
    chip_cells = []
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch not in allowed:
                raise ValueError("malformed map")
            if ch == "S":
                n_start += 1
                start = (r, c)
            elif ch == "G":
                n_goal += 1
                goal = (r, c)
            elif ch in "ab":
                chip_cells.append((r, c, ch))
    if n_start != 1 or n_goal != 1:
        raise ValueError("malformed map")

    sr, sc = start
    gr, gc = goal

    # Index of each chip cell (row-major), -1 if none.
    chip_index = [-1] * (height * width)
    for i, (r, c, _ch) in enumerate(chip_cells):
        chip_index[r * width + c] = i

    # Moves in lexicographic order: D < L < R < U.
    moves = (("D", 1, 0), ("L", 0, -1), ("R", 0, 1), ("U", -1, 0))

    # State: (row, col, collected_mask, held_a, held_b).
    # collected_mask remembers which chip cells have already been emptied;
    # held counts track chips currently carried (spent at scanners).
    start_state = (sr, sc, 0, 0, 0)
    parent = {start_state: None}
    layer = [start_state]

    while layer:
        next_layer = []
        for r, c, mask, held_a, held_b in layer:
            for mv, dr, dc in moves:
                nr = r + dr
                nc = c + dc
                if nr < 0 or nr >= height or nc < 0 or nc >= width:
                    continue
                ch = rows[nr][nc]

                if ch == "#":
                    continue

                if ch == "A":
                    if held_a == 0:
                        continue
                    nstate = (nr, nc, mask, held_a - 1, held_b)
                elif ch == "B":
                    if held_b == 0:
                        continue
                    nstate = (nr, nc, mask, held_a, held_b - 1)
                elif ch == "a":
                    bit = 1 << chip_index[nr * width + nc]
                    if mask & bit:
                        nstate = (nr, nc, mask, held_a, held_b)
                    else:
                        nstate = (nr, nc, mask | bit, held_a + 1, held_b)
                elif ch == "b":
                    bit = 1 << chip_index[nr * width + nc]
                    if mask & bit:
                        nstate = (nr, nc, mask, held_a, held_b)
                    else:
                        nstate = (nr, nc, mask | bit, held_a, held_b + 1)
                else:  # '.', 'S', 'G'
                    nstate = (nr, nc, mask, held_a, held_b)

                if nstate in parent:
                    continue
                parent[nstate] = ((r, c, mask, held_a, held_b), mv)

                if nr == gr and nc == gc:
                    path = []
                    node = nstate
                    while parent[node] is not None:
                        prev, mv = parent[node]
                        path.append(mv)
                        node = prev
                    path.reverse()
                    return "".join(path)

                next_layer.append(nstate)
        layer = next_layer

    return None

---

## code-build-schedule#2 [nemotron-3.5-super:cloud]

- model: `nemotron-3.5-super:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:34.4s  total:35.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=fa8199a1ecf9c22adb289822c52f8f8b7c3820a1ad23b581c53278997dd801be, done_reason=stop, prompt_tokens=321, output_tokens=18393, provider_total_s=35.371437529
- code: 4/4 groups passed

# scheduler.py
import heapq
from collections import deque


def schedule(jobs, workers):
    if workers < 1:
        raise ValueError("workers must be at least 1")

    duration = {}
    prereqs = {}
    for name, value in jobs.items():
        dur, pre_list = value
        duration[name] = dur
        prereqs[name] = set(pre_list)

    for name, pre_set in prereqs.items():
        for pre in pre_set:
            if pre not in jobs:
                raise ValueError(f"missing dependency: {pre!r}")

    n = len(jobs)
    dependents = {name: [] for name in jobs}
    indegree = {name: 0 for name in jobs}

    for name, pre_set in prereqs.items():
        indegree[name] = len(pre_set)
        for pre in pre_set:
            dependents[pre].append(name)

    # Topological sort (Kahn) to reject cycles and order nodes.
    topo = []
    queue = deque(sorted(name for name in jobs if indegree[name] == 0))
    while queue:
        node = queue.popleft()
        topo.append(node)
        for dependent in dependents[node]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                queue.append(dependent)

    if len(topo) != n:
        raise ValueError("cycle detected in job graph")

    # Static critical-path priority: duration + max priority of direct dependents.
    priority = {}
    for node in reversed(topo):
        best = 0
        for dependent in dependents[node]:
            dep_priority = priority[dependent]
            if dep_priority > best:
                best = dep_priority
        priority[node] = duration[node] + best

    remaining = {name: len(prereqs[name]) for name in jobs}
    ready = []
    for name in jobs:
        if remaining[name] == 0:
            heapq.heappush(ready, (-priority[name], name))

    # At most n workers can ever be busy; use the lowest IDs first.
    num_workers = min(workers, n)
    free_workers = list(range(num_workers))
    heapq.heapify(free_workers)

    finish_events = []  # (finish_time, worker_id, job_name)
    results = []
    finished_count = 0
    current_time = 0

    while finished_count < n:
        # Assign all possible ready jobs at the current time.
        while free_workers and ready:
            _, job = heapq.heappop(ready)
            worker = heapq.heappop(free_workers)
            start = current_time
            finish = start + duration[job]
            results.append((job, worker, start, finish))
            heapq.heappush(finish_events, (finish, worker, job))

        if not finish_events:
            # Cannot happen for a validated DAG with workers >= 1.
            break

        current_time = finish_events[0][0]

        # Process every completion at this time before assigning new work.
        while finish_events and finish_events[0][0] == current_time:
            _, worker, job = heapq.heappop(finish_events)
            finished_count += 1
            heapq.heappush(free_workers, worker)
            for dependent in dependents[job]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    heapq.heappush(ready, (-priority[dependent], dependent))

    results.sort(key=lambda item: (item[2], item[1]))
    return results

---

## code-stream-log#2 [nemotron-3.5-super:cloud]

- model: `nemotron-3.5-super:cloud`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:27.3s  total:28.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_errors:✅  test_streaming:❌  test_integration:✅
- Ollama: tag_digest=fa8199a1ecf9c22adb289822c52f8f8b7c3820a1ad23b581c53278997dd801be, done_reason=stop, prompt_tokens=353, output_tokens=17391, provider_total_s=28.690088246
- code: 3/4 groups passed · streaming: raise AssertionError("read too far") AssertionError: read too far

```python
# frames.py


def decode(chunks):
    """Yield payload bytes from a one-shot iterable of ``bytes`` chunks.

    Each frame is:  <ASCII decimal count> ":" <payload> ","
    where ``count`` is 0..65535 with no leading zeros (except 0 itself).
    Malformed or incomplete input raises :exc:`ValueError`.
    """
    chunk_iter = iter(chunks)
    chunk = b""
    pos = 0
    exhausted = False

    def next_byte():
        nonlocal chunk, pos, exhausted
        while True:
            if pos < len(chunk):
                b = chunk[pos]
                pos += 1
                return b
            if exhausted:
                return None
            try:
                chunk = next(chunk_iter)
            except StopIteration:
                exhausted = True
                continue
            pos = 0

    state = "LEN"        # reading the digit prefix
    digits = bytearray()
    length = 0
    payload = bytearray()

    while True:
        b = next_byte()
        if b is None:
            if state == "LEN" and not digits:
                return
            raise ValueError("incomplete input")

        if state == "LEN":
            if b == 0x3A:  # ':'
                if not digits:
                    raise ValueError("empty length prefix")
                if len(digits) > 1 and digits[0] == 0x30:
                    raise ValueError("leading zero in length prefix")
                if len(digits) > 5:
                    raise ValueError("length prefix out of range")
                length = int(digits)
                if length > 65535:
                    raise ValueError("length prefix out of range")
                digits.clear()
                state = "PAYLOAD"
                payload.clear()
                if length == 0:
                    state = "TRAILER"
            elif 0x30 <= b <= 0x39:  # '0'..'9'
                if digits and digits[0] == 0x30 and len(digits) == 1:
                    raise ValueError("leading zero in length prefix")
                digits.append(b)
                if len(digits) > 5:
                    raise ValueError("length prefix out of range")
            else:
                raise ValueError("unexpected byte in length prefix")
        elif state == "PAYLOAD":
            payload.append(b)
            if len(payload) == length:
                state = "TRAILER"
        else:  # state == "TRAILER", awaiting the terminating comma
            if b == 0x2C:  # ','
                yield bytes(payload)
                state = "LEN"
                payload.clear()
            else:
                raise ValueError("expected comma after payload")
```

```python
# logbook.py

import json

from frames import decode


def _object_no_duplicates(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def totals(chunks):
    """Return ``sensor -> sum of delta`` from a stream of JSON record frames.

    Each payload is UTF-8 JSON with exactly ``sensor`` (nonempty string) and
    ``delta`` (integer, booleans excluded).  Duplicate keys are rejected.
    Zero totals are retained.  Input iterator failures propagate.
    """
    result = {}
    for payload in decode(chunks):
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("payload is not valid UTF-8") from exc
        try:
            obj = json.loads(text, object_pairs_hook=_object_no_duplicates)
        except json.JSONDecodeError as exc:
            raise ValueError("payload is not valid JSON") from exc
        if not isinstance(obj, dict):
            raise ValueError("payload is not a JSON object")
        if set(obj.keys()) != {"sensor", "delta"}:
            raise ValueError("payload must contain exactly 'sensor' and 'delta'")
        sensor = obj["sensor"]
        delta = obj["delta"]
        if not isinstance(sensor, str) or not sensor:
            raise ValueError("'sensor' must be a nonempty string")
        if isinstance(delta, bool) or not isinstance(delta, int):
            raise ValueError("'delta' must be an integer, excluding booleans")
        result[sensor] = result.get(sensor, 0) + delta
    return result
```

---

## code-regression-tests#2 [nemotron-3.5-super:cloud]

- model: `nemotron-3.5-super:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:14.8s  total:17.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:✅  test_capacity:✅  test_order:✅  test_contracts:✅
- Ollama: tag_digest=fa8199a1ecf9c22adb289822c52f8f8b7c3820a1ad23b581c53278997dd801be, done_reason=stop, prompt_tokens=303, output_tokens=8792, provider_total_s=17.215810897
- code: 4/4 groups passed

# test_shipments.py
import unittest
from shipments import plan


class TestShipmentsPlan(unittest.TestCase):
    def test_empty_input_returns_empty_list(self):
        self.assertEqual(plan([], 1, 1), [])

    def test_empty_input_invalid_limit_raises_value_error(self):
        invalid_limits = (0, -1, 1.5, True, "1")
        for limit in invalid_limits:
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    plan([], limit, 1)

    def test_empty_input_invalid_slots_raises_value_error(self):
        invalid_slots = (0, -1, 1.0, False, "2")
        for slots in invalid_slots:
            with self.subTest(slots=slots):
                with self.assertRaises(ValueError):
                    plan([], 1, slots)

    def test_single_item(self):
        self.assertEqual(plan([("a", 3)], 10, 5), [("a",)])

    def test_single_item_weight_equal_to_limit(self):
        self.assertEqual(plan([("a", 5)], 5, 10), [("a",)])

    def test_multiple_items_fit_one_batch(self):
        self.assertEqual(
            plan([("a", 1), ("b", 2), ("c", 3)], 6, 10),
            [("a", "b", "c")]
        )

    def test_weight_limit_exact_allows_batch(self):
        self.assertEqual(
            plan([("a", 3), ("b", 2)], 5, 10),
            [("a", "b")]
        )

    def test_weight_limit_exceeded_starts_new_batch(self):
        self.assertEqual(
            plan([("a", 3), ("b", 3)], 5, 10),
            [("a",), ("b",)]
        )

    def test_slots_exact_allows_batch(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1)], 10, 2),
            [("a", "b")]
        )

    def test_slots_exceeded_starts_new_batch(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1)], 10, 2),
            [("a", "b"), ("c",)]
        )

    def test_weight_constraint_forces_split_with_slots_available(self):
        self.assertEqual(
            plan([("a", 6), ("b", 5)], 10, 10),
            [("a",), ("b",)]
        )

    def test_slots_constraint_forces_split_with_weight_available(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1)], 100, 2),
            [("a", "b"), ("c",)]
        )

    def test_order_preserved_across_batches(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1), ("d", 1)], 2, 2),
            [("a", "b"), ("c", "d")]
        )

    def test_duplicate_labels_are_distinct_items(self):
        self.assertEqual(
            plan([("a", 1), ("a", 1), ("a", 1)], 2, 10),
            [("a", "a"), ("a",)]
        )

    def test_duplicate_pairs(self):
        self.assertEqual(
            plan([("x", 4), ("x", 4)], 8, 5),
            [("x", "x")]
        )

    def test_returned_batches_are_nonempty_tuples_of_strings(self):
        result = plan([("a", 1), ("b", 1), ("c", 1)], 2, 2)
        self.assertIsInstance(result, list)
        for batch in result:
            self.assertIsInstance(batch, tuple)
            self.assertGreater(len(batch), 0)
            for label in batch:
                self.assertIsInstance(label, str)

    def test_invalid_weight_zero_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", 0)], 10, 10)

    def test_invalid_weight_negative_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", -1)], 10, 10)

    def test_invalid_weight_bool_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", True)], 10, 10)

    def test_invalid_weight_float_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", 1.0)], 10, 10)

    def test_invalid_weight_string_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", "1")], 10, 10)

    def test_weight_above_limit_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", 6)], 5, 10)

    def test_weight_above_limit_raises_value_error_not_first_item(self):
        with self.assertRaises(ValueError):
            plan([("a", 1), ("b", 6)], 5, 10)

    def test_invalid_limit_zero_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 0, 10)

    def test_invalid_limit_negative_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], -1, 10)

    def test_invalid_limit_float_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 1.5, 10)

    def test_invalid_limit_bool_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], True, 10)

    def test_invalid_slots_zero_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, 0)

    def test_invalid_slots_negative_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, -1)

    def test_invalid_slots_float_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, 2.0)

    def test_invalid_slots_bool_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, False)

    def test_input_list_unchanged(self):
        items = [("a", 1), ("b", 2), ("c", 3)]
        before = list(items)
        plan(items, 10, 10)
        self.assertEqual(items, before)

    def test_input_list_unchanged_when_split(self):
        items = [("a", 4), ("b", 4), ("c", 4)]
        before = list(items)
        plan(items, 5, 10)
        self.assertEqual(items, before)

    def test_many_items_respects_slots_and_limit(self):
        items = [("item", 1) for _ in range(100)]
        expected = [("item",) * 10 for _ in range(10)]
        self.assertEqual(plan(items, 100, 10), expected)

    def test_limit_one_slot_one_each_item_own_batch(self):
        items = [("a", 1), ("b", 1), ("c", 1)]
        self.assertEqual(plan(items, 1, 1), [("a",), ("b",), ("c",)])


if __name__ == "__main__":
    unittest.main()

---

## code-batch-fetch#2 [nemotron-3.5-super:cloud]

- model: `nemotron-3.5-super:cloud`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:18.9s  total:19.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:❌
- Ollama: tag_digest=fa8199a1ecf9c22adb289822c52f8f8b7c3820a1ad23b581c53278997dd801be, done_reason=stop, prompt_tokens=328, output_tokens=6780, provider_total_s=19.265742614
- code: 3/4 groups passed · cancellation: raise TimeoutError from exc_val TimeoutError

# batch.py
import asyncio


async def load_many(fetch, keys, limit=4):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    key_to_indices: dict = {}
    distinct_keys: list = []
    count = 0
    for index, key in enumerate(keys):
        if key in key_to_indices:
            key_to_indices[key].append(index)
        else:
            key_to_indices[key] = [index]
            distinct_keys.append(key)
        count = index + 1

    results = [None] * count
    semaphore = asyncio.Semaphore(limit)

    async def fetch_key(key):
        async with semaphore:
            try:
                return await fetch(key)
            except TimeoutError:
                try:
                    return await fetch(key)
                except Exception:
                    return None
            except Exception:
                return None

    async with asyncio.TaskGroup() as group:
        tasks = {key: group.create_task(fetch_key(key)) for key in distinct_keys}

    for key, task in tasks.items():
        value = task.result()
        for index in key_to_indices[key]:
            results[index] = value

    return results

---

## code-profile-merge#2 [nemotron-3.5-super:cloud]

- model: `nemotron-3.5-super:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:45.8s  total:46.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:✅  test_inheritance:✅  test_graph-errors:✅  test_deep-chain:✅
- Ollama: tag_digest=fa8199a1ecf9c22adb289822c52f8f8b7c3820a1ad23b581c53278997dd801be, done_reason=stop, prompt_tokens=497, output_tokens=22290, provider_total_s=46.356510781
- code: 4/4 groups passed · split by filename comments

# layers.py
def _copy_json_value(value):
    if isinstance(value, dict):
        return {key: _copy_json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_json_value(item) for item in value]
    return value


def overlay(base, changes):
    out = _copy_json_value(base)
    for key, value in changes.items():
        if (
            isinstance(value, dict)
            and len(value) == 1
            and "$delete" in value
            and value["$delete"] is True
        ):
            out.pop(key, None)
        elif isinstance(value, dict):
            existing = out.get(key, None)
            if isinstance(existing, dict):
                out[key] = overlay(existing, value)
            else:
                out[key] = overlay({}, value)
        else:
            out[key] = _copy_json_value(value)
    return out

# profiles.py
from layers import overlay

_ON_PATH = 1
_DONE = 2


def resolve(profiles, name):
    if name not in profiles:
        raise KeyError(name)

    def parents_of(node):
        spec = profiles[node]
        extends = spec.get("extends")
        if isinstance(extends, str):
            return [extends]
        if extends:
            return list(extends)
        return []

    state = {}
    order = []
    active_path = []

    state[name] = _ON_PATH
    active_path.append(name)
    stack = [(name, parents_of(name), 0)]

    while stack:
        node, parents, i = stack[-1]
        if i < len(parents):
            stack[-1] = (node, parents, i + 1)
            parent = parents[i]
            if parent not in profiles:
                raise KeyError(parent)
            parent_state = state.get(parent, 0)
            if parent_state == _ON_PATH:
                idx = active_path.index(parent)
                raise ValueError(tuple(active_path[idx:] + [parent]))
            if parent_state == _DONE:
                continue
            state[parent] = _ON_PATH
            active_path.append(parent)
            stack.append((parent, parents_of(parent), 0))
        else:
            state[node] = _DONE
            active_path.pop()
            order.append(node)
            stack.pop()

    merged = {}
    for node in order:
        spec = profiles[node]
        settings = spec.get("settings", {})
        if not isinstance(settings, dict):
            settings = {}
        merged = overlay(merged, settings)
    return merged

---

## code-reservation-ledger#2 [nemotron-3.5-super:cloud]

- model: `nemotron-3.5-super:cloud`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:30.7s  total:33.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:❌  test_rollback:✅  test_validation:✅
- Ollama: tag_digest=fa8199a1ecf9c22adb289822c52f8f8b7c3820a1ad23b581c53278997dd801be, done_reason=stop, prompt_tokens=360, output_tokens=13237, provider_total_s=32.87397022
- code: 3/4 groups passed · replay: raise ValueError("hold_id has already been used") ValueError: hold_id has already been used

# inventory.py


class Ledger:
    def __init__(self, stock):
        if not isinstance(stock, dict):
            raise ValueError("stock must be a dict")
        self._free = {}
        for sku, count in stock.items():
            if not isinstance(sku, str):
                raise ValueError("SKU keys must be strings")
            if isinstance(count, bool) or not isinstance(count, int):
                raise ValueError("stock counts must be integers")
            if count < 0:
                raise ValueError("stock counts must be nonnegative")
            self._free[sku] = count
        self._holds = {}
        self._used_hold_ids = set()
        self._history = {}

    def available(self):
        return dict(self._free)

    def apply(self, commands):
        free_snapshot = dict(self._free)
        holds_snapshot = {
            hid: dict(items) for hid, items in self._holds.items()
        }
        used_snapshot = set(self._used_hold_ids)
        history_snapshot = dict(self._history)

        try:
            for cmd in commands:
                self._apply_one(cmd)
        except Exception:
            self._free.clear()
            self._free.update(free_snapshot)
            self._holds.clear()
            self._holds.update(
                {hid: dict(items) for hid, items in holds_snapshot.items()}
            )
            self._used_hold_ids.clear()
            self._used_hold_ids.update(used_snapshot)
            self._history.clear()
            self._history.update(history_snapshot)
            raise

        return self.available()

    def _apply_one(self, cmd):
        operation_id, action, hold_id, items = cmd

        if not isinstance(operation_id, str) or not operation_id:
            raise ValueError("operation_id must be a nonempty string")
        if not isinstance(hold_id, str) or not hold_id:
            raise ValueError("hold_id must be a nonempty string")
        if not isinstance(items, dict):
            raise ValueError("items must be a dict")
        if action not in ("hold", "cancel", "ship"):
            raise ValueError("unknown action")

        if action == "hold":
            if not items:
                raise ValueError("hold requires a nonempty items dict")
            if hold_id in self._used_hold_ids:
                raise ValueError("hold_id has already been used")
            for sku, count in items.items():
                if sku not in self._free:
                    raise ValueError(f"unknown SKU: {sku!r}")
                if isinstance(count, bool) or not isinstance(count, int):
                    raise ValueError("item counts must be integers")
                if count <= 0:
                    raise ValueError("item counts must be positive")
            for sku, count in items.items():
                if self._free[sku] < count:
                    raise ValueError("insufficient free stock")
            normalized_items = tuple(sorted(items.items()))
        else:
            if items:
                raise ValueError(f"{action} requires empty items")
            if hold_id not in self._holds:
                raise ValueError("no active hold with that hold_id")
            normalized_items = ()

        # Replay detection
        if operation_id in self._history:
            prev_action, prev_hold, prev_items = self._history[operation_id]
            if (
                prev_action == action
                and prev_hold == hold_id
                and prev_items == normalized_items
            ):
                return
            raise ValueError("conflicting operation_id replay")

        # Apply
        if action == "hold":
            for sku, count in items.items():
                self._free[sku] -= count
            self._holds[hold_id] = dict(items)
            self._used_hold_ids.add(hold_id)
        elif action == "cancel":
            held = self._holds.pop(hold_id)
            for sku, count in held.items():
                self._free[sku] += count
        else:  # ship
            self._holds.pop(hold_id)

        self._history[operation_id] = (action, hold_id, normalized_items)

---

## code-priority-timeline#2 [nemotron-3.5-super:cloud]

- model: `nemotron-3.5-super:cloud`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:27.6s  total:28.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:✅  test_boundaries:✅  test_differential:✅  test_nested:✅
- Ollama: tag_digest=fa8199a1ecf9c22adb289822c52f8f8b7c3820a1ad23b581c53278997dd801be, done_reason=stop, prompt_tokens=348, output_tokens=13589, provider_total_s=28.381949362
- code: 4/4 groups passed · split by filename comments

# revisions.py

def resolve(feed):
    seen = {}
    best = {}

    for event in feed:
        job, rev, start, end, priority = event
        payload = (None, None, None) if start is None else (start, end, priority)
        key = (job, rev)

        if key in seen and seen[key] != payload:
            raise ValueError(f"conflicting payloads for {key!r}")
        seen[key] = payload

        if job not in best or rev > best[job][0]:
            best[job] = (rev, payload)

    return {
        job: payload
        for job, (_rev, payload) in best.items()
        if payload[0] is not None
    }

# timeline.py

from heapq import heappush, heappop

from revisions import resolve


def assign(feed):
    intervals = resolve(feed)
    if not intervals:
        return []

    events = []
    for job, (start, end, priority) in intervals.items():
        events.append((start, 1, job, priority))
        events.append((end, 0, job, priority))

    # Sort by time; at equal times process ends (0) before starts (1).
    events.sort(key=lambda e: (e[0], e[1]))

    active = set()
    heap = []
    segments = []
    cur_job = None
    cur_start = None

    i = 0
    n = len(events)
    while i < n:
        t = events[i][0]

        while i < n and events[i][0] == t:
            _, typ, job, priority = events[i]
            if typ == 0:
                active.discard(job)
            else:
                active.add(job)
                heappush(heap, (-priority, job))
            i += 1

        next_t = events[i][0] if i < n else None

        while heap and heap[0][1] not in active:
            heappop(heap)

        winner = heap[0][1] if heap else None

        if next_t is not None:
            if winner != cur_job:
                if cur_job is not None:
                    segments.append((cur_start, t, cur_job))
                if winner is not None:
                    cur_start = t
                    cur_job = winner
                else:
                    cur_start = None
                    cur_job = None
        else:
            if cur_job is not None:
                segments.append((cur_start, t, cur_job))

    return segments

## Blind review answer key

Review ID `81b2897091936ae2`

| Case and repeat | Response | Model |
| --- | --- | --- |
| code-chip-maze | A | `nemotron-3.5-super:cloud` |
| code-chip-maze | B | `kimi-k3.1-pro:cloud` |
| code-chip-maze | C | `qwen3.8:latest` |
| code-chip-maze | D | `nemotron-3.5-bolt:latest` |
| code-chip-maze | E | `qwen4:latest` |
| code-chip-maze | F | `nemotron-3.5-lightning:latest` |
| code-build-schedule | A | `qwen3.8:latest` |
| code-build-schedule | B | `nemotron-3.5-lightning:latest` |
| code-build-schedule | C | `nemotron-3.5-bolt:latest` |
| code-build-schedule | D | `nemotron-3.5-super:cloud` |
| code-build-schedule | E | `qwen4:latest` |
| code-build-schedule | F | `kimi-k3.1-pro:cloud` |
| code-stream-log | A | `nemotron-3.5-lightning:latest` |
| code-stream-log | B | `nemotron-3.5-bolt:latest` |
| code-stream-log | C | `qwen3.8:latest` |
| code-stream-log | D | `nemotron-3.5-super:cloud` |
| code-stream-log | E | `kimi-k3.1-pro:cloud` |
| code-stream-log | F | `qwen4:latest` |
| code-regression-tests | A | `kimi-k3.1-pro:cloud` |
| code-regression-tests | B | `nemotron-3.5-lightning:latest` |
| code-regression-tests | C | `qwen4:latest` |
| code-regression-tests | D | `nemotron-3.5-super:cloud` |
| code-regression-tests | E | `nemotron-3.5-bolt:latest` |
| code-regression-tests | F | `qwen3.8:latest` |
| code-batch-fetch | A | `qwen3.8:latest` |
| code-batch-fetch | B | `qwen4:latest` |
| code-batch-fetch | C | `nemotron-3.5-super:cloud` |
| code-batch-fetch | D | `nemotron-3.5-bolt:latest` |
| code-batch-fetch | E | `kimi-k3.1-pro:cloud` |
| code-batch-fetch | F | `nemotron-3.5-lightning:latest` |
| code-profile-merge | A | `nemotron-3.5-lightning:latest` |
| code-profile-merge | B | `kimi-k3.1-pro:cloud` |
| code-profile-merge | C | `nemotron-3.5-bolt:latest` |
| code-profile-merge | D | `qwen3.8:latest` |
| code-profile-merge | E | `nemotron-3.5-super:cloud` |
| code-profile-merge | F | `qwen4:latest` |
| code-reservation-ledger | A | `kimi-k3.1-pro:cloud` |
| code-reservation-ledger | B | `nemotron-3.5-super:cloud` |
| code-reservation-ledger | C | `qwen3.8:latest` |
| code-reservation-ledger | D | `nemotron-3.5-bolt:latest` |
| code-reservation-ledger | E | `nemotron-3.5-lightning:latest` |
| code-reservation-ledger | F | `qwen4:latest` |
| code-priority-timeline | A | `nemotron-3.5-bolt:latest` |
| code-priority-timeline | B | `kimi-k3.1-pro:cloud` |
| code-priority-timeline | C | `qwen3.8:latest` |
| code-priority-timeline | D | `qwen4:latest` |
| code-priority-timeline | E | `nemotron-3.5-super:cloud` |
| code-priority-timeline | F | `nemotron-3.5-lightning:latest` |
| code-chip-maze#2 | A | `nemotron-3.5-bolt:latest` |
| code-chip-maze#2 | B | `qwen3.8:latest` |
| code-chip-maze#2 | C | `qwen4:latest` |
| code-chip-maze#2 | D | `nemotron-3.5-lightning:latest` |
| code-chip-maze#2 | E | `kimi-k3.1-pro:cloud` |
| code-chip-maze#2 | F | `nemotron-3.5-super:cloud` |
| code-build-schedule#2 | A | `nemotron-3.5-bolt:latest` |
| code-build-schedule#2 | B | `nemotron-3.5-super:cloud` |
| code-build-schedule#2 | C | `nemotron-3.5-lightning:latest` |
| code-build-schedule#2 | D | `qwen3.8:latest` |
| code-build-schedule#2 | E | `qwen4:latest` |
| code-build-schedule#2 | F | `kimi-k3.1-pro:cloud` |
| code-stream-log#2 | A | `qwen4:latest` |
| code-stream-log#2 | B | `nemotron-3.5-lightning:latest` |
| code-stream-log#2 | C | `nemotron-3.5-bolt:latest` |
| code-stream-log#2 | D | `nemotron-3.5-super:cloud` |
| code-stream-log#2 | E | `kimi-k3.1-pro:cloud` |
| code-stream-log#2 | F | `qwen3.8:latest` |
| code-regression-tests#2 | A | `kimi-k3.1-pro:cloud` |
| code-regression-tests#2 | B | `nemotron-3.5-bolt:latest` |
| code-regression-tests#2 | C | `qwen4:latest` |
| code-regression-tests#2 | D | `qwen3.8:latest` |
| code-regression-tests#2 | E | `nemotron-3.5-super:cloud` |
| code-regression-tests#2 | F | `nemotron-3.5-lightning:latest` |
| code-batch-fetch#2 | A | `kimi-k3.1-pro:cloud` |
| code-batch-fetch#2 | B | `nemotron-3.5-super:cloud` |
| code-batch-fetch#2 | C | `qwen3.8:latest` |
| code-batch-fetch#2 | D | `qwen4:latest` |
| code-batch-fetch#2 | E | `nemotron-3.5-lightning:latest` |
| code-batch-fetch#2 | F | `nemotron-3.5-bolt:latest` |
| code-profile-merge#2 | A | `nemotron-3.5-super:cloud` |
| code-profile-merge#2 | B | `kimi-k3.1-pro:cloud` |
| code-profile-merge#2 | C | `qwen4:latest` |
| code-profile-merge#2 | D | `nemotron-3.5-lightning:latest` |
| code-profile-merge#2 | E | `qwen3.8:latest` |
| code-profile-merge#2 | F | `nemotron-3.5-bolt:latest` |
| code-reservation-ledger#2 | A | `nemotron-3.5-super:cloud` |
| code-reservation-ledger#2 | B | `kimi-k3.1-pro:cloud` |
| code-reservation-ledger#2 | C | `nemotron-3.5-bolt:latest` |
| code-reservation-ledger#2 | D | `qwen4:latest` |
| code-reservation-ledger#2 | E | `nemotron-3.5-lightning:latest` |
| code-reservation-ledger#2 | F | `qwen3.8:latest` |
| code-priority-timeline#2 | A | `kimi-k3.1-pro:cloud` |
| code-priority-timeline#2 | B | `qwen4:latest` |
| code-priority-timeline#2 | C | `nemotron-3.5-bolt:latest` |
| code-priority-timeline#2 | D | `nemotron-3.5-super:cloud` |
| code-priority-timeline#2 | E | `qwen3.8:latest` |
| code-priority-timeline#2 | F | `nemotron-3.5-lightning:latest` |
