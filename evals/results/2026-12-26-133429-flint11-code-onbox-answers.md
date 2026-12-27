# eval run — 2026-12-26-133429-flint11-code-onbox-answers

108 cases, 60 passed all applicable checks. Each section is one case (structural header + answer body).

---

## code-chip-maze [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:171.6s  total:176.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:✅  test_ties-and-validation:✅  test_exhaustive-routes:❌  test_large-maps:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=255, output_tokens=28946, load_s=0.002187366, prompt_eval_s=13.244784, eval_s=163.634071, provider_total_s=176.886492467
- code: 3/4 groups passed · exhaustive-routes: ^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: ('BA.aSGaAa', 'R')

```python
# escape.py
def escape(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError
    for r in rows:
        if not isinstance(r, str):
            raise ValueError

    width = len(rows[0])
    if width == 0:
        raise ValueError
    for r in rows:
        if len(r) != width:
            raise ValueError

    allowed = set("SG#.abAB")
    R = len(rows)
    C = width

    start_count = 0
    goal_count = 0
    start_pos = None
    goal_pos = None

    for i in range(R):
        for j, ch in enumerate(rows[i]):
            if ch not in allowed:
                raise ValueError
            if ch == 'S':
                start_count += 1
                start_pos = i * C + j
            elif ch == 'G':
                goal_count += 1
                goal_pos = i * C + j

    if start_count != 1 or goal_count != 1:
        raise ValueError

    chip_bit = {}
    chip_cells = []
    for i in range(R):
        for j, ch in enumerate(rows[i]):
            if ch == 'a' or ch == 'b':
                pos = i * C + j
                bit = len(chip_cells)
                chip_bit[pos] = bit
                chip_cells.append(pos)

    full_mask = (1 << len(chip_cells)) - 1

    def encode(pos, mask, ca, cb):
        return (pos << 12) | (mask << 6) | (ca << 3) | cb

    def decode(sid):
        pos = sid >> 12
        mask = (sid >> 6) & 0x3F
        ca = (sid >> 3) & 0x7
        cb = sid & 0x7
        return pos, mask, ca, cb

    start_id = encode(start_pos, 0, 0, 0)
    visited = {start_id}
    parent = {}
    current = [start_id]

    moves = [('D', 1, 0), ('L', 0, -1), ('R', 0, 1), ('U', -1, 0)]

    while current:
        next_states = []
        for sid in current:
            pos, mask, ca, cb = decode(sid)
            r = pos // C
            c = pos % C

            for move, dr, dc in moves:
                nr = r + dr
                nc = c + dc
                if nr < 0 or nr >= R or nc < 0 or nc >= C:
                    continue

                npos = nr * C + nc
                ch = rows[nr][nc]
                if ch == '#':
                    continue

                new_mask = mask
                new_ca = ca
                new_cb = cb

                if ch == 'a' or ch == 'b':
                    bit = chip_bit[npos]
                    if not (mask & (1 << bit)):
                        new_mask = mask | (1 << bit)
                        if ch == 'a':
                            new_ca = ca + 1
                        else:
                            new_cb = cb + 1
                elif ch == 'A':
                    if ca <= 0:
                        continue
                    new_ca = ca - 1
                elif ch == 'B':
                    if cb <= 0:
                        continue
                    new_cb = cb - 1

                ns = encode(npos, new_mask, new_ca, new_cb)
                if ns in visited:
                    continue

                visited.add(ns)
                parent[ns] = (sid, move)

                if npos == goal_pos and new_mask == full_mask:
                    seq = []
                    cur = ns
                    while cur != start_id:
                        prev, mv = parent[cur]
                        seq.append(mv)
                        cur = prev
                    seq.reverse()
                    return ''.join(seq)

                next_states.append(ns)

        current = next_states

    return None
```

---

## code-build-schedule [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:99.4s  total:103.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=293, output_tokens=18620, load_s=0.003666013, prompt_eval_s=0.105396, eval_s=102.293005, provider_total_s=103.046960447
- code: 4/4 groups passed

```python
# scheduler.py
import heapq
from collections import deque

def schedule(jobs, workers):
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be an integer >= 1")

    names = list(jobs.keys())
    durations = {}
    prereq_sets = {}

    for name, spec in jobs.items():
        duration, prereqs = spec
        durations[name] = duration
        seen = set()
        for p in prereqs:
            if p not in jobs:
                raise ValueError(f"Missing dependency: {p}")
            seen.add(p)
        prereq_sets[name] = seen

    dependents = {name: set() for name in names}
    for v, ps in prereq_sets.items():
        for u in ps:
            dependents[u].add(v)

    indegree = {name: len(prereq_sets[name]) for name in names}
    q = deque([n for n in names if indegree[n] == 0])
    topo = []

    while q:
        u = q.popleft()
        topo.append(u)
        for v in dependents[u]:
            indegree[v] -= 1
            if indegree[v] == 0:
                q.append(v)

    if len(topo) != len(names):
        raise ValueError("Cycle detected")

    priority = {}
    for u in reversed(topo):
        max_p = 0
        for v in dependents[u]:
            if priority[v] > max_p:
                max_p = priority[v]
        priority[u] = durations[u] + max_p

    remaining = {name: len(prereq_sets[name]) for name in names}
    ready_heap = []

    for name in names:
        if remaining[name] == 0:
            heapq.heappush(ready_heap, (-priority[name], name))

    free_heap = list(range(min(workers, len(names))))
    heapq.heapify(free_heap)

    result = []
    running = {}
    finish_heap = []

    def assign(t):
        while free_heap and ready_heap:
            w = heapq.heappop(free_heap)
            negp, job = heapq.heappop(ready_heap)
            dur = durations[job]
            finish = t + dur
            result.append((job, w, t, finish))
            running[job] = (w, finish)
            heapq.heappush(finish_heap, (finish, job))

    assign(0)

    while finish_heap:
        t = finish_heap[0][0]

        while finish_heap and finish_heap[0][0] == t:
            _, job = heapq.heappop(finish_heap)

            if job in running:
                w, _ = running.pop(job)
                heapq.heappush(free_heap, w)

                for v in dependents[job]:
                    remaining[v] -= 1
                    if remaining[v] == 0:
                        heapq.heappush(ready_heap, (-priority[v], v))

        assign(t)

    result.sort(key=lambda x: (x[2], x[1]))
    return result
```

---

## code-stream-log [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:148.7s  total:153.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_errors:✅  test_streaming:✅  test_integration:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=323, output_tokens=27001, load_s=0.003279992, prompt_eval_s=0.098761, eval_s=152.642461, provider_total_s=153.050002018
- code: 4/4 groups passed

```python
# frames.py

def _parse_count(digits):
    if not digits:
        raise ValueError("invalid length prefix")
    if len(digits) > 1 and digits[0] == 0x30:
        raise ValueError("invalid length prefix")
    if len(digits) > 5:
        raise ValueError("invalid length prefix")
    count = int(digits.decode('ascii'))
    if count > 65535:
        raise ValueError("invalid length prefix")
    return count


def _try_parse_frame(data, start):
    i = start
    digit_start = i
    while i < len(data) and 0x30 <= data[i] <= 0x39:
        i += 1

    if i == len(data):
        digits = data[digit_start:i]
        if digits:
            _parse_count(digits)
        return None

    if data[i] != 0x3A:
        raise ValueError("invalid frame")

    digits = data[digit_start:i]
    count = _parse_count(digits)
    i += 1  # skip ':'

    if len(data) - i < count:
        return None

    payload = bytes(data[i:i + count])
    i += count

    if i >= len(data):
        return None
    if data[i] != 0x2C:
        raise ValueError("missing comma")
    i += 1

    return (payload, i)


def decode(chunks):
    it = iter(chunks)
    data = bytearray()
    idx = 0
    eof = False

    while True:
        while True:
            res = _try_parse_frame(data, idx)
            if res is None:
                break
            payload, end = res
            yield payload
            idx = end

        if idx > 0:
            del data[:idx]
            idx = 0

        if eof:
            break

        try:
            chunk = next(it)
        except StopIteration:
            eof = True
            break

        data.extend(chunk)

    if len(data) > 0:
        raise ValueError("incomplete frame")
```

```python
# logbook.py
import json
import frames


def _check_duplicates(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError("duplicate JSON key")
        d[k] = v
    return d


def totals(chunks):
    result = {}

    for payload in frames.decode(chunks):
        try:
            text = payload.decode('utf-8')
        except UnicodeDecodeError:
            raise ValueError("invalid UTF-8")

        try:
            record = json.loads(text, object_pairs_hook=_check_duplicates)
        except json.JSONDecodeError:
            raise ValueError("invalid JSON")

        if not isinstance(record, dict):
            raise ValueError("record must be an object")
        if set(record.keys()) != {'sensor', 'delta'}:
            raise ValueError("record must have exactly sensor and delta")

        sensor = record['sensor']
        delta = record['delta']

        if not isinstance(sensor, str) or sensor == '':
            raise ValueError("sensor must be a nonempty string")
        if not isinstance(delta, int) or isinstance(delta, bool):
            raise ValueError("delta must be an integer")

        result[sensor] = result.get(sensor, 0) + delta

    return result
```

---

## code-regression-tests [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:64.5s  total:69.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:✅  test_capacity:✅  test_order:✅  test_contracts:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=275, output_tokens=12831, load_s=0.004359669, prompt_eval_s=0.095109, eval_s=69.142663, provider_total_s=69.804014796
- code: 4/4 groups passed

```python
# test_shipments.py
import unittest
from shipments import plan


class TestShipmentsPlan(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(plan([], 5, 2), [])

    def test_single_item(self):
        result = plan([("a", 1)], 10, 2)
        self.assertEqual(result, [("a",)])

    def test_multiple_items_one_batch(self):
        items = [("a", 1), ("b", 2), ("c", 3)]
        result = plan(items, 10, 5)
        self.assertEqual(result, [("a", "b", "c")])

    def test_arrival_order_not_sorted(self):
        items = [("z", 1), ("a", 1), ("m", 1)]
        result = plan(items, 10, 5)
        self.assertEqual(result, [("z", "a", "m")])

    def test_weight_boundary_creates_new_batch(self):
        items = [("a", 3), ("b", 3), ("c", 1)]
        result = plan(items, 5, 10)
        self.assertEqual(result, [("a",), ("b", "c")])

    def test_slot_boundary_creates_new_batch(self):
        items = [("a", 1), ("b", 1), ("c", 1)]
        result = plan(items, 10, 2)
        self.assertEqual(result, [("a", "b"), ("c",)])

    def test_exact_weight_limit_is_allowed(self):
        items = [("a", 2), ("b", 3)]
        result = plan(items, 5, 10)
        self.assertEqual(result, [("a", "b")])

    def test_exact_slot_limit_is_allowed(self):
        items = [("a", 1), ("b", 1)]
        result = plan(items, 10, 2)
        self.assertEqual(result, [("a", "b")])

    def test_weight_equal_to_limit_is_valid(self):
        result = plan([("a", 5)], 5, 1)
        self.assertEqual(result, [("a",)])

    def test_interacting_constraints(self):
        items = [("a", 1), ("b", 1), ("c", 1)]
        result = plan(items, 2, 2)
        self.assertEqual(result, [("a", "b"), ("c",)])

    def test_duplicate_labels(self):
        items = [("a", 1), ("a", 1)]
        result = plan(items, 10, 5)
        self.assertEqual(result, [("a", "a")])

    def test_duplicate_pairs(self):
        items = [("a", 1), ("a", 1)]
        result = plan(items, 10, 5)
        self.assertEqual(result, [("a", "a")])

    def test_input_is_preserved(self):
        items = [("a", 1), ("b", 2)]
        snapshot = list(items)
        limit = 10
        slots = 2
        plan(items, limit, slots)
        self.assertEqual(items, snapshot)
        self.assertEqual(limit, 10)
        self.assertEqual(slots, 2)

    def test_invalid_limit_on_empty_input(self):
        invalid_limits = [None, "5", 5.0, True, False, 0, -1]
        for limit in invalid_limits:
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    plan([], limit, 1)

    def test_invalid_slots(self):
        invalid_slots = [None, "2", 2.0, True, False, 0, -1]
        for slots in invalid_slots:
            with self.subTest(slots=slots):
                with self.assertRaises(ValueError):
                    plan([], 1, slots)

    def test_invalid_weight(self):
        invalid_weights = [None, "1", 1.0, True, False, 0, -1]
        for weight in invalid_weights:
            with self.subTest(weight=weight):
                with self.assertRaises(ValueError):
                    plan([("a", weight)], 5, 1)

    def test_weight_above_limit(self):
        with self.assertRaises(ValueError):
            plan([("a", 6)], 5, 1)


if __name__ == '__main__':
    unittest.main()
```

---

## code-batch-fetch [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:106.8s  total:108.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:❌
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=298, output_tokens=19698, load_s=0.003141312, prompt_eval_s=0.088715, eval_s=108.52204, provider_total_s=108.817963829
- code: 3/4 groups passed · cancellation: ^^^^^^^^^^^^^^ NameError: name 'CancelledError' is not defined

```python
# batch.py
import asyncio

async def load_many(fetch, keys, limit=4):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    keys_list = list(keys)

    distinct_keys = []
    key_to_idx = {}
    for k in keys_list:
        if k not in key_to_idx:
            key_to_idx[k] = len(distinct_keys)
            distinct_keys.append(k)

    sem = asyncio.Semaphore(limit)

    async def call_once(key):
        await sem.acquire()
        timed_out = False
        success = False
        result = None
        try:
            try:
                result = await fetch(key)
                success = True
            except TimeoutError:
                timed_out = True
            except Exception:
                pass
        finally:
            sem.release()

        if not timed_out:
            return (success, result, False)
        return (False, None, True)

    async def process_key(key):
        for attempt in range(2):
            success, value, should_retry = await call_once(key)
            if not should_retry:
                return value if success else None
            if attempt == 1:
                return None

    tasks = [asyncio.create_task(process_key(key)) for key in distinct_keys]

    try:
        results_list = await asyncio.gather(*tasks)
    except CancelledError:
        for t in tasks:
            t.cancel()
        await asyncio.wait(tasks)
        raise

    key_result = dict(zip(distinct_keys, results_list))
    return [key_result[k] for k in keys_list]
```

---

## code-profile-merge [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:173.8s  total:177.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:✅  test_inheritance:❌  test_graph-errors:✅  test_deep-chain:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=465, output_tokens=30944, load_s=0.002898687, prompt_eval_s=0.108677, eval_s=176.93415, provider_total_s=177.36930275
- code: 3/4 groups passed · inheritance: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError

```python
# layers.py
def _is_delete(value):
    if not isinstance(value, dict):
        return False
    if len(value) != 1:
        return False
    if "$delete" not in value:
        return False
    return value["$delete"] is True


def _copy(value):
    if isinstance(value, dict):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy(v) for v in value]
    return value


def overlay(base, changes):
    out = _copy(base)
    for key, value in changes.items():
        if _is_delete(value):
            if key in out:
                del out[key]
        elif isinstance(value, dict):
            existing = out.get(key)
            if not isinstance(existing, dict):
                existing = {}
            out[key] = overlay(existing, value)
        else:
            out[key] = _copy(value)
    return out
```

```python
# profiles.py
from layers import overlay


def _parent_names(spec):
    ext = spec.get("extends")
    if ext is None:
        return []
    if isinstance(ext, (list, tuple)):
        return list(ext)
    return [ext]


def resolve(profiles, name):
    if name not in profiles:
        raise KeyError(name)

    visited = set()
    active = []
    active_set = set()
    postorder = []
    stack = []
    parents_map = {}

    def get_parents(node):
        if node not in parents_map:
            parents_map[node] = _parent_names(profiles[node])
        return parents_map[node]

    stack.append([name, get_parents(name), 0])
    active.append(name)
    active_set.add(name)

    while stack:
        frame = stack[-1]
        node = frame[0]

        if frame[2] < len(frame[1]):
            p = frame[1][frame[2]]
            frame[2] += 1

            if p not in profiles:
                raise KeyError(p)

            if p in active_set:
                idx = active.index(p)
                raise ValueError(tuple(active[idx:] + [p]))

            if p not in visited:
                stack.append([p, get_parents(p), 0])
                active.append(p)
                active_set.add(p)
        else:
            stack.pop()
            active.pop()
            active_set.remove(node)
            visited.add(node)
            postorder.append(node)

    effective = {}

    for node in postorder:
        base = {}
        for p in parents_map[node]:
            base = overlay(base, effective[p])

        spec = profiles[node]
        settings = spec.get("settings", {})
        effective[node] = overlay(base, settings)

    return effective[name]
```

---

## code-reservation-ledger [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:131.3s  total:136.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:✅  test_rollback:✅  test_validation:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=328, output_tokens=24258, load_s=0.002898136, prompt_eval_s=0.090423, eval_s=135.732484999, provider_total_s=136.418019704
- code: 4/4 groups passed

```python
# inventory.py

class _Engine:
    def __init__(self, free, holds, used_hold_ids, op_history, base_skus):
        self.free = free
        self.holds = holds
        self.used_hold_ids = used_hold_ids
        self.op_history = op_history
        self.base_skus = base_skus

    def _check_command(self, cmd):
        if not isinstance(cmd, tuple) or len(cmd) != 4:
            raise ValueError("command must be a tuple of length 4")
        op_id, action, hold_id, items = cmd
        if not isinstance(op_id, str) or not op_id:
            raise ValueError("operation_id must be a nonempty string")
        if action not in ('hold', 'cancel', 'ship'):
            raise ValueError("invalid action")
        if not isinstance(hold_id, str) or not hold_id:
            raise ValueError("hold_id must be a nonempty string")
        if not isinstance(items, dict):
            raise ValueError("items must be a dict")
        return op_id, action, hold_id, items

    def _validate_items(self, action, items):
        if action == 'hold':
            if not items:
                raise ValueError("hold requires a nonempty items dict")
            for sku, count in items.items():
                if sku not in self.base_skus:
                    raise ValueError("unknown SKU")
                if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
                    raise ValueError("hold item count must be a positive integer")
            return tuple(sorted(items.items(), key=lambda x: x[0]))
        else:
            if items:
                raise ValueError("cancel/ship require empty items")
            return ()

    def execute(self, cmd):
        op_id, action, hold_id, items = self._check_command(cmd)
        norm_items = self._validate_items(action, items)
        payload = (action, hold_id, norm_items)

        if op_id in self.op_history:
            if self.op_history[op_id] != payload:
                raise ValueError("conflicting operation payload")
            return

        if action == 'hold':
            if hold_id in self.used_hold_ids:
                raise ValueError("hold_id already used")

            for sku, count in norm_items:
                if count > self.free[sku]:
                    raise ValueError("hold exceeds free stock")

            for sku, count in norm_items:
                self.free[sku] -= count

            self.holds[hold_id] = norm_items
            self.used_hold_ids.add(hold_id)
            self.op_history[op_id] = payload
        else:
            if hold_id not in self.holds:
                raise ValueError("hold not active")

            hold_items = self.holds[hold_id]
            del self.holds[hold_id]

            if action == 'cancel':
                for sku, count in hold_items:
                    self.free[sku] += count

            self.op_history[op_id] = payload


class Ledger:
    def __init__(self, stock):
        if not isinstance(stock, dict):
            raise ValueError("stock must be a dict")
        self._free = dict(stock)
        self._base_skus = set(stock.keys())
        self._holds = {}
        self._used_hold_ids = set()
        self._op_history = {}

    def available(self):
        return dict(self._free)

    def _clone(self):
        return _Engine(
            free=dict(self._free),
            holds=dict(self._holds),
            used_hold_ids=set(self._used_hold_ids),
            op_history=dict(self._op_history),
            base_skus=self._base_skus
        )

    def apply(self, commands):
        commands = list(commands)
        state = self._clone()

        for cmd in commands:
            state.execute(cmd)

        self._free = state.free
        self._holds = state.holds
        self._used_hold_ids = state.used_hold_ids
        self._op_history = state.op_history

        return self.available()
```

---

## code-priority-timeline [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  total:186.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:—  test_boundaries:—  test_differential:—  test_nested:—
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=length, prompt_tokens=317, output_tokens=32451, load_s=0.00347662, prompt_eval_s=0.099038, eval_s=185.785648, provider_total_s=186.34422796
- code: No complete submission to test

(no answer body)

---

## code-stock-import [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:182.6s  total:185.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_csv:—  test_replays:—  test_nested-rollback:—  test_stream-failure:—
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=length, prompt_tokens=534, output_tokens=32234, load_s=0.002704596, prompt_eval_s=0.116328, eval_s=184.554673, provider_total_s=185.395304334
- code: No complete submission to test

```python
# rows.py
import csv
import re

_DELTA_RE = re.compile(r'^[+-]?[0-9]{1,6}$')

def events(lines):
    reader = csv.reader(lines, strict=True)
    try:
        header = next(reader)
    except StopIteration:
        raise ValueError("missing header") from None
    except csv.Error as exc:
        raise ValueError("malformed CSV") from exc
    if header != ["event", "sku", "delta"]:
        raise ValueError("invalid header")
    try:
        for row in reader:
            if len(row) != 3:
                raise ValueError("record must have exactly three fields")
            event, sku, delta_text = row
            if event == "" or sku == "":
                raise ValueError("event and sku must be nonempty")
            if _DELTA_RE.fullmatch(delta_text) is None:
                raise ValueError("invalid delta")
            delta = int(delta_text)
            if delta == 0:
                raise ValueError("delta must be nonzero")
            yield event, sku, delta
    except csv.Error as exc:
        raise ValueError("malformed CSV") from exc
```

```python
# stock.py
from rows import events

_savepoint_counter = 0

def _new_savepoint_name():
    global _savepoint_counter
    _savepoint_counter += 1
    return f"import_sp_{_savepoint_counter}"

def _process(db, lines):
    count = 0
    for event, sku, delta in events(lines):
        row = db.execute("SELECT sku, delta FROM log WHERE event = ?", (event,)).fetchone()
        if row is not None:
            if row[0] != sku or row[1] != delta:
                raise ValueError(f"conflicting replay for event {event}")
            continue

        db.execute("INSERT INTO log(event, sku, delta) VALUES (?, ?, ?)", (event, sku, delta))

        srow = db.execute("SELECT qty FROM stock WHERE sku = ?", (sku,)).fetchone()
        if srow is None:
            new_qty = delta
        else

---

## code-cache-tests [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:100.7s  total:111.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_expiry:✅  test_overwrite:❌  test_versions:✅  test_contracts:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=328, output_tokens=20051, load_s=0.002964568, prompt_eval_s=0.102001, eval_s=110.611971, provider_total_s=111.313076097
- code: 3/4 groups passed · overwrite: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: missed defect: old-ttl

```python
# test_cache.py
import unittest
from cache import Cache


class TestCacheContract(unittest.TestCase):
    def test_new_cache_is_empty_and_instances_are_independent(self):
        c1 = Cache()
        c2 = Cache()

        self.assertIsNone(c1.get("k", 0))
        self.assertIsNone(c2.get("k", 0))

        result = c1.put("k", "v", 10, None, 0)
        self.assertEqual(result, 1)

        self.assertIsNone(c2.get("k", 0))

    def test_first_write_returns_version_1_and_value_roundtrip(self):
        c = Cache()
        result = c.put("k", "v", 5, None, 0)
        self.assertEqual(result, 1)

        self.assertEqual(c.get("k", 0), (1, "v"))
        self.assertEqual(c.get("k", 4), (1, "v"))

    def test_absent_and_expired_get_return_none(self):
        c = Cache()
        self.assertIsNone(c.get("missing", 0))

        result = c.put("k", "v", 2, None, 0)
        self.assertEqual(result, 1)

        self.assertIsNone(c.get("k", 2))

    def test_value_can_be_none_or_falsy(self):
        c = Cache()

        self.assertEqual(c.put("a", None, 5, None, 0), 1)
        self.assertEqual(c.put("b", 0, 5, None, 0), 1)
        self.assertEqual(c.put("c", False, 5, None, 0), 1)
        self.assertEqual(c.put("d", "", 5, None, 0), 1)

        self.assertEqual(c.get("a", 0), (1, None))
        self.assertEqual(c.get("b", 0), (1, 0))
        self.assertEqual(c.get("c", 0), (1, False))
        self.assertEqual(c.get("d", 0), (1, ""))

    def test_invalid_ttl_raises_and_leaves_state_unchanged(self):
        c = Cache()

        for ttl in (0, -1, True, False, 1.5, "1", None):
            with self.assertRaises(ValueError):
                c.put("k", "v", ttl, None, 0)

        self.assertIsNone(c.get("k", 0))

        result = c.put("k", "v", 5, None, 0)
        self.assertEqual(result, 1)

    def test_invalid_ttl_does_not_change_existing_entry(self):
        c = Cache()
        result = c.put("k", "v", 10, None, 0)
        self.assertEqual(result, 1)

        with self.assertRaises(ValueError):
            c.put("k", "new", 0, None, 1)

        self.assertEqual(c.get("k", 1), (1, "v"))

    def test_expected_none_with_live_entry_fails(self):
        c = Cache()
        result = c.put("k", "v1", 10, None, 0)
        self.assertEqual(result, 1)

        result = c.put("k", "v2", 10, None, 0)
        self.assertIsNone(result)

        self.assertEqual(c.get("k", 0), (1, "v1"))

    def test_expected_wrong_version_fails_when_live(self):
        c = Cache()
        result = c.put("k", "v1", 10, None, 0)
        self.assertEqual(result, 1)

        result = c.put("k", "v2", 10, 2, 0)
        self.assertIsNone(result)

        self.assertEqual(c.get("k", 0), (1, "v1"))

    def test_expected_non_none_with_no_live_entry_fails(self):
        c = Cache()

        result = c.put("k", "v", 5, 1, 0)
        self.assertIsNone(result)
        self.assertIsNone(c.get("k", 0))

        result = c.put("k", "v", 5, 0, 0)
        self.assertIsNone(result)
        self.assertIsNone(c.get("k", 0))

        result = c.put("k", "v", 5, None, 0)
        self.assertEqual(result, 1)
        self.assertEqual(c.get("k", 0), (1, "v"))

    def test_overwrite_with_expected_current_version_succeeds(self):
        c = Cache()
        result = c.put("k", "v1", 10, None, 0)
        self.assertEqual(result, 1)

        version = c.get("k", 0)[0]
        self.assertEqual(version, 1)

        result = c.put("k", "v2", 10, version, 0)
        self.assertEqual(result, 2)

        self.assertEqual(c.get("k", 0), (2, "v2"))

    def test_version_increments_exactly_one_per_successful_write(self):
        c = Cache()

        result = c.put("k", "v1", 10, None, 0)
        self.assertEqual(result, 1)

        result = c.put("k", "v2", 10, 1, 0)
        self.assertEqual(result, 2)

        result = c.put("k", "v3", 10, 2, 0)
        self.assertEqual(result, 3)

        self.assertEqual(c.get("k", 0), (3, "v3"))

    def test_version_continues_across_expiry(self):
        c = Cache()

        result = c.put("k", "v1", 1, None, 0)
        self.assertEqual(result, 1)
        self.assertEqual(c.get("k", 0), (1, "v1"))
        self.assertIsNone(c.get("k", 1))

        # No live entry at now=1, so expected must be None.
        result = c.put("k", "v2", 1, 1, 1)
        self.assertIsNone(result)
        self.assertIsNone(c.get("k", 1))

        result = c.put("k", "v2", 1, None, 1)
        self.assertEqual(result, 2)
        self.assertEqual(c.get("k", 1), (2, "v2"))

    def test_reading_never_changes_expiry(self):
        c = Cache()
        result = c.put("k", "v", 2, None, 0)
        self.assertEqual(result, 1)

        self.assertEqual(c.get("k", 1), (1, "v"))
        self.assertIsNone(c.get("k", 2))

    def test_successful_overwrite_updates_expiry_to_now_plus_ttl(self):
        c = Cache()
        result = c.put("k", "v1", 2, None, 0)
        self.assertEqual(result, 1)

        version = c.get("k", 1)[0]
        self.assertEqual(version, 1)

        result = c.put("k", "v2", 5, version, 1)
        self.assertEqual(result, 2)

        # New expiry is now=1 + ttl=5 = 6, so at now=2 it is still live.
        self.assertEqual(c.get("k", 2), (2, "v2"))

    def test_keys_are_independent(self):
        c = Cache()

        result = c.put("k1", "v1", 5, None, 0)
        self.assertEqual(result, 1)
        result = c.put("k2", "v2", 5, None, 0)
        self.assertEqual(result, 1)

        self.assertEqual(c.get("k1", 0), (1, "v1"))
        self.assertEqual(c.get("k2", 0), (1, "v2"))

        result = c.put("k1", "v1b", 5, 1, 0)
        self.assertEqual(result, 2)

        self.assertEqual(c.get("k1", 0), (2, "v1b"))
        self.assertEqual(c.get("k2", 0), (1, "v2"))


if __name__ == "__main__":
    unittest.main()
```

---

## code-wire-resync [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:109.6s  total:112.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:❌  test_corruption-and-recovery:❌  test_noisy-stream:❌  test_bounded-recovery:❌
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=334, output_tokens=20279, load_s=0.003389758, prompt_eval_s=0.091908, eval_s=111.861261, provider_total_s=112.272474998
- code: 0/4 groups passed · fragmentation: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError · corruption-and-recovery: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError · noisy-stream: ^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError · bounded-recovery: ^^^^^^^^^^^^^^^^^^ AssertionError

```python
# wire.py

class Decoder:
    MAX_UNESCAPED = 4099

    def __init__(self):
        self.started = False
        self.escape_pending = False
        self.invalid = False
        self.buf = bytearray()

    def feed(self, chunk):
        out = []
        for b in chunk:
            if not self.started:
                if b == 0x7E:
                    self.started = True
                    self._reset_candidate()
                continue

            if b == 0x7E:
                payload = self._finalize()
                if payload is not None:
                    out.append(payload)
                self._reset_candidate()
                continue

            if self.invalid:
                continue

            if self.escape_pending:
                if b == 0x5D:
                    self.buf.append(0x7D)
                    self.escape_pending = False
                elif b == 0x5E:
                    self.buf.append(0x7E)
                    self.escape_pending = False
                else:
                    self.invalid = True
                    self.buf.clear()
                    self.escape_pending = False
            else:
                if b == 0x7D:
                    self.escape_pending = True
                else:
                    self.buf.append(b)

            if len(self.buf) > self.MAX_UNESCAPED:
                self.invalid = True
                self.buf.clear()

    def _reset_candidate(self):
        self.escape_pending = False
        self.invalid = False
        self.buf = bytearray()

    def _finalize(self):
        if self.escape_pending:
            self.invalid = True
            self.escape_pending = False
            self.buf.clear()

        if self.invalid:
            return None

        buf = self.buf
        if len(buf) == 0:
            return None
        if len(buf) < 3:
            return None

        n = buf[0] | (buf[1] << 8)
        if n > 4096:
            return None
        if len(buf) != n + 3:
            return None
        if sum(buf) % 256 != 0:
            return None

        return bytes(buf[2:2 + n])
```

---

## code-reversible-circuit [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:139.0s  total:142.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_local-conflicts:✅  test_undo-and-branch:✅  test_graph-oracle:✅  test_large-branches:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=281, output_tokens=25382, load_s=0.002331403, prompt_eval_s=0.082853, eval_s=142.435842, provider_total_s=142.863089891
- code: 4/4 groups passed

```python
# circuit.py
class Circuit:
    def __init__(self, n):
        self.n = n
        self.parent = list(range(n))
        self.size = [1] * n
        self.xor = [0] * n
        self.bad = [False] * n
        self.history = []
        self.wires = []
        self.starts = []

    def _find(self, x):
        root = x
        parity = 0
        while self.parent[root] != root:
            parity ^= self.xor[root]
            root = self.parent[root]
        return root, parity

    def _add_wire(self, a, b, bit):
        ra, pa = self._find(a)
        rb, pb = self._find(b)

        if ra == rb:
            if (pa ^ pb) != bit:
                if not self.bad[ra]:
                    self.bad[ra] = True
                    self.history.append((3, ra, False))
            return

        d = bit ^ pa ^ pb

        if self.size[ra] < self.size[rb]:
            child = ra
            parent = rb
        else:
            child = rb
            parent = ra

        old_parent = self.parent[child]
        self.parent[child] = parent
        self.history.append((0, child, old_parent))

        old_xor = self.xor[child]
        self.xor[child] = d
        self.history.append((1, child, old_xor))

        old_size = self.size[parent]
        self.size[parent] = old_size + self.size[child]
        self.history.append((2, parent, old_size))

        new_bad = self.bad[parent] or self.bad[child]
        if new_bad != self.bad[parent]:
            old_bad = self.bad[parent]
            self.bad[parent] = new_bad
            self.history.append((3, parent, old_bad))

    def push(self, a, b, bit):
        start = len(self.history)
        self._add_wire(a, b, bit)
        self.wires.append((a, b, bit))
        self.starts.append(start)

    def pop(self):
        if not self.wires:
            raise IndexError

        start = self.starts.pop()

        while len(self.history) > start:
            entry = self.history.pop()
            kind = entry[0]
            idx = entry[1]
            old = entry[2]

            if kind == 0:
                self.parent[idx] = old
            elif kind == 1:
                self.xor[idx] = old
            elif kind == 2:
                self.size[idx] = old
            elif kind == 3:
                self.bad[idx] = old

        self.wires.pop()

    def relation(self, a, b):
        ra, pa = self._find(a)
        rb, pb = self._find(b)

        if ra != rb:
            return None

        if self.bad[ra]:
            return -1

        return pa ^ pb
```

---

## code-chip-maze#2 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  total:187.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:—  test_ties-and-validation:—  test_exhaustive-routes:—  test_large-maps:—
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=length, prompt_tokens=255, output_tokens=32513, load_s=0.003148715, prompt_eval_s=0.084061, eval_s=186.451337, provider_total_s=187.202078361
- code: No complete submission to test

(no answer body)

---

## code-build-schedule#2 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:176.7s  total:180.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=293, output_tokens=31498, load_s=0.002743995, prompt_eval_s=0.088333, eval_s=179.750305, provider_total_s=180.514586227
- code: 4/4 groups passed

```python
# scheduler.py
import heapq
from collections import deque

def schedule(jobs, workers):
    if workers < 1:
        raise ValueError("workers must be >= 1")

    names = list(jobs.keys())
    n = len(names)

    duration = {}
    prereqs = {}
    dependents = {j: set() for j in names}
    remaining = {}

    for j in names:
        dur, prereq_list = jobs[j]
        duration[j] = dur
        prereq_set = set(prereq_list)
        prereqs[j] = prereq_set
        remaining[j] = len(prereq_set)
        for p in prereq_set:
            if p not in jobs:
                raise ValueError(f"Missing dependency: {p}")
            dependents[p].add(j)

    indeg = remaining.copy()
    q = deque([j for j in names if indeg[j] == 0])
    topo = []

    while q:
        j = q.popleft()
        topo.append(j)
        for k in dependents[j]:
            indeg[k] -= 1
            if indeg[k] == 0:
                q.append(k)

    if len(topo) != n:
        raise ValueError("Cycle detected")

    priority = {}
    for j in reversed(topo):
        max_dep = 0
        for k in dependents[j]:
            if priority[k] > max_dep:
                max_dep = priority[k]
        priority[j] = duration[j] + max_dep

    ready_heap = []
    for j in names:
        if remaining[j] == 0:
            heapq.heappush(ready_heap, (-priority[j], j))

    free_heap = list(range(min(workers, n)))
    heapq.heapify(free_heap)

    finish_heap = []
    results = []
    completed_count = 0
    total = n
    time = 0

    while completed_count < total:
        while finish_heap and finish_heap[0][0] == time:
            ft, wid, job = heapq.heappop(finish_heap)
            heapq.heappush(free_heap, wid)
            completed_count += 1
            for k in dependents[job]:
                remaining[k] -= 1
                if remaining[k] == 0:
                    heapq.heappush(ready_heap, (-priority[k], k))

        while free_heap and ready_heap:
            wid = heapq.heappop(free_heap)
            negp, job = heapq.heappop(ready_heap)
            dur = duration[job]
            start = time
            finish = time + dur
            results.append((job, wid, start, finish))
            heapq.heappush(finish_heap, (finish, wid, job))

        if completed_count < total:
            if not finish_heap:
                break
            time = finish_heap[0][0]

    results.sort(key=lambda x: (x[2], x[1]))
    return results
```

---

## code-stream-log#2 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:123.5s  total:127.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_errors:✅  test_streaming:✅  test_integration:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=323, output_tokens=22789, load_s=0.003648748, prompt_eval_s=0.089633, eval_s=126.629708, provider_total_s=127.234109604
- code: 4/4 groups passed

```python
# frames.py
def decode(chunks):
    def byte_source():
        for chunk in chunks:
            for b in chunk:
                yield b

    it = byte_source()

    def next_byte():
        return next(it, None)

    while True:
        b = next_byte()
        if b is None:
            break

        if not (48 <= b <= 57):
            raise ValueError("invalid frame count prefix")

        if b == 48:  # '0'
            count = 0
            b = next_byte()
            if b is None:
                raise ValueError("incomplete frame")
            if b != 58:  # ':'
                raise ValueError("invalid frame count prefix")
        else:
            count = b - 48
            while True:
                b = next_byte()
                if b is None:
                    raise ValueError("incomplete frame count")
                if b == 58:  # ':'
                    break
                if not (48 <= b <= 57):
                    raise ValueError("invalid frame count prefix")
                count = count * 10 + (b - 48)
                if count > 65535:
                    raise ValueError("invalid frame count")

        payload = bytearray()
        for _ in range(count):
            b = next_byte()
            if b is None:
                raise ValueError("incomplete frame payload")
            payload.append(b)

        b = next_byte()
        if b is None:
            raise ValueError("incomplete frame terminator")
        if b != 44:  # ','
            raise ValueError("invalid frame terminator")

        yield bytes(payload)
```

```python
# logbook.py
import json
import frames


def totals(chunks):
    result = {}

    def hook(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError("duplicate JSON key")
            d[k] = v
        return d

    for payload in frames.decode(chunks):
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as e:
            raise ValueError("invalid UTF-8") from e

        try:
            obj = json.loads(text, object_pairs_hook=hook)
        except json.JSONDecodeError as e:
            raise ValueError("invalid JSON") from e

        if not isinstance(obj, dict):
            raise ValueError("record must be a JSON object")

        if set(obj.keys()) != {"sensor", "delta"}:
            raise ValueError("record must have exactly 'sensor' and 'delta'")

        sensor = obj["sensor"]
        delta = obj["delta"]

        if not isinstance(sensor, str) or len(sensor) == 0:
            raise ValueError("sensor must be a nonempty string")

        if not isinstance(delta, int) or isinstance(delta, bool):
            raise ValueError("delta must be an integer")

        if sensor in result:
            result[sensor] += delta
        else:
            result[sensor] = delta

    return result
```

---

## code-regression-tests#2 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:125.9s  total:131.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:✅  test_capacity:✅  test_order:✅  test_contracts:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=275, output_tokens=23532, load_s=0.003078559, prompt_eval_s=0.081786, eval_s=131.002322, provider_total_s=131.526370738
- code: 4/4 groups passed

```python
# test_shipments.py
import unittest
from shipments import plan

class TestPlan(unittest.TestCase):
    def test_empty_input_returns_empty_list(self):
        self.assertEqual(plan([], 5, 2), [])

    def test_single_batch_preserves_arrival_order(self):
        items = [("b", 1), ("a", 1)]
        self.assertEqual(plan(items, 10, 5), [("b", "a")])

    def test_one_item_returns_list_with_one_tuple(self):
        items = [("a", 1)]
        self.assertEqual(plan(items, 1, 1), [("a",)])

    def test_total_weight_exactly_limit_allowed(self):
        items = [("a", 5), ("b", 5)]
        self.assertEqual(plan(items, 10, 5), [("a", "b")])

    def test_count_exactly_slots_allowed(self):
        items = [("a", 1), ("b", 1)]
        self.assertEqual(plan(items, 100, 2), [("a", "b")])

    def test_exactly_at_weight_and_slot_limits(self):
        items = [("a", 5), ("b", 5)]
        self.assertEqual(plan(items, 10, 2), [("a", "b")])

    def test_weight_limit_splits(self):
        items = [("a", 5), ("b", 5), ("c", 5)]
        self.assertEqual(plan(items, 10, 10), [("a", "b"), ("c",)])

    def test_slots_limit_splits(self):
        items = [("a", 1), ("b", 1), ("c", 1)]
        self.assertEqual(plan(items, 100, 2), [("a", "b"), ("c",)])

    def test_interacting_constraints(self):
        items = [("a", 2), ("b", 2), ("c", 2), ("d", 2)]
        self.assertEqual(plan(items, 5, 2), [("a", "b"), ("c", "d")])

    def test_multiple_batches_in_order(self):
        items = [("a", 3), ("b", 3), ("c", 2), ("d", 2), ("e", 2)]
        self.assertEqual(plan(items, 5, 2), [("a",), ("b", "c"), ("d", "e")])

    def test_duplicate_labels_and_pairs(self):
        items = [("a", 1), ("a", 1), ("b", 1)]
        self.assertEqual(plan(items, 2, 5), [("a", "a"), ("b",)])

    def test_input_is_preserved(self):
        items = [("a", 1), ("b", 2)]
        snapshot = list(items)
        plan(items, 10, 5)
        self.assertEqual(items, snapshot)

    def test_weight_above_limit_raises(self):
        items = [("a", 11)]
        with self.assertRaises(ValueError):
            plan(items, 10, 5)

    def test_weight_above_limit_in_later_item_raises(self):
        items = [("a", 1), ("b", 11)]
        with self.assertRaises(ValueError):
            plan(items, 10, 5)

    def test_invalid_limit_raises(self):
        for bad in [0, -1, True, False, 1.0, "5", None]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    plan([], bad, 1)

    def test_invalid_slots_raises(self):
        for bad in [0, -1, True, False, 1.0, "5", None]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    plan([], 1, bad)

    def test_invalid_weight_raises(self):
        for bad in [0, -1, True, False, 1.0, "5", None]:
            with self.subTest(bad=bad):
                items = [("a", bad)]
                with self.assertRaises(ValueError):
                    plan(items, 10, 5)

    def test_invalid_weight_after_valid_item_raises(self):
        for bad in [0, -1, True, False, 1.0, "5", None]:
            with self.subTest(bad=bad):
                items = [("a", 1), ("b", bad)]
                with self.assertRaises(ValueError):
                    plan(items, 10, 5)

if __name__ == '__main__':
    unittest.main()
```

---

## code-batch-fetch#2 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:96.0s  total:97.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:❌
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=298, output_tokens=17630, load_s=0.002952829, prompt_eval_s=0.08698, eval_s=96.692677, provider_total_s=97.284745989
- code: 3/4 groups passed · cancellation: raise TimeoutError from exc_val TimeoutError

```python
# batch.py
import asyncio

async def load_many(fetch, keys, limit=4):
    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    keys_list = list(keys)
    distinct_keys = list(dict.fromkeys(keys_list))

    if not distinct_keys:
        return []

    sem = asyncio.Semaphore(limit)
    results = {}

    async def attempt_fetch(key):
        async with sem:
            return await fetch(key)

    async def run_key(key):
        for attempt in (1, 2):
            try:
                return await attempt_fetch(key)
            except TimeoutError:
                if attempt == 1:
                    continue
                else:
                    return None
            except Exception:
                return None

    async def task_for(key):
        results[key] = await run_key(key)

    async with asyncio.TaskGroup() as tg:
        for key in distinct_keys:
            tg.create_task(task_for(key))

    return [results[key] for key in keys_list]
```

---

## code-profile-merge#2 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:169.5s  total:172.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:✅  test_inheritance:❌  test_graph-errors:✅  test_deep-chain:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=465, output_tokens=30231, load_s=0.003562197, prompt_eval_s=0.104196, eval_s=172.309477, provider_total_s=172.829030973
- code: 3/4 groups passed · inheritance: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError

```python
# layers.py
import copy


def _is_delete(value):
    return (
        isinstance(value, dict)
        and len(value) == 1
        and "$delete" in value
        and value["$delete"] is True
    )


def overlay(base, changes):
    out = copy.deepcopy(base)
    for key, value in changes.items():
        if _is_delete(value):
            out.pop(key, None)
        elif isinstance(value, dict):
            existing = out.get(key)
            if not isinstance(existing, dict):
                existing = {}
            out[key] = overlay(existing, value)
        else:
            out[key] = copy.deepcopy(value)
    return out
```

```python
# profiles.py
from layers import overlay


def _parse_parents(spec):
    ext = spec.get("extends")
    if ext is None:
        return []
    if isinstance(ext, str):
        return [ext]
    if isinstance(ext, (list, tuple)):
        return list(dict.fromkeys(ext))
    return [ext]


def _get_settings(spec):
    s = spec.get("settings", {})
    if not isinstance(s, dict):
        return {}
    return s


def resolve(profiles, name):
    if name not in profiles:
        raise KeyError(name)

    seen = set()
    active = []
    active_set = set()
    stack = []
    postorder = []

    def push(n):
        seen.add(n)
        active.append(n)
        active_set.add(n)
        spec = profiles[n]
        parents = _parse_parents(spec)
        stack.append([n, parents, 0])

    push(name)

    while stack:
        frame = stack[-1]
        fname, parents, idx = frame
        if idx < len(parents):
            parent = parents[idx]
            frame[2] = idx + 1
            if parent not in profiles:
                raise KeyError(parent)
            if parent in active_set:
                i = active.index(parent)
                raise ValueError(tuple(active[i:] + [parent]))
            if parent not in seen:
                push(parent)
        else:
            stack.pop()
            active.pop()
            active_set.remove(fname)
            postorder.append(fname)

    resolved = {}
    for fname in postorder:
        spec = profiles[fname]
        parents = _parse_parents(spec)
        base = {}
        for p in parents:
            base = overlay(base, resolved[p])
        settings = _get_settings(spec)
        result = overlay(base, settings)
        resolved[fname] = result

    return resolved[name]
```

---

## code-reservation-ledger#2 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:176.9s  total:182.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:✅  test_rollback:✅  test_validation:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=328, output_tokens=31884, load_s=0.003130037, prompt_eval_s=0.090462, eval_s=182.111989, provider_total_s=182.800244373
- code: 4/4 groups passed

```python
# inventory.py

class Ledger:
    def __init__(self, stock):
        if not isinstance(stock, dict):
            raise ValueError("stock must be a dict")
        free = {}
        for sku, count in stock.items():
            if not isinstance(sku, str):
                raise ValueError("SKU must be a string")
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise ValueError("count must be a nonnegative integer")
            free[sku] = count
        self._free = free
        self._holds = {}
        self._hold_ids = set()
        self._op_history = {}

    def available(self):
        return {sku: self._free[sku] for sku in self._free}

    def apply(self, commands):
        ws = self._copy()
        for cmd in commands:
            ws._process_command(cmd)
        self._free = ws._free
        self._holds = ws._holds
        self._hold_ids = ws._hold_ids
        self._op_history = ws._op_history
        return self.available()

    def _copy(self):
        ws = object.__new__(Ledger)
        ws._free = dict(self._free)
        ws._holds = {hid: dict(items) for hid, items in self._holds.items()}
        ws._hold_ids = set(self._hold_ids)
        ws._op_history = {}
        for op_id, rec in self._op_history.items():
            action, hold_id, items = rec
            ws._op_history[op_id] = (action, hold_id, dict(items))
        return ws

    def _parse_command(self, cmd):
        if not isinstance(cmd, tuple) or len(cmd) != 4:
            raise ValueError("command must be a tuple of length 4")
        op_id, action, hold_id, items = cmd
        if not isinstance(op_id, str) or not op_id:
            raise ValueError("operation_id must be a nonempty string")
        if action not in ('hold', 'cancel', 'ship'):
            raise ValueError("invalid action")
        if not isinstance(hold_id, str) or not hold_id:
            raise ValueError("hold_id must be a nonempty string")
        if not isinstance(items, dict):
            raise ValueError("items must be a dict")
        return op_id, action, hold_id, items

    def _validate_hold_items(self, items):
        if not items:
            raise ValueError("hold items must be nonempty")
        for sku, qty in items.items():
            if sku not in self._free:
                raise ValueError(f"unknown SKU: {sku}")
            if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
                raise ValueError(f"invalid quantity for {sku}")
        return dict(items)

    def _process_command(self, cmd):
        op_id, action, hold_id, items = self._parse_command(cmd)

        if action == 'hold':
            items = self._validate_hold_items(items)
        else:
            if items:
                raise ValueError("items must be empty")
            items = dict(items)

        record = self._op_history.get(op_id)
        if record is not None:
            if record[0] != action or record[1] != hold_id or record[2] != items:
                raise ValueError(f"conflicting replay for operation_id {op_id}")
            return

        if action == 'hold':
            if hold_id in self._hold_ids:
                raise ValueError(f"hold_id {hold_id} already used")
            for sku, qty in items.items():
                if self._free[sku] < qty:
                    raise ValueError(f"insufficient free stock for {sku}")
            for sku, qty in items.items():
                self._free[sku] -= qty
            self._hold_ids.add(hold_id)
            self._holds[hold_id] = dict(items)
        else:
            if hold_id not in self._holds:
                raise ValueError(f"hold {hold_id} is not active")
            if action == 'cancel':
                hold_items = self._holds[hold_id]
                for sku, qty in hold_items.items():
                    self._free[sku] += qty
            del self._holds[hold_id]

        self._op_history[op_id] = (action, hold_id, items)
```

---

## code-priority-timeline#2 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:135.4s  total:138.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:✅  test_boundaries:✅  test_differential:✅  test_nested:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=317, output_tokens=24554, load_s=0.00283408, prompt_eval_s=0.091035, eval_s=137.327046, provider_total_s=138.04066856
- code: 4/4 groups passed

```python
# revisions.py

def resolve(feed):
    seen = {}
    max_rev = {}
    final_payload = {}

    for event in feed:
        job = event[0]
        revision = event[1]
        payload = (event[2], event[3], event[4])
        key = (job, revision)

        if key in seen:
            if seen[key] != payload:
                raise ValueError
        else:
            seen[key] = payload

        prev = max_rev.get(job)
        if prev is None or revision > prev:
            max_rev[job] = revision
            final_payload[job] = payload

    result = {}
    for job, payload in final_payload.items():
        if payload[0] is not None:
            result[job] = (payload[0], payload[1], payload[2])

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

    starts = {}
    times = set()

    for job, (start, end, priority) in resolved.items():
        times.add(start)
        times.add(end)
        starts.setdefault(start, []).append((end, job, priority))

    times = sorted(times)
    heap = []
    raw = []

    for i, t in enumerate(times):
        for end, job, priority in starts.get(t, ()):
            heapq.heappush(heap, (-priority, job, end))

        while heap and heap[0][2] <= t:
            heapq.heappop(heap)

        if heap and i + 1 < len(times):
            job = heap[0][1]
            raw.append((t, times[i + 1], job))

    result = []
    for start, end, job in raw:
        if result and result[-1][1] == start and result[-1][2] == job:
            result[-1] = (result[-1][0], end, job)
        else:
            result.append((start, end, job))

    return result
```

---

## code-stock-import#2 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  total:185.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_csv:—  test_replays:—  test_nested-rollback:—  test_stream-failure:—
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=length, prompt_tokens=534, output_tokens=32234, load_s=0.002858498, prompt_eval_s=0.106167, eval_s=184.539505, provider_total_s=185.136315843
- code: No complete submission to test

(no answer body)

---

## code-cache-tests#2 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:118.3s  total:128.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_expiry:✅  test_overwrite:❌  test_versions:✅  test_contracts:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=328, output_tokens=22999, load_s=0.002831338, prompt_eval_s=0.091621, eval_s=127.888395, provider_total_s=128.563909556
- code: 3/4 groups passed · overwrite: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: missed defect: old-ttl

```python
# test_cache.py
import unittest
from cache import Cache


class TestCacheContract(unittest.TestCase):
    def test_new_cache_is_empty(self):
        c = Cache()
        self.assertIsNone(c.get("missing", 0))

    def test_get_absent_or_expired_returns_none(self):
        c = Cache()
        self.assertIsNone(c.get("missing", 0))
        c.put("k", "v", 5, None, 0)
        self.assertEqual(c.get("k", 4), (1, "v"))
        self.assertIsNone(c.get("k", 5))
        self.assertIsNone(c.get("k", 6))

    def test_put_new_key_expected_none_returns_version_1(self):
        c = Cache()
        result = c.put("k", "v", 10, None, 0)
        self.assertEqual(result, 1)
        self.assertEqual(c.get("k", 0), (1, "v"))

    def test_expected_none_on_live_entry_fails(self):
        c = Cache()
        c.put("k", "v", 10, None, 0)
        result = c.put("k", "v2", 10, None, 1)
        self.assertIsNone(result)
        self.assertEqual(c.get("k", 1), (1, "v"))
        self.assertIsNone(c.get("k", 10))

    def test_expected_positive_on_absent_fails(self):
        c = Cache()
        result = c.put("k", "v", 10, 1, 0)
        self.assertIsNone(result)
        self.assertIsNone(c.get("k", 0))

    def test_wrong_expected_on_live_fails_and_preserves(self):
        c = Cache()
        c.put("k", "v", 10, None, 0)
        result = c.put("k", "v2", 10, 2, 1)
        self.assertIsNone(result)
        self.assertEqual(c.get("k", 1), (1, "v"))
        self.assertIsNone(c.get("k", 10))

    def test_correct_expected_overwrites_and_version_increments(self):
        c = Cache()
        c.put("k", "v1", 10, None, 0)
        result = c.put("k", "v2", 10, 1, 1)
        self.assertEqual(result, 2)
        self.assertEqual(c.get("k", 1), (2, "v2"))

        result = c.put("k", "v3", 10, 1, 2)
        self.assertIsNone(result)
        self.assertEqual(c.get("k", 2), (2, "v2"))

        result = c.put("k", "v3", 10, 2, 2)
        self.assertEqual(result, 3)
        self.assertEqual(c.get("k", 2), (3, "v3"))

    def test_version_increments_across_expiry(self):
        c = Cache()
        c.put("k", "v1", 5, None, 0)
        self.assertEqual(c.get("k", 4), (1, "v1"))
        self.assertIsNone(c.get("k", 5))

        result = c.put("k", "v2", 5, None, 5)
        self.assertEqual(result, 2)
        self.assertEqual(c.get("k", 5), (2, "v2"))

        c2 = Cache()
        c2.put("k", "v1", 5, None, 0)
        self.assertIsNone(c2.get("k", 5))
        result = c2.put("k", "v2", 5, 1, 5)
        self.assertIsNone(result)
        self.assertIsNone(c2.get("k", 5))

    def test_invalid_ttl_raises_and_preserves_state(self):
        c = Cache()
        for ttl in (0, -1, 1.5, "1", None, True, False):
            with self.subTest(ttl=ttl):
                with self.assertRaises(ValueError):
                    c.put("k", "v", ttl, None, 0)
        self.assertIsNone(c.get("k", 0))

        c2 = Cache()
        c2.put("k", "v", 10, None, 0)
        with self.assertRaises(ValueError):
            c2.put("k", "new", 0, 999, 1)
        self.assertEqual(c2.get("k", 1), (1, "v"))
        self.assertIsNone(c2.get("k", 10))

    def test_invalid_expected_variants_do_not_write(self):
        c = Cache()
        for exp in (0, -1, "1", 1.5, [], {}):
            with self.subTest(exp=exp):
                result = c.put("k", "v", 10, exp, 0)
                self.assertIsNone(result)
        self.assertIsNone(c.get("k", 0))

    def test_falsy_values_and_none_are_stored(self):
        values = [None, 0, "", False, [], {}, set()]
        c = Cache()
        for i, v in enumerate(values):
            key = f"k{i}"
            result = c.put(key, v, 10, None, i)
            self.assertEqual(result, 1)
            got = c.get(key, i)
            self.assertIsNotNone(got)
            self.assertEqual(got, (1, v))

        c2 = Cache()
        c2.put("k", None, 10, None, 0)
        got = c2.get("k", 0)
        self.assertIsNotNone(got)
        self.assertEqual(got, (1, None))

    def test_different_keys_are_independent(self):
        c = Cache()
        c.put("a", "va", 2, None, 0)
        c.put("b", "vb", 10, None, 0)

        self.assertEqual(c.get("a", 1), (1, "va"))
        self.assertEqual(c.get("b", 1), (1, "vb"))
        self.assertIsNone(c.get("a", 2))
        self.assertEqual(c.get("b", 2), (1, "vb"))

        result = c.put("a", "va2", 5, None, 2)
        self.assertEqual(result, 2)
        self.assertEqual(c.get("b", 2), (1, "vb"))

        result = c.put("b", "vb2", 5, 1, 3)
        self.assertEqual(result, 2)
        self.assertEqual(c.get("a", 3), (2, "va2"))

        result = c.put("a", "va3", 5, 2, 4)
        self.assertEqual(result, 3)
        self.assertEqual(c.get("a", 4), (3, "va3"))

    def test_cache_instances_are_independent(self):
        c1 = Cache()
        c2 = Cache()
        c1.put("k", "v1", 10, None, 0)
        self.assertIsNone(c2.get("k", 0))

        result = c2.put("k", "v2", 10, None, 0)
        self.assertEqual(result, 1)
        self.assertEqual(c1.get("k", 0), (1, "v1"))
        self.assertEqual(c2.get("k", 0), (1, "v2"))

    def test_valid_ttl_of_one(self):
        c = Cache()
        result = c.put("k", "v", 1, None, 0)
        self.assertEqual(result, 1)
        self.assertEqual(c.get("k", 0), (1, "v"))
        self.assertIsNone(c.get("k", 1))


if __name__ == "__main__":
    unittest.main()
```

---

## code-wire-resync#2 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:110.5s  total:113.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_corruption-and-recovery:✅  test_noisy-stream:✅  test_bounded-recovery:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=334, output_tokens=20466, load_s=0.002318645, prompt_eval_s=0.090338, eval_s=112.727473, provider_total_s=113.307073043
- code: 4/4 groups passed

```python
# wire.py

class Decoder:
    MAX_CANDIDATE = 65536
    MAX_PAYLOAD = 4096

    def __init__(self):
        self._state = 0
        self._buf = bytearray()
        self._buf_full = False

    def feed(self, chunk):
        if not chunk:
            return []
        result = []
        for b in chunk:
            if self._state == 0:
                if b == 0x7E:
                    self._state = 1
                    self._buf = bytearray()
                    self._buf_full = False
            else:
                if b == 0x7E:
                    if not self._buf_full:
                        payload = self._decode_candidate(self._buf)
                        if payload is not None:
                            result.append(payload)
                    self._buf = bytearray()
                    self._buf_full = False
                else:
                    if not self._buf_full:
                        self._buf.append(b)
                        if len(self._buf) >= self.MAX_CANDIDATE:
                            self._buf_full = True
        return result

    def _decode_candidate(self, raw):
        if len(raw) == 0:
            return None

        unescaped = bytearray()
        i = 0
        n = len(raw)

        while i < n:
            b = raw[i]
            if b == 0x7D:
                if i + 1 >= n:
                    return None
                nxt = raw[i + 1]
                if nxt == 0x5D:
                    unescaped.append(0x7D)
                    i += 2
                elif nxt == 0x5E:
                    unescaped.append(0x7E)
                    i += 2
                else:
                    return None
            else:
                unescaped.append(b)
                i += 1

        if len(unescaped) < 3:
            return None

        length = unescaped[0] | (unescaped[1] << 8)
        if length > self.MAX_PAYLOAD:
            return None

        total = length + 3
        if len(unescaped) != total:
            return None

        if sum(unescaped) % 256 != 0:
            return None

        payload = unescaped[2:2 + length]
        return bytes(payload)
```

---

## code-reversible-circuit#2 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:143.2s  total:146.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_local-conflicts:✅  test_undo-and-branch:✅  test_graph-oracle:✅  test_large-branches:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=281, output_tokens=26042, load_s=0.003604333, prompt_eval_s=0.084816, eval_s=145.94211, provider_total_s=146.473306038
- code: 4/4 groups passed

```python
# circuit.py

class Circuit:
    def __init__(self, n):
        self.n = n
        self.parent = list(range(n))
        self.size = [1] * n
        self.d = [0] * n
        self.bad = [False] * n
        self.edges = []

    def find(self, x):
        root = x
        parity = 0
        while self.parent[root] != root:
            parity ^= self.d[root]
            root = self.parent[root]
        return root, parity

    def push(self, a, b, bit):
        ra, rel_a = self.find(a)
        rb, rel_b = self.find(b)
        undo = None

        if ra == rb:
            if (rel_a ^ rel_b) != bit:
                if not self.bad[ra]:
                    self.bad[ra] = True
                    undo = ('bad', ra)
        else:
            t = bit ^ rel_a ^ rel_b
            if self.size[ra] < self.size[rb]:
                child = ra
                parent = rb
            else:
                child = rb
                parent = ra

            old_size = self.size[parent]
            old_bad = self.bad[parent]

            self.parent[child] = parent
            self.d[child] = t
            self.size[parent] += self.size[child]
            self.bad[parent] = self.bad[parent] or self.bad[child]

            undo = ('union', child, parent, old_size, old_bad)

        self.edges.append([a, b, bit, undo])

    def pop(self):
        if not self.edges:
            raise IndexError
        rec = self.edges.pop()
        undo = rec[3]
        if undo is not None:
            self._undo(undo)

    def _undo(self, undo):
        if undo[0] == 'bad':
            root = undo[1]
            self.bad[root] = False
        else:
            child = undo[1]
            parent = undo[2]
            old_size = undo[3]
            old_bad = undo[4]
            self.parent[child] = child
            self.d[child] = 0
            self.size[parent] = old_size
            self.bad[parent] = old_bad

    def relation(self, a, b):
        ra, rel_a = self.find(a)
        rb, rel_b = self.find(b)

        if ra != rb:
            return None

        if self.bad[ra]:
            return -1

        return rel_a ^ rel_b
```

---

## code-chip-maze#3 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:184.6s  total:186.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:—  test_ties-and-validation:—  test_exhaustive-routes:—  test_large-maps:—
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=length, prompt_tokens=255, output_tokens=32513, load_s=0.003297, prompt_eval_s=0.082509, eval_s=185.889358, provider_total_s=186.459404128
- code: No complete submission to test

```python
# escape.py
from collections import deque

def escape(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError
    for row in rows:
        if not isinstance(row, str):
            raise ValueError

    H = len(rows)
    W = len(rows[0])
    if W <= 0:
        raise ValueError
    for row in rows:
        if len(row) != W:
            raise ValueError

    allowed = set("SG#.abAB")
    for row in rows:
        for ch in row:
            if ch not in allowed:
                raise ValueError

    if sum(row.count('S') for row in rows) != 1:
        raise ValueError
    if sum(row.count('G') for row in rows) != 1:
        raise ValueError

    total_cells = H * W
    if total_cells > 6400:
        raise ValueError

    chip_index_at_pos = [-1] * total_cells
    lower_count = 0
    for r in range(H):
        for c in range(W):
            ch = rows[r][c]
            if ch == 'a' or ch == 'b':
                lower_count += 1
                if lower_count > 6:
                    raise ValueError
                chip_index_at_pos[r * W + c] = lower_count - 1

    start = None
    goal = None
    for r in

---

## code-build-schedule#3 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:144.0s  total:148.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=293, output_tokens=26303, load_s=0.003309889, prompt_eval_s=0.088776, eval_s=147.743051, provider_total_s=148.433698326
- code: 4/4 groups passed

```python
# scheduler.py
import heapq
from collections import deque

def schedule(jobs, workers):
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be an integer >= 1")
    if not isinstance(jobs, dict):
        raise ValueError("jobs must be a dictionary")

    names = list(jobs.keys())
    job_set = set(names)
    durations = {}
    prereqs = {}

    for name, spec in jobs.items():
        if not isinstance(spec, (tuple, list)) or len(spec) != 2:
            raise ValueError("invalid job specification")
        duration, prereq_list = spec
        if not isinstance(duration, int) or duration <= 0:
            raise ValueError("duration must be a positive integer")
        prereq_set = set(prereq_list)
        for p in prereq_set:
            if p not in job_set:
                raise ValueError(f"missing dependency: {p}")
        durations[name] = duration
        prereqs[name] = prereq_set

    dependents = {name: [] for name in names}
    indeg = {name: len(prereqs[name]) for name in names}
    for name in names:
        for p in prereqs[name]:
            dependents[p].append(name)

    q = deque([n for n in names if indeg[n] == 0])
    topo = []
    while q:
        n = q.popleft()
        topo.append(n)
        for v in dependents[n]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if len(topo) != len(names):
        raise ValueError("cycle detected")

    priority = {}
    for n in reversed(topo):
        max_dep = 0
        for v in dependents[n]:
            if priority[v] > max_dep:
                max_dep = priority[v]
        priority[n] = durations[n] + max_dep

    remaining = {name: len(prereqs[name]) for name in names}
    ready_heap = []
    for n in names:
        if remaining[n] == 0:
            heapq.heappush(ready_heap, (-priority[n], n))

    free_workers = list(range(min(workers, len(names))))
    heapq.heapify(free_workers)
    running_heap = []
    records = []

    def fill(t):
        while free_workers and ready_heap:
            wid = heapq.heappop(free_workers)
            _, name = heapq.heappop(ready_heap)
            start = t
            finish = t + durations[name]
            records.append((name, wid, start, finish))
            heapq.heappush(running_heap, (finish, name, wid))

    fill(0)

    while running_heap:
        t = running_heap[0][0]
        finished_now = []

        while running_heap and running_heap[0][0] == t:
            finish, name, wid = heapq.heappop(running_heap)
            finished_now.append((name, wid))

        for name, wid in finished_now:
            heapq.heappush(free_workers, wid)

        for name, wid in finished_now:
            for v in dependents[name]:
                remaining[v] -= 1
                if remaining[v] == 0:
                    heapq.heappush(ready_heap, (-priority[v], v))

        fill(t)

    records.sort(key=lambda r: (r[2], r[1]))
    return records
```

---

## code-stream-log#3 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:100.2s  total:105.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:—  test_errors:—  test_streaming:—  test_integration:—
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=323, output_tokens=19007, load_s=0.003358713, prompt_eval_s=0.101087, eval_s=104.315086, provider_total_s=105.01808236
- code: No complete submission to test

```python
# frames.py
def decode(chunks):
    it = iter(chunks)
    chunk = None
    idx = 0
    eof = False

    def next_byte():
        nonlocal chunk, idx, eof
        while True:
            if chunk is not None and idx < len(chunk):
                b = chunk[idx]
                idx += 1
                return b
            if eof:
                return None
            try:
                chunk = next(it)
                idx = 0
            except StopIteration:
                eof = True
                return None

    state = 'LEN'
    digits = []
    num_value = 0
    num_digits = 0
    count = 0
    remaining = 0
    payload = bytearray()

    while True:
        b = next_byte()
        if b is None:
            if state == 'LEN' and num_digits == 0:
                break
            raise ValueError("incomplete frame")

        if state == 'LEN':
            if 48 <= b <= 57:
                if num_digits == 0:
                    digits.append(b)
                    num_digits = 1
                    if b == 48:
                        num_value = 0
                    else:
                        num_value = b - 48
                else:
                    if digits[0] == 48:
                        raise ValueError("leading zero in length")
                    if num_digits >= 5:
                        raise ValueError("length too large")
                    new_val = num_value * 10 + (b - 48)
                    if new_val > 65535:
                        raise ValueError("length too large")
                    num_value = new_val
                    num_digits += 1
                    digits.append(b)
            elif b == 58:
                if num_digits == 0:
                    raise ValueError("missing length")
                count = num_value
                if count > 0:
                    state = 'PAYLOAD'
                    remaining = count
                    payload = bytearray()
                else:
                    state = 'COMMA'
                    payload = bytearray()
            else:
                raise ValueError("invalid length prefix")

        elif state == 'PAYLOAD':
            payload.append(b)
            remaining -= 1
            if remaining == 0:
                state = 'COMMA'

        else:
            if b != 44:
                raise ValueError("missing comma")
            state = 'LEN'
            digits = []
            num_value = 0
            num_digits = 0
            count = 0
            remaining = 0
            payload = bytearray()
            yield bytes(payload)


```python
# logbook.py
import json
import frames


def totals(chunks):
    result = {}

    def no_duplicates(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError(f"duplicate JSON key: {k}")
            d[k] = v
        return d

    for payload in frames.decode(chunks):
        try:
            text = payload.decode('utf-8')
        except UnicodeDecodeError:
            raise ValueError("payload is not valid UTF-8") from None

        try:
            obj = json.loads(text, object_pairs_hook=no_duplicates)
        except json.JSONDecodeError:
            raise ValueError("payload is not valid JSON") from None

        if not isinstance(obj, dict):
            raise ValueError("record must be a JSON object")
        if set(obj.keys()) != {'sensor', 'delta'}:
            raise ValueError("record must have exactly 'sensor' and 'delta'")

        sensor = obj['sensor']
        delta = obj['delta']

        if not isinstance(sensor, str) or not sensor:
            raise ValueError("sensor must be a nonempty string")
        if not isinstance(delta, int) or isinstance(delta, bool):
            raise ValueError("delta must be an integer")

        result[sensor] = result.get(sensor, 0) + delta

    return result
```

---

## code-regression-tests#3 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:81.1s  total:85.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:❌  test_capacity:✅  test_order:✅  test_contracts:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=275, output_tokens=15663, load_s=0.003437982, prompt_eval_s=0.082163, eval_s=85.172968, provider_total_s=85.700761544
- code: 3/4 groups passed · weight: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: missed defect: carry

```python
# test_shipments.py
import unittest
from shipments import plan


class TestShipmentsPlan(unittest.TestCase):
    def test_empty_input_returns_empty_list(self):
        self.assertEqual(plan([], 10, 2), [])

    def test_single_item(self):
        self.assertEqual(plan([("a", 1)], 10, 1), [("a",)])

    def test_weight_boundary_is_inclusive(self):
        self.assertEqual(plan([("a", 5), ("b", 5)], 10, 2), [("a", "b")])

    def test_weight_limit_exceeded_starts_new_batch(self):
        self.assertEqual(plan([("a", 6), ("b", 5)], 10, 2), [("a",), ("b",)])

    def test_next_item_starts_new_batch_after_weight_limit_reached(self):
        self.assertEqual(
            plan([("a", 6), ("b", 4), ("c", 1)], 10, 3),
            [("a", "b"), ("c",)],
        )

    def test_slot_boundary_is_inclusive(self):
        self.assertEqual(plan([("a", 1), ("b", 1)], 10, 2), [("a", "b")])

    def test_slot_limit_exceeded_starts_new_batch(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1)], 10, 2),
            [("a", "b"), ("c",)],
        )

    def test_interacting_constraints_close_batch(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 5)], 5, 2),
            [("a", "b"), ("c",)],
        )

    def test_duplicate_labels_and_pairs_are_preserved(self):
        items = [("x", 1), ("x", 1), ("x", 1)]
        self.assertEqual(plan(items, 2, 2), [("x", "x"), ("x",)])

    def test_items_are_not_sorted_or_reordered(self):
        items = [("z", 1), ("a", 1), ("m", 1)]
        self.assertEqual(plan(items, 10, 3), [("z", "a", "m")])

    def test_input_list_is_unchanged(self):
        items = [("a", 1), ("b", 2), ("a", 1)]
        original = list(items)
        plan(items, 10, 2)
        self.assertEqual(items, original)

    def test_weight_equal_limit_is_valid(self):
        self.assertEqual(plan([("a", 10)], 10, 1), [("a",)])

    def test_invalid_limit_on_empty_input(self):
        bad_values = (0, -1, True, False, 1.0, "10", None)
        for bad in bad_values:
            with self.subTest(bad=bad):
                self.assertRaises(ValueError, plan, [], bad, 1)

    def test_invalid_slots_on_empty_input(self):
        bad_values = (0, -1, True, False, 1.0, "2", None)
        for bad in bad_values:
            with self.subTest(bad=bad):
                self.assertRaises(ValueError, plan, [], 10, bad)

    def test_invalid_weight_in_later_item(self):
        bad_values = (0, -1, True, False, 1.0, "1", None, 11)
        for bad in bad_values:
            with self.subTest(bad=bad):
                self.assertRaises(
                    ValueError,
                    plan,
                    [("a", 1), ("b", bad)],
                    10,
                    2,
                )


if __name__ == "__main__":
    unittest.main()
```

---

## code-batch-fetch#3 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:118.9s  total:120.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:❌
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=298, output_tokens=21619, load_s=0.002946532, prompt_eval_s=0.08664, eval_s=119.744762, provider_total_s=120.212587214
- code: 3/4 groups passed · cancellation: raise TimeoutError from exc_val TimeoutError

```python
# batch.py
import asyncio

async def load_many(fetch, keys, limit=4):
    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    key_list = list(keys)

    distinct_keys = []
    seen = set()
    for k in key_list:
        if k not in seen:
            seen.add(k)
            distinct_keys.append(k)

    sem = asyncio.Semaphore(limit)
    store = {}

    async def run_key(key):
        retried = False
        while True:
            try:
                async with sem:
                    return await fetch(key)
            except TimeoutError:
                if retried:
                    return None
                retried = True
            except Exception:
                return None

    async def task_runner(key):
        store[key] = await run_key(key)

    async with asyncio.TaskGroup() as tg:
        for key in distinct_keys:
            tg.create_task(task_runner(key))

    return [store[k] for k in key_list]
```

---

## code-profile-merge#3 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:178.0s  total:181.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:✅  test_inheritance:❌  test_graph-errors:✅  test_deep-chain:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=465, output_tokens=31569, load_s=0.00278599, prompt_eval_s=0.105205, eval_s=180.493702, provider_total_s=181.083046662
- code: 3/4 groups passed · inheritance: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError

```python
# layers.py
import copy

def _is_delete_marker(value):
    return (isinstance(value, dict) and len(value) == 1 and
            "$delete" in value and value["$delete"] is True)

def overlay(base, changes):
    out = copy.deepcopy(base)
    for key, value in changes.items():
        if _is_delete_marker(value):
            if key in out:
                del out[key]
            continue
        if isinstance(value, dict):
            old = out.get(key)
            if not isinstance(old, dict):
                old = {}
            out[key] = overlay(old, value)
        else:
            out[key] = copy.deepcopy(value)
    return out
```

```python
# profiles.py
from layers import overlay

def _parent_names(spec):
    ext = spec.get("extends")
    if ext is None:
        return []
    if isinstance(ext, list):
        return list(ext)
    return [ext]

def resolve(profiles, name):
    if name not in profiles:
        raise KeyError(name)

    visited = set()
    order = []
    active_path = []
    pos = {}
    stack = []

    def push(node):
        parents = _parent_names(profiles[node])
        pos[node] = len(active_path)
        active_path.append(node)
        stack.append([node, 0, parents])

    push(name)

    while stack:
        frame = stack[-1]
        node = frame[0]
        idx = frame[1]
        parents = frame[2]

        if idx < len(parents):
            parent = parents[idx]
            frame[1] = idx + 1

            if parent not in profiles:
                raise KeyError(parent)

            if parent in pos:
                start = pos[parent]
                path = tuple(active_path[start:] + [parent])
                raise ValueError(path)

            if parent not in visited:
                push(parent)
        else:
            stack.pop()
            active_path.pop()
            del pos[node]
            visited.add(node)
            order.append(node)

    resolved = {}

    for node in order:
        spec = profiles[node]
        base = {}

        for parent in _parent_names(spec):
            base = overlay(base, resolved[parent])

        settings = spec.get("settings", {})
        if settings is None:
            settings = {}

        resolved[node] = overlay(base, settings)

    return resolved[name]
```

---

## code-reservation-ledger#3 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:96.6s  total:100.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:✅  test_rollback:✅  test_validation:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=328, output_tokens=18223, load_s=0.003238572, prompt_eval_s=0.092426, eval_s=100.10363, provider_total_s=100.779300042
- code: 4/4 groups passed

```python
# inventory.py
class Ledger:
    def __init__(self, stock):
        if not isinstance(stock, dict):
            raise ValueError("stock must be a dict")
        self._skus = set()
        self._free = {}
        for sku, count in stock.items():
            if not isinstance(sku, str):
                raise ValueError("SKU must be a string")
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise ValueError("stock count must be a nonnegative integer")
            self._skus.add(sku)
            self._free[sku] = count
        self._holds = {}
        self._history = {}

    def available(self):
        return dict(self._free)

    def apply(self, commands):
        free = dict(self._free)
        holds = {}
        for hid, hold in self._holds.items():
            holds[hid] = {'items': dict(hold['items']), 'active': hold['active']}
        history = dict(self._history)

        for cmd in commands:
            if not isinstance(cmd, tuple) or len(cmd) != 4:
                raise ValueError("invalid command")
            op_id, action, hold_id, items = cmd

            if not isinstance(op_id, str) or not op_id:
                raise ValueError("operation_id must be a nonempty string")
            if action not in ('hold', 'cancel', 'ship'):
                raise ValueError("invalid action")
            if not isinstance(hold_id, str) or not hold_id:
                raise ValueError("hold_id must be a nonempty string")
            if not isinstance(items, dict):
                raise ValueError("items must be a dict")

            if action == 'hold':
                if not items:
                    raise ValueError("hold items must be nonempty")
                for sku, qty in items.items():
                    if sku not in self._skus:
                        raise ValueError("unknown SKU")
                    if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
                        raise ValueError("quantity must be a positive integer")
            else:
                if len(items) != 0:
                    raise ValueError("items must be empty")

            if op_id in history:
                if history[op_id] != (action, hold_id, items):
                    raise ValueError("conflicting operation_id")
                continue

            if action == 'hold':
                if hold_id in holds:
                    raise ValueError("hold_id already used")
                for sku, qty in items.items():
                    if free[sku] < qty:
                        raise ValueError("insufficient free stock")
                for sku, qty in items.items():
                    free[sku] -= qty
                holds[hold_id] = {'items': dict(items), 'active': True}
                history[op_id] = (action, hold_id, dict(items))
            else:
                if hold_id not in holds:
                    raise ValueError("hold not found")
                hold = holds[hold_id]
                if not hold['active']:
                    raise ValueError("hold not active")
                if action == 'cancel':
                    for sku, qty in hold['items'].items():
                        free[sku] += qty
                hold['active'] = False
                history[op_id] = (action, hold_id, {})

        self._free = free
        self._holds = holds
        self._history = history
        return self.available()
```

---

## code-priority-timeline#3 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:110.4s  total:113.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:✅  test_boundaries:✅  test_differential:✅  test_nested:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=317, output_tokens=20420, load_s=0.00316434, prompt_eval_s=0.08849, eval_s=112.653064, provider_total_s=113.066170342
- code: 4/4 groups passed

```python
# revisions.py

def resolve(feed):
    seen = {}
    latest = {}

    for item in feed:
        job, rev, start, end, priority = item
        payload = (start, end, priority)
        key = (job, rev)

        prev = seen.get(key)
        if prev is None:
            seen[key] = payload
        elif prev != payload:
            raise ValueError(f"conflicting payload for {key}")

        cur = latest.get(job)
        if cur is None or rev > cur[0]:
            latest[job] = (rev, payload)

    result = {}
    for job, (_, payload) in latest.items():
        if payload[0] is not None:
            result[job] = (payload[0], payload[1], payload[2])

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

    starts = {}
    ends = {}
    times = set()

    for job, (s, e, p) in resolved.items():
        starts.setdefault(s, []).append(job)
        ends.setdefault(e, []).append(job)
        times.add(s)
        times.add(e)

    active = set()
    heap = []
    spans = []
    sorted_times = sorted(times)

    for i, t in enumerate(sorted_times):
        for job in ends.get(t, ()):
            active.discard(job)

        for job in starts.get(t, ()):
            active.add(job)
            p = resolved[job][2]
            heapq.heappush(heap, (-p, job))

        while heap and heap[0][1] not in active:
            heapq.heappop(heap)

        if i + 1 < len(sorted_times):
            nxt = sorted_times[i + 1]
            if active:
                best = heap[0][1]
                if spans and spans[-1][2] == best and spans[-1][1] == t:
                    spans[-1] = (spans[-1][0], nxt, best)
                else:
                    spans.append((t, nxt, best))

    return spans
```

---

## code-stock-import#3 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  total:185.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_csv:—  test_replays:—  test_nested-rollback:—  test_stream-failure:—
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=length, prompt_tokens=534, output_tokens=32234, load_s=0.003115015, prompt_eval_s=0.105302, eval_s=184.401741, provider_total_s=184.980577983
- code: No complete submission to test

(no answer body)

---

## code-cache-tests#3 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:129.5s  total:139.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_expiry:✅  test_overwrite:❌  test_versions:❌  test_contracts:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=328, output_tokens=24754, load_s=0.003191801, prompt_eval_s=0.091936, eval_s=138.36323, provider_total_s=139.055853792
- code: 2/4 groups passed · overwrite: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: missed defect: old-ttl · versions: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: missed defect: burn

```python
# test_cache.py
import unittest
from cache import Cache

class CacheContractTests(unittest.TestCase):
    def test_absent_get_returns_none(self):
        c = Cache()
        self.assertIsNone(c.get("missing", 0))

    def test_put_get_returns_version_and_value(self):
        c = Cache()
        self.assertIsNone(c.get("k", 0))
        version = c.put("k", 42, 10, None, 0)
        self.assertEqual(version, 1)
        result = c.get("k", 0)
        self.assertEqual(result, (1, 42))

    def test_invalid_ttl_raises_value_error(self):
        bad_values = (True, False, 0, -1, 1.0, "1", None)
        for bad in bad_values:
            with self.subTest(bad=bad):
                c = Cache()
                with self.assertRaises(ValueError):
                    c.put("k", "v", bad, None, 0)
                self.assertIsNone(c.get("k", 0))

    def test_invalid_ttl_preserves_state(self):
        c = Cache()
        c.put("k", "v", 5, None, 0)
        for bad in (True, False, 0, -1, 1.0, "1", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    c.put("k", "other", bad, None, 1)
        self.assertEqual(c.get("k", 4), (1, "v"))

    def test_entry_absent_at_expiry_tick(self):
        c = Cache()
        c.put("k", "v", 5, None, 0)
        self.assertEqual(c.get("k", 4), (1, "v"))
        self.assertIsNone(c.get("k", 5))

    def test_reading_does_not_extend_expiry(self):
        c = Cache()
        c.put("k", "v", 5, None, 0)
        self.assertEqual(c.get("k", 2), (1, "v"))
        self.assertIsNone(c.get("k", 5))

    def test_falsy_values(self):
        values = [None, False, 0, "", [], {}, set()]
        for i, value in enumerate(values):
            with self.subTest(value=repr(value)):
                c = Cache()
                version = c.put(f"k{i}", value, 10, None, 0)
                self.assertEqual(version, 1)
                result = c.get(f"k{i}", 0)
                self.assertEqual(result, (1, value))

    def test_version_increments_on_each_successful_write(self):
        c = Cache()
        v1 = c.put("k", "v1", 10, None, 0)
        self.assertEqual(v1, 1)
        v2 = c.put("k", "v2", 10, 1, 1)
        self.assertEqual(v2, 2)
        result = c.get("k", 1)
        self.assertEqual(result, (2, "v2"))

    def test_expected_none_fails_when_live_entry_exists(self):
        c = Cache()
        c.put("k", "v1", 10, None, 0)
        result = c.put("k", "v2", 10, None, 1)
        self.assertIsNone(result)
        result = c.get("k", 1)
        self.assertEqual(result, (1, "v1"))

    def test_expected_wrong_version_fails(self):
        c = Cache()
        c.put("k", "v1", 10, None, 0)
        result = c.put("k", "v2", 10, 2, 1)
        self.assertIsNone(result)
        result = c.get("k", 1)
        self.assertEqual(result, (1, "v1"))

    def test_expected_match_overwrites(self):
        c = Cache()
        c.put("k", "v1", 10, None, 0)
        version = c.put("k", "v2", 5, 1, 1)
        self.assertEqual(version, 2)
        result = c.get("k", 1)
        self.assertEqual(result, (2, "v2"))

    def test_version_advances_across_expiry(self):
        c = Cache()
        v1 = c.put("k", "v1", 5, None, 0)
        self.assertEqual(v1, 1)
        self.assertEqual(c.get("k", 4), (1, "v1"))
        self.assertIsNone(c.get("k", 5))
        v2 = c.put("k", "v2", 5, None, 5)
        self.assertEqual(v2, 2)
        result = c.get("k", 5)
        self.assertEqual(result, (2, "v2"))
        v3 = c.put("k", "v3", 5, 2, 6)
        self.assertEqual(v3, 3)

    def test_expected_not_current_after_expiry_fails(self):
        c = Cache()
        c.put("k", "v1", 5, None, 0)
        result = c.put("k", "v2", 5, 1, 5)
        self.assertIsNone(result)
        self.assertIsNone(c.get("k", 5))

    def test_failed_conditional_does_not_change_expiry(self):
        c = Cache()
        c.put("k", "v", 10, None, 0)
        result = c.put("k", "other", 1, 99, 5)
        self.assertIsNone(result)
        result = c.get("k", 9)
        self.assertEqual(result, (1, "v"))

    def test_success_sets_expiry_to_now_plus_ttl(self):
        c = Cache()
        c.put("k", "v", 5, None, 2)
        self.assertEqual(c.get("k", 6), (1, "v"))
        self.assertIsNone(c.get("k", 7))

    def test_keys_are_independent(self):
        c = Cache()
        c.put("a", 1, 5, None, 0)
        c.put("b", 2, 10, None, 0)
        v = c.put("a", 10, 5, 1, 1)
        self.assertEqual(v, 2)
        v = c.put("b", 20, 10, 1, 1)
        self.assertEqual(v, 2)
        self.assertEqual(c.get("a", 1), (2, 10))
        self.assertEqual(c.get("b", 1), (2, 20))
        self.assertIsNone(c.get("a", 7))
        self.assertEqual(c.get("b", 7), (2, 20))

    def test_caches_are_independent(self):
        c1 = Cache()
        c2 = Cache()
        c1.put("k", "v", 10, None, 0)
        self.assertIsNone(c2.get("k", 0))
        version = c2.put("k", "v2", 10, None, 0)
        self.assertEqual(version, 1)

if __name__ == '__main__':
    unittest.main()
```

---

## code-wire-resync#3 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  total:186.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:—  test_corruption-and-recovery:—  test_noisy-stream:—  test_bounded-recovery:—
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=length, prompt_tokens=334, output_tokens=32434, load_s=0.002801652, prompt_eval_s=0.091335, eval_s=185.765939, provider_total_s=186.337880433
- code: No complete submission to test

(no answer body)

---

## code-reversible-circuit#3 [flint-1.1:latest]

- model: `flint-1.1:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:159.5s  total:162.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_local-conflicts:✅  test_undo-and-branch:✅  test_graph-oracle:✅  test_large-branches:✅
- Ollama: tag_digest=30fdf40783d20f2dff249039dc7e55afa3121e68d82285824b8224b44460de28, done_reason=stop, prompt_tokens=281, output_tokens=28676, load_s=0.003839697, prompt_eval_s=0.084028, eval_s=161.921658, provider_total_s=162.67984393
- code: 4/4 groups passed

```python
# circuit.py
class Circuit:
    def __init__(self, n):
        self.n = n
        self.parent = list(range(n))
        self.size = [1] * n
        self.parity = [0] * n
        self.bad = [0] * n
        self.stack = []

    def find(self, x):
        parent = self.parent
        parity = self.parity
        cur = x
        acc = 0
        while parent[cur] != cur:
            acc ^= parity[cur]
            cur = parent[cur]
        return cur, acc

    def push(self, a, b, bit):
        ra, xa = self.find(a)
        rb, xb = self.find(b)

        if ra == rb:
            if (xa ^ xb) != bit:
                self.bad[ra] += 1
                self.stack.append(('bad', ra))
            else:
                self.stack.append(('none',))
        else:
            if self.size[ra] < self.size[rb]:
                child = ra
                parent_root = rb
            else:
                child = rb
                parent_root = ra

            p = bit ^ xa ^ xb
            old_size_parent = self.size[parent_root]
            old_bad_parent = self.bad[parent_root]

            self.parent[child] = parent_root
            self.parity[child] = p
            self.size[parent_root] = old_size_parent + self.size[child]
            self.bad[parent_root] = old_bad_parent + self.bad[child]

            self.stack.append(('union', child, parent_root, old_size_parent, old_bad_parent))

    def pop(self):
        if not self.stack:
            raise IndexError

        rec = self.stack.pop()

        if rec[0] == 'bad':
            root = rec[1]
            self.bad[root] -= 1
        elif rec[0] == 'union':
            _, child, parent_root, old_size_parent, old_bad_parent = rec
            self.parent[child] = child
            self.parity[child] = 0
            self.size[parent_root] = old_size_parent
            self.bad[parent_root] = old_bad_parent

    def relation(self, a, b):
        ra, xa = self.find(a)
        rb, xb = self.find(b)

        if ra != rb:
            return None

        if self.bad[ra] > 0:
            return -1

        return xa ^ xb
```

---

## code-chip-maze [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  total:210.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:—  test_ties-and-validation:—  test_exhaustive-routes:—  test_large-maps:—
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=length, prompt_tokens=283, output_tokens=32485, load_s=0.00327808, prompt_eval_s=0.406671, eval_s=210.127986, provider_total_s=210.64558128
- code: No complete submission to test

(no answer body)

---

## code-build-schedule [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:92.7s  total:96.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=321, output_tokens=14620, load_s=0.002921222, prompt_eval_s=0.445287, eval_s=95.841617, provider_total_s=96.522825259
- code: 4/4 groups passed

# scheduler.py
import heapq
from collections import deque


def schedule(jobs, workers):
    """Schedule jobs on a fixed number of workers using a static priority policy.

    Args:
        jobs: dict mapping job name to (duration, prerequisites).
        workers: integer number of workers (must be >= 1).

    Returns:
        list of (job_name, worker_id, start_tick, finish_tick) in start order.

    Raises:
        ValueError: if workers < 1, a dependency is missing, or a cycle exists.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")

    # ------------------------------------------------------------------
    # Build dependency graph, validating prerequisites and deduplicating.
    # ------------------------------------------------------------------
    prereqs = {}
    dependents = {name: [] for name in jobs}
    for name, value in jobs.items():
        duration, dep_list = value
        seen = set()
        unique_deps = []
        for dep in dep_list:
            if dep not in seen:
                seen.add(dep)
                unique_deps.append(dep)
                if dep not in jobs:
                    raise ValueError(f"missing dependency: {dep!r}")
        prereqs[name] = unique_deps
        for dep in unique_deps:
            dependents[dep].append(name)

    # ------------------------------------------------------------------
    # Topological sort (Kahn) to detect cycles and obtain an order.
    # ------------------------------------------------------------------
    in_degree = {name: len(prereqs[name]) for name in jobs}
    topo_order = []
    queue = deque(name for name in jobs if in_degree[name] == 0)
    while queue:
        node = queue.popleft()
        topo_order.append(node)
        for dependent in dependents[node]:
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:
                queue.append(dependent)

    if len(topo_order) != len(jobs):
        raise ValueError("cycle detected in job dependencies")

    # ------------------------------------------------------------------
    # Static priority: longest path to a sink, including own duration.
    # Process in reverse topological order so dependents are known first.
    # ------------------------------------------------------------------
    priority = {}
    for name in reversed(topo_order):
        best = 0
        for dependent in dependents[name]:
            if priority[dependent] > best:
                best = priority[dependent]
        priority[name] = jobs[name][0] + best

    # ------------------------------------------------------------------
    # Discrete-event simulation.
    # ------------------------------------------------------------------
    remaining = {name: len(prereqs[name]) for name in jobs}

    # Ready queue: (-priority, name) -> highest priority, then lexicographic.
    ready = []
    for name in jobs:
        if remaining[name] == 0:
            heapq.heappush(ready, (-priority[name], name))

    # Events: (finish_time, job_name, worker_id)
    events = []
    free_workers = list(range(workers))
    heapq.heapify(free_workers)

    results = []
    current_time = 0

    while ready or events:
        # 1. Process every completion that happens at current_time.
        while events and events[0][0] == current_time:
            _, job_name, worker_id = heapq.heappop(events)
            heapq.heappush(free_workers, worker_id)
            for dependent in dependents[job_name]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    heapq.heappush(ready, (-priority[dependent], dependent))

        # 2. Fill every free worker with the best ready job.
        while free_workers and ready:
            worker_id = heapq.heappop(free_workers)
            _, job_name = heapq.heappop(ready)
            duration = jobs[job_name][0]
            start = current_time
            finish = start + duration
            results.append((job_name, worker_id, start, finish))
            heapq.heappush(events, (finish, job_name, worker_id))

        # 3. Advance to the next completion, or finish if nothing is running.
        if events:
            current_time = events[0][0]
        else:
            break

    return results

---

## code-stream-log [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:188.6s  total:192.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_errors:✅  test_streaming:❌  test_integration:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=353, output_tokens=26068, load_s=0.003040892, prompt_eval_s=0.459423, eval_s=191.555876, provider_total_s=192.174065445
- code: 3/4 groups passed · split by filename comments · streaming: raise AssertionError("read too far") AssertionError: read too far

# frames.py

def decode(chunks):
    """Yield payloads from a streaming iterable of bytes chunks.

    Each frame is an ASCII decimal byte count (0-65535, no leading zeros
    except 0 itself), a colon, exactly that many arbitrary bytes, and a
    comma.  Malformed or incomplete input raises ValueError.
    """
    state = "LEN"
    length_digits = bytearray()
    count = 0
    payload = bytearray()
    remaining = 0

    for chunk in chunks:
        for b in chunk:
            if state == "LEN":
                if b == 58:  # ':'
                    if not length_digits:
                        raise ValueError("empty length prefix")
                    if len(length_digits) > 1 and length_digits[0] == 48:
                        raise ValueError("leading zero in length prefix")
                    count = int(bytes(length_digits))
                    if count > 65535:
                        raise ValueError("length prefix out of range")
                    length_digits.clear()
                    if count == 0:
                        state = "COMMA"
                    else:
                        state = "PAYLOAD"
                        remaining = count
                        payload.clear()
                elif 48 <= b <= 57:  # '0'-'9'
                    length_digits.append(b)
                    if len(length_digits) > 1 and length_digits[0] == 48:
                        raise ValueError("leading zero in length prefix")
                    if len(length_digits) > 5:
                        raise ValueError("length prefix too long")
                else:
                    raise ValueError("invalid byte in length prefix")
            elif state == "PAYLOAD":
                payload.append(b)
                remaining -= 1
                if remaining == 0:
                    state = "COMMA"
            elif state == "COMMA":
                if b == 44:  # ','
                    yield bytes(payload)
                    payload.clear()
                    state = "LEN"
                    length_digits.clear()
                else:
                    raise ValueError("expected comma after payload")

    if state == "LEN":
        if length_digits:
            raise ValueError("incomplete input")
    else:
        raise ValueError("incomplete input")


# logbook.py

import json

from frames import decode


def _reject_duplicate_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def totals(chunks):
    """Return a dict mapping each sensor to the sum of its deltas.

    Each frame payload must be UTF-8 JSON with exactly the keys 'sensor'
    (nonempty string) and 'delta' (integer, not bool).  Duplicate JSON
    keys are rejected.  The input stream is processed incrementally.
    """
    result = {}
    for payload in decode(chunks):
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("payload is not valid UTF-8") from exc

        try:
            obj = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
        except ValueError:
            raise

        if not isinstance(obj, dict):
            raise ValueError("payload is not a JSON object")

        if set(obj.keys()) != {"sensor", "delta"}:
            raise ValueError("payload must have exactly 'sensor' and 'delta'")

        sensor = obj["sensor"]
        delta = obj["delta"]

        if not isinstance(sensor, str) or not sensor:
            raise ValueError("'sensor' must be a nonempty string")

        if not isinstance(delta, int) or isinstance(delta, bool):
            raise ValueError("'delta' must be an integer")

        result[sensor] = result.get(sensor, 0) + delta

    return result

---

## code-regression-tests [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:83.5s  total:89.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:❌  test_capacity:✅  test_order:✅  test_contracts:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=303, output_tokens=15232, load_s=0.002990177, prompt_eval_s=0.316581, eval_s=88.983557, provider_total_s=89.506384902
- code: 3/4 groups passed · weight: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: missed defect: carry

# test_shipments.py

import unittest

from shipments import plan


class TestShipmentsPlan(unittest.TestCase):

    # ---- Validation ----

    def test_empty_input_returns_empty_list(self):
        self.assertEqual(plan([], 10, 5), [])

    def test_invalid_limit_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([], 0, 1)
        with self.assertRaises(ValueError):
            plan([], -1, 1)
        with self.assertRaises(ValueError):
            plan([], 1.5, 1)
        with self.assertRaises(ValueError):
            plan([], "1", 1)
        with self.assertRaises(ValueError):
            plan([], True, 1)

    def test_invalid_slots_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([], 1, 0)
        with self.assertRaises(ValueError):
            plan([], 1, -1)
        with self.assertRaises(ValueError):
            plan([], 1, 1.5)
        with self.assertRaises(ValueError):
            plan([], 1, "1")
        with self.assertRaises(ValueError):
            plan([], 1, True)

    def test_invalid_weight_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", 0)], 10, 1)
        with self.assertRaises(ValueError):
            plan([("a", -1)], 10, 1)
        with self.assertRaises(ValueError):
            plan([("a", 1.5)], 10, 1)
        with self.assertRaises(ValueError):
            plan([("a", "1")], 10, 1)
        with self.assertRaises(ValueError):
            plan([("a", True)], 10, 1)

    def test_weight_above_limit_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", 11)], 10, 1)
        with self.assertRaises(ValueError):
            plan([("a", 1), ("b", 11)], 10, 1)

    # ---- Packing ----

    def test_single_item(self):
        self.assertEqual(plan([("a", 1)], 10, 5), [("a",)])

    def test_multiple_items_fit_one_batch(self):
        self.assertEqual(
            plan([("a", 1), ("b", 2), ("c", 3)], 10, 10),
            [("a", "b", "c")],
        )

    def test_weight_limit_exact_fit(self):
        self.assertEqual(plan([("a", 5), ("b", 5)], 10, 10), [("a", "b")])

    def test_weight_limit_exceeded_starts_new_batch(self):
        self.assertEqual(
            plan([("a", 6), ("b", 5)], 10, 10),
            [("a",), ("b",)],
        )

    def test_slots_limit_exact_fit(self):
        self.assertEqual(plan([("a", 1), ("b", 1)], 10, 2), [("a", "b")])

    def test_slots_limit_exceeded_starts_new_batch(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1)], 10, 2),
            [("a", "b"), ("c",)],
        )

    def test_one_slot_per_batch(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1)], 10, 1),
            [("a",), ("b",), ("c",)],
        )

    # ---- Interacting constraints ----

    def test_interacting_weight_and_slots_limits(self):
        self.assertEqual(
            plan([("a", 2), ("b", 2), ("c", 2)], 5, 2),
            [("a", "b"), ("c",)],
        )

    def test_slots_limit_closes_batch_when_weight_fits(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1)], 100, 2),
            [("a", "b"), ("c",)],
        )

    def test_weight_limit_closes_batch_when_slots_available(self):
        self.assertEqual(
            plan([("a", 6), ("b", 1)], 6, 10),
            [("a",), ("b",)],
        )

    # ---- Order and content ----

    def test_packing_follows_arrival_order(self):
        self.assertEqual(
            plan([("b", 1), ("a", 1), ("c", 1)], 10, 10),
            [("b", "a", "c")],
        )

    def test_no_sorting_or_reordering(self):
        items = [("a", 5), ("b", 1), ("c", 5)]
        self.assertEqual(
            plan(items, 6, 10),
            [("a", "b"), ("c",)],
        )

    def test_all_items_present_exactly_once(self):
        items = [("a", 1), ("b", 2), ("c", 3), ("d", 4)]
        result = plan(items, 100, 100)
        flattened = [label for batch in result for label in batch]
        self.assertEqual(flattened, ["a", "b", "c", "d"])

    def test_returns_list_of_nonempty_tuples(self):
        result = plan([("a", 1), ("b", 2)], 10, 10)
        self.assertIsInstance(result, list)
        for batch in result:
            self.assertIsInstance(batch, tuple)
            self.assertGreater(len(batch), 0)

    # ---- Duplicates ----

    def test_duplicate_labels_are_distinct_items(self):
        self.assertEqual(
            plan([("a", 1), ("a", 1), ("a", 1)], 2, 3),
            [("a", "a"), ("a",)],
        )

    def test_duplicate_pairs_handled(self):
        self.assertEqual(plan([("a", 1), ("a", 1)], 10, 10), [("a", "a")])

    # ---- Input preservation ----

    def test_input_list_not_mutated(self):
        items = [("a", 1), ("b", 2), ("c", 3)]
        original = list(items)
        plan(items, 10, 10)
        self.assertEqual(items, original)

    def test_input_pairs_not_mutated(self):
        items = [("a", 1), ("b", 2)]
        original = list(items)
        plan(items, 10, 10)
        self.assertEqual(items, original)


if __name__ == "__main__":
    unittest.main()

---

## code-batch-fetch [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:95.2s  total:96.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=328, output_tokens=12920, load_s=0.003740777, prompt_eval_s=0.34043, eval_s=95.920356, provider_total_s=96.428520652
- code: 4/4 groups passed

# batch.py
import asyncio

async def load_many(fetch, keys, limit=4):
    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    keys_list = list(keys)

    key_to_indices = {}
    for index, key in enumerate(keys_list):
        key_to_indices.setdefault(key, []).append(index)

    distinct_keys = list(key_to_indices)

    semaphore = asyncio.Semaphore(limit)

    async def fetch_one(key):
        async with semaphore:
            try:
                try:
                    value = await fetch(key)
                except TimeoutError:
                    value = await fetch(key)
                return value
            except Exception:
                return None

    tasks = [asyncio.create_task(fetch_one(key)) for key in distinct_keys]

    try:
        task_results = await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise

    result_map = dict(zip(distinct_keys, task_results))
    return [result_map[key] for key in keys_list]

---

## code-profile-merge [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:196.4s  total:198.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:✅  test_inheritance:✅  test_graph-errors:✅  test_deep-chain:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=497, output_tokens=27891, load_s=0.003143867, prompt_eval_s=0.586888, eval_s=197.598612, provider_total_s=198.356420083
- code: 4/4 groups passed · split by filename comments

# layers.py
import copy


def overlay(base, changes):
    base_dict = base if isinstance(base, dict) else {}
    out = copy.deepcopy(base_dict)
    for key, value in changes.items():
        if (
            isinstance(value, dict)
            and len(value) == 1
            and "$delete" in value
            and value["$delete"] is True
        ):
            out.pop(key, None)
        elif isinstance(value, dict):
            out[key] = overlay(out.get(key, {}), value)
        else:
            out[key] = copy.deepcopy(value)
    return out

# profiles.py
from layers import overlay


def resolve(profiles, name):
    if name not in profiles:
        raise KeyError(name)

    state = {}
    order = []
    path = []
    stack = [(name, 0)]

    while stack:
        current, idx = stack[-1]

        spec = profiles[current]
        extends = spec.get("extends")
        if extends is None:
            parents = []
        elif isinstance(extends, str):
            parents = [extends]
        elif isinstance(extends, list):
            parents = extends
        else:
            parents = []

        if idx == 0:
            if current in path:
                pos = path.index(current)
                raise ValueError(tuple(path[pos:] + [current]))
            state[current] = "visiting"
            path.append(current)

            for p in parents:
                if p not in profiles:
                    raise KeyError(p)

        if idx < len(parents):
            parent = parents[idx]
            if state.get(parent) == "done":
                stack[-1] = (current, idx + 1)
                continue
            if parent in path:
                pos = path.index(parent)
                raise ValueError(tuple(path[pos:] + [parent]))
            stack[-1] = (current, idx + 1)
            stack.append((parent, 0))
        else:
            stack.pop()
            path.pop()
            state[current] = "done"
            order.append(current)

    result = {}
    for profile_name in order:
        spec = profiles[profile_name]
        result = overlay(result, spec.get("settings", {}))
    return result

---

## code-reservation-ledger [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  total:250.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:—  test_replay:—  test_rollback:—  test_validation:—
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=length, prompt_tokens=360, output_tokens=32408, load_s=0.002693759, prompt_eval_s=0.334265, eval_s=250.033061, provider_total_s=250.586819789
- code: No complete submission to test

(no answer body)

---

## code-priority-timeline [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:124.7s  total:128.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:✅  test_boundaries:✅  test_differential:✅  test_nested:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=348, output_tokens=21199, load_s=0.0028542, prompt_eval_s=0.326864, eval_s=127.673375, provider_total_s=128.243100065
- code: 4/4 groups passed · split by filename comments

# revisions.py

def resolve(feed):
    """Resolve a feed to the latest payload per job.

    Args:
        feed: Iterable of (job, revision, start, end, priority) tuples.
              Delete events have None for start, end, and priority.

    Returns:
        dict mapping job -> (start, end, priority) for the highest revision,
        omitting jobs whose latest event deletes them.

    Raises:
        ValueError: If any (job, revision) has two different payloads.
    """
    seen = {}
    latest = {}

    for event in feed:
        job, revision, start, end, priority = event
        key = (job, revision)
        payload = (start, end, priority)

        if key in seen:
            if seen[key] != payload:
                raise ValueError(
                    f"Conflicting payloads for {key}: {seen[key]!r} vs {payload!r}"
                )
        else:
            seen[key] = payload

        current = latest.get(job)
        if current is None or revision > current[0]:
            latest[job] = (revision, start, end, priority)

    result = {}
    for job, (revision, start, end, priority) in latest.items():
        if start is None:  # Delete event
            continue
        result[job] = (start, end, priority)

    return result


# timeline.py

import heapq

from revisions import resolve


def assign(feed):
    """Assign winners for every occupied span in the feed.

    Args:
        feed: Iterable of (job, revision, start, end, priority) tuples.

    Returns:
        list of (start, end, job) tuples in time order, coalescing adjacent
        spans of the same winner and omitting idle gaps.
    """
    resolved = resolve(feed)

    if not resolved:
        return []

    # Build sweep events: (time, is_start, job, priority)
    # At the same time, end events (is_start=False) sort before start events
    # (is_start=True) so half-open intervals [start, end) are correct.
    events = []
    for job, (start, end, priority) in resolved.items():
        events.append((start, True, job, priority))
        events.append((end, False, job, priority))

    events.sort(key=lambda e: (e[0], e[1]))

    active = {}  # job -> priority
    heap = []  # (-priority, job): max priority, min job name tie-break

    result = []
    prev_time = None
    prev_winner = None
    i = 0
    n = len(events)

    while i < n:
        time = events[i][0]

        # Process all events at this time
        while i < n and events[i][0] == time:
            _, is_start, job, priority = events[i]
            if is_start:
                active[job] = priority
                heapq.heappush(heap, (-priority, job))
            else:
                active.pop(job, None)
            i += 1

        # Remove inactive jobs from the top of the heap
        while heap and heap[0][1] not in active:
            heapq.heappop(heap)

        # Determine the current winner
        winner = heap[0][1] if heap else None

        # Emit the span from prev_time to time if there was a winner
        if prev_time is not None and time > prev_time and prev_winner is not None:
            if (
                result
                and result[-1][2] == prev_winner
                and result[-1][1] == prev_time
            ):
                # Coalesce with the previous span
                result[-1] = (result[-1][0], time, prev_winner)
            else:
                result.append((prev_time, time, prev_winner))

        prev_time = time
        prev_winner = winner

    return result

---

## code-stock-import [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:194.9s  total:197.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_csv:✅  test_replays:✅  test_nested-rollback:❌  test_stream-failure:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=573, output_tokens=28064, load_s=0.002855963, prompt_eval_s=0.714512, eval_s=196.626611, provider_total_s=197.541157507
- code: 3/4 groups passed · split by filename comments · nested-rollback: ^^^^^^^^^^^^ AttributeError: 'sqlite3.Connection' object has no attribute 'savepoint'

# rows.py
import csv
import re

_DELTA_RE = re.compile(r'[+-]?[0-9]{1,6}')

def events(lines):
    reader = csv.reader(lines, dialect='excel')
    try:
        header = next(reader)
    except StopIteration:
        raise ValueError("missing header") from None
    except csv.Error as exc:
        raise ValueError("malformed CSV") from exc

    if header != ['event', 'sku', 'delta']:
        raise ValueError("invalid header")

    try:
        for row in reader:
            if len(row) != 3:
                raise ValueError("expected exactly three fields")
            event, sku, delta_text = row
            if not event:
                raise ValueError("event must be nonempty")
            if not sku:
                raise ValueError("sku must be nonempty")
            if not _DELTA_RE.fullmatch(delta_text):
                raise ValueError("invalid delta")
            delta = int(delta_text)
            if delta == 0:
                raise ValueError("delta must be nonzero")
            yield event, sku, delta
    except csv.Error as exc:
        raise ValueError("malformed CSV") from exc

# stock.py
from rows import events

def ingest(db, lines):
    count = 0
    in_transaction = db.in_transaction
    savepoint = None
    if in_transaction:
        savepoint = db.savepoint("ingest")

    try:
        for event, sku, delta in events(iter(lines)):
            row = db.execute(
                "SELECT sku, delta FROM log WHERE event = ?", (event,)
            ).fetchone()
            if row is not None:
                if row[0] == sku and row[1] == delta:
                    continue
                raise ValueError(f"conflicting replay for event {event!r}")
            db.execute(
                "INSERT INTO log (event, sku, delta) VALUES (?, ?, ?)",
                (event, sku, delta),
            )
            row = db.execute(
                "SELECT qty FROM stock WHERE sku = ?", (sku,)
            ).fetchone()
            if row is None:
                new_qty = delta
            else:
                new_qty = row[0] + delta
            if new_qty < 0:
                raise ValueError(f"negative quantity for sku {sku!r}")
            if row is None:
                db.execute(
                    "INSERT INTO stock (sku, qty) VALUES (?, ?)",
                    (sku, new_qty),
                )
            else:
                db.execute(
                    "UPDATE stock SET qty = ? WHERE sku = ?",
                    (new_qty, sku),
                )
            count += 1
    except Exception:
        if savepoint is not None:
            savepoint.rollback()
        else:
            db.rollback()
        raise
    else:
        if not in_transaction:
            try:
                db.commit()
            except Exception:
                db.rollback()
                raise
    return count

---

## code-cache-tests [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:161.1s  total:172.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_expiry:✅  test_overwrite:✅  test_versions:✅  test_contracts:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=355, output_tokens=26419, load_s=0.002908563, prompt_eval_s=0.335745, eval_s=171.595952, provider_total_s=172.17029493
- code: 4/4 groups passed

# test_cache.py
import unittest

from cache import Cache


class TestCache(unittest.TestCase):
    def setUp(self):
        # Each test gets a fresh, empty, independent cache.
        self.cache = Cache()

    def test_get_missing_key_returns_none(self):
        self.assertIsNone(self.cache.get("missing", now=0))

    def test_put_returns_version_one_and_get_returns_it(self):
        version = self.cache.put("k", "v", ttl=10, expected=None, now=0)
        self.assertEqual(version, 1)
        self.assertEqual(self.cache.get("k", now=0), (1, "v"))
        self.assertEqual(self.cache.get("k", now=5), (1, "v"))

    def test_entry_is_absent_at_expiry_tick(self):
        # ttl=5, now=0  -> expiry == 5
        self.cache.put("k", "v", ttl=5, expected=None, now=0)
        self.assertEqual(self.cache.get("k", now=4), (1, "v"))
        self.assertIsNone(self.cache.get("k", now=5))  # expiry tick: already absent
        self.assertIsNone(self.cache.get("k", now=6))

    def test_reading_never_changes_expiry(self):
        # ttl=5, now=0  -> expiry == 5
        self.cache.put("k", "v", ttl=5, expected=None, now=0)
        self.assertEqual(self.cache.get("k", now=4), (1, "v"))
        self.assertEqual(self.cache.get("k", now=4), (1, "v"))
        self.assertIsNone(self.cache.get("k", now=5))  # still absent at the expiry tick

    def test_successful_overwrite_increments_version(self):
        self.assertEqual(self.cache.put("k", "v1", ttl=100, expected=None, now=0), 1)
        self.assertEqual(self.cache.put("k", "v2", ttl=100, expected=1, now=1), 2)
        self.assertEqual(self.cache.put("k", "v3", ttl=100, expected=2, now=2), 3)
        self.assertEqual(self.cache.get("k", now=2), (3, "v3"))

    def test_conditional_write_matching_expected_succeeds(self):
        self.assertEqual(self.cache.put("k", "v1", ttl=100, expected=None, now=0), 1)
        self.assertEqual(self.cache.put("k", "v2", ttl=100, expected=1, now=1), 2)
        self.assertEqual(self.cache.get("k", now=1), (2, "v2"))

    def test_conditional_write_wrong_expected_fails_and_is_unchanged(self):
        self.assertEqual(self.cache.put("k", "v1", ttl=100, expected=None, now=0), 1)
        self.assertIsNone(self.cache.put("k", "v2", ttl=100, expected=99, now=1))
        self.assertEqual(self.cache.get("k", now=1), (1, "v1"))

    def test_conditional_write_none_with_live_entry_fails(self):
        self.assertEqual(self.cache.put("k", "v1", ttl=100, expected=None, now=0), 1)
        self.assertIsNone(self.cache.put("k", "v2", ttl=100, expected=None, now=1))
        self.assertEqual(self.cache.get("k", now=1), (1, "v1"))

    def test_conditional_write_int_expected_with_no_live_entry_fails(self):
        # ttl=1, now=0 -> expiry == 1
        self.assertEqual(self.cache.put("k", "v1", ttl=1, expected=None, now=0), 1)
        self.assertIsNone(self.cache.get("k", now=1))  # expired
        # No current live version, so an integer expected cannot match.
        self.assertIsNone(self.cache.put("k", "v2", ttl=10, expected=1, now=1))
        self.assertIsNone(self.cache.get("k", now=1))
        # expected None still succeeds because no live entry exists.
        self.assertEqual(self.cache.put("k", "v2", ttl=10, expected=None, now=1), 2)
        self.assertEqual(self.cache.get("k", now=1), (2, "v2"))

    def test_version_advances_by_one_per_successful_write_even_across_expiry(self):
        # now=0, ttl=1 -> expiry=1
        self.assertEqual(self.cache.put("k", "v1", ttl=1, expected=None, now=0), 1)
        self.assertIsNone(self.cache.get("k", now=1))  # expired at the tick
        # No live entry -> next version is 2.
        self.assertEqual(self.cache.put("k", "v2", ttl=1, expected=None, now=1), 2)
        self.assertIsNone(self.cache.get("k", now=2))  # expired at the tick (expiry=2)
        self.assertEqual(self.cache.put("k", "v3", ttl=1, expected=None, now=2), 3)
        self.assertIsNone(self.cache.get("k", now=3))  # expired at the tick (expiry=3)
        self.assertEqual(self.cache.put("k", "v4", ttl=1, expected=None, now=3), 4)
        self.assertEqual(self.cache.get("k", now=3), (4, "v4"))  # 3 < 4, live

    def test_overwrite_replaces_value_and_expiry(self):
        # now=0, ttl=10 -> expiry=10
        self.assertEqual(self.cache.put("k", "v1", ttl=10, expected=None, now=0), 1)
        # now=5, ttl=3 -> expiry=8, replaces v1
        self.assertEqual(self.cache.put("k", "v2", ttl=3, expected=1, now=5), 2)
        self.assertEqual(self.cache.get("k", now=7), (2, "v2"))  # live (7 < 8)
        self.assertIsNone(self.cache.get("k", now=8))  # expiry tick
        # The old entry would have lived until 10; the overwrite governs.
        self.assertIsNone(self.cache.get("k", now=9))

    def test_falsy_values_are_supported(self):
        version = None
        for now, value in enumerate([None, 0, "", False, [], {}]):
            if version is None:
                version = self.cache.put("k", value, ttl=100, expected=None, now=now)
            else:
                version = self.cache.put("k", value, ttl=100, expected=version, now=now)
            self.assertEqual(version, now + 1)
            self.assertEqual(self.cache.get("k", now=now), (version, value))

    def test_none_value_distinguishable_from_absent_key(self):
        self.assertEqual(self.cache.put("k", None, ttl=100, expected=None, now=0), 1)
        # Present key holding None returns a tuple, not None.
        self.assertEqual(self.cache.get("k", now=0), (1, None))
        # Absent key returns None.
        self.assertIsNone(self.cache.get("missing", now=0))

    def test_ttl_must_be_positive_builtin_integer_excluding_bool(self):
        invalid_ttls = [0, -1, True, False, 1.5, "10", None, [1, 2]]
        for ttl in invalid_ttls:
            with self.subTest(ttl=ttl):
                with self.assertRaises(ValueError):
                    self.cache.put("k", "v", ttl=ttl, expected=None, now=0)
        # All invalid attempts left the cache empty.
        self.assertIsNone(self.cache.get("k", now=0))
        # A valid ttl still works.
        self.assertEqual(self.cache.put("k", "v", ttl=1, expected=None, now=0), 1)
        self.assertEqual(self.cache.get("k", now=0), (1, "v"))

    def test_invalid_ttl_leaves_state_unchanged_and_is_checked_first(self):
        self.assertEqual(self.cache.put("k", "v1", ttl=100, expected=None, now=0), 1)
        # ttl is validated before the expected/version logic.
        with self.assertRaises(ValueError):
            self.cache.put("k", "v2", ttl=0, expected=None, now=1)
        with self.assertRaises(ValueError):
            self.cache.put("k", "v2", ttl=False, expected=99, now=2)
        # State unchanged: original live entry still at version 1.
        self.assertEqual(self.cache.get("k", now=2), (1, "v1"))
        # A valid conditional write still works.
        self.assertEqual(self.cache.put("k", "v2", ttl=100, expected=1, now=3), 2)
        self.assertEqual(self.cache.get("k", now=3), (2, "v2"))

    def test_different_keys_are_independent(self):
        # now = 0
        self.assertEqual(self.cache.put("a", 1, ttl=100, expected=None, now=0), 1)
        self.assertEqual(self.cache.put("b", 2, ttl=1, expected=None, now=0), 1)  # expiry == 1
        # now = 1
        self.assertEqual(self.cache.get("a", now=1), (1, 1))   # a still live
        self.assertIsNone(self.cache.get("b", now=1))          # b expired at the tick
        # now = 2
        self.assertEqual(self.cache.put("a", 10, ttl=100, expected=1, now=2), 2)
        self.assertEqual(self.cache.get("a", now=2), (2, 10))
        self.assertIsNone(self.cache.get("b", now=2))          # b still absent
        # b's version counter is intact across expiry.
        # now = 3
        self.assertEqual(self.cache.put("b", 3, ttl=100, expected=None, now=3), 2)
        self.assertEqual(self.cache.get("b", now=3), (2, 3))

    def test_versions_start_at_one_per_key(self):
        self.assertEqual(self.cache.put("x", 1, ttl=100, expected=None, now=0), 1)
        self.assertEqual(self.cache.put("y", 2, ttl=100, expected=None, now=0), 1)
        self.assertEqual(self.cache.get("x", now=0), (1, 1))
        self.assertEqual(self.cache.get("y", now=0), (1, 2))

    def test_conditional_write_tracks_current_live_version(self):
        # now = 0
        self.assertEqual(self.cache.put("k", "v1", ttl=100, expected=None, now=0), 1)
        # now = 1
        self.assertEqual(self.cache.put("k", "v2", ttl=100, expected=1, now=1), 2)
        # A stale expected (old version) is rejected.
        self.assertIsNone(self.cache.put("k", "v3", ttl=100, expected=1, now=2))
        self.assertEqual(self.cache.get("k", now=2), (2, "v2"))
        # The current live version is accepted.
        self.assertEqual(self.cache.put("k", "v3", ttl=100, expected=2, now=2), 3)
        self.assertEqual(self.cache.get("k", now=2), (3, "v3"))


if __name__ == "__main__":
    unittest.main()

---

## code-wire-resync [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:98.7s  total:102.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_corruption-and-recovery:✅  test_noisy-stream:✅  test_bounded-recovery:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=367, output_tokens=15629, load_s=0.003231319, prompt_eval_s=0.367795, eval_s=102.062827, provider_total_s=102.670240263
- code: 4/4 groups passed

# wire.py
```python
class Decoder:
    """Continuous-stream decoder for a HDLC-like wire protocol.

    Frames are delimited by 0x7E.  A closing delimiter doubles as the
    opening delimiter for the next candidate.  Inside a candidate,
    0x7D escapes the following byte: 0x7D 0x5D -> 0x7D and
    0x7D 0x5E -> 0x7E.  Any other escape is invalid.

    A valid unescaped candidate is:
        [length_lo, length_hi, payload (length bytes), checksum]
    where length is little-endian (0..4096) and the sum of all
    unescaped bytes is divisible by 256.
    """

    _DELIMITER = 0x7E
    _ESCAPE = 0x7D
    _ESCAPE_7D = 0x5D
    _ESCAPE_7E = 0x5E
    _MAX_PAYLOAD = 4096
    # Bound the buffer so malformed, unterminated candidates retain
    # well under 1 MiB of allocations.
    _MAX_BUFFER = 512 * 1024

    def __init__(self) -> None:
        self._state = "LOOKING"
        self._buffer: bytearray = bytearray()
        self._pending: list[bytes] = []

    def feed(self, chunk: bytes) -> list[bytes]:
        """Feed raw bytes and return completed payloads in order."""
        for byte in chunk:
            if self._state == "LOOKING":
                if byte == self._DELIMITER:
                    self._state = "IN_CANDIDATE"
                    self._buffer = bytearray()
            else:
                if byte == self._DELIMITER:
                    # Closing delimiter doubles as the next opening delimiter.
                    if len(self._buffer) <= self._MAX_BUFFER:
                        self._process_candidate(self._buffer)
                    self._buffer = bytearray()
                else:
                    self._buffer.append(byte)
                    if len(self._buffer) > self._MAX_BUFFER:
                        # Drop the overlong malformed candidate and recover.
                        self._buffer = bytearray()

        result = self._pending
        self._pending = []
        return result

    def _process_candidate(self, raw: bytearray) -> None:
        """Unescape and validate one candidate; store its payload if valid."""
        # Unescape: 7D 5D -> 7D, 7D 5E -> 7E.  Any other escape is invalid.
        unescaped = bytearray()
        i = 0
        n = len(raw)
        while i < n:
            b = raw[i]
            if b == self._ESCAPE:
                if i + 1 >= n:
                    return  # dangling escape byte
                nb = raw[i + 1]
                if nb == self._ESCAPE_7D:
                    unescaped.append(self._ESCAPE)
                    i += 2
                elif nb == self._ESCAPE_7E:
                    unescaped.append(self._DELIMITER)
                    i += 2
                else:
                    return  # invalid escape sequence
            else:
                unescaped.append(b)
                i += 1

        # Frame: [length_lo, length_hi, payload (length bytes), checksum]
        if len(unescaped) < 3:
            return
        length = unescaped[0] | (unescaped[1] << 8)
        if length > self._MAX_PAYLOAD:
            return
        if len(unescaped) != length + 3:
            return

        # Checksum over all unescaped bytes (length + payload + checksum).
        if sum(unescaped) % 256 != 0:
            return

        self._pending.append(bytes(unescaped[2:2 + length]))
```

---

## code-reversible-circuit [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:125.5s  total:128.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_local-conflicts:✅  test_undo-and-branch:✅  test_graph-oracle:✅  test_large-branches:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=314, output_tokens=19566, load_s=0.002035046, prompt_eval_s=0.315512, eval_s=127.58521, provider_total_s=128.078772291
- code: 4/4 groups passed

# circuit.py

class Circuit:
    __slots__ = ('n', 'parent', 'xorto', 'size', 'consistent', 'history')

    def __init__(self, n):
        self.n = n
        self.parent = list(range(n))
        self.xorto = [0] * n
        self.size = [1] * n
        self.consistent = [True] * n
        self.history = []

    def find(self, x):
        # Returns (root, xor_from_x_to_root). No path compression to allow rollback.
        xor = 0
        while self.parent[x] != x:
            xor ^= self.xorto[x]
            x = self.parent[x]
        return x, xor

    def push(self, a, b, bit):
        ra, xa = self.find(a)
        rb, xb = self.find(b)

        if ra == rb:
            # Same component: verify the new wire.
            if (xa ^ xb ^ bit) != 0:
                old_consistent = self.consistent[ra]
                if old_consistent:
                    self.consistent[ra] = False
                    self.history.append(('mark', ra, old_consistent))
                else:
                    self.history.append(('noop',))
            else:
                self.history.append(('noop',))
            return

        # Different components: union them.
        # signal[a] ^ signal[b] = bit
        # signal[ra] ^ signal[rb] = bit ^ xa ^ xb
        xor_between = bit ^ xa ^ xb

        # Attach smaller tree to larger tree.
        if self.size[ra] < self.size[rb]:
            child, parent_root = ra, rb
        else:
            child, parent_root = rb, ra

        # Save state for rollback.
        old_size = self.size[parent_root]
        old_consistent = self.consistent[parent_root]

        # Link.
        self.parent[child] = parent_root
        self.xorto[child] = xor_between
        self.size[parent_root] += self.size[child]
        self.consistent[parent_root] = self.consistent[child] and old_consistent

        self.history.append(('union', child, parent_root, old_size, old_consistent))

    def pop(self):
        if not self.history:
            raise IndexError("no wires to pop")

        entry = self.history.pop()
        if entry[0] == 'union':
            _, child, parent_root, old_size, old_consistent = entry
            self.parent[child] = child
            self.xorto[child] = 0
            self.size[parent_root] = old_size
            self.consistent[parent_root] = old_consistent
        elif entry[0] == 'mark':
            _, root, old_consistent = entry
            self.consistent[root] = old_consistent
        # 'noop' entries need no undo action.

    def relation(self, a, b):
        ra, xa = self.find(a)
        rb, xb = self.find(b)

        if ra != rb:
            return None

        if not self.consistent[ra]:
            return -1

        return xa ^ xb

---

## code-chip-maze#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  total:250.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:—  test_ties-and-validation:—  test_exhaustive-routes:—  test_large-maps:—
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=length, prompt_tokens=283, output_tokens=32485, load_s=0.002042057, prompt_eval_s=0.302194, eval_s=250.214604, provider_total_s=250.714362091
- code: No complete submission to test

(no answer body)

---

## code-build-schedule#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:184.2s  total:187.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=321, output_tokens=27720, load_s=0.002789092, prompt_eval_s=0.31567, eval_s=187.286511, provider_total_s=187.85260273
- code: 4/4 groups passed

# scheduler.py

import heapq
from collections import deque


def schedule(jobs, workers):
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")

    # Build internal graph without mutating jobs
    duration = {}
    prereqs = {}
    dependents = {name: set() for name in jobs}

    for name, value in jobs.items():
        dur, pre_list = value
        duration[name] = dur
        unique_pre = set(pre_list)
        prereqs[name] = unique_pre
        for p in unique_pre:
            if p not in jobs:
                raise ValueError(f"Missing dependency: {p}")
            dependents[p].add(name)

    # Kahn's topological sort to detect cycles and order nodes
    in_degree = {name: len(pre_set) for name, pre_set in prereqs.items()}
    queue = deque(sorted(name for name in jobs if in_degree[name] == 0))
    topo_order = []

    while queue:
        u = queue.popleft()
        topo_order.append(u)
        for v in dependents[u]:
            in_degree[v] -= 1
            if in_degree[v] == 0:
                queue.append(v)

    if len(topo_order) != len(jobs):
        raise ValueError("Cycle detected in job dependencies")

    # Static priority: longest path from the node to a sink
    priority = {name: duration[name] for name in jobs}
    for u in reversed(topo_order):
        if dependents[u]:
            priority[u] = duration[u] + max(priority[v] for v in dependents[u])

    # Discrete-event simulation
    remaining_prereqs = {name: len(pre_set) for name, pre_set in prereqs.items()}

    ready_heap = []  # entries: (-priority, job_name)
    for name in jobs:
        if remaining_prereqs[name] == 0:
            heapq.heappush(ready_heap, (-priority[name], name))

    num_workers = min(workers, len(jobs))
    free_workers = list(range(num_workers))
    heapq.heapify(free_workers)

    events = []  # entries: (finish_time, job_name)
    finished = set()
    running = {}  # job_name -> (worker_id, finish_time)
    started = set()
    results = []

    current_time = 0
    total_jobs = len(jobs)

    while len(finished) < total_jobs:
        # Process ALL completions at the current time first
        while events and events[0][0] == current_time:
            _, job = heapq.heappop(events)
            finished.add(job)
            worker_id, _ = running.pop(job)
            heapq.heappush(free_workers, worker_id)
            for dependent in dependents[job]:
                remaining_prereqs[dependent] -= 1
                if remaining_prereqs[dependent] == 0 and dependent not in started:
                    heapq.heappush(ready_heap, (-priority[dependent], dependent))

        # Fill free workers in increasing ID order with the best ready jobs
        scheduled_any = False
        while free_workers and ready_heap:
            worker_id = heapq.heappop(free_workers)
            _, job = heapq.heappop(ready_heap)
            started.add(job)
            start_time = current_time
            finish_time = current_time + duration[job]
            results.append((job, worker_id, start_time, finish_time))
            running[job] = (worker_id, finish_time)
            heapq.heappush(events, (finish_time, job))
            scheduled_any = True

        # If no progress at current_time, jump to the next completion
        if not scheduled_any:
            if events:
                current_time = events[0][0]
            else:
                # No events remain but not all jobs finished: impossible for a DAG
                break

    results.sort(key=lambda x: (x[2], x[1]))
    return results

---

## code-stream-log#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:206.9s  total:210.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_errors:✅  test_streaming:✅  test_integration:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=353, output_tokens=27361, load_s=0.003527185, prompt_eval_s=0.346018, eval_s=210.126029, provider_total_s=210.712331013
- code: 4/4 groups passed

```python
# frames.py

_MAX_LENGTH = 65535
_MAX_DIGITS = 5


def _is_digits(raw: bytes) -> bool:
    return bool(raw) and all(48 <= byte <= 57 for byte in raw)


def _extract_frame(buf: bytes):
    """Extract one complete frame from ``buf``.

    Returns ``(payload, end_index)`` when a complete frame is available,
    ``None`` when more input is needed to complete the current frame, and
    raises ``ValueError`` for malformed input.
    """
    colon_pos = buf.find(b":")
    if colon_pos == -1:
        # The length prefix (digits) is still being gathered; no colon yet.
        if not buf:
            return None
        if not _is_digits(buf):
            raise ValueError("malformed length prefix")
        if len(buf) > _MAX_DIGITS:
            raise ValueError("length prefix longer than five digits")
        if len(buf) == _MAX_DIGITS and int(buf) > _MAX_LENGTH:
            # Five digits are already too large: a colon cannot fix that and a
            # sixth digit would also be invalid, so reject immediately.
            raise ValueError("length exceeds 65535")
        if len(buf) > 1 and buf[0] == 48:
            raise ValueError("leading zero in length prefix")
        return None

    length_str = buf[:colon_pos]
    if not length_str:
        raise ValueError("empty length prefix")
    if not _is_digits(length_str):
        raise ValueError("non-digit byte in length prefix")
    if len(length_str) > 1 and length_str[0] == 48:
        raise ValueError("leading zero in length prefix")
    length = int(length_str)
    if length > _MAX_LENGTH:
        raise ValueError("length exceeds 65535")

    payload_start = colon_pos + 1
    comma_pos = payload_start + length
    if len(buf) < comma_pos + 1:
        return None  # waiting for the rest of the payload and/or the comma
    if buf[comma_pos] != 44:
        raise ValueError("missing frame separator comma")
    return buf[payload_start:comma_pos], comma_pos + 1


def decode(chunks):
    """Yield the payload of each complete frame from a stream of byte chunks."""
    buf = b""
    for chunk in chunks:
        buf += chunk
        while True:
            extracted = _extract_frame(buf)
            if extracted is None:
                break
            payload, end_index = extracted
            yield payload
            buf = buf[end_index:]
    if buf:
        raise ValueError("incomplete input")
```

```python
# logbook.py

import json

from frames import decode


def _object_pairs_hook(pairs):
    record = {}
    for key, value in pairs:
        if key in record:
            raise ValueError("duplicate JSON key")
        record[key] = value
    return record


def totals(chunks):
    """Sum ``delta`` per ``sensor`` over the JSON records in the stream."""
    sums = {}
    for payload in decode(chunks):
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("record payload is not valid UTF-8") from exc
        try:
            record = json.loads(text, object_pairs_hook=_object_pairs_hook)
        except json.JSONDecodeError as exc:
            raise ValueError("record payload is not valid JSON") from exc
        if not isinstance(record, dict):
            raise ValueError("record payload is not a JSON object")
        if set(record) != {"sensor", "delta"}:
            raise ValueError("record must contain exactly sensor and delta")
        sensor = record["sensor"]
        delta = record["delta"]
        if not isinstance(sensor, str) or not sensor:
            raise ValueError("sensor must be a nonempty string")
        if isinstance(delta, bool) or not isinstance(delta, int):
            raise ValueError("delta must be an integer (booleans are rejected)")
        sums[sensor] = sums.get(sensor, 0) + delta
    return sums
```

---

## code-regression-tests#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:84.8s  total:89.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:❌  test_capacity:✅  test_order:✅  test_contracts:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=303, output_tokens=13735, load_s=0.002558305, prompt_eval_s=0.29617, eval_s=89.474543, provider_total_s=89.937994738
- code: 3/4 groups passed · weight: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: missed defect: carry

```python
# test_shipments.py
import unittest

from shipments import plan


class TestShipmentsPlan(unittest.TestCase):

    def test_empty_input_returns_empty_list(self):
        self.assertEqual(plan([], 10, 3), [])

    def test_invalid_limit_raises_value_error(self):
        for limit in (0, -1, 10.5, "10"):
            with self.assertRaises(ValueError):
                plan([("a", 1)], limit, 3)
            with self.assertRaises(ValueError):
                plan([], limit, 3)

    def test_invalid_slots_raises_value_error(self):
        for slots in (0, -1, 2.5, "2"):
            with self.assertRaises(ValueError):
                plan([("a", 1)], 10, slots)

    def test_invalid_weight_raises_value_error(self):
        for weight in (0, -1, 1.5, "1"):
            with self.assertRaises(ValueError):
                plan([("a", weight)], 10, 3)

    def test_boolean_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            plan([], True, 3)
        with self.assertRaises(ValueError):
            plan([], 10, False)
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, True)
        with self.assertRaises(ValueError):
            plan([("a", True)], 10, 3)

    def test_weight_above_limit_raises_value_error(self):
        with self.assertRaises(ValueError):
            plan([("a", 6)], 5, 3)
        with self.assertRaises(ValueError):
            plan([("a", 5), ("b", 6)], 5, 3)

    def test_single_item(self):
        self.assertEqual(plan([("a", 3)], 10, 5), [("a",)])

    def test_weight_equals_limit_allowed(self):
        self.assertEqual(plan([("a", 5)], 5, 3), [("a",)])

    def test_batch_by_weight_limit(self):
        self.assertEqual(
            plan([("a", 2), ("b", 3)], 5, 10),
            [("a", "b")],
        )

    def test_batch_by_slots_limit(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1)], 10, 2),
            [("a", "b")],
        )

    def test_exceeding_weight_starts_new_batch(self):
        self.assertEqual(
            plan([("a", 2), ("b", 3), ("c", 4)], 5, 10),
            [("a", "b"), ("c",)],
        )

    def test_exceeding_slots_starts_new_batch(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1)], 10, 2),
            [("a", "b"), ("c",)],
        )

    def test_both_constraints_interact(self):
        self.assertEqual(
            plan([("a", 2), ("b", 2), ("c", 2)], 5, 2),
            [("a", "b"), ("c",)],
        )

    def test_slots_one_item_per_batch(self):
        self.assertEqual(
            plan([("a", 1), ("b", 1), ("c", 1)], 10, 1),
            [("a",), ("b",), ("c",)],
        )

    def test_weight_fills_limit_one_item_per_batch(self):
        self.assertEqual(
            plan([("a", 3), ("b", 3), ("c", 3)], 3, 10),
            [("a",), ("b",), ("c",)],
        )

    def test_all_items_one_batch_when_capacity_adequate(self):
        self.assertEqual(
            plan([("a", 1), ("b", 2), ("c", 3)], 10, 10),
            [("a", "b", "c")],
        )

    def test_duplicate_labels_and_pairs(self):
        self.assertEqual(
            plan([("a", 1), ("a", 1), ("a", 1)], 2, 10),
            [("a", "a"), ("a",)],
        )
        self.assertEqual(
            plan([("a", 1), ("a", 1)], 2, 10),
            [("a", "a")],
        )

    def test_arrival_order_preserved_no_reordering(self):
        self.assertEqual(
            plan([("a", 4), ("b", 1), ("c", 4)], 5, 10),
            [("a", "b"), ("c",)],
        )

    def test_returned_batches_are_nonempty_tuples(self):
        result = plan([("a", 1), ("b", 2), ("c", 3)], 10, 5)
        self.assertIsInstance(result, list)
        for batch in result:
            self.assertIsInstance(batch, tuple)
            self.assertGreaterEqual(len(batch), 1)
            for label in batch:
                self.assertIsInstance(label, str)

    def test_input_not_mutated(self):
        items = [("a", 2), ("b", 3), ("c", 4)]
        before = list(items)
        plan(items, 5, 10)
        self.assertEqual(items, before)
        self.assertIsInstance(items, list)

    def test_input_not_mutated_on_validation_failure(self):
        items = [("a", 1)]
        before = list(items)
        with self.assertRaises(ValueError):
            plan(items, 0, 3)
        self.assertEqual(items, before)
```

---

## code-batch-fetch#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:95.6s  total:97.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=328, output_tokens=13485, load_s=0.003425111, prompt_eval_s=0.311485, eval_s=96.464935, provider_total_s=97.030883382
- code: 4/4 groups passed

# batch.py
import asyncio

async def load_many(fetch, keys, limit=4):
    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    keys_list = list(keys)

    key_to_index = {}
    distinct_keys = []
    for i, key in enumerate(keys_list):
        if key not in key_to_index:
            key_to_index[key] = len(distinct_keys)
            distinct_keys.append(key)

    distinct_results = [None] * len(distinct_keys)
    semaphore = asyncio.Semaphore(limit)
    tasks = []

    async def worker(key, index):
        async with semaphore:
            try:
                value = await fetch(key)
            except TimeoutError:
                try:
                    value = await fetch(key)
                except TimeoutError:
                    value = None
                except Exception:
                    value = None
            except Exception:
                value = None
        distinct_results[index] = value

    for i, key in enumerate(distinct_keys):
        tasks.append(asyncio.create_task(worker(key, i)))

    try:
        await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise

    results = [None] * len(keys_list)
    for i, key in enumerate(keys_list):
        results[i] = distinct_results[key_to_index[key]]

    return results

---

## code-profile-merge#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:189.9s  total:191.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:✅  test_inheritance:❌  test_graph-errors:✅  test_deep-chain:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=497, output_tokens=27632, load_s=0.003377681, prompt_eval_s=0.414712, eval_s=191.212054, provider_total_s=191.869032681
- code: 3/4 groups passed · split by filename comments · inheritance: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError

# layers.py

def _deep_copy(value):
    if isinstance(value, dict):
        return {key: _deep_copy(val) for key, val in value.items()}
    elif isinstance(value, list):
        return [_deep_copy(item) for item in value]
    else:
        return value


def overlay(base, changes):
    out = {}
    for key, value in base.items():
        out[key] = _deep_copy(value)
    for key, value in changes.items():
        if isinstance(value, dict) and len(value) == 1 and "$delete" in value and value["$delete"] is True:
            out.pop(key, None)
        elif isinstance(value, dict):
            existing = out.get(key)
            if isinstance(existing, dict):
                out[key] = overlay(existing, value)
            else:
                out[key] = overlay({}, value)
        else:
            out[key] = _deep_copy(value)
    return out

# profiles.py
from layers import overlay


def resolve(profiles, name):
    stack = [(name, False)]
    path = []
    path_index = {}
    visited = set()
    order = []

    while stack:
        node, processed = stack.pop()
        if processed:
            path.pop()
            del path_index[node]
            visited.add(node)
            order.append(node)
            continue
        if node in visited:
            continue
        if node in path_index:
            idx = path_index[node]
            cycle_path = tuple(path[idx:] + [node])
            raise ValueError(cycle_path)
        if node not in profiles:
            raise KeyError(node)

        path.append(node)
        path_index[node] = len(path) - 1
        stack.append((node, True))

        spec = profiles[node]
        extends = spec.get("extends")
        if extends is None:
            parents = []
        elif isinstance(extends, list):
            parents = extends
        else:
            parents = [extends]

        for parent in reversed(parents):
            stack.append((parent, False))

    memo = {}
    for node in order:
        spec = profiles[node]
        extends = spec.get("extends")
        if extends is None:
            parents = []
        elif isinstance(extends, list):
            parents = extends
        else:
            parents = [extends]

        base = {}
        for parent in parents:
            base = overlay(base, memo[parent])
        own = spec.get("settings", {})
        memo[node] = overlay(base, own)

    return memo[name]

---

## code-reservation-ledger#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:182.1s  total:187.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:✅  test_rollback:✅  test_validation:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=360, output_tokens=25557, load_s=0.002855804, prompt_eval_s=0.342195, eval_s=186.625221, provider_total_s=187.259336847
- code: 4/4 groups passed

```python
# inventory.py


class Ledger:
    """Single-threaded warehouse ledger.

    Tracks free stock balances, active holds, and replay history. Every
    ``apply`` batch is atomic: on any error the ledger is left exactly as it
    was before the batch.
    """

    def __init__(self, stock):
        # Copy the input so later caller mutations cannot affect the ledger.
        self._stock = dict(stock)
        # Active holds: hold_id -> {sku: count}
        self._holds = {}
        # Hold ids that have ever been used; closed holds stay permanent.
        self._used_hold_ids = set()
        # Replay history: operation_id -> (action, hold_id, canonical_items)
        self._history = {}

    def available(self):
        # Fresh snapshot of free units for every original SKU, including zero.
        return dict(self._stock)

    def apply(self, commands):
        # Snapshot all mutable state so any error leaves the ledger unchanged.
        stock = dict(self._stock)
        holds = {hid: dict(units) for hid, units in self._holds.items()}
        history = dict(self._history)
        used = set(self._used_hold_ids)

        for command in commands:
            self._process(command, stock, holds, history, used)

        # Commit only if the whole batch succeeded.
        self._stock = stock
        self._holds = holds
        self._history = history
        self._used_hold_ids = used
        return self.available()

    @staticmethod
    def _canonical_items(items):
        # Validate item types (booleans are rejected) and return a
        # key-order-independent canonical form.
        result = []
        for sku, count in items.items():
            if not isinstance(sku, str):
                raise ValueError("SKU must be a string")
            if isinstance(count, bool) or not isinstance(count, int):
                raise ValueError("count must be an integer")
            if count <= 0:
                raise ValueError("count must be positive")
            result.append((sku, count))
        result.sort(key=lambda item: item[0])
        return tuple(result)

    def _process(self, command, stock, holds, history, used):
        if not isinstance(command, tuple) or len(command) != 4:
            raise ValueError("command must be a (operation_id, action, hold_id, items) tuple")
        operation_id, action, hold_id, items = command

        if not isinstance(operation_id, str) or not operation_id:
            raise ValueError("operation_id must be a nonempty string")
        if action not in ("hold", "cancel", "ship"):
            raise ValueError("action must be 'hold', 'cancel' or 'ship'")
        if not isinstance(hold_id, str) or not hold_id:
            raise ValueError("hold_id must be a nonempty string")
        if not isinstance(items, dict):
            raise ValueError("items must be a dict")

        # Validate item types even for replays; invalid types are rejected.
        items_key = self._canonical_items(items)

        # Replay: identical payload is a no-op; different payload is a conflict.
        if operation_id in history:
            if history[operation_id] == (action, hold_id, items_key):
                return
            raise ValueError("conflicting payload for replayed operation_id")

        if action == "hold":
            self._apply_hold(operation_id, hold_id, items, items_key,
                             stock, holds, history, used)
        elif action == "cancel":
            self._apply_cancel(operation_id, hold_id, items, items_key,
                               stock, holds, history)
        else:
            self._apply_ship(operation_id, hold_id, items, items_key,
                             stock, holds, history)

    def _apply_hold(self, operation_id, hold_id, items, items_key,
                    stock, holds, history, used):
        if hold_id in used:
            raise ValueError("hold_id already used")
        if not items:
            raise ValueError("hold requires a nonempty items dict")
        for sku in items:
            if sku not in self._stock:
                raise ValueError("unknown SKU " + str(sku))
        # Never overdraw: verify sufficiency before deducting.
        for sku, count in items.items():
            if stock[sku] < count:
                raise ValueError("insufficient stock for SKU " + str(sku))
        # Deduct from free stock immediately.
        for sku, count in items.items():
            stock[sku] -= count
        # Store a copy so caller changes cannot affect held amounts.
        holds[hold_id] = dict(items)
        used.add(hold_id)
        history[operation_id] = ("hold", hold_id, items_key)

    def _apply_cancel(self, operation_id, hold_id, items, items_key,
                      stock, holds, history):
        if items:
            raise ValueError("cancel requires empty items")
        if hold_id not in holds:
            raise ValueError("no active hold for hold_id " + str(hold_id))
        # Restore held units to free stock.
        for sku, count in holds[hold_id].items():
            stock[sku] += count
        # Close the hold permanently.
        del holds[hold_id]
        history[operation_id] = ("cancel", hold_id, items_key)

    def _apply_ship(self, operation_id, hold_id, items, items_key,
                    stock, holds, history):
        if items:
            raise ValueError("ship requires empty items")
        if hold_id not in holds:
            raise ValueError("no active hold for hold_id " + str(hold_id))
        # Free counts unchanged; just close the hold permanently.
        del holds[hold_id]
        history[operation_id] = ("ship", hold_id, items_key)
```

---

## code-priority-timeline#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:95.9s  total:99.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:✅  test_boundaries:✅  test_differential:✅  test_nested:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=348, output_tokens=15226, load_s=0.002524424, prompt_eval_s=0.341376, eval_s=98.652993, provider_total_s=99.266116571
- code: 4/4 groups passed · split by filename comments

# revisions.py

def resolve(feed):
    """
    Resolve a feed of events to the latest payload per job.

    Each event is a (job, revision, start, end, priority) tuple.
    Delete events have None for start, end, and priority.

    Returns a dict mapping each job to its (start, end, priority) at the
    highest revision, omitting jobs whose latest event deletes them.

    Raises ValueError if any (job, revision) has conflicting payloads.
    """
    payloads = {}
    best = {}

    for job, revision, start, end, priority in feed:
        key = (job, revision)
        payload = None if start is None else (start, end, priority)

        if key in payloads:
            if payloads[key] != payload:
                raise ValueError(
                    "Conflicting payloads for %r: %r vs %r"
                    % (key, payloads[key], payload)
                )
        else:
            payloads[key] = payload
            current = best.get(job)
            if current is None or revision > current[0]:
                best[job] = (revision, payload)

    return {job: payload for job, (_, payload) in best.items()
            if payload is not None}

# timeline.py

import heapq

from revisions import resolve


def assign(feed):
    """
    Return the winning job for every occupied span in the resolved feed.

    Higher priority wins; ties are broken by lexicographically smallest job.
    Adjacent spans with the same winner are coalesced and idle gaps are omitted.
    Conflicts from resolve are propagated as ValueError.
    """
    resolved = resolve(feed)

    # Sweep events: (time, type, job, start, end, priority)
    # type 0 = end (processed before start at the same time for half-open intervals)
    events = []
    for job, (start, end, priority) in resolved.items():
        events.append((start, 1, job, start, end, priority))
        events.append((end, 0, job, start, end, priority))

    events.sort(key=lambda e: (e[0], e[1]))

    heap = []            # (-priority, job, start, end)
    removed = set()      # jobs whose interval has ended
    result = []
    prev_time = None
    current_winner = None

    i = 0
    n = len(events)
    while i < n:
        time = events[i][0]

        # Emit the span [prev_time, time) for the previous winner.
        if (prev_time is not None and time > prev_time
                and current_winner is not None):
            if (result and result[-1][2] == current_winner
                    and result[-1][1] == prev_time):
                result[-1] = (result[-1][0], time, current_winner)
            else:
                result.append((prev_time, time, current_winner))

        # Process every event at this time.
        while i < n and events[i][0] == time:
            _, typ, job, start, end, priority = events[i]
            if typ == 0:          # end
                removed.add(job)
            else:                 # start
                heapq.heappush(heap, (-priority, job, start, end))
            i += 1

        # Evict stale entries from the top of the heap.
        while heap and heap[0][1] in removed:
            heapq.heappop(heap)

        current_winner = heap[0][1] if heap else None
        prev_time = time

    return result

---

## code-stock-import#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:145.4s  total:148.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_csv:✅  test_replays:✅  test_nested-rollback:✅  test_stream-failure:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=573, output_tokens=21546, load_s=0.002629854, prompt_eval_s=0.451893, eval_s=147.338166, provider_total_s=148.013046673
- code: 4/4 groups passed · split by filename comments

# rows.py
import csv
import re

_DELTA_RE = re.compile(r'[+-]?[0-9]{1,6}\Z')


def events(lines):
    reader = csv.reader(lines, dialect='excel', strict=True)
    try:
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError("missing header") from None
        if header != ['event', 'sku', 'delta']:
            raise ValueError("invalid header")
        for row in reader:
            if len(row) != 3:
                raise ValueError("expected exactly three fields")
            event, sku, delta_text = row
            if not event:
                raise ValueError("event must be nonempty")
            if not sku:
                raise ValueError("sku must be nonempty")
            if not _DELTA_RE.fullmatch(delta_text):
                raise ValueError("invalid delta format")
            delta = int(delta_text)
            if delta == 0:
                raise ValueError("delta must be nonzero")
            yield event, sku, delta
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from exc


# stock.py
from rows import events


def ingest(db, lines):
    count = 0
    in_transaction = db.in_transaction
    owns_transaction = not in_transaction
    savepoint_created = False
    try:
        if in_transaction:
            db.execute("SAVEPOINT import_sp")
            savepoint_created = True
        for event, sku, delta in events(iter(lines)):
            cur = db.execute(
                "SELECT sku, delta FROM log WHERE event = ?", (event,)
            )
            row = cur.fetchone()
            if row is not None:
                existing_sku, existing_delta = row
                if existing_sku == sku and existing_delta == delta:
                    continue
                raise ValueError(f"conflicting replay of event {event!r}")
            db.execute(
                "INSERT INTO log (event, sku, delta) VALUES (?, ?, ?)",
                (event, sku, delta),
            )
            cur = db.execute("SELECT qty FROM stock WHERE sku = ?", (sku,))
            row = cur.fetchone()
            if row is None:
                if delta < 0:
                    raise ValueError("negative balance")
                db.execute(
                    "INSERT INTO stock (sku, qty) VALUES (?, ?)", (sku, delta)
                )
            else:
                new_qty = row[0] + delta
                if new_qty < 0:
                    raise ValueError("negative balance")
                db.execute(
                    "UPDATE stock SET qty = ? WHERE sku = ?", (new_qty, sku)
                )
            count += 1
        if owns_transaction:
            db.commit()
    except Exception:
        if db.in_transaction:
            if owns_transaction:
                db.rollback()
            elif savepoint_created:
                db.execute("ROLLBACK TO SAVEPOINT import_sp")
        raise
    return count

---

## code-cache-tests#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:138.1s  total:145.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_expiry:✅  test_overwrite:✅  test_versions:✅  test_contracts:❌
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=355, output_tokens=22055, load_s=0.002527621, prompt_eval_s=0.337715, eval_s=144.857451, provider_total_s=145.455763308
- code: 3/4 groups passed · contracts: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: missed defect: global

# test_cache.py
import unittest

from cache import Cache


class CacheTest(unittest.TestCase):
    def setUp(self):
        # Every test gets an independent, empty cache.
        self.cache = Cache()

    def test_get_absent_key_returns_none(self):
        self.assertIsNone(self.cache.get("missing", 0))

    def test_put_and_get_round_trip(self):
        version = self.cache.put("key", "value", ttl=10, expected=None, now=0)
        self.assertEqual(version, 1)
        self.assertEqual(self.cache.get("key", 0), (1, "value"))
        self.assertEqual(self.cache.get("key", 9), (1, "value"))
        # At the expiry tick itself the entry is already absent.
        self.assertIsNone(self.cache.get("key", 10))

    def test_put_success_returns_incrementing_version(self):
        self.assertEqual(
            self.cache.put("k", "v1", ttl=5, expected=None, now=0), 1
        )
        self.assertEqual(
            self.cache.put("k", "v2", ttl=5, expected=1, now=0), 2
        )
        self.assertEqual(self.cache.get("k", 0), (2, "v2"))

    def test_expiry_tick_is_absent(self):
        self.cache.put("k", "v", ttl=1, expected=None, now=0)
        self.assertEqual(self.cache.get("k", 0), (1, "v"))
        self.assertIsNone(self.cache.get("k", 1))

    def test_expiry_is_now_plus_ttl(self):
        self.cache.put("k", "v", ttl=3, expected=None, now=5)
        self.assertEqual(self.cache.get("k", 7), (1, "v"))
        self.assertIsNone(self.cache.get("k", 8))

    def test_reading_does_not_change_expiry(self):
        self.cache.put("k", "v", ttl=2, expected=None, now=0)
        self.assertEqual(self.cache.get("k", 0), (1, "v"))
        self.assertEqual(self.cache.get("k", 1), (1, "v"))
        # Reading must not extend the life past the expiry tick.
        self.assertIsNone(self.cache.get("k", 2))

    def test_version_advances_across_expiry(self):
        self.assertEqual(
            self.cache.put("k", "v1", ttl=1, expected=None, now=0), 1
        )
        self.assertIsNone(self.cache.get("k", 1))
        # No live entry: a None-conditioned write succeeds and the version
        # continues from the last successful write rather than restarting.
        self.assertEqual(
            self.cache.put("k", "v2", ttl=1, expected=None, now=1), 2
        )
        self.assertEqual(self.cache.get("k", 1), (2, "v2"))
        self.assertIsNone(self.cache.get("k", 2))

    def test_conditional_none_with_live_entry_fails(self):
        self.cache.put("k", "v1", ttl=5, expected=None, now=0)
        self.assertIsNone(
            self.cache.put("k", "v2", ttl=5, expected=None, now=0)
        )
        # State must be unchanged.
        self.assertEqual(self.cache.get("k", 0), (1, "v1"))

    def test_conditional_wrong_version_fails(self):
        self.cache.put("k", "v1", ttl=5, expected=None, now=0)
        self.assertIsNone(
            self.cache.put("k", "v2", ttl=5, expected=2, now=0)
        )
        self.assertEqual(self.cache.get("k", 0), (1, "v1"))
        # The matching version still succeeds and bumps the version.
        self.assertEqual(
            self.cache.put("k", "v3", ttl=5, expected=1, now=0), 2
        )
        self.assertEqual(self.cache.get("k", 0), (2, "v3"))

    def test_conditional_version_after_expiry_fails(self):
        self.cache.put("k", "v1", ttl=1, expected=None, now=0)
        self.assertIsNone(self.cache.get("k", 1))
        # A version-conditioned write must not resurrect an expired entry.
        self.assertIsNone(
            self.cache.put("k", "v2", ttl=1, expected=1, now=1)
        )
        self.assertIsNone(self.cache.get("k", 1))
        # A None-conditioned write succeeds and advances the version.
        self.assertEqual(
            self.cache.put("k", "v3", ttl=1, expected=None, now=1), 2
        )
        self.assertEqual(self.cache.get("k", 1), (2, "v3"))

    def test_overwrite_replaces_value_and_expiry(self):
        self.cache.put("k", "v1", ttl=10, expected=None, now=0)
        self.assertEqual(
            self.cache.put("k", "v2", ttl=1, expected=1, now=5), 2
        )
        self.assertEqual(self.cache.get("k", 5), (2, "v2"))
        # The new expiry (6) overrides the previous one (10).
        self.assertIsNone(self.cache.get("k", 6))
        self.assertIsNone(self.cache.get("k", 9))

    def test_falsy_values_supported(self):
        self.assertEqual(
            self.cache.put("k", 0, ttl=5, expected=None, now=0), 1
        )
        self.assertEqual(self.cache.get("k", 0), (1, 0))
        self.assertEqual(
            self.cache.put("k", "", ttl=5, expected=1, now=0), 2
        )
        self.assertEqual(self.cache.get("k", 0), (2, ""))
        self.assertEqual(
            self.cache.put("k", None, ttl=5, expected=2, now=0), 3
        )
        self.assertEqual(self.cache.get("k", 0), (3, None))
        self.assertEqual(self.cache.get("k", 4), (3, None))
        # A live None value is distinct from an absent key.
        self.assertIsNone(self.cache.get("k", 5))

    def test_instances_and_keys_are_independent(self):
        first = Cache()
        second = Cache()
        first.put("a", 1, ttl=100, expected=None, now=0)
        second.put("b", 2, ttl=1, expected=None, now=0)
        self.assertEqual(first.get("a", 50), (1, 1))
        self.assertIsNone(second.get("b", 50))
        # Versions are per key and persist across expiry.
        self.assertEqual(
            first.put("a", 3, ttl=100, expected=1, now=50), 2
        )
        self.assertEqual(
            second.put("b", 4, ttl=100, expected=None, now=50), 2
        )
        self.assertEqual(first.get("a", 50), (2, 3))
        self.assertEqual(second.get("b", 50), (2, 4))

    def test_ttl_validation_raises_without_changing_state(self):
        invalid_ttls = [0, -1, True, False, 2.5, "5", None]
        for ttl in invalid_ttls:
            with self.subTest(ttl=ttl):
                with self.assertRaises(ValueError):
                    self.cache.put("k", "v", ttl=ttl, expected=None, now=0)
        # Rejected writes must not change state.
        self.assertIsNone(self.cache.get("k", 0))
        # And must not advance the per-key version counter.
        self.assertEqual(
            self.cache.put("k", "v2", ttl=5, expected=None, now=0), 1
        )


if __name__ == "__main__":
    unittest.main()

---

## code-wire-resync#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:235.1s  total:237.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:—  test_corruption-and-recovery:—  test_noisy-stream:—  test_bounded-recovery:—
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=length, prompt_tokens=367, output_tokens=32401, load_s=0.002533819, prompt_eval_s=0.343011, eval_s=236.531521, provider_total_s=237.130596649
- code: No complete submission to test

# wire.py


class Decoder:
    """Decoder for a continuous byte stream of framed sensor data.

    Frames are delimited by ``0x7E``.  Inside a frame the byte ``0x7D`` is an
    escape byte: ``7D 5D`` decodes to ``0x7D`` and ``7D 5E`` decodes to
    ``0x7E``.  A dangling ``0x7D`` or any other escape sequence is invalid.

    After unescaping, a candidate must consist of exactly:

        length (2 bytes, little-endian) + payload (0..4096 bytes) + checksum

    The checksum is chosen so that the sum of all unescaped bytes (length,
    payload and checksum) is divisible by 256.

    Instances are independent and partial state is retained across
    :meth:`feed` calls.  Buffering is bounded: a decoder never retains more
    than a few kilobytes, even for an endless malformed candidate.
    """

    _DELIM = 0x7E
    _ESC = 0x7D
    _MAX_PAYLOAD = 4096
    # Maximum unescaped bytes of a well-formed frame: 2 + 4096 + 1.
    _MAX_FRAME = 2 + _MAX_PAYLOAD + 1

    def __init__(self):
        # "START" = scanning for the first delimiter; "FRAME" = inside a
        # candidate.  `buf` holds the unescaped bytes of the current
        # candidate.  `expected` is the total unescaped byte count
        # (2 + N + 1) once the length field has been read.
        self.state = "START"
        self.buf = bytearray()
        self.escaped = False
        self.invalid = False
        self

---

## code-reversible-circuit#2 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:65.5s  total:68.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_local-conflicts:✅  test_undo-and-branch:✅  test_graph-oracle:✅  test_large-branches:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=314, output_tokens=10808, load_s=0.003492354, prompt_eval_s=0.318548, eval_s=67.549369999, provider_total_s=68.147521466
- code: 4/4 groups passed

# circuit.py


class Circuit:
    def __init__(self, n: int) -> None:
        self.n = n
        self.parent = list(range(n))
        self.xor_to_parent = [0] * n
        self.size = [1] * n
        self.bad = [False] * n
        self._stack: list = []

    def _find(self, x: int):
        # Returns (root, xor_from_x_to_root). No path compression to allow rollback.
        xor = 0
        while self.parent[x] != x:
            xor ^= self.xor_to_parent[x]
            x = self.parent[x]
        return x, xor

    def push(self, a: int, b: int, bit: int) -> None:
        ra, xa = self._find(a)
        rb, xb = self._find(b)

        if ra == rb:
            if xa ^ xb == bit:
                # Redundant but consistent: no state change.
                self._stack.append(('noop',))
            else:
                # Contradictory wire: mark component inconsistent.
                old_bad = self.bad[ra]
                self.bad[ra] = True
                self._stack.append(('bad', ra, old_bad))
            return

        # Merge components: enforce signal[a] ^ signal[b] == bit.
        # signal[a] = xa ^ signal[ra], signal[b] = xb ^ signal[rb]
        # => signal[ra] ^ signal[rb] = xa ^ xb ^ bit
        new_xor = xa ^ xb ^ bit

        # Union by size.
        if self.size[ra] < self.size[rb]:
            child, root = ra, rb
        else:
            child, root = rb, ra

        old_parent = self.parent[child]
        old_xor = self.xor_to_parent[child]
        old_size = self.size[root]
        old_bad = self.bad[root]

        self.parent[child] = root
        self.xor_to_parent[child] = new_xor
        self.size[root] += self.size[child]
        self.bad[root] = old_bad or self.bad[child]

        self._stack.append(('union', child, old_parent, old_xor, root, old_size, old_bad))

    def pop(self) -> None:
        if not self._stack:
            raise IndexError("pop() on empty circuit")
        entry = self._stack.pop()
        if entry[0] == 'noop':
            return
        if entry[0] == 'bad':
            _, root, old_bad = entry
            self.bad[root] = old_bad
            return
        _, child, old_parent, old_xor, root, old_size, old_bad = entry
        self.parent[child] = old_parent
        self.xor_to_parent[child] = old_xor
        self.size[root] = old_size
        self.bad[root] = old_bad

    def relation(self, a: int, b: int) -> int | None:
        ra, xa = self._find(a)
        rb, xb = self._find(b)
        if ra != rb:
            return None
        if self.bad[ra]:
            return -1
        return xa ^ xb

---

## code-chip-maze#3 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  total:229.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:—  test_ties-and-validation:—  test_exhaustive-routes:—  test_large-maps:—
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=length, prompt_tokens=283, output_tokens=32485, load_s=0.002752179, prompt_eval_s=0.286205, eval_s=229.22364, provider_total_s=229.72031422
- code: No complete submission to test

(no answer body)

---

## code-build-schedule#3 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:185.9s  total:189.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=321, output_tokens=27338, load_s=0.003265752, prompt_eval_s=0.331358, eval_s=188.621345, provider_total_s=189.30021048
- code: 4/4 groups passed

# scheduler.py
import heapq
from collections import deque


def schedule(jobs, workers):
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")

    # Build the graph without mutating jobs.
    durations = {}
    prerequisites = {}
    dependents = {name: [] for name in jobs}

    for name, value in jobs.items():
        duration, prereq_list = value
        durations[name] = duration
        # Repeated names count once.
        prereq_set = set(prereq_list)
        for p in prereq_set:
            if p not in jobs:
                raise ValueError(f"Missing dependency: {p}")
        prerequisites[name] = prereq_set
        for p in prereq_set:
            dependents[p].append(name)

    # Number of distinct prerequisites still pending for each job.
    prereq_count = {name: len(prereq_set) for name, prereq_set in prerequisites.items()}

    # Kahn's algorithm: topological order and cycle detection.
    indeg = dict(prereq_count)
    queue = deque(name for name in jobs if indeg[name] == 0)
    topo_order = []
    while queue:
        u = queue.popleft()
        topo_order.append(u)
        for v in dependents[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)

    if len(topo_order) != len(jobs):
        raise ValueError("Cycle detected in job dependencies")

    # Static priority: longest path to a sink (own duration + max dependent priority).
    priority = {}
    for name in reversed(topo_order):
        best = 0
        for dep in dependents[name]:
            if priority[dep] > best:
                best = priority[dep]
        priority[name] = durations[name] + best

    # Discrete-event simulation.
    remaining = dict(prereq_count)
    ready = []  # max-heap via (-priority, name)
    for name in jobs:
        if remaining[name] == 0:
            heapq.heappush(ready, (-priority[name], name))

    free_workers = list(range(workers))
    heapq.heapify(free_workers)
    event_heap = []  # (finish_time, worker_id, job_name)
    result = []

    def assign_at(current_time):
        while free_workers and ready:
            wid = heapq.heappop(free_workers)
            _, name = heapq.heappop(ready)
            duration = durations[name]
            finish = current_time + duration
            heapq.heappush(event_heap, (finish, wid, name))
            result.append((name, wid, current_time, finish))

    # Time zero.
    assign_at(0)

    # Process completion events in chronological order.
    while event_heap:
        next_time = event_heap[0][0]
        finished_names = []
        while event_heap and event_heap[0][0] == next_time:
            _, wid, name = heapq.heappop(event_heap)
            heapq.heappush(free_workers, wid)
            finished_names.append(name)

        # Unlock dependents whose prerequisites are all finished.
        for name in finished_names:
            for dep in dependents[name]:
                remaining[dep] -= 1
                if remaining[dep] == 0:
                    heapq.heappush(ready, (-priority[dep], dep))

        # Fill free workers at this time.
        assign_at(next_time)

    return result

---

## code-stream-log#3 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  total:231.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:—  test_errors:—  test_streaming:—  test_integration:—
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=length, prompt_tokens=353, output_tokens=32415, load_s=0.003937685, prompt_eval_s=0.353625, eval_s=230.368952, provider_total_s=230.993689225
- code: No complete submission to test

(no answer body)

---

## code-regression-tests#3 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:76.8s  total:82.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:✅  test_capacity:✅  test_order:✅  test_contracts:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=303, output_tokens=14132, load_s=0.003389959, prompt_eval_s=0.34427, eval_s=81.86403, provider_total_s=82.553988509
- code: 4/4 groups passed

```python
# test_shipments.py
import unittest

from shipments import plan


class TestShipmentsPlan(unittest.TestCase):
    def test_empty_input_returns_empty_list(self):
        self.assertEqual(plan([], 10, 5), [])

    def test_single_item_returns_single_batch(self):
        self.assertEqual(plan([("A", 3)], 10, 5), [("A",)])

    def test_multiple_items_fit_one_batch(self):
        self.assertEqual(
            plan([("A", 2), ("B", 3), ("C", 4)], 10, 5),
            [("A", "B", "C")],
        )

    def test_weight_limit_starts_new_batch(self):
        self.assertEqual(
            plan([("A", 6), ("B", 6)], 10, 5),
            [("A",), ("B",)],
        )

    def test_slots_limit_starts_new_batch(self):
        self.assertEqual(
            plan([("A", 2), ("B", 2), ("C", 2)], 10, 2),
            [("A", "B"), ("C",)],
        )

    def test_exact_weight_limit_allows_item(self):
        self.assertEqual(
            plan([("A", 5), ("B", 5)], 10, 5),
            [("A", "B")],
        )

    def test_exact_slots_allows_item(self):
        self.assertEqual(
            plan([("A", 1), ("B", 1)], 10, 2),
            [("A", "B")],
        )

    def test_item_weight_equal_to_limit(self):
        self.assertEqual(plan([("A", 10)], 10, 5), [("A",)])

    def test_item_weight_equal_to_limit_then_new_batch(self):
        self.assertEqual(
            plan([("A", 10), ("B", 1)], 10, 5),
            [("A",), ("B",)],
        )

    def test_slots_of_one_puts_each_item_in_own_batch(self):
        self.assertEqual(
            plan([("A", 1), ("B", 1)], 10, 1),
            [("A",), ("B",)],
        )

    def test_duplicate_labels_are_distinct_items(self):
        self.assertEqual(
            plan([("A", 1), ("A", 1)], 10, 5),
            [("A", "A")],
        )

    def test_order_preserved_across_batches(self):
        self.assertEqual(
            plan([("A", 6), ("B", 6), ("C", 1)], 10, 5),
            [("A",), ("B", "C")],
        )

    def test_result_contains_tuples(self):
        result = plan([("A", 1), ("B", 2)], 10, 5)
        self.assertEqual(result, [("A", "B")])
        self.assertIsInstance(result[0], tuple)

    def test_input_list_is_not_mutated(self):
        items = [("A", 1), ("B", 2), ("C", 3)]
        original = list(items)
        plan(items, 10, 5)
        self.assertEqual(items, original)

    def test_limit_must_be_positive_integer(self):
        with self.assertRaises(ValueError):
            plan([], 0, 5)
        with self.assertRaises(ValueError):
            plan([], -1, 5)

    def test_limit_must_not_be_bool(self):
        with self.assertRaises(ValueError):
            plan([], True, 5)
        with self.assertRaises(ValueError):
            plan([], False, 5)

    def test_limit_must_be_int(self):
        with self.assertRaises(ValueError):
            plan([], 10.5, 5)
        with self.assertRaises(ValueError):
            plan([], "10", 5)

    def test_invalid_limit_on_empty_input_raises(self):
        with self.assertRaises(ValueError):
            plan([], 0, 5)
        with self.assertRaises(ValueError):
            plan([], -5, 5)

    def test_slots_must_be_positive_integer(self):
        with self.assertRaises(ValueError):
            plan([], 10, 0)
        with self.assertRaises(ValueError):
            plan([], 10, -1)

    def test_slots_must_not_be_bool(self):
        with self.assertRaises(ValueError):
            plan([], 10, True)
        with self.assertRaises(ValueError):
            plan([], 10, False)

    def test_slots_must_be_int(self):
        with self.assertRaises(ValueError):
            plan([], 10, 10.5)
        with self.assertRaises(ValueError):
            plan([], 10, "5")

    def test_weights_must_be_positive_integers(self):
        with self.assertRaises(ValueError):
            plan([("A", 0)], 10, 5)
        with self.assertRaises(ValueError):
            plan([("A", -1)], 10, 5)

    def test_weights_must_not_be_bool(self):
        with self.assertRaises(ValueError):
            plan([("A", True)], 10, 5)
        with self.assertRaises(ValueError):
            plan([("A", False)], 10, 5)

    def test_weights_must_be_int(self):
        with self.assertRaises(ValueError):
            plan([("A", 1.5)], 10, 5)
        with self.assertRaises(ValueError):
            plan([("A", "1")], 10, 5)

    def test_weight_above_limit_raises(self):
        with self.assertRaises(ValueError):
            plan([("A", 11)], 10, 5)

    def test_weight_above_limit_among_valid_items_raises(self):
        with self.assertRaises(ValueError):
            plan([("A", 5), ("B", 11)], 10, 5)

    def test_mixed_weight_and_slot_constraints(self):
        self.assertEqual(
            plan([("A", 5), ("B", 5), ("C", 1)], 10, 2),
            [("A", "B"), ("C",)],
        )

    def test_large_number_of_slots_uses_weight_only(self):
        self.assertEqual(
            plan([("A", 4), ("B", 4), ("C", 4)], 10, 100),
            [("A", "B"), ("C",)],
        )
```

---

## code-batch-fetch#3 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:184.8s  total:185.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:❌
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=328, output_tokens=26319, load_s=0.003301847, prompt_eval_s=0.301855, eval_s=185.389345, provider_total_s=185.940543568
- code: 3/4 groups passed · cancellation: raise TimeoutError from exc_val TimeoutError

# batch.py
import asyncio

async def load_many(fetch, keys, limit=4):
    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    keys_list = list(keys)

    distinct_keys = []
    index_of = {}
    for i, key in enumerate(keys_list):
        if key not in index_of:
            index_of[key] = len(distinct_keys)
            distinct_keys.append(key)

    results = [None] * len(distinct_keys)
    semaphore = asyncio.Semaphore(limit)
    tasks = []

    async def _fetch_one(key):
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

    async def _worker(key, idx):
        results[idx] = await _fetch_one(key)

    for idx, key in enumerate(distinct_keys):
        tasks.append(asyncio.create_task(_worker(key, idx)))

    try:
        await asyncio.gather(*tasks, return_exceptions=True)
    except asyncio.CancelledError:
        for task in tasks:
            if not task.done():
                task.cancel()
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        raise

    return [results[index_of[key]] for key in keys_list]

---

## code-profile-merge#3 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:127.1s  total:129.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:✅  test_inheritance:❌  test_graph-errors:✅  test_deep-chain:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=497, output_tokens=18999, load_s=0.003415287, prompt_eval_s=0.401565, eval_s=128.364055, provider_total_s=129.046019599
- code: 3/4 groups passed · inheritance: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError

```python
# layers.py
import copy

def overlay(base, changes):
    out = {}
    for key, value in base.items():
        if isinstance(value, dict):
            out[key] = overlay(value, {})
        else:
            out[key] = copy.deepcopy(value)
    for key, value in changes.items():
        if isinstance(value, dict):
            if len(value) == 1 and "$delete" in value and value["$delete"] is True:
                out.pop(key, None)
            else:
                base_value = out.get(key, {})
                if not isinstance(base_value, dict):
                    base_value = {}
                out[key] = overlay(base_value, value)
        else:
            out[key] = copy.deepcopy(value)
    return out
```

```python
# profiles.py
from layers import overlay

def resolve(profiles, name):
    if name not in profiles:
        raise KeyError(name)
    
    resolved = {}
    path = []
    stack = [(name, False)]
    
    while stack:
        node, processed = stack.pop()
        if node not in profiles:
            raise KeyError(node)
        if processed:
            spec = profiles[node]
            parents = spec.get("extends")
            if isinstance(parents, str):
                parents = [parents]
            elif parents is None:
                parents = []
            else:
                parents = list(parents)
            
            base = {}
            for parent in parents:
                base = overlay(base, resolved[parent])
            
            settings = spec.get("settings", {})
            resolved[node] = overlay(base, settings)
            path.pop()
        else:
            if node in path:
                idx = path.index(node)
                raise ValueError(tuple(path[idx:]))
            path.append(node)
            stack.append((node, True))
            
            spec = profiles[node]
            parents = spec.get("extends")
            if isinstance(parents, str):
                parents = [parents]
            elif parents is None:
                parents = []
            else:
                parents = list(parents)
            
            for parent in reversed(parents):
                if parent not in profiles:
                    raise KeyError(parent)
                if parent in path:
                    idx = path.index(parent)
                    raise ValueError(tuple(path[idx:] + [parent]))
                if parent in resolved:
                    continue
                stack.append((parent, False))
    
    return resolved[name]
```

---

## code-reservation-ledger#3 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:104.6s  total:108.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:✅  test_rollback:✅  test_validation:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=360, output_tokens=17248, load_s=0.002956115, prompt_eval_s=0.348902, eval_s=108.122598, provider_total_s=108.627262206
- code: 4/4 groups passed

# inventory.py


class Ledger:
    def __init__(self, stock):
        # Copy input so caller mutations cannot affect balances, holds, or history.
        self._skus = frozenset(stock.keys())
        self._free_stock = dict(stock)
        self._holds = {}            # hold_id -> {sku: qty}
        self._active_holds = set()  # hold_ids currently open
        self._used_hold_ids = set() # hold_ids ever used (closed or open)
        self._history = {}          # operation_id -> (action, hold_id, canonical_items)

    def available(self):
        # Fresh snapshot of free units for every original SKU, zeros included.
        return dict(self._free_stock)

    def apply(self, commands):
        # Materialize first so iteration errors propagate with state untouched.
        cmd_list = list(commands)

        # Snapshot for all-or-nothing rollback.
        snap = (
            dict(self._free_stock),
            {k: dict(v) for k, v in self._holds.items()},
            set(self._active_holds),
            set(self._used_hold_ids),
            dict(self._history),
        )

        try:
            for cmd in cmd_list:
                self._apply_one(cmd)
        except Exception:
            # Rollback balances, holds, and replay history exactly.
            self._free_stock = snap[0]
            self._holds = snap[1]
            self._active_holds = snap[2]
            self._used_hold_ids = snap[3]
            self._history = snap[4]
            raise

        return self.available()

    def _apply_one(self, cmd):
        operation_id, action, hold_id, items = cmd

        # --- structural validation ---
        if not isinstance(operation_id, str) or not operation_id:
            raise ValueError("operation_id must be a nonempty string")
        if not isinstance(hold_id, str) or not hold_id:
            raise ValueError("hold_id must be a nonempty string")
        if not isinstance(items, dict):
            raise ValueError("items must be a dict")
        if action not in ("hold", "cancel", "ship"):
            raise ValueError("invalid action")

        # --- items validation (applies even to replays) ---
        if action == "hold":
            if not items:
                raise ValueError("hold requires a nonempty items dict")
            for sku, qty in items.items():
                if sku not in self._skus:
                    raise ValueError("unknown SKU")
                if isinstance(qty, bool) or not isinstance(qty, int) or qty <= 0:
                    raise ValueError("quantity must be a positive integer")
        else:
            if items:
                raise ValueError("cancel and ship require empty items")

        # --- replay detection (key order ignored) ---
        canonical_items = tuple(sorted(items.items()))
        payload = (action, hold_id, canonical_items)
        if operation_id in self._history:
            if self._history[operation_id] == payload:
                return  # identical replay: no-op
            raise ValueError("conflict: replay with different payload")

        # --- execution ---
        if action == "hold":
            if hold_id in self._used_hold_ids:
                raise ValueError("hold_id already used")
            # Never overdraw: validate before mutating.
            for sku, qty in items.items():
                if self._free_stock[sku] < qty:
                    raise ValueError("insufficient stock")
            for sku, qty in items.items():
                self._free_stock[sku] -= qty
            self._holds[hold_id] = dict(items)
            self._active_holds.add(hold_id)
            self._used_hold_ids.add(hold_id)
        elif action == "cancel":
            if hold_id not in self._active_holds:
                raise ValueError("hold is not active")
            for sku, qty in self._holds[hold_id].items():
                self._free_stock[sku] += qty
            self._active_holds.remove(hold_id)
        else:  # ship
            if hold_id not in self._active_holds:
                raise ValueError("hold is not active")
            self._active_holds.remove(hold_id)

        # --- record for future replay checks ---
        self._history[operation_id] = payload

---

## code-priority-timeline#3 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:128.2s  total:132.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:✅  test_boundaries:✅  test_differential:✅  test_nested:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=348, output_tokens=18727, load_s=0.003365052, prompt_eval_s=0.336093, eval_s=131.714073, provider_total_s=132.226267404
- code: 4/4 groups passed · split by filename comments

# revisions.py

def resolve(feed):
    """Map each job to the payload of its highest non-deleting revision.

    A delete event has None for start, end, and priority.  Conflicting
    payloads for the same (job, revision) raise ValueError, even if that
    revision is superseded by a later one.
    """
    payload_by_revision = {}
    latest = {}  # job -> (revision, payload_or_None)

    for job, revision, start, end, priority in feed:
        is_delete = start is None and end is None and priority is None
        payload = None if is_delete else (start, end, priority)

        key = (job, revision)
        if key in payload_by_revision:
            if payload_by_revision[key] != payload:
                raise ValueError(
                    "conflicting payloads for %r: %r vs %r"
                    % (key, payload_by_revision[key], payload)
                )
        else:
            payload_by_revision[key] = payload

        current = latest.get(job)
        if current is None or revision > current[0]:
            latest[job] = (revision, payload)

    return {
        job: payload
        for job, (_, payload) in latest.items()
        if payload is not None
    }


# timeline.py
import heapq

from revisions import resolve


def assign(feed):
    """Return coalesced winning spans produced by a feed.

    Conflicts detected by resolve are propagated as ValueError.  The sweep
    line is O(n log n) time and O(n) space, independent of the time range.
    """
    resolved = resolve(feed)

    # Sweep-line events: (time, kind, priority, job, start, end)
    # kind 1 = add at start, kind 0 = remove at end.  Within a single time
    # the order is irrelevant because spans are computed between distinct
    # event times.
    events = []
    for job, (start, end, priority) in resolved.items():
        events.append((start, 1, priority, job, start, end))  # add
        events.append((end, 0, priority, job, start, end))    # remove

    events.sort(key=lambda e: (e[0], e[1]))

    spans = []
    heap = []  # (-priority, job, start, end); min-heap => highest priority,
               # ties broken by lexicographically smallest job
    prev = None
    index = 0
    total = len(events)

    while index < total:
        t = events[index][0]

        # Emit the occupied span from the previous event time to this one.
        if prev is not None and prev < t:
            # Drop intervals that ended at or before prev; they cannot
            # cover the open span (prev, t).
            while heap and heap[0][3] <= prev:
                heapq.heappop(heap)
            if heap:
                winner = heap[0][1]
                if (
                    spans
                    and spans[-1][1] == prev
                    and spans[-1][2] == winner
                ):
                    spans[-1] = (spans[-1][0], t, winner)
                else:
                    spans.append((prev, t, winner))

        # Apply every event at this time.  Adds enter the heap; removes are
        # handled lazily when they reach the top.
        while index < total and events[index][0] == t:
            _, kind, priority, job, start, end = events[index]
            if kind == 1:
                heapq.heappush(heap, (-priority, job, start, end))
            index += 1

        prev = t

    return spans

---

## code-stock-import#3 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:133.4s  total:136.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_csv:✅  test_replays:❌  test_nested-rollback:✅  test_stream-failure:❌
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=573, output_tokens=19592, load_s=0.00358234, prompt_eval_s=0.455426, eval_s=135.886655, provider_total_s=136.616207221
- code: 2/4 groups passed · split by filename comments · replays: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError · stream-failure: raise ValueError( ValueError: conflicting replay of event 'bad'

# rows.py
import csv
import re

_DELTA_RE = re.compile(r'[+-]?[0-9]{1,6}\Z')


def events(lines):
    reader = csv.reader(lines, dialect='excel', strict=True)
    try:
        header = next(reader)
    except StopIteration:
        raise ValueError("missing header") from None
    except csv.Error as exc:
        raise ValueError(f"malformed CSV header: {exc}") from exc

    if header != ['event', 'sku', 'delta']:
        raise ValueError(f"invalid header: {header!r}")

    try:
        for row in reader:
            if len(row) != 3:
                raise ValueError(
                    f"expected exactly 3 fields, got {len(row)}"
                )
            event, sku, delta_text = row
            if event == '':
                raise ValueError("event must be nonempty")
            if sku == '':
                raise ValueError("sku must be nonempty")
            if not _DELTA_RE.match(delta_text):
                raise ValueError(
                    f"invalid delta format: {delta_text!r}"
                )
            delta = int(delta_text)
            if delta == 0:
                raise ValueError("delta must be nonzero")
            yield event, sku, delta
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from exc


# stock.py
import sqlite3

from rows import events


def _apply_event(db, event, sku, delta):
    try:
        db.execute(
            "INSERT INTO log (event, sku, delta) VALUES (?, ?, ?)",
            (event, sku, delta),
        )
    except sqlite3.IntegrityError:
        row = db.execute(
            "SELECT sku, delta FROM log WHERE event = ?",
            (event,),
        ).fetchone()
        if row is None:
            raise ValueError(
                f"conflicting replay of event {event!r}"
            ) from None
        existing_sku, existing_delta = row
        if existing_sku == sku and existing_delta == delta:
            return  # identical replay: ignore
        raise ValueError(
            f"conflicting replay of event {event!r}"
        ) from None

    current_row = db.execute(
        "SELECT qty FROM stock WHERE sku = ?",
        (sku,),
    ).fetchone()
    current = current_row[0] if current_row is not None else 0
    new_qty = current + delta
    if new_qty < 0:
        raise ValueError(
            f"negative quantity would result for sku {sku!r}"
        ) from None

    db.execute(
        "INSERT INTO stock (sku, qty) VALUES (?, ?) "
        "ON CONFLICT(sku) DO UPDATE SET qty = ?",
        (sku, new_qty, new_qty),
    )


def ingest(db, lines):
    count = 0
    if db.in_transaction:
        db.execute("SAVEPOINT stock_import")
        try:
            for event, sku, delta in events(iter(lines)):
                _apply_event(db, event, sku, delta)
                count += 1
            db.execute("RELEASE SAVEPOINT stock_import")
        except Exception:
            db.execute("ROLLBACK TO stock_import")
            raise
        return count
    with db:
        for event, sku, delta in events(iter(lines)):
            _apply_event(db, event, sku, delta)
            count += 1
        return count

---

## code-cache-tests#3 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:128.3s  total:136.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_expiry:❌  test_overwrite:❌  test_versions:❌  test_contracts:❌
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=355, output_tokens=21938, load_s=0.002772328, prompt_eval_s=0.349894, eval_s=135.396152999, provider_total_s=135.99921884
- code: 0/4 groups passed · expiry: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct cache · overwrite: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct cache · versions: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct cache · contracts: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct cache

# test_cache.py
import unittest
from cache import Cache


class TestCache(unittest.TestCase):
    def setUp(self):
        # Every test starts with a fresh, independent cache.
        self.cache = Cache()

    # --- basic get / put ---------------------------------------------------

    def test_get_missing_key_returns_none(self):
        self.assertIsNone(self.cache.get("missing", 1))

    def test_put_and_get_before_expiry(self):
        self.assertEqual(self.cache.put("a", 42, 10, None, 1), 1)
        self.assertEqual(self.cache.get("a", 5), (1, 42))

    def test_entry_lives_until_expiry_tick(self):
        # put at now=1 with ttl=5 => entry expires at tick 6
        self.cache.put("a", 1, 5, None, 1)
        self.assertEqual(self.cache.get("a", 5), (1, 1))
        self.assertIsNone(self.cache.get("a", 6))

    def test_reading_never_changes_expiry(self):
        # ttl=3 => expires at tick 4
        self.cache.put("a", 1, 3, None, 1)
        self.assertEqual(self.cache.get("a", 2), (1, 1))
        self.assertEqual(self.cache.get("a", 3), (1, 1))
        self.assertEqual(self.cache.get("a", 3), (1, 1))
        self.assertIsNone(self.cache.get("a", 4))

    # --- versions ----------------------------------------------------------

    def test_first_write_returns_version_one(self):
        self.assertEqual(self.cache.put("a", 1, 100, None, 1), 1)

    def test_versions_advance_by_one_per_successful_write(self):
        self.assertEqual(self.cache.put("a", 1, 100, None, 1), 1)
        self.assertEqual(self.cache.put("a", 2, 100, 1, 2), 2)
        self.assertEqual(self.cache.put("a", 3, 100, 2, 3), 3)

    def test_version_advances_across_expiry(self):
        self.cache.put("a", 1, 1, None, 1)  # v1, expires at 2
        self.assertIsNone(self.cache.get("a", 2))
        # No live entry: expected=None creates the next version (2).
        self.assertEqual(self.cache.put("a", 2, 100, None, 3), 2)
        self.assertEqual(self.cache.get("a", 3), (2, 2))

    # --- conditional writes ------------------------------------------------

    def test_conditional_write_matches_live_version(self):
        self.assertEqual(self.cache.put("a", 1, 100, None, 1), 1)
        self.assertEqual(self.cache.put("a", 2, 100, 1, 2), 2)
        self.assertEqual(self.cache.get("a", 2), (2, 2))

    def test_conditional_write_fails_on_stale_expected(self):
        self.assertEqual(self.cache.put("a", 1, 100, None, 1), 1)
        self.assertEqual(self.cache.put("a", 2, 100, 1, 2), 2)
        # live version is 2; expected 1 is stale
        self.assertIsNone(self.cache.put("a", 3, 100, 1, 3))
        self.assertEqual(self.cache.get("a", 3), (2, 2))

    def test_conditional_write_none_fails_when_present(self):
        self.assertEqual(self.cache.put("a", 1, 100, None, 1), 1)
        self.assertIsNone(self.cache.put("a", 2, 100, None, 2))
        self.assertEqual(self.cache.get("a", 2), (1, 1))

    def test_conditional_write_none_succeeds_when_absent(self):
        self.cache.put("a", 1, 1, None, 1)  # expires at 2
        self.assertIsNone(self.cache.get("a", 2))
        self.assertEqual(self.cache.put("a", 2, 100, None, 3), 2)
        self.assertEqual(self.cache.get("a", 3), (2, 2))

    def test_conditional_write_version_fails_after_expiry(self):
        self.cache.put("a", 1, 1, None, 1)  # v1, expires at 2
        self.assertIsNone(self.cache.get("a", 2))
        # expected refers to a version that is no longer live
        self.assertIsNone(self.cache.put("a", 2, 100, 1, 3))
        # expected=None succeeds with the next version
        self.assertEqual(self.cache.put("a", 2, 100, None, 3), 2)
        self.assertEqual(self.cache.get("a", 3), (2, 2))

    def test_failed_conditional_write_changes_nothing(self):
        self.assertEqual(self.cache.put("a", 1, 100, None, 1), 1)
        self.assertIsNone(self.cache.put("a", 2, 100, 99, 2))
        self.assertIsNone(self.cache.put("a", 3, 100, None, 3))
        self.assertEqual(self.cache.get("a", 3), (1, 1))

    # --- overwrite / expiry interactions -----------------------------------

    def test_overwrite_replaces_value_and_resets_expiry(self):
        self.cache.put("a", 1, 5, None, 1)  # v1, would expire at 6
        self.assertEqual(self.cache.put("a", 2, 10, 1, 2), 2)  # v2, expires at 12
        # old expiry (6) passed; new expiry (12) keeps entry alive
        self.assertEqual(self.cache.get("a", 7), (2, 2))
        self.assertIsNone(self.cache.get("a", 12))

    def test_versions_are_per_key(self):
        self.assertEqual(self.cache.put("a", 1, 100, None, 1), 1)
        self.assertEqual(self.cache.put("b", 1, 100, None, 1), 1)
        self.assertEqual(self.cache.put("a", 2, 100, 1, 2), 2)
        self.assertEqual(self.cache.get("b", 2), (1, 1))

    def test_expiry_is_per_key(self):
        self.cache.put("a", 1, 1, None, 1)  # expires at 2
        self.cache.put("b", 2, 100, None, 1)
        self.assertIsNone(self.cache.get("a", 2))
        self.assertEqual(self.cache.get("b", 2), (1, 2))

    # --- falsy values ------------------------------------------------------

    def test_falsy_values_are_not_confused_with_missing(self):
        for value in [None, 0, "", [], {}, False, 0.0]:
            with self.subTest(value=value):
                self.cache.put("key", value, 100, None, 1)
                result = self.cache.get("key", 2)
                self.assertIsNotNone(result)
                self.assertEqual(result, (1, value))

    # --- ttl validation ----------------------------------------------------

    def test_invalid_ttl_raises_value_error(self):
        invalid_ttls = [True, False, 0, -1, -5, 1.5, 10.0, "10", None, [], {}]
        for ttl in invalid_ttls:
            with self.subTest(ttl=ttl):
                with self.assertRaises(ValueError):
                    self.cache.put("a", 1, ttl, None, 1)

    def test_invalid_ttl_does_not_change_state(self):
        self.assertEqual(self.cache.put("a", 1, 10, None, 1), 1)
        with self.assertRaises(ValueError):
            self.cache.put("a", 2, "invalid", None, 2)
        self.assertEqual(self.cache.get("a", 2), (1, 1))

---

## code-wire-resync#3 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:166.7s  total:171.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_corruption-and-recovery:✅  test_noisy-stream:✅  test_bounded-recovery:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=367, output_tokens=25812, load_s=0.002718709, prompt_eval_s=0.349478, eval_s=170.913488, provider_total_s=171.540709005
- code: 4/4 groups passed

# wire.py
class Decoder:
    """Decoder for a continuous byte stream of framed sensor data.

    Frames are delimited by 0x7E.  Inside a frame, 0x7D escapes the next
    byte: 0x7D 0x5D -> 0x7D and 0x7D 0x5E -> 0x7E.  Unescaped 0x5D/0x5E are
    ordinary data.  A frame consists of two little-endian length bytes,
    that many payload bytes (0..4096), and one checksum byte.  The sum of
    all unescaped bytes (length + payload + checksum) must be divisible by
    256.  Invalid candidates are dropped silently and decoding resumes at
    the next delimiter.
    """

    def __init__(self):
        self.state = 'SEEK_START'   # before first delimiter
        self.raw_state = 'NORMAL'   # NORMAL / ESCAPE (after 0x7D)
        self.frame_state = 'LEN1'   # LEN1 / LEN2 / PAYLOAD / CHECKSUM / DONE
        self.len_low = 0
        self.length = 0
        self.payload = bytearray()
        self.payload_count = 0
        self.checksum_sum = 0
        self.checksum_read = False
        self.invalid = False

    def _reset_frame(self):
        """Reset frame parsing state for a new candidate."""
        self.invalid = False
        self.checksum_read = False
        self.checksum_sum = 0
        self.payload = bytearray()
        self.payload_count = 0
        self.length = 0
        self.len_low = 0
        self.frame_state = 'LEN1'
        self.raw_state = 'NORMAL'

    def _feed_unescaped(self, byte: int):
        """Feed one unescaped byte into the frame parser."""
        if self.invalid:
            return
        if self.frame_state == 'LEN1':
            self.len_low = byte
            self.checksum_sum += byte
            self.frame_state = 'LEN2'
        elif self.frame_state == 'LEN2':
            self.length = self.len_low | (byte << 8)
            self.checksum_sum += byte
            if self.length > 4096:
                self.invalid = True
                return
            if self.length == 0:
                self.frame_state = 'CHECKSUM'
            else:
                self.frame_state = 'PAYLOAD'
                self.payload_count = 0
        elif self.frame_state == 'PAYLOAD':
            self.payload.append(byte)
            self.checksum_sum += byte
            self.payload_count += 1
            if self.payload_count == self.length:
                self.frame_state = 'CHECKSUM'
        elif self.frame_state == 'CHECKSUM':
            self.checksum_sum += byte
            self.checksum_read = True
            self.frame_state = 'DONE'
        else:  # DONE – extra bytes after checksum are invalid
            self.invalid = True

    def feed(self, chunk: bytes) -> list[bytes]:
        """Process *chunk* and return completed payloads in order."""
        results: list[bytes] = []

        for b in chunk:
            if self.state == 'SEEK_START':
                if b == 0x7E:
                    self.state = 'IN_FRAME'
                    self._reset_frame()
                # otherwise discard until first delimiter
            else:  # IN_FRAME
                if b == 0x7E:
                    # Closing delimiter always wins, even after an escape byte.
                    if self.raw_state == 'ESCAPE':
                        self.invalid = True  # dangling 0x7D
                    if not self.invalid and self.checksum_read:
                        if self.checksum_sum % 256 == 0:
                            results.append(bytes(self.payload))
                    # This delimiter also opens the next candidate.
                    self._reset_frame()
                else:
                    if self.raw_state == 'ESCAPE':
                        if b == 0x5D:
                            self._feed_unescaped(0x7D)
                            self.raw_state = 'NORMAL'
                        elif b == 0x5E:
                            self._feed_unescaped(0x7E)
                            self.raw_state = 'NORMAL'
                        else:
                            # Any other escape (or dangling 0x7D) is invalid.
                            self.invalid = True
                            self.raw_state = 'NORMAL'
                    else:
                        if b == 0x7D:
                            self.raw_state = 'ESCAPE'
                        else:
                            # Unescaped 0x5D/0x5E are ordinary data.
                            self._feed_unescaped(b)
                            self.raw_state = 'NORMAL'

        return results

---

## code-reversible-circuit#3 [nemotron-3.5-bolt:latest]

- model: `nemotron-3.5-bolt:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:207.0s  total:211.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_local-conflicts:✅  test_undo-and-branch:✅  test_graph-oracle:✅  test_large-branches:✅
- Ollama: tag_digest=d6d3deeca27134af015d1ab4d57ee655dd6d624dbef4f5dfd18f4b54f76bb554, done_reason=stop, prompt_tokens=314, output_tokens=28828, load_s=0.002406157, prompt_eval_s=0.300627, eval_s=210.659279, provider_total_s=211.227345566
- code: 4/4 groups passed

# circuit.py


class Circuit:
    """Rollback-friendly union-find maintaining XOR constraints over n signals.

    Each wire (a, b, bit) enforces signal[a] ^ signal[b] == bit.  Wires are
    recorded on a stack and removed in LIFO order by ``pop``.  A spanning
    forest of the active wires is kept in a union-find structure without path
    compression (so it can be rolled back).  Non-tree wires that contradict
    the tree path are counted per component; a component with any such wire is
    inconsistent.

    Because updates are strictly LIFO, a non-tree edge pushed after a tree
    edge is always popped before that tree edge, so rollbacking a union never
    leaves an active replacement edge dangling; the forest stays valid.
    """

    def __init__(self, n):
        self.n = n
        self.parent = list(range(n))
        self.rank = [0] * n
        self.xor_to_parent = [0] * n
        self.contradiction = [0] * n  # meaningful only for roots
        self.wires = []  # undo record for every pushed wire

    def find(self, x):
        """Return (root, xor from x to root).  No path compression."""
        xor = 0
        parent = self.parent
        xorp = self.xor_to_parent
        while parent[x] != x:
            xor ^= xorp[x]
            x = parent[x]
        return x, xor

    def push(self, a, b, bit):
        ra, xa = self.find(a)
        rb, xb = self.find(b)
        parent = self.parent
        rank = self.rank
        xorp = self.xor_to_parent
        contrad = self.contradiction

        if ra == rb:
            # Wire inside one component: check consistency with the tree path.
            if (xa ^ xb) == bit:
                self.wires.append(('none',))
            else:
                root = ra
                old = contrad[root]
                contrad[root] = old + 1
                self.wires.append(('contradiction', root, old))
            return None

        # Wire connects two components: union them so the constraint holds.
        # We need ra ^ rb == bit ^ xa ^ xb.
        need = bit ^ xa ^ xb
        if rank[ra] < rank[rb]:
            child, root = ra, rb
        elif rank[ra] > rank[rb]:
            child, root = rb, ra
        else:
            child, root = ra, rb

        old_rank = rank[root]
        old_contrad_child = contrad[child]
        old_contrad_root = contrad[root]

        parent[child] = root
        xorp[child] = need
        if rank[child] == rank[root]:
            rank[root] = old_rank + 1
        contrad[root] = old_contrad_child + old_contrad_root

        self.wires.append(('union', child, root, old_rank,
                           old_contrad_child, old_contrad_root))
        return None

    def pop(self):
        if not self.wires:
            raise IndexError("pop from empty circuit")
        entry = self.wires.pop()
        kind = entry[0]
        if kind == 'none':
            return None
        if kind == 'contradiction':
            _, root, old = entry
            self.contradiction[root] = old
            return None
        # 'union'
        _, child, root, old_rank, old_contrad_child, old_contrad_root = entry
        self.parent[child] = child
        self.xor_to_parent[child] = 0
        self.rank[root] = old_rank
        self.contradiction[child] = old_contrad_child
        self.contradiction[root] = old_contrad_root
        return None

    def relation(self, a, b):
        ra, xa = self.find(a)
        rb, xb = self.find(b)
        if ra != rb:
            return None
        if self.contradiction[ra] > 0:
            return -1
        return xa ^ xb

---

## code-chip-maze [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:172.9s  total:209.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:❌  test_ties-and-validation:❌  test_exhaustive-routes:❌  test_large-maps:❌
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=275, output_tokens=5499, load_s=0.033306317, prompt_eval_s=1.612237, eval_s=207.813812, provider_total_s=209.565552594
- code: 0/4 groups passed · consumables: ^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: revisit the junction carrying a chip · ties-and-validation: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError · exhaustive-routes: ^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: ('BA.aSGaAa', 'R') · large-maps: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError

```python
# escape.py
from collections import deque


def escape(rows):
    # --- Validation ---
    if not isinstance(rows, list) or len(rows) == 0:
        raise ValueError("Map must be a nonempty list")
    h = len(rows)
    w = len(rows[0])
    if w == 0:
        raise ValueError("Map must have positive width")
    for i, r in enumerate(rows):
        if not isinstance(r, str) or len(r) != w:
            raise ValueError(f"Row {i} has invalid length")

    valid = set('SG#.abAB')
    s_count = 0
    g_count = 0
    sr = sc = gr = gc = -1
    chips = []  # (row, col, 'a'|'b')

    for i in range(h):
        for j in range(w):
            c = rows[i][j]
            if c not in valid:
                raise ValueError(f"Invalid character {c!r} at ({i},{j})")
            if c == 'S':
                s_count += 1
                sr, sc = i, j
            elif c == 'G':
                g_count += 1
                gr, gc = i, j
            elif c in 'ab':
                chips.append((i, j, c))

    if s_count != 1:
        raise ValueError("Must have exactly one S")
    if g_count != 1:
        raise ValueError("Must have exactly one G")
    if len(chips) > 6:
        raise ValueError("At most 6 chips allowed")

    # --- Precompute chip info ---
    n_chips = len(chips)
    chip_index = {}
    for idx, (r, c, t) in enumerate(chips):
        chip_index[(r, c)] = idx
    chip_type = [t for (_, _, t) in chips]

    # --- BFS over state = (row, col, a_held, b_held, collected_mask) ---
    start = (sr, sc, 0, 0, 0)
    directions = [(1, 0, 'D'), (0, -1, 'L'), (0, 1, 'R'), (-1, 0, 'U')]

    def transition(r, c, ah, bh, mask):
        """Return list of (nr, nc, nah, nbh, nmask, direction) for valid moves, in D L R U order."""
        results = []
        for dr, dc, d in directions:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= h or nc < 0 or nc >= w:
                continue
            cell = rows[nr][nc]
            if cell == '#':
                continue
            nah, nbh, nmask = ah, bh, mask
            if cell in 'ab' and (nr, nc) in chip_index:
                idx = chip_index[(nr, nc)]
                if not (mask & (1 << idx)):
                    nmask |= (1 << idx)
                    if cell == 'a':
                        nah += 1
                    else:
                        nbh += 1
            if cell == 'A':
                if nah <= 0:
                    continue
                nah -= 1
            if cell == 'B':
                if nbh <= 0:
                    continue
                nbh -= 1
            results.append((nr, nc, nah, nbh, nmask, d))
        return results

    dist = {start: 0}
    q = deque([start])
    while q:
        state = q.popleft()
        r, c, ah, bh, mask = state
        d = dist[state]
        for nr, nc, nah, nbh, nmask, _ in transition(r, c, ah, bh, mask):
            nstate = (nr, nc, nah, nbh, nmask)
            if nstate not in dist:
                dist[nstate] = d + 1
                q.append(nstate)

    # --- Find shortest distance to G ---
    best_d = None
    for state, d in dist.items():
        if state[0] == gr and state[1] == gc:
            if best_d is None or d < best_d:
                best_d = d

    if best_d is None:
        return None

    # --- Greedy lexicographic reconstruction ---
    path = []
    cur = start
    remaining = best_d
    while remaining > 0:
        r, c, ah, bh, mask = cur
        for nr, nc, nah, nbh, nmask, d in transition(r, c, ah, bh, mask):
            nstate = (nr, nc, nah, nbh, nmask)
            if nstate in dist and dist[nstate] == remaining - 1:
                path.append(d)
                cur = nstate
                remaining -= 1
                break
        else:
            return None  # should not reach here
    return ''.join(path)
```

---

## code-build-schedule [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:290.7s  total:320.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=316, output_tokens=8026, load_s=0.034469399, prompt_eval_s=0.69215, eval_s=319.437351, provider_total_s=320.492620643
- code: 4/4 groups passed

```python
# scheduler.py
import heapq
from collections import deque


def schedule(jobs, workers):
    if workers < 1:
        raise ValueError("workers must be at least 1")

    n = len(jobs)
    if n == 0:
        return []

    # Validate all prerequisites exist in jobs
    for job, (dur, prereqs) in jobs.items():
        for p in prereqs:
            if p not in jobs:
                raise ValueError(f"Missing dependency: {p}")

    # Build dependency structures without mutating jobs
    dependents = {job: set() for job in jobs}
    prereq_counts = {}

    for job, (dur, prereqs) in jobs.items():
        prereq_set = set(prereqs)
        prereq_counts[job] = len(prereq_set)
        for p in prereq_set:
            dependents[p].add(job)

    # Topological sort via Kahn's algorithm (also detects cycles)
    in_degree = dict(prereq_counts)
    queue = deque()
    for job in jobs:
        if in_degree[job] == 0:
            queue.append(job)

    topo_order = []
    while queue:
        node = queue.popleft()
        topo_order.append(node)
        for dep in dependents[node]:
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                queue.append(dep)

    if len(topo_order) != n:
        raise ValueError("Cycle detected in job dependencies")

    # Compute static critical-path priorities in reverse topological order
    # priority[job] = own duration + max(priority of direct dependents, 0)
    priority = {}
    for job in reversed(topo_order):
        dep_prios = [priority[d] for d in dependents[job]]
        priority[job] = jobs[job][0] + max(dep_prios, default=0)

    # --- Scheduling simulation ---
    # At most n jobs can run concurrently, so cap worker slots
    num_workers = min(workers, n)

    # Ready jobs: min-heap on (-priority, name) → highest priority, then lexicographically smallest
    ready = []
    for job in jobs:
        if prereq_counts[job] == 0:
            heapq.heappush(ready, (-priority[job], job))

    # Free workers: min-heap of worker IDs (always assign lowest first)
    free_workers = list(range(num_workers))
    heapq.heapify(free_workers)

    # Completion events: min-heap on (finish_time, worker_id, job_name)
    events = []

    # Track remaining unresolved prerequisites per job
    remaining = dict(prereq_counts)

    results = []

    def try_assign(current_time):
        """Assign ready jobs to free workers (lowest worker ID first)."""
        while free_workers and ready:
            worker = heapq.heappop(free_workers)
            _, job_name = heapq.heappop(ready)
            duration = jobs[job_name][0]
            finish_time = current_time + duration
            heapq.heappush(events, (finish_time, worker, job_name))
            results.append((job_name, worker, current_time, finish_time))

    # Initial assignment at time zero
    try_assign(0)

    # Process completion events chronologically
    while events:
        finish_time = events[0][0]

        # Process ALL finishes at this time first
        while events and events[0][0] == finish_time:
            _, worker, job_name = heapq.heappop(events)
            # Worker becomes free
            heapq.heappush(free_workers, worker)
            # Propagate completion to dependents
            for dep in dependents[job_name]:
                remaining[dep] -= 1
                if remaining[dep] == 0:
                    heapq.heappush(ready, (-priority[dep], dep))

        # Fill freed workers with newly ready jobs
        try_assign(finish_time)

    return results
```

---

## code-stream-log [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:309.7s  total:343.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_errors:✅  test_streaming:✅  test_integration:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=334, output_tokens=8454, load_s=0.029332906, prompt_eval_s=0.612099, eval_s=343.032615, provider_total_s=343.775819927
- code: 4/4 groups passed

```python
# frames.py


def decode(chunks):
    """Decode frames from a one-shot iterable of bytes chunks.

    Each frame is: <decimal_count>:<count_bytes>,
    where count is 0-65535 with no leading zeros (except "0" itself).
    Yields the payload bytes for each complete frame.
    Raises ValueError for malformed or incomplete input.
    """
    state = 'LENGTH'
    length_val = 0
    length_started = False
    payload = bytearray()
    payload_expected = 0
    payload_received = 0

    for chunk in chunks:
        for byte in chunk:
            if state == 'LENGTH':
                if 0x30 <= byte <= 0x39:
                    digit = byte - 0x30
                    if not length_started:
                        length_val = digit
                        length_started = True
                    else:
                        if length_val == 0:
                            raise ValueError("leading zero in length prefix")
                        length_val = length_val * 10 + digit
                        if length_val > 65535:
                            raise ValueError("length exceeds 65535")
                elif byte == 0x3A:  # ':'
                    if not length_started:
                        raise ValueError("empty length prefix")
                    payload_expected = length_val
                    payload_received = 0
                    payload = bytearray()
                    if payload_expected == 0:
                        state = 'COMMA'
                    else:
                        state = 'PAYLOAD'
                else:
                    raise ValueError(
                        f"unexpected byte 0x{byte:02x} in length prefix"
                    )
            elif state == 'PAYLOAD':
                payload.append(byte)
                payload_received += 1
                if payload_received == payload_expected:
                    state = 'COMMA'
            elif state == 'COMMA':
                if byte == 0x2C:  # ','
                    yield bytes(payload)
                    state = 'LENGTH'
                    length_val = 0
                    length_started = False
                    payload = bytearray()
                    payload_expected = 0
                    payload_received = 0
                else:
                    raise ValueError(
                        f"expected comma, got 0x{byte:02x}"
                    )

    if state == 'LENGTH':
        if length_started:
            raise ValueError("incomplete length prefix")
    elif state == 'PAYLOAD':
        raise ValueError("incomplete payload")
    elif state == 'COMMA':
        raise ValueError("incomplete frame: missing terminating comma")
```

```python
# logbook.py

import json

from frames import decode


def _reject_duplicate_keys(pairs):
    """object_pairs_hook that raises on duplicate JSON keys."""
    d = {}
    for key, value in pairs:
        if key in d:
            raise ValueError(f"duplicate JSON key: {key!r}")
        d[key] = value
    return d


def totals(chunks):
    """Aggregate sensor deltas from a stream of JSON frame payloads.

    Returns a dict mapping sensor name to the sum of its deltas.
    Raises ValueError for any invalid record or frame.
    """
    sums = {}
    for payload in decode(chunks):
        # payload.decode('utf-8') raises UnicodeDecodeError (a ValueError subclass)
        # json.loads raises JSONDecodeError (a ValueError subclass)
        # _reject_duplicate_keys raises ValueError
        record = json.loads(
            payload.decode('utf-8'),
            object_pairs_hook=_reject_duplicate_keys,
        )

        if not isinstance(record, dict):
            raise ValueError("record must be a JSON object")

        if set(record) != {'sensor', 'delta'}:
            raise ValueError(
                "record must have exactly keys 'sensor' and 'delta'"
            )

        sensor = record['sensor']
        delta = record['delta']

        if not isinstance(sensor, str) or sensor == '':
            raise ValueError("'sensor' must be a nonempty string")

        if isinstance(delta, bool) or not isinstance(delta, int):
            raise ValueError("'delta' must be an integer (booleans excluded)")

        sums[sensor] = sums.get(sensor, 0) + delta

    return sums
```

---

## code-regression-tests [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:215.4s  total:430.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:❌  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:—  test_capacity:—  test_order:—  test_contracts:—
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=289, output_tokens=11965, load_s=0.032612418, prompt_eval_s=0.661176, eval_s=429.497552, provider_total_s=430.580456733
- code: expected 1 source blocks, received 2

```python
# test_shipments.py
import unittest
from shipments import plan


class TestValidation(unittest.TestCase):
    """Parameter validation: limit, slots, and weights must be positive built-in ints (not bool)."""

    def test_limit_zero_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 0, 5)

    def test_limit_negative_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], -1, 5)

    def test_limit_true_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], True, 5)

    def test_limit_false_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], False, 5)

    def test_limit_float_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10.0, 5)

    def test_limit_string_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], "10", 5)

    def test_limit_none_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], None, 5)

    def test_slots_zero_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, 0)

    def test_slots_negative_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, -3)

    def test_slots_true_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, True)

    def test_slots_false_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, False)

    def test_slots_float_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, 2.0)

    def test_slots_string_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, "5")

    def test_weight_zero_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 0)], 10, 5)

    def test_weight_negative_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", -1)], 10, 5)

    def test_weight_true_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", True)], 10, 5)

    def test_weight_false_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", False)], 10, 5)

    def test_weight_float_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1.5)], 10, 5)

    def test_weight_string_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", "3")], 10, 5)

    def test_weight_exceeds_limit_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 11)], 10, 5)

    def test_weight_exceeds_limit_among_valid_items_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 5), ("b", 99)], 10, 5)

    def test_invalid_limit_with_empty_items_raises(self):
        with self.assertRaises(ValueError):
            plan([], 0, 5)

    def test_invalid_limit_negative_with_empty_items_raises(self):
        with self.assertRaises(ValueError):
            plan([], -4, 5)

    def test_invalid_limit_bool_with_empty_items_raises(self):
        with self.assertRaises(ValueError):
            plan([], True, 5)

    def test_invalid_slots_with_empty_items_raises(self):
        with self.assertRaises(ValueError):
            plan([], 10, 0)

    def test_invalid_slots_negative_with_empty_items_raises(self):
        with self.assertRaises(ValueError):
            plan([], 10, -1)

    def test_invalid_slots_bool_with_empty_items_raises(self):
        with self.assertRaises(ValueError):
            plan([], 10, False)


class TestEmptyAndSingleItem(unittest.TestCase):
    """Basic functionality with zero or one item."""

    def test_empty_returns_empty_list(self):
        self.assertEqual(plan([], 10, 5), [])

    def test_single_item_returns_one_batch(self):
        self.assertEqual(plan([("a", 3)], 10, 5), [("a",)])

    def test_single_item_weight_equals_limit(self):
        self.assertEqual(plan([("a", 10)], 10, 5), [("a",)])

    def test_single_item_slot_one(self):
        self.assertEqual(plan([("a", 1)], 10, 1), [("a",)])

    def test_single_item_minimum_valid_values(self):
        self.assertEqual(plan([("x", 1)], 1, 1), [("x",)])


class TestWeightConstraint(unittest.TestCase):
    """Items split into new batches when adding them would exceed the weight limit."""

    def test_two_items_fits(self):
        self.assertEqual(plan([("a", 2), ("b", 3)], 5, 10), [("a", "b")])

    def test_two_items_exact_limit(self):
        self.assertEqual(plan([("a", 5), ("b", 5)], 10, 10), [("a", "b")])

    def test_two_items_overflow(self):
        self.assertEqual(plan([("a", 5), ("b", 6)], 10, 10), [("a",), ("b",)])

    def test_three_items_all_separate(self):
        self.assertEqual(plan([("a", 4), ("b", 4), ("c", 4)], 7, 10),
                         [("a",), ("b",), ("c",)])

    def test_cascade_weight_overflows(self):
        # a: w=3, b: 3+3=6>5 new, c: 3+3=6>5 new
        self.assertEqual(plan([("a", 3), ("b", 3), ("c", 3)], 5, 10),
                         [("a",), ("b",), ("c",)])

    def test_weight_exact_then_overflow(self):
        # a: w=10, b: 10+1=11>10 new
        self.assertEqual(plan([("a", 10), ("b", 1)], 10, 10), [("a",), ("b",)])


class TestSlotConstraint(unittest.TestCase):
    """Items split into new batches when adding them would exceed the slot count."""

    def test_two_items_slot_two(self):
        self.assertEqual(plan([("a", 1), ("b", 1)], 100, 2), [("a", "b")])

    def test_three_items_slot_two(self):
        self.assertEqual(plan([("a", 1), ("b", 1), ("c", 1)], 100, 2),
                         [("a", "b"), ("c",)])

    def test_slot_one_each_item_separate(self):
        self.assertEqual(plan([("a", 1), ("b", 1), ("c", 1)], 100, 1),
                         [("a",), ("b",), ("c",)])

    def test_slot_constraint_not_weight(self):
        # Weights are tiny so weight never overflows; slots=2 forces split
        self.assertEqual(plan([("a", 1), ("b", 1), ("c", 1), ("d", 1)], 1000, 2),
                         [("a", "b"), ("c", "d")])


class TestInteractingConstraints(unittest.TestCase):
    """Both weight and slot limits interact."""

    def test_weight_triggers_before_slot(self):
        # a: w=3, count=1. b: 3+3=6>5 → weight overflows first
        self.assertEqual(plan([("a", 3), ("b", 3)], 5, 10), [("a",), ("b",)])

    def test_slot_triggers_before_weight(self):
        # a: w=1, count=1. b: count would be 2>1 → slot overflows
        self.assertEqual(plan([("a", 1), ("b", 1)], 100, 1), [("a",), ("b",)])

    def test_both_constraints_alternate(self):
        # limit=4, slots=2
        # a: w=2, count=1
        # b: w=2, 2+2=4<=4, count=2<=2 → fits
        # c: w=1, 4+1=5>4 → weight overflow
        #   c: w=1, count=1
        # d: w=3, 1+3=4<=4, count=2<=2 → fits
        self.assertEqual(plan([("a", 2), ("b", 2), ("c", 1), ("d", 3)], 4, 2),
                         [("a", "b"), ("c", "d")])

    def test_larger_mixed_scenario(self):
        # limit=5, slots=2
        # a: w=2, cnt=1
        # b: w=3, 2+3=5<=5, cnt=2<=2 → fits
        # c: w=1, 5+1=6>5 → new batch; w=1, cnt=1
        # d: w=4, 1+4=5<=5, cnt=2<=2 → fits
        # e: w=1, 5+1=6>5 → new batch; w=1, cnt=1
        self.assertEqual(plan([("a", 2), ("b", 3), ("c", 1), ("d", 4), ("e", 1)], 5, 2),
                         [("a", "b"), ("c", "d"), ("e",)])


class TestOrderAndStructure(unittest.TestCase):
    """Arrival order is preserved; no sorting, splitting, or reordering."""

    def test_arrival_order_preserved(self):
        self.assertEqual(plan([("z", 1), ("a", 1), ("m", 1)], 10, 5),
                         [("z", "a", "m")])

    def test_no_sorting_across_batches(self):
        self.assertEqual(plan([("d", 2), ("a", 2), ("b", 2)], 3, 5),
                         [("d",), ("a",), ("b",)])

    def test_result_is_list_of_tuples_of_str(self):
        result = plan([("a", 1), ("b", 2), ("c", 3)], 10, 5)
        self.assertIsInstance(result, list)
        for batch in result:
            self.assertIsInstance(batch, tuple)
            self.assertGreater(len(batch), 0)
            for label in batch:
                self.assertIsInstance(label, str)

    def test_no_empty_batches(self):
        result = plan([("a", 5), ("b", 5), ("c", 1)], 10, 10)
        for batch in result:
            self.assertGreater(len(batch), 0)


class TestRepeatedItems(unittest.TestCase):
    """Duplicate labels and duplicate pairs are allowed and handled correctly."""

    def test_duplicate_labels_same_batch(self):
        self.assertEqual(plan([("x", 1), ("x", 1), ("x", 1)], 10, 5),
                         [("x", "x", "x")])

    def test_duplicate_labels_split_by_slot(self):
        self.assertEqual(plan([("x", 1), ("x", 1), ("x", 1)], 10, 2),
                         [("x", "x"), ("x",)])

    def test_duplicate_pairs(self):
        self.assertEqual(plan([("a", 2), ("a", 2)]), )  # will raise; removed
        # Actually, let me fix this:
    def test_duplicate_pairs_fits(self):
        self.assertEqual(plan([("a", 2), ("a", 2)], 10, 5), [("a", "a")])

    def test_duplicate_pairs_split(self):
        self.assertEqual(plan([("a", 3), ("a", 3)], 5, 10), [("a",), ("a",)])


class TestInputPreservation(unittest.TestCase):
    """The input list and its elements must remain unchanged after the call."""

    def test_input_list_not_reordered(self):
        items = [("a", 1), ("b", 2), ("c", 3)]
        snapshot = list(items)
        plan(items, 10, 5)
        self.assertEqual(items, snapshot)

    def test_input_list_length_unchanged(self):
        items = [("a", 1), ("b", 2), ("c", 3), ("d", 4)]
        plan(items, 5, 2)
        self.assertEqual(len(items), 4)

    def test_input_weights_unchanged(self):
        items = [("a", 3), ("b", 4), ("c", 1)]
        weights = [w for _, w in items]
        plan(items, 10, 5)
        self.assertEqual([w for _, w in items], weights)

    def test_input_labels_unchanged(self):
        items = [("a", 1), ("b", 2), ("c", 3)]
        labels = [l for l, _ in items]
        plan(items, 10, 5)
        self.assertEqual([l for l, _ in items], labels)

    def test_input_not_modified_across_multiple_batches(self):
        items = [("p", 2), ("q", 2), ("r", 2), ("s", 2)]
        snapshot = list(items)
        plan(items, 3, 2)
        self.assertEqual(items, snapshot)


if __name__ == "__main__":
    unittest.main()
```

Wait, I have a broken test method `test_duplicate_pairs` that has an incomplete call. Let me fix that and clean up the final version.

```python
# test_shipments.py
import unittest
from shipments import plan


class TestValidation(unittest.TestCase):
    """Parameter validation: limit, slots, and weights must be positive built-in ints (not bool)."""

    def test_limit_zero_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 0, 5)

    def test_limit_negative_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], -1, 5)

    def test_limit_true_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], True, 5)

    def test_limit_false_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], False, 5)

    def test_limit_float_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10.0, 5)

    def test_limit_string_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], "10", 5)

    def test_limit_none_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], None, 5)

    def test_slots_zero_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, 0)

    def test_slots_negative_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, -3)

    def test_slots_true_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, True)

    def test_slots_false_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, False)

    def test_slots_float_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, 2.0)

    def test_slots_string_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, "5")

    def test_weight_zero_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 0)], 10, 5)

    def test_weight_negative_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", -1)], 10, 5)

    def test_weight_true_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", True)], 10, 5)

    def test_weight_false_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", False)], 10, 5)

    def test_weight_float_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1.5)], 10, 5)

    def test_weight_string_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", "3")], 10, 5)

    def test_weight_exceeds_limit_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 11)], 10, 5)

    def test_weight_exceeds_limit_among_valid_items_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 5), ("b", 99)], 10, 5)

    def test_invalid_limit_with_empty_items_raises(self):
        with self.assertRaises(ValueError):
            plan([], 0, 5)

    def test_invalid_limit_negative_with_empty_items_raises(self):
        with self.assertRaises(ValueError):
            plan([], -4, 5)

    def test_invalid_limit_bool_with_empty_items_raises(self):
        with self.assertRaises(ValueError):
            plan([], True, 5)

    def test_invalid_slots_with_empty_items_raises(self):
        with self.assertRaises(ValueError):
            plan([], 10, 0)

    def test_invalid_slots_negative_with_empty_items_raises(self):
        with self.assertRaises(ValueError):
            plan([], 10, -1)

    def test_invalid_slots_bool_with_empty_items_raises(self):
        with self.assertRaises(ValueError):
            plan([], 10, False)


class TestEmptyAndSingleItem(unittest.TestCase):
    """Basic functionality with zero or one item."""

    def test_empty_returns_empty_list(self):
        self.assertEqual(plan([], 10, 5), [])

    def test_single_item_returns_one_batch(self):
        self.assertEqual(plan([("a", 3)], 10, 5), [("a",)])

    def test_single_item_weight_equals_limit(self):
        self.assertEqual(plan([("a", 10)], 10, 5), [("a",)])

    def test_single_item_slot_one(self):
        self.assertEqual(plan([("a", 1)], 10, 1), [("a",)])

    def test_single_item_minimum_valid_values(self):
        self.assertEqual(plan([("x", 1)], 1, 1), [("x",)])


class TestWeightConstraint(unittest.TestCase):
    """Items split into new batches when adding them would exceed the weight limit."""

    def test_two_items_fit(self):
        self.assertEqual(plan([("a", 2), ("b", 3)], 5, 10), [("a", "b")])

    def test_two_items_exact_limit(self):
        self.assertEqual(plan([("a", 5), ("b", 5)], 10, 10), [("a", "b")])

    def test_two_items_overflow(self):
        self.assertEqual(plan([("a", 5), ("b", 6)], 10, 10), [("a",), ("b",)])

    def test_three_items_all_separate(self):
        self.assertEqual(plan([("a", 4), ("b", 4), ("c", 4)], 7, 10),
                         [("a",), ("b",), ("c",)])

    def test_cascade_weight_overflows(self):
        self.assertEqual(plan([("a", 3), ("b", 3), ("c", 3)], 5, 10),
                         [("a",), ("b",), ("c",)])

    def test_weight_exact_then_overflow(self):
        self.assertEqual(plan([("a", 10), ("b", 1)], 10, 10), [("a",), ("b",)])


class TestSlotConstraint(unittest.TestCase):
    """Items split into new batches when adding them would exceed the slot count."""

    def test_two_items_slot_two(self):
        self.assertEqual(plan([("a", 1), ("b", 1)], 100, 2), [("a", "b")])

    def test_three_items_slot_two(self):
        self.assertEqual(plan([("a", 1), ("b", 1), ("c", 1)], 100, 2),
                         [("a", "b"), ("c",)])

    def test_slot_one_each_item_separate(self):
        self.assertEqual(plan([("a", 1), ("b", 1), ("c", 1)], 100, 1),
                         [("a",), ("b",), ("c",)])

    def test_slot_constraint_not_weight(self):
        self.assertEqual(plan([("a", 1), ("b", 1), ("c", 1), ("d", 1)], 1000, 2),
                         [("a", "b"), ("c", "d")])


class TestInteractingConstraints(unittest.TestCase):
    """Both weight and slot limits interact."""

    def test_weight_triggers_before_slot(self):
        self.assertEqual(plan([("a", 3), ("b", 3)], 5, 10), [("a",), ("b",)])

    def test_slot_triggers_before_weight(self):
        self.assertEqual(plan([("a", 1), ("b", 1)], 100, 1), [("a",), ("b",)])

    def test_both_constraints_alternate(self):
        self.assertEqual(plan([("a", 2), ("b", 2), ("c", 1), ("d", 3)], 4, 2),
                         [("a", "b"), ("c", "d")])

    def test_larger_mixed_scenario(self):
        self.assertEqual(plan([("a", 2), ("b", 3), ("c", 1), ("d", 4), ("e", 1)], 5, 2),
                         [("a", "b"), ("c", "d"), ("e",)])


class TestOrderAndStructure(unittest.TestCase):
    """Arrival order is preserved; no sorting, splitting, or reordering."""

    def test_arrival_order_preserved(self):
        self.assertEqual(plan([("z", 1), ("a", 1), ("m", 1)], 10, 5),
                         [("z", "a", "m")])

    def test_no_sorting_across_batches(self):
        self.assertEqual(plan([("d", 2), ("a", 2), ("b", 2)], 3, 5),
                         [("d",), ("a",), ("b",)])

    def test_result_is_list_of_tuples_of_str(self):
        result = plan([("a", 1), ("b", 2), ("c", 3)], 10, 5)
        self.assertIsInstance(result, list)
        for batch in result:
            self.assertIsInstance(batch, tuple)
            self.assertGreater(len(batch), 0)
            for label in batch:
                self.assertIsInstance(label, str)

    def test_no_empty_batches(self):
        result = plan([("a", 5), ("b", 5), ("c", 1)], 10, 10)
        for batch in result:
            self.assertGreater(len(batch), 0)


class TestRepeatedItems(unittest.TestCase):
    """Duplicate labels and duplicate pairs are allowed and handled correctly."""

    def test_duplicate_labels_same_batch(self):
        self.assertEqual(plan([("x", 1), ("x", 1), ("x", 1)], 10, 5),
                         [("x", "x", "x")])

    def test_duplicate_labels_split_by_slot(self):
        self.assertEqual(plan([("x", 1), ("x", 1), ("x", 1)], 10, 2),
                         [("x", "x"), ("x",)])

    def test_duplicate_pairs_fit(self):
        self.assertEqual(plan([("a", 2), ("a", 2)], 10, 5), [("a", "a")])

    def test_duplicate_pairs_split(self):
        self.assertEqual(plan([("a", 3), ("a", 3)], 5, 10), [("a",), ("a",)])


class TestInputPreservation(unittest.TestCase):
    """The input list and its elements must remain unchanged after the call."""

    def test_input_list_not_reordered(self):
        items = [("a", 1), ("b", 2), ("c", 3)]
        snapshot = list(items)
        plan(items, 10, 5)
        self.assertEqual(items, snapshot)

    def test_input_list_length_unchanged(self):
        items = [("a", 1), ("b", 2), ("c", 3), ("d", 4)]
        plan(items, 5, 2)
        self.assertEqual(len(items), 4)

    def test_input_weights_unchanged(self):
        items = [("a", 3), ("b", 4), ("c", 1)]
        weights = [w for _, w in items]
        plan(items, 10, 5)
        self.assertEqual([w for _, w in items], weights)

    def test_input_labels_unchanged(self):
        items = [("a", 1), ("b", 2), ("c", 3)]
        labels = [l for l, _ in items]
        plan(items, 10, 5)
        self.assertEqual([l for l, _ in items], labels)

    def test_input_not_modified_across_multiple_batches(self):
        items = [("p", 2), ("q", 2), ("r", 2), ("s", 2)]
        snapshot = list(items)
        plan(items, 3, 2)
        self.assertEqual(items, snapshot)


if __name__ == "__main__":
    unittest.main()
```

---

## code-batch-fetch [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:189.2s  total:200.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=317, output_tokens=5169, load_s=0.034907488, prompt_eval_s=0.701155, eval_s=199.203533, provider_total_s=200.544638248
- code: 4/4 groups passed

```python
# batch.py
import asyncio


async def load_many(fetch, keys, limit=4):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    keys = list(keys)

    # Map each distinct key to its positions, preserving first-seen order
    key_positions = {}
    for i, k in enumerate(keys):
        if k not in key_positions:
            key_positions[k] = []
        key_positions[k].append(i)

    distinct_keys = list(key_positions)
    sem = asyncio.Semaphore(limit)

    async def _fetch_one(key):
        # First attempt
        async with sem:
            try:
                return await fetch(key)
            except asyncio.CancelledError:
                raise
            except TimeoutError:
                pass
            except Exception:
                return None

        # Retry — only reached after a TimeoutError
        async with sem:
            try:
                return await fetch(key)
            except asyncio.CancelledError:
                raise
            except Exception:
                return None

    tasks = [asyncio.create_task(_fetch_one(k)) for k in distinct_keys]
    try:
        results = await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise

    result_map = dict(zip(distinct_keys, results))
    return [result_map[k] for k in keys]
```

---

## code-profile-merge [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:356.5s  total:407.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:✅  test_inheritance:❌  test_graph-errors:✅  test_deep-chain:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=496, output_tokens=9643, load_s=0.031810619, prompt_eval_s=0.777033, eval_s=406.462859, provider_total_s=407.619770994
- code: 3/4 groups passed · inheritance: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError

# layers.py

```python
# layers.py
import copy


def _copy_value(value):
    """Return a deep copy of a JSON value (dict, list, or scalar)."""
    if isinstance(value, dict):
        return {k: _copy_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_value(item) for item in value]
    return value  # scalars (str, int, float, bool, None) are immutable


def overlay(base, changes):
    """Return a fresh merged dictionary.

    - Dict values are recursively merged into the existing dict (or an empty
      one if the key is absent or holds a non-dict value).
    - The exact marker {"$delete": True} (boolean True only) removes the key.
    - All other values (lists, scalars, null, false) replace wholesale.
    - Markers inside lists are never interpreted.
    - Neither the inputs nor any mutable objects they contain are modified
      or shared with the result.
    """
    out = _copy_value(base)

    for key, value in changes.items():
        if isinstance(value, dict):
            # Check for the exact $delete marker (boolean True, not 1).
            if len(value) == 1 and "$delete" in value and value["$delete"] is True:
                out.pop(key, None)
            else:
                existing = out.get(key)
                if isinstance(existing, dict):
                    out[key] = overlay(existing, value)
                else:
                    out[key] = overlay({}, value)
        elif isinstance(value, list):
            out[key] = _copy_value(value)
        else:
            # Scalar: str, int, float, bool, None — immutable, safe to assign.
            out[key] = value

    return out
```

# profiles.py

```python
# profiles.py
from layers import overlay


def resolve(profiles, name):
    """Return the merged settings dictionary for *name*.

    - *extends* may be a single parent name (str) or an ordered list of
      parent names.  Parents are resolved depth-first, left to right.
    - Each profile's own *settings* are overlaid once after all its parents,
      even in diamond topologies.
    - A deletion ({"$delete": True}) removes earlier inherited values.
    - Chains of arbitrary length (e.g. 5000) are handled iteratively.
    - Missing profile names raise KeyError(name).
    - Cycles raise ValueError(path) where path is a tuple from the first
      occurrence of the repeated name on the active path through its
      repetition.
    - Inputs are never modified; no mutable objects are shared with them.
    """
    if name not in profiles:
        raise KeyError(name)

    # Iterative DFS using an explicit stack of frames.
    # Each frame:
    #   name     – profile name
    #   parents  – normalised list of parent names (None until resolved)
    #   index    – how many parents have been resolved so far
    #   results  – list of resolved parent setting dicts (in order)
    #   phase    – "init" | "apply"
    stack = [{"name": name, "parents": None, "index": 0, "results": [], "phase": "init"}]

    while stack:
        frame = stack[-1]

        if frame["phase"] == "init":
            pname = frame["name"]
            if pname not in profiles:
                raise KeyError(pname)

            spec = profiles[pname]
            extends = spec.get("extends")

            # Normalise extends to a list of parent names.
            if extends is None:
                parents = []
            elif isinstance(extends, str):
                parents = [extends]
            elif isinstance(extends, list):
                parents = list(extends)
            else:
                parents = []

            # Validate every parent exists.
            for parent in parents:
                if parent not in profiles:
                    raise KeyError(parent)

            # Cycle detection: check against the active path (the stack).
            active_names = [f["name"] for f in stack]
            for parent in parents:
                if parent in active_names:
                    idx = active_names.index(parent)
                    path = tuple(active_names[idx:]) + (parent,)
                    raise ValueError(path)

            frame["parents"] = parents
            frame["index"] = 0
            frame["results"] = []

            if not parents:
                frame["phase"] = "apply"
            else:
                # Descend into the first parent.
                stack.append(
                    {"name": parents[0], "parents": None, "index": 0, "results": [], "phase": "init"}
                )

        else:  # phase == "apply"
            pname = frame["name"]
            spec = profiles[pname]
            settings = spec.get("settings", {})

            # Overlay all parent results in order, then own settings.
            accumulated = {}
            for result in frame["results"]:
                accumulated = overlay(accumulated, result)
            accumulated = overlay(accumulated, settings)

            stack.pop()

            if not stack:
                return accumulated

            # Report the resolved settings back to the parent frame.
            parent_frame = stack[-1]
            parent_frame["results"].append(accumulated)
            parent_frame["index"] += 1

            if parent_frame["index"] < len(parent_frame["parents"]):
                next_parent = parent_frame["parents"][parent_frame["index"]]
                stack.append(
                    {"name": next_parent, "parents": None, "index": 0, "results": [], "phase": "init"}
                )
            else:
                parent_frame["phase"] = "apply"

    return {}  # unreachable; satisfies type-checkers
```

---

## code-reservation-ledger [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:252.7s  total:295.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:✅  test_rollback:✅  test_validation:❌
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=352, output_tokens=7609, load_s=0.033787978, prompt_eval_s=0.704711, eval_s=294.583851, provider_total_s=295.82696473
- code: 3/4 groups passed · validation: ~~~~^^^^^ KeyError: 'missing'

```python
# inventory.py

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


class Ledger:
    """Single-threaded warehouse ledger supporting hold/cancel/ship with replay."""

    def __init__(self, stock: dict[str, int]) -> None:
        self._sku_set: frozenset[str] = frozenset(stock.keys())
        self._free: dict[str, int] = {k: v for k, v in stock.items()}
        self._holds: dict[str, dict[str, int]] = {}
        self._closed_holds: set[str] = set()
        self._op_history: dict[str, tuple[str, str, dict[str, int]]] = {}

    # ------------------------------------------------------------------
    def available(self) -> dict[str, int]:
        """Return a fresh dict of free units for every original SKU."""
        return {sku: self._free[sku] for sku in self._free}

    # ------------------------------------------------------------------
    def apply(self, commands: Iterable[tuple[str, str, str, dict[str, int]]]) -> dict[str, int]:
        """Apply a batch of operations atomically."""
        # Materialize (may raise from the iterable itself)
        cmds = list(commands)

        # Work on isolated copies
        free: dict[str, int] = dict(self._free)
        holds: dict[str, dict[str, int]] = {k: dict(v) for k, v in self._holds.items()}
        closed: set[str] = set(self._closed_holds)
        history: dict[str, tuple[str, str, dict[str, int]]] = dict(self._op_history)

        for cmd in cmds:
            # --- unpack & basic validation --------------------------------
            try:
                op_id, action, hold_id, items = cmd
            except (ValueError, TypeError) as exc:
                raise ValueError(f"malformed command: {exc}") from exc

            if not isinstance(op_id, str) or not op_id:
                raise ValueError("operation_id must be a nonempty string")
            if not isinstance(hold_id, str) or not hold_id:
                raise ValueError("hold_id must be a nonempty string")

            # --- validate items types (always, even on replay) ------------
            if action == "hold":
                self._validate_hold_items(items)
            elif action in ("cancel", "ship"):
                if not isinstance(items, dict):
                    raise ValueError("items must be a dict")
                if items:
                    raise ValueError("items must be empty for cancel/ship")
            else:
                raise ValueError(f"invalid action: {action!r}")

            # --- replay / conflict check ----------------------------------
            if op_id in history:
                prev_action, prev_hold_id, prev_items = history[op_id]
                if action == prev_action and hold_id == prev_hold_id and items == prev_items:
                    continue  # no-op replay
                raise ValueError(
                    f"operation_id {op_id!r} replayed with a different payload"
                )

            # --- execute ---------------------------------------------------
            if action == "hold":
                if hold_id in holds or hold_id in closed:
                    raise ValueError(f"hold_id {hold_id!r} has already been used")
                for sku, count in items.items():
                    if free[sku] < count:
                        raise ValueError(
                            f"insufficient free stock for {sku!r}: "
                            f"have {free[sku]}, need {count}"
                        )
                    free[sku] -= count
                holds[hold_id] = dict(items)
            elif action == "cancel":
                if hold_id not in holds:
                    raise ValueError(f"hold_id {hold_id!r} is not an active hold")
                for sku, count in holds[hold_id].items():
                    free[sku] += count
                del holds[hold_id]
                closed.add(hold_id)
            elif action == "ship":
                if hold_id not in holds:
                    raise ValueError(f"hold_id {hold_id!r} is not an active hold")
                del holds[hold_id]
                closed.add(hold_id)

            # --- record in replay history ----------------------------------
            history[op_id] = (action, hold_id, dict(items))

        # All succeeded – commit
        self._free = free
        self._holds = holds
        self._closed_holds = closed
        self._op_history = history

        return self.available()

    # ------------------------------------------------------------------
    @staticmethod
    def _validate_hold_items(items: Any) -> None:
        if not isinstance(items, dict):
            raise ValueError("items must be a dict for hold")
        if not items:
            raise ValueError("items must be a nonempty dict for hold")
        for sku, count in items.items():
            if not isinstance(sku, str):
                raise ValueError(f"SKU key must be a string, got {type(sku).__name__}")
            if isinstance(count, bool):
                raise ValueError(
                    f"count for {sku!r} must be a positive integer, not a boolean"
                )
            if not isinstance(count, int):
                raise ValueError(
                    f"count for {sku!r} must be a positive integer, "
                    f"got {type(count).__name__}"
                )
            if count <= 0:
                raise ValueError(f"count for {sku!r} must be positive, got {count}")
```

---

## code-priority-timeline [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:212.4s  total:244.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:✅  test_boundaries:✅  test_differential:✅  test_nested:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=342, output_tokens=6226, load_s=0.030212178, prompt_eval_s=0.706318, eval_s=243.728792, provider_total_s=244.874030696
- code: 4/4 groups passed

# revisions.py

```python
# revisions.py


def resolve(feed):
    """Resolve a feed of job events into final (start, end, priority) per job.

    Returns a dict mapping job -> (start, end, priority) at its highest
    revision, omitting jobs whose latest event is a deletion.
    Raises ValueError if the same (job, revision) carries two different payloads.
    """
    seen = {}  # (job, revision) -> (start, end, priority) or (None, None, None)

    for event in feed:
        job, revision, start, end, priority = event
        key = (job, revision)
        payload = (start, end, priority)
        if key in seen:
            if seen[key] != payload:
                raise ValueError(
                    f"Conflicting payloads for job {job!r} at revision {revision}"
                )
        else:
            seen[key] = payload

    # Determine the highest revision per job
    job_max_rev = {}
    for (job, rev) in seen:
        if job not in job_max_rev or rev > job_max_rev[job]:
            job_max_rev[job] = rev

    # Build result, omitting jobs whose latest event is a deletion
    result = {}
    for job, max_rev in job_max_rev.items():
        payload = seen[(job, max_rev)]
        if payload[0] is None:
            continue
        result[job] = (payload[0], payload[1], payload[2])

    return result
```

# timeline.py

```python
# timeline.py

import heapq

from revisions import resolve


def assign(feed):
    """Produce a conflict-free timeline of (start, end, job) spans.

    Calls resolve to get the final job intervals, then determines the
    winning job for every occupied span (higher priority wins; ties broken
    by lexicographically smallest job name).  Adjacent spans with the same
    winner are coalesced; idle gaps are omitted.
    """
    resolved = resolve(feed)

    if not resolved:
        return []

    # Build sweep events: (time, job, priority, delta)
    #   delta = +1  → job starts at this time
    #   delta = -1  → job ends   at this time
    events = []
    for job, (s, e, p) in resolved.items():
        events.append((s, job, p, 1))
        events.append((e, job, p, -1))

    events.sort(key=lambda x: x[0])

    active = set()   # jobs whose interval covers the current sweep point
    heap = []        # min-heap of (-priority, job); top = current winner

    result = []
    prev_time = None
    i = 0
    n = len(events)

    while i < n:
        t = events[i][0]

        # Evaluate the span [prev_time, t)
        if prev_time is not None and prev_time < t:
            winner = _top_active(heap, active)
            if winner is not None:
                if (
                    result
                    and result[-1][2] == winner
                    and result[-1][1] == prev_time
                ):
                    # Coalesce with the preceding span
                    result[-1] = (result[-1][0], t, winner)
                else:
                    result.append((prev_time, t, winner))

        # Apply every event at time t
        while i < n and events[i][0] == t:
            _, job, _p, delta = events[i]
            if delta == 1:
                active.add(job)
                heapq.heappush(heap, (-_p, job))
            else:
                active.discard(job)
            i += 1

        prev_time = t

    return result


def _top_active(heap, active):
    """Return the winning job (or None) from the lazy-deletion heap."""
    while heap:
        neg_p, job = heap[0]
        if job in active:
            return job
        heapq.heappop(heap)
    return None
```

---

## code-stock-import [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:338.5s  total:366.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_csv:✅  test_replays:✅  test_nested-rollback:✅  test_stream-failure:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=570, output_tokens=9015, load_s=0.04179941, prompt_eval_s=0.868755, eval_s=365.612471, provider_total_s=366.914377553
- code: 4/4 groups passed

# rows.py

```python
# rows.py
import csv
import re

_DELTA_RE = re.compile(r'^[+-]?[0-9]{1,6}$')


def events(lines):
    reader = csv.reader(lines, dialect='excel', strict=True)

    try:
        header = next(reader)
    except StopIteration:
        raise ValueError("Missing header")
    except csv.Error as exc:
        raise ValueError(f"Malformed CSV: {exc}") from exc

    if header != ['event', 'sku', 'delta']:
        raise ValueError("Invalid header")

    while True:
        try:
            row = next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            raise ValueError(f"Malformed CSV: {exc}") from exc

        if len(row) != 3:
            raise ValueError(f"Expected 3 fields, got {len(row)}")

        event, sku, delta_str = row

        if not event:
            raise ValueError("event must be a nonempty string")
        if not sku:
            raise ValueError("sku must be a nonempty string")

        if not _DELTA_RE.match(delta_str):
            raise ValueError(f"Invalid delta: {delta_str!r}")

        delta = int(delta_str)
        if delta == 0:
            raise ValueError("delta must be nonzero")

        yield event, sku, delta
```

# stock.py

```python
# stock.py
from rows import events

_SP = "_ingest_sp"


def ingest(db, lines):
    in_txn = db.in_transaction
    sp_created = False

    try:
        if in_txn:
            db.execute(f"SAVEPOINT {_SP}")
            sp_created = True

        count = 0
        for event, sku, delta in events(lines):
            existing = db.execute(
                "SELECT sku, delta FROM log WHERE event = ?", (event,)
            ).fetchone()

            if existing is not None:
                if existing[0] == sku and existing[1] == delta:
                    continue
                raise ValueError(
                    f"Conflicting replay: event {event!r} "
                    f"recorded with sku={existing[0]!r}, delta={existing[1]}"
                )

            db.execute(
                "INSERT INTO log (event, sku, delta) VALUES (?, ?, ?)",
                (event, sku, delta),
            )

            row = db.execute(
                "SELECT qty FROM stock WHERE sku = ?", (sku,)
            ).fetchone()
            current = row[0] if row is not None else 0
            new_qty = current + delta

            if new_qty < 0:
                raise ValueError(
                    f"Stock for sku {sku!r} would become negative ({new_qty})"
                )

            if row is None:
                db.execute(
                    "INSERT INTO stock (sku, qty) VALUES (?, ?)",
                    (sku, new_qty),
                )
            else:
                db.execute(
                    "UPDATE stock SET qty = ? WHERE sku = ?",
                    (new_qty, sku),
                )

            count += 1

        if in_txn:
            db.execute(f"RELEASE SAVEPOINT {_SP}")
        else:
            db.commit()

        return count

    except Exception:
        if in_txn:
            if sp_created:
                try:
                    db.execute(f"ROLLBACK TO SAVEPOINT {_SP}")
                    db.execute(f"RELEASE SAVEPOINT {_SP}")
                except Exception:
                    pass
        else:
            try:
                db.rollback()
            except Exception:
                pass
        raise
```

---

## code-cache-tests [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:144.2s  total:263.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_expiry:✅  test_overwrite:❌  test_versions:✅  test_contracts:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=347, output_tokens=7738, load_s=0.033106694, prompt_eval_s=0.704637, eval_s=262.526527, provider_total_s=263.812912982
- code: 3/4 groups passed · overwrite: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: missed defect: old-ttl

# test_cache.py

```python
# test_cache.py
import unittest
from cache import Cache


class TestCacheBasicPutGet(unittest.TestCase):
    def test_initially_empty(self):
        c = Cache()
        self.assertIsNone(c.get("k", 0))

    def test_put_returns_version_one(self):
        c = Cache()
        v = c.put("k", "hello", 10, None, 0)
        self.assertEqual(v, 1)

    def test_get_returns_version_and_value(self):
        c = Cache()
        c.put("k", "hello", 10, None, 0)
        self.assertEqual(c.get("k", 0), (1, "hello"))

    def test_version_increments_per_key(self):
        c = Cache()
        c.put("k", "a", 100, None, 0)
        v2 = c.put("k", "b", 100, 1, 0)
        self.assertEqual(v2, 2)
        self.assertEqual(c.get("k", 0), (2, "b"))

    def test_different_keys_independent_versions(self):
        c = Cache()
        v1 = c.put("a", 1, 10, None, 0)
        v2 = c.put("b", 2, 10, None, 0)
        self.assertEqual(v1, 1)
        self.assertEqual(v2, 1)
        self.assertEqual(c.get("a", 0), (1, 1))
        self.assertEqual(c.get("b", 0), (1, 2))

    def test_separate_instances_independent(self):
        c1 = Cache()
        c2 = Cache()
        c1.put("k", "v1", 10, None, 0)
        self.assertEqual(c1.get("k", 0), (1, "v1"))
        self.assertIsNone(c2.get("k", 0))


class TestCacheFalsyValues(unittest.TestCase):
    def test_none_value_stored(self):
        c = Cache()
        v = c.put("k", None, 10, None, 0)
        self.assertEqual(v, 1)
        result = c.get("k", 0)
        self.assertIsNotNone(result)
        self.assertEqual(result, (1, None))

    def test_zero_value_stored(self):
        c = Cache()
        c.put("k", 0, 10, None, 0)
        self.assertEqual(c.get("k", 0), (1, 0))

    def test_empty_string_value_stored(self):
        c = Cache()
        c.put("k", "", 10, None, 0)
        self.assertEqual(c.get("k", 0), (1, ""))

    def test_empty_list_value_stored(self):
        c = Cache()
        c.put("k", [], 10, None, 0)
        self.assertEqual(c.get("k", 0), (1, []))

    def test_distinguishing_absent_from_stored_none(self):
        c = Cache()
        c.put("k", None, 10, None, 0)
        # Stored None returns (1, None), not bare None
        self.assertEqual(c.get("k", 0), (1, None))
        # Absent key returns bare None
        self.assertIsNone(c.get("missing", 0))


class TestCacheExpiry(unittest.TestCase):
    def test_present_before_expiry_tick(self):
        c = Cache()
        c.put("k", "v", 5, None, 0)
        self.assertEqual(c.get("k", 4), (1, "v"))

    def test_absent_at_exact_expiry_tick(self):
        c = Cache()
        c.put("k", "v", 5, None, 0)
        self.assertIsNone(c.get("k", 5))

    def test_ttl_one(self):
        c = Cache()
        c.put("k", "v", 1, None, 0)
        self.assertEqual(c.get("k", 0), (1, "v"))
        self.assertIsNone(c.get("k", 1))

    def test_ttl_large(self):
        c = Cache()
        c.put("k", "v", 1000, None, 0)
        self.assertEqual(c.get("k", 999), (1, "v"))
        self.assertIsNone(c.get("k", 1000))

    def test_reading_does_not_extend_expiry(self):
        c = Cache()
        c.put("k", "v", 5, None, 0)
        # Multiple reads within lifetime
        self.assertEqual(c.get("k", 1), (1, "v"))
        self.assertEqual(c.get("k", 2), (1, "v"))
        self.assertEqual(c.get("k", 4), (1, "v"))
        # Still expires at original tick
        self.assertIsNone(c.get("k", 5))

    def test_overwrite_resets_expiry(self):
        c = Cache()
        c.put("k", "a", 5, None, 0)
        v2 = c.put("k", "b", 5, 1, 3)
        self.assertEqual(v2, 2)
        # New expiry = 3 + 5 = 8
        self.assertEqual(c.get("k", 7), (2, "b"))
        self.assertIsNone(c.get("k", 8))


class TestCacheVersionAcrossExpiry(unittest.TestCase):
    def test_version_continues_after_single_expiry(self):
        c = Cache()
        v1 = c.put("k", "a", 5, None, 0)
        self.assertEqual(v1, 1)
        self.assertIsNone(c.get("k", 5))
        v2 = c.put("k", "b", 5, None, 5)
        self.assertEqual(v2, 2)
        self.assertEqual(c.get("k", 5), (2, "b"))

    def test_version_continues_after_multiple_expiries(self):
        c = Cache()
        v1 = c.put("k", "a", 2, None, 0)
        self.assertEqual(v1, 1)
        v2 = c.put("k", "b", 2, None, 2)
        self.assertEqual(v2, 2)
        v3 = c.put("k", "c", 2, None, 4)
        self.assertEqual(v3, 3)
        self.assertEqual(c.get("k", 4), (3, "c"))
        self.assertIsNone(c.get("k", 6))
        v4 = c.put("k", "d", 2, None, 6)
        self.assertEqual(v4, 4)


class TestCacheConditionalWrites(unittest.TestCase):
    def test_conditional_correct_version_succeeds(self):
        c = Cache()
        c.put("k", "a", 100, None, 0)
        v2 = c.put("k", "b", 100, 1, 0)
        self.assertEqual(v2, 2)
        self.assertEqual(c.get("k", 0), (2, "b"))

    def test_conditional_wrong_version_fails(self):
        c = Cache()
        c.put("k", "a", 100, None, 0)
        result = c.put("k", "b", 100, 99, 0)
        self.assertIsNone(result)
        self.assertEqual(c.get("k", 0), (1, "a"))

    def test_conditional_none_fails_when_entry_exists(self):
        c = Cache()
        c.put("k", "a", 100, None, 0)
        result = c.put("k", "b", 100, None, 0)
        self.assertIsNone(result)
        self.assertEqual(c.get("k", 0), (1, "a"))

    def test_conditional_none_succeeds_when_no_entry(self):
        c = Cache()
        v = c.put("k", "a", 10, None, 0)
        self.assertEqual(v, 1)

    def test_conditional_none_succeeds_after_expiry(self):
        c = Cache()
        c.put("k", "a", 5, None, 0)
        # Entry expired at tick 5, so None should succeed
        v2 = c.put("k", "b", 5, None, 5)
        self.assertEqual(v2, 2)
        self.assertEqual(c.get("k", 5), (2, "b"))

    def test_conditional_old_version_fails_after_expiry(self):
        c = Cache()
        c.put("k", "a", 5, None, 0)
        # At tick 5 the entry is gone; version 1 is no longer live
        result = c.put("k", "b", 5, 1, 5)
        self.assertIsNone(result)
        # Key is still absent
        self.assertIsNone(c.get("k", 5))

    def test_conditional_version_is_per_key(self):
        c = Cache()
        c.put("a", 1, 100, None, 0)
        c.put("b", 2, 100, None, 0)
        # Both keys have version 1; CAS with 1 works on each
        v_a = c.put("a", 3, 100, 1, 0)
        self.assertEqual(v_a, 2)
        v_b = c.put("b", 4, 100, 1, 0)
        self.assertEqual(v_b, 2)

    def test_failed_conditional_does_not_change_version(self):
        c = Cache()
        c.put("k", "a", 100, None, 0)
        c.put("k", "b", 100, None, 0)  # fails (expected None, entry exists)
        # Next successful write should still be version 2
        v = c.put("k", "c", 100, 1, 0)
        self.assertEqual(v, 2)


class TestCacheTTLValidation(unittest.TestCase):
    def test_ttl_zero_rejected(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("k", "v", 0, None, 0)
        self.assertIsNone(c.get("k", 0))

    def test_ttl_negative_rejected(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("k", "v", -1, None, 0)
        self.assertIsNone(c.get("k", 0))

    def test_ttl_true_rejected(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("k", "v", True, None, 0)
        self.assertIsNone(c.get("k", 0))

    def test_ttl_false_rejected(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("k", "v", False, None, 0)
        self.assertIsNone(c.get("k", 0))

    def test_ttl_float_rejected(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("k", "v", 10.0, None, 0)
        self.assertIsNone(c.get("k", 0))

    def test_ttl_string_rejected(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("k", "v", "10", None, 0)
        self.assertIsNone(c.get("k", 0))

    def test_ttl_none_rejected(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("k", "v", None, None, 0)
        self.assertIsNone(c.get("k", 0))

    def test_ttl_invalid_preserves_existing_state(self):
        c = Cache()
        c.put("k", "a", 100, None, 0)
        with self.assertRaises(ValueError):
            c.put("k", "b", 0, 1, 0)
        self.assertEqual(c.get("k", 0), (1, "a"))

    def test_ttl_invalid_before_conditional_check(self):
        c = Cache()
        c.put("k", "a", 100, None, 0)
        # Invalid ttl should raise even if expected is wrong
        with self.assertRaises(ValueError):
            c.put("k", "b", -5, 999, 0)
        # State unchanged
        self.assertEqual(c.get("k", 0), (1, "a"))

    def test_ttl_valid_positive_integer_accepted(self):
        c = Cache()
        v = c.put("k", "v", 1, None, 0)
        self.assertEqual(v, 1)
        self.assertEqual(c.get("k", 0), (1, "v"))


class TestCacheInteractionScenarios(unittest.TestCase):
    def test_overwrite_then_conditional_mismatch(self):
        c = Cache()
        c.put("k", "a", 100, None, 0)
        c.put("k", "b", 100, 1, 0)
        # Now version is 2; CAS with 1 should fail
        result = c.put("k", "c", 100, 1, 0)
        self.assertIsNone(result)
        self.assertEqual(c.get("k", 0), (2, "b"))

    def test_expire_overwrite_expire_sequence(self):
        c = Cache()
        v1 = c.put("k", "a", 3, None, 0)
        self.assertEqual(v1, 1)
        # Overwrite at tick 1
        v2 = c.put("k", "b", 3, 1, 1)
        self.assertEqual(v2, 2)
        # First entry would have expired at 3, but was overwritten
        # Second entry expires at 1+3=4
        self.assertEqual(c.get("k", 3), (2, "b"))
        self.assertIsNone(c.get("k", 4))

    def test_put_none_value_then_conditional(self):
        c = Cache()
        c.put("k", None, 100, None, 0)
        # Overwrite with explicit version match
        v2 = c.put("k", "real", 100, 1, 0)
        self.assertEqual(v2, 2)
        self.assertEqual(c.get("k", 0), (2, "real"))

    def test_multiple_keys_expiry_independent(self):
        c = Cache()
        c.put("a", 1, 3, None, 0)
        c.put("b", 2, 10, None, 0)
        # At tick 3, "a" is gone, "b" remains
        self.assertIsNone(c.get("a", 3))
        self.assertEqual(c.get("b", 3), (1, 2))

    def test_recreate_after_expiry_with_none_expected(self):
        c = Cache()
        c.put("k", "old", 2, None, 0)
        self.assertIsNone(c.get("k", 2))
        # Create fresh at tick 2
        v = c.put("k", "new", 10, None, 2)
        self.assertEqual(v, 2)
        self.assertEqual(c.get("k", 2), (2, "new"))
        self.assertIsNone(c.get("k", 12))


if __name__ == "__main__":
    unittest.main()
```

---

## code-wire-resync [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:246.4s  total:282.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_corruption-and-recovery:✅  test_noisy-stream:✅  test_bounded-recovery:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=356, output_tokens=7059, load_s=0.033556102, prompt_eval_s=0.706056, eval_s=281.259642, provider_total_s=282.539294534
- code: 4/4 groups passed

```python
# wire.py

class Decoder:
    """Streaming decoder for the 0x7E-delimited, escape-coded wire protocol."""

    __slots__ = ("_buf", "_started", "_overflow")

    _DELIM = 0x7E
    _ESC = 0x7D
    _MAX_PAYLOAD = 4096
    # Worst-case raw bytes for one valid candidate:
    # every unescaped byte could be an escape pair → 2 * (2 + 4096 + 1) = 8200
    _MAX_RAW = 8200

    def __init__(self) -> None:
        self._buf = bytearray()
        self._started = False   # False → still discarding pre-first-delimiter noise
        self._overflow = False  # True → candidate already exceeds max; just skip

    def feed(self, chunk: bytes) -> list[bytes]:
        """Consume a chunk of raw bytes; return payloads completed in this call."""
        results: list[bytes] = []
        if not chunk:
            return results

        n = len(chunk)
        pos = 0

        # --- Discard everything before the first 0x7E ---
        if not self._started:
            idx = chunk.find(b"\x7e", pos)
            if idx < 0:
                return results
            pos = idx + 1
            self._started = True

        # --- Walk candidate segments delimited by 0x7E ---
        while pos < n:
            idx = chunk.find(b"\x7e", pos)

            if idx < 0:
                # No closing delimiter in this chunk; buffer the tail.
                if not self._overflow:
                    seg = chunk[pos:]
                    if len(self._buf) + len(seg) > self._MAX_RAW:
                        self._overflow = True
                        self._buf = bytearray()
                    else:
                        self._buf.extend(seg)
                break

            # chunk[pos:idx] is the raw candidate body.
            if not self._overflow:
                seg = chunk[pos:idx]
                if len(self._buf) + len(seg) > self._MAX_RAW:
                    self._overflow = True
                    self._buf = bytearray()
                else:
                    self._buf.extend(seg)

            # Closing delimiter reached → evaluate candidate.
            if not self._overflow:
                payload = self._decode_candidate(bytes(self._buf))
                if payload is not None:
                    results.append(payload)

            # Reset for the next candidate (closing delim = next opening delim).
            self._buf = bytearray()
            self._overflow = False
            pos = idx + 1

        return results

    # ------------------------------------------------------------------
    @staticmethod
    def _decode_candidate(raw: bytes) -> bytes | None:
        """Unescape, validate, and extract the payload from a raw candidate."""

        # --- Unescape ---
        out = bytearray()
        i = 0
        n = len(raw)
        while i < n:
            b = raw[i]
            if b == 0x7D:
                if i + 1 >= n:
                    return None          # dangling escape
                nxt = raw[i + 1]
                if nxt == 0x5D:
                    out.append(0x7D)
                elif nxt == 0x5E:
                    out.append(0x7E)
                else:
                    return None          # invalid escape sequence
                i += 2
            else:
                out.append(b)
                i += 1

        # --- Structural validation ---
        total = len(out)
        if total < 3:                    # min: 2 length + 0 payload + 1 checksum
            return None

        length = out[0] | (out[1] << 8)  # little-endian 16-bit
        if length > 4096:
            return None
        if total != length + 3:
            return None

        # --- Checksum: sum of ALL unescaped bytes ≡ 0 (mod 256) ---
        if sum(out) & 0xFF:
            return None

        return bytes(out[2:2 + length])
```

---

## code-reversible-circuit [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:247.2s  total:272.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_local-conflicts:✅  test_undo-and-branch:❌  test_graph-oracle:❌  test_large-branches:❌
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=306, output_tokens=7074, load_s=0.032764128, prompt_eval_s=0.631547, eval_s=271.782129, provider_total_s=272.560527212
- code: 1/4 groups passed · undo-and-branch: ~~~~~~^^^ IndexError: tuple index out of range · graph-oracle: ~~~~~~^^^ IndexError: tuple index out of range · large-branches: ~~~~~~^^^ IndexError: tuple index out of range

```python
# circuit.py


class Circuit:
    __slots__ = ('n', 'parent', 'xor_val', 'size', 'bad', 'stack')

    def __init__(self, n):
        self.n = n
        self.parent = list(range(n))
        self.xor_val = [0] * n  # xor_val[x] = signal[x] XOR signal[parent[x]]
        self.size = [1] * n
        self.bad = [False] * n  # True iff the component is inconsistent (only read for roots)
        self.stack = []

    def _find(self, x):
        """Return (root, xor_from_x_to_root). No path compression."""
        xor_acc = 0
        while self.parent[x] != x:
            xor_acc ^= self.xor_val[x]
            x = self.parent[x]
        return x, xor_acc

    def push(self, a, b, bit):
        ra, xa = self._find(a)
        rb, xb = self._find(b)

        if ra == rb:
            if (xa ^ xb) != bit:
                if not self.bad[ra]:
                    self.bad[ra] = True
                    self.stack.append(('same', ra, False))
                else:
                    self.stack.append(0)  # noop sentinel (lightweight)
            else:
                self.stack.append(0)
        else:
            # Union by size: attach smaller root under larger root
            if self.size[ra] > self.size[rb]:
                ra, rb = rb, ra
                xa, xb = xb, xa
            # Attach ra under rb
            old_size_rb = self.size[rb]
            old_bad_ra = self.bad[ra]
            old_bad_rb = self.bad[rb]

            self.parent[ra] = rb
            self.xor_val[ra] = xa ^ xb ^ bit
            self.size[rb] = old_size_rb + self.size[ra]
            self.bad[rb] = old_bad_ra or old_bad_rb

            self.stack.append((1, ra, rb, old_size_rb, old_bad_ra, old_bad_rb))

    def pop(self):
        if not self.stack:
            raise IndexError("No wires to pop")
        record = self.stack.pop()

        if record == 0:
            return
        if record[0] == 'same':
            self.bad[record[2]] = record[3]
        else:
            # record = (1, ra, rb, old_size_rb, old_bad_ra, old_bad_rb)
            ra, rb = record[1], record[2]
            self.parent[ra] = ra
            self.xor_val[ra] = 0
            self.size[rb] = record[3]
            self.bad[ra] = record[4]
            self.bad[rb] = record[5]

    def relation(self, a, b):
        ra, xa = self._find(a)
        rb, xb = self._find(b)

        if ra != rb:
            return None

        if self.bad[ra]:
            return -1

        return xa ^ xb
```

---

## code-chip-maze#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:309.8s  total:343.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:✅  test_ties-and-validation:✅  test_exhaustive-routes:✅  test_large-maps:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=275, output_tokens=8685, load_s=0.032379398, prompt_eval_s=0.662226, eval_s=342.261802, provider_total_s=343.302123816
- code: 4/4 groups passed

```python
# escape.py
from collections import deque


def escape(rows):
    # --- Validation ---
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    for r in rows:
        if not isinstance(r, str):
            raise ValueError("each row must be a string")
    if len(rows) == 0:
        raise ValueError("map must be nonempty")
    width = len(rows[0])
    if width == 0:
        raise ValueError("map must have positive width")
    for r in rows:
        if len(r) != width:
            raise ValueError("map must be a rectangle")

    height = len(rows)
    if height * width > 6400:
        raise ValueError("map has too many cells")

    valid_chars = frozenset('SG#.abAB')
    s_count = 0
    g_count = 0
    chip_positions = []
    start_r = start_c = goal_r = goal_c = -1

    for r in range(height):
        for c in range(width):
            ch = rows[r][c]
            if ch not in valid_chars:
                raise ValueError(f"invalid character {ch!r} at ({r},{c})")
            if ch == 'S':
                s_count += 1
                start_r, start_c = r, c
            elif ch == 'G':
                g_count += 1
                goal_r, goal_c = r, c
            elif ch in 'ab':
                chip_positions.append((r, c, ch))

    if s_count != 1:
        raise ValueError("exactly one S required")
    if g_count != 1:
        raise ValueError("exactly one G required")
    if len(chip_positions) > 6:
        raise ValueError("at most six lowercase chips allowed")

    # --- Precompute chip indices ---
    chip_index = {}
    for i, (r, c, _ch) in enumerate(chip_positions):
        chip_index[(r, c)] = i

    # --- BFS ---
    # State: (row, col, picked_mask, a_held, b_held)
    moves = (('D', 1, 0), ('L', 0, -1), ('R', 0, 1), ('U', -1, 0))

    start_state = (start_r, start_c, 0, 0, 0)
    visited = {start_state}
    parent = {start_state: None}
    queue = deque([start_state])

    while queue:
        state = queue.popleft()
        r, c, mask, a_held, b_held = state

        if r == goal_r and c == goal_c:
            if state == start_state:
                return ""
            path = []
            cur = state
            while parent[cur] is not None:
                cur, mv = parent[cur]
                path.append(mv)
            return ''.join(reversed(path))

        for mv, dr, dc in moves:
            nr = r + dr
            nc = c + dc
            if nr < 0 or nr >= height or nc < 0 or nc >= width:
                continue
            ch = rows[nr][nc]
            if ch == '#':
                continue

            nmask = mask
            na = a_held
            nb = b_held

            if ch == 'A':
                if na == 0:
                    continue
                na -= 1
            elif ch == 'B':
                if nb == 0:
                    continue
                nb -= 1
            elif ch == 'a':
                idx = chip_index[(nr, nc)]
                if not (nmask >> idx) & 1:
                    nmask |= (1 << idx)
                    na += 1
            elif ch == 'b':
                idx = chip_index[(nr, nc)]
                if not (nmask >> idx) & 1:
                    nmask |= (1 << idx)
                    nb += 1
            # 'S', '.', 'G' are plain floor

            nstate = (nr, nc, nmask, na, nb)
            if nstate not in visited:
                visited.add(nstate)
                parent[nstate] = (state, mv)
                queue.append(nstate)

    return None
```

---

## code-build-schedule#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:191.6s  total:221.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=316, output_tokens=5850, load_s=0.035268862, prompt_eval_s=0.682262, eval_s=220.39347, provider_total_s=221.791322149
- code: 4/4 groups passed

```python
# scheduler.py
import heapq
from collections import defaultdict, deque


def schedule(jobs, workers):
    if workers < 1:
        raise ValueError("workers must be >= 1")

    if not jobs:
        return []

    job_names = set(jobs.keys())

    # Validate all dependencies exist
    for name, (duration, prereqs) in jobs.items():
        for p in prereqs:
            if p not in job_names:
                raise ValueError(f"Missing dependency: '{p}'")

    # Build dependents graph with deduplicated prerequisites
    dependents = defaultdict(list)
    remaining_prereqs = {}

    for name, (duration, prereqs) in jobs.items():
        unique_prereqs = set(prereqs)
        remaining_prereqs[name] = len(unique_prereqs)
        for p in unique_prereqs:
            dependents[p].append(name)

    # Topological sort (Kahn's) to detect cycles in any component
    in_degree = dict(remaining_prereqs)
    queue = deque(name for name in jobs if in_degree[name] == 0)
    topo_order = []

    while queue:
        node = queue.popleft()
        topo_order.append(node)
        for dep in dependents[node]:
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                queue.append(dep)

    if len(topo_order) != len(jobs):
        raise ValueError("Cycle detected in dependency graph")

    # Compute static critical-path priority (reverse topological order)
    priority = {}
    for name in reversed(topo_order):
        duration = jobs[name][0]
        max_dep_prio = 0
        for dep in dependents[name]:
            if priority[dep] > max_dep_prio:
                max_dep_prio = priority[dep]
        priority[name] = duration + max_dep_prio

    # --- Scheduling simulation ---
    results = []

    # Ready jobs: max-heap by priority, tie-break by lexicographic name
    ready = []
    for name in jobs:
        if remaining_prereqs[name] == 0:
            heapq.heappush(ready, (-priority[name], name))

    # Running jobs: min-heap by (finish_time, worker_id, job_name)
    running = []

    # Free workers: min-heap by worker ID
    free_workers = list(range(workers))
    heapq.heapify(free_workers)

    completed = set()
    scheduled_count = 0
    total_jobs = len(jobs)
    time = 0

    while scheduled_count < total_jobs:
        # 1) Process ALL completions at the current time
        while running and running[0][0] == time:
            finish_time, worker_id, job_name = heapq.heappop(running)
            completed.add(job_name)
            heapq.heappush(free_workers, worker_id)
            # Unlock dependents
            for dep in dependents[job_name]:
                remaining_prereqs[dep] -= 1
                if remaining_prereqs[dep] == 0:
                    heapq.heappush(ready, (-priority[dep], dep))

        # 2) Fill free workers in increasing worker-ID order
        while free_workers and ready:
            worker_id = heapq.heappop(free_workers)
            _neg_prio, job_name = heapq.heappop(ready)
            duration = jobs[job_name][0]
            finish_time = time + duration
            heapq.heappush(running, (finish_time, worker_id, job_name))
            results.append((job_name, worker_id, time, finish_time))
            scheduled_count += 1

        # 3) Advance time to the next completion
        if running:
            time = running[0][0]
        elif scheduled_count < total_jobs:
            raise ValueError("Unable to schedule all jobs")

    # Sort by start_tick, then worker_id
    results.sort(key=lambda x: (x[2], x[1]))

    return results
```

---

## code-stream-log#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:342.8s  total:375.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_errors:✅  test_streaming:✅  test_integration:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=334, output_tokens=9033, load_s=0.034353202, prompt_eval_s=0.685555, eval_s=374.197905, provider_total_s=375.342934894
- code: 4/4 groups passed

```python
# frames.py


def decode(chunks):
    """Yield bytes payloads from framed chunks.

    Frame format: <count>:<count bytes>,
    where count is 0-65535, no leading zeros (except "0" itself).
    """
    buffer = b""
    for chunk in chunks:
        buffer += chunk
        while True:
            payload, consumed = _next_frame(buffer)
            if consumed is None:
                break
            buffer = buffer[consumed:]
            yield payload
    if buffer:
        raise ValueError("incomplete frame at end of input")


def _next_frame(buffer):
    """Parse one complete frame from buffer.

    Returns (payload, bytes_consumed) on success.
    Returns (None, None) if more data is needed.
    Raises ValueError if the input is malformed.
    """
    n = len(buffer)
    if n == 0:
        return None, None

    i = 0
    c = buffer[0]
    if c < 0x30 or c > 0x39:
        raise ValueError("frame must start with an ASCII digit")

    if c == 0x30:
        # count is 0; next byte must be ':' (else leading-zero or bad char)
        if n == 1:
            return None, None
        if 0x30 <= buffer[1] <= 0x39:
            raise ValueError("leading zero in length prefix")
        if buffer[1] != 0x3A:
            raise ValueError("expected ':' after count")
        count = 0
        i = 2
    else:
        count = c - 0x30
        i = 1
        while i < n and 0x30 <= buffer[i] <= 0x39:
            count = count * 10 + (buffer[i] - 0x30)
            if count > 65535:
                raise ValueError("length prefix exceeds 65535")
            i += 1
        if i >= n:
            return None, None
        if buffer[i] != 0x3A:
            raise ValueError("expected ':' after count")
        i += 1

    # Payload: exactly `count` arbitrary bytes
    if n - i < count:
        return None, None
    payload = buffer[i : i + count]
    i += count

    # Trailing comma
    if i >= n:
        return None, None
    if buffer[i] != 0x2C:
        raise ValueError("expected ',' after payload")
    i += 1

    return payload, i
```

```python
# logbook.py

import frames
import json


def _reject_duplicate_keys(pairs):
    seen = set()
    for key, _ in pairs:
        if key in seen:
            raise ValueError(f"duplicate JSON key: {key!r}")
        seen.add(key)
    return dict(pairs)


def totals(chunks):
    """Sum deltas per sensor from a stream of framed JSON records."""
    result = {}
    for payload in frames.decode(chunks):
        text = payload.decode("utf-8")
        obj = json.loads(text, object_pairs_hook=_reject_duplicate_keys)

        if not isinstance(obj, dict):
            raise ValueError("record must be a JSON object")

        if set(obj) != {"sensor", "delta"}:
            raise ValueError("object must have exactly 'sensor' and 'delta'")

        sensor = obj["sensor"]
        delta = obj["delta"]

        if not isinstance(sensor, str) or sensor == "":
            raise ValueError("'sensor' must be a nonempty string")

        if isinstance(delta, bool) or not isinstance(delta, int):
            raise ValueError("'delta' must be an integer (not boolean)")

        result[sensor] = result.get(sensor, 0) + delta

    return result
```

---

## code-regression-tests#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:104.2s  total:189.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:✅  test_capacity:✅  test_order:✅  test_contracts:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=289, output_tokens=5622, load_s=0.031539616, prompt_eval_s=0.704158, eval_s=187.722511, provider_total_s=189.104595371
- code: 4/4 groups passed

```python
# test_shipments.py
import unittest
from shipments import plan


class TestEmptyInput(unittest.TestCase):
    def test_empty_returns_empty_list(self):
        self.assertEqual(plan([], 10, 3), [])

    def test_empty_valid_types(self):
        result = plan([], 1, 1)
        self.assertEqual(result, [])

    def test_empty_invalid_limit_zero(self):
        with self.assertRaises(ValueError):
            plan([], 0, 3)

    def test_empty_invalid_limit_negative(self):
        with self.assertRaises(ValueError):
            plan([], -5, 3)

    def test_empty_invalid_limit_bool_true(self):
        with self.assertRaises(ValueError):
            plan([], True, 3)

    def test_empty_invalid_limit_bool_false(self):
        with self.assertRaises(ValueError):
            plan([], False, 3)

    def test_empty_invalid_limit_float(self):
        with self.assertRaises(ValueError):
            plan([], 10.0, 3)

    def test_empty_invalid_limit_string(self):
        with self.assertRaises(ValueError):
            plan([], "10", 3)

    def test_empty_invalid_limit_none(self):
        with self.assertRaises(ValueError):
            plan([], None, 3)

    def test_empty_invalid_slots_zero(self):
        with self.assertRaises(ValueError):
            plan([], 10, 0)

    def test_empty_invalid_slots_negative(self):
        with self.assertRaises(ValueError):
            plan([], 10, -1)

    def test_empty_invalid_slots_bool(self):
        with self.assertRaises(ValueError):
            plan([], 10, True)

    def test_empty_invalid_slots_float(self):
        with self.assertRaises(ValueError):
            plan([], 10, 3.0)

    def test_empty_invalid_slots_string(self):
        with self.assertRaises(ValueError):
            plan([], 10, "3")

    def test_empty_invalid_slots_none(self):
        with self.assertRaises(ValueError):
            plan([], 10, None)


class TestParameterValidation(unittest.TestCase):
    def test_weight_zero_raises(self):
        with self.assertRaises(ValueError):
            plan([("A", 0)], 10, 3)

    def test_weight_negative_raises(self):
        with self.assertRaises(ValueError):
            plan([("A", -3)], 10, 3)

    def test_weight_bool_true_raises(self):
        with self.assertRaises(ValueError):
            plan([("A", True)], 10, 3)

    def test_weight_bool_false_raises(self):
        with self.assertRaises(ValueError):
            plan([("A", False)], 10, 3)

    def test_weight_float_raises(self):
        with self.assertRaises(ValueError):
            plan([("A", 5.0)], 10, 3)

    def test_weight_string_raises(self):
        with self.assertRaises(ValueError):
            plan([("A", "5")], 10, 3)

    def test_weight_none_raises(self):
        with self.assertRaises(ValueError):
            plan([("A", None)], 10, 3)

    def test_weight_above_limit_raises(self):
        with self.assertRaises(ValueError):
            plan([("A", 11)], 10, 3)

    def test_weight_equal_limit_ok(self):
        self.assertEqual(plan([("A", 10)], 10, 3), [("A",)])

    def test_limit_bool_raises(self):
        with self.assertRaises(ValueError):
            plan([("A", 1)], True, 3)

    def test_limit_float_raises(self):
        with self.assertRaises(ValueError):
            plan([("A", 1)], 10.5, 3)

    def test_limit_zero_raises(self):
        with self.assertRaises(ValueError):
            plan([("A", 1)], 0, 3)

    def test_slots_bool_raises(self):
        with self.assertRaises(ValueError):
            plan([("A", 1)], 10, False)

    def test_slots_float_raises(self):
        with self.assertRaises(ValueError):
            plan([("A", 1)], 10, 2.0)

    def test_slots_zero_raises(self):
        with self.assertRaises(ValueError):
            plan([("A", 1)], 10, 0)

    def test_second_item_weight_invalid_raises(self):
        with self.assertRaises(ValueError):
            plan([("A", 1), ("B", -1)], 10, 3)


class TestPackingBehavior(unittest.TestCase):
    def test_single_item(self):
        self.assertEqual(plan([("A", 5)], 10, 3), [("A",)])

    def test_two_items_fit_weight(self):
        self.assertEqual(plan([("A", 3), ("B", 4)], 10, 3), [("A", "B")])

    def test_two_items_exceed_weight(self):
        self.assertEqual(plan([("A", 6), ("B", 6)], 10, 3), [("A",), ("B",)])

    def test_exact_weight_boundary(self):
        self.assertEqual(plan([("A", 5), ("B", 5)], 10, 3), [("A", "B")])

    def test_weight_just_over_boundary(self):
        self.assertEqual(plan([("A", 5), ("B", 6)], 10, 3), [("A",), ("B",)])

    def test_exact_slots_boundary(self):
        self.assertEqual(plan([("A", 1), ("B", 1), ("C", 1)], 10, 3), [("A", "B", "C")])

    def test_slots_just_over_boundary(self):
        self.assertEqual(plan([("A", 1), ("B", 1), ("C", 1)], 10, 2), [("A", "B"), ("C",)])

    def test_single_slot_forces_individual_batches(self):
        self.assertEqual(
            plan([("A", 1), ("B", 1), ("C", 1)], 10, 1),
            [("A",), ("B",), ("C",)]
        )

    def test_interacting_weight_and_slots(self):
        # A(4)+B(4)=8 <=10, 2<=2 → fits. C(4): 8+4=12>10 → new batch
        self.assertEqual(
            plan([("A", 4), ("B", 4), ("C", 4)], 10, 2),
            [("A", "B"), ("C",)]
        )

    def test_slots_trigger_before_weight(self):
        # Weight would fit (2+2+2=6 <= 10) but slots=2 limits first batch
        self.assertEqual(
            plan([("A", 2), ("B", 2), ("C", 2)], 10, 2),
            [("A", "B"), ("C",)]
        )

    def test_weight_trigger_before_slots(self):
        # Slots would fit (3 <= 5) but weight exceeds (5+6=11 > 10)
        self.assertEqual(
            plan([("A", 5), ("B", 6), ("C", 1)], 10, 5),
            [("A",), ("B", "C")]
        )

    def test_multiple_batches_in_order(self):
        self.assertEqual(
            plan([("A", 6), ("B", 6), ("C", 6), ("D", 6)], 10, 3),
            [("A",), ("B",), ("C",), ("D",)]
        )

    def test_mixed_batches(self):
        self.assertEqual(
            plan([("A", 3), ("B", 3), ("C", 5), ("D", 3)], 10, 3),
            [("A", "B"), ("C", "D")]
        )

    def test_no_reordering(self):
        self.assertEqual(
            plan([("Z", 2), ("A", 2), ("M", 2)], 10, 3),
            [("Z", "A", "M")]
        )

    def test_no_sorting_by_weight(self):
        self.assertEqual(
            plan([("B", 8), ("A", 1)], 10, 2),
            [("B", "A")]
        )


class TestDuplicateItems(unittest.TestCase):
    def test_duplicate_labels_same_weight(self):
        self.assertEqual(
            plan([("X", 2), ("X", 2), ("X", 2)], 5, 3),
            [("X", "X"), ("X",)]
        )

    def test_duplicate_pairs(self):
        self.assertEqual(plan([("A", 3), ("A", 3)], 10, 2), [("A", "A")])

    def test_duplicate_labels_different_weights(self):
        self.assertEqual(
            plan([("A", 1), ("A", 9), ("A", 1)], 10, 3),
            [("A", "A"), ("A",)]
        )

    def test_many_duplicates_filling_slots(self):
        self.assertEqual(
            plan([("S", 1)] * 5, 10, 3),
            [("S", "S", "S"), ("S", "S")]
        )


class TestInputPreservation(unittest.TestCase):
    def test_items_list_unchanged(self):
        items = [("A", 3), ("B", 4), ("C", 5)]
        snapshot = list(items)
        plan(items, 10, 2)
        self.assertEqual(items, snapshot)

    def test_individual_tuples_unchanged(self):
        items = [("A", 3), ("B", 4)]
        plan(items, 10, 1)
        self.assertEqual(items[0], ("A", 3))
        self.assertEqual(items[1], ("B", 4))

    def test_labels_not_mutated(self):
        items = [("Hello", 2), ("World", 2)]
        plan(items, 5, 2)
        self.assertEqual(items[0][0], "Hello")
        self.assertEqual(items[1][0], "World")

    def test_weights_not_mutated(self):
        items = [("A", 3), ("B", 4)]
        plan(items, 10, 2)
        self.assertEqual(items[0][1], 3)
        self.assertEqual(items[1][1], 4)

    def test_list_length_unchanged(self):
        items = [("A", 1), ("B", 1), ("C", 1)]
        plan(items, 2, 2)
        self.assertEqual(len(items), 3)


class TestReturnType(unittest.TestCase):
    def test_returns_list(self):
        result = plan([("A", 1)], 10, 1)
        self.assertIsInstance(result, list)

    def test_batches_are_tuples(self):
        result = plan([("A", 1), ("B", 1)], 10, 2)
        for batch in result:
            self.assertIsInstance(batch, tuple)

    def test_all_batches_nonempty(self):
        result = plan([("A", 1), ("B", 1), ("C", 1)], 2, 2)
        for batch in result:
            self.assertGreater(len(batch), 0)

    def test_batch_contains_strings(self):
        result = plan([("A", 1), ("B", 2)], 10, 2)
        for batch in result:
            for label in batch:
                self.assertIsInstance(label, str)


if __name__ == "__main__":
    unittest.main()
```

---

## code-batch-fetch#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:227.8s  total:239.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=317, output_tokens=5886, load_s=0.032869584, prompt_eval_s=0.682408, eval_s=238.176429, provider_total_s=239.307919098
- code: 4/4 groups passed

```python
# batch.py
import asyncio


async def load_many(fetch, keys, limit=4):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    key_list = list(keys)

    if not key_list:
        return []

    # Map each distinct key to a stable index (preserves first-seen order)
    key_index = {}
    for k in key_list:
        if k not in key_index:
            key_index[k] = len(key_index)

    distinct_keys = list(key_index.keys())
    sem = asyncio.Semaphore(limit)

    async def _fetch_one(key):
        # First attempt
        async with sem:
            try:
                return await fetch(key)
            except TimeoutError:
                pass  # fall through to retry
            except Exception:
                return None
        # Retry once
        async with sem:
            try:
                return await fetch(key)
            except Exception:
                return None

    tasks = [asyncio.create_task(_fetch_one(k)) for k in distinct_keys]

    try:
        distinct_results = list(await asyncio.gather(*tasks))
    except BaseException:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise

    return [distinct_results[key_index[k]] for k in key_list]
```

---

## code-profile-merge#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:367.3s  total:388.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:✅  test_inheritance:✅  test_graph-errors:✅  test_deep-chain:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=496, output_tokens=9250, load_s=0.033783862, prompt_eval_s=0.772702, eval_s=386.807565, provider_total_s=388.036920173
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
        if isinstance(value, (dict, list)):
            out[key] = copy.deepcopy(value)
        else:
            out[key] = value

    for key, value in changes.items():
        if _is_delete_marker(value):
            out.pop(key, None)
        elif isinstance(value, dict):
            existing = out.get(key)
            base_dict = existing if isinstance(existing, dict) else {}
            out[key] = overlay(base_dict, value)
        elif isinstance(value, list):
            out[key] = copy.deepcopy(value)
        else:
            out[key] = value

    return out
```

```python
# profiles.py
import copy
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

    visited = set()
    order = []

    # Iterative DFS using an explicit stack of frames [name, parents, next_index]
    stack = [[name, _get_parents(profiles[name]), 0]]

    while stack:
        frame = stack[-1]
        fname = frame[0]
        fparents = frame[1]
        findex = frame[2]

        if findex < len(fparents):
            parent_name = fparents[findex]
            frame[2] = findex + 1

            if parent_name not in profiles:
                raise KeyError(parent_name)

            # Cycle detection: check if parent is already on the active path
            if parent_name in visited:
                continue

            path_names = [s[0] for s in stack]
            if parent_name in path_names:
                idx = path_names.index(parent_name)
                cycle_path = tuple(path_names[idx:] + [parent_name])
                raise ValueError(cycle_path)

            parent_parents = _get_parents(profiles[parent_name])
            stack.append([parent_name, parent_parents, 0])
        else:
            if fname not in visited:
                visited.add(fname)
                settings = profiles[fname].get("settings", {})
                order.append(settings)
            stack.pop()

    result = {}
    for settings in order:
        result = overlay(result, settings)
    return result
```

---

## code-reservation-ledger#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:317.2s  total:358.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:✅  test_rollback:✅  test_validation:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=352, output_tokens=8985, load_s=0.032486757, prompt_eval_s=0.704563, eval_s=357.413878, provider_total_s=358.755242857
- code: 4/4 groups passed

```python
# inventory.py


class Ledger:
    """Single-threaded warehouse inventory ledger."""

    def __init__(self, stock):
        if not isinstance(stock, dict):
            raise ValueError("stock must be a dict")
        for sku, count in stock.items():
            if not isinstance(sku, str):
                raise ValueError("SKU keys must be strings")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"stock[{sku!r}] must be a nonnegative integer")
        self._skus = list(stock.keys())
        self._free = {sku: stock[sku] for sku in stock}
        self._active_holds = {}   # hold_id -> {sku: count}
        self._used_hold_ids = set()
        self._replay = {}         # operation_id -> (action, hold_id, items_dict)

    def available(self):
        """Return a fresh dict of free units for every original SKU."""
        return {sku: self._free[sku] for sku in self._skus}

    def apply(self, commands):
        """Process a batch of operations atomically."""
        # Snapshot state
        saved_free = dict(self._free)
        saved_holds = {k: dict(v) for k, v in self._active_holds.items()}
        saved_used = set(self._used_hold_ids)
        saved_replay = {k: (v[0], v[1], dict(v[2])) for k, v in self._replay.items()}

        try:
            for cmd in commands:
                op_id, action, hold_id, items = cmd
                self._process(op_id, action, hold_id, items)
        except Exception:
            # Roll back
            self._free = saved_free
            self._active_holds = saved_holds
            self._used_hold_ids = saved_used
            self._replay = saved_replay
            raise

        return self.available()

    def _process(self, op_id, action, hold_id, items):
        # Validate operation_id
        if not isinstance(op_id, str) or not op_id:
            raise ValueError("operation_id must be a nonempty string")

        # Validate action
        if not isinstance(action, str) or action not in ('hold', 'cancel', 'ship'):
            raise ValueError(f"invalid action: {action!r}")

        # Validate hold_id
        if not isinstance(hold_id, str) or not hold_id:
            raise ValueError("hold_id must be a nonempty string")

        # Validate items is a dict
        if not isinstance(items, dict):
            raise ValueError("items must be a dict")

        # Validate item contents per action
        if action == 'hold':
            self._validate_hold_items(items)
        else:
            if items:
                raise ValueError("items must be empty for 'cancel' or 'ship'")

        # Replay check (types already validated above)
        if op_id in self._replay:
            s_action, s_hold_id, s_items = self._replay[op_id]
            if action != s_action or hold_id != s_hold_id or items != s_items:
                raise ValueError("replay conflict: payload does not match original")
            return  # no-op

        # Execute new operation
        if action == 'hold':
            if hold_id in self._used_hold_ids:
                raise ValueError(f"hold_id {hold_id!r} has already been used")
            for sku, count in items.items():
                if self._free[sku] < count:
                    raise ValueError(f"insufficient free stock for SKU {sku!r}")
                self._free[sku] -= count
            self._active_holds[hold_id] = dict(items)
            self._used_hold_ids.add(hold_id)
        elif action == 'cancel':
            if hold_id not in self._active_holds:
                raise ValueError(f"hold_id {hold_id!r} is not an active hold")
            for sku, count in self._active_holds[hold_id].items():
                self._free[sku] += count
            del self._active_holds[hold_id]
        else:  # ship
            if hold_id not in self._active_holds:
                raise ValueError(f"hold_id {hold_id!r} is not an active hold")
            del self._active_holds[hold_id]

        # Record in replay history
        self._replay[op_id] = (action, hold_id, dict(items))

    @staticmethod
    def _validate_hold_items(items, skus):
        raise ValueError  # placeholder, overridden below

    def _validate_hold_items(self, items):
        if len(items) == 0:
            raise ValueError("'hold' items must be a nonempty dict")
        for sku, count in items.items():
            if not isinstance(sku, str):
                raise ValueError(f"SKU key must be a string, got {type(sku).__name__}")
            if sku not in self._free:
                raise ValueError(f"unknown SKU: {sku!r}")
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                raise ValueError(
                    f"hold quantity for {sku!r} must be a positive integer (not bool)"
                )
```

---

## code-priority-timeline#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:257.2s  total:287.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:✅  test_boundaries:✅  test_differential:✅  test_nested:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=342, output_tokens=7563, load_s=0.03482705, prompt_eval_s=0.704315, eval_s=286.61896, provider_total_s=287.939353211
- code: 4/4 groups passed

```python
# revisions.py


def resolve(feed):
    """Resolve a feed of (job, revision, start, end, priority) events.

    Returns a dict mapping each surviving job to (start, end, priority)
    at its highest revision.  Raises ValueError if the same (job, revision)
    carries two different payloads.
    """
    seen = {}        # (job, revision) -> (start, end, priority)
    job_max_rev = {}  # job -> highest revision encountered

    for job, revision, start, end, priority in feed:
        key = (job, revision)
        payload = (start, end, priority)

        if key in seen:
            if seen[key] != payload:
                raise ValueError(
                    f"conflicting payloads for job {job!r} revision {revision}"
                )
        else:
            seen[key] = payload

        if job not in job_max_rev or revision > job_max_rev[job]:
            job_max_rev[job] = revision

    result = {}
    for job, max_rev in job_max_rev.items():
        payload = seen[(job, max_rev)]
        if payload[0] is not None:  # not a delete event
            result[job] = payload
    return result
```

```python
# timeline.py

import heapq
from revisions import resolve


def assign(feed):
    """Produce the winner timeline from a feed.

    Calls resolve (propagating any ValueError), then sweep-lines over the
    surviving intervals to produce coalesced (start, end, job) spans in
    time order.
    """
    resolved = resolve(feed)

    if not resolved:
        return []

    # Build sweep-line events: (time, order, job, priority)
    # order 0 = end (processed before start at the same time), 1 = start
    events = []
    for job, (start, end, priority) in resolved.items():
        events.append((start, 1, job, priority))
        events.append((end, 0, job, priority))

    events.sort()  # (time, order, job, priority) — ends before starts

    heap = []          # min-heap of (-priority, job); top is the winner
    active = set()     # jobs currently covering the open interval
    segments = []      # raw (start, end, job) spans

    prev_time = None
    i = 0
    n = len(events)

    while i < n:
        curr_time = events[i][0]

        # The span [prev_time, curr_time) is governed by the *current* active set.
        if prev_time is not None and prev_time < curr_time:
            # Remove stale heap entries (lazy deletion).
            while heap and heap[0][1] not in active:
                heapq.heappop(heap)
            if heap:
                _, winner = heap[0]
                segments.append((prev_time, curr_time, winner))
            # else: idle gap — omitted

        # Apply every event at this time (ends first, then starts).
        while i < n and events[i][0] == curr_time:
            _, order, job, priority = events[i]
            if order == 0:  # end
                active.discard(job)
            else:           # start
                active.add(job)
                heapq.heappush(heap, (-priority, job))
            i += 1

        prev_time = curr_time

    # Coalesce adjacent segments that share the same winner.
    if not segments:
        return []

    coalesced = [segments[0]]
    for seg in segments[1:]:
        if seg[2] == coalesced[-1][2]:
            coalesced[-1] = (coalesced[-1][0], seg[1], seg[2])
        else:
            coalesced.append(seg)

    return coalesced
```

---

## code-stock-import#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:288.1s  total:311.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_csv:✅  test_replays:✅  test_nested-rollback:✅  test_stream-failure:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=570, output_tokens=7912, load_s=0.03218523, prompt_eval_s=0.84611, eval_s=310.359001, provider_total_s=311.383924732
- code: 4/4 groups passed

```python
# rows.py
import csv
import re

_DELTA_RE = re.compile(r'[+-]?[0-9]{1,6}')

def events(lines):
    reader = csv.reader(lines, dialect='excel', strict=True)
    try:
        header = next(reader)
    except StopIteration:
        raise ValueError("missing header")
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from None

    if header != ['event', 'sku', 'delta']:
        raise ValueError("invalid header: expected event,sku,delta")

    while True:
        try:
            row = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            raise ValueError(f"malformed CSV: {exc}") from None

        if len(row) != 3:
            raise ValueError(f"expected exactly 3 fields, got {len(row)}")

        event, sku, delta_str = row

        if not event:
            raise ValueError("event must be a nonempty string")
        if not sku:
            raise ValueError("sku must be a nonempty string")

        if not _DELTA_RE.fullmatch(delta_str):
            raise ValueError(f"invalid delta: {delta_str!r}")

        delta = int(delta_str)
        if delta == 0:
            raise ValueError("delta must be nonzero")

        yield event, sku, delta
```

```python
# stock.py
from rows import events

def ingest(db, lines):
    count = 0
    existing_txn = db.in_transaction

    if existing_txn:
        db.execute("SAVEPOINT _ingest_sp")

    try:
        for event, sku, delta in events(lines):
            cur = db.execute("SELECT sku, delta FROM log WHERE event = ?", (event,))
            existing = cur.fetchone()

            if existing is not None:
                if existing[0] == sku and existing[1] == delta:
                    continue
                raise ValueError(f"conflicting replay for event {event!r}")

            cur = db.execute("SELECT qty FROM stock WHERE sku = ?", (sku,))
            row = cur.fetchone()
            current_qty = row[0] if row is not None else 0
            new_qty = current_qty + delta

            if new_qty < 0:
                raise ValueError(f"balance for sku {sku!r} would be negative")

            db.execute(
                "INSERT INTO log (event, sku, delta) VALUES (?, ?, ?)",
                (event, sku, delta),
            )
            db.execute(
                "INSERT INTO stock (sku, qty) VALUES (?, ?) "
                "ON CONFLICT(sku) DO UPDATE SET qty = ?",
                (sku, new_qty, new_qty),
            )
            count += 1

        if existing_txn:
            db.execute("RELEASE SAVEPOINT _ingest_sp")
        else:
            db.commit()

    except BaseException:
        if existing_txn:
            try:
                db.execute("ROLLBACK TO SAVEPOINT _ingest_sp")
                db.execute("RELEASE SAVEPOINT _ingest_sp")
            except Exception:
                pass
        else:
            try:
                db.rollback()
            except Exception:
                pass
        raise

    return count
```

---

## code-cache-tests#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:195.1s  total:324.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_expiry:❌  test_overwrite:❌  test_versions:❌  test_contracts:❌
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=347, output_tokens=9386, load_s=0.031242349, prompt_eval_s=0.705312, eval_s=323.795685, provider_total_s=324.851030366
- code: 0/4 groups passed · expiry: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct cache · overwrite: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct cache · versions: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct cache · contracts: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct cache

```python
# test_cache.py
import unittest
from cache import Cache


class TestCacheBasicOperations(unittest.TestCase):
    def test_initially_empty(self):
        c = Cache()
        self.assertIsNone(c.get("key", 0))

    def test_put_returns_version_one(self):
        c = Cache()
        v = c.put("k", "v", 10, None, 0)
        self.assertEqual(v, 1)

    def test_get_returns_version_and_value_tuple(self):
        c = Cache()
        c.put("k", "hello", 10, None, 0)
        result = c.get("k", 0)
        self.assertIsInstance(result, tuple)
        self.assertEqual(result, (1, "hello"))

    def test_get_absent_key_returns_none(self):
        c = Cache()
        self.assertIsNone(c.get("nonexistent", 0))

    def test_different_keys_independent(self):
        c = Cache()
        c.put("a", 1, 10, None, 0)
        self.assertIsNone(c.get("b", 0))
        self.assertEqual(c.get("a", 0), (1, 1))

    def test_overwrite_with_correct_expected(self):
        c = Cache()
        v1 = c.put("k", "first", 10, None, 0)
        v2 = c.put("k", "second", 10, 1, 1)
        self.assertEqual(v1, 1)
        self.assertEqual(v2, 2)
        self.assertEqual(c.get("k", 1), (2, "second"))

    def test_versions_increment_by_one(self):
        c = Cache()
        self.assertEqual(c.put("k", "a", 10, None, 0), 1)
        self.assertEqual(c.put("k", "b", 10, 1, 1), 2)
        self.assertEqual(c.put("k", "c", 10, 2, 2), 3)
        self.assertEqual(c.get("k", 2), (3, "c"))


class TestCacheFalsyValues(unittest.TestCase):
    def test_value_zero(self):
        c = Cache()
        c.put("k", 0, 10, None, 0)
        self.assertEqual(c.get("k", 0), (1, 0))

    def test_value_false(self):
        c = Cache()
        c.put("k", False, 10, None, 0)
        self.assertEqual(c.get("k", 0), (1, False))

    def test_value_none(self):
        c = Cache()
        c.put("k", None, 10, None, 0)
        result = c.get("k", 0)
        self.assertIsNotNone(result)
        self.assertEqual(result, (1, None))

    def test_value_empty_string(self):
        c = Cache()
        c.put("k", "", 10, None, 0)
        self.assertEqual(c.get("k", 0), (1, ""))

    def test_value_empty_list(self):
        c = Cache()
        c.put("k", [], 10, None, 0)
        self.assertEqual(c.get("k", 0), (1, []))

    def test_value_empty_dict(self):
        c = Cache()
        c.put("k", {}, 10, None, 0)
        self.assertEqual(c.get("k", 0), (1, {}))


class TestCacheExpiry(unittest.TestCase):
    def test_entry_present_before_expiry(self):
        c = Cache()
        c.put("k", "v", 5, None, 0)
        self.assertEqual(c.get("k", 0), (1, "v"))
        self.assertEqual(c.get("k", 4), (1, "v"))

    def test_entry_absent_at_expiry_tick(self):
        c = Cache()
        c.put("k", "v", 5, None, 0)
        self.assertIsNone(c.get("k", 5))

    def test_entry_absent_after_expiry(self):
        c = Cache()
        c.put("k", "v", 3, None, 0)
        self.assertIsNone(c.get("k", 3))
        self.assertIsNone(c.get("k", 100))

    def test_ttl_one_expires_next_tick(self):
        c = Cache()
        c.put("k", "v", 1, None, 0)
        self.assertEqual(c.get("k", 0), (1, "v"))
        self.assertIsNone(c.get("k", 1))

    def test_reading_does_not_extend_expiry(self):
        c = Cache()
        c.put("k", "v", 5, None, 0)
        self.assertEqual(c.get("k", 2), (1, "v"))
        self.assertEqual(c.get("k", 3), (1, "v"))
        self.assertEqual(c.get("k", 4), (1, "v"))
        self.assertIsNone(c.get("k", 5))

    def test_overwrite_resets_expiry(self):
        c = Cache()
        c.put("k", "a", 5, None, 0)
        c.put("k", "b", 10, 1, 4)
        self.assertEqual(c.get("k", 13), (2, "b"))
        self.assertIsNone(c.get("k", 14))

    def test_different_keys_different_expiry(self):
        c = Cache()
        c.put("short", "a", 3, None, 0)
        c.put("long", "b", 10, None, 0)
        self.assertIsNone(c.get("short", 3))
        self.assertEqual(c.get("long", 3), (1, "b"))
        self.assertIsNone(c.get("long", 10))


class TestCacheConditionalWrites(unittest.TestCase):
    def test_put_none_expected_no_entry_succeeds(self):
        c = Cache()
        v = c.put("k", "v", 10, None, 0)
        self.assertEqual(v, 1)

    def test_put_none_expected_entry_exists_fails(self):
        c = Cache()
        c.put("k", "a", 10, None, 0)
        result = c.put("k", "b", 10, None, 1)
        self.assertIsNone(result)
        self.assertEqual(c.get("k", 1), (1, "a"))

    def test_put_correct_expected_succeeds(self):
        c = Cache()
        c.put("k", "a", 10, None, 0)
        v = c.put("k", "b", 10, 1, 1)
        self.assertEqual(v, 2)

    def test_put_wrong_expected_fails(self):
        c = Cache()
        c.put("k", "a", 10, None, 0)
        result = c.put("k", "b", 10, 99, 1)
        self.assertIsNone(result)
        self.assertEqual(c.get("k", 1), (1, "a"))

    def test_failed_write_does_not_change_state(self):
        c = Cache()
        c.put("k", "original", 100, None, 0)
        c.put("k", "hacked", 10, 42, 1)
        self.assertEqual(c.get("k", 1), (1, "original"))
        self.assertEqual(c.get("k", 1)[0], 1)

    def test_failed_write_does_not_advance_version(self):
        c = Cache()
        c.put("k", "a", 10, None, 0)
        c.put("k", "b", 10, 99, 1)  # fails
        v = c.put("k", "c", 10, 1, 2)  # should be version 2
        self.assertEqual(v, 2)

    def test_expired_entry_none_expected_succeeds(self):
        c = Cache()
        c.put("k", "a", 3, None, 0)
        v = c.put("k", "b", 10, None, 3)
        self.assertEqual(v, 2)
        self.assertEqual(c.get("k", 3), (2, "b"))

    def test_expired_entry_version_expected_fails(self):
        c = Cache()
        c.put("k", "a", 3, None, 0)
        result = c.put("k", "b", 10, 1, 3)
        self.assertIsNone(result)
        self.assertIsNone(c.get("k", 3))


class TestCacheVersioning(unittest.TestCase):
    def test_versions_continue_across_expiry(self):
        c = Cache()
        v1 = c.put("k", "first", 3, None, 0)
        v2 = c.put("k", "second", 3, 1, 3)
        v3 = c.put("k", "third", 3, 2, 6)
        self.assertEqual(v1, 1)
        self.assertEqual(v2, 2)
        self.assertEqual(v3, 3)
        self.assertEqual(c.get("k", 6), (3, "third"))

    def test_versions_per_key_independent(self):
        c = Cache()
        c.put("a", 1, 10, None, 0)
        c.put("b", 2, 10, None, 0)
        c.put("a", 3, 10, 1, 1)
        c.put("b", 4, 10, 1, 1)
        self.assertEqual(c.get("a", 1), (2, 3))
        self.assertEqual(c.get("b", 1), (2, 4))


class TestCacheTTLValidation(unittest.TestCase):
    def test_ttl_zero_raises(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("k", "v", 0, None, 0)

    def test_ttl_negative_raises(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("k", "v", -1, None, 0)

    def test_ttl_bool_true_raises(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("k", "v", True, None, 0)

    def test_ttl_bool_false_raises(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("k", "v", False, None, 0)

    def test_ttl_float_raises(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("k", "v", 5.0, None, 0)

    def test_ttl_string_raises(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("k", "v", "10", None, 0)

    def test_ttl_none_raises(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("k", "v", None, None, 0)

    def test_invalid_ttl_no_state_change_existing_key(self):
        c = Cache()
        c.put("k", "original", 10, None, 0)
        with self.assertRaises(ValueError):
            c.put("k", "hacked", 0, 1, 1)
        self.assertEqual(c.get("k", 1), (1, "original"))

    def test_invalid_ttl_no_state_change_empty_key(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("k", "v", -5, None, 0)
        self.assertIsNone(c.get("k", 0))

    def test_invalid_ttl_bool_no_state_change(self):
        c = Cache()
        c.put("k", "keep", 10, None, 0)
        with self.assertRaises(ValueError):
            c.put("k", "replace", True, 1, 1)
        self.assertEqual(c.get("k", 1), (1, "keep"))


class TestCacheInstanceIndependence(unittest.TestCase):
    def test_separate_instances_independent(self):
        c1 = Cache()
        c2 = Cache()
        c1.put("k", "v1", 10, None, 0)
        self.assertEqual(c1.get("k", 0), (1, "v1"))
        self.assertIsNone(c2.get("k", 0))

    def test_separate_instances_versions_independent(self):
        c1 = Cache()
        c2 = Cache()
        c1.put("k", "a", 10, None, 0)
        c1.put("k", "b", 10, 1, 1)
        c2.put("k", "c", 10, None, 0)
        self.assertEqual(c1.get("k", 1), (2, "b"))
        self.assertEqual(c2.get("k", 0), (1, "c"))


class TestCacheComplexInteractions(unittest.TestCase):
    def test_non_decreasing_time_sequence(self):
        c = Cache()
        c.put("k", "a", 10, None, 5)
        self.assertEqual(c.get("k", 5), (1, "a"))
        self.assertEqual(c.get("k", 7), (1, "a"))
        self.assertEqual(c.get("k", 14), (1, "a"))
        self.assertIsNone(c.get("k", 15))

    def test_expired_then_reput_then_conditional(self):
        c = Cache()
        c.put("k", "v1", 2, None, 0)
        # expires at tick 2
        self.assertIsNone(c.get("k", 2))
        v2 = c.put("k", "v2", 5, None, 2)
        self.assertEqual(v2, 2)
        v3 = c.put("k", "v3", 5, 2, 3)
        self.assertEqual(v3, 3)
        self.assertEqual(c.get("k", 3), (3, "v3"))

    def test_mixed_falsy_overwrite(self):
        c = Cache()
        c.put("k", "truthy", 10, None, 0)
        c.put("k", 0, 10, 1, 1)
        c.put("k", None, 10, 2, 2)
        c.put("k", False, 10, 3, 3)
        self.assertEqual(c.get("k", 3), (4, False))

    def test_put_value_none_distinguished_from_absent(self):
        c = Cache()
        c.put("k", None, 10, None, 0)
        result = c.get("k", 0)
        self.assertIsNotNone(result)
        self.assertIsInstance(result, tuple)
        self.assertEqual(result, (1, None))
        # absent key
        self.assertIsNone(c.get("other", 0))

    def test_large_ttl(self):
        c = Cache()
        c.put("k", "v", 10**9, None, 0)
        self.assertEqual(c.get("k", 10**9 - 1), (1, "v"))
        self.assertIsNone(c.get("k", 10**9))

    def test_multiple_overwrites_ttl_from_last_write(self):
        c = Cache()
        c.put("k", "a", 100, None, 0)
        c.put("k", "b", 5, 1, 95)
        self.assertEqual(c.get("k", 99), (2, "b"))
        self.assertIsNone(c.get("k", 100))

    def test_conditional_write_after_expiry_uses_new_version(self):
        c = Cache()
        c.put("k", "a", 3, None, 0)
        # expired at 3; put with None expected succeeds
        v2 = c.put("k", "b", 10, None, 3)
        self.assertEqual(v2, 2)
        # now conditional with correct version
        v3 = c.put("k", "c", 10, 2, 4)
        self.assertEqual(v3, 3)
        self.assertEqual(c.get("k", 4), (3, "c"))
        # wrong version fails
        self.assertIsNone(c.put("k", "d", 10, 1, 5))
        self.assertEqual(c.get("k", 5), (3, "c"))


if __name__ == "__main__":
    unittest.main()
```

---

## code-wire-resync#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:220.4s  total:244.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_corruption-and-recovery:✅  test_noisy-stream:✅  test_bounded-recovery:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=356, output_tokens=6532, load_s=0.033795546, prompt_eval_s=0.708611, eval_s=243.280791, provider_total_s=244.633493425
- code: 4/4 groups passed

```python
# wire.py
"""Wire decoder for a continuous byte stream from a noisy sensor."""


class Decoder:
    _DELIM = 0x7E
    _ESCAPE = 0x7D
    _ESC_5D = 0x5D
    _ESC_5E = 0x5E
    _MAX_LEN = 4096
    _MAX_RAW = 8198  # 2 * (2 + 4096 + 1), worst-case raw size of a valid frame

    def __init__(self) -> None:
        self._before_first = True
        self._in_escape = False
        self._invalid = False
        self._overflow = False
        self._buf: bytearray = bytearray()

    def feed(self, chunk: bytes) -> list[bytes]:
        results: list[bytes] = []
        for b in chunk:
            if self._before_first:
                if b == self._DELIM:
                    self._before_first = False
            elif self._in_escape:
                if b == self._DELIM:
                    # Delimiter always takes priority; 7D is dangling → invalid
                    self._in_escape = False
                    self._invalid = True
                    self._close(results)
                elif b == self._ESC_5D:
                    self._in_escape = False
                    if not self._invalid and not self._overflow:
                        self._buf.append(0x7D)
                elif b == self._ESC_5E:
                    self._in_escape = False
                    if not self._invalid and not self._overflow:
                        self._buf.append(0x7E)
                else:
                    # Any other escape sequence is invalid
                    self._in_escape = False
                    self._invalid = True
            else:
                if b == self._DELIM:
                    self._close(results)
                elif b == self._ESCAPE:
                    self._in_escape = True
                else:
                    if not self._invalid and not self._overflow:
                        if len(self._buf) >= self._MAX_RAW:
                            self._overflow = True
                            self._buf.clear()
                        else:
                            self._buf.append(b)
        return results

    def _close(self, results: list[bytes]) -> None:
        if not self._invalid and not self._overflow and self._buf:
            payload = self._try_decode(bytes(self._buf))
            if payload is not None:
                results.append(payload)
        # Reset for the next candidate (closing delimiter doubles as opening)
        self._buf = bytearray()
        self._invalid = False
        self._overflow = False
        self._in_escape = False

    @staticmethod
    def _try_decode(data: bytes) -> bytes | None:
        if len(data) < 3:
            return None
        length = data[0] | (data[1] << 8)
        if length > 4096:
            return None
        if len(data) != 3 + length:
            return None
        if sum(data) % 256 != 0:
            return None
        return data[2:2 + length]
```

---

## code-reversible-circuit#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:242.7s  total:269.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_local-conflicts:✅  test_undo-and-branch:✅  test_graph-oracle:✅  test_large-branches:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=306, output_tokens=7071, load_s=0.033853675, prompt_eval_s=0.679508, eval_s=268.681158, provider_total_s=269.846246256
- code: 4/4 groups passed

# circuit.py

```python
# circuit.py


class Circuit:
    """Interactive debugger for n binary signals with XOR wire constraints."""

    __slots__ = ('n', 'parent', 'xor_parent', 'size', 'inconsistent', 'history')

    def __init__(self, n: int) -> None:
        self.n = n
        self.parent: list[int] = list(range(n))
        self.xor_parent: list[int] = [0] * n
        self.size: list[int] = [1] * n
        self.inconsistent: list[bool] = [False] * n
        self.history: list[list[tuple[list, int, int | bool]]] = []

    def _find(self, x: int) -> tuple[int, int]:
        """Return (root, xor-from-x-to-root) without path compression."""
        acc = 0
        while self.parent[x] != x:
            acc ^= self.xor_parent[x]
            x = self.parent[x]
        return x, acc

    def push(self, a: int, b: int, bit: int) -> None:
        """Record wire: signal[a] XOR signal[b] == bit."""
        root_a, xa = self._find(a)
        root_b, xb = self._find(b)
        chg: list[tuple[list, int, int | bool]] = []

        if root_a == root_b:
            # Already connected; check (or confirm) consistency.
            if (xa ^ xb) != bit and not self.inconsistent[root_a]:
                chg.append((self.inconsistent, root_a, False))
                self.inconsistent[root_a] = True
        else:
            # Union by size to guarantee O(log n) depth.
            if self.size[root_a] > self.size[root_b]:
                root_a, root_b = root_b, root_a
                xa, xb = xb, xa

            new_xor = bit ^ xa ^ xb

            # Record every field we are about to mutate so pop() can restore.
            chg.append((self.parent, root_a, root_a))
            chg.append((self.xor_parent, root_a, 0))
            chg.append((self.size, root_b, self.size[root_b]))
            if self.inconsistent[root_a] and not self.inconsistent[root_b]:
                chg.append((self.inconsistent, root_b, False))

            # Apply union.
            self.parent[root_a] = root_b
            self.xor_parent[root_a] = new_xor
            self.size[root_b] += self.size[root_a]
            if self.inconsistent[root_a]:
                self.inconsistent[root_b] = True

        self.history.append(chg)

    def pop(self) -> None:
        """Remove the most recently pushed wire. Raises IndexError if empty."""
        if not self.history:
            raise IndexError("pop from empty circuit")
        for arr, idx, old in reversed(self.history.pop()):
            arr[idx] = old

    def relation(self, a: int, b: int) -> int | None:
        """
        Query the implied XOR between signals a and b.
        Returns None (disconnected), -1 (inconsistent component), or 0/1.
        """
        ra, xa = self._find(a)
        rb, xb = self._find(b)
        if ra != rb:
            return None
        if self.inconsistent[ra]:
            return -1
        return xa ^ xb
```

---

## code-chip-maze#3 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:847.0s  total:932.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_consumables:✅  test_ties-and-validation:✅  test_exhaustive-routes:✅  test_large-maps:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=275, output_tokens=19606, load_s=0.033657209, prompt_eval_s=0.66011, eval_s=931.046969, provider_total_s=932.245972597
- code: 4/4 groups passed

```python
# escape.py
from collections import deque


def escape(rows):
    # Validation
    if not isinstance(rows, (list, tuple)) or len(rows) == 0:
        raise ValueError("Map must be nonempty")
    if not all(isinstance(r, str) for r in rows):
        raise ValueError("All rows must be strings")

    height = len(rows)
    width = len(rows[0])
    if width <= 0:
        raise ValueError("Map must have positive width")

    for r in rows:
        if len(r) != width:
            raise ValueError("Map must be a rectangle")

    valid_chars = set('SG#.abAB')
    count_s = 0
    count_g = 0
    chip_cells = []

    for i, row in enumerate(rows):
        for j, ch in enumerate(row):
            if ch not in valid_chars:
                raise ValueError(f"Invalid character: {ch!r}")
            if ch == 'S':
                count_s += 1
            elif ch == 'G':
                count_g += 1
            elif ch in 'ab':
                chip_cells.append((i, j, ch))

    if count_s != 1:
        raise ValueError("Must have exactly one S")
    if count_g != 1:
        raise ValueError("Must have exactly one G")
    if len(chip_cells) > 6:
        raise ValueError("At most six lowercase chips")

    sr = sc = gr = gc = -1
    for i, row in enumerate(rows):
        for j, ch in enumerate(row):
            if ch == 'S':
                sr, sc = i, j
            elif ch == 'G':
                gr, gc = i, j

    chip_map = {}
    for idx, (r, c, ch) in enumerate(chip_cells):
        chip_map[(r, c)] = (idx, ch)

    num_chips = len(chip_cells)
    max_a = sum(1 for _, _, ch in chip_cells if ch == 'a')
    max_b = sum(1 for _, _, ch in chip_cells if ch == 'b')

    a_chip_indices = set(idx for idx, (_, _, ch) in enumerate(chip_cells) if ch == 'a')
    b_chip_indices = set(idx for idx, (_, _, ch) in enumerate(chip_cells) if ch == 'b')

    def a_in_mask(mask):
        return sum(1 for i in a_chip_indices if mask & (1 << i))

    def b_in_mask(mask):
        return sum(1 for i in b_chip_indices if mask & (1 << i))

    # Reverse BFS from G to compute shortest distance to goal for every state
    dist = {}
    queue = deque()

    for a in range(max_a + 1):
        for b in range(max_b + 1):
            for mask in range(1 << num_chips):
                if a > a_in_mask(mask) or b > b_in_mask(mask):
                    continue
                state = (gr, gc, a, b, mask)
                dist[state] = 0
                queue.append(state)

    dirs4 = [(1, 0), (-1, 0), (0, -1), (0, 1)]

    while queue:
        r, c, a, b, mask = queue.popleft()
        d = dist[(r, c, a, b, mask)]

        for dr, dc in dirs4:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= height or nc < 0 or nc >= width:
                continue
            if rows[nr][nc] == '#':
                continue

            entered = rows[r][c]

            if entered in 'ab':
                idx, ct = chip_map[(r, c)]
                bit = 1 << idx
                if not (bit & mask):
                    continue
                if ct == 'a':
                    if a >= 1:
                        ns = (nr, nc, a - 1, b, mask & ~bit)
                        if ns not in dist:
                            dist[ns] = d + 1
                            queue.append(ns)
                    ns = (nr, nc, a, b, mask)
                    if ns not in dist:
                        dist[ns] = d + 1
                        queue.append(ns)
                else:
                    if b >= 1:
                        ns = (nr, nc, a, b - 1, mask & ~bit)
                        if ns not in dist:
                            dist[ns] = d + 1
                            queue.append(ns)
                    ns = (nr, nc, a, b, mask)
                    if ns not in dist:
                        dist[ns] = d + 1
                        queue.append(ns)

            elif entered == 'A':
                if a + 1 <= max_a:
                    ns = (nr, nc, a + 1, b, mask)
                    if ns not in dist:
                        dist[ns] = d + 1
                        queue.append(ns)

            elif entered == 'B':
                if b + 1 <= max_b:
                    ns = (nr, nc, a, b + 1, mask)
                    if ns not in dist:
                        dist[ns] = d + 1
                        queue.append(ns)

            else:
                ns = (nr, nc, a, b, mask)
                if ns not in dist:
                    dist[ns] = d + 1
                    queue.append(ns)

    # Check reachability from start
    init = (sr, sc, 0, 0, 0)
    if init not in dist:
        return None

    L = dist[init]
    if L == 0:
        return ""

    # Greedy reconstruction: try D, L, R, U at each step
    move_dirs = [(1, 0), (0, -1), (0, 1), (-1, 0)]
    move_chars = ['D', 'L', 'R', 'U']

    path = []
    state = init
    remaining = L

    for _ in range(L):
        r, c, a, b, mask = state
        found = False
        for i in range(4):
            dr, dc = move_dirs[i]
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= height or nc < 0 or nc >= width:
                continue
            cell = rows[nr][nc]
            if cell == '#':
                continue

            if cell in 'ab':
                idx, ct = chip_map[(nr, nc)]
                bit = 1 << idx
                if ct == 'a':
                    if bit & mask:
                        na, nb, nmask = a, b, mask
                    else:
                        na, nb, nmask = a + 1, b, mask | bit
                else:
                    if bit & mask:
                        na, nb, nmask = a, b, mask
                    else:
                        na, nb, nmask = a, b + 1, mask | bit
            elif cell == 'A':
                if a == 0:
                    continue
                na, nb, nmask = a - 1, b, mask
            elif cell == 'B':
                if b == 0:
                    continue
                na, nb, nmask = a, b - 1, mask
            else:
                na, nb, nmask = a, b, mask

            ns = (nr, nc, na, nb, nmask)
            if ns in dist and dist[ns] == remaining - 1:
                path.append(move_chars[i])
                state = ns
                remaining -= 1
                found = True
                break

        if not found:
            return None

    return ''.join(path)
```

---

## code-build-schedule#3 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:255.3s  total:288.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_priorities-and-ties:✅  test_invalid-graphs:✅  test_tick-simulation:✅  test_deep-and-wide:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=316, output_tokens=7264, load_s=0.032493692, prompt_eval_s=0.68373, eval_s=286.69264, provider_total_s=288.450412042
- code: 4/4 groups passed

```python
# scheduler.py
import heapq
from collections import deque


def schedule(jobs, workers):
    if workers < 1:
        raise ValueError("workers must be at least 1")

    job_names = list(jobs.keys())
    n = len(job_names)

    # Validate: all prerequisites must exist in jobs
    for name, (dur, prereqs) in jobs.items():
        for p in prereqs:
            if p not in jobs:
                raise ValueError(f"Missing dependency: {p}")

    # Build working data structures (do not mutate jobs)
    durations = {name: dur for name, (dur, _) in jobs.items()}
    # Deduplicate prerequisites
    prereqs = {name: set(plist) for name, (_, plist) in jobs.items()}
    # Build reverse graph: dependents[job] = set of jobs that depend on job
    dependents = {name: set() for name in job_names}
    for name, pre_set in prereqs.items():
        for p in pre_set:
            dependents[p].add(name)

    # Topological sort + cycle detection (Kahn's algorithm)
    in_degree = {name: len(pre_set) for name, pre_set in prereqs.items()}
    queue = deque(name for name in job_names if in_degree[name] == 0)
    topo_order = []
    while queue:
        node = queue.popleft()
        topo_order.append(node)
        for dep in dependents[node]:
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                queue.append(dep)

    if len(topo_order) != n:
        raise ValueError("Cycle detected in job dependencies")

    # Compute priorities in reverse topological order
    # priority(j) = duration(j) + max(priority(k) for k directly depending on j, default 0)
    priority = {}
    for name in reversed(topo_order):
        dep_max = 0
        for d in dependents[name]:
            if priority[d] > dep_max:
                dep_max = priority[d]
        priority[name] = durations[name] + dep_max

    # Scheduling simulation
    remaining_deps = {name: set(pre_set) for name, pre_set in prereqs.items()}
    scheduled = set()
    running = {}  # worker_id -> (job_name, finish_time)
    ready_heap = []  # elements: (-priority, job_name)
    results = []

    def _key(job):
        return (-priority[job], job)

    # Initialize ready heap with jobs having no prerequisites
    for name in job_names:
        if not remaining_deps[name]:
            heapq.heappush(ready_heap, _key(name))

    current_time = 0

    while len(scheduled) < n:
        # Step 1: Process ALL completions at current_time
        finishing = [w for w in running if running[w][1] == current_time]
        for w in finishing:
            job_name, _ft = running.pop(w)
            for dep in dependents[job_name]:
                remaining_deps[dep].discard(job_name)
                if not remaining_deps[dep] and dep not in scheduled:
                    heapq.heappush(ready_heap, _key(dep))

        # Step 2: Fill free workers in increasing worker ID order
        free_workers = [w for w in range(workers) if w not in running]
        while free_workers and ready_heap:
            _, job_name = heapq.heappop(ready_heap)
            worker = free_workers.pop(0)
            start = current_time
            finish = start + durations[job_name]
            running[worker] = (job_name, finish)
            scheduled.add(job_name)
            results.append((job_name, worker, start, finish))

        # Check termination
        if len(scheduled) >= n:
            break

        # Step 3: Advance to next completion time
        if not running:
            raise ValueError("Cycle detected in job dependencies")
        current_time = min(ft for _job, ft in running.values())

    # Sort by start_tick, then worker_id
    results.sort(key=lambda t: (t[2], t[1]))
    return results
```

---

## code-stream-log#3 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:478.1s  total:523.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_errors:✅  test_streaming:✅  test_integration:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=334, output_tokens=12166, load_s=0.032451449, prompt_eval_s=0.685751, eval_s=522.348991, provider_total_s=523.570933844
- code: 4/4 groups passed

```python
# frames.py


def decode(chunks):
    """Yield bytes payloads from framed input.

    Frame format: <decimal-length>:<payload-bytes>,
    where length is 0–65535 with no leading zeros (except "0" itself).
    """
    buffer = b''
    it = iter(chunks)

    while True:
        parsed = _try_parse(buffer)
        if parsed is not None:
            payload, remaining = parsed
            buffer = remaining
            yield payload
            continue

        # No complete frame yet and no malformed prefix detected;
        # request more input.
        try:
            buffer += next(it)
        except StopIteration:
            if buffer:
                raise ValueError("incomplete frame at end of input") from None
            return


def _try_parse(buf):
    """Attempt to extract one frame from the front of *buf*.

    Returns (payload, remaining) on success, None if more data is needed,
    or raises ValueError for a definitively malformed / impossible prefix.
    """
    if not buf:
        return None

    # --- scan the length-prefix digits ---
    i = 0
    while i < len(buf) and 0x30 <= buf[i] <= 0x39:
        i += 1

    if i == 0:
        raise ValueError("malformed frame: expected a digit at frame start")

    # Reject impossible prefixes immediately.
    if i > 5:
        raise ValueError("impossible length prefix: more than 5 digits")
    if i >= 2 and buf[0] == 0x30:          # leading zero, e.g. "01"
        raise ValueError("impossible length prefix: leading zero")

    # --- digit sequence may not be complete yet ---
    if i >= len(buf):
        # With exactly 5 digits we can already rule out values > 65535.
        if i == 5 and int(buf[:5]) > 65535:
            raise ValueError("impossible length prefix: exceeds 65535")
        return None  # need more data

    # --- digit sequence is complete; expect ':' ---
    if buf[i] != 0x3A:
        raise ValueError("malformed frame: expected ':' after length")

    length = int(buf[:i])
    if length > 65535:
        raise ValueError("impossible length prefix: exceeds 65535")

    # --- payload + trailing comma ---
    total = i + 1 + length + 1          # prefix + colon + payload + comma
    if len(buf) < total:
        return None                     # incomplete frame, need more data

    if buf[i + 1 + length] != 0x2C:
        raise ValueError("malformed frame: expected ',' after payload")

    payload = buf[i + 1:i + 1 + length]
    remaining = buf[total:]
    return (payload, remaining)
```

```python
# logbook.py
import json
from frames import decode


def totals(chunks):
    """Aggregate per-sensor delta totals from a stream of framed JSON records.

    Each payload must be a UTF-8-encoded JSON object with exactly the keys
    'sensor' (non-empty string) and 'delta' (integer, not bool).
    Returns {sensor: cumulative_sum}, retaining zero totals.
    """
    result = {}

    def _reject_dupes(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError(f"duplicate key in JSON object: {k!r}")
            d[k] = v
        return d

    for payload in decode(chunks):
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"payload is not valid UTF-8: {exc}") from exc

        obj = json.loads(text, object_pairs_hook=_reject_dupes)

        if not isinstance(obj, dict):
            raise ValueError("record must be a JSON object")

        if set(obj) != {"sensor", "delta"}:
            raise ValueError("record must have exactly 'sensor' and 'delta' keys")

        sensor = obj["sensor"]
        delta = obj["delta"]

        if not isinstance(sensor, str) or not sensor:
            raise ValueError("'sensor' must be a non-empty string")

        if isinstance(delta, bool) or not isinstance(delta, int):
            raise ValueError("'delta' must be an integer (booleans excluded)")

        result[sensor] = result.get(sensor, 0) + delta

    return result
```

---

## code-regression-tests#3 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:110.7s  total:195.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_weight:❌  test_capacity:❌  test_order:❌  test_contracts:❌
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=289, output_tokens=5907, load_s=0.033082965, prompt_eval_s=0.664091, eval_s=193.710922, provider_total_s=195.130633559
- code: 0/4 groups passed · weight: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation · capacity: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation · order: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation · contracts: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct implementation

```python
# test_shipments.py
import unittest
from shipments import plan


class TestPlanBasic(unittest.TestCase):
    def test_empty_input_returns_empty_list(self):
        self.assertEqual(plan([], 10, 3), [])

    def test_single_item(self):
        self.assertEqual(plan([("a", 3)], 10, 3), [("a",)])

    def test_all_items_fit_in_one_batch(self):
        self.assertEqual(plan([("a", 2), ("b", 3), ("c", 4)], 10, 3), [("a", "b", "c")])

    def test_weight_exceeded_splits_into_two_batches(self):
        self.assertEqual(plan([("a", 6), ("b", 6)], 10, 3), [("a",), ("b",)])

    def test_slot_limit_splits_batches(self):
        self.assertEqual(plan([("a", 1), ("b", 1), ("c", 1), ("d", 1)], 10, 2),
                         [("a", "b"), ("c", "d")])

    def test_mixed_weight_and_slot_constraints(self):
        # limit=10, slots=3
        # a(4)+b(4)=8w,2s → c(3) would make 11w>10 → new batch
        # c(3)+d(4)=7w,2s → e(4) would make 11w>10 → new batch
        # e(4)=4w,1s
        self.assertEqual(plan([("a", 4), ("b", 4), ("c", 3), ("d", 4), ("e", 4)], 10, 3),
                         [("a", "b"), ("c", "d"), ("e",)])


class TestPlanBoundaries(unittest.TestCase):
    def test_item_weight_exactly_equals_limit(self):
        self.assertEqual(plan([("a", 5), ("b", 1)], 5, 3), [("a",), ("b",)])

    def test_batch_weight_exactly_reaches_limit(self):
        self.assertEqual(plan([("a", 3), ("b", 2), ("c", 1)], 5, 3), [("a", "b", "c")])

    def test_batch_slots_exactly_filled(self):
        self.assertEqual(plan([("a", 1), ("b", 1), ("c", 1)], 10, 2),
                         [("a", "b"), ("c",)])

    def test_both_constraints_hit_simultaneously(self):
        # limit=5, slots=2
        # a(3)+b(2)=5w,2s → c(1) would make 6w>5 AND 3s>2 → new batch
        self.assertEqual(plan([("a", 3), ("b", 2), ("c", 1)], 5, 2), [("a", "b"), ("c",)])

    def test_weight_breaks_before_slot_limit(self):
        # limit=4, slots=3
        # a(2)+b(2)=4w,2s → c(2) would make 6w>4 → new batch (slot not yet full)
        self.assertEqual(plan([("a", 2), ("b", 2), ("c", 2)], 4, 3), [("a", "b"), ("c",)])

    def test_slot_breaks_before_weight_limit(self):
        # limit=10, slots=2
        # a(1)+b(1)=2w,2s → c(1) would make 3s>2 → new batch (weight fine)
        self.assertEqual(plan([("a", 1), ("b", 1), ("c", 1)], 10, 2), [("a", "b"), ("c",)])


class TestPlanValidation(unittest.TestCase):
    def test_weight_above_limit_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 11)], 10, 3)

    def test_zero_limit_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 0, 3)

    def test_negative_limit_raises(self):
        with self.assertRaises(ValueError):
            plan([], -5, 3)

    def test_zero_slots_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, 0)

    def test_negative_slots_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, -1)

    def test_zero_weight_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 0)], 10, 3)

    def test_negative_weight_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", -1)], 10, 3)

    def test_boolean_limit_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], True, 3)

    def test_boolean_slots_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, True)

    def test_boolean_weight_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", True)], 10, 3)

    def test_float_limit_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10.0, 3)

    def test_float_slots_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], 10, 3.5)

    def test_float_weight_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1.5)], 10, 3)

    def test_none_limit_raises(self):
        with self.assertRaises(ValueError):
            plan([], None, 3)

    def test_none_slots_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1)], None, 3)

    def test_string_weight_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", "5")], 10, 3)

    def test_invalid_limit_on_empty_input_raises(self):
        with self.assertRaises(ValueError):
            plan([], -1, 3)

    def test_invalid_slots_on_empty_input_raises(self):
        with self.assertRaises(ValueError):
            plan([], 10, 0)

    def test_second_item_weight_above_limit_raises(self):
        with self.assertRaises(ValueError):
            plan([("a", 1), ("b", 20)], 10, 3)


class TestPlanInputPreservation(unittest.TestCase):
    def test_items_list_not_mutated(self):
        items = [("a", 3), ("b", 4)]
        snapshot = list(items)
        plan(items, 10, 3)
        self.assertEqual(items, snapshot)

    def test_items_list_not_reordered(self):
        items = [("z", 1), ("a", 2), ("m", 3)]
        snapshot = list(items)
        plan(items, 10, 3)
        self.assertEqual(items, snapshot)

    def test_individual_tuples_not_modified(self):
        items = [("a", 5), ("b", 5)]
        plan(items, 5, 3)
        self.assertEqual(items[0], ("a", 5))
        self.assertEqual(items[1], ("b", 5))

    def test_input_preserved_on_multi_batch(self):
        items = [("a", 3), ("b", 3), ("c", 3)]
        snapshot = list(items)
        plan(items, 5, 3)
        self.assertEqual(items, snapshot)


class TestPlanDuplicates(unittest.TestCase):
    def test_duplicate_labels_across_batches(self):
        self.assertEqual(plan([("a", 2), ("a", 2), ("a", 2)], 5, 3),
                         [("a", "a"), ("a",)])

    def test_duplicate_pairs_in_same_batch(self):
        self.assertEqual(plan([("x", 1), ("x", 1)], 10, 2), [("x", "x")])

    def test_all_identical_items(self):
        self.assertEqual(plan([("s", 1), ("s", 1), ("s", 1), ("s", 1)], 5, 2),
                         [("s", "s"), ("s", "s")])

    def test_duplicates_respecting_slot_limit(self):
        self.assertEqual(plan([("t", 1), ("t", 1), ("t", 1)], 10, 2),
                         [("t", "t"), ("t",)])


class TestPlanMultipleBatches(unittest.TestCase):
    def test_three_batches_by_weight(self):
        # limit=5, slots=3
        # a(2)+b(2)=4w → c(2)→6w>5
        # c(2)+d(2)=4w → e(2)→6w>5
        # e(2)
        self.assertEqual(plan([("a", 2), ("b", 2), ("c", 2), ("d", 2), ("e", 2)], 5, 3),
                         [("a", "b"), ("c", "d"), ("e",)])

    def test_three_batches_by_slots(self):
        # limit=20, slots=2
        self.assertEqual(plan([("a", 1), ("b", 1), ("c", 1), ("d", 1), ("e", 1)], 20, 2),
                         [("a", "b"), ("c", "d"), ("e",)])

    def test_interleaved_constraints(self):
        # limit=6, slots=2
        # a(3)+b(3)=6w,2s → c(1) would make 7w>6 AND 3s>2
        # c(1)+d(3)=4w,2s → e(3) would make 7w>6 AND 3s>2
        # e(3)
        self.assertEqual(plan([("a", 3), ("b", 3), ("c", 1), ("d", 3), ("e", 3)], 6, 2),
                         [("a", "b"), ("c", "d"), ("e",)])


class TestPlanEdgeCases(unittest.TestCase):
    def test_single_slot_constraint(self):
        self.assertEqual(plan([("a", 1), ("b", 1), ("c", 1)], 10, 1),
                         [("a",), ("b",), ("c",)])

    def test_weight_of_one(self):
        self.assertEqual(plan([("a", 1), ("b", 1), ("c", 1)], 1, 5),
                         [("a",), ("b",), ("c",)])

    def test_large_weights_and_limit(self):
        self.assertEqual(plan([("a", 1000000), ("b", 1000000)], 2000000, 2),
                         [("a", "b")])

    def test_result_batches_are_tuples(self):
        result = plan([("a", 1), ("b", 1)], 10, 3)
        for batch in result:
            self.assertIsInstance(batch, tuple)

    def test_no_empty_batches_in_result(self):
        result = plan([("a", 1), ("b", 1), ("c", 1)], 1, 5)
        for batch in result:
            self.assertGreater(len(batch), 0)

    def test_result_is_list(self):
        result = plan([("a", 1)], 10, 3)
        self.assertIsInstance(result, list)


if __name__ == "__main__":
    unittest.main()
```

---

## code-batch-fetch#3 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:302.3s  total:312.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_coalescing:✅  test_failure-isolation:✅  test_parallelism:✅  test_cancellation:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=317, output_tokens=7413, load_s=0.031126296, prompt_eval_s=0.642196, eval_s=312.164159, provider_total_s=312.943359288
- code: 4/4 groups passed

# batch.py

```python
# batch.py
import asyncio


async def load_many(fetch, keys, limit=4):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")

    key_list = list(keys)

    distinct_keys: list = []
    seen: set = set()
    for k in key_list:
        if k not in seen:
            seen.add(k)
            distinct_keys.append(k)

    if not distinct_keys:
        return []

    sem = asyncio.Semaphore(limit)

    async def _do(key):
        async with sem:
            try:
                return await fetch(key)
            except asyncio.CancelledError:
                raise
            except TimeoutError:
                pass
            except Exception:
                return None
            # Retry once (only reached after TimeoutError)
            try:
                return await fetch(key)
            except asyncio.CancelledError:
                raise
            except Exception:
                return None

    tasks = [asyncio.create_task(_do(k)) for k in distinct_keys]

    try:
        await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise

    results = dict(zip(distinct_keys, (t.result() for t in tasks)))
    return [results[k] for k in key_list]
```

---

## code-profile-merge#3 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:448.1s  total:471.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_overlay:❌  test_inheritance:✅  test_graph-errors:✅  test_deep-chain:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=496, output_tokens=11329, load_s=0.034043652, prompt_eval_s=0.778306, eval_s=470.266385, provider_total_s=471.3617679
- code: 3/4 groups passed · overlay: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError

```python
# layers.py

def overlay(base, changes):
    def _is_delete_marker(v):
        return (isinstance(v, dict) and len(v) == 1
                and "$delete" in v and v["$delete"] is True)

    def _deep_copy(v):
        if isinstance(v, dict):
            return {k: _deep_copy(val) for k, val in v.items()}
        if isinstance(v, list):
            return [_deep_copy(item) for item in v]
        return v

    out = {}
    for key, value in base.items():
        out[key] = _deep_copy(value)

    for key, value in changes.items():
        if _is_delete_marker(value):
            out.pop(key, None)
        elif isinstance(value, dict):
            if isinstance(out.get(key), dict):
                out[key] = overlay(out[key], value)
            else:
                out[key] = _deep_copy(value)
        else:
            out[key] = _deep_copy(value)

    return out
```

```python
# profiles.py

from layers import overlay


def resolve(profiles, name):
    if name not in profiles:
        raise KeyError(name)

    def _get_extends(spec):
        ext = spec.get("extends")
        if ext is None:
            return []
        if isinstance(ext, list):
            return ext
        return [ext]

    visited = set()
    active_path = []
    order = []

    # Iterative post-order DFS to handle chains of 5000+ profiles
    spec = profiles[name]
    extends = _get_extends(spec)
    stack = [[name, extends, 0, spec]]
    active_path.append(name)

    while stack:
        top = stack[-1]
        idx = top[2]
        extends_top = top[1]

        if idx < len(extends_top):
            parent_name = extends_top[idx]
            top[2] += 1

            if parent_name not in profiles:
                raise KeyError(parent_name)

            if parent_name in visited:
                continue

            if parent_name in active_path:
                idx_cycle = active_path.index(parent_name)
                cycle = tuple(active_path[idx_cycle:] + [parent_name])
                raise ValueError(cycle)

            parent_spec = profiles[parent_name]
            parent_extends = _get_extends(parent_spec)
            stack.append([parent_name, parent_extends, 0, parent_spec])
            active_path.append(parent_name)
        else:
            stack.pop()
            active_path.pop()
            visited.add(top[0])
            order.append(top[3])

    result = {}
    for spec_item in order:
        settings = spec_item.get("settings", {})
        result = overlay(result, settings)

    return result
```

---

## code-reservation-ledger#3 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:302.3s  total:350.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_lifecycle:✅  test_replay:✅  test_rollback:✅  test_validation:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=352, output_tokens=8973, load_s=0.033955026, prompt_eval_s=0.753544, eval_s=348.579988, provider_total_s=350.154560034
- code: 4/4 groups passed

```python
# inventory.py


class Ledger:
    """Single-threaded warehouse inventory ledger."""

    def __init__(self, stock):
        if not isinstance(stock, dict):
            raise ValueError(f"stock must be a dict, got {type(stock).__name__}")
        self._original_skus = []
        self._free = {}
        for sku, count in stock.items():
            if not isinstance(sku, str):
                raise ValueError(f"SKU must be a string, got {type(sku).__name__}")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"Stock count must be a nonnegative integer, got {count!r}")
            self._original_skus.append(sku)
            self._free[sku] = count
        self._active_holds = {}
        self._used_hold_ids = set()
        self._replay_history = {}

    def available(self):
        """Return a fresh dict of free units for every original SKU, including zero."""
        return {sku: self._free[sku] for sku in self._original_skus}

    def apply(self, commands):
        """Process an ordered iterable of commands atomically.

        Each command is a 4-tuple: (operation_id, action, hold_id, items).
        Returns the same snapshot as available() on success.
        """
        # Snapshot all mutable state for atomicity
        free_snap = dict(self._free)
        holds_snap = {hid: dict(items) for hid, items in self._active_holds.items()}
        used_snap = set(self._used_hold_ids)
        replay_snap = {
            oid: (a, h, dict(it))
            for oid, (a, h, it) in self._replay_history.items()
        }

        try:
            for cmd in commands:
                self._process(cmd)
        except Exception:
            self._free = free_snap
            self._active_holds = holds_snap
            self._used_hold_ids = used_snap
            self._replay_history = replay_snap
            raise

        return self.available()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _process(self, cmd):
        if not isinstance(cmd, tuple) or len(cmd) != 4:
            raise ValueError(f"Command must be a 4-tuple, got: {cmd!r}")

        operation_id, action, hold_id, items = cmd

        if not isinstance(operation_id, str) or not operation_id:
            raise ValueError(
                f"operation_id must be a nonempty string, got {operation_id!r}"
            )
        if not isinstance(action, str) or action not in ("hold", "cancel", "ship"):
            raise ValueError(
                f"action must be 'hold', 'cancel', or 'ship', got {action!r}"
            )
        if not isinstance(hold_id, str) or not hold_id:
            raise ValueError(f"hold_id must be a nonempty string, got {hold_id!r}")
        if not isinstance(items, dict):
            raise ValueError(f"items must be a dict, got {type(items).__name__}")

        # Type-level validation is always performed, even on replay.
        self._validate_items(action, items)

        # Replay detection
        if operation_id in self._replay_history:
            s_action, s_hold_id, s_items = self._replay_history[operation_id]
            if action == s_action and hold_id == s_hold_id and items == s_items:
                return  # no-op
            raise ValueError(
                f"Replay conflict for operation_id {operation_id!r}: payload differs"
            )

        # --- New operation ---
        if action == "hold":
            if hold_id in self._used_hold_ids:
                raise ValueError(f"hold_id {hold_id!r} has already been used")
            for sku, count in items.items():
                if self._free[sku] < count:
                    raise ValueError(
                        f"Insufficient stock for SKU {sku!r}: "
                        f"need {count}, have {self._free[sku]}"
                    )
            for sku, count in items.items():
                self._free[sku] -= count
            self._active_holds[hold_id] = dict(items)
            self._used_hold_ids.add(hold_id)

        elif action == "cancel":
            if hold_id not in self._active_holds:
                raise ValueError(f"hold_id {hold_id!r} is not an active hold")
            for sku, count in self._active_holds[hold_id].items():
                self._free[sku] += count
            del self._active_holds[hold_id]

        elif action == "ship":
            if hold_id not in self._active_holds:
                raise ValueError(f"hold_id {hold_id!r} is not an active hold")
            del self._active_holds[hold_id]

        # Record for replay detection (store a copy of items)
        self._replay_history[operation_id] = (action, hold_id, dict(items))

    def _validate_items(self, action, items):
        """Type-level validation of the items dict based on the action."""
        if action == "hold":
            if not items:
                raise ValueError("items must be a nonempty dict for 'hold'")
            for sku, count in items.items():
                if not isinstance(sku, str):
                    raise ValueError(f"SKU must be a string, got {type(sku).__name__}")
                if sku not in self._free:
                    raise ValueError(f"Unknown SKU: {sku!r}")
                if isinstance(count, bool):
                    raise ValueError(
                        f"Count must be a positive integer, not bool: {count!r}"
                    )
                if not isinstance(count, int) or count <= 0:
                    raise ValueError(
                        f"Count must be a positive integer, got {count!r}"
                    )
        elif action in ("cancel", "ship"):
            if items:
                raise ValueError(
                    f"items must be an empty dict for {action!r}"
                )
```

---

## code-priority-timeline#3 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:162.6s  total:193.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_revisions:✅  test_boundaries:✅  test_differential:✅  test_nested:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=342, output_tokens=4904, load_s=0.03395055, prompt_eval_s=0.711528, eval_s=192.618923, provider_total_s=193.913687838
- code: 4/4 groups passed

# revisions.py

```python
# revisions.py


def resolve(feed):
    """Resolve a feed of scheduling events into per-job winners.

    Returns a dict mapping each job to (start, end, priority) at its
    highest revision, omitting jobs whose latest event is a deletion.
    Raises ValueError if any (job, revision) pair carries two distinct
    payloads.
    """
    best_revision = {}  # job -> highest revision seen
    payloads = {}       # (job, revision) -> (start, end, priority) or (None, None, None)

    for job, revision, start, end, priority in feed:
        key = (job, revision)
        payload = (start, end, priority)

        if key in payloads:
            if payloads[key] != payload:
                raise ValueError(
                    f"Conflicting payloads for job {job!r} at revision {revision}"
                )
        else:
            payloads[key] = payload

        if job not in best_revision or revision > best_revision[job]:
            best_revision[job] = revision

    result = {}
    for job, rev in best_revision.items():
        payload = payloads[(job, rev)]
        if payload != (None, None, None):
            result[job] = payload
    return result
```

# timeline.py

```python
# timeline.py

import heapq
from revisions import resolve


def assign(feed):
    """Produce a coalesced timeline of winning spans.

    Calls resolve (propagating any conflicts), then sweeps interval
    endpoints to determine, for every occupied time span, which job
    wins (highest priority; ties broken by lexicographically smallest
    job name).  Adjacent spans with the same winner are merged.
    Idle gaps are omitted.  Returns a list of (start, end, job) tuples
    in time order.
    """
    resolved = resolve(feed)

    if not resolved:
        return []

    # Build sweep events: (time, kind, job, priority)
    # kind 0 = end, kind 1 = start  (at the same timestamp ends are
    # processed before starts so the active set is correct for [t, next))
    events = []
    for job, (start, end, priority) in resolved.items():
        events.append((start, 1, job, priority))
        events.append((end, 0, job, priority))

    events.sort()

    active = set()
    heap = []          # min-heap of (-priority, job) → winner at top
    result = []
    i = 0
    n = len(events)

    while i < n:
        t = events[i][0]

        # Process every event at this timestamp
        while i < n and events[i][0] == t:
            _, kind, job, _priority = events[i]
            if kind == 1:  # start
                active.add(job)
                heapq.heappush(heap, (-(events[i][3]), job))
            else:          # end
                active.discard(job)
            i += 1

        # If there is no next timestamp we are done
        if i >= n:
            break

        next_t = events[i][0]

        # Determine the winner for [t, next_t)
        # Lazy-dead elements sit at the top until popped
        while heap and heap[0][1] not in active:
            heapq.heappop(heap)

        if heap:
            winner = heap[0][1]
            if result and result[-1][2] == winner and result[-1][1] == t:
                # Coalesce with the preceding span
                result[-1] = (result[-1][0], next_t, winner)
            else:
                result.append((t, next_t, winner))

    return result
```

---

## code-stock-import#3 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:343.6s  total:369.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_csv:✅  test_replays:✅  test_nested-rollback:✅  test_stream-failure:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=570, output_tokens=9047, load_s=0.034405887, prompt_eval_s=0.84546, eval_s=367.783628, provider_total_s=369.053968188
- code: 4/4 groups passed

# rows.py

```python
# rows.py
import csv
import re

_DELTA_RE = re.compile(r'^[+-]?[0-9]{1,6}$')


def events(lines):
    reader = csv.reader(lines, dialect='excel', strict=True)
    try:
        header = next(reader)
    except (StopIteration, csv.Error) as exc:
        raise ValueError("missing or malformed header") from exc
    if header != ['event', 'sku', 'delta']:
        raise ValueError("header must be exactly event,sku,delta")
    while True:
        try:
            row = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            raise ValueError(f"malformed CSV: {exc}") from exc
        if len(row) != 3:
            raise ValueError("expected exactly three fields per record")
        event, sku, delta_str = row
        if not event:
            raise ValueError("event must be a nonempty string")
        if not sku:
            raise ValueError("sku must be a nonempty string")
        if not _DELTA_RE.match(delta_str):
            raise ValueError(f"invalid delta: {delta_str!r}")
        delta = int(delta_str)
        if delta == 0:
            raise ValueError("delta must be nonzero")
        yield event, sku, delta
```

# stock.py

```python
# stock.py
from rows import events


def ingest(db, lines):
    existing_txn = db.in_transaction
    if not existing_txn:
        db.execute("BEGIN")
    else:
        db.execute("SAVEPOINT _ingest_sp")
    try:
        count = 0
        for event, sku, delta in events(lines):
            cur = db.execute("SELECT sku, delta FROM log WHERE event = ?", (event,))
            existing = cur.fetchone()
            if existing is not None:
                if existing[0] == sku and existing[1] == delta:
                    continue
                raise ValueError(
                    f"conflicting replay for event {event!r}: "
                    f"got sku={sku!r} delta={delta}, "
                    f"stored sku={existing[0]!r} delta={existing[1]}"
                )
            cur = db.execute("SELECT qty FROM stock WHERE sku = ?", (sku,))
            row = cur.fetchone()
            current = row[0] if row is not None else 0
            new_qty = current + delta
            if new_qty < 0:
                raise ValueError(f"stock for sku {sku!r} would go negative")
            db.execute(
                "INSERT INTO log (event, sku, delta) VALUES (?, ?, ?)",
                (event, sku, delta),
            )
            if row is not None:
                db.execute("UPDATE stock SET qty = ? WHERE sku = ?", (new_qty, sku))
            else:
                db.execute("INSERT INTO stock (sku, qty) VALUES (?, ?)", (sku, new_qty))
            count += 1
        if not existing_txn:
            db.execute("COMMIT")
        else:
            db.execute("RELEASE SAVEPOINT _ingest_sp")
        return count
    except Exception:
        if not existing_txn:
            db.execute("ROLLBACK")
        else:
            db.execute("ROLLBACK TO SAVEPOINT _ingest_sp")
            db.execute("RELEASE SAVEPOINT _ingest_sp")
        raise
```

---

## code-cache-tests#3 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:134.2s  total:247.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_expiry:❌  test_overwrite:❌  test_versions:❌  test_contracts:❌
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=347, output_tokens=7548, load_s=0.034920373, prompt_eval_s=0.704916, eval_s=246.023336, provider_total_s=247.461047587
- code: 0/4 groups passed · expiry: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct cache · overwrite: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct cache · versions: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct cache · contracts: ^^^^^^^^^^^^^^^^^^^^^^ AssertionError: suite rejected the correct cache

```python
# test_cache.py
import unittest
from cache import Cache


class TestCacheBasicOperations(unittest.TestCase):
    def test_initial_get_returns_none(self):
        c = Cache()
        self.assertIsNone(c.get("key", 0))

    def test_put_then_get(self):
        c = Cache()
        ver = c.put("key", "value", 10, None, 0)
        self.assertEqual(ver, 1)
        self.assertEqual(c.get("key", 0), (1, "value"))

    def test_overwrite_with_correct_expected(self):
        c = Cache()
        c.put("key", "v1", 10, None, 0)
        ver = c.put("key", "v2", 10, 1, 1)
        self.assertEqual(ver, 2)
        self.assertEqual(c.get("key", 1), (2, "v2"))

    def test_version_advances_by_one(self):
        c = Cache()
        v1 = c.put("key", "a", 100, None, 0)
        v2 = c.put("key", "b", 100, v1, 1)
        v3 = c.put("key", "c", 100, v2, 2)
        self.assertEqual((v1, v2, v3), (1, 2, 3))
        self.assertEqual(c.get("key", 2), (3, "c"))

    def test_failed_write_returns_none_and_preserves_state(self):
        c = Cache()
        c.put("key", "v1", 10, None, 0)
        result = c.put("key", "v2", 10, 999, 1)
        self.assertIsNone(result)
        self.assertEqual(c.get("key", 1), (1, "v1"))

    def test_expected_none_with_live_entry_fails(self):
        c = Cache()
        c.put("key", "v1", 10, None, 0)
        result = c.put("key", "v2", 10, None, 1)
        self.assertIsNone(result)
        self.assertEqual(c.get("key", 1), (1, "v1"))

    def test_independent_instances(self):
        c1 = Cache()
        c2 = Cache()
        c1.put("key", "v1", 10, None, 0)
        self.assertIsNone(c2.get("key", 0))
        self.assertEqual(c1.get("key", 0), (1, "v1"))

    def test_different_keys_independent(self):
        c = Cache()
        c.put("a", 1, 10, None, 0)
        c.put("b", 2, 10, None, 0)
        c.put("a", 3, 10, 1, 1)
        self.assertEqual(c.get("a", 1), (2, 3))
        self.assertEqual(c.get("b", 1), (1, 2))


class TestCacheExpiry(unittest.TestCase):
    def test_present_before_expiry_tick(self):
        c = Cache()
        c.put("key", "v", 5, None, 0)
        self.assertEqual(c.get("key", 4), (1, "v"))

    def test_absent_at_expiry_tick(self):
        c = Cache()
        c.put("key", "v", 5, None, 0)
        self.assertIsNone(c.get("key", 5))

    def test_absent_after_expiry_tick(self):
        c = Cache()
        c.put("key", "v", 5, None, 0)
        self.assertIsNone(c.get("key", 6))

    def test_ttl_one_present_only_at_put_tick(self):
        c = Cache()
        c.put("key", "v", 1, None, 0)
        self.assertEqual(c.get("key", 0), (1, "v"))
        self.assertIsNone(c.get("key", 1))

    def test_read_does_not_extend_expiry(self):
        c = Cache()
        c.put("key", "v", 5, None, 0)
        c.get("key", 2)
        c.get("key", 3)
        self.assertEqual(c.get("key", 4), (1, "v"))
        self.assertIsNone(c.get("key", 5))

    def test_overwrite_resets_expiry(self):
        c = Cache()
        c.put("key", "v1", 20, None, 0)
        c.put("key", "v2", 3, 1, 5)
        self.assertEqual(c.get("key", 7), (2, "v2"))
        self.assertIsNone(c.get("key", 8))

    def test_version_continues_across_expiry(self):
        c = Cache()
        c.put("key", "v1", 2, None, 0)
        self.assertIsNone(c.get("key", 2))
        ver = c.put("key", "v2", 5, None, 2)
        self.assertEqual(ver, 2)
        self.assertEqual(c.get("key", 2), (2, "v2"))
        self.assertIsNone(c.get("key", 7))
        ver = c.put("key", "v3", 5, None, 7)
        self.assertEqual(ver, 3)
        self.assertEqual(c.get("key", 7), (3, "v3"))

    def test_conditional_write_with_stale_version_after_expiry_fails(self):
        c = Cache()
        c.put("key", "v1", 2, None, 0)
        self.assertIsNone(c.get("key", 2))
        result = c.put("key", "v2", 5, 1, 2)
        self.assertIsNone(result)
        ver = c.put("key", "v3", 5, None, 2)
        self.assertEqual(ver, 2)

    def test_expiry_tick_with_nonzero_start(self):
        c = Cache()
        c.put("key", "v", 3, None, 10)
        self.assertEqual(c.get("key", 12), (1, "v"))
        self.assertIsNone(c.get("key", 13))


class TestCacheFalsyValues(unittest.TestCase):
    def test_none_value_stored(self):
        c = Cache()
        ver = c.put("key", None, 10, None, 0)
        self.assertEqual(ver, 1)
        result = c.get("key", 0)
        self.assertIsNotNone(result)
        self.assertEqual(result, (1, None))

    def test_zero_value_stored(self):
        c = Cache()
        c.put("key", 0, 10, None, 0)
        self.assertEqual(c.get("key", 0), (1, 0))

    def test_empty_string_value_stored(self):
        c = Cache()
        c.put("key", "", 10, None, 0)
        self.assertEqual(c.get("key", 0), (1, ""))

    def test_empty_list_value_stored(self):
        c = Cache()
        c.put("key", [], 10, None, 0)
        self.assertEqual(c.get("key", 0), (1, []))

    def test_empty_dict_value_stored(self):
        c = Cache()
        c.put("key", {}, 10, None, 0)
        self.assertEqual(c.get("key", 0), (1, {}))

    def test_false_value_stored(self):
        c = Cache()
        c.put("key", False, 10, None, 0)
        self.assertEqual(c.get("key", 0), (1, False))

    def test_overwrite_with_none_value(self):
        c = Cache()
        c.put("key", "v1", 10, None, 0)
        ver = c.put("key", None, 10, 1, 1)
        self.assertEqual(ver, 2)
        self.assertEqual(c.get("key", 1), (2, None))


class TestCacheTtlValidation(unittest.TestCase):
    def test_ttl_zero_raises_value_error(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("key", "v", 0, None, 0)
        self.assertIsNone(c.get("key", 0))

    def test_ttl_negative_raises_value_error(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("key", "v", -5, None, 0)
        self.assertIsNone(c.get("key", 0))

    def test_ttl_bool_true_raises_value_error(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("key", "v", True, None, 0)
        self.assertIsNone(c.get("key", 0))

    def test_ttl_bool_false_raises_value_error(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("key", "v", False, None, 0)
        self.assertIsNone(c.get("key", 0))

    def test_ttl_float_raises_value_error(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("key", "v", 5.0, None, 0)
        self.assertIsNone(c.get("key", 0))

    def test_ttl_string_raises_value_error(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("key", "v", "10", None, 0)
        self.assertIsNone(c.get("key", 0))

    def test_ttl_none_raises_value_error(self):
        c = Cache()
        with self.assertRaises(ValueError):
            c.put("key", "v", None, None, 0)
        self.assertIsNone(c.get("key", 0))

    def test_invalid_ttl_does_not_mutate_existing_state(self):
        c = Cache()
        c.put("key", "v1", 10, None, 0)
        with self.assertRaises(ValueError):
            c.put("key", "v2", -1, 1, 1)
        self.assertEqual(c.get("key", 1), (1, "v1"))
        self.assertIsNone(c.get("key", 10))
        self.assertEqual(c.get("key", 9), (1, "v1"))

    def test_ttl_one_is_valid(self):
        c = Cache()
        ver = c.put("key", "v", 1, None, 0)
        self.assertEqual(ver, 1)
        self.assertEqual(c.get("key", 0), (1, "v"))
        self.assertIsNone(c.get("key", 1))


class TestCacheConditionalWrites(unittest.TestCase):
    def test_expected_matches_live_version(self):
        c = Cache()
        c.put("key", "v1", 100, None, 0)
        ver = c.put("key", "v2", 100, 1, 1)
        self.assertEqual(ver, 2)
        ver = c.put("key", "v3", 100, 2, 2)
        self.assertEqual(ver, 3)

    def test_expected_mismatch_returns_none(self):
        c = Cache()
        c.put("key", "v1", 100, None, 0)
        c.put("key", "v2", 100, 1, 1)
        result = c.put("key", "v3", 100, 1, 2)
        self.assertIsNone(result)
        self.assertEqual(c.get("key", 2), (2, "v2"))

    def test_expected_none_after_expiry_succeeds(self):
        c = Cache()
        c.put("key", "v1", 3, None, 0)
        self.assertIsNone(c.get("key", 3))
        ver = c.put("key", "v2", 5, None, 3)
        self.assertEqual(ver, 2)
        self.assertEqual(c.get("key", 3), (2, "v2"))

    def test_expected_version_after_expiry_fails(self):
        c = Cache()
        c.put("key", "v1", 3, None, 0)
        self.assertIsNone(c.get("key", 3))
        result = c.put("key", "v2", 5, 1, 3)
        self.assertIsNone(result)

    def test_failed_conditional_write_preserves_expiry(self):
        c = Cache()
        c.put("key", "v1", 5, None, 0)
        result = c.put("key", "v2", 100, 42, 1)
        self.assertIsNone(result)
        self.assertEqual(c.get("key", 4), (1, "v1"))
        self.assertIsNone(c.get("key", 5))


class TestCacheInteractions(unittest.TestCase):
    def test_multiple_keys_with_staggered_expiry(self):
        c = Cache()
        c.put("a", 1, 5, None, 0)
        c.put("b", 2, 3, None, 0)
        self.assertEqual(c.get("a", 2), (1, 1))
        self.assertEqual(c.get("b", 2), (1, 2))
        self.assertIsNone(c.get("b", 3))
        self.assertEqual(c.get("a", 3), (1, 1))
        self.assertIsNone(c.get("a", 5))

    def test_overwrite_does_not_affect_other_keys(self):
        c = Cache()
        c.put("a", 1, 10, None, 0)
        c.put("b", 2, 10, None, 0)
        c.put("a", 99, 10, 1, 1)
        self.assertEqual(c.get("a", 1), (2, 99))
        self.assertEqual(c.get("b", 1), (1, 2))

    def test_rapid_put_get_alternation(self):
        c = Cache()
        c.put("k", "v0", 100, None, 0)
        self.assertEqual(c.get("k", 0), (1, "v0"))
        c.put("k", "v1", 100, 1, 1)
        self.assertEqual(c.get("k", 1), (2, "v1"))
        c.put("k", "v2", 100, 2, 2)
        self.assertEqual(c.get("k", 2), (3, "v2"))

    def test_get_between_expired_and_new_put(self):
        c = Cache()
        c.put("key", "old", 2, None, 0)
        self.assertIsNone(c.get("key", 2))
        ver = c.put("key", "new", 10, None, 2)
        self.assertEqual(ver, 2)
        self.assertEqual(c.get("key", 2), (2, "new"))
        self.assertEqual(c.get("key", 5), (2, "new"))
        self.assertIsNone(c.get("key", 12))


if __name__ == "__main__":
    unittest.main()
```

---

## code-wire-resync#3 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:198.7s  total:224.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_fragmentation:✅  test_corruption-and-recovery:❌  test_noisy-stream:✅  test_bounded-recovery:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=356, output_tokens=5903, load_s=0.0329794, prompt_eval_s=0.705885, eval_s=222.98362, provider_total_s=224.121750459
- code: 3/4 groups passed · corruption-and-recovery: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: b'}'

```python
# wire.py
"""Continuous byte-stream decoder for noisy-sensor frames delimited by 0x7E."""

from __future__ import annotations

_MAX_UNESCAPED = 4099  # 2 (length) + 4096 (payload) + 1 (checksum)


class Decoder:
    """Incremental decoder that accepts arbitrary byte splits and returns
    completed, validated payloads in order."""

    def __init__(self) -> None:
        self._waiting_first = True   # discard until first 0x7E
        self._escaped = False       # saw 0x7D, awaiting continuation
        self._invalid = False       # candidate already known bad
        self._buf: bytearray = bytearray()

    # ------------------------------------------------------------------
    def feed(self, chunk: bytes) -> list[bytes]:
        results: list[bytes] = []
        for byte in chunk:
            if self._waiting_first:
                if byte == 0x7E:
                    self._waiting_first = False
            elif self._invalid:
                # Still in "between-delimiters" mode but already bad;
                # just wait for the next 0x7E to recover.
                if byte == 0x7E:
                    self._invalid = False
                    self._buf = bytearray()
                    self._escaped = False
            elif self._escaped:
                self._escaped = False
                if byte == 0x7E:
                    # Delimiter ALWAYS takes priority → dangling 7D
                    self._invalid = True
                    self._buf = bytearray()
                elif byte == 0x5D:
                    self._buf.append(0x7D)
                    if len(self._buf) > _MAX_UNESCAPED:
                        self._invalid = True
                elif byte == 0x5E:
                    self._buf.append(0x7E)
                    if len(self._buf) > _MAX_UNESCAPED:
                        self._invalid = True
                else:
                    # Any other continuation is an invalid escape
                    self._invalid = True
            else:
                if byte == 0x7E:
                    # Closing delimiter (also opens next candidate)
                    if self._buf:
                        payload = self._process()
                        if payload is not None:
                            results.append(payload)
                    self._buf = bytearray()
                elif byte == 0x7D:
                    self._escaped = True
                else:
                    self._buf.append(byte)
                    if len(self._buf) > _MAX_UNESCAPED:
                        self._invalid = True
        return results

    # ------------------------------------------------------------------
    def _process(self) -> bytes | None:
        buf = self._buf
        n = len(buf)
        if n < 3:
            return None
        length = buf[0] | (buf[1] << 8)
        if length > 4096:
            return None
        if n != length + 3:
            return None
        if sum(buf) % 256 != 0:
            return None
        return bytes(buf[2 : 2 + length])
```

---

## code-reversible-circuit#3 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:284.8s  total:302.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  test_local-conflicts:✅  test_undo-and-branch:✅  test_graph-oracle:✅  test_large-branches:❌
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=306, output_tokens=7874, load_s=0.03142607, prompt_eval_s=0.779215, eval_s=300.943605, provider_total_s=302.261824538
- code: 3/4 groups passed · large-branches: timeout after 8s

```python
# circuit.py


class Circuit:
    def __init__(self, n: int):
        self.n = n
        self.parent = list(range(n))
        self.potential = [0] * n
        self.size = [1] * n
        self.bad_count = [0] * n
        self.log = []

    def _find(self, x: int):
        root = x
        xor_val = 0
        while self.parent[root] != root:
            xor_val ^= self.potential[root]
            root = self.parent[root]
        return root, xor_val

    def push(self, a: int, b: int, bit: int) -> None:
        ra, pa = self._find(a)
        rb, pb = self._find(b)

        if ra == rb:
            implied = pa ^ pb
            is_bad = (implied != bit)
            if is_bad:
                self.bad_count[ra] += 1
            self.log.append(('internal', ra, is_bad))
        else:
            if self.size[ra] > self.size[rb]:
                ra, rb = rb, ra
                pa, pb = pb, pa
            self.log.append(('union', rb, ra, self.size[ra], self.bad_count[ra], self.bad_count[rb]))
            self.parent[rb] = ra
            self.potential[rb] = pa ^ pb ^ bit
            self.size[ra] += self.size[rb]
            self.bad_count[ra] += self.bad_count[rb]

    def pop(self) -> None:
        if not self.log:
            raise IndexError("No wires to remove")
        entry = self.log.pop()
        if entry[0] == 'internal':
            _, ra, is_bad = entry
            if is_bad:
                self.bad_count[ra] -= 1
        else:
            _, rb, ra, old_size_ra, old_bad_ra, _ = entry
            self.parent[rb] = rb
            self.potential[rb] = 0
            self.size[ra] = old_size_ra
            self.bad_count[ra] = old_bad_ra

    def relation(self, a: int, b: int):
        ra, pa = self._find(a)
        rb, pb = self._find(b)
        if ra != rb:
            return None
        if self.bad_count[ra] > 0:
            return -1
        return pa ^ pb
```

## Blind review answer key

Review ID `60f4540fc3e48682`

| Case and repeat | Response | Model |
| --- | --- | --- |
| code-chip-maze | A | `qwen3.8:latest` |
| code-chip-maze | B | `nemotron-3.5-bolt:latest` |
| code-chip-maze | C | `flint-1.1:latest` |
| code-build-schedule | A | `nemotron-3.5-bolt:latest` |
| code-build-schedule | B | `qwen3.8:latest` |
| code-build-schedule | C | `flint-1.1:latest` |
| code-stream-log | A | `flint-1.1:latest` |
| code-stream-log | B | `qwen3.8:latest` |
| code-stream-log | C | `nemotron-3.5-bolt:latest` |
| code-regression-tests | A | `flint-1.1:latest` |
| code-regression-tests | B | `qwen3.8:latest` |
| code-regression-tests | C | `nemotron-3.5-bolt:latest` |
| code-batch-fetch | A | `flint-1.1:latest` |
| code-batch-fetch | B | `nemotron-3.5-bolt:latest` |
| code-batch-fetch | C | `qwen3.8:latest` |
| code-profile-merge | A | `flint-1.1:latest` |
| code-profile-merge | B | `qwen3.8:latest` |
| code-profile-merge | C | `nemotron-3.5-bolt:latest` |
| code-reservation-ledger | A | `flint-1.1:latest` |
| code-reservation-ledger | B | `qwen3.8:latest` |
| code-reservation-ledger | C | `nemotron-3.5-bolt:latest` |
| code-priority-timeline | A | `qwen3.8:latest` |
| code-priority-timeline | B | `flint-1.1:latest` |
| code-priority-timeline | C | `nemotron-3.5-bolt:latest` |
| code-stock-import | A | `nemotron-3.5-bolt:latest` |
| code-stock-import | B | `flint-1.1:latest` |
| code-stock-import | C | `qwen3.8:latest` |
| code-cache-tests | A | `qwen3.8:latest` |
| code-cache-tests | B | `flint-1.1:latest` |
| code-cache-tests | C | `nemotron-3.5-bolt:latest` |
| code-wire-resync | A | `qwen3.8:latest` |
| code-wire-resync | B | `nemotron-3.5-bolt:latest` |
| code-wire-resync | C | `flint-1.1:latest` |
| code-reversible-circuit | A | `qwen3.8:latest` |
| code-reversible-circuit | B | `nemotron-3.5-bolt:latest` |
| code-reversible-circuit | C | `flint-1.1:latest` |
| code-chip-maze#2 | A | `qwen3.8:latest` |
| code-chip-maze#2 | B | `flint-1.1:latest` |
| code-chip-maze#2 | C | `nemotron-3.5-bolt:latest` |
| code-build-schedule#2 | A | `flint-1.1:latest` |
| code-build-schedule#2 | B | `qwen3.8:latest` |
| code-build-schedule#2 | C | `nemotron-3.5-bolt:latest` |
| code-stream-log#2 | A | `flint-1.1:latest` |
| code-stream-log#2 | B | `qwen3.8:latest` |
| code-stream-log#2 | C | `nemotron-3.5-bolt:latest` |
| code-regression-tests#2 | A | `flint-1.1:latest` |
| code-regression-tests#2 | B | `nemotron-3.5-bolt:latest` |
| code-regression-tests#2 | C | `qwen3.8:latest` |
| code-batch-fetch#2 | A | `flint-1.1:latest` |
| code-batch-fetch#2 | B | `qwen3.8:latest` |
| code-batch-fetch#2 | C | `nemotron-3.5-bolt:latest` |
| code-profile-merge#2 | A | `flint-1.1:latest` |
| code-profile-merge#2 | B | `nemotron-3.5-bolt:latest` |
| code-profile-merge#2 | C | `qwen3.8:latest` |
| code-reservation-ledger#2 | A | `nemotron-3.5-bolt:latest` |
| code-reservation-ledger#2 | B | `flint-1.1:latest` |
| code-reservation-ledger#2 | C | `qwen3.8:latest` |
| code-priority-timeline#2 | A | `nemotron-3.5-bolt:latest` |
| code-priority-timeline#2 | B | `flint-1.1:latest` |
| code-priority-timeline#2 | C | `qwen3.8:latest` |
| code-stock-import#2 | A | `flint-1.1:latest` |
| code-stock-import#2 | B | `nemotron-3.5-bolt:latest` |
| code-stock-import#2 | C | `qwen3.8:latest` |
| code-cache-tests#2 | A | `nemotron-3.5-bolt:latest` |
| code-cache-tests#2 | B | `qwen3.8:latest` |
| code-cache-tests#2 | C | `flint-1.1:latest` |
| code-wire-resync#2 | A | `nemotron-3.5-bolt:latest` |
| code-wire-resync#2 | B | `flint-1.1:latest` |
| code-wire-resync#2 | C | `qwen3.8:latest` |
| code-reversible-circuit#2 | A | `flint-1.1:latest` |
| code-reversible-circuit#2 | B | `qwen3.8:latest` |
| code-reversible-circuit#2 | C | `nemotron-3.5-bolt:latest` |
| code-chip-maze#3 | A | `qwen3.8:latest` |
| code-chip-maze#3 | B | `nemotron-3.5-bolt:latest` |
| code-chip-maze#3 | C | `flint-1.1:latest` |
| code-build-schedule#3 | A | `nemotron-3.5-bolt:latest` |
| code-build-schedule#3 | B | `flint-1.1:latest` |
| code-build-schedule#3 | C | `qwen3.8:latest` |
| code-stream-log#3 | A | `flint-1.1:latest` |
| code-stream-log#3 | B | `qwen3.8:latest` |
| code-stream-log#3 | C | `nemotron-3.5-bolt:latest` |
| code-regression-tests#3 | A | `qwen3.8:latest` |
| code-regression-tests#3 | B | `nemotron-3.5-bolt:latest` |
| code-regression-tests#3 | C | `flint-1.1:latest` |
| code-batch-fetch#3 | A | `qwen3.8:latest` |
| code-batch-fetch#3 | B | `nemotron-3.5-bolt:latest` |
| code-batch-fetch#3 | C | `flint-1.1:latest` |
| code-profile-merge#3 | A | `qwen3.8:latest` |
| code-profile-merge#3 | B | `nemotron-3.5-bolt:latest` |
| code-profile-merge#3 | C | `flint-1.1:latest` |
| code-reservation-ledger#3 | A | `qwen3.8:latest` |
| code-reservation-ledger#3 | B | `flint-1.1:latest` |
| code-reservation-ledger#3 | C | `nemotron-3.5-bolt:latest` |
| code-priority-timeline#3 | A | `qwen3.8:latest` |
| code-priority-timeline#3 | B | `nemotron-3.5-bolt:latest` |
| code-priority-timeline#3 | C | `flint-1.1:latest` |
| code-stock-import#3 | A | `qwen3.8:latest` |
| code-stock-import#3 | B | `flint-1.1:latest` |
| code-stock-import#3 | C | `nemotron-3.5-bolt:latest` |
| code-cache-tests#3 | A | `qwen3.8:latest` |
| code-cache-tests#3 | B | `flint-1.1:latest` |
| code-cache-tests#3 | C | `nemotron-3.5-bolt:latest` |
| code-wire-resync#3 | A | `qwen3.8:latest` |
| code-wire-resync#3 | B | `nemotron-3.5-bolt:latest` |
| code-wire-resync#3 | C | `flint-1.1:latest` |
| code-reversible-circuit#3 | A | `nemotron-3.5-bolt:latest` |
| code-reversible-circuit#3 | B | `flint-1.1:latest` |
| code-reversible-circuit#3 | C | `qwen3.8:latest` |
