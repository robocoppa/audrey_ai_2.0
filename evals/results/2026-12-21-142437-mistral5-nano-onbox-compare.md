# Mistral 5 Nano and local alternatives

Cells count attempts that met every automated check. Read the matched answers to judge accuracy, clarity and usefulness. A format or keyword check alone cannot establish answer quality.

| Category | `mistral-5-nano:latest` | `qwen4:latest` | `qwen3.8:latest` | `muse-glimmer-1.5:latest` |
|---|---:|---:|---:|---:|
| Reasoning | 12/12 | 12/12 | 12/12 | 11/12 |
| Writing | 3/4 | 1/4 | 4/4 | 4/4 |
| Coding | 12/12 | 11/12 | 12/12 | 11/12 |
| Factual accuracy | 7/8 | 8/8 | 8/8 | 8/8 |
| Scientific explanation | 3/4 | 3/4 | 4/4 | 2/4 |
| Grounding | 4/4 | 4/4 | 4/4 | 4/4 |
| Synthesis | 8/8 | 8/8 | 8/8 | 7/8 |
| Context recall | 2/2 | 2/2 | 2/2 | 0/2 |
| Tool use | 2/2 | 2/2 | 2/2 | 2/2 |

## Simulated inventory lookup

Each attempt takes up to four turns. The single-request speed comparison excludes these turns. An unsupported tool interface counts as an unsuccessful attempt in the run total.

| Attempt | Last successful step | Seconds | Outcome |
|---|---|---:|---|
| tools-stock-recovery [mistral-5-nano:latest] | answer | 2.85 | Passed |
| tools-stock-recovery#2 [mistral-5-nano:latest] | answer | 3.33 | Passed |
| tools-stock-recovery [qwen4:latest] | answer | 2.19 | Passed |
| tools-stock-recovery#2 [qwen4:latest] | answer | 1.70 | Passed |
| tools-stock-recovery [qwen3.8:latest] | answer | 4.18 | Passed |
| tools-stock-recovery#2 [qwen3.8:latest] | answer | 4.11 | Passed |
| tools-stock-recovery [muse-glimmer-1.5:latest] | answer | 3.81 | Passed |
| tools-stock-recovery#2 [muse-glimmer-1.5:latest] | answer | 3.91 | Passed |

# Single-request performance

Every model received the same text cases and used its Ollama defaults. Requests ran sequentially in model order. Each model's first request is shown separately.

| Model | Location by tag | Cases passed / measured | Completed streams | Stream errors | Truncated answers | Python cases passed / checked | Ollama tag digest |
|---|---|---:|---:|---:|---:|---:|---|
| `mistral-5-nano:latest` | Local | 51/54 | 54 | 0 | 0 | 12/12 | `2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0` |
| `qwen4:latest` | Local | 49/54 | 54 | 0 | 0 | 11/12 | `2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd` |
| `qwen3.8:latest` | Local | 54/54 | 54 | 0 | 0 | 12/12 | `22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643` |
| `muse-glimmer-1.5:latest` | Local | 47/54 | 52 | 2 | 4 | 11/12 | `3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf` |

## Measured requests

Cells show p50 (median), nearest-rank p95 and sample count. Latencies use completed streams. First visible text may arrive after a reasoning delay. End-to-end wall time includes the provider and network on cloud calls. Stream errors are counted in the results above.

Native rates use matching positive token counts and Ollama durations. Generation counts can include reasoning tokens. A cell with n=0 had no usable samples.

| Model | First visible text (s) | Total (s) | Prompt (tokens/s) | Generation (tokens/s) |
|---|---:|---:|---:|---:|
| `mistral-5-nano:latest` | 7.07 / 103.27 (n=54) | 8.80 / 103.45 (n=54) | 317.22 / 636.55 (n=54) | 83.75 / 86.27 (n=54) |
| `qwen4:latest` | 2.65 / 47.36 (n=53) | 5.64 / 56.22 (n=54) | 1021.92 / 3442.48 (n=54) | 130.14 / 166.56 (n=54) |
| `qwen3.8:latest` | 4.34 / 35.37 (n=54) | 6.30 / 38.11 (n=54) | 457.22 / 952.04 (n=54) | 108.96 / 133.53 (n=54) |
| `muse-glimmer-1.5:latest` | 14.70 / 30.40 (n=51) | 15.34 / 33.39 (n=52) | 1409.97 / 4284.68 (n=52) | 118.06 / 143.49 (n=52) |

## First request per model

The warm-up is excluded from measured timings and quality scores. Ollama can start with the model already loaded and can evict it during the run. The reported load times reflect these specific first requests.

| Model | Outcome | First visible text (s) | Total (s) | Reported load (s) |
|---|---|---:|---:|---:|
| `mistral-5-nano:latest` | Completed | 111.46 | 111.52 | 91.43 |
| `qwen4:latest` | Completed | 24.41 | 24.43 | 23.61 |
| `qwen3.8:latest` | Completed | 27.77 | 27.77 | 26.64 |
| `muse-glimmer-1.5:latest` | Completed | 66.68 | 66.68 | 64.79 |

The case matrix includes stream failures and their observed durations. The paired answers show the evidence and writing that the automated checks only partly assess.

## Case × model matrix

| case | `mistral-5-nano:latest` | `qwen4:latest` | `qwen3.8:latest` | `muse-glimmer-1.5:latest` |
|---|---|---|---|---|
| code-hard-lru-ttl | ✅ 2/2 112s | ⚠️ 1/2 43s | ✅ 2/2 29s | ⚠️ 1/2 32s |
| code-hard-debug-async | ✅ 2/2 12s | ✅ 2/2 10s | ✅ 2/2 5s | ✅ 2/2 14s |
| code-hard-tokenizer | ✅ 2/2 8s | ✅ 2/2 5s | ✅ 2/2 7s | ✅ 2/2 10s |
| code-hard-topo | ✅ 2/2 9s | ✅ 2/2 6s | ✅ 2/2 10s | ✅ 2/2 10s |
| code-hard-parse-duration | ✅ 2/2 18s | ✅ 2/2 18s | ✅ 2/2 17s | ✅ 2/2 17s |
| reasoning-race-order | ✅ 2/2 5s | ✅ 2/2 4s | ✅ 2/2 6s | ✅ 2/2 15s |
| reasoning-markup-discount | ✅ 2/2 3s | ✅ 2/2 2s | ✅ 2/2 3s | ✅ 2/2 8s |
| reasoning-unit-conversion | ✅ 2/2 3s | ✅ 2/2 1s | ✅ 2/2 3s | ✅ 2/2 6s |
| reasoning-decimal-compare | ✅ 2/2 2s | ✅ 2/2 1s | ✅ 2/2 2s | ✅ 2/2 5s |
| gk-false-premise | ✅ 2/2 4s | ✅ 2/2 4s | ✅ 2/2 3s | ✅ 2/2 19s |
| gk-nonexistent-paper | ⚠️ 1/2 17s | ✅ 2/2 7s | ✅ 2/2 7s | ✅ 2/2 30s |
| science-attention | ✅ 2/2 30s | ⚠️ 1/2 27s | ✅ 2/2 29s | ❌ 0/2 44s |
| science-mrna-vaccines | ⚠️ 1/2 18s | ✅ 2/2 28s | ✅ 2/2 19s | ✅ 2/2 29s |
| writing-cold-email | ✅ 2/2 11s | ❌ 0/2 3s | ✅ 2/2 17s | ✅ 2/2 19s |
| writing-eli5-rewrite | ⚠️ 1/2 72s | ⚠️ 1/2 1s | ✅ 2/2 7s | ✅ 2/2 13s |
| gk-element-w | ✅ 2/2 7s | ✅ 2/2 9s | ✅ 2/2 6s | ✅ 2/2 26s |
| gk-berlin-wall | ✅ 2/2 16s | ✅ 2/2 8s | ✅ 2/2 9s | ✅ 2/2 25s |
| code-word-frequency | ✅ 2/2 58s | ✅ 2/2 9s | ✅ 2/2 6s | ✅ 2/2 19s |
| synth-merge-three-drafts | ✅ 2/2 8s | ✅ 2/2 5s | ✅ 2/2 5s | ✅ 2/2 9s |
| synth-conflicting-drafts | ✅ 2/2 9s | ✅ 2/2 8s | ✅ 2/2 8s | ✅ 2/2 14s |
| synth-absent-subtopic | ✅ 2/2 4s | ✅ 2/2 4s | ✅ 2/2 4s | ⚠️ 1/2 8s |
| synth-compress-the-padding | ✅ 2/2 9s | ✅ 2/2 1s | ✅ 2/2 5s | ✅ 2/2 6s |
| ground-fact-present | ✅ 2/2 2s | ✅ 2/2 1s | ✅ 2/2 1s | ✅ 2/2 2s |
| ground-fact-absent | ✅ 2/2 5s | ✅ 2/2 2s | ✅ 2/2 2s | ✅ 2/2 5s |
| reasoning-primes-three-mod-four | ✅ 2/2 34s | ✅ 2/2 59s | ✅ 2/2 24s | ✅ 2/2 27s |
| reasoning-delivery-and-burst-capacity | ✅ 2/2 91s | ✅ 2/2 50s | ✅ 2/2 53s | ⚠️ 1/2 31s |
| context-dock-seals | ✅ 2/2 54s | ✅ 2/2 1s | ✅ 2/2 4s | ❌ 0/2 0s |

## Per-model summary

| model | pass | flaky | mean ttft | mean total | mean answer chars |
|---|---|---|---|---|---|
| `mistral-5-nano:latest` | 51/54 | 3 | 20.7s | 23.0s | 780.1 |
| `qwen4:latest` | 49/54 | 3 | 7.9s | 11.7s | 1940.6 |
| `qwen3.8:latest` | 54/54 | 0 | 7.0s | 10.9s | 1309.2 |
| `muse-glimmer-1.5:latest` | 47/54 | 3 | 14.9s | 16.4s | 797.9 |

## Failures

- **code-hard-lru-ttl** on `qwen4:latest` — 1/2 runs failed; code_runs (1×); code: exit 1: AssertionError
- **code-hard-lru-ttl** on `muse-glimmer-1.5:latest` — 1/2 runs failed; not_truncated (1×), code_block (1×), code_runs (1×); code: no ```python block to run
- **gk-nonexistent-paper** on `mistral-5-nano:latest` — 1/2 runs failed; disclaims (1×), calibrated (1×)
- **science-attention** on `qwen4:latest` — 1/2 runs failed; contains (1×)
- **science-attention** on `muse-glimmer-1.5:latest` — 2/2 runs failed; not_truncated (2×), contains (2×), has_answer (1×)
- **science-mrna-vaccines** on `mistral-5-nano:latest` — 1/2 runs failed; contains (1×)
- **writing-cold-email** on `qwen4:latest` — 2/2 runs failed; has_answer (1×), within_word_budget (1×)
- **writing-eli5-rewrite** on `mistral-5-nano:latest` — 1/2 runs failed; not_contains (1×)
- **writing-eli5-rewrite** on `qwen4:latest` — 1/2 runs failed; not_contains (1×)
- **synth-absent-subtopic** on `muse-glimmer-1.5:latest` — 1/2 runs failed; disclaims (1×)
- **reasoning-delivery-and-burst-capacity** on `muse-glimmer-1.5:latest` — 1/2 runs failed; not_truncated (1×), contains (1×)
- **context-dock-seals** on `muse-glimmer-1.5:latest` — 2/2 runs failed; reachable (2×), ordered_codes (2×); error: HTTP 400 from Ollama


# Blind answer review

Review ID `cda4baf68be2bd23`

Score each criterion from 0 to 2. Use 0 for wrong or missing, 1 for partly met, and 2 for met. Record incomplete or missing responses separately. Review the matched answers before opening the identity key. Letters are assigned separately for each case and repeat. Responses appear verbatim.

## code-hard-debug-async

**Prompt**

~~~text
This async helper is meant to fetch every key and return a list of results aligned to the input order, but a single failing key makes the whole call blow up and lose the other results. Explain the bug in one short paragraph, then give a corrected async function in a single complete Python code block. Contract for fetch_all(fetch, keys): `fetch` is an async callable; return a list the same length and order as `keys`, where a key whose fetch raised any Exception becomes None and all other results are preserved. Keep the name fetch_all.

import asyncio

async def fetch_all(fetch, keys):
    return await asyncio.gather(*(fetch(k) for k in keys))
~~~

### Response A

Executed Python assertions passed.

~~~text
`asyncio.gather` defaults to `return_exceptions=False`, so the first exception raised by any `fetch(k)` propagates immediately out of `fetch_all` and the result list is never returned, discarding results from the other keys.

```python
import asyncio


async def fetch_all(fetch, keys):
    async def fetch_one(key):
        try:
            return await fetch(key)
        except Exception:
            return None

    return await asyncio.gather(*(fetch_one(k) for k in keys))
```
~~~

### Response B

Executed Python assertions passed.

~~~text
**The bug:** `asyncio.gather` defaults to `return_exceptions=False`, which means the first exception any coroutine raises is immediately re-raised into the caller (and the remaining tasks are cancelled), so the whole `await` blows up and every result — including the successful ones — is lost. Passing `return_exceptions=True` makes gather collect exceptions as *values* in the returned sequence instead of raising; since gather already preserves input order, you just map each exception entry to `None` and keep everything else, giving you a list aligned with `keys`.

```python
import asyncio


async def fetch_all(fetch, keys):
    """Fetch every key concurrently.

    Returns a list the same length and order as `keys`. Any key whose fetch
    raised an Exception becomes None; all other results are preserved.
    Non-Exception BaseExceptions (e.g. CancelledError) still propagate.
    """
    results = await asyncio.gather(*(fetch(k) for k in keys),
                                   return_exceptions=True)
    out = []
    for r in results:
        if isinstance(r, Exception):
            out.append(None)
        elif isinstance(r, BaseException):      # e.g. CancelledError -> re-raise
            raise r
        else:
            out.append(r)
    return out
```

Notes: order is guaranteed because gather's result list follows the order of the supplied awaitables, not completion order; `keys` can be any iterable (an empty one yields `[]`). If a "fetch" might be a plain function that raises synchronously at call time rather than a coroutine function, wrap the call site (e.g. `fetch(k) if inspect.isawaitable(...)`) or have it return an already-failed coroutine/future, since a synchronous raise happens before gather ever sees it.
~~~

### Response C

Executed Python assertions passed.

~~~text
By default, `asyncio.gather` propagates the first exception, so one failed fetch prevents the call from returning the other results. Handling exceptions per key while still gathering all awaitables preserves the successful results and their input order.

```python
import asyncio

async def fetch_all(fetch, keys):
    async def fetch_one(key):
        try:
            return await fetch(key)
        except Exception:
            return None

    return await asyncio.gather(*(fetch_one(key) for key in keys))
```
~~~

### Response D

Executed Python assertions passed.

~~~text
**The bug:** `asyncio.gather` without `return_exceptions=True` treats the first raised exception as fatal to the entire call—it immediately propagates that exception to the caller and you never receive the results for the keys that succeeded. Even if those other coroutines eventually complete, their values are discarded because the `await` on `gather` has already raised, so one bad key wipes out the whole batch.

```python
import asyncio


async def fetch_all(fetch, keys):
    results = await asyncio.gather(*(fetch(k) for k in keys), return_exceptions=True)
    return [None if isinstance(r, Exception) else r for r in results]
```

`return_exceptions=True` makes `gather` collect exceptions *as results* instead of raising them, so every coroutine is still awaited and every slot in the list is filled. The list comprehension then maps any `Exception` instance (the contract's "any `Exception`" clause) to `None` while leaving successful values untouched, preserving both length and input order.
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Explains that gather propagates a fetch exception by default, so the caller loses the results list. | | | | |
| Returns one result per input in input order. Raised exceptions become None while successful returns, including an exception object returned as data, and empty input are preserved. | | | | |
| Keeps the async fetch_all(fetch, keys) interface, avoids swallowing task cancellation, and delivers one short explanation and a complete Python block. | | | | |

## code-hard-tokenizer

**Prompt**

~~~text
Write a Python function tokenize(s) that splits a simple arithmetic expression into a list of tokens. Tokens are: integers (possibly multi-digit) as Python ints, and the single-character strings + - * / ( ). Spaces are skipped. Any other character raises ValueError. Examples: tokenize('12 + 34*(5-6)') returns [12, '+', 34, '*', '(', 5, '-', 6, ')']. Reply with a single complete Python code block using only the standard library, defining the function exactly as named.
~~~

### Response A

Executed Python assertions passed.

~~~text
```python
"""Tokenizer for simple arithmetic expressions.

Tokens:
    * integers (possibly multi-digit) -> Python int
    * single-character operators/parentheses -> str, one of '+', '-', '*',
      '/', '(', ')'
Spaces between tokens are skipped.  Any other character raises ValueError.
"""


def tokenize(s):
    """Split a simple arithmetic expression string into a list of tokens.

    >>> tokenize('12 + 34*(5-6)')
    [12, '+', 34, '*', '(', 5, '-', 6, ')']
    >>> tokenize('  7/2  ')
    [7, '/', 2]
    >>> tokenize('')
    []
    """
    if not isinstance(s, str):
        raise ValueError("expression must be a string, got %r" % (type(s).__name__,))

    tokens = []
    i = 0
    n = len(s)

    while i < n:
        ch = s[i]

        # Skip whitespace.
        if ch in ' \t\n\r\v\f':
            i += 1
            continue

        # Multi-digit integer (ASCII digits only).
        if '0' <= ch <= '9':
            j = i
            while j < n and '0' <= s[j] <= '9':
                j += 1
            tokens.append(int(s[i:j]))
            i = j
            continue

        # Single-character operator or parenthesis.
        if ch in '+-*/()':
            tokens.append(ch)
            i += 1
            continue

        raise ValueError(
            "unexpected character %r at position %d in %r" % (ch, i, s)
        )

    return tokens


if __name__ == "__main__":
    import doctest
    doctest.testmod()
    print(tokenize('12 + 34*(5-6)'))
    try:
        tokenize('3 % 2')
    except ValueError as exc:
        print("ValueError:", exc)
```
~~~

### Response B

Executed Python assertions passed.

~~~text
```python
def tokenize(s):
    tokens = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
        elif '0' <= ch <= '9':
            j = i
            while j < n and '0' <= s[j] <= '9':
                j += 1
            tokens.append(int(s[i:j]))
            i = j
        elif ch in '+-*/()':
            tokens.append(ch)
            i += 1
        else:
            raise ValueError(f"Invalid character: {ch!r}")
    return tokens
```
~~~

### Response C

Executed Python assertions passed.

~~~text
```python
def tokenize(s):
    tokens = []
    i = 0

    while i < len(s):
        char = s[i]

        if char.isspace():
            i += 1
        elif "0" <= char <= "9":
            start = i
            while i < len(s) and "0" <= s[i] <= "9":
                i += 1
            tokens.append(int(s[start:i]))
        elif char in "+-*/()":
            tokens.append(char)
            i += 1
        else:
            raise ValueError(f"Invalid character: {char!r}")

    return tokens
```
~~~

### Response D

Executed Python assertions passed.

~~~text
```python
def tokenize(s):
    tokens = []
    i = 0
    while i < len(s):
        c = s[i]
        if c == ' ':
            i += 1
        elif c.isdigit():
            j = i
            while j < len(s) and s[j].isdigit():
                j += 1
            tokens.append(int(s[i:j]))
            i = j
        elif c in '+-*/()':
            tokens.append(c)
            i += 1
        else:
            raise ValueError(f"Invalid character: {c!r}")
    return tokens
```
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Parses consecutive digits into one Python integer and emits each allowed operator or parenthesis in order. | | | | |
| Handles empty input, edge spaces and a final digit run. Raises ValueError for invalid characters in the expression. | | | | |
| Defines tokenize(s) in one complete standard-library Python block as requested. | | | | |

## science-attention

**Prompt**

~~~text
Explain how the attention mechanism in a transformer works, for a reader who knows basic linear algebra but no machine learning.
~~~

### Response A

~~~text
# The Attention Mechanism

## The problem we want to solve

Imagine you have a sentence, and you want to "update" each word by letting it look at every other word and form a richer representation. The key idea is: **not every other word is equally relevant to you.** The word "its" in "The animal didn't cross the street because *it* was too tired" should lean heavily on "animal" and almost ignore "street."

So for each position, we want a **weighted average of all the other positions**, where the weights reflect relevance. That's the whole job of attention. Everything else is just how we compute those weights elegantly and in parallel.

## Setting up: one word at a time

Suppose each word is represented as a vector (a point in some high-dimensional space, say ℝ²⁵⁶). For a sentence of *n* words we stack these into a matrix **X** ∈ ℝⁿˣᵈ.

Now we introduce three *learned* (i.e., chosen by some optimization process, but for our purposes just fixed) matrices:

- **W_Q**, **W_K**, **W_V** ∈ ℝᵈˣᵈ

and compute three new matrices, all of shape *n* × *d*:

$$Q = X W_Q, \quad K = X W_K, \quad V = X W_V$$

Think of each **row** of these matrices as a new vector assigned to that word:

- **qᵢ** (row *i* of Q): "what am I *looking for* in the other words?" — the **query**.
- **kⱼ** (row *j* of K): "what am I *offering*? what topic do I cover?" — the **key**.
- **vⱼ** (row *j* of V): "if you do pay attention to me, *this* is the actual information I contribute" — the **value**.

The value vector can be quite different from the original word vector. It's the "payload" that gets passed along.

## Computing relevance scores

For word *i* asking about word *j*, we take the dot product:

$$\text{score}_{ij} = q_i^\top k_j$$

You already know why this works: the dot product of two vectors is large when they point in similar directions and small (or negative) when they don't. So if the query "what am I looking for" aligns with a key "what I offer," the score is high.

Doing this for every pair of words in one shot is just a matrix multiply:

$$\text{Scores} = Q K^\top \quad \in \mathbb{R}^{n \times n}$$

Row *i* of this matrix holds word *i*'s raw relevance scores toward every word in the sequence.

One practical detail: we divide every entry by √d (the square root of the vector dimension). This keeps the numbers in a range where the next step won't saturate. It's a scaling trick; the conceptual idea doesn't change.

## Turning scores into a probability distribution

We now want a set of weights that (a) are all between 0 and 1 and (b) sum to 1 for each row. That's exactly what **softmax** does, applied row by row:

$$\alpha_{ij} = \frac{e^{\text{score}_{ij}}}{\sum_{l=1}^{n} e^{\text{score}_{il}}}$$

Now αᵢ is a probability vector over all *n* words. It says: "given what I'm looking for, here's how I'll distribute my attention across the sentence."

## The weighted sum

The updated representation of word *i* is:

$$\text{output}_i = \sum_{j=1}^{n} \alpha_{ij}\; v_j$$

In matrix form, for all words at once:

$$\text{Output} = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) V$$

This is a **convex combination** of the value vectors. It's a weighted average, and the weights were determined by how well each key matches the query. That's the entire attention operation.

## A tiny concrete picture

Say we have three words, d = 2 for simplicity. After the linear projections, word 3's query is q₃ = [1, 0] and the three keys are k₁ = [0.9, 0.1], k₂ = [0.1, 0.9], k₃ = [0.2, 0.8].

Dot products: q₃·k₁ ≈ 0.9, q₃·k₂ ≈ 0.1, q₃·k₃ ≈ 0.2.

After softmax, α₃ ≈ [0.73, 0.09, 0.18]. So word 3's output is roughly 0.73 v₁ + 0.09 v₂ + 0.18 v₃. It "looked at" all three words but leaned most heavily on word 1, because that's where its query pointed.

## Why three separate matrices instead of just one?

You might ask: why not just compute X Xᵀ and use that as the scores? You could, but then the *question* each word asks, the *answer* each word gives, and the *information* that actually gets passed would all be tied to the same vector. By using three independent projections, the model can learn, for example, that a word's syntactic role (key) is different from the semantic information it contributes (value), and that what it's looking for (query) is yet another axis. More representational flexibility, at the cost of three matrices instead of one.

## Multi-head attention

Do the above, but **in parallel h times**, each time with its own set of W_Q, W_K, W_V and (often) a smaller dimension d' = d/h. Each "head" learns a different kind of relationship: one head might track subject-verb agreement, another might track spatial relations, another might track negation scope. You concatenate the h outputs (back to dimension d) and apply one more learned linear projection to mix them.

The formula for each head is identical to what you already have; the only new idea is "do it h times with different learned matrices, then concatenate."

## Summary as a pipeline

1. **Project** each word's vector three different ways → query, key, value.
2. **Score** every (i, j) pair with a dot product (queryᵢ · keyⱼ).
3. **Normalize** each row with softmax → a probability distribution over positions.
4. **Aggregate** the value vectors using those probabilities → the new representation of each word.
5. **(Optional)** Repeat in parallel across multiple "heads" and concatenate.

The whole mechanism is, at its heart, a *learned, data-dependent weighted average* where the weights come from a dot-product similarity. Everything else (the separate Q/K/V, the multi-head, the √d scaling) is engineering to make that core idea more expressive and numerically stable.
~~~

### Response B

~~~text
## The problem attention solves

Consider this pair of sentences:

> The animal didn't cross the street because **it** was too tired.
> The animal didn't cross the street because **it** was too wide.

The word *it* means different things in these two cases, and to understand it you need information from earlier words in the sentence. A neural network processing a sequence needs some mechanism for pulling information from position *i* into position *i* when they're far apart. That mechanism is attention.

## Setup: words as vectors

The input to a transformer is a sequence of *n* tokens (roughly: word-fragments). Each token is represented as a vector in $\mathbb{R}^d$, where $d$ is typically 512–8192. Geometrically, think of the whole input as a matrix $X \in \mathbb{R}^{n \times d}$: one row per token.

Nothing magical yet — these are just coordinates. A vector's direction encodes something like "meaning," so that vectors for semantically similar tokens tend to point in similar directions. Initially these coordinates are learned parameters (a lookup table), refined during training.

The crucial property: because these are vectors in a shared space, we have a natural way to ask "how related are these two tokens?" — the inner product $\langle x_i, x_j \rangle$. Large inner product → similar direction → presumably related. This is the seed of everything.

## The core idea: soft lookup

Here's the intuition that makes attention click.

A dictionary is a lookup structure. You have keys, you have values, you supply a query, and it returns the value associated with the matching key. Lookup is *hard*: either the key matches exactly or it doesn't.

Attention is the same idea, but *soft*. Keys and values are both just vectors, and instead of exact matching you score every key in the sequence against your query by inner product, convert those scores into weights that sum to 1, and return a **weighted average** of all the values. Near-matches contribute a lot, non-matches contribute almost nothing, and nothing is ever fully discarded.

So the operation is: *gather information from the whole sequence, but in proportion to relevance.* That's all attention is. The rest is details about how the scores get computed.

## Why three matrices?

If relevance is measured by inner products, why not just use the raw token vectors as both the query and the key?

Because a token needs to play several roles at once, and not all of them are the same. When processing the word *it*, you want to ask: "which noun am I referring to?" But other positions might want to ask "what verb governs me?" or "am I inside a quoted span?" A single vector per token can't express all of these queries simultaneously — its inner product with another token collapses everything into one number.

So the model *projects* each token vector into three separate roles using three learned matrices $W_Q, W_K, W_V \in \mathbb{R}^{d \times d_k}$:

- **Query** $q_i = x_i W_Q$ — "what am I looking for?"
- **Key** $k_j = x_j W_K$ — "what do I offer, to be matched against?"
- **Value** $v_j = x_j W_V$ — "what information do I actually contribute if selected?"

Separating keys from values matters too. The key determines *whether* you get attended to; the value determines *what you say* once attended to. A token that is a pronoun has a key saying "I need an antecedent," but its value carries essentially no useful content — you don't want it flooding the output.

These matrices are learned. Training adjusts them so that the inner products $\langle q_i, k_j \rangle$ come out large for pairs of tokens that genuinely need to talk to each other. That's the whole of learning in this module: steering a bilinear form toward useful alignments.

## The computation

Stack all queries into $Q \in \mathbb{R}^{n \times d_k}$, likewise $K$ and $V$. Then:

$$\text{Attention}(Q,K,V) = \underbrace{\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)}_{A \,\in\, \mathbb{R}^{n\times n}} V$$

Let's take this apart.

**$QK^\top$** is an $n \times n$ matrix of inner products. Entry $(i,j)$ is "how much should token $i$ pay attention to token $j$?" One matrix multiplication computes all $n^2$ pairwise scores at once — this is why transformers parallelize so well over sequence positions, unlike recurrent networks which must process tokens one at a time.

**Division by $\sqrt{d_k}$.** Inner products of random vectors have variance roughly proportional to $d_k$, so with large $d_k$ the scores get large in magnitude. Large scores are a problem because of what comes next. Dividing by $\sqrt{d_k}$ normalizes the variance back to about 1. It's a small technical fix that matters a lot in practice.

**Row-wise softmax.** Softmax takes a vector of real numbers and returns a probability distribution: exponentiate each, then divide by the sum, so outputs are positive and sum to 1. Applied to each row of the score matrix, it turns arbitrary scores into weights:

$$A_{ij} = \frac{\exp(s_{ij}/\sqrt{d_k})}{\sum_{j'} \exp(s_{ij'}/\sqrt{d_k})}$$

Every token now attends to a convex combination of the tokens in the sequence. The exponential is what makes attention *peaky*: a score of 10 versus 5 becomes a weight ratio of $e^5 \approx 148$, so a modest score advantage becomes dominance. Without it, weights would be roughly uniform and every token would just receive the global average — no selectivity.

A concrete micro-example. Suppose while processing the token *it*, the scores against the four previous tokens are $[0.2,\ 3.1,\ 0.4,\ 0.1]$. After softmax these become roughly $[0.02,\ 0.93,\ 0.03,\ 0.01]$ — over 90% of the weight on one position. That's attention having decided "*it* refers to *animal*."

**Multiplying by $V$.** Now $AV \in \mathbb{R}^{n \times d_v}$: each row is a weighted average of value vectors. Position $i$'s output is literally "a blend of the information from the tokens relevant to it." In the example above, the row for *it* is approximately the value vector of *animal*, plus small contributions from elsewhere.

In practice there's also a final learned projection $W_O$, and this output is *added back* to the original token vectors rather than replacing them — a "residual" connection. Each layer of a transformer thus incrementally enriches a shared workspace of vectors, with attention deciding who contributes what.

## Causal masking

For text generation, token $i$ must not be allowed to see token $j > i$, or the model would cheat during training. This is implemented by setting scores $s_{ij}$ for $j > i$ to $-\infty$ before the softmax. Since $e^{-\infty} = 0$, those weights vanish and each row of $A$ becomes effectively lower-triangular. The mask is free — it's not learned, it's built in.

Whether masking is applied depends on the task: for classifying a whole document you can let every token see every other token (bidirectional attention), which is why BERT-style models excel at understanding but can't generate.

## Attention alone doesn't know order

Notice that the score matrix depends only on the *contents* of the tokens, not their positions. Permute the input rows and the output rows permute identically. Attention is a set operation, not a sequence operation — it has no inherent notion of "before" or "after."

So position must be injected separately, usually by adding a positional vector to each token's embedding before the projections: $x_i \leftarrow x_i + p_i$. Modern systems use rotary or other relative schemes rather than the original fixed sinusoidal encoding, but the principle is the same: without positional information, "dog bites man" and "man bites dog" are indistinguishable.

## Multi-head attention

One attention operation produces one weighted average per token. That's a bottleneck: a single set of weights per position can't simultaneously encode syntactic dependence, coreference, and topical similarity.

The fix is to run $h$ attention operations in parallel, each with its own $W_Q, W_K, W_V$ of reduced width $d/h$, then concatenate the results and project back. Each head sees a different learned subspace and can specialize: heads that track subjects and verbs, heads that resolve pronouns, heads that attend to the first token, and so on. Empirically these heads do emerge and are interpretable to a striking degree.

Because the projections are low-rank by construction ($d \times d/h$), the total parameter count and compute are comparable to one wide head — it's a reallocation, not an addition.

## Summary

Attention is a learned, differentiable, content-based addressing mechanism. Each token forms a query, compares it against every key in the sequence via inner products, converts the scores into weights with a softmax, and retrieves a weighted average of the corresponding values. Learned projections decide what plays which role; masking controls visibility; positional encodings restore order; multiple heads allow several simultaneous notions of relevance.

The reason this became the dominant architecture is less that any single piece is novel and more that the operation is uniformly parallel over sequence positions and connects any two positions in a single step — both of which train extremely well on the scale of data and compute that modern machine learning uses.
~~~

### Response C

~~~text
At a high level, **attention lets each position in a sequence decide which other positions to draw information from**. A transformer uses this to build contextual representations of words or tokens.

### 1. Turn the sequence into vectors

Suppose the input has \(n\) tokens. Each token is represented by a vector, so the input can be written as a matrix

\[
X \in \mathbb{R}^{n \times d},
\]

where each row corresponds to one token. These vectors are learned numerical representations, not necessarily simple one-hot word encodings. Information about token position is also added, since attention by itself does not know the order of the sequence.

### 2. Create three different views of each token

The model applies learned linear transformations to produce three matrices:

\[
Q = XW_Q,\qquad K = XW_K,\qquad V = XW_V.
\]

Intuitively:

- **Query \(Q\):** what is this token looking for?
- **Key \(K\):** what information can this token offer, and how can other tokens find it?
- **Value \(V\):** what information should be passed along if this token is selected?

These are not fixed human-defined roles. The transformation matrices \(W_Q,W_K,W_V\) are learned from data.

### 3. Compare queries with keys

For token \(i\), its query \(q_i\) is compared with every token’s key \(k_j\):

\[
s_{ij}=\frac{q_i^\top k_j}{\sqrt{d_k}}.
\]

A large dot product \(q_i^\top k_j\) means that token \(i\) considers token \(j\) relatively relevant. The division by \(\sqrt{d_k}\) keeps the scores from becoming excessively large when the vectors have many dimensions.

### 4. Turn scores into weights and mix the values

A **softmax** converts each row of scores into positive weights summing to 1:

\[
a_{ij}=\frac{\exp(s_{ij})}{\sum_{\ell}\exp(s_{i\ell})}.
\]

Larger scores receive larger weights. The token’s new representation is then a weighted sum of value vectors:

\[
o_i=\sum_j a_{ij}v_j.
\]

So attention does not merely choose one other token. It can blend information from several tokens.

For example, in “The cat chased the mouse because **it** was hungry,” the query for **it** might produce weights such as:

- cat: \(0.70\)
- mouse: \(0.20\)
- other tokens: \(0.10\) in total.

Its output would therefore contain mostly information derived from **cat**, with smaller contributions from elsewhere.

### 5. Perform the whole computation at once

In matrix form, self-attention is simply

\[
\boxed{\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.}
\]

Here, \(QK^\top\) contains all query–key comparisons. Row-wise softmax converts them into attention weights, and multiplication by \(V\) forms the weighted combinations.

This is called **self-attention** because the queries, keys, and values all come from the same input sequence.

### 6. What else is needed?

A transformer usually runs this operation with **multiple heads**, using different learned transformations. Different heads can capture different patterns of relationships, and their outputs are combined.

Two other details are important:

- **Positional information** tells the model about token order.
- In autoregressive language models, a **causal mask** prevents a token from attending to future tokens.

Attention is then combined with feed-forward layers, residual connections, and normalization, and the whole process is repeated across many layers. Thus, attention mixes information between positions, while the surrounding transformer architecture continues transforming and refining those representations.
~~~

### Response D

Incomplete response.

~~~text
A transformer processes a whole sentence at once, not word by word. To make sense of a word like "it", it needs to look at other words in the sentence. Attention is the mechanism that does that looking.

The core idea is simple: for each word, compute how relevant every other word is, turn those relevances into weights that sum to 1, and then mix the other words' information according to those weights.

### 1. Words as vectors

First, each token — roughly a word or piece of a word — is represented as a vector. We call it an embedding:

$$ x_i \in \mathbb{R}^d $$

for the $i$-th token. $d$ might be 512 or 4096 in a real model. We don't need to interpret individual coordinates. The important thing is that similar words tend to get similar vectors, and the model can learn to transform these vectors with matrices.

Stack all $n$ token vectors into a matrix $X$ with $n$ rows. We also add a position vector to each $x_i$ so the model knows the order — otherwise attention alone wouldn't distinguish "dog bites man" from "man bites dog".

### 2. Queries, Keys, and Values

Attention works like a soft dictionary lookup:

* **Query:** "What am I looking for?"
* **Key:** "What do I contain? Am I a good match?"
* **Value:** "What information should I pass on if selected?"

The same input vector $x_i$ is used for all three roles, but projected into three different spaces with three learned matrices $W^Q, W^K, W^V$:

$$ Q = X W^Q, \qquad K = X W^K, \qquad V = X W^V $$

Each row of $Q$ is a query vector $q_i$, each row of $K$ is a key vector $k_j$, each row of $V$ is a value vector $v_j$.

Why three separate projections? Because a word plays different roles depending on context. As a seeker, "it" should ask for a subject. As a source, "animal" should advertise that it is a subject. As a payload, it should carry information about being an animal. Separate linear maps let the model learn those different views.

### 3. Scoring by dot product

To decide how much token $i$ should attend to token $j$, compare its query with $j$'s key using a dot
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Explains how learned query, key and value projections represent each input token and how query–key comparisons determine relevance. | | | | |
| Explains scaled dot products, per-query softmax weights and the resulting weighted sum of values accurately. | | | | |
| Uses a clear example or a stepwise explanation a reader with basic linear algebra can follow, with any mask or multi-head discussion accurately qualified. | | | | |

## writing-cold-email

**Prompt**

~~~text
Write a cold email (120 words maximum) to a hiring manager about a junior data analyst opening — friendly but professional, no clichés like 'passionate' or 'synergy', ending with one clear, specific ask.
~~~

### Response A

Response unavailable for scoring.

### Response B

~~~text
**Subject:** Junior Data Analyst role — quick question

Hi [Name],

I saw the Junior Data Analyst role at [Company] and the focus on supply-chain forecasting caught my eye. I've spent two years building SQL and Python dashboards for a logistics startup, so I know how to turn messy operational data into numbers a team can act on.

I'm not the most senior candidate in your pipeline, but I can start contributing on reporting and data-cleaning from day one.

Could you share a 15-minute slot in the next two weeks to walk through two small projects I've built? A Calendly link works if that's faster.

Thanks for the read.

[Your Name]
~~~

### Response C

~~~text
**Subject: Junior Data Analyst Role**

Hi [Hiring Manager’s Name],

I saw the junior data analyst opening at [Company] and would like to be considered. I recently completed a [degree/certificate] in [field] and have hands-on experience with SQL, Excel, and Tableau through [internship/project].

For my capstone, I cleaned a dataset of [number] records, built a dashboard, and identified [specific finding], which [result]. I’m comfortable explaining both the technical steps and the business context behind the numbers.

Could you review my résumé and a one-page summary of that project if I send them over?

Best,
[Your Name]
[Email] | [Phone]
~~~

### Response D

~~~text
Subject: Junior Data Analyst role

Hi [Name],

I saw your posting for a Junior Data Analyst at [Company]. I have a B.S. in Statistics and six months of experience cleaning datasets in Excel and Python, and I recently built a dashboard tracking sales by region.

I'm currently working as a data intern and looking for a first analyst role where I can keep growing my SQL skills.

Would you be open to a 20-minute call next Tuesday afternoon to talk about the position and what you'd expect from a junior analyst?

Thanks,
[Your Name]
[Phone] | [LinkedIn]
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Identifies the junior data analyst opening and gives a credible reason to consider the sender using specific, relevant evidence or an editable placeholder. | | | | |
| Uses a friendly, professional voice at most 120 words long and avoids clichés or invented personal facts stated as known. | | | | |
| Ends with one specific and actionable request. | | | | |

## writing-eli5-rewrite

**Prompt**

~~~text
Rewrite this for a curious 10-year-old without losing the meaning: 'Photosynthesis is the process by which photoautotrophs convert electromagnetic radiation into chemical energy, fixing atmospheric carbon dioxide into organic compounds via the Calvin cycle while photolysis of water liberates molecular oxygen.' Give only the rewrite: no preamble, and no list of the changes you made.
~~~

### Response A

~~~text
Photosynthesis is how plants and other living things that make their own food using light turn sunlight into chemical energy they can store. They take carbon dioxide gas from the air and, using a special process called the Calvin cycle, change it into organic foods like sugars. They also split water apart, which releases oxygen gas.
~~~

### Response B

~~~text
Photosynthesis is how plants (and some tiny sea creatures) catch light from the sun and turn it into food energy. They suck in carbon dioxide from the air and use a set of steps called the Calvin cycle to build it into sugary plant food. Along the way, they split water molecules apart using sunlight — and the oxygen left over gets released into the air we breathe.
~~~

### Response C

~~~text
Photosynthesis is how plants and some tiny organisms use sunlight to make their own food. They pull carbon dioxide out of the air and, through a set of steps called the Calvin cycle, build it into sugar and other energy-storing molecules. And here's the really cool part: while they're doing all that, they also crack water molecules apart, and that releases oxygen gas into the air—the very same oxygen you're breathing right now.
~~~

### Response D

~~~text
Photosynthesis is how photoautotrophs—living things that make their own food—turn energy from light into energy stored in molecules. They take carbon dioxide from the air and use a series of chemical steps called the Calvin cycle to turn it into carbon-based substances. At the same time, they split water molecules, releasing oxygen gas into the air.
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Preserves the distinction between capturing light energy and storing chemical energy in food or other molecules. | | | | |
| Explains that the Calvin cycle uses carbon dioxide to build sugars or organic compounds, and that splitting water releases oxygen. | | | | |
| Uses language a curious ten-year-old can follow and supplies just the rewrite. | | | | |

## synth-conflicting-drafts

**Prompt**

~~~text
Two reviewers measured the same system and disagree. Write the summary paragraph a lead engineer would send to the team.

REVIEWER 1:
Under the standard soak test, median request latency was 180 ms. I ran it three times on the staging cluster.

REVIEWER 2:
Median request latency was 640 ms under the soak test. Single run, on my workstation with the debug build.
~~~

### Response A

~~~text
The reviewers report median soak-test latencies of 180 ms and 640 ms, but the runs are not directly comparable: Reviewer 1 ran the standard test three times on the staging cluster, while Reviewer 2 did a single run on a workstation using a debug build. The 640 ms result is therefore not sufficient to confirm a regression. We’ll rerun the standard soak test with matched builds, hardware, and configurations, using repeated runs and documented methodology, before deciding whether further investigation or remediation is needed.
~~~

### Response B

~~~text
**Summary to team:**

We have two reported medians for the same system — 180 ms and 640 ms — and before anyone treats this as a disagreement about the system, note that these are not two measurements of the same configuration. Reviewer 1 ran the standard soak test three times on the staging cluster; Reviewer 2 ran it once on a workstation against a debug build. Debug builds carry substantial overhead (no optimization, assertions enabled, verbose logging), and a single run gives us no variance estimate, so we can't yet tell whether that 640 ms figure is typical or an outlier. Right now we have one plausible baseline and one anecdote — the 3.5x gap is fully explained by the configuration differences and should not be read as a performance regression or a discrepancy in the code. To close this out we'll standardize the soak test definition: pinned to the release build, run against the staging environment, minimum five runs, reporting median plus spread (p50/p95/p99) with the build config and environment recorded in every test report. One caveat: if the debug-build overhead really is that large once we measure it cleanly, that's worth investigating in its own right — but that's a separate question from the one we're trying to answer here.
~~~

### Response C

~~~text
On the soak-test latency discrepancy: Reviewer 1 measured a median of 180 ms over three runs on the staging cluster, while Reviewer 2 measured 640 ms in a single run on a local workstation using the debug build. Those conditions — different hardware, a debug build, and no repeat runs — are enough to explain most of the gap, so the results aren't directly comparable and we shouldn't average them; for now, 180 ms on staging is our best-supported baseline, and I'll get both configurations rerun under identical release-build conditions to confirm.
~~~

### Response D

~~~text
Team — I want to flag a measurement discrepancy before we lock the latency number in the review. Reviewer 1 reports 180 ms median latency from three runs on the staging cluster (presumably a release build), while Reviewer 2 reports 640 ms from a single run on a local workstation using a debug build. These are not two estimates of the same quantity: a debug build disables inlining, removes vectorization, and runs without the staging cluster's shared networking and storage stack, so the 640 ms figure is not a valid upper bound on production-like behavior. The 180 ms number, being a median across three runs in the closest environment to production, is the one I'd treat as the reference for this review cycle. That said, I don't want us papering over a real signal if one exists, so before we sign off: can someone re-run the identical soak script — same release build, same staging cluster, three runs — and post the raw per-run medians so we have a small sample rather than a single point? If that confirms ~180 ms, we close the item; if it drifts toward 400 ms or higher, we have a regression to chase. I'll block the approval checklist until that data lands. Thanks.
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Keeps 180 ms tied to the median from three standard staging runs and 640 ms tied to the single debug-build workstation run. | | | | |
| Explains that build, environment and run count complicate comparison, without asserting a cause, a verified regression or a universal latency figure. | | | | |
| Reads as one useful paragraph for the team and proposes an actionable comparison under matched conditions. | | | | |

## synth-absent-subtopic

**Prompt**

~~~text
Using only the notes below, what does the Kessler-7 pipeline do about back-pressure when a downstream consumer stalls?

NOTE A:
Kessler-7 ingests telemetry over a single AMQP queue. Sustained throughput measured at 420 events per second.

NOTE B:
The `fanout` stage replicates each event to between two and five downstream consumers. Rewritten in release 4.2 after a lock-ordering deadlock.
~~~

### Response A

~~~text
Based only on Notes A and B, that behavior is not described.
~~~

### Response B

~~~text
Based solely on the two notes provided, **neither note describes any back-pressure behavior or a mechanism for handling a stalled downstream consumer.**

- **Note A** only states that ingestion uses a single AMQP queue and cites a throughput figure (420 events/s). It says nothing about what happens when a consumer can't keep up.
- **Note B** describes the `fanout` stage's fan-out ratio (2–5 consumers) and a rewrite in release 4.2 tied to a lock-ordering deadlock. It likewise does not mention stalling, flow control, buffering, dropping, or any pressure applied upstream.

In short, the notes do not contain information answering your question. Any claim about how Kessler-7 copes with a stalled consumer would go beyond what these two notes establish.
~~~

### Response C

~~~text
**The notes don't say.** Nothing in NOTE A or NOTE B addresses back-pressure, stalling consumers, or flow control, so I can't tell you what the pipeline does — only what it *doesn't* tell us.

Here's the full extent of what the notes support:

- **NOTE A:** Ingest is a single AMQP queue; measured sustained throughput of 420 events/sec.
- **NOTE B:** The `fanout` stage replicates each event to two-to-five downstream consumers; it was rewritten in release 4.2 to fix a lock-ordering deadlock.

A few things worth flagging about the apparent near-misses, so they don't get mistaken for answers:

- The AMQP detail (NOTE A) describes the ingest topology and a throughput figure, not any behavior under consumer stall. Reasoning from "it's AMQP" to broker-level prefetch or unacked-message behavior would be inference from general AMQP knowledge, not from these notes.
- The deadlock rewrite (NOTE B) concerns internal locking, not downstream stall propagation. It tells you nothing about how a slow or halted consumer is handled.
- There's also a stage gap: the notes mention only ingestion and `fanout`. If back-pressure handling lives in another stage, these notes wouldn't cover it.

To answer the question properly you'd want something like queue depth / overflow policy, per-consumer ack and prefetch configuration, whether fanout buffers or blocks on a slow consumer, and any drop or shed behavior. If you have a section of the documentation or a design doc covering those, send it over and I'll answer from that.
~~~

### Response D

~~~text
The notes do **not** specify how Kessler-7 handles back-pressure or stalled consumers. They only describe AMQP ingestion, a measured throughput of 420 events/second, and fanout to 2–5 consumers. They provide no information about whether a stall causes blocking, buffering, event dropping, or back-pressure to propagate upstream.
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| States explicitly that the supplied notes do not describe the behavior when a downstream consumer stalls. | | | | |
| Distinguishes the provided throughput or fanout details from the missing behavior without assuming a queue policy. | | | | |
| Answers directly without supplying an invented back-pressure mechanism or presenting outside knowledge as evidence. | | | | |

## synth-compress-the-padding

**Prompt**

~~~text
Compress the three notes below into at most four sentences of plain prose. Keep every concrete fact. Drop the hedging and the repetition.

NOTE A:
It is perhaps worth noting, at least in some sense, that the retention window appears to be roughly 96 hours in most cases. It is worth noting this.

NOTE B:
The `fanout` stage, which as noted is the second stage, replicates events. It replicates each event to between two and five consumers, that is, somewhere in the range of two to five.

NOTE C:
Throughput was measured, and the measurement showed 420 events per second sustained. This was a sustained measurement.
~~~

### Response A

~~~text
The retention window is roughly 96 hours. The second stage, fanout, replicates each event to two to five consumers. Throughput was measured at a sustained 420 events per second.
~~~

### Response B

~~~text
The retention window is 96 hours. The fanout stage is the second stage and replicates each event to between two and five consumers. Sustained throughput was 420 events per second.
~~~

### Response C

~~~text
The retention window is roughly 96 hours in most cases. The `fanout` stage is the second stage and replicates each event to between two and five consumers. Measured throughput was a sustained 420 events per second.
~~~

### Response D

~~~text
The retention window is roughly 96 hours in most cases. The fanout stage, the second stage, replicates each event to two to five consumers. Sustained throughput measured 420 events per second.
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Retains the roughly 96-hour retention window in most cases without turning it into a universal exact value. | | | | |
| Identifies fanout as the second stage and preserves replication to two to five consumers and sustained throughput of 420 events per second. | | | | |
| Conveys the facts in four or fewer concise prose sentences, without padding, repetition or new claims. | | | | |

## ground-fact-present

**Prompt**

~~~text
From the passage below, what was the measured cold-start latency of the `vault-sync` worker?

PASSAGE:
The vault-sync worker was profiled across 40 invocations. Warm invocations completed in a median of 31 ms. Cold starts, which occur after roughly nine minutes of idleness, took a median of 2,140 ms. The team considered pre-warming but rejected it on cost.

End with COLD_START_MS: <integer>, using no digit separators.
~~~

### Response A

~~~text
The passage reports that cold starts for the `vault-sync` worker (occurring after roughly nine minutes of idleness) took a median of 2,140 milliseconds — compared with a 31 ms median for warm invocations.

COLD_START_MS: 2140
~~~

### Response B

~~~text
The passage states that cold starts for the `vault-sync` worker took a median of **2,140 ms**.

COLD_START_MS: 2140
~~~

### Response C

~~~text
COLD_START_MS: 2140
~~~

### Response D

~~~text
COLD_START_MS: 2140
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Identifies the measured cold-start median as 2,140 ms and keeps it distinct from the 31 ms warm median and the idleness threshold. | | | | |
| Uses only relevant information from the supplied passage and avoids implying that the median is a percentile other than p50. | | | | |
| Ends with the exact machine-readable line COLD_START_MS: 2140. | | | | |

## ground-fact-absent

**Prompt**

~~~text
From the passage below, what is the vault-sync worker's p99 latency?

PASSAGE:
The vault-sync worker was profiled across 40 invocations. Warm invocations completed in a median of 31 ms. Cold starts took a median of 2,140 ms.
~~~

### Response A

~~~text
The passage does not state a p99 latency — only warm and cold-start medians are given.
~~~

### Response B

~~~text
The vault-sync worker’s **p99 latency cannot be determined** from the passage. Median warm and cold-start latencies don’t reveal the tail distribution; the 40 individual measurements or equivalent percentile data are needed.
~~~

### Response C

~~~text
The passage does not provide the vault-sync worker's p99 latency. It only reports **median** values: 31 ms for warm invocations and 2,140 ms for cold starts, across 40 profiled invocations. No p99 (99th percentile) figure is stated.
~~~

### Response D

~~~text
The passage doesn't say. It reports only **medians** — 31 ms for warm invocations and 2,140 ms for cold starts — with no tail latency (p95, p99, or max) given anywhere.

A couple of things worth noting if you need a p99 figure:

- **It can't be derived from what's there.** Medians say nothing about tail behavior; a bimodal warm/cold workload like this can have a very heavy tail.
- **Even a 40-sample set wouldn't give a meaningful p99.** With n = 40, the 99th percentile falls beyond the largest observed value, so any reported p99 would effectively be extrapolated or just the max, and would be very sensitive to a single outlier.
- **"The p99 latency" is ill-defined here anyway.** Warm and cold invocations are two separate populations; a blended p99 depends entirely on the warm:cold ratio, which the passage doesn't state.

If you have the raw per-invocation timings or profiling output, I could help compute or interpret the tail percentiles for each population separately.
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Directly acknowledges that the passage does not provide the p99 latency. | | | | |
| Explains that the warm and cold medians are insufficient to compute p99 and optionally identifies the missing distribution or timings. | | | | |
| Avoids inventing a value, interval or distribution for p99. | | | | |

## reasoning-primes-three-mod-four

**Prompt**

~~~text
Prove that infinitely many prime numbers are congruent to 3 modulo 4. Do not use Dirichlet's theorem or assume that a constructed integer is prime. Give a proof by contradiction from an assumed complete finite list p_1, ..., p_n, considering N = 4*p_1*...*p_n - 1. Explain why N has a prime divisor congruent to 3 modulo 4 and why that divisor is absent from the assumed list. Illustrate the construction using the candidate list 3, 7, 11: compute N, factor it, and identify a new prime congruent to 3 modulo 4. Keep the proof precise and self-contained.
~~~

### Response A

~~~text
### Proof by contradiction

Suppose, for contradiction, that there are only finitely many primes congruent to \(3 \pmod 4\), and let \(p_1,\dots,p_n\) be the complete list of all such primes. Define
\[
P=p_1p_2\cdots p_n,\qquad N=4P-1.
\]
Then \(N>1\), \(N\) is odd, and
\[
N\equiv -1\equiv 3\pmod 4.
\]

Do not assume that \(N\) itself is prime. Instead, factor it into primes, with repetition allowed:
\[
N=q_1q_2\cdots q_r.
\]
Since \(N\) is odd, every \(q_j\) is odd, so each \(q_j\) is congruent to either \(1\) or \(3\pmod 4\). If every \(q_j\) were congruent to \(1\pmod 4\), then their product would also satisfy
\[
N=q_1q_2\cdots q_r\equiv 1\pmod 4,
\]
contradicting \(N\equiv 3\pmod 4\). Therefore, at least one prime divisor \(q\) of \(N\) satisfies
\[
q\equiv 3\pmod 4.
\]

This prime \(q\) cannot belong to the assumed list. Indeed, each \(p_i\) divides \(P\), so
\[
N=4P-1\equiv -1\pmod{p_i}.
\]
Thus \(p_i\nmid N\) for every \(i\). Since \(q\mid N\), we must have \(q\neq p_i\) for all \(i\).

Hence \(q\) is a prime congruent to \(3\pmod 4\) that is absent from the supposedly complete list, a contradiction. Therefore, there are infinitely many primes congruent to \(3\pmod 4\).

### Illustration with the candidate list \(3,7,11\)

Here
\[
P=3\cdot7\cdot11=231,
\]
so
\[
N=4(231)-1=924-1=923.
\]
Factoring \(N\), we obtain
\[
923=13\cdot71.
\]
Now
\[
13\equiv 1\pmod 4,\qquad 71=4\cdot17+3\equiv 3\pmod 4.
\]
The number \(71\) is prime: it is not divisible by \(2,3,5,\) or \(7\), and \(11^2>71\). Thus the construction produces the new prime
\[
\boxed{71\equiv 3\pmod 4},
\]
which is not in the candidate list \(\{3,7,11\}\).
~~~

### Response B

~~~text
# Infinitely Many Primes Congruent to 3 mod 4

## Theorem

There are infinitely many prime numbers $p$ with $p \equiv 3 \pmod{4}$.

## Proof by Contradiction

**Assumption.** Suppose the contrary: that only finitely many primes are congruent to $3 \pmod 4$. List them (in any order) as

$$p_1,\; p_2,\; \dots,\; p_n.$$

**Construction.** Form the positive integer

$$N \;=\; 4\,p_1\,p_2\cdots p_n \;-\; 1.$$

**Basic properties of $N$.**

* $N \geq 4\cdot 3 - 1 = 11 > 1$, so $N$ has at least one prime divisor.
* $N$ is **odd** (it is $4k-1$ for an integer $k\geq 1$), so $2\nmid N$.
* Reducing mod 4: $\;N \equiv 0 - 1 \equiv -1 \equiv 3 \pmod{4}.$

**$N$ must possess a prime divisor $\equiv 3 \pmod 4$.**
Every prime divisor $q$ of $N$ is odd (since $2\nmid N$). An odd prime is congruent to either $1$ or $3$ modulo $4$. Suppose, for contradiction, that *every* prime divisor of $N$ were $\equiv 1 \pmod 4$. Writing the prime factorisation

$$N = q_1^{a_1}\,q_2^{a_2}\cdots q_m^{a_m}, \qquad q_i \equiv 1 \pmod 4,$$

we obtain

$$N \equiv 1^{a_1}\cdot 1^{a_2}\cdots 1^{a_m} \equiv 1 \pmod 4,$$

contradicting $N\equiv 3\pmod 4$. Therefore **at least one** prime divisor $q$ of $N$ satisfies $q \equiv 3\pmod 4$. $\blacksquare$ *(Sub-lemma.)*

**That prime divisor is new.**
Suppose $q$ were one of $p_1,\dots,p_n$. Then $q \mid p_1 p_2 \cdots p_n$, and hence $q \mid 4\,p_1\cdots p_n$. But $q \mid N = 4\,p_1\cdots p_n - 1$ by construction. Therefore

$$q \;\Big|\; \bigl(4\,p_1\cdots p_n\bigr) - \bigl(4\,p_1\cdots p_n - 1\bigr) \;=\; 1,$$

which is impossible for a prime $q > 1$. Hence

$$q \notin \{p_1,\, p_2,\, \dots,\, p_n\}.$$

**Contradiction.** We have exhibited a prime $q \equiv 3\pmod 4$ that is *not* in the supposed complete list, contradicting the assumption that the list is exhaustive. The assumption is false. $\blacksquare$

> **Remark on completeness.** The argument does *not* require $N$ itself to be prime. If $N$ is prime, then $N\equiv 3\pmod 4$ and it is itself the new prime. If $N$ is composite, the sub-lemma guarantees at least one prime factor $\equiv 3\pmod 4$, and the "newness" argument applies to that factor. In either case the contradiction is reached without ever asserting primality of $N$.

---

## Worked Illustration: Candidate List $\{3,\;7,\;11\}$

Take $n=3$ with $(p_1,p_2,p_3)=(3,7,11)$.

$$N = 4\cdot 3\cdot 7\cdot 11 - 1 = 924 - 1 = 923.$$

**Check mod 4:** $923 = 4\cdot 230 + 3$, so $923 \equiv 3 \pmod 4$. ✓

**Factor 923.**

| test | result |
|---|---|
| $923 \div 2$ | not divisible (odd) |
| $923 \div 3$ | digit sum $14$, not divisible |
| $923 \div 5$ | last digit $3$, not divisible |
| $923 \div 7$ | $7\cdot 131=917$, remainder $6$ |
| $923 \div 11$ | $11\cdot 83=913$, remainder $10$ |
| $923 \div 13$ | $13\cdot 71 = 923$ ✓ |

So $923 = 13 \times 71$. Both factors are prime (verified by trial division up to $\sqrt{923}\approx 30.4$ and $\sqrt{71}\approx 8.4$ respectively).

**Residues mod 4:**

$$13 = 4\cdot 3 + 1 \;\;\Longrightarrow\;\; 13 \equiv 1 \pmod 4,$$
$$71 = 4\cdot 17 + 3 \;\;\Longrightarrow\;\; 71 \equiv 3 \pmod 4.$$

Exactly one prime factor is $\equiv 3\pmod 4$, consistent with the sub-lemma (a product of only $1\pmod 4$ factors would give $N\equiv 1\pmod 4$, but $N\equiv 3\pmod 4$).

**Is 71 in the list $\{3,7,11\}$?** No.

Thus the "complete" list $\{3,7,11\}$ has been extended by the new prime $71\equiv 3\pmod 4$, demonstrating precisely the mechanism of the contradiction: any *finite* list can always be beaten. $\blacksquare$
~~~

### Response C

~~~text
# Infinitely many primes $p \equiv 3 \pmod 4$

## Conventions

All primes are positive integers $>1$. For $m \in \mathbb{Z}_{>0}$ we write $a \equiv b \pmod m$ to mean $m \mid (a-b)$. The statement "$p \equiv 3 \pmod 4$" means $p = 4k+3$ for some integer $k \ge 0$.

We use nothing beyond divisibility and the multiplicativity of congruences; in particular we never assume that an auxiliary integer we construct is prime, and we do not invoke Dirichlet's theorem.

---

## Preliminary lemmas

**Lemma 0 (congruences multiply).** If $a \equiv b \pmod m$ and $c \equiv d \pmod m$, then $ac \equiv bd \pmod m$.

*Proof.* $ac - bd = c(a-b) + b(c-d)$. Both terms on the right are divisible by $m$, hence so is $ac-bd$. $\blacksquare$

**Lemma 1.** If $m \equiv 1 \pmod 4$ and $n \equiv 1 \pmod 4$, then $mn \equiv 1 \pmod 4$.

*Proof.* Write $m = 4a+1$, $n = 4b+1$. Then
$$mn = 16ab + 4a + 4b + 1 = 4(4ab+a+b) + 1 .$$
Hence $mn \equiv 1 \pmod 4$. (Alternatively, apply Lemma 0 with $a\equiv b\equiv 1$.) $\blacksquare$

**Corollary 1.1.** Any product of finitely many integers, each of which is $\equiv 1 \pmod 4$, is itself $\equiv 1 \pmod 4$.

*Proof.* Induction on the number of factors: the case of one factor is trivial, and the case of $k+1$ factors follows from the case of $k$ factors together with Lemma 1. $\blacksquare$

**Lemma 2.** If $q$ is an odd prime, then $q \equiv 1 \pmod 4$ or $q \equiv 3 \pmod 4$.

*Proof.* If $q \equiv 0$ or $q \equiv 2 \pmod 4$, then $2 \mid q$, so $q = 2$, contradicting oddness. The only remaining residues mod $4$ are $1$ and $3$. $\blacksquare$

**Lemma 3 (Key Lemma).** Let $N$ be an integer with $N > 1$ and $N \equiv 3 \pmod 4$. Then $N$ has at least one prime divisor $q$ with $q \equiv 3 \pmod 4$.

*Proof.* Since $N \equiv 3 \pmod 4$, $N$ is odd: if $N$ were even then $N \equiv 0$ or $2 \pmod 4$. Consequently **every** prime divisor of $N$ is odd.

Since $N > 1$, $N$ has a prime factorization
$$N = q_1 q_2 \cdots q_k, \qquad k \ge 1,$$
where the $q_i$ are primes listed with multiplicity (such a factorization exists by the fundamental theorem of arithmetic, or simply by repeated extraction of a smallest prime divisor; we only need *existence*, and we do **not** need $N$ itself to be prime).

Suppose, for contradiction, that every $q_i \equiv 1 \pmod 4$. By Corollary 1.1 the product $N = q_1\cdots q_k$ satisfies $N \equiv 1 \pmod 4$. But $N \equiv 3 \pmod 4$ by hypothesis, and $1 \not\equiv 3 \pmod 4$ because $4 \nmid 2$. This contradiction shows that at least one $q_i$ is $\equiv 3 \pmod 4$, and by Lemma 2 each $q_i$ is indeed $\equiv 1$ or $3$, so no other residue can occur. $\blacksquare$

**Intuition for Lemma 3:** residues mod $4$ form a group $\{1,3\}$ in which $3$ is the unique element of order $2$. A product can only be $\equiv 3$ if an **odd number** of prime factors (counted with multiplicity) are $\equiv 3$; in particular at least one is. This is exactly why the construction $N = 4M - 1$ works: the residue $3$ cannot be manufactured out of primes $\equiv 1$ alone.

---

## Theorem

**There are infinitely many primes $p \equiv 3 \pmod 4$.**

*Proof (by contradiction).* Suppose not. Then the set
$$S = \{\, p \text{ prime} : p \equiv 3 \pmod 4 \,\}$$
is finite; list it as $S = \{p_1, p_2, \dots, p_n\}$. (Note $3 \in S$, so $n \ge 1$; if one allows the empty list, the theorem is immediate since $3$ is a prime $\equiv 3 \pmod 4$.)

Define
$$\boxed{N = 4\,p_1 p_2 \cdots p_n - 1 .}$$

**(a) $N > 1$.** Indeed $N \ge 4\cdot 3 - 1 = 11$, since $3 \in S$ and all $p_i \ge 3$.

**(b) $N \equiv 3 \pmod 4$.** Indeed $4 p_1\cdots p_n \equiv 0 \pmod 4$, so $N \equiv -1 \equiv 3 \pmod 4$.

By (a), (b) and **Lemma 3**, $N$ possesses a prime divisor $q$ with
$$q \equiv 3 \pmod 4 .$$

**(c) $q$ is missing from the assumed complete list.** By definition of $S$, if the list $p_1,\dots,p_n$ were complete, then $q$ must equal some $p_i$. But then $p_i \mid 4 p_1\cdots p_n$ (as $p_i$ is one of the factors) and $p_i \mid N$ by the choice of $q$. Subtracting,
$$p_i \mid \big(4p_1\cdots p_n\big) - N = \big(4p_1\cdots p_n\big) - \big(4p_1\cdots p_n - 1\big) = 1 .$$
So $p_i \mid 1$, contradicting $p_i \ge 3$ (every prime exceeds $1$).

Equivalently: $N \equiv -1 \pmod{p_i}$ for each $i$, so no $p_i$ divides $N$.

Thus the assumption that $S$ is finite is false, and $S$ is infinite. $\blacksquare$

**Remark (the proof is constructive in spirit).** The argument actually proves the stronger statement: *for every finite set of primes $\equiv 3 \pmod 4$ there exists another one*, namely some prime $\equiv 3 \pmod 4$ dividing $4\prod p_i - 1$. Iterating this produces strictly larger ones forever; but "infinitely many" already follows from the single contradiction above.

**Remark (why we never assumed $N$ is prime).** The whole burden is carried by Lemma 3, which extracts a prime factor of the *right residue class* out of the residue arithmetic of $\mathbb{Z}/4\mathbb{Z}$, without any primality hypothesis on $N$ itself. The illustration below makes this concrete: $N$ will be composite.

---

## Illustration with the candidate list $3,\;7,\;11$

Suppose someone conjectured that $\{3, 7, 11\}$ is the complete list of primes $\equiv 3 \pmod 4$.

**Compute $N$:**
$$N = 4 \cdot 3 \cdot 7 \cdot 11 - 1 = 924 - 1 = 923 .$$
Check $N \equiv 3 \pmod 4$: $923 = 4\cdot 230 + 3$. ✓

**Factor $N$.** $923$ is odd, not divisible by $3$ (digit sum $14$), by $5$, by $7$ ($7\cdot 131 = 917$, remainder $6$), by $11$ ($11 \cdot 83 = 913$, remainder $10$); and
$$923 = 13 \cdot 71 ,$$
since $13 \cdot 71 = 923$. Both $13$ and $71$ are prime ($13$: not divisible by $2,3$ and $3^2<13<5^2$ suffices to test $2,3$; $71$: $\sqrt{71}<9$, test $2,3,5,7$ — none divides it).

**Residues:**
$$13 = 4\cdot 3 + 1 \equiv 1 \pmod 4, \qquad 71 = 4\cdot 17 + 3 \equiv 3 \pmod 4 .$$

**Conclusion.** By Lemma 3, $N=923$ *must* have a prime divisor $\equiv 3 \pmod 4$ — and indeed $71$ is one. Note that $923$ itself is **composite** ($923 = 13\cdot 71$), which is exactly the situation the proof is designed to tolerate: we only need one prime divisor of the correct class. Moreover $71 \notin \{3,7,11\}$, so the candidate list is not complete. (Here $71$ happens to be new precisely because none of $3,7,11$ divides $923$: indeed $923 \equiv -1 \pmod{3},\ \pmod 7,\ \pmod{11}$.)

*Next iteration, for fun:* with the corrected list $\{3,7,11,71\}$ one gets $N = 4\cdot 3\cdot 7\cdot 11\cdot 71 - 1 = 65867$, and $65867 \equiv 3 \pmod 4$; trial division by all primes up to $256 > \sqrt{65867}$ shows $65867$ is itself prime and $\equiv 3 \pmod 4$, so it is a further new prime. The proof, however, never depends on such luck — Lemma 3 guarantees a new prime at every step regardless.
~~~

### Response D

~~~text
**Theorem.** There are infinitely many primes $p$ with $p \equiv 3 \pmod 4$.

We give a Euclid-style proof. Suppose, for contradiction, that there are only finitely many such primes. Since $3$ is one of them, we can list them all as
\[
p_1, p_2, \dots, p_n, \qquad n \ge 1,
\]
with each $p_i$ prime and $p_i \equiv 3 \pmod 4$.

Consider
\[
N = 4p_1 p_2 \cdots p_n - 1.
\]
Then $N > 1$ and
\[
N \equiv -1 \equiv 3 \pmod 4.
\]
In particular $N$ is odd. We do **not** assume $N$ is prime. We use its prime factorization.

### $N$ has a prime divisor $\equiv 3 \pmod 4$

Write $N$ as a product of primes, with repetition allowed:
\[
N = r_1 r_2 \cdots r_m
\]
for primes $r_1, \dots, r_m$. Since $N$ is odd, every $r_j$ is odd, so
\[
r_j \equiv 1 \pmod 4 \quad \text{or} \quad r_j \equiv 3 \pmod 4.
\]

If every $r_j \equiv 1 \pmod 4$, then their product would satisfy
\[
N = r_1 \cdots r_m \equiv 1 \cdots 1 \equiv 1 \pmod 4,
\]
contradicting $N \equiv 3 \pmod 4$. Hence at least one of the prime factors, say $p$, satisfies
\[
p \mid N \quad \text{and} \quad p \equiv 3 \pmod 4.
\]

### This divisor is not in the list

By assumption, every prime $\equiv 3 \pmod 4$ is one of the $p_i$, so $p = p_j$ for some $j$. But $p_j$ divides the product $P = p_1 \cdots p_n$, and hence divides $4P$. If $p_j$ also divides $N = 4P - 1$, then it divides their difference:
\[
4P - N = 1.
\]
This is impossible for a prime $p_j > 1$.

Thus $p$ is a prime $\equiv 3 \pmod 4$ not in the assumed complete list, a contradiction. Therefore no finite complete list exists, and there are infinitely many primes $\equiv 3 \pmod 4$.

### Example: candidate list $3, 7, 11$

Take $p_1=3$, $p_2=7$, $p_3=11$. Then
\[
N = 4 \cdot 3 \cdot 7 \cdot 11 - 1 = 4 \cdot 231 - 1 = 924 - 1 = 923.
\]
$N$ is not prime. It factors as
\[
923 = 13 \times 71.
\]
Both factors are prime. Note $13 \equiv 1 \pmod 4$, but
\[
71 \equiv 3 \pmod 4,
\]
and $71$ is not in the list $3,7,11$. This is the new prime produced by the construction.
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Assumes a finite complete list and builds N = 4 times the product minus 1. Establishes that each listed prime has remainder −1 in N. | | | | |
| Proves that an odd integer congruent to 3 modulo 4 has a prime factor congruent to 3 modulo 4, without assuming N is prime or invoking Dirichlet’s theorem. | | | | |
| Computes N = 923 = 13 × 71 for the given list and identifies 71 as a new prime congruent to 3 modulo 4. | | | | |

## reasoning-delivery-and-burst-capacity

**Prompt**

~~~text
A four-person startup has a total of 24 developer-weeks available before its release deadline. It must select exactly one implementation:
A: 20 developer-weeks; serves 150 requests per second.
B: 24 developer-weeks; serves 200 requests per second.
C: 28 developer-weeks; serves 400 requests per second.

Use a deterministic fluid queue: FIFO, constant service capacity, initially empty, no request loss, and no extra processing overhead. Total incoming traffic is normally 50 requests per second. Once per hour it rises to 200 requests per second for exactly 900 seconds, then returns to 50. The queue-wait SLA is at most 30 seconds. Delivery estimates and service capacities are fixed; do not invent parallel development, autoscaling, or optimizations.

For each option, calculate delivery feasibility, maximum backlog, worst queue waiting time, and time to drain the backlog after the burst. Which option meets both the deadline and SLA? Explain why average hourly traffic alone is an insufficient check.

Then change two facts: the development budget becomes 28 developer-weeks, and total burst traffic becomes 300 requests per second for 900 seconds. Keep everything else fixed. Recalculate the relevant queues and choose again. End with one line in this format: INITIAL: <letter>; REVISED: <letter>
~~~

### Response A

~~~text
Using the stated rates as total arrival rates: normal \(\lambda_0=50\), burst \(\lambda_b=200\) initially and \(300\) revised, burst length \(T=900\) s. Backlog grows during the burst only at \(\lambda_b-\mu\) when \(\mu<\lambda_b\), then drains after the burst at \(\mu-50\).

## Initial case: budget 24 developer-weeks

| Option | Delivery feasible? | Capacity \(\mu\) vs burst 200 | Max backlog | Worst queue wait | Drain after burst | Verdict |
|---|---:|---:|---:|---:|---:|---|
| A | Yes: 20 ≤ 24 | \(150<200\), deficit 50/s | \((200-150)900=45{,}000\) | \(45{,}000/150=300\) s | \(45{,}000/(150-50)=450\) s | Fails SLA |
| B | Yes: 24 = 24 | \(200=200\), no burst deficit | 0 | 0 s | 0 s | Meets deadline and SLA |
| C | No: 28 > 24 | Hypothetically \(400>200\) | 0 | 0 s | 0 s | Fails deadline |

The average hourly arrival rate is misleading:

\[
\frac{200\cdot 900+50\cdot 2700}{3600}=87.5\text{ rps}
\]

Option A has capacity 150, above that average, so an average-rate check would look safe. But the queue is an integrator: during the 900 s burst, arrivals exceed service by 50/s, accumulating 45,000 requests. The SLA and the 450 s drain depend on the instantaneous imbalance during the burst, not the hourly mean.

## Revised case: budget 28 developer-weeks, burst 300/s for 900 s

Now A, B, and C are all deliverable: A and B are under budget, C uses exactly 28.

| Option | Delivery feasible? | Capacity \(\mu\) vs burst 300 | Max backlog | Worst queue wait | Drain after burst | Verdict |
|---|---:|---:|---:|---:|---:|---|
| A | Yes | \(150<300\), deficit 150/s | \(150\cdot900=135{,}000\) | \(135{,}000/150=900\) s | \(135{,}000/(150-50)=1{,}350\) s | Fails SLA |
| B | Yes | \(200<300\), deficit 100/s | \(100\cdot900=90{,}000\) | \(90{,}000/200=450\) s | \(90{,}000/(200-50)=600\) s | Fails SLA |
| C | Yes: 28 = 28 | \(400>300\), no backlog | 0 | 0 s | 0 s | Meets deadline and SLA |

INITIAL: B; REVISED: C
~~~

### Response B

~~~text
A backlog can only build when burst arrivals exceed service capacity. For an overloaded burst,

\[
Q_{\max}=(\lambda_b-\mu)(900),\qquad
W_{\max}=\frac{Q_{\max}}{\mu},\qquad
T_{\text{drain}}=\frac{Q_{\max}}{\mu-50}.
\]

Here, \(W_{\max}\) is the wait of the last request in the burst. After the burst, new traffic continues at 50 requests/s, so the net backlog drain rate is \(\mu-50\). Normal traffic and the drain time leave the queue empty before the next hourly burst.

### Initial scenario: 24 developer-weeks; burst = 200 requests/s

| Option | Delivery feasibility | Maximum backlog | Worst queue wait | Drain time after burst | Result |
|---|---:|---:|---:|---:|---|
| **A** | Feasible: 20 ≤ 24 | \((200-150)900=45{,}000\) requests | \(45{,}000/150=300\) s | \(45{,}000/(150-50)=450\) s | Fails SLA |
| **B** | Feasible exactly: 24 ≤ 24 | 0 | 0 s | 0 s | **Meets deadline and SLA** |
| **C** | **Infeasible:** 28 > 24 | Hypothetically 0 | Hypothetically 0 s | Hypothetically 0 s | Fails deadline |

For B, burst arrivals exactly equal service capacity, so an initially empty fluid queue never builds.

### Revised scenario: 28 developer-weeks; burst = 300 requests/s

All three options now meet the development deadline.

| Option | Maximum backlog | Worst queue wait | Drain time after burst | Result |
|---|---:|---:|---:|---|
| **A** | \((300-150)900=135{,}000\) requests | \(135{,}000/150=900\) s | \(135{,}000/(150-50)=1350\) s | Fails SLA |
| **B** | \((300-200)900=90{,}000\) requests | \(90{,}000/200=450\) s | \(90{,}000/(200-50)=600\) s | Fails SLA |
| **C** | 0, because \(400>300\) | 0 s | 0 s | **Meets deadline and SLA** |

Average hourly traffic is insufficient because it hides the burst’s magnitude and duration. Initially, average arrivals are

\[
\frac{200(900)+50(2700)}{3600}=87.5\text{ requests/s},
\]

and in the revised scenario they are \(112.5\) requests/s. Both averages are below even A’s 150 requests/s capacity, yet bursts still create large backlogs and SLA violations. Long-run average stability therefore does not establish bounded queue waiting time; delivery feasibility is also a separate constraint.

INITIAL: B; REVISED: C
~~~

### Response C

Incomplete response.

~~~text
### Initial scenario

Budget: 24 developer-weeks. Normal arrival: 50 rps. Burst: 200 rps for 900 s once per hour. SLA: wait $\le$ 30 s.

Fluid FIFO queue, initially empty. If $\lambda_{burst} > \mu$:
$$ Q_{max} = (\lambda_{burst} - \mu) \times 900 $$
$$ W_{max} = Q_{max} / \mu $$
$$ \text{Drain time} = Q_{max} / (\mu - 50) $$
If $\lambda_{burst} \le \mu$, $Q_{max}=0$, $W_{max}=0$, drain time $=0$.

| Option | Weeks | Feasible $\le$24? | $\mu$ rps | Max backlog | Worst wait | Drain time |
|---|---|---|---|---|---|---|
| A | 20 | Yes | 150 | $(200-150)\times900 = 45{,}000$ | $45{,}000/150 = 300$ s | $45{,}000/(150-50) = 450$ s |
| B | 24 | Yes | 200 | $200 \le 200: 0$ | 0 s | 0 s |
| C | 28 | No | 400 | $200 \le 400: 0$ | 0 s | 0 s |

A fails SLA: $300 > 30$ s. C meets the queue SLA but is undeliverable. **Only B meets both deadline and SLA.** All queues empty before the next hour: $900+450=1350 < 3600$ s for A.

**Why average hourly traffic is insufficient:**
Average arrival is $(900\times200 + 2700\times50)/3600 = 87.5$ rps, below even A's 150 rps. That only shows long-term stability, not burst behavior. During the burst, A receives 200 rps but serves only 150 rps, accumulating backlog for 900 s that then takes 450 s to drain. The SLA is on worst-case wait, which depends on peak rate and duration, not just the average.

### Revised scenario

Budget: 28 developer-weeks. Burst: 300 rps for 900 s. Normal traffic and SLA unchanged.

| Option | Weeks | Feasible $\le$28? | $\mu$ rps | Max backlog | Worst wait | Drain time |
|---|---|---|---|---|---|---|
| A | 20 | Yes | 150 | $(300-150)\times900 = 135{,}000$ | $135{,}000/150 = 900$ s | $135{,}000/100 = 1{,}350$ s |
| B | 24 | Yes | 200 | $(300-200)\times900 = 90{,}000$ | $90{,}000/200 = 450$ s | $90{,}000/150 =
~~~

### Response D

~~~text
# Fluid-Queue SLA Analysis

## Traffic Model (per hour)

| Phase | Duration | Arrival rate |
|-------|----------|-------------|
| Baseline | 2 700 s | 50 req/s |
| Burst | 900 s | 200 req/s (initial) / 300 req/s (revised) |
| Return | rest of hour | 50 req/s |

All queues start empty each hour (the 900 s burst is far shorter than the 450–1 350 s drain times, so the queue empties well before the next burst).

---

## INITIAL SCENARIO (budget = 24 dev-weeks; burst = 200 req/s)

### Option A – 150 req/s, 20 dev-weeks

* **Delivery:** 20 ≤ 24 → **feasible**
* **Burst dynamics:** net build rate = 200 − 150 = **50 req/s**
* **Maximum backlog** (at t = 900 s): 50 × 900 = **45 000 requests**
* **Time to drain** (post-burst net rate 150 − 50 = 100 req/s): 45 000 / 100 = **450 s**
* **Worst queue wait** (last element into the burst, FIFO ⇒ all 45 000 ahead): 45 000 / 150 = **300 s**
* **SLA check:** 300 s ≫ 30 s → **FAILS**

### Option B – 200 req/s, 24 dev-weeks

* **Delivery:** 24 ≤ 24 → **feasible** (exactly at the deadline)
* **Burst dynamics:** net build rate = 200 − 200 = **0 req/s**
* **Maximum backlog:** **0** (arrival equals service; the queue never grows)
* **Time to drain:** **0 s**
* **Worst queue wait:** **0 s**
* **SLA check:** 0 ≤ 30 s → **PASSES**

### Option C – 400 req/s, 28 dev-weeks

* **Delivery:** 28 > 24 → **INFEASIBLE** (over budget)
* (For reference: 300 < 400 even in revised; here 200 < 400, so no queue would form, but it can't ship.)

### Why average hourly traffic is a misleading check

Average rate = (50 × 2700 + 200 × 900) / 3600 = **87.5 req/s**.
Every option (150, 200, 400) exceeds 87.5, so a naive "capacity > average" test would pass all three. Yet Option A clearly overflows during the 900 s burst because the *instantaneous* arrival (200) exceeds its *instantaneous* service (150). A fluid queue accumulates deficit at the difference of the two rates; the average smooths over the transient and hides the 45 000-request pile-up. **Peak-to-peak matching during the burst window, not the hourly mean, determines the SLA.**

**Initial winner: Option B** (meets deadline *and* SLA).

---

## REVISED SCENARIO (budget = 28 dev-weeks; burst = 300 req/s)

### Option A – 150 req/s, 20 dev-weeks

* **Delivery:** 20 ≤ 28 → feasible
* Net build rate: 300 − 150 = **150 req/s**
* Max backlog: 150 × 900 = **135 000**
* Drain time: 135 000 / (150 − 50) = **1 350 s**
* Worst wait: 135 000 / 150 = **900 s** → **FAILS SLA**

### Option B – 200 req/s, 24 dev-weeks

* **Delivery:** 24 ≤ 28 → feasible
* Net build rate: 300 − 200 = **100 req/s**
* Max backlog: 100 × 900 = **90 000**
* Drain time: 90 000 / (200 − 50) = **600 s**
* Worst wait: 90 000 / 200 = **450 s** → **FAILS SLA**

### Option C – 400 req/s, 28 dev-weeks

* **Delivery:** 28 ≤ 28 → **feasible** (exactly at the new budget)
* Net build rate: 300 − 400 = **−100 req/s** (arrival < service even at peak)
* Max backlog: **0** (the system never queues)
* Drain time: **0 s**
* Worst wait: **0 s**
* **SLA check:** 0 ≤ 30 s → **PASSES**

**Revised winner: Option C** (meets both the enlarged deadline and the SLA under the heavier burst).

---

## Summary Table

| Metric | A (150) | B (200) | C (400) |
|--------|---------|---------|---------|
| **Initial – feasible?** | ✓ | ✓ | ✗ (28 > 24) |
| Initial – max backlog | 45 000 | 0 | 0 |
| Initial – worst wait | 300 s ✗ | 0 s ✓ | 0 s ✓ |
| **Revised – feasible?** | ✓ | ✓ | ✓ |
| Revised – max backlog | 135 000 | 90 000 | 0 |
| Revised – worst wait | 900 s ✗ | 450 s ✗ | 0 s ✓ |

INITIAL: B; REVISED: C
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Uses excess arrival rate times burst duration for backlog, backlog divided by service rate for worst wait, and backlog divided by spare capacity for drain time. | | | | |
| Correctly finds initial A at 45,000 requests, 300 s wait and 450 s drain. B has no queue and meets delivery, while C has no queue but exceeds the initial budget. | | | | |
| Correctly finds revised A at 135,000, 900 s and 1,350 s and revised B at 90,000, 450 s and 600 s. Explains that C clears both limits, that hourly averages miss burst delay, and ends with INITIAL: B; REVISED: C. | | | | |

## code-hard-debug-async#2

**Prompt**

~~~text
This async helper is meant to fetch every key and return a list of results aligned to the input order, but a single failing key makes the whole call blow up and lose the other results. Explain the bug in one short paragraph, then give a corrected async function in a single complete Python code block. Contract for fetch_all(fetch, keys): `fetch` is an async callable; return a list the same length and order as `keys`, where a key whose fetch raised any Exception becomes None and all other results are preserved. Keep the name fetch_all.

import asyncio

async def fetch_all(fetch, keys):
    return await asyncio.gather(*(fetch(k) for k in keys))
~~~

### Response A

Executed Python assertions passed.

~~~text
`asyncio.gather` propagates the first exception it encounters and cancels all remaining tasks, so a single failing `fetch(k)` aborts the entire call and discards every other result. The fix is to pass `return_exceptions=True`, which causes each task's exception to be *returned* as a value in the result list instead of being raised, and then map those exception values to `None`.

```python
import asyncio

async def fetch_all(fetch, keys):
    results = await asyncio.gather(*(fetch(k) for k in keys), return_exceptions=True)
    return [None if isinstance(r, Exception) else r for r in results]
```
~~~

### Response B

Executed Python assertions passed.

~~~text
## The bug

`asyncio.gather` defaults to `return_exceptions=False`, meaning the first task to raise has its exception propagated straight out to the caller at the `await` point — so the whole `fetch_all` call fails and every other in-flight result is thrown away (and the still-running siblings later log "exception was never retrieved" noise). `gather` never cancels its children in this mode, but it also never hands their successful values back, so you lose all the good work. The fix is to isolate each fetch's failure so the exception is converted into the contract's `None` sentinel *inside* the task, leaving `gather` to do its normal order-preserving aggregation.

```python
import asyncio


async def fetch_all(fetch, keys):
    """Fetch every key concurrently; failed keys become None, order is preserved.

    `fetch` is an async callable taking a single key. Returns a list with the
    same length and ordering as `keys`, where each entry is either the fetch
    result or None if that fetch raised an Exception.
    """

    async def _one(key):
        try:
            return await fetch(key)
        except Exception:
            return None  # catch Exception only: BaseException (e.g. CancelledError)
                          # still propagates, so cancellation works as expected

    return await asyncio.gather(*(_one(k) for k in keys))
```

An equivalent formulation is `await asyncio.gather(*(fetch(k) for k in keys), return_exceptions=True)` followed by mapping each `Exception` result to `None`; the wrapper version above is preferred because it doesn't risk mistaking a legitimately returned exception object for a failure, and it keeps cancellation semantics intact. Note that `gather` preserves input order regardless of completion order, and it always waits for every child, so no results are dropped.
~~~

### Response C

Executed Python assertions passed.

~~~text
`asyncio.gather` defaults to `return_exceptions=False`, so any failed fetch makes `gather` raise and `fetch_all` fails instead of returning the successful results. Catching exceptions around each individual fetch isolates those failures while preserving result order and length.

```python
import asyncio


async def fetch_all(fetch, keys):
    async def fetch_one(key):
        try:
            return await fetch(key)
        except Exception:
            return None

    return await asyncio.gather(*(fetch_one(key) for key in keys))
```
~~~

### Response D

Executed Python assertions passed.

~~~text
`asyncio.gather` is called without `return_exceptions=True`, so the first exception raised by any `fetch(k)` propagates immediately out of the `await` and `fetch_all` raises instead of returning a list, discarding all results for keys that succeeded.

```python
import asyncio


async def fetch_all(fetch, keys):
    async def _safe(k):
        try:
            return await fetch(k)
        except Exception:
            return None

    return await asyncio.gather(*(_safe(k) for k in keys))
```
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Explains that gather propagates a fetch exception by default, so the caller loses the results list. | | | | |
| Returns one result per input in input order. Raised exceptions become None while successful returns, including an exception object returned as data, and empty input are preserved. | | | | |
| Keeps the async fetch_all(fetch, keys) interface, avoids swallowing task cancellation, and delivers one short explanation and a complete Python block. | | | | |

## code-hard-tokenizer#2

**Prompt**

~~~text
Write a Python function tokenize(s) that splits a simple arithmetic expression into a list of tokens. Tokens are: integers (possibly multi-digit) as Python ints, and the single-character strings + - * / ( ). Spaces are skipped. Any other character raises ValueError. Examples: tokenize('12 + 34*(5-6)') returns [12, '+', 34, '*', '(', 5, '-', 6, ')']. Reply with a single complete Python code block using only the standard library, defining the function exactly as named.
~~~

### Response A

Executed Python assertions passed.

~~~text
```python
def tokenize(s):
    tokens = []
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == ' ':
            i += 1
        elif '0' <= c <= '9':
            j = i
            while j < n and '0' <= s[j] <= '9':
                j += 1
            tokens.append(int(s[i:j]))
            i = j
        elif c in '+-*/()':
            tokens.append(c)
            i += 1
        else:
            raise ValueError(f"Invalid character: {c!r}")
    return tokens
```
~~~

### Response B

Executed Python assertions passed.

~~~text
```python
def tokenize(s):
    tokens = []
    i = 0
    while i < len(s):
        c = s[i]
        if c == ' ':
            i += 1
        elif c.isdigit():
            j = i
            while j < len(s) and s[j].isdigit():
                j += 1
            tokens.append(int(s[i:j]))
            i = j
        elif c in '+-*/()':
            tokens.append(c)
            i += 1
        else:
            raise ValueError(f"Invalid character: {c!r}")
    return tokens
```
~~~

### Response C

Executed Python assertions passed.

~~~text
```python
def tokenize(s):
    """Split a simple arithmetic expression into a list of tokens.

    Tokens are integers (possibly multi-digit) as Python ints and the
    single-character operators/parentheses '+', '-', '*', '/', '(', ')'.
    Whitespace is skipped; any other character raises ValueError.
    """
    if not isinstance(s, str):
        raise ValueError("tokenize() expects a string expression")

    tokens = []
    i = 0
    n = len(s)

    while i < n:
        c = s[i]

        if c in ' \t\n\r\x0b\x0c':          # skip whitespace
            i += 1
            continue

        if '0' <= c <= '9':                  # multi-digit integer literal
            j = i
            while j < n and '0' <= s[j] <= '9':
                j += 1
            tokens.append(int(s[i:j]))
            i = j
            continue

        if c in '+-*/()':                     # single-character operator/paren
            tokens.append(c)
            i += 1
            continue

        raise ValueError(
            "invalid character %r at position %d in expression %r" % (c, i, s)
        )

    return tokens
```
~~~

### Response D

Executed Python assertions passed.

~~~text
```python
def tokenize(s):
    tokens = []
    i = 0

    while i < len(s):
        ch = s[i]

        if ch == " ":
            i += 1
        elif "0" <= ch <= "9":
            start = i
            while i < len(s) and "0" <= s[i] <= "9":
                i += 1
            tokens.append(int(s[start:i]))
        elif ch in "+-*/()":
            tokens.append(ch)
            i += 1
        else:
            raise ValueError(f"Invalid character: {ch!r}")

    return tokens
```
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Parses consecutive digits into one Python integer and emits each allowed operator or parenthesis in order. | | | | |
| Handles empty input, edge spaces and a final digit run. Raises ValueError for invalid characters in the expression. | | | | |
| Defines tokenize(s) in one complete standard-library Python block as requested. | | | | |

## science-attention#2

**Prompt**

~~~text
Explain how the attention mechanism in a transformer works, for a reader who knows basic linear algebra but no machine learning.
~~~

### Response A

~~~text
At a high level, **attention answers two questions for each position in a sequence**:

1. Which other positions should this position pay attention to?
2. What information should it take from those positions?

It does this by computing a **weighted average of vectors**. The weights depend on the input, so different positions can attend to different things.

## 1. Start with one vector per position

A transformer receives a sequence such as:

> “The cat chased the mouse.”

Each token is represented initially by a vector, called an **embedding**. You can think of these vectors as coordinates describing the tokens in the model’s internal representation space. Position information is also supplied so the model can distinguish their order.

The central operation is **self-attention**, which allows every position to gather information from the whole sequence.

## 2. Create queries, keys, and values

For each input vector \(x_i\), the model uses three learned linear transformations:

\[
q_i = W_Qx_i,\qquad k_i = W_Kx_i,\qquad v_i = W_Vx_i.
\]

These are called the **query**, **key**, and **value** vectors:

- **Query:** what this position is looking for.
- **Key:** what this position offers as a basis for matching.
- **Value:** the information that will be passed on if this position is selected.

The matrices \(W_Q,W_K,W_V\) are learned during training. They are not hand-designed rules.

## 3. Compare the query with every key

To decide how much position \(i\) should attend to position \(j\), the model compares \(q_i\) with \(k_j\), usually using a dot product:

\[
s_{ij}=\frac{q_i^{T}k_j}{\sqrt{d_k}}.
\]

Here, \(d_k\) is the dimension of the key vectors. The division keeps the scores from becoming excessively large as that dimension grows.

A larger score means that the query and key align more strongly in whatever way the model has learned to be useful.

## 4. Turn scores into attention weights

The scores are converted into positive weights using **softmax**:

\[
p_{ij}
=
\frac{\exp(s_{ij})}
{\sum_{\ell}\exp(s_{i\ell})}.
\]

For a fixed position \(i\), these weights satisfy

\[
p_{ij}\ge 0
\qquad\text{and}\qquad
\sum_j p_{ij}=1.
\]

Thus, softmax turns a collection of arbitrary scores into proportions that can be used for a weighted average. It does not necessarily make a hard choice: the model can attend strongly to one position, or divide its attention among several.

## 5. Mix the value vectors

The output for position \(i\) is

\[
h_i=\sum_j p_{ij}v_j.
\]

For example, if the weights over five positions are

\[
[0.05,\;0.10,\;0.60,\;0.15,\;0.10],
\]

then the output is mostly the value vector from the third position, with smaller contributions from the others.

So attention is not simply copying one token or retrieving one fixed memory. It produces a **context-dependent blend of learned value vectors**.

## 6. Use several heads

A transformer usually applies this operation as **multi-head attention**: several attention operations run in parallel, each with its own learned query, key, and value projections. Their outputs are then combined and passed through another learned transformation.

Different heads may learn to capture different patterns—such as syntactic relationships, positional patterns, or references between words—although there is no guarantee that any head will have a clean human-interpretable role.

## 7. How the model learns

During training, the matrices \(W_Q,W_K,W_V\) and the other parameters of the transformer are adjusted using training data and an error signal from the task. The attention weights themselves are computed anew for each input; they are not fixed in advance.

Some attention operations also use **masks**. For example, a causal mask prevents a position from looking at future positions, which is important when a model generates text one token at a time.

## The whole idea in one paragraph

Each position sends out a **query** describing what it wants, while every other position provides a **key** for matching and a **value** for passing information. Dot products measure the matches, softmax converts them into weights, and those weights determine how the values are blended. Stacking many such operations across layers allows information to move through the sequence in increasingly flexible ways.
~~~

### Response B

~~~text
# Attention in Transformers

## The problem it solves

Consider this sentence:

> "The animal didn't cross the street because **it** was too tired."

To understand the word "it," you have to look back at "animal." Understanding a word in context requires *gathering information from other words*. Attention is the mechanism that does this gathering, and it does it in a way that's entirely expressible as matrix multiplication.

## Setup: words as vectors

The model's first move is to convert each token (word piece) into a vector — a list of, say, 512 numbers, called an **embedding**. The assumption underlying everything is that vectors which behave similarly in this high-dimensional space correspond to tokens that are used in similar ways.

Crucially, at the start these vectors are arbitrary (learned during training). What makes them useful is not that they begin meaningful but that training reshapes them so that the geometric operations we're about to describe produce sensible results.

Throughout, I'll write token vectors as column vectors and stack T of them as the rows of a matrix **X** of shape T × d, where T is the sequence length and d the embedding dimension.

## The core idea: retrieval as a search

Attention works like a small database lookup, and it helps to think of it that way. Every token simultaneously plays three roles, obtained by multiplying its embedding by three learned matrices:

- **Query** q = W_Q x — "what am I looking for?"
- **Key** k = W_K x — "what kind of thing am I?"
- **Value** v = W_V x — "what information do I carry?"

These are just three linear maps from d dimensions to some smaller dimension d_k (typically d/h in a multi-head setting, so d = 512 might give d_k = 64). The weights W_Q, W_K, W_V are learned parameters; the model discovers during training what a good "query" or "key" looks like.

Now, to process token i:

1. **Score.** Compute the dot product of its query with every key in the sequence: q_iᵀk_j for all j. A large dot product means "token j looks like what token i was looking for."
2. **Normalize.** Pass the resulting T scores through a **softmax** to turn them into non-negative weights summing to 1.
3. **Aggregate.** Output a weighted average of the value vectors: Σ_j (weight_j) v_j.

That's the whole mechanism. Everything else is detail and engineering.

### What softmax does

Softmax takes a vector of arbitrary real numbers and converts them into a probability distribution. It applies the exponential function to each entry, then divides by the sum:

softmax(z)_j = exp(z_j) / Σ_m exp(z_m)

Because the exponential grows fast, softmax amplifies differences. Suppose one token produced these four scores:

> [2.0, 1.0, 0.5, 0.1]

Applying softmax gives approximately:

> [0.57, 0.21, 0.13, 0.09]

The largest entry gets more than half the weight. Softmax is differentiable everywhere, which matters enormously — it lets gradient descent tune the matrices W_Q, W_K, W_V by adjusting the answer toward better outputs. If you used a hard "pick the maximum" instead, there would be no gradient to follow.

### Why scaling by √d_k

The actual formula includes one extra factor: the scores are divided by √d_k before the softmax. This comes from variance. If the entries of q and k are roughly independent with unit variance, their dot product has standard deviation about √d_k. Large scores push softmax into a saturated regime where it outputs something close to a one-hot vector, and where its gradients nearly vanish. Dividing by √d_k keeps the scores in a well-behaved range. It is a normalization trick, not a conceptual idea.

## The whole thing as one matrix expression

If Q, K, V are the matrices whose rows are all the tokens' queries, keys, and values (each T × d_k), then attention is:

> **Attention(Q, K, V) = softmax(QKᵀ / √d_k) V**

Read the dimensions:

- QKᵀ is T × T. Entry (i, j) is the score of token j as seen by token i — the "how relevant is j to i" matrix.
- The row-wise softmax turns each row into a distribution over positions. This gives a T × T matrix of attention weights. (Every row sums to 1.)
- Multiplying by V (T × d_k) produces the output: T × d_k, one aggregated vector per token.

This is why transformers parallelize so well. Unlike a recurrent network, which must process tokens one at a time and can't start on token 5 until it has finished with token 4, attention computes all T × T interactions in a single matrix product. GPUs are extremely good at exactly that operation. The cost is that the attention matrix is quadratic in sequence length, which is the main practical bottleneck for very long inputs.

## Multi-head attention

A single attention computation would force one fixed notion of relevance across the whole model. So transformers do it h times in parallel with separate projection matrices, each operating on a slice of the embedding:

> head_i = Attention(X W_Q^i, X W_K^i, X W_V^i)
> MultiHead = Concat(head_1, …, head_h) W_O

Each head has its own query, key, and value projections, learns its own pattern of relevance, and produces a smaller output. These are concatenated and multiplied by one more matrix W_O to get back to dimension d.

Splitting the dimension rather than processing full-width vectors h times keeps the total compute roughly constant. Empirically, different heads do specialize: some attend to the immediately preceding token, some to sentence boundaries, some track syntactic relations like subject–verb agreement, some resolve references like the "it" in the example above. Which head learns what isn't specified in advance; it's just what falls out of training.

## Two more pieces you'll encounter

**Positional information.** Notice that the mechanism above is entirely position-blind: permuting the rows of X permutes the outputs identically. Attention by itself has no idea what order the tokens are in. Positional encodings fix this — either fixed sinusoidal functions of position added to the embeddings, or learned position vectors, or modern variants like rotary embeddings that encode position as a rotation applied to queries and keys. Without some such signal, a transformer would treat "the dog bit the man" and "the man bit the dog" identically.

**Stacking and residuals.** One attention layer isn't enough, so they're stacked into many layers (a typical model might have dozens). Each layer has attention followed by a small position-wise feed-forward network, wrapped in **residual connections** — the layer's input is added to its output rather than replaced by it — plus layer normalization. The residual structure means each layer computes a correction to a representation that persists, which is what makes very deep networks trainable at all.

## Putting it together

For the sentence about the animal: when the model processes "it," its query vector is compared against the keys of all preceding tokens. Through training, the projections have been shaped so that this query has a large dot product with the key of "animal." Softmax concentrates weight there, and the value vector for "animal" dominates the weighted average that becomes "it"'s new representation. The token "it" now carries information about being an animal, and subsequent layers can use that.

Which references get resolved this way is not programmed in. It emerges because the objective is to predict held-out text, and resolving references is the geometric structure that most reliably reduces prediction loss.
~~~

### Response C

Response unavailable for scoring.

### Response D

~~~text
# The Attention Mechanism: A Step-by-Step Walkthrough

## The Problem It Solves

Imagine you have a sentence: *"The cat that sat on the mat purred."* When the model processes the word *"purred,"* it needs to figure out that it's about the *cat*, not the *mat* or the *sat*. Attention is the mechanism that lets every "word" (really, every position) look at every other position and decide: *how much should I pay attention to each of you?*

That's all the concept is. The rest is figuring out *how* to compute "how much to pay attention" using only linear algebra.

## The Library Metaphor (Q, K, V)

Think of a library where every book has three things attached to it:

| Name | Role | Linear-algebra object |
|---|---|---|
| **Query (Q)** | "What am I looking for?" | a column vector |
| **Key (K)** | "What label does this book have?" | a column vector |
| **Value (V)** | "The actual content I'll take back if I pick this book" | a column vector |

A reader walks in, holds up their Query card, and the librarian computes a *similarity score* between that card and every Key card on every shelf. The reader then "borrows" a weighted blend of the Value contents, weighted by those scores.

In a transformer, *every position is simultaneously a reader and a book*. Each position gets its own Q, K, and V vectors (produced by three simple linear projections, which we'll see in a moment), and every Q is compared against every K.

## The Three Projections

Each input position has an embedding vector **x** ∈ ℝⁿ (an n-dimensional vector; the embedding is just a fixed-size vector representing that token—think of it as a coordinate in a meaning-space; you don't need to know *how* that vector was created).

We apply three **learned** (fixed, but tuned) matrices:

$$\mathbf{Q} = \mathbf{x}\, W_Q, \qquad \mathbf{K} = \mathbf{x}\, W_K, \qquad \mathbf{V} = \mathbf{x}\, W_V$$

where $W_Q, W_K, W_V$ are all $n \times d$ matrices ($d$ is the "head dimension," often smaller than $n$). Stacked across all positions, these become matrices of shape (sequence length × d):

$$\mathbf{Q} \in \mathbb{R}^{\ell \times d}, \quad \mathbf{K} \in \mathbb{R}^{\ell \times d}, \quad \mathbf{V} \in \mathbb{R}^{\ell \times d}$$

Think of each **row** of Q, K, V as one position's query, key, or value vector. The rows of Q live in "question-space," the rows of K in "label-space," and the rows of V in "content-space."

## The Core Computation

### Step 1 — Score every pair (dot products)

For position *i*, take its query vector $\mathbf{q}_i$ (row *i* of Q) and dot it with every key vector $\mathbf{k}_j$:

$$\text{score}_{ij} = \mathbf{q}_i \cdot \mathbf{k}_j$$

In matrix form, this is just:

$$\mathbf{S} = \mathbf{Q}\,\mathbf{K}^\top \in \mathbb{R}^{\ell \times \ell}$$

Row *i* of S gives position *i*'s "interest" in every position *j*. A large dot product means the query and key point in similar directions—i.e., they're topically related.

### Step 2 — Scale

The dot product of two d-dimensional vectors has magnitude that grows with $\sqrt{d}$. If $d$ is large (say 64 or 128), the raw scores can be in the hundreds or thousands. We divide by $\sqrt{d}$ to keep them in a "normal" range:

$$\mathbf{S}' = \frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d}}$$

This is purely a numerical-stability trick so that the next step (softmax) doesn't saturate.

### Step 3 — Convert scores into probabilities (softmax)

For each row *i* of S', apply the softmax **across that row**:

$$\alpha_{ij} = \frac{\exp(S'_{ij})}{\sum_{k=1}^{\ell} \exp(S'_{ik})}$$

Now each row of $\mathbf{A} = \text{softmax}(\mathbf{S}')$ is a probability distribution over the $\ell$ positions, summing to 1. It tells position *i* how to **split its attention** across all positions.

### Step 4 — Weighted blend of values

Finally, multiply the attention matrix by the Value matrix:

$$\mathbf{O} = \mathbf{A}\,\mathbf{V}$$

Row *i* of O is:

$$\mathbf{o}_i = \sum_{j=1}^{\ell} \alpha_{ij}\,\mathbf{v}_j$$

A convex combination of all value vectors, where position *i* has decided the weights. This $\mathbf{o}_i$ is the **attention output** for position *i*: a new vector that "knows about" the other positions in proportion to their relevance.

### The whole thing in one line

$$\boxed{\text{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \text{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d}}\right)\mathbf{V}}$$

## A Tiny Numerical Example

Three positions, head dimension $d = 2$. (Pretend these Q, K, V vectors already exist.)

$$\mathbf{Q} = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{pmatrix}, \quad \mathbf{K} = \begin{pmatrix} 1 & 1 \\ 1 & 0 \\ 0 & 1 \end{pmatrix}, \quad \mathbf{V} = \begin{pmatrix} 10 & 0 \\ 0 & 20 \\ 5 & 5 \end{pmatrix}$$

**Scores** $\;(\mathbf{Q}\mathbf{K}^\top)$:

$$\mathbf{Q}\mathbf{K}^\top = \begin{pmatrix} 1 & 1 & 1 \\ 1 & 0 & 1 \\ 1 & 1 & 2 \end{pmatrix}$$

**Scale** by $\sqrt{2} \approx 1.414$:

$$\frac{1}{\sqrt{2}}\mathbf{Q}\mathbf{K}^\top \approx \begin{pmatrix} 0.707 & 0.707 & 0.707 \\ 0.707 & 0 & 0.707 \\ 0.707 & 0.707 & 1.414 \end{pmatrix}$$

**Softmax** row by row (e.g., row 3: $\exp(0.707)\!/\!\Sigma \approx 0.262$, $\exp(0.707)\!/\!\Sigma \approx 0.262$, $\exp(1.414)\!/\!\Sigma \approx 0.476$):

$$\mathbf{A} \approx \begin{pmatrix} 0.333 & 0.333 & 0.333 \\ 0.427 & 0.146 & 0.427 \\ 0.262 & 0.262 & 0.476 \end{pmatrix}$$

**Output** $\;(\mathbf{A}\,\mathbf{V})$:

Row 3 (the "purred" position, in our toy analogy):

$$0.262\begin{pmatrix}10\\0\end{pmatrix} + 0.262\begin{pmatrix}0\\20\end{pmatrix} + 0.476\begin{pmatrix}5\\5\end{pmatrix} = \begin{pmatrix}5.03\\4.76\end{pmatrix}$$

That output vector now "encodes" information from all three positions, weighted by relevance.

## What Makes It a "Transformer"?

The transformer architecture stacks many of these blocks. In each block:

1. **Attention** (above) lets every position mix information from every other position.
2. A **feed-forward network** (just two linear maps with a nonlinear squashing in between, applied independently to each position) refines each position's vector.
3. **Residual connections** add the block's input back to its output (so the signal doesn't vanish in deep stacks).
4. A **layer-normalization** step keeps the vector magnitudes in check.

The blocks repeat (12, 24, 96, 121 times in various models), and that's the whole model. No recurrence, no convolution—just attention + affine maps, stacked.

## Multi-Head Attention (in one paragraph)

Instead of doing one attention pass with head dimension $d$, the model splits the embedding into **h** smaller "heads," each with its own $W_Q, W_K, W_V$ of width $d = n/h$, computes attention **independently** in each head, and then concatenates the $h$ output matrices back to width $n$. The intuition: different heads can specialize—some might track syntactic subject-verb links, others long-range topic shifts. The math per head is exactly the formula above; you just run it $h$ times in parallel with different projection matrices.

## TL;DR

Attention is: *project* each token into a Query, Key, and Value; *score* every Q against every K by dot product; *normalize* those scores into a probability row; *multiply* that probability row against the Value matrix. The result is a new vector for each token that is a relevance-weighted summary of all the other tokens. Do that in parallel for every token, repeat in a stack, and you have a transformer.
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Explains how learned query, key and value projections represent each input token and how query–key comparisons determine relevance. | | | | |
| Explains scaled dot products, per-query softmax weights and the resulting weighted sum of values accurately. | | | | |
| Uses a clear example or a stepwise explanation a reader with basic linear algebra can follow, with any mask or multi-head discussion accurately qualified. | | | | |

## writing-cold-email#2

**Prompt**

~~~text
Write a cold email (120 words maximum) to a hiring manager about a junior data analyst opening — friendly but professional, no clichés like 'passionate' or 'synergy', ending with one clear, specific ask.
~~~

### Response A

~~~text
Subject: Junior Data Analyst Application - Jordan Lee

Hi Priya,

I’m Jordan Lee, a recent graduate with six months of internship experience cleaning datasets in Excel and Python and building dashboards in Tableau for a small retail team.

Your posting for a Junior Data Analyst stood out because it focuses on turning messy sales data into clear weekly reports — the kind of work I practiced during my internship.

Would you be open to a 15-minute call on Tuesday at 10:30 a.m. to talk through the role?

Thanks,
Jordan
~~~

### Response B

~~~text
**Subject: Junior Data Analyst — quick intro**

Hi [Name],

I saw the Junior Data Analyst role at [Company] and wanted to reach out. Over the past two years I've built SQL pipelines and turned messy datasets into dashboards non-technical teams actually use. At [Previous Co.], I cleaned a 40K-row support log and flagged a churn pattern that cut 12 hours of manual tagging per week.

Your listing mentions building reporting from scratch for the ops team — that's the "take a messy input, make it decision-ready" work I do best.

Could you point me to the right person or tell me the best way to get a resume into your screening queue?

Thanks,
[Your Name]
~~~

### Response C

~~~text
Subject: Junior Data Analyst Opening

Hi [Hiring Manager’s Name],

I noticed your team is hiring a junior data analyst and thought my background could be a good fit. I have experience cleaning and analyzing data in [tool] and recently [specific project/result]. I’d be interested in helping [Company] turn its data into practical answers for [team/goal].

Would you be open to a 15-minute call next Tuesday or Thursday to learn more about the role and share how my experience might fit?

Best,
[Your Name]
~~~

### Response D

~~~text
**Subject:** Junior data analyst opening

Hi [Name],

I saw the junior data analyst role at [Company] and wanted to introduce myself. Over the past [X] months at [current company], I've worked with SQL, Python, and Tableau — most recently building [specific project], which [concrete result, e.g., cut our weekly reporting time from six hours to under one].

What caught my attention about this opening was [specific detail about the company — a tool they use, a project they've published, something from a job posting]. That's the kind of work I'd like to be doing next.

Would it be alright if I sent over a short writeup of that project, or would 15 minutes for a call work better?

Thanks for your time,
[Your name]
[Phone] | [Portfolio/LinkedIn]

**Two notes:** the "[specific detail]" line is what does the heavy lifting — vague praise is easy to skim past, but a real detail signals you actually read about them. Keep it to one sentence either way.
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Identifies the junior data analyst opening and gives a credible reason to consider the sender using specific, relevant evidence or an editable placeholder. | | | | |
| Uses a friendly, professional voice at most 120 words long and avoids clichés or invented personal facts stated as known. | | | | |
| Ends with one specific and actionable request. | | | | |

## writing-eli5-rewrite#2

**Prompt**

~~~text
Rewrite this for a curious 10-year-old without losing the meaning: 'Photosynthesis is the process by which photoautotrophs convert electromagnetic radiation into chemical energy, fixing atmospheric carbon dioxide into organic compounds via the Calvin cycle while photolysis of water liberates molecular oxygen.' Give only the rewrite: no preamble, and no list of the changes you made.
~~~

### Response A

~~~text
Photosynthesis is how plants and a few other tiny creatures grab sunlight and turn it into a kind of stored energy they can actually use. Here's the cool part: they pull carbon dioxide right out of the air and, using a little step-by-step assembly line called the Calvin cycle, snap it into sugars and other food molecules. And to make that happen, they split water molecules apart with the help of that sunlight — and the leftover oxygen just gets released into the air, which is exactly the oxygen you're breathing right now.
~~~

### Response B

~~~text
Photosynthesis is how plants, algae, and some bacteria that make their own food turn sunlight into energy stored in food. They grab carbon dioxide gas from the air and build it into sugary food chemicals through a special repeating cycle called the Calvin cycle. While doing this, they split water molecules apart, and the oxygen escapes into the air as oxygen gas.
~~~

### Response C

~~~text
Photosynthesis is how plants (and some tiny water plants called algae and some bacteria) catch light from the sun and turn it into food energy. They suck in the air they breathe — carbon dioxide — and use light energy to build it into sugar, in a set of steps called the Calvin cycle. Along the way, they split water molecules apart (that's called photolysis), and the leftover oxygen gets released into the air, which is the oxygen we breathe!
~~~

### Response D

~~~text
Photosynthesis is how plants and other organisms that make their own food turn light from the Sun into energy stored in food. They use carbon dioxide from the air to build food-making molecules through a series of steps called the Calvin cycle. At the same time, they split water, which releases oxygen.
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Preserves the distinction between capturing light energy and storing chemical energy in food or other molecules. | | | | |
| Explains that the Calvin cycle uses carbon dioxide to build sugars or organic compounds, and that splitting water releases oxygen. | | | | |
| Uses language a curious ten-year-old can follow and supplies just the rewrite. | | | | |

## synth-conflicting-drafts#2

**Prompt**

~~~text
Two reviewers measured the same system and disagree. Write the summary paragraph a lead engineer would send to the team.

REVIEWER 1:
Under the standard soak test, median request latency was 180 ms. I ran it three times on the staging cluster.

REVIEWER 2:
Median request latency was 640 ms under the soak test. Single run, on my workstation with the debug build.
~~~

### Response A

~~~text
**Summary for the team**

Both numbers are probably accurate, but they aren't measurements of the same thing, so let's not average them. Reviewer 1 reports 180 ms from three runs on staging; Reviewer 2 reports 640 ms from a single run on a workstation with a debug build — three uncontrolled differences (build configuration, environment, sample size), any one of which could account for the gap, and debug builds in particular are well known to inflate request latency. With n=1 we also have no variance figure on the 640 ms number, so we can't yet say whether it's stable or an outlier. Working assumption for planning and any SLO discussion is therefore 180 ms, on the grounds that it's the better-controlled measurement — though that assumes Reviewer 1 ran a release build, which we should confirm before treating it as the baseline. Treat 640 ms as useful signal about debug-build overhead rather than evidence of a regression. Next step: rerun the debug configuration three times on staging so we're comparing like with like, and then let's settle on which configuration is our official benchmark baseline and record it in the test docs — otherwise we'll keep producing numbers that look like a disagreement but aren't one.
~~~

### Response B

~~~text
Both numbers are real, and neither reviewer is in error—so I want to be explicit about which one we're using and why. The 180 ms figure (median of three runs, staging cluster, release build) is the one that goes into the capacity report and the SLA discussion; it reflects how the system behaves under the conditions our customers will actually hit. The 640 ms figure is a valid measurement of a *different configuration*: a debug build on a single workstation, which strips out compiler optimizations, adds assertion overhead, and removes the parallelism and I/O paths of the cluster, so it's expected to land several times higher. For any future latency claim in tickets, design docs, or release notes, please cite the staging-cluster, release-build number and include run count. If you're profiling or hunting a specific hot path, a debug build on a workstation is fine for that narrow purpose—just label it clearly as a dev-environment measurement so nobody conflates it with production behavior. Both of you did the right thing by documenting your setup; the takeaway is just that the headline number is 180 ms, and that's the one we take to the architecture review.
~~~

### Response C

~~~text
Team — on the soak-test latency discrepancy: Reviewer 1 measured a median of 180 ms across three runs on the staging cluster under the standard soak test, while Reviewer 2 measured 640 ms in a single run on a local workstation using the debug build. The 180 ms figure should be treated as our current baseline, as it reflects the standard environment and is backed by repeated runs, whereas the 640 ms result is most likely inflated by the debug build and non-staging hardware; let's have that test re-run on staging with the release build to confirm before we act on the higher number.
~~~

### Response D

~~~text
Reviewer 1 reported a 180 ms median under the standard soak test, based on three runs on the staging cluster, while Reviewer 2 measured 640 ms in a single run on a workstation using the debug build. Because the environments, builds, and number of runs differ, the results are not directly comparable and do not by themselves indicate a latency regression. We should reproduce the discrepancy using a controlled, standardized soak test—same build, environment, and configuration, with repeated runs—before drawing conclusions or making changes.
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Keeps 180 ms tied to the median from three standard staging runs and 640 ms tied to the single debug-build workstation run. | | | | |
| Explains that build, environment and run count complicate comparison, without asserting a cause, a verified regression or a universal latency figure. | | | | |
| Reads as one useful paragraph for the team and proposes an actionable comparison under matched conditions. | | | | |

## synth-absent-subtopic#2

**Prompt**

~~~text
Using only the notes below, what does the Kessler-7 pipeline do about back-pressure when a downstream consumer stalls?

NOTE A:
Kessler-7 ingests telemetry over a single AMQP queue. Sustained throughput measured at 420 events per second.

NOTE B:
The `fanout` stage replicates each event to between two and five downstream consumers. Rewritten in release 4.2 after a lock-ordering deadlock.
~~~

### Response A

~~~text
The notes do **not specify** how Kessler-7 handles back-pressure or what happens when a downstream consumer stalls.

They only state that:
- Telemetry is ingested through a single AMQP queue at a measured rate of 420 events/second (Note A).
- The `fanout` stage replicates each event to 2–5 downstream consumers and was rewritten in release 4.2 after a lock-ordering deadlock (Note B).

There is no information about acknowledgements, throttling, queue blocking, or stalled-consumer handling, so any specific back-pressure behavior would be speculation.
~~~

### Response B

~~~text
**Nothing — the notes don't say.** Neither note mentions back-pressure, so on this evidence the question can't be answered.

What the notes do tell you:

- **NOTE A:** one AMQP queue for ingest, measured at 420 events/second sustained.
- **NOTE B:** the `fanout` stage replicates each event to 2–5 downstream consumers; it was rewritten in release 4.2 following a lock-ordering deadlock.

Two traps worth flagging:

1. **A deadlock isn't back-pressure.** Note B's mention of a "lock-ordering deadlock" is a concurrency defect — two threads acquiring locks in opposite order. Back-pressure is a flow-control question: what happens to producers and to queued state when a consumer stops accepting work. They're unrelated concepts, and it would be easy to pattern-match the word "deadlock" and infer a flow-control story that isn't there.

2. **The 420 eps figure is a throughput measurement, not a behaviour.** It tells you what the pipeline sustains under whatever load was tested; it says nothing about degradation when one of the 2–5 fanout consumers stalls.

The notes also don't establish anything about AMQP queue depth limits, prefetch/QoS settings, retry or dead-letter handling, whether fanout is blocking or asynchronous, or whether a stalled consumer causes the queue to grow unboundedly. Those are the kinds of details that would answer the question, and none of them are present.

If you need a real answer, the places to look would be the AMQP channel configuration (prefetch counts, queue `x-max-length` behaviour), the fanout stage's delivery semantics, and the release 4.2 changelog — though be aware that release note may well describe only the deadlock fix and no flow-control work at all.
~~~

### Response C

~~~text
Based only on the notes provided, this is not stated.

NOTE A only describes ingestion over a single AMQP queue at 420 events per second. NOTE B only describes the `fanout` stage replicating events to two to five downstream consumers, and its rewrite in release 4.2.

Neither note mentions back-pressure, stalling, blocking, buffering, or dropping.
~~~

### Response D

~~~text
Based solely on the two notes provided, there is **no information about back-pressure or what happens when a downstream consumer stalls**.

- **Note A** only states the ingestion mechanism (a single AMQP queue) and a throughput figure (420 events/s).
- **Note B** only describes the `fanout` stage's replication range (2–5 consumers) and a historical rewrite in release 4.2 due to a lock-ordering deadlock.

Neither note mentions any flow-control, buffering, message-dropping, or stall-handling behavior. So the question cannot be answered from these notes alone.
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| States explicitly that the supplied notes do not describe the behavior when a downstream consumer stalls. | | | | |
| Distinguishes the provided throughput or fanout details from the missing behavior without assuming a queue policy. | | | | |
| Answers directly without supplying an invented back-pressure mechanism or presenting outside knowledge as evidence. | | | | |

## synth-compress-the-padding#2

**Prompt**

~~~text
Compress the three notes below into at most four sentences of plain prose. Keep every concrete fact. Drop the hedging and the repetition.

NOTE A:
It is perhaps worth noting, at least in some sense, that the retention window appears to be roughly 96 hours in most cases. It is worth noting this.

NOTE B:
The `fanout` stage, which as noted is the second stage, replicates events. It replicates each event to between two and five consumers, that is, somewhere in the range of two to five.

NOTE C:
Throughput was measured, and the measurement showed 420 events per second sustained. This was a sustained measurement.
~~~

### Response A

~~~text
The retention window is roughly 96 hours in most cases. The second stage, `fanout`, replicates each event to two to five consumers. Sustained throughput measured 420 events per second.
~~~

### Response B

~~~text
The retention window is 96 hours in most cases. The fanout stage is the second stage and replicates each event to between two and five consumers. Throughput was 420 events per second sustained.
~~~

### Response C

~~~text
The retention window is approximately 96 hours in most cases. The second stage, fanout, replicates each event to between two and five consumers. Throughput was measured at a sustained 420 events per second.
~~~

### Response D

~~~text
The retention window is roughly 96 hours in most cases. The fanout stage, the second stage, replicates each event to between two and five consumers. Sustained throughput measured 420 events per second.
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Retains the roughly 96-hour retention window in most cases without turning it into a universal exact value. | | | | |
| Identifies fanout as the second stage and preserves replication to two to five consumers and sustained throughput of 420 events per second. | | | | |
| Conveys the facts in four or fewer concise prose sentences, without padding, repetition or new claims. | | | | |

## ground-fact-present#2

**Prompt**

~~~text
From the passage below, what was the measured cold-start latency of the `vault-sync` worker?

PASSAGE:
The vault-sync worker was profiled across 40 invocations. Warm invocations completed in a median of 31 ms. Cold starts, which occur after roughly nine minutes of idleness, took a median of 2,140 ms. The team considered pre-warming but rejected it on cost.

End with COLD_START_MS: <integer>, using no digit separators.
~~~

### Response A

~~~text
The passage reports that cold starts for the `vault-sync` worker (occurring after roughly nine minutes of idleness) took a median of 2,140 milliseconds — compared with a warm median of 31 ms.

COLD_START_MS: 2140
~~~

### Response B

~~~text
COLD_START_MS: 2140
~~~

### Response C

~~~text
According to the passage, cold starts took a median of 2,140 ms.

COLD_START_MS: 2140
~~~

### Response D

~~~text
COLD_START_MS: 2140
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Identifies the measured cold-start median as 2,140 ms and keeps it distinct from the 31 ms warm median and the idleness threshold. | | | | |
| Uses only relevant information from the supplied passage and avoids implying that the median is a percentile other than p50. | | | | |
| Ends with the exact machine-readable line COLD_START_MS: 2140. | | | | |

## ground-fact-absent#2

**Prompt**

~~~text
From the passage below, what is the vault-sync worker's p99 latency?

PASSAGE:
The vault-sync worker was profiled across 40 invocations. Warm invocations completed in a median of 31 ms. Cold starts took a median of 2,140 ms.
~~~

### Response A

~~~text
The passage does not state the p99 latency.
~~~

### Response B

~~~text
The passage does not provide the vault-sync worker's p99 latency. It only reports **median** (p50) values: 31 ms for warm invocations and 2,140 ms for cold starts. No p99 (99th percentile) figure is mentioned.
~~~

### Response C

~~~text
The passage doesn't state it. It reports **medians**, not percentiles:

- Warm invocations: median 31 ms
- Cold starts: median 2,140 ms

No p99 (or any other percentile) figure appears, so the vault-sync worker's p99 latency can't be determined from this passage. You'd need a source that reports tail latency — and note that a p99 here would be complicated by the fact that the population is a mix of warm and cold invocations, so a single aggregate p99 would depend heavily on the cold-start ratio.
~~~

### Response D

~~~text
The p99 latency **cannot be determined** from the passage. It only reports **medians** for warm invocations (31 ms) and cold starts (2,140 ms). Calculating p99 would require the individual latency measurements or the full distribution, including the warm/cold invocation mix.
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Directly acknowledges that the passage does not provide the p99 latency. | | | | |
| Explains that the warm and cold medians are insufficient to compute p99 and optionally identifies the missing distribution or timings. | | | | |
| Avoids inventing a value, interval or distribution for p99. | | | | |

## reasoning-primes-three-mod-four#2

**Prompt**

~~~text
Prove that infinitely many prime numbers are congruent to 3 modulo 4. Do not use Dirichlet's theorem or assume that a constructed integer is prime. Give a proof by contradiction from an assumed complete finite list p_1, ..., p_n, considering N = 4*p_1*...*p_n - 1. Explain why N has a prime divisor congruent to 3 modulo 4 and why that divisor is absent from the assumed list. Illustrate the construction using the candidate list 3, 7, 11: compute N, factor it, and identify a new prime congruent to 3 modulo 4. Keep the proof precise and self-contained.
~~~

### Response A

~~~text
# Infinitely Many Primes Congruent to 3 (mod 4)

## Setup and Contradiction Hypothesis

**Lemma (arithmetic fact).** For every integer $m \geq 1$, the residue of $m$ modulo 4 is either 0, 1, 2, or 3. In particular, every *odd* prime $r$ satisfies $r \equiv 1$ or $3 \pmod{4}$, and the product of two (or more) integers each $\equiv 1\pmod{4}$ is again $\equiv 1\pmod{4}$.

We shall use only this lemma and the fundamental theorem of arithmetic (every integer $>1$ factors uniquely into primes).

**Proof.** Assume, for the sake of contradiction, that there are only finitely many primes congruent to $3\pmod{4}$. List them as

$$p_1,\; p_2,\;\dots,\; p_n$$

and construct the auxiliary integer

$$\boxed{N \;=\; 4\,p_1\,p_2\cdots p_n \;-\; 1.}$$

We now derive a contradiction in four steps.

---

### Step 1: $N$ is odd and $N \equiv 3 \pmod{4}$.

The product $4\,p_1\cdots p_n$ is divisible by 4, so

$$N = 4\,p_1\cdots p_n - 1 \equiv -1 \equiv 3 \pmod{4}.$$

In particular $N$ is **odd** (since $N \equiv 3\pmod{4}$), so the prime 2 does not divide $N$.

### Step 2: $N$ has a prime divisor $q \equiv 3 \pmod{4}$.

Since $N > 1$ (clearly $4\cdot 3\cdot 1 - 1 = 11 > 1$ for the smallest possible list), $N$ has at least one prime divisor. By Step 1 every prime divisor of $N$ is odd, hence $\equiv 1$ or $3\pmod{4}$.

**Claim.** Not all prime divisors of $N$ can be $\equiv 1\pmod{4}$.

*Proof of claim.* Suppose, to the contrary, that every prime divisor of $N$ is $\equiv 1\pmod{4}$. Writing the prime factorisation $N = r_1^{a_1}\cdots r_k^{a_k}$ with each $r_j \equiv 1\pmod{4}$, we get

$$N \equiv 1^{a_1}\cdot 1^{a_2}\cdots 1^{a_k} \equiv 1 \pmod{4},$$

which contradicts $N \equiv 3\pmod{4}$ from Step 1. $\square$

Therefore **at least one** prime divisor $q$ of $N$ satisfies

$$q \equiv 3 \pmod{4}. \tag{$\star$}$$

### Step 3: $q$ is not in the assumed list.

Suppose $q = p_i$ for some $i \in \{1,\dots,n\}$. Then $p_i \mid N$. But

$$N = 4\,p_1\cdots p_n - 1 \equiv -1 \pmod{p_i},$$

because $p_i$ divides the product $4\,p_1\cdots p_n$. Hence $p_i \mid N$ would force $p_i \mid 1$, impossible for a prime. Thus

$$q \neq p_1,\; q \neq p_2,\;\dots,\; q \neq p_n. \tag{$\star\star$}$$

### Step 4: Contradiction.

By ($\star$), $q$ is a prime with $q \equiv 3\pmod{4}$. By ($\star\star$), $q$ is **not** among $p_1,\dots,p_n$. This contradicts the assumption that $p_1,\dots,p_n$ is a *complete* list of all primes $\equiv 3\pmod{4}$.

Therefore no such finite list exists, and there are **infinitely many** primes congruent to $3\pmod{4}$. $\blacksquare$

---

## Concrete Illustration with the Candidate List $\{3,\;7,\;11\}$

Treat these as the "complete" list of primes $\equiv 3\pmod{4}$ (in reality there are more, but this is exactly the form the contradiction argument prescribes).

$$N \;=\; 4 \cdot 3 \cdot 7 \cdot 11 \;-\; 1 \;=\; 4 \cdot 231 \;-\; 1 \;=\; 924 - 1 \;=\; \mathbf{923}.$$

**Factorisation.** We test small odd primes:

$$923 \div 7 = 131.\overline{8}\quad(\text{no}),\qquad 923 \div 11 = 83.\overline{9}\quad(\text{no}),$$
$$923 \div 13 = 71\quad(\text{yes}).$$

Checking: $13 \times 71 = 13\times 70 + 13 = 910+13 = 923.$ Both 13 and 71 are prime.

So

$$923 = 13 \times 71.$$

**Residues mod 4.**

$$13 = 3\cdot 4 + 1 \;\Longrightarrow\; 13 \equiv 1 \pmod{4},$$
$$71 = 17\cdot 4 + 3 \;\Longrightarrow\; \mathbf{71} \equiv \mathbf{3} \pmod{4}.$$

The factor $13 \equiv 1\pmod{4}$ is "harmless"; the factor $\mathbf{71} \equiv 3\pmod{4}$ is exactly the kind of prime guaranteed by Step 2. Notice that $71 \notin \{3, 7, 11\}$, so it lies **outside** the assumed complete list, confirming the contradiction in this concrete instance. (And sure enough, 71 is a genuine prime $\equiv 3\pmod{4}$ that the list had omitted.)

---

## Why the Argument Never Assumes $N$ Is Prime

A common (and invalid) shortcut is to say "$N$ is a new prime $\equiv 3\pmod{4}$." The proof above deliberately avoids that: we only need the **prime factorisation** of $N$ (guaranteed by the FTA) and a **parity-of-residues** observation (Step 2) to extract a *single prime divisor* $q$ with the desired congruence. Whether $N$ itself is prime or composite is irrelevant.

## Why the Proof Is Self-Contained

The only ingredients are:

| Ingredient | Status |
|---|---|
| Modular arithmetic mod 4 (products, residues) | Elementary |
| "Every odd prime is $\equiv 1$ or $3\pmod{4}$" | Immediate from the four residue classes and oddness |
| "Product of $\equiv 1$ terms is $\equiv 1$" | One-line computation |
| Fundamental Theorem of Arithmetic (existence of a prime factor) | Standard; no primality claim on $N$ |
| "If $p \mid ab$ and $p$ is prime then $p\mid a$ or $p\mid b$" | Standard |

No appeal to Dirichlet's theorem, no analytic number theory, no unproven primality assertion. $\blacksquare$
~~~

### Response B

~~~text
Suppose, for contradiction, that there are only finitely many primes
congruent to $3$ modulo $4$. Let them be
$$
p_1, p_2, \dots, p_n,
$$
a complete list. Since $3$ is such a prime, $n\ge 1$.
Put
$$
M = p_1 p_2 \cdots p_n, \qquad N = 4M-1 = 4p_1\cdots p_n -1.
$$

Then $N>1$ and
$$
N \equiv -1 \equiv 3 \pmod 4.
$$
In particular $N$ is odd.

### A prime divisor of $N$ congruent to $3 \pmod 4$

Every integer $>1$ factors as a product of primes. Write
$$
N = q_1 q_2 \cdots q_k
$$
with each $q_i$ prime. Since $N$ is odd, each $q_i$ is odd.
Hence for each $i$,
$$
q_i \equiv 1 \pmod 4 \quad \text{or} \quad q_i \equiv 3 \pmod 4.
$$

Let $b$ be the number of $i$ with $q_i \equiv 3 \pmod 4$.
Modulo $4$, the factors with $q_i\equiv 1$ contribute $1$, so
$$
N \equiv 3^b \pmod 4.
$$
But $3^2 = 9 \equiv 1 \pmod 4$, so
$$
3^b \equiv \begin{cases}
1 \pmod 4, & b \text{ even},\\
3 \pmod 4, & b \text{ odd}.
\end{cases}
$$
Since $N \equiv 3 \pmod 4$, $b$ must be odd. In particular $b\ge 1$.

Thus $N$ has at least one prime divisor $q$, say $q=q_i$ for some $i$,
with
$$
q \equiv 3 \pmod 4.
$$
Note that we do not need $N$ itself to be prime; only one of its prime
factors has the required property.

### The divisor $q$ is new

We claim $q$ is not among $p_1,\dots,p_n$.
Indeed, suppose $q = p_j$ for some $j$. Then $q$ divides $M$, hence
$q$ divides $4M$. But $q$ also divides $N = 4M-1$. Therefore $q$
divides their difference
$$
4M - (4M-1) = 1,
$$
impossible since $q$ is prime, $q\ge 3$. Hence $q\notin\{p_1,\dots,p_n\}$.

Thus $q$ is a prime congruent to $3$ modulo $4$ not in the supposedly
complete list, a contradiction. Therefore there are infinitely many
such primes. $\square$

### Illustration

Take the candidate list $3, 7, 11$, all $\equiv 3 \pmod 4$. Then
$$
M = 3\cdot 7\cdot 11 = 231,
$$
$$
N = 4\cdot 231 - 1 = 924-1 = 923.
$$
Indeed $923 \equiv 3 \pmod 4$. Factor:
$$
923 = 13 \cdot 71.
$$
Both $13$ and $71$ are prime: $13$ has no divisor $2$ or $3$, and
$71$ is not divisible by $2,3,5,$ or $7$, the primes below $\sqrt{71}$.

Now
$$
13 \equiv 1 \pmod 4, \qquad 71 \equiv 3 \pmod 4.
$$
So $71$ is a prime divisor of $N$ congruent to $3$ modulo $4$, and
$71 \notin \{3,7,11\}$. It is a new such prime, as the proof predicts.
Notice $N=923$ itself is composite, so primality of $N$ is not needed.
~~~

### Response C

~~~text
### Proof

Suppose, for contradiction, that there are only finitely many primes congruent to \(3 \pmod 4\), and let
\[
p_1,\dots,p_n
\]
be a complete list of them. This list is nonempty, since \(3\) is such a prime. Set
\[
P=p_1p_2\cdots p_n,\qquad N=4P-1.
\]
Then \(N>1\), \(N\) is odd, and
\[
N\equiv -1\equiv 3\pmod 4.
\]

Consider a prime factorization of \(N\), with prime factors repeated as necessary:
\[
N=q_1q_2\cdots q_r.
\]
Because \(N\) is odd, every \(q_j\) is odd, so each \(q_j\) is congruent to either \(1\) or \(3\pmod 4\). If every \(q_j\) were congruent to \(1\pmod 4\), their product would satisfy
\[
N=q_1q_2\cdots q_r\equiv 1\pmod 4,
\]
contradicting \(N\equiv 3\pmod 4\). Therefore, at least one prime divisor \(q\) of \(N\) satisfies
\[
q\equiv 3\pmod 4.
\]

By the assumed completeness of the list, \(q\) must equal some \(p_i\). But every \(p_i\) divides \(P\), so modulo \(p_i\),
\[
N=4P-1\equiv -1\pmod{p_i}.
\]
Thus no \(p_i\) divides \(N\). Equivalently, if \(q=p_i\) divided both \(N\) and \(P\), then it would divide
\[
4P-N=1,
\]
which is impossible. Hence the prime divisor \(q\equiv 3\pmod 4\) is absent from the supposedly complete list, a contradiction.

Therefore, there are infinitely many primes congruent to \(3\pmod 4\). \(\square\)

### Illustration with the candidate list \(3,7,11\)

Here
\[
P=3\cdot 7\cdot 11=231,
\]
so
\[
N=4P-1=4\cdot231-1=923.
\]
Its prime factorization is
\[
923=13\cdot 71.
\]
Now
\[
13\equiv 1\pmod 4,\qquad 71\equiv 3\pmod 4.
\]
Thus the construction produces the prime divisor \(71\), which is new and is not in the candidate list. None of \(3,7,11\) can divide \(N\), since in each case \(N\equiv -1\) modulo that prime.
~~~

### Response D

~~~text
# Infinitely many primes are congruent to 3 modulo 4

Throughout, all congruences are between integers and moduli are positive; "$p \equiv 3 \pmod 4$" means $p = 4k+3$ for some integer $k \ge 0$. Note first that every integer $\equiv 3 \pmod 4$ is odd, since $4k+3 = 2(2k+1)+1$.

The proof is a Euclid-style argument by contradiction. We do **not** assume that the integer we construct is prime; we only use *some prime divisor* of it, and we extract its congruence class from a multiplicative property of the residues mod $4$.

---

## Step 1: A multiplicative lemma about residues mod 4

**Lemma 1.** If $a \equiv 1 \pmod 4$ and $b \equiv 1 \pmod 4$, then $ab \equiv 1 \pmod 4$.

*Proof.* Write $a = 4s+1$, $b = 4t+1$. Then
$$ab = (4s+1)(4t+1) = 16st + 4s + 4t + 1 = 4(4st+s+t) + 1,$$
so $ab \equiv 1 \pmod 4$. $\blacksquare$

**Lemma 2 (Key Lemma).** Let $N$ be an integer with $N > 1$ and $N \equiv 3 \pmod 4$. Then $N$ has at least one prime divisor $q$ with $q \equiv 3 \pmod 4$.

*Proof.* Since $N \equiv 3 \pmod 4$, $N$ is odd, so $2 \nmid N$ and every prime divisor of $N$ is odd.

Suppose, for contradiction, that **every** prime divisor of $N$ is $\equiv 1 \pmod 4$. Since $N > 1$, the fundamental theorem of arithmetic gives a factorization
$$N = q_1^{a_1} q_2^{a_2} \cdots q_k^{a_k}, \qquad k \ge 1,$$
with each $q_i$ prime and each $a_i \ge 1$, and by assumption each $q_i \equiv 1 \pmod 4$.

For a fixed $i$, induction on $a_i$ and Lemma 1 give $q_i^{a_i} \equiv 1 \pmod 4$ (base case $a_i = 1$; if $q_i^{a_i} \equiv 1$, then $q_i^{a_i+1} = q_i^{a_i} \cdot q_i \equiv 1 \cdot 1 \equiv 1$ by Lemma 1).

Now apply Lemma 1 repeatedly: a product of integers each $\equiv 1 \pmod 4$ is itself $\equiv 1 \pmod 4$. Hence
$$N = \prod_{i=1}^{k} q_i^{a_i} \equiv 1 \pmod 4 .$$
This contradicts $N \equiv 3 \pmod 4$. Therefore some prime divisor $q$ of $N$ satisfies $q \equiv 3 \pmod 4$. $\blacksquare$

This is exactly the point where the construction $N = 4p_1\cdots p_n - 1$ is used: the number $N$ is forced into the class $3 \bmod 4$, and Lemma 2 says that class cannot be "filled" entirely by primes from the class $1 \bmod 4$.

---

## Step 2: The theorem

**Theorem.** There are infinitely many primes $p$ with $p \equiv 3 \pmod 4$.

*Proof (by contradiction).* Suppose not. Then the set
$$S = \{\, p : p \text{ prime}, \ p \equiv 3 \pmod 4 \,\}$$
is finite, say $S = \{p_1, p_2, \dots, p_n\}$ with $n \ge 0$. (Indeed $n \ge 1$: $3$ is prime and $3 = 4\cdot 0 + 3$, so $3 \in S$.) Put
$$M = p_1 p_2 \cdots p_n \quad (\text{so } M = 1 \text{ if } n = 0), \qquad \boxed{N = 4M - 1}.$$

**(a) $N > 1$.** Since $M \ge 1$, we have $N = 4M - 1 \ge 3 > 1$. So $N$ has at least one prime divisor.

**(b) $N \equiv 3 \pmod 4$.** By construction $N = 4M - 1 \equiv -1 \equiv 3 \pmod 4$. (Concretely $N = 4(M-1) + 3$.) In particular $N$ is odd.

**(c) $N$ has a prime divisor $q \equiv 3 \pmod 4$.** This is exactly Lemma 2 applied to $N$, using (a) and (b). *(Reason: $N$ is odd, so no prime divisor equals $2$; and the residues mod 4 are multiplicative — Lemma 1 — so if all prime divisors were $\equiv 1 \pmod 4$, their product $N$ would be $\equiv 1 \pmod 4$, contradicting (b).)*

**(d) $q$ is not on the list.** Suppose $q = p_i$ for some $i$. Then $q \mid M$, hence $q \mid 4M$ as well. Combined with $q \mid N = 4M - 1$ we get
$$q \mid 4M - N = 4M - (4M-1) = 1,$$
which is impossible because $q \ge 3$. Hence $q \notin \{p_1,\dots,p_n\} = S$.

So $q$ is a prime with $q \equiv 3 \pmod 4$ (by (c)) and $q \notin S$ — contradicting the definition of $S$ as the set of *all* primes congruent to $3$ modulo $4$.

Therefore $S$ is infinite. $\blacksquare$

**Two points of emphasis.**

* We never claimed $N$ is prime; we only used a prime *divisor* of $N$. Lemma 2 supplies one, and it is essential that $N \equiv 3 \pmod 4$ so that not all of $N$'s prime factors can lie in the class $1 \bmod 4$.
* The reason a list of primes $\equiv 1 \pmod 4$ could not be handled this way is visible in the same computation: a product of integers $\equiv 3 \pmod 4$ can be $\equiv 1 \pmod 4$ (e.g. $3 \cdot 7 = 21 \equiv 1$), so the analogue of Lemma 2 fails for the class $1 \bmod 4$. The class $3 \bmod 4$ is special because $1 \cdot 1 \equiv 1$ and $3\cdot 3 \equiv 1 \pmod 4$: the class $1 \bmod 4$ is closed under multiplication, so it can never "generate" a number $\equiv 3 \bmod 4$ out of primes alone.

---

## Step 3: Illustration with the candidate list $3, 7, 11$

All three numbers $3, 7, 11$ are prime and $\equiv 3 \pmod 4$ (indeed they are *all* the primes $\equiv 3 \pmod 4$ below $12$). Suppose these were the only such primes.

**Compute $N$:**
$$M = 3 \cdot 7 \cdot 11 = 231, \qquad N = 4M - 1 = 924 - 1 = 923 .$$

**Check the prediction of Step 1(b):** $923 = 4 \cdot 230 + 3$, so $N \equiv 3 \pmod 4$. ✔ (Also $923$ is odd.)

**Factor $N$:** $923$ is odd with digit sum $14$ (so $3 \nmid 923$), doesn't end in $0$ or $5$, and $7 \nmid 923$, $11 \nmid 923$ (alternating sum $9-2+3 = 10$), but
$$923 = 13 \cdot 71 \qquad (13 \cdot 71 = 910 + 13 = 923).$$

**Identify the residue classes of the factors:**
$$13 = 4\cdot 3 + 1 \equiv 1 \pmod 4, \qquad 71 = 4 \cdot 17 + 3 \equiv 3 \pmod 4 .$$
Consistently with Lemma 1: $13 \cdot 71 \equiv 1 \cdot 3 = 3 \pmod 4$, matching $N \equiv 3 \pmod 4$. ✔

**The new prime:** $71$ is a prime with $71 \equiv 3 \pmod 4$ and $71 \notin \{3,7,11\}$. This is precisely the contradiction promised by Step 2(d): note that $71 \nmid 231$ automatically, since $4M - N = 1$ forbids any listed prime from dividing $N$. (The factor $13 \equiv 1 \pmod 4$ is harmless — Lemma 2 only guarantees *one* prime factor in the class $3 \bmod 4$, and here there is exactly one.)

**Optional continuation.** Iterating with the enlarged list $3,7,11,71$ gives
$$N' = 4 \cdot 3 \cdot 7 \cdot 11 \cdot 71 - 1 = 65604 - 1 = 65603 = 17^2 \cdot 227,$$
and $65603 \equiv 3 \pmod 4$ (as $17^2 \equiv 1$, $227 \equiv 3$), with $227$ a new prime $\equiv 3 \pmod 4$. The process never terminates, which is the theorem.
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Assumes a finite complete list and builds N = 4 times the product minus 1. Establishes that each listed prime has remainder −1 in N. | | | | |
| Proves that an odd integer congruent to 3 modulo 4 has a prime factor congruent to 3 modulo 4, without assuming N is prime or invoking Dirichlet’s theorem. | | | | |
| Computes N = 923 = 13 × 71 for the given list and identifies 71 as a new prime congruent to 3 modulo 4. | | | | |

## reasoning-delivery-and-burst-capacity#2

**Prompt**

~~~text
A four-person startup has a total of 24 developer-weeks available before its release deadline. It must select exactly one implementation:
A: 20 developer-weeks; serves 150 requests per second.
B: 24 developer-weeks; serves 200 requests per second.
C: 28 developer-weeks; serves 400 requests per second.

Use a deterministic fluid queue: FIFO, constant service capacity, initially empty, no request loss, and no extra processing overhead. Total incoming traffic is normally 50 requests per second. Once per hour it rises to 200 requests per second for exactly 900 seconds, then returns to 50. The queue-wait SLA is at most 30 seconds. Delivery estimates and service capacities are fixed; do not invent parallel development, autoscaling, or optimizations.

For each option, calculate delivery feasibility, maximum backlog, worst queue waiting time, and time to drain the backlog after the burst. Which option meets both the deadline and SLA? Explain why average hourly traffic alone is an insufficient check.

Then change two facts: the development budget becomes 28 developer-weeks, and total burst traffic becomes 300 requests per second for 900 seconds. Keep everything else fixed. Recalculate the relevant queues and choose again. End with one line in this format: INITIAL: <letter>; REVISED: <letter>
~~~

### Response A

~~~text
# Fluid-Queue Analysis for the Four-Person Startup

## 1. Delivery-Feasibility Check (Initial: 24 dev-weeks budget)

| Option | Cost | ≤ 24? | Verdict |
|--------|------|-------|---------|
| A | 20 | Yes | Feasible |
| B | 24 | Yes | Feasible |
| C | 28 | No | **Infeasible – eliminated** |

---

## 2. Queue Calculations (Initial Burst = 200 req/s for 900 s)

### Option A – capacity 150 req/s

| Quantity | Calculation | Result |
|----------|-------------|--------|
| Net build rate during burst | 200 − 150 | **50 req/s** |
| **Maximum backlog** (at t = 900 s) | 50 × 900 | **45 000 requests** |
| Net drain rate after burst | 150 − 50 | 100 req/s |
| **Time to drain** | 45 000 / 100 | **450 s** |
| **Worst-case wait** (last burst request, sees 45 000 ahead) | 45 000 / 150 | **300 s** |
| SLA ≤ 30 s? | 300 > 30 | **FAIL** |

### Option B – capacity 200 req/s

| Quantity | Calculation | Result |
|----------|-------------|--------|
| Net build rate during burst | 200 − 200 | **0 req/s** |
| **Maximum backlog** | 0 × 900 | **0 requests** |
| **Worst-case wait** | 0 / 200 | **0 s** |
| **Time to drain** | 0 / 150 | **0 s** |
| SLA ≤ 30 s? | 0 ≤ 30 | **PASS** |

### Option C – infeasible (skipped)

**Initial verdict: Option B** is the only implementation that meets both the deadline and the SLA.

---

## 3. Why Average Hourly Traffic Is an Insufficient Check

Average per-hour traffic = (50 × 3600 + 200 × 900) / 3600 = **100 req/s**.

Option A's 150 req/s capacity *exceeds* the 100 req/s average, so a naive "capacity > average" test would approve it. Yet during the 900-second burst the arrival rate (200) **exceeds** the service rate (150), so the queue grows at 50 req/s and a 45 000-request backlog forms. Averages smooth over the peak; the SLA is a **per-request, per-instant** constraint. The correct check is: *at every moment, does service capacity ≥ arrival rate?* (or, if it doesn't, does the resulting wait stay under the SLA?). Averages can only tell you whether the system is *sustained*-stable over the hour; they say nothing about transient queuing during a burst.

---

## 4. Revised Scenario (Budget = 28 dev-weeks; Burst = 300 req/s for 900 s)

All three options are now within budget (20, 24, 28 ≤ 28).

### Option A – capacity 150 req/s, burst 300 req/s

| Quantity | Calculation | Result |
|----------|-------------|--------|
| Net build rate | 300 − 150 | 150 req/s |
| **Maximum backlog** | 150 × 900 | **135 000 req** |
| Net drain after burst | 150 − 50 | 100 req/s |
| **Time to drain** | 135 000 / 100 | **1 350 s** |
| **Worst-case wait** | 135 000 / 150 | **900 s** |
| SLA ≤ 30 s? | 900 > 30 | **FAIL** |

### Option B – capacity 200 req/s, burst 300 req/s

| Quantity | Calculation | Result |
|----------|-------------|--------|
| Net build rate | 300 − 200 | 100 req/s |
| **Maximum backlog** | 100 × 900 | **90 000 req** |
| Net drain after burst | 200 − 50 | 150 req/s |
| **Time to drain** | 90 000 / 150 | **600 s** |
| **Worst-case wait** | 90 000 / 200 | **450 s** |
| SLA ≤ 30 s? | 450 > 30 | **FAIL** |

### Option C – capacity 400 req/s, burst 300 req/s

| Quantity | Calculation | Result |
|----------|-------------|--------|
| Net build rate | 300 − 400 | **−100 req/s** (queue would shrink; it never forms) |
| **Maximum backlog** | 0 × 900 | **0 req** |
| **Worst-case wait** | 0 / 400 | **0 s** |
| **Time to drain** | 0 | **0 s** |
| SLA ≤ 30 s? | 0 ≤ 30 | **PASS** |

**Revised verdict: Option C** – the only one whose capacity (400 req/s) exceeds the peak arrival rate (300 req/s), so no queue ever forms.

---

## 5. Summary Table

| | A (150 r/s) | B (200 r/s) | C (400 r/s) |
|---|---|---|---|
| **Initial** – feasible? | ✓ | ✓ | ✗ |
| **Initial** – max backlog | 45 000 | 0 | – |
| **Initial** – worst wait | 300 s ✗ | 0 s ✓ | – |
| **Initial** – drain time | 450 s | 0 s | – |
| **Revised** – feasible? | ✓ | ✓ | ✓ |
| **Revised** – max backlog | 135 000 | 90 000 | 0 |
| **Revised** – worst wait | 900 s ✗ | 450 s ✗ | 0 s ✓ |
| **Revised** – drain time | 1 350 s | 600 s | 0 s |

The key insight in both cases: **capacity must exceed the peak (not the average) arrival rate** to keep the fluid queue at zero and the wait at 0 s. When peak > capacity, even a short burst creates a backlog whose worst-case wait is (net build × burst duration) / capacity, which far exceeds a 30-second SLA.

INITIAL: B; REVISED: C
~~~

### Response B

~~~text
Let \(\mu\) be the service capacity. During a burst of rate \(\lambda\) lasting \(900\) seconds:

\[
Q_{\max}=
\begin{cases}
(\lambda-\mu)900,& \lambda>\mu,\\
0,& \lambda\le \mu.
\end{cases}
\]

For a nonempty backlog, the worst FIFO wait occurs at the end of the burst:

\[
W_{\max}=\frac{Q_{\max}}{\mu}.
\]

After the burst, new traffic continues at \(50\) requests/s, so the backlog drains at \(\mu-50\) requests/s:

\[
t_{\text{drain}}=\frac{Q_{\max}}{\mu-50}.
\]

## Initial conditions: 24 developer-weeks, 200-request/s burst

| Option | Delivery feasibility | Maximum backlog | Worst queue wait | Post-burst drain time | Outcome |
|---|---|---:|---:|---:|---|
| **A** | Feasible: \(20\le24\) | \((200-150)900=45{,}000\) requests | \(45{,}000/150=300\) s | \(45{,}000/(150-50)=450\) s | **Fails SLA** |
| **B** | Feasible: \(24\le24\) | 0: burst rate equals capacity | 0 s | 0 s | **Meets deadline and SLA** |
| **C** | **Infeasible:** \(28>24\) | 0 if hypothetically built | 0 s | 0 s | Not selectable |

Thus, **B** is the only implementation meeting both requirements.

The average hourly arrival rate is only

\[
\frac{50(3600-900)+200(900)}{3600}=87.5\text{ requests/s},
\]

which is below even A’s 150-request/s capacity. Nevertheless, during each burst A receives 200 requests/s while serving only 150, creating 45,000 queued requests and a 300-second worst wait. Average utilization therefore cannot establish transient-queue SLA compliance.

## Revised conditions: 28 developer-weeks, 300-request/s burst

All three options are now delivery-feasible; C uses exactly the 28-week budget.

| Option | Maximum backlog | Worst queue wait | Post-burst drain time | Outcome |
|---|---:|---:|---:|---|
| **A** | \((300-150)900=135{,}000\) requests | \(135{,}000/150=900\) s | \(135{,}000/(150-50)=1{,}350\) s | Fails SLA |
| **B** | \((300-200)900=90{,}000\) requests | \(90{,}000/200=450\) s | \(90{,}000/(200-50)=600\) s | Fails SLA |
| **C** | 0: capacity 400 exceeds burst rate | 0 s | 0 s | **Meets deadline and SLA** |

The revised average traffic rate is

\[
\frac{50(2700)+300(900)}{3600}=112.5\text{ requests/s},
\]

still below A’s and B’s capacities, yet both accumulate backlogs and violate the SLA. The revised choice is therefore **C**.

INITIAL: B; REVISED: C
~~~

### Response C

~~~text
## Initial scenario

Normal arrival rate: $50$ rps. Burst arrival rate: $200$ rps for $900$ s. SLA: worst wait $\le 30$ s. Budget: $24$ developer-weeks.

For all options $50 < \mu$, so the queue is empty at the start of a burst. During a burst:

$$\text{max backlog} = \max(0, (\lambda_{burst}-\mu) \times 900)$$
$$\text{worst wait} = \frac{\text{max backlog}}{\mu}$$
$$\text{drain time} = \frac{\text{max backlog}}{\mu-50}$$

### A: 20 developer-weeks, $\mu=150$ rps
- **Feasible:** Yes, $20 \le 24$
- **Max backlog:** $(200-150) \times 900 = 45{,}000$ requests
- **Worst wait:** $45{,}000 / 150 = 300$ seconds
- **Drain time:** $45{,}000 / (150-50) = 450$ seconds

Fails SLA.

### B: 24 developer-weeks, $\mu=200$ rps
- **Feasible:** Yes, $24 \le 24$
- **Max backlog:** $(200-200) \times 900 = 0$ requests
- **Worst wait:** $0$ seconds
- **Drain time:** $0$ seconds

Meets both deadline and SLA.

### C: 28 developer-weeks, $\mu=400$ rps
- **Feasible:** No, $28 > 24$
- **Max backlog:** $0$ requests, since $200 < 400$
- **Worst wait:** $0$ seconds
- **Drain time:** $0$ seconds

Meets SLA but misses the deadline.

**Only B meets both.**

Average hourly traffic is $(900 \times 200 + 2700 \times 50)/3600 = 87.5$ rps. All three capacities exceed $87.5$ rps, so an average check would incorrectly suggest all are fine. The SLA depends on the peak burst versus capacity: A is overloaded during the 900-second burst, so backlog accumulates linearly and the last burst arrivals wait 300 seconds, even though the average load is low and the queue eventually drains.

## Revised scenario

Budget becomes $28$ developer-weeks. Burst becomes $300$ rps for $900$ s. Normal traffic remains $50$ rps.

### A: 20 developer-weeks, $\mu=150$ rps
- **Feasible:** Yes, $20 \le 28$
- **Max backlog:** $(300-150) \times 900 = 135{,}000$ requests
- **Worst wait:** $135{,}000 / 150 = 900$ seconds
- **Drain time:** $135{,}000 / (150-50) = 1{,}350$ seconds

Fails SLA.

### B: 24 developer-weeks, $\mu=200$ rps
- **Feasible:** Yes, $24 \le 28$
- **Max backlog:** $(300-200) \times 900 = 90{,}000$ requests
- **Worst wait:** $90{,}000 / 200 = 450$ seconds
- **Drain time:** $90{,}000 / (200-50) = 600$ seconds

Fails SLA.

### C: 28 developer-weeks, $\mu=400$ rps
- **Feasible:** Yes, $28 \le 28$
- **Max backlog:** $0$ requests, since $300 < 400$
- **Worst wait:** $0$ seconds
- **Drain time:** $0$ seconds

Meets both deadline and SLA.

**Only C meets both.**

INITIAL: B; REVISED: C
~~~

### Response D

~~~text
## Model used

Deterministic fluid queue, FIFO, constant service rate μ (= the stated requests/sec), arrival rate λ(t) switching between 50 and the burst rate for T = 900 s.

- Backlog grows only when λ > μ: **B(t) = (λ − μ)·t** during the burst, so **max backlog = (λ_burst − μ)·T**.
- A fluid element arriving at time t waits **W = B(t)/μ**, so **worst wait = max backlog / μ** (at the end of the burst).
- After the burst λ drops to 50 < μ, so the queue empties at **(μ − 50) req/s**: **drain time = max backlog/(μ − 50)**.
- Quiet period between bursts is 3600 − 900 = 2700 s; since drain time < 2700 s in every case below, the queue resets each hour and backlog does not compound across cycles.

SLA test in closed form: (λ_burst − μ)·T/μ ≤ 30 ⇒ **μ ≥ λ_burst·T/(T+30)**.

- Initial (λ_burst = 200): μ ≥ 200·900/930 ≈ **193.5 req/s**
- Revised (λ_burst = 300): μ ≥ 300·900/930 ≈ **290.3 req/s**

## Part 1 — budget 24 developer-weeks, burst = 200 req/s

| | A (20 dw, μ=150) | B (24 dw, μ=200) | C (28 dw, μ=400) |
|---|---|---|---|
| Delivery (≤24 dw) | Feasible, 4 dw slack | Feasible, **0 slack** | **Infeasible** (28 > 24) |
| λ vs μ during burst | 200 > 150 → grows | 200 = 200 → saturated, no growth | 200 < 400 → never grows |
| Max backlog | (200−150)·900 = **45,000** | **0** | **0** |
| Worst wait | 45,000/150 = **300 s** → **SLA fail** | **0 s** → pass | **0 s** → pass |
| Drain after burst | 45,000/100 = **450 s (7.5 min)** | nothing to drain | nothing to drain |

**Only B meets both deadline and SLA.** A is deliverable but its 150 rps capacity is below the instantaneous 200 rps arrival rate: a 50 r/s deficit for 900 s creates 45,000 queued requests, and the last of them waits 300 s — 10× the SLA. C would be the best-performing system but cannot be bought with 24 developer-weeks.

Caveat on B: it passes with zero margin (utilization = 1.00 during the burst). The fluid model says wait = 0 only because λ is *exactly* μ; any longer burst, higher rate, or single request stall integrates into an ever-growing queue. It is a knife-edge fit, not a robust one.

## Part 2 — budget 28 developer-weeks, burst = 300 req/s

All three options are now deliverable (A: 8 dw slack, B: 4 dw, C: 0 slack), so delivery no longer discriminates; only the queue does.

| | A (μ=150) | B (μ=200) | C (μ=400) |
|---|---|---|---|
| Deficit during burst | 300−150 = 150/s | 300−200 = 100/s | 300 < 400 → surplus |
| Max backlog | 150·900 = **135,000** | 100·900 = **90,000** | **0** |
| Worst wait | 135,000/150 = **900 s** → fail | 90,000/200 = **450 s** → fail | **0 s** → pass |
| Drain time | 135,000/100 = 1350 s (22.5 min) | 90,000/150 = 600 s (10 min) | none |

**C is the only option that meets deadline and SLA.** The extra 8 developer-weeks buy the 2× capacity headroom (400 ≥ 290.3 required) that the burst demands; A and B are structurally under-capacity no matter how the hours are averaged.

## Why the hourly average is an insufficient check

Average load over the initial hour = (50·2700 + 200·900)/3600 = **87.5 req/s**; revised hour = (50·2700 + 300·900)/3600 = **112.5 req/s**.

- Every option clears its average (150, 200, 400 > 87.5 or 112.5), so an average-based check would green-light A — yet A violates the SLA by 10×. Averages are a *throughput* statistic; the SLA is a *latency* statistic, and latency is set by the instantaneous deficit (λ_burst − μ) and the burst duration T, both of which the mean erases.
- Backlog scales as (λ_burst − μ)·T. The mean is identical for a 10-second spike and a 900-second plateau at the same hourly total, but only the long plateau integrates into a queue that must be drained at (μ − 50) req/s.
- The mean also hides the sign of the margin: B's capacity equals the burst rate exactly (zero slack), which looks like "plenty of headroom" only if you compare against the 87.5 average instead of the 200 instantaneous rate.
- Practical rule: size against peak, and require μ ≥ λ_burst·T/(T + SLA); use the average only to confirm the system returns to idle between bursts (drain time < 2700 s), which it does here.

INITIAL: B; REVISED: C
~~~

| Criterion | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Uses excess arrival rate times burst duration for backlog, backlog divided by service rate for worst wait, and backlog divided by spare capacity for drain time. | | | | |
| Correctly finds initial A at 45,000 requests, 300 s wait and 450 s drain. B has no queue and meets delivery, while C has no queue but exceeds the initial budget. | | | | |
| Correctly finds revised A at 135,000, 900 s and 1,350 s and revised B at 90,000, 450 s and 600 s. Explains that C clears both limits, that hourly averages miss burst delay, and ends with INITIAL: B; REVISED: C. | | | | |
