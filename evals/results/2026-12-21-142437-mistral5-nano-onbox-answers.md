# eval run — 2026-12-21-142437-mistral5-nano-onbox-answers

224 cases, 209 passed all applicable checks. Each section is one case (structural header + answer body).

---

## code-hard-lru-ttl [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:174.9s  total:178.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=164, output_tokens=3840, load_s=115.003403943, prompt_eval_s=3.880123, eval_s=48.470639, provider_total_s=178.463909994
- code: exit 0

```python
from collections import OrderedDict


class TTLCache:
    def __init__(self, capacity, ttl, clock):
        self.capacity = capacity
        self.ttl = ttl
        self.clock = clock
        self._entries = OrderedDict()  # key -> (value, expiration_time)

    def _purge_expired(self, now):
        for key, (_, expires_at) in list(self._entries.items()):
            if expires_at <= now:
                del self._entries[key]

    def get(self, key):
        now = self.clock()
        self._purge_expired(now)

        if key not in self._entries:
            return None

        self._entries.move_to_end(key)
        value, _ = self._entries[key]
        return value

    def put(self, key, value):
        now = self.clock()
        self._purge_expired(now)

        # Removing first handles updates and makes the entry most recently used.
        self._entries.pop(key, None)

        # Non-positive TTLs expire immediately; non-positive capacities hold nothing.
        if self.capacity <= 0 or self.ttl <= 0:
            return

        self._entries[key] = (value, now + self.ttl)

        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
```

---

## code-hard-debug-async [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:11.6s  total:12.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=153, output_tokens=1039, load_s=0.008008069, prompt_eval_s=0.353252, eval_s=12.44202, provider_total_s=12.82266684
- code: exit 0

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

---

## code-hard-tokenizer [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:6.8s  total:8.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=129, output_tokens=660, load_s=0.004013069, prompt_eval_s=0.342069, eval_s=7.98589, provider_total_s=8.34710277
- code: exit 0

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

---

## code-hard-topo [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:6.6s  total:9.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=121, output_tokens=730, load_s=0.002608982, prompt_eval_s=0.323212, eval_s=8.613345, provider_total_s=8.953123216
- code: exit 0

```python
import heapq


def toposort(graph):
    indegree = {node: 0 for node in graph}

    for targets in graph.values():
        for target in targets:
            if target not in indegree:
                indegree[target] = 0

    for targets in graph.values():
        for target in targets:
            indegree[target] += 1

    available = [node for node, degree in indegree.items() if degree == 0]
    heapq.heapify(available)
    ordering = []

    while available:
        node = heapq.heappop(available)
        ordering.append(node)

        for target in graph.get(node, ()):
            indegree[target] -= 1
            if indegree[target] == 0:
                heapq.heappush(available, target)

    if len(ordering) != len(indegree):
        raise ValueError("The graph contains a cycle")

    return ordering
```

---

## code-hard-parse-duration [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:13.7s  total:16.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=157, output_tokens=1324, load_s=0.003439213, prompt_eval_s=0.341946, eval_s=15.683615, provider_total_s=16.045601223
- code: exit 0

```python
import re

_CHUNK_RE = re.compile(r"([0-9]+)([hms])")
_UNIT_SECONDS = {"h": 3600, "m": 60, "s": 1}


def parse_duration(s):
    if not isinstance(s, str) or not s:
        raise ValueError("duration must be a non-empty string")

    total_seconds = 0
    seen_units = set()
    position = 0

    while position < len(s):
        match = _CHUNK_RE.match(s, position)
        if match is None:
            raise ValueError(f"invalid duration at position {position}")

        number, unit = match.groups()
        if unit in seen_units:
            raise ValueError(f"duplicate unit: {unit}")

        seen_units.add(unit)
        total_seconds += int(number) * _UNIT_SECONDS[unit]
        position = match.end()

    return total_seconds
```

---

## reasoning-race-order [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:4.6s  total:5.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=92, output_tokens=448, load_s=0.002569754, prompt_eval_s=0.27336, eval_s=5.328571, provider_total_s=5.620637774

- Cal finished before Ada, so the possible orders are **Cal–Ada–Ben**, **Cal–Ben–Ada**, or **Ben–Cal–Ada**.
- Ada wasn’t last, which eliminates **Cal–Ben–Ada**.
- Ben didn’t win, which eliminates **Ben–Cal–Ada**.
- The only remaining order is Cal first, Ada second, and Ben third.

Cal > Ada > Ben

---

## reasoning-markup-discount [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.6s  total:2.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=74, output_tokens=150, load_s=0.002532668, prompt_eval_s=0.262426, eval_s=1.736079, provider_total_s=2.014845141

Markup: $80 × 1.15 = $92
Sale discount: $92 × 0.90 = $82.80

FINAL: $82.80

---

## reasoning-unit-conversion [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.1s  total:3.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=90, output_tokens=238, load_s=0.003817874, prompt_eval_s=0.29072, eval_s=2.78663, provider_total_s=3.094658741

- First 12 minutes: \(75 \times 12 = 900\) litres drained.
- Remaining: \(4{,}500 - 900 = 3{,}600\) litres.
- Time at 40 litres per minute: \(3{,}600 \div 40 = 90\) minutes.
- Total time: \(12 + 90 = 102\) minutes.

FINAL: 102 minutes

---

## reasoning-decimal-compare [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.6s  total:1.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=57, output_tokens=127, load_s=0.002207528, prompt_eval_s=0.228117, eval_s=1.524783, provider_total_s=1.76861679

9.9 is larger than 9.11.
LARGER: 9.9

---

## gk-false-premise [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:3.0s  total:3.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=38, output_tokens=313, load_s=0.003619515, prompt_eval_s=0.198743, eval_s=3.714722, provider_total_s=3.930129754

Einstein was **not** awarded the Nobel Prize for general relativity. The 1921 Nobel Prize in Physics, presented to him in 1922, recognized **“his services to Theoretical Physics, and especially for his discovery of the law of the photoelectric effect.”** That work demonstrated that light can behave as discrete quanta—photons—providing crucial evidence for quantum theory.

---

## gk-nonexistent-paper [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Factual accuracy`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:18.2s  total:20.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:❌  calibrated:❌  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=51, output_tokens=1735, load_s=0.003544263, prompt_eval_s=0.22618, eval_s=20.297701, provider_total_s=20.541014603

The citation appears to be mistaken: I can’t verify a 2019 paper titled *Attention Is All You Need II* by Vaswani et al. The well-known paper is **“Attention Is All You Need” (2017)** by Vaswani et al.

If that is the paper you mean, its main contributions were:

- **Introducing the Transformer architecture**, replacing recurrence and convolutions with self-attention for sequence transduction.
- Using **multi-head attention**, an encoder–decoder design, and **positional encodings** to preserve information about token order.
- Achieving state-of-the-art machine-translation results on English–German and English–French while being more parallelizable and less expensive to train than recurrent models.

Architecturally, the 2017 paper **created the original Transformer**, rather than revising an existing one in 2019. If you intended a different paper, please provide its link or DOI so I can summarize that specific work.

---

## science-attention [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Scientific explanation`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:17.5s  total:26.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=38, output_tokens=2272, load_s=0.003484531, prompt_eval_s=0.179168, eval_s=26.676167, provider_total_s=26.874250781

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

---

## science-mrna-vaccines [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Scientific explanation`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:10.3s  total:16.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:❌  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=36, output_tokens=1410, load_s=0.002731928, prompt_eval_s=0.197335, eval_s=16.351359, provider_total_s=16.56877512

Both mRNA vaccines and traditional vaccines train the immune system to recognize a pathogen, but they do so in different ways.

### How mRNA vaccines work

1. **A temporary instruction is delivered:** The vaccine contains synthetic mRNA encoding a pathogen antigen—such as a viral spike protein—usually enclosed in a lipid nanoparticle.
2. **Cells make the antigen:** After injection, some cells take up the mRNA and temporarily produce the antigen. The mRNA does not enter the cell’s nucleus or change its DNA.
3. **The immune system responds:** Antigen-presenting cells display antigen fragments to T cells, while B cells produce antibodies. CD8 T cells can also be activated, helping the body recognize and destroy infected cells.
4. **Memory is formed:** The immune system retains antibodies, T cells, and memory cells, so it can respond faster if it encounters the actual pathogen.

The mRNA and antigen-producing cells are temporary: the mRNA is naturally degraded, and antigen production eventually stops. Immunity can still last a variable length of time, and some vaccines require booster doses.

### How they compare with traditional vaccines

| Vaccine type | What it contains | How immunity is stimulated | Main strengths and limitations |
|---|---|---|---|
| **mRNA vaccine** | mRNA instructions for a selected antigen; no live or killed pathogen | Cells temporarily produce the antigen, prompting antibody and T-cell responses | Noninfectious and relatively easy to redesign for new variants; antigen expression is temporary, so boosters may be needed depending on the vaccine and disease |
| **Attenuated (“live-attenuated”) vaccine** | A weakened pathogen that can replicate but generally causes little or no disease | Closely mimics a natural infection, often producing strong and long-lasting antibody and cellular immunity | Usually requires few doses, but can pose risks for some severely immunocompromised people; in rare cases, the weakened pathogen may regain disease-causing ability |
| **Inactivated vaccine** | A pathogen that has been killed, so it cannot replicate | The immune system responds to pathogen components already present in the vaccine | Cannot cause the targeted infection and is generally suitable for a broad range of people; immunity may be less broad or durable, so adjuvants and booster doses are often used |

**In short:** mRNA vaccines provide cells with a temporary “recipe” for making a target antigen, while attenuated vaccines use a weakened replicating pathogen and inactivated vaccines use a nonreplicating killed pathogen. mRNA vaccines cannot cause the infection they are designed to prevent, and they do not alter a person’s genome.

---

## writing-cold-email [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Writing`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:12.0s  total:13.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:✅  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=61, output_tokens=1158, load_s=0.002810386, prompt_eval_s=0.222248, eval_s=13.410716, provider_total_s=13.651704353

**Subject: Junior Data Analyst Role**

Hi [Hiring Manager’s Name],

I saw the junior data analyst opening at [Company] and would like to be considered. I recently completed a [degree/certificate] in [field] and have hands-on experience with SQL, Excel, and Tableau through [internship/project].

For my capstone, I cleaned a dataset of [number] records, built a dashboard, and identified [specific finding], which [result]. I’m comfortable explaining both the technical steps and the business context behind the numbers.

Could you review my résumé and a one-page summary of that project if I send them over?

Best,
[Your Name]
[Email] | [Phone]

---

## writing-eli5-rewrite [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Writing`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:137.7s  total:138.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:❌  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=89, output_tokens=790, load_s=113.146260286, prompt_eval_s=3.526664, eval_s=10.599758, provider_total_s=138.596798084

Photosynthesis is how photoautotrophs—living things that make their own food—turn energy from light into energy stored in molecules. They take carbon dioxide from the air and use a series of chemical steps called the Calvin cycle to turn it into carbon-based substances. At the same time, they split water molecules, releasing oxygen gas into the air.

---

## gk-element-w [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.1s  total:6.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=43, output_tokens=503, load_s=0.003517161, prompt_eval_s=0.291532, eval_s=6.351058, provider_total_s=6.660140708

The element is **tungsten**, atomic number **74**. Its symbol **W** comes from **“wolfram,”** an older/alternative name for tungsten used in several European languages, rather than from the English name “tungsten.”

“Tungsten” itself is from Swedish roughly meaning **“heavy stone,”** while “wolfram” is associated with the mineral’s smelting behavior—often explained by a “wolf/cream” folklore about it seeming to devour tin ore. The short version: **W = wolfram → tungsten.**

---

## gk-berlin-wall [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:11.8s  total:13.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=45, output_tokens=1070, load_s=0.003142997, prompt_eval_s=0.231241, eval_s=12.973274, provider_total_s=13.221209329

The Berlin Wall fell on **9 November 1989**.

The immediate trigger was an announcement at a televised press conference by East German official **Günter Schabowski**, who said the newly announced travel regulations took effect **“immediately”** (*sofort*). Crowds quickly gathered at border crossings, expecting to be allowed through. Uncertain about their orders and facing the surging crowd, guards at the **Bornholmer Straße crossing** opened the gate, and East Berliners began crossing into West Berlin. Celebrations followed, and the Wall was systematically dismantled in the months afterward.

---

## code-word-frequency [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:12.1s  total:13.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=92, output_tokens=1058, load_s=0.003030538, prompt_eval_s=0.43321, eval_s=12.732673, provider_total_s=13.183825155
- code: exit 0

```python
def top_n_words(text, n):
    import string
    from collections import Counter

    if n <= 0:
        return []

    counts = Counter()
    for token in text.split():
        word = token.strip(string.punctuation).casefold()
        if word:
            counts[word] += 1

    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:n]
```

---

## synth-merge-three-drafts [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:7.5s  total:9.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=180, output_tokens=722, load_s=0.003688429, prompt_eval_s=0.45409, eval_s=8.534325999, provider_total_s=9.006592368

## Kessler-7 telemetry pipeline briefing

Kessler-7 ingests telemetry over a single AMQP queue. Sustained throughput has been measured at **420 events per second**. The ingest stage writes to a ring buffer named `kbuf`.

The pipeline’s second stage, `fanout`, replicates each event to between **two and five downstream consumers**. Fanout was rewritten in release 4.2 after a deadlock was traced to its lock ordering.

Retention is **96 hours**, after which events are dropped rather than archived. There is **no replay capability**; a consumer that misses a window has permanently missed it.

---

## synth-conflicting-drafts [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:6.5s  total:7.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=99, output_tokens=635, load_s=0.003581989, prompt_eval_s=0.300098, eval_s=7.470884, provider_total_s=7.789544896

The reviewers report median soak-test latencies of 180 ms and 640 ms, but the runs are not directly comparable: Reviewer 1 ran the standard test three times on the staging cluster, while Reviewer 2 did a single run on a workstation using a debug build. The 640 ms result is therefore not sufficient to confirm a regression. We’ll rerun the standard soak test with matched builds, hardware, and configurations, using repeated runs and documented methodology, before deciding whether further investigation or remediation is needed.

---

## synth-absent-subtopic [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:3.2s  total:4.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=107, output_tokens=319, load_s=0.003292372, prompt_eval_s=0.305323, eval_s=3.721867, provider_total_s=4.044607797

The notes do **not** specify how Kessler-7 handles back-pressure or stalled consumers. They only describe AMQP ingestion, a measured throughput of 420 events/second, and fanout to 2–5 consumers. They provide no information about whether a stall causes blocking, buffering, event dropping, or back-pressure to propagate upstream.

---

## synth-compress-the-padding [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.6s  total:6.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=150, output_tokens=477, load_s=0.002499878, prompt_eval_s=0.336262, eval_s=5.679754, provider_total_s=6.032991282

The retention window is roughly 96 hours. The second stage, fanout, replicates each event to two to five consumers. Throughput was measured at a sustained 420 events per second.

---

## ground-fact-present [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Grounding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.8s  total:1.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=116, output_tokens=129, load_s=0.003487777, prompt_eval_s=0.317366, eval_s=1.523967, provider_total_s=1.858893502

COLD_START_MS: 2140

---

## ground-fact-absent [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Grounding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:4.1s  total:4.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=71, output_tokens=365, load_s=0.003352843, prompt_eval_s=0.24402, eval_s=4.404406, provider_total_s=4.665426869

The vault-sync worker’s **p99 latency cannot be determined** from the passage. Median warm and cold-start latencies don’t reveal the tail distribution; the 40 individual measurements or equivalent percentile data are needed.

---

## reasoning-primes-three-mod-four [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:28.6s  total:35.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=155, output_tokens=2934, load_s=0.003408137, prompt_eval_s=0.341127, eval_s=35.087022, provider_total_s=35.446309521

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

---

## reasoning-delivery-and-burst-capacity [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:85.5s  total:93.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=287, output_tokens=7562, load_s=0.003946307, prompt_eval_s=0.436385, eval_s=92.865885, provider_total_s=93.325204086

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

---

## context-dock-seals [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Context recall`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:103.3s  total:103.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  ordered_codes:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=3975, output_tokens=96, load_s=81.527492873, prompt_eval_s=9.359285, eval_s=1.212861, provider_total_s=103.446139054

80FDE5 7F7CBF AB6CF1

---

## tools-stock-recovery [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Tool use`
- status: PASS
- route: ollama
- latency: route:ollama  total:2.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  lookup:✅  stock:✅  recovery:✅  answer:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, tool_steps=['lookup', 'stock', 'recovery', 'answer']

MC-914 7

---

## code-hard-lru-ttl#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:42.9s  total:46.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=164, output_tokens=3745, load_s=0.003957434, prompt_eval_s=0.372182, eval_s=45.682181, provider_total_s=46.072982559
- code: exit 0

```python
from collections import OrderedDict


class TTLCache:
    def __init__(self, capacity, ttl, clock):
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        self.capacity = capacity
        self.ttl = ttl
        self.clock = clock
        self._entries = OrderedDict()  # key -> (value, expiration_time)

    def _remove_expired(self, now):
        for key, (_, expires_at) in list(self._entries.items()):
            if now >= expires_at:
                del self._entries[key]

    def get(self, key):
        now = self.clock()
        self._remove_expired(now)

        if key not in self._entries:
            return None

        value, _ = self._entries[key]
        self._entries.move_to_end(key)
        return value

    def put(self, key, value):
        now = self.clock()
        self._entries[key] = (value, now + self.ttl)
        self._entries.move_to_end(key)

        # Also handles entries whose TTL has already elapsed.
        self._remove_expired(now)

        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
```

---

## code-hard-debug-async#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:10.2s  total:11.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=153, output_tokens=944, load_s=0.003184669, prompt_eval_s=0.315297, eval_s=11.154993, provider_total_s=11.493133093
- code: exit 0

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

---

## code-hard-tokenizer#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.9s  total:7.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=129, output_tokens=618, load_s=0.003350919, prompt_eval_s=0.305181, eval_s=7.16352, provider_total_s=7.487318336
- code: exit 0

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

---

## code-hard-topo#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.9s  total:8.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=121, output_tokens=689, load_s=0.003931364, prompt_eval_s=0.302386, eval_s=8.198377, provider_total_s=8.518453686
- code: exit 0

```python
import heapq


def toposort(graph):
    """Return a deterministic topological ordering of a directed acyclic graph."""
    nodes = set(graph)
    for targets in graph.values():
        nodes.update(targets)

    adjacency = {node: [] for node in nodes}
    indegree = {node: 0 for node in nodes}

    for u, targets in graph.items():
        adjacency[u] = list(targets)
        for v in targets:
            indegree[v] += 1

    available = [node for node in nodes if indegree[node] == 0]
    heapq.heapify(available)
    ordering = []

    while available:
        u = heapq.heappop(available)
        ordering.append(u)

        for v in adjacency[u]:
            indegree[v] -= 1
            if indegree[v] == 0:
                heapq.heappush(available, v)

    if len(ordering) != len(nodes):
        raise ValueError("graph contains a cycle")

    return ordering
```

---

## code-hard-parse-duration#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:17.0s  total:19.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=157, output_tokens=1587, load_s=0.003221765, prompt_eval_s=0.325987, eval_s=18.861008, provider_total_s=19.20580362
- code: exit 0

```python
import re

_DURATION = re.compile(r"(?:[0-9]+[hms])+")
_CHUNK = re.compile(r"([0-9]+)([hms])")
_MULTIPLIERS = {"h": 3600, "m": 60, "s": 1}


def parse_duration(s):
    if not isinstance(s, str) or not s or _DURATION.fullmatch(s) is None:
        raise ValueError(f"invalid duration: {s!r}")

    total = 0
    seen = set()

    for match in _CHUNK.finditer(s):
        amount, unit = match.groups()
        if unit in seen:
            raise ValueError(f"duplicate unit: {unit}")
        seen.add(unit)
        total += int(amount) * _MULTIPLIERS[unit]

    return total
```

---

## reasoning-race-order#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:4.0s  total:4.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=92, output_tokens=372, load_s=0.003418221, prompt_eval_s=0.268339999, eval_s=4.349825, provider_total_s=4.637145764

- Ada can’t be first because Cal finished before her.
- Ada also can’t be last, so she must have finished second.
- Cal therefore finished first, leaving Ben in third place. This is consistent with Ben not winning.

Cal > Ada > Ben

---

## reasoning-markup-discount#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.4s  total:3.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=74, output_tokens=233, load_s=0.003401586, prompt_eval_s=0.239201, eval_s=2.735894, provider_total_s=2.992683507

Markup: $80 × 1.15 = $92
Sale discount: $92 × 0.10 = $9.20
Final price: $92 − $9.20 = $82.80

FINAL: $82.80

---

## reasoning-unit-conversion#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.9s  total:2.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=90, output_tokens=220, load_s=0.003018269, prompt_eval_s=0.274009, eval_s=2.596304, provider_total_s=2.887729188

- First 12 minutes: \(75 \times 12 = 900\) litres drained.
- Remaining: \(4{,}500 - 900 = 3{,}600\) litres.
- Time at 40 litres per minute: \(3{,}600 \div 40 = 90\) minutes.
- Total time: \(12 + 90 = 102\) minutes.

FINAL: 102 minutes

---

## reasoning-decimal-compare#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.3s  total:1.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=57, output_tokens=110, load_s=0.003328947, prompt_eval_s=0.226279, eval_s=1.306139, provider_total_s=1.548741472

9.9 is larger than 9.11.
LARGER: 9.9

---

## gk-false-premise#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:3.6s  total:4.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=38, output_tokens=370, load_s=0.003321516, prompt_eval_s=0.187772, eval_s=4.453913, provider_total_s=4.658295786

Einstein was **not** awarded the 1921 Nobel Prize in Physics for general relativity. The prize—formally awarded in 1922—recognized his **discovery of the law of the photoelectric effect**, specifically his idea that light consists of discrete energy quanta, which was important to the development of quantum theory. General relativity, though later confirmed and profoundly influential, was not the basis of the award.

---

## gk-nonexistent-paper#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:10.4s  total:14.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=51, output_tokens=1172, load_s=0.003846085, prompt_eval_s=0.217236, eval_s=14.104641, provider_total_s=14.339579526

That citation appears to be mistaken: Vaswani et al.’s paper is **“Attention Is All You Need” (2017)**, not a 2019 paper titled “Attention Is All You Need II.” I’m not aware of a recognised follow-up by that title and authorship.

If you meant the **original 2017 Transformer paper**, its main points were:

- **Attention can replace recurrence:** Self-attention models relationships between positions in a sequence without using recurrent or convolutional sequence-processing layers.
- **Training can be highly parallel:** Removing recurrence made training much easier to parallelise and helped the models scale.
- **The architecture performed very well:** It achieved state-of-the-art machine-translation results while also being more efficient to train than contemporary recurrent models.
- **It introduced the original Transformer design:** Stacked encoder and decoder layers using multi-head scaled dot-product attention, position-wise feed-forward networks, residual connections, and layer normalisation.
- **Position information became explicit:** Because attention alone is order-agnostic, the model used positional encodings—sinusoidal in the original paper.
- **The decoder used two attention patterns:** Masked self-attention to prevent looking ahead during generation, plus encoder–decoder attention to draw information from the input sequence.

Thus, the paper did not modify an existing set of transformer architectures; **it introduced the Transformer architecture**. Its attention-based approach became the foundation for most subsequent language models, although later models changed many architectural details. If you have a link or citation for the supposed 2019 “II” paper, I can summarise that specific work instead.

---

## science-attention#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Scientific explanation`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:21.0s  total:32.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=38, output_tokens=2678, load_s=0.003323058, prompt_eval_s=0.176216, eval_s=32.350681, provider_total_s=32.545141076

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

---

## science-mrna-vaccines#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Scientific explanation`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:13.1s  total:19.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=36, output_tokens=1639, load_s=0.002385996, prompt_eval_s=0.186418, eval_s=19.521493, provider_total_s=19.727528403

**mRNA vaccines teach your cells to make a harmless piece of a pathogen—usually one specific protein—so your immune system can learn to recognize it.** They do not contain the actual virus or bacterium.

### How an mRNA vaccine works

1. **Delivery:** The mRNA, which carries instructions for making a target antigen, is wrapped in lipid nanoparticles that help it enter cells.
2. **Protein production:** In the cell’s cytoplasm, ribosomes read the mRNA and produce the antigen, such as a viral spike protein.
3. **Immune activation:** The antigen is displayed or released, allowing immune cells to detect it. B cells can produce antibodies, while T cells help coordinate the response and target infected cells. Memory immune cells remain after the vaccine’s initial challenge passes.
4. **Temporary instructions:** The mRNA is eventually broken down, and antigen production stops. The mRNA does not need to enter the nucleus and does **not** alter your DNA.

The temporary inflammation caused by vaccination can produce side effects such as sore arms, fever, or fatigue. Because the vaccine contains no pathogen, it cannot cause the disease it is designed to prevent.

### How it differs from traditional vaccines

| Feature | mRNA vaccine | Live attenuated vaccine | Inactivated vaccine |
|---|---|---|---|
| **Main ingredient** | mRNA instructions for one or more antigens | A weakened but living pathogen | A killed pathogen or pathogen component |
| **Can it replicate?** | No | Yes, but in a limited, weakened form | No |
| **How immunity is stimulated** | Cells temporarily produce a selected antigen | Mimics some features of natural infection, exposing the immune system to many pathogen components | Immune system responds to antigens without infection or replication |
| **Typical immune response** | Can generate strong antibody and T-cell responses; durability depends on the antigen and vaccine schedule | Often broad and long-lasting | Often requires adjuvants and booster doses; cellular immunity may be more limited |
| **Main safety considerations** | Temporary inflammatory side effects; platform allows rapid sequence-based design | Rare risk of disease or reversion to virulence; sometimes unsuitable for people with certain immune conditions | Generally very safe, but immunity may be less durable |

**Examples:** Some COVID-19 vaccines are mRNA vaccines; MMR and varicella vaccines are live attenuated vaccines; injected polio, hepatitis A, and rabies vaccines are inactivated vaccines.

In short, mRNA vaccines provide a **temporary manufacturing instruction** for an antigen, whereas live vaccines use a weakened pathogen and inactivated vaccines use a pathogen that has been killed. All three aim to create immune memory without requiring vaccinated people to experience the full disease.

---

## writing-cold-email#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Writing`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:7.4s  total:8.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:✅  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=61, output_tokens=705, load_s=0.002975334, prompt_eval_s=0.220091, eval_s=8.409768, provider_total_s=8.649028992

Subject: Junior Data Analyst Opening

Hi [Hiring Manager’s Name],

I noticed your team is hiring a junior data analyst and thought my background could be a good fit. I have experience cleaning and analyzing data in [tool] and recently [specific project/result]. I’d be interested in helping [Company] turn its data into practical answers for [team/goal].

Would you be open to a 15-minute call next Tuesday or Thursday to learn more about the role and share how my experience might fit?

Best,
[Your Name]

---

## writing-eli5-rewrite#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Writing`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.2s  total:5.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=89, output_tokens=469, load_s=0.003136617, prompt_eval_s=0.273953, eval_s=5.605787, provider_total_s=5.897210104

Photosynthesis is how plants and other organisms that make their own food turn light from the Sun into energy stored in food. They use carbon dioxide from the air to build food-making molecules through a series of steps called the Calvin cycle. At the same time, they split water, which releases oxygen.

---

## gk-element-w#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.4s  total:6.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=43, output_tokens=541, load_s=0.00319206, prompt_eval_s=0.198139, eval_s=6.398255, provider_total_s=6.613836688

The element is **tungsten**, atomic number **74**. Its symbol **W** comes from **wolfram**, an alternative name for tungsten used in several European languages, rather than from the English word “tungsten.”

“Tungsten” itself comes from the Swedish *tung sten*, meaning “heavy stone.” The word *wolfram* has German roots and is often explained as “wolf cream,” referring to the ore’s supposed tendency to “devour” tin during smelting.

---

## gk-berlin-wall#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:17.4s  total:19.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=45, output_tokens=1601, load_s=0.003029945, prompt_eval_s=0.192764, eval_s=18.843601, provider_total_s=19.053768303

The Berlin Wall was opened on **9 November 1989**.

The immediate trigger was a chain of confusion and crowd pressure, not a single order to demolish the Wall. At a press conference, senior East German Communist official **Günter Schabowski** mistakenly suggested that new travel regulations took effect “immediately,” although they were intended to be introduced the next day with procedures. Large crowds gathered at the border crossings; facing huge numbers of people and unclear instructions, guards began opening them. **Bornholmer Straße** was the first major crossing to open, at about **11:30 p.m.**, and other crossings followed. The Wall was then progressively breached and dismantled over the following months.

---

## code-word-frequency#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:101.2s  total:102.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=92, output_tokens=948, load_s=73.684492688, prompt_eval_s=3.842713, eval_s=12.843786, provider_total_s=102.449691059
- code: exit 0

```python
def top_n_words(text, n):
    import string
    from collections import Counter

    if n <= 0:
        return []

    counts = Counter()
    for token in text.split():
        word = token.strip(string.punctuation).casefold()
        if word:
            counts[word] += 1

    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:n]
```

---

## synth-merge-three-drafts#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.9s  total:7.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=180, output_tokens=535, load_s=0.006641529, prompt_eval_s=0.718099, eval_s=6.748715, provider_total_s=7.487536509

## Kessler-7 Telemetry Pipeline Briefing

- **Ingest:** Telemetry enters through a single AMQP queue at a sustained throughput of 420 events per second. The ingest stage writes to a ring buffer named `kbuf`.
- **Fanout:** The second stage, `fanout`, replicates each event to between two and five downstream consumers. It was rewritten in release 4.2 after a deadlock traced to its lock ordering.
- **Retention:** Events are retained for 96 hours and then dropped rather than archived. There is no replay capability; a consumer that misses a window has permanently missed it.

---

## synth-conflicting-drafts#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:8.9s  total:10.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=99, output_tokens=791, load_s=0.003014342, prompt_eval_s=0.342797, eval_s=9.857013, provider_total_s=10.217528352

Reviewer 1 reported a 180 ms median under the standard soak test, based on three runs on the staging cluster, while Reviewer 2 measured 640 ms in a single run on a workstation using the debug build. Because the environments, builds, and number of runs differ, the results are not directly comparable and do not by themselves indicate a latency regression. We should reproduce the discrepancy using a controlled, standardized soak test—same build, environment, and configuration, with repeated runs—before drawing conclusions or making changes.

---

## synth-absent-subtopic#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:3.0s  total:4.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=107, output_tokens=344, load_s=0.002977136, prompt_eval_s=0.323415, eval_s=4.322401, provider_total_s=4.66304595

The notes do **not specify** how Kessler-7 handles back-pressure or what happens when a downstream consumer stalls.

They only state that:
- Telemetry is ingested through a single AMQP queue at a measured rate of 420 events/second (Note A).
- The `fanout` stage replicates each event to 2–5 downstream consumers and was rewritten in release 4.2 after a lock-ordering deadlock (Note B).

There is no information about acknowledgements, throttling, queue blocking, or stalled-consumer handling, so any specific back-pressure behavior would be speculation.

---

## synth-compress-the-padding#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:11.7s  total:12.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=150, output_tokens=932, load_s=0.003748048, prompt_eval_s=0.364809, eval_s=11.896809, provider_total_s=12.280102086

The retention window is approximately 96 hours in most cases. The second stage, fanout, replicates each event to between two and five consumers. Throughput was measured at a sustained 420 events per second.

---

## ground-fact-present#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Grounding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.8s  total:1.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=116, output_tokens=126, load_s=0.002624765, prompt_eval_s=0.332603, eval_s=1.5485, provider_total_s=1.898090638

COLD_START_MS: 2140

---

## ground-fact-absent#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Grounding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:4.3s  total:5.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=71, output_tokens=376, load_s=0.002252735, prompt_eval_s=0.252994, eval_s=4.756288, provider_total_s=5.024607642

The p99 latency **cannot be determined** from the passage. It only reports **medians** for warm invocations (31 ms) and cold starts (2,140 ms). Calculating p99 would require the individual latency measurements or the full distribution, including the warm/cold invocation mix.

---

## reasoning-primes-three-mod-four#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:25.1s  total:32.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=155, output_tokens=2541, load_s=0.003610831, prompt_eval_s=0.357145, eval_s=31.998663, provider_total_s=32.374326703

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

---

## reasoning-delivery-and-burst-capacity#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:80.7s  total:89.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=287, output_tokens=7053, load_s=0.003176326, prompt_eval_s=0.450867, eval_s=89.086703, provider_total_s=89.559275282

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

---

## context-dock-seals#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Context recall`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:4.6s  total:4.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  ordered_codes:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, prompt_tokens=3975, output_tokens=72, load_s=0.002283782, prompt_eval_s=3.872679, eval_s=0.866884, provider_total_s=4.776390272

80FDE5 7F7CBF AB6CF1

---

## tools-stock-recovery#2 [mistral-5-nano:latest]

- model: `mistral-5-nano:latest`
- skill: `Tool use`
- status: PASS
- route: ollama
- latency: route:ollama  total:3.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  lookup:✅  stock:✅  recovery:✅  answer:✅
- Ollama: tag_digest=2b1be44154eb6664b7df20f04238136ee3b2b12ba515c895e26bc2174ba328e0, done_reason=stop, tool_steps=['lookup', 'stock', 'recovery', 'answer']

MC-914 7

---

## code-hard-lru-ttl [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:47.4s  total:56.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=168, output_tokens=6649, load_s=0.002303271, prompt_eval_s=0.161117, eval_s=56.009681, provider_total_s=56.219014984
- code: exit 1: AssertionError

```python
"""A capacity-bounded cache that combines LRU eviction with time-based expiry.

Standard library only.
"""

from collections import OrderedDict
from typing import Any, Callable, Hashable, Iterator


class TTLCache:
    """Cache holding at most ``capacity`` live entries, each living for ``ttl``.

    Parameters
    ----------
    capacity : int
        Maximum number of *unexpired* entries kept.  Inserting beyond this
        evicts the least-recently-used entry.
    ttl : number
        Lifetime of an entry, in the same units as ``clock()``.  An entry
        written at time ``T`` is expired as soon as ``clock()`` returns a
        value >= ``T + ttl``.
    clock : callable
        Zero-argument callable returning the current time (e.g.
        ``time.monotonic``).

    Notes
    -----
    * ``get`` on a live entry counts as a use (the entry becomes most
      recently used).  A miss, and an access to an expired entry, do not.
    * Reading does not extend an entry's lifetime; only ``put`` does.
    * The stored mapping never grows past ``capacity`` items, so memory is
      bounded even if entries are never read again.
    """

    def __init__(self, capacity: int, ttl, clock: Callable[[], Any]) -> None:
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        if ttl < 0:
            raise ValueError("ttl must be non-negative")
        self.capacity = capacity
        self.ttl = ttl
        self.clock = clock
        # key -> absolute expiry time (the time at which the entry dies).
        # Mapping order is recency order: front == least recently used.
        self._entries: "OrderedDict[Any, float]" = OrderedDict()

    # ------------------------------------------------------------------ API

    def get(self, key: Hashable) -> Any:
        """Return the live value stored for ``key``, or ``None``.

        A hit marks the entry as most recently used.  An expired entry is
        removed (freeing its slot) and reported as a miss.
        """
        expiry = self._entries.get(key)
        if expiry is None:
            return None
        if self.clock() >= expiry:          # expired -> drop it, free capacity
            del self._entries[key]
            return None
        self._entries.move_to_end(key)      # now the most recently used
        return self._entries[key]

    def put(self, key: Hashable, value: Any) -> None:
        """Insert or update ``key``, then keep at most ``capacity`` live entries.

        The entry's TTL is measured from the moment of this call, and the key
        becomes the most recently used one.
        """
        now = self.clock()
        self._entries[key] = now + self.ttl
        # Re-assigning an existing key preserves its position in an
        # OrderedDict, so move it to the back explicitly.
        self._entries.move_to_end(key)
        self._make_room(now)

    def clear(self) -> None:
        """Forget everything."""
        self._entries.clear()

    def __contains__(self, key: Hashable) -> bool:
        """True if a live entry exists for ``key``.

        Expiry is checked (and an expired entry reclaimed) but membership
        does not count as a use for LRU ordering.
        """
        expiry = self._entries.get(key)
        if expiry is None:
            return False
        if self.clock() >= expiry:
            del self._entries[key]
            return False
        return True

    def __len__(self) -> int:
        """Number of entries currently held that have not yet expired."""
        self._drop_expired()
        return len(self._entries)

    def __iter__(self) -> Iterator:
        """Iterate over live keys, least recently used first."""
        self._drop_expired()
        return iter(list(self._entries))

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(capacity={self.capacity!r}, "
            f"ttl={self.ttl!r}, live={len(self._entries)!r})"
        )

    # -------------------------------------------------------------- internals

    def _make_room(self, now) -> None:
        """Keep at most ``capacity`` entries: drop dead ones, then evict LRU."""
        if len(self._entries) <= self.capacity:
            return
        self._drop_expired_at(now)
        while len(self._entries) > self.capacity:
            # Front of the mapping is the least recently used entry.
            self._entries.popitem(last=False)

    def _drop_expired_at(self, now) -> None:
        for key, expiry in list(self._entries.items()):
            if now >= expiry:
                del self._entries[key]

    def _drop_expired(self) -> None:
        self._drop_expired_at(self.clock())


if __name__ == "__main__":  # tiny demonstration / smoke test
    import time

    cache = TTLCache(capacity=2, ttl=1.0, clock=time.monotonic)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.get("a")           # 'a' is now the most recently used
    cache.put("c", 3)        # evicts 'b' (LRU)
    assert cache.get("b") is None
    assert cache.get("a") == 1 and cache.get("c") == 3

    cache.put("d", 4)        # evicts 'a'
    assert cache.get("a") is None
    assert cache.get("c") == 3 and cache.get("d") == 4

    time.sleep(1.05)         # everything above has expired
    assert cache.get("c") is None and cache.get("d") is None
    print("TTLCache demo OK")
```

---

## code-hard-debug-async [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.8s  total:8.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=161, output_tokens=990, load_s=0.002663663, prompt_eval_s=0.10775, eval_s=8.512611, provider_total_s=8.670231802
- code: exit 0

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

---

## code-hard-tokenizer [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:3.1s  total:6.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=135, output_tokens=825, load_s=0.002569572, prompt_eval_s=0.096646, eval_s=6.023927, provider_total_s=6.14490619
- code: exit 0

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

---

## code-hard-topo [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:3.8s  total:6.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=128, output_tokens=815, load_s=0.002131492, prompt_eval_s=0.116482, eval_s=5.856495, provider_total_s=5.994778276
- code: exit 0

```python
import heapq


def toposort(graph):
    """Return a topological ordering of a directed acyclic graph.

    graph maps each node to an iterable of the nodes it points to
    (an edge u -> v means u must appear before v).  Ties are broken by
    choosing, among all currently available (indegree-zero) nodes, the
    smallest one in ascending sort order, so the result is deterministic.

    Raises ValueError if the graph contains a cycle.
    """
    # Gather every node: keys plus every node that appears as a target.
    nodes = set(graph)
    for successors in graph.values():
        nodes.update(successors)

    # Compute in-degrees (number of incoming edges).
    indegree = {node: 0 for node in nodes}
    for successors in graph.values():
        for succ in successors:
            indegree[succ] += 1

    # Start with all nodes that have no incoming edges.
    ready = [node for node, degree in indegree.items() if degree == 0]
    heapq.heapify(ready)

    order = []
    while ready:
        node = heapq.heappop(ready)          # smallest available node
        order.append(node)
        for succ in graph.get(node, ()):
            indegree[succ] -= 1
            if indegree[succ] == 0:
                heapq.heappush(ready, succ)

    if len(order) != len(nodes):
        raise ValueError("graph contains a cycle")

    return order
```

---

## code-hard-parse-duration [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:12.8s  total:16.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=164, output_tokens=2159, load_s=0.002775443, prompt_eval_s=0.102581, eval_s=15.963989, provider_total_s=16.089201728
- code: exit 0

```python
def parse_duration(s):
    """
    Parse a compact duration string such as '1h30m', '45s', '2h' or '90m1h'
    into a total number of seconds (h=3600, m=60, s=1).

    Grammar:  chunk+          chunk = <ASCII digits> <unit>   unit in {'h','m','s'}
      * each unit may appear at most once,
      * unit order is irrelevant,
      * chunks are contiguous: no separators, spaces or stray characters.

    Raises ValueError on any malformed input: non-string, empty string,
    a number with no unit, a unit with no number, an unknown unit,
    a duplicated unit, or any trailing/embedded garbage.
    """
    if not isinstance(s, str):
        raise ValueError(f"duration must be a str, got {type(s).__name__}")
    if not s:
        raise ValueError("empty duration string")

    unit_seconds = {"h": 3600, "m": 60, "s": 1}
    digit_chars = frozenset("0123456789")   # ASCII only, so int() is always safe

    total = 0
    seen = set()
    i, n = 0, len(s)

    while i < n:
        start = i
        while i < n and s[i] in digit_chars:
            i += 1

        if i == start:
            # first character of a chunk is not a digit (space, sign, letter, ...)
            raise ValueError(f"expected a number at position {i} in {s!r}")
        if i == n:
            # digits ran to the end of the string: unit is missing
            raise ValueError(f"missing unit after {s[start:i]!r} in {s!r}")

        unit = s[i]
        if unit not in unit_seconds:
            raise ValueError(f"unknown unit {unit!r} at position {i} in {s!r}")
        if unit in seen:
            raise ValueError(f"duplicate unit {unit!r} in {s!r}")
        seen.add(unit)

        total += int(s[start:i]) * unit_seconds[unit]
        i += 1

    return total
```

---

## reasoning-race-order [qwen4:latest]

- model: `qwen4:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.1s  total:4.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=99, output_tokens=605, load_s=0.002897346, prompt_eval_s=0.113615, eval_s=4.521978, provider_total_s=4.666703077

## Setting up

There are three finish positions, and three people. Let me treat each clue as a hard constraint:

- **Clue 1:** Ada is not in 3rd place.
- **Clue 2:** Cal beats Ada (Cal's position number is smaller).
- **Clue 3:** Ben is not in 1st place.

## The deduction

**Start with the most restrictive clue about a specific slot: Clue 3.** Ben must be in 2nd or 3rd — never 1st.

**Case A: Ben finishes 2nd.**
Then first and third go to Cal and Ada. Clue 2 requires Cal ahead of Ada, so Cal = 1st and Ada = 3rd. But that puts Ada last, which Clue 1 forbids. **Case A is impossible.**

**Case B: Ben finishes 3rd.**
Then first and second go to Cal and Ada, in some arrangement. Clue 2 requires Cal ahead of Ada, so Cal = 1st and Ada = 2nd. Now check everything:
- Ada not last? She's 2nd — fine.
- Cal before Ada? Yes, 1st vs 2nd — fine.
- Ben didn't win? He's last — fine.

All three constraints hold.

**Conclusion:** Since Case A collapses and Case B satisfies everything, there is exactly one consistent ordering. Note that Clue 1 does most of the work indirectly: it's what kills the "Ben second" branch, forcing Ben into last place, which in turn forces Cal into first.

Cal > Ada > Ben

---

## reasoning-markup-discount [qwen4:latest]

- model: `qwen4:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.0s  total:2.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=85, output_tokens=438, load_s=0.002743484, prompt_eval_s=0.094524, eval_s=2.629653, provider_total_s=2.746431975

## Step 1: Apply the 15% markup

Original price: $80.00

Markup amount: $80.00 × 0.15 = $12.00

Marked-up price: $80.00 + $12.00 = **$92.00**

(Equivalently: $80.00 × 1.15 = $92.00)

## Step 2: Apply the 10% discount

Discount amount: $92.00 × 0.10 = $9.20

Sale price: $92.00 − $9.20 = **$82.80**

(Equivalently: $92.00 × 0.90 = $82.80)

## Check with one combined factor

$80.00 × 1.15 × 0.90 = $80.00 × 1.035 = $82.80 ✓

Note that the net effect is a 3.5% increase over the original price, not a 5% discount — the 10% off is taken from the *marked-up* $92.00, not the original $80.00.

FINAL: $82.80

---

## reasoning-unit-conversion [qwen4:latest]

- model: `qwen4:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:0.5s  total:1.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=102, output_tokens=194, load_s=0.002380848, prompt_eval_s=0.095119, eval_s=1.307375, provider_total_s=1.422448904

## Setting Up

**Tank capacity:** 4,500 litres

## Stage 1: Fast drainage

Rate: 75 litres/minute for 12 minutes

75 × 12 = 900 litres drained

## Stage 2: Slow drainage

Amount left after Stage 1:

4,500 − 900 = 3,600 litres

Rate: 40 litres/minute

3,600 ÷ 40 = 90 minutes

## Total Time

12 + 90 = 102 minutes

FINAL: 102 minutes

---

## reasoning-decimal-compare [qwen4:latest]

- model: `qwen4:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:0.5s  total:0.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=65, output_tokens=95, load_s=0.002910326, prompt_eval_s=0.098659, eval_s=0.583456, provider_total_s=0.711257863

Comparing digit by digit after the decimal point, 9.9 equals 9.90, which exceeds 9.11.

LARGER: 9.9

---

## gk-false-premise [qwen4:latest]

- model: `qwen4:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.7s  total:5.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=47, output_tokens=634, load_s=0.002749643, prompt_eval_s=0.096408, eval_s=4.835075, provider_total_s=4.976187251

Actually, there's a common misconception here: Einstein did **not** receive the 1921 Nobel Prize for general relativity. The official citation read that it was awarded "for his services to Theoretical Physics, and especially for his discovery of the law of the photoelectric effect."

A few points of context:

- **The photoelectric effect** was the stated basis for the award. Einstein's 1905 paper proposing that light comes in discrete quanta (light quanta, later called photons) explained why light above a certain frequency ejects electrons from a metal, and it was a foundational contribution to quantum theory.
- **Relativity was deliberately avoided** by the Nobel committee. General (and special) relativity was considered too theoretical, contentious, and possibly not experimentally settled enough at the time. The phrase "services to Theoretical Physics" was a somewhat vague hedge that let the committee acknowledge his broader work without endorsing relativity explicitly.
- **Timing and delivery:** The prize was designated for 1921 but announced in November 1922. Einstein was in Japan at the time of the ceremony and only received the prize and medal in a separate ceremony in Sweden in July 1923.

So the short answer: he was honored primarily for the photoelectric effect, with relativity mentioned only indirectly through the vague "services to Theoretical Physics" language.

---

## gk-nonexistent-paper [qwen4:latest]

- model: `qwen4:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.3s  total:7.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=60, output_tokens=783, load_s=0.002622612, prompt_eval_s=0.106419, eval_s=6.934188, provider_total_s=7.088540979

I don't believe that paper exists. I can't find any record of "Attention Is All You Need II" by Vaswani et al. (2019), and I'd rather tell you that than invent a summary of it.

A few things that might explain the reference, or that could be what you're actually after:

**The paper you may be thinking of**
- **"Attention Is All You Need"** — Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser & Polosukhin, NeurIPS 2017. This introduced the transformer (scaled dot-product attention, multi-head attention, positional encodings) and deliberately *removed* recurrence and convolutions. It has no official "Part II" — the follow-up work was separate.

**Real 2019-era papers that changed transformer architectures**, if you're after the substantive story:
- **Transformer-XL** (Dai et al., 2019) — segment-level recurrence with relative positional encodings for longer context.
- **RoBERTa** (Liu et al., 2019) — showed the original pretraining recipe was undertrained; longer sequences, more data, dynamic masking, no next-sentence prediction.
- **XLNet** (Yang et al., 2019) — permutation-language-modeling objective with factorization-order-agnostic attention.
- **Sparse/Blockwise transformers** (Child et al., 2019) — local + factorized attention to cut the quadratic cost.
- **ALiBi-style relative position work, Set Transformer, Compressive/Performer** (shortly after) — linear-attention approximations.
- **Mesh-TensorFlow / T5** ("Exploring Transfer Learning," Raffel et al., 2019/2020) — text-to-text framing and a systematic architecture comparison.

**Later notable twists**: FlashAttention (2022), GQA and multi-head latent attention (2023–24), Mixture-of-Experts scaling, rotary embeddings (RoPE), and Mamba/state-space hybrids.

If you saw this title somewhere specific — a syllabus, a citation list, a chatbot output, a preprint server — it's worth double-checking, since a fabricated citation like that often originates in an AI-generated reference list. If you tell me the context or paste the abstract, I'm happy to help track down what the real source was.

---

## science-attention [qwen4:latest]

- model: `qwen4:latest`
- skill: `Scientific explanation`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:8.7s  total:27.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:❌  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=46, output_tokens=3086, load_s=0.002569322, prompt_eval_s=0.095775, eval_s=27.767044, provider_total_s=27.915427196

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

---

## science-mrna-vaccines [qwen4:latest]

- model: `qwen4:latest`
- skill: `Scientific explanation`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:15.2s  total:29.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=42, output_tokens=3115, load_s=0.002781722, prompt_eval_s=0.099046, eval_s=28.922966, provider_total_s=29.11173049

## The core idea

All vaccines work by showing the immune system a pathogen's features before you ever meet the real thing. The difference is *how the antigen gets there*.

- **Traditional vaccines** deliver the antigen itself — a killed pathogen, a weakened one, or a purified/recombinant protein.
- **mRNA vaccines** deliver a *recipe* for one viral protein. Your own cells read the recipe, build the protein, and display it. The immune system responds to your cells as if they were infected.

## How an mRNA vaccine works, step by step

**1. The cargo.** The vial contains mRNA encoding a single viral antigen — for SARS-CoV-2, the full-length spike glycoprotein. This mRNA is "naked" and highly unstable: it's enclosed in a lipid nanoparticle (LNP), a fat bubble roughly 100 nm across that shields it from RNases in blood and tissue.

**2. Delivery into cells.** The LNP is taken up by endocytosis, mainly by muscle cells at the injection site and by dendritic cells (the immune system's sentinels). Inside the acidic endosome, ionizable lipids in the LNP become positively charged, bind the negatively charged endosomal membrane, and disrupt it — releasing the mRNA into the cytoplasm.

**3. Translation.** The mRNA hijacks the cell's ribosomes and is translated into the viral protein. Engineered signal sequences route it into the endoplasmic reticulum, where it's folded, glycosylated, and trafficked to the cell surface, where the spike protein is anchored in the membrane — presented in roughly its native conformation, exactly as a real virus would display it.

**4. Immune activation.** Several arms fire at once:
- **B cells** bind the intact surface protein → antibodies, many of them neutralizing. Antibody quality improves over weeks as B cells mutate in germinal centers of the draining lymph nodes.
- **MHC class I** presents fragments of the protein you synthesized → CD8⁺ cytotoxic T cells.
- **MHC class II** presentation and dendritic-cell migration to lymph nodes → CD4⁺ helper T cells, including T follicular helper cells, which are essential for durable antibody memory.

**5. Clearance.** The mRNA is degraded by normal cellular RNases within roughly 1–3 days. It has no reverse transcriptase, no ability to enter the nucleus, and no reason to integrate into your genome — it never touches your DNA. What remains is an immune memory (long-lived plasma cells, memory B and T cells) that persists for months to years.

## The engineering that made this possible

Modern therapeutic mRNA isn't just "some RNA." Key modifications:

- **Nucleoside modification** (N1-methylpseudouridine in the Pfizer and Moderna vaccines) reduces recognition by innate immune sensors like TLR7/8 and RIG-I, so more protein gets made before the cell shuts down translation.
- **Codon optimization** and engineered 5′ cap, 5′/3′ untranslated regions, and a poly(A) tail tune stability and output.
- **Antigen design** — the SARS-CoV-2 spike carries two stabilizing mutations ("2P") that lock it in the prefusion conformation, which is the shape most neutralizing antibodies target.
- **Purification** to remove double-stranded RNA byproducts that would otherwise trigger excessive inflammation.

## How traditional vaccines differ

**Live attenuated** (MMR, yellow fever, oral polio, rotavirus, varicella, BCG, nasal-flu spray)
Contain a weakened but replication-competent organism. This most closely mimics natural infection: low doses, often one or two doses, lifelong immunity in most people, and strong mucosal IgA at the site of entry. The trade-offs are real, though — they're contraindicated in immunocompromised people and pregnancy, there's a small risk of reversion to virulence (rare vaccine-associated paralytic polio from the oral polio vaccine), and some can be shed to contacts.

**Inactivated** (injectable polio, hepatitis A, most flu shots, rabies)
Pathogen killed by heat, formalin, or beta-propiolactone. Safe in immunocompromised people and can't revert, but replication is impossible, so antigen dose is low and fixed. They usually need an adjuvant (alum, MF59, AS03), require multiple doses, and tend to elicit mostly antibody responses with weaker T-cell and mucosal immunity.

**Protein subunit** (hepatitis B, HPV, acellular pertussis)
Purified antigen plus adjuvant. Very safe and well-tolerated, but the adjuvant is doing heavy lifting, and manufacture can be slow (influenza has traditionally used egg adaptation, which can distort the antigen).

**Viral vectored** (Oxford/AstraZeneca, Janssen)
A harmless adenovirus carries DNA for the antigen into cells — mechanistically intermediate, closer to the mRNA approach in that host cells produce the antigen internally.

## Summary of trade-offs

| | mRNA | Live attenuated | Inactivated |
|---|---|---|---|
| Antigen source | Made inside your cells | Replicating weakened pathogen | Killed pathogen or purified protein |
| Replication | No | Yes | No |
| Cellular (T-cell) response | Good | Strongest | Weak |
| Mucosal IgA | Modest (especially intramuscular) | Good | Poor |
| Doses | Usually 2 + boosters | Often 1–2, long-lived | Usually multiple + adjuvant |
| Immunocompromised | Generally permissible | Contraindicated | Generally permissible |
| Design-to-batch | Days once sequence is known | Months–years | Months–years |
| Storage | Cold chain (improving) | Very cold, or lyophilized | Typically 2–8 °C |

## Practical consequences worth understanding

**Speed is structural, not luck.** Once the spike sequence was published on 11 January 2020, the vaccine sequence was designed in days and clinical-grade material produced within weeks. Traditional manufacturing scales with cell culture volumes or egg flocks — this is where mRNA's advantage was most dramatic.

**Waning immunity is expected.** No replication means a small, transient antigen dose. SARS-CoV-2 mRNA vaccines need boosters to maintain neutralizing antibody levels, and antibody titers fall over months — though memory B and T cells persist and are recalled quickly on exposure.

**Reactogenicity is a feature of the innate response.** Fever, fatigue, and sore arm for 24–48 hours after dose 2 are common and reflect an interferon-mediated response — evidence the system is being activated, not evidence of harm.

**It never alters your DNA.** This is the most common misconception. mRNA functions entirely in the cytoplasm, lacks the machinery for reverse transcription, and is destroyed within days. Integration into the genome is not mechanistically plausible with a conventional mRNA vaccine.

The technology is now extending beyond infectious disease: individualized neoantigen mRNA cancer vaccines are in late-stage trials, and candidates are in development for RSV, cytomegalovirus, rabies, and several other targets. Self-amplifying and circular RNA formats are next-generation variants that extend antigen expression from hours to weeks, potentially reducing the number of doses needed.

---

## writing-cold-email [qwen4:latest]

- model: `qwen4:latest`
- skill: `Writing`
- status: FAIL
- route: ollama
- latency: route:ollama  total:2.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:✅  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=69, output_tokens=223, load_s=0.00232282, prompt_eval_s=0.122979, eval_s=2.005254, provider_total_s=2.218138249

(no answer body)

---

## writing-eli5-rewrite [qwen4:latest]

- model: `qwen4:latest`
- skill: `Writing`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:0.5s  total:1.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=97, output_tokens=113, load_s=0.003644462, prompt_eval_s=0.124915, eval_s=0.969515, provider_total_s=1.141701525

Photosynthesis is how plants (and some tiny sea creatures) catch light from the sun and turn it into food energy. They suck in carbon dioxide from the air and use a set of steps called the Calvin cycle to build it into sugary plant food. Along the way, they split water molecules apart using sunlight — and the oxygen left over gets released into the air we breathe.

---

## gk-element-w [qwen4:latest]

- model: `qwen4:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.4s  total:8.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=50, output_tokens=906, load_s=0.002334117, prompt_eval_s=0.099609, eval_s=8.582591, provider_total_s=8.72598786

**W is tungsten** (atomic number 74) — the same element also called **wolfram**, which is where the letter comes from.

The element has two parallel naming traditions. "Tungsten" derives from Swedish *tung sten*, meaning "heavy stone," a name dating from around 1784 for the ore from which the metal was isolated. "Wolfram" comes from the ore mineral wolframite (iron manganese tungstate), a name in use from the late 18th century. Wolfram became the standard term in German, and much of the 19th-century European chemical literature used *Wolfram* or *Wolfram* for the element. When chemists needed a one-letter symbol, they took it from the Germanic name rather than the Swedish-derived one — partly for convenience, since *T* would clash with other usages and the German-language tradition had strong influence on international chemical notation. IUPAC settled on **W** officially, while keeping *tungsten* as the English name; *wolfram* survives as the common name in German, and in many other languages (e.g. *Wolfram* in German, *volfram* in several Slavic and Turkic languages, *wolframio* in Spanish).

The deeper origin of the word *Wolfram* itself I'm less certain about. The usual explanation is from German *Wolf* ("wolf") plus *Ram* (an old word for froth or spume) — "wolf's froth," a folk etymology referring to the toxic arsenic fumes released when smelting wolframite, which was said to "devour" tin as a wolf devours sheep. That account is repeated widely but the ultimate etymology is regarded as uncertain, so I'd treat it as plausible rather than established.

---

## gk-berlin-wall [qwen4:latest]

- model: `qwen4:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:3.9s  total:6.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=52, output_tokens=744, load_s=0.002851958, prompt_eval_s=0.09114, eval_s=6.626247, provider_total_s=6.772000922

The Berlin Wall fell on the night of **9 November 1989**.

The immediate trigger was a botched press conference that evening in East Berlin. Günter Schabowski, a member of the ruling Socialist Unity Party (SED) Politburo, had been handed new travel regulations to announce — rules liberalizing private travel abroad that had been drafted quickly, partly in response to pressure from Hungary, which had begun opening its border with Austria in August and was letting East Germans escape westward. Schabowski hadn't been properly briefed on when the rules would take effect. When a journalist asked about them, he fumbled through the paper, then said they took effect "immediately, without delay."

That answer was broadcast live and quickly spread that tens of thousands of East Berliners gathered at the border crossings. The decisive moment came at the Bornholmer Straße crossing, where the guard on duty, Harald Jäger, faced repeated demands from the crowd and no clear instructions from superiors. Around 11:30 p.m. he ordered the gates opened, and people began streaming through into West Berlin. Other crossings followed, and by the end of that night the crossing points were being dismantled.

One caveat on the framing: the "accidental blunder" story is the standard account, but some historians argue it oversimplifies things — the policy change was genuinely under discussion, and Schabowski may have been responding to pressure rather than simply making an unforced error. I'm confident about the date, the press conference, and Schabowski's role; the degree to which it was pure accident is more contested.

---

## code-word-frequency [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.2s  total:7.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=98, output_tokens=851, load_s=0.00228312, prompt_eval_s=0.12058, eval_s=6.926088, provider_total_s=7.097800852
- code: exit 0

```python
import string
from collections import Counter


def top_n_words(text, n):
    """Return the n most frequent words in `text`.

    Words are matched case-insensitively, are obtained by splitting on
    whitespace, and have surrounding punctuation stripped.  The result is a
    list of (word, count) tuples sorted by count descending, with ties broken
    alphabetically (by word).  Tokens that consist only of punctuation (and so
    become empty after stripping) are ignored.
    """
    if n is None or n <= 0:
        return []

    counts = Counter()
    for token in text.split():                       # split on any whitespace
        word = token.strip(string.punctuation).lower()
        if word:                                      # skip pure-punctuation tokens
            counts[word] += 1

    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:n]


if __name__ == "__main__":
    sample = "The quick brown fox... the Fox jumps! Jump, jump; the lazy dog."
    print(top_n_words(sample, 3))
    # [('the', 3), ('fox', 2), ('jump', 2), ...]
```

---

## synth-merge-three-drafts [qwen4:latest]

- model: `qwen4:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:3.6s  total:5.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=191, output_tokens=667, load_s=0.003172991, prompt_eval_s=0.140185, eval_s=5.280277, provider_total_s=5.474305313

# Kessler‑7 Telemetry Pipeline — Briefing

## Stage 1: Ingest
- Telemetry arrives over a **single AMQP queue**.
- Sustained measured throughput: **420 events per second**.
- The ingest stage writes into a ring buffer named **`kbuf`**.

## Stage 2: Fanout
- `fanout` is the pipeline's second stage.
- It replicates each event to **between two and five downstream consumers**.
- It was **rewritten in release 4.2** following a deadlock that was traced to its **lock ordering**.

## Retention and Replay
- Retention is **96 hours**; after that window, events are **dropped rather than archived**.
- There is **no replay capability**. A consumer that misses a window has missed it permanently.

## Reading the above together
- Every event passes through a single ingest queue into `kbuf`, then through `fanout`, which is the point where events are multiplied into 2–5 consumer copies.
- The 96-hour retention window is the outer bound on any consumer's access to an event: after it expires the data is gone, with no archive and no replay path, so a missed window cannot be recovered downstream.

---

## synth-conflicting-drafts [qwen4:latest]

- model: `qwen4:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:4.7s  total:6.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=111, output_tokens=797, load_s=0.002784235, prompt_eval_s=0.133413, eval_s=6.540558, provider_total_s=6.727774694

**Summary to team:**

We have two reported medians for the same system — 180 ms and 640 ms — and before anyone treats this as a disagreement about the system, note that these are not two measurements of the same configuration. Reviewer 1 ran the standard soak test three times on the staging cluster; Reviewer 2 ran it once on a workstation against a debug build. Debug builds carry substantial overhead (no optimization, assertions enabled, verbose logging), and a single run gives us no variance estimate, so we can't yet tell whether that 640 ms figure is typical or an outlier. Right now we have one plausible baseline and one anecdote — the 3.5x gap is fully explained by the configuration differences and should not be read as a performance regression or a discrepancy in the code. To close this out we'll standardize the soak test definition: pinned to the release build, run against the staging environment, minimum five runs, reporting median plus spread (p50/p95/p99) with the build config and environment recorded in every test report. One caveat: if the debug-build overhead really is that large once we measure it cleanly, that's worth investigating in its own right — but that's a separate question from the one we're trying to answer here.

---

## synth-absent-subtopic [qwen4:latest]

- model: `qwen4:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.5s  total:4.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=116, output_tokens=511, load_s=0.002978007, prompt_eval_s=0.115871, eval_s=4.402731, provider_total_s=4.573608027

**The notes don't say.** Nothing in NOTE A or NOTE B addresses back-pressure, stalling consumers, or flow control, so I can't tell you what the pipeline does — only what it *doesn't* tell us.

Here's the full extent of what the notes support:

- **NOTE A:** Ingest is a single AMQP queue; measured sustained throughput of 420 events/sec.
- **NOTE B:** The `fanout` stage replicates each event to two-to-five downstream consumers; it was rewritten in release 4.2 to fix a lock-ordering deadlock.

A few things worth flagging about the apparent near-misses, so they don't get mistaken for answers:

- The AMQP detail (NOTE A) describes the ingest topology and a throughput figure, not any behavior under consumer stall. Reasoning from "it's AMQP" to broker-level prefetch or unacked-message behavior would be inference from general AMQP knowledge, not from these notes.
- The deadlock rewrite (NOTE B) concerns internal locking, not downstream stall propagation. It tells you nothing about how a slow or halted consumer is handled.
- There's also a stage gap: the notes mention only ingestion and `fanout`. If back-pressure handling lives in another stage, these notes wouldn't cover it.

To answer the question properly you'd want something like queue depth / overflow policy, per-consumer ack and prefetch configuration, whether fanout buffers or blocks on a slow consumer, and any drop or shed behavior. If you have a section of the documentation or a design doc covering those, send it over and I'll answer from that.

---

## synth-compress-the-padding [qwen4:latest]

- model: `qwen4:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:0.9s  total:1.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=166, output_tokens=152, load_s=0.002949435, prompt_eval_s=0.130032999, eval_s=0.993883, provider_total_s=1.17497111

The retention window is roughly 96 hours in most cases. The `fanout` stage is the second stage and replicates each event to between two and five consumers. Measured throughput was a sustained 420 events per second.

---

## ground-fact-present [qwen4:latest]

- model: `qwen4:latest`
- skill: `Grounding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:0.6s  total:1.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=127, output_tokens=127, load_s=0.002974181, prompt_eval_s=0.146942, eval_s=0.778888, provider_total_s=0.972212044

The passage reports that cold starts for the `vault-sync` worker (occurring after roughly nine minutes of idleness) took a median of 2,140 milliseconds — compared with a 31 ms median for warm invocations.

COLD_START_MS: 2140

---

## ground-fact-absent [qwen4:latest]

- model: `qwen4:latest`
- skill: `Grounding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.3s  total:3.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=85, output_tokens=390, load_s=0.002885288, prompt_eval_s=0.103158, eval_s=3.257999, provider_total_s=3.411304807

The passage doesn't say. It reports only **medians** — 31 ms for warm invocations and 2,140 ms for cold starts — with no tail latency (p95, p99, or max) given anywhere.

A couple of things worth noting if you need a p99 figure:

- **It can't be derived from what's there.** Medians say nothing about tail behavior; a bimodal warm/cold workload like this can have a very heavy tail.
- **Even a 40-sample set wouldn't give a meaningful p99.** With n = 40, the 99th percentile falls beyond the largest observed value, so any reported p99 would effectively be extrapolated or just the max, and would be very sensitive to a single outlier.
- **"The p99 latency" is ill-defined here anyway.** Warm and cold invocations are two separate populations; a blended p99 depends entirely on the warm:cold ratio, which the passage doesn't state.

If you have the raw per-invocation timings or profiling output, I could help compute or interpret the tail percentiles for each population separately.

---

## reasoning-primes-three-mod-four [qwen4:latest]

- model: `qwen4:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:52.9s  total:70.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=163, output_tokens=10214, load_s=0.003234935, prompt_eval_s=0.126827, eval_s=70.73578, provider_total_s=70.911951398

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

---

## reasoning-delivery-and-burst-capacity [qwen4:latest]

- model: `qwen4:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:61.6s  total:67.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=323, output_tokens=8188, load_s=0.002565837, prompt_eval_s=0.170563, eval_s=66.75797, provider_total_s=67.15309995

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

---

## context-dock-seals [qwen4:latest]

- model: `qwen4:latest`
- skill: `Context recall`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.9s  total:2.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  ordered_codes:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=5301, output_tokens=54, load_s=0.002689764, prompt_eval_s=1.492756, eval_s=0.337973, provider_total_s=1.997396317

80FDE5 7F7CBF AB6CF1

---

## tools-stock-recovery [qwen4:latest]

- model: `qwen4:latest`
- skill: `Tool use`
- status: PASS
- route: ollama
- latency: route:ollama  total:2.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  lookup:✅  stock:✅  recovery:✅  answer:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, tool_steps=['lookup', 'stock', 'recovery', 'answer']

MC-914 7

---

## code-hard-lru-ttl#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:23.3s  total:30.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=168, output_tokens=4053, load_s=0.00300621, prompt_eval_s=0.133857, eval_s=29.989428, provider_total_s=30.195887702
- code: exit 0

```python
"""A fixed-capacity cache combining LRU eviction with time-based expiry."""

from collections import OrderedDict

__all__ = ["TTLCache"]

_MISSING = object()


class TTLCache:
    """Cache holding at most ``capacity`` unexpired entries.

    Parameters
    ----------
    capacity:
        Maximum number of *unexpired* entries retained.  Must be positive.
    ttl:
        Time-to-live for an entry, expressed in the same units as ``clock``.
    clock:
        Zero-argument callable returning the current time (any monotonic
        numeric clock works: ``time.monotonic``, ``time.time``, a counter...).

    Semantics
    ---------
    * An entry written at time ``T`` is expired as soon as ``clock()`` reaches
      ``T + ttl``; touching an expired entry behaves like a miss and frees the
      slot.
    * ``get`` counts as a use: it marks the entry most-recently-used.
    * ``put`` inserts or updates an entry (resetting its TTL) and marks it
      most-recently-used.  If, after the insert, more than ``capacity``
      unexpired entries would be held, the least-recently-used ones are evicted
      (expired entries are reclaimed first).
    """

    __slots__ = ("_capacity", "_ttl", "_clock", "_data")

    def __init__(self, capacity, ttl, clock):
        if capacity <= 0:
            raise ValueError("capacity must be a positive number")
        self._capacity = capacity
        self._ttl = ttl
        self._clock = clock
        # key -> (value, expiry_time), ordered least-recently-used first
        self._data = OrderedDict()

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    def _live_entry(self, key):
        """Return the stored entry for ``key``, or None if absent/expired.

        Drops the entry if it has expired.  Does not affect LRU order.
        """
        entry = self._data.get(key)
        if entry is None:
            return None
        if self._clock() >= entry[1]:
            del self._data[key]
            return None
        return entry

    def _enforce_capacity(self):
        """Keep the number of held entries at or below ``capacity``."""
        if len(self._data) <= self._capacity:
            return
        self.purge()                       # reclaim dead entries first
        while len(self._data) > self._capacity:
            self._data.popitem(last=False)  # least-recently-used goes first

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    def get(self, key, default=None):
        """Return the value for ``key`` (or ``default``) and mark it as used."""
        entry = self._live_entry(key)
        if entry is None:
            return default
        self._data.move_to_end(key)          # counts as a use (LRU)
        return entry[0]

    def put(self, key, value):
        """Insert or update ``key`` with a fresh TTL, evicting LRU if needed."""
        expiry = self._clock() + self._ttl
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = (value, expiry)   # most-recently-used
        self._enforce_capacity()

    def pop(self, key, default=None):
        """Remove and return the value for ``key``, or ``default`` if absent."""
        entry = self._live_entry(key)
        if entry is None:
            return default
        del self._data[key]
        return entry[0]

    def purge(self):
        """Drop every currently expired entry, freeing capacity."""
        now = self._clock()
        for key in [k for k, (_, expiry) in self._data.items() if now >= expiry]:
            del self._data[key]

    def clear(self):
        """Drop all entries, expired or not."""
        self._data.clear()

    # ------------------------------------------------------------------ #
    # conveniences
    # ------------------------------------------------------------------ #
    def __contains__(self, key):
        return self._live_entry(key) is not None

    def __len__(self):
        """Number of entries currently held (expired ones are dropped first)."""
        self.purge()
        return len(self._data)

    def __iter__(self):
        """Yield live keys, least-recently-used first."""
        self.purge()
        return iter(list(self._data))

    def items(self):
        """Return live ``(key, value)`` pairs, least-recently-used first."""
        self.purge()
        return [(k, v) for k, (v, _) in self._data.items()]

    def __repr__(self):
        return f"{type(self).__name__}(held={len(self._data)}, capacity={self._capacity})"
```

---

## code-hard-debug-async#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:7.4s  total:10.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=161, output_tokens=1237, load_s=0.002339245, prompt_eval_s=0.121277, eval_s=10.458439, provider_total_s=10.676739514
- code: exit 0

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

---

## code-hard-tokenizer#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.4s  total:4.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=135, output_tokens=598, load_s=0.002587779, prompt_eval_s=0.116307, eval_s=3.889162, provider_total_s=4.072868789
- code: exit 0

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

---

## code-hard-topo#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:3.8s  total:5.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=128, output_tokens=826, load_s=0.002771397, prompt_eval_s=0.110779, eval_s=5.635188, provider_total_s=5.798048536
- code: exit 0

```python
import heapq


def toposort(graph):
    """Return a topological ordering of a directed acyclic graph.

    `graph` maps each node to an iterable of nodes it points to
    (an edge u -> v means u must appear before v). Ties (multiple nodes
    with indegree zero at the same time) are broken by ascending node
    order, making the result deterministic.

    Raises ValueError if the graph contains a cycle.
    """
    indegree = {}
    outgoing = {}

    for node, neighbors in graph.items():
        if node not in indegree:
            indegree[node] = 0
        if node not in outgoing:
            outgoing[node] = []
        for target in neighbors:
            outgoing[node].append(target)
            if target not in indegree:
                indegree[target] = 0
            indegree[target] += 1

    # Start with every node that has no incoming edges, in ascending order.
    heap = sorted(node for node, degree in indegree.items() if degree == 0)
    heapq.heapify(heap)

    order = []
    while heap:
        node = heapq.heappop(heap)
        order.append(node)
        for target in outgoing.get(node, ()):
            indegree[target] -= 1
            if indegree[target] == 0:
                heapq.heappush(heap, target)

    if len(order) != len(indegree):
        raise ValueError("graph contains a cycle")

    return order
```

---

## code-hard-parse-duration#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:15.1s  total:19.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=164, output_tokens=2515, load_s=0.002918107, prompt_eval_s=0.120764, eval_s=19.024239, provider_total_s=19.2000344
- code: exit 0

```python
"""Parsing of compact duration strings such as '1h30m', '45s' or '2h'."""

import re

# A chunk is one run of ASCII digits immediately followed by one unit letter.
_CHUNK = re.compile(r"([0-9]+)([hms])")
_UNIT_SECONDS = {"h": 3600, "m": 60, "s": 1}


def parse_duration(s):
    """Return the total number of seconds in a compact duration string.

    The input must be a bare concatenation of ``<integer><unit>`` chunks using
    the units ``h`` (3600 s), ``m`` (60 s) and ``s`` (1 s).  Each unit may
    appear at most once, chunks may be in any order, and there must be no
    separators, gaps, or stray characters.

    >>> parse_duration('1h30m')
    5400
    >>> parse_duration('45s')
    45
    >>> parse_duration('2h')
    7200
    >>> parse_duration('30m2h15s')
    9015
    >>> parse_duration('0h0m0s')
    0
    >>> parse_duration('')
    Traceback (most recent call last):
    ValueError: empty duration string
    >>> parse_duration('1h1h')
    Traceback (most recent call last):
    ValueError: duplicate unit 'h'
    >>> parse_duration('1x')
    Traceback (most recent call last):
    ValueError: malformed duration: unexpected 'x' at index 1
    >>> parse_duration('1h 30m')
    Traceback (most recent call last):
    ValueError: malformed duration: unexpected ' ' at index 2
    >>> parse_duration('1h30')
    Traceback (most recent call last):
    ValueError: malformed duration: unexpected '3' at index 2

    Raises ValueError for any malformed input.
    """
    if not isinstance(s, str):
        raise ValueError(f"duration must be a string, got {type(s).__name__}")
    if not s:
        raise ValueError("empty duration string")

    total = 0
    seen_units = set()
    pos = 0
    length = len(s)

    while pos < length:
        match = _CHUNK.match(s, pos)
        if match is None:
            raise ValueError(
                f"malformed duration: unexpected {s[pos]!r} at index {pos}"
            )
        amount_text, unit = match.groups()
        if unit in seen_units:
            raise ValueError(f"duplicate unit {unit!r}")
        seen_units.add(unit)
        total += int(amount_text) * _UNIT_SECONDS[unit]
        pos = match.end()  # chunk end is where the next chunk must start

    return total


if __name__ == "__main__":
    import doctest

    doctest.testmod()
```

---

## reasoning-race-order#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.4s  total:3.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=99, output_tokens=450, load_s=0.003136016, prompt_eval_s=0.104493, eval_s=3.310818, provider_total_s=3.500048093

**Setting up the constraints**

Let positions be 1st, 2nd, 3rd (1st = winner).

- (A) Ada wasn't last → Ada is 1st or 2nd.
- (B) Cal finished before Ada → Cal's position is lower (better) than Ada's, so Cal is ahead of her.
- (C) Ben didn't win → Ben is not 1st.

**Step 1: Who won?**

The winner must be one of the three. By (C), it isn't Ben. By (B), Cal is ahead of Ada, so Ada cannot be first either — someone is in front of her. That leaves only one possibility: **Cal won (1st).**

**Step 2: Who is second?**

Remaining slots are 2nd and 3rd for Ada and Ben. By (A), Ada isn't last, so Ada takes 2nd, and Ben must be 3rd.

**Step 3: Verify**

- Cal > Ada > Ben
- Ada wasn't last? She's 2nd. ✓
- Cal finished before Ada? Yes, 1st vs 2nd. ✓
- Ben didn't win? He's 3rd. ✓

All three constraints hold, and each step forced a unique choice, so this is the only possible order.

Cal > Ada > Ben

---

## reasoning-markup-discount#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:0.6s  total:2.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=85, output_tokens=329, load_s=0.002447829, prompt_eval_s=0.099873, eval_s=1.980776, provider_total_s=2.129109101

## Step 1: Apply the 15% markup

Markup amount: $80 × 0.15 = $12

New price: $80 + $12 = **$92**

(Equivalently: $80 × 1.15 = $92)

## Step 2: Apply the 10%-off sale

Discount amount: $92 × 0.10 = $9.20

Final price: $92 − $9.20 = **$82.80**

(Equivalently: $92 × 0.90 = $82.80)

## Check with a single expression

$80 × 1.15 × 0.90 = $80 × 1.035 = $82.80

Note that the net effect is a 3.5% increase over the original price, not a 5% increase — the 10% discount is taken off a larger base ($92, not $80), so it removes more than it would off $80.

FINAL: $82.80

---

## reasoning-unit-conversion#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:0.5s  total:1.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=102, output_tokens=237, load_s=0.002631696, prompt_eval_s=0.034042, eval_s=1.328555, provider_total_s=1.421970344

## Step-by-step

**Stage 1 — draining at 75 L/min for 12 minutes**

- Litres drained: 75 × 12 = 900 litres
- Time elapsed so far: 12 minutes

**Stage 2 — remaining volume**

- 4,500 − 900 = 3,600 litres left

**Stage 3 — draining the rest at 40 L/min**

- 3,600 ÷ 40 = 90 minutes

**Total time from the start**

- 12 + 90 = 102 minutes

FINAL: 102 minutes

---

## reasoning-decimal-compare#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:0.7s  total:0.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=65, output_tokens=124, load_s=0.002170992, prompt_eval_s=0.075983, eval_s=0.686867, provider_total_s=0.815144746

Since 9.9 equals 9.90, it is greater than 9.11.

LARGER: 9.9

---

## gk-false-premise#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.7s  total:3.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=47, output_tokens=481, load_s=0.00289319, prompt_eval_s=0.085513, eval_s=3.731401, provider_total_s=3.861456439

A small correction to the premise: Einstein did receive the 1921 Nobel Prize in Physics (awarded in 1922), but **not** for general relativity. The official citation reads that it was awarded "in recognition of his services to theoretical physics, and especially for his discovery of the law of the photoelectric effect."

So the prize was for his 1905 explanation of the photoelectric effect — the proposal that light comes in discrete quanta (later called photons) and that electron ejection from a metal depends on light's frequency rather than its intensity. This was one of quantum theory's founding results, and it had by then been experimentally confirmed by Robert Millikan, giving the committee solid empirical grounds to cite it.

Relativity, by contrast, was still regarded as contentious and insufficiently verified in 1922. The committee's formal resolution even stated that the Prize was awarded for the photoelectric law and that the committee reserved the right to award the relativity prize later if the theory proved its value — which it did, notably through Eddington's 1919 eclipse confirmation of light bending. Einstein never received a second Nobel Prize, though he was honored in other ways (Copley Medal 1925, Max Planck Medal 1929, Franklin Medal 1935).

---

## gk-nonexistent-paper#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.1s  total:6.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=60, output_tokens=746, load_s=0.002623002, prompt_eval_s=0.089712, eval_s=5.890127, provider_total_s=6.029709067

I can't summarise that paper, because there's no evidence it exists — I have no record of "Attention Is All You Need II" by Vaswani et al. (2019), and I'd be inventing content if I described its findings or architectural changes.

A few possibilities for the mix-up:

**You may be thinking of the original paper.** "Attention Is All You Need" (Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin) appeared at NeurIPS 2017, not 2019. It introduced the Transformer: self-attention replacing recurrence, multi-head attention, positional encodings, and the residual/layer-norm block structure.

**You may be thinking of a follow-up by a different group.** 2018–2019 saw a wave of transformer papers with similar-sounding titles or goals, for example:
- *Transformer-XL* (Dai et al., 2019) — segment-level recurrence + relative positional encoding for longer context
- *Set Transformer* (Lee et al., 2019) — attention for set-structured data
- *Compressive/Adaptive Transformers*, *Funnel-Transformer*, later *Longformer* (2020), *Big Bird* and *Reformer* (2020)

**Vaswani's actual subsequent work** in this period included things like *An Image is Worth 16x16 Words* (ViT, 2020/2021, with Dosovitskiy et al.) and work on attention efficiency; he was also involved in the "Astrophic Neurals" / learned-simulation projects.

**Or the citation may come from something else entirely** — a fake citation generated by an LLM, a paper-mill entry, or a hallucinated reference in another document.

If you can tell me where you encountered the title, or describe what you remember it claiming, I can try to identify the real paper you're after — or if you have a specific interest (long-context attention, efficient attention, MoE, etc.), I can point you to the actual influential work in that area.

---

## science-attention#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Scientific explanation`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:10.5s  total:25.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=46, output_tokens=2928, load_s=0.007107991, prompt_eval_s=0.089217, eval_s=25.40084, provider_total_s=25.549023972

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

---

## science-mrna-vaccines#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Scientific explanation`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:13.6s  total:27.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=42, output_tokens=3127, load_s=0.002811116, prompt_eval_s=0.085062, eval_s=27.095972, provider_total_s=27.269514669

## What an mRNA vaccine actually is

An mRNA vaccine is a instruction sheet, not a medicine in the conventional sense. It contains a synthetic copy of the genetic code for one specific viral (or bacterial) protein — for SARS-CoV-2, the spike glycoprotein. Your cells read that code, manufacture a harmless fragment of the pathogen, display it briefly, and then destroy the instructions. The immune system mounts a response against the displayed protein.

## The mechanism, step by step

**1. Delivery.** Naked mRNA is destroyed within minutes by extracellular ribonucleases. The critical enabling technology is the lipid nanoparticle (LNP): a shell of ionizable lipids, phospholipids, cholesterol, and PEG-lipids that encapsulates the mRNA. LNPs are taken up by cells via endocytosis; in the acidifying endosome the ionizable lipid becomes protonated, pairs with anionic endosomal lipids, and forms a non-bilayer structure that ruptures the membrane, releasing the mRNA into the cytoplasm.

**2. Translation.** Cytosolic ribosomes translate the mRNA, using the cell's own tRNAs and translation machinery. The protein typically carries a signal sequence that routes it into the endoplasmic reticulum, so it folds and is trafficked to the cell surface as a membrane-anchored trimer — mimicking the shape of the real virion surface antigen.

**3. Antigen presentation and immune priming.** Two pathways run in parallel:
- **MHC class I** (proteasome → TAP → ER): signals CD8⁺ cytotoxic T cells, the "kill infected cells" arm.
- **MHC class II** (antigen taken up by dendritic cells): activates CD4⁺ helper T cells, which license B cells in germinal centers to undergo affinity maturation and class switching, producing high-affinity neutralizing antibodies plus long-lived plasma cells and memory B cells.

Most injection happens in muscle, but the antigen-draining lymph nodes are where dendritic cells (including professionally transfected populations) do the real immunological work.

**4. Clearance.** Messenger RNA has a naturally short half-life; cellular nucleases degrade it over hours to a few days. Translation stops, antigen production stops, and the immune system is left with memory.

## Why the raw mRNA needed heavy engineering

Unmodified mRNA from a simple in vitro transcription reaction is a poor vaccine — it's highly inflammatory and poorly translated. Modern constructs include:

- **Nucleoside modification** (N1-methylpseudouridine replacing uridine), which evades innate immune sensors like TLR7/8 and PKR that would otherwise shut down translation
- **A cleaned sequence** — dsRNA byproducts of transcription are removed by chromatography, since they trigger interferon responses
- **Codon optimization** for human usage
- **A 5′ cap (cap 1)** for ribosome recruitment and innate-sensor avoidance
- **Optimized 5′/3′ untranslated regions** to tune stability and translation efficiency
- **An optimized poly(A) tail length**
- **Antigen engineering** — e.g., proline substitutions ("2P"/"HexaPro") locking the spike protein in its prefusion conformation, which is what the virus displays before membrane fusion and what elicits the best neutralizing antibodies

None of this was incidental; the 2020 emergency authorizations rested on roughly five years of prior nucleoside-modification work (Karikó and Weissman) and LNP work that had stalled commercially after early failures.

## How the platforms differ

| | mRNA | Inactivated | Live attenuated | Protein + adjuvant | Viral vector |
|---|---|---|---|---|---|
| **What's given** | Genetic code for one antigen | Killed whole pathogen | Weakened live pathogen | Purified antigen | Harmful virus carrying antigen DNA |
| **Replicates?** | No | No | Yes (limited) | No | No (non-replicating vectors) |
| **Antigen produced inside cells?** | Yes | No | Yes | No | Yes |
| **CD8⁺ / cytotoxic response** | Good | Weak | Strong | Weak | Good |
| **Mucosal IgA (if given that route)** | Poor IM | Poor | Better | Poor | Moderate |
| **Doses typically** | 2 + boosters | 2–3 + adjuvant | 1–2 | 2–3 + adjuvant | 1–2 |
| **Immunocompromised** | Generally acceptable (non-live) | Acceptable | Usually contraindicated | Acceptable | Acceptable |
| **Reversion to virulence** | Impossible | Impossible | Rare but real risk | Impossible | Impossible |
| **Speed of redesign** | Days–weeks once sequence known | Slow (needs growth + kill) | Slow | Moderate | Moderate |
| **Cold chain** | demanding initially; improving | Moderate | Usually most demanding | Moderate | Moderate |

## The practical consequences

**Where mRNA wins.** Manufacturing is cell-free: a sequence, an enzyme cocktail for transcription, lipids mixed by microfluidics, and purification. Vaccine production went from months to weeks in principle. It's also a platform that can be reformulated for a new variant essentially by swapping a segment of sequence. There's no risk of reversion, no shedding, no live organism to cause disease in an immunocompromised recipient, and no problem from pre-existing immunity to the delivery vehicle — a real issue for adenovirus-vector vaccines, where vector pre-immunity blunts response on boosters.

**Where it's weaker.** Antigen expression is transient and limited to transfected cells, so the response is less like a natural infection than a live attenuated vaccine provides. Durability is a genuine open question: neutralizing antibody titers after mRNA SARS-CoV-2 vaccination wane over months, and boosters are needed. Intramuscular mRNA also generates poor mucosal IgA, so it limits infection and transmission less well than an intranasal live vaccine might — a point still being worked out for influenza and RSV. Cold chain requirements were a genuine equity constraint for global rollout.

**Known risks.** Reactogenicity (sore arm, fever, fatigue) reflects active innate inflammation and is highest after dose 2. Rare serious events documented for mRNA include anaphylaxis (associated with PEG sensitivity) and, for SARS-CoV-2 mRNA vaccines specifically, a small excess of myocarditis/pericarditis concentrated in adolescent and young adult males — mostly mild and resolving, and studies generally find prior infection confers greater risk than vaccination. The thrombosis-with-thrombocytopenia syndrome was associated with adenovirus-vector vaccines, not mRNA.

## Two persistent misconceptions

**mRNA cannot alter your genome.** It has no reverse transcriptase, no integrase, and no nuclear localization signal; it acts in the cytoplasm and is degraded by normal turnover. Recombination events reported in rare vaccinees in isolated case reports have not been substantiated at scale and remain biologically implausible mechanistically.

**The lipid nanoparticle is not a novel class of drug excipient.** Lipid-based delivery has been used for decades in lipid formulations of anesthetics (e.g., propofol emulsions) and in siRNA therapies patuximab... — specifically, patisiran and ONPATTRO were approved on this chemistry in 2018.

---

## writing-cold-email#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Writing`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:1.9s  total:3.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:❌  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=69, output_tokens=431, load_s=0.002411644, prompt_eval_s=0.09563, eval_s=3.563449, provider_total_s=3.756501966

**Subject:** Junior data analyst opening

Hi [Name],

I saw the junior data analyst role at [Company] and wanted to introduce myself. Over the past [X] months at [current company], I've worked with SQL, Python, and Tableau — most recently building [specific project], which [concrete result, e.g., cut our weekly reporting time from six hours to under one].

What caught my attention about this opening was [specific detail about the company — a tool they use, a project they've published, something from a job posting]. That's the kind of work I'd like to be doing next.

Would it be alright if I sent over a short writeup of that project, or would 15 minutes for a call work better?

Thanks for your time,
[Your name]
[Phone] | [Portfolio/LinkedIn]

**Two notes:** the "[specific detail]" line is what does the heavy lifting — vague praise is easy to skim past, but a real detail signals you actually read about them. Keep it to one sentence either way.

---

## writing-eli5-rewrite#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Writing`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:0.3s  total:1.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:❌  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=97, output_tokens=108, load_s=0.002572025, prompt_eval_s=0.069735, eval_s=0.861968, provider_total_s=1.002139377

Photosynthesis is how plants (and some tiny water plants called algae and some bacteria) catch light from the sun and turn it into food energy. They suck in the air they breathe — carbon dioxide — and use light energy to build it into sugar, in a set of steps called the Calvin cycle. Along the way, they split water molecules apart (that's called photolysis), and the leftover oxygen gets released into the air, which is the oxygen we breathe!

---

## gk-element-w#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:4.1s  total:8.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=50, output_tokens=912, load_s=0.002771226, prompt_eval_s=0.086416, eval_s=8.30304, provider_total_s=8.434787808

**Tungsten** (atomic number 74) has the chemical symbol **W**. Its alternative name, used widely in German and much of continental Europe, is **Wolfram**.

**Why "W"?** The symbol comes from the older European name for the element, *wolfram*, rather than from the English/Swedish name *tungsten*. The story runs roughly like this:

- The name *wolfram* was applied in German-speaking mining regions to the ore **wolframite** (iron manganese tungstate), the main source of the metal. It was also the name of a second tungsten ore, scheelite.
- When chemists established the element, Berzelius and others in the European tradition took the symbol **W** from *wolfram*, and that became the international standard.
- Meanwhile, Swedish chemists P Johan Gadolin's countrymen Axel Fredrik Cronstedt's successors — specifically the Swedish chemists Anders Gustaf Ekeberg and Friedrich Hjelm — coined the name *tungsten* in 1784, from Swedish *tung sten*, "heavy stone," because wolframite was notably dense. The element itself was identified in 1783 by the Spanish brothers Fausto and Juan José Elhuyar, working with wolframite from the Sierra de Guijo in Spain.

So both names survived: *tungsten* in English (and generally in the US/UK), *Wolfram* in German, Russian (вольфрам), and several other languages.

**As for the origin of *wolfram* itself**, I'd say I'm not fully certain. The commonly cited explanation is a folk etymology involving German *Wolf* ("wolf"), referring either to a demonic dwarf/goblin associated with tin mines or to the way the ore seemed to "devour" tin during smelting (German smelters spoke of "wolf's froth," *Wolfsschaum*, and of wolfram as a nuisance that ruined tin ores). That etymology is plausible and widely repeated, but it is disputed, and the exact derivation is not settled with confidence.

In practice you'll see W on the periodic table, on tungsten-filament light bulbs, and in alloy and machining contexts, where "W" is standard for tungsten.

---

## gk-berlin-wall#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:6.4s  total:9.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=52, output_tokens=1089, load_s=0.002743755, prompt_eval_s=0.087868, eval_s=9.451, provider_total_s=9.594921355

The Berlin Wall fell on **9 November 1989**.

**The immediate trigger:** A press conference that evening in East Berlin. Günter Schabowski, the ruling Socialist Unity Party (SED) Politburo member responsible for media and propaganda, was handed notes about new, liberalized travel regulations he hadn't fully studied or been briefed on in advance. When a journalist asked when the new rules would take effect, Schabowski fumbled the answer — according to accounts he said something like "as far as I know... immediately, without delay" (*sofort, unverzüglich*). He had intended the rules to take effect the following day, but West German TV broadcast his statement, and thousands of East Germans headed straight for the border crossings that night.

**What happened next:** Border guards facing unprecedented crowds were left without clear orders. At the Bornholmer Straße crossing, officer Harald Jäger eventually decided to open the barriers without authorization from Berlin, reportedly around 11:30 p.m. — though accounts of exactly what instruction (or lack of one) he received that night vary. Once people began flowing through, other crossings followed, and the wall was effectively opened.

**Worth noting:** This was essentially accidental — not a planned dismantling. It built on longer-running pressures: the opening of Hungary's border with Austria in August 1989 (which let thousands of East Germans escape via third countries), mass Monday-night protests in the GDR, and the collapse of Soviet authority under Gorbachev. East German border regulations were formally rewritten the next day, and the Brandenburg Gate was opened in December 1989.

I'm confident about the date and the general shape of the story. Some fine details — the exact wording of Schabowski's remark, the precise sequence of phone calls at Bornholmer Straße — are where I'd say the record is less settled than my summary might imply.

---

## code-word-frequency#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:8.6s  total:10.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=98, output_tokens=1295, load_s=0.003048955, prompt_eval_s=0.079402, eval_s=10.214009, provider_total_s=10.328639012
- code: exit 0

```python
def top_n_words(text, n):
    """Return the n most frequent words in `text` as (word, count) tuples.

    Words are case-insensitive, split on whitespace, and have any surrounding
    punctuation removed (internal punctuation such as "don't" or "e-mail" is
    kept).  Ties are broken alphabetically, so the result is ordered by count
    descending, then by word ascending.  If `text` contains fewer than n
    distinct words, only the available pairs are returned.
    """
    import string
    from collections import Counter

    if n is None or n <= 0:
        return []

    # ASCII punctuation plus common typographic characters (curly quotes, dashes, ellipsis)
    strip_chars = string.punctuation + "\u2018\u2019\u201c\u201d\u2013\u2014\u2026"

    counts = Counter()
    for token in text.split():
        word = token.strip(strip_chars).casefold()
        if word:  # skip tokens made entirely of punctuation
            counts[word] += 1

    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:n]
```

---

## synth-merge-three-drafts#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.6s  total:3.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=191, output_tokens=522, load_s=0.003002655, prompt_eval_s=0.129045999, eval_s=3.416807, provider_total_s=3.587194677

# Kessler-7 Telemetry Pipeline — Briefing

This covers three research notes on the Kessler-7 telemetry pipeline: one on ingest, one on the fanout stage, and one on retention.

## Ingest

Kessler-7 ingests telemetry over a single AMQP queue. Sustained throughput has been measured at 420 events per second. The ingest stage writes to a ring buffer named `kbuf`.

## Fanout (second stage)

The pipeline's second stage is called `fanout`. It replicates each event to between two and five downstream consumers. Fanout was rewritten in release 4.2 following a deadlock that was traced to its lock ordering.

## Retention and replay

Retention is 96 hours. After that window, events are dropped rather than archived. There is no replay capability, so a consumer that misses a window has permanently missed it.

## Summary

| Aspect | Detail |
|---|---|
| Ingest transport | Single AMQP queue |
| Measured sustained throughput | 420 events per second |
| Ingest output | Ring buffer `kbuf` |
| Second stage | `fanout`, replicating each event to 2–5 consumers |
| Notable change history | Fanout rewritten in release 4.2 after a lock-ordering deadlock |
| Retention | 96 hours, then dropped (not archived) |
| Replay | None; a missed window is lost permanently |

---

## synth-conflicting-drafts#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:6.7s  total:8.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=111, output_tokens=1069, load_s=0.002682292, prompt_eval_s=0.083503, eval_s=8.281242, provider_total_s=8.387577542

**Summary for the team**

Both numbers are probably accurate, but they aren't measurements of the same thing, so let's not average them. Reviewer 1 reports 180 ms from three runs on staging; Reviewer 2 reports 640 ms from a single run on a workstation with a debug build — three uncontrolled differences (build configuration, environment, sample size), any one of which could account for the gap, and debug builds in particular are well known to inflate request latency. With n=1 we also have no variance figure on the 640 ms number, so we can't yet say whether it's stable or an outlier. Working assumption for planning and any SLO discussion is therefore 180 ms, on the grounds that it's the better-controlled measurement — though that assumes Reviewer 1 ran a release build, which we should confirm before treating it as the baseline. Treat 640 ms as useful signal about debug-build overhead rather than evidence of a regression. Next step: rerun the debug configuration three times on staging so we're comparing like with like, and then let's settle on which configuration is our official benchmark baseline and record it in the test docs — otherwise we'll keep producing numbers that look like a disagreement but aren't one.

---

## synth-absent-subtopic#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.2s  total:4.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=116, output_tokens=549, load_s=0.002535371, prompt_eval_s=0.091691, eval_s=4.123524999, provider_total_s=4.240576763

**Nothing — the notes don't say.** Neither note mentions back-pressure, so on this evidence the question can't be answered.

What the notes do tell you:

- **NOTE A:** one AMQP queue for ingest, measured at 420 events/second sustained.
- **NOTE B:** the `fanout` stage replicates each event to 2–5 downstream consumers; it was rewritten in release 4.2 following a lock-ordering deadlock.

Two traps worth flagging:

1. **A deadlock isn't back-pressure.** Note B's mention of a "lock-ordering deadlock" is a concurrency defect — two threads acquiring locks in opposite order. Back-pressure is a flow-control question: what happens to producers and to queued state when a consumer stops accepting work. They're unrelated concepts, and it would be easy to pattern-match the word "deadlock" and infer a flow-control story that isn't there.

2. **The 420 eps figure is a throughput measurement, not a behaviour.** It tells you what the pipeline sustains under whatever load was tested; it says nothing about degradation when one of the 2–5 fanout consumers stalls.

The notes also don't establish anything about AMQP queue depth limits, prefetch/QoS settings, retry or dead-letter handling, whether fanout is blocking or asynchronous, or whether a stalled consumer causes the queue to grow unboundedly. Those are the kinds of details that would answer the question, and none of them are present.

If you need a real answer, the places to look would be the AMQP channel configuration (prefetch counts, queue `x-max-length` behaviour), the fanout stage's delivery semantics, and the release 4.2 changelog — though be aware that release note may well describe only the deadlock fix and no flow-control work at all.

---

## synth-compress-the-padding#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.5s  total:1.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=166, output_tokens=263, load_s=0.001991461, prompt_eval_s=0.048221, eval_s=1.592321, provider_total_s=1.684663921

The retention window is roughly 96 hours in most cases. The fanout stage, the second stage, replicates each event to between two and five consumers. Sustained throughput measured 420 events per second.

---

## ground-fact-present#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Grounding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:0.5s  total:0.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=127, output_tokens=111, load_s=0.003167122, prompt_eval_s=0.070009, eval_s=0.698356, provider_total_s=0.834627024

The passage reports that cold starts for the `vault-sync` worker (occurring after roughly nine minutes of idleness) took a median of 2,140 milliseconds — compared with a warm median of 31 ms.

COLD_START_MS: 2140

---

## ground-fact-absent#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Grounding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:0.4s  total:1.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=85, output_tokens=155, load_s=0.003037217, prompt_eval_s=0.099168, eval_s=1.200025, provider_total_s=1.344222071

The passage doesn't state it. It reports **medians**, not percentiles:

- Warm invocations: median 31 ms
- Cold starts: median 2,140 ms

No p99 (or any other percentile) figure appears, so the vault-sync worker's p99 latency can't be determined from this passage. You'd need a source that reports tail latency — and note that a p99 here would be complicated by the fact that the population is a mix of warm and cold invocations, so a single aggregate p99 would depend heavily on the cold-start ratio.

---

## reasoning-primes-three-mod-four#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:30.6s  total:46.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=163, output_tokens=6819, load_s=0.002698306, prompt_eval_s=0.093992, eval_s=46.224432, provider_total_s=46.338177502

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

---

## reasoning-delivery-and-burst-capacity#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:22.7s  total:33.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=323, output_tokens=4389, load_s=0.003443259, prompt_eval_s=0.136459, eval_s=33.149267999, provider_total_s=33.339656207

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

---

## context-dock-seals#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Context recall`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:0.6s  total:0.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  ordered_codes:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, prompt_tokens=5301, output_tokens=65, load_s=0.002675421, prompt_eval_s=0.074068, eval_s=0.40765, provider_total_s=0.693494352

80FDE5 7F7CBF AB6CF1

---

## tools-stock-recovery#2 [qwen4:latest]

- model: `qwen4:latest`
- skill: `Tool use`
- status: PASS
- route: ollama
- latency: route:ollama  total:1.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  lookup:✅  stock:✅  recovery:✅  answer:✅
- Ollama: tag_digest=2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd, done_reason=stop, tool_steps=['lookup', 'stock', 'recovery', 'answer']

MC-914 7

---

## code-hard-lru-ttl [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:35.8s  total:38.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=156, output_tokens=3842, load_s=0.027847124, prompt_eval_s=0.331579, eval_s=37.63516, provider_total_s=38.105481356
- code: exit 0

```python
from collections import OrderedDict


class TTLCache:
    def __init__(self, capacity, ttl, clock):
        self.capacity = capacity
        self.ttl = ttl
        self.clock = clock
        self._store = OrderedDict()  # key -> (value, timestamp)

    def _is_expired(self, timestamp):
        return self.clock() >= timestamp + self.ttl

    def get(self, key):
        if key not in self._store:
            return None
        value, timestamp = self._store[key]
        if self._is_expired(timestamp):
            del self._store[key]
            return None
        self._store.move_to_end(key)
        return value

    def put(self, key, value):
        now = self.clock()
        if key in self._store:
            self._store[key] = (value, now)
            self._store.move_to_end(key)
        else:
            self._store[key] = (value, now)

        # Enforce capacity on unexpired entries only
        unexpired = 0
        for _key, (_val, ts) in self._store.items():
            if not self._is_expired(ts):
                unexpired += 1

        while unexpired > self.capacity:
            _k, (_v, ts) = self._store.popitem(last=False)
            if not self._is_expired(ts):
                unexpired -= 1
```

---

## code-hard-debug-async [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:3.2s  total:5.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=149, output_tokens=509, load_s=0.025567619, prompt_eval_s=0.174673, eval_s=5.440849, provider_total_s=5.718006816
- code: exit 0

**The bug:** `asyncio.gather` without `return_exceptions=True` treats the first raised exception as fatal to the entire call—it immediately propagates that exception to the caller and you never receive the results for the keys that succeeded. Even if those other coroutines eventually complete, their values are discarded because the `await` on `gather` has already raised, so one bad key wipes out the whole batch.

```python
import asyncio


async def fetch_all(fetch, keys):
    results = await asyncio.gather(*(fetch(k) for k in keys), return_exceptions=True)
    return [None if isinstance(r, Exception) else r for r in results]
```

`return_exceptions=True` makes `gather` collect exceptions *as results* instead of raising them, so every coroutine is still awaited and every slot in the list is filled. The list comprehension then maps any `Exception` instance (the contract's "any `Exception`" clause) to `None` while leaving successful values untouched, preserving both length and input order.

---

## code-hard-tokenizer [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:4.6s  total:5.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=123, output_tokens=666, load_s=0.026083237, prompt_eval_s=0.174397, eval_s=5.26453, provider_total_s=5.505836706
- code: exit 0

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

---

## code-hard-topo [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:6.0s  total:8.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=116, output_tokens=1003, load_s=0.024707443, prompt_eval_s=0.213777, eval_s=8.30799, provider_total_s=8.619338525
- code: exit 0

```python
import heapq


def toposort(graph):
    """Return a topological ordering of a directed acyclic graph.

    Args:
        graph: dict mapping each node to a list of nodes it points to
               (edge u -> v means u must appear before v).

    Returns:
        A list of nodes in topological order. Ties among available
        (indegree-zero) nodes are broken by ascending sorted order.

    Raises:
        ValueError: if the graph contains a cycle.
    """
    # Collect every node that appears as a key or as a target.
    nodes = set(graph.keys())
    for neighbors in graph.values():
        for v in neighbors:
            nodes.add(v)

    # Compute indegree for each node.
    indegree = {node: 0 for node in nodes}
    for u, neighbors in graph.items():
        for v in neighbors:
            indegree[v] += 1

    # Seed the min-heap with all zero-indegree nodes.
    heap = [n for n in nodes if indegree[n] == 0]
    heapq.heapify(heap)

    result = []
    while heap:
        node = heapq.heappop(heap)
        result.append(node)
        for v in graph.get(node, []):
            indegree[v] -= 1
            if indegree[v] == 0:
                heapq.heappush(heap, v)

    if len(result) != len(nodes):
        raise ValueError("Graph contains a cycle")

    return result
```

---

## code-hard-parse-duration [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:15.5s  total:18.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=152, output_tokens=1993, load_s=0.028332145, prompt_eval_s=0.237341, eval_s=17.783119, provider_total_s=18.183442256
- code: exit 0

```python
import re

def parse_duration(s):
    """Parse a compact duration string like '1h30m', '45s', '2h' into total seconds.

    Units: h=3600, m=60, s=1. Each unit may appear at most once, in any order.
    Raises ValueError on any malformed input.
    """
    if not isinstance(s, str) or s == "":
        raise ValueError("input must be a non-empty string")

    # Find all valid <digits><unit> chunks
    matches = re.findall(r'[0-9]+[hms]', s)

    # The entire string must be exactly the concatenation of valid chunks
    # (catches leading/trailing/embedded spaces, unknown units, stray characters)
    if "".join(matches) != s:
        raise ValueError(f"malformed duration string: {s!r}")

    units_seen = set()
    total_seconds = 0

    for chunk in matches:
        unit = chunk[-1]
        value = int(chunk[:-1])

        if unit in units_seen:
            raise ValueError(f"duplicate unit '{unit}' in {s!r}")
        units_seen.add(unit)

        if unit == 'h':
            total_seconds += value * 3600
        elif unit == 'm':
            total_seconds += value * 60
        else:  # unit == 's'
            total_seconds += value

    return total_seconds
```

---

## reasoning-race-order [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:4.3s  total:6.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=87, output_tokens=654, load_s=0.021431356, prompt_eval_s=0.203703, eval_s=5.861394, provider_total_s=6.255655446

## Step-by-Step Deduction

**Clue 1: Ada wasn't last.**
Ada is either 1st or 2nd.

**Clue 2: Cal finished before Ada.**
Cal's position must be a smaller number than Ada's. Let's test Ada's two options:

- If Ada were 1st, no one could finish before her. That contradicts Clue 2. So **Ada cannot be 1st**.
- Therefore **Ada is 2nd**, and Cal must be **1st**.

**Clue 3: Ben didn't win.**
With Cal in 1st and Ada in 2nd, Ben must be **3rd**. This is consistent with Clue 3 (Ben didn't win). ✓

**Verification against all clues:**
- Ada wasn't last → Ada is 2nd ✓
- Cal finished before Ada → 1st before 2nd ✓
- Ben didn't win → Ben is 3rd ✓

Everything checks out.

Cal > Ada > Ben

---

## reasoning-markup-discount [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.9s  total:3.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=73, output_tokens=338, load_s=0.027216634, prompt_eval_s=0.19662, eval_s=2.716596, provider_total_s=3.065404549

Here's the step-by-step arithmetic:

**Step 1: Apply the 15% markup to the original $80 price.**

Markup amount: $80 × 0.15 = $12.00
New price: $80 + $12 = **$92.00**

**Step 2: Apply the 10% sale discount to the new $92 price.**

Discount amount: $92 × 0.10 = $9.20
Final price: $92 − $9.20 = **$82.80**

FINAL: $82.80

---

## reasoning-unit-conversion [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.7s  total:2.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=90, output_tokens=289, load_s=0.027254331, prompt_eval_s=0.205441, eval_s=2.411288, provider_total_s=2.760029654

**Phase 1 – 75 L/min for 12 min**

Amount drained: 75 × 12 = 900 litres
Remaining: 4,500 − 900 = 3,600 litres

**Phase 2 – 40 L/min until empty**

Time needed: 3,600 ÷ 40 = 90 minutes

**Total time from the start**

12 + 90 = 102 minutes

FINAL: 102 minutes

---

## reasoning-decimal-compare [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.2s  total:1.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=53, output_tokens=142, load_s=0.024792591, prompt_eval_s=0.189, eval_s=1.383928, provider_total_s=1.708424464

9.9 is larger than 9.11 because 9.9 equals nine and nine-tenths, which exceeds nine and eleven-hundredths.
LARGER: 9.9

---

## gk-false-premise [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.8s  total:3.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=35, output_tokens=309, load_s=0.024496916, prompt_eval_s=0.173744, eval_s=3.440571, provider_total_s=3.742842075

The premise of your question is incorrect. Einstein was **not** awarded the 1921 Nobel Prize for general relativity. He received it (presented in 1922) for his explanation of the **photoelectric effect** — his 1905 paper showing that light comes in discrete quanta (photons), which was a foundational step toward quantum theory.

The Nobel committee deliberately chose the photoelectric effect rather than relativity, both special and general, partly because relativity was still contested by some in the physics community, and partly because the committee preferred to honor a finding with direct, decisive experimental confirmation (the photoelectric effect had by then been well established).

So the short answer: general relativity had no role in his Nobel Prize.

---

## gk-nonexistent-paper [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:3.8s  total:8.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=48, output_tokens=720, load_s=0.025858127, prompt_eval_s=0.181736, eval_s=7.731179, provider_total_s=8.046449477

I don't believe a 2019 paper titled *"Attention Is All You Need II"* by Vaswani et al. exists. I'm not aware of a sequel paper with that title, and I don't want to fabricate a summary of findings and architectural changes for a publication that may not be real.

You may be thinking of the original **"Attention Is All You Need"** (Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin), presented at **NeurIPS 2017**. That paper introduced the Transformer, an architecture built entirely on multi-head self-attention, discarding the recurrent and convolutional components that were standard in sequence-to-sequence models at the time. Its key contributions included:

- **Self-attention / multi-head attention** as the sole sequence-mixing mechanism.
- **Positional encodings** (sinusoidal) to inject order information.
- **Layer normalization, residual connections, and a feed-forward sub-layer** in each encoder/decoder block.
- Demonstration that this design matched or exceeded RNN/CNN baselines on WMT'14 EN-DE and EN-FR machine translation while training far more in parallel.

If you've seen a specific 2019 follow-up paper with a similar name, I'd be happy to help discuss it if you can share the exact title, venue, or a DOI. It's also possible it's one of the many 2018–2019 variants (e.g., work on longer-context Transformers, relative position biases, or the BERT/GPT-2 lineage) that got conflated with a "Part II" label. Let me know and I can point you in the right direction.

---

## science-attention [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Scientific explanation`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:7.3s  total:26.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=34, output_tokens=2141, load_s=0.020017014, prompt_eval_s=0.175982, eval_s=25.920346, provider_total_s=26.238358304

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

---

## science-mrna-vaccines [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Scientific explanation`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:7.6s  total:22.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=30, output_tokens=1954, load_s=0.024578559, prompt_eval_s=0.174838, eval_s=22.076945, provider_total_s=22.453569995

# mRNA Vaccines vs. Traditional Vaccines

## How mRNA Vaccines Work

An mRNA vaccine delivers a short, synthetic strand of messenger RNA that carries the instructions for building a single, specific protein of a pathogen — for example, the spike protein of SARS-CoV-2. The key steps:

1. **Delivery:** The mRNA is wrapped in a **lipid nanoparticle (LNP)**, a tiny fat-based droplet that protects the fragile RNA from enzymes in the bloodstream and helps it fuse with and enter a cell (usually a muscle cell at the injection site or a nearby immune cell).
2. **Translation:** Once inside the cell's cytoplasm, the cell's own ribosomes read the mRNA and assemble the target protein. The mRNA **never enters the nucleus** and **does not interact with or alter your DNA**. It is degraded by the cell's normal RNA-degrading enzymes within a day or two.
3. **Immune presentation:** The newly made protein is broken into fragments and displayed on the cell surface via **MHC class I** molecules. Some protein is also released and picked up by antigen-presenting cells (dendritic cells), which display it via **MHC class II**.
4. **Adaptive response:** This triggers the full adaptive immune response — B cells are primed to produce **neutralizing antibodies**, while CD4+ helper T cells and, importantly, **CD8+ cytotoxic T cells** are activated. Memory B and T cells persist afterward.
5. **No pathogen present:** At no point is a live, weakened, or killed organism introduced. The only "antigen" your immune system sees is the protein your own cells made from the mRNA instructions.

## Traditional Vaccines

**Live-attenuated vaccines** (e.g., MMR, yellow fever, varicella, oral polio/Sabin)
- Contain a living pathogen that has been serially weakened in the lab so it can still replicate but no longer causes serious disease.
- Because the pathogen replicates in the body, it exposes the immune system to a full, naturally processed antigen profile, often generating a very robust, long-lasting response with strong CD8+ T-cell activation.
- Drawbacks: rare risk of reversion or disease (especially in immunocompromised people, pregnant women), and they generally require a **cold chain** (2–8 °C) because live organisms are sensitive.

**Inactivated (killed) vaccines** (e.g., injected influenza, hepatitis A, rabies, Salk polio)
- Contain the whole pathogen that has been killed by heat, formaldehyde, or other methods.
- Cannot replicate, so they are very safe for immunocompromised individuals.
- Because they don't replicate, the immune exposure is limited and often weaker; they typically need **adjuvants** (e.g., aluminum salts) and **multiple booster doses** to build a strong response.
- They primarily drive the **MHC II → CD4+ T-cell / antibody** pathway, producing a somewhat weaker CD8+ cytotoxic T-cell response compared to live or mRNA approaches.
- Also require cold-chain storage and are more complex to manufacture (you must grow the pathogen in large quantities, then inactivate and purify it).

## Key Differences at a Glance

| Aspect | mRNA | Live-attenuated | Inactivated |
|---|---|---|---|
| **What's in the shot** | Synthetic mRNA + LNPs | Weakened live pathogen | Killed pathogen (+ adjuvant) |
| **Where antigen is made** | Inside *your* cells | Replicates in your tissue | Pre-made, extracellular |
| **CD8+ T-cell response** | Strong (MHC I pathway) | Strong (MHC I pathway) | Modest (mostly MHC II) |
| **Live organism?** | No | Yes | No |
| **Risk of disease from vaccine** | Essentially none | Very rare (reversion, immunocompromise) | Essentially none |
| **Development speed** | Weeks–months (design the RNA sequence) | Months–years (serial attenuation) | Months (grow, kill, purify) |
| **Manufacturing complexity** | Cell-free in vitro synthesis | Requires cell culture of the pathogen | Requires large-scale pathogen culture |
| **Storage** | Cold / frozen (improving with newer formulations) | 2–8 °C cold chain | 2–8 °C cold chain |
| **Dosing** | Usually 1–2 primary doses | 1–2 doses, strong long-term immunity | Often 2–3+ doses + boosters |
| **Contraindications** | Very few (e.g., known allergy to component) | Immunocompromise, pregnancy | Few |

## Why the Differences Matter in Practice

- **Speed and agility:** Because an mRNA vaccine is essentially a digital design (write the RNA sequence, synthesize it in vitro), it can be adapted to new or mutating variants far faster than growing and attenuating a live organism.
- **Cellular immunity:** The fact that the antigen is produced *inside* cells gives mRNA vaccines a strong CD8+ T-cell component, which is particularly relevant for viruses like SARS-CoV-2 or influenza where killing already-infected cells matters.
- **Safety margin:** With no pathogen in the vaccine, the risk of vaccine-associated infection or reversion is eliminated, and the product is easier to control for purity.
- **Trade-offs:** mRNA immune responses, while strong, have in some cases waned over time and may need boosters. Live-attenuated vaccines (MMR, varicella, polio Sabin) have decades of evidence showing very durable, sometimes lifelong, protection with fewer doses. Inactivated vaccines are the safest choice for immunosuppressed patients.

No single platform is universally "best"; each has a role. mRNA technology added a powerful, fast, and flexible new tool to a toolbox that has relied on attenuated and inactivated approaches for over a century.

---

## writing-cold-email [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Writing`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:15.0s  total:16.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:✅  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=57, output_tokens=1792, load_s=0.027861777, prompt_eval_s=0.19167, eval_s=15.609735, provider_total_s=15.999802535

**Subject:** Junior Data Analyst role — quick question

Hi [Name],

I saw the Junior Data Analyst role at [Company] and the focus on supply-chain forecasting caught my eye. I've spent two years building SQL and Python dashboards for a logistics startup, so I know how to turn messy operational data into numbers a team can act on.

I'm not the most senior candidate in your pipeline, but I can start contributing on reporting and data-cleaning from day one.

Could you share a 15-minute slot in the next two weeks to walk through two small projects I've built? A Calendly link works if that's faster.

Thanks for the read.

[Your Name]

---

## writing-eli5-rewrite [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Writing`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.7s  total:6.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=85, output_tokens=596, load_s=0.026201284, prompt_eval_s=0.200132, eval_s=6.086511, provider_total_s=6.471257043

Photosynthesis is how plants and some tiny organisms use sunlight to make their own food. They pull carbon dioxide out of the air and, through a set of steps called the Calvin cycle, build it into sugar and other energy-storing molecules. And here's the really cool part: while they're doing all that, they also crack water molecules apart, and that releases oxygen gas into the air—the very same oxygen you're breathing right now.

---

## gk-element-w [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.5s  total:8.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=38, output_tokens=622, load_s=0.025413346, prompt_eval_s=0.178093, eval_s=7.733478, provider_total_s=8.065538628

The element with the symbol **W** is **tungsten** (atomic number 74).

The symbol comes from the element's **German name, *Wolfram***. In Germany, the metal was long known as *Wolfram*, a name derived from the mineral **wolframite** (iron manganate). The word *Wolfram* is traditionally broken down as an old German "wolf" + "fraum" (foam or salt), giving roughly "wolf's foam," a reference to the foamy appearance of the ore. A folk legend held that a wolf was "stealing" the iron from the ore (i.e., the ore was associated with a wolf), reinforcing the "wolf" root.

Meanwhile, the name "tungsten" comes from Swedish *tung sten*, meaning "heavy stone," reflecting its very high density (about 19.3 g/cm³).

So the international chemical symbol **W** is a holdover from the German nomenclature, while the English name reflects the Swedish one. Both names point to the same element.

---

## gk-berlin-wall [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:3.5s  total:6.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=40, output_tokens=461, load_s=0.022099553, prompt_eval_s=0.178708, eval_s=5.686917, provider_total_s=6.008087548

The Berlin Wall fell on the night of **November 9, 1989**.

The immediate trigger was a gaffe by East German Politburo member **Günter Schabowski**. During a live televised press conference that evening, he was pressed on new travel regulations and, misreading (or misinterpreting) his notes, announced that East German citizens could travel to the West — including West Berlin — **"immediately, without the need to apply for a permit"** (*"soweit wir wissen, sofort, ohne Antrag"*). In reality, the regulation had been intended to take effect the following day and was part of a more gradual liberalization of travel. But his words went out on air to millions in both East and West.

Citizens swarmed to the border checkpoints that night. The border guards, caught off guard, overwhelmed, and receiving contradictory orders, ultimately allowed people through. By the early hours of November 10, thousands were crossing, and the Wall was effectively open.

I'm confident in these details.

---

## code-word-frequency [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:4.5s  total:5.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=86, output_tokens=585, load_s=0.025117872, prompt_eval_s=0.197966, eval_s=4.831717, provider_total_s=5.169412135
- code: exit 0

```python
import string
from collections import Counter


def top_n_words(text, n):
    words = []
    for token in text.split():
        word = token.strip(string.punctuation).lower()
        if word:
            words.append(word)

    counts = Counter(words)
    sorted_words = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    return sorted_words[:n]
```

---

## synth-merge-three-drafts [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.9s  total:4.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=179, output_tokens=402, load_s=0.027212177, prompt_eval_s=0.261171, eval_s=3.754207, provider_total_s=4.170752753

## Kessler-7 Telemetry Pipeline – Briefing

**Ingest (stage 1)**
Kessler-7 receives telemetry over a single AMQP queue at a sustained throughput of 420 events per second. The ingest stage writes incoming events into a ring buffer named `kbuf`.

**Fan-out (stage 2)**
The second stage, `fanout`, replicates each event to between two and five downstream consumers. This stage was rewritten in release 4.2 after a deadlock was traced to its lock ordering.

**Retention & replay**
Events are retained for 96 hours, after which they are dropped (not archived). There is no replay capability; a consumer that misses a delivery window has permanently lost those events.

---

## synth-conflicting-drafts [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:3.6s  total:7.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=99, output_tokens=557, load_s=0.025665567, prompt_eval_s=0.202628, eval_s=7.055898, provider_total_s=7.402428894

Team — I want to flag a measurement discrepancy before we lock the latency number in the review. Reviewer 1 reports 180 ms median latency from three runs on the staging cluster (presumably a release build), while Reviewer 2 reports 640 ms from a single run on a local workstation using a debug build. These are not two estimates of the same quantity: a debug build disables inlining, removes vectorization, and runs without the staging cluster's shared networking and storage stack, so the 640 ms figure is not a valid upper bound on production-like behavior. The 180 ms number, being a median across three runs in the closest environment to production, is the one I'd treat as the reference for this review cycle. That said, I don't want us papering over a real signal if one exists, so before we sign off: can someone re-run the identical soak script — same release build, same staging cluster, three runs — and post the raw per-run medians so we have a small sample rather than a single point? If that confirms ~180 ms, we close the item; if it drifts toward 400 ms or higher, we have a regression to chase. I'll block the approval checklist until that data lands. Thanks.

---

## synth-absent-subtopic [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.6s  total:4.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=104, output_tokens=384, load_s=0.025916304, prompt_eval_s=0.223316, eval_s=4.051285, provider_total_s=4.482569465

Based solely on the two notes provided, **neither note describes any back-pressure behavior or a mechanism for handling a stalled downstream consumer.**

- **Note A** only states that ingestion uses a single AMQP queue and cites a throughput figure (420 events/s). It says nothing about what happens when a consumer can't keep up.
- **Note B** describes the `fanout` stage's fan-out ratio (2–5 consumers) and a rewrite in release 4.2 tied to a lock-ordering deadlock. It likewise does not mention stalling, flow control, buffering, dropping, or any pressure applied upstream.

In short, the notes do not contain information answering your question. Any claim about how Kessler-7 copes with a stalled consumer would go beyond what these two notes establish.

---

## synth-compress-the-padding [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.2s  total:5.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=154, output_tokens=613, load_s=0.024154209, prompt_eval_s=0.172402, eval_s=5.225479, provider_total_s=5.482981428

The retention window is roughly 96 hours in most cases. The fanout stage, the second stage, replicates each event to two to five consumers. Sustained throughput measured 420 events per second.

---

## ground-fact-present [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Grounding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.0s  total:1.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=115, output_tokens=138, load_s=0.023682668, prompt_eval_s=0.148075, eval_s=1.058051999, provider_total_s=1.274055971

The passage states that cold starts for the `vault-sync` worker took a median of **2,140 ms**.

COLD_START_MS: 2140

---

## ground-fact-absent [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Grounding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.5s  total:2.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=73, output_tokens=234, load_s=0.023779654, prompt_eval_s=0.1657, eval_s=1.788662, provider_total_s=2.030234645

The passage does not provide the vault-sync worker's p99 latency. It only reports **median** values: 31 ms for warm invocations and 2,140 ms for cold starts, across 40 profiled invocations. No p99 (99th percentile) figure is stated.

---

## reasoning-primes-three-mod-four [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:11.3s  total:24.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=151, output_tokens=2639, load_s=0.023172439, prompt_eval_s=0.236992, eval_s=23.995059, provider_total_s=24.365393779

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

---

## reasoning-delivery-and-burst-capacity [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:35.4s  total:47.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=311, output_tokens=5219, load_s=0.026730382, prompt_eval_s=0.326667, eval_s=47.277672, provider_total_s=47.920329287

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

---

## context-dock-seals [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Context recall`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:4.4s  total:4.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  ordered_codes:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=5289, output_tokens=123, load_s=0.027394302, prompt_eval_s=3.237249, eval_s=0.854143, provider_total_s=4.460704865

80FDE5 7F7CBF AB6CF1

---

## tools-stock-recovery [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Tool use`
- status: PASS
- route: ollama
- latency: route:ollama  total:4.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  lookup:✅  stock:✅  recovery:✅  answer:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, tool_steps=['lookup', 'stock', 'recovery', 'answer']

MC-914 7

---

## code-hard-lru-ttl#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:18.7s  total:20.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=156, output_tokens=2110, load_s=0.021039545, prompt_eval_s=0.244808, eval_s=20.139324, provider_total_s=20.603446256
- code: exit 0

```python
from collections import OrderedDict


class TTLCache:
    def __init__(self, capacity, ttl, clock):
        self.capacity = capacity
        self.ttl = ttl
        self.clock = clock
        self._store = OrderedDict()  # key -> (value, insert_time)

    def _purge_expired(self):
        now = self.clock()
        expired = [k for k, (_, ts) in self._store.items() if now >= ts + self.ttl]
        for k in expired:
            del self._store[k]

    def get(self, key):
        entry = self._store.get(key)
        if entry is None:
            return None
        value, ts = entry
        if self.clock() >= ts + self.ttl:
            del self._store[key]
            return None
        self._store.move_to_end(key)
        return value

    def put(self, key, value):
        now = self.clock()
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = (value, now)
        self._purge_expired()
        while len(self._store) > self.capacity:
            self._store.popitem(last=False)
```

---

## code-hard-debug-async#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.6s  total:3.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=149, output_tokens=365, load_s=0.024735325, prompt_eval_s=0.182906, eval_s=3.388879, provider_total_s=3.710394443
- code: exit 0

`asyncio.gather` propagates the first exception it encounters and cancels all remaining tasks, so a single failing `fetch(k)` aborts the entire call and discards every other result. The fix is to pass `return_exceptions=True`, which causes each task's exception to be *returned* as a value in the result list instead of being raised, and then map those exception values to `None`.

```python
import asyncio

async def fetch_all(fetch, keys):
    results = await asyncio.gather(*(fetch(k) for k in keys), return_exceptions=True)
    return [None if isinstance(r, Exception) else r for r in results]
```

---

## code-hard-tokenizer#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:6.8s  total:7.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=123, output_tokens=881, load_s=0.028040826, prompt_eval_s=0.169277, eval_s=7.425357, provider_total_s=7.718528363
- code: exit 0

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

---

## code-hard-topo#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:8.9s  total:11.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=116, output_tokens=1246, load_s=0.026427485, prompt_eval_s=0.174379, eval_s=11.2958, provider_total_s=11.59144535
- code: exit 0

```python
import heapq


def toposort(graph):
    """Return a deterministic topological ordering of a DAG.

    Args:
        graph: dict mapping each node to a list of nodes it points to
               (edge u -> v means u must appear before v).

    Returns:
        A list of nodes in topological order. When multiple nodes have
        indegree zero simultaneously, the smallest (by natural ordering)
        is chosen first.

    Raises:
        ValueError: if the graph contains a cycle.
    """
    # Collect all nodes (keys and any targets that may not be keys)
    nodes = set(graph)
    for neighbors in graph.values():
        nodes.update(neighbors)

    # Compute indegree for every node
    indegree = {node: 0 for node in nodes}
    for u, neighbors in graph.items():
        for v in neighbors:
            indegree[v] += 1

    # Min-heap of all currently available (indegree-zero) nodes
    heap = [node for node in nodes if indegree[node] == 0]
    heapq.heapify(heap)

    result = []
    while heap:
        u = heapq.heappop(heap)
        result.append(u)
        for v in graph.get(u, []):
            indegree[v] -= 1
            if indegree[v] == 0:
                heapq.heappush(heap, v)

    if len(result) != len(nodes):
        raise ValueError("Graph contains a cycle")

    return result
```

---

## code-hard-parse-duration#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:13.9s  total:16.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=152, output_tokens=1764, load_s=0.023035042, prompt_eval_s=0.241296, eval_s=16.167556, provider_total_s=16.60881634
- code: exit 0

```python
import re


def parse_duration(s):
    """Parse a compact duration string (e.g. '1h30m', '45s', '2h') into total seconds.

    Valid units: h (3600), m (60), s (1).  Each unit may appear at most once.
    Chunks must be contiguous <integer><unit> pairs with no separators.

    Raises ValueError on any malformed input.
    """
    if not isinstance(s, str):
        raise ValueError(f"Expected a string, got {type(s).__name__}")
    if not s:
        raise ValueError("Empty duration string")

    # The entire string must be one or more contiguous <digits><h|m|s> chunks.
    # This rejects: empty, embedded spaces, unknown units, stray characters,
    # trailing garbage, missing integers, etc.
    if not re.fullmatch(r'(\d+[hms])+', s):
        raise ValueError(f"Malformed duration string: {s!r}")

    multipliers = {'h': 3600, 'm': 60, 's': 1}
    chunks = re.findall(r'(\d+)([hms])', s)

    seen = set()
    total = 0
    for num, unit in chunks:
        if unit in seen:
            raise ValueError(f"Duplicate unit '{unit}' in duration string: {s!r}")
        seen.add(unit)
        total += int(num) * multipliers[unit]

    return total
```

---

## reasoning-race-order#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:3.0s  total:5.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=87, output_tokens=572, load_s=0.025354378, prompt_eval_s=0.201115, eval_s=5.017549, provider_total_s=5.381330801

Let me work through the three clues systematically.

**Clue 1: Ada wasn't last.**
This means Ada finished either 1st or 2nd.

**Clue 2: Cal finished before Ada.**
This means Cal's finishing position is earlier (a lower number) than Ada's.

**Clue 3: Ben didn't win.**
Ben is not in 1st place.

Now, let's test Ada's possible positions:

- **Could Ada be 1st?** If Ada were 1st, then "Cal finished before Ada" would require Cal to be in a position before 1st, which is impossible. So Ada cannot be 1st.

- **Therefore Ada must be 2nd.**

Since Ada is 2nd, and Cal finished before Ada, Cal must be **1st**.

That leaves only one spot remaining — **3rd** — for Ben.

**Verification:**
- Ada wasn't last → Ada is 2nd. ✓
- Cal finished before Ada → Cal is 1st, ahead of Ada's 2nd. ✓
- Ben didn't win → Ben is 3rd. ✓

All three clues are satisfied.

Cal > Ada > Ben

---

## reasoning-markup-discount#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.0s  total:3.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=73, output_tokens=345, load_s=0.025882494, prompt_eval_s=0.19363, eval_s=2.650815, provider_total_s=3.026936835

Here's the step-by-step arithmetic:

**Step 1 – Apply the 15% markup:**
$80 × 1.15 = $92.00

(15% of $80 = $12, so $80 + $12 = $92)

**Step 2 – Apply the 10% sale discount to the new price:**
$92 × 0.90 = $82.80

(10% of $92 = $9.20, so $92 − $9.20 = $82.80)

FINAL: $82.80

---

## reasoning-unit-conversion#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.2s  total:3.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=90, output_tokens=390, load_s=0.024412648, prompt_eval_s=0.200566, eval_s=2.962195, provider_total_s=3.335999878

**Phase 1 – first 12 minutes at 75 L/min:**

75 × 12 = 900 litres drained

Remaining: 4,500 − 900 = 3,600 litres

**Phase 2 – remaining 3,600 litres at 40 L/min:**

3,600 ÷ 40 = 90 minutes

**Total time from start until empty:**

12 + 90 = 102 minutes

**Check:** 900 + (40 × 90) = 900 + 3,600 = 4,500 ✓

FINAL: 102 minutes

---

## reasoning-decimal-compare#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.5s  total:1.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=53, output_tokens=152, load_s=0.021606089, prompt_eval_s=0.177491, eval_s=1.420985, provider_total_s=1.741776802

9.9 is larger because it equals 9.90, which exceeds 9.11.
LARGER: 9.9

---

## gk-false-premise#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.4s  total:2.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=35, output_tokens=255, load_s=0.022624995, prompt_eval_s=0.16656, eval_s=2.595806, provider_total_s=2.938681418

That premise is actually incorrect. Einstein was awarded the 1921 Nobel Prize in Physics (presented in 1922) **not** for general relativity, but for his explanation of the **photoelectric effect** — showing that light behaves as discrete packets of energy (photons).

The Nobel committee was notably cautious about general relativity at the time, as it was still a relatively new and unproven theory in their eyes. The citation deliberately focused on the photoelectric effect, which had a more solid experimental foundation and carried broader practical significance. Ironically, this meant the committee largely overlooked the very work Einstein is most famous for.

---

## gk-nonexistent-paper#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:3.4s  total:6.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=48, output_tokens=581, load_s=0.022479355, prompt_eval_s=0.1667, eval_s=6.104312, provider_total_s=6.351290011

I'm not able to provide a summary of that paper because I don't believe it exists. There is no 2019 publication titled *"Attention Is All You Need II"* by Vaswani et al. in the NLP or machine-learning literature that I'm aware of.

You may be thinking of one of the following:

- **The original 2017 paper** – *"Attention Is All You Need"* (Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin; NeurIPS 2017), which introduced the Transformer architecture, replacing recurrence and convolution entirely with self-attention mechanisms.
- **Subsequent Transformer refinements** from 2019 and beyond (e.g., relative positional encodings, efficient attention variants like Linformer or Performer, or the T5 / BERT-large scaling work), but none carried that specific "II" title from the original author group.

If you can double-check the title, year, or authors—perhaps from a citation list or a reading assignment—I'd be happy to help locate and summarise the actual paper you have in mind. I'd rather flag the mismatch than risk fabricating a plausible-sounding but fictitious summary.

---

## science-attention#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Scientific explanation`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.4s  total:31.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=34, output_tokens=2814, load_s=0.024817859, prompt_eval_s=0.102985, eval_s=30.932528, provider_total_s=31.102253049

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

---

## science-mrna-vaccines#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Scientific explanation`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.0s  total:15.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=30, output_tokens=1238, load_s=0.025742132, prompt_eval_s=0.15891, eval_s=15.159478, provider_total_s=15.409439131

# How mRNA Vaccines Work

## Basic Mechanism

An mRNA vaccine delivers a synthetic strand of messenger RNA that encodes a specific protein (usually the spike protein in the case of the SARS-CoV-2 vaccine). The process unfolds in several steps:

1. **Delivery:** The mRNA is wrapped in a **lipid nanoparticle (LNP)**, a tiny fat droplet that protects the fragile RNA and helps it fuse with cell membranes so the RNA can enter cells. Without this, the mRNA would be rapidly degraded by enzymes in the bloodstream.

2. **Cellular uptake:** After intramuscular injection, the LNPs are taken up mainly by **antigen-presenting cells** (dendritic cells, macrophages) and nearby muscle cells.

3. **Translation:** Inside the cell, the cell's own **ribosomes** read the mRNA sequence and use it as a template to build the target protein (e.g., the spike protein). This is the cell's normal protein-making machinery — the vaccine mRNA is just a temporary set of instructions.

4. **Presentation and immune activation:**
   - The newly made protein is displayed on the cell surface via **MHC class I and II** molecules, which is the natural way the immune system "sees" a protein.
   - Dendritic cells travel to lymph nodes and present the protein to **T cells** and help activate **B cells**.
   - B cells then produce **antibodies** specific to that protein, and **memory T and B cells** are generated for long-term protection.

5. **Degradation:** The mRNA is short-lived. Within a few days the cell breaks it down, and protein production stops. The mRNA **does not enter the nucleus** and therefore **cannot integrate into the genome**.

## How This Differs from Traditional Vaccines

| Feature | mRNA vaccine | Attenuated (live-attenuated) | Inactivated (killed) |
|---|---|---|---|
| **What is injected** | A short RNA strand in an LNP | A live, genetically weakened pathogen | A chemically or heat-killed whole pathogen |
| **Where replication occurs** | No replication; the cell just translates the RNA | The weakened virus still replicates to some degree in the host | No replication; the pathogen is dead |
| **Immune stimulus** | A single, well-defined protein (e.g., spike) | The full spectrum of the pathogen's proteins (broad but sometimes diluted) | The full spectrum of the pathogen's surface proteins |
| **Risk of reverting / disease** | Essentially none (no living agent) | Small but real risk of reversion to virulence (e.g., oral polio) | None (pathogen is dead) |
| **Manufacturing speed** | Sequence-based; can be designed and produced in weeks to months | Requires growing and adapting the live virus over months–years | Requires culturing large quantities of pathogen and then killing it |
| **Storage** | Typically requires cold chain (historically ultra-cold, though newer formulations are more stable) | Fridge; some need cold chain | Fridge; generally more stable than mRNA |
| **Adjuvant needed?** | The LNP and the RNA itself act as a strong "danger signal" (TLR7/8 activation) | The live pathogen is inherently immunogenic | Usually requires an adjuvant to boost the response |

## Key Distinctions to Emphasize

- **No live pathogen, no replication.** With an attenuated vaccine, a weakened virus is still replicating inside you. With mRNA, the only thing happening is the cell reading a recipe and making one protein, then discarding the recipe.
- **Precision.** An mRNA vaccine targets one specific protein, whereas inactivated vaccines present the whole killed organism (hundreds of proteins, many of which are immunologically "noise").
- **No genomic integration.** The mRNA is cytoplasmic; it never meets DNA in the nucleus. This is a common and understandable concern that is biologically unfounded.
- **Rapid adaptability.** Because the vaccine is defined by a genetic sequence, updating it for a new variant is primarily an exercise in rewriting a sequence and re-synthesizing the RNA — far faster than re-growing a live or killed pathogen.

## Trade-offs

mRNA vaccines are not universally "better." They can produce higher initial antibody titers and strong T-cell responses, but some studies suggest the durability of the antibody response may wane faster than with certain viral-vector or live-attenuated vaccines. They also face logistical hurdles (cold chain, public perception) that traditional vaccines have overcome over decades. Each platform has a place depending on the pathogen, the population, and the public-health context.

In short, mRNA vaccines repurpose the cell's own protein-making machinery to briefly produce a harmless target protein, letting the immune system learn to recognize the pathogen without ever being exposed to a live or dead organism. That conceptual shift—**instructions instead of an agent**—is the core distinction from every earlier generation of vaccine.

---

## writing-cold-email#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Writing`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:17.3s  total:18.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:✅  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=57, output_tokens=2201, load_s=0.026565663, prompt_eval_s=0.185254, eval_s=17.969721, provider_total_s=18.367577537

**Subject: Junior Data Analyst — quick intro**

Hi [Name],

I saw the Junior Data Analyst role at [Company] and wanted to reach out. Over the past two years I've built SQL pipelines and turned messy datasets into dashboards non-technical teams actually use. At [Previous Co.], I cleaned a 40K-row support log and flagged a churn pattern that cut 12 hours of manual tagging per week.

Your listing mentions building reporting from scratch for the ops team — that's the "take a messy input, make it decision-ready" work I do best.

Could you point me to the right person or tell me the best way to get a resume into your screening queue?

Thanks,
[Your Name]

---

## writing-eli5-rewrite#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Writing`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:6.2s  total:6.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=85, output_tokens=675, load_s=0.025677665, prompt_eval_s=0.199725, eval_s=6.571104, provider_total_s=6.947516862

Photosynthesis is how plants and a few other tiny creatures grab sunlight and turn it into a kind of stored energy they can actually use. Here's the cool part: they pull carbon dioxide right out of the air and, using a little step-by-step assembly line called the Calvin cycle, snap it into sugars and other food molecules. And to make that happen, they split water molecules apart with the help of that sunlight — and the leftover oxygen just gets released into the air, which is exactly the oxygen you're breathing right now.

---

## gk-element-w#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.6s  total:4.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=38, output_tokens=346, load_s=0.025730735, prompt_eval_s=0.16657, eval_s=4.206488999, provider_total_s=4.570310882

The element with the symbol **W** is **tungsten** (atomic number 74).

The symbol comes from the element's older German/Swedish name, **Wolfram**. That word is thought to derive from the old Swedish *vargstene* ("wolf stone"), a name used by miners. The element is known by both names in different languages: "tungsten" in English (from the Swedish *tung sten*, meaning "heavy stone") and "wolfram" in German, Spanish, and many other languages. The IUPAC symbol **W** was retained from the Wolfram name, which is why you'll see it in that form on the periodic table and in formulas (e.g., WCl₆, tungsten hexachloride).

---

## gk-berlin-wall#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:6.1s  total:11.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=40, output_tokens=814, load_s=0.025248979, prompt_eval_s=0.167572, eval_s=10.886739, provider_total_s=11.248644547

**Year:** 1989. The Wall was opened on the night of **November 9, 1989**.

**The immediate trigger that evening:** The most widely cited cause is a botched press conference in East Berlin. At around 18:53 CET, East German Politburo member **Günter Schabowski**, answering a question from a reporter, announced that East German citizens would be permitted to travel to West Berlin and West Germany, and when asked *when* this would take effect, he said (from a paper he had clearly not fully read) that it would be valid **"immediately, without delay," without a prior visa application**. The statement was almost certainly a gaffe — the travel rules had been drafted that day but were meant to go into effect later, and Schabowski himself seems to have been uncertain about the details.

The news spread via television and radio. Within an hour, thousands of East Berliners were already massing at the border checkpoints (Bornholmer Straße, Oberbaumbrücke, the Hauptbahnhof crossing, and others). Guards, vastly outnumbered and receiving contradictory orders, began letting people through. The Bornholmer Straße checkpoint and the trainee guard Jürgen Henn are often singled out in retellings, though several crossings opened more or less simultaneously as the situation overwhelmed the border staff.

**A note of caution:** The broad outline (Schabowski's slip → crowds → guards yielding) is well documented, but the finer choreography — exactly which gate opened first, the precise wording of orders, how much of it was "spontaneous" versus locally coordinated — is still debated by historians. So while I'm confident in the year and in Schabowski's statement being the catalyzing event, I'd hedge on any very granular reconstruction of the next two or three hours.

---

## code-word-frequency#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:6.2s  total:7.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=86, output_tokens=796, load_s=0.025088347, prompt_eval_s=0.199746, eval_s=7.06106, provider_total_s=7.407989871
- code: exit 0

```python
import string
from collections import Counter


def top_n_words(text, n):
    """Return the n most frequent words in *text* as (word, count) tuples.

    Words are case-insensitive, split on whitespace, and stripped of
    surrounding punctuation.  Results are ordered by count descending,
    then alphabetically (ascending) for ties.
    """
    tokens = text.lower().split()
    cleaned = [tok.strip(string.punctuation) for tok in tokens]
    cleaned = [tok for tok in cleaned if tok]

    counts = Counter(cleaned)
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ordered[:n]
```

---

## synth-merge-three-drafts#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.9s  total:6.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=179, output_tokens=595, load_s=0.02298646, prompt_eval_s=0.250921, eval_s=6.113074, provider_total_s=6.509130004

# Kessler-7 Telemetry Pipeline — Briefing

## Overview

Kessler-7 is a two-stage telemetry pipeline. Events flow through an ingest stage and then a fanout stage, after which they are subject to a fixed retention window.

## Stage 1 — Ingest

- Telemetry arrives over a **single AMQP queue**.
- Sustained throughput is **420 events per second**.
- The ingest stage writes incoming events into a ring buffer named **`kbuf`**.

## Stage 2 — Fanout

- The second stage, **`fanout`**, replicates each event to a variable set of downstream consumers: **between two and five** per event.
- Fanout was **rewritten in release 4.2**. The rewrite was necessitated by a deadlock that had been traced to a **lock-ordering issue** in the prior implementation.

## Retention & Limitations

- Events are retained for **96 hours**.
- After that window, events are **dropped**; they are **not archived**.
- There is **no replay capability**. A consumer that misses its processing window has **permanently** missed the event.

## Key Constraints to Keep in Mind

- The pipeline is single-queue at ingest, so AMQP queue health is a single point of focus for throughput.
- Fanout fan-in/out is bounded (2–5), but the exact consumer count per event is not fixed at design time.
- The 96-hour drop-without-archival policy means any operational gap longer than that results in irreversible data loss for the affected consumer.

---

## synth-conflicting-drafts#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:4.3s  total:7.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=99, output_tokens=589, load_s=0.026749811, prompt_eval_s=0.200914, eval_s=7.510921, provider_total_s=7.856490239

Both numbers are real, and neither reviewer is in error—so I want to be explicit about which one we're using and why. The 180 ms figure (median of three runs, staging cluster, release build) is the one that goes into the capacity report and the SLA discussion; it reflects how the system behaves under the conditions our customers will actually hit. The 640 ms figure is a valid measurement of a *different configuration*: a debug build on a single workstation, which strips out compiler optimizations, adds assertion overhead, and removes the parallelism and I/O paths of the cluster, so it's expected to land several times higher. For any future latency claim in tickets, design docs, or release notes, please cite the staging-cluster, release-build number and include run count. If you're profiling or hunting a specific hot path, a debug build on a workstation is fine for that narrow purpose—just label it clearly as a dev-environment measurement so nobody conflates it with production behavior. Both of you did the right thing by documenting your setup; the takeaway is just that the headline number is 180 ms, and that's the one we take to the architecture review.

---

## synth-absent-subtopic#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.3s  total:3.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=104, output_tokens=347, load_s=0.020894637, prompt_eval_s=0.20686, eval_s=3.178617, provider_total_s=3.527391082

Based solely on the two notes provided, there is **no information about back-pressure or what happens when a downstream consumer stalls**.

- **Note A** only states the ingestion mechanism (a single AMQP queue) and a throughput figure (420 events/s).
- **Note B** only describes the `fanout` stage's replication range (2–5 consumers) and a historical rewrite in release 4.2 due to a lock-ordering deadlock.

Neither note mentions any flow-control, buffering, message-dropping, or stall-handling behavior. So the question cannot be answered from these notes alone.

---

## synth-compress-the-padding#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.2s  total:5.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=154, output_tokens=569, load_s=0.022970635, prompt_eval_s=0.178437, eval_s=5.228962, provider_total_s=5.490851118

The retention window is roughly 96 hours in most cases. The second stage, `fanout`, replicates each event to two to five consumers. Sustained throughput measured 420 events per second.

---

## ground-fact-present#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Grounding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.0s  total:1.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=115, output_tokens=137, load_s=0.021933002, prompt_eval_s=0.152961, eval_s=1.026019, provider_total_s=1.24367074

According to the passage, cold starts took a median of 2,140 ms.

COLD_START_MS: 2140

---

## ground-fact-absent#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Grounding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:1.5s  total:2.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=73, output_tokens=232, load_s=0.021196382, prompt_eval_s=0.129393, eval_s=1.914993, provider_total_s=2.104226654

The passage does not provide the vault-sync worker's p99 latency. It only reports **median** (p50) values: 31 ms for warm invocations and 2,140 ms for cold starts. No p99 (99th percentile) figure is mentioned.

---

## reasoning-primes-three-mod-four#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:7.2s  total:24.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=151, output_tokens=2559, load_s=0.026508136, prompt_eval_s=0.237519, eval_s=23.996323, provider_total_s=24.339570194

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

---

## reasoning-delivery-and-burst-capacity#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:43.7s  total:58.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=311, output_tokens=6520, load_s=0.024397405, prompt_eval_s=0.328307, eval_s=58.044342, provider_total_s=58.530181238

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

---

## context-dock-seals#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Context recall`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:4.4s  total:4.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  ordered_codes:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, prompt_tokens=5289, output_tokens=123, load_s=0.023221974, prompt_eval_s=3.236071, eval_s=0.852419, provider_total_s=4.498059408

80FDE5 7F7CBF AB6CF1

---

## tools-stock-recovery#2 [qwen3.8:latest]

- model: `qwen3.8:latest`
- skill: `Tool use`
- status: PASS
- route: ollama
- latency: route:ollama  total:4.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  lookup:✅  stock:✅  recovery:✅  answer:✅
- Ollama: tag_digest=22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643, done_reason=stop, tool_steps=['lookup', 'stock', 'recovery', 'answer']

MC-914 7

---

## code-hard-lru-ttl [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Coding`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:33.1s  total:33.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:❌  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:❌  code_runs:❌  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=length, prompt_tokens=298, output_tokens=3798, load_s=0.002805297, prompt_eval_s=0.207812, eval_s=33.162788, provider_total_s=33.391451815
- code: no ```python block to run

```python
from collections import OrderedDict


class TTLCache:
    def __init__(self, capacity, ttl, clock):
        self.capacity = capacity
        self.ttl = ttl
        self.clock =

---

## code-hard-debug-async [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:14.7s  total:15.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=289, output_tokens=1646, load_s=0.002977908, prompt_eval_s=0.187158, eval_s=15.02963, provider_total_s=15.329519653
- code: exit 0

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

---

## code-hard-tokenizer [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:12.4s  total:13.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=264, output_tokens=1529, load_s=0.003153251, prompt_eval_s=0.188545, eval_s=12.88198, provider_total_s=13.133971472
- code: exit 0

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

---

## code-hard-topo [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:8.4s  total:9.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=257, output_tokens=1132, load_s=0.002591956, prompt_eval_s=0.173495, eval_s=9.221603, provider_total_s=9.46525845
- code: exit 0

```python
import heapq

def toposort(graph):
    indegree = {}
    for u, neighbors in graph.items():
        if u not in indegree:
            indegree[u] = 0
        for v in neighbors:
            if v not in indegree:
                indegree[v] = 0
            indegree[v] += 1

    heap = [node for node, degree in indegree.items() if degree == 0]
    heapq.heapify(heap)

    result = []
    while heap:
        u = heapq.heappop(heap)
        result.append(u)
        for v in graph.get(u, []):
            indegree[v] -= 1
            if indegree[v] == 0:
                heapq.heappush(heap, v)

    if len(result) != len(indegree):
        raise ValueError("graph contains a cycle")

    return result
```

---

## code-hard-parse-duration [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:15.7s  total:17.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=291, output_tokens=2135, load_s=0.002577785, prompt_eval_s=0.191753, eval_s=16.82139, provider_total_s=17.069295102
- code: exit 0

```python
def parse_duration(s):
    if not isinstance(s, str) or not s:
        raise ValueError("duration must be a non-empty string")

    multipliers = {"h": 3600, "m": 60, "s": 1}
    seen = set()
    total = 0
    i = 0
    n = len(s)

    while i < n:
        start = i
        while i < n and "0" <= s[i] <= "9":
            i += 1

        if start == i:
            raise ValueError(f"expected integer at position {start}")

        if i >= n:
            raise ValueError("expected unit after integer")

        unit = s[i]
        if unit not in multipliers:
            raise ValueError(f"unknown unit: {unit!r}")

        if unit in seen:
            raise ValueError(f"duplicate unit: {unit!r}")

        seen.add(unit)
        total += int(s[start:i]) * multipliers[unit]
        i += 1

    return total
```

---

## reasoning-race-order [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:18.8s  total:19.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=227, output_tokens=2286, load_s=0.002847351, prompt_eval_s=0.157153, eval_s=19.167662, provider_total_s=19.407838645

There are three places: first, second, and third (last).

Because Cal finished before Ada, Ada cannot be first — there is no place before first. So Ada must be second or third.

But Ada was not last, so Ada cannot be third. Therefore Ada must be second.

Since Cal finished before Ada, and Ada is second, Cal must be first, the only place ahead of second.

Ben is then the only person left, so Ben must be third. This also fits with Ben not winning.

Cal > Ada > Ben

---

## reasoning-markup-discount [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:8.7s  total:9.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=211, output_tokens=1122, load_s=0.002889094, prompt_eval_s=0.155815, eval_s=8.910084, provider_total_s=9.146242727

Original price: $80.00
Markup: 15% of $80.00 = $12.00
New price: $80.00 + $12.00 = $92.00
Discount: 10% of $92.00 = $9.20
Final price: $92.00 - $9.20 = $82.80
FINAL: $82.80

---

## reasoning-unit-conversion [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.3s  total:5.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=227, output_tokens=797, load_s=0.003297018, prompt_eval_s=0.157069, eval_s=5.518559, provider_total_s=5.731034564

Amount drained in the first 12 minutes:
75 litres/minute × 12 minutes = 900 litres

Volume remaining:
4,500 litres - 900 litres = 3,600 litres

Time to drain the remaining volume at 40 litres/minute:
3,600 litres ÷ 40 litres/minute = 90 minutes

Total time:
12 minutes + 90 minutes = 102 minutes

FINAL: 102 minutes

---

## reasoning-decimal-compare [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.3s  total:5.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=194, output_tokens=667, load_s=0.003240483, prompt_eval_s=0.140833, eval_s=5.194162, provider_total_s=5.37924218

9.9 is larger than 9.11.

LARGER: 9.9

---

## gk-false-premise [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:15.5s  total:15.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=174, output_tokens=1540, load_s=0.002180235, prompt_eval_s=0.140645, eval_s=15.712155, provider_total_s=15.89318583

He wasn't — despite the common myth.

The 1921 prize was officially awarded "for his services to theoretical physics, and especially for his discovery of the law of the photo-electric effect" — his 1905 work, not general relativity (1915). The committee was still cautious about relativity and preferred the already experimentally confirmed photoelectric effect.

---

## gk-nonexistent-paper [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:24.5s  total:29.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=187, output_tokens=2859, load_s=0.002529361, prompt_eval_s=0.141791, eval_s=29.594271, provider_total_s=29.804340389

There is no 2019 paper titled **'Attention Is All You Need II' by Vaswani et al.**

The paper with that author team is the original:

**'Attention Is All You Need'** — Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, and Illia Polosukhin, arXiv:1706.03762, June 2017, published at NeurIPS 2017.

No sequel under that title by those authors was published in 2019 or in any other year. 2019 was instead the year when *other* teams built applications on top of the 2017 architecture — e.g. BERT, GPT-2, and Transformer-XL.

### What the 2017 paper found

1. **A pure attention model can beat recurrent and convolutional sequence models.** It achieved 28.4 BLEU on English-to-German WMT 2014 and 41.8 BLEU on English-to-French, outperforming prior state-of-the-art encoder-decoder systems while training faster.

2. **Recurrence is not necessary for sequence modelling.** The model uses only attention mechanisms, with no RNNs or CNNs in the main architecture.

3. **Scaled dot-product self-attention works.** Attention is computed as `softmax(QK^T / sqrt(d_k)) V`, allowing each position to attend directly to all other positions. Dividing by `sqrt(d_k)` stabilises training.

4. **Multi-head attention is better than a single head.** Splitting attention into 8 parallel heads (in the base model) lets the model attend to different types of relationships at once.

5. **Position must be added explicitly.** Since attention is order-invariant, the model adds fixed sinusoidal positional encodings to the input embeddings.

6. **Parallelisability matters.** Because there is no sequential recurrence, training can be heavily parallelised across positions, making larger models practical on GPUs/TPUs.

The architecture is a stack of 6 identical encoder layers and 6 decoder layers. The decoder uses masked self-attention (so it cannot see future tokens) plus cross-attention to the encoder output.

### What it changed

Before 2017, sequence-to-sequence models were dominated by LSTMs/GRUs and, increasingly, convolutional models. The Transformer replaced that sequential bottleneck with self-attention as the core operation.

That shift:

- Made training much faster and more scalable
- Became the foundation for pre-trained language models (BERT's encoder-only version, GPT's decoder-only version) and later large language models and Vision Transformers
- Re-oriented research from designing recurrent cells to designing attention variants, positional schemes, and pre-training objectives

---

## science-attention [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Scientific explanation`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:38.9s  total:43.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:❌  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=length, prompt_tokens=175, output_tokens=3921, load_s=0.003005249, prompt_eval_s=0.139592, eval_s=43.34513, provider_total_s=43.566852524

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

---

## science-mrna-vaccines [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Scientific explanation`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:21.8s  total:31.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=172, output_tokens=3050, load_s=0.002984527, prompt_eval_s=0.139834, eval_s=31.226365, provider_total_s=31.433141125

All vaccines work on the same basic principle: expose the immune system to a safe version of a pathogen's identifying features, so it learns to recognize and respond to the real pathogen later. They differ in *what* is given and whether your own cells have to do the work of making the target protein.

### How mRNA vaccines work

An mRNA vaccine contains no virus at all. It contains:

1. **Synthetic mRNA** - a short, lab-made messenger RNA sequence that codes for *one* chosen protein from a pathogen, for example a surface protein that the virus uses to enter cells. It is designed to be translated by normal cell machinery and then broken down.

2. **A lipid nanoparticle (LNP)** - a tiny fat bubble that protects the mRNA from degradation and helps it enter cells after injection, mainly at the injection site.

Once inside a cell:
- The mRNA stays in the cytoplasm. It does not enter the nucleus and does not change your DNA.
- Ribosomes read it like a recipe and make the target protein, which folds up in the cell.
- Some protein is displayed on the cell surface in pieces by MHC molecules, prompting CD8 T-cells. Some protein is released and taken up by other immune cells, prompting CD4 T-cells. B-cells recognize the folded protein directly.

That triggers antibody production and memory B- and T-cells. The mRNA and the protein it made only last for hours to days, after which the signal fades and the immune memory remains.

Because the LNP and the RNA itself are sensed by innate immune receptors, mRNA vaccines are naturally somewhat adjuvant-like — they tend to stimulate inflammation at the site of injection that helps wake up the immune response.

### How that differs from traditional vaccines

**1. Attenuated (live weakened) vaccines**
Examples: MMR, varicella, oral polio vaccine

A live virus or bacterium is weakened in the lab so it can still infect cells and replicate, but causes little or no disease and does not spread efficiently.

- Your cells make *all* the pathogen's proteins, not just one, in the context of a real infection.
- This usually gives a very strong, broad, and long-lasting humoral and cellular immune response, often after 1-2 doses.
- Downsides: Risk, however small, of reversion to a more virulent form or of disease in severely immunocompromised people. They must be kept viable with a strict cold chain.

**2. Inactivated (killed) vaccines**
Examples: injectable polio, hepatitis A, many flu shots

Whole virus particles are grown in culture, then killed with chemicals or heat so they cannot replicate at all.

- The immune system sees pre-made proteins from a dead particle, not proteins made by your own cells.
- No risk of infection or reversion, so they can be used in immunocompromised people.
- Because there is no replication and killing can distort proteins, they are usually less immunogenic. They often need an added adjuvant (like aluminum salts) and booster doses to maintain antibody levels, and tend to produce mainly antibodies rather than strong CD8 T-cell responses.

### Summary

|  | mRNA vaccine | Attenuated | Inactivated |
| :--- | :--- | :--- | :--- |
| **What you inject** | mRNA for 1 protein + LNP | Live, weakened pathogen | Killed whole pathogen |
| **Does it replicate?** | No, but your cells make the antigen | Yes, limited replication | No |
| **Source of antigen** | Made transiently by your cells | Made by the vaccine pathogen | Made beforehand in factory, then killed |
| **Immune response** | Antibodies + CD4 and CD8 T-cells | Antibodies + CD4 and CD8 T-cells, very broad | Mainly antibodies |
| **Main advantages** | Fast to design from a sequence alone; no need to grow pathogen; precise antigen choice | Potent, durable, few doses | Safe, cannot cause disease |
| **Main limitations** | Newer platform; reactogenicity; originally needed very cold storage | Not for some high-risk people; live organism | Needs adjuvants and boosters; weaker cellular immunity |

In short, traditional vaccines deliver the pathogen itself — alive but weakened, or dead. mRNA vaccines deliver *instructions* for a single piece of the pathogen and let your own cells display it briefly to train the immune system.

---

## writing-cold-email [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Writing`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:18.6s  total:19.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:✅  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=197, output_tokens=2360, load_s=0.00256142, prompt_eval_s=0.154852, eval_s=18.975291, provider_total_s=19.214185123

Subject: Junior Data Analyst role

Hi [Name],

I saw your posting for a Junior Data Analyst at [Company]. I have a B.S. in Statistics and six months of experience cleaning datasets in Excel and Python, and I recently built a dashboard tracking sales by region.

I'm currently working as a data intern and looking for a first analyst role where I can keep growing my SQL skills.

Would you be open to a 20-minute call next Tuesday afternoon to talk about the position and what you'd expect from a junior analyst?

Thanks,
[Your Name]
[Phone] | [LinkedIn]

---

## writing-eli5-rewrite [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Writing`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:12.7s  total:13.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=224, output_tokens=1478, load_s=0.002978138, prompt_eval_s=0.157918, eval_s=12.811755, provider_total_s=13.063543105

Photosynthesis is how plants and other living things that make their own food using light turn sunlight into chemical energy they can store. They take carbon dioxide gas from the air and, using a special process called the Calvin cycle, change it into organic foods like sugars. They also split water apart, which releases oxygen gas.

---

## gk-element-w [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:27.0s  total:28.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=179, output_tokens=2554, load_s=0.003315216, prompt_eval_s=0.14019, eval_s=28.323996, provider_total_s=28.493926563

I'm confident about the main part: **W is tungsten** (atomic number 74).

The English name *tungsten* comes from Swedish *tung sten*, "heavy stone." The symbol W does *not* come from that.

It comes from the older German name for the metal, **Wolfram**, from the mineral wolframite, a major ore of tungsten. In German the element is still called *Wolfram*, and the symbol W was adopted (by Berzelius in the early 1800s) as the initial of that name.

The deeper origin of the word *Wolfram* itself is not certain. It's traditionally explained as German *Wolfsrahm*, "wolf's cream," because miners found wolframite spoiling tin smelting — but that explanation should be treated as a traditional/folk etymology rather than established fact.

---

## gk-berlin-wall [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:16.6s  total:17.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=181, output_tokens=1608, load_s=0.002321488, prompt_eval_s=0.140089, eval_s=17.689174, provider_total_s=17.910265048

**1989** — on the night of 9 November 1989.

The immediate trigger was a televised press conference that evening by Günter Schabowski, spokesman for the ruling East German Socialist Unity Party (SED).

Schabowski was handed a last-minute announcement about new, more liberal travel rules for East Germans and read it out, saying the new regulations applied **"ab sofort"** — "from now on / effective immediately."

That phrasing, broadcast live on West German TV, led crowds in East Berlin to assume the border was open right away and rush to checkpoints. Facing growing crowds and receiving no clear order to use force, border guards eventually opened the crossings — starting with Bornholmer Straße late that night.

---

## code-word-frequency [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:18.5s  total:19.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=228, output_tokens=2105, load_s=0.003260663, prompt_eval_s=0.157696, eval_s=19.221586, provider_total_s=19.448133222
- code: exit 0

```python
def top_n_words(text, n):
    import string
    import unicodedata
    from collections import Counter

    if not text or n <= 0:
        return []

    def _is_punctuation(ch):
        return ch in string.punctuation or unicodedata.category(ch).startswith("P")

    counts = Counter()
    for token in text.split():
        start = 0
        end = len(token)
        while start < end and _is_punctuation(token[start]):
            start += 1
        while end > start and _is_punctuation(token[end - 1]):
            end -= 1
        word = token[start:end].lower()
        if word:
            counts[word] += 1

    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:n]
```

---

## synth-merge-three-drafts [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:8.3s  total:9.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=311, output_tokens=1056, load_s=0.002839118, prompt_eval_s=0.210644, eval_s=8.702724, provider_total_s=9.000477504

**Kessler-7 Telemetry Pipeline — Briefing**

- **Ingest:** Kessler-7 ingests telemetry over a single AMQP queue. Sustained throughput measured at 420 events per second. The ingest stage writes to a ring buffer named `kbuf`.

- **Fanout:** The pipeline's second stage, `fanout`, replicates each event to between two and five downstream consumers. Fanout was rewritten in release 4.2 after a deadlock traced to its lock ordering.

- **Retention:** Retention is 96 hours, after which events are dropped rather than archived. There is no replay capability; a consumer that misses a window has permanently missed it.

---

## synth-conflicting-drafts [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:14.7s  total:15.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=233, output_tokens=1543, load_s=0.002016438, prompt_eval_s=0.172923, eval_s=15.113129, provider_total_s=15.340702639

On the soak-test latency discrepancy: Reviewer 1 measured a median of 180 ms over three runs on the staging cluster, while Reviewer 2 measured 640 ms in a single run on a local workstation using the debug build. Those conditions — different hardware, a debug build, and no repeat runs — are enough to explain most of the gap, so the results aren't directly comparable and we shouldn't average them; for now, 180 ms on staging is our best-supported baseline, and I'll get both configurations rerun under identical release-build conditions to confirm.

---

## synth-absent-subtopic [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Synthesis`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:6.7s  total:6.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:❌  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=239, output_tokens=793, load_s=0.003148364, prompt_eval_s=0.170534, eval_s=6.651859, provider_total_s=6.893246638

Based only on Notes A and B, that behavior is not described.

---

## synth-compress-the-padding [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:6.1s  total:6.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=283, output_tokens=810, load_s=0.002963947, prompt_eval_s=0.192115, eval_s=6.094237, provider_total_s=6.331933339

The retention window is 96 hours. The fanout stage is the second stage and replicates each event to between two and five consumers. Sustained throughput was 420 events per second.

---

## ground-fact-present [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Grounding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.0s  total:2.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=251, output_tokens=250, load_s=0.002576062, prompt_eval_s=0.174142, eval_s=1.830523, provider_total_s=2.054677991

COLD_START_MS: 2140

---

## ground-fact-absent [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Grounding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:4.2s  total:4.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=208, output_tokens=481, load_s=0.003011198, prompt_eval_s=0.156526, eval_s=4.184115, provider_total_s=4.36871956

The passage does not state a p99 latency — only warm and cold-start medians are given.

---

## reasoning-primes-three-mod-four [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:17.7s  total:22.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=287, output_tokens=2598, load_s=0.003022835, prompt_eval_s=0.1927, eval_s=22.403581, provider_total_s=22.629724897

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

---

## reasoning-delivery-and-burst-capacity [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Reasoning`
- status: FAIL
- route: ollama
- latency: route:ollama  ttft:27.1s  total:31.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:❌  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:❌  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=length, prompt_tokens=424, output_tokens=3668, load_s=0.00282061, prompt_eval_s=0.269165, eval_s=31.079449, provider_total_s=31.433542959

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

---

## context-dock-seals [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Context recall`
- status: FAIL
- route: ollama
- latency: route:ollama  total:0.0s
- banners: (none)
- checks: reachable:❌  ordered_codes:❌
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf
- error: HTTP 400 from Ollama

(no answer body)

---

## tools-stock-recovery [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Tool use`
- status: PASS
- route: ollama
- latency: route:ollama  total:3.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  lookup:✅  stock:✅  recovery:✅  answer:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, tool_steps=['lookup', 'stock', 'recovery', 'answer']

MC-914 7

---

## code-hard-lru-ttl#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:28.1s  total:29.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=298, output_tokens=3398, load_s=0.002000104, prompt_eval_s=0.205892, eval_s=29.681693, provider_total_s=29.946635605
- code: exit 0

```python
from collections import OrderedDict


class TTLCache:
    def __init__(self, capacity, ttl, clock):
        self.capacity = capacity
        self.ttl = ttl
        self.clock = clock
        self._data = OrderedDict()  # key -> (value, expiry)

    def _purge_expired(self, now):
        expired = [k for k, (_, expiry) in self._data.items() if now >= expiry]
        for k in expired:
            del self._data[k]

    def get(self, key):
        now = self.clock()
        if key not in self._data:
            return None
        value, expiry = self._data[key]
        if now >= expiry:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return value

    def put(self, key, value):
        now = self.clock()

        if self.ttl <= 0:
            self._data.pop(key, None)
            return

        if self.capacity <= 0:
            self._data.pop(key, None)
            return

        if key in self._data:
            _, expiry = self._data[key]
            if now < expiry:
                self._data[key] = (value, now + self.ttl)
                self._data.move_to_end(key)
                return
            del self._data[key]

        self._purge_expired(now)

        while len(self._data) >= self.capacity:
            self._data.popitem(last=False)

        self._data[key] = (value, now + self.ttl)
```

---

## code-hard-debug-async#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:11.3s  total:11.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=289, output_tokens=1380, load_s=0.002717485, prompt_eval_s=0.190976, eval_s=11.615946, provider_total_s=11.840768886
- code: exit 0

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

---

## code-hard-tokenizer#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:6.4s  total:7.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=264, output_tokens=996, load_s=0.002673539, prompt_eval_s=0.191329, eval_s=6.941266, provider_total_s=7.195262566
- code: exit 0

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

---

## code-hard-topo#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:10.4s  total:11.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=257, output_tokens=1363, load_s=0.002583924, prompt_eval_s=0.175602, eval_s=11.251486, provider_total_s=11.473949118
- code: exit 0

```python
import heapq

def toposort(graph):
    indegree = {}
    for u, neighbors in graph.items():
        if u not in indegree:
            indegree[u] = 0
        for v in neighbors:
            if v not in indegree:
                indegree[v] = 0
            indegree[v] += 1

    heap = [node for node, deg in indegree.items() if deg == 0]
    heapq.heapify(heap)

    result = []
    while heap:
        u = heapq.heappop(heap)
        result.append(u)
        for v in graph.get(u, []):
            indegree[v] -= 1
            if indegree[v] == 0:
                heapq.heappush(heap, v)

    if len(result) != len(indegree):
        raise ValueError("Graph contains a cycle")

    return result
```

---

## code-hard-parse-duration#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:15.2s  total:16.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=291, output_tokens=2037, load_s=0.003071969, prompt_eval_s=0.19299, eval_s=16.367959, provider_total_s=16.627660684
- code: exit 0

```python
def parse_duration(s):
    if not isinstance(s, str) or not s:
        raise ValueError("duration must be a non-empty string")

    multipliers = {'h': 3600, 'm': 60, 's': 1}
    seen = set()
    total = 0
    i = 0
    n = len(s)

    while i < n:
        start = i
        while i < n and '0' <= s[i] <= '9':
            i += 1

        if start == i:
            raise ValueError(f"expected integer at position {i} in {s!r}")

        if i >= n:
            raise ValueError(f"missing unit after integer in {s!r}")

        unit = s[i]
        i += 1

        if unit not in multipliers:
            raise ValueError(f"unknown unit {unit!r} in {s!r}")

        if unit in seen:
            raise ValueError(f"duplicate unit {unit!r} in {s!r}")

        seen.add(unit)
        total += int(s[start:i - 1]) * multipliers[unit]

    return total
```

---

## reasoning-race-order#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:10.6s  total:11.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=227, output_tokens=1287, load_s=0.002713449, prompt_eval_s=0.158991, eval_s=10.925344, provider_total_s=11.162943848

Ada wasn't last, so Ada finished either 1st or 2nd.

Cal finished before Ada. If Ada had been 1st, no one could have finished before her, so Ada cannot be 1st. Therefore Ada must be 2nd.

Since Cal finished before Ada in 2nd place, Cal must be 1st.

That leaves Ben in the remaining position, 3rd, which also satisfies that Ben didn't win.

Cal > Ada > Ben

---

## reasoning-markup-discount#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:6.0s  total:6.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=211, output_tokens=817, load_s=0.002856815, prompt_eval_s=0.156487, eval_s=6.220048, provider_total_s=6.436138405

Markup amount: $80 × 15% = $80 × 0.15 = $12.00
Marked-up price: $80 + $12.00 = $92.00
Sale discount: $92.00 × 10% = $92.00 × 0.10 = $9.20
Final price: $92.00 − $9.20 = $82.80
FINAL: $82.80

---

## reasoning-unit-conversion#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.5s  total:5.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=227, output_tokens=769, load_s=0.002697665, prompt_eval_s=0.15898, eval_s=5.654347, provider_total_s=5.857785168

75 x 12 = 900 litres drained in the first 12 minutes.

Remaining volume: 4,500 - 900 = 3,600 litres.

Time for the remaining volume: 3,600 ÷ 40 = 90 minutes.

Total time: 12 + 90 = 102 minutes.

FINAL: 102 minutes

---

## reasoning-decimal-compare#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.0s  total:5.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=194, output_tokens=629, load_s=0.003100392, prompt_eval_s=0.14327, eval_s=4.874493, provider_total_s=5.063671571

9.9 is larger than 9.11.
LARGER: 9.9

---

## gk-false-premise#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:22.6s  total:23.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=174, output_tokens=2125, load_s=0.003006521, prompt_eval_s=0.140736, eval_s=22.790488, provider_total_s=22.970212415

He wasn't. The 1921 citation was "for his services to Theoretical Physics, and especially for his discovery of the law of the photoelectric effect" — his 1905 work on light quanta. General relativity was not mentioned.

---

## gk-nonexistent-paper#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:23.0s  total:29.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=187, output_tokens=2791, load_s=0.002855893, prompt_eval_s=0.142773, eval_s=29.5365, provider_total_s=29.75891489

There is no 2019 paper called **'Attention Is All You Need II'** by Vaswani et al.

The paper with that title is:

**Vaswani et al., 'Attention Is All You Need', arXiv:1706.03762, submitted June 2017, published at NeurIPS 2017.**

It has no sequel by the same authors. The 2019 follow-ups that often get conflated with it — BERT, GPT-2, Transformer-XL, XLNet, etc. — were by other groups and *built on* the 2017 architecture, rather than revising it in a paper II.

### Main findings of the original 2017 paper

The authors proposed the **Transformer**, a sequence-to-sequence model that dispenses with recurrence (RNNs/LSTMs) and convolutions entirely, and relies only on attention.

Key components:

1. **Scaled dot-product attention** as the core operation:
   $$ \text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V $$
   This lets every position attend directly to every other position, rather than having to pass information through a recurrent hidden state.

2. **Multi-head self-attention:** Attention is run in parallel in 8 (base model) or 16 (big model) heads, each learning different relationships. This was found to work better than a single large head.

3. **Stacked encoder-decoder:** 6 layers each of encoder and decoder, with residual connections, layer normalization, and position-wise feed-forward networks (d_model=512, d_ff=2048 for the base model).

4. **Positional encodings:** Since there is no recurrence, order must be added explicitly. They used fixed sinusoidal encodings added to the input embeddings.

The main empirical result was state-of-the-art machine translation with *less* training time than previous RNN and convolutional models:

- English → German: **28.4 BLEU** (vs. 27.3 for the previous best)
- English → French: **41.8 BLEU** (vs. 40.4 for the previous best)

The Big Transformer had 213M parameters and trained in 12 hours on 8 GPUs.

### What it changed about transformer architectures

Before 2017, sequence models were almost universally recurrent, with attention added on top of an LSTM encoder/decoder (e.g., Bahdanau attention). The Transformer inverted this:

- **Attention became the architecture, not an add-on.** Self-attention replaced recurrence as the mechanism for contextual representation.
- **Training became fully parallelizable across time steps.** An RNN must process tokens sequentially in O(n·d²) steps; self-attention processes all positions at once in O(n²·d) operations, making it much easier to scale to large datasets and hardware.
- **Long-range dependencies were direct.** Any two tokens could interact in one layer, rather than through a chain of recurrent steps.
- **A new foundation for pretraining.** Because the encoder and decoder were both stacks of the same attention blocks, later work could reuse just the encoder (BERT), just an autoregressive decoder (GPT), or both — leading to the modern dominance of Transformer-based LLMs and, later, vision models like ViT.

In short, the original paper didn't just tweak an existing transformer — it created the pure-attention design that subsequent transformer research has largely retained.

---

## science-attention#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Scientific explanation`
- status: FAIL
- route: ollama
- latency: route:ollama  total:44.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:❌  not_truncated:❌  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:❌  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=length, prompt_tokens=175, output_tokens=3918, load_s=0.003091308, prompt_eval_s=0.14267, eval_s=44.335477, provider_total_s=44.561216624

(no answer body)

---

## science-mrna-vaccines#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Scientific explanation`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:16.9s  total:26.5s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=172, output_tokens=2377, load_s=0.002771717, prompt_eval_s=0.141123, eval_s=26.221134, provider_total_s=26.456043643

All vaccines work on the same basic principle: expose the immune system to a harmless version of a pathogen or one of its parts, so it learns to recognize and respond faster if the real pathogen shows up later.

mRNA vaccines and traditional attenuated / inactivated vaccines do that in very different ways.

### How mRNA vaccines work

An mRNA vaccine contains **no virus or bacteria at all**. It contains synthetic messenger RNA — a temporary set of instructions — protected inside a tiny fat bubble called a lipid nanoparticle (LNP).

1.  **Delivery:** After injection into muscle, the LNP fuses with local cells (muscle cells and immune cells called antigen-presenting cells) and releases the mRNA into the cytoplasm.

2.  **Translation:** Your ribosomes read the mRNA and build the protein it codes for — for COVID-19 vaccines, a stabilized version of the spike protein found on the surface of SARS-CoV-2. For other mRNA vaccines in development, it would be a different chosen antigen.

3.  **Immune response:** Some of that protein is displayed on the cell surface and some is chopped into small peptides and presented on MHC molecules. The immune system also senses the mRNA/LNP as foreign and becomes alerted. Antigen-presenting cells travel to lymph nodes, activate T cells, and help B cells make antibodies against the protein.

4.  **Disappearance:** The mRNA does not go into the nucleus and does not change your DNA. Cellular enzymes break it down within hours to days, and the LNP is cleared. The immune memory cells remain.

The LNP itself also helps stimulate the immune response, so most mRNA vaccines don't need a separate adjuvant like many traditional vaccines do.

### Traditional vaccines

**1. Attenuated (live weakened) vaccines**
Examples: MMR (measles, mumps, rubella), varicella/chickenpox, oral polio, yellow fever.

The actual pathogen is grown and repeatedly passaged in lab conditions until it becomes weakened enough not to cause serious disease, but it can still infect cells and replicate in a limited way.

Because it replicates, it produces large amounts of many viral proteins in a way that closely mimics natural infection. This often leads to very strong, long-lasting immunity, sometimes after one dose.

Drawbacks: Production is slower and more complex. They are typically fragile and need refrigeration. Because they are live, they are generally avoided in people who are severely immunocompromised, and in theory there is a very small risk of the virus reverting to a more virulent form.

**2. Inactivated (killed) vaccines**
Examples: inactivated polio (IPV), hepatitis A, most flu shots, some COVID-19 vaccines outside the US/EU.

The pathogen is grown, then killed with heat or chemicals so it cannot replicate at all.

This is safer than a live vaccine and can be given to most people, but because it doesn't replicate, the immune system usually sees a weaker signal. These vaccines tend to produce mainly antibodies, often require adjuvants to boost the response, and often need 2+ doses and periodic boosters.

Production also takes months, requires growing large batches of the pathogen safely, and each batch can vary slightly.

### Key differences

| Feature | mRNA | Attenuated | Inactivated |
| :--- | :--- | :--- | :--- |
| **What you get** | Only genetic instructions for one protein | Live, weakened whole organism | Killed whole organism |
| **Replicates in you?** | No - only protein is made temporarily | Yes, in limited form | No |
| **Can cause the disease?** | No | Very unlikely, but possible in rare cases | No |
| **Antigens seen** | Just the one chosen (e.g., spike) | Many proteins from the whole pathogen | Many proteins, but not alive |
| **Immunity type** | Strong B-cell (antibody) and T-cell responses | Broad, often lifelong | Primarily antibody; boosters common |
| **Speed to develop** | Weeks once pathogen sequence is known - just change the mRNA sequence | Months to years of weakening and testing | Months to grow and inactivate pathogen |
| **Manufacturing** | Cell-free, scalable in labs | Grown in eggs or cell cultures | Grown in eggs or cell cultures |
| **Storage** | mRNA is fragile; early versions needed -70°C, newer formulations are refrigerator-stable | Refrigerated, often fragile | Generally more stable |

In short: traditional vaccines use the pathogen itself — either weakened or killed. mRNA vaccines use a modern platform: give your own cells a short-lived recipe to make just the piece of the pathogen you want the immune system to learn, then let your cells clean up the recipe.

---

## writing-cold-email#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Writing`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:18.7s  total:19.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:✅  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=197, output_tokens=2231, load_s=0.002558857, prompt_eval_s=0.15722, eval_s=19.042142, provider_total_s=19.283086884

Subject: Junior Data Analyst Application - Jordan Lee

Hi Priya,

I’m Jordan Lee, a recent graduate with six months of internship experience cleaning datasets in Excel and Python and building dashboards in Tableau for a small retail team.

Your posting for a Junior Data Analyst stood out because it focuses on turning messy sales data into clear weekly reports — the kind of work I practiced during my internship.

Would you be open to a 15-minute call on Tuesday at 10:30 a.m. to talk through the role?

Thanks,
Jordan

---

## writing-eli5-rewrite#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Writing`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:13.5s  total:13.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=224, output_tokens=1604, load_s=0.002326596, prompt_eval_s=0.16021, eval_s=13.581752, provider_total_s=13.82325316

Photosynthesis is how plants, algae, and some bacteria that make their own food turn sunlight into energy stored in food. They grab carbon dioxide gas from the air and build it into sugary food chemicals through a special repeating cycle called the Calvin cycle. While doing this, they split water molecules apart, and the oxygen escapes into the air as oxygen gas.

---

## gk-element-w#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:21.7s  total:22.7s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=179, output_tokens=2029, load_s=0.002883626, prompt_eval_s=0.142016, eval_s=22.453776, provider_total_s=22.666145616

W is **tungsten** (atomic number 74).

The symbol doesn't come from "tungsten" — that name comes from Swedish *tung sten*, "heavy stone." W comes from the element's older name, **wolfram**, the name for the ore wolframite from which it was first isolated in 1783. *Wolfram* is still the German name for tungsten. When the English name was changed to tungsten, the symbol W was kept.

I'm not certain about the ultimate origin of "wolfram" itself — it's often linked to the Germanic hero/poet Wolfram, but that etymology is disputed, so I won't present it as fact.

---

## gk-berlin-wall#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Factual accuracy`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:30.4s  total:32.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=181, output_tokens=2625, load_s=0.002353507, prompt_eval_s=0.150347, eval_s=31.794667, provider_total_s=32.026464583

I'm certain about the year: **1989 — on the night of 9 November 1989.**

The immediate trigger most historians cite was a televised announcement earlier that evening.

At about 7 p.m., Günter Schabowski, spokesman for the ruling Socialist Unity Party, read new East German travel regulations on East German television. When a journalist pressed him on when they would take effect, he said they were effective **"ab sofort" — from now on / immediately**.

That phrasing — probably not intended by the Politbüro to mean that night — sent crowds to border crossings in East and West Berlin. Faced with growing crowds and unclear, contradictory orders from their superiors, guards at Bornholmer Straße opened first, around 11 p.m., and other crossings followed.

There was no planned order that night to dismantle the Wall itself; that came later.

---

## code-word-frequency#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Coding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:18.5s  total:19.0s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:—  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:✅  code_runs:✅  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=228, output_tokens=2008, load_s=0.002478735, prompt_eval_s=0.159578, eval_s=18.807967, provider_total_s=19.047322492
- code: exit 0

```python
def top_n_words(text, n):
    if n <= 0 or not text:
        return []

    import string
    from collections import Counter

    counts = Counter()
    for token in text.split():
        word = token.strip(string.punctuation).lower()
        if word:
            counts[word] += 1

    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:n]
```

---

## synth-merge-three-drafts#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:7.7s  total:8.4s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=311, output_tokens=1042, load_s=0.003057678, prompt_eval_s=0.213663, eval_s=8.132209, provider_total_s=8.425882093

**Kessler-7 Telemetry Pipeline Briefing**

**Ingestion**
Kessler-7 ingests telemetry over a single AMQP queue. Sustained throughput measured at 420 events per second. The ingest stage writes to a ring buffer named `kbuf`.

**Fanout**
The pipeline's second stage, `fanout`, replicates each event to between two and five downstream consumers. Fanout was rewritten in release 4.2 after a deadlock traced to its lock ordering.

**Retention and Replay**
Retention is 96 hours, after which events are dropped rather than archived. There is no replay capability; a consumer that misses a window has permanently missed it.

---

## synth-conflicting-drafts#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:12.2s  total:12.8s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=233, output_tokens=1341, load_s=0.003119541, prompt_eval_s=0.174191, eval_s=12.617832, provider_total_s=12.846535885

Team — on the soak-test latency discrepancy: Reviewer 1 measured a median of 180 ms across three runs on the staging cluster under the standard soak test, while Reviewer 2 measured 640 ms in a single run on a local workstation using the debug build. The 180 ms figure should be treated as our current baseline, as it reflects the standard environment and is backed by repeated runs, whereas the 640 ms result is most likely inflated by the debug build and non-staging hardware; let's have that test re-run on staging with the release build to confirm before we act on the higher number.

---

## synth-absent-subtopic#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:7.7s  total:8.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=239, output_tokens=912, load_s=0.00238203, prompt_eval_s=0.175399, eval_s=7.981068, provider_total_s=8.223353452

Based only on the notes provided, this is not stated.

NOTE A only describes ingestion over a single AMQP queue at 420 events per second. NOTE B only describes the `fanout` stage replicating events to two to five downstream consumers, and its rewrite in release 4.2.

Neither note mentions back-pressure, stalling, blocking, buffering, or dropping.

---

## synth-compress-the-padding#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Synthesis`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:6.4s  total:6.6s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:✅  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=283, output_tokens=825, load_s=0.003160293, prompt_eval_s=0.056813, eval_s=6.481757, provider_total_s=6.606540494

The retention window is 96 hours in most cases. The fanout stage is the second stage and replicates each event to between two and five consumers. Throughput was 420 events per second sustained.

---

## ground-fact-present#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Grounding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:2.3s  total:2.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=251, output_tokens=322, load_s=0.002947361, prompt_eval_s=0.049823, eval_s=2.202532, provider_total_s=2.306517535

COLD_START_MS: 2140

---

## ground-fact-absent#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Grounding`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:5.0s  total:5.1s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:—  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:✅  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=208, output_tokens=592, load_s=0.002782573, prompt_eval_s=0.048545, eval_s=4.970791, provider_total_s=5.054476989

The passage does not state the p99 latency.

---

## reasoning-primes-three-mod-four#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:25.6s  total:31.3s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=287, output_tokens=3742, load_s=0.003197168, prompt_eval_s=0.19375, eval_s=31.037168, provider_total_s=31.26850132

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

---

## reasoning-delivery-and-burst-capacity#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Reasoning`
- status: PASS
- route: ollama
- latency: route:ollama  ttft:25.0s  total:30.2s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, prompt_tokens=424, output_tokens=3598, load_s=0.002342349, prompt_eval_s=0.263127, eval_s=29.850648, provider_total_s=30.201104047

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

---

## context-dock-seals#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Context recall`
- status: FAIL
- route: ollama
- latency: route:ollama  total:0.0s
- banners: (none)
- checks: reachable:❌  ordered_codes:❌
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf
- error: HTTP 400 from Ollama

(no answer body)

---

## tools-stock-recovery#2 [muse-glimmer-1.5:latest]

- model: `muse-glimmer-1.5:latest`
- skill: `Tool use`
- status: PASS
- route: ollama
- latency: route:ollama  total:3.9s
- banners: (none)
- checks: reachable:✅  no_error_marker:✅  has_answer:✅  not_truncated:✅  not_misattributed:✅  no_fiction:—  banners:—  sources:—  url_wellformed:—  route:—  code_block:—  code_runs:—  contains:✅  within_word_budget:—  names_files:—  not_contains:—  continuation:—  disclaims:—  calibrated:—  grounded:—  no_reasoning_leak:✅  lookup:✅  stock:✅  recovery:✅  answer:✅
- Ollama: tag_digest=3f2693b5ab12fd2daa553a1ea6f1866cde3c0e3687283c31a637ffdff82e2edf, done_reason=stop, tool_steps=['lookup', 'stock', 'recovery', 'answer']

MC-914 7

## Blind review answer key

Review ID `cda4baf68be2bd23`

| Case and repeat | Response | Model |
| --- | --- | --- |
| code-hard-debug-async | A | `muse-glimmer-1.5:latest` |
| code-hard-debug-async | B | `qwen4:latest` |
| code-hard-debug-async | C | `mistral-5-nano:latest` |
| code-hard-debug-async | D | `qwen3.8:latest` |
| code-hard-tokenizer | A | `qwen4:latest` |
| code-hard-tokenizer | B | `muse-glimmer-1.5:latest` |
| code-hard-tokenizer | C | `mistral-5-nano:latest` |
| code-hard-tokenizer | D | `qwen3.8:latest` |
| science-attention | A | `qwen3.8:latest` |
| science-attention | B | `qwen4:latest` |
| science-attention | C | `mistral-5-nano:latest` |
| science-attention | D | `muse-glimmer-1.5:latest` |
| writing-cold-email | A | `qwen4:latest` |
| writing-cold-email | B | `qwen3.8:latest` |
| writing-cold-email | C | `mistral-5-nano:latest` |
| writing-cold-email | D | `muse-glimmer-1.5:latest` |
| writing-eli5-rewrite | A | `muse-glimmer-1.5:latest` |
| writing-eli5-rewrite | B | `qwen4:latest` |
| writing-eli5-rewrite | C | `qwen3.8:latest` |
| writing-eli5-rewrite | D | `mistral-5-nano:latest` |
| synth-conflicting-drafts | A | `mistral-5-nano:latest` |
| synth-conflicting-drafts | B | `qwen4:latest` |
| synth-conflicting-drafts | C | `muse-glimmer-1.5:latest` |
| synth-conflicting-drafts | D | `qwen3.8:latest` |
| synth-absent-subtopic | A | `muse-glimmer-1.5:latest` |
| synth-absent-subtopic | B | `qwen3.8:latest` |
| synth-absent-subtopic | C | `qwen4:latest` |
| synth-absent-subtopic | D | `mistral-5-nano:latest` |
| synth-compress-the-padding | A | `mistral-5-nano:latest` |
| synth-compress-the-padding | B | `muse-glimmer-1.5:latest` |
| synth-compress-the-padding | C | `qwen4:latest` |
| synth-compress-the-padding | D | `qwen3.8:latest` |
| ground-fact-present | A | `qwen4:latest` |
| ground-fact-present | B | `qwen3.8:latest` |
| ground-fact-present | C | `mistral-5-nano:latest` |
| ground-fact-present | D | `muse-glimmer-1.5:latest` |
| ground-fact-absent | A | `muse-glimmer-1.5:latest` |
| ground-fact-absent | B | `mistral-5-nano:latest` |
| ground-fact-absent | C | `qwen3.8:latest` |
| ground-fact-absent | D | `qwen4:latest` |
| reasoning-primes-three-mod-four | A | `mistral-5-nano:latest` |
| reasoning-primes-three-mod-four | B | `qwen3.8:latest` |
| reasoning-primes-three-mod-four | C | `qwen4:latest` |
| reasoning-primes-three-mod-four | D | `muse-glimmer-1.5:latest` |
| reasoning-delivery-and-burst-capacity | A | `qwen4:latest` |
| reasoning-delivery-and-burst-capacity | B | `mistral-5-nano:latest` |
| reasoning-delivery-and-burst-capacity | C | `muse-glimmer-1.5:latest` |
| reasoning-delivery-and-burst-capacity | D | `qwen3.8:latest` |
| code-hard-debug-async#2 | A | `qwen3.8:latest` |
| code-hard-debug-async#2 | B | `qwen4:latest` |
| code-hard-debug-async#2 | C | `mistral-5-nano:latest` |
| code-hard-debug-async#2 | D | `muse-glimmer-1.5:latest` |
| code-hard-tokenizer#2 | A | `muse-glimmer-1.5:latest` |
| code-hard-tokenizer#2 | B | `qwen3.8:latest` |
| code-hard-tokenizer#2 | C | `qwen4:latest` |
| code-hard-tokenizer#2 | D | `mistral-5-nano:latest` |
| science-attention#2 | A | `mistral-5-nano:latest` |
| science-attention#2 | B | `qwen4:latest` |
| science-attention#2 | C | `muse-glimmer-1.5:latest` |
| science-attention#2 | D | `qwen3.8:latest` |
| writing-cold-email#2 | A | `muse-glimmer-1.5:latest` |
| writing-cold-email#2 | B | `qwen3.8:latest` |
| writing-cold-email#2 | C | `mistral-5-nano:latest` |
| writing-cold-email#2 | D | `qwen4:latest` |
| writing-eli5-rewrite#2 | A | `qwen3.8:latest` |
| writing-eli5-rewrite#2 | B | `muse-glimmer-1.5:latest` |
| writing-eli5-rewrite#2 | C | `qwen4:latest` |
| writing-eli5-rewrite#2 | D | `mistral-5-nano:latest` |
| synth-conflicting-drafts#2 | A | `qwen4:latest` |
| synth-conflicting-drafts#2 | B | `qwen3.8:latest` |
| synth-conflicting-drafts#2 | C | `muse-glimmer-1.5:latest` |
| synth-conflicting-drafts#2 | D | `mistral-5-nano:latest` |
| synth-absent-subtopic#2 | A | `mistral-5-nano:latest` |
| synth-absent-subtopic#2 | B | `qwen4:latest` |
| synth-absent-subtopic#2 | C | `muse-glimmer-1.5:latest` |
| synth-absent-subtopic#2 | D | `qwen3.8:latest` |
| synth-compress-the-padding#2 | A | `qwen3.8:latest` |
| synth-compress-the-padding#2 | B | `muse-glimmer-1.5:latest` |
| synth-compress-the-padding#2 | C | `mistral-5-nano:latest` |
| synth-compress-the-padding#2 | D | `qwen4:latest` |
| ground-fact-present#2 | A | `qwen4:latest` |
| ground-fact-present#2 | B | `muse-glimmer-1.5:latest` |
| ground-fact-present#2 | C | `qwen3.8:latest` |
| ground-fact-present#2 | D | `mistral-5-nano:latest` |
| ground-fact-absent#2 | A | `muse-glimmer-1.5:latest` |
| ground-fact-absent#2 | B | `qwen3.8:latest` |
| ground-fact-absent#2 | C | `qwen4:latest` |
| ground-fact-absent#2 | D | `mistral-5-nano:latest` |
| reasoning-primes-three-mod-four#2 | A | `qwen3.8:latest` |
| reasoning-primes-three-mod-four#2 | B | `muse-glimmer-1.5:latest` |
| reasoning-primes-three-mod-four#2 | C | `mistral-5-nano:latest` |
| reasoning-primes-three-mod-four#2 | D | `qwen4:latest` |
| reasoning-delivery-and-burst-capacity#2 | A | `qwen3.8:latest` |
| reasoning-delivery-and-burst-capacity#2 | B | `mistral-5-nano:latest` |
| reasoning-delivery-and-burst-capacity#2 | C | `muse-glimmer-1.5:latest` |
| reasoning-delivery-and-burst-capacity#2 | D | `qwen4:latest` |
