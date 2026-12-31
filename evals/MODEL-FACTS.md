# Language model field report

**Results, strengths, and failure modes from practical tests**

Updated December 29, 2026 · Measurements collected July–December 2026

This report compares local and hosted language models for writing, coding,
answering from supplied documents, selecting tools, and interpreting images.
It records what worked, what failed, and how much evidence supports each
conclusion. It is a small practical study, not a general leaderboard.

## The useful findings

- **December 18 replacements.** Audrey uses DeepSeek V4.1 Flash 1214 in place of V4 Pro
  (including 0813), GLM 5.4 for GLM 5.2 and 5.3, and Kimi K3.1 Pro for
  K2.6, K2.7 Code and K3. Earlier model and workflow results are historical.

- **For local Python**, Qwen 4 passed 8/12 first attempts on December 26.
  Bolt passed 7, Qwen 3.8 passed 6 and Flint 1.1 passed 5. Qwen 3.8 led
  on source review and passed 24/36 across three rounds. Qwen 4 had only
  one round. The two Qwens ran under different GPU memory conditions.
  In the earlier mixed comparison Kimi K3.1 Pro led with 15/16 passes.

- **Private** pairs Qwen 4 with Nemotron 3.5 Bolt for reasoning, coding
  and code review. Qwen 3.5 4B drafts for general chat and covers for
  an absent or cooling Bolt. Qwen 4 handles local tools and combines the
  drafts. Four live turns showed the expected pairings. The code passed
  its own tests but missed an input-order bug. Timings were unavailable.

- **Mistral 5 Nano** scored 35/36 on six synthesis replies. Its 8.80s
  benchmark median excludes warm-up. In one 681.7s Private turn, five
  Mistral requests took 623.5s. After moving embeddings to CPU, three
  Mistral calls took 147.5s and one Muse Glimmer 1.5 call took 81.6s.
  Loading both models can dominate the wait for a short answer.

- **Qwen 3.8 combined good executable-code results with reliable tool selection
  in a narrow test.** It still made arithmetic, attribution, and source-handling
  mistakes. Higher precision weights did not establish better quality.

- **In the general benchmark**, Nemotron 3.5 Super Cloud was fastest at 1.71s.
  Kimi led the blind review at 141/144. Bolt narrowly led the local models
  at 126/144 but took nearly six minutes on one reasoning problem.
  Lightning passed all automated checks and lost important facts in rewrites.

- **Keep Qwen 3.5 4B for routing on Tower.** Nemotron 3.5 Decision saved
  about 97 ms per warm decision at the median and got one more distinct
  prompt right in the December 24 replay. It used 12.49 GB of GPU memory
  against Qwen's 4.21 GB and took about five seconds longer to load and answer.

- **Qwen3 Embedding 4B ranked document evidence better than Nomic.** A matched
  follow-up confirmed this with both page-based and upload-style chunks; 8B
  added cost without improving earlier headline counts. Nomic ranked one real
  conversation exchange higher on four matched lookups, supporting separate
  choices for documents and history. Gemma's early synthetic advantage narrowed
  on real documents. No model reliably rejected unsupported details.

- **Kimi K3.1 Pro and Hy4 both solved the harder cloud cases.** Each passed all
  six coding assertions and both challenging reasoning tasks. Hy4's observed
  median coding request took about 176s versus 13.4s for Kimi K3.1 Pro.

- **DeepSeek 1214 was fastest in the three-model cloud benchmark.** It finished
  in a median 0.96s, compared with 2.11s for GLM 5.4 and 2.46s for Ergo. A
  scorer false negative accounted for Ergo's only flagged answer.

- **Output budgets and supplied evidence often mattered as much as model
  choice.** Hidden thinking could consume the answer budget; a broken document
  reader could make a capable model appear unable to answer.

## Test setup and terms

Local tests used a host with **two RTX 3090 Ti GPUs, 24 GB each**. Tower has
a 32-core Threadripper 7970X, 62 GiB of visible RAM and no swap. On December 21
Ollama allowed three resident models and one parallel request per model.
The resident model count is a ceiling. Runtime memory
needs exceeding the combined 48 GB require slower main memory or cause failure.
Even models that fit can compete with other loaded models. Hosted-model timings
also include network and provider conditions. Earlier September–October decision
tests used **Ollama 0.35.0–0.35.1**; the October 15–17 router and retrieval
comparisons used **0.40.4**. Ollama serves models locally and through hosted tags.
Exact tested tags are retained because `latest` can change over time.
Immutable weight identifiers were not consistently recorded, which limits
exact reproduction of older runs.

**Current local models, December 27.** Qwen 4 and Qwen 3.8 use the mainline
`:latest` tags. The extra Qwen 3.8 quantization and context tags were retired.
Qwen 3.5 4B classifies requests, titles chats and drafts for general Private
chat. Nemotron 3.5 Bolt drafts for Private reasoning and code. Qwen3-VL 32B handles
images and video frames. Document search uses Qwen3 Embedding 4B and
conversation search uses Nomic Embed Text.

**Qwen 4 rollout, December 6.** `qwen4:latest` initially replaced `qwen3.8:latest`
across generation roles. Ollama lists tools, vision and thinking for
the tag and introduced Qwen 4 support in v0.40.21. The Qwen 3.8 measurements
below refer to the earlier tag. [Ollama model card](https://ollama.com/library/qwen4:latest)
[Ollama v0.40.21 release](https://github.com/ollama/ollama/releases/tag/v0.40.21)

The owner reported a passing Tower Agent calculator smoke check on December 6.
Attempt 1 returned **391** for 23 × 17 and recorded a successful Calculate call
in both Work and Review. The activity feed identifies the calls as local model
calls and omits the exact tag. The direct Ollama comparison recorded the tag
and digest for each model. [Qwen 4 benchmark results](#qwen-4-across-local-and-cloud-baselines)

**Thinking** means extra generated reasoning before the visible answer.
**Grounding** means answering from supplied text rather than filling gaps from
memory. **Tool calling** means choosing a function and its arguments; the
application executes it. **Routing** means classifying a request so the system
can choose an appropriate model or workflow.

**Warm** timing measures an already-loaded model; **cold** timing includes
loading. **Time to first text** measures when the first visible answer appears
and may include hidden thinking. **Median/p50** is the middle observation;
**p95** is the 95th percentile. **Tokens** are units of model input/output,
including reasoning where the provider counts it. An output-token limit can
therefore be reached before an answer appears.

Older answer tests generally used default sampling without a fixed random
seed. Later decision probes used temperature zero, a setting intended to reduce
variation. Each section states its case and repetition counts. Repeating a
prompt does not create a new independent example, and temperature zero does
not prove universal repeatability.

**Scores count case-runs passing automated checks**, not verified facts.
Checks cover requested content, format, refusals, and sometimes executable
code. Manual inspection found both false failures and incorrect answers that
passed. Timing comparisons apply to the measured workload and setup.

## 1. Local answers: strengths and weaknesses

### Local Python coding with Qwen 4, Qwen 3.8, Bolt and Flint 1.1 · December 26

Each model got the same 12 tasks with four hidden check groups each.
Compare first attempts only. Median times exclude warm-up. Three AI
reviewers graded anonymized code, one reviewer per task. They saw check
outcomes and gave partial credit for readable but untested code.

| Model | Passes | Groups | Source review | Median |
|---|---:|---:|---:|---:|
| Qwen 4 | 8/12 | 38/48 | 61/72 | 115s |
| Nemotron 3.5 Bolt | 7/12 | 37/48 | 55/72 | 150s |
| Qwen 3.8 | 6/12 | 34/48 | 64/72 | 289s |
| Flint 1.1 | 5/12 | 32/48 | 56/72 | 140s |

**Qwen 4 is a strong first choice for a fresh implementation.** Both
Qwens passed 4/8 older tasks and 22/32 groups. Qwen 4 passed all four
new tasks. Qwen 3.8 missed cache testing and undoing circuit conflicts.
Qwen 4 accepted a malformed frame, rejected a correct implementation
in its test suite, missed cancellation cleanup and ran out of output
before returning the profile merge. Qwen 3.8's regression answer had
two competing code blocks. Reviewers credited the correction, but the
scorer could not select a single file.

**Qwen 3.8 merits keeping for repairs.** It passed async repair, stream
reading and transactional import on all three tries. Its rounds scored
6, 11 and 7 passes. Across 36 attempts Bolt passed 20 and Flint 16.
Both solved scheduling and reversible circuits every time. Output limits
cut off six Bolt and eight Flint answers. Qwen 4 ran once, so repeatability
and performance with agent tools remain open.

**Speed depends on placement.** After warm-up Qwen 4 had 21.05/21.05 GiB
in GPU memory. Qwen 3.8 had 11.76/18.61 GiB. The same Qwen 3.8 digest
previously fit entirely on GPU. Median generation fell from 108.69 to
25.52 tokens/s across the two runs. A single memory snapshot cannot
establish the cause or an inherent speed advantage.

[First-attempt review](results/2026-12-26-local-python-review.json) ·
[Three-model report](results/2026-12-26-133429-flint11-code-onbox-compare.md) ·
[Answers](results/2026-12-26-133429-flint11-code-onbox-answers.md) ·
[Qwen 4 report](results/2026-12-26-214824-qwen4-code-onbox-compare.md) ·
[Qwen 4 answers](results/2026-12-26-214824-qwen4-code-onbox-answers.md)

### Advanced Python coding with Qwen, Kimi and Nemotron 3.5 · December 24–25

Eight tasks ran twice per model with provider defaults. Each attempt started
fresh, without tools or test feedback. “Both” counts tasks solved twice.
Each submission faced four groups of hidden checks. The median includes
requests that produced no code. Agent performance remains untested here.

| Model | Full passes | Both | Check groups | Untested | Median | Source review /96 |
|---|---:|---:|---:|---:|---:|---:|
| Kimi K3.1 Pro Cloud | 15/16 | 7/8 | 63/64 | 0 | 105.40s | 95 |
| Nemotron 3.5 Super Cloud | 13/16 | 5/8 | 61/64 | 0 | 28.63s | 90 |
| Nemotron 3.5 Bolt | 10/16 | 4/8 | 46/64 | 4 | 139.53s | 69 |
| Qwen 3.8 | 9/16 | 3/8 | 48/64 | 0 | 64.19s | 85 |
| Qwen 4 | 6/16 | 1/8 | 31/64 | 2 | 122.28s | 65 |
| Nemotron 3.5 Lightning | 3/16 | 0/8 | 28/64 | 2 | 382.32s | 57 |

**Local coding in this run.** Qwen 3.8 solved both
async repairs, schedules and profile merges, but both stream readers read
too far. Bolt led local full passes and solved both regression suites,
ledgers, timelines and schedules. It gave no code on either maze and one
attempt each at streaming and profile merging. Both Qwen 4 regression
suites rejected correct code. Lightning spent 56 min 46 s on one scheduler
request without producing code.

**Cloud coding.** Kimi's only miss involved a shared ancestor in inherited
settings. Super Cloud was fastest and passed all eight first attempts. Its
second attempts missed a stream boundary, cancellation and ledger replay.

The [rescore](results/2026-12-25-084154-nemotron35-code-rescore-2026-12-24-195601-onbox-compare.md)
tested 88 of the same 96 [replies](results/2026-12-25-084154-nemotron35-code-rescore-2026-12-24-195601-onbox-answers.md).
56 passed and 32 failed checks. Seven reached the output limit with no code.
One Lightning reply lacked a clear boundary between two files.

The [original scorer](results/2026-12-24-195601-nemotron35-code-onbox-compare.md)
credited 47 passes. Recognizing filenames outside Markdown fences recovered
11 submissions. Super gained five passes, Bolt three and Lightning one.
The [blind source review](results/2026-12-24-195601-nemotron35-code-review.json)
uses the [original answer key](results/2026-12-24-195601-nemotron35-code-onbox-answers.md).
Reviewers awarded partial credit by inspection and zero for missing code.

### Nemotron 3.5 Bolt, Lightning and Super · December 23

**Choose Kimi for synthesis and Super Cloud for a fast draft.** Kimi earned
36/36 on synthesis and full marks on both async fixes. Super Cloud failed
the expiring cache twice and assumed a cause for conflicting timings.
It can fill a missing cloud draft slot in Deep, Cloud or Research.

| Model | Original checks | Blind review | Python | Median | p95 |
|---|---:|---:|---:|---:|---:|
| Kimi K3.1 Pro Cloud | 55/56 | 141/144 | 12/12 | 2.96s | 31.03s |
| Nemotron 3.5 Super Cloud | 53/56 | 127/144 | 10/12 | 1.71s | 13.71s |
| Nemotron 3.5 Bolt | 55/56 | 126/144 | 11/12 | 5.17s | 52.59s |
| Qwen 4 | 51/56 | 124/144 | 10/12 | 6.37s | 44.65s |
| Qwen 3.8 | 56/56 | 122/144 | 12/12 | 6.35s | 38.34s |
| Nemotron 3.5 Lightning | 56/56 | 116/144 | 12/12 | 12.86s | 244.55s |

**Bolt** handled both capacity calculations correctly but took 287s and
348s. Its mean was 20.5s against 10.2s for Qwen 4. Bolt also treated a
staging result as representative of production without evidence.
**Lightning** confused wait times with drain times and omitted key steps
in both science rewrites. Qwen 3.8 matched its Python results with much
shorter waits. These direct tests leave Agent performance unmeasured.

Super has distinct local and cloud versions. The owner removed the 90 GB
local Super (`8a58f3e60082`). Only Super Cloud (`fa8199a1ecf9`) ran here.
Tower tested Bolt (`d6d3deeca271`, 24 GB) and Lightning (`e6905fffe2e2`,
25 GB) locally. Always match Lightning's full digest. Earlier results with
thinking disabled used different weights (`e7a64ff15fb1`).

Tower ran 28 prompts twice per model with Ollama defaults. The
[comparison](results/2026-12-23-204434-nemotron35-onbox-compare.md)
reports timing for 54 single requests per model after warm-up. All models
also recovered from a simulated stock lookup error twice. Three AI reviewers
split 12 anonymized prompts by topic and scored both draws, one reviewer
per answer. Small differences in this [blind review](results/2026-12-23-204434-nemotron35-review.json)
are weak evidence for changing defaults. Vision and multi-model workflows
were outside the test.

Of 336 [saved attempts](results/2026-12-23-204434-nemotron35-onbox-answers.md),
326 passed originally. Five cache implementations could evict a live key
while retaining an expired one. Three email answers exceeded the automated
word budget, which includes extra commentary. Two valid answers missed a
phrase check. Qwen 4 rejected a fictitious sequel and Super Cloud identified
missing information about back-pressure. Counting both gives 328/336.

### Nemotron 3.5 Decision vs Qwen 3.5 4B for routing · December 24

[Nemotron 3.5 Decision](https://ollama.com/library/nemotron-3.5-decision)
(`a01f9cae4622`, 8.9 GB on disk) chooses among supplied options through
`/v1/systemone`. The [Tower probe](results/2026-12-24-070850-nemotron-3.5-decision-router-results.json)
ran 36 text prompts three times per model. Both returned valid decisions
on every warm call. The raw totals were 105/108 for Decision and 99/108
for Qwen.

The probe reported a stale file handle for `/app/config.yaml`. The figures
below use an **offline replay** of the saved labels against the December 24
checkout. The fixture digest, classifier prompt, schema, thinking setting,
timeout and confidence threshold matched. Audrey's rules handled 13 prompts,
leaving 23 distinct prompts for a model. This replay assumes text only and
no registered tool names. Tower's active rules were unavailable to the probe.

| Model | Correct on those 23 × 3 | Warm median / p95 | Cold request | GPU memory |
|---|---:|---:|---:|---:|
| Nemotron 3.5 Decision | 69/69 | 81 / 91 ms | 12.37s | 12.49 GB |
| Qwen 3.5 4B | 66/69 | 179 / 188 ms | 7.28s | 4.21 GB |

The sole difference was a train word problem that Qwen classified as general
on all three passes. Qwen got all 69 decisions right in November. The rules
sent two coding prompts to reasoning regardless of model, leaving 102/108
correct for Decision and 99/108 for Qwen when combined with the rules.
On the first warm pass, median latency was 82 ms for Decision and 182 ms for
Qwen. Keep Qwen as the default while GPU memory is shared. Neither concurrent
answer generation nor downstream answer quality was measured.

### MedGemma 2 · December 23

[MedGemma 2 26B](https://ollama.com/library/medgemma2:26b) at 18 GB
(`7c9577954411`) is a separate text and image specialist. Earlier
`medgemma:27b` scores do not apply. Tower benchmarks are pending.

### Mistral 5 Nano compared with local models, December 21

**Mistral 5 Nano did best at synthesis, with a high load cost on Tower.**
On both draws `mistral-5-nano:latest` kept the staging and debug measurements
separate and proposed a matched retest. Qwen 3.8 assumed build and customer
conditions on one draw despite a perfect automated score. Across six synthesis
answers Mistral scored 35/36, Muse 29/36 and both Qwens 28/36. Mistral and
Qwen 3.8 passed all 12 short Python cases. Mistral also preserved exceptions
returned as data in both async fixes. Qwen 3.8 discarded them both times.

| Local model | Original checks | Blind review | Median | p95 | First request load |
|---|---:|---:|---:|---:|---:|
| Mistral 5 Nano | 53/56 | 116/120 | 8.80s | 103.45s | 91.43s |
| Muse Glimmer 1.5 | 49/56 | 107/120 | 15.34s | 33.39s | 64.79s |
| Qwen 3.8 | 56/56 | 101/120 | 6.30s | 38.11s | 26.64s |
| Qwen 4 | 51/56 | 99/120 | 5.64s | 56.22s | 23.61s |

Tower ran 28 prompts twice per model with Ollama defaults. AI reviewers
scored 20 matched attempts across 11 prompts, excluding four sets with
incomplete replies. Median and p95 cover completed requests after warm-up.
Ollama reported four Mistral loads of 74–115s. Mistral invented experience
in one email and kept jargon in one rewrite for a child. Qwen 4 was fastest
at the median.

**Former Private panel on Tower, December 21.** In one 681.7s turn with five tool
calls, Mistral took 623.5s across five requests (124.7s average, 91.5%).
All five exceeded its benchmark p95. Each showed a 42-layer GPU load.
Muse took 38.2s once. Embedding requests overlapped some chat calls.

After CPU embedding deployment, Audrey's cumulative counters showed
147.5s across three Mistral calls (49.2s average), 81.6s in one Muse
call and 14.0s across two Qwen 3.5 4B calls. Mistral took the most time
in total and Muse had the highest average. The counters include auxiliary
calls and cannot establish the elapsed time of one turn or its load times.

The original 209/224 includes two missed acknowledgments of missing evidence.
Offline rescoring raised Mistral to 54 and Muse to 50. Muse's two context
requests returned HTTP 400. Neither tested recall.

[Comparison](results/2026-12-21-142437-mistral5-nano-onbox-compare.md) ·
[Answers](results/2026-12-21-142437-mistral5-nano-onbox-answers.md) ·
[Blind review](results/2026-12-21-142437-mistral5-nano-review.json)

### Audrey model routing, December 27

Fast uses Qwen 4 for general chat and code generation, DeepSeek V4.1
Flash 1214 for reasoning and Qwen3-VL for images. Code review counts as
reasoning. Kimi K3.1 Pro is next for Fast coding if Qwen 4 is unavailable.
Agents and Watches stay on local Qwen 4. Qwen 3.8 is a direct option.

Private sends the complete request to two verified local models. Qwen 3.5
4B drafts independently for general chat. Nemotron 3.5 Bolt takes that
role for reasoning, code generation and code review. If Bolt is absent or
cooling down, Qwen 3.5 4B covers those tasks. Only Qwen 4 can use local
tools, including file creation. It runs last and synthesizes both drafts.
The selected peer backs up text synthesis. Tax review keeps its separate
Qwen 4 tool loop.

Bolt passed 37/48 first-attempt Python check groups, close to Qwen 4's
38/48, and handled both capacity calculations in the broader evaluation.
It also assumed staging reflected production and took several minutes on
some tasks. A second draft can still repeat the same mistake. Qwen 3.5 4B
used about 4.2 GB of GPU memory in a routing probe. Its benefit as a drafter
remains unmeasured. Compare complete turns, load times and GPU placement.
An idle Tower snapshot on December 27 showed 22,607 and 24,134 MiB free on
the two cards, with no Ollama models loaded.

**Private panel check on December 27.** The calculator turn showed one
Qwen 3.5 4B call, three Qwen 4 calls and one tool call. It returned 391
for 23 × 17. Coding, code review and reasoning each showed one Bolt call
and two Qwen 4 calls, with no tool use. Private chat wrote the tests.
A separate local run of the transcribed code passed all 28. Reversing
`[(1, 1), (1, 2)]` changed the result with default settings. Test both
orders when intervals share a start. The review correctly diagnosed an
empty generator raising `IndexError` and its proposed iterator fix worked.

The timing comparison correctly rejected a regression claim, then assumed
the staging build was optimized and overstated what a workstation retest
could establish. Check the proposed experiment as carefully as the opening
conclusion. Only the combined replies were available. These examples do
not isolate either model's contribution or measure panel latency.

**Private comparison on December 22.** The owner saw one Qwen 3.5 4B call,
one Qwen 3.8 call and two Qwen 4 calls. That fits routing, two drafts and
Qwen 4 synthesis. No elapsed time or individual drafts were available.
The answer recommended matched retesting, then called 180 ms more defensible
than 640 ms. It assumed a different build on staging. Neither the staging build
nor the statistic behind 180 ms was given. Check conclusions against the
original observations even when a response starts with a sound caveat.

The Local API text panels pair Qwen 3.5 4B with Qwen 4. Mixed Deep uses Qwen 4
for its local text draft and as backup for GLM 5.4 synthesis. Cloud uses
Kimi K3.1 Pro for synthesis. Research uses GLM 5.4 to verify and write,
DeepSeek to fact-check and Qwen 4 as its local text researcher.

On December 21, Audrey's counters and Ollama's log agreed on six successful
chat calls for one turn on the former Private panel. Only Mistral had tools enabled. Its five
calls fit three rounds of tool requests, a separate draft and final
synthesis. Each took roughly 110–140s. About 20s fell outside chat calls.

Ollama logged a 42-layer GPU load during each Mistral call and a 37-layer
load with embedding traffic in all four gaps. Two clients issued eight
embedding requests. One client's timing fits the five-minute memory and
history warm-ups in that deployment. The pattern
strongly suggests repeated reloads. The log omits model names on load
lines and cannot establish the cause of each eviction or time spent
loading. Overlapping embedding durations cannot be added to chat time.

The benchmark grouped requests by model and excluded the initial warm-up
and tool cases from latency statistics. Tower listed Mistral at 53 GB, Muse at 19 GB and
Qwen 4 at 36 GB. These are package sizes. GPU residency also depends
on the runtime and context. Compare matched complete turns with the
same tool access and track reloads before ranking Private speed.

### Muse Glimmer 1.5 compared with local models, December 20

**The December 20 general and reasoning panels used 1.5 with default thinking.**
With default thinking, `muse-glimmer-1.5:latest` gave the strongest synthesis
of two conflicting measurements. It preserved the test conditions and proposed
a matched retest. With thinking off it prematurely favored staging. Both
settings extracted the requested latency and declined to invent a missing
percentile. Both invented résumé details in a sample email.

| Local model | Thinking | Median time | Finished replies | Decimal correct | Python checks |
|---|---|---:|---:|---:|---:|
| Muse Glimmer 1.5 | Default | 13.40s | 10/12 | 3/3 | 10/10 |
| Muse Glimmer 1.5 | Off | 2.09s | 12/12 | 3/3 | 8/10 |
| Original Muse Glimmer | Default | 14.77s | 11/12 | 2/3 | 6/10 |
| Qwen 4 | Default | 5.94s | 11/12 | 3/3 | 6/10 |
| Qwen 3.8 | Default | 5.94s | 11/12 | 3/3 | 10/10 |
| Nemotron 3.5 Lightning | Off | 0.63s | 12/12 | 3/3 | 8/10 |

Tower ran ten distinct prompts plus two extra decimal comparisons per
setting via native Ollama. The median includes cutoffs and excludes priming
and repeats. The first pass allowed 3,584 output tokens per reply. Only the two
Muse 1.5 rows compare thinking settings on the same model. Nemotron used
Audrey's current coding setting. These measurements used individual models
before the routing change. The combined panel still needs live verification.

All five cutoffs finished on fresh draws with a 16,384-token context and
12,288-token output allowance. Default 1.5 chose both correct options on
the queueing problem and filled all six rows. Its prose misstated the margin
over the limit. A 300s wait exceeds a 30s limit by 270s. With thinking off,
1.5 solved the same problem on the first pass. Nemotron finished fastest
on that problem but chose both options incorrectly.

The ten Python checks exercised **two generated functions** in isolated
CPython WebAssembly guests. All six sets passed the basic examples. Original
Muse and Qwen 4 skipped tabs and newlines where only spaces were allowed.
Only default 1.5 and Qwen 3.8 handled both cancellation and exceptions
returned as ordinary data. This supports trying 1.5 for code review. A
multi-file Agent run would be a separate test.

All five followed a retired stock ID through three simulated tool calls and
returned the correct quantity. On one image, both Muse versions and Qwen 3.8
gave the four expected answers. Qwen 4 added an extra cell, leaving its
result unscored. Nemotron lacked image support. These probes used thinking
off and temperature zero.

The anonymous review found that every setting rejected a fictional sequel
but added questionable details. Default 1.5 described the large Transformer's
training as hours on TPUs. The [original paper](https://arxiv.org/abs/1706.03762)
reports 3.5 days on eight GPUs. On retry, 1.5 still mislabeled prior
results in [Table 2](https://arxiv.org/pdf/1706.03762#page=8). Check specific
claims against primary sources.
[Saved answers, digests, timings, tests and review](results/2026-12-20-muse-glimmer-1.5-local.json)

### Repeated comparison

The August 19 comparison used **13 general tasks and 12 supplied-text tasks,
five repetitions each**, with thinking enabled and disabled. General tasks
covered reasoning, knowledge, explanations, writing, and code. The table uses
the later paired runs and corrected thinking-on document checks.

| Model | General: on → off | Supplied text: on → off | Combined: on → off |
|---|---:|---:|---:|
| `muse-glimmer:latest` | 64/65 → 63/65 | 60/60 → 60/60 | **124/125 → 123/125** |
| `ornith-1.5:35b` | 64/65 → 48/65 | 59/60 → 58/60 | **123/125 → 106/125** |
| `nemotron-3.5-lightning:latest` | 61/65 → 60/65 | 60/60 → 55/60 | **121/125 → 115/125** |
| `qwen3.8:latest` | 60/65 → 54/65 | 60/60 → 58/60 | **120/125 → 112/125** |
| `glm-4.7-flash:q8_0` | 59/65 → 56/65 | 58/60 → 51/60 | **117/125 → 107/125** |

These are **25 unique prompts per model**, not 125 independent tasks. The
recorded off score includes one known false failure: Nemotron answered
`2140 ms` correctly but a check required `2,140`. Conversely, passing answers
sometimes invented technical behavior or misordered historical events.

### What each model did well—and where it failed

**Muse Glimmer.** Strongest combined results in this comparison and little
change without thinking. It supplied the required alphabetical code tie-break
in 5/5 earlier repetitions and redirected a nonexistent-paper question toward
real adjacent publications in five inspected answers. However, it sometimes
claimed `9.11 > 9.9`, retained jargon in a simplified explanation, and produced
historical chronology errors that passed automated checks. Its high score does
not establish factual reliability beyond the tested material.

**Qwen 3.8.** In a separate file-reading function test, all **5/5 repetitions
in each of three states**—thinking omitted, enabled, and disabled—chose the
correct function. Disabling thinking reduced duration from about **1.5 to 0.8s**
and output tokens from **100–111 to 45**. This supports that narrow tool task.
Prose was less reliable: decimal comparison failed in 3/5 off-state draws; one
history answer invented an official's name, and one conflicting-source answer
incorrectly discarded a measurement. Some answers contained only a recap or
closing line while still passing keyword checks. An earlier short-email task
passed only 2/5 draws, a weakness not captured by its code/tool strengths.

**Nemotron 3.5 Lightning.** Very fast on short supplied-text answers without
thinking, but two missing-fact replies fabricated **`2322 ms`** and
**`p99 latency: 1424 ms`**. Another passing answer turned missing information
about flow control into a claim that no protection existed. It also emitted
placeholder code causing a syntax error. A separate repeated hard-code test
passed **22/25**, including two timeouts and one missing opening code fence
among the failures. Of 23 completed requests, the 22 after the first had
median **6.8s**, mean **19.73s**, and maximum **148.3s**; failed calls are excluded.

For code formatting, a ten-call probe with order reversed partway found fenced
output in **2/5 default-thinking draws versus 5/5 without thinking**. Generated
tokens fell from **3,713–34,463 to 475–695**. This measured formatting, not
execution correctness, and does not override the factual-answer failures.

**Ornith 1.5 35B.** Strong with thinking on, especially when evidence was
supplied. Disabling thinking hurt general answers much more than document
answers: wrong ordering, missing imports, and incomplete explanations appeared.
On one code task, reasoning length ranged from **4,008 to 24,169 characters**
over five draws; the longest still produced an invalid implementation.
Longer reasoning did not guarantee correctness. Its recorded package was
22 GB, with roughly 44s cold loading and 2.6–12.6s warm calls in that workload.

**GLM 4.7 Flash Q8—older version.** With thinking disabled, all five strict
machine-readable JSON-format attempts failed, often adding Markdown code fences or changing
required values. Supplied-text answers sometimes invented flow-control behavior.
Other answers began halfway through the requested explanation. These findings
apply to this local version, not hosted GLM 5.2 or 5.3.
Some replies correctly denied a nonexistent paper but then supplied invented
replacement citations; checking only the initial refusal missed that error.

### Speed and thinking cost

The following supplied-text timings exclude each observed first cold request
and contain **59 warm observations per model per state**.

| Model | Mean total: thinking on → off | Off-state mean time to first text | Off-state median total | First cold request, off |
|---|---:|---:|---:|---:|
| Nemotron Lightning | 5.15s → **0.90s** | 0.32s | 0.90s | 39.0s |
| Qwen 3.8 | 6.25s → **2.29s** | 0.49s | 2.00s | 29.1s |
| Muse Glimmer | 15.17s → **5.71s** | 3.55s | 5.00s | 27.7s |

The ranking is limited to these three measured models. Serial run order and
uncontrolled sampling limit the precision of a causal thinking-cost estimate.
Cold loading is paid again after eviction, not necessarily on every turn.

A separate five-sample-per-state probe capped output at **2,048 tokens**.
Six of ten model/state combinations with default or enabled thinking returned
no visible text; Qwen and Ornith did so in both states. All five models produced
visible answers and no hidden reasoning with thinking disabled. Inspected short
answers devoted **86–98% of generated characters** to reasoning—character
shares, not measured token percentages. Budget exhaustion is distinct from
poor answer quality, and disabling thinking has its own quality tradeoffs.

### Other local models: limited or historical evidence

| Model | Retained result | Main limitation |
|---|---|---|
| `llama4:latest` | 107/125; strict JSON 0/5, duplicate keys in 4/5; word-frequency code 1/5 | No thinking capability in the tested runtime. Its 67 GB package exceeded GPU memory; first-text times were 21–23s, with a 155.9s cold request. Not comparable to fully GPU-resident speed. |
| `laguna-xs-2.1:latest` | Two single supplied-text passes, each 11/12 | Both invented unsupported flow-control behavior. Warm medians 4.2/3.7s, means 6.45/6.98s, maxima 14.9/15.9s. Thinking delivery was unverified. |
| `laguna-s-2.1:latest` | Supplied-text 10/12; hard code 4/5; easier code 6/6; partial general 8/9, one pass each | Several failures were timeouts; one correct refusal was rejected by an old check. Completed calls reached 512.1s. The 96 GB package could not fit the host's GPU memory. |
| `ornith:latest`—older model | Earlier 111/125; alphabetical code tie-break 1/5; decimal comparison 5/5 | Missed code edge cases and invented historical attribution/quotes. Do not transfer these results to Ornith 1.5. |

**Practical lesson:** choose thinking settings by model and task. Formatting,
code execution, source fidelity, and visible-answer completeness need separate
checks; one combined score hides those differences.

## 2. Qwen variants and structured report writing

### Qwen 4 across local and cloud baselines

The December 6 Tower run measured eight text tasks per model, three times each
at Ollama defaults. Requests ran sequentially by model with a separate priming
request before each group. All 192 measured streams completed, including all
48 runs of the two executable Python cases. The harness scored **185/192**.
[Comparison with model digests and timing distributions](results/2026-12-06-165624-qwen4-performance-onbox-compare.md)
[Saved answers and checks](results/2026-12-06-165624-qwen4-performance-onbox-answers.md)

| Model | Automated passes | Median first visible text (s) | Median total (s) | p95 total (s) |
|---|---:|---:|---:|---:|
| `qwen4:latest` | 24/24 | 1.02 | 2.59 | 11.15 |
| `qwen3.8:latest` | 24/24 | 2.83 | 3.65 | 8.58 |
| `muse-glimmer:latest` | 22/24 | 25.09 | 29.56 | 53.01 |
| `kimi-k3.1-pro:cloud` | 24/24 | 3.08 | 3.70 | 11.06 |
| `deepseek-v4-pro:cloud` | 24/24 | 1.32 | 1.62 | 6.17 |
| `glm-5.3:cloud` | 24/24 | 2.00 | 2.27 | 29.59 |
| `minimax-m3.1-flash:cloud` | 22/24 | 0.92 | 2.26 | 10.72 |
| `hy4:cloud` | 21/24 | 7.35 | 8.04 | 82.41 |

Qwen 4 finished typical requests 29% sooner than Qwen 3.8 and took longer at
p95. Both averaged 4.4s to finish. Qwen 4's median native prompt processing
was 929 tokens/s versus 447 for Qwen 3.8, with generation rates of 125 and
121 tokens/s respectively. DeepSeek had the lowest median and p95 completion
times. Cloud wall time includes the network and provider, and the native
cloud rates were unavailable in this run. Priming times depend on which models
were already loaded.

- **Flagged cases.** Muse Glimmer chose 9.11 over 9.9 twice. MiniMax kept
  specialized vocabulary in two photosynthesis rewrites for a 10-year-old.
  One of those answers kept a single flagged term and explained it in plain
  language. Hy4 kept three or four flagged terms in each of its three replies.
  The writing flags measure vocabulary choices.
- **Qwen 4 versus Qwen 3.8.** Both got the arithmetic right, extracted the
  2,140 ms median, and recognized that the source omitted p99 on all three
  passes. Qwen 4 explained how the markup and discount interact in all three
  replies. It also inferred a bimodal distribution from group medians twice,
  while Qwen 3.8 stayed within the quoted evidence on the p99 question.
  Qwen 4 averaged 795 answer characters versus 422 for Qwen 3.8. Both passed
  all six Python runs and used ASCII-only punctuation stripping in every
  word-count answer. Two Qwen 4 word-count replies added prose despite the
  request for a single code block. Qwen 3.8 followed that format on all three.
- **Synthesis.** The check required both latency figures to appear. Qwen 4
  overstated the case for debug overhead as the cause and in one answer
  explicitly labeled the staging run a release build, which the reviewer had
  left unspecified. Qwen 3.8 assumed a release or optimized build in all
  three replies. Kimi kept the staging result provisional and proposed a
  controlled rerun in all three replies. This supports its synthesis role on
  this test.

### Qwen 4 and Coding Agent completion, December 17

The laptop worker used Tower's local `qwen4:latest` through passthrough with
disposable storage. Qwen batched five independent reads in one turn, added
an ordered index of markers from the ends of the files and exported the
six-file ZIP. A second run capped the first Work pass at two tool rounds
and restored the normal 12 for continuation. Qwen identified the missing
edit, Audrey saved one checkpoint and the Agent resumed. Both downloads
contained the correct index and five unchanged originals.

In four separate structured decisions Qwen recognized missing edits, a
claimed export without a saved download, an inspection-only request and
finished edits with unexecuted tests. These small checks cover continuation
and packaging. Larger code changes and game behavior still need verification.

### Coding Work output and recovery, December 18

The updated laptop worker used Tower's local `qwen4:latest` passthrough
and a disposable Project. After the workspace list call, the test forced
an eight-token cutoff. Work retried against the same list result with
thinking disabled and a 16,384-token allowance. Qwen generated a complete
14,131-token workspace edit in 88.84 seconds. All 740 ordered pairs in
the Python fixture matched exactly, with one saved revision. The final
report used seven tokens. The earlier 8,192-token allowance would have cut
off that edit. This measures one structured file write and recovery.
The deployed game milestone and its tests still need separate verification.

### Coding context pressure, December 19

A live Qwen 4 Work reply stopped after 28,498 input and 4,269 output
tokens. The total of 32,767 is consistent with a 32K context filling up
well before the configured 16,384-token reply allowance. The preceding
reply used 23,363 input and 5,053 output tokens. A file creation failed
between the two calls. The activity log did not identify the file error.

Count previous tool arguments as well as their results when estimating
available space. Prefer small edits to repeating a full file. A successful
tool round between two cutoffs matters when evaluating retry behavior.
The observed run predates those changes.

In the same coding pilot, a Qwen 4 checkpoint reported three test fixtures
corrected. A later draft suspected a file was cut short. The downloaded
revision confirmed an unterminated docstring and three incorrect obstacle
positions. The cause of the incomplete file is unknown. Check the actual
saved revision before relying on a progress summary. Parsing catches the
unfinished string, while the incorrect positions require behavioral checks.

**Focused repair, December 19.** In a disposable Python library, two
simulated Work reports left an unfinished test. Local Qwen 4 correctly
flagged both reports. Its first proposed continuation added an assertion
but left the docstring open. Checking the complete candidate caught the
error before saving. With an explicit reminder to close the opening
delimiter, Qwen proposed a valid continuation, identified the missing
ZIP and accepted the result after export. The downloaded test contained
the original prefix and a new assertion. This exercise used Tower's
passthrough for the decisions and edit. It did not execute the tests.
In a forced rejection check, replaying the rejected JSON led Qwen to
repeat the mistake with escaped newlines. Retrying from the original
source with only the parser diagnosis produced a valid saved edit.

**Python test execution.** A fresh disposable Agent using Tower's local
`qwen4:latest` through passthrough wrote a two-file library and two
unittest cases. The requested first implementation was deliberately wrong.
The laptop WASI worker observed two failures on revision 1. Qwen changed
the implementation, then Work and Review each ran both tests successfully
on revision 2. This demonstrates one short repair cycle with real test
feedback.

### Qwen 4 Coding Agent on Tower, December 22

The local `qwen4:latest` Agent built Echo Loop, a six-file terminal puzzle,
in one attempt with one saved Work checkpoint. Audrey recorded six errors
on revision 1. Revision 7 passed seven unit tests and two acceptance tests
in 648 ms. A separate interpreter replayed the two acceptance tests in
657 ms. Neither run skipped a test. These timings cover testing only.

The downloaded archive passed integrity checks. Static inspection confirmed
that both cases use a fresh game and the same **11 commands** (the report
said ten). With the previous loop's stationary echo holding the plate,
the player escaped at (1, 7). With echoes disabled the player stopped at
(1, 3). The agent attributed all six errors to missing echoes and claimed
a fix at revision 2. The available receipts cannot establish either claim
or whether earlier tests changed.

The replay covers the engine. The terminal renderer leaves the original
player marker onscreen after movement. Reaching the exit on turn six also
resets the player before marking the game won. Neither issue affects the
recorded five-move second loop. This single successful repair and delivery
run provides no head-to-head comparison with Qwen 3.8.

### Qwen 4 Dungeon build on Tower, December 25

The local `qwen4:latest` Agent delivered a nine-file Python dungeon game
on attempt 1. One test failed on revision 14. Revision 16 passed all
22 tests and a separate replay of the three root acceptance tests with
no skips. The full suite calls the breadth-first solver on 120 seeds.
The separate replay checks reachability on 100 seeds and plays ten of
those routes through the engine.

Static inspection of the downloaded ZIP found two gaps. The documented
`python -m dungeon` command lacks a package entry point. The solver opens
doors on the supplied grid, so the startup check and the root replay can
unlock the winning route before the player moves. A unit test even
expects that side effect. For generated games, check the actual launch
command and replay on an untouched map. Verify that a locked door blocks
a move before collecting its key. These checks address behavior the
agent's own passing tests missed.

On December 29, revision 22 passed the original 22 tests, three replay
tests and the launch check. Qwen 4's independent review correctly caught
`is_solvable()` removing a door. Its other scenario used the mutating
solver on the same map before checking the hint, then expected a step
onto a key to be blocked. That setup cannot establish whether an unkeyed
player is blocked by a door. Inspect preconditions and isolate planning
from play. A successful launch alone also missed an undefined movement
mapping in the downloaded source. Exercise an ordinary command before
quitting. These observations concern one run with the same model in
both roles.

On December 31, the Qwen 4 reviewer exercised both scripted input lines
on Tower. Revision 22 still failed three independent assertions involving
door state and movement. A saved edit at revision 26 left two test modules
unable to import `DIFFICULTIES`. Only 12 tests ran. Revision 31 restored
the 22 passing suite tests and three passing replay tests. Two of four
independent checks still failed. One called a helper imported only inside
a different test. The other moved onto the matching key before checking
that a player without a key was blocked. Neither result establishes a defect
in the game. For a stateful check, verify the initial conditions and the
action that changes them before using its failure to justify a source edit.

On the same task, revision 33 passed the 22 project tests and the separate
three-test replay. Tower logged three consecutive draft rejections for
opposite outcomes without a demonstrated change. Review paused before
independent execution. The rejected drafts were not retained, so the logs
cannot establish whether the drafts were contradictory or the auditor
made a mistake.

A subsequent Tower run executed five independent checks. Three errored
at the same call in the reviewer's setup helper. It tried to construct
`Pos(0, c)` from a tuple type alias. This gives no verdict on locked-door
play, hint and solvability side effects, or solving on a copy. The command
exited successfully and consumed one input line. The receipt does not
identify which command ran.

### Qwen 4 test setup repair and independent review, December 29

The local `qwen4:latest` Agent corrected a faulty setup input and kept
both original assertions. Its independent reviewer later treated a
single digit as a valid input to a parser that required exactly three.
After the owner restated the contract, the same Agent delivered revision 5.
Seven packaged tests, a two-test acceptance replay and two separate reviewer
checks passed. The replay repeated two of the packaged tests.

An offline check of the download confirmed all 1,000 valid inputs and
found one missed boundary. The parser returned 7 for `"007\n"`. Python's
`$` anchor allows a final newline. For exact input formats, test a valid
value with an extra character at each end, including whitespace. A second
review by the same model can still miss a shared assumption.

### Q4, Q8, and multi-token prediction

Quantization stores model weights at lower precision to reduce memory. Q4 and
Q8 here refer to roughly four- and eight-bit variants. Multi-token prediction
(MTP) is a generation optimization; a configured MTP tag alone does not prove
how many speculative tokens the runtime accepts.

The August 25 test used **five executable code tasks × five draws per variant**.

| Variant | Thinking-on passes | Thinking-off passes | Warm off median total |
|---|---:|---:|---:|
| `qwen3.8:latest`—Q4, 17 GB | 24/25 | 24/25 | 3.90s |
| `qwen3.8:27b-mtp-q4_K_M`—17 GB | 25/25 | 23/25 | 3.55s |
| `qwen3.8:27b-mtp-q8_0`—29 GB | 24/25 | 23/25 | 4.70s |

Quality differences were too small to establish superiority. Real failures
included missing expired-entry cleanup and a parser rejecting combined time
units. MTP Q4's paired per-task off-state median differences from the incumbent Q4
were **0/0/0/−0.1/+0.1s**, at 0.1s recording precision: no consistent observed
benefit. A pooled median need not match the average of paired task differences.
Speculative-token acceptance traces and a verified MTP-disabled control were
not retained, so this is a tag comparison rather than an isolated MTP test.

Q8 was 6–59% slower on off-state task medians. Its thinking-on maximum was
**100.8s**, versus **14.3s** warm with thinking off. However, on/off runs also
used different request paths and prompts, so neither that change nor Q4's
13.4→3.90s establishes an isolated thinking effect. Token and placement traces
were insufficient to prove the cause of the earlier tail.

Later observations showed Q8 at a 32K context entirely on both GPUs, alongside
the text embedder. This disproves a necessary CPU-offload claim for that later
setup; it does not reconstruct memory placement during August.

### Security-report narratives: Qwen versus Gemma

A separate workload turned structured security findings into prose. One pass
per model at temperature zero covered **42 pipeline cases**, including checks
that were not model-generated narratives; each narrative file had 36 outcomes.
The models used 32K context, meaning space for about 32,000 input/output tokens.

| Model | Accepted narratives | Total workload time | Absent settings overstated as missing protections |
|---|---:|---:|---:|
| `qwen3.8:32k`—Q4 | 25 | **1,764.65s** | 4/17 |
| `qwen3.8:q8-32k`—Q8 | 24 | 2,581.34s | 3/18 |
| `gemma4:31b-32k`—Q4 | 26 | 3,871.46s | 4/18 |

Error counts include overstated titles as well as body text. The failure is
consequential: an unset option may use a secure default, so “not explicitly
configured” does not mean “unprotected.” Q8 changed where errors occurred
without removing this problem.

Gemma produced the most accepted narratives but returned unparseable structured
output on **2/3 adversarial cases**, taking 368s and 479s. It carried internal
numbered references into **18/26 narratives**, versus **5/25 for Qwen Q4**.
All three pipelines passed their safety/check thresholds; those successes
include rejecting bad output and do not mean every model answer was correct.
Acceptance count alone therefore favors neither factual quality nor speed.

One Qwen 16K/32K context pair over 38 cases finished in **1,021.94/1,018.84s**,
showing no material difference in that pair, not zero context cost generally.
Q4 outputs were repeatable in several quiet-host, temperature-zero tests:
36 outcomes matched over five runs; an earlier 16K test had 22 byte-identical
narratives over five draws. Q8 repeatability was not separately measured.
Shared Q4/Q8 prompt templates do not prove identical reasoning.

Gemma's runtime summary reported 3.5 GB, while GPU monitoring showed roughly
13.5/13.9 GB device usage across the two cards with a small embedder alongside.
Treat download size, runtime estimates, and actual device use as different
measurements.

**Practical lesson:** more precision, more accepted text, and more passing
pipeline checks do not establish more accurate prose. Inspect the substantive
claims and count rejected answers as well as successful ones.

### Checking conditional rules against supplied facts

On October 22, `qwen3.8:latest` (digest `22130167…`, thinking off, temperature
zero) completed six synthetic tax-worksheet cases using a fixed official excerpt.
Each first draft was then assessed by the same model, with one repair allowed if
flagged. **Both versions passed 5/6; the checker improved none and approved the
wrong case.** No repair was triggered.

The failed draft applied a deduction without the required age, blindness and
dependency facts. The rule's conditions were supplied, but the model claimed no
facts were missing; its second pass agreed. Correct cases separated return years
and withholding, recognized a corrected record and duplicate copy, and selected
the supplied filing-status row. Decimal subtraction/rounding used server code,
so these are not model-arithmetic successes.

Checking added six calls, 10,160 input tokens and 870 output tokens. Request time
rose from 43.05s to 62.74s; cold loading was uncontrolled. This small study, with one sample per case,
tests fixed-passage checking, not document retrieval or complete returns.

A [targeted followup](results/2026-10-22-tax-review-eligibility-followup-results.json)
with explicit missing-fact instructions identified age, blindness and dependency
and asked one grouped question. Checking stopped for user input without approval
or a reviewer call. However, the structured applied deduction still contained the
quoted $15,750 rule amount despite prose saying it could not yet apply. The test
harness incorrectly derived a result from it and rejected equivalent field labels.
The single writer call used **853 input and 310 output tokens in 27.24s**;
cold loading was uncontrolled. The harness was corrected to suppress dependent
arithmetic while prerequisites are missing and accept equivalent field names,
without rewriting the raw applied amount.

An [October 23 rerun](results/2026-10-23-tax-review-eligibility-stop-results.json)
with the same model digest and case input again asked for all three missing facts.
The computed result stayed null, and server checking stopped as limited, needing
user input: **no false approval and no reviewer call**. The raw applied-deduction
field still contained $15,750, contradicting the stated unresolved eligibility.
This remains a structured-output defect, not a full accuracy pass. One writer
call used **885 input and 305 output tokens in 4.896s**; cold loading was
uncontrolled, so the faster request does not establish a speed improvement.

**Practical lesson:** the same model can repeat an unsupported assumption, and
recognizing missing facts in prose does not guarantee correct structured values.
Keep source rules, saved user facts and applied arithmetic separate. Further
isolated prompt tuning stops here; the next useful comparison exercises the
actual workflow from source retrieval through user confirmation and calculation.

## 3. Small models for request classification

The routing task assigned requests to **code, reasoning, or general help**.
A wrong “reasoning” label matters because it invokes a more expensive workflow.
Simple keyword and short-request rules handled 13 of a balanced **36-prompt
test**, leaving **23 prompts for the model**.

September used one warm pass per model; October's Clef comparison used three.
Cold tests deliberately unloaded the model first. Memory figures below are
observed runtime residency, not download sizes. Warm timing excludes failures.
The correctness column covers the 23 model-reached prompts; timing summarizes
all returned warm requests on the full 36-prompt fixture.

| Model | Correct model-reached decisions | Warm median / p95 | Cold request | Runtime memory |
|---|---:|---:|---:|---:|
| `tev1:0.8b` | 13/23 | 0.089 / 0.092s | 4.98s | 0.89 GB |
| `tev1:latest`—4B variant | 18/23 | 0.169 / 0.174s | 5.43s | 4.67 GB |
| `nimble:latest` | 22/23 | 0.200 / 0.215s | 15.21s | 8.97 GB |
| `clef:latest` | 69/69 | 0.341 / 0.347s | >20s; 55.13s in broader test | 32.48 GB |
| `clef-flash:latest` | 67/69 | 0.204 / 0.215s | >20s | 12.78 GB |
| `qwen3.5:4b` | 23/23; 69/69 | 0.184 / 0.199s; 0.197 / 0.210s | 11.06s; 10.29s | 4.20 GB |

Tev 0.8B produced **ten** costly false-reasoning labels on model-reached cases;
Tev 4B produced three. Nimble produced one, and a provisional low-confidence
rule would escalate that case rather than avoid the cost. Clef Flash's cold
request and four following sequential requests timed out at 20s; two of those
failures affected model-reached cases. Returned decisions were correct.

Raw labels across all 36 prompts were 22/36 Tev 0.8B, 30/36 Tev 4B, 33/36
Nimble, and 34/36 Qwen in September. October raw results were 108/108 Clef,
104/108 Clef Flash including four timeouts, and 102/108 Qwen. These differ from
the table because some prompts are handled by rules before model inference.

Full Clef's quality was strong, but its runtime memory was **7.7× Qwen's**.
Adding the separately observed 19.64 GB Qwen 32K residency gives about 52.1 GB,
beyond the host's combined GPU capacity. That is memory arithmetic, not a
concurrent-load test. Qwen 3.5 offered the better speed/memory/reliability fit
for this workload; the result is not a universal classifier ranking.

### Nimble v3: faster decisions, weaker routing fit

Two October 15 runs on Ollama **0.40.4** compared `nimble-v3:latest` (9B Q8_0)
with `qwen3.5:4b` (4.7B Q4_K_M), using the same 36 English prompts for three
then five repetitions. Production rules handle 13 prompts before inference;
the comparison below uses the **23 that actually reach the classifier**.
The five-round run provides the timing figures; both runs repeated the same
classification outcomes on that subset.

| Model | Correct model-reached case-runs | Warm median / p95 | Observed model VRAM |
|---|---:|---:|---:|
| `nimble-v3:latest` | 100/115 (87.0%) | 0.074 / 0.076s | 10.53 GB |
| `qwen3.5:4b` | 110/115 (95.7%) | 0.170 / 0.184s | 4.22 GB |

Nimble's strength was warm speed: roughly 95 ms saved per classified request.
It matched Qwen on general requests (8/8 unique cases) and reasoning accuracy
(4/5), with different reasoning misses. Coding was weaker: **8/10 versus
Qwen's 10/10**. Nimble labeled SQL rewriting as reasoning and TypeScript
narrowing as general; the former would select a more expensive workflow under
the tested routing policy. It also missed the database-design reasoning case.
Qwen missed the incomplete train reasoning prompt despite reporting confidence
1.0. These are fixture results, not general production failure rates.

Nimble used about **2.5 times the GPU memory**. Its first cold attempt timed
out at 20 seconds, followed by two early timeouts in the nominal warm set;
its next cold attempt completed in 11.23 seconds. The first full-fixture result
was 92/108 including failures, versus 99/108 for Qwen. Startup failures matter
even though most warm requests were fast. The probe confirms unload-request
acknowledgement, not verified absence from GPU memory; Qwen's second 0.248s
"cold" sample therefore does not establish a reproducible cold-loading time.

The proposed System One uncertainty thresholds flagged 3/23 model-reached cases
per round, versus none under Qwen's existing self-confidence threshold. Two of
Nimble's three flagged cases were correctly labeled. These are **uncertainty
flags, not observed downstream runs**; the confidence scales differ and are not
calibrated probabilities of correctness. Repeating 23 prompts five times does
not create 115 independent questions. No resident model was observed evicted,
but coexistence with a large answering model was not tested.

**Current choice: retain Qwen 3.5 4B for routing.** Nimble's warm speed does not
offset the lower labeled accuracy, extra costly coding misroute, larger memory
footprint and startup failures in this comparison. [Ollama's model page](https://ollama.com/library/nimble-v3)
also specifies Ollama 0.40.4+, a 32K text context, a decision-only API and
**CC BY-NC 4.0 (noncommercial)** licensing. These findings do not transfer to
the earlier Nimble release or to another quantization.

### Confidence can change costs without changing accuracy

An earlier 10-prompt, three-round comparison gave Qwen 3.5 and Ornith 1.5 9B
the same **24/30 correct labels**, with median durations 0.48/0.49s.
At a confidence threshold of 0.95, their reported scores would send **3/30
versus 21/30 requests** to a larger workflow. Those scores were not calibrated
probabilities of correctness. A confidently wrong or timidly correct model can
change downstream cost even when its label accuracy is similar.

An earlier ten-prompt study also illustrates a thinking tradeoff: disabled
thinking gave roughly **0.46s median, 100% valid output, and 80% correct labels**;
thinking variants took **4.75–4.96s**, with **93–100% valid output and 89–90%
correct labels**. Schema settings also varied. These small earlier tests should
not be pooled with the later 36-prompt comparison.

### Clef's broader decision test

Twelve cases contained 29 questions: choices, yes/no judgments, and rubric
scores over text, structured data, and one generated image. Three repetitions
produced **36 requests and 87 answers**. Clef completed all requests, answered
**84/87 correctly**, and matched every answer in **33/36 case-runs**.

Choice was 30/33; yes/no 36/36; rubric scores 18/18. Structured-data cases were
9/9 exact and the image case 3/3. Warm median/p95 was **0.381/0.457s**;
the deliberately cold request took **55.13s**. A legitimate password-change
notification was classified as phishing on all three draws.

This tested a decision interface, not conversational prose or code generation.
Three repetitions of one image are still one visual example.

### AutoTrust JEV: equal routing accuracy, higher memory

Audrey previously tested Jev-style decision models. The September 30 router
run included `tev1:0.8b`, `tev1:latest` (4B), and `nimble:latest` through
Ollama's `/v1/systemone`, which follows TypeSafe's Jev API. The September run
measured Together AI and Bespoke Labs checkpoints. The November 27 run
below is Audrey's first retained AutoTrust benchmark. [Audrey's September router results](results/2026-09-30-systemone-router-probe-results.json) · [Ollama's Jev-style decision API](https://ollama.com/blog/ollama-now-supports-jev-style-decision-models)

Ollama serves AutoTrust JEV through the same endpoint for choices, yes/no
probabilities, and rubric scores. `autotrust-jev:9b` is the 11 GB text package.
The `27b-vl` and `35b` variants also accept images. Ollama's launch notes
document Apple Silicon support, and the published variants use MLX packages.
The 11 GB listing is package size. [Ollama model card](https://ollama.com/library/autotrust-jev) · [Ollama tags](https://ollama.com/library/autotrust-jev/tags) · [Ollama launch notes](https://github.com/ollama/ollama/releases/tag/v0.40.15)

On November 27, the operator confirmed one successful Tower decision call
with `autotrust-jev:9b`. It chose `code` for a Python debugging request
against the alternative `general`, with a model-reported probability of
0.99996677. The reply reported 54 input tokens and zero output tokens.
The subsequent run measured GPU residency and router accuracy on Tower's
Linux/NVIDIA setup with Ollama **0.40.16**.

The paired run used the existing 36-prompt fixture, three rounds per model,
and one cold request per model. Audrey's rules bypass the model on 13 of
the prompts. Accuracy and warm latency below use the 23 unique prompts
that reach it. [Full router results](results/2026-11-27-085742-autotrust-jev-router-results.json)

| Model | Correct model-reached decisions | First warm pass median / p95 | Repeat median | Cold request | Observed GPU memory |
|---|---:|---:|---:|---:|---:|
| `autotrust-jev:9b` | 69/69 | 182 / 815 ms | 3.7 ms | 12.95s | 15.52 GB |
| `qwen3.5:4b` | 69/69 | 199 / 207 ms | 196 ms | 5.89s | 4.22 GB |

All 108 warm calls per model returned valid decisions. JEV was 105/108
and Qwen 102/108 across the full fixture. Their misses were on prompts that
Audrey's rules already intercept, so both produce the same 102/108 labels
when the current guards are replayed. Two coding prompts are sent to
reasoning by those guards. Changing the model would leave those two routes
in place. JEV's proposed uncertainty thresholds flagged 0/69 model-reached
cases, and Qwen's threshold flagged 3/69, all repetitions of one correctly
labeled reasoning prompt. These are threshold decisions in the fixture.
The benchmark did not run downstream workflows.

JEV's 3.7 ms median came from exact repeats in rounds two and three, whose
probability distributions matched the first round. The first warm pass
is the relevant comparison for fresh prompts. Ollama reported that both
resident embedders stayed loaded during the probe. Coexistence with a large
answering model remains unmeasured.

**Keep Qwen 3.5 4B for routing.** JEV matched accuracy and had a slightly
lower first-pass median. Qwen had a lower first-pass p95, shorter cold
load and a smaller GPU footprint.

The most promising first use is a bounded judgment, such as whether supplied
evidence supports a claim or whether an observed page change meets a Watch's
criteria. Watch summaries would still need the current text-generation step.
AutoTrust's published held-out results use its own data. Compare the
9B tag with Clef on the text and JSON cases from the existing
[System One decision probe](../scripts/probes/systemone_decision_probe.py).
Add labeled examples from the intended workflow and inspect false positives,
false negatives, and abstentions before using a probability threshold.

### Choosing document/video workflows is a separate task

A historical Qwen 3.5 experiment combined simple rules with model calls to
decide whether to activate document or video analysis. On 42 synthetic prompts
repeated three times, activation precision fell from **70.00% with rules to
63.16% with the hybrid**, despite recovering missed positives. Later revised
rules/fixtures yielded **36/39 correct activations** and **69/72 matching
decisions**; all three mismatches repeated one unrelated request.

Here, activation precision means the fraction of chosen workflows that matched
the proposed expected choice, rather than all decisions including abstentions.

Only 24 decisions in the latter study actually called the model. These were
mixed-language, proposed-label studies, not English production acceptance or
a controlled measure of model improvement. They do not establish performance
on English requests alone. The general lesson is to test unnecessary activation,
not just recovery of missed tasks.

## 4. Hosted models: keep version and task separate

As of December 18, Kimi K3.1 Pro replaces Kimi K3 as the backup Research
writer. If its earlier research call failed, it can still be in cooldown.
The cloud comparison now includes Ergo in the former K3 slot. The provider
also suggested GLM 5.4 for the K2 retirements and Inkling 2 Small for
Muse Spark Open. Neither Inkling nor Spark had a configured role.
Local Muse Glimmer is a separate model.

### Kimi K3.1 Pro and Hy4

The November 27 Tower bake-off sent 26 text prompts to each of six Ollama cloud
tags using provider defaults. All 156 streams ended normally. Each prompt ran
once per tag, grouped by model. The timing includes provider and network
latency. The saved answers carry the exact model tags, Ollama tag digests, and
per-request timings. [Original answers](results/2026-11-27-073952-cloud-bakeoff-onbox-answers.md)

| Model | Original checks | After grading fixes | Python assertions | Median total |
|---|---:|---:|---:|---:|
| `kimi-k3.1-pro:cloud` | 25/26 | 26/26 | 6/6 | 10.2s |
| `hy4:cloud` | 25/26 | 25/26 | 6/6 | 23.9s |
| `kimi-k3:cloud` | 25/26 | 26/26 | 6/6 | 6.8s |
| `glm-5.3:cloud` | 25/26 | 25/26 | 6/6 | 6.2s |
| `deepseek-v4-pro:cloud` | 25/26 | 26/26 | 6/6 | 2.0s |
| `minimax-m3.1-flash:cloud` | 26/26 | 26/26 | 6/6 | 3.6s |

Two versions of the checker produce **151/156** and **154/156**. The cloud
tungsten fixture had required the word “German,” though the prompt asked
what the symbol came from. Kimi K3.1 Pro and DeepSeek correctly gave
`wolfram`. The word cap was also counting standalone dashes and a pipe as
words. Kimi K3's email has 120 words under the corrected count. Replaying
the 12 saved answers from the two affected prompts raised those three results.
The remaining flags were Hy4's technical wording in a rewrite for a child
and GLM's 151-word response to a 120-word email brief. [Tungsten reference](https://periodic-table.rsc.org/element/74/tungsten)

- **Kimi K3.1 Pro and Hy4** gave valid prime proofs, calculated the burst
  queues correctly, and kept the cause of conflicting latency measurements
  provisional. Both preserved ordinary return values in the async exercise
  even if a value happened to be an exception object. Hy4 also handled Unicode
  punctuation in the word-frequency exercise.
- **Kimi K3.1 Pro** used simpler language for the photosynthesis rewrite and
  preserved more of the supplied qualifiers in the compression exercise.
  Hy4 kept technical terms in the rewrite and presented invented résumé
  metrics as the sender's experience in the email.
- **Hy4's long coding times** were the largest practical difference. Median
  total time on the six coding requests was about **176s versus 13.4s** for
  Kimi K3.1 Pro. Hy4 took **300.7s** for the TTL cache. Its 26 requests used
  about **28 of the 52 minutes** of summed request time.
- **The fastest baselines had errors the checks missed.** MiniMax reported
  the initial hourly average as 75 requests/s instead of 87.5, although it
  got the backlog and the final choices right. DeepSeek added an unreported
  release build to the conflicting-measurement case. DeepSeek and GLM both
  treated a successfully returned exception object as a failed fetch.

This run favors Kimi K3.1 Pro for general panel work over Hy4 given the
latency gap and comparable correctness on the harder cases. The single pass
leaves room for targeted repeats where the models differed. The automatic
tallies cover the stated checks. Manual reading found additional mistakes.

After this bake-off, the Cloud mode used DeepSeek V4 Pro, GLM 5.3, and Hy4
in that draft order. GLM 5.3 and Hy4 tied on automated checks and GLM 5.3
was faster. Kimi K3.1 Pro synthesized the answer, with GLM 5.3 as its
fallback. The configured order matters when fewer than three draft slots
are available.

### DeepSeek V4 Pro (historical)

After a document-reader repair, DeepSeek passed **six comparison/extraction
answers across two tasks × three repeats**. It attributed measurements to the
right files and distinguished application latency from human support response
time. End-to-end median was **5.48s**, range **2.41–11.63s**. Qwen 3.8 passed
the other three answers about facts absent from the documents.

The earlier run was 15/18 overall; its three DeepSeek failures involved missing
reader contents. This is a system failure boundary, not evidence that the model
became better. An earlier research sample also refused to invent historical
claims when retrieval returned no evidence.

Historical structured-output calls exhausted **64K generated tokens with no
usable JSON**. Revised task instructions were followed by **10/10 protocol
checks**. Seven comparable cases improved from 2,446 to 1,565s, but a control
also improved from 24.4 to 19.8s, limiting causal attribution. HTTP 503 overload
errors are provider reliability observations; separate 145/173s worker outliers
show high latency without identifying its cause.

### Cloud code drafts and final answers

In **34 historical task-runs** with the same four-model lineup, the final
writer often retained lines from DeepSeek's draft. The metric below is the
fraction of significant final-code lines also present in each draft.

| Draft model | Mean final-line overlap | Highest-overlap runs, ties included | Mean draft duration |
|---|---:|---:|---:|
| DeepSeek V4 Pro | 0.714 | 20/34 | 9.644s |
| MiniMax M3 | 0.576 | 6/34 | 21.132s |
| Kimi 2.7 Code | 0.515 | 8/34 | 14.379s |
| Local Nemotron Lightning | 0.375 | 3/34 | 25.259s |

Nemotron supplied no code in four runs. Prompts/options varied; final code is
not independent ground truth. Overlap measures resemblance, not standalone
correctness or proof that a draft caused the final answer.

A separate five-task cloud-only code run produced **5/5 executable final
answers**. Kimi 2.7 had the highest overlap in 4/5, GLM 5.2 in 1/5; mean draft
times were **11.6/3.68s**, with mean overlaps **0.802/0.606**. Kimi's draft and
the final answer nevertheless incorrectly claimed that Python's default
`asyncio.gather` cancels remaining tasks after an error. Passing code does not
certify the explanation alongside it.

### GLM 5.2 writing—historical version

Five paired research tasks compared a GLM 5.2 writer with Qwen 3.6. The GLM
arm was faster in **4/5**, by **29–133s**, and manual review favored its headings,
rendered math, tables, and explanatory framing. These are full-system times,
one draw per task/arm, rather than isolated writing-speed measurements.

GLM dropped an unnecessary hedge about tungsten, but hedged a settled vaccine
authorization fact after upstream evidence was mislabeled. Another failure
involved structured-output schemas referencing nested definitions; expanding
those references before generation repaired the interface. Both findings show
that surrounding instructions and evidence representation affect model output.
Neither establishes GLM 5.3's quality.

### Kimi K3 and GLM 5.3: capability evidence

An external client assessment received October 6 reported six successful
isolated checks per model: completion, function selection, using a function
result, streamed text, dispatching a file write, and answering after local
execution. Single-observation durations are retained below.

| Check | Kimi K3 | GLM 5.3 |
|---|---:|---:|
| Basic completion | 1.19s | 1.77s |
| Function selection | 2.04s | 0.45s |
| Answer using function result | 1.84s | 0.61s |
| Streamed text | 2.23s | 0.75s |
| File-write dispatch | 2.11s | 0.47s |
| Answer after local execution | 1.63s | 0.44s |

Prompts and token counts differed; repeats, controlled settings, and raw event
payloads were not supplied. These timings establish neither a speed ranking
nor broad answer quality. Streamed text does not establish streamed function
arguments. Manual cross-model history replay reportedly worked, but an
unavailable-model error followed by manual retry does not test real outages
or automatic prevention of duplicate execution.

Installed metadata on October 7, Ollama 0.35.1, advertised:

| Model | Capabilities | Advertised thinking values | Default |
|---|---|---|---|
| `kimi-k3:cloud` | Text, vision, tools, thinking | `false`, `low`, `high`, `max` | `max` |
| `glm-5.3:cloud` | Text, tools, thinking | `low`, `high`, `max` | `max` |

Metadata describes available controls, not whether every client forwarded them.
Neither advertised `medium`; GLM did not advertise an off value. Repeated prose,
coding, research, and vision comparisons for these versions remain absent.

### DeepSeek V4.1 Flash 1214

On December 18 Audrey switched the reasoning lead, mixed code draft,
first Cloud draft and Research fact-checker to `deepseek-v4.1-flash:1214-cloud`.
Kimi K3.1 Pro still synthesizes Cloud answers. HY4 backs up fact-checking
because Kimi K3.1 Pro and GLM 5.4 already participate in earlier stages.
The December 16 benchmark measured direct answers. It did not exercise
the new panel lineup or the Research fallback.

On December 16, 2026, Ollama listed `deepseek-v4.1-flash:cloud` and
`:1017-cloud` under digest `567966df89fe`, with the 1214 release under
`:1214-cloud` at `9262fa88970e`. The owner confirmed pulling the new tag.
Ollama advertises tool calling, vision and thinking for 1214.
[Ollama tags](https://ollama.com/library/deepseek-v4.1-flash/tags) ·
[1214 capability listing](https://ollama.com/library/deepseek-v4.1-flash:1214-cloud)

### GLM 5.4

On December 16, 2026, the owner confirmed pulling `glm-5.4:cloud`. Ollama
listed digest `4b0e5f5d7538` and advertised vision, tool calling and thinking.
Z.ai documents `low`, `high` and `max` reasoning effort with thinking enabled.
Audrey assigned 5.4 the former 5.3 routing, synthesis, Research and passthrough
roles. The benchmark figures above were measured on 5.3.
[Ollama tags](https://ollama.com/library/glm-5.4/tags) ·
[Ollama capabilities](https://ollama.com/library/glm-5.4:cloud) ·
[Z.ai migration guide](https://docs.z.ai/guides/overview/migrate-to-glm-new)

### Amazon Ergo

On December 16, 2026, the owner confirmed pulling `ergo:cloud`. Ollama
listed digest `c4f89ed368a1` and advertised text input, tool calling and
thinking. The cloud performance preset compares it with DeepSeek V4.1
Flash 1214 and GLM 5.4. [Ollama tags](https://ollama.com/library/ergo/tags) ·
[Performance preset](HARNESS-COMMANDS.md#deepseek-glm-and-ergo-performance-on-tower)

### DeepSeek 1214, GLM 5.4 and Ergo benchmark

On December 16, Tower ran eight matched cases three times per model with
Ollama's provider defaults. Timing excludes the single priming call per model.
All 72 streams completed and all six executed Python checks passed per model.
Ollama supplied token counts but omitted the durations needed to compute rates.

| Model | Original automated passes | Median first visible text | Median total | p95 total |
|---|---:|---:|---:|---:|
| DeepSeek V4.1 Flash 1214 | 24/24 | 0.72s | 0.96s | 4.22s |
| GLM 5.4 | 24/24 | 1.52s | 2.11s | 6.96s |
| Ergo | 23/24 | 2.39s | 2.46s | 5.11s |

The scorer flagged Ergo's second `ground-fact-absent` answer because its
absence pattern missed “isn’t provided.” The saved reply correctly explained
that the supplied medians could not establish p99. The matcher was corrected
and the saved reply passed on recheck. The original 71/72 receipt is retained.

GLM's photosynthesis rewrites explained the concepts in plainer language. One
of its synthesis replies claimed the different measurement setups explained
the latency gap, although the supplied notes only established that the setups
differed. Ergo consistently treated the difference as a question for a
controlled comparison. This run measures short text tasks with provider and
network latency included. [Comparison](results/2026-12-16-090851-cloud-refresh-performance-onbox-compare.md) ·
[Saved answers](results/2026-12-16-090851-cloud-refresh-performance-onbox-answers.md)

### Models without sufficient retained measurements

Retained standalone measurements are still limited for Nemotron 3 Super/Ultra,
MedGemma, Llava 34B, Granite 3.2 Vision, and CLIP
image retrieval.
Qwen 3.5 397B's September 29 request returned HTTP 410 with reported retirement
on September 25—dated availability evidence, not an answer-quality result.

## 5. Images, summaries, audio, and retrieval

### Qwen3-VL 32B: prompt and budget effects

In one six-frame video-description workload, replacing a screenshot-inventory
prompt with a video-specific prompt plus speech hints changed total time
**291.1→135.7s**, generation time **254.5→98.6s**, and tokens **9,486→3,685**.
Descriptions better covered visible company/title text. Both instructions and
input hints changed, so this is one combined intervention, not an isolated
prompt experiment or general vision benchmark.

Historical probes found that `think:false` and `/no_think` did not materially
reduce hidden thinking: **93–101% of baseline**. Three of six prompt variants
produced no visible answer at 2,048 tokens; the historical budget was increased
to 4,096. Static-scene and cluttered-desk examples used roughly 850 versus
5,700 reasoning characters. Control behavior may differ with newer runtimes.

Separate document-plus-image application checks successfully used both inputs.
A remote PDF/image answer exhausted a 4,096-token limit; its 8,192-token retry
completed with **1,670 output tokens** and the expected document text/logo.
Those receipts identified the application endpoint rather than a concrete
vision model, so they are system/budget evidence, not direct Qwen3-VL scores.

### Short video summaries

One synthetic transcript plus visual-description block, **not an uploaded
video**, was summarized in two or three sentences under a 240-token cap.
Qwen 3.8 and Ornith 1.5 35B produced complete natural summaries; Muse stopped
mid-sentence. DeepSeek V4 Pro and Kimi 2.6 also completed three-sentence outputs.
No model timing was recorded. This supports a narrow summary-format choice,
not general video understanding or a reason to reject Muse for longer writing.

### Whisper transcription

One CPU run using **Whisper small, int8, two cores** processed **565 seconds of
audio in 74 seconds**, about **7.6× faster than real time**. No word-error-rate
or reference-transcript accuracy benchmark was retained. Successful ingestion
and transcription do not establish accuracy.

### CPU embeddings on Tower, December 21

One isolated [CPU trial](../scripts/ops/check-cpu-embeddings-onbox.sh) on
the Threadripper 7970X verified both pinned models. They stayed resident
together with zero reported VRAM. The container had a CPU quota of 12 and
a 10 GiB memory limit. Times include model identity and vector checks.

| Model | Cold | Warm | Two simultaneous queries | Query with 16 short passages | Margin within 8s |
|---|---:|---:|---:|---:|---:|
| Qwen3 Embedding 4B (`df5bd2e3c74c`) | 3.33s | 0.42s | 0.71s / 0.50s | 6.58s | 1.42s |
| Nomic Embed Text (`0a109f422b47`) | 0.51s | 0.20s | 0.30s / 0.31s | 1.10s | 6.90s |

After the live trial started, `ollama ps` showed both pinned models at
100% CPU with 24-hour keep-alives. Qwen reported 3.5 GB and a 4,096-token
context. Nomic reported 389 MB and a 2,048-token context. These sizes
describe the loaded models, excluding other container overhead.

The Qwen batch came closest to the search deadline. During the live
trial, related search fell back to exact matches. CPU Ollama logged an
HTTP 400 on `/api/embed` after 7.9s. That line alone cannot identify the
model, the reason for rejection or a client timeout. Full-length passage
latency and the effect on matched Private turns remain unverified.

### Nomic text embeddings

Embeddings represent text numerically to retrieve passages with similar meaning.
One idle probe of `nomic-embed-text:latest` observed **4.18s cold / 0.059s warm**;
the recorded model size was 137M parameters and 323 MB.

In one geology collection, five results for one geology query scored
**0.570–0.590** cosine similarity; results for one unrelated vaccine query scored
**0.487–0.519**. A **0.53 cutoff** separated those examples, but is not universal
across collections or queries.

Another query found its passage through a ten-word paraphrase at **0.796**,
while a six-word verbatim phrase returned no result. The correct passage scored
**0.460**, only slightly above an unrelated passage's **0.431**. Combining
literal-word search with meaning-based search was proposed in response. Those
older observations did not retain a comparative benchmark; the October 15
comparison below supplies one. The small score gap does not establish a
reliable cutoff across queries.

### EmbeddingGemma 2: stronger retrieval in a small test

The October 15 comparison used **32 synthetic English passages, 24 answerable
questions and four separate no-answer diagnostics**, repeated ten times.
These are 28 unique questions, not 280 independent examples. All rankings
were identical across repetitions; all **855 embedding requests** succeeded.

Three formats separated model quality from input formatting: raw Nomic,
Nomic with `search_document:` / `search_query:` prefixes, and Gemma with
`title: none | text:` / `task: search result | query:` prefixes. Actual titles
were omitted for every arm. Meaning-based search used exact cosine ranking;
hybrid search combined it with keyword ranking through reciprocal rank fusion.
No stored vector index or rejection threshold was involved.

| Measurement | EmbeddingGemma 2 | Nomic prefixed | Nomic raw |
|---|---:|---:|---:|
| Correct first result, meaning-based | **24/24** | 21/24 | 21/24 |
| Correct first result, hybrid | **24/24** | 23/24 | 23/24 |
| Correct result within first three | 24/24 | 24/24 | 24/24 |
| Warm query median / p95 | **9.3 / 11.7 ms** | 31.3 / 33.6 ms | 31.5 / 34.2 ms |
| Observed cold query | 3.95 s | 6.71 s | 2.19 s |
| GPU memory while resident | 503 MB | 336 MB | 336 MB |
| Corpus embedding throughput | 69.7 passages/s | 6.5 passages/s* | 100.3 passages/s |

Both Nomic formats misplaced three meaning-based results: starter readiness
versus oven instructions, the adopted Q2 policy versus an earlier Q1 policy,
and a trial **without docking** versus one **with docking**. Hybrid search
corrected the first two. Gemma ranked all three correctly, although its
docking distinction had only a **0.0012 cosine margin**. Both models got all
six code-retrieval questions right. Prefixes gave Nomic no ranking-accuracy improvement
on these cases.

Gemma's warm queries were about **3.4× faster**, with about **168 MB more GPU
memory**. This does not establish faster ingestion. *Prefixed Nomic's first
eight-passage batch took 4.76 seconds and dominated its aggregate; later batches
were much faster.* Only four batches were measured per arm. Cold samples
include loading after unload, without clearing filesystem caches; concurrent
large-model workloads were not tested.

**Unsupported results still need explicit handling.** For an absent 2023
edition, Gemma's nearest hit was the wrong 2025 edition at **0.8364** cosine.
Some correct positive hits scored lower, down to **0.7892**. These diagnostics
measured nearest matches, not rejection accuracy. Existing Nomic cutoffs cannot
be copied to Gemma; source-year filters and reading the actual evidence remain
necessary.

The tested Gemma package was **1.3 GB, Q8_0**, parent tag `740m-q8_0`, digest
`f4981a15b998`; Nomic was **274 MB, F16**, digest `0a109f422b47`.
All actual outputs were finite, approximately unit-length **768-dimensional
vectors**. Gemma's installed metadata instead listed 512 dimensions and a
271M parameter count; use the measured API output when planning an index. No long
context, image, audio or personal-memory retrieval was evaluated.
[Ollama's package page](https://ollama.com/library/embeddinggemma-2) and
[Google's model card](https://ai.google.dev/gemma/docs/embeddinggemma/model_card_2?hl=en)
describe the model family and retrieval formatting.

**Initial screening recommendation:** validate Gemma on held-out real documents
and calibrate rejection rules before replacing an existing embedder. The completed
follow-up below narrows this recommendation. Its query speed gives
no reason to seek a smaller variant for latency yet. Adoption requires fresh
embeddings in separate indexes: equal dimensions do not make vectors from
different models compatible. The complete comparison, including model digests,
fixture checksum and per-question rankings, is in the
[saved results](results/2026-10-15-083742-embedding-retrieval-results.json).

### Real-document follow-up: Gemma 2 and Qwen3 Embedding

A larger October 15 comparison used **336 passages from four official IRS
publications**, with 60 answerable and 20 unsupported questions. Two whole
publications supplied calibration examples; two different publications supplied
the 30 answerable test questions below. Invented memory/conversation records
and the earlier general/code fixture brought each model's workload to **416
passages and 156 unique queries**, repeated twice. Repetitions check consistency;
they do not double the independent evidence.

All six formats completed. Nomic ran with raw text and its recommended
query/document prefixes; Gemma used its own prefixes; Qwen used an instruction
on queries and raw document text. Meaning-based ranking used exact cosine
similarity; hybrid ranking combined it with keyword search using the same
reciprocal rank fusion for every model. No production index or private records
were touched.

Source review corrected **33 missing alternative answer passages across 27
questions**. Every model was scored against the same repaired labels, without
changing source text, questions or saved rankings. A coding assistant checked
these alternatives after the first run. This is retrospective annotation, not
an independent expert assessment or validation of tax-return accuracy.

| Model | Correct first, dense | Dense hit within three | Correct first, hybrid | Hybrid hit within three |
|---|---:|---:|---:|---:|
| Nomic raw | 12/30 | 22/30 | 16/30 | 27/30 |
| Nomic prefixed | 22/30 | 26/30 | 22/30 | 27/30 |
| Gemma 2 | 22/30 | 28/30 | 23/30 | 27/30 |
| Qwen3 Embedding 0.6B | 25/30 | 29/30 | 23/30 | 29/30 |
| Qwen3 Embedding 4B | 25/30 | 30/30 | 25/30 | 29/30 |
| Qwen3 Embedding 8B | 25/30 | 30/30 | 25/30 | 29/30 |

**Reference retrieval favors Qwen 4B.** Against correctly prefixed Nomic, it
improved three hybrid first results without losing any previously correct first
result, and recovered two more questions within three results. Qwen 8B matched
these totals with greater runtime and storage costs; that does not establish
equal quality on other documents. Gemma's larger advantage in the earlier
synthetic screening narrowed here: one extra hybrid first result, with the
same top-three total as prefixed Nomic.

**Other workloads do not justify replacing every embedder.** On 16 invented
memory/history test questions, dense first-result counts were **14** for raw
Nomic, **14** for Gemma, and **16 / 15 / 16** for Qwen 0.6B / 4B / 8B.
The general/code fixture gave Gemma **24/24** dense first results, versus Nomic
**21/24** and Qwen **21 / 22 / 22**. These small fixtures do not establish
private-memory accuracy or a universal winner.

| Model | Warm query median | Cold query median | Embed 416 passages | Resident GPU memory | Vector width |
|---|---:|---:|---:|---:|---:|
| Nomic raw | 33.1 ms | 2.19 s | 3.8 s | 0.34 GB | 768 |
| Nomic prefixed | 33.5 ms | 2.20 s | 3.9 s | 0.34 GB | 768 |
| Gemma 2 | 9.2 ms | 3.82 s | 10.4 s | 0.50 GB | 768 |
| Qwen 0.6B | 10.8 ms | 3.98 s | 12.6 s | 5.80 GB | 1,024 |
| Qwen 4B | 17.9 ms | 5.72 s | 29.6 s | 8.78 GB | 2,560 |
| Qwen 8B | 26.2 ms | 8.02 s | 43.3 s | 11.01 GB | 4,096 |

Cold medians use three verified unload/load samples. Every Qwen 4B/8B cold
sample exceeded four seconds; Qwen 0.6B's first sample took 14.89 seconds.
All models completed the larger 64-passage, approximately 1,000-token batch
checks without truncation. Larger vectors increase index storage independently
of model residency.

GPU figures include the loaded runtime: **2,048 context for Nomic, 32,768 for
the others**. They are not package sizes or minimum memory requirements; smaller
Qwen contexts were not measured. Nomic's continuation used the same fixtures,
model digests and Ollama version as the candidate run, but ran separately.
Concurrent answering-model load and sustained service capacity were not tested.

**No model passed the strict unsupported-query gate.** Calibration required
retaining at least 90% of answerable questions while rejecting every unsupported
question; none met that target. With thresholds selected only on calibration
data, the reference test retained **27/30** positives for prefixed Nomic and
Gemma, and **29/30** for each Qwen. Related material was admitted for **6/10,
6/10, 5/10, 2/10 and 2/10** unsupported questions, respectively. These are
retrieved passages, not observed fabricated answers. A related passage may omit
the requested year, amount or exception; filters and reading the cited evidence
remain necessary. Completed measurement is not a passed promotion gate.

**Recommendation:** Qwen 4B is the strongest document-retrieval choice in these
tests. Qwen 8B's extra cost bought no improvement on the headline counts; Gemma
remains attractive for fast warm queries but did not establish a broad quality
upgrade. Personal recall needs separate evidence: the invented memory fixture
retained only 6/8 positives at the calibrated cutoff, and the real-history
follow-up below favors Nomic. Qwen also indexes more slowly and uses more GPU
memory. Rebuild an index when changing its model or input format; equal vector
dimensions do not make embedding spaces interchangeable.

**Personal-retrieval follow-up, October 16:** two real stored records were
missed despite correct ownership: a short saved fact scored **0.516** against a
**0.60** cutoff, and a previous arithmetic exchange scored **0.403–0.433** against
**0.62**. The small synthetic calibration did not adequately cover deployed
personal recall. Separate word-matching and ranking defects also caused misses;
repairing those passed exact lookup, a new topic and an absent-topic check, but
an arithmetic paraphrase still failed.

A [matched follow-up](results/2026-10-16-history-embedding-comparison.json)
embedded the same **48 visible conversation chunks** with each model, entirely
in RAM. It labeled the original exchange rather than later questions about it.
Three actual failed search queries and one literal control produced these ranks
for that original exchange (lower is better):

| Query | Nomic raw | Nomic prefixed | Qwen 4B |
|---|---:|---:|---:|
| Paraphrase 1 | 2 | 2 | 4 |
| Paraphrase 2 | 1 | 1 | 4 |
| Paraphrase 3 | 2 | 3 | 7 |
| Literal control | 1 | 1 | 4 |

**Nomic ranked this exchange better in all four comparisons.** Qwen's original
scores were **0.32945, 0.37908, 0.25879 and 0.43342**, all below the then-deployed
**0.62** cutoff. Lowering that cutoff alone would still miss the seventh-ranked
result at a five-result limit. Nomic kept the original within three for every
query; its raw/prefixed ranking differences do not establish a preferred format.
Cosine scores from different models are not comparable quality measures, and no
Nomic admission threshold or unrelated-query rejection was tested in this run.

This is a demonstrated ranking regression on **one positive exchange**, not four
independent facts or a broad personal-memory benchmark. It supports using
different embedders for documents and conversation history rather than assuming
a universal upgrade. It does not justify undoing Qwen's measured document gains
or changing already accepted saved-memory behavior.

### Matched document double-check, October 17

A [matched comparison](results/2026-10-17-document-embedding-comparison.json)
retested Qwen 4B against both Nomic formats in one run. It reused the four
publications and 80 questions above, comparing **336 page-based reference
chunks** with **168 upload-style chunks** of 1,000 tokens and 100-token overlap.
Upload chunks can cross pages. Calibration still used different publications
from the test set. The same 30 answerable test questions appear in each layout;
this tests layout sensitivity, not 60 independent examples or new subject areas.

Each cell gives **correct passage first / within three**, out of 30, before
threshold filtering:

| Layout and retrieval | Qwen 4B | Nomic prefixed | Nomic raw |
|---|---:|---:|---:|
| Page-based, dense | 25 / 30 | 22 / 26 | 12 / 22 |
| Page-based, hybrid | 25 / 29 | 22 / 27 | 16 / 27 |
| Upload-style, dense | 25 / 29 | 14 / 22 | 15 / 22 |
| Upload-style, hybrid | 26 / 28 | 19 / 28 | 20 / 28 |

**Keep Qwen for documents and Nomic for conversation history.** Qwen ranked
upload evidence substantially better than correctly prefixed Nomic: 15 improved
dense ranks versus two worse; nine improved hybrid ranks versus two worse.
Hybrid upload retrieval tied within three, so that gain is earlier evidence,
not higher recall at every depth. Raw Nomic also trailed on first results.

**Unsupported-detail rejection remains unresolved.** No model/layout met the
calibration target. The fallback settings prioritize retaining supported
questions; they are not validated deployment settings. On the ten unsupported
test questions per layout, these settings admitted related but insufficient
material for Qwen **2/10 page-based, 5/10 upload-style**, versus prefixed Nomic
**6/10 and 9/10**. The existing Qwen upload policy admitted **2/10**; do not
replace it with the test's fitted lower cutoff. These are retrieval errors,
not observed fabricated final answers.

All **581 embedding requests completed without errors**. Warm query medians
were **18 ms for Qwen and 33–34 ms for Nomic** under uncontrolled current
residency; no new cold-load or ingestion-speed comparison was made. Both serving
models were observed resident afterward. Ranking used exact in-memory retrieval
before per-file diversity filtering, not a deployed vector-index or answer test.
The reused labels retain their retrospective-review limits. No production
settings or indexes changed; exit 1 denotes the quality findings above.

The full [combined comparison](results/2026-10-15-embedding-documents-combined.json.gz)
and [completed Nomic baselines](results/2026-10-15-140040-embedding-documents-baselines.json.gz)
retain model identities, settings, timings and per-question rankings. The
[original candidate measurements](results/2026-10-15-132341-embedding-documents-results.json.gz)
and [annotation repair](results/2026-10-15-132341-embedding-documents-rescored.json.gz)
preserve the original evidence and correction provenance.

## Model picker scores

The picker shows **Reasoning, Writing and Coding** out of ten. Compare
unstarred scores on the same six [prompts](cases/eval_prompts_cloud_models.json),
each tried three times. Reasoning covers missing evidence, conflicting
reports and a price calculation. Writing covers one rewrite for a child.
Coding covers a tokenizer and a word counter. An asterisk marks a different
test set. The tooltip distinguishes the two shared dispatch and handoff
tasks from other tests. Only compare the paired scores with each other.
A dash means unrated. A measured zero is shown as 0.0.

[GLM 5.3 Flash](results/2026-12-17-glm-flash-picker.json) earned three
10s on the two short tasks. On the shared prompts it scored **9.2, 9.4,
8.6** in picker order. [GLM 5.4](results/2026-12-16-090851-cloud-refresh-performance-onbox-answers.md)
scored **9.4, 10.0, 9.2**. Flash added unsupported details to conflicting
reports and used jargon in one rewrite. Both passed all six original
Python checks. Two Flash tokenizers accepted tabs and newlines where only
spaces were allowed. All three 5.4 tokenizers handled that case correctly.
Both missed Unicode quotation marks in all three word counters. These are
small samples. Flash ran through Audrey's passthrough on December 17 with
provider defaults and no reported model digest. The December 16 test of
5.4 used Ollama directly. Each run covered eight prompts, including two
used only for secondary scores.

The [reviewed observations](model-scorecards.json) give each distinct prompt
equal weight. Average the fraction earned on each prompt across its repeats,
then average across prompts, multiply by ten and round to one decimal.
Each row lists the prompt IDs, sample count, points and rationale. Prompts
can share a row when they have equal repeat counts and point limits. GLM
5.3 Flash's Instructions score covers six prompts tried three times each
and two single attempts. The first six together account for six eighths of
that score. Extra challenges never affect the three standard scores.

The tooltip also shows Mathematics, Knowledge, Research, Instructions,
Agentic, Vision and Context where measured. Those tests vary by model.
Samples can overlap across categories. A 10 means full credit on the cases
scored. Laguna XS earned 10 for two basic Python tasks. Cloud and Deep
earned three 10s on two short tasks each. Those results tell us little
about larger software projects.

[Mistral 5 Nano](results/2026-12-21-142437-mistral5-nano-onbox-answers.md)
scored **10.0, 8.3, 8.8** in picker order. The asterisk reflects two attempts
on each of the six shared prompts instead of three. The [blind review](results/2026-12-21-142437-mistral5-nano-review.json)
gave full credit on conflicting evidence and flagged jargon in a rewrite.
One tokenizer accepted extra whitespace. Separate inspection of both word
counters found they missed Unicode quotation marks. Vision was untested.

The three Nemotron 3.5 cards also use two attempts on each shared prompt.
Bolt scored **8.8, 8.3, 8.3**, Lightning **8.8, 5.0, 9.2** and Super Cloud
**8.3, 8.3, 8.8** in picker order. All six word counters missed Unicode
quotation marks. Both Bolt tokenizers and one Super tokenizer accepted tabs.
The broader comparison also tested cache expiry, async error handling and
queueing. Those cases and the separate advanced Python comparison contribute
to the field report only. The picker uses the shared short coding tasks.

Muse Glimmer 1.5 uses the December 20 comparison and carries an asterisk.
The two code answers passed five checks each. The writing and reasoning
scores include the original email with invented details and the incomplete
queueing answer. Larger-budget retries are reported separately.

In the [December 6 replies](results/2026-12-06-165624-qwen4-performance-onbox-answers.md),
Qwen 4's third rewrite explains energy storage in cells with a battery
analogy. The first two leave storage implicit. Hy4 recommended controlled
reruns in all three comparisons, but its third answer called staging
the closest production baseline without any information about production.
That qualification affects Research, while the reasoning about reruns holds.

Speed is a separate median. A workflow's first visible update can be a
banner. A direct model's first text is answer text. Neither latency nor
model size contributes to quality. Workflows have their own observations.
Direct scores apply only to the named tag. Audrey suppresses scores and
speeds when saved and installed digests are both available and disagree.

The December 17 [paired tasks](cases/eval_prompts_scorecard.json) require
a decision, a message for the intended audience and a Python helper with
tests. Each dimension allows six points. Reasoning checks constraints,
justification and consistency. Writing checks accuracy, clarity and a useful
next step. Coding checks the algorithm, boundary behavior and meaningful
assertions. Mathematics checks the inputs, intermediate quantities and
result. Instructions checks the requested structure, limits and scope.
Each criterion receives zero for missing or incorrect work, one for a
partial result or two for a complete result.

The [saved replies](results/2026-12-17-model-picker-answers.json) show
why structural checks alone miss quality issues. Auto and Fast identified
the blocked group but announced two confirmations in the volunteer update.
Both included assertions that would pass with the old rounding bug.
Deep and Cloud corrected the draft and provided useful regression tests.
Both got the delivered cost right despite a failed calculator call.
Local gave sound advice on funding but announced the order as a certainty.
Research described supplier contact as underway without evidence. Video
routed the text-only prompts to Fast. These cases measure no video analysis
or live web research. Two tasks are a limited sample even with full marks.

Kimi K2.6 wrote “ten” and initially failed a check for “10”. The revised
structural check accepts both. Review confirmed the decision, the cost and
the rounding examples. Kimi K2.7 Code gave working tests but directed people
on a waiting list to reserve the extra room themselves. GLM 5.3 Flash met
the coding requirements while missing a heading and a word limit. Nemotron
3 Super supplied only one of the two requested rounding counterexamples.

The remaining accessible text models received just the dispatch task.
Both Qwen 3.8 MTP builds got the order and Python examples right. Like
Research, Q4 implied supplier follow-up was already underway. Its Writing
score rests on this one message. Their older coding results cover five
harder cases over five runs each.
LLaVA underestimated the risk of a missed deadline and its helper rounded
down. MedGemma ignored existing stock and gave contradictory totals. Its
Python helper worked and one test caught the rounding bug. Rounding 137/12
gives 11 when 12 crates are needed. Rounding 138/12 already gives 12.
These are text results on a general task. They say little about image analysis
or specialist performance. Qwen3-VL timed out on the dispatch task with
default settings at 120 seconds and again with thinking off at 150 seconds.
Its text categories remain unrated.

The [skill probes](eval_scorecard_skills.py) use synthetic data. Qwen 4,
DeepSeek 1214, GLM 5.4 and MiniMax M3.1 Flash all
[followed a retired inventory ID](results/2026-12-17-picker-skills.json)
through three simulated tool calls and reported the available stock.
Each sequence counts as one sample. No actual inventory operation ran.
They also retrieved all three codes from a 275-entry log. Context measures
recall at that length. It does not measure maximum context size. The
[vision test](results/2026-12-17-picker-vision.json) checks four color and
position answers on one grid. It excludes models that receive a separate
model's image description. Qwen3-VL and MiniMax answered all four correctly.
Review of LLaVA's labeled answers showed one correct cell. MedGemma gave
four color and cell pairs in order, with both requested colors correct and
both requested cells wrong. The checker now recognizes those two formats
and leaves ambiguous prose unrated. The retained report includes the
reviewed replies for those two cases.

## Model picker summaries

The tooltip notes describe tests of the exact tag or the model's intended
purpose. The short labels remain available to earlier clients. The picker
gets its feature labels separately from Audrey's native model catalog.
The description for [Gemma 4 31B](https://ollama.com/library/gemma4:31b-it-q4_K_M)
covers its intended use according to Ollama.

| Ollama tag | Blurb | Summary |
| --- | --- | --- |
| `autotrust-jev:9b` | Request routing | Matched Qwen 3.5 on routing decisions while using more GPU memory. |
| `clef:latest` | Scoring and classification | Accurate on yes/no decisions and rubric scores in tests, with a slow cold start. |
| `deepseek-v4.1-flash:1214-cloud` | Fast replies and Python | Fastest of three in the short-text comparison and passed all six Python checks. |
| `deepseek-v4-pro:cloud` | Document comparisons | Quick replies in cloud tests. Compared documents accurately when given the full text. |
| `embeddinggemma-2:latest` | Fast passage retrieval | Fast text retrieval with strong top-result rankings on synthetic passages. |
| `ergo:cloud` | Weighing conflicting evidence | Combined conflicting evidence without assuming a cause. Passed all six Python checks. |
| `flint-1.1:latest` | Scheduling and graph algorithms | Passed both tasks three times. Eight of 36 advanced Python answers hit the output limit. |
| `gemma4:31b-32k` | Detailed report writing | Wrote the most reports that met the test criteria, but took longer to finish. |
| `gemma4:31b-it-q4_K_M` | Reasoning and coding | Designed for reasoning and coding. Audrey tested a separate 32K variant for reports. |
| `glm-5.3:cloud` | Python programming | Passed all six Python checks and handled the tested function calls. |
| `glm-5.3-flash:cloud` | Python helpers | Passed all six original Python checks. Missed Unicode punctuation and sometimes skipped tabs and newlines. |
| `glm-5.4:cloud` | Plain-language rewrites | Used plainer language in the rewrite test and passed all six Python checks. |
| `hy4:cloud` | Complex reasoning and code | Solved the harder reasoning and code cases. Coding requests took much longer than Kimi's. |
| `kimi-k2.6:cloud` | Transcript summaries | Completed the short summary from a supplied transcript and visual description. |
| `kimi-k2.7-code:cloud` | Code drafting | Its drafts had the highest overlap with the final answer in four of five code cases. |
| `kimi-k3:cloud` | Python programming | Passed all six Python checks and handled the tested function calls. |
| `kimi-k3.1-pro:cloud` | Complex coding and synthesis | Passed 15 of 16 advanced Python attempts. Kept caveats when combining sources. |
| `laguna-s-2.1:latest` | Simple coding tasks | Passed all six easier coding cases in one run. Large memory footprint and slow outliers. |
| `laguna-xs-2.1:latest` | Questions about documents | Passed 11 of 12 document questions in both runs. Added unsupported details. |
| `llama4:latest` | General local chat | Large local model. Took longer to start on Tower and struggled with strict JSON. |
| `llava:34b` | Image descriptions | Image-description fallback in Audrey workflows. Limited standalone measurements. |
| `medgemma:27b` | Medical text and images | Local specialist for medical text and images. Limited Audrey measurements. |
| `minimax-m3.1-flash:cloud` | Quick Python answers | Fast replies in cloud tests. Passed the Python checks but missed one arithmetic step. |
| `mistral-5-nano:latest` | Reviewing conflicting evidence | Strong synthesis and short Python fixes. Loading took over a minute on several requests. |
| `muse-glimmer-1.5:latest` | Comparing evidence and reviewing code | Kept conflicting test conditions separate. Loading took over a minute on the first request. |
| `muse-glimmer:latest` | Earlier local model | Replaced by Glimmer 1.5. Strong in the August document tests, with slower replies. |
| `nemotron-3.5-bolt:latest` | Scheduling and timelines | Passed 20/36 advanced Python attempts, including every schedule, timeline and reversible circuit. |
| `nemotron-3.5-decision:latest` | Request classification | Chooses among supplied labels. Fast when warm, with 12.49 GB of GPU memory in the probe. |
| `nemotron-3.5-lightning:latest` | Short Python functions | Passed 12 short Python checks but only 3 of 16 advanced attempts. |
| `nemotron-3.5-super:cloud` | Fast cloud coding | Passed 13 of 16 advanced Python attempts. Check cancellation and replay logic. |
| `nomic-embed-text:latest` | Conversation search | Text embeddings for conversation retrieval. Ranked the relevant exchange highly in a small test. |
| `ornith-1.5:35b` | Analysis of supplied evidence | Strong on supplied evidence with thinking enabled. General answers weakened with it off. |
| `qwen3-embedding:0.6b` | Lightweight similarity search | Compact text embedding model for similarity search. |
| `qwen3-embedding:4b` | Document search | Ranked document passages ahead of Nomic in matched retrieval tests. |
| `qwen3.5:4b` | Lightweight request routing | Correct on 22 of 23 distinct prompts in December and all 23 in November. |
| `qwen3.8:16k` | Structured writing | Produced repeatable structured narratives in a quiet-host test with fixed settings. |
| `qwen3.8:27b-mtp-q4_K_M` | Faster code generation | Passed all 25 executable code checks with thinking enabled in the quantization test. |
| `qwen3.8:27b-mtp-q8_0` | Code generation | Passed 24 of 25 executable code checks with thinking enabled. The tested Q4 tag was faster. |
| `qwen3.8:32k` | Fast structured reports | Fastest of three in the structured report test. Verify claims about missing settings. |
| `qwen3.8:latest` | Local Python programming | Passed 24/36 advanced attempts, including every async repair, stream reader and stock import. |
| `qwen3.8:q8-32k` | Structured reports | Higher-precision report-writing variant. Quality was similar to Q4, with longer runtimes. |
| `qwen3-vl:32b` | Image and frame analysis | Local image and video-frame specialist. Descriptions improved with task-specific prompts. |
| `qwen4:latest` | Python and arithmetic | Matched Qwen 3.8 on eight older Python tasks and passed all four new ones in a single round. |
| `tev1:0.8b` | Fast classification | Small, fast decision model. Less accurate than Qwen 3.5 in the routing test. |

## How to use these results

Match the evidence to the intended job: test the model's tool choices for a
tool-driven application, its source fidelity for document questions, and its
executable output plus explanations for coding. Include loading time and failed
requests when estimating service performance.

Keep these limits visible:

- Passing format or keyword checks does not establish factual correctness.
- Single passes and reused prompts do not establish broad failure rates.
- A larger context, higher precision, or longer reasoning is not automatically
  better; evaluate the failure modes that matter to the workload.
- A missing reader result, rejected output, provider error, and wrong answer
  need separate counts and explanations.
- Reported API capabilities, successful calls, and configured model choices
  do not substitute for quality measurements.

## Sources and traceability

This revision includes the October 15 router and embedding comparisons,
retrospective source-label repairs, October 16 personal-retrieval diagnostics,
the October 17 matched document-layout comparison, the October 22 supplied-
source worksheet check, the November 27 cloud bake-off and router comparison,
the December 6 Qwen 4 benchmark, the December 16 cloud benchmark, the
December 17 picker evaluations and the December 20 Muse Glimmer 1.5 comparison.
The 48-chunk history
comparison covers one positive exchange and no negative-query gate; its report
contains no source conversation text or user identities. The document follow-up
retains the supplied compact JSON with model identities, fixture hashes, paired
changes and aggregate results. The December 17 evaluations used fictional
tasks and the configured Audrey compatibility API.
Findings come from saved
answers, machine-readable test results, runtime diagnostics, and attributed
client observations. Older test evidence without full controlled settings is
retained with its limitations. The following sources support the sections above;
the report can be read without opening them.

- **Local answers/code:** August 19 saved general and supplied-text on/off
  runs; August 17 code-format probe; August 25 completed quantization runs.
  Primary general runs: `2026-08-19-182113-ab-r5b-onbox-answers.md` and
  `2026-08-19-205355-ab-off-r5b-onbox-answers.md`; supplied-text runs:
  `2026-08-19-155904-gap-r5b-onbox-answers.md` and
  `2026-08-19-213413-gap-off-r5b-onbox-answers.md`.
- **Narrative comparison:** separate security-report results dated September
  30–October 1, run IDs `model-2026-09-30-200843`, `model-2026-10-01-080608`,
  and `model-2026-10-01-142858`; associated result/narrative files.
- **Conditional-rule checking:** [October 22 fixed-passage worksheets](results/2026-10-22-tax-review-fixed-passage-results.json),
  retaining all six initial/final structured outputs, reviewer decisions,
  fixture/model identities and measured costs; the
  [targeted eligibility followup](results/2026-10-22-tax-review-eligibility-followup-results.json)
  retains the subsequent partial improvement and its remaining output/test defects.
- **Classification:** [September results](results/2026-09-30-systemone-router-probe-results.json),
  [October Clef comparison](results/2026-10-03-clef-systemone-router-results.json),
  [Nimble v3 three-round comparison](results/2026-10-15-082632-nimble-v3-router-results.json),
  [Nimble v3 five-round comparison](results/2026-10-15-082843-nimble-v3-router-results.json),
  [November AutoTrust JEV comparison](results/2026-11-27-085742-autotrust-jev-router-results.json),
  [December Nemotron 3.5 Decision comparison](results/2026-12-24-070850-nemotron-3.5-decision-router-results.json),
  [broader Clef decisions](results/2026-10-03-clef-systemone-decision-results.json),
  and [historical workflow-selection study](results/2026-10-06-skill-selection-v3-prospective-full.json).
- **Hosted writing/documents:** [July writer comparison](results/2026-07-14-writer-ab-report.md),
  [September document answers](results/2026-09-28-grounded-documents-reader-fix-answers.md)
  and [results](results/2026-09-28-grounded-documents-reader-fix-results.json).
  Draft-overlap analysis used eight August 17 saved runs with a constant lineup;
  current-version protocol observations came from an external client assessment.
- **Media/retrieval:** [October 15 embedding comparison](results/2026-10-15-083742-embedding-retrieval-results.json),
  dated August runtime receipts, September synthetic summary probe, and
  October operator-supplied capability/API diagnostics.
  Some historical receipts lack retained raw output; these carry less evidence
  than the saved result files.

Some local archives and the separate narrative-study artifacts are not bundled
with this document. Essential measurements are reproduced here; their source
identifiers permit follow-up without implying that all raw data are public.
