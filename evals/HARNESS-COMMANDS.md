# Harness command reference

Every eval/probe harness in `evals/` and `scripts/`, where it runs, the exact command, and how
to tell running-vs-stalled. Two environments:

- **Laptop** (this repo, `.venv`) — hermetic checks and normal live Audrey API
  evals over `http://192.168.1.11:8000/v1`; save reports in `evals/results/`.
- **Box** (`root@Tower`, `/mnt/user/appdata/audrey_ai_2.0`) — direct Ollama
  probes requiring Docker DNS/GPU controls, or optional long detached API evals
  with Telegram notification. Saved full reports need a laptop copy step;
  compact terminal output may instead provide all necessary findings.

---

## 1. Research eval — laptop normally; optional `eval-onbox.sh` on Tower

The laptop harness is `evals/eval_research.py`, using the PAT in
`.env.test.local` and the working LAN/WARP route. Its `--save-file` and
`--save-json` destinations belong under local `evals/results/`. The following
Tower workflow remains available for a long run that must survive disconnects.

Full `audrey_research` pipeline over a case set. SLOW: ~70–280s per case, so a
5-case run is ~10–20 min. Runs detached, Telegram-pings on completion.

Update the Tower checkout first. The existing trace-diagnostic run remains:

```bash
cd /mnt/user/appdata/audrey_ai_2.0
CASES=eval_prompts_writer_ab.json LABEL=research-trace-diag nohup bash evals/eval-onbox.sh \
  > testing-out/last-research-run.log 2>&1 &
```

For the ten-case research protocol instead:

```bash
CASES=eval_prompts_protocol.json LABEL=protocol nohup bash evals/eval-onbox.sh \
  > testing-out/last-research-run.log 2>&1 &
```

- MODEL defaults to `audrey_research`; override with `MODEL=audrey_deep` etc.
- Run from the repo root and use `bash evals/eval-onbox.sh`.
- Harness and case files are read-only runtime mounts from `evals/`; edits to
  these files need no image rebuild. Build only when image dependencies change.

**Running vs stalled:**
```bash
docker ps --filter name=audrey-eval --format '{{.Names}}\t{{.Status}}'   # Up = alive; gone = done/crashed
docker logs -f audrey-eval                                               # live per-case banners
cat testing-out/last-research-run.log                                    # launch errors (Exit 127 lives here)
```
- Normal: a case shows no new output for 1–4 min (it's grinding stages).
- Stalled: one case frozen >6–7 min (past the 360s `deep_worker` timeout), OR the
  container vanished with no answers file.
- Backend check: `docker run --rm --network ollama-net curlimages/curl:latest -s -o /dev/null -w "%{http_code}\n" http://audrey:8000/health` → want `200`.

**Output:** `testing-out/<stamp>-<LABEL>-onbox-answers.md` (+ `-results.json`).

### Timing model comparisons

Aim for **45–60 minutes** including model loads and scoring. Use previous
Tower timings to choose matched cases and repeats. Leave time for slow
answers. The estimates below assume a quiet Tower and the default models.
There is no one-hour cutoff. Use `--full` on both the preflight and launch
commands only for a requested extended run. Saved runs keep the tasks and
repeats recorded when collection began.

### Flint 1.1 local Python comparison on Tower

Run when Tower is quiet. The first command after the pull checks the three
installed tags and their local weight metadata without inference. The
benchmark starts only if that check succeeds.

```bash
cd /mnt/user/appdata/audrey_ai_2.0
git pull
evals/eval-onbox.sh --flint11-code --check && evals/eval-onbox.sh --flint11-code
```

Expect **24 planned cases** plus three warm-ups, roughly 50 minutes.
`flint-1.1:latest`, `nemotron-3.5-bolt:latest` and `qwen3.8:latest`
each get two fresh passes over regression testing, profile merging, binary
stream recovery and reversible graph constraints. Each submission faces
four hidden check groups in the offline scorer. No agent tools or feedback
are used. The original `--full` run covers all 12 challenges three times
per model for 108 submissions and can take several hours.

Telegram sends start and finish notices, the comparison and the answers.
Compare tasks solved on every attempt, partial credit, time per pass
and the blind review. A failed warm-up leaves the comparison incomplete.
Captures and reports stay under `testing-out/<stamp>-flint11-code/`.
To rescore those replies offline, use `evals/eval-onbox.sh --flint11-code
--rescore YYYY-MM-DD-HHMMSS` with the run's original timestamp.

### Qwen 4 coding comparison on Tower

Wait for the current eval's completion notice. This standalone run uses
only `qwen4:latest` and matches the first pass of the full Flint suite.

```bash
cd /mnt/user/appdata/audrey_ai_2.0
git pull
evals/eval-onbox.sh --qwen4-code --check && evals/eval-onbox.sh --qwen4-code
```

Expect 12 cases and one warm-up. Allow roughly 30–60 minutes on a quiet
Tower. Compare the full passes and 48 hidden check groups with Qwen 3.8's
first attempt on each case. Exclude the `#2` and `#3` answers from that
comparison. One pass leaves consistency unmeasured. The detached run
sends both reports to Telegram and saves them in
`testing-out/<stamp>-qwen4-code/reports/`.

### Nemotron 3.5 general comparison on Tower

Check all six installed tags without generating replies. Only the hosted
Super tag is required. The benchmark does not pull any models.

```bash
cd /mnt/user/appdata/audrey_ai_2.0
evals/eval-onbox.sh --nemotron35 --check
```

Expect **168 planned cases**. Start the detached run while Tower is quiet.

```bash
evals/eval-onbox.sh --nemotron35
```

Bolt, Lightning, Qwen 4, Qwen 3.8, Kimi K3.1 Pro Cloud and Super Cloud
each get one pass over the same 28 prompts described below.
Only public and synthetic cases go to the two cloud tags. The run makes
up to 192 model calls with warm-ups and simulated tool turns included.
Use `--full` for the original two passes and 336 cases.
If a warm-up fails, the report flags
that model and excludes it from scoring. Remaining models still run.

Telegram sends progress at start and finish, the comparison and the named
answers. Read **Blind answer review** before opening the key in the answers.
Compare the local memory snapshot, model load times and generation rates
alongside the nine skill categories. Image handling is outside this test.
Reports and raw captures stay under `testing-out/<stamp>-nemotron35/`.
To retry a single model, add `--models nemotron-3.5-super:cloud` to both
commands that start with `evals/`, substituting the affected tag.

For the harder **Python comparison**, use the same six models and launcher.

```bash
evals/eval-onbox.sh --nemotron35-code --check
evals/eval-onbox.sh --nemotron35-code
```

Expect **24 submissions** from the regression testing and asynchronous
repair tasks tried twice per model, plus six warm-ups. Use `--full`
for the original 96 submissions across eight tasks.
Only the offline scorer runs submitted code. The comparison reports full
passes, tasks solved on every attempt, and four independent check groups per
submission. The blind review covers the selected tasks. Each request starts
fresh, so these scores measure direct coding ability. To narrow a run,
append e.g. `--only batch-fetch` to both commands. The filter searches the
entire suite, including tasks outside the default sample.

To check saved Python answers with the current scorer, use the original
capture timestamp. This example keeps the December 24 timing and model
responses, including two-file replies labelled with filename comments.

```bash
evals/eval-onbox.sh --nemotron35-code --rescore 2026-12-24-195601
```

The detached scorer mounts the original `raw/responses.jsonl` directory
read-only and runs without network access. It skips model collection and
sends fresh reports to Telegram through the host launcher. A missing
capture stops the command. The original files remain in place.

### Nemotron 3.5 Decision on Tower

Run this separately while Tower is idle. The router probe unloads each
model before the cold sample, compares three passes of the same routing
cases with Audrey's current classifier, and leaves the classifier warm.
Decision uses `/v1/systemone` and belongs outside the chat benchmark.
The detached probe sends its completed log through Telegram.

```bash
cd /mnt/user/appdata/audrey_ai_2.0
scripts/probes/probe-onbox.sh systemone_router_probe.py COPY=systemone_router_cases.json CANDIDATES=nemotron-3.5-decision:latest ROUNDS=3
```

### Mistral 5 Nano general comparison on Tower

From `/mnt/user/appdata/audrey_ai_2.0`, check installed tags and local weight
metadata without generating replies. The existing eval image reads the live checkout.

```bash
evals/eval-onbox.sh --mistral5-nano --check
```

Expect `224 planned cases` across `mistral-5-nano:latest`, `qwen4:latest`,
`qwen3.8:latest` and `muse-glimmer-1.5:latest`. Start the detached run with

```bash
evals/eval-onbox.sh --mistral5-nano
```

Each model gets one warm-up and two passes over the same 28 prompts with
Ollama defaults. The 26 general prompts cover reasoning, writing, factual
accuracy, science, synthesis, grounding and coding. A 275-entry log tests
recall. A simulated inventory lookup tests tool selection and recovery from
a retired ID. Only matching calls receive canned responses. Up to 252 model
calls include the warm-ups and multi-turn lookup. The speed table measures
single requests separately. Python assertions run during offline scoring.

Telegram sends start and finish notices, the comparison and the named answers.
Use **Blind answer review** in the comparison for 12 prompts per pass before
opening the key in the answers. Automated checks cover only part of answer
quality. The reports and raw capture stay under
`testing-out/<stamp>-mistral5-nano/`. Use `--only` with a case-name substring,
`--repeat` or `--models` with comma-separated local tags to narrow a run.
Apply the same options to preflight.

### Qwen 4 performance benchmark on Tower

From `/mnt/user/appdata/audrey_ai_2.0`, check the installed Ollama tags and the
request count. This uses the existing eval image and live checkout files.

```bash
evals/eval-onbox.sh --qwen4-performance --check
```

Once preflight prints `192 planned requests`, start the detached run.

```bash
evals/eval-onbox.sh --qwen4-performance
```

The launcher prints the log path and returns the terminal. Telegram sends a start
notice and attaches the comparison and answers on completion. The run's
`testing-out/<stamp>-qwen4-performance/` directory holds the reports, per-case
JSON and raw replies. `docker logs --follow audrey-eval` shows collection progress.

The default runs the same eight saved coding, reasoning, grounding and writing
cases three times on Qwen 4, Qwen 3.8, Muse Glimmer 1.5, Kimi K3.1 Pro,
DeepSeek V4.1 Flash 1214, GLM 5.4, MiniMax M3.1 Flash and Hy4. It records one separate priming request per
model. The report shows first visible text, wall time, native token rates when
reported, and automated quality checks. Provider thinking defaults and network
latency contribute to these timings. First-request timing depends on existing
model residency.

`--repeat 1` runs 64 measured cases and eight priming calls. `--full` uses all
26 cases. Use `--models` with comma-separated installed tags to select a lineup
and `--only` with a case-name substring to isolate a prompt. Add `--check` to
the exact intended options to verify the model list and count before generation.

### DeepSeek, GLM and Ergo performance on Tower

From `/mnt/user/appdata/audrey_ai_2.0`, check the three installed tags and
the request count using the existing eval image.

```bash
evals/eval-onbox.sh --cloud-refresh-performance --check
```

Expect `deepseek-v4.1-flash:1214-cloud`, `glm-5.4:cloud`, `ergo:cloud` and
`72 planned requests`. The preflight sends no inference requests. Start the
run after the preflight succeeds.

```bash
evals/eval-onbox.sh --cloud-refresh-performance
```

The three models receive the same eight cases and three repeats with provider
defaults. Each model also gets one priming request, reported separately. The
comparison covers first visible text, total time, token throughput when Ollama
reports it, stream failures, and automated answer checks. The launcher detaches
and the watcher bot sends a start notice and attaches the comparison and answers
on completion. Raw replies and reports are saved under
`testing-out/<stamp>-cloud-refresh-performance/`. The same `--repeat`, `--full`,
`--only` and `--models` options apply.

### DeepSeek, GLM and Ergo answer quality on Tower

From `/mnt/user/appdata/audrey_ai_2.0`, verify the three installed tags and
the planned request count using the existing eval image.

```bash
evals/eval-onbox.sh --cloud-refresh-quality --check
```

Expect `deepseek-v4.1-flash:1214-cloud`, `glm-5.4:cloud`, `ergo:cloud` and
`72 planned requests`. The preflight only queries Ollama's model inventory.

```bash
evals/eval-onbox.sh --cloud-refresh-quality
```

Each model answers the same 12 prompts twice at provider defaults. Tasks cover
code, multistep reasoning, grounded answers, synthesis, writing and technical
explanation. The collection detaches, with start and completion notices in
Telegram. The first attachment, `*-onbox-review.md`, groups replies by prompt
and repeat under shuffled anonymous labels and includes grading criteria for
each task. Score the review packet before opening `*-onbox-answers.md`, which
contains the label key and the original answers. The runner also saves raw
replies and automated diagnostics under `testing-out/<stamp>-cloud-refresh-quality/`.

Use `--only` to focus on a rubric-backed prompt and `--repeat` to sample it
again. `--repeat 1` sends 36 requests for the default three-model lineup.

---

## 2. Eval compare — `eval_compare.py`  (LAPTOP or BOX)

Builds a case-by-model table from one or more eval `--save-json` result files. Fast.
```bash
.venv/bin/python evals/eval_compare.py testing-out/<a>-results.json testing-out/<b>-results.json --out compare.md
```
No live services — pure JSON crunching. Done when it exits.

---

## 3. KB score probe — `kb_score_probe.py`  (BOX)

Probes `/v1/kb/query` with labeled on/off-domain queries; reports score
distributions + the safe-floor window (for tuning `kb.min_score`). Fast: 22 queries,
each capped at 30s, healthy run <2 min.

The script isn't inside the running container, so mount the host scripts dir into a
throwaway on `ollama-net` (has httpx, resolves `audrey`):
```bash
docker run --rm --network ollama-net \
  -v /mnt/user/appdata/audrey_ai_2.0/scripts/probes:/s \
  audrey-custom-tools \
  python3 /s/kb_score_probe.py --base-url http://audrey:8000
# machine-readable:  … python3 /s/kb_score_probe.py --save-json /s/../testing-out/kb-scores.json
```
Args: `--base-url --queries --top-k --timeout --save-json`. Query set:
`scripts/probes/kb_probe_queries.json` (edit to add queries after a corpus change).

**Running vs stalled:** prints one line per query as each completes. No query blocks
>30s (per-query timeout). No new line for >30s = stalled; else just slow. If it looks
frozen, health-check `audrey:8000/health` — a down backend times out every query.

---

## 4. Sources-block probe — `sources_block_probe.py`  (LAPTOP, hermetic)

Replays research ledgers through the REAL `_render_sources_block` to catch
Sources-rendering regressions. No box, no network.
```bash
.venv/bin/python scripts/probes/sources_block_probe.py                       # built-in fixtures (want 4/4)
.venv/bin/python scripts/probes/sources_block_probe.py --ledger dump.json    # replay a captured ledger dict
.venv/bin/python scripts/probes/sources_block_probe.py --ledger dump.json --expect-sources   # exit 1 if empty
```
Instant — it's a pure function over dicts. Exit 0 / "N/N passed" = done.

---

## 5. Other probes (LAPTOP, hermetic)

- **`probe_complexity_gate.py`** — exercises the fast/deep complexity gate.
  `.venv/bin/python scripts/probes/probe_complexity_gate.py`
- **`analyze_draft_sizes.py`** — draft-size stats from saved answers.
  `.venv/bin/python scripts/analysis/analyze_draft_sizes.py <answers.md>`
- **`measure_chunk_tails.py`** — KB chunk-tail measurement over a docs tree.
  `.venv/bin/python scripts/probes/measure_chunk_tails.py docs`
- **`check-lesson-links.py` / `check-lesson-conventions.py`** — lesson cite-drift +
  convention checks. `.venv/bin/python scripts/lessons/check-lesson-links.py [file …]`
- **`run_all_evals.sh`** — batch-runs the eval suites (see the script header).

All of these run to completion in seconds and print a result; there's no
"stalled" state to worry about — if it hasn't printed and exited, it errored.

---

## The one universal stall check

Anything that hits the box's live stack (research eval, KB probe) ultimately depends
on `audrey` being up. When in doubt:
```bash
docker run --rm --network ollama-net curlimages/curl:latest \
  -s -o /dev/null -w "%{http_code}\n" http://audrey:8000/health
```
`200` → backend fine, the harness is just working. Anything else → the stack is down
and every call is timing out, which *looks* like a stall but is a backend outage.
