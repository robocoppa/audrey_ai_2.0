# DeepSeek 1214, GLM 5.4, and Ergo performance

Every model received the same text cases and used its Ollama defaults. Requests ran sequentially in model order. Each model's first request is shown separately.

| Model | Location by tag | Cases passed / measured | Completed streams | Stream errors | Truncated answers | Python cases passed / checked | Ollama tag digest |
|---|---|---:|---:|---:|---:|---:|---|
| `deepseek-v4.1-flash:1214-cloud` | Cloud | 24/24 | 24 | 0 | 0 | 6/6 | `d20f001d28fa82cf4bb9c227e6c5ed880146cd53f5eb0757020f50f399df7abb` |
| `glm-5.4:cloud` | Cloud | 24/24 | 24 | 0 | 0 | 6/6 | `8699a08638363e6ce6ae766555182554acf963e1c14540118aecaf0f191b04a6` |
| `ergo:cloud` | Cloud | 23/24 | 24 | 0 | 0 | 6/6 | `d0afdb7a95a48045cb5ae49ead618f6e1f6ff4fcbbd9d67e1393e1a47ac272bf` |

## Measured requests

Cells show p50 (median), nearest-rank p95 and sample count. Latencies use completed streams. First visible text may arrive after a reasoning delay. End-to-end wall time includes the provider and network on cloud calls. Stream errors are counted in the results above.

Native rates use matching positive token counts and Ollama durations. Generation counts can include reasoning tokens. A cell with n=0 had no usable samples.

| Model | First visible text (s) | Total (s) | Prompt (tokens/s) | Generation (tokens/s) |
|---|---:|---:|---:|---:|
| `deepseek-v4.1-flash:1214-cloud` | 0.72 / 3.34 (n=24) | 0.96 / 4.22 (n=24) | — (n=0) | — (n=0) |
| `glm-5.4:cloud` | 1.52 / 6.11 (n=24) | 2.11 / 6.96 (n=24) | — (n=0) | — (n=0) |
| `ergo:cloud` | 2.39 / 5.04 (n=24) | 2.46 / 5.11 (n=24) | — (n=0) | — (n=0) |

## First request per model

The warm-up is excluded from measured timings and quality scores. Ollama can start with the model already loaded and can evict it during the run. The reported load times reflect these specific first requests.

| Model | Outcome | First visible text (s) | Total (s) | Reported load (s) |
|---|---|---:|---:|---:|
| `deepseek-v4.1-flash:1214-cloud` | Completed | 0.39 | 0.48 | — |
| `glm-5.4:cloud` | Completed | 1.58 | 1.66 | — |
| `ergo:cloud` | Completed | 1.55 | 1.61 | — |

The case matrix includes stream failures and their observed durations. The paired answers show the evidence and writing that the automated checks only partly assess.

## Case × model matrix

| case | `deepseek-v4.1-flash:1214-cloud` | `glm-5.4:cloud` | `ergo:cloud` |
|---|---|---|---|
| code-hard-tokenizer | ✅ 3/3 1s | ✅ 3/3 3s | ✅ 3/3 3s |
| reasoning-markup-discount | ✅ 3/3 1s | ✅ 3/3 1s | ✅ 3/3 2s |
| reasoning-decimal-compare | ✅ 3/3 1s | ✅ 3/3 1s | ✅ 3/3 2s |
| writing-eli5-rewrite | ✅ 3/3 1s | ✅ 3/3 5s | ✅ 3/3 3s |
| code-word-frequency | ✅ 3/3 4s | ✅ 3/3 6s | ✅ 3/3 5s |
| synth-conflicting-drafts | ✅ 3/3 2s | ✅ 3/3 5s | ✅ 3/3 4s |
| ground-fact-present | ✅ 3/3 1s | ✅ 3/3 1s | ✅ 3/3 2s |
| ground-fact-absent | ✅ 3/3 1s | ✅ 3/3 2s | ⚠️ 2/3 2s |

## Per-model summary

| model | pass | flaky | mean ttft | mean total | mean answer chars |
|---|---|---|---|---|---|
| `deepseek-v4.1-flash:1214-cloud` | 24/24 | 0 | 1.2s | 1.5s | 330.0 |
| `glm-5.4:cloud` | 24/24 | 0 | 2.4s | 3.0s | 537.9 |
| `ergo:cloud` | 23/24 | 1 | 2.9s | 2.9s | 287.5 |

## Failures

- **ground-fact-absent** on `ergo:cloud` — 1/3 runs failed; disclaims (1×)
