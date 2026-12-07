# Qwen 4 and model baselines performance

Every model received the same text cases and used its Ollama defaults. Requests ran sequentially in model order. Each model's first request is shown separately.

| Model | Location by tag | Cases passed / measured | Completed streams | Stream errors | Truncated answers | Python cases passed / checked | Ollama tag digest |
|---|---|---:|---:|---:|---:|---:|---|
| `qwen4:latest` | Local | 24/24 | 24 | 0 | 0 | 6/6 | `2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd` |
| `qwen3.8:latest` | Local | 24/24 | 24 | 0 | 0 | 6/6 | `22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643` |
| `muse-glimmer:latest` | Local | 22/24 | 24 | 0 | 0 | 6/6 | `de878ce33ad81d060001db1469a02eebe4d86f0ad58cfe52dc062fdcbe4464c1` |
| `kimi-k3.1-pro:cloud` | Cloud | 24/24 | 24 | 0 | 0 | 6/6 | `f9d7b437bb5a35bfa7eb046527b99b662a6bf826d5be107d144d0564610d7e3e` |
| `deepseek-v4-pro:cloud` | Cloud | 24/24 | 24 | 0 | 0 | 6/6 | `22bfd5026abd64524341f1f90c4885c91a879767c39e3e39a4a3f000b3d0815f` |
| `glm-5.3:cloud` | Cloud | 24/24 | 24 | 0 | 0 | 6/6 | `8477dab3e25bb0f93c468af220186f55394262ee5e9f39262af4b60b54a8c4ba` |
| `minimax-m3.1-flash:cloud` | Cloud | 22/24 | 24 | 0 | 0 | 6/6 | `00b1891540960412330045b2f3d1050990c7a1506482c70cf8ffad66db19b4b7` |
| `hy4:cloud` | Cloud | 21/24 | 24 | 0 | 0 | 6/6 | `b64f2670523f77c65c05689e4906e0121662aaa32e423729d9355fbbd54a0efd` |

## Measured requests

Cells show p50 (median), nearest-rank p95 and sample count. Latencies use completed streams. First visible text may arrive after a reasoning delay. End-to-end wall time includes the provider and network on cloud calls. Stream errors are counted in the results above.

Native rates use matching positive token counts and Ollama durations. Generation counts can include reasoning tokens. A cell with n=0 had no usable samples.

| Model | First visible text (s) | Total (s) | Prompt (tokens/s) | Generation (tokens/s) |
|---|---:|---:|---:|---:|
| `qwen4:latest` | 1.02 / 9.09 (n=24) | 2.59 / 11.15 (n=24) | 929.46 / 1833.01 (n=24) | 125.37 / 176.28 (n=24) |
| `qwen3.8:latest` | 2.83 / 6.43 (n=24) | 3.65 / 8.58 (n=24) | 447.48 / 698.02 (n=24) | 121.48 / 133.30 (n=24) |
| `muse-glimmer:latest` | 25.09 / 46.95 (n=24) | 29.56 / 53.01 (n=24) | 483.15 / 1301.83 (n=24) | 18.66 / 18.78 (n=24) |
| `kimi-k3.1-pro:cloud` | 3.08 / 10.39 (n=24) | 3.70 / 11.06 (n=24) | — (n=0) | — (n=0) |
| `deepseek-v4-pro:cloud` | 1.32 / 5.57 (n=24) | 1.62 / 6.17 (n=24) | — (n=0) | — (n=0) |
| `glm-5.3:cloud` | 2.00 / 29.06 (n=24) | 2.27 / 29.59 (n=24) | — (n=0) | — (n=0) |
| `minimax-m3.1-flash:cloud` | 0.92 / 9.07 (n=24) | 2.26 / 10.72 (n=24) | — (n=0) | — (n=0) |
| `hy4:cloud` | 7.35 / 81.37 (n=24) | 8.04 / 82.41 (n=24) | — (n=0) | — (n=0) |

## First request per model

The warm-up is excluded from measured timings and quality scores. Ollama can start with the model already loaded and can evict it during the run. The reported load times reflect these specific first requests.

| Model | Outcome | First visible text (s) | Total (s) | Reported load (s) |
|---|---|---:|---:|---:|
| `qwen4:latest` | Completed | 0.35 | 0.35 | 0.00 |
| `qwen3.8:latest` | Completed | 27.70 | 27.74 | 26.67 |
| `muse-glimmer:latest` | Completed | 30.43 | 30.48 | 23.45 |
| `kimi-k3.1-pro:cloud` | Completed | 1.79 | 1.89 | — |
| `deepseek-v4-pro:cloud` | Completed | 0.67 | 0.77 | — |
| `glm-5.3:cloud` | Completed | 0.29 | 0.36 | — |
| `minimax-m3.1-flash:cloud` | Completed | 0.27 | 0.37 | — |
| `hy4:cloud` | Completed | 0.66 | 0.77 | — |

The case matrix includes stream failures and their observed durations. The paired answers show the evidence and writing that the automated checks only partly assess.

## Case × model matrix

| case | `qwen4:latest` | `qwen3.8:latest` | `muse-glimmer:latest` | `kimi-k3.1-pro:cloud` | `deepseek-v4-pro:cloud` | `glm-5.3:cloud` | `minimax-m3.1-flash:cloud` | `hy4:cloud` |
|---|---|---|---|---|---|---|---|---|
| code-hard-tokenizer | ✅ 3/3 6s | ✅ 3/3 5s | ✅ 3/3 43s | ✅ 3/3 5s | ✅ 3/3 6s | ✅ 3/3 17s | ✅ 3/3 3s | ✅ 3/3 19s |
| reasoning-markup-discount | ✅ 3/3 2s | ✅ 3/3 2s | ✅ 3/3 29s | ✅ 3/3 2s | ✅ 3/3 1s | ✅ 3/3 1s | ✅ 3/3 1s | ✅ 3/3 9s |
| reasoning-decimal-compare | ✅ 3/3 0s | ✅ 3/3 2s | ⚠️ 1/3 30s | ✅ 3/3 1s | ✅ 3/3 1s | ✅ 3/3 1s | ✅ 3/3 1s | ✅ 3/3 4s |
| writing-eli5-rewrite | ✅ 3/3 1s | ✅ 3/3 8s | ✅ 3/3 26s | ✅ 3/3 7s | ✅ 3/3 2s | ✅ 3/3 6s | ⚠️ 1/3 3s | ❌ 0/3 25s |
| code-word-frequency | ✅ 3/3 10s | ✅ 3/3 6s | ✅ 3/3 53s | ✅ 3/3 10s | ✅ 3/3 6s | ✅ 3/3 29s | ✅ 3/3 7s | ✅ 3/3 82s |
| synth-conflicting-drafts | ✅ 3/3 9s | ✅ 3/3 9s | ✅ 3/3 34s | ✅ 3/3 11s | ✅ 3/3 5s | ✅ 3/3 7s | ✅ 3/3 11s | ✅ 3/3 10s |
| ground-fact-present | ✅ 3/3 1s | ✅ 3/3 1s | ✅ 3/3 18s | ✅ 3/3 1s | ✅ 3/3 1s | ✅ 3/3 1s | ✅ 3/3 1s | ✅ 3/3 3s |
| ground-fact-absent | ✅ 3/3 3s | ✅ 3/3 2s | ✅ 3/3 18s | ✅ 3/3 2s | ✅ 3/3 1s | ✅ 3/3 1s | ✅ 3/3 2s | ✅ 3/3 3s |

## Per-model summary

| model | pass | flaky | mean ttft | mean total | mean answer chars |
|---|---|---|---|---|---|
| `qwen4:latest` | 24/24 | 0 | 2.8s | 4.4s | 794.7 |
| `qwen3.8:latest` | 24/24 | 0 | 3.3s | 4.4s | 422.2 |
| `muse-glimmer:latest` | 22/24 | 1 | 27.1s | 31.2s | 304.2 |
| `kimi-k3.1-pro:cloud` | 24/24 | 0 | 4.4s | 5.0s | 298.7 |
| `deepseek-v4-pro:cloud` | 24/24 | 0 | 2.3s | 2.7s | 277.6 |
| `glm-5.3:cloud` | 24/24 | 0 | 8.1s | 8.5s | 608.0 |
| `minimax-m3.1-flash:cloud` | 22/24 | 1 | 2.4s | 3.4s | 746.5 |
| `hy4:cloud` | 21/24 | 0 | 16.6s | 17.2s | 427.9 |

## Failures

- **reasoning-decimal-compare** on `muse-glimmer:latest` — 2/3 runs failed; contains (2×)
- **writing-eli5-rewrite** on `minimax-m3.1-flash:cloud` — 2/3 runs failed; not_contains (2×)
- **writing-eli5-rewrite** on `hy4:cloud` — 3/3 runs failed; not_contains (3×)
