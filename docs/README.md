# Audrey documentation

| Area | Entry point |
| --- | --- |
| Current application and architecture | [Project README](../README.md) |
| Native app colors, components and layout | [Style guide](reference/style-guide.md) |
| Agents, unified search, Project knowledge and watches | [Implementation plan](plans/agent-workspace-plan.md) |
| Long-running agents | [Architecture and build progress](plans/long-running-agents.md) |
| Client websites and Telegram | [Editing and publishing plan](plans/telegram-website-edits.md) · [Mac mini account isolation](guides/hermes-macmini-multi-account.md) |
| Maintainer lessons | [AI/codebase course](lesson-ai/README.md) |
| Python companion course | [Python course](lesson-python/README.md) |
| Deployment and live checks | [Live smoke testing](reference/live-smoke-testing.md), [testing protocol](reference/testing-protocol.md) |
| Evaluation harness and reports | [Evals](../evals/README.md) |
| Host and service setup | [Guides](guides/), [reference](reference/) |

All four campaigns are **closed**. Campaigns 1–3 and Campaign 4 phases 01–20
closed October 27, 2026; the subsequently requested Campaign 4 identity cleanup
closed November 5. Their indexes preserve delivered contracts, verification
limits and ideas closed without implementation. They contain no active
implementation or acceptance queue.

| Campaign | Scope |
| --- | --- |
| [1](campaign-1/README.md) | Orchestrator foundations, KB, memory, authentication, scheduling and monitoring; original phase handoffs consolidated into one history. |
| [2](campaign-2/README.md) | Archive search, prompts, packaging, observability, routing and inline images; phases 1–15. |
| [3](campaign-3/README.md) | Optimization, research, fetching, retrieval and video; phases 16–43. |
| [4](campaign-4/README.md) | Native application, identity, skills, file workflows and API/operations. |

Phase numbers repeat across campaigns. Use the campaign and filename together;
Campaign 3 retains the numbers originally used in Campaign 2 before the split.
Historical phase references describe decisions, not work to resume automatically.

Agent working rules live in the local `AGENTS.md`; local current state lives in
`PROJECT_STATE.md`. Gitignored continuity archives and review records are not
additional campaign plans. Retired external UI presets and commands are not
current application setup guidance.
