---
status: backlog, not started
date: 2026-12-17
---

# Backlog: our own model of what an agent configuration is made of

**Status:** an idea for after the hackathon. Nothing here is implemented, and it changes nothing in the current code or the dashboard.

## Why this matters

Our longer goal is an agentic system for physics experiments and research. Platforms like Microsoft Foundry and Copilot Studio describe an agent as a fixed set of parts on top of their own harness: model, instructions (system prompt), tools (API or MCP), knowledge and connectors, memory, orchestration, guardrails. You build an agent by filling in those slots.

Our challenge 1.21 harness (agent loop v1, `src/mh3/agent/loop.py`) has those parts, plus some that only exist because the agent runs **experiments**. Those extra parts are where our results are decided, so they need names and versions like the standard parts have.

The goal of this item: write down our own model of a harness configuration, so that a version, a comparison or a new experiment can be described part by part.

## The standard parts (Foundry and Copilot Studio also have them)

| Part | In our code |
|---|---|
| Model | `models.py`: B2 uses one model for every role, B3 picks a model per role, with an escalation ladder |
| Instructions (system prompt) | the briefing plus the role's skills, joined in `loop._agent` |
| Skills | `src/mh3/agent/skills/*.md`, chosen per role by `SKILLS_BY_ROLE` |
| Tools | `submit_card`, `ask_researcher`, `search_papers`, `read_paper`, `submit_review`, `submit_analysis` |
| Knowledge and connectors | OpenAlex and the paper corpus, through `src/mh3/literature` |
| Orchestration | loop v1 (a fixed pipeline) or loop v2 (one free agent) |
| Guardrails | tries, card attempts, model-call limits, the literature budget, the time limit, the heat guard (v2) |

## Parts that only an experiment harness has

1. **Briefing (task context).** It's different from the system prompt. The prompt says how to behave; the briefing says what this experiment is. Swap the briefing and the same harness can work on another physics problem.
2. **Hypothesis card (the output contract).** The schema in `card.py`. It works as a pre-registration: the agent states its prediction, metric, expected size and falsification condition before the result exists.
3. **Action space.** The settings menu (`SEARCH_SPACE` in `config.py`): the knobs on the instrument that the agent may turn. Everything else is fixed (`FIXED`).
4. **Executor (the instrument).** Training for 480 s on the GPU (`runner.py`). It's code, not an LLM tool, and the agent cannot change how it runs.
5. **Judge (the decision rule).** `keep_change`, the noise band and the B0 reference. It's deterministic, so no LLM grades its own result. This is the scientific method written as code.
6. **Logbook (the lab notebook).** An append-only record of every card, prediction, result, verdict and analysis.
   - It's different from memory: memory is what the agent reads back to help itself, while the logbook is the audit record of the science.
   - In our harness it does both jobs, because `state_text` feeds the logbook back to the agent.
7. **Evidence layer.** Citations with verbatim quotes, for and against, checked by code, with an outcome scored after each try. It makes "why did you try this?" answerable and testable.
8. **Roles with visibility boundaries.** A role is a full agent definition: model, prompt, skills, a subset of tools, and what it is allowed to see.
   - The critic sees the card but not its author. The researcher sees only the question. The analyst sees only the numbers that code computed.
   - That's separation of duties, like peer review.
   - Only the delegation call (`ask_researcher`) is MCP-like. The role itself is more than an MCP server.
9. **Sealed data (an integrity boundary).** What the agent must never see, such as the 7 test images. It's not a tool; it's a deliberate absence of tools.
10. **Observability.** The tracer and the console. They don't change behaviour, so a change to them is not a new version.

## Open questions for later

- Should the judge, the card schema and the action space trigger a new version on their own? Today the dashboard files the judge and card schema under "loop", and the action space hasn't changed yet.
- Is memory a separate part from the logbook once the agent runs many experiments, or does the logbook stay the only memory?
- Which of these parts could be exposed as plug-in slots, the way Foundry exposes tools and knowledge, so that a new experiment means filling slots instead of writing a new loop?
- How do the parts map to a different instrument, for example a microscope simulator (DTMicroscope) as the executor and its settings as the action space?

## Where the data is

`harness/registry/` holds every agent configuration that ran and everything its runs left behind (configs, full prompts, skills, logbooks, traces). `harness/index.html` shows them. Both are the starting point for this work.
