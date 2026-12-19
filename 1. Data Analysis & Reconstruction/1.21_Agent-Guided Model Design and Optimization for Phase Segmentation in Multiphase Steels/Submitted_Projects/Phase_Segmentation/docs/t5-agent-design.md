# T5: agent loop for B2 and B3

Code: [src/mh3/agent/](../src/mh3/agent/). Run: [scripts/run_agent.py](../scripts/run_agent.py). Check: [scripts/check_track.py](../scripts/check_track.py). Tests: [tests/test_agent.py](../tests/test_agent.py) (fake LLM, no GPU, no key).

## Shape

A loop driven by code wraps a few small LangChain agents, one per role. Code owns everything that must not depend on an LLM: the try budget, the menu, the literature cap, the keep rule, the verdict on the prediction, the noise band and the logbook. The LLMs only decide.

One try:

1. **main** (ReAct agent, `langchain.agents.create_agent`) reads a compact state: best config, its scores, noise band, the logbook so far, and the last analysis. It may call `ask_researcher` at most 2 times, then submits a **hypothesis card** with `submit_card`. The card holds menu changes, the hypothesis, the metric, the direction, the expected size, what would falsify it, and the evidence.
2. **Code checks the card** inside the tool: on the menu, changes something, not tried before, and the evidence passes `LiteratureSession.check_evidence` (quotes verbatim from passages that were actually read). If the card is rejected, the problems go back to the model, which fixes the card in the same run. It gets up to 3 submits.
3. **researcher** (sub-agent, called as a tool) uses Nick's `langchain_tools(lit)`. The cap of 4 literature calls per try is enforced in Nick's session, not by the LLM.
4. **critic** gets the card without its author and checks only the method. It can send the card back once.
5. **Run**: `run_experiment()`, the same runner B0 uses.
6. **Code** applies `keep_change()`, then gives the verdict: confirmed, refuted, or inconclusive when the change is inside 2× B0 std. It also computes error patterns: worst fields, and fraction error by true fraction.
7. **analyst** turns those numbers into observations, candidate causes, and the next question for the next try.
8. One logbook row is appended. It holds the card, verdict, critiques, rejected cards, citations, literature summary, per-call LLM usage (tokens, seconds, USD), model choices with reasons, the skills used, and the wall time.

How it keeps going: rejected cards come back to the model within the run, `ModelRetryMiddleware` retries failed API calls, and the loop resumes from the logbook after a crash. How it stays bounded: `ModelCallLimitMiddleware` per role, `ToolCallLimitMiddleware` per tool, the literature cap in Nick's session, and 4 tries in code.

**Skills**: each role loads its own markdown files from `src/mh3/agent/skills/` (see the README there), rereading them on every call. A missing file is skipped and logged as `skills_missing`. The four texts are first drafts waiting for the leakage review: they teach how to do research, never what works for this steel.

## B2 vs B3

Same roles, tools, skills and limits. The only difference is which model each role gets (proposal, section 05):

- **B2**: one model for every role.
- **B3**: a default model per role. After a failed call that role moves one step up the ladder (Haiku → Sonnet → Opus), and a success resets it. Every choice is logged with its reason.

## Decision log (my choices; the team can change them)

| # | Decision | Why | Change in |
|---|---|---|---|
| D1 | LangChain `create_agent` + middleware, a loop driven by code around it | Team rule "LangChain for every LLM call"; hard limits live in code | `loop.py` |
| D2 | A compact state each call, not the whole transcript | framing Q7; keeps cost flat over 4 tries | `state_text()` |
| D3 | **B2 = `claude-opus-5-5`**, effort medium for main, low elsewhere | The strongest default model; an open team question | `models.py` `B2_MODEL`, or `--b2-model` |
| D4 | **B3**: main = Opus 5.5, researcher = Sonnet 5.5, critic = Sonnet 5.5, analyst = Haiku 5.5 | Harder roles get the bigger model; the critic runs on a different model than the proposer | `models.py` `B3_DEFAULTS` |
| D5 | Critic in B2 too | Fairness: otherwise B3 differs in workflow, not only in models (Nick) | `loop.py` |
| D6 | Verdict by code, noise band = 2× B0 std | The model predicts, code judges | `card.py` `verdict()` |
| D7 | No valid card after all attempts → a failed try that still counts | Same as a crash in the team rule | `_one_try()` |
| D8 | Server-side refusal fallbacks are **off** | Not verified through `ChatAnthropic` 1.9.1; a refusal is logged as an LLM error and retried | `make_model()` |
| D9 | Limits: main 12 model calls, researcher 10, critic 3, analyst 3; 3 card submits; 2 researcher questions | Rough guesses, enough for one try | `loop.py` constants |

## Agent console (GUI) and trace

`python scripts/agent_gui.py` opens http://127.0.0.1:8765, or add `--demo` for a scripted run with no key, no GPU and no cost. In the console you pick the track and the models (one for B2, one per role for B3), start a run, and watch every step live: the reasoning summary and text token by token, tool calls with their arguments and results, the code checks, the hypothesis card, the critic, training lines (loss, epoch, time), the verdict against the noise band, tokens and cost per role, the skills loaded, and the routing choices. Every event is also written to `results/agent_traces/<track>-<time>.txt`. Mocks are in [figures/mocks/](../figures/mocks/).

How it works: `mh3/agent/trace.py` is a LangChain callback handler, passed to every `agent.invoke`, so it sees all roles and sub-agents. The loop adds its own step events. `train.py` prints one line per epoch to `train.log`, and the tracer tails it. The server uses only the standard library (`http.server` plus Server-Sent Events), so there is nothing new to install.

| # | Decision | Why |
|---|---|---|
| D10 | Standard-library server with SSE and one HTML file | Nothing to install on the hub; it works through the Jupyter proxy or an SSH tunnel |
| D11 | "Reasoning" shows the model's **reasoning summary** (`thinking.display = "summarized"`) | The API never returns the raw chain of thought on current models |
| D12 | Models stream (`streaming=True`) | Needed for live tokens; the cost stays the same |

## Open questions

- D3 and D4: which models the team wants (CLAUDE.md lists this as still open).
- Should the critic's "revise" also be able to block a run, rather than only send the card back once?
- Do the skill drafts pass Nick's leakage review?
- `scripts/agent_loop.py` (David's first loop) is replaced by this one. Delete it once this is merged?
- Cost: `UsageMeter` prices cache reads at the full input rate, so the USD figure is an upper bound.
