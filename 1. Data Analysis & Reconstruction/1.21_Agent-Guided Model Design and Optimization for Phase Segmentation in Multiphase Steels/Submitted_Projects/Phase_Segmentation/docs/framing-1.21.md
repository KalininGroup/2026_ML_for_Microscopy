# Challenge 1.21: what the framing actually is

Our questions about the challenge, each with how it is really framed. Dec 16, 2026. Sources: [proposal](../topic/github/proposal.md), [dataset paper](../topic/paper/README.md), team discussion.

### Q1. Is the goal the best steel segmentation model?
**No.** It's an **experiment about AI agents**: can an agent do an ML researcher's work (search literature, design, train, analyse errors, improve), and how does it compare with a human? The core result is a table: B0 baseline, B1 human, B2 agent with one LLM, B3 agent picking the LLM per task, each scored on **martensite IoU, fraction error, human hours, GPU hours, LLM $**.
> **Aha:** the model is a by-product. The measured comparison is the result.

### Q2. So we just run an agent and look at the result?
**No. No ready-made agent does this, so we build one.** We deliver:
1. **An agentic system:** a backend with LLM API calls and the loop (propose → train → evaluate → analyse); tools (`train`, `evaluate`, a **literature research tool**); a harness (prompts, logbook memory, budget limits, B3 routing, cost logging); maybe a **UI to watch the agent work**.
2. **Results** from running it: B0–B3 table, error maps, and the logbook explaining each decision.
3. **Our documented preparation** (Q3).

### Q3. Is our manual preparation allowed?
**Yes, and we report it as setup effort** (the proposal says to record it separately). We build and test the tools, write the harness, give the agent **context on how to work** (use the tools, read error maps, one hypothesis at a time, cite only what it read), and connect the research tool. The rule: teach **how to research**, never **what the answers are**.

### Q4. If I hand-pick the papers and best practices, haven't I done the research myself?
**Yes, and that's the hidden trap: leakage.** If the context says "use Dice+CE" or "here are the 5 right papers", the agent just executes *our* research, and B2 measures us, not the agent. That's why every track gets **the same starting information**, and why **the agent searches papers itself**.
**Test:** would the same agent work on a *different* task without us redoing the research?
- **Legitimate:** how to use tools, read error maps, change one thing at a time, cite what was read, avoid overfitting validation.
- **Leakage:** a pre-chosen architecture, known fixes for DP800, our tuned hyperparameters, a curated paper list, test-set knowledge.
> **Gotcha:** "I prepare everything, the agent runs it, done" *is* circular. It only makes sense if the agent holds **general methods** and we measure what it adds **beyond** them.

### Q5. Wouldn't training a model by hand be simpler?
**For one task, yes, and that's B1.** But:
1. **DP800 is a test track.** It was chosen because the answer is known (90.3% martensite Dice in the paper), so the agent can be measured.
2. **The agent's value is reuse.** Labs have hundreds of such tasks. A general agent (no leakage) is built once and reused (about 1 h per new task instead of 2 days). A pre-loaded one has to be rebuilt every time.

For one task the agent costs more. A valid result: *"X% of B1's accuracy with Y% of the human time, plus Z h setup; break-even after N tasks."* **The agent doesn't have to win.**
> **Aha:** leakage and cost are one argument. No leakage → general → reusable → worth the setup.

### Q6. Many similar tasks, one model each?
**That's the vision, but the hackathon has only DP800.** Other tasks (EBSD, STEM, AFM) have different data and need their own tools. What's shared is the **research loop**, not the data format.
> **Aha:** the agent is general in *how it researches*. Tools are swapped per task.

### Q7. Won't it cost 100€ per prompt?
**No:** about $0.04 per proposal, $1–2 for 10 papers. The danger is a loop that **re-sends its whole growing history** every step, so cost grows with the square of the number of steps. Fixes:
- **Prompt caching:** the fixed prefix (system prompt, tools, how-to-work context) is cached and billed cheaply.
- **Context compression:** send a compact state each call (logbook table, best config, last error summary), not the transcript. Papers are read once, then only notes are passed on.
- **Compact tool output:** a few numbers and one error map. Plus a step limit, a fixed number of tries, and Haiku for routine work.
> **Aha:** GPU runs are the scarce resource, not tokens.

### Q8. What is Paper2Agent and what do we take from it?
Miao et al., *Nature* 2026 ([doi](https://doi.org/10.1038/s41586-026-11044-y)). A pipeline, built with Claude Code, that turns **a paper plus its code into a plugin for an AI assistant** (an MCP server) with **tools** (the paper's methods as functions), **resources** (paper, data) and **recipes** (step-by-step workflows). A testing agent keeps only the functions that **reproduce the paper's numbers** and locks them. Result: better than Claude on the raw repo (98.7% vs 82.7%), faster, about half the cost.
**What we take:** (1) tested, locked tools beat LLM-written code, which supports option A; (2) test our tools against known numbers first; (3) their recipes = our general how-to-work context; (4) their format: repeated runs, mean ± error, accuracy and cost reported separately; (5) they *apply* methods, we test whether an agent can *improve* them.
> **Pitch:** "Paper2Agent made methods executable; we test whether an agent can improve them."

### Q9. Free coder or config picker?
**A: config picker** (David's `agent_loop.py`): cheap, reproducible, fair against B1, doable in 1.5 days, but narrower than the proposal. **B: free coder** (like agentic-python-coder): full fit, but expensive, fragile, hard to compare. **Suggestion:** A plus a few bigger options (e.g. encoder), with the restriction stated as a limitation.

### Q10. Mapping to enterprise agents (Copilot Studio / Foundry)
Instructions = system prompt. **Knowledge ≠ curated papers** (that's leakage): the agent researches itself, and its fixed knowledge is the data description, B0 results and its logbook. Tools = `train`, `evaluate`, `search_papers`. Connected agents = main agent → CNN module. Model per agent = B3. Telemetry = a required deliverable. The new parts: slow tool calls, hours with no user in the loop, scientific evaluation.

### Q11. Where is our value?
In designing the system and the experiment. Design choices become the variables we test: literature on/off, error-map images vs numbers, B2 vs B3.

### Still open
- **Organiser:** where is the 143/20/7 subset; what happened to the damage class; is there a reference B0; how is effort measured; is a fixed search space OK?
- **Team:** A or B; budget per track; literature tool; LLMs for B3; AI help in B1; live UI or not.
