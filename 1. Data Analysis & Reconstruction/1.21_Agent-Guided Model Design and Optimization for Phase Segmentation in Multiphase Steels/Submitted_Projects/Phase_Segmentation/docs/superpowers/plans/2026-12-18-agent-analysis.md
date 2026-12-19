# Analysis of the v1.2 agent runs and proposed changes: plan

> **For agentic workers:** this is an analysis plan, not a build plan. Steps use checkbox (`- [ ]`) syntax. No GPU training anywhere in it.

**Goal:** Understand why the v1.2 agent did what it did in every try, what worked and what didn't, solve the task ourselves with the agent's tools and then with everything Claude Code has, and end with a ranked list of proposed changes to the agent (harness, configuration, model profile).

**Approach:** Read all registry data first (numbers, then traces). Replay the agent's position with its real tools. Research beyond its limits. Turn every finding into a change only if it has evidence and passes the leakage check.

**Inputs:** `harness/registry/` (7 runs: hub-B0/B2/B3, colab-B0/B2-r1/B3/B2-r2; versions v1.2.0, v1.2.1), `src/mh3/agent/`, `docs/briefing/briefing.md`, the literature tool (`python -m mh3.literature`, keys via `MH3_ENV_FILE`), `scripts/bridge_sim.py`, https://github.com/mankidev/antialgorithm.

**Deliverables (on `feat/t5-t7-harness-v1-3`):**
- `docs/analysis/v1.2-analysis.md`: the analysis, with every claim citing a run, try and event or line
- `docs/analysis/proposed-changes.md`: the change list
- `docs/analysis/replay/`: my own cards, searches and notes from the replay

## Global constraints

- **No model training.** No Colab or hub runs in this plan. Results come only from existing runs.
- **Leakage:** nothing task-specific goes into the agent: no setting values, no dataset-paper content, no results of runs the agent didn't make. Everything I learn from the hidden dataset paper or from outside sources stays in the analysis docs, marked as such.
- **Team decisions stay** (menu only, 4 tries, 8 min, keep rule, 4 literature calls, same configuration for B2 and B3). Any change to them goes in a separate "outside the rules" section, labelled as a proposal.
- **Version rules from CLAUDE.md:** every proposed change carries its step: major (structure), minor (configuration), or environment.
- **Secrets:** read keys only through `MH3_ENV_FILE`. Never print them.
- **v1.3 (commit `9adde92`) is preliminary.** It was built from the logbooks alone, and this analysis can keep, change or undo each of its parts.

## Review focus (where this analysis can go wrong)

1. **Hindsight bias in the replay.** I (the main session) already know every outcome, and so does any summary of this session. So the replay has two arms (Phase 5): a **blind arm**, a fresh subagent that gets only what the agent got and never sees a result of a later try; and a **sighted arm**, me, where each card lists every place where knowing an outcome shaped the choice. Only the blind arm counts as evidence of "what a better agent would have done"; the sighted arm shows what extra knowledge would change.
2. **Noise read as an effect.** Hub B0 spread ±0.002 (2 std), Colab B0 0.012. Every claimed effect states which band it is compared against, and single-seed differences under the band are called "no measurable effect".
3. **Colab runs have no traces.** For those, the "why" comes only from the logbook (card, critique, rejected cards, analysis) and the literature files. Claims about them get a lower confidence label.
4. **The literature tool is not deterministic over time.** The OpenAlex results and the cache may differ from 17 Dec. The replay records which papers came back and compares them with the original runs' papers.
5. **Platform confounds.** L4 vs V100 changes epochs and the effect of settings like lr. No pooled effect estimate across platforms without saying so.

---

### Phase 1: One table of everything (≈10 min)

- [ ] For all 31 logbook rows, extract: run, try, change, full config, IoU_m, frac_mae_pp, Δ vs reference, inside or outside noise, decision, critic verdicts and issues, number of rejected cards, citations, literature counts, cost, wall time. Add epochs from `train_runs/<id>/train_meta.json`.
- [ ] Add per-setting effect estimates (V100 only and L4 only, separately), with the reference each one was measured against.
- **Check:** the row count is 31, and every agent try has epochs or a reason why not.
- **Output:** section 1 of `v1.2-analysis.md`.

### Phase 2: Every decision, from the traces (≈30 min)

For each of the 8 hub tries (`events.jsonl`, `trace_raw.txt`) and, at lower depth, the 16 Colab tries (logbook plus `literature/*.jsonl`), answer and cite:

- [ ] **Q1 Options:** which candidate changes did the main agent consider (skill step 2 asks for 2–3), and which did it drop, and why?
- [ ] **Q2 Origin:** where did the chosen idea come from: a paper (which passage), the analysis of the last try, the state, or the model's prior? Compare the main agent's reasoning *before* the first search with the final card.
- [ ] **Q3 Research:** the queries, the papers returned, what was read, the quotes, and what didn't get used. Was the 4-call budget the limit, or did the agent stop early?
- [ ] **Q4 Critic:** each "revise": the issue, whether it was a real method problem, and how the card changed. Did the revision help or just cost a round?
- [ ] **Q5 Analyst to next try:** did the next try follow the analyst's "next question"?
- [ ] **Q6 Model routing (B3):** which model did each role use, and where did a cheaper model visibly lose quality (e.g. B3's analyst)?
- **Check:** every hub try has all 6 answers with an event reference. Colab tries have Q1–Q5 or "not recorded".
- **Output:** section 2, one block per try, plus a "why it did what it did" summary per track.

### Phase 3: Why all runs converge (≈15 min)

Test four explanations against the data, and keep those the evidence supports:

- [ ] **H1, literature:** the same queries return the same papers. Measure the overlap of paper ids and queries across the 6 tracks, and whether the chosen ideas appear in those papers.
- [ ] **H2, skills:** "one setting per try" and the critic's attribution rule force single changes. Count the cards that considered combining, and the critic issues about several changes.
- [ ] **H3, identical start:** every track gets the same first prompt. Compare the first-try prompts and choices.
- [ ] **H4, model prior:** the idea appears in the reasoning before any search (from Q2). Compare Opus (B2) with B3's routing.
- **Output:** section 3, each hypothesis with a verdict and evidence.

### Phase 4: Failure taxonomy (≈10 min)

- [ ] Classify each failure or waste as **harness** (loop, judge, roles), **configuration** (skills, prompts, limits, models), or **environment** (noise, platform, menu, budget). Examples to place: hub B3 losing 4 tries under the threshold; lr 0.001 helping on L4 but hurting on V100; critic rounds; "expectations true or false" bookkeeping; unused literature budget.
- **Output:** section 4, a table: failure → class → evidence → which change addresses it.

### Phase 5: In the agent's shoes (≈30 min)

Same position, same tools, same budget:

- [ ] **5a, prepare the blind packets** (`docs/analysis/replay/packets/<run>-try<N>.md`), one per hub try (8 packets): the main role's exact system prompt (`versions/v1.2.1/prompts/system_main.txt`) and the exact user prompt of that try from `events.jsonl` (`prompt` event, role main, first round). Nothing else: no logbook beyond what the prompt itself contains, no results of that try or later ones, no registry paths. Check: grep each packet for the try's own result IoU and for later tries' changes; none may appear.
- [ ] **5b, blind arm (fresh subagent per track, cold start):** the subagent gets the packet of try 1, the literature tool (`python -m mh3.literature search|read ... --track CC-blind --try N`, at most 4 calls per try), and the instruction to write a hypothesis card in the agent's format. It returns the card and its literature calls. Then the main session gives it the packet of try 2, which contains only what the real agent saw after try 1. The subagent never sees `harness/`, `results/` or this plan. Its cards are saved to `docs/analysis/replay/blind/` *before* the main session compares them with the agent's.
  Note: from try 2 on, the packet holds the *real* agent's history, not the subagent's own earlier cards. Each blind card is therefore a one-step counterfactual ("given exactly what the agent saw here, what would a fresh model with the same tools choose?"), not a full alternative track. A full blind track needs training and comes after this plan.
- [ ] **5c, sighted arm (main session):** for the same 8 tries, I write my own card from the same packet and tools, with a `hindsight:` line in each card naming what I knew about the outcome and how it pulled the choice. Saved to `docs/analysis/replay/sighted/`.
- [ ] **5d, compare** for each try: the agent's card, the blind card, the sighted card. Note where blind differs from the agent (a better process with the same information, so a harness or configuration change), and where only sighted differs (needs information the agent didn't have, so a tool, state or literature change, or leakage if copied).
- [ ] **5e, the live harness:** run the v1 loop with `BridgeChatModel` as the main role and fake training (`--fake-run`, results in a scratch folder), and answer one full try as the model. The goal is to feel what the agent sees: prompt length, tool descriptions, rejected-card messages, critic text. `bridge_sim.py` drives v2; if v1 needs a 10-line adapter, it goes in the scratchpad, not the repo.
- [ ] Note every point where the tools, prompts or state made a good decision hard: missing information, confusing tool output, a budget that bit.
- **Output:** `docs/analysis/replay/` (cards, queries, notes) and section 5.

### Phase 6: The better solution, without the agent's limits (≈20 min)

- [ ] Research with everything available: Valency, web, OpenAlex, ML knowledge about time-limited training, the dataset paper (only for my own understanding, never passed to the agent).
- [ ] From the Phase 1 effect estimates and that research, write a ranked list of candidate configurations inside the menu (architecture type fixed, as agreed), with expected Δ IoU, confidence, and the reason. Mark what can be checked cheaply later on Colab.
- [ ] Then the key question: **which part of my process could the agent have done with its own information**, and what was missing (information, budget, a skill, a tool)? Each answer is a candidate change.
- **Output:** section 6: "my solution" and "process gap" lists.

### Phase 7: Ideas from antialgorithm (≈10 min)

Map its mechanisms to our agent and judge each one against the Phase 3 evidence:

- [ ] **"Name the default, then move away with a reason from this case"**: propose skill step "state the try any agent would make first; choose it only if this logbook's evidence supports it."
- [ ] **Seed from outside the model's taste** (`seed.py`): code gives each track a randomly ordered start question, or untried axes, so identical starts diverge. Trade-off: diversity vs evidence, and comparability between B2 and B3 (same seed per run pair).
- [ ] **Moves log** (`moves.py`): a within-track list of the ideas already used, including reverted ones, shown to every role (partly present in v1.3's untried-settings line).
- [ ] **"The escape becomes a default"**: watch whether v1.3's "combine settings" turns into the new reflex.
- **Output:** section 7, each mechanism: adopt / adapt / reject, with the reason.

### Phase 8: The change list (≈15 min)

- [ ] One entry per change: **what**, **where** (file), **step** (major / minor / environment), **evidence** (sections and events), **expected effect**, **cost** (tokens, time, GPU), **leakage check**, **how to test it later** (which run and which measure would show it worked).
- [ ] Rank by expected effect divided by cost. Mark which entries replace, change or confirm the parts of v1.3 (`9adde92`).
- [ ] A separate section, "outside the team rules": seeds per decision, keep rule vs noise, a literature budget per track instead of per try, and so on.
- [ ] Self-check: every change points to evidence; no change names a setting value in agent-facing text.
- **Output:** `docs/analysis/proposed-changes.md`, committed and pushed to the branch.

## Time and cost

About 2 h 40 min of work in total (Phase 5 now about 50 min). API cost: OpenAlex credits for the replay searches (blind and sighted arm: at most 8 tries × 4 calls each), plus the subagents' own tokens. 5e uses the file bridge: no model cost. GPU: none.

## Context for the session that carries this out (written before a context compaction)

- **Repo:** `c:/Users/andre/OneDrive/Personal Projects/MicroscopyHackathon/microscopy-hackathon-3`, branch `feat/t5-t7-harness-v1-3` (off `dev` after PRs #56 and #51). dev = the code that ran on the hub (v1.2.1, `3923a17`) + `src/mh3/remote.py` (training on a Colab GPU from the laptop console) + `harness/` registry + Colab notebook.
- **Already on the branch:** `9adde92` harness v1.3 (preliminary): `propose.md`, `critic.md` and `analyse.md` changes; the state shows the keep threshold, the untried settings and the epochs per try; the briefing gives B0's 263–266 epochs. Reasons in `docs/harness-v1.3.md`.
- **Python on the laptop:** `.venv/Scripts/python` (LangChain etc., no torch); run with `PYTHONPATH=src`. Tests: `tests/test_remote.py`, `tests/test_agent.py` (16 pass).
- **Keys:** `MH3_ENV_FILE=C:\Users\andre\.mh3.env` (Anthropic, OpenAlex). Load with `mh3.literature.load_env_file()`; never print them.
- **Registry facts:** hub traces only for hub-B2 and hub-B3 (`events.jsonl`, `trace_raw.txt`); Colab runs have the logbook and literature only. The hub B0 seeds were 0.8028 / 0.8027 / 0.8044 (noise band ±0.002); the Colab L4 B0 seeds 0.7949 / 0.8067 / 0.7996.
- **Known so far (from the logbooks only, Phase 1 redoes this properly):** 24/24 agent tries were single-setting; the 6 tracks used only 5 ideas (U-Net++, focal+dice, lr 0.001, scale augment, martensite weight 2); the only hub keep was B2 try 2 focal+dice 0.8128; hub B3 kept nothing (four tries at +0.002); `encoder`, `postprocess`, `lr=1e-4` were never tried; no track used 4 literature calls in a try.
- **The user's wishes:** analysis without training; put yourself in the agent's shoes with the same tools; then find a better solution with everything available; then a list of proposed changes (harness, configuration, agent as a whole). The real runs and a second check come after the user's review. Final runs later: B2 with Opus, B2 with Sonnet, B3, on Colab V100 via the laptop console (`scripts/agent_gui.py` + `MH3_REMOTE_GPU`).
- **Subagents:** the user approved the blind arm of Phase 5 with this plan (fresh subagents, cold start).

## After this plan (not part of it)

You review the change list, we decide which changes go into v1.3 (or v3), and then come the real runs on Colab and a second check.
