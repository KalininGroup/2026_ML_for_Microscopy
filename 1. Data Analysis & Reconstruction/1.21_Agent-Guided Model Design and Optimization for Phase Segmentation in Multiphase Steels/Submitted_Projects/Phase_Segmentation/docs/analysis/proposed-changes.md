# Proposed changes to the agent (from the v1.2 analysis, 18 Dec)

> Corrected 18 Dec (harness v3 plan, H3): the final change list below replaces the proposals as the decision; in the proposals, "8 of 9" is now 9 of 15, "25 of 29" is now 20 of 29, and "no ablations exist" now names Training Tricks and DeCost 2019.

## Final change list (harness v3.0.0, agreed 18 Dec)

From "Decisions" in `docs/superpowers/plans/2026-12-18-harness-v3.md`, with the task of that plan that implements each one.

| decision | change | task |
|---|---|---|
| A0 | merge the T7 skills (PR #46) and check their wiring | Task 3 |
| A1 | loop v2, one session, context clearing | Tasks 4, 5 |
| A2 | researcher, analyst, critic as sub-agent tools | Task 5 (critic pick: Task 10) |
| A3 | on-demand skills pushed by code | Task 3 (manifest, triggers), Task 5 (text in the run result) |
| B1 | B0 reference and band from the run's own platform | Task 2 |
| B2 | same conditions as v1.2 (V100, seed 0, 4 tries, 8 min) | Task 2; comparison run in Task 15 step 6 |
| B3 | B2 and B3 get identical changes | every task (Global Constraints, R9); `test_phase_same_for_b2_and_b3` in Task 6 |
| C1 | epochs, training curve, expected epochs before a try | Task 7 |
| C2 | error maps as images and per-field image facts for the analyst | Task 8 |
| C3 | menu facts in the briefing | Task 11 |
| C4 | past predictions next to results | Task 9 |
| C5 | exact keep rule in every prompt | Task 9 |
| D1 | research phase before try 1 (12 calls) | Task 6 |
| D2 | research skill: method vs error questions, broad first, read strong non-steel papers, ask the broad question, read tables | Task 11 |
| D3 | literature notes, no repeated searches | Task 4 |
| D4 | research questions from errors | Tasks 5, 11 |
| D5 | literature tool fixes | Task 13 |
| E1 | 2–3 cards per try, one runs | Task 10 |
| E2 | several changes per try, generic interaction check | Task 9 (critic check: Task 10) |
| E3 | card predicts martensite IoU, below threshold goes back | Task 9 |
| E4 | analyst reports errors, not settings | Task 5 |
| E5 | code checks citation bookkeeping | Task 9 |
| E6 | log ideas outside the menu | Tasks 4, 9 |
| F1 | dynamic LLM choice in B3 by the main agent | Task 12 |
| G1–G2 | tests, simulated run, packet replay | Task 15 steps 1–3 (tests in every task) |
| G3 | cost per step | Task 14 |
| G4 | registry: version record v3.0.0 | Task 14 |
| H1 | notebook token guard | Task 1 |
| H3 | doc corrections | Task 15 step 4 |

## The proposals (18 Dec, before the decision)

Proposals only: what was decided is the list above. Evidence refers to sections of [v1.2-analysis.md](v1.2-analysis.md). Ranked by expected effect divided by cost. "v1.3" = the preliminary commit `9adde92`; each entry says whether it **confirms**, **changes** or **adds to** it.

Leakage rule for every entry: agent-facing text names no setting value as good or bad and carries no result the agent didn't produce itself.

## Inside the team rules

### 1. Show epochs per try and B0's epochs (confirms v1.3)
- **Where:** `loop.py` `state_text` (epochs column), `briefing.md` (B0 263–266 epochs on V100), `skills/propose.md` step 8. **Step:** minor (state text, briefing, skill).
- **Evidence:** §1 (U-Net++ 148/83 epochs, crop 256 485), §2 (crop 256 a candidate in 3 hub tries, never chosen for lack of a step count), §5 (5 of 8 blind cards name it).
- **Effect:** the agent can price heavy settings and test "undertrained". **Cost:** ~100 tokens per prompt. **Leakage:** its own runs only.
- **Test:** in a v1.3 run, do cards that change arch, encoder or crop cite the epoch count?

### 2. Allow several changes when each has a reason; critic stops vetoing on attribution alone (confirms v1.3)
- **Where:** `skills/propose.md` step 3, `skills/critic.md`. **Step:** minor.
- **Evidence:** §2 hub-B3 t4 (refused combination → a try the agent itself predicted to fail), §3 H2 (20/20 single changes), §4 (four +0.002 effects that could never stack).
- **Effect:** small real effects can stack within 4 tries. **Cost:** none. **Risk:** combinations hit interactions (focal × lr, §1); attribution drops. Keep the critic's additivity and threshold checks, which were sound.
- **Test:** share of multi-setting tries, and their keep rate, in v1.3 runs.

### 3. A try predicted below the keep threshold is sent back (confirms v1.3)
- **Where:** `skills/critic.md`, keep threshold in `state_text`. **Step:** minor.
- **Evidence:** hub-B2 t4 (+0.004 predicted), hub-B3 t4 fallback, B3 t3 blind note ("any single-setting try has a low chance of being kept").
- **Test:** no v1.3 card predicts less than +0.005 on IoU.

### 4. The card always predicts the keep metric (new)
- **What:** keep `metric` for the mechanism, but add `expected_iou_gain` (or require metric = iou_martensite), so the verdict and the keep rule judge the same thing.
- **Where:** `card.py` `HypothesisCard`, `skills/propose.md`. **Step:** major if the judge reads the new field, minor if it is only a skill rule. Proposal: skill rule first (minor).
- **Evidence:** hub-B3 t2 ("confirmed", reverted), hub-B3 t4 (recall "confirmed", reverted), hub-B2 t2; 3 of 8 blind cards flag the mismatch.
- **Effect:** fewer tries aimed at metrics that can't win. **Cost:** none.

### 5. Analyst asks about the error, not a setting (new)
- **What:** `next_question` must name the open question about the errors (where, which fields, which mechanism), not a menu setting or value. The main agent picks the setting.
- **Where:** `skills/analyse.md`, `card.py` `Analysis.next_question` description. **Step:** minor.
- **Evidence:** §3 H5 (followed in 9 of 15 transitions), 3 blind cards anchored by it; in B3 the Haiku analyst effectively chose the next try.
- **Effect:** the choosing role chooses; B3's routing stops handing the decision to its cheapest model. **Risk:** the main agent's prior then dominates even more, so pair with 6 and 7.
- **Test:** does the next try's setting appear in the previous next_question? Target: under half.

### 6. Describe each menu option in one line (new)
- **What:** what `flips+brightness` jitters and by how much, the scale range, focal's alpha/gamma, what `closing` does, the relative speed of archs and encoders measured on B0's platform. Facts about the environment, no recommendation.
- **Where:** `docs/briefing/briefing.md`. **Step:** minor (briefing).
- **Evidence:** 4 of 8 blind cards. **Cost:** ~300 tokens per prompt. **Leakage:** none if it states facts, not effects.

### 7. Code-chosen opening for the first try (new, antialgorithm `seed.py`)
- **What:** the first prompt names one untried axis to consider first, picked by code from the run seed. Same seed for the B2/B3 pair of a run.
- **Where:** `loop.py` (first-try prompt). **Step:** major (a new input to the loop); a minor variant is a fixed skill line "consider the least-explored axis first".
- **Evidence:** §3 H3 (identical first prompts, identical first tries), §5 (blind reproduces the agent 5/8).
- **Effect:** runs stop sharing one opening. **Cost:** none. **Risk:** a weak opening costs one of 4 tries.

### 8. Code checks citation bookkeeping, the critic checks method (new)
- **Where:** `skills/critic.md` (drop rule 4's citation-matching), `card.py` check (passage ids in own_reasoning must match evidence). **Step:** minor + patch.
- **Evidence:** hub-B2 t2 revise on P32. **Effect:** saves a critic round (~$0.05, ~20 s). Small.

### 9. Noise band from the same platform's B0 (new)
- **Where:** the judge's noise input (`noise_band()`): read the band from the B0 rows of the run's own platform. **Step:** environment fix in the judge's input; a patch if the code path is unchanged.
- **Evidence:** §1: Colab verdicts used 0.001975 against an L4 B0 range of 0.012. Needed now: the 18 Dec A100 B0 gives a new band.

### 10. Researcher: skip a search that repeats one already done (new, small)
- **Where:** `skills/research.md`: "if this logbook already holds a 'no evidence' answer for this question, reason from your own runs instead". **Step:** minor.
- **Evidence:** §3 H1 (20 of 29 queries contain "dual-phase steel", identical queries in hub-B2 t3 and t4; 4 papers carry most reads; ablations exist, Training Tricks W4389057038 and DeCost 2019; only one read served one: colab-B2-r2 try 2 read DeCost 2019 (W2803232390) and quoted its focal vs cross-entropy comparison (P32, P34, P35) to choose the architecture over a loss change). **Effect:** saves ~$0.10 and ~40 s per try; no loss of information.

### Not proposed
- A bigger literature budget: apart from one read (DeCost 2019 in colab-B2-r2 try 2), the passages read contain no ablations of these settings (§3 H1, §6). More calls buy the same 4 papers.
- Telling the agent to avoid focal+dice with lr 0.001: leakage (§5).

## Research changes (added after review: §8 of the analysis)

### R1. Two kinds of research question (new)
- **What:** the research skill separates method questions ("does focal loss beat CE under class imbalance?", searched in the ML literature without domain words) from error and physics questions ("what limits accuracy at ferrite–martensite boundaries in SEM?", searched in the domain literature). Never a setting name plus the domain phrase in one query.
- **Where:** `skills/research.md` steps 1–2. **Step:** minor.
- **Evidence:** §8a (method-first and error-first queries find relevant work in one call; 20 of 29 agent queries contain "dual-phase steel" and returned neither Training Tricks nor DeCost 2019; the one ablation read, DeCost 2019 in colab-B2-r2 try 2, came from a query without that phrase).
- **Test:** share of queries without the domain phrase; number of distinct papers read per run (v1.2: 15 over 5 runs).

### R2. A research phase before try 1 (new)
- **What:** before the first card, the researcher studies the topic: what limits segmentation accuracy in SEM of dual-phase steel, and what is known about each menu axis under a fixed training time. It writes a short literature brief (claims with passage ids) that every role sees for the whole track.
- **Where:** `loop.py` (a new step before try 1), `skills/research.md`. **Step:** major (new loop step and a new kind of memory).
- **Budget:** proposal 12 calls for the phase, the same for B2 and B3 (R9 stays equal across tracks). The 4 calls per try stay. Changing the literature budget is a team decision (see "outside the team rules").
- **Evidence:** §8 R-B, R-C; the challenge asks the agent to research a topic and then experiment.
- **Test:** do cards cite the brief? Are ideas in the first try different across runs?

### R3. Literature memory across tries (new)
- **What:** every paper read and every claim found go into a literature notes list in the state; the researcher sees it and must not repeat a query or reread a passage it already holds.
- **Where:** `loop.py` `state_text`, `skills/research.md`. **Step:** major (new memory), small code.
- **Evidence:** hub-B2 t3/t4 identical query; 4 papers carry most reads (§3 H1).

### R4. Research questions come from the error, not from a setting (new, pairs with change 5)
- **What:** the main agent's question to the researcher names an observed error and asks for its causes and remedies; the main agent maps remedies onto the menu itself.
- **Where:** `skills/propose.md`, `skills/research.md`. **Step:** minor.
- **Evidence:** §8 R-B (19 of 19 questions were about a setting).

### R5. Literature tool fixes (new; Nick's tool, ask him)
- **What:** (a) rank passages by the read question before serving them; (b) on HTTP 429, wait and retry semantic search once before falling back, and tell the caller it fell back; (c) review `arxiv_weight 0.5`, since the closest paper to the task is on arXiv.
- **Where:** `src/mh3/literature/` (session.py, settings.py). **Step:** minor (tool behaviour) or patch.
- **Evidence:** §8 R-D.

**Correction to "Not proposed":** "a bigger literature budget" was rejected on the grounds that more calls buy the same 4 papers. That holds only with the current questions. With R1 and R4, extra calls do find new evidence, so a research phase (R2) is proposed, with its budget left to the team.

## Outside the team rules (for the team to decide)

- **Confirmation seeds:** a kept change gets 1–2 extra seeds before it becomes the reference. On the hub the band is ±0.002, so the B3 +0.002 effects were real but unproven, and the B2 +0.0095 rests on one seed.
- **Keep threshold vs platform noise:** +0.005 is 2.5× the hub band but below one L4 seed sd. Either set the threshold from the platform's B0 band or run every track on the V100.
- **Literature budget per track, not per try:** spend it where the analysis raises a real question. R2 proposes 12 calls for a research phase before try 1, the same for B2 and B3.
- **A "rerun" try:** let the agent spend a try on a seed of the current best instead of a change (2 blind cards asked for it).
- **Bundled menu options:** `flips+brightness+scale` can't be split into scale alone; a `flips+scale` option would make the scale question testable (environment change).

## Self-check

- Every entry points to a section with run, try and event.
- No entry puts a setting value into agent-facing text as good or bad (6 states facts, 7 names an axis chosen by code, not a value).
- v1.3 entries 1–3 are confirmed by the trace analysis and the blind arm; nothing in v1.3 is undone.
