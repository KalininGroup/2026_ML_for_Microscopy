# T7: the shared briefing (draft)

[`briefing.md`](briefing.md) is **the one page every track starts from**: Daniel for B1, and the agents for B2 and B3. That is R9 ("same B0 information, evaluation rules, compute and literature access"). The agents get the file as it is, so **this README is for the team only**: never put it in an agent's context.

Status: **draft by Daniel, leakage-reviewed by Nick** (17 Dec: "the page itself is clean"; one leak through the literature tool, fixed in #35). It still needs the team decisions below, and check 7 (David's how-to-work notes), before any B1 try or agent run uses it.

## What the briefing contains, and where each fact comes from

| Section | Content | Source |
|---|---|---|
| 1 Goal | develop and improve a segmentation model; scores and effort that count | proposal (R4, R11, R12, R14, R15) |
| 2 Material and data | DP800, SEM, labels, split sizes, roles of train/val/test, class balance | proposal + our data (R3, R4); class balance counted on **train only** |
| 3 Scoring | metric definitions, error-map colours | `src/mh3/metrics.py` (T2). The boundary and region scores are the analyses R11 asks for |
| 4 Running a try | command, budget, what may change, literature access | T3 runner, T6 tool, team decisions |
| 5 B0 | config and validation results, seed noise | T4, `results/split_v2/` (R5) |
| 6 Logging | hypothesis, sources, result, decision, effort | R10, R14, R15 |

**"What each option does" (end of section 4) is generated, never edit it by hand.** After a change to `train.py`, `config.py` or `results/<platform>/speed_table.json`, run `python scripts/menu_facts.py --platform split_v2 --write`: it rewrites the text between `<!-- menu-facts:start -->` and `<!-- menu-facts:end -->`.
`tests/test_briefing.py` fails while the section is stale, and also if it ever contains a ranking or effect word ("better", "helps", "recommended", ...).

## Open team decisions (marked ⟦TEAM DECISION⟧ in the briefing)

Nick's proposals are written into the briefing, marked as proposals. Once the team agrees, replace each marker by the plain rule.

| # | Decision | Proposed |
|---|---|---|
| 1 | **What may change:** the settings menu, or free code? The proposal says the architecture "is not restricted"; a menu is a stated limitation | Nick: the menu |
| 2 | **Budget:** tries per track, minutes per try (B0 used 8 min of training) | open (earlier ideas: 6 tries; David: at least 2) |
| 3 | **Failed runs:** does a crash or a run over 15 min count as a try? | Nick: yes |
| 4 | **Keep rule** | Nick: the rule in `config.py` (+0.005 martensite IoU, fraction error at most 0.5 pp worse). Seed noise is ±0.002, so it sits above chance |
| 5 | **Literature:** 4 calls per try for every track, and B1 only through the shared tool? (R9) | Nick: yes |
| 6 | **AI use in B1:** none for design decisions? (R6 "without a research agent") | Nick: none |
| 7 | **After the last try:** 2 more seeds of the best config, then one test scoring by the team | Nick: yes |
| 8 | **B1 at all**, and how much (organiser question 3) | open |

## Leakage review checklist (Nick, 17 Dec: checks 1–6 pass; 7 waits for David)

The test from [framing-1.21.md](../framing-1.21.md), Q4: would this page work unchanged for a different segmentation task? Check every line of `briefing.md`:

- [x] No suggestion of what to try or what works: no architecture, loss, augmentation, resolution or post-processing named as promising, and no "the model struggles with X".
- [x] B0 is described only by its configuration and scores, without interpretation of its errors.
- [x] No papers, authors or methods named. The dataset paper (Matdes 2024, nnU-Net) is deliberately **not** cited: it would hand over a known solution and a target score. The Zenodo record is cited for the data only.
- [x] Nothing about the test fields: their ids, scores or statistics. The class balance is from train only.
- [x] The proposal's "example observation → design question" table is deliberately **left out**: it names concrete fixes (resolution, multi-scale features, loss and class weighting). Decide whether official challenge text counts as allowed information.
- [x] The tools say nothing more: check the `--help` of `run_experiment.py` and the literature tool's descriptions. (The `run_experiment.py` help had an example try naming focal+dice and class weights; replaced with placeholders in #12. The literature tool returned the dataset paper for plain searches; it is now hidden from every track, #35.)
- [ ] The agent's how-to-work context (David, T7a) adds methods of working only (one change at a time, cite what was read), not domain knowledge.

## What is not in the briefing, on purpose

- Our own results beyond B0: none exist yet, and B1 results must not reach the agents, nor the agents' results reach B1.
- The overlap audit details (which fields overlap): only the rule that overlapping fields share a split.
- Team-internal notes, decisions in progress, this README.
