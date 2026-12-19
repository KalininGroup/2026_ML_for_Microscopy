---
ai: claude-code
date: 2026-12-17
status: draft
---
# Notes for Andrei: six variants of propose.md (main, loop v2)

Not agent text. Written for `loop_v2.py` at 8d31986: one free main agent, `SKILLS_BY_ROLE["main"] = ["research", "propose", "analyse"]`, all three in the system prompt on each of up to 80 model calls. Each variant is a drop-in `propose.md`: copy it under that name into a skills folder next to `research.md` and `analyse.md`, and point `--skills-dir` at the folder. Field and tool names are the ones in `card.py` and `loop_v2.py` (`run_experiment`, `show_state`, `inspect_errors`, `finish`). Word search (the 25 banned words, dashes, `ask_researcher`, "try"/"logbook"): 0 hits.

Size, sent with every main call (tokens about words x 1.33): baseline v2 `propose.md` 398 words (~530 tokens); overthink-scientific 469 (~625); bayesian 362 (~480); premortem 315 (~420); strong-inference 297 (~395); council 281 (~375); minimal 104 (~140). Flagship cost: about +95 tokens per call over the baseline, about +7,600 input tokens per track at the 80-call cap, most of it cache reads if the system prompt is cached.

**Cheap test for all of them (no GPU):** `AgentLoopV2(track, runner=<stub runner from tests/test_agent.py>, tries=2, skills_dir=<folder>)` with the real model, 3 tracks per variant and 3 with the baseline, same B0 summary. Per card, score yes/no: `falsified_if` names a rival and a result; `expected_size` above the noise band of `metric`; one setting; critic "go" at the first submit; plus main tokens from the usage meter. A variant earns its place only if it beats the baseline on these checks at a cost you accept.

Overlap to know: every variant has one "after each result" line, because in v2 main plans again after the headline. It only says how the result changes the next plan; interpreting the numbers stays in `analyse.md`. Andrei's current `research.md` and `analyse.md` still say "try", "last analysis" and "per image" from v1.

## propose-overthink-scientific.md (27 lines)
- Optimises for: depth. Five passes (build, break, verify, cut, reader) with 2 to 4 questions each, one loop back, then the card; the most likely to catch a weak card before the critic does.
- Risk: the highest token cost per call (~625) and longer thinking per card; the reader pass repeats the critic's checks; may fill passes with ritual answers.
- Test: on the cheap test, compare thinking tokens and critic "revise" rate with the baseline. Keep it only if the revise rate drops or more cards name a rival; if the cards match the baseline's, it is ritual.

## propose-strong-inference.md (12 lines)
- Optimises for: runs that rule out at least one explanation whichever way they go, and a shrinking list of explanations across runs.
- Risk: with 4 runs and noisy scores, few changes separate explanations by more than the noise band; it may pick a separating run over a keepable gain too often (the last-run step limits this).
- Test: in each card, check that `falsified_if` names a result that would rule out the tested explanation. Count cards where it does, against the baseline.

## propose-bayesian.md (12 lines)
- Optimises for: the run with the largest expected change in belief, with free evidence (state, `inspect_errors`, passages) used first.
- Risk: the shares are invented numbers that look precise; the model may spend tokens on bookkeeping that does not change the pick.
- Test: read the thinking summaries of the cheap test. If the shares never change the chosen run compared with the baseline's choice on the same state, drop it.

## propose-premortem.md (16 lines)
- Optimises for: finding the card's weak point before the run, including "confirmed but not kept".
- Risk: low cost; may produce defensive cards with small changes, or a redraft loop that changes little.
- Test: critic "revise" rate and the share of runs with verdict `inconclusive`, against the baseline. Both should drop.

## propose-council.md (14 lines)
- Optimises for: choosing between two or three candidates from three angles (contrarian, first principles, executor) in one call, without sub-agents.
- Risk: the three voices of one model tend to agree, which makes it theatre; three short voices on every run add thinking tokens.
- Test: count how often the decision differs from the first-named favourite. If it almost never does, the voices add nothing.

## propose-minimal.md (8 lines)
- Optimises for: cost. The control: rival, a separating prediction above noise, rival in `falsified_if`, last-run rule, update after a result.
- Risk: no pre-mortem and no check on earlier refuted runs, so it may repeat a shared failed assumption.
- Test: run it in the cheap test first. If it matches the baseline on the four checks, every longer text has to prove its extra tokens against it.
