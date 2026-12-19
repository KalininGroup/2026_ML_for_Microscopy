# 3.12 · Screenshot-only microscope control

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L779-L793) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**In progress** · [Frane](../../team/FRANE.md) · P1 · high effort · Replayed gain

Read unfamiliar control panels and complete tasks on three virtual microscope interfaces.

[Baseline](../../tasks/3.12/baseline) · [Solutions](../../tasks/3.12/solutions) · [Results](../../tasks/3.12/results) · [Research](../../tasks/3.12/research) · [Frane](../../tasks/3.12/solutions/frane) · [mlm3-agents notes](../../shared/mlm3-agents/BASELINE.md)

**Local evidence** · Level 1 replay 0.1735 single click vs 0.1367 fixed repeat

Repeating a click undid successful valve actions. A single click matched the conditional policy on binary outcomes in eight clicks versus thirteen. Frane’s development oracle reads the page structure and cannot establish a screenshot score. In offline synthetic cases, retrying after delay reduced failure from 50.0% to 37.2%. Clicks rose from 0.75 to 1.15 and duplicate deliveries reached 5%. The replay reused the same grid, limiting independence. On 4,800 synthetic scripts the new rule avoided 118 settled failures but lost 40 verified successes versus double checking. Keep the control. Independent local replay (Synthetic west layout). On a held-out layout, panel recovery cut misses from 60% to 40% at equal action cost without wrong clicks. This test covers a subset of possible layouts. Independent synthetic check. Retrying early added 30 failures, 53 false claims and 136 clicks against delayed retry. Independent synthetic check. Matching early verification within nine ticks forces at least 650 delayed failures on these paired scripts. That exceeds the later control’s 518 total failures. A later observation changes the task. Independent synthetic check. One extra observation verified all 192 clean dropped actions versus zero at nine ticks. Both versions had 516 settled failures on the same 2,560 scripts. The extra observation changes the deadline. The nine-tick result stands. Independent synthetic check. At tick ten the policy used 55 extra actions for 55 fewer settled failures. Verified active drops fell from 388 to 357 of 960. The advantage disappeared at equal action sequences for settled failures. The nine-tick result stands. Independent synthetic replay. At the ten-tick diagnostic deadline, checking the history reduced false claims from 221 to 195 but verified 363 active drops instead of 403. Both used 2,795 actions and had 527 settled failures. In the synthetic ten-tick replay, full history cut false claims from 213 to 195 but lost 48 confirmed recoveries. With actions fixed across all three panels, preserving each required verification forces at least 598 false claims versus 584 for full history. Both synthetic ten-tick rules made 226 false claims. Preserving all required verifications on the same histories forces at least 217 with the second readout fixed, or 194 with both free. Saved histories force 612 or 664 false claims against 586.

Last review [02](../../archive/swarm/karla-reports/reviews/02.md) · local gain. Credit applies only to the replayed comparison.

## Scoring

Average task credit across TEM300, TEM200 and SEM placements by level. Parsing combines box F1 at 0.5 overlap with type and label accuracy. Only screenshots, mouse and keyboard are allowed.

## Data and access

MLM3 GUI twins use randomized layouts. Review 02 covers seed 2026 and two placements per interface. Frane’s detector reached 0.9334 mean average precision at 0.5 overlap. Main lacks its weights and a full task score.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-3-12) · [Submission checklist](../../SUBMISSION.md)

Compare the seven Level 1 rows in review 02 on identical GUI placements. The harness uses python3 -m mlm3.gui_agent agent.py with an isolated virtual desktop. The archived replay agent is absent from main.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 3.12 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Separate template source screenshots from evaluation sessions.
2. Compare control detection and labels by GUI, including TEM200.
3. Measure task passes across additional action families while preserving single-click successes.

## Delivery requirements

Package the screenshot parser, named callbacks and sequence runner. Document both levels and exclude development oracle access.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
