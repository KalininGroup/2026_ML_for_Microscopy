# 3.22 · Browser-based virtual TEM agent

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L939-L943) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P1 · medium effort · Preliminary

Complete a virtual TEM task through visible browser controls and verify progress after each action.

[Baseline](../../tasks/3.22/baseline) · [Solutions](../../tasks/3.22/solutions) · [Research](../../tasks/3.22/research) · [sem-agents notes](../../shared/sem-agents/BASELINE.md)

**Local evidence** · On Karla CPU the frozen v4 and revised virtual TEM controllers each completed all five matched gold-scenario starts unassisted. All ten final screenshots and video endpoints confirmed −60 nm and both goals. No completion advantage was observed.

The automatic recording checker certified all five v4 sequences and four revised sequences. Direct frame review confirmed the fifth revised wrong turn at +65 nm, then recovery. Across all 14 simulator starts ten completed, three host interruptions were repeated and one developmental pilot timed out. Earlier run: One of four feedback attempts completed the full sequence. Ten simulator starts comprised four exploratory, two baseline and four feedback runs. The gold scenario had prior exposure. Both boxes stayed checked at −30 nm despite the −60 ± 20 nm focus requirement. Independent replay rejected the stale frame and verified restored focus in the screenshot and recording. Historical evidence: The M5 was used for browser probes and the mini kept recordings. Karla previously had no recording cache. Nine of ten recorded attempts passed. A patched reader passed 23/29 exposed screen tests with zero false completions on that panel. Separate synthetic stress cases still produced false successes. The offline-only rule and 16-start, 45-minute allocation belonged to the old run.

[Current restart brief](../../tasks/3.22/RESTART.md) · Pre-restart review [04](../../archive/swarm/karla-reports/reviews/04.md) · blocked or inconclusive.

## Scoring

Verify the live scenario through visible controls, the goal panel and a separate readout. Preserve setup failures and report fixture results separately.

## Data and access

The public UCF TEM twin and its normal operator controls are the input. The organizer directs participants to Chase Brown in Slack. The task-specific scenario question had no verified answer. The organizer requests a runnable agent and a short demonstration with visible goal verification.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-3-22) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 3.22 --details`. [Replay files and scope](reproduction/)

**Original run notes**

In the private Karla followup-297bee64-virtual-tem-repeatability directory use RUN.md. REPORT.md, matched.tsv, attempts.tsv and gold-demo.mp4 record the paired outcomes. FIRST_REVIEW.md documents the old panel-reading error, the revised reader and the developmental timeout.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 3.22 /absolute/new/folder`. External inputs are separate.

## Next decision

1. The matched runs, continuous demonstration and attempt ledger are ready for owner review.

## Delivery requirements

Deliver a runnable agent, recorded demonstration and trace with visible goal verification.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
