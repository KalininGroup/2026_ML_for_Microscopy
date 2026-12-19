# 3.20 · Reliable holographic phase measurements

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L897-L911) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P2 · high effort · Preliminary

Estimate phase and gradients from electron holograms and decide when additional observations help.

[Solutions](../../tasks/3.20/solutions) · [Research](../../tasks/3.20/research) · [dl4em notes](../../shared/dl4em/BASELINE.md)

**Local evidence** · On 96 fresh simulator scenes the frozen rule accepted 16 correctly and zero incorrectly. Fixed averaging on the same 2,048 object and reference frames accepted 39 correctly and 57 incorrectly. The rule gave up 23 correct measurements.

With constructed stable reference bias, all 16 accepted cases failed both scalar tolerances. The first review showed identical decisions and intervals for phase errors of 0.0059 and 0.3300 rad. Experimental magnetite phase disagreement was 0.537 rad between chronological halves and 0.054 rad between odd and even frames of the same acquisition. The organizer supplied the phase tolerance and the study specified the gradient tolerances. Historical evidence: Mini and Karla replayed experimental magnetite minus stacks of 30 two-second frames. Their 15/15 split shares the same acquisition. On a synthetic panel with matched exposure and half accepted, the reference-aware policy accepted 39 wrong phase results versus 44 for noise, while a gradient comparison worsened by 53.6%. All 22 accepted invisible-bias cases failed. The internal 5% balance rule and 24-start, 90-minute allocation come from earlier experiments.

[Current restart brief](../../tasks/3.20/RESTART.md) · Pre-restart review [24](../../archive/swarm/karla-reports/reviews/24.md) · negative.

## Scoring

Compare phase and gradient errors, interval coverage and width, false accepts and accepted fraction at matched resolution. Charge both object and reference frames.

## Data and access

The public DL4EM starter supplies a simulator with known truth, a Fourier baseline and acquisition replay. The main Zenodo release lists Extracted.zip, GaAs.7z and four vacuum dose/mode archives. Optional YIG and magnetite releases include experimental DM4 files. The task-channel participant results are independent context.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-3-20) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 3.20 --details`. [Replay files and scope](reproduction/)

**Original run notes**

In the Karla holography-acquisition-review project, open run/RESULTS.md and run/Acquisition review.ipynb. Independent replay reproduced 905 simulator stopping decisions and 20 experimental split comparisons. All 18 files from the three releases passed checksum verification.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 3.20 /absolute/new/folder`. External inputs are separate.

## Next decision

1. The private notebook, first-review overlays and per-case traces are ready for owner review. The target of preserving correct accepts was missed.

## Delivery requirements

Deliver a notebook, confidence overlays, decision replays and separate known-truth and experimental evaluations.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
