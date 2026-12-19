# 1.6 · Align multiscale tomograms

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L98-L116) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P2 · high effort · Preliminary

Locate each high-magnification tomogram inside a shared medium-resolution volume and measure alignment quality.

[Solutions](../../tasks/1.6/solutions) · [Data](../../tasks/1.6/data) · [Research](../../tasks/1.6/research) · [registration notes](../../shared/registration/BASELINE.md) · [Shared registration](../../shared/registration/scripts/rfi_match.py)

**Local evidence** · Regional correlations on the same valid image regions support 12 frozen high-to-medium placements and the measured 28.4% of TS008. TS006 remains unresolved. The point-landmark test verified no absolute placements.

In TS006, WARP correlation favored site 03, held-back IsoNet correlation favored site 05 and native SSIM favored site 07. None of the ten candidates yielded an accepted match for any of the 25 preselected landmarks. Across all 14 scans, including calibration case TS001, the reader never confirmed three distinctive points within 8 nm. WARP and IsoNet use the same acquisition. All 64 candidate and control SSIM scores reproduced exactly. Earlier comparison: Mean native SSIM was 0.07908 for the proposals, 0.06987 for the fixed baseline and 0.09924 for competing locations. Competitors won on SSIM in 11 of 14 cases while WARP correlation favored the proposal over both controls in 13 of 14. The four difficult cases averaged 0.06090 versus 0.06108 for the baseline. TS008 had 28.4% overlap and TS006 had 35.4%. Medium-to-low refinements disagreed by 275 nm in depth. Earlier metadata-only scope, synthetic targets and start limits were internal.

[Current restart brief](../../tasks/1.6/RESTART.md) · Pre-restart review [05](../../archive/swarm/karla-reports/reviews/05.md) · blocked or inconclusive.

## Scoring

The RFI notebook transforms the lower-resolution volume before projecting three central bands. Revision 07daee43 uses 11, 10 and 11 planes despite the brief specifying three groups of ten.

## Data and access

All four organizer archives on Karla passed the publisher MD5 checks, including the low and WARP releases. The high-to-medium results and cross-reconstruction checks cover all 14 high volumes.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-6) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 1.6 --details`. [Replay files and scope](reproduction/)

**Original run notes**

In the private Karla followup-297bee64-tomogram-placement project see METHODS.md for physical conventions and replay, results.csv for the 14 scans, and FIRST_REVIEW.md for the TS006 alternatives. The multiscale-registration project retains the original bundle.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.6 /absolute/new/folder`. External inputs are separate.

## Next decision

1. The frozen placements and TS006 alternatives are available for owner review. Absolute positions remain unverified.

## Delivery requirements

Private delivery bundle includes transforms, per-volume scores, controls, review views and a replay for both scales. No external submission recorded.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
