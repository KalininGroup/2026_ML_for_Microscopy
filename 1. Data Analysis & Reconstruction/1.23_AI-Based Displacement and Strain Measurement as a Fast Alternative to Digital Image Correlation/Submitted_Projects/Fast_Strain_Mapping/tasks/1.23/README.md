# 1.23 · Estimate displacement and strain faster

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L384-L399) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Paused** · [Frane](../../team/FRANE.md) · P1 · high effort · Negative

Estimate displacement and strain from loaded specimens before the next image arrives.

[Baseline](../../tasks/1.23/baseline) · [Data](../../tasks/1.23/data) · [Research](../../tasks/1.23/research) · [data-access-b notes](../../shared/data-access-b/BASELINE.md)

**Local evidence** · TIFF, optical flow took 2.32 s vs 16.47 s for correlation, with higher image error of 19.17 vs 15.00.

Smoothing improved the BMP alignment error by 0.0034 gray levels but worsened TIFF by 0.0248 and ran slower than the original flow. A reversible warp can still imply incorrect strain. Absolute displacement and strain remain unvalidated. On synthetic replay, displacement error was 0.0300 px for learned correction, 0.0265 for smoothing and 0.0204 without learning. Keep the simpler correction. Synthetic cycle consistency reduced displacement error by 0.000151 px against spatial weighting. Paired standard error was 0.000489 px. The incremental benefit remains uncertain. Independent synthetic check. Recovery lowered severe loss on the third panel but the earlier two panels still failed visible accuracy checks. Independent synthetic check. Preserving reliable tracks raised severe-case loss from 0.05786 to 0.06020 pixels. Six of eight severe cases regressed. Independent synthetic check. Affine refinement reduced loss from 0.052169 to 0.020416 pixels against recovery, winning all 24 pairs at 6.96 times the runtime. Neither method rejected any site. The generator and fit both use cubic interpolation. Independent synthetic check. Stopping early saved 27.2% of four-update runtime. Against recovery it reduced cubic error from 0.05203 to 0.02244 px but increased linear error from 0.03433 to 0.04537 px. Independent synthetic replay. Mean displacement loss fell from 0.040883 to 0.022167 pixels. Fully visible linear cases regressed from 0.018277 to 0.020444 pixels. Refinement reduced synthetic replay displacement error from 0.0473 to 0.0442 px. Prior visible linear regressions remain. Synthetic gradient checks reduced mean displacement error from 0.055469 to 0.052365 px. Strain estimates worsened on fully visible cubic scenes.

Last review [39](../../archive/swarm/karla-reports/reviews/39.md) · negative.

## Scoring

Compare time per pair and physical error with digital image correlation. Current tests use image alignment error and return distance as proxies.

## Data and access

Two reference and loaded pairs, BMP and TIFF, are documented under data-access-b/dl_dic/unz/AI_DIC. Independent displacement fields and acquisition intervals are missing.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-23) · [Submission checklist](../../SUBMISSION.md)

From data-access-b use `python3 scripts/strain23.py` with the extracted pairs for the original round-trip test. Review 39 supplies the separate timings including decoding and saving.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.23 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Check subpixel shifts and strain gradients against known synthetic deformations.
2. Compare both methods at the same grid locations and report rejected tracks.
3. Validate against independent displacement references and the actual acquisition interval.

## Delivery requirements

Package displacement and strain maps plus an accuracy and latency comparison with conventional correlation.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
