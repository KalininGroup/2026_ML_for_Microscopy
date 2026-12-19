# 1.22 · Rank features across microscopy channels

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L368-L382) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Paused** · [Frane](../../team/FRANE.md) · P2 · high effort · Preliminary

Combine surface and chemical images to rank useful sites for a slower follow-up measurement.

[Baseline](../../tasks/1.22/baseline) · [Solutions](../../tasks/1.22/solutions) · [Data](../../tasks/1.22/data) · [Research](../../tasks/1.22/research) · [data-access-b notes](../../shared/data-access-b/BASELINE.md)

**Local evidence** · Brass only, top-40 enrichment 1.294× → 1.376×. Polymer and wire are unevaluated.

The mixture model improved the selected set but lowered rank correlation from 0.2093 to 0.1638. A 10.0585 µm landmark discrepancy remains unresolved. Metadata alone cannot validate alignment. On 12 synthetic fields, site selection regret averaged 0.000242 against 0.000518 for clipping. The candidate won only six fields against clipping. No measured rasters were available. On the synthetic bias challenge, loop correction had 3.02 times the regret of simple line subtraction. Line subtraction itself raised clean-field height error from 0.0169 to 0.1912. Independent local replay (Synthetic time-integrated site confirmations). Merging sites gained 0.517 time-averaged confirmations on clustered fields. On dispersed fields it lost 0.085 and finished 14 sites behind thinning. Retain thinning. Independent synthetic check. The switch reduced fractional regret for the best 40 sites from 0.009933 to 0.009055 with all eight clean heights preserved. This test measures ranking separately from travel scheduling. Independent synthetic check. The switch reduced ranking regret by 8.66% on replay. The mean and height checks passed on all panels, but the replay confidence interval includes zero. Independent synthetic check. Top-40 ranking regret fell from 0.002983 to 0.001793 against the original detector. Neither gap-specific uncertainty check passed. Independent synthetic check. Top-40 regret fell from 0.003369 to 0.003266 versus transverse correction. All eight clean rankings matched. Both gap confidence tests failed. Independent synthetic replay. Common slope lowered regret by 0.000579 against line. On gapped fields the 95% difference interval ran from −0.001506 to +0.000256. Retain transverse correction. Linking reordered 13 of 24 synthetic top lists without replacing any selected site or improving regret over transverse correction. The missing-slope penalty raised synthetic top-40 regret from 0.003662 to 0.004012 versus transverse. Seven fields changed one choice each, with five losses. Heights were unchanged.

Last review [16](../../archive/swarm/karla-reports/reviews/16.md) · blocked or inconclusive.

## Scoring

The brass proxy measures zinc variation in 40 selected tiles relative to all 380. The full brief also requires geometry checks against AFM and uncertainty on all three samples.

## Data and access

The measured files for brass, polymer and wire are on Fabijan’s laptop under data-access-b/dl_qd. They cover the 21 required measurements by category. The exact path list from Karla was unavailable for a line-by-line match. The Karla cache held sidecar files only, which caused the earlier stop. Independent landmarks are still missing.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-22) · [Submission checklist](../../SUBMISSION.md)

An extracted brass package under data-access-b/dl_qd/unz enables `python3 scripts/rank22.py` from data-access-b. Compare against the recorded mixture-model row in swarm/results.jsonl. Polymer and wire sit under dl_qd/unz2 and have no ranking run yet.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.22 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Resolve the 10.0585 µm brass landmark discrepancy before trusting any alignment.
2. Replay the brass ranking and extend it to polymer fine, polymer broad and the 60 µm wire pair.
3. Hold landmarks out of fitting and report uncertainty on all three samples.

## Delivery requirements

Deliver ranked sites, channel evidence, surface comparisons, uncertainty and follow-up recommendations across all samples.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
