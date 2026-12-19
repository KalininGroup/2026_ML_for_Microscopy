# 3.9 · Audit TEM-view physics

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L731-L741) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Lovro](../../team/LOVRO.md) · P1 · medium effort · Negative

Demonstrate a reproducible physical discrepancy and quantify its impact on a measurement.

[Baseline](../../tasks/3.9/baseline) · [Solutions](../../tasks/3.9/solutions) · [Results](../../tasks/3.9/results) · [Research](../../tasks/3.9/research) · [Lovro](../../tasks/3.9/solutions/lovro) · [temview notes](../../shared/temview/BASELINE.md)

**Local evidence** · No defocus discrepancy in 12 comparisons. Global intensity cancellation reproduced separately. SrTiO3 HAADF is frozen in both global level and within-image contrast from 2 to 80 nm.

The original defocus hypothesis failed. A follow-up reproduced Lovro’s finding that doubling the whole specimen can leave normalized output unchanged. Within-image contrast survived, and equal columns differed by 8.21%, exceeding the 5% control limit. Separated on the same frames: max normalization removes the absolute scale for SrTiO3 and Si, but Si column contrast still changes with thickness (29.5 → 48.5). Au on carbon changes in both level and contrast, so the thickness claim is dropped for Au. Camera length never changes the 66–200 mrad detector, independent of normalization. Synthetic calibrated log-ratio error fell from 0.0213 to 0.0193. All 12 unstable null cases failed calibration. Stable sample position is a critical assumption. Independent local replay (synthetic diagnostic). A 1.065-fold improvement did not resolve the second panel’s failed null check. Independent synthetic check. The screen raised 15 false alarms in 48 null cases against 12 for the median. Both estimated gain intervals include zero. Independent synthetic check. The patch rule passed replay but failed earlier checks. Every method triggered on all 12 whole-cell nulls. Independent synthetic check. Soft weighting flagged four of 12 patch nulls, but all methods flagged every one of the 12 whole-cell nulls. Independent synthetic check. Soft weighting reduced patch error to 0.011622 from 0.012278 for hard weighting. Every method falsely flagged all 12 whole-cell nulls. Independent synthetic replay. Agreement reduced absolute log error from 0.02540 to 0.01875 and whole-cell false alarms from 12 to three of 12. All 43 changes versus soft weighting came from zero-contrast cases. Sensitivity to weak signals remains open. Synthetic replay. Agreement cut whole-cell false alarms from ten to five of 12 but erased 29 of 64 weak signals. Under shared gain the weak-signal loss rose from 0.02756 to 0.05439 versus soft weighting. Synthetic replay. Mixture reduced mean loss from 0.06091 to 0.04300 versus agreement but raised whole-cell false calls from four to eleven of twelve. Brightness cut error from 0.045981 to 0.044200 against mixture. The gain interval included zero. Whole-cell alarms were nine of twelve versus six for agreement.

Last review [32](../../archive/swarm/karla-reports/reviews/32.md) · negative.

## Scoring

An expert jury assesses significance, evidence and reproducibility. The defocus check measures discrepancies in Fourier sampling bins. No numeric jury score exists.

## Data and access

The offline TEM-view revision 54f8bba and organizer kit supplied synthetic images in arbitrary units. Independent physical calibration is absent.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-3-9) · [Submission checklist](../../SUBMISSION.md)

Review 32 records the defocus sweep. The second experiment lists the matched uniform and variable-thickness contrasts. Compare the equal-column control first, then inspect the position sensitivity bound in the third report. For the split table run solutions/lovro/probe4.py with the TEM-view kit.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 3.9 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Rewrite finding 1 as three claims: global scale, SrTiO3 thickness insensitivity and camera length.
2. Compare equal-thickness controls at swapped positions under a frozen protocol.
3. Quantify physical bias against an independent reference and record the extra acquisition cost.

## Delivery requirements

Prepare a jury report crediting the prior result and documenting the reference, uncertainty, controls and reproducible discrepancy.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
