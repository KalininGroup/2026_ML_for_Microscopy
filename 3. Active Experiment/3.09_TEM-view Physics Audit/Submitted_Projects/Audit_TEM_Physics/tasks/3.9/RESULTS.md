# 3.9 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

No defocus discrepancy in 12 comparisons. Global intensity cancellation reproduced separately. SrTiO3 HAADF is frozen in both global level and within-image contrast from 2 to 80 nm.

The original defocus hypothesis failed. A follow-up reproduced Lovro’s finding that doubling the whole specimen can leave normalized output unchanged. Within-image contrast survived, and equal columns differed by 8.21%, exceeding the 5% control limit. Separated on the same frames: max normalization removes the absolute scale for SrTiO3 and Si, but Si column contrast still changes with thickness (29.5 → 48.5). Au on carbon changes in both level and contrast, so the thickness claim is dropped for Au. Camera length never changes the 66–200 mrad detector, independent of normalization. Synthetic calibrated log-ratio error fell from 0.0213 to 0.0193. All 12 unstable null cases failed calibration. Stable sample position is a critical assumption. Independent local replay (synthetic diagnostic). A 1.065-fold improvement did not resolve the second panel’s failed null check. Independent synthetic check. The screen raised 15 false alarms in 48 null cases against 12 for the median. Both estimated gain intervals include zero. Independent synthetic check. The patch rule passed replay but failed earlier checks. Every method triggered on all 12 whole-cell nulls. Independent synthetic check. Soft weighting flagged four of 12 patch nulls, but all methods flagged every one of the 12 whole-cell nulls. Independent synthetic check. Soft weighting reduced patch error to 0.011622 from 0.012278 for hard weighting. Every method falsely flagged all 12 whole-cell nulls. Independent synthetic replay. Agreement reduced absolute log error from 0.02540 to 0.01875 and whole-cell false alarms from 12 to three of 12. All 43 changes versus soft weighting came from zero-contrast cases. Sensitivity to weak signals remains open. Synthetic replay. Agreement cut whole-cell false alarms from ten to five of 12 but erased 29 of 64 weak signals. Under shared gain the weak-signal loss rose from 0.02756 to 0.05439 versus soft weighting. Synthetic replay. Mixture reduced mean loss from 0.06091 to 0.04300 versus agreement but raised whole-cell false calls from four to eleven of twelve. Brightness cut error from 0.045981 to 0.044200 against mixture. The gain interval included zero. Whole-cell alarms were nine of twelve versus six for agreement.

Last review [32](../../archive/swarm/karla-reports/reviews/32.md) · negative.

## Sources for this handover

[Baseline](../../tasks/3.9/baseline) · [Solutions](../../tasks/3.9/solutions) · [Results](../../tasks/3.9/results) · [Research](../../tasks/3.9/research) · [Lovro](../../tasks/3.9/solutions/lovro) · [temview notes](../../shared/temview/BASELINE.md)

- [shared/temview/BASELINE.md](../../shared/temview/BASELINE.md)
- [tasks/3.9/baseline/scripts/c4_probe.py](../../tasks/3.9/baseline/scripts/c4_probe.py)
- [archive/swarm/karla-reports/reviews/32.md](../../archive/swarm/karla-reports/reviews/32.md)
- [tasks/3.9/research/experiments/3.9-r2.md](../../tasks/3.9/research/experiments/3.9-r2.md)
- [tasks/3.9/research/experiments/3.9-r3.md](../../tasks/3.9/research/experiments/3.9-r3.md)
- [tasks/3.9/solutions/lovro/probe4.py](../../tasks/3.9/solutions/lovro/probe4.py)
- [tasks/3.9/research/zou47-audit-0158.json](../../tasks/3.9/research/zou47-audit-0158.json)
- [tasks/3.9/research/zou47-audit-0235.json](../../tasks/3.9/research/zou47-audit-0235.json)
- [tasks/3.9/research/zou47-audit-0251.json](../../tasks/3.9/research/zou47-audit-0251.json)
- [tasks/3.9/research/zou47-audit-0316.json](../../tasks/3.9/research/zou47-audit-0316.json)
- [tasks/3.9/research/zou47-audit-0328.json](../../tasks/3.9/research/zou47-audit-0328.json)
- [tasks/3.9/research/zou47-audit-0357.json](../../tasks/3.9/research/zou47-audit-0357.json)
- [tasks/3.9/research/zou47-audit-0425.json](../../tasks/3.9/research/zou47-audit-0425.json)
- [tasks/3.9/research/zou47-audit-0500.json](../../tasks/3.9/research/zou47-audit-0500.json)
- [tasks/3.9/research/zou47-audit-0534.json](../../tasks/3.9/research/zou47-audit-0534.json)
- [tasks/3.9/research/zou47-audit-0629.json](../../tasks/3.9/research/zou47-audit-0629.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 32 | [Negative](../../archive/swarm/karla-reports/reviews/32.md) | [Lessons](../../archive/swarm/karla-reports/lessons/32.md) · [Transfers](../../archive/swarm/karla-reports/transfers/32.md) · [Skills](../../archive/swarm/karla-reports/skills/32.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 3 | [Experiment](../../tasks/3.9/research/experiments/3.9-r3.md) | [Ideas](../../tasks/3.9/research/ideas/3.9-r3.md) · [Methods](../../tasks/3.9/research/methods/3.9-r3.md) · [Papers](../../tasks/3.9/research/papers/3.9-r3.md) · [Plans](../../tasks/3.9/research/plans/3.9-r3.md) |
| 2 | [Experiment](../../tasks/3.9/research/experiments/3.9-r2.md) | [Ideas](../../tasks/3.9/research/ideas/3.9-r2.md) · [Methods](../../tasks/3.9/research/methods/3.9-r2.md) · [Papers](../../tasks/3.9/research/papers/3.9-r2.md) · [Plans](../../tasks/3.9/research/plans/3.9-r2.md) |
| 1 | [Experiment](../../tasks/3.9/research/experiments/3.9.md) | [Ideas](../../tasks/3.9/research/ideas/3.9.md) · [Methods](../../tasks/3.9/research/methods/3.9.md) · [Papers](../../tasks/3.9/research/papers/3.9.md) · [Plans](../../tasks/3.9/research/plans/3.9.md) |

[Recovery · 3.9-2.md](../../tasks/3.9/research/recovery/3.9-2.md)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
