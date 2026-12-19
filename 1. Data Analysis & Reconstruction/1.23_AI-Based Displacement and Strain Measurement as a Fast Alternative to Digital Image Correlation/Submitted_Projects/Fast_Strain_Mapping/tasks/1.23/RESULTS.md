# 1.23 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

TIFF, optical flow took 2.32 s vs 16.47 s for correlation, with higher image error of 19.17 vs 15.00.

Smoothing improved the BMP alignment error by 0.0034 gray levels but worsened TIFF by 0.0248 and ran slower than the original flow. A reversible warp can still imply incorrect strain. Absolute displacement and strain remain unvalidated. On synthetic replay, displacement error was 0.0300 px for learned correction, 0.0265 for smoothing and 0.0204 without learning. Keep the simpler correction. Synthetic cycle consistency reduced displacement error by 0.000151 px against spatial weighting. Paired standard error was 0.000489 px. The incremental benefit remains uncertain. Independent synthetic check. Recovery lowered severe loss on the third panel but the earlier two panels still failed visible accuracy checks. Independent synthetic check. Preserving reliable tracks raised severe-case loss from 0.05786 to 0.06020 pixels. Six of eight severe cases regressed. Independent synthetic check. Affine refinement reduced loss from 0.052169 to 0.020416 pixels against recovery, winning all 24 pairs at 6.96 times the runtime. Neither method rejected any site. The generator and fit both use cubic interpolation. Independent synthetic check. Stopping early saved 27.2% of four-update runtime. Against recovery it reduced cubic error from 0.05203 to 0.02244 px but increased linear error from 0.03433 to 0.04537 px. Independent synthetic replay. Mean displacement loss fell from 0.040883 to 0.022167 pixels. Fully visible linear cases regressed from 0.018277 to 0.020444 pixels. Refinement reduced synthetic replay displacement error from 0.0473 to 0.0442 px. Prior visible linear regressions remain. Synthetic gradient checks reduced mean displacement error from 0.055469 to 0.052365 px. Strain estimates worsened on fully visible cubic scenes.

Last review [39](../../archive/swarm/karla-reports/reviews/39.md) · negative.

## Sources for this handover

[Baseline](../../tasks/1.23/baseline) · [Data](../../tasks/1.23/data) · [Research](../../tasks/1.23/research) · [data-access-b notes](../../shared/data-access-b/BASELINE.md)

- [shared/data-access-b/BASELINE.md](../../shared/data-access-b/BASELINE.md)
- [tasks/1.23/baseline/scripts/strain23.py](../../tasks/1.23/baseline/scripts/strain23.py)
- [archive/swarm/karla-reports/reviews/39.md](../../archive/swarm/karla-reports/reviews/39.md)
- [tasks/1.23/research/experiments/1.23-r4.md](../../tasks/1.23/research/experiments/1.23-r4.md)
- [tasks/1.23/research/zou47-audit-0158.json](../../tasks/1.23/research/zou47-audit-0158.json)
- [tasks/1.23/research/zou47-audit-0224.json](../../tasks/1.23/research/zou47-audit-0224.json)
- [tasks/1.23/research/zou47-audit-0244.json](../../tasks/1.23/research/zou47-audit-0244.json)
- [tasks/1.23/research/zou47-audit-0304.json](../../tasks/1.23/research/zou47-audit-0304.json)
- [tasks/1.23/research/zou47-audit-0328.json](../../tasks/1.23/research/zou47-audit-0328.json)
- [tasks/1.23/research/zou47-audit-0357.json](../../tasks/1.23/research/zou47-audit-0357.json)
- [tasks/1.23/research/zou47-audit-0444.json](../../tasks/1.23/research/zou47-audit-0444.json)
- [tasks/1.23/research/zou47-audit-0517.json](../../tasks/1.23/research/zou47-audit-0517.json)
- [tasks/1.23/research/zou47-audit-0616.json](../../tasks/1.23/research/zou47-audit-0616.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 08 | [Blocked or inconclusive](../../archive/swarm/karla-reports/reviews/08.md) | [Lessons](../../archive/swarm/karla-reports/lessons/08.md) · [Transfers](../../archive/swarm/karla-reports/transfers/08.md) · [Skills](../../archive/swarm/karla-reports/skills/08.md) |
| 39 | [Negative](../../archive/swarm/karla-reports/reviews/39.md) | [Lessons](../../archive/swarm/karla-reports/lessons/39.md) · [Transfers](../../archive/swarm/karla-reports/transfers/39.md) · [Skills](../../archive/swarm/karla-reports/skills/39.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 4 | [Experiment](../../tasks/1.23/research/experiments/1.23-r4.md) | [Ideas](../../tasks/1.23/research/ideas/1.23-r4.md) · [Methods](../../tasks/1.23/research/methods/1.23-r4.md) · [Papers](../../tasks/1.23/research/papers/1.23-r4.md) · [Plans](../../tasks/1.23/research/plans/1.23-r4.md) |
| 3 | [Experiment](../../tasks/1.23/research/experiments/1.23-r3.md) | [Ideas](../../tasks/1.23/research/ideas/1.23-r3.md) · [Methods](../../tasks/1.23/research/methods/1.23-r3.md) · [Papers](../../tasks/1.23/research/papers/1.23-r3.md) · [Plans](../../tasks/1.23/research/plans/1.23-r3.md) |
| 2 | [Experiment](../../tasks/1.23/research/experiments/1.23-r2.md) | [Ideas](../../tasks/1.23/research/ideas/1.23-r2.md) · [Methods](../../tasks/1.23/research/methods/1.23-r2.md) · [Papers](../../tasks/1.23/research/papers/1.23-r2.md) · [Plans](../../tasks/1.23/research/plans/1.23-r2.md) |
| 1 | [Experiment](../../tasks/1.23/research/experiments/1.23.md) | [Ideas](../../tasks/1.23/research/ideas/1.23.md) · [Methods](../../tasks/1.23/research/methods/1.23.md) · [Papers](../../tasks/1.23/research/papers/1.23.md) · [Plans](../../tasks/1.23/research/plans/1.23.md) |

[Recovery · 1.23-2.md](../../tasks/1.23/research/recovery/1.23-2.md)

## Candidate methods, including untested ideas

[m-P9L-34 · 140](../../archive/swarm/methods.jsonl#L140) · [m-P9L-35 · 141](../../archive/swarm/methods.jsonl#L141) · [m-P9L-36 · 142](../../archive/swarm/methods.jsonl#L142)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
