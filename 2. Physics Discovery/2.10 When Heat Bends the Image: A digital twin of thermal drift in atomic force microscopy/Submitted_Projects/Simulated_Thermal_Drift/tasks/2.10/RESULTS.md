# 2.10 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Two-lag estimator cut synthetic rescan error from 1.399 to 0.287 nm on power programme B.

The stage warmed another 8.71 K during the power hold. With temperature fixed, the same method worsened error from 2.419 to 3.664 nm on C1 and 2.703 to 4.270 nm on C2. Shared bias removal also failed. On two nonlinear synthetic programs, adaptive correction reduced rescan error from 0.391 to 0.241 nm against the linear control. With a shared 0.05 K offset it reduced error from 0.494 to 0.417 nm. The adaptive method used the known sensor noise level. Dynamic correction beat both controls across six synthetic programs with and without constant offset. Clean power and clamp errors were 0.252 and 0.288 nm. Time-varying offsets remain untested here. Independent synthetic check. Correcting the intercept lost all six nonambient comparisons against leaving it unchanged. Independent synthetic check. Delayed correction worsened nonambient starts on every programme versus leaving them uncorrected. All eight offset and start pairs shared an initial observation. Drift effects changed sign across programmes on both boundaries. Both corrected delays lost all six stressed comparisons in synthetic replay. Early errors alone ruled out tenfold gains. Charge 2272 retained its transport failure. The original remote output passed checksum verification without a retry. Independent synthetic replay. Accumulated error in six rows exceeded the full tenfold error allowance in all six stressed comparisons. Both clean groups remain unresolved. The earlier serialization failure remains charged. Synthetic replay. Three rows exceeded all six stressed budgets by factors of 2.46 to 8.27. Both clean cases remain undecided. Three rows excluded every stress target and the clean clamp target. Clean power remained undecided. No full candidate run.

Last review [37](../../archive/swarm/karla-reports/reviews/37.md) · negative. Earlier gain [15](../../archive/swarm/karla-reports/reviews/15.md) still stands. Credit applies only to the replayed comparison.

## Sources for this handover

[Baseline](../../tasks/2.10/baseline) · [Research](../../tasks/2.10/research) · [physics-b notes](../../shared/physics-b/BASELINE.md)

- [shared/physics-b/BASELINE.md](../../shared/physics-b/BASELINE.md)
- [tasks/2.10/baseline/src/t210_thermal_drift.py](../../tasks/2.10/baseline/src/t210_thermal_drift.py)
- [archive/swarm/karla-reports/reviews/15.md](../../archive/swarm/karla-reports/reviews/15.md)
- [archive/swarm/karla-reports/reviews/37.md](../../archive/swarm/karla-reports/reviews/37.md)
- [tasks/2.10/research/experiments/2.10-r3.md](../../tasks/2.10/research/experiments/2.10-r3.md)
- [tasks/2.10/research/zou47-replay.json](../../tasks/2.10/research/zou47-replay.json)
- [tasks/2.10/research/zou47-audit-0224.json](../../tasks/2.10/research/zou47-audit-0224.json)
- [tasks/2.10/research/zou47-audit-0244.json](../../tasks/2.10/research/zou47-audit-0244.json)
- [tasks/2.10/research/zou47-audit-0325.json](../../tasks/2.10/research/zou47-audit-0325.json)
- [tasks/2.10/research/zou47-audit-0401.json](../../tasks/2.10/research/zou47-audit-0401.json)
- [tasks/2.10/research/zou47-audit-0444.json](../../tasks/2.10/research/zou47-audit-0444.json)
- [tasks/2.10/research/zou47-audit-0539.json](../../tasks/2.10/research/zou47-audit-0539.json)
- [tasks/2.10/research/zou47-audit-0629.json](../../tasks/2.10/research/zou47-audit-0629.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 15 | [Local gain](../../archive/swarm/karla-reports/reviews/15.md) | [Lessons](../../archive/swarm/karla-reports/lessons/15.md) · [Transfers](../../archive/swarm/karla-reports/transfers/15.md) · [Skills](../../archive/swarm/karla-reports/skills/15.md) |
| 37 | [Negative](../../archive/swarm/karla-reports/reviews/37.md) | [Lessons](../../archive/swarm/karla-reports/lessons/37.md) · [Transfers](../../archive/swarm/karla-reports/transfers/37.md) · [Skills](../../archive/swarm/karla-reports/skills/37.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 3 | [Experiment](../../tasks/2.10/research/experiments/2.10-r3.md) | [Ideas](../../tasks/2.10/research/ideas/2.10-r3.md) · [Methods](../../tasks/2.10/research/methods/2.10-r3.md) · [Papers](../../tasks/2.10/research/papers/2.10-r3.md) · [Plans](../../tasks/2.10/research/plans/2.10-r3.md) |
| 2 | [Experiment](../../tasks/2.10/research/experiments/2.10-r2.md) | [Ideas](../../tasks/2.10/research/ideas/2.10-r2.md) · [Methods](../../tasks/2.10/research/methods/2.10-r2.md) · [Papers](../../tasks/2.10/research/papers/2.10-r2.md) · [Plans](../../tasks/2.10/research/plans/2.10-r2.md) |
| 1 | [Experiment](../../tasks/2.10/research/experiments/2.10.md) | [Ideas](../../tasks/2.10/research/ideas/2.10.md) · [Methods](../../tasks/2.10/research/methods/2.10.md) · [Papers](../../tasks/2.10/research/papers/2.10.md) · [Plans](../../tasks/2.10/research/plans/2.10.md) |

[Recovery · 2.10-2.md](../../tasks/2.10/research/recovery/2.10-2.md)

## Candidate methods, including untested ideas

[m-S5-06 · 102](../../archive/swarm/methods.jsonl#L102) · [m-S5-07 · 103](../../archive/swarm/methods.jsonl#L103) · [m-P1L-03 · 163](../../archive/swarm/methods.jsonl#L163)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
