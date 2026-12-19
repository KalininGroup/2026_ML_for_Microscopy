# 2.9 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Frane’s model predicts MoSe₂ medians of 605 K at 10 ms and 536 K at 300 µs, both at 9.2 mW.

Matched numerical checks on 576 pairs traced the long-pulse disagreement to spectral precision. With the higher-precision reference, the interface method reduced mean error versus flux by factors of 364.5 and 500.8 at 0.3 ms. At 10 ms the factors were 1.31 and 0.99. The long-pulse ordering is inconsistent. This tests solver error only. A fitted 62 K median reduction has overlapping temperature ranges. The continuous-wave reference contributed to calibration. The solver check does not validate absolute temperatures. Earlier comparisons are retained in research/history-1217.json.

Last review [30](../../archive/swarm/karla-reports/reviews/30.md) · blocked or inconclusive.

## Sources for this handover

[Baseline](../../tasks/2.9/baseline) · [Solutions](../../tasks/2.9/solutions) · [Research](../../tasks/2.9/research) · [Frane](../../tasks/2.9/solutions/frane) · [physics-b notes](../../shared/physics-b/BASELINE.md)

- [tasks/2.9/solutions/frane/README.md](../../tasks/2.9/solutions/frane/README.md)
- [tasks/2.9/solutions/frane/results.json](../../tasks/2.9/solutions/frane/results.json)
- [tasks/2.9/solutions/frane/regions.json](../../tasks/2.9/solutions/frane/regions.json)
- [tasks/2.9/solutions/frane/heat.py](../../tasks/2.9/solutions/frane/heat.py)
- [shared/physics-b/BASELINE.md](../../shared/physics-b/BASELINE.md)
- [tasks/2.9/research/experiments/2.9-r2.md](../../tasks/2.9/research/experiments/2.9-r2.md)
- [tasks/2.9/research/zou47-replay.json](../../tasks/2.9/research/zou47-replay.json)
- [tasks/2.9/research/zou47-audit-0224.json](../../tasks/2.9/research/zou47-audit-0224.json)
- [tasks/2.9/research/zou47-audit-0244.json](../../tasks/2.9/research/zou47-audit-0244.json)
- [tasks/2.9/research/zou47-audit-0325.json](../../tasks/2.9/research/zou47-audit-0325.json)
- [tasks/2.9/research/zou47-audit-0401.json](../../tasks/2.9/research/zou47-audit-0401.json)
- [tasks/2.9/research/zou47-audit-0444.json](../../tasks/2.9/research/zou47-audit-0444.json)
- [tasks/2.9/research/zou47-audit-0539.json](../../tasks/2.9/research/zou47-audit-0539.json)
- [tasks/2.9/research/zou47-audit-0629.json](../../tasks/2.9/research/zou47-audit-0629.json)
- [tasks/2.9/research/morning-1217.json](../../tasks/2.9/research/morning-1217.json)
- [tasks/2.9/research/history-1217.json](../../tasks/2.9/research/history-1217.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 30 | [Blocked or inconclusive](../../archive/swarm/karla-reports/reviews/30.md) | [Lessons](../../archive/swarm/karla-reports/lessons/30.md) · [Transfers](../../archive/swarm/karla-reports/transfers/30.md) · [Skills](../../archive/swarm/karla-reports/skills/30.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 2 | [Experiment](../../tasks/2.9/research/experiments/2.9-r2.md) | [Plans](../../tasks/2.9/research/plans/2.9-r2.md) |
| 1 | [Experiment](../../tasks/2.9/research/experiments/2.9.md) | [Ideas](../../tasks/2.9/research/ideas/2.9.md) · [Methods](../../tasks/2.9/research/methods/2.9.md) · [Papers](../../tasks/2.9/research/papers/2.9.md) · [Plans](../../tasks/2.9/research/plans/2.9.md) |

[Recovery · 2.9-2.md](../../tasks/2.9/research/recovery/2.9-2.md)

## Original result rows

[radial_two_scale · 120](../../archive/swarm/results.jsonl#L120)

## Candidate methods, including untested ideas

[m-S5-06 · 102](../../archive/swarm/methods.jsonl#L102)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
