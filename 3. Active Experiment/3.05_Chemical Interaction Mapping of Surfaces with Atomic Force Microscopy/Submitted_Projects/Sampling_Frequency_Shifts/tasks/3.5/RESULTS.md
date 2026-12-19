# 3.5 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Cleaned CoPc scan. Near-surface spacing reduced interpolation error from 0.03365 to 0.01284 Hz. On three shifted grids it reduced error by factors of 2.67 to 3.43.

The independent implementation used 31 heights at all 40,000 pixels. Shifted grids share the same cleaned scan, so they check sensitivity to height placement only. Some distant heights regressed. The raw corner-region noise statistic does not bound interpolation error on cleaned data. No result here establishes performance on a new specimen, acquisition time or separation of the tip apex and bulk contributions.

Last review [27](../../archive/swarm/karla-reports/reviews/27.md) · blocked or inconclusive.

## Sources for this handover

[Baseline](../../tasks/3.5/baseline) · [Research](../../tasks/3.5/research) · [active-b notes](../../shared/active-b/BASELINE.md)

- [shared/active-b/BASELINE.md](../../shared/active-b/BASELINE.md)
- [tasks/3.5/baseline/scripts/mapping.py](../../tasks/3.5/baseline/scripts/mapping.py)
- [archive/swarm/karla-reports/reviews/27.md](../../archive/swarm/karla-reports/reviews/27.md)
- [tasks/3.5/research/experiments/3.5-r2.md](../../tasks/3.5/research/experiments/3.5-r2.md)
- [tasks/3.5/research/experiments/3.5-r3.md](../../tasks/3.5/research/experiments/3.5-r3.md)
- [tools/public_inputs.json](../../tools/public_inputs.json)
- [tools/verify_input.py](../../tools/verify_input.py)
- [tasks/3.5/research/zou47-audit-0224.json](../../tasks/3.5/research/zou47-audit-0224.json)
- [tasks/3.5/research/zou47-audit-0235.json](../../tasks/3.5/research/zou47-audit-0235.json)
- [tasks/3.5/research/zou47-audit-0304.json](../../tasks/3.5/research/zou47-audit-0304.json)
- [tasks/3.5/research/zou47-audit-0336.json](../../tasks/3.5/research/zou47-audit-0336.json)
- [tasks/3.5/research/zou47-audit-0411.json](../../tasks/3.5/research/zou47-audit-0411.json)
- [tasks/3.5/research/zou47-audit-0449.json](../../tasks/3.5/research/zou47-audit-0449.json)
- [tasks/3.5/research/zou47-audit-0539.json](../../tasks/3.5/research/zou47-audit-0539.json)
- [tasks/3.5/research/zou47-audit-0646.json](../../tasks/3.5/research/zou47-audit-0646.json)
- [tasks/3.5/research/public-1217/evidence.json](../../tasks/3.5/research/public-1217/evidence.json)
- [tasks/3.5/research/public-1217/equal.py](../../tasks/3.5/research/public-1217/equal.py)
- [tasks/3.5/research/public-1217/review.json](../../tasks/3.5/research/public-1217/review.json)
- [tasks/3.5/research/public-1217/review.py](../../tasks/3.5/research/public-1217/review.py)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 27 | [Blocked or inconclusive](../../archive/swarm/karla-reports/reviews/27.md) | [Lessons](../../archive/swarm/karla-reports/lessons/27.md) · [Transfers](../../archive/swarm/karla-reports/transfers/27.md) · [Skills](../../archive/swarm/karla-reports/skills/27.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 3 | [Experiment](../../tasks/3.5/research/experiments/3.5-r3.md) | [Ideas](../../tasks/3.5/research/ideas/3.5-r3.md) · [Methods](../../tasks/3.5/research/methods/3.5-r3.md) · [Papers](../../tasks/3.5/research/papers/3.5-r3.md) · [Plans](../../tasks/3.5/research/plans/3.5-r3.md) |
| 2 | [Experiment](../../tasks/3.5/research/experiments/3.5-r2.md) | [Ideas](../../tasks/3.5/research/ideas/3.5-r2.md) · [Methods](../../tasks/3.5/research/methods/3.5-r2.md) · [Papers](../../tasks/3.5/research/papers/3.5-r2.md) · [Plans](../../tasks/3.5/research/plans/3.5-r2.md) |
| 1 | [Experiment](../../tasks/3.5/research/experiments/3.5.md) | [Ideas](../../tasks/3.5/research/ideas/3.5.md) · [Methods](../../tasks/3.5/research/methods/3.5.md) · [Papers](../../tasks/3.5/research/papers/3.5.md) · [Plans](../../tasks/3.5/research/plans/3.5.md) |

[Recovery · 3.5-2.md](../../tasks/3.5/research/recovery/3.5-2.md)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
