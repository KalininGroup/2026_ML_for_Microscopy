# 1.13 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Four clusters, silhouette 0.577 and direction ARI 0.397. Rank scaling reduced both to 0.214 and 0.164.

One-sided clipping also lost on both criteria. A separate two-cluster smoothing experiment reached ARI 0.540 but sacrificed separation. Different cluster counts prevent a direct comparison. Edge weighting improved direction agreement in all six replay blocks. Agreement between directions does not establish material identity. Independent local replay (synthetic diagnostic). Plain spatial clustering beat boundary adaptation on all 12 maps. Independent synthetic check. Alignment increased shifted agreement from 0.364 to 0.783 but failed the cluster separation requirement. Independent synthetic check. Registration raised direction agreement on shifted maps from 0.183 to 0.399. Aligned Potts reached 0.745 and won on all 12 shifted maps. Two spurious line shifts also reduced agreement at zero lag. Independent synthetic check. Direction agreement on shifted maps was 0.6350 versus 0.6852 for aligned Potts. Conservative shifts lost on every shifted map and reduced agreement on one zero-lag map. Independent synthetic replay. Shift confirmation reduced agreement from 0.751269 to 0.744605. Five shifted maps lost and seven tied. Every map with zero shift tied alignment. Synthetic replay. The shift veto tied alignment at 0.720293 agreement but lost separation on all 12 maps. Review 119 found no false zero-lag shifts, but the buffer discarded 105 of 321 real shifts. The paired gain remained uncertain.

Last review [04](../../archive/swarm/karla-reports/reviews/04.md) · negative.

## Sources for this handover

[Baseline](../../tasks/1.13/baseline) · [Solutions](../../tasks/1.13/solutions) · [Research](../../tasks/1.13/research) · [nanosurf notes](../../shared/nanosurf/BASELINE.md)

- [shared/nanosurf/BASELINE.md](../../shared/nanosurf/BASELINE.md)
- [tasks/1.13/baseline/t113_segment.py](../../tasks/1.13/baseline/t113_segment.py)
- [tasks/1.13/solutions/p13_t113_stability.py](../../tasks/1.13/solutions/p13_t113_stability.py)
- [archive/swarm/results.jsonl](../../archive/swarm/results.jsonl)
- [archive/swarm/karla-reports/reviews/04.md](../../archive/swarm/karla-reports/reviews/04.md)
- [tasks/1.13/research/experiments/1.13-r3.md](../../tasks/1.13/research/experiments/1.13-r3.md)
- [tasks/1.13/research/zou47-audit-0224.json](../../tasks/1.13/research/zou47-audit-0224.json)
- [tasks/1.13/research/zou47-audit-0235.json](../../tasks/1.13/research/zou47-audit-0235.json)
- [tasks/1.13/research/zou47-audit-0304.json](../../tasks/1.13/research/zou47-audit-0304.json)
- [tasks/1.13/research/zou47-audit-0336.json](../../tasks/1.13/research/zou47-audit-0336.json)
- [tasks/1.13/research/zou47-audit-0411.json](../../tasks/1.13/research/zou47-audit-0411.json)
- [tasks/1.13/research/zou47-audit-0449.json](../../tasks/1.13/research/zou47-audit-0449.json)
- [tasks/1.13/research/zou47-audit-0539.json](../../tasks/1.13/research/zou47-audit-0539.json)
- [tasks/1.13/research/zou47-audit-0646.json](../../tasks/1.13/research/zou47-audit-0646.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 03 | [Blocked or inconclusive](../../archive/swarm/karla-reports/reviews/03.md) | [Lessons](../../archive/swarm/karla-reports/lessons/03.md) · [Transfers](../../archive/swarm/karla-reports/transfers/03.md) · [Skills](../../archive/swarm/karla-reports/skills/03.md) |
| 04 | [Negative](../../archive/swarm/karla-reports/reviews/04.md) | [Lessons](../../archive/swarm/karla-reports/lessons/04.md) · [Transfers](../../archive/swarm/karla-reports/transfers/04.md) · [Skills](../../archive/swarm/karla-reports/skills/04.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 3 | [Experiment](../../tasks/1.13/research/experiments/1.13-r3.md) | [Ideas](../../tasks/1.13/research/ideas/1.13-r3.md) · [Methods](../../tasks/1.13/research/methods/1.13-r3.md) · [Papers](../../tasks/1.13/research/papers/1.13-r3.md) · [Plans](../../tasks/1.13/research/plans/1.13-r3.md) |
| 2 | [Experiment](../../tasks/1.13/research/experiments/1.13-r2.md) | [Ideas](../../tasks/1.13/research/ideas/1.13-r2.md) · [Methods](../../tasks/1.13/research/methods/1.13-r2.md) · [Papers](../../tasks/1.13/research/papers/1.13-r2.md) · [Plans](../../tasks/1.13/research/plans/1.13-r2.md) |
| 1 | [Experiment](../../tasks/1.13/research/experiments/1.13.md) | [Ideas](../../tasks/1.13/research/ideas/1.13.md) · [Methods](../../tasks/1.13/research/methods/1.13.md) · [Papers](../../tasks/1.13/research/papers/1.13.md) · [Plans](../../tasks/1.13/research/plans/1.13.md) |

[Recovery · 1.13-3.md](../../tasks/1.13/research/recovery/1.13-3.md)

## Original result rows

[baseline-repro · 77](../../archive/swarm/results.jsonl#L77) · [m-P13L-08 · 78](../../archive/swarm/results.jsonl#L78) · [m-P13L-08 · 79](../../archive/swarm/results.jsonl#L79) · [m-P13L-08 · 80](../../archive/swarm/results.jsonl#L80) · [m-P13L-08 · 81](../../archive/swarm/results.jsonl#L81) · [m-P13L-09 · 82](../../archive/swarm/results.jsonl#L82) · [m-P13L-09 · 83](../../archive/swarm/results.jsonl#L83) · [m-P13L-09 · 84](../../archive/swarm/results.jsonl#L84) · [m-P13L-10 · 85](../../archive/swarm/results.jsonl#L85)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
