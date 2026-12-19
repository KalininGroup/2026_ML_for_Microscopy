# 1.15 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Verified timing agreement within two samples rose from 55.50% to 59.82% on one scan.

The linear change-point fit reduced the mean gap from 3.25 to 2.74 samples. With the same shuffle seed its advantage above chance grew only 0.14 percentage points. A constant detector could agree perfectly. A later fit dropped to 55.51%. Synthetic onset error improved in four additional strata. Both measured consistency checks failed. The paired gap grew in every block. Independent local replay (synthetic diagnostic). The onset rule responded to 97.08% of shifts, below the required 98%. Independent synthetic check. The shape fit reduced onset error from 0.7625 to 0.5225 samples against fixed onset. Paired agreement deteriorated. Independent synthetic check. The blend reduced labelled onset error to 0.490 samples versus 0.554 for shoulder and 0.724 for fixed. It passed replay, but both pairing checks against fixed failed on the first panel. Independent synthetic check. Onset error fell from 0.491 to 0.465 samples versus blend. The paired gap increased from 0.629 to 0.669 samples and agreement above shuffle fell from 884 to 858 of 1,200. Independent synthetic replay. Onset error improved against averaging but lost to blend by 0.015 samples. The paired gap grew from 0.66667 to 0.70000 samples. Synthetic replay. Paired rounding reduced labelled error from 0.83167 to 0.82750 samples. The paired gap still failed. Review 119 found one more sample of absolute error after rounding than with paired estimation. Eleven pairs improved and twelve worsened.

Last review [08](../../archive/swarm/karla-reports/reviews/08.md) · local gain. Credit applies only to the replayed comparison.

## Sources for this handover

[Baseline](../../tasks/1.15/baseline) · [Solutions](../../tasks/1.15/solutions) · [Research](../../tasks/1.15/research) · [nanosurf notes](../../shared/nanosurf/BASELINE.md)

- [shared/nanosurf/BASELINE.md](../../shared/nanosurf/BASELINE.md)
- [tasks/1.15/baseline/t115_contact.py](../../tasks/1.15/baseline/t115_contact.py)
- [tasks/1.15/solutions/p13_t115_changepoint.py](../../tasks/1.15/solutions/p13_t115_changepoint.py)
- [archive/swarm/karla-reports/reviews/08.md](../../archive/swarm/karla-reports/reviews/08.md)
- [tasks/1.15/research/experiments/1.15-r2.md](../../tasks/1.15/research/experiments/1.15-r2.md)
- [tasks/1.15/research/zou47-audit-0224.json](../../tasks/1.15/research/zou47-audit-0224.json)
- [tasks/1.15/research/zou47-audit-0235.json](../../tasks/1.15/research/zou47-audit-0235.json)
- [tasks/1.15/research/zou47-audit-0304.json](../../tasks/1.15/research/zou47-audit-0304.json)
- [tasks/1.15/research/zou47-audit-0336.json](../../tasks/1.15/research/zou47-audit-0336.json)
- [tasks/1.15/research/zou47-audit-0411.json](../../tasks/1.15/research/zou47-audit-0411.json)
- [tasks/1.15/research/zou47-audit-0449.json](../../tasks/1.15/research/zou47-audit-0449.json)
- [tasks/1.15/research/zou47-audit-0539.json](../../tasks/1.15/research/zou47-audit-0539.json)
- [tasks/1.15/research/zou47-audit-0646.json](../../tasks/1.15/research/zou47-audit-0646.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 08 | [Local gain](../../archive/swarm/karla-reports/reviews/08.md) | [Lessons](../../archive/swarm/karla-reports/lessons/08.md) · [Transfers](../../archive/swarm/karla-reports/transfers/08.md) · [Skills](../../archive/swarm/karla-reports/skills/08.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 3 | [Experiment](../../tasks/1.15/research/experiments/1.15-r3.md) | [Ideas](../../tasks/1.15/research/ideas/1.15-r3.md) · [Methods](../../tasks/1.15/research/methods/1.15-r3.md) · [Papers](../../tasks/1.15/research/papers/1.15-r3.md) · [Plans](../../tasks/1.15/research/plans/1.15-r3.md) |
| 2 | [Experiment](../../tasks/1.15/research/experiments/1.15-r2.md) | [Ideas](../../tasks/1.15/research/ideas/1.15-r2.md) · [Methods](../../tasks/1.15/research/methods/1.15-r2.md) · [Papers](../../tasks/1.15/research/papers/1.15-r2.md) · [Plans](../../tasks/1.15/research/plans/1.15-r2.md) |
| 1 | [Experiment](../../tasks/1.15/research/experiments/1.15.md) | [Ideas](../../tasks/1.15/research/ideas/1.15.md) · [Methods](../../tasks/1.15/research/methods/1.15.md) · [Papers](../../tasks/1.15/research/papers/1.15.md) · [Plans](../../tasks/1.15/research/plans/1.15.md) |

[Recovery · 1.15-2.md](../../tasks/1.15/research/recovery/1.15-2.md)

## Original result rows

[m-P13L-04 · 27](../../archive/swarm/results.jsonl#L27) · [m-P13L-04 · 28](../../archive/swarm/results.jsonl#L28) · [m-P13L-04 · 29](../../archive/swarm/results.jsonl#L29) · [m-P13L-04 · 30](../../archive/swarm/results.jsonl#L30) · [m-P13L-05 · 31](../../archive/swarm/results.jsonl#L31) · [m-P13L-05 · 32](../../archive/swarm/results.jsonl#L32) · [m-P13L-05 · 33](../../archive/swarm/results.jsonl#L33) · [m-P13L-06 · 34](../../archive/swarm/results.jsonl#L34) · [m-P13L-06 · 35](../../archive/swarm/results.jsonl#L35) · [m-P13L-06 · 36](../../archive/swarm/results.jsonl#L36)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
