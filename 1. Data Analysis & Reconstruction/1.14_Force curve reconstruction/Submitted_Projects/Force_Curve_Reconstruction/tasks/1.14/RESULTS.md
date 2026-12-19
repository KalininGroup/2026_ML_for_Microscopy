# 1.14 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Verified at 38 points, median error 2.678% → 2.613%. With extra calibration, 0.64% preliminary.

On 10,000 curves, averaging linear and shape-preserving cubic interpolation also cut 15-point median error from 5.809% to 5.696%, but the worst 5% got worse. The calibrated comparison used the full backward scan. Some learned variants also change sampling positions. Its 15-point peak error rose from 0.15% to 0.64%. Median and upper-tail error improved at both sample counts in all six blocks. Peak error regressed at 15 samples. At 38 samples the worst adhesion error rose from 10.466% to 12.786%. Independent local replay (synthetic diagnostic). Median error was 1.258% against 1.251% for the local fit on the 38-point mask. The 15-point mask remains separate. Independent synthetic check. At 15 samples the local method beat minimax on median error, 95th percentile and rare peaks. Independent synthetic check. The selector reduced median reconstruction error from 2.76014% to 2.75795% against local fitting. The 95th percentile tied at 4.83911%, so the tail improvement requirement failed. Independent synthetic check. The tail selector switched one of 600 curves, increasing its error. The 95th percentile tied local reconstruction at 4.53908% and the median rose from 2.81568% to 2.81869%. Independent synthetic replay. Median error tied local reconstruction at 2.764816%. The overall 95th percentile improved, but the 95th percentile for 47 rare peaks rose from 19.77% to 20.00%. Synthetic replay. Three switches left the median and 95th percentile unchanged at 2.783884% and 4.818651%. Review 119 confirmed shoulder on 600 synthetic curves. Median error fell from 2.74% to 2.30% and the 95th percentile from 4.54% to 4.11%. Four rare peaks worsened. The risk rule accepted every correction. Earlier tail uncertainty remains.

Last review [04](../../archive/swarm/karla-reports/reviews/04.md) · local gain. Credit applies only to the replayed comparison.

## Sources for this handover

[Baseline](../../tasks/1.14/baseline) · [Solutions](../../tasks/1.14/solutions) · [Research](../../tasks/1.14/research) · [nanosurf notes](../../shared/nanosurf/BASELINE.md)

- [shared/nanosurf/BASELINE.md](../../shared/nanosurf/BASELINE.md)
- [tasks/1.14/baseline/t114_reconstruct.py](../../tasks/1.14/baseline/t114_reconstruct.py)
- [tasks/1.14/solutions/p13_t114_pod.py](../../tasks/1.14/solutions/p13_t114_pod.py)
- [archive/swarm/results.jsonl](../../archive/swarm/results.jsonl)
- [archive/swarm/karla-reports/reviews/04.md](../../archive/swarm/karla-reports/reviews/04.md)
- [tasks/1.14/research/experiments/1.14-r4.md](../../tasks/1.14/research/experiments/1.14-r4.md)
- [tasks/1.14/research/zou47-audit-0224.json](../../tasks/1.14/research/zou47-audit-0224.json)
- [tasks/1.14/research/zou47-audit-0235.json](../../tasks/1.14/research/zou47-audit-0235.json)
- [tasks/1.14/research/zou47-audit-0304.json](../../tasks/1.14/research/zou47-audit-0304.json)
- [tasks/1.14/research/zou47-audit-0336.json](../../tasks/1.14/research/zou47-audit-0336.json)
- [tasks/1.14/research/zou47-audit-0411.json](../../tasks/1.14/research/zou47-audit-0411.json)
- [tasks/1.14/research/zou47-audit-0449.json](../../tasks/1.14/research/zou47-audit-0449.json)
- [tasks/1.14/research/zou47-audit-0539.json](../../tasks/1.14/research/zou47-audit-0539.json)
- [tasks/1.14/research/zou47-audit-0646.json](../../tasks/1.14/research/zou47-audit-0646.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 03 | [Blocked or inconclusive](../../archive/swarm/karla-reports/reviews/03.md) | [Lessons](../../archive/swarm/karla-reports/lessons/03.md) · [Transfers](../../archive/swarm/karla-reports/transfers/03.md) · [Skills](../../archive/swarm/karla-reports/skills/03.md) |
| 04 | [Local gain](../../archive/swarm/karla-reports/reviews/04.md) | [Lessons](../../archive/swarm/karla-reports/lessons/04.md) · [Transfers](../../archive/swarm/karla-reports/transfers/04.md) · [Skills](../../archive/swarm/karla-reports/skills/04.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 4 | [Experiment](../../tasks/1.14/research/experiments/1.14-r4.md) | [Ideas](../../tasks/1.14/research/ideas/1.14-r4.md) · [Methods](../../tasks/1.14/research/methods/1.14-r4.md) · [Papers](../../tasks/1.14/research/papers/1.14-r4.md) · [Plans](../../tasks/1.14/research/plans/1.14-r4.md) |
| 3 | [Experiment](../../tasks/1.14/research/experiments/1.14-r3.md) | [Ideas](../../tasks/1.14/research/ideas/1.14-r3.md) · [Methods](../../tasks/1.14/research/methods/1.14-r3.md) · [Papers](../../tasks/1.14/research/papers/1.14-r3.md) · [Plans](../../tasks/1.14/research/plans/1.14-r3.md) |
| 2 | [Experiment](../../tasks/1.14/research/experiments/1.14-r2.md) | [Ideas](../../tasks/1.14/research/ideas/1.14-r2.md) · [Methods](../../tasks/1.14/research/methods/1.14-r2.md) · [Papers](../../tasks/1.14/research/papers/1.14-r2.md) · [Plans](../../tasks/1.14/research/plans/1.14-r2.md) |
| 1 | [Experiment](../../tasks/1.14/research/experiments/1.14.md) | [Ideas](../../tasks/1.14/research/ideas/1.14.md) · [Methods](../../tasks/1.14/research/methods/1.14.md) · [Papers](../../tasks/1.14/research/papers/1.14.md) · [Plans](../../tasks/1.14/research/plans/1.14.md) |

[Recovery · 1.14-3.md](../../tasks/1.14/research/recovery/1.14-3.md)

## Original result rows

[m-P13L-02 · 6](../../archive/swarm/results.jsonl#L6) · [m-P13L-02 · 7](../../archive/swarm/results.jsonl#L7) · [m-P13L-02 · 8](../../archive/swarm/results.jsonl#L8) · [m-P13L-02 · 9](../../archive/swarm/results.jsonl#L9) · [m-P13L-02 · 10](../../archive/swarm/results.jsonl#L10) · [m-P13L-02 · 11](../../archive/swarm/results.jsonl#L11) · [m-P13L-01 · 12](../../archive/swarm/results.jsonl#L12) · [m-P13L-03 · 13](../../archive/swarm/results.jsonl#L13) · [m-P13L-03 · 14](../../archive/swarm/results.jsonl#L14) · [m-P13L-01 · 15](../../archive/swarm/results.jsonl#L15) · [m-P13L-02 · 16](../../archive/swarm/results.jsonl#L16) · [m-P13L-02 · 17](../../archive/swarm/results.jsonl#L17) · [m-P13L-02 · 18](../../archive/swarm/results.jsonl#L18)

## Candidate methods, including untested ideas

[m-S1-02 · 2](../../archive/swarm/methods.jsonl#L2) · [m-S1-03 · 3](../../archive/swarm/methods.jsonl#L3) · [m-S1-06 · 6](../../archive/swarm/methods.jsonl#L6) · [m-S1-07 · 7](../../archive/swarm/methods.jsonl#L7) · [m-S1-08 · 8](../../archive/swarm/methods.jsonl#L8) · [m-S1-14 · 14](../../archive/swarm/methods.jsonl#L14) · [m-S1-19 · 19](../../archive/swarm/methods.jsonl#L19)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
