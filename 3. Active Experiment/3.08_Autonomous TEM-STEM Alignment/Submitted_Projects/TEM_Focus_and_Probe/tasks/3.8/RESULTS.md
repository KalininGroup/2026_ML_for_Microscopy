# 3.8 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Fresh organizer simulation on the mini, 40 episodes. Equal-task mean 99.933 versus 46.867 for the baseline.

The frozen solution scored 99.867 on 30 TEM episodes and 100 on 10 corrector episodes, all within budget. The local baseline scored 93.733 and zero. The earlier 300–339 and 400–449 panels contain 90 episodes and were also used to compare variants. The specimen offset was calibrated offline. Synthetic residual fell from 0.00928 to 0.00821 against robust projection. The paired 95% gain interval nearly touched zero. The order advantage came from cases with drift. Independent local replay (synthetic diagnostic). Robust quadratic fitting reduced residual error by a factor of 2.762. Independent synthetic check. Quadratic fitting lost on both earlier panels. Its replay timed out. Linear fitting beat ABBA on 106 of 144 groups. Independent synthetic check. Cubic fitting reduced mean residual to 0.005250 from 0.011980 for linear and 0.013457 for quadratic. All three panels passed. On uncurved cases the mean was 0.075% worse than linear. This comparison includes pilot fitting and burst rejection. Independent synthetic check. Cubic fitting reduced mean residual from 0.010313 for linear to 0.005682. Removing coordinate rejection reached 0.005577. No reliable benefit from rejection. Independent synthetic check. With identical pilot weights, masking won 35 and lost 37 burst groups. Average loss was 0.005121879 versus 0.005121843 without masking. Independent synthetic replay. With identical pilot weights, all 72 clean estimates matched. Offset fitting improved on both controls at only one of four curvatures. Both mean intervals included zero. Synthetic replay. Pilot and weight hashes matched. All 144 clean comparisons tied. Burst gains varied with curvature and the mean difference against no burst correction was below 0.00000001. Synthetic replay. Signed masking matched both controls in all 72 clean groups. Burst error rose against both at curvature 0.025. Block preserved 72 clean outputs. Burst correction lost three curvature comparisons against signed despite lower signal influence.

Last review [10](../../archive/swarm/karla-reports/reviews/10.md) · local gain. Credit applies only to the replayed comparison.

## Sources for this handover

[Baseline](../../tasks/3.8/baseline) · [Solutions](../../tasks/3.8/solutions) · [Results](../../tasks/3.8/results) · [Research](../../tasks/3.8/research) · [Lovro](../../tasks/3.8/solutions/lovro) · [temview notes](../../shared/temview/BASELINE.md)

- [shared/temview/BASELINE.md](../../shared/temview/BASELINE.md)
- [tasks/3.8/baseline/scripts/c2_coord_search.py](../../tasks/3.8/baseline/scripts/c2_coord_search.py)
- [archive/swarm/karla-reports/reviews/10.md](../../archive/swarm/karla-reports/reviews/10.md)
- [tasks/3.8/research/experiments/3.8-r2.md](../../tasks/3.8/research/experiments/3.8-r2.md)
- [tasks/3.8/research/experiments/3.8-r3.md](../../tasks/3.8/research/experiments/3.8-r3.md)
- [tasks/3.8/solutions/final/README.md](../../tasks/3.8/solutions/final/README.md)
- [tasks/3.8/solutions/final/submission.py](../../tasks/3.8/solutions/final/submission.py)
- [tasks/3.8/research/zou47-audit-0158.json](../../tasks/3.8/research/zou47-audit-0158.json)
- [tasks/3.8/research/zou47-audit-0235.json](../../tasks/3.8/research/zou47-audit-0235.json)
- [tasks/3.8/research/zou47-audit-0251.json](../../tasks/3.8/research/zou47-audit-0251.json)
- [tasks/3.8/research/zou47-audit-0316.json](../../tasks/3.8/research/zou47-audit-0316.json)
- [tasks/3.8/research/zou47-audit-0328.json](../../tasks/3.8/research/zou47-audit-0328.json)
- [tasks/3.8/research/zou47-audit-0357.json](../../tasks/3.8/research/zou47-audit-0357.json)
- [tasks/3.8/research/zou47-audit-0425.json](../../tasks/3.8/research/zou47-audit-0425.json)
- [tasks/3.8/research/zou47-audit-0500.json](../../tasks/3.8/research/zou47-audit-0500.json)
- [tasks/3.8/research/zou47-audit-0534.json](../../tasks/3.8/research/zou47-audit-0534.json)
- [tasks/3.8/research/zou47-audit-0629.json](../../tasks/3.8/research/zou47-audit-0629.json)
- [tasks/3.8/research/replay-1217/check.py](../../tasks/3.8/research/replay-1217/check.py)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 10 | [Local gain](../../archive/swarm/karla-reports/reviews/10.md) | [Lessons](../../archive/swarm/karla-reports/lessons/10.md) · [Transfers](../../archive/swarm/karla-reports/transfers/10.md) · [Skills](../../archive/swarm/karla-reports/skills/10.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 3 | [Experiment](../../tasks/3.8/research/experiments/3.8-r3.md) | [Ideas](../../tasks/3.8/research/ideas/3.8-r3.md) · [Methods](../../tasks/3.8/research/methods/3.8-r3.md) · [Papers](../../tasks/3.8/research/papers/3.8-r3.md) · [Plans](../../tasks/3.8/research/plans/3.8-r3.md) |
| 2 | [Experiment](../../tasks/3.8/research/experiments/3.8-r2.md) | [Ideas](../../tasks/3.8/research/ideas/3.8-r2.md) · [Methods](../../tasks/3.8/research/methods/3.8-r2.md) · [Papers](../../tasks/3.8/research/papers/3.8-r2.md) · [Plans](../../tasks/3.8/research/plans/3.8-r2.md) |
| 1 | [Experiment](../../tasks/3.8/research/experiments/3.8.md) | [Ideas](../../tasks/3.8/research/ideas/3.8.md) · [Methods](../../tasks/3.8/research/methods/3.8.md) · [Papers](../../tasks/3.8/research/papers/3.8.md) · [Plans](../../tasks/3.8/research/plans/3.8.md) |

[Recovery · 3.8-2.md](../../tasks/3.8/research/recovery/3.8-2.md)

## Candidate methods, including untested ideas

[m-S3-05 · 26](../../archive/swarm/methods.jsonl#L26) · [m-S3-06 · 27](../../archive/swarm/methods.jsonl#L27) · [m-S3-07 · 28](../../archive/swarm/methods.jsonl#L28) · [m-S3-13 · 34](../../archive/swarm/methods.jsonl#L34) · [m-S3-14 · 35](../../archive/swarm/methods.jsonl#L35) · [m-S6-19 · 59](../../archive/swarm/methods.jsonl#L59)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
