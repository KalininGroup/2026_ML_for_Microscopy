# 3.24 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Lovro reports 36/36 passes at 0.933. Independent replay of an earlier policy scored 0.777 on 30/30.

On the synthetic camera, refit passed 1059/1080 versus 1005 for parabola. The equal-time sensitivity check stayed positive on both blocks. An independent replay gave 212/216 versus 202. Changing the blur law reduced the advantage to 265/270 versus 263, with two net losses in condition C and a paired interval spanning zero. No general camera advantage is established. The earlier single estimate beat the example on all ten additional seed groups. Repeating uncertain estimates added time. Lovro’s three-condition score uses different practice seeds. A matched comparison must charge both preliminary images and the final scan. Synthetic replay improved 0.694 to 0.777. The earlier interval included no gain. Retain the control until the effect replicates consistently. S1 uses a fresh twin with drift and stage errors, scores the last frame and stops timing at solver return. The wall limit is 1,800 seconds. The time factor uses 60 seconds. TwinProbe is excluded. Independent local replay (synthetic diagnostic). Split acquisition passed 331 of 360 cases against 343 for the parabola control. Independent synthetic check. With identical costs and 18 probes, split readings passed 488 of 540 cases against 493 for averaged readings. Independent synthetic check. The shorter sequence saved 0.36 seconds per image but passed 231 of 540 cases versus 494 for averaging and 511 for parabola. Independent synthetic check. The shorter scan saved 0.12 seconds per image and passed 478 of 540 versus 481 for average and 500 for parabola. Independent synthetic replay. The 17 probes saved 0.12 seconds and passed 474 of 540 cases. All 66 failures exceeded diameter limits. With 17 probes, 297 of 540 passed versus 486 with averaging. All 243 failures exceeded diameter limits. Of those, 195 also missed contrast and 233 reached the correction limit. The 17-probe refit passed 540/540 synthetic conditions versus 508 with parabola. One final center clamp passed. Residual error improved 1.716× at the timing ceiling. Generalization beyond the assumed camera model remains open. With additional synthetic aberration, refit passed 211/216 versus 203 for parabola. The equal-time advantage remains uncertain. Three of five diameter misses had final center clamps.

Last review [07](../../archive/swarm/karla-reports/reviews/07.md) · local gain. Credit applies only to the replayed comparison.

## Sources for this handover

[Baseline](../../tasks/3.24/baseline) · [Solutions](../../tasks/3.24/solutions) · [Research](../../tasks/3.24/research) · [Lovro](../../tasks/3.24/solutions/lovro) · [mlm3-physics notes](../../shared/mlm3-physics/BASELINE.md)

- [shared/mlm3-physics/BASELINE.md](../../shared/mlm3-physics/BASELINE.md)
- [tasks/3.24/baseline/baselines/sem_s1_example.py](../../tasks/3.24/baseline/baselines/sem_s1_example.py)
- [archive/swarm/karla-reports/reviews/07.md](../../archive/swarm/karla-reports/reviews/07.md)
- [tasks/3.24/research/experiments/3.24.md](../../tasks/3.24/research/experiments/3.24.md)
- [tasks/3.24/research/zou47-audit-0158.json](../../tasks/3.24/research/zou47-audit-0158.json)
- [tasks/3.24/research/zou47-audit-0224.json](../../tasks/3.24/research/zou47-audit-0224.json)
- [tasks/3.24/research/zou47-audit-0235.json](../../tasks/3.24/research/zou47-audit-0235.json)
- [tasks/3.24/research/zou47-audit-0304.json](../../tasks/3.24/research/zou47-audit-0304.json)
- [tasks/3.24/research/zou47-audit-0333.json](../../tasks/3.24/research/zou47-audit-0333.json)
- [tasks/3.24/research/zou47-audit-0407.json](../../tasks/3.24/research/zou47-audit-0407.json)
- [tasks/3.24/research/zou47-audit-0444.json](../../tasks/3.24/research/zou47-audit-0444.json)
- [tasks/3.24/research/zou47-audit-0526.json](../../tasks/3.24/research/zou47-audit-0526.json)
- [tasks/3.24/research/zou47-audit-0620.json](../../tasks/3.24/research/zou47-audit-0620.json)
- [tasks/3.24/research/zou47-audit-0700.json](../../tasks/3.24/research/zou47-audit-0700.json)
- [tasks/3.24/research/morning-1217.json](../../tasks/3.24/research/morning-1217.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 07 | [Local gain](../../archive/swarm/karla-reports/reviews/07.md) | [Lessons](../../archive/swarm/karla-reports/lessons/07.md) · [Transfers](../../archive/swarm/karla-reports/transfers/07.md) · [Skills](../../archive/swarm/karla-reports/skills/07.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 1 | [Experiment](../../tasks/3.24/research/experiments/3.24.md) | [Ideas](../../tasks/3.24/research/ideas/3.24.md) · [Methods](../../tasks/3.24/research/methods/3.24.md) · [Papers](../../tasks/3.24/research/papers/3.24.md) · [Plans](../../tasks/3.24/research/plans/3.24.md) |

## Candidate methods, including untested ideas

[m-S3-05 · 26](../../archive/swarm/methods.jsonl#L26) · [m-S3-06 · 27](../../archive/swarm/methods.jsonl#L27) · [m-S3-15 · 36](../../archive/swarm/methods.jsonl#L36) · [m-P1L-04 · 164](../../archive/swarm/methods.jsonl#L164) · [m-P1L-06 · 166](../../archive/swarm/methods.jsonl#L166)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
