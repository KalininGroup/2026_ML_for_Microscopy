# 3.13 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Frane 0.934 on seeds 201–210 (48/50), 0.905 on 1–3. Earlier speed gain independently replayed.

All five logged skills reproduce 48/50 and 0.934219. On the same images, a post hoc raster threshold of 0.3 instead of 0.2 gives 49/50 and 0.953124 at the recorded times. Seed 201 clears the count tolerance by only 0.58 percentage points. Particle seed 203 still fails. Calibration reset and starting coordinates require a new twin replay. An independent speed comparison covered only the earlier autofocus method. One lost pass erased its time advantage. Earlier comparisons are retained in research/history-1217.json.

Last review [01](../../archive/swarm/karla-reports/reviews/01.md) · local gain. Credit applies only to the replayed comparison.

## Sources for this handover

[Solutions](../../tasks/3.13/solutions) · [Results](../../tasks/3.13/results) · [Research](../../tasks/3.13/research) · [Frane](../../tasks/3.13/solutions/frane) · [Lovro](../../tasks/3.13/solutions/lovro) · [mlm3-agents notes](../../shared/mlm3-agents/BASELINE.md)

- [shared/mlm3-agents/BASELINE.md](../../shared/mlm3-agents/BASELINE.md)
- [tasks/3.13/solutions/frane/README.md](../../tasks/3.13/solutions/frane/README.md)
- [tasks/3.13/solutions/frane/factory.py](../../tasks/3.13/solutions/frane/factory.py)
- [tasks/3.13/solutions/frane/logs/default_seeds.txt](../../tasks/3.13/solutions/frane/logs/default_seeds.txt)
- [tasks/3.13/solutions/frane/logs/heldout_201_210.txt](../../tasks/3.13/solutions/frane/logs/heldout_201_210.txt)
- [archive/swarm/results.jsonl](../../archive/swarm/results.jsonl)
- [archive/swarm/karla-reports/reviews/01.md](../../archive/swarm/karla-reports/reviews/01.md)
- [tasks/3.13/solutions/frane/skills/result.json](../../tasks/3.13/solutions/frane/skills/result.json)
- [tasks/3.13/research/zou47-audit-0200.json](../../tasks/3.13/research/zou47-audit-0200.json)
- [tasks/3.13/research/zou47-audit-0224.json](../../tasks/3.13/research/zou47-audit-0224.json)
- [tasks/3.13/research/zou47-audit-0235.json](../../tasks/3.13/research/zou47-audit-0235.json)
- [tasks/3.13/research/zou47-audit-0244.json](../../tasks/3.13/research/zou47-audit-0244.json)
- [tasks/3.13/research/zou47-audit-0304.json](../../tasks/3.13/research/zou47-audit-0304.json)
- [tasks/3.13/research/zou47-audit-0322.json](../../tasks/3.13/research/zou47-audit-0322.json)
- [tasks/3.13/research/zou47-audit-0346.json](../../tasks/3.13/research/zou47-audit-0346.json)
- [tasks/3.13/research/zou47-audit-0424.json](../../tasks/3.13/research/zou47-audit-0424.json)
- [tasks/3.13/research/zou47-audit-0510.json](../../tasks/3.13/research/zou47-audit-0510.json)
- [tasks/3.13/research/zou47-audit-0608.json](../../tasks/3.13/research/zou47-audit-0608.json)
- [tasks/3.13/research/zou47-audit-0658.json](../../tasks/3.13/research/zou47-audit-0658.json)
- [tasks/3.13/research/replay_1217.py](../../tasks/3.13/research/replay_1217.py)
- [tasks/3.13/research/history-1217.json](../../tasks/3.13/research/history-1217.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 01 | [Local gain](../../archive/swarm/karla-reports/reviews/01.md) | [Lessons](../../archive/swarm/karla-reports/lessons/01.md) · [Transfers](../../archive/swarm/karla-reports/transfers/01.md) · [Skills](../../archive/swarm/karla-reports/skills/01.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 3 | [Experiment](../../tasks/3.13/research/experiments/3.13-r3.md) | [Ideas](../../tasks/3.13/research/ideas/3.13-r3.md) · [Methods](../../tasks/3.13/research/methods/3.13-r3.md) · [Papers](../../tasks/3.13/research/papers/3.13-r3.md) · [Plans](../../tasks/3.13/research/plans/3.13-r3.md) |
| 2 | [Experiment](../../tasks/3.13/research/experiments/3.13-r2.md) | [Ideas](../../tasks/3.13/research/ideas/3.13-r2.md) · [Methods](../../tasks/3.13/research/methods/3.13-r2.md) · [Papers](../../tasks/3.13/research/papers/3.13-r2.md) · [Plans](../../tasks/3.13/research/plans/3.13-r2.md) |
| 1 | [Experiment](../../tasks/3.13/research/experiments/3.13.md) | [Ideas](../../tasks/3.13/research/ideas/3.13.md) · [Methods](../../tasks/3.13/research/methods/3.13.md) · [Papers](../../tasks/3.13/research/papers/3.13.md) · [Plans](../../tasks/3.13/research/plans/3.13.md) |

## Original result rows

[factory313_default · 124](../../archive/swarm/results.jsonl#L124) · [factory313_heldout · 125](../../archive/swarm/results.jsonl#L125)

## Candidate methods, including untested ideas

[m-S3-01 · 22](../../archive/swarm/methods.jsonl#L22) · [m-S3-02 · 23](../../archive/swarm/methods.jsonl#L23) · [m-S3-03 · 24](../../archive/swarm/methods.jsonl#L24) · [m-S3-04 · 25](../../archive/swarm/methods.jsonl#L25) · [m-S3-05 · 26](../../archive/swarm/methods.jsonl#L26) · [m-S3-06 · 27](../../archive/swarm/methods.jsonl#L27) · [m-S3-07 · 28](../../archive/swarm/methods.jsonl#L28) · [m-S3-11 · 32](../../archive/swarm/methods.jsonl#L32) · [m-S3-12 · 33](../../archive/swarm/methods.jsonl#L33) · [m-S3-17 · 38](../../archive/swarm/methods.jsonl#L38) · [m-S3-19 · 40](../../archive/swarm/methods.jsonl#L40) · [m-S4-10 · 70](../../archive/swarm/methods.jsonl#L70) · [m-S4-13 · 73](../../archive/swarm/methods.jsonl#L73)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
