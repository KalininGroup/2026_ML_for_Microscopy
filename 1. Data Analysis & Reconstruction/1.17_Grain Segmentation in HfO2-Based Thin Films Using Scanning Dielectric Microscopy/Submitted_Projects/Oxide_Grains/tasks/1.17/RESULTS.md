# 1.17 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

No stability wins across nine fields. Grain accuracy remains unknown.

Height-only segmentation counted about 205 to 223 grains per field. Similar counts on randomized images undermine that interpretation. Independent replay reproduced the masks but found no reliable benefit from adding dielectric contrast. Synthetic partition error fell from 0.183 to 0.121 against unaligned fusion. The alignment undid the generator shift. An exploratory grain-size distribution check worsened against height alone. On 24 synthetic fields, guarded fusion lowered partition error from 0.2335 to 0.1928. It lost on all eight weak-streak fields. Independent synthetic check. Partition loss fell from 0.191726 to 0.170552 but weak streaks regressed. Retain the control. Independent synthetic check. Expansion changed nine pixels. Partitioning worsened on all eight high-noise fields. Independent synthetic check. Partition loss fell from 0.256440 for height to 0.254229. The paired interval included zero and diameter accuracy regressed against curvature. Independent synthetic check. Mean count error fell from 11.25 to 8.71 grains and diameter distance fell from 1.336 to 1.141 px. Partition loss increased from 0.23983 to 0.24193. Independent synthetic replay. Combined pruning and splitting reduced grain count error from 10.875 to 8.208 but raised partition error from 0.237124 to 0.238355. Pruning alone scored 0.236494. Pruning at high noise and ridge checks at low noise passed synthetic replay. Each had failed an earlier panel. Shared contrast slightly reduced synthetic partition loss versus pruning. Counts and diameters worsened versus ridge at both noise levels.

Last review [28](../../archive/swarm/karla-reports/reviews/28.md) · blocked or inconclusive.

## Sources for this handover

[Baseline](../../tasks/1.17/baseline) · [Solutions](../../tasks/1.17/solutions) · [Data](../../tasks/1.17/data) · [Research](../../tasks/1.17/research) · [data-access-a notes](../../shared/data-access-a/BASELINE.md)

- [shared/data-access-a/BASELINE.md](../../shared/data-access-a/BASELINE.md)
- [tasks/1.17/baseline/park.py](../../tasks/1.17/baseline/park.py)
- [tasks/1.17/baseline/seg117.py](../../tasks/1.17/baseline/seg117.py)
- [tasks/1.17/baseline/sweep117.py](../../tasks/1.17/baseline/sweep117.py)
- [archive/swarm/karla-reports/reviews/28.md](../../archive/swarm/karla-reports/reviews/28.md)
- [tasks/1.17/research/zou47-audit-0158.json](../../tasks/1.17/research/zou47-audit-0158.json)
- [tasks/1.17/research/zou47-audit-0224.json](../../tasks/1.17/research/zou47-audit-0224.json)
- [tasks/1.17/research/zou47-audit-0244.json](../../tasks/1.17/research/zou47-audit-0244.json)
- [tasks/1.17/research/zou47-audit-0304.json](../../tasks/1.17/research/zou47-audit-0304.json)
- [tasks/1.17/research/zou47-audit-0328.json](../../tasks/1.17/research/zou47-audit-0328.json)
- [tasks/1.17/research/zou47-audit-0357.json](../../tasks/1.17/research/zou47-audit-0357.json)
- [tasks/1.17/research/zou47-audit-0444.json](../../tasks/1.17/research/zou47-audit-0444.json)
- [tasks/1.17/research/zou47-audit-0517.json](../../tasks/1.17/research/zou47-audit-0517.json)
- [tasks/1.17/research/zou47-audit-0616.json](../../tasks/1.17/research/zou47-audit-0616.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 28 | [Blocked or inconclusive](../../archive/swarm/karla-reports/reviews/28.md) | [Lessons](../../archive/swarm/karla-reports/lessons/28.md) · [Transfers](../../archive/swarm/karla-reports/transfers/28.md) · [Skills](../../archive/swarm/karla-reports/skills/28.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 1 | [Experiment](../../tasks/1.17/research/experiments/1.17.md) | [Ideas](../../tasks/1.17/research/ideas/1.17.md) · [Methods](../../tasks/1.17/research/methods/1.17.md) · [Papers](../../tasks/1.17/research/papers/1.17.md) · [Plans](../../tasks/1.17/research/plans/1.17.md) |

## Candidate methods, including untested ideas

[m-S6-06 · 46](../../archive/swarm/methods.jsonl#L46) · [m-S2-07 · 80](../../archive/swarm/methods.jsonl#L80) · [m-S2-19 · 92](../../archive/swarm/methods.jsonl#L92) · [m-S2-20 · 93](../../archive/swarm/methods.jsonl#L93) · [m-S2-22 · 95](../../archive/swarm/methods.jsonl#L95) · [m-P9L-20 · 126](../../archive/swarm/methods.jsonl#L126) · [m-P9L-21 · 127](../../archive/swarm/methods.jsonl#L127) · [m-P9L-22 · 128](../../archive/swarm/methods.jsonl#L128) · [m-P9L-29 · 135](../../archive/swarm/methods.jsonl#L135) · [m-P9L-31 · 137](../../archive/swarm/methods.jsonl#L137)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
