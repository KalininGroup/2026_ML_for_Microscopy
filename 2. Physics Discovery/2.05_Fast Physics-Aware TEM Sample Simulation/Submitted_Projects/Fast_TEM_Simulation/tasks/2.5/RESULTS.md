# 2.5 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Frozen generator scored 0.39803 on 170 released frames across 17 specimens, gaining 0.06722 over the fixed full-frame baseline with one reserved realization per specimen. On fresh organizer CLI simulations the generator scored 0.3847 versus 0.3426. Both evaluations were private.

Object resolution improved for seven of 14 applicable types, tied for six and fell slightly for silver nanoprisms. Across ten FeOx object windows the median resolution cutoff rose from 0.0566 to 3.0725 inverse nm. Seams crossed the threshold on 23 replay frames versus 19 for the baseline. Median end-to-end generator time was 11.34 s versus 53.24 s for multislice. Median paired speedup was 2.06×. Peak generator CUDA allocation was 0.336 GB. The secondary cubic baseline gained zero on 17 local simulator cases. Historical context: Earlier Karla and Slavica experiments used local simulation, four film-only calibration patches and synthetic controls. Full-frame 0.33875 versus tapered 0.33862 established no object-resolution gain. The old CPU limits, GPU restriction and four-patch scope were internal. The earlier conclusion that NOMAD files were inaccessible is superseded.

[Current restart brief](../../tasks/2.5/RESTART.md) · Pre-restart review [38](../../archive/swarm/karla-reports/reviews/38.md) · negative. Earlier gain [06](../../archive/swarm/karla-reports/reviews/06.md) still stands. Credit applies only to the replayed comparison.

## Sources for this handover

[Data](../../tasks/2.5/data) · [Research](../../tasks/2.5/research) · [mlm3-physics notes](../../shared/mlm3-physics/BASELINE.md)

- [tasks/2.5/RESTART.md](../../tasks/2.5/RESTART.md)
- [shared/mlm3-physics/BASELINE.md](../../shared/mlm3-physics/BASELINE.md)
- [archive/swarm/karla-reports/reviews/06.md](../../archive/swarm/karla-reports/reviews/06.md)
- [archive/swarm/karla-reports/reviews/38.md](../../archive/swarm/karla-reports/reviews/38.md)
- [tasks/2.5/research/experiments/2.5-r3.md](../../tasks/2.5/research/experiments/2.5-r3.md)
- [tasks/2.5/research/experiments/2.5-r4.md](../../tasks/2.5/research/experiments/2.5-r4.md)
- [archive/swarm/karla-reports/Selection.md](../../archive/swarm/karla-reports/Selection.md)
- [tasks/2.5/research/zou47-audit-0235.json](../../tasks/2.5/research/zou47-audit-0235.json)
- [tasks/2.5/research/zou47-audit-0257.json](../../tasks/2.5/research/zou47-audit-0257.json)
- [tasks/2.5/research/zou47-audit-0328.json](../../tasks/2.5/research/zou47-audit-0328.json)
- [tasks/2.5/research/zou47-audit-0401.json](../../tasks/2.5/research/zou47-audit-0401.json)
- [tasks/2.5/research/zou47-audit-0435.json](../../tasks/2.5/research/zou47-audit-0435.json)
- [tasks/2.5/research/zou47-audit-0517.json](../../tasks/2.5/research/zou47-audit-0517.json)
- [tasks/2.5/research/zou47-audit-0604.json](../../tasks/2.5/research/zou47-audit-0604.json)
- [tasks/2.5/research/zou47-audit-0652.json](../../tasks/2.5/research/zou47-audit-0652.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 06 | [Local gain](../../archive/swarm/karla-reports/reviews/06.md) | [Lessons](../../archive/swarm/karla-reports/lessons/06.md) · [Transfers](../../archive/swarm/karla-reports/transfers/06.md) · [Skills](../../archive/swarm/karla-reports/skills/06.md) |
| 38 | [Negative](../../archive/swarm/karla-reports/reviews/38.md) | [Lessons](../../archive/swarm/karla-reports/lessons/38.md) · [Transfers](../../archive/swarm/karla-reports/transfers/38.md) · [Skills](../../archive/swarm/karla-reports/skills/38.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 5 | No report | [Ideas](../../tasks/2.5/research/ideas/2.5-r5.md) · [Papers](../../tasks/2.5/research/papers/2.5-r5.md) · [Plans](../../tasks/2.5/research/plans/2.5-r5.md) |
| 4 | [Experiment](../../tasks/2.5/research/experiments/2.5-r4.md) | [Ideas](../../tasks/2.5/research/ideas/2.5-r4.md) · [Methods](../../tasks/2.5/research/methods/2.5-r4.md) · [Papers](../../tasks/2.5/research/papers/2.5-r4.md) · [Plans](../../tasks/2.5/research/plans/2.5-r4.md) |
| 3 | [Experiment](../../tasks/2.5/research/experiments/2.5-r3.md) | [Ideas](../../tasks/2.5/research/ideas/2.5-r3.md) · [Methods](../../tasks/2.5/research/methods/2.5-r3.md) · [Papers](../../tasks/2.5/research/papers/2.5-r3.md) · [Plans](../../tasks/2.5/research/plans/2.5-r3.md) |
| 2 | [Experiment](../../tasks/2.5/research/experiments/2.5-r2.md) | [Ideas](../../tasks/2.5/research/ideas/2.5-r2.md) · [Methods](../../tasks/2.5/research/methods/2.5-r2.md) · [Papers](../../tasks/2.5/research/papers/2.5-r2.md) · [Plans](../../tasks/2.5/research/plans/2.5-r2.md) |
| 1 | [Experiment](../../tasks/2.5/research/experiments/2.5.md) | [Ideas](../../tasks/2.5/research/ideas/2.5.md) · [Methods](../../tasks/2.5/research/methods/2.5.md) · [Papers](../../tasks/2.5/research/papers/2.5.md) · [Plans](../../tasks/2.5/research/plans/2.5.md) |

[Recovery · 2.5-2.md](../../tasks/2.5/research/recovery/2.5-2.md)

[Recovery · 2.5-3.md](../../tasks/2.5/research/recovery/2.5-3.md)

## Candidate methods, including untested ideas

[m-S1-15 · 15](../../archive/swarm/methods.jsonl#L15) · [m-S1-16 · 16](../../archive/swarm/methods.jsonl#L16)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
