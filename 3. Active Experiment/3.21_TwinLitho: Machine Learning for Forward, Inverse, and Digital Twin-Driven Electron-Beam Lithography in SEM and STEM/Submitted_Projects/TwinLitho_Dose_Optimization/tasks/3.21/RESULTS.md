# 3.21 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Nominal overlap 0.3198 to 0.9922 on 12 layouts in replay. Lovro reports 0.993 on his branch.

Targeting the development threshold improved all 12 nominal layouts. Mean dose rose 65.9% and planning took 6.67× as long, excluding training. Review 36 rejected the follow-up. Lovro’s Ours-L scored 1.000 on bowties and 0.220 under shift. His 0.959 shifted score uses an extra calibration exposure and belongs in a separate comparison. Synthetic replay scored 0.442 against 0.422 for the control and 0.415 for uniform exposure. The earlier panel did not clear the uniform comparison. Keep the control pending confirmation. Independent local replay (synthetic diagnostic). Uniform exposure beat the robust rule by 0.0614 at matched exposure. Independent synthetic check. Shifted overlap increased from 0.47484 for uniform exposure to 0.51470. A nominal dot pattern disappeared, failing the guard. Independent synthetic check. Two shifted ring layouts lost components against ration. Six more shifted masks were empty than with translations. Independent synthetic check. At matched dose, shifted overlap was 0.36807 for peaks versus 0.45395 for translations. Eight masks became empty and 129 previously covered shifted components lost all overlap. Independent synthetic replay. Fourteen shifted contacts were lost against translations. Bowtie overlap declined at equal exposure. No local transfers passed. Results matched translation, losing 123 nominal and 64 shifted contacts against ration. All 12 proposed bridge removals failed the constraints. Eight shifted layouts were empty versus five with translations.

Last review [36](../../archive/swarm/karla-reports/reviews/36.md) · negative. Earlier gain [03](../../archive/swarm/karla-reports/reviews/03.md) still stands. Credit applies only to the replayed comparison.

## Sources for this handover

[Solutions](../../tasks/3.21/solutions) · [Results](../../tasks/3.21/results) · [Research](../../tasks/3.21/research) · [Lovro](../../tasks/3.21/solutions/lovro) · [active-a notes](../../shared/active-a/BASELINE.md)

- [shared/active-a/BASELINE.md](../../shared/active-a/BASELINE.md)
- [tasks/3.21/solutions/p12_twinlitho.py](../../tasks/3.21/solutions/p12_twinlitho.py)
- [archive/swarm/karla-reports/reviews/03.md](../../archive/swarm/karla-reports/reviews/03.md)
- [archive/swarm/karla-reports/reviews/36.md](../../archive/swarm/karla-reports/reviews/36.md)
- [tasks/3.21/research/experiments/3.21-r3.md](../../tasks/3.21/research/experiments/3.21-r3.md)
- [tasks/3.21/research/zou47-audit-0158.json](../../tasks/3.21/research/zou47-audit-0158.json)
- [tasks/3.21/research/zou47-audit-0235.json](../../tasks/3.21/research/zou47-audit-0235.json)
- [tasks/3.21/research/zou47-audit-0304.json](../../tasks/3.21/research/zou47-audit-0304.json)
- [tasks/3.21/research/zou47-audit-0333.json](../../tasks/3.21/research/zou47-audit-0333.json)
- [tasks/3.21/research/zou47-audit-0407.json](../../tasks/3.21/research/zou47-audit-0407.json)
- [tasks/3.21/research/zou47-audit-0444.json](../../tasks/3.21/research/zou47-audit-0444.json)
- [tasks/3.21/research/zou47-audit-0526.json](../../tasks/3.21/research/zou47-audit-0526.json)
- [tasks/3.21/research/zou47-audit-0620.json](../../tasks/3.21/research/zou47-audit-0620.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 03 | [Local gain](../../archive/swarm/karla-reports/reviews/03.md) | [Lessons](../../archive/swarm/karla-reports/lessons/03.md) · [Transfers](../../archive/swarm/karla-reports/transfers/03.md) · [Skills](../../archive/swarm/karla-reports/skills/03.md) |
| 36 | [Negative](../../archive/swarm/karla-reports/reviews/36.md) | [Lessons](../../archive/swarm/karla-reports/lessons/36.md) · [Transfers](../../archive/swarm/karla-reports/transfers/36.md) · [Skills](../../archive/swarm/karla-reports/skills/36.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 4 | No report | [Ideas](../../tasks/3.21/research/ideas/3.21-r4.md) · [Papers](../../tasks/3.21/research/papers/3.21-r4.md) · [Plans](../../tasks/3.21/research/plans/3.21-r4.md) |
| 3 | [Experiment](../../tasks/3.21/research/experiments/3.21-r3.md) | [Ideas](../../tasks/3.21/research/ideas/3.21-r3.md) · [Methods](../../tasks/3.21/research/methods/3.21-r3.md) · [Papers](../../tasks/3.21/research/papers/3.21-r3.md) · [Plans](../../tasks/3.21/research/plans/3.21-r3.md) |
| 2 | [Experiment](../../tasks/3.21/research/experiments/3.21-r2.md) | [Ideas](../../tasks/3.21/research/ideas/3.21-r2.md) · [Methods](../../tasks/3.21/research/methods/3.21-r2.md) · [Papers](../../tasks/3.21/research/papers/3.21-r2.md) · [Plans](../../tasks/3.21/research/plans/3.21-r2.md) |
| 1 | [Experiment](../../tasks/3.21/research/experiments/3.21.md) | [Ideas](../../tasks/3.21/research/ideas/3.21.md) · [Methods](../../tasks/3.21/research/methods/3.21.md) · [Papers](../../tasks/3.21/research/papers/3.21.md) · [Plans](../../tasks/3.21/research/plans/3.21.md) |

[Recovery · 3.21-2.md](../../tasks/3.21/research/recovery/3.21-2.md)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
