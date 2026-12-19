# 2.7 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

0/30 paired simulations passed both criteria. Correcting force worsened height error on 29 pairs.

The correction lowered mean peak excess from 0.933 to 0.911 nN but raised mean height error from 0.034 to 0.059 nm. Each of ten seeds contributes three related observations. On four new synthetic surfaces, previous-row feedback reduced height error from 0.1250 to 0.0663 nm against equal-gain feedback. Mean peak force excess rose from 0.2404 to 0.2471 nN. The blend gave 0.0670 nm and 0.2391 nN. On nine synthetic surfaces, memory reduced height error from 0.09285 to 0.05041 nm versus slope. Two tilt settings increased peak force. Independent synthetic check. First-line prediction lost to memory on all eight seeds. Peak force rose on 12 of 16 tilt settings. Independent synthetic check. The bounded predictor produced no output after a connection timeout on charge 1761. No replay score is available for that arm. Identical histories on 24 smooth and jump pairs imply first-line and full-image error floors of 0.018512 and 0.005344 nm. Both exceed the tenfold targets. In synthetic replay stiffness improved visible-jump height error by a factor of 1.23. Peak force rose in five of 24 tilted settings against bounded control. The masked first-sample floor exceeded the tenfold target. Independent synthetic replay. Height error improved 1.181×. Against detection alone the pause raised peak force on all eight tilted immediate releases and none of eight persistent jumps. Synthetic replay. Half correction raised mean absolute force error on all 24 visible tilted jumps against pause. Projection improved first-line height but lost full-scan accuracy at every visible duration versus pause. Force error increased in 21 of 24 tilted cases.

Last review [22](../../archive/swarm/karla-reports/reviews/22.md) · negative.

## Sources for this handover

[Baseline](../../tasks/2.7/baseline) · [Research](../../tasks/2.7/research) · [physics-b notes](../../shared/physics-b/BASELINE.md)

- [shared/physics-b/BASELINE.md](../../shared/physics-b/BASELINE.md)
- [tasks/2.7/baseline/src/t27_afm_twin.py](../../tasks/2.7/baseline/src/t27_afm_twin.py)
- [archive/swarm/karla-reports/reviews/22.md](../../archive/swarm/karla-reports/reviews/22.md)
- [tasks/2.7/research/experiments/2.7-r2.md](../../tasks/2.7/research/experiments/2.7-r2.md)
- [tasks/2.7/research/zou47-replay.json](../../tasks/2.7/research/zou47-replay.json)
- [tasks/2.7/research/zou47-audit-0224.json](../../tasks/2.7/research/zou47-audit-0224.json)
- [tasks/2.7/research/zou47-audit-0244.json](../../tasks/2.7/research/zou47-audit-0244.json)
- [tasks/2.7/research/zou47-audit-0325.json](../../tasks/2.7/research/zou47-audit-0325.json)
- [tasks/2.7/research/zou47-audit-0401.json](../../tasks/2.7/research/zou47-audit-0401.json)
- [tasks/2.7/research/zou47-audit-0444.json](../../tasks/2.7/research/zou47-audit-0444.json)
- [tasks/2.7/research/zou47-audit-0539.json](../../tasks/2.7/research/zou47-audit-0539.json)
- [tasks/2.7/research/zou47-audit-0629.json](../../tasks/2.7/research/zou47-audit-0629.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 22 | [Negative](../../archive/swarm/karla-reports/reviews/22.md) | [Lessons](../../archive/swarm/karla-reports/lessons/22.md) · [Transfers](../../archive/swarm/karla-reports/transfers/22.md) · [Skills](../../archive/swarm/karla-reports/skills/22.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 2 | [Experiment](../../tasks/2.7/research/experiments/2.7-r2.md) | [Ideas](../../tasks/2.7/research/ideas/2.7-r2.md) · [Methods](../../tasks/2.7/research/methods/2.7-r2.md) · [Papers](../../tasks/2.7/research/papers/2.7-r2.md) · [Plans](../../tasks/2.7/research/plans/2.7-r2.md) |
| 1 | [Experiment](../../tasks/2.7/research/experiments/2.7.md) | [Ideas](../../tasks/2.7/research/ideas/2.7.md) · [Methods](../../tasks/2.7/research/methods/2.7.md) · [Papers](../../tasks/2.7/research/papers/2.7.md) · [Plans](../../tasks/2.7/research/plans/2.7.md) |

[Recovery · 2.7-2.md](../../tasks/2.7/research/recovery/2.7-2.md)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
