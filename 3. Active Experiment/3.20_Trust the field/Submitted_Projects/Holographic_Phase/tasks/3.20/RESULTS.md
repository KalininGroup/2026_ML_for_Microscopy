# 3.20 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

On 96 fresh simulator scenes the frozen rule accepted 16 correctly and zero incorrectly. Fixed averaging on the same 2,048 object and reference frames accepted 39 correctly and 57 incorrectly. The rule gave up 23 correct measurements.

With constructed stable reference bias, all 16 accepted cases failed both scalar tolerances. The first review showed identical decisions and intervals for phase errors of 0.0059 and 0.3300 rad. Experimental magnetite phase disagreement was 0.537 rad between chronological halves and 0.054 rad between odd and even frames of the same acquisition. The organizer supplied the phase tolerance and the study specified the gradient tolerances. Historical evidence: Mini and Karla replayed experimental magnetite minus stacks of 30 two-second frames. Their 15/15 split shares the same acquisition. On a synthetic panel with matched exposure and half accepted, the reference-aware policy accepted 39 wrong phase results versus 44 for noise, while a gradient comparison worsened by 53.6%. All 22 accepted invisible-bias cases failed. The internal 5% balance rule and 24-start, 90-minute allocation come from earlier experiments.

[Current restart brief](../../tasks/3.20/RESTART.md) · Pre-restart review [24](../../archive/swarm/karla-reports/reviews/24.md) · negative.

## Sources for this handover

[Solutions](../../tasks/3.20/solutions) · [Research](../../tasks/3.20/research) · [dl4em notes](../../shared/dl4em/BASELINE.md)

- [tasks/3.20/RESTART.md](../../tasks/3.20/RESTART.md)
- [shared/dl4em/BASELINE.md](../../shared/dl4em/BASELINE.md)
- [tasks/3.20/solutions/p7/holo_p7.py](../../tasks/3.20/solutions/p7/holo_p7.py)
- [archive/swarm/karla-reports/reviews/24.md](../../archive/swarm/karla-reports/reviews/24.md)
- [tasks/3.20/research/experiments/3.20-r2.md](../../tasks/3.20/research/experiments/3.20-r2.md)
- [tasks/3.20/research/experiments/3.20-r3.md](../../tasks/3.20/research/experiments/3.20-r3.md)
- [tools/public_inputs.json](../../tools/public_inputs.json)
- [tools/verify_input.py](../../tools/verify_input.py)
- [tasks/3.20/research/zou47-audit.json](../../tasks/3.20/research/zou47-audit.json)
- [tasks/3.20/research/zou47-replay.json](../../tasks/3.20/research/zou47-replay.json)
- [tasks/3.20/research/zou47-audit-0158.json](../../tasks/3.20/research/zou47-audit-0158.json)
- [tasks/3.20/research/zou47-audit-0235.json](../../tasks/3.20/research/zou47-audit-0235.json)
- [tasks/3.20/research/zou47-audit-0244.json](../../tasks/3.20/research/zou47-audit-0244.json)
- [tasks/3.20/research/zou47-audit-0257.json](../../tasks/3.20/research/zou47-audit-0257.json)
- [tasks/3.20/research/zou47-audit-0304.json](../../tasks/3.20/research/zou47-audit-0304.json)
- [tasks/3.20/research/zou47-audit-0328.json](../../tasks/3.20/research/zou47-audit-0328.json)
- [tasks/3.20/research/zou47-audit-0333.json](../../tasks/3.20/research/zou47-audit-0333.json)
- [tasks/3.20/research/zou47-audit-0346.json](../../tasks/3.20/research/zou47-audit-0346.json)
- [tasks/3.20/research/zou47-audit-0413.json](../../tasks/3.20/research/zou47-audit-0413.json)
- [tasks/3.20/research/zou47-audit-0417.json](../../tasks/3.20/research/zou47-audit-0417.json)
- [tasks/3.20/research/zou47-audit-0444.json](../../tasks/3.20/research/zou47-audit-0444.json)
- [tasks/3.20/research/zou47-audit-0508.json](../../tasks/3.20/research/zou47-audit-0508.json)
- [tasks/3.20/research/zou47-audit-0526.json](../../tasks/3.20/research/zou47-audit-0526.json)
- [tasks/3.20/research/zou47-audit-0604.json](../../tasks/3.20/research/zou47-audit-0604.json)
- [tasks/3.20/research/zou47-audit-0624.json](../../tasks/3.20/research/zou47-audit-0624.json)
- [tasks/3.20/research/zou47-audit-0646.json](../../tasks/3.20/research/zou47-audit-0646.json)
- [tasks/3.20/research/public-1217/evidence.json](../../tasks/3.20/research/public-1217/evidence.json)
- [tasks/3.20/research/public-1217/phase_replay.py](../../tasks/3.20/research/public-1217/phase_replay.py)
- [tasks/3.20/research/public-1217/dm4.py](../../tasks/3.20/research/public-1217/dm4.py)
- [tasks/3.20/solutions/reliability/README.md](../../tasks/3.20/solutions/reliability/README.md)
- [tasks/3.20/solutions/reliability/review.json](../../tasks/3.20/solutions/reliability/review.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 05 | [Blocked or inconclusive](../../archive/swarm/karla-reports/reviews/05.md) | [Lessons](../../archive/swarm/karla-reports/lessons/05.md) · [Transfers](../../archive/swarm/karla-reports/transfers/05.md) · [Skills](../../archive/swarm/karla-reports/skills/05.md) |
| 24 | [Negative](../../archive/swarm/karla-reports/reviews/24.md) | [Lessons](../../archive/swarm/karla-reports/lessons/24.md) · [Transfers](../../archive/swarm/karla-reports/transfers/24.md) · [Skills](../../archive/swarm/karla-reports/skills/24.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 3 | [Experiment](../../tasks/3.20/research/experiments/3.20-r3.md) | [Ideas](../../tasks/3.20/research/ideas/3.20-r3.md) · [Methods](../../tasks/3.20/research/methods/3.20-r3.md) · [Papers](../../tasks/3.20/research/papers/3.20-r3.md) · [Plans](../../tasks/3.20/research/plans/3.20-r3.md) |
| 2 | [Experiment](../../tasks/3.20/research/experiments/3.20-r2.md) | [Ideas](../../tasks/3.20/research/ideas/3.20-r2.md) · [Methods](../../tasks/3.20/research/methods/3.20-r2.md) · [Papers](../../tasks/3.20/research/papers/3.20-r2.md) · [Plans](../../tasks/3.20/research/plans/3.20-r2.md) |
| 1 | [Experiment](../../tasks/3.20/research/experiments/3.20.md) | [Ideas](../../tasks/3.20/research/ideas/3.20.md) · [Methods](../../tasks/3.20/research/methods/3.20.md) · [Papers](../../tasks/3.20/research/papers/3.20.md) · [Plans](../../tasks/3.20/research/plans/3.20.md) |

[Recovery · 3.20-2.md](../../tasks/3.20/research/recovery/3.20-2.md)

[Recovery · 3.20-3.md](../../tasks/3.20/research/recovery/3.20-3.md)

## Candidate methods, including untested ideas

[m-S6-01 · 41](../../archive/swarm/methods.jsonl#L41) · [m-S6-02 · 42](../../archive/swarm/methods.jsonl#L42) · [m-S6-03 · 43](../../archive/swarm/methods.jsonl#L43) · [m-S6-07 · 47](../../archive/swarm/methods.jsonl#L47) · [m-S6-20 · 60](../../archive/swarm/methods.jsonl#L60) · [m-P7L-03 · 112](../../archive/swarm/methods.jsonl#L112) · [m-P7L-04 · 113](../../archive/swarm/methods.jsonl#L113) · [m-P7L-05 · 114](../../archive/swarm/methods.jsonl#L114) · [m-P7L-10 · 119](../../archive/swarm/methods.jsonl#L119)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
