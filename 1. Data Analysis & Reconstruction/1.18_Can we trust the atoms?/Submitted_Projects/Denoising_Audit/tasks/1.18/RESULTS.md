# 1.18 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

At about 25% acceptance, raw/Gaussian agreement reduced failures from 82 to 2 on 4,596 new synthetic variants and from 12 to 11 on 24 accepted corrected Wei views. Full-coverage Gaussian F1 on Wei was 0.5828.

At 42 alerts on ten exposed images the combined ranking flagged five of 51 extras versus one for the frozen warning, caught 19 of 28 new misses versus all 28, and flagged 17 genuine columns versus nine. Each extra already had an unmatched raw counterpart. All four additional extras lay within a pixel of an edge and have uncertain reference status. On 94 corrected Wei views, the combined ranking flagged 165 more extras but only one more smoothing-introduced extra on net, and caught 17 fewer new misses. On the 10-image experimental replay, smoothing increased misses from 25 to 51 while reducing matched-position error from 0.4103 to 0.2609 pixels. Warnings captured all 28 new misses and one of 51 Gaussian extras. At half coverage Wei pooled failures fell from 17 to 14, with tied failure rates within all 25 strata. The independent reviewer reproduced coordinates and confidence on 34 preselected views. The earlier separate-export rule, closed real-data evaluation, fixed run allowances and tenfold recovery target were internal.

[Current restart brief](../../tasks/1.18/RESTART.md) · Pre-restart review [05](../../archive/swarm/karla-reports/reviews/05.md) · blocked or inconclusive.

## Sources for this handover

[Solutions](../../tasks/1.18/solutions) · [Research](../../tasks/1.18/research) · [dl4em notes](../../shared/dl4em/BASELINE.md)

- [tasks/1.18/RESTART.md](../../tasks/1.18/RESTART.md)
- [tasks/1.18/research/input-audit-2026-12-17.md](../../tasks/1.18/research/input-audit-2026-12-17.md)
- [shared/dl4em/BASELINE.md](../../shared/dl4em/BASELINE.md)
- [tasks/1.18/research/experiments/1.18.md](../../tasks/1.18/research/experiments/1.18.md)
- [archive/swarm/karla-reports/reviews/05.md](../../archive/swarm/karla-reports/reviews/05.md)
- [archive/swarm/DEFERRED.md](../../archive/swarm/DEFERRED.md)
- [tools/public_inputs.json](../../tools/public_inputs.json)
- [tools/verify_input.py](../../tools/verify_input.py)
- [tasks/1.18/research/zou47-audit-0158.json](../../tasks/1.18/research/zou47-audit-0158.json)
- [tasks/1.18/research/zou47-audit-0224.json](../../tasks/1.18/research/zou47-audit-0224.json)
- [tasks/1.18/research/zou47-audit-0244.json](../../tasks/1.18/research/zou47-audit-0244.json)
- [tasks/1.18/research/zou47-audit-0304.json](../../tasks/1.18/research/zou47-audit-0304.json)
- [tasks/1.18/research/zou47-audit-0333.json](../../tasks/1.18/research/zou47-audit-0333.json)
- [tasks/1.18/research/zou47-audit-0413.json](../../tasks/1.18/research/zou47-audit-0413.json)
- [tasks/1.18/research/zou47-audit-0517.json](../../tasks/1.18/research/zou47-audit-0517.json)
- [tasks/1.18/research/zou47-audit-0620.json](../../tasks/1.18/research/zou47-audit-0620.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 05 | [Blocked or inconclusive](../../archive/swarm/karla-reports/reviews/05.md) | [Lessons](../../archive/swarm/karla-reports/lessons/05.md) · [Transfers](../../archive/swarm/karla-reports/transfers/05.md) · [Skills](../../archive/swarm/karla-reports/skills/05.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 1 | [Experiment](../../tasks/1.18/research/experiments/1.18.md) | [Ideas](../../tasks/1.18/research/ideas/1.18.md) · [Methods](../../tasks/1.18/research/methods/1.18.md) · [Papers](../../tasks/1.18/research/papers/1.18.md) · [Plans](../../tasks/1.18/research/plans/1.18.md) |

## Candidate methods, including untested ideas

[m-S6-01 · 41](../../archive/swarm/methods.jsonl#L41) · [m-S6-02 · 42](../../archive/swarm/methods.jsonl#L42) · [m-S6-07 · 47](../../archive/swarm/methods.jsonl#L47) · [m-S6-18 · 58](../../archive/swarm/methods.jsonl#L58) · [m-S6-20 · 60](../../archive/swarm/methods.jsonl#L60) · [m-P7L-11 · 120](../../archive/swarm/methods.jsonl#L120) · [m-P7L-12 · 121](../../archive/swarm/methods.jsonl#L121) · [m-P1L-09 · 169](../../archive/swarm/methods.jsonl#L169)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
