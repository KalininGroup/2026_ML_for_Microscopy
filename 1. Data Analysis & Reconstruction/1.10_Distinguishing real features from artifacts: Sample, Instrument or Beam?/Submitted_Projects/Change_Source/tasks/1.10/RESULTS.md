# 1.10 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

30 labelled series, 51.2 → 58.0 verified. Guard reached 65.9 in a preliminary comparison. Lovro’s thresholds score 90.7 (27/30) under leave-one-out, against 30/30 in sample.

Material constraints recovered three cases without losses. Guard gained one net hit over that rule but regressed on ice. On identical inputs, leave-one-out flips only the three instrument cases whose criterion has one or two dev examples (017, 045, 055); no sample or beam call flips. Guard’s nine errors, rebuilt uniquely from the review case IDs, are correct in both of Lovro’s variants. The apoferritin step exclusion and the ice dose limit were set on dev and are not covered, so 90.7 is an upper estimate. Not independently reviewed. On synthetic weakened-column sequences the stationary detector made zero errors in 432 sequences versus 18 for the step rule. The moving control made the same decisions as the step rule. Independent local replay (synthetic diagnostic). Nine false calls ruled out adaptive scaling. Independent synthetic check. Fixed scanning failed the earlier checks and timed out on replay. The remaining registration method missed 79 faults and raised six false alarms. Independent synthetic check. Overlap cut total errors from 96 to 11 of 432 against the fixed scan. Missed faults increased from four to eight. Keep the existing control. Independent synthetic check. The single-frame rule recovered one three-frame fault at the cost of 12 additional false calls. Both methods missed four of 24 single-frame faults. Independent synthetic check. Splitting rows reduced missed faults from five to three of 144. False calls increased from six to thirteen of 288. Keep overlap. Independent synthetic replay. Flanking correction prevented one single-frame miss against overlap but increased false calls from six to 17 of 288. All false calls came from sample stacks. Synthetic replay. Conditional screening missed six of 24 single faults, tying overlap. Total misses fell from eight to seven while false calls rose from four to six of 288. Synthetic replay. Temporal screening rescued three faults against overlap but increased false calls from seven to twelve in 432 stacks. Parity matched overlap on all 432 stacks, including six false calls and nine misses. No faults were rescued.

Last review [10](../../archive/swarm/karla-reports/reviews/10.md) · local gain. Credit applies only to the replayed comparison.

## Sources for this handover

[Baseline](../../tasks/1.10/baseline) · [Solutions](../../tasks/1.10/solutions) · [Results](../../tasks/1.10/results) · [Research](../../tasks/1.10/research) · [Lovro](../../tasks/1.10/solutions/lovro) · [temview notes](../../shared/temview/BASELINE.md)

- [shared/temview/BASELINE.md](../../shared/temview/BASELINE.md)
- [tasks/1.10/baseline/scripts/c5_probe.py](../../tasks/1.10/baseline/scripts/c5_probe.py)
- [archive/swarm/karla-reports/reviews/10.md](../../archive/swarm/karla-reports/reviews/10.md)
- [tasks/1.10/research/experiments/1.10-r2.md](../../tasks/1.10/research/experiments/1.10-r2.md)
- [tasks/1.10/research/experiments/1.10-r3.md](../../tasks/1.10/research/experiments/1.10-r3.md)
- [tasks/1.10/solutions/lovro/compare_rules.py](../../tasks/1.10/solutions/lovro/compare_rules.py)
- [tasks/1.10/research/zou47-audit-0158.json](../../tasks/1.10/research/zou47-audit-0158.json)
- [tasks/1.10/research/zou47-audit-0235.json](../../tasks/1.10/research/zou47-audit-0235.json)
- [tasks/1.10/research/zou47-audit-0251.json](../../tasks/1.10/research/zou47-audit-0251.json)
- [tasks/1.10/research/zou47-audit-0316.json](../../tasks/1.10/research/zou47-audit-0316.json)
- [tasks/1.10/research/zou47-audit-0328.json](../../tasks/1.10/research/zou47-audit-0328.json)
- [tasks/1.10/research/zou47-audit-0357.json](../../tasks/1.10/research/zou47-audit-0357.json)
- [tasks/1.10/research/zou47-audit-0425.json](../../tasks/1.10/research/zou47-audit-0425.json)
- [tasks/1.10/research/zou47-audit-0500.json](../../tasks/1.10/research/zou47-audit-0500.json)
- [tasks/1.10/research/zou47-audit-0534.json](../../tasks/1.10/research/zou47-audit-0534.json)
- [tasks/1.10/research/zou47-audit-0629.json](../../tasks/1.10/research/zou47-audit-0629.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 10 | [Local gain](../../archive/swarm/karla-reports/reviews/10.md) | [Lessons](../../archive/swarm/karla-reports/lessons/10.md) · [Transfers](../../archive/swarm/karla-reports/transfers/10.md) · [Skills](../../archive/swarm/karla-reports/skills/10.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 3 | [Experiment](../../tasks/1.10/research/experiments/1.10-r3.md) | [Ideas](../../tasks/1.10/research/ideas/1.10-r3.md) · [Methods](../../tasks/1.10/research/methods/1.10-r3.md) · [Papers](../../tasks/1.10/research/papers/1.10-r3.md) · [Plans](../../tasks/1.10/research/plans/1.10-r3.md) |
| 2 | [Experiment](../../tasks/1.10/research/experiments/1.10-r2.md) | [Ideas](../../tasks/1.10/research/ideas/1.10-r2.md) · [Methods](../../tasks/1.10/research/methods/1.10-r2.md) · [Papers](../../tasks/1.10/research/papers/1.10-r2.md) · [Plans](../../tasks/1.10/research/plans/1.10-r2.md) |
| 1 | [Experiment](../../tasks/1.10/research/experiments/1.10.md) | [Ideas](../../tasks/1.10/research/ideas/1.10.md) · [Methods](../../tasks/1.10/research/methods/1.10.md) · [Papers](../../tasks/1.10/research/papers/1.10.md) · [Plans](../../tasks/1.10/research/plans/1.10.md) |

[Recovery · 1.10-2.md](../../tasks/1.10/research/recovery/1.10-2.md)

## Candidate methods, including untested ideas

[m-S6-04 · 44](../../archive/swarm/methods.jsonl#L44) · [m-S6-13 · 53](../../archive/swarm/methods.jsonl#L53)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
