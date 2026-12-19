# 3.12 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Level 1 replay 0.1735 single click vs 0.1367 fixed repeat

Repeating a click undid successful valve actions. A single click matched the conditional policy on binary outcomes in eight clicks versus thirteen. Frane’s development oracle reads the page structure and cannot establish a screenshot score. In offline synthetic cases, retrying after delay reduced failure from 50.0% to 37.2%. Clicks rose from 0.75 to 1.15 and duplicate deliveries reached 5%. The replay reused the same grid, limiting independence. On 4,800 synthetic scripts the new rule avoided 118 settled failures but lost 40 verified successes versus double checking. Keep the control. Independent local replay (Synthetic west layout). On a held-out layout, panel recovery cut misses from 60% to 40% at equal action cost without wrong clicks. This test covers a subset of possible layouts. Independent synthetic check. Retrying early added 30 failures, 53 false claims and 136 clicks against delayed retry. Independent synthetic check. Matching early verification within nine ticks forces at least 650 delayed failures on these paired scripts. That exceeds the later control’s 518 total failures. A later observation changes the task. Independent synthetic check. One extra observation verified all 192 clean dropped actions versus zero at nine ticks. Both versions had 516 settled failures on the same 2,560 scripts. The extra observation changes the deadline. The nine-tick result stands. Independent synthetic check. At tick ten the policy used 55 extra actions for 55 fewer settled failures. Verified active drops fell from 388 to 357 of 960. The advantage disappeared at equal action sequences for settled failures. The nine-tick result stands. Independent synthetic replay. At the ten-tick diagnostic deadline, checking the history reduced false claims from 221 to 195 but verified 363 active drops instead of 403. Both used 2,795 actions and had 527 settled failures. In the synthetic ten-tick replay, full history cut false claims from 213 to 195 but lost 48 confirmed recoveries. With actions fixed across all three panels, preserving each required verification forces at least 598 false claims versus 584 for full history. Both synthetic ten-tick rules made 226 false claims. Preserving all required verifications on the same histories forces at least 217 with the second readout fixed, or 194 with both free. Saved histories force 612 or 664 false claims against 586.

Last review [02](../../archive/swarm/karla-reports/reviews/02.md) · local gain. Credit applies only to the replayed comparison.

## Sources for this handover

[Baseline](../../tasks/3.12/baseline) · [Solutions](../../tasks/3.12/solutions) · [Results](../../tasks/3.12/results) · [Research](../../tasks/3.12/research) · [Frane](../../tasks/3.12/solutions/frane) · [mlm3-agents notes](../../shared/mlm3-agents/BASELINE.md)

- [shared/mlm3-agents/BASELINE.md](../../shared/mlm3-agents/BASELINE.md)
- [shared/agents-f1/README.md](../../shared/agents-f1/README.md)
- [tasks/3.12/solutions/frane/agent.py](../../tasks/3.12/solutions/frane/agent.py)
- [archive/swarm/karla-reports/reviews/02.md](../../archive/swarm/karla-reports/reviews/02.md)
- [tasks/3.12/research/experiments/3.12-r3.md](../../tasks/3.12/research/experiments/3.12-r3.md)
- [tasks/3.12/solutions/frane/model/val.json](../../tasks/3.12/solutions/frane/model/val.json)
- [tasks/3.12/research/zou47-audit-0200.json](../../tasks/3.12/research/zou47-audit-0200.json)
- [tasks/3.12/research/zou47-audit-0224.json](../../tasks/3.12/research/zou47-audit-0224.json)
- [tasks/3.12/research/zou47-audit-0235.json](../../tasks/3.12/research/zou47-audit-0235.json)
- [tasks/3.12/research/zou47-audit-0244.json](../../tasks/3.12/research/zou47-audit-0244.json)
- [tasks/3.12/research/zou47-audit-0304.json](../../tasks/3.12/research/zou47-audit-0304.json)
- [tasks/3.12/research/zou47-audit-0322.json](../../tasks/3.12/research/zou47-audit-0322.json)
- [tasks/3.12/research/zou47-audit-0346.json](../../tasks/3.12/research/zou47-audit-0346.json)
- [tasks/3.12/research/zou47-audit-0424.json](../../tasks/3.12/research/zou47-audit-0424.json)
- [tasks/3.12/research/zou47-audit-0510.json](../../tasks/3.12/research/zou47-audit-0510.json)
- [tasks/3.12/research/zou47-audit-0608.json](../../tasks/3.12/research/zou47-audit-0608.json)
- [tasks/3.12/research/zou47-audit-0658.json](../../tasks/3.12/research/zou47-audit-0658.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 02 | [Local gain](../../archive/swarm/karla-reports/reviews/02.md) | [Lessons](../../archive/swarm/karla-reports/lessons/02.md) · [Transfers](../../archive/swarm/karla-reports/transfers/02.md) · [Skills](../../archive/swarm/karla-reports/skills/02.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 4 | No report | [Ideas](../../tasks/3.12/research/ideas/3.12-r4.md) · [Methods](../../tasks/3.12/research/methods/3.12-r4.md) · [Papers](../../tasks/3.12/research/papers/3.12-r4.md) · [Plans](../../tasks/3.12/research/plans/3.12-r4.md) |
| 3 | [Experiment](../../tasks/3.12/research/experiments/3.12-r3.md) | [Ideas](../../tasks/3.12/research/ideas/3.12-r3.md) · [Methods](../../tasks/3.12/research/methods/3.12-r3.md) · [Papers](../../tasks/3.12/research/papers/3.12-r3.md) · [Plans](../../tasks/3.12/research/plans/3.12-r3.md) |
| 2 | [Experiment](../../tasks/3.12/research/experiments/3.12-r2.md) | [Ideas](../../tasks/3.12/research/ideas/3.12-r2.md) · [Methods](../../tasks/3.12/research/methods/3.12-r2.md) · [Papers](../../tasks/3.12/research/papers/3.12-r2.md) · [Plans](../../tasks/3.12/research/plans/3.12-r2.md) |
| 1 | [Experiment](../../tasks/3.12/research/experiments/3.12.md) | [Ideas](../../tasks/3.12/research/ideas/3.12.md) · [Methods](../../tasks/3.12/research/methods/3.12.md) · [Papers](../../tasks/3.12/research/papers/3.12.md) · [Plans](../../tasks/3.12/research/plans/3.12.md) |

## Candidate methods, including untested ideas

[m-S3-01 · 22](../../archive/swarm/methods.jsonl#L22) · [m-S3-03 · 24](../../archive/swarm/methods.jsonl#L24) · [m-S3-07 · 28](../../archive/swarm/methods.jsonl#L28) · [m-S3-08 · 29](../../archive/swarm/methods.jsonl#L29) · [m-S3-09 · 30](../../archive/swarm/methods.jsonl#L30) · [m-S3-10 · 31](../../archive/swarm/methods.jsonl#L31) · [m-S3-12 · 33](../../archive/swarm/methods.jsonl#L33) · [m-S3-15 · 36](../../archive/swarm/methods.jsonl#L36) · [m-S3-18 · 39](../../archive/swarm/methods.jsonl#L39) · [m-S4-10 · 70](../../archive/swarm/methods.jsonl#L70)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
