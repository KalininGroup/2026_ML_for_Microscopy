# 1.8 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Karla ranked 1,252 masks across 236 cases. On the reserved subset the learned ranker reduced mean Dice loss from 0.0958 to 0.0047 across two cryoET volumes, increased loss from 0 to 0.0493 on one placenta volume, and selected 42 of 44 proofread SEM masks versus 7 of 44 for the baseline.

On WL019 the revision moved mask 020 from tenth to first, raising Dice from 0.8867 to 0.9359. Inspection of WL019 informed the rule. WL011 remained at 0.8459 against a best available 0.9119. Relative to the frozen learned ranker, Dice fell by 0.0740 on CryoET024 and 0.0983 on CryoET030. All SEM choices were preserved (42/44 reserved and 159/169 public proofread masks first). Among unlabeled volumes the first choice changed on 22/42 cryoET and 5/18 placenta cases. The mini produced four-way rankings and an inspection viewer. A risk queue surfaced 23 mistaken choices in 34 reviews versus 17.30 expected at random on the same exposed 2D cases. Actual corrections and time savings remain unmeasured. Two-box and 34-case review settings, evaluation caps, synthetic targets and the later aggregate-only scope were historical run choices. See the input audit for hosts, evidence and organizer clarifications.

[Current restart brief](../../tasks/1.8/RESTART.md) · Pre-restart review [01](../../archive/swarm/karla-reports/reviews/01.md) · local gain. Credit applies only to the replayed comparison.

## Sources for this handover

[Baseline](../../tasks/1.8/baseline) · [Solutions](../../tasks/1.8/solutions) · [Data](../../tasks/1.8/data) · [Research](../../tasks/1.8/research) · [bio-seg notes](../../shared/bio-seg/BASELINE.md)

- [tasks/1.8/RESTART.md](../../tasks/1.8/RESTART.md)
- [tasks/1.8/research/input-audit-2026-12-17.md](../../tasks/1.8/research/input-audit-2026-12-17.md)
- [shared/bio-seg/BASELINE.md](../../shared/bio-seg/BASELINE.md)
- [tasks/1.8/baseline/scripts/lamella_baseline.py](../../tasks/1.8/baseline/scripts/lamella_baseline.py)
- [archive/swarm/karla-reports/reviews/01.md](../../archive/swarm/karla-reports/reviews/01.md)
- [tasks/1.8/research/experiments/1.8-r2.md](../../tasks/1.8/research/experiments/1.8-r2.md)
- [tasks/1.8/research/experiments/1.8-r3.md](../../tasks/1.8/research/experiments/1.8-r3.md)
- [tasks/1.8/research/zou47-confirmation.json](../../tasks/1.8/research/zou47-confirmation.json)
- [tasks/1.8/research/zou47-audit-0235.json](../../tasks/1.8/research/zou47-audit-0235.json)
- [tasks/1.8/research/zou47-audit-0257.json](../../tasks/1.8/research/zou47-audit-0257.json)
- [tasks/1.8/research/zou47-audit-0333.json](../../tasks/1.8/research/zou47-audit-0333.json)
- [tasks/1.8/research/zou47-audit-0417.json](../../tasks/1.8/research/zou47-audit-0417.json)
- [tasks/1.8/research/zou47-audit-0508.json](../../tasks/1.8/research/zou47-audit-0508.json)
- [tasks/1.8/research/zou47-audit-0624.json](../../tasks/1.8/research/zou47-audit-0624.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 01 | [Local gain](../../archive/swarm/karla-reports/reviews/01.md) | [Lessons](../../archive/swarm/karla-reports/lessons/01.md) · [Transfers](../../archive/swarm/karla-reports/transfers/01.md) · [Skills](../../archive/swarm/karla-reports/skills/01.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 4 | No report | [Ideas](../../tasks/1.8/research/ideas/1.8-r4.md) · [Papers](../../tasks/1.8/research/papers/1.8-r4.md) · [Plans](../../tasks/1.8/research/plans/1.8-r4.md) |
| 3 | [Experiment](../../tasks/1.8/research/experiments/1.8-r3.md) | [Ideas](../../tasks/1.8/research/ideas/1.8-r3.md) · [Methods](../../tasks/1.8/research/methods/1.8-r3.md) · [Papers](../../tasks/1.8/research/papers/1.8-r3.md) · [Plans](../../tasks/1.8/research/plans/1.8-r3.md) |
| 2 | [Experiment](../../tasks/1.8/research/experiments/1.8-r2.md) | [Ideas](../../tasks/1.8/research/ideas/1.8-r2.md) · [Methods](../../tasks/1.8/research/methods/1.8-r2.md) · [Papers](../../tasks/1.8/research/papers/1.8-r2.md) · [Plans](../../tasks/1.8/research/plans/1.8-r2.md) |
| 1 | [Experiment](../../tasks/1.8/research/experiments/1.8.md) | [Ideas](../../tasks/1.8/research/ideas/1.8.md) · [Methods](../../tasks/1.8/research/methods/1.8.md) · [Papers](../../tasks/1.8/research/papers/1.8.md) · [Plans](../../tasks/1.8/research/plans/1.8.md) |

[Recovery · 1.8-2.md](../../tasks/1.8/research/recovery/1.8-2.md)

## Original result rows

[baseline-class_intensity_homog · 19](../../archive/swarm/results.jsonl#L19)

## Candidate methods, including untested ideas

[m-S4-02 · 62](../../archive/swarm/methods.jsonl#L62) · [m-S4-05 · 65](../../archive/swarm/methods.jsonl#L65) · [m-S4-12 · 72](../../archive/swarm/methods.jsonl#L72) · [m-S2-01 · 74](../../archive/swarm/methods.jsonl#L74) · [m-S2-02 · 75](../../archive/swarm/methods.jsonl#L75) · [m-S2-03 · 76](../../archive/swarm/methods.jsonl#L76) · [m-S2-04 · 77](../../archive/swarm/methods.jsonl#L77) · [m-S2-05 · 78](../../archive/swarm/methods.jsonl#L78) · [m-S2-06 · 79](../../archive/swarm/methods.jsonl#L79) · [m-S2-11 · 84](../../archive/swarm/methods.jsonl#L84) · [m-S2-13 · 86](../../archive/swarm/methods.jsonl#L86)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
