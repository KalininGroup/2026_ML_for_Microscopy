# 1.22 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Brass only, top-40 enrichment 1.294× → 1.376×. Polymer and wire are unevaluated.

The mixture model improved the selected set but lowered rank correlation from 0.2093 to 0.1638. A 10.0585 µm landmark discrepancy remains unresolved. Metadata alone cannot validate alignment. On 12 synthetic fields, site selection regret averaged 0.000242 against 0.000518 for clipping. The candidate won only six fields against clipping. No measured rasters were available. On the synthetic bias challenge, loop correction had 3.02 times the regret of simple line subtraction. Line subtraction itself raised clean-field height error from 0.0169 to 0.1912. Independent local replay (Synthetic time-integrated site confirmations). Merging sites gained 0.517 time-averaged confirmations on clustered fields. On dispersed fields it lost 0.085 and finished 14 sites behind thinning. Retain thinning. Independent synthetic check. The switch reduced fractional regret for the best 40 sites from 0.009933 to 0.009055 with all eight clean heights preserved. This test measures ranking separately from travel scheduling. Independent synthetic check. The switch reduced ranking regret by 8.66% on replay. The mean and height checks passed on all panels, but the replay confidence interval includes zero. Independent synthetic check. Top-40 ranking regret fell from 0.002983 to 0.001793 against the original detector. Neither gap-specific uncertainty check passed. Independent synthetic check. Top-40 regret fell from 0.003369 to 0.003266 versus transverse correction. All eight clean rankings matched. Both gap confidence tests failed. Independent synthetic replay. Common slope lowered regret by 0.000579 against line. On gapped fields the 95% difference interval ran from −0.001506 to +0.000256. Retain transverse correction. Linking reordered 13 of 24 synthetic top lists without replacing any selected site or improving regret over transverse correction. The missing-slope penalty raised synthetic top-40 regret from 0.003662 to 0.004012 versus transverse. Seven fields changed one choice each, with five losses. Heights were unchanged.

Last review [16](../../archive/swarm/karla-reports/reviews/16.md) · blocked or inconclusive.

## Sources for this handover

[Baseline](../../tasks/1.22/baseline) · [Solutions](../../tasks/1.22/solutions) · [Data](../../tasks/1.22/data) · [Research](../../tasks/1.22/research) · [data-access-b notes](../../shared/data-access-b/BASELINE.md)

- [shared/data-access-b/BASELINE.md](../../shared/data-access-b/BASELINE.md)
- [tasks/1.22/baseline/scripts/rank22.py](../../tasks/1.22/baseline/scripts/rank22.py)
- [tasks/1.22/solutions/scripts/rank22_p9.py](../../tasks/1.22/solutions/scripts/rank22_p9.py)
- [archive/swarm/results.jsonl](../../archive/swarm/results.jsonl)
- [tasks/1.22/research/experiments/1.22-r2.md](../../tasks/1.22/research/experiments/1.22-r2.md)
- [tasks/1.22/research/zou47-audit-0158.json](../../tasks/1.22/research/zou47-audit-0158.json)
- [tasks/1.22/research/zou47-audit-0224.json](../../tasks/1.22/research/zou47-audit-0224.json)
- [tasks/1.22/research/zou47-audit-0235.json](../../tasks/1.22/research/zou47-audit-0235.json)
- [tasks/1.22/research/zou47-audit-0244.json](../../tasks/1.22/research/zou47-audit-0244.json)
- [tasks/1.22/research/zou47-audit-0304.json](../../tasks/1.22/research/zou47-audit-0304.json)
- [tasks/1.22/research/zou47-audit-0328.json](../../tasks/1.22/research/zou47-audit-0328.json)
- [tasks/1.22/research/zou47-audit-0357.json](../../tasks/1.22/research/zou47-audit-0357.json)
- [tasks/1.22/research/zou47-audit-0444.json](../../tasks/1.22/research/zou47-audit-0444.json)
- [tasks/1.22/research/zou47-audit-0517.json](../../tasks/1.22/research/zou47-audit-0517.json)
- [tasks/1.22/research/zou47-audit-0616.json](../../tasks/1.22/research/zou47-audit-0616.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 16 | [Blocked or inconclusive](../../archive/swarm/karla-reports/reviews/16.md) | [Lessons](../../archive/swarm/karla-reports/lessons/16.md) · [Transfers](../../archive/swarm/karla-reports/transfers/16.md) · [Skills](../../archive/swarm/karla-reports/skills/16.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 2 | [Experiment](../../tasks/1.22/research/experiments/1.22-r2.md) | [Plans](../../tasks/1.22/research/plans/1.22-r2.md) |
| 1 | [Experiment](../../tasks/1.22/research/experiments/1.22.md) | [Ideas](../../tasks/1.22/research/ideas/1.22.md) · [Methods](../../tasks/1.22/research/methods/1.22.md) · [Papers](../../tasks/1.22/research/papers/1.22.md) · [Plans](../../tasks/1.22/research/plans/1.22.md) |

[Recovery · 1.22-2.md](../../tasks/1.22/research/recovery/1.22-2.md)

## Original result rows

[m-P9L-05 · 101](../../archive/swarm/results.jsonl#L101) · [m-P9L-06 · 102](../../archive/swarm/results.jsonl#L102) · [m-P9L-07 · 103](../../archive/swarm/results.jsonl#L103)

## Candidate methods, including untested ideas

[m-P9L-32 · 138](../../archive/swarm/methods.jsonl#L138) · [m-P9L-33 · 139](../../archive/swarm/methods.jsonl#L139) · [m-P1L-07 · 167](../../archive/swarm/methods.jsonl#L167)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
