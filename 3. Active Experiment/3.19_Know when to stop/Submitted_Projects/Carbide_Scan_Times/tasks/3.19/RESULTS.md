# 3.19 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Frane’s rule accepted 10/12. Error 1.68 percentage points, zero wrong accepts, 3.91M cost per region.

Reweighting four predictors by consistency across zooms reduced saved single-view error from 2.397 to 2.168 percentage points at 0.419M cost, with 0 versus 1 wrong stop in 12. The worst error reached 4.933. Excluding AsCast Detail Nital reverses the mean gain. Treat this as a retrospective comparison on three exposed specimens. The high-dwell control scored 1.62 at 10.91M cost. The decision rule was selected after inspecting errors. Shared bias across predictors persists. Earlier comparisons are retained in research/history-1217.json.

Last review [02](../../archive/swarm/karla-reports/reviews/02.md) · blocked or inconclusive.

## Sources for this handover

[Solutions](../../tasks/3.19/solutions) · [Research](../../tasks/3.19/research) · [Frane](../../tasks/3.19/solutions/frane) · [dl4em notes](../../shared/dl4em/BASELINE.md)

- [shared/dl4em/BASELINE.md](../../shared/dl4em/BASELINE.md)
- [tasks/3.19/solutions/frane/README.md](../../tasks/3.19/solutions/frane/README.md)
- [tasks/3.19/solutions/frane/policy.py](../../tasks/3.19/solutions/frane/policy.py)
- [tasks/3.19/solutions/frane/policy.json](../../tasks/3.19/solutions/frane/policy.json)
- [tasks/3.19/solutions/frane/roi_results.csv](../../tasks/3.19/solutions/frane/roi_results.csv)
- [archive/swarm/results.jsonl](../../archive/swarm/results.jsonl)
- [tasks/3.19/research/experiments/3.19-r2.md](../../tasks/3.19/research/experiments/3.19-r2.md)
- [tasks/3.19/research/zou47-audit-0200.json](../../tasks/3.19/research/zou47-audit-0200.json)
- [tasks/3.19/research/zou47-audit-0224.json](../../tasks/3.19/research/zou47-audit-0224.json)
- [tasks/3.19/research/zou47-audit-0244.json](../../tasks/3.19/research/zou47-audit-0244.json)
- [tasks/3.19/research/zou47-audit-0304.json](../../tasks/3.19/research/zou47-audit-0304.json)
- [tasks/3.19/research/zou47-audit-0322.json](../../tasks/3.19/research/zou47-audit-0322.json)
- [tasks/3.19/research/zou47-audit-0346.json](../../tasks/3.19/research/zou47-audit-0346.json)
- [tasks/3.19/research/zou47-audit-0424.json](../../tasks/3.19/research/zou47-audit-0424.json)
- [tasks/3.19/research/zou47-audit-0510.json](../../tasks/3.19/research/zou47-audit-0510.json)
- [tasks/3.19/research/zou47-audit-0608.json](../../tasks/3.19/research/zou47-audit-0608.json)
- [tasks/3.19/research/zou47-audit-0658.json](../../tasks/3.19/research/zou47-audit-0658.json)
- [tasks/3.19/research/stability_1217.py](../../tasks/3.19/research/stability_1217.py)
- [tasks/3.19/research/history-1217.json](../../tasks/3.19/research/history-1217.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 02 | [Blocked or inconclusive](../../archive/swarm/karla-reports/reviews/02.md) | [Lessons](../../archive/swarm/karla-reports/lessons/02.md) · [Transfers](../../archive/swarm/karla-reports/transfers/02.md) · [Skills](../../archive/swarm/karla-reports/skills/02.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 2 | [Experiment](../../tasks/3.19/research/experiments/3.19-r2.md) | [Ideas](../../tasks/3.19/research/ideas/3.19-r2.md) · [Methods](../../tasks/3.19/research/methods/3.19-r2.md) · [Papers](../../tasks/3.19/research/papers/3.19-r2.md) · [Plans](../../tasks/3.19/research/plans/3.19-r2.md) |
| 1 | [Experiment](../../tasks/3.19/research/experiments/3.19.md) | [Ideas](../../tasks/3.19/research/ideas/3.19.md) · [Methods](../../tasks/3.19/research/methods/3.19.md) · [Papers](../../tasks/3.19/research/papers/3.19.md) · [Plans](../../tasks/3.19/research/plans/3.19.md) |

[Recovery · 3.19-2.md](../../tasks/3.19/research/recovery/3.19-2.md)

## Original result rows

[ens4_always_low · 121](../../archive/swarm/results.jsonl#L121) · [ens4_always_high · 122](../../archive/swarm/results.jsonl#L122) · [ens4_sequential_gate · 123](../../archive/swarm/results.jsonl#L123)

## Candidate methods, including untested ideas

[m-S6-01 · 41](../../archive/swarm/methods.jsonl#L41) · [m-S6-02 · 42](../../archive/swarm/methods.jsonl#L42) · [m-S6-03 · 43](../../archive/swarm/methods.jsonl#L43) · [m-S6-04 · 44](../../archive/swarm/methods.jsonl#L44) · [m-S6-05 · 45](../../archive/swarm/methods.jsonl#L45) · [m-S6-06 · 46](../../archive/swarm/methods.jsonl#L46) · [m-S6-07 · 47](../../archive/swarm/methods.jsonl#L47) · [m-S6-20 · 60](../../archive/swarm/methods.jsonl#L60) · [m-S4-02 · 62](../../archive/swarm/methods.jsonl#L62) · [m-S4-12 · 72](../../archive/swarm/methods.jsonl#L72) · [m-P7L-01 · 110](../../archive/swarm/methods.jsonl#L110) · [m-P7L-02 · 111](../../archive/swarm/methods.jsonl#L111) · [m-P7L-03 · 112](../../archive/swarm/methods.jsonl#L112) · [m-P7L-04 · 113](../../archive/swarm/methods.jsonl#L113) · [m-P7L-05 · 114](../../archive/swarm/methods.jsonl#L114) · [m-P7L-06 · 115](../../archive/swarm/methods.jsonl#L115) · [m-P7L-07 · 116](../../archive/swarm/methods.jsonl#L116) · [m-P7L-08 · 117](../../archive/swarm/methods.jsonl#L117) · [m-P7L-09 · 118](../../archive/swarm/methods.jsonl#L118) · [m-P1L-02 · 162](../../archive/swarm/methods.jsonl#L162)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
