# 3.18 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Lovro’s fenced hexagon 176/200 vs graph planner 166/200 and greedy 136/200 on paired simulations

Lovro reports 190/200 trimer and 189/200 hexagon completions. His planner learns a rejection rate and ignores the reward, so clarify how it satisfies the reinforcement learning requirement. A separate local exposure policy trailed the planner 41/48 to 43/48. Synthetic placement score rose from 0.814 to 0.853 over 24 targets. The candidate spent 0.239 more dose units per episode and slightly increased damage. Independent local replay (synthetic diagnostic). Belief planning gained 0.0032 against balanced planning. The result remains inconclusive. Independent synthetic check. The planning change lost 143 completions against balanced planning despite 34 fewer damage events. Independent synthetic check. Switching gained 107 faulty completions against balanced planning but lost 26 clean completions. Against belief it lost 18 faulty completions. Independent synthetic check. The threshold gained 118 faulty completions and lost 40 clean ones against balanced. Six of nine targets lost clean yield after matching exposure. Independent synthetic replay. Faulty completion improved after dose matching. Clean completion declined and the overall raw difference interval included zero. The synthetic replay gained 70 completions in 31,536 trials against balanced. Exposure and damage increased. Committing once gained four synthetic completions versus belief at the cost of 47 more damage events. Clean completion fell against balanced.

Last review [20](../../archive/swarm/karla-reports/reviews/20.md) · negative.

## Sources for this handover

[Solutions](../../tasks/3.18/solutions) · [Results](../../tasks/3.18/results) · [Research](../../tasks/3.18/research) · [Lovro](../../tasks/3.18/solutions/lovro) · [gyms-data notes](../../shared/gyms-data/BASELINE.md)

- [shared/gyms-data/BASELINE.md](../../shared/gyms-data/BASELINE.md)
- [tasks/3.18/solutions/p8_atom.py](../../tasks/3.18/solutions/p8_atom.py)
- [archive/swarm/results.jsonl](../../archive/swarm/results.jsonl)
- [tasks/3.18/research/experiments/3.18-r2.md](../../tasks/3.18/research/experiments/3.18-r2.md)
- [tasks/3.18/research/zou47-audit-0158.json](../../tasks/3.18/research/zou47-audit-0158.json)
- [tasks/3.18/research/zou47-audit-0235.json](../../tasks/3.18/research/zou47-audit-0235.json)
- [tasks/3.18/research/zou47-audit-0304.json](../../tasks/3.18/research/zou47-audit-0304.json)
- [tasks/3.18/research/zou47-audit-0333.json](../../tasks/3.18/research/zou47-audit-0333.json)
- [tasks/3.18/research/zou47-audit-0407.json](../../tasks/3.18/research/zou47-audit-0407.json)
- [tasks/3.18/research/zou47-audit-0444.json](../../tasks/3.18/research/zou47-audit-0444.json)
- [tasks/3.18/research/zou47-audit-0526.json](../../tasks/3.18/research/zou47-audit-0526.json)
- [tasks/3.18/research/zou47-audit-0620.json](../../tasks/3.18/research/zou47-audit-0620.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 20 | [Negative](../../archive/swarm/karla-reports/reviews/20.md) | [Lessons](../../archive/swarm/karla-reports/lessons/20.md) · [Transfers](../../archive/swarm/karla-reports/transfers/20.md) · [Skills](../../archive/swarm/karla-reports/skills/20.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 2 | [Experiment](../../tasks/3.18/research/experiments/3.18-r2.md) | [Ideas](../../tasks/3.18/research/ideas/3.18-r2.md) · [Methods](../../tasks/3.18/research/methods/3.18-r2.md) · [Papers](../../tasks/3.18/research/papers/3.18-r2.md) · [Plans](../../tasks/3.18/research/plans/3.18-r2.md) |
| 1 | [Experiment](../../tasks/3.18/research/experiments/3.18.md) | [Ideas](../../tasks/3.18/research/ideas/3.18.md) · [Methods](../../tasks/3.18/research/methods/3.18.md) · [Papers](../../tasks/3.18/research/papers/3.18.md) · [Plans](../../tasks/3.18/research/plans/3.18.md) |

[Recovery · 3.18-2.md](../../tasks/3.18/research/recovery/3.18-2.md)

## Original result rows

[baseline-shaped · 53](../../archive/swarm/results.jsonl#L53) · [baseline-sparse · 54](../../archive/swarm/results.jsonl#L54) · [baseline-exposure · 55](../../archive/swarm/results.jsonl#L55) · [baseline-random · 56](../../archive/swarm/results.jsonl#L56) · [baseline-greedy · 57](../../archive/swarm/results.jsonl#L57) · [baseline-dose_aware · 58](../../archive/swarm/results.jsonl#L58) · [m-P8L-04 · 59](../../archive/swarm/results.jsonl#L59) · [m-P8L-04 · 60](../../archive/swarm/results.jsonl#L60)

## Candidate methods, including untested ideas

[m-P8L-04 · 150](../../archive/swarm/methods.jsonl#L150) · [m-P8b-01 · 153](../../archive/swarm/methods.jsonl#L153) · [m-P8b-02 · 154](../../archive/swarm/methods.jsonl#L154) · [m-P8b-03 · 155](../../archive/swarm/methods.jsonl#L155)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
