# 2.2 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

Species-aware prediction lost to no motion, 3.015 vs 2.853 pixels median frame error.

Only 49/178 silicon sites survived matching. The four-pixel matching radius favors small displacements. A later triangle model also lost and a displaced control’s lead reversed on single-frame omissions. Across 40 synthetic frames, median tracking error was 3.013 px for persistence, 2.986 for pooled estimation and 2.570 for drift correction. The generator assumes constant drift. No force law was validated. Independent local replay (synthetic diagnostic). Tracking error fell from 2.882 to 2.356 pixels. Reversals got worse. Independent synthetic check. Median frame error rose from 2.390 to 2.621 pixels despite lower silicon error. Retain the local method. Independent synthetic check. Denoising reduced silicon error from 2.9008 to 2.6238 pixels, but median frame error rose from 2.3960 to 2.4257. None of the 200 checks omitting one history improved both metrics. Independent synthetic check. Smoothing lowered median frame error from 2.405 to 2.258 px and pooled silicon error from 2.696 to 2.525 px. The global control won on sudden and double reversals. Keep the local control. Independent synthetic replay. Coherence reduced silicon error from 2.696 to 2.462 pixels but increased median frame error from 2.409 to 2.522. Removing each history in turn preserved both effects in all 200 checks. Independent synthetic replay. Two corrections reduced silicon error by 0.281 pixels versus local prediction but increased median frame error by 0.046 pixels. All 200 history deletions preserved both directions. Synthetic replay. Both metrics improved over local under all 200 deletions. Unannounced and double reversals lost to global. Affine continuation increased synthetic median frame error by 0.0930 px while lowering silicon error by 0.2773 px against local. All 200 history deletions preserved that tradeoff.

Last review [17](../../archive/swarm/karla-reports/reviews/17.md) · negative.

## Sources for this handover

[Baseline](../../tasks/2.2/baseline) · [Solutions](../../tasks/2.2/solutions) · [Research](../../tasks/2.2/research) · [physics-a notes](../../shared/physics-a/BASELINE.md)

- [shared/physics-a/BASELINE.md](../../shared/physics-a/BASELINE.md)
- [tasks/2.2/baseline/scripts/task22_graphene_ff.py](../../tasks/2.2/baseline/scripts/task22_graphene_ff.py)
- [archive/swarm/karla-reports/reviews/17.md](../../archive/swarm/karla-reports/reviews/17.md)
- [tasks/2.2/research/experiments/2.2-r2.md](../../tasks/2.2/research/experiments/2.2-r2.md)
- [tasks/2.2/research/zou47-audit-0200.json](../../tasks/2.2/research/zou47-audit-0200.json)
- [tasks/2.2/research/zou47-audit-0235.json](../../tasks/2.2/research/zou47-audit-0235.json)
- [tasks/2.2/research/zou47-audit-0251.json](../../tasks/2.2/research/zou47-audit-0251.json)
- [tasks/2.2/research/zou47-audit-0316.json](../../tasks/2.2/research/zou47-audit-0316.json)
- [tasks/2.2/research/zou47-audit-0346.json](../../tasks/2.2/research/zou47-audit-0346.json)
- [tasks/2.2/research/zou47-audit-0417.json](../../tasks/2.2/research/zou47-audit-0417.json)
- [tasks/2.2/research/zou47-audit-0454.json](../../tasks/2.2/research/zou47-audit-0454.json)
- [tasks/2.2/research/zou47-audit-0539.json](../../tasks/2.2/research/zou47-audit-0539.json)
- [tasks/2.2/research/zou47-audit-0641.json](../../tasks/2.2/research/zou47-audit-0641.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 17 | [Negative](../../archive/swarm/karla-reports/reviews/17.md) | [Lessons](../../archive/swarm/karla-reports/lessons/17.md) · [Transfers](../../archive/swarm/karla-reports/transfers/17.md) · [Skills](../../archive/swarm/karla-reports/skills/17.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 2 | [Experiment](../../tasks/2.2/research/experiments/2.2-r2.md) | [Ideas](../../tasks/2.2/research/ideas/2.2-r2.md) · [Methods](../../tasks/2.2/research/methods/2.2-r2.md) · [Papers](../../tasks/2.2/research/papers/2.2-r2.md) · [Plans](../../tasks/2.2/research/plans/2.2-r2.md) |
| 1 | [Experiment](../../tasks/2.2/research/experiments/2.2.md) | [Ideas](../../tasks/2.2/research/ideas/2.2.md) · [Methods](../../tasks/2.2/research/methods/2.2.md) · [Papers](../../tasks/2.2/research/papers/2.2.md) · [Plans](../../tasks/2.2/research/plans/2.2.md) |

[Recovery · 2.2-2.md](../../tasks/2.2/research/recovery/2.2-2.md)

## Original result rows

[baseline-LSQ-Morse · 92](../../archive/swarm/results.jsonl#L92) · [baseline-LSQ-Morse · 93](../../archive/swarm/results.jsonl#L93) · [own-P12-poisson-morse · 94](../../archive/swarm/results.jsonl#L94) · [own-P12-poisson-morse · 95](../../archive/swarm/results.jsonl#L95) · [own-P12-poisson-harmonic · 96](../../archive/swarm/results.jsonl#L96) · [own-P12-recency-window · 97](../../archive/swarm/results.jsonl#L97) · [own-P12-recency-window · 98](../../archive/swarm/results.jsonl#L98) · [own-P12-scaled-CC-shape · 99](../../archive/swarm/results.jsonl#L99) · [oracle-noise-ceiling · 100](../../archive/swarm/results.jsonl#L100)

## Candidate methods, including untested ideas

[m-S5-06 · 102](../../archive/swarm/methods.jsonl#L102) · [m-S5-08 · 104](../../archive/swarm/methods.jsonl#L104) · [m-S5-09 · 105](../../archive/swarm/methods.jsonl#L105) · [m-S5-10 · 106](../../archive/swarm/methods.jsonl#L106) · [m-S5-11 · 107](../../archive/swarm/methods.jsonl#L107)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
