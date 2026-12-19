# 1.25 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

35% was the first tested sampling fraction where direct U-Net detection cleared the reliability criterion. F1 was 0.9289 (95% interval 0.9226 to 0.9351), versus 0.9264 after reconstruction (0.9192 to 0.9335).

At 30%, both lower bounds fell below 0.90. The direct lattice classifier first cleared the criterion at 40%. At 10%, direct F1 was 0.6000 versus the fixed baseline of 0.5968, below the internal target of 0.95985. Across 480 matched inputs, median RTX A6000 latency was 21.01 ms direct and 21.35 ms after reconstruction. All 20 evaluation frames had prior exposure. Three seeds supplied new masks. Historical pilot: The pilot ran on the M5, timing on Slavica’s RTX A6000, with Karla and mini verification. At 25% sampling, direct detection reached F1 0.870966 versus 0.871918 following mask-aware reconstruction on 20 exposed frames and three masks. Direct detection removed 114 false calls and lost 103 true detections. Earlier timings were 16.50 and 15.79 ms. The hybrid routing target and 24-start, 95-minute allocation were internal.

[Current restart brief](../../tasks/1.25/RESTART.md) · Pre-restart review [13](../../archive/swarm/karla-reports/reviews/13.md) · negative.

## Sources for this handover

[Baseline](../../tasks/1.25/baseline) · [Solutions](../../tasks/1.25/solutions) · [Data](../../tasks/1.25/data) · [Research](../../tasks/1.25/research) · [recon-a notes](../../shared/recon-a/BASELINE.md)

- [tasks/1.25/RESTART.md](../../tasks/1.25/RESTART.md)
- [tasks/1.25/solutions/direct/README.md](../../tasks/1.25/solutions/direct/README.md)
- [tasks/1.25/solutions/direct/comparison.ipynb](../../tasks/1.25/solutions/direct/comparison.ipynb)
- [tasks/1.25/solutions/direct/protocol.md](../../tasks/1.25/solutions/direct/protocol.md)
- [tasks/1.25/solutions/direct/summary.json](../../tasks/1.25/solutions/direct/summary.json)
- [tasks/1.25/solutions/direct/paired.json](../../tasks/1.25/solutions/direct/paired.json)
- [tasks/1.25/solutions/direct/frames.csv](../../tasks/1.25/solutions/direct/frames.csv)
- [tasks/1.25/solutions/direct/diagnostics.json](../../tasks/1.25/solutions/direct/diagnostics.json)
- [tasks/1.25/solutions/masked/README.md](../../tasks/1.25/solutions/masked/README.md)
- [tasks/1.25/solutions/masked/comparison.ipynb](../../tasks/1.25/solutions/masked/comparison.ipynb)
- [tasks/1.25/solutions/masked/evidence/summary.json](../../tasks/1.25/solutions/masked/evidence/summary.json)
- [tasks/1.25/solutions/masked/evidence/paired.json](../../tasks/1.25/solutions/masked/evidence/paired.json)
- [tasks/1.25/solutions/masked/evidence/coverage.json](../../tasks/1.25/solutions/masked/evidence/coverage.json)
- [shared/recon-a/BASELINE.md](../../shared/recon-a/BASELINE.md)
- [tasks/1.25/baseline/scripts/defect125.py](../../tasks/1.25/baseline/scripts/defect125.py)
- [archive/swarm/karla-reports/reviews/13.md](../../archive/swarm/karla-reports/reviews/13.md)
- [tasks/1.25/research/experiments/1.25-r2.md](../../tasks/1.25/research/experiments/1.25-r2.md)
- [tasks/1.25/research/experiments/1.25-r3.md](../../tasks/1.25/research/experiments/1.25-r3.md)
- [tasks/1.25/research/zou47-audit-0224.json](../../tasks/1.25/research/zou47-audit-0224.json)
- [tasks/1.25/research/zou47-audit-0244.json](../../tasks/1.25/research/zou47-audit-0244.json)
- [tasks/1.25/research/zou47-audit-0304.json](../../tasks/1.25/research/zou47-audit-0304.json)
- [tasks/1.25/research/zou47-audit-0328.json](../../tasks/1.25/research/zou47-audit-0328.json)
- [tasks/1.25/research/zou47-audit-0333.json](../../tasks/1.25/research/zou47-audit-0333.json)
- [tasks/1.25/research/zou47-audit-0346.json](../../tasks/1.25/research/zou47-audit-0346.json)
- [tasks/1.25/research/zou47-audit-0405.json](../../tasks/1.25/research/zou47-audit-0405.json)
- [tasks/1.25/research/zou47-audit-0413.json](../../tasks/1.25/research/zou47-audit-0413.json)
- [tasks/1.25/research/zou47-audit-0444.json](../../tasks/1.25/research/zou47-audit-0444.json)
- [tasks/1.25/research/zou47-audit-0526.json](../../tasks/1.25/research/zou47-audit-0526.json)
- [tasks/1.25/research/zou47-audit-0539.json](../../tasks/1.25/research/zou47-audit-0539.json)
- [tasks/1.25/research/zou47-audit-0604.json](../../tasks/1.25/research/zou47-audit-0604.json)
- [tasks/1.25/research/zou47-audit-0646.json](../../tasks/1.25/research/zou47-audit-0646.json)
- [tasks/1.25/research/zou47-audit-0652.json](../../tasks/1.25/research/zou47-audit-0652.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 13 | [Negative](../../archive/swarm/karla-reports/reviews/13.md) | [Lessons](../../archive/swarm/karla-reports/lessons/13.md) · [Transfers](../../archive/swarm/karla-reports/transfers/13.md) · [Skills](../../archive/swarm/karla-reports/skills/13.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 3 | [Experiment](../../tasks/1.25/research/experiments/1.25-r3.md) | [Ideas](../../tasks/1.25/research/ideas/1.25-r3.md) · [Methods](../../tasks/1.25/research/methods/1.25-r3.md) · [Papers](../../tasks/1.25/research/papers/1.25-r3.md) · [Plans](../../tasks/1.25/research/plans/1.25-r3.md) |
| 2 | [Experiment](../../tasks/1.25/research/experiments/1.25-r2.md) | [Ideas](../../tasks/1.25/research/ideas/1.25-r2.md) · [Methods](../../tasks/1.25/research/methods/1.25-r2.md) · [Papers](../../tasks/1.25/research/papers/1.25-r2.md) · [Plans](../../tasks/1.25/research/plans/1.25-r2.md) |
| 1 | [Experiment](../../tasks/1.25/research/experiments/1.25.md) | [Ideas](../../tasks/1.25/research/ideas/1.25.md) · [Methods](../../tasks/1.25/research/methods/1.25.md) · [Papers](../../tasks/1.25/research/papers/1.25.md) · [Plans](../../tasks/1.25/research/plans/1.25.md) |

[Recovery · 1.25-2.md](../../tasks/1.25/research/recovery/1.25-2.md)

## Candidate methods, including untested ideas

[m-S1-01 · 1](../../archive/swarm/methods.jsonl#L1) · [m-S1-02 · 2](../../archive/swarm/methods.jsonl#L2) · [m-S1-04 · 4](../../archive/swarm/methods.jsonl#L4) · [m-S1-05 · 5](../../archive/swarm/methods.jsonl#L5) · [m-S1-12 · 12](../../archive/swarm/methods.jsonl#L12) · [m-S1-13 · 13](../../archive/swarm/methods.jsonl#L13) · [m-S1-15 · 15](../../archive/swarm/methods.jsonl#L15) · [m-S1-20 · 20](../../archive/swarm/methods.jsonl#L20) · [m-P1L-06 · 166](../../archive/swarm/methods.jsonl#L166) · [m-P1L-08 · 168](../../archive/swarm/methods.jsonl#L168)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
