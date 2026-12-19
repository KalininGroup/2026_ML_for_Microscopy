# 1.2 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

On two held-out sequences (103 frames), adaptive scanning beat the best of four fixed schedules in 55 of 56 comparisons using current-frame reconstruction, with a mean gain of 1.7 dB. All measured pixels were preserved.

With linear interpolation, adaptive scans using 21.6% and 12.8% of lines matched 50% uniform sampling on the two sequences. With previous-frame reconstruction adaptive lost eight of 14 comparisons. On 121 held-out images and 18 masks, U-Net averaged 37.28 dB versus 34.37 for linear. Nominal 90% intervals covered 69% to 80% in replay. The archived baseline had previously scored all 590 images. The restart froze its method before held-out evaluation. Historical evidence: On 31 frames in eight historically exposed sequences at 75% measured rows, adaptive scheduling raised error by 2.65% with local reconstruction and lowered it by 14.14% with temporal reconstruction. The earlier smoothing gain on 24 images came with worse texture. The 250 ms cutoff, synthetic targets and run caps applied to earlier experiments.

[Current restart brief](../../tasks/1.2/RESTART.md) · Pre-restart review [01](../../archive/swarm/karla-reports/reviews/01.md) · local gain. Credit applies only to the replayed comparison.

## Sources for this handover

[Baseline](../../tasks/1.2/baseline) · [Solutions](../../tasks/1.2/solutions) · [Results](../../tasks/1.2/results) · [Data](../../tasks/1.2/data) · [Research](../../tasks/1.2/research) · [recon-a notes](../../shared/recon-a/BASELINE.md)

- [tasks/1.2/RESTART.md](../../tasks/1.2/RESTART.md)
- [tasks/1.2/results/fill12/psnr_lin25_all.json](../../tasks/1.2/results/fill12/psnr_lin25_all.json)
- [shared/recon-a/BASELINE.md](../../shared/recon-a/BASELINE.md)
- [shared/recon-a/RESULTS.md](../../shared/recon-a/RESULTS.md)
- [tasks/1.2/results/run12/split12.json](../../tasks/1.2/results/run12/split12.json)
- [tasks/1.2/baseline/scripts/inpaint12.py](../../tasks/1.2/baseline/scripts/inpaint12.py)
- [archive/swarm/karla-reports/reviews/01.md](../../archive/swarm/karla-reports/reviews/01.md)
- [tasks/1.2/research/experiments/1.2-r3.md](../../tasks/1.2/research/experiments/1.2-r3.md)
- [tasks/1.2/solutions/fill12/run12.py](../../tasks/1.2/solutions/fill12/run12.py)
- [tasks/1.2/results/run12/m_linear25/run.json](../../tasks/1.2/results/run12/m_linear25/run.json)
- [tasks/1.2/research/zou47-audit-0224.json](../../tasks/1.2/research/zou47-audit-0224.json)
- [tasks/1.2/research/zou47-audit-0244.json](../../tasks/1.2/research/zou47-audit-0244.json)
- [tasks/1.2/research/zou47-audit-0304.json](../../tasks/1.2/research/zou47-audit-0304.json)
- [tasks/1.2/research/zou47-audit-0333.json](../../tasks/1.2/research/zou47-audit-0333.json)
- [tasks/1.2/research/zou47-audit-0405.json](../../tasks/1.2/research/zou47-audit-0405.json)
- [tasks/1.2/research/zou47-audit-0444.json](../../tasks/1.2/research/zou47-audit-0444.json)
- [tasks/1.2/research/zou47-audit-0539.json](../../tasks/1.2/research/zou47-audit-0539.json)
- [tasks/1.2/research/zou47-audit-0652.json](../../tasks/1.2/research/zou47-audit-0652.json)
- [tasks/1.2/research/morning-1217.json](../../tasks/1.2/research/morning-1217.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 01 | [Local gain](../../archive/swarm/karla-reports/reviews/01.md) | [Lessons](../../archive/swarm/karla-reports/lessons/01.md) · [Transfers](../../archive/swarm/karla-reports/transfers/01.md) · [Skills](../../archive/swarm/karla-reports/skills/01.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 4 | No report | [Ideas](../../tasks/1.2/research/ideas/1.2-r4.md) · [Papers](../../tasks/1.2/research/papers/1.2-r4.md) · [Plans](../../tasks/1.2/research/plans/1.2-r4.md) |
| 3 | [Experiment](../../tasks/1.2/research/experiments/1.2-r3.md) | [Ideas](../../tasks/1.2/research/ideas/1.2-r3.md) · [Methods](../../tasks/1.2/research/methods/1.2-r3.md) · [Papers](../../tasks/1.2/research/papers/1.2-r3.md) · [Plans](../../tasks/1.2/research/plans/1.2-r3.md) |
| 2 | [Experiment](../../tasks/1.2/research/experiments/1.2-r2.md) | [Ideas](../../tasks/1.2/research/ideas/1.2-r2.md) · [Methods](../../tasks/1.2/research/methods/1.2-r2.md) · [Papers](../../tasks/1.2/research/papers/1.2-r2.md) · [Plans](../../tasks/1.2/research/plans/1.2-r2.md) |
| 1 | [Experiment](../../tasks/1.2/research/experiments/1.2.md) | [Ideas](../../tasks/1.2/research/ideas/1.2.md) · [Methods](../../tasks/1.2/research/methods/1.2.md) · [Papers](../../tasks/1.2/research/papers/1.2.md) · [Plans](../../tasks/1.2/research/plans/1.2.md) |

[Recovery · 1.2-2.md](../../tasks/1.2/research/recovery/1.2-2.md)

## Original result rows

[baseline-repro-linear · 1](../../archive/swarm/results.jsonl#L1) · [m-S1-03 · 2](../../archive/swarm/results.jsonl#L2) · [m-S1-03+m-S1-02 · 3](../../archive/swarm/results.jsonl#L3)

## Candidate methods, including untested ideas

[m-S1-01 · 1](../../archive/swarm/methods.jsonl#L1) · [m-S1-02 · 2](../../archive/swarm/methods.jsonl#L2) · [m-S1-03 · 3](../../archive/swarm/methods.jsonl#L3) · [m-S1-04 · 4](../../archive/swarm/methods.jsonl#L4) · [m-S1-05 · 5](../../archive/swarm/methods.jsonl#L5) · [m-S1-06 · 6](../../archive/swarm/methods.jsonl#L6) · [m-S1-07 · 7](../../archive/swarm/methods.jsonl#L7) · [m-S1-08 · 8](../../archive/swarm/methods.jsonl#L8) · [m-S1-13 · 13](../../archive/swarm/methods.jsonl#L13) · [m-S1-14 · 14](../../archive/swarm/methods.jsonl#L14) · [m-S1-17 · 17](../../archive/swarm/methods.jsonl#L17) · [m-S1-18 · 18](../../archive/swarm/methods.jsonl#L18) · [m-S1-19 · 19](../../archive/swarm/methods.jsonl#L19) · [m-S1-20 · 20](../../archive/swarm/methods.jsonl#L20) · [m-S1-21 · 21](../../archive/swarm/methods.jsonl#L21) · [m-P1L-01 · 161](../../archive/swarm/methods.jsonl#L161) · [m-P1L-02 · 162](../../archive/swarm/methods.jsonl#L162) · [m-P1L-03 · 163](../../archive/swarm/methods.jsonl#L163) · [m-P1L-04 · 164](../../archive/swarm/methods.jsonl#L164) · [m-P1L-05 · 165](../../archive/swarm/methods.jsonl#L165) · [m-P1L-08 · 168](../../archive/swarm/methods.jsonl#L168)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
