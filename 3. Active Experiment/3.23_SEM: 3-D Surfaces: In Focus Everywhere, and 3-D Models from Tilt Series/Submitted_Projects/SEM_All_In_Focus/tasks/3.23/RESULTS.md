# 3.23 · Evidence and code

[Task](README.md) · [Board](../../README.md) · [Source guide](../../SOURCES.md)

S2 seed 3 replay 0.00691 to 0.01322. Lovro reports 0.435 and 0.518 on tin over five seeds. Lovro reports silk paper by tilt stereo with a learned completion at S2-c 0.037 and S2-d 0.027 over five seeds, 9–14× the example.

The median filter gained on the local S2 panel but lost three extra paper cases. Lovro’s sphere fit is strong on tin and his paper variant trails the example. His four-task 0.24 combines the tin method with example paper results. S3 has reference results only. Synthetic focus-stack score rose from 0.06677 to 0.06834 on the combined panel, with gains confined to paper. Tilt score rose from 0.636 to 0.862 against an integer-only control. The two objectives were evaluated separately. The organizer calls solve_s2(session) or solve_s3(session, out_path) in solution.py. Each task has three seeds and a fresh twin per seed. The 5,400-second limit gives zero on timeout. The time penalty uses 600 seconds for S2 and 1,800 for S3, stopping at solver return. Independent local replay (synthetic diagnostic). Registration beat consistency by 0.00144. The blend timed out and remains unverified. Independent synthetic check. Spacing correction improved the tin score by 0.000610 at fixed alignment. The paper comparison remained inconclusive. Independent synthetic check. Fitting five levels reduced paper height error by 0.166 micrometres against spacing. The fraction in focus fell 1.36 percentage points. All 48 tin scores tied spacing. Independent synthetic check. Paper height error fell by 0.15138 micrometers versus spacing with all 96 focus images and plane selections unchanged. The tin improvement remained uncertain. Independent synthetic replay. Height error fell by 0.4107 micrometers on tin and 0.2891 on paper versus register. Tin focus regressed. The material rule passed synthetic replay against both controls. Earlier tin focus losses still block adoption. Two scales reduced synthetic height error versus spacing by 0.400 µm on tin and 0.205 µm on paper. Correct focus rose by 60 and eight pixels respectively. Paper focus remains uncertain. Only summaries were available for verification.

Last review [07](../../archive/swarm/karla-reports/reviews/07.md) · local gain. Credit applies only to the replayed comparison.

## Sources for this handover

[Baseline](../../tasks/3.23/baseline) · [Solutions](../../tasks/3.23/solutions) · [Research](../../tasks/3.23/research) · [Lovro](../../tasks/3.23/solutions/lovro) · [mlm3-physics notes](../../shared/mlm3-physics/BASELINE.md)

- [shared/mlm3-physics/BASELINE.md](../../shared/mlm3-physics/BASELINE.md)
- [tasks/3.23/baseline/baselines/sem_s2_example.py](../../tasks/3.23/baseline/baselines/sem_s2_example.py)
- [tasks/3.23/baseline/baselines/sem_s3_example.py](../../tasks/3.23/baseline/baselines/sem_s3_example.py)
- [archive/swarm/karla-reports/reviews/07.md](../../archive/swarm/karla-reports/reviews/07.md)
- [tasks/3.23/research/zou47-audit-0158.json](../../tasks/3.23/research/zou47-audit-0158.json)
- [tasks/3.23/research/zou47-audit-0224.json](../../tasks/3.23/research/zou47-audit-0224.json)
- [tasks/3.23/research/zou47-audit-0235.json](../../tasks/3.23/research/zou47-audit-0235.json)
- [tasks/3.23/research/zou47-audit-0304.json](../../tasks/3.23/research/zou47-audit-0304.json)
- [tasks/3.23/research/zou47-audit-0333.json](../../tasks/3.23/research/zou47-audit-0333.json)
- [tasks/3.23/research/zou47-audit-0407.json](../../tasks/3.23/research/zou47-audit-0407.json)
- [tasks/3.23/research/zou47-audit-0444.json](../../tasks/3.23/research/zou47-audit-0444.json)
- [tasks/3.23/research/zou47-audit-0526.json](../../tasks/3.23/research/zou47-audit-0526.json)
- [tasks/3.23/research/zou47-audit-0620.json](../../tasks/3.23/research/zou47-audit-0620.json)

## Independent checks

| Wave | Local outcome | Supporting records |
|---|---|---|
| 07 | [Local gain](../../archive/swarm/karla-reports/reviews/07.md) | [Lessons](../../archive/swarm/karla-reports/lessons/07.md) · [Transfers](../../archive/swarm/karla-reports/transfers/07.md) · [Skills](../../archive/swarm/karla-reports/skills/07.md) |

## Research history

A plan records intent. Only a report can support a result. Recovery notes and mini runs are listed separately.

| Version | Report | Supporting records |
|---|---|---|
| 1 | [Experiment](../../tasks/3.23/research/experiments/3.23.md) | [Ideas](../../tasks/3.23/research/ideas/3.23.md) · [Methods](../../tasks/3.23/research/methods/3.23.md) · [Papers](../../tasks/3.23/research/papers/3.23.md) · [Plans](../../tasks/3.23/research/plans/3.23.md) |

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
