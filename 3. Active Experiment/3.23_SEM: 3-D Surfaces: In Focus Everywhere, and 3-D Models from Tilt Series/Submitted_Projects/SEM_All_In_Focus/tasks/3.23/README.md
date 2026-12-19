# 3.23 · SEM all-in-focus surfaces and 3D models

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L945-L963) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Lovro](../../team/LOVRO.md) · P1 · high effort · Replayed gain

Recover an all-in-focus image and surface heights, then reconstruct visible geometry from tilt series.

[Baseline](../../tasks/3.23/baseline) · [Solutions](../../tasks/3.23/solutions) · [Research](../../tasks/3.23/research) · [Lovro](../../tasks/3.23/solutions/lovro) · [mlm3-physics notes](../../shared/mlm3-physics/BASELINE.md)

**Local evidence** · S2 seed 3 replay 0.00691 to 0.01322. Lovro reports 0.435 and 0.518 on tin over five seeds. Lovro reports silk paper by tilt stereo with a learned completion at S2-c 0.037 and S2-d 0.027 over five seeds, 9–14× the example.

The median filter gained on the local S2 panel but lost three extra paper cases. Lovro’s sphere fit is strong on tin and his paper variant trails the example. His four-task 0.24 combines the tin method with example paper results. S3 has reference results only. Synthetic focus-stack score rose from 0.06677 to 0.06834 on the combined panel, with gains confined to paper. Tilt score rose from 0.636 to 0.862 against an integer-only control. The two objectives were evaluated separately. The organizer calls solve_s2(session) or solve_s3(session, out_path) in solution.py. Each task has three seeds and a fresh twin per seed. The 5,400-second limit gives zero on timeout. The time penalty uses 600 seconds for S2 and 1,800 for S3, stopping at solver return. Independent local replay (synthetic diagnostic). Registration beat consistency by 0.00144. The blend timed out and remains unverified. Independent synthetic check. Spacing correction improved the tin score by 0.000610 at fixed alignment. The paper comparison remained inconclusive. Independent synthetic check. Fitting five levels reduced paper height error by 0.166 micrometres against spacing. The fraction in focus fell 1.36 percentage points. All 48 tin scores tied spacing. Independent synthetic check. Paper height error fell by 0.15138 micrometers versus spacing with all 96 focus images and plane selections unchanged. The tin improvement remained uncertain. Independent synthetic replay. Height error fell by 0.4107 micrometers on tin and 0.2891 on paper versus register. Tin focus regressed. The material rule passed synthetic replay against both controls. Earlier tin focus losses still block adoption. Two scales reduced synthetic height error versus spacing by 0.400 µm on tin and 0.205 µm on paper. Correct focus rose by 60 and eight pixels respectively. Paper focus remains uncertain. Only summaries were available for verification.

Last review [07](../../archive/swarm/karla-reports/reviews/07.md) · local gain. Credit applies only to the replayed comparison.

## Scoring

S2 multiplies focus fraction by penalties for height error and time, using scales of 100 nm and 600 s. Final apertures below 20 µm score zero. S3 uses visible-surface F-score divided by 1 + seconds / 1800.

## Data and access

The GeminiSEM simulator generates seeded tin, paper and tilted specimens. Lovro’s t3.23 branch documents the tin implementation and aggregate results.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-3-23) · [Submission checklist](../../SUBMISSION.md)

Compare the five seed-3 S2 rows and separate S3 reference rows in review 07. Check Lovro’s t3.23 README against eval_s2.py. Full matched per-run logs are missing from main.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 3.23 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Separate sphere fitting from focus selection on identical available frames.
2. Compare paper errors independently and include all four S2 conditions.
3. Check S3 visible-surface coverage against the shaded reference at equal time.

## Delivery requirements

Supply the focused composite, working-distance map and height map for S2. Include a standard 3D mesh in micrometers for S3 and report each score separately.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
