# 2.2 · Graphene interaction model

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L462-L476) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Lovro](../../team/LOVRO.md) · P2 · high effort · Negative

Test whether local atomic environments explain motion in silicon-doped graphene.

[Baseline](../../tasks/2.2/baseline) · [Solutions](../../tasks/2.2/solutions) · [Research](../../tasks/2.2/research) · [physics-a notes](../../shared/physics-a/BASELINE.md)

**Local evidence** · Species-aware prediction lost to no motion, 3.015 vs 2.853 pixels median frame error.

Only 49/178 silicon sites survived matching. The four-pixel matching radius favors small displacements. A later triangle model also lost and a displaced control’s lead reversed on single-frame omissions. Across 40 synthetic frames, median tracking error was 3.013 px for persistence, 2.986 for pooled estimation and 2.570 for drift correction. The generator assumes constant drift. No force law was validated. Independent local replay (synthetic diagnostic). Tracking error fell from 2.882 to 2.356 pixels. Reversals got worse. Independent synthetic check. Median frame error rose from 2.390 to 2.621 pixels despite lower silicon error. Retain the local method. Independent synthetic check. Denoising reduced silicon error from 2.9008 to 2.6238 pixels, but median frame error rose from 2.3960 to 2.4257. None of the 200 checks omitting one history improved both metrics. Independent synthetic check. Smoothing lowered median frame error from 2.405 to 2.258 px and pooled silicon error from 2.696 to 2.525 px. The global control won on sudden and double reversals. Keep the local control. Independent synthetic replay. Coherence reduced silicon error from 2.696 to 2.462 pixels but increased median frame error from 2.409 to 2.522. Removing each history in turn preserved both effects in all 200 checks. Independent synthetic replay. Two corrections reduced silicon error by 0.281 pixels versus local prediction but increased median frame error by 0.046 pixels. All 200 history deletions preserved both directions. Synthetic replay. Both metrics improved over local under all 200 deletions. Unannounced and double reversals lost to global. Affine continuation increased synthetic median frame error by 0.0930 px while lowering silicon error by 0.2773 px against local. All 200 history deletions preserved that tradeoff.

Last review [17](../../archive/swarm/karla-reports/reviews/17.md) · negative.

## Scoring

Compare median per-frame displacement error and pooled silicon error on frames 40–49. These local tracking tests cannot validate physical forces without independent evidence.

## Data and access

One 50-frame STEM movie has coordinates and carbon or silicon labels. Physical pixel calibration and independent trajectories remain uncertain.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-2-2) · [Submission checklist](../../SUBMISSION.md)

From physics-a run python3 scripts/task22_graphene_ff.py data22/3DStack13-1-coord.npy with the supplied coordinate array. This reproduces the pair-density fit. Review 17 covers the separate motion test.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 2.2 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Reconcile the nominal pixel scale with observed carbon pair distances.
2. Report lost and unmatched silicon sites across plausible matching radii.
3. Compare motion predictions to persistence on identical links and require independent validation before claiming a force law.

## Delivery requirements

Provide a physical model, calibration assumptions and an independent validation of its predictions. Keep tracking diagnostics separate.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
