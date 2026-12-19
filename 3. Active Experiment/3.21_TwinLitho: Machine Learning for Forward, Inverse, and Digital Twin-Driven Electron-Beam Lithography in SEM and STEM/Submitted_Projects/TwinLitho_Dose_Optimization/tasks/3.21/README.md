# 3.21 · TwinLitho dose optimization

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L913-L937) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Lovro](../../team/LOVRO.md) · P0 · medium effort · Replayed gain

Optimize a virtual exposure map so that the developed pattern matches a target shape.

[Solutions](../../tasks/3.21/solutions) · [Results](../../tasks/3.21/results) · [Research](../../tasks/3.21/research) · [Lovro](../../tasks/3.21/solutions/lovro) · [active-a notes](../../shared/active-a/BASELINE.md)

**Local evidence** · Nominal overlap 0.3198 to 0.9922 on 12 layouts in replay. Lovro reports 0.993 on his branch.

Targeting the development threshold improved all 12 nominal layouts. Mean dose rose 65.9% and planning took 6.67× as long, excluding training. Review 36 rejected the follow-up. Lovro’s Ours-L scored 1.000 on bowties and 0.220 under shift. His 0.959 shifted score uses an extra calibration exposure and belongs in a separate comparison. Synthetic replay scored 0.442 against 0.422 for the control and 0.415 for uniform exposure. The earlier panel did not clear the uniform comparison. Keep the control pending confirmation. Independent local replay (synthetic diagnostic). Uniform exposure beat the robust rule by 0.0614 at matched exposure. Independent synthetic check. Shifted overlap increased from 0.47484 for uniform exposure to 0.51470. A nominal dot pattern disappeared, failing the guard. Independent synthetic check. Two shifted ring layouts lost components against ration. Six more shifted masks were empty than with translations. Independent synthetic check. At matched dose, shifted overlap was 0.36807 for peaks versus 0.45395 for translations. Eight masks became empty and 129 previously covered shifted components lost all overlap. Independent synthetic replay. Fourteen shifted contacts were lost against translations. Bowtie overlap declined at equal exposure. No local transfers passed. Results matched translation, losing 123 nominal and 64 shifted contacts against ration. All 12 proposed bridge removals failed the constraints. Eight shifted layouts were empty versus five with translations.

Last review [36](../../archive/swarm/karla-reports/reviews/36.md) · negative. Earlier gain [03](../../archive/swarm/karla-reports/reviews/03.md) still stands. Credit applies only to the replayed comparison.

## Scoring

Measure intersection over union, contour error, missing contours, dose and runtime on nominal layouts, bowties and process shifts. Predict from nominal conditions for the shifted benchmark.

## Data and access

TwinLitho supplies synthetic 80 × 80 masks at 0.5 nm per pixel. The original notebook defines the splits and score.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-3-21) · [Submission checklist](../../SUBMISSION.md)

Check Physics 35 and hinge rows in review 03 against active-a/BASELINE.md. Compare Lovro’s t3.21 results/summary.json by split and calibration cost. The full replay arrays are outside main.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 3.21 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Check that each layout family has measurable remaining error before tuning.
2. Compare robustness to drift and gain with exposure fixed at nominal conditions.
3. Audit contour losses and runtime at equal dose, preserving every perfect case.

## Delivery requirements

Package the notebook or script, three split tables, target and error maps, virtual delivery comparison and a failure case.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
