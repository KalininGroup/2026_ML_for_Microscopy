# 2.7 · Simulate AFM scanning

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L537-L545) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Frane](../../team/FRANE.md) · P1 · medium effort · Negative

Build a Python model showing how probe shape, feedback and scan settings change an AFM height image.

[Baseline](../../tasks/2.7/baseline) · [Research](../../tasks/2.7/research) · [physics-b notes](../../shared/physics-b/BASELINE.md)

**Local evidence** · 0/30 paired simulations passed both criteria. Correcting force worsened height error on 29 pairs.

The correction lowered mean peak excess from 0.933 to 0.911 nN but raised mean height error from 0.034 to 0.059 nm. Each of ten seeds contributes three related observations. On four new synthetic surfaces, previous-row feedback reduced height error from 0.1250 to 0.0663 nm against equal-gain feedback. Mean peak force excess rose from 0.2404 to 0.2471 nN. The blend gave 0.0670 nm and 0.2391 nN. On nine synthetic surfaces, memory reduced height error from 0.09285 to 0.05041 nm versus slope. Two tilt settings increased peak force. Independent synthetic check. First-line prediction lost to memory on all eight seeds. Peak force rose on 12 of 16 tilt settings. Independent synthetic check. The bounded predictor produced no output after a connection timeout on charge 1761. No replay score is available for that arm. Identical histories on 24 smooth and jump pairs imply first-line and full-image error floors of 0.018512 and 0.005344 nm. Both exceed the tenfold targets. In synthetic replay stiffness improved visible-jump height error by a factor of 1.23. Peak force rose in five of 24 tilted settings against bounded control. The masked first-sample floor exceeded the tenfold target. Independent synthetic replay. Height error improved 1.181×. Against detection alone the pause raised peak force on all eight tilted immediate releases and none of eight persistent jumps. Synthetic replay. Half correction raised mean absolute force error on all 24 visible tilted jumps against pause. Projection improved first-line height but lost full-scan accuracy at every visible duration versus pause. Force error increased in 21 of 24 tilted cases.

Last review [22](../../archive/swarm/karla-reports/reviews/22.md) · negative.

## Scoring

No official scalar. The local comparison requires both low height error and limited peak force overshoot on matched synthetic scans.

## Data and access

The contact-mode simulator generates synthetic height and stiffness arrays locally. Its feedback gains and material response lack independent physical calibration.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-2-7) · [Submission checklist](../../SUBMISSION.md)

From physics-b run python3 src/t27_afm_twin.py for nominal, blunt, fast and high-force examples. The later paired test uses a different reference, detailed in the second experiment.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 2.7 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Use identical synthetic surfaces and disturbances for each controller.
2. Sweep one feedback parameter at a time and plot height error against peak force by speed.
3. Check whether a gain survives omitting each seed and preserves both criteria.

## Delivery requirements

Package the Python API and scan comparisons with units, model assumptions and a clear separation between simulation and physical validation.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
