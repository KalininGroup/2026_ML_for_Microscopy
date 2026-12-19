# 2.10 · Simulate thermal drift in AFM

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L566-L579) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Frane](../../team/FRANE.md) · P0 · medium effort · Replayed gain

Show how temperature changes cause three-axis drift and distort a timed AFM scan.

[Baseline](../../tasks/2.10/baseline) · [Research](../../tasks/2.10/research) · [physics-b notes](../../shared/physics-b/BASELINE.md)

**Local evidence** · Two-lag estimator cut synthetic rescan error from 1.399 to 0.287 nm on power programme B.

The stage warmed another 8.71 K during the power hold. With temperature fixed, the same method worsened error from 2.419 to 3.664 nm on C1 and 2.703 to 4.270 nm on C2. Shared bias removal also failed. On two nonlinear synthetic programs, adaptive correction reduced rescan error from 0.391 to 0.241 nm against the linear control. With a shared 0.05 K offset it reduced error from 0.494 to 0.417 nm. The adaptive method used the known sensor noise level. Dynamic correction beat both controls across six synthetic programs with and without constant offset. Clean power and clamp errors were 0.252 and 0.288 nm. Time-varying offsets remain untested here. Independent synthetic check. Correcting the intercept lost all six nonambient comparisons against leaving it unchanged. Independent synthetic check. Delayed correction worsened nonambient starts on every programme versus leaving them uncorrected. All eight offset and start pairs shared an initial observation. Drift effects changed sign across programmes on both boundaries. Both corrected delays lost all six stressed comparisons in synthetic replay. Early errors alone ruled out tenfold gains. Charge 2272 retained its transport failure. The original remote output passed checksum verification without a retry. Independent synthetic replay. Accumulated error in six rows exceeded the full tenfold error allowance in all six stressed comparisons. Both clean groups remain unresolved. The earlier serialization failure remains charged. Synthetic replay. Three rows exceeded all six stressed budgets by factors of 2.46 to 8.27. Both clean cases remain undecided. Three rows excluded every stress target and the clean clamp target. Clean power remained undecided. No full candidate run.

Last review [37](../../archive/swarm/karla-reports/reviews/37.md) · negative. Earlier gain [15](../../archive/swarm/karla-reports/reviews/15.md) still stands. Credit applies only to the replayed comparison.

## Scoring

No official scalar. Compare residual height error in a simulated rescan under a separate temperature programme. Keep constant heater power distinct from a true temperature plateau.

## Data and access

The simulator generates a reference surface, timed raster and four sensor traces. Programme A fits the estimator. B changes heater power. C1 and C2 exercise actual temperature plateaus.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-2-10) · [Submission checklist](../../SUBMISSION.md)

From physics-b run python3 src/t210_thermal_drift.py for the original A/B comparison. Review 15 gives the two-lag fit and the separate constant-temperature comparison.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 2.10 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Plot sensor lag and vertical displacement throughout both true temperature holds.
2. Compare a state estimator against instantaneous and two-lag controls without refitting on the test programme.
3. Report axis errors, scan distortion and sensitivity to shared sensor bias by programme.

## Delivery requirements

Provide a reproducible notebook or script, virtual sensor and displacement plots, paired height maps and a second independent heating programme. Document the plateau failures.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
