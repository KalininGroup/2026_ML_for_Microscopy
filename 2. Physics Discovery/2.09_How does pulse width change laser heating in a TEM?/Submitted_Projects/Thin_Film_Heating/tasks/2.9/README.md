# 2.9 · Laser pulse heating in TEM

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L555-L564) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Frane](../../team/FRANE.md) · P1 · medium effort · Preliminary

Estimate how much shortening a laser pulse changes heating of tungsten selenide on two substrates.

[Baseline](../../tasks/2.9/baseline) · [Solutions](../../tasks/2.9/solutions) · [Research](../../tasks/2.9/research) · [Frane](../../tasks/2.9/solutions/frane) · [physics-b notes](../../shared/physics-b/BASELINE.md)

**Local evidence** · Frane’s model predicts MoSe₂ medians of 605 K at 10 ms and 536 K at 300 µs, both at 9.2 mW.

Matched numerical checks on 576 pairs traced the long-pulse disagreement to spectral precision. With the higher-precision reference, the interface method reduced mean error versus flux by factors of 364.5 and 500.8 at 0.3 ms. At 10 ms the factors were 1.31 and 0.99. The long-pulse ordering is inconsistent. This tests solver error only. A fitted 62 K median reduction has overlapping temperature ranges. The continuous-wave reference contributed to calibration. The solver check does not validate absolute temperatures. Earlier comparisons are retained in research/history-1217.json.

Last review [30](../../archive/swarm/karla-reports/reviews/30.md) · blocked or inconclusive.

## Scoring

At 9.2 mW compare 10 ms pulses on both substrates and 300 µs on MoSe₂. Report temperature ranges, zero-power and continuous-wave checks. No independent transient temperature measurement exists.

## Data and access

Frane’s curves and annotations are tracked. The separate recovery verified two published movie references but lacked a verified starter archive and authoritative frame-to-power mapping.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-2-9) · [Submission checklist](../../SUBMISSION.md)

Read agents-f1/heat29/results.json and regions.json first. With the verified starter unpacked as starter in a fresh copy of heat29, run python3 heat.py --starter starter --out out --power 9.2 --widths 10 0.3.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 2.9 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Verify the exposure table and power assigned to frame 78 in both movies.
2. Check zero power and compare the uncalibrated model with the fitted continuous-wave reference.
3. Compare paired pulse durations under the same uncertain inputs and quantify sensitivity to beam dimensions.

## Delivery requirements

Package the adjustable model, cooling curves, uncertainty ranges and two annotated regions. State the recommendation and the measurement that could overturn it.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
