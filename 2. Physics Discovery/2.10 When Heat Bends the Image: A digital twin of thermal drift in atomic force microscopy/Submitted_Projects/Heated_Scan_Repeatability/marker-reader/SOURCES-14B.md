# Study 14B verification and sources

The [primary offline reader](README-14B.md) replays the registered `cap2/fusion` monitor from the Thermal Drift 2.10 project. It contains measurement fitting, thermal conditioning, released-prefix scoring and a clock calculation. It has no study generator, threshold fitting, simulator, grading masks or hardware control.

## Check the package

~~~sh
python3 verify14.py
shasum -a 256 -c SHA256SUMS14
~~~

The first command uses Python and the [pinned numerical packages](requirements.txt). It replays three saved records and checks timing independently from the signed implementation. The second checks file integrity on systems with `shasum`. No network access is needed.

The study completion digest is `f2d3d99086e42c60e4ddc19dea1f61e0fd4d5f55646eaf3645dd2a989e49bde5`. The [14B index](markercheck/sources14.json) lists the original design and result digests, numerical source hashes, extraction ranges, packaged source digests and the two independent review hashes.

- [Timing](markercheck/frozen14/gap14.py) and [interval placement](markercheck/frozen14/clip14.py) retain the capped clock and its per-visit time debit.
- The [14B prefix check](markercheck/frozen14/prefix_guard.py) accounts for additional time within a marker sweep. The [profile score](markercheck/frozen14/fusion13.py) uses the [observation likelihood](markercheck/frozen14/bayes12.py) and the original readouts.
- Other observation, sensor-conditioning and calibration routines share the verified [historical source index](markercheck/sources.json). The earlier marker address order is unchanged. Numerical extraction preserved the selected expressions and made imports package-relative.
- The [reader adapter](markercheck/study14.py) has an isolated clock and decision path. It leaves the [12B](SHA256SUMS) and [13B](SHA256SUMS13) files unchanged. Their entry points are `reader.py` and `study13.py`.

## Decision rule

The observed quantities are the initial survey, marker heights in acquisition order, four thermometer channels available strictly before release, the known sampling geometry and planned heater program. Apparent position and rate estimates come from the paid samples. The estimator considers uncertainty in thermal bending, spatial tilt and marker creep. Its lag-aware calculation uses the same observed marker profile to adjust the readout covariance and bias. It then tests consistency of the current rate with the remaining observations after accounting for plausible thermal explanations.

The evidence is a **dimensionless profile score**. The historical Bayesian log-factor threshold is inapplicable here. Larger scores favor checking the reference. The frozen strict threshold of 1.4855619804753086 agrees in the signed study's `decision.json` and its `cap2/fusion` table record. Each calibration condition contributes the 315th ascending value of the largest score per scan among 320 holders. There are six conditions formed by crossing two holder families with baseline, static tilt and detector lag. The largest of the six cutoffs applies to both looks and every holder. The reader never chooses a condition from user data.

The lag weight and local bias are internal estimates. Neither these quantities nor the score margin is a probability of a true fault. Error after a physical restart and lost motion during a pause were outside the main confirmation assumptions. A reference hold that is not mechanically continuous can invalidate the timing comparison.

## What was reproduced

The following inputs were selected before opening their scores. Heights, addresses, time sequences, released sensor data and public configuration are separated from the verification values. The original marker and temperature commitments were checked. Expected answers are accessed only after all requested decisions are final.

| Packet | Original archive and stream | Program and announcement | First and second score |
|---|---|---|---|
| [G](examples/G.npz) | `raw-0.npz`, `v0_0` | cool, 196 s | 0.2341567610, 0.6436420429 |
| [H](examples/H.npz) | `raw-1.npz`, `v0_4` | hold, 116 s | 2.5245361959, 7.1794901046 |
| [I](examples/I.npz) | `raw-22.npz`, `v0_6` | hold, 116 s | 7.4147046967, 3.4223967289 |

The [score checks](examples/checks14.json) retain the two archived scores per example and the source digests. The [position checks](examples/positions14.json) contain the fitted relative XYZ positions and apparent rates from the selected feature rows, plus marker midpoints, release times, response rows and planned scan times. These are stored fit outputs, with no device identity, hidden motion trajectory or event onset used by the reader.

The local comparison reproduced **all six scores, six XYZ fits and six apparent rates exactly**. The verifier permits absolute differences up to 10⁻⁸ in score, 10⁻⁸ nm in fitted position, 10⁻⁹ nm/s in rate and 10⁻¹⁰ s for the archived times. Equality to an archived fit checks software reproduction. It cannot establish accuracy relative to an instrument's true motion.

The three archived examples all use the standard 62/107 clock. The 50/107 exception for the 144-second announcement was checked analytically. A separate reconstruction verified all 12 combinations of public program and announcement, marker addresses, delays, 89.6 nm maximum step within a return, 23.3408 µm of travel within the two returns, exposure counts and response times. The check also covered single-look isolation, invalid packets, preservation of a prior warning through later fit failure and CSV export/import.

## Scope of the comparison

The strongest matched end-wait comparison in the [operator guide](README-14B.md) selects the best of 39 scores separately for each simulated disturbance. Both schedules pay for the same addresses, releases and 134.4 seconds of specimen trace time. The registered improvement over the end-wait group survived favorable alternatives to its calibrated thresholds. A single central pause remained competitive. The lag-agnostic detector also outperformed the nominee on one continuous case. No claim follows that modeling lag alone caused the improvement.

All four primary conditions share the same 576 simulated holders. Absolute sensitivity failed the registered joint requirement. The comparison does not establish operation on a new mount, a restart-safe instrument, faster measured throughput or improved image quality.
