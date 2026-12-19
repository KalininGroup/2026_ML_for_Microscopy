# When does the next raster reproduce a cold start?

The [organizer's repeat-cycle suggestion](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/main/2.%20Physics%20Discovery/2.10%20When%20Heat%20Bends%20the%20Image%3A%20A%20digital%20twin%20of%20thermal%20drift%20in%20atomic%20force%20microscopy/ThermalDrift.pdf) asks about direction and time course under the same conditions. A stage temperature at ambient does not imply an equilibrated head and mount. This note compares identical programmes with and without heat remaining from earlier cycles. The scope is the supplied [40-node linear RC model](../background/twin/replay/software/physics.py), with its fixed signed mechanical response, registered scan clock and no random electronics noise.

**For a 1 nm maximum difference in XYZ over the raster, allow 259 additional ambient seconds after programme A and 329 after B for one repeat.** If the same programme will repeat indefinitely, the respective waits are 262 and 331 s. These are arithmetic consequences of the synthetic coefficients. They are not validated instrument cooldown times.

## What was compared

Both [declared examples](../background/twin/replay/software/example_inputs.py) heat from 0 to 10 K above ambient over 48 s, hold through 112 s (A) or 160 s (B), then cool linearly for 72 s. The cycle ends at 256 s. The existing 72 s or 24 s at ambient is already counted. The wait W below is extra, before starting the next 256 s programme. The clock reads 128 × 128 exposure centers from 96.0041015625 to 255.7958984375 s after that restart.

The target is the maximum, over those centers, of the Euclidean norm of the repeat-minus-cold XYZ vector in nm. It is neither an RMS nor an image-height limit. A finite tolerance need not preserve the sign of a component close to zero. The example tolerances are design choices.

| Programme | Tolerance | First whole W for the next repeat | Norm 1 s earlier → at W | Sufficient W by triangle / prefix | First W for all identical repeats | NE only / four probes for the next repeat |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.2 nm | 471 s | .200803 → .199325 | 473 / 471 | 472 | 474 / 474 |
| A | 1 nm | 259 s | 1.005938 → .997991 | 265 / 259 | 262 | 269 / 268 |
| A | 2 nm | 174 s | 2.014070 → 1.997147 | 182 / 174 | 179 | 188 / 187 |
| B | 0.2 nm | 544 s | .200115 → .198650 | 545 / 544 | 544 | 546 / 546 |
| B | 1 nm | 329 s | 1.007412 → .999599 | 334 / 329 | 331 | 338 / 337 |
| B | 2 nm | 243 s | 2.001284 → 1.984926 | 250 / 243 | 245 | 255 / 254 |

The last three timing columns are in seconds. Probe decisions carry the entire lag filter history. Four probes use the smallest of four separately justified bounds. The uncalibrated comparison of a corner reading to the temperature of the whole device has no such guarantee.

### Choose the reset target first

The next scan benefits from 96 s between restarting heat and reading the first pixel. At the 1 nm raster waits, the mount is still 0.359 K above ambient for A and 0.370 K for B at the instant of restart. The restart displacement differences are still 2.192 and 2.155 nm. If the full heating trajectory matters, begin the comparison at zero local time instead.

| Quantity to protect on one repeat | A | B |
|---|---:|---:|
| XYZ difference ≤1 nm at every raster exposure | 259 s | 329 s |
| XYZ difference ≤1 nm from the instant of restart | 355 s | 425 s |
| Every internal temperature and every lagged probe within 0.1 K of a cold start | 440 s | 514 s |

No positive-heating history reaches exact thermal equilibrium after a finite wait in this stable linear model. The last criterion compares thermal states, which is stronger than a test on the four probes alone.

## Check all three directions

Without extra waiting the maximum XYZ difference is **10.044190 nm for A** and **19.187342 nm for B**, both at the first exposure. This is proven by a derivative sign check for these two histories. It does not hold for arbitrary thermal networks. Individual axes can have different peak times.

| Programme | Signed X at largest magnitude | Signed Y at largest magnitude | Signed Z at largest magnitude |
|---|---|---|---|
| A | −10.042754 nm at 96.0041 s | −0.502883 nm at 203.0416 s | +0.084116 nm at 196.6850 s |
| B | −19.130691 nm at 96.0041 s | +1.459777 nm at 96.0041 s | −0.199490 nm at 96.0041 s |

For A the Z difference at the first exposure is only −0.011132 nm. Judging Z alone at the initial pixel would miss the later reversal. The [extremum calculation](THEORY.md) identifies adjacent sample times around every possible stationary point. Six candidate exposures suffice for each programme at zero wait.

At the one-repeat 1 nm waits, the actual per-axis residuals evolve as follows. Times are local to the next programme, XYZ entries are in nm.

| Programme | First sample at 96.0041 s | Row 64 at 176.0041 s | Last sample at 255.7959 s |
|---|---|---|---|
| A | (−.956, −.283, .046) | (−.506, −.174, .028) | (−.274, −.103, .016) |
| B | (−.951, −.304, .049) | (−.509, −.183, .029) | (−.278, −.107, .017) |

The largest instantaneous velocity discrepancy over the raster interval falls from 0.1050 to 0.00794 nm/s for A and from 0.2101 to 0.00780 nm/s for B. No claim of identical direction is possible near a zero of the cold trajectory. Wherever its displacement magnitude is at least 10 nm, a ≤1 nm XYZ difference limits the angle to arcsin(0.1), about 5.74° in the same frame.

## Monitoring with one corner thermometer

Under the exact stage-only forcing assumptions, let y be the **bias-removed, lagged NE temperature rise** at a 1 Hz restart tick in K. The output includes a −0.02 K offset, so add 0.02 K once when removing that bias. If earlier heating was nonnegative and began at equilibrium, a sufficient bound for the next raster is **49.393 y nm**. With simultaneous absolute measurement uncertainty e, replace y by y+e. A negative upper value is inconsistent with the model. The 1 nm condition is y+e ≤ 1/49.393 K, about 20.2458 mK. Use the unrounded ratio when testing equality.

The factor assumes the specified network, no unmodeled heat sources, known bias and lag, no reset of the lag filter, and a delay of at least 96.0041015625 s to the first pixel. Changing the apparatus or acquisition clock requires recalculation. A high value means the check is inconclusive. It does not prove the instrument is too hot to scan. A drifting bias, missing input history or unsupported calibration invalidates the guarantee. See the [sensor proof](SENSORS.md) for how much of the slow motion the probes see and a more conservative alternative for unknown initial heat.

## Reproduce the arithmetic

Run `python3 -IB check_reset.py ../background/twin/replay/software` here with NumPy and SciPy available. Optionally pass the directory containing the original `physics.py` as the first argument. The [checker](check_reset.py) reads source code only, uses no random draws or held results and writes no files. The [functions](reset_bound.py) need only NumPy. The sign tests and extrema follow analytic bounds, evaluated with double-precision arithmetic. The independent state-transition checks cover the selected times and filter recurrence. They do not establish parameter accuracy or experimental repeatability.

## Inspect the experiments

[Actual delay table](decision.csv) · [Paired simulations](repeat/summary.json) · [Fresh histories and controls](HEATER_REVIEW.md) · [Mathematical review](checks.md)

From this folder run `python3 -IB verify_saved.py repeat` for all 7,202 recorded waits. Run `python3 -IB check_reset.py ../background/twin/replay/software` for the equilibrium, memory and thermometer calculations. The nominal corner argument is in [SENSORS.md](SENSORS.md) and the parameter sensitivity extension is in [ROBUST.md](ROBUST.md). To repeat both cycles and render the stored display, follow [the root instructions](../README.md).
