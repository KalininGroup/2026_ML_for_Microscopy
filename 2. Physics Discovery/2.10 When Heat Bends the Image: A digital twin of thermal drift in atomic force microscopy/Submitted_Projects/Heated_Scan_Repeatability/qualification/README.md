# Before relying on a thermal restart estimate

**Check the observed response to the commanded heat.** In the declared 40-node twin, a linear first-second rise of 0.5 K from cold should produce a southwest thermometer rise of **20.411–24.717 mK** after lag and before measurement error. This is a conservative enclosure across the full source and rate box. With a simultaneous ±3 mK allowance, **a reading outside 17.411–27.717 mK contradicts the calibrated model.** No later readings are needed to issue that warning.

The check can reject a proposed restart certificate. It cannot authorize a restart, determine a unique fault or validate a microscope. The numbers below are inequalities derived from the [declared model coefficients](../cooling/physics.py), with exact rational arithmetic on their decimal values. No trials, sampled inputs or outcome files enter the derivation.

## First-second test

Let h be the commanded increment in K over the first second of a linear ramp from an independently established equilibrium. Let y be the SW temperature rise relative to the cold reading in K. Let e bound the total error after subtracting that baseline, in K. Require

    0.040822 h − e ≤ y ≤ 0.049434 h + e.

When h is positive this tests the observed fraction y/h with allowance e/h. It does not require a dedicated heat pulse. Use the actual first second of the existing programme. The 0.5 K illustration corresponds to a 10 K rise in 20 s. Slower starts can offer much weaker discrimination. If h = 0, the formula is only a cold check. Do not move the test to a later warm interval.

For this first tick alone, a verified increment range [h_low,h_high] can replace h at the respective ends. For example, if h is between 0.47 and 0.53 K and e = 3 mK, the supported SW reading is at least 16.186 mK. A contact at or below 25% gives at most 15.995 mK even at the higher input. The software's full-trace mode assumes known heating and does not implement uncertain command bounds.

| Hidden change in the model, one at a time | SW rise before measurement error for h = 0.5 K | Must flag at ±1 mK? | Must flag at ±3 mK? |
|---|---:|:---:|:---:|
| SW loses all stage contact | ≤7.907 mK | Yes | Yes |
| SW retains at most 25% of stage contact | ≤12.259 mK | Yes | Yes |
| SW retains at most 50% | ≤16.510 mK | Yes | No |
| SW retains at most 65% | ≤19.013 mK | No | No |
| Common thermal rate falls to at most half nominal | ≤12.378 mK | Yes | Yes |
| An extra 5 mW enters the SW node for the first second | ≥32.673 mK | Yes | Yes |

Contact loss changes both the source and its local heat sink, with the lateral paths retained. The other calibrated parameters can take any allowed values. “Yes” means every allowed measurement error is too small to hide this specified fault at this input. “No” means one SW reading cannot guarantee detection. For example, 18.5 mK can come from either supported operation or a half-strength contact at ±3 mK. At ±1 mK, 19.7 mK can come from supported operation or a contact at 65%. Other sensors or later ticks may help.

### Can the other corners see their own contact loss?

Multiply h by the indicated endpoints and widen by ±e. The last two columns give the calculated upper limits for those faults before measurement error, with a 0.5 K first increment. In each case only the listed corner contact changes.

| Channel | Supported response in K per K | Supported rise at 0.5 K, mK | Complete contact loss, mK | Contact at 25%, mK |
|---|---:|---:|---:|---:|
| SW | 0.040822–0.049434 | 20.411–24.717 | ≤7.907 | ≤12.259 |
| SE | 0.015010–0.018274 | 7.505–9.137 | ≤3.080 | ≤4.621 |
| NW | 0.019152–0.023302 | 9.576–11.651 | ≤4.104 | ≤6.044 |
| NE | 0.007920–0.009684 | 3.960–4.842 | ≤1.784 | ≤2.559 |

**At ±1 mK, any one of the four corner contacts breaking completely must flag on its own first reading.** At ±3 mK, only SW retains that first-reading separation. At ±1 mK even a 75% contact loss must flag at SW, SE and NW. Different lags and local conductances affect this test. A channel that is useful for the release estimate need not be the most informative at startup.

## Continue through heating and waiting

Log all four channels in SW, SE, NW, NE order, the cold baseline, the command and the uninterrupted 1 Hz clock. Confirm heater transitions on integer-second knots, with linear interpolation between them. A sampled list alone cannot establish what happened between ticks. Treat an unknown baseline, a missed sample or a different waveform as **unsupported**. If two separate readings can each err by 1 mK, the baseline difference can err by 2 mK unless common error cancels.

1. **Check continuity.** An intact channel has yₖ ≥ α yₖ₋₁ with α = exp(−1/lag) and nonnegative physical temperatures. For measured rises allow an extra (1+α)e. On NE, a fall from 100 to 60 mK at successive ticks fails even at ±3 mK. The current reading would need to be at least 68.6 mK. This can flag some lag resets. A small drop alone never proves continuity.
2. **Check accumulated heat.** Add each lagged rise since the start and compare with the two nominal accumulated responses predicted at thermal rates 0.95 and 1.05. Every allowed common rate lies between these predictions even after the heater turns down. The same monotonicity generally fails for individual readings. Scale the low prediction by 0.95 and the high by 1.05 for uncertain source strengths, then allow n e on n readings.
3. **Check every contiguous interval.** The [implementation](screen.py) maintains two running extrema per sensor and rate interval. It excludes a rate interval as soon as any window is inconsistent. An empty set for the four probes and the full observed history is a contradiction. A single interval covering the whole rate range needs only the two endpoint forecasts. Subdivision can reveal disagreements between probes about the common rate. The [proof](PROOF.md) gives the normalized calculation, its all-window extension and the first-tick coefficient bounds.

A contradiction means **withhold the model-based estimate and check calibration, command delivery, contact integrity, timestamps and sensor state**. If an electronics problem is independently isolated, the [earlier eligibility rules](../cooling/exceptions/README.md) explain how to drop a failed channel or requalify it. A suspect contact also undermines a command-only forecast. A surviving interval means only **uncontradicted so far**.

The gate does not observe the mechanical coefficients. A heat deposit on the mount exactly at the decision tick can still leave the full prior trace unchanged, as shown in the [pointwise counterexample](../cooling/exceptions/COUNTEREXAMPLES.md). A previously acceptable trace also cannot rule out a later disturbance. These limitations apply even at infinite numerical precision.

## Minimal use

The reader expects a stream of (integer tick, command rise in K, four measured rises in K after baseline subtraction). Tick zero must be cold. Use the nominal `physics` module from `heaters15`. With that directory and this one on the Python import path, the call is

~~~python
import physics
from screen import attach, inspect

grid = (0.95, 1.00, 1.05)
result = inspect(attach(physics, rows, grid), rates=grid, error_K=0.003)
~~~

This reads a supplied prefix and stops at its first contradiction. No future completion of a heating cycle is required. Invalid inputs can raise `ValueError` and must be treated as unsupported. Forecast arithmetic in `attach` uses NumPy and the public thermal modes. If nominal endpoint outputs already exist, pass `inspect` an iterator of (tick, command, four rises, nominal lagged rises by increasing rate) directly. Use the same endpoint grid and cold reference. The ordinary floating-point padding is separate from the exact first-tick proof.

A prefix through second n costs four sensor values at each of n+1 ticks, plus any separate baseline acquisition. The screen uses the full heating trace. End-of-heating and cooling readings alone do not suffice. It does not change the earlier studies, supply new wait-time savings or establish a detection frequency. Meter computation and logging overhead before any operational comparison.

## Verification

Run `python3 -IBS first_tick.py` and `python3 -IBS check_logic.py`. The first command proves the coefficient brackets with exact fractions, a nonnegative matrix series and a bounded tail. The second checks the decision logic with hand-written arithmetic fixtures, including contradictions on an interior window and mutually incompatible rate bins. No training or probe-history trial was conducted. The full-trace screen remains a proposed diagnostic.
