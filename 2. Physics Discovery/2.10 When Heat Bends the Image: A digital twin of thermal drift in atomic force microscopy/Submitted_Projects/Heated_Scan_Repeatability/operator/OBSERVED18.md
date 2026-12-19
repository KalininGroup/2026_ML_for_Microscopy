# Optional 18N cooling comparison

This offline command asks **when a new 256-second repeat could meet the 1 nm XYZ carryover target**. It compares the full 18N rule with the strongest combination that omits its shared-source lag contrasts. It also displays the historical 16C observer, four probes and the individual forward controls. Use the same calibration, measured prefix and error allowance for all eight curves.

This is a conditional calculation for a single matched repeat. The command never operates an instrument. A model-supported tick cannot establish instrument safety, physical accuracy or greater measured throughput. Keep [the original 16C route](OBSERVED.md) available as an independent entry point.

## Start with a saved prefix

Use an existing Python environment with NumPy and SciPy. Run from the folder containing `operator/` and `noise/`.

~~~sh
python3 -IB operator/observed18.py --example
python3 -IB operator/observed18.py --example --through-s 300 --json
python3 -IB operator/observed18.py --example --error-mK 3 --timeline check-18.csv
~~~

The example reuses [public heater A](observed-example/heater_A.csv) and [its recorded temperature columns](observed-example/corners_A.csv) from the 16C reader. These are previously saved simulations. The heater file ends at 256 s, already including 72 s of ambient waiting. The available prefix covers 0–360 additional seconds. The default example allowance is 1 mK. Changing the allowance changes the uncertainty budget only. No new noise or history is generated. The example's action flag is always false.

## Use your own data

Use the [same input format as 16C](OBSERVED.md). The command imports the existing `observed.prepare_arrays` parser. Keep the six thermometer columns in this exact order.

~~~csv
time_s,stage_rise_K,SW_K,SE_K,NW_K,NE_K
~~~

- The heater file contains `time_s,stage_rise_K`. Supply the complete piecewise-linear nonnegative history from equilibrium back to zero stage rise, with 3–128 increasing integer-second knots starting at zero, at most 2,048 seconds long, and a maximum rise of 30 K.
- The thermometer file contains simultaneous readings on every whole second. The first eligible observation is at the heater file's final tick, called wait 0. The stage rise remains zero thereafter. The full cooling prefix is required, including wait 0. A missed tick or reheating invalidates the interval.
- With `--basis rise`, use K relative to the measured equilibrium baseline and begin the file at the final heater tick or supply the complete history. With `--basis cold-row`, supply absolute K starting at equilibrium tick zero. The parser subtracts that cold reference once.
- `--through-s W` means extra elapsed seconds after the last heater knot, inclusive. Use 0 through 1,800. No subsequent thermometer row enters the selected prefix. Without this option the last supplied row is the decision tick.
- `--error-mK` is the simultaneous **absolute error bound after baseline subtraction**, covering all four channels and every tick including readout, baseline uncertainty, quantization and variable bias. Enter millikelvins. The adapter passes kelvins to the controller. If two independent worst-case errors of 0.5 mK could add in a difference, budget 1 mK. A standard deviation does not establish a hard error bound.

### Required declarations

Decline the recommendation if any of these conditions lacks independent support.

| Flag | Conditions you have verified |
|---|---|
| `--confirm-calibration` | The original 40-node topology, eigenvectors, relative rates, sensor positions and 1 Hz lag model apply. The single common rate multiplier lies in [0.95, 1.05]. Each driven site's effective input scale and each of the 18 mechanical coefficients are inside their ±5% boxes. No unbounded common input gain. |
| `--confirm-frame` | Same physical XYZ frame, same future forcing and same apparatus for the cold and restarted comparisons. The 128 × 128 repeat begins exposing at 96.0041015625 s, ends at 255.7958984375 s and occupies 256 s. |
| `--confirm-history` | Cold equilibrium before any heat, measured cold offset, continuous 1 Hz updates in SW, SE, NW, NE order with lags 1.2, 1.9, 2.6 and 3.3 s. No other heat source, subambient forcing, missing history, filter reset or new heating during the wait. The error budget covers all observations. |
| `--confirm-origin` | The heater and temperature records share a fixed known time origin and cold datum. The same heater-site response, mechanical loads and clock scale persist throughout the history and repeat. Earlier and later readings cannot come from different configurations. |

Only after independent verification, substitute the real filenames and actual error allowance in this example.

~~~sh
python3 -IB operator/observed18.py --heater heat.csv --temperatures corners.csv \
  --basis rise --error-mK 1 --confirm-calibration --confirm-frame \
  --confirm-history --confirm-origin --timeline checks.csv --json
~~~

## Read the result

| Method | Meaning |
|---|---|
| `combined` | Full 18N bound. First supported tick among the shared-lag rule and the remaining sufficient controls, subject to all consistency checks. |
| `union_control` | Best available bound from 16C, the signed command and the screened forward model. This is the main comparison for the incremental value of the lag information. |
| `observer16` | Earlier 16C observer with its heater and probe fallback. |
| `command18` and `screen18` | The newer signed heater-only bound and the forward bound restricted by thermometer agreement. |
| `shared_lag` | The bound that uses the same unknown heater input scales across time. It uses contrasts at 5, 15, 35, 65, 110, 180 and 280 seconds as available. |
| `HF` and `four` | Earlier heater-plus-probe bound and carried four-probe bound. |

The threshold is fixed at **≤1 nm**. The displayed current bounds all use nm. A check against a weaker earlier observer cannot establish an advantage over the union. Compare the first supported waits for `combined` and `union_control`. A zero difference means a tie. A missing crossing is reported as pending, with no imputed waiting-time saving.

For heater history duration D and first supported wait W, the earliest modeled restart is D+W seconds from the cold start. Its first exposure is D+W+96.0041015625 seconds and the full repeat slot ends at D+W+256. Each wait includes W+1 simultaneous cooling ticks and four times that many corner readings. The prior heater duration, lag history and cold reference remain required. These times exclude real software, operator and instrument overhead.

- `first_observed_opportunities` reports the first supported tick and full time costs for each rule. `observed_wait_difference_s` is the other wait minus the combined wait, only when both have been observed without conflict.
- `action_flag` can be true only at the latest supplied tick for declared compatible user data. `changes_union_at_current_tick` tells whether adding the lag rule matters at that tick. `hardware_command` is always false.
- A contradiction in any protected model blocks every recommendation from that point onward. An apparently favorable alternative cannot override the conflict. Retained earlier crossings are historical only.
- An evaluated example or model-supported repeat returns exit code 0. A withheld decision returns 3. Invalid, missing or incompatible inputs can return 2. Treat either refusal status as no authorization.

The optional timeline CSV has one row per cooling tick. Empty bounds indicate a conflict. A new filename is required. The [static contract check](check_static18.py) runs without importing a solver or reading a measurement. Run `python3 -IB -S operator/check_static18.py`. This check verifies the parser and controller interfaces. It does not validate the numerical model.

The [adapter](observed18.py) calls only `controller18.prepare(rescan15.setup())` and `controller18.bounds(S, knots, readings, baseline, error_K)` for its numerical comparison. Importing the adapter never starts an experiment. The [controller](../noise/controller18.py) and its dependencies must be staged together.
