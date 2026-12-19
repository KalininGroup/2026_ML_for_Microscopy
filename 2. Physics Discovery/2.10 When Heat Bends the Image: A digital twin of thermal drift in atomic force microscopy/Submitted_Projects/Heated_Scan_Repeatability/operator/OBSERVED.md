# When do four corner probes support one repeat?

Run this offline check **after the stage has returned to its ambient command**. It compares the next 128 × 128 scan with an otherwise identical cold start. The target is the maximum additional Euclidean XYZ displacement at their matched exposures. A 1 nm target applies to this frame and these exposures. A height-error criterion, actual thermal equilibrium and hardware safety are separate questions.

The [earlier operator launcher](README.md) still handles nominal or bounded calibration with one to four probes. This 16C reader needs the **entire four-probe cooling prefix**, including the first release at the final heater knot. It uses a tighter physical observer and reports the earlier controls alongside it. It never starts a scan.

## Replay an existing public example

Use the existing Python, NumPy and SciPy environment from the application root. The commands read local files only.

~~~sh
python3 -IB operator/observed.py --example --through-s 300
python3 -IB operator/observed.py --example --through-s 300 --json
python3 -IB operator/observed.py --example --timeline example-checks.csv
~~~

The [stage history](observed-example/heater_A.csv) and [four recorded channels](observed-example/corners_A.csv) come from the public simulated cycle A. Heating ends at absolute time 256 s, which already includes a 72 s ambient tail. Extra wait 0 corresponds to 256 s and extra wait 300 to 556 s. The stored prefix extends through wait 360. The example defaults to a 1 mK total error allowance. It can illustrate a crossing, but its **action flag always stays false**.

In the reported 16C simulations, the observer saved a mean 12.849 s over HF with exact baseline-subtracted signals. On the separate bounded 1 mK diagnostic it tied HF. The observer has to undo a sensor lag, which can magnify uncertainty in consecutive readings. Never use zero as the error budget just to obtain an earlier crossing. No new study, hidden parameter or fitted controller is used in the launcher.

## Supply your own data

The heater CSV requires the exact columns `time_s,stage_rise_K`. Give 3–128 knots at increasing integer times from zero through at most 2,048 s. The first and last stage rises must be zero, with some positive heating and every rise in [0, 30] K. Values between knots are linear. Several heating periods are allowed. Set the last knot to the actual start of the uninterrupted observation interval, crediting any earlier ambient tail once.

The temperature CSV requires all six columns in this exact order.

~~~csv
time_s,stage_rise_K,SW_K,SE_K,NW_K,NE_K
~~~

- Use the same absolute clock as the heater file. Include consecutive 1 Hz samples through the last check. The synchronized stage command must stay at zero from the final heater knot onward. New heating invalidates this interval.
- With `--basis rise`, supply four **cold-subtracted** corner values in K. Start at the final heater tick or supply the whole record from tick 0. The baseline must be independently recorded at initial equilibrium. Subtract it once without re-zeroing at cooldown.
- With `--basis cold-row`, supply the whole series of absolute Kelvin readings from the cold tick 0. The reader subtracts those initial values once. If pre-cooling rows are included, their reported stage values must match the heater history.
- Extra waiting ticks run from 0 through 1,800 seconds inclusive. Use `--through-s W` for a retrospective check through wait W. The reader stops reading at that tick. A future line cannot change the selected prefix. Omit the option to consider the full file.
- Specify `--error-mK` for actual data, in **millikelvins**. This is one simultaneous absolute error bound on all four baseline-subtracted readings at every tick, including baseline error, time-varying offsets, quantization and electronics. A standard deviation alone is insufficient.

## Before declaring compatibility

Without all three confirmations and an explicit error allowance the reader withholds the recommendation. A flag records your independent verification. The software cannot establish these conditions from four traces.

| Required flag | Conditions you must already have established |
|---|---|
| `--confirm-calibration` | Same calibrated 40-node apparatus and stationary geometry. One common thermal clock factor in [0.95, 1.05]. Each effective stage source is within ±5% of its nominal value, including the absolute drive scale. All 18 coefficients of the six-load mechanical map lie inside the specified ±5% box. The sensor channels and lag constants are fixed. |
| `--confirm-frame` | One 256 s repeat in the same XYZ frame, with identical next-stage forcing, unchanged mechanical transfer and the same 128 × 128 raster. Exposures begin at 96.0041015625 s after restarting. Each line includes 1.05 s of trace and 0.20 s of retrace. |
| `--confirm-history` | Equilibrium before the first heat, independently recorded cold baseline and complete nonnegative stage-only command. Carried 1 Hz filter states with lags SW 1.2, SE 1.9, NW 2.6 and NE 3.3 s, uninterrupted across heating and cooling. No independent source, dropped tick, sensor reset, reheat or subambient cooling. The error bound covers every check. |

The [earlier calibration box](../cycles/ROBUST.md) documents the six loads. **The new observer additionally needs a known absolute effective input scale.** The cancellation of an arbitrary common input gain in a probe-only ratio cannot justify this command-dependent calculation. Local changes to links, loss terms, heat capacity or probe placement are outside the supported model. Withhold whenever the calibration, frame, history or error budget is uncertain.

After reviewing the declarations, substitute your own files and verified allowance. The example value of 1 mK is illustrative.

~~~sh
python3 -IB operator/observed.py --heater program.csv --temperatures corners.csv \
  --basis rise --error-mK 1 --tolerance-nm 1 \
  --confirm-calibration --confirm-frame --confirm-history \
  --timeline observed-checks.csv --json
~~~

## Interpret the four bounds

| Field | What it uses |
|---|---|
| `command_nm` | The known heater history and bounds across the permitted common rate and loading ranges |
| `four_nm` | The smallest of the four error-protected lagged-probe upper bounds, carried through continuous ambient cooling |
| `HF_nm` | The tighter of command and four-probe bounds |
| `observer16_nm` | The tighter of HF and the 16C observer. The observer bounds the four slow thermal coordinates and a consistent range of cooling rates using the earlier measurements. |

The first supporting wait for each rule is reported separately. The current recommendation is evaluated only at the latest supplied tick. A conflict in the model intervals invalidates this tick and all subsequent ones. Any earlier printed crossing is historical. If the stage has changed, begin with a new complete history.

- `action_flag` can become true only for declared compatible user inputs with a valid combined bound at or below the chosen tolerance. This is a conditional model decision. Independent instrument checks remain necessary.
- `observer_changes_decision` reports whether 16C passes at the selected tick while HF does not. All policies use the same thermometer error allowance. The comparison is between readings of the same episode.
- `hardware_command` is always false. No physical reset or throughput improvement is demonstrated here.

Exit codes are 0 for model support or an example, 3 for a withheld decision and 2 for malformed or incompatible data. A new timeline path is required. Unsupported input must never be treated as a pass.

## Reuse the input layer

From the staged `operator/` directory, the following prepares the four columns and the elapsed prefix without evaluating any policy.

~~~python
from observed import prepare_arrays

record = prepare_arrays("observed-example/heater_A.csv",
                        "observed-example/corners_A.csv",
                        basis="rise", error_mK=1, through_s=300)
print(record.readings.shape, record.end_s, record.through_s)
~~~

The resulting read-only arrays are `knots` (seconds and K), `readings` (W+1 by 4 cold-subtracted K) and `baseline` (zero, since subtraction has already happened). `error_K` is converted once from mK. `observed.assess(...)` supplies the gate, decision dictionary and per-tick history. Array preparation by itself establishes no physical compatibility.

The [input tests](test_observed_inputs.py) cover malformed future lines, omitted or reordered data, cold subtraction, wrong units and missing confirmations without invoking a numerical solver. Run `python3 -IB operator/test_observed_inputs.py`.

### Provenance

The command is an unmodified copy of [standard A](../background/twin/replay/software/inputs/standard/A.csv). From the existing [cycle A wait table](../cycles/repeat/A/waits.csv), only the four `*_relative_K` columns and waits 0–360 were selected. Their original decimal strings were retained. The CSV uses absolute time 256 + wait and the documented zero stage command during the wait. No stored displacement, hidden initial state, grading outcome or simulated 16C test record is an input. The archived example demonstrates format and conditional arithmetic only.
