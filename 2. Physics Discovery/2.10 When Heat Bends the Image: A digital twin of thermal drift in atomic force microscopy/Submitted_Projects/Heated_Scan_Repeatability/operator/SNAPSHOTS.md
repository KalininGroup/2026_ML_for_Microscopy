# Plan the two-probe temperature reports before heating

**Keep SE and NE filtering at 1 Hz. Transmit only the two cold readings and the temperatures at the planned checkpoints.** Study 20S uses the entire heater program to choose those checkpoints, including some before the heater peaks. This route requires the program to be known exactly in advance. If you do not have the required earlier readings, withhold the decision. Do not infer or interpolate them.

The target is at most **1 nm of extra XYZ displacement** at every matched exposure of one 256 s repeat compared with a cold start. This is an offline model check. It cannot authorize hardware operation or certify an image-height limit.

## Try the recorded simulation

Run from the application root in a local Python environment with NumPy and SciPy.

~~~sh
python3 -IB operator/snapshots.py --example --schedule
python3 -IB operator/snapshots.py --example --wait-s 260
python3 -IB operator/snapshots.py --example --json
~~~

The [saved example](snapshot-example/east_A.csv) contains only the required SE and NE entries of [public cycle A](full-history-example/corners_A.csv). Their time, signs, offsets and Kelvin values were copied unchanged. They are already cold-referenced, so both cold readings are zero. The heater ends at 256 s. The default demonstration uses wait 360 s, absolute time 616 s. By then 28 rows, including cold, have been sent. That costs 56 scalar values. The last report is at absolute second 576 and the next one would be due at 656. The example defaults to 1 mK error and always disables the action flag.

## 1. Fix the heater program and obtain the schedule

Use the [heater CSV](observed-example/heater_A.csv) format `time_s,stage_rise_K` with 3–128 increasing whole-second knots. Start at (0, 0), apply nonnegative piecewise-linear stage heating up to 30 K and return to zero by 1,024 s. The final ambient segment counts once.

~~~sh
python3 -IB operator/snapshots.py --heater heat.csv --schedule --export plan.csv
~~~

The command prints the scheduled **absolute seconds from heating start**, including cold at time zero. It also prints the heater file's SHA-256 digest. Keep that digest to check the program at replay. The new CSV is a blank recording template. Record the cold readings before applying heat. Maintain a fixed time origin, and keep each filter running without resets during heating and cooling.

The [signed scheduler](../snapshots/snapshot20.py) combines heater knots, integer midpoints, early checks and fixed offsets after the final knot. Repeated times count once. Always generate the list for the chosen program. The earlier eight-report cooling schedule cannot replace these measurements.

## 2. Record only the released rows

Use this exact header in a UTF-8 CSV of at most 64 KiB.

~~~csv
time_s,SE_K,NE_K
~~~

Enter finite readings in K on a consistent datum for each probe. A physical cold baseline must be measured. The program subtracts that row once. Absolute Kelvin or signed rises relative to a common reference are both usable when their offsets remain fixed.

For a heater ending at second H and a current extra wait W, include the cold row and every scheduled row through **H + W**. Use absolute seconds in the file. Omit future rows entirely, including blank template rows. Extra columns, unplanned observations, changed order or missing required readings block use. W must be an integer from 0 through 1,800.

## 3. Confirm applicability before requesting a decision

If any condition is unknown, leave its flag off. The launcher will withhold the recommendation.

| Confirmation | Required independent evidence |
|---|---|
| `--confirm-program` | The entire heater command and reporting plan were fixed before heating. The exact command was applied. |
| `--confirm-calibration` | The 40-node apparatus applies. Relative thermal rates and the sensor positions are known. One common rate multiplier lies in [0.95, 1.05], with fixed ±5% limits on the absolute heater-site gains and the 18 mechanical coefficients. |
| `--confirm-origin` | A common time and XYZ origin, measured cold offsets and unchanged stage response, loads and geometry apply. |
| `--confirm-history` | Initial equilibrium and stage-only heating. No additional heat, cooling below ambient or reheating during the wait. |
| `--confirm-filters` | SE and NE retain calibrated 1.9 s and 3.3 s lags respectively, updating every second even without transmission. Omission of other reports has no thermal effect. |
| `--confirm-frame` | Cold and repeated comparisons use identical next forcing and the same 128 × 128 frame. First exposure occurs 96.0041015625 s after restart. |

Use `--error-mK` for a simultaneous absolute bound **after cold subtraction** on both probes and all required reports. Include residual bias, reading, baseline and quantization error. A standard deviation alone is insufficient. Replace the illustrative wait and error below with verified values.

~~~sh
python3 -IB operator/snapshots.py --heater heat.csv --reports released.csv \
  --wait-s 260 --error-mK 1 --confirm-program --confirm-calibration \
  --confirm-origin --confirm-history --confirm-filters --confirm-frame --json
~~~

Optionally add `--expected-sha256` followed by the digest saved at planning. A mismatch blocks use. Any deviation from the actual commanded history also invalidates the check, even if the planned file itself is unchanged.

## Read the result

- **First historical support** is the earliest wait that met the target using the readings available then. The current bound is evaluated at W.
- **First support from now** is the earliest modeled opportunity at or after W. The forecast stops one second before the next required report, or at wait 1,800 after the final report. A future forecast never sets the current action flag. Recheck the conditions at the selected tick.
- The reported charge is two times the number of transmitted rows through that opportunity, counting cold once per probe. A repeat at wait w begins at H + w. First exposure is H + w + 96.0041015625 and the pair ends at H + w + 256. Instrument and processing overhead remain unverified.
- `WITHHOLD` and `REFUSED` both block a recommendation. They return exit codes 3 and 2. `EXAMPLE_ONLY` and `MODEL_SUPPORTS_REPEAT` return 0. Check the status and current action flag separately.

## How much reporting did this save?

In [the independently reviewed simulation](../snapshots/audit/RESULTS.md), 384 fresh histories with a 1 mK allowance averaged **61.67 transmitted values versus 2,747.98** for the complete four-channel benchmark. That was 97.76% less reporting. Restart came 0.4375 s later on average, with a worst delay of 2 s. In the shifted 3 mK test, one of 192 histories incurred a 7 s delay. The delay criteria held at the population-summary level. They supply no universal two-second guarantee. The filters still sampled at 1 Hz, so these results do not demonstrate lower sensor power, hardware cost or measurement count.

The [source check](check_snapshots_static.py) verifies the selected strings, timing list and public interfaces without executing a solver. Run `python3 -IB -S operator/check_snapshots_static.py`. The numerical comparison uses only the selected reports and the [signed simple forward model](../snapshots/simple19.py).
