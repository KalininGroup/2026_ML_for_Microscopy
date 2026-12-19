# Check one repeat with the full thermometer history

**Use this reader when all four thermometers were recorded from cold equilibrium, through heating and cooling, to the current second.** Study 19C compares two ways of using that same record. Both ask whether carryover from the previous heating program can add at most **1 nm of XYZ displacement** at every pixel of one subsequent matched scan, at the selected whole-second wait and every longer wait.

If the earliest recorded data begin at shutdown, use the [18N cooling-only reader](OBSERVED18.md) under its assumptions. Do not fill in missing heating measurements. These commands make no hardware changes and cannot establish instrument readiness.

## Try cycle A

From the repository root in the NumPy and SciPy environment, run

```sh
python3 -IB operator/full_history.py --example --error-mK 1
python3 -IB operator/full_history.py --example --error-mK 3 --through-s 300 --json
python3 -IB operator/full_history.py --example --error-mK 1 --timeline cycle-A-bounds.csv
```

All three commands use the same recorded simulation. Changing the allowance changes the assumed error bound and adds no synthetic noise. The example always disables the action flag. Look for `EXAMPLE_ONLY` on a consistent run. Choose a new filename for each timeline.

The [stage program](observed-example/heater_A.csv) ends at **256 s**, including an ambient tail of 72 s. Wait zero is the program’s final tick. The [full trace](full-history-example/corners_A.csv) extends through 360 extra seconds. The last timestamp is therefore 616 s. There are 617 simultaneous rows and 2,468 individual readings, including the cold row once. With `--through-s 300`, only rows at times 0–556 s enter the calculation. The 557 rows contain 2,228 readings. No later thermometer row is used.

## Read the decision

- **19C combined** takes the smaller valid bound from the control and the joint branch. The **control** combines [18N](OBSERVED18.md) with the simpler full-history rules. Comparing `complete` with `control` isolates the effect of the joint contrasts. Comparing with `before` includes the simpler improvements too.
- **Joint branch alone** uses the same unknown heater response and decay clock across the record. It tightens the thermal enclosure at shutdown and, if available, at 64 s of extra waiting. The remaining rows show a heater-only bound, the absolute temperature envelope, temporal contrasts, the first-mode constraint and a single-reading amplitude limit. The [controller](../heating/controller19.py) supplies all nine curves.
- **Current nm** is the bound at the latest selected tick. **First wait** is the first observed extra second at or below 1 nm, using unrounded bounds. A positive difference means the other rule first passed later than 19C. A dash means a paired difference is unavailable. No future crossing is guessed. If both rules already pass now, an earlier advantage need not change the decision now.
- A contradiction blocks the recommendation from the first conflicting tick onward. Earlier crossings remain historical only. A timeline has one row per wait from zero through the last selected wait. Empty bound cells indicate a conflict. The JSON summary includes the first observed opportunities and digests of the consumed inputs and numerical modules.

For a heater end H and extra wait W, the restart is at H + W. Exposure centers run from 96.0041015625 to 255.7958984375 s after restart. The 256 s repeat ends at H + W + 256. The full-history comparison charges 4 × (H + W + 1) scalar readings at that stop. A heater-only prediction needs no thermometer readings. The slot excludes setup, operator and processor overhead.

## Supply a measurement

Use UTF-8 CSVs with these exact headers. Time is in whole seconds from the same cold start. Temperatures are in kelvins.

```csv
time_s,stage_rise_K
```

The heater file specifies 3–128 strictly increasing knots, beginning at (0, 0), with positive heating somewhere, no subambient forcing and no rise over 30 K. Interpolation is linear. The last knot must be at ambient by **1,024 s**, the limit of the full-history control table.

```csv
time_s,stage_rise_K,SW_K,SE_K,NW_K,NE_K
```

The thermometer file must contain one complete row at **every** second from 0 through H + W, where W is 0–1,800 inclusive. The stage column must match the commanded rise during heating within 10⁻⁹ K and must be zero from H onward. A new heat input invalidates the waiting record. With no `--through-s`, the last supplied row is the current observation.

For `--basis rise`, subtract each probe’s measured equilibrium offset once before export. For `--basis cold-row`, give positive absolute temperatures beginning with the cold row. The reader subtracts that row once. Never re-zero at shutdown. Supply `--error-mK` as a **simultaneous absolute bound after subtraction** on every channel and tick. Include both the measurement and baseline uncertainty, quantization, and any time-varying bias. A standard deviation alone is insufficient.

Only use the following flags after independently establishing each assumption.

| Declaration | Required conditions |
|---|---|
| `--confirm-calibration` | Calibrated 40-node network, fixed thermometer locations, one rate multiplier in [0.95, 1.05], known absolute drive scale, and independent ±5% limits on each effective heater input and each of the 18 mechanical coefficients. |
| `--confirm-frame` | Same future forcing, geometry and 128 × 128 exposure clock for the cold and restarted scans. |
| `--confirm-history` | Cold equilibrium, continuous four-channel 1 Hz sampling and lag filters, no other heat source or filter reset. Lags in SW, SE, NW, NE order are 1.2, 1.9, 2.6 and 3.3 s. |
| `--confirm-origin` | Common time and XYZ origins, unchanged heater response, mechanical loads and thermal clock across both scans. |

Replace the filenames and the illustrative 1 mK allowance with verified values.

```sh
python3 -IB operator/full_history.py --heater heat.csv --temperatures full.csv \
  --basis rise --error-mK 1 --confirm-calibration --confirm-frame \
  --confirm-history --confirm-origin --json
```

`MODEL_SUPPORTS_REPEAT` applies only at the latest tick of a compatible record. The example and this status return exit code 0. Missing declarations, a pending bound or a model conflict give `WITHHOLD` (3). Malformed input or an unavailable model gives `REFUSED` or a usage error (2). Treat any failed check as no recommendation. Even a supported repeat needs independent review.

## Example provenance

The four sensor columns at seconds 0–255 come from the [illustrative A response](../background/twin/replay/numeric/A/response.csv), subtracting each recorded tick-zero value. At 256 s the file switches to the [existing cooling rows](observed-example/corners_A.csv), keeping that common tick just once. No displacement, hidden temperature state, test label or simulated assessment record enters the example.
