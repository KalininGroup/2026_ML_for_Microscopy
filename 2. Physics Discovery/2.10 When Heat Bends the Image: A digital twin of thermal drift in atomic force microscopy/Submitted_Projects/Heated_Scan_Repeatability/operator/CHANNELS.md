# Can the eastern probes report less often?

**Keep the filters running at 1 Hz. Send only the scheduled readings.** Study 19S checks whether a heated AFM can begin one matched repeat using NE alone or SE and NE together. The decision concerns a modeled 1 nm maximum XYZ difference from a cold-start scan. It cannot certify instrument safety, absolute position or image quality.

For an operator choosing a plan, **SE+NE has the stronger transfer evidence**. In 512 simulated histories with a simultaneous 1 mK error allowance, SE+NE passed an average of 17.27 temperature values to the estimator and waited 0.541 s longer than the full four-channel benchmark. NE passed 8.64 values and waited 1.490 s longer. Both met the registered delay criteria. SE+NE also met them on 256 different irregular histories. NE missed them there. **Both missed at 3 mK.** This comparison measures reported values and modeled waits. It establishes no reduction in underlying electronic sampling, heat load, energy or hardware cost.

## Run the saved example

From the application root, use a local Python environment with NumPy and SciPy.

~~~sh
python3 -IB operator/channels.py --example
python3 -IB operator/channels.py --example --policy SE+NE --json
~~~

The first command evaluates the two preselected plans separately. Neither policy receives an omitted probe. The example is an archived simulation and cannot set a live action flag.

## Prepare one real record

Choose the channel set **before collecting reports**. Supply the [heater CSV format](OBSERVED.md) and a small JSON file matching [NE](channel-example/NE.json) or [SE+NE](channel-example/SE+NE.json).

- Heater CSV columns are `time_s,stage_rise_K`. Use 3–128 ordered whole-second knots from equilibrium at 0 s to a final zero stage rise, at most 2,048 s. Heating is piecewise linear, nonnegative and at most 30 K.
- Set `policy` to `NE` or `SE+NE`. Set `heater_end_s` to the last heater timestamp. Set `as_of_wait_s` to the **actual whole seconds waited since that timestamp**, from 0 to 1,800.
- The `cold` object contains `time_s` equal to zero, plus one measured cold reading per chosen probe. Use the same Kelvin origin for every reading of that probe. The controller subtracts cold once.
- The `reports` array contains exactly those waits already due from **0, 5, 15, 35, 65, 110, 180 and 280 s**. Each row contains `wait_s` and only `NE_K`, or both `SE_K` and `NE_K`. Keep chronological order. At wait 34, for instance, provide 0, 5 and 15. At 35, include 35 too.
- Omit all unreported times and unselected probes. Never insert zeros, interpolate missing rows or relabel old readings. The cold observation precedes heating. The wait-zero observation follows heating. They are different measurements.

At most nine scalar values per selected probe are transmitted, including cold. The thermometer's internal filter must update **every second**, even when no report is sent. Changing the filter cadence changes the physics.

## Decide whether the model applies

Withhold if any condition is unknown. Each command flag records your independent confirmation.

| Flag | Requirement |
|---|---|
| `--confirm-calibration` | The supported 40-node calibration applies. Known topology and relative thermal rates, a single rate factor in [0.95, 1.05], and fixed effective heater-site gains and 18 signed mechanical coefficients within their ±5% boxes. |
| `--confirm-frame` | Same physical XYZ frame and identical next forcing for the cold and repeated comparisons. A 256 s, 128 × 128 repeat with first exposure 96.0041015625 s after restart. |
| `--confirm-history` | The full command starts from equilibrium. No other heat source, subambient cooling or reheating. Stage remains at ambient after the final knot. |
| `--confirm-origin` | Heating, reports and candidate wait share a known time origin. Cold offsets, source response and loads remain applicable. The thermometer error budget covers the whole record. |
| `--confirm-filters` | Correct probe positions, continuous 1 Hz filter state and calibrated lags of 1.9 s for SE and 3.3 s for NE. Omitted reporting has no thermal effect. |

Supply the actual **simultaneous absolute error after cold subtraction** in millikelvins. Include baseline error, drift, quantization and electronics over every selected channel and tick. A standard deviation is insufficient. Substitute the verified allowance for the illustrative value below.

~~~sh
python3 -IB operator/channels.py --heater heater.csv --reports selected.json \
  --error-mK 1 --confirm-calibration --confirm-frame --confirm-history \
  --confirm-origin --confirm-filters --json
~~~

## Read the forecast

The main rule takes the smaller of the signed heater bound and the [selected-probe bound](../channels/subset19.py). The simple comparator combines the same heater bound with carried single-probe gains. The [command-only rule](../channels/kernel18.py) receives no thermometer data. A conflict blocks the decision even if a different rule looks favorable.

- **Bound nm** is the current upper bound. A compatible real record can set `action_flag` only at or below 1 nm. The first supporting historical wait is reported separately.
- **From now** is the first supported whole-second wait at or after the present tick. This conditional forecast uses only the supplied data. It ends one second before the next required observation, or at wait 1,800 after the last report. A dash means no supported tick in that window. Never act on a future forecast without checking conditions again.
- **Full pair** charges the prior program, wait and 256 s repeat slot. JSON also gives first exposure time and the number of transmitted scalar readings at the indicated opportunity.

Any reheating, clock discontinuity, reset filter, missed report or model contradiction invalidates the forecast. Stop and verify independently. Exit 0 means model support or a demonstration, 3 means withholding, and 2 means refusal or invalid usage. The CLI never actuates hardware.

The example uses the original [cycle A command](observed-example/heater_A.csv) and only the scheduled eastern columns of [its recorded cooling series](observed-example/corners_A.csv). The original cold offsets of −0.05 K for SE and −0.02 K for NE were restored using the [initial sensor readings](../background/twin/replay/numeric/A/response.csv). Negative displayed offsets are relative to the reference temperature. Subtracting cold recovers the archived values. The [static check](check_channels_static.py) verifies this correspondence and the source interfaces without executing a solver.
