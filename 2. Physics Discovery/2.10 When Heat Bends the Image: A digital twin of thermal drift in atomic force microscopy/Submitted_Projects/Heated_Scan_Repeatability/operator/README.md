# Is it time to repeat the heated AFM scan?

Use the operator launcher for two related questions. The original [forward model](../background/twin/README.md) predicts a cold scan of a hypothetical mount under your heater program. The **reset check** uses one to four independently recorded, compatible thermometer channels to bound how far a repeat could differ from its cold start.

**If the apparatus calibration is unknown, withhold the recommendation.** The launcher enforces this unless you explicitly confirm the assumptions below. Neither the virtual thermometer traces nor the example CSV can authorize restarting an instrument.

## Generate the example report

Run from the application root, the directory containing `operator/`, `background/`, `cycles/` and `marker-reader/`. Use an existing local Python environment with the [original dependencies](../background/twin/replay/software/requirements.txt). No server or upload is needed.

~~~sh
python3 -IB operator/run_full.py --example --out scan-report
~~~

Open **`scan-report/index.html`**. The page links to the original interactive scan and its numerical evidence. The [heater](examples/heater.csv) matches the standard heating pattern. The [thermometer values](examples/readings.csv) are hand-written examples for the CSV format. They were never measured and are independent of the simulated scan. The demonstration always carries the `EXAMPLE_ONLY` label.

To inspect the example without running the forward simulation or drawing plots, use

~~~sh
python3 -IB operator/run_full.py --example --check-only --json
~~~

## Start with your heating program

~~~sh
python3 -IB operator/run_full.py --heater heater.csv --out my-first-scan
~~~

The result includes a simulated scan and **WITHHOLD** for the reset because no measured channels or calibration were supplied. Exit code 3 in this case is expected. Use a new output folder each time. The standard raster begins at 96.0041015625 s and finishes just before 256 s.

Provide the two-column header `time_s,stage_rise_K` and 4–128 numeric rows. Time runs from zero in increasing whole seconds through at most 2,048 s. Enter the stage boundary rise in K above ambient. Begin at zero, heat monotonically to a positive maximum ≤30 K, maintain a flat maximum, and cool monotonically to zero. The original parser interpolates linearly between knots. A full scan needs a final timestamp of at least 256 s. A shorter prior heating program can be used with `--check-only`.

## Prepare the thermometer file

Use a wide, UTF-8 CSV with consecutive integer seconds on the heater clock. Provide one to four distinct channels named `SW_K`, `SE_K`, `NW_K` and `NE_K`, in any order. An optional `stage_rise_K` column immediately after `time_s` records whether the stage stayed at ambient. No hidden values, interpolation or gap filling are used. The maximum file size is 2 MiB.

~~~csv
time_s,stage_rise_K,NE_K,SE_K
515,0,0.0160,0.0190
516,0,0.0159,0.0189
~~~

These numbers only illustrate the structure. Choose the basis before analyzing your own measurements.

- **`--basis rise`** expects bias-corrected rises in K relative to a verified cold baseline. Remove the offset once before loading. This is the default. A file can start late if the physical 1 Hz lag filters have remained active continuously and their history is supported.
- **`--basis cold-row`** expects absolute Kelvin readings starting at the unheated equilibrium tick 0. The first value of each channel is subtracted from all its readings. This cancels a constant sensor offset. A variable offset must be included in the error allowance.

The check starts at the heater file's **final** timestamp, including any ambient tail already charged. Keep the stage at zero rise thereafter. Supply a reading for the tick you want to assess. Never use stale records as a live decision. A new heating event invalidates the carried bound.

## Choose the calibration before inspecting results

The available choices refer to the [40-node apparatus](../background/twin/replay/software/physics.py). They are conditional physical assumptions. The software cannot verify the match to a microscope.

| Option | Required independent evidence |
|---|---|
| `--model nominal` | The specified 4 × 9 assembly, heat capacities, thermal links, stage coupling, mechanical map, corner placement and sensor response apply as written. |
| `--model box5` | The same thermal network, corner placement and filters apply. Each signed coefficient in the six mechanical loads and each driven site's effective stage input may vary independently by ±5%. A **single common** thermal-rate multiplier lies in [0.95, 1.05]. Read the [exact calibration box](../cycles/ROBUST.md). |

The box does not cover arbitrary ±5% changes to individual links, local heat capacities, contact losses, sensor locations or lag. Independent 5% changes to the common capacities and common conductances can also exceed its rate range. If neither class is supported, leave the confirmation flag off.

**Adding `--confirm-calibration` declares all of the following.**

1. You have independent evidence for the selected apparatus and its unchanged mechanical response during the comparison. Selected corner lags are SW 1.2 s, SE 1.9 s, NW 2.6 s and NE 3.3 s.
2. The history began at equilibrium. Nonnegative stage heating was the only thermal input. There was no subambient cooling or other source. The 1 Hz filter states were carried continuously through every tick, including the prospective restart.
3. The stage remained at ambient between the final program knot and the selected tick. For the upcoming repeat, the heated and cold-start comparisons use identical forcing and the same raster. Its first exposure occurs no earlier than 96.0041015625 s after restart.
4. The stated error is a simultaneous upper allowance over **every selected probe and decision tick**, including baseline uncertainty, remaining bias, readout, drift and rounding. A standard deviation alone is insufficient.

Only when these statements hold, use your own values in the following example.

~~~sh
python3 -IB operator/run_full.py --heater heater.csv --temperatures readings.csv \
  --basis rise --model box5 --tolerance-nm 1 --error-mK 3 \
  --confirm-calibration --out repeat-report
~~~

The default tolerance is 1 nm. There is no assumed error allowance for real measurements. The number 3 above is an illustration in **millikelvins**. A declared zero requires independent justification. To print the result without the scan or local report, replace `--out repeat-report` with `--check-only`. Add `--json` for structured output.

## Read the decision

The target is the maximum additional Euclidean XYZ displacement at matched raster exposures relative to the same scan from cold. A height-error limit, absolute thermal equilibrium and equipment safety are separate questions.

For each probe, the reader adds the error allowance to the measured rise and multiplies by its model-specific gain. For example, at a 1 nm tolerance the NE upper reading can be about 20.25 mK in the nominal model or 18.23 mK in the specified box. A 16 mK rise with a 3 mK allowance therefore gives different direct decisions. Select the model on physical evidence.

During uninterrupted ambient waiting, the [original monitor](../cycles/reset_bound.py) may keep a tighter previous bound propagated by the slowest supported decay. The smallest of the simultaneous probe bounds is sufficient. A probe above its own threshold does not veto a smaller valid bound. An impossible negative upper rise on **any** supplied probe withholds the result. A value above tolerance means that the bound cannot certify this repeat. It does not establish that the actual error is too large.

| Status | Interpretation | Exit |
|---|---|---:|
| `MODEL_SUPPORTS_RESET` | The declared model supports the repeat at the latest supplied tick. Check that the physical assumptions still hold. | 0 |
| `EXAMPLE_ONLY` | Synthetic illustration only. | 0 |
| `WITHHOLD` | Missing supporting evidence, inconsistent readings or an insufficient bound. Resolve the stated reason or measure a later ambient tick. | 3 |
| `REFUSED` | Invalid input, dependency or report error. Correct the input and use a new output directory. | 2 |

A complete output folder has `COMPLETE.sha256`, `index.html` and `decision.json`. When numeric screening is supported, `sensor-checks.csv` lists each measured tick, probe, rise and upper level in K, gain in nm/K, direct and carried bounds in nm, and the source tick. `scan/review.html` is present on full runs only. The forward image always uses the nominal twin. The selected calibration box applies to the separate reset decision.

## Separate marker check and validation

For the independent marker protocol, forward arguments to the [existing reader](../marker-reader/README-14B.md).

~~~sh
python3 -IB operator/run_full.py marker --demo
python3 -IB operator/run_full.py marker recorded-marker.npz
python3 -IB operator/test_inputs.py
~~~

The marker task uses different geometry, samples and timing. It does not accept the reset CSV or establish a reset. The last command runs only synthetic input and refusal checks. See [the independent heat-history comparison](../cycles/HEATER_REVIEW.md) for the supported evidence and limits.
