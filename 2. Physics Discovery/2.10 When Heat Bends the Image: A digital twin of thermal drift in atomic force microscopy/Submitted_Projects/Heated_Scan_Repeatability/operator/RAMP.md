# Check a cold thermal ramp

Use [ramp.py](ramp.py) to ask **when the four thermometer readings first contradict the calibrated thermal model**. The check uses the first 1–20 seconds of a known 0.5 K/s ramp. It reads local data offline. It never sends an instrument command.

A contradiction is a reason to withhold the model estimate and investigate the setup. It cannot identify the changed contact or distinguish that explanation from an incorrect baseline, a lag reset, an unexpected heat source or a timing error. No warning means the available readings have not ruled out the model. It establishes neither calibration nor a safe restart.

## Replay the saved examples

Use a Python environment with NumPy and SciPy. Run from the directory containing `operator/` and `ramp/`.

~~~sh
python3 -IB operator/ramp.py --example
python3 -IB operator/ramp.py --example --through-s 5
python3 -IB operator/ramp.py --example --through-s 5 --error-mK 1 --json
~~~

The two traces come from the first held-out **simulated** holder in [the 20F archive](../ramp/study/data.npz). The first has nominal contact. The second has 25% loss at the southwest contact, so 75% remains. These are known simulation settings shown to the reader. Neither setting is an input to the detector. This fixed pair illustrates the workflow and does not establish the detection rate.

The reader selects holder index 0 and case indices 0 and 2. It reconstructs each recorded thermometer input from `clean + error_K × perturb` using the same stored perturbation for both cases. The default is the 3 mK condition. Choosing 1 mK replays the other saved condition. It draws no new noise, fits no weights and never consults the stored warning ticks. The whole archive is checked for integrity. Only the selected first n seconds enter the detector. Example reports are always marked `EXAMPLE_ONLY`.

## Check your own CSV

Supply one row per complete second, starting at second 1. Each value is in **kelvins above that probe's measured cold baseline**. Subtract the baseline once, before writing the CSV. Omit the cold row. Use one of these exact headers and keep the order SW, SE, NW, NE.

~~~csv
time_s,SW_K,SE_K,NW_K,NE_K
~~~

If you also have the stage command, this header enables a check of each logged value.

~~~csv
time_s,stage_rise_K,SW_K,SE_K,NW_K,NE_K
~~~

- Use a UTF-8 comma-separated file with one record per line. Time labels must be consecutive integers `1`, `2`, … up to `20`. Missing, repeated, fractional or reordered ticks are invalid. Supply finite decimal readings. No empty fields, extra columns or blank lines.
- With the stage column, its value must equal 0.5 times the elapsed seconds in K. The file alone cannot establish continuity between ticks.
- Without `--through-s` the reader checks the entire supplied file. With `--through-s 5`, for example, it reads the header and rows 1–5 only. Missing requested rows invalidate the check. Future CSV rows are neither read nor included in the prefix digest.
- `--error-mK` is a simultaneous **absolute bound after cold-baseline subtraction**, in millikelvins. Include readout error, baseline uncertainty, rounding and any changing bias. If the raw measurement and its baseline can each err by 1 mK, allow 2 mK unless a tighter difference bound is justified. A standard deviation alone does not establish a hard bound. The saved study tested 1 and 3 mK.

Use both declarations only when you can verify the conditions independently.

| Declaration | What it confirms |
|---|---|
| `--confirm-cold` | The run started in thermal equilibrium. A cold reference was measured for each probe and subtracted once. All lag states started at equilibrium and have remained intact. |
| `--confirm-ramp` | The commanded rise started at zero and increased continuously at 0.5 K/s. Four simultaneous readings arrived at 1 Hz on the same clock, in SW, SE, NW, NE order, using the declared sensor layout and lags. |

For example, if these conditions hold and the justified error allowance is 3 mK, use

~~~sh
python3 -IB operator/ramp.py --temperatures corners.csv --error-mK 3 \
  --confirm-cold --confirm-ramp
~~~

To inspect only the first five seconds in a longer record, use

~~~sh
python3 -IB operator/ramp.py --temperatures corners.csv --through-s 5 \
  --error-mK 3 --confirm-cold --confirm-ramp --json
~~~

This model assumes the [40-node network](../ramp/physics.py), corner sites 0, 8, 27 and 35 and fixed discrete lag constants of 1.2, 1.9, 2.6 and 3.3 s. The reference family has a common thermal rate in [0.95, 1.05] and 36 fixed effective stage-input multipliers within 5% of nominal. If your apparatus does not have a supported correspondence to that model, the output has no established hardware interpretation. Each trace costs four cold values and four post-cold readings per observed second. A complete study trace spans 20 s.

## Interpret the comparison

| Display | JSON key | What is tested |
|---|---|---|
| Per reading | `point` | Each response fits its individual range after measurement error. |
| Common rate | `common` | A single thermal rate can account for the allowed ranges across all probes and times checked so far. |
| Signed contrasts | `signed` | Precomputed combinations also respect necessary bounds for contact strengths shared across the readings. |

The checks are nested. Signed contrasts retain every earlier warning from the other two methods. An earlier warning can therefore reflect a real restriction provided by the shared history. A tie gives no evidence of additional benefit. The design targeted the four measured corners and three contact-loss levels. See [the method and assumptions](../ramp/METHOD.md).

The table shows first contradictions in seconds. A dash or JSON `null` means none through the last available observation. The report displays all four measured rises and the simpler per-reading ranges at the first signed contradiction, or at the last supplied second if there is no warning. Individual readings may all fit their ranges while the joint history is inconsistent. Later comparator ticks are shown for context. They cannot override a contradiction.

| Result | Meaning | Exit code |
|---|---|---:|
| `EXAMPLE_ONLY` | A saved simulation comparison was produced. | 0 |
| `NO_CONTRADICTION_OBSERVED` | No inconsistency was found in the supplied prefix. | 0 |
| `CONTRADICTION` | Withhold the model estimate. Check timing, baseline, contacts and thermal assumptions. | 3 |
| `UNSUPPORTED_INPUT` or a CLI usage error | Missing declarations, invalid inputs, an integrity failure or an incompatible setup. | 2 |

No exit code authorizes an instrument action. JSON explicitly sets `action_flag`, `hardware_command` and `calibration_established` to false. The file digests and the hash of the consumed CSV prefix help identify what was checked. Restoring the original [model](../ramp/physics.py), [solver](../ramp/ramp20.py) and [frozen contrast bank](../ramp/study/fixed.npz) is necessary if their hashes differ. Custom CSV operation does not load the example archive.

## How often did this help in simulation?

At 3 mK, with 25% loss at one corner, the signed test flagged **820 of 1,024** changed cases by second five. The common-rate test flagged 690 and the per-reading comparison 540. The gain over common rate was 12.7 percentage points, with a paired 95% interval of 10.6–14.8 points. Each of 256 independent simulated holders contributed four alternative contact locations. None of the 256 matched healthy holders was flagged over 20 seconds. The one-sided 95% upper limit for a given rule and error allowance was 1.16% on that distribution.

At 3 mK and 10% loss, the signed rule still missed **657 of 1,024** changed cases by second 20. At 50% loss the common-rate rule already found every case by second five. These results concern warning delays in the specified model. Hardware performance, saved scan time and corrected images remain untested. See the [audit](../ramp/audit/REVIEW.md) and [full counts](../ramp/study/outcomes.csv).
