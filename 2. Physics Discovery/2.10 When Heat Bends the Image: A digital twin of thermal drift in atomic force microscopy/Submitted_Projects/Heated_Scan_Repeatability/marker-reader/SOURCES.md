# Verification and calibration record

This reader accompanies the Thermal Drift 2.10 simulation project. The packaged algorithms derive from its frozen research sources. Nothing in this package runs a device generator, launches an experiment, fits an alarm threshold or contacts an instrument.

## Reproduce the local checks

~~~sh
python3 verify.py
shasum -a 256 -c SHA256SUMS
~~~

The first command replays only retained examples and tests input handling. The second verifies packaged files on a system with `shasum`. The scripts require Python, NumPy and SciPy. The importable routines and the [command line](reader.py) share the same implementation.

## Study 12B

The study's completion manifest has SHA-256 `95304079dbd32f10f09393d4070008c3d59e5cc77c239ee0f0fc41bd1c7ed0e2`. The [source index](markercheck/sources.json) records original source hashes, selected definition line ranges, the packaged source hashes, archived data hashes and the digest of every derived calibration archive.

The [numerical modules](markercheck/frozen/) preserve the original expressions. Extraction limits planning, thermal conditioning, observation fits, timestamp checking and likelihood code to the dependencies of this reader. Imports between these files are package-relative. The original analysis scripts, fit routines, case definitions, simulator and training data are excluded. Compared with `detect12.score`, the reader computes only the selected score. It omits comparison methods and the feature tables for other predictors. No fitted XYZ or rate is fed back into a future fit. The original `require_prefix` precondition runs before each look.

- The original 12B rule is `two_tri/bayes`. Its threshold is the exact value in the signed `table.csv`, restricted to this arm and score.
- A calibration record contributes the maximum score across its two visits. An invalid calibration contributes positive infinity. The trial used the 629th ascending maximum from 640 independent clean simulations. A warning needs a strict crossing. No local input affects this cutoff.
- Each of 12 public program/announcement pairs has a small [coefficient archive](markercheck/calibration/). Its NPY members are the original numeric array bytes from `priors.npz` with the matching prefix removed. The reader uses the full mean and 24 learned residual modes, plus the precomputed thermometer conditioning terms. The original camera and temperature noise assumptions remain in force.
- The score compares a stationary marker with a mixture of possible within-visit disturbances. It integrates over uncertain physical bend, spatial tilt and marker creep. The public schedule contributes future *sample counts* to the model, never future readings. Reported rate signs come from the measured marker profile.

### Witnessed examples

Only the scheduled heater metadata, ordered observations and released temperature histories enter the examples. Public addresses, sample-center times and release times are reconstructed from the signed schedule. The archived sensor and marker commitments were verified before extraction. The [check records](examples/checks.json) hold the original stream names, archive digests and two expected scores per packet. These expected values enter only the post-replay comparison.

| Example | Retained archive and stream | First recorded score | Second recorded score |
|---|---|---:|---:|
| A | `raw-0.npz` / `v9_0` | −0.5275474763292719 | −1.1127027253702544 |
| B | `raw-1.npz` / `v9_1` | 0.6952094796623913 | 12.937340407473984 |
| C | `raw-22.npz` / `v9_2` | 7.639374718824684 | 25.25884122298976 |

The CLI requires a maximum absolute difference no greater than 10⁻⁸ for archived scores. In the original local test all six values agreed exactly. One-look inputs had no later marker data and stopped at temperature tick 177. Supplying both looks reproduced the first score unchanged. Corrupting a later marker fit led to an explicit refusal without retracting the earlier positive advisory. Input validation covered reordered addresses, timestamp errors, extra channels or fields, future sensor samples, nonfinite or invalid measurements and an empty form.

The archive identifies an important failure in B. The 178.1 s warning precedes the simulated disturbance, which starts at 221 s. The later above-threshold score cannot turn it into a timely first alert. This retrospective explanation uses study metadata outside the packet. A new measurement has no known disturbance time and the software cannot infer whether a warning was timely.

### Timing

On the original verification environment, the first call including imports and CSV export took about 1.38 s. A warm read of the exported packet including CSV validation took about 10 ms. These local timings leave worst-case controller throughput unverified. The modeled 0.10 s issue allowance, scan timing and number of available specimen positions do not establish a working hardware response.
