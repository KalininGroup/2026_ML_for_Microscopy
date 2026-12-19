# Should the AFM reference be checked?

This offline reader compares a marker's apparent motion with what the temperature history, measured marker shape and earlier visits can explain. A warning asks the operator to **check the reference independently**. It cannot identify which component moved, certify that the reference is stable or correct a scan.

**Simulated calibration only.** Use the recorded reference geometry and timing specified below. A different schedule, marker profile or sensor layout requires its own validation. The software sends no instrument commands, uploads nothing and fits no model.

## Try a recorded example

Use a local Python environment with NumPy and SciPy. The [tested versions](requirements.txt) were Python 3.12.12, NumPy 2.3.5 and SciPy 1.17.0. Run these commands from this directory.

~~~sh
python3 reader.py --demo
python3 reader.py --demo A --looks 1 --json
python3 reader.py --demo C --export-csv example-input
python3 reader.py example-input
~~~

The default example is C. The reader checks each reported score against the corresponding archived calculation **after** making its decisions. The following three records are simulations. They illustrate behavior and do not form a performance evaluation.

| Example | First score | Second score | Interpretation |
|---|---:|---:|---|
| A | −0.52755 | −1.11270 | Neither look triggers a check. |
| B | 0.69521 | 12.93734 | The first warning is premature. Stronger evidence later does not erase it. |
| C | 7.63937 | 25.25884 | The first look triggers a check. |

For Study 12B, a natural log Bayes factor **strictly above 0.5116473979831673** triggers the advisory. A score equal to the threshold does not cross it. The marker rate is a signed slope estimated during a visit, in nm/s. A negative slope can give a large positive log Bayes factor. Neither number is a probability of failure.

## Use a measurement prefix

The experiment starts with a preheat survey, a warm marker sweep and two scheduled returns to the same 31 × 31 marker. A prefix ends after the first or second return. The first return can be evaluated by itself. An initial survey or warm read alone gives no scheduled decision.

~~~sh
python3 reader.py --schedule --profile 12B --program ramp --announcement 168
python3 reader.py --template my-first-look --profile 12B --program ramp --announcement 168 --looks 1
~~~

Fill the blank cells using measured heights and thermometer values. The template contains the required order and nominal timestamps. Check them against the instrument record. Never paste a different acquisition into the template and relabel its clock. Keep the files together. Then run

~~~sh
python3 reader.py my-first-look
python3 reader.py my-first-look --json
~~~

For two returns, generate a separate template with `--looks 2` and supply the full chronological prefix, including the identical earlier observations. Existing output directories are never overwritten.

| File | Contents |
|---|---|
| `scan.json` | Profile, heating program, publicly announced heater switch time in seconds, marker pitch in nm and release times in seconds. |
| `survey.csv` | A 31 × 31 matrix of preheat marker heights in nm, no header. Fixed row-major order. |
| `marker.csv` | One row per paid sample in actual acquisition order. Visit, global address, sample time in seconds and measured height in nm. Visit 0 is the warm scan. |
| `sensors.csv` | One row per second starting at zero. Time followed by four temperatures in K, ordered top left, top right, bottom left, bottom right in the model's holder grid. |

A one-look packet contains 1,457 marker samples and 178 temperature rows under 12B. The complete packet contains 1,922 marker samples and 255 temperature rows. These counts exclude the separate 961-sample survey. Only thermometers strictly earlier than release enter a score. No device identifier, actual heating time, fault onset, motion label or future visit is required.

## Read the recommendation

| Status | What to do |
|---|---|
| `CHECK_REFERENCE` | Independently verify the marker before relying on it. The first warning time remains recorded. |
| `NO_CROSSING_YET` | The first look did not cross the threshold. Review the next return when released. |
| `NO_CROSSING` | No scheduled reading triggered the rule. A missed event remains possible. |
| `REFUSED` | Check the stated input, fit or calibration problem. Preserve any earlier warning. An invalid attempt provides no evidence of stability. |

The command exits with 0 for an evaluated record and 2 for a refusal or usage error. Inspect the status field to distinguish a warning from a non-crossing. JSON includes the measured slope, modeled issue time, evidence margin, relative XYZ estimate and remaining specimen samples at each look. It also includes the first full row after a hypothetical two-second response delay and how much scan time would remain. These are schedule calculations. The reader does not observe an intervention.

## Study 12B assumptions

- The reference is an isolated Gaussian height peak, amplitude 8 nm, standard deviation 65 nm, on a 22.4 nm pitch. Use unflattened heights with consistent orientation and sign. The model assumes 0.25 nm independent pixel noise plus per-visit offsets and lateral jitter. Lag, unresolved tilt and shape changes can mislead it.
- The public heater ramp, hold and return durations and temperature rise are shown below. The announced switch is **116, 144, 168 or 196 s**. The actual bend time need not be known. Use a single clock starting at heating, after the initial eight-second survey. The thermometer model uses changes from the first reading.
- The warm scan runs forward in row-major order. Return 1 samples the even global marker rows and return 2 the odd global rows. Within each return, local even rows run outward and local odd rows back. Alternate the X direction after each measured row. Global address is `31 × row + column`, starting at zero. The template exports every address.
- Specimen sampling uses a 128 × 128 grid. The marker visits begin after 61 and 119 completed specimen rows. Each return includes two seconds of travel and settling each way, 4/961 s per marker sample, and release on the next permitted whole second. The simulation charges 0.10 s for processing. The complete schedule uses 272 seconds and 19,267 addresses.

| Program | Rise, s | Hold, s | Return, s | Temperature rise, K |
|---|---:|---:|---:|---:|
| cool | 39 | 54 | 123 | 10.10 |
| hold | 71 | 93 | 91 | 11.60 |
| ramp | 107 | 58 | 99 | 10.35 |

| 12B visit | Marker samples | First to last sample, s | Release, s | Advisory, s | Specimen samples remaining |
|---|---:|---|---:|---:|---:|
| Warm | 961 | 82.002081–85.997919 | 89 | — | — |
| First | 496 | 172.345831–174.406185 | 178 | 178.1 | 8,392 |
| Second | 465 | 249.097847–251.029169 | 255 | 255.1 | 923 |

**Reason to be cautious.** At the frozen operating point, the two primary simulated motion patterns triggered timely advice on the same 358 of 400 holders. Half those timely successes had only 923 specimen samples left. Quiet false warnings were 8/400, all in the late-heat family. Its one-sided 95% upper bound was 7.17%, above the proposed 5% limit. Under correlated detector lag there were 15/400 false warnings. The study did not establish its family-level guarantee or a uniquely superior detector. These are conditional simulation results. They cannot establish lab performance or saved scans.

See [Python and NPZ input](INPUT.md) for integration and [Verification and sources](SOURCES.md) for the exact numerical lineage, assumptions and tests.
