# Can a reference warning arrive while there is still time to check?

**Simulated calibration only.** This offline reader asks whether a marker is moving in a way the thermal model cannot readily explain. A crossing calls for **an independent reference check**. A quiet result cannot certify a stable marker, particularly at slower rates.

The reader accepts your observed marker and thermometer data on the specified Study 13B clock. It needs no device identifier, actual disturbance time, motion sign, hidden trajectory or future visit. It cannot drive an instrument, identify a fault or prove that an intervention would help.

## Run an example

From this directory, use a local Python environment with NumPy and SciPy. The [tested versions](requirements.txt) use Python 3.12.12.

~~~sh
python3 study13.py --demo
python3 study13.py --demo F --looks 1 --json
python3 study13.py --demo D --export-csv example-D
python3 study13.py example-D
~~~

The default is E. The three examples contain only observed data and public settings from previously saved simulations. The reader consults the [archived scores](examples/checks13.json) after computing the requested observations.

| Example | Announced switch | First log score | Second log score | First warning |
|---|---:|---:|---:|---:|
| D | 144 s | −0.71691 | −2.63675 | None |
| E | 144 s | 2.92575 | 16.50475 | 163.1 s |
| F | 168 s | 1.60560 | 10.24471 | 179.1 s |

**The rule is a natural log Bayes factor strictly greater than 1.5914525133804835.** Equality does not trigger. The first crossing persists through later observations. Example F clears the cutoff by just 0.01414 at the first look. This distance from the threshold measures neither confidence nor the physical size of a fault.

The first table in the output counts specimen locations still unmeasured **when the advice is issued**. The second table counts locations available **after a modeled two-second response at the start of the next complete row**. The signed marker rate includes thermal motion and readout effects.

## Applicability depends strongly on motion rate

The four primary tests reused the same 512 independent simulated holders. Each imposed a 0.12 nm/s continuous ramp or a reversing sweep with or without readout lag. A successful first warning required an affected reading, issue within 84 seconds of onset, and at least 20 seconds still available at the next complete row after the response delay.

| Simulated disturbance | Without lag | With lag |
|---|---:|---:|
| 0.12 nm/s ramp | 418 / 512 | 419 / 512 |
| 0.12 nm/s reversing sweep | 422 / 512 | 421 / 512 |
| 0.06 nm/s ramp | 90 / 512 | 108 / 512 |

Do not pool these rows or columns. Most slower ramps failed the full warning criterion. Even at the primary rate, the one-sided 95% sensitivity lower limits ranged from 78.59% to 79.42%, below the required 80%. The largest false-warning upper limit was 3.10% over the six simulated quiet settings. The joint performance requirement failed. There was no verified overall superiority over alternative schedules or thresholds.

The reader has no independent fault time for a new measurement. It can report a crossing and the schedule's remaining time. It cannot tell whether that crossing preceded an event or met the 84-second criterion. The rates in the table describe imposed disturbances. Do not choose a schedule or interpret a negative result by matching the printed apparent marker slope to that table.

## Prepare a local measurement

~~~sh
python3 study13.py --schedule --program cool --announcement 144
python3 study13.py --template first-look --program cool --announcement 144 --looks 1
~~~

Choose the actual **publicly announced** heater switch from 116, 144, 168 or 196 seconds and the matching planned heating program. The program names use these rise, hold and return durations and temperature increments.

| Program | Rise | Hold | Return | Temperature rise |
|---|---:|---:|---:|---:|
| cool | 39 s | 54 s | 123 s | 10.10 K |
| hold | 71 s | 93 s | 91 s | 11.60 K |
| ramp | 107 s | 58 s | 99 s | 10.35 K |

The model assumes an isolated Gaussian marker of amplitude 8 nm and standard deviation 65 nm on a 31 × 31 raster at 22.4 nm pitch. The detector model assumes 0.25 nm pixel noise with encounter offsets and lateral jitter. Different marker shapes, sensor arrangements, readout dynamics and schedules need independent validation.

Fill the blank fields with measured heights and temperatures. Preserve raw heights, sign, row order and address chronology. Check the timestamps and addresses against actual records. Never substitute the template's planned timing for an incompatible acquisition.

| File | Required content |
|---|---|
| `scan.json` | Profile `13B`, program, announced switch, marker pitch and actual release times on the heating clock |
| `survey.csv` | Preheating 31 × 31 survey in nm, row-major, no header |
| `marker.csv` | Visit ordinal, global address, measured time in seconds and measured height in nm |
| `sensors.csv` | Time and four temperatures in K, ordered top left, top right, bottom left and bottom right |

The initial eight-second survey precedes heating time zero. The warm marker sweep is visit 0, in forward order. The first in-scan visit reads even global rows and the second reads odd rows. Each uses even local rows outward, then odd local rows in reverse order, alternating X direction. Global address equals `31 × row + column`, starting at zero. The reader checks the complete route and allows 0.5 microsecond timestamp tolerance for decimal rounding. All temperatures stop strictly before the release being evaluated.

| Recorded prefix | Completed specimen rows at departure | Marker samples including warm | Release timestamps, s | Temperature samples per channel |
|---|---|---:|---|---:|
| First look, 144 s announcement | 49 | 1,457 | 89, 163 | 163 |
| First look, other announcements | 62 | 1,457 | 89, 179 | 179 |
| Both looks, 144 s announcement | 49 and 108 | 1,922 | 89, 163, 241 | 241 |
| Both looks, other announcements | 62 and 108 | 1,922 | 89, 179, 241 | 241 |

A first-look file works on its own. For a complete replay, generate a new two-look template and include the identical earlier observations. Existing output folders are protected.

~~~sh
python3 study13.py first-look
python3 study13.py my-record.npz --json
~~~

The reader returns `CHECK_REFERENCE`, `NO_CROSSING_YET`, `NO_CROSSING` or `REFUSED`. Exit code 0 means an evaluated record. Exit code 2 signals a refusal or usage error. Check the reported status, including any earlier warning retained after a later fit failure. Refusal asks you to verify inputs independently.

### Python or NPZ use

The same [field definitions and units](INPUT.md) apply with `profile="13B"` and the timestamps above. Use the **13B entry point** to prevent cross-applying the earlier threshold. The following code runs from this folder.

~~~python
from markercheck import study13, Refusal

try:
    study13.schedule("ramp", 168, preload=True)
    packet = study13.load("examples/F.npz")
    report = study13.advise(study13.prefix(packet, 1))
    print(report["status"], report["first_alert_s"])
except Refusal as error:
    print("REFUSED", str(error))
~~~

Use `study13.packet_grid("ramp", 168, looks=2)` to inspect the required two-look arrays. Record the planned and actual acquisitions separately. Replace all NaN fields with observed values and supply observed addresses, timestamps and releases. Use this reader only when the acquisition matches the selected protocol.

## What the available time means

The same 272 seconds and 19,267 addresses are budgeted for each complete scan. The issue time charges 0.10 seconds of processing. The times below assume a two-second response and count from the next complete zero-based row to the final specimen exposure.

| Issue time | Row | Elapsed time left | Active tracing left | Addresses left |
|---|---:|---:|---:|---:|
| 163.1 s | 52 | 98.419 s | 82.175 s | 9,728 |
| 179.1 s | 65 | 82.575 s | 68.119 s | 8,064 |
| 241.1 s | 111 | 20.577 s | 18.381 s | 2,176 |

The last opportunity is narrow. Row 111 begins just 0.18125 seconds after the modeled response is complete. Any additional delay exceeding that margin pushes the response to row 112 or later, leaving less than 20 seconds. Even on time, the final opportunity provides less than 20 seconds of active image tracing. No operator response or physical improvement was tested. Python startup alone can exceed the assumed allowance.

## Provenance and verification

The [13B source record](markercheck/sources13.json) identifies the completion digest, threshold, signed data and scientific reviews. The [13B adapter](markercheck/study13.py) uses the exact same verified Bayesian observation model and pre-fitted thermal coefficients as [Study 12B](README.md). Each schedule has its own threshold. For 13B, the threshold was the largest of six calibration cutoffs, one for each holder-family and negative-condition combination. Each used the 317th ascending maximum over 320 calibration holders. No new fit, threshold selection or score adjustment runs here.

The 13B study also compared a fixed 62/108 clock. Its schedule and the conditional schedule differ only at the first visit under a 144-second announcement, but their thresholds differ on every record. This comparison cannot isolate a timing benefit.

~~~sh
python3 verify13.py
shasum -a 256 -c SHA256SUMS13
~~~

The checks exercise both release schedules, isolated prefixes, the two-second response calculation, malformed records, CSV round trips and the original 12B examples. The local run reproduced all twelve archived scores exactly. The historical [Study 12B source manifest](SHA256SUMS) remains intact. The [original reader](reader.py) continues to use its own profile and cutoff.
