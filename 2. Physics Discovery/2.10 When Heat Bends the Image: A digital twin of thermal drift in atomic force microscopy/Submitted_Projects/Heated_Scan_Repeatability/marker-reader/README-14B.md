# When should I check the AFM reference?

**Study 14B · Primary offline reader · Simulated calibration only**

Start here for the capped, two-visit reference protocol. The reader scores each released marker reading against a model of heating, drift, spatial tilt and detector lag. If the score crosses the frozen threshold, **check the marker against an independent reference before trusting the scan**. The reader sends no instrument commands.

**Stop interpreting the score if timing or contact continuity is uncertain.** A height step on restart can mimic marker motion. A stationary hold can reduce the expected motion signal. Check the acquisition log and an independent fiducial. A quiet score cannot certify a stable marker.

## Try the recorded examples

Run from this folder using a local Python environment with [NumPy and SciPy](requirements.txt).

~~~sh
python3 . --demo
python3 . --demo G --looks 1 --json
python3 . --demo I --export-csv example-I
python3 . example-I
~~~

The default example is H. The commands work offline. The equivalent explicit entry point is `python3 study14.py`. For historical schedules use [Study 12B](README.md) or [Study 13B](README-13B.md).

| Simulation | First score | Second score | First advisory |
|---|---:|---:|---|
| G | 0.23416 | 0.64364 | No crossing |
| H | 2.52454 | 7.17949 | Check at 179.1 s |
| I | 7.41470 | 3.42240 | Check at 179.1 s |

The 14B rule is **lag-aware thermal profile score > 1.4855619804753086**. The score margin equals score minus threshold. Equality does not trigger. A positive margin requests a check. Its size does not quantify confidence, physical slip or the probability that a sample is usable. The displayed apparent slope includes any thermal motion and readout effects. The first crossing remains recorded even if a later observation fails.

## What to do with a result

| Status | Decision |
|---|---|
| `CHECK_REFERENCE` | Use independent evidence to check the marker. The score cannot distinguish every mechanical or detector artifact. |
| `NO_CROSSING_YET` | Keep the current record and review the second scheduled return when released. |
| `NO_CROSSING` | Both readings stayed below or at the cutoff. Check independently if missed motion would matter. |
| `REFUSED` | Inspect the stated input, geometry, clock or fit problem. Retain any earlier warning and avoid a stability conclusion. |

An evaluated packet returns exit code 0. A refusal or usage error returns 2. Use `--json` for per-look scores, margins, signed rates, fitted relative XYZ positions, detector diagnostics and response times. The lag weight describes the fitted noise model and has no calibrated fault interpretation.

### Two different timing margins

The model charges 0.10 s for analysis after each release and assumes a further 2 s for response. The operator can respond at the next complete specimen row. Times below start at that row and end at the last specimen exposure. Row indices start at zero.

| Scheduled advice | First full row | Addresses left | Elapsed time left | Active specimen tracing left |
|---|---:|---:|---:|---:|
| 165.1 s, 144 s heater announcement only | 54 | 9,472 | 95.669 s | 77.700 s |
| 179.1 s, other announcements | 65 | 8,064 | 82.606 s | 66.150 s |
| 241.1 s, every announcement | 111 | 2,176 | 20.046 s | 17.850 s |

- **45.9 milliseconds** is the margin above the study's 20-second elapsed-time requirement at the last opportunity. The same window contains only 17.85 seconds of specimen integration.
- **0.7125 seconds** separates the assumed response completion at 243.1 s from row 111 at 243.8125 s. An additional delay exceeding that interval misses the row. Row 112 leaves 18.858 s.

These are modeled opportunities. The reader cannot determine whether the warning came within 84 seconds of an unknown fault or whether intervention would help. Software startup and hardware response can exceed the modeled allowance.

## Supply your own measurements

Check the selected clock against the original acquisition log before filling a packet. The operator knows the planned heater program and announced switch time. The detector needs no device identifier, true heating time, motion label, fault onset or future measurement.

~~~sh
python3 . --schedule --program hold --announcement 116
python3 . --template first-look --program hold --announcement 116 --looks 1
~~~

Fill the empty cells using observed data. Keep `scan.json`, `survey.csv`, `marker.csv` and `sensors.csv` in the same directory. Existing directories are never overwritten. A complete two-look packet contains the same earlier observations.

~~~sh
python3 . first-look
python3 . my-record.npz --json
~~~

The [14B input specification](INPUT-14B.md) includes the nonuniform timestamps, geometry, units and Python example. A different pitch, marker profile, pause policy or release clock requires separate validation. Never fabricate missing values or relabel a uniform scan with the capped timestamps.

## Where the detector worked and failed

The primary comparison used the same 576 simulated holders in each condition. It required the first warning to follow an affected release, arrive within 84 seconds of onset and leave 20 seconds of elapsed scan time after the modeled response. The four rows are paired tests and cannot be pooled.

| Imposed 0.06 nm/s motion | Capped schedule | Best matched end-wait control | Capped one-sided 95% lower limit |
|---|---:|---:|---:|
| Resets around each affected visit midpoint | 491 / 576 | 267 / 576 | 82.59% |
| Same, with detector lag | 484 / 576 | 241 / 576 | 81.30% |
| Continuous ramp | 435 / 576 | 228 / 576 | 72.39% |
| Continuous ramp with lag | 423 / 576 | 211 / 576 | 70.24% |

The capped schedule improved on holding the same two seconds at the end of each visit. The **continuous ramps failed the 80% lower-limit requirement**. On quiet records, there were 7 false warnings in 576 baseline scans, 7 with extra tilt and 11 with detector lag. The largest one-sided upper bound among the six family and condition combinations was 4.856%. These values apply to the tested simulations. They do not cover uncontrolled restarts.

The design redistributed four seconds of specimen integration, leaving 134.4 s of trace time instead of 138.4 s on an ordinary two-return schedule. It retained the same 272-second total and 19,267 addresses. A single central pause remained competitive. The comparison does not establish a unique timing or detector advantage, better specimen images, safer handling or higher throughput.

See [verification and provenance](SOURCES-14B.md) for the signed record, exact checks and source mapping.
