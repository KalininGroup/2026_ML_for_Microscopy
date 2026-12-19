# What can a new AFM approach tell us?

In one recorded session, a 450-point check on the current approach estimated the stage coordinate at a later cantilever response more accurately than carrying the previous calibration forward. The entire recording contains 50 approaches. Ten were available for setup and forty were reserved for sequential comparison.

| Data available at the decision | Rule | Mean absolute error | Within 0.5 nm |
|---|---|---:|---:|
| Completed approaches only | Previous offset | 1.330 nm | 8/40 |
| Completed approaches only | Median of last three | 1.874 nm | 6/40 |
| First 450 readings also | Setup median transfer | 0.184 nm | 38/40 |
| First 450 readings also | Running median transfer | **0.168 nm** | **40/40** |

The setup median improved 39 of 40 errors versus the best predictor using past approaches only. The mean difference was 1.146 nm, with a descriptive 95% block interval of 0.764–1.563 nm. Updating the median after each completed approach performed a little better at the same cost. The study supports using the early observation when it is already being recorded. It does not establish that cutting an approach short saves laboratory time, or that the discrepancy came from heat.

## Replay the original records offline

Use Python 3.12 with NumPy 2.3.5. The portable verifier reads the original calibration records in memory, reconstructs all response-level intercepts and forecast errors, and checks the numerical evidence. It downloads nothing and uses no instrument. From this directory run

~~~sh
python3 -IB audit.py
~~~

The expected final line is `PASS`. The [record of independent verification](AUDIT.md) describes the uncertainty estimate. The original [prespecification](protocol/trace-eval.md), [14 method table](protocol/study/table.csv), [paired absolute errors](protocol/study/paired.csv) and [stage-level targets](protocol/study/targets.csv) are provided. The [study launcher](protocol/trial.py) is preserved to show how the split was enforced. The portable audit is the replay entry point.

## What the axes mean

Each approach records 1,101 points. The Z coordinate is from the stage interferometer. The fourth column is the AFM oscillation amplitude in recorded counts. A local line over each amplitude window estimates Z at the specified count. The high reading at 12,000 counts uses the first 450 points. The target at 3,600 uses later, disjoint points. Each forecast adds the typical separation of these two levels from previous complete approaches. A second check at −4,800 counts probes sensitivity to a change in response-curve shape. The clock is approach order, with no use of future filename times. These count levels are specific to this recording.

## Data and scope

Janik Schaude and Tino Hausotte, [Zenodo record 7318734](https://doi.org/10.5281/zenodo.7318734), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [experimental paper](https://doi.org/10.1007/s41871-022-00143-9), sections 3.1 and 4.1. The two binary files in data/ contain contiguous unchanged local ZIP members for the first 10 and last 40 of the published calibration records. The [setup](data/setup.json) and [test](data/test.json) receipts identify the byte ranges, archive and digests. The partial ranges can be verified by name, size, hash and per-record CRC. We did not download the entire archive to check its published MD5. All fitting and evaluation here are new analyses. The authors of the recording do not endorse this forecast.

The instrument and scan session are shared. The 40 targets are repeated measurements, not independent experiments. The housing setpoint supplies no time series of stage temperature. The test cannot label thermal motion or marker slip. No new experimental measurements were acquired.
