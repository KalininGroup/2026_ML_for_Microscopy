# When can an AFM repeat a heated scan?

[Two-page paper](Thermal-Drift-paper.pdf) · [LaTeX source](main.tex) · [Build](build.sh) · [Check the paper](verify.py)

**Keep the heating record.** The four-thermometer observer matched the exact-temperature benchmark in all 4,096 ideal simulations. With bounded readout errors, a simpler calibration using the warm part of the record saved 4.14 s at 1 mK and 5.93 s at 3 mK over the earlier rule on 512 fresh simulated instruments. In a separate comparison, scheduling two probes reduced reported values by 97.76% at an average cost of 0.438 s per restart. Sampling stayed at 1 Hz.

## Rebuild offline

Run the commands below in this folder with a local TeX Live installation. Verification needs Python 3 and Poppler.

```sh
shasum -a 256 -c SHA256SUMS
sh build.sh
python3 -B verify.py
```

The build runs two serial, low-priority pdfLaTeX passes with shell escape disabled. The verifier checks quoted numbers, file hashes and credits using saved summaries. It runs no simulations or downloads. Local previews under `build/` stay outside the manifest.

## Thermal twin and repeated scans

**Figure 1** uses the same mount, sample and 128 × 128 scan times for both programs. The longer hold was withheld from setup. The [circled pixel](figures/pixel.csv) is row 64, column 64 counting from zero. The [vertical traces](figures/vertical.dat) give time in seconds and displacement in nm for each hold.

The model assumes linear expansion and a known thermal network. Corner readings have a first-order lag and fixed bias. This example excludes varying electronic noise, tip convolution, a separate cantilever signal and controller dynamics.

**Figure 2** uses [421 integer waits](figures/cooldown.csv) and the [paired-cycle decisions](figures/cycle-decisions.csv). The position metric is the largest Euclidean difference at 16,384 matching exposures. Both images can still misrepresent the surface.

| Hold | Immediate discrepancy | One second before crossing | At crossing | Pair duration |
|---|---:|---:|---:|---:|
| 64 s | 10.044 nm | 1.00594 nm at 258 s | 0.99799 nm at 259 s | 771 s |
| 112 s | 19.187 nm | 1.00741 nm at 328 s | 0.99960 nm at 329 s | 841 s |

The two 256 s cycles include 72 s or 24 s already at ambient. For an indefinite series on this same mount, sufficient gaps of 262 s and 331 s also allow for residual heat from earlier cycles.

## Reading Table 1

The target is one further 256 s scan. The 1 nm limit applies to all matching exposures for this and every later whole-second start. The new scan and cold reference share the same coordinate origin. The 1,800 s deadline counts missed releases as failures.

Initial equilibrium, stage-only heating, known mode shapes, fixed filter lags and synchronized readings are essential. Every simulated instrument has its own fixed set of 36 heater weights, one common rate multiplier and 18 signed mechanical coefficients. Each may vary by 5% from nominal. Under readout error the simultaneous allowance covers every channel and tick **after baseline removal**. A standard deviation alone does not justify it.

Intervals use 10,000 paired bootstrap samples of whole histories. Repeated conditions on the same holders stay separate. Rates charge prior heating, extra wait and the full next scan including failures. They assume computation fits between readings. They exclude commissioning, reaching equilibrium and dispatch.

### Why exact thermometry can reach the benchmark

Only the evaluator knows the terminal temperatures and actual thermal rate. The observer sees the known heater command and the four lagged traces. Both must cover all allowed mechanical coefficients.

For one exposure let the six residual thermal differences form a row vector g and let A be the nominal 6 × 3 expansion matrix. Independent coefficient errors can add up to 0.05 |g| |A| to the magnitude of each coordinate of gA. The three columns vary independently, so all three extremes are attainable together. A single violating matrix at one exposure rules out a restart. The matrix representing the actual instrument stays fixed throughout each scan.

- In [16C](figures/study16-test-outcomes.csv) the [paired comparison](figures/study16-comparison.csv) reselected the fastest of four earlier sufficient rules in each resample. Probe-specific bounds tied the combined heater and probe rule. The observer saved 12.849 s. Isolating its rate update gave 4.700 s. The one-sided 95% upper limit on premature starts was 0.0731% under that simulation law.
- All 4,096 decisions matched the earliest time allowed under mechanical uncertainty. An [independent numerical check](figures/study16-support.json) found a permitted violation one second earlier for each case. The [audit](figures/study16-audit.json) confirms the [summary](figures/study16-summary.json). Supplying the actual expansion matrix too would save another 8.391 s on average.
- The [fit](figures/study16-fit.json) used 512 cases and the [thresholds](figures/study16-rules.json) used 2,048 separate histories. An empirical two-reading rule started 2.815 s sooner on average with 17 premature starts. Its hybrid with regression gained another 0.052 s and had 24 premature starts.

### Why the warm readings matter

1. On [512 separate irregular histories](figures/study16-shift-outcomes.csv), allowing a sinusoidal error bounded by 1 mK erased the previous advantage. The 16C observer and earlier combined bound tied at 365.045 s.
2. The 18N method used lagged readings from program end, with one fixed set of uncertain heater weights explaining the entire history. On [1,024 fresh cases](figures/study18-regular1-summary.csv), it [saved 3.93 s](figures/study18-regular1-contrasts.csv) over the strongest earlier bounds augmented by signed and rate-screened forecasts. It gained 0.42% in valid repeats per simulated hour. A [different 3 mK disturbance](figures/study18-regular3-contrasts.csv) gave only 1.11 s, missing the 2 s target. See the [18N audit](figures/study18-audit.json).
3. The 19C study reran the 18N rule alongside methods that use the entire 1 Hz record. Each probe's last reading at maximum commanded temperature supplies a reference. Each observed change must be consistent with the same fixed heater weights. Supported rates and a one-probe upper limit on the slowest mode's amplitude narrow the displacement range. Conflicting readings block release.

| Method on 512 new regular histories | Stored name | [1 mK wait](figures/study19c-regular1-outcomes.csv) | [3 mK wait](figures/study19c-regular3-outcomes.csv) |
|---|---|---:|---:|
| Previous 18N controller | `before` | 302.393 s | 305.467 s |
| Simple per-probe bound | `single` | 298.266 s | 299.541 s |
| First passing prior or simple bound | `control` | **298.252 s** | **299.539 s** |
| Add joint source and rate fit | `complete` | 298.248 s | 299.537 s |

The 19C rows of Table 1 compare `control` with `before`. The [1 mK primary contrast](figures/study19c-regular1-comparisons.csv) saved 4.141 s [3.963, 4.311]. The [3 mK stress test](figures/study19c-regular3-comparisons.csv) saved 5.928 s [5.699, 6.168]. The noise patterns differ. At 1 mK the control remained 5.912 s above the exact-temperature benchmark.

The joint fit moved two releases one second earlier at 1 mK and one release at 3 mK. Its mean gains were 0.0039 s [0, 0.0098] and 0.0020 s [0, 0.0059]. Both missed the primary 2 s target. The [audit](figures/study19c-audit.json) found no failures. On [256 irregular histories at 1 mK](figures/study19c-shift1-comparisons.csv), the simple calibration saved 1.867 s over 18N. On the same histories with [coherent 3 mK drift](figures/study19c-shift3-comparisons.csv) it saved 3.723 s. The derivation assumes real arithmetic. Numerical checks cover the tested cases. Hardware validation remains open.

## A separate calibration warning

In [20F](figures/study20f-outcomes.csv), the commanded stage rose by 10 K over 20 s. Four sensors sampled at 1 Hz from equilibrium. Each of 256 independent holders had one unchanged run and four corner alternatives per severity. A 25% loss reduced heater input and leakage at one site by 25%. Both methods received the same bounded 3 mK perturbations. Precomputed signed sums exploit time-invariant heater weights in addition to the common-rate test. The warning asks the operator to inspect a model inconsistency. It cannot identify its cause.

By 5 s the counts were 820 versus 690 per 1,024 simulated faults. The [paired gain](figures/study20f-comparisons.csv) of 12.70 percentage points [10.64, 14.84] resamples holders with all four alternatives together. By 20 s the counts were 1,015 versus 695. At 10% loss the signed detector still missed 657 of 1,024. At 50% both detected all by 5 s. Zero false warnings in 256 healthy holders gives a one-sided 95% upper limit of 1.16% on this model population. The [audit](figures/study20f-audit.json) reproduced all 19,968 warning decisions. No trial measured intervention or hardware savings.

## How many readings should reach the controller?

**20S is a separate test on new simulated histories.** Four thermometers kept filtering at 1 Hz. The new plan reports only the southeast and northeast probes at selected times during heating and cooling. These include heater-program breakpoints, segment midpoints, early measurements and fixed cooling checkpoints. The command must be known in advance. Each case pays for one cold baseline per reporting channel and all values sent by the decision time. The [full benchmark](figures/study20s-regular1-outcomes.csv) can evaluate every registered policy using all readings without seeing the true thermal state. On the primary sample its decisions matched the dense 19C control on every case.

| Simulated condition | Histories | Mean added wait | Upper mean limit | 95th percentile | Maximum |
|---|---:|---:|---:|---:|---:|
| [Regular, 1 mK](figures/study20s-regular1-outcomes.csv) | 384 | 0.438 s | 0.500 s | 2 s | 2 s |
| [Regular, 3 mK](figures/study20s-regular3-outcomes.csv) | 384 | 0.516 s | 0.602 s | 2 s | 5 s |
| [Irregular, 1 mK](figures/study20s-shift1-outcomes.csv) | 192 | 1.307 s | 1.443 s | 3 s | 3 s |
| [Irregular, 3 mK](figures/study20s-shift3-outcomes.csv) | 192 | 1.568 s | 1.724 s | 3 s | 7 s |

The [registered tests](figures/study20s-summary.json) required no invalid or premature restart, a paired 97.5% upper limit on mean delay below 2 s and a 95th percentile at most 5 s. The same histories appear at both error allowances. One irregular 3 mK case exceeded 5 s. The [independent audit](figures/study20s-receipt.json) and [statistics](figures/study20s-statistics.json) cover the two prespecified proposals and their controls. The one-probe alternative met the primary criterion but missed the irregular 3 mK test.

In the 384 primary cases, the scheduled pair reported a mean of 61.67 values versus 2,747.98, with 241 identical restart times. Modeled throughput was 3.820 valid repeats per hour versus 3.822 with the full record. At the [same 1 mK setting](figures/study20s-regular1-comparisons.csv), limiting the new pair to eight reporting times plus baselines (18 values) added 3.211 s over the full benchmark and missed the timing criteria. That cap failed in all four conditions. These tests measure transmission count and delay. They establish no savings in sampling, dose, equipment, time or energy.

**Why the comparator matters.** The [original 19S cooling schedule](figures/study19s-regular1-outcomes.csv) added 0.541 s over the earlier benchmark. On [fresh 19C cases](figures/study19c-regular1-comparisons.csv), it added 4.531 s against the stronger benchmark. In 20S this earlier schedule added 4.456 s on the same 384 primary histories as the new rule. Reporting throughout the heating cycle saved 4.018 s relative to that schedule at the cost of 44.42 additional values on average.

## Separate evidence

- **Marker response.** The [15T review](figures/response.md), [timing](figures/response-timing.md), [summary](figures/response-summary.json) and [audit](figures/response-audit.json) cover a separate 272 s simulation. A warning must follow an affected reading, arrive within 84 s and leave 20 s at the next complete row after response. With continuous 0.06 nm/s slip and lag, row 105 gave 344 timely warnings at a 5 s delay and 140 at 6 s on 512 holders. Row 104 gave 345 at 6 s. The 80% target failed.
- **Figure 3.** [Sequential errors](figures/calibration-errors.csv), [summary](figures/approach-table.csv) and [paired review](figures/approach-summary.json) cover one published session. Ten setup approaches provided the median position offset from 12,000 to 3,600 amplitude counts. Each of 40 forecasts used the first 450 of 1,101 measurements. The previous calibration needed no new readings. At equal cost, a running median had smaller mean error. The block interval included zero. This session cannot test restart timing.

## Attribution and scope

Denis Alikin of the University of Aveiro proposed [Challenge 2.10](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/2.%20Physics%20Discovery/2.10%20When%20Heat%20Bends%20the%20Image%3A%20A%20digital%20twin%20of%20thermal%20drift%20in%20atomic%20force%20microscopy). [Marinello et al.](https://doi.org/10.1088/0957-0233/22/9/094016) report drift after temperature stabilization. [Kizu et al.](https://doi.org/10.1088/1361-6501/ab6b50) describe the use of reference scans. Janik Schaude and Tino Hausotte supplied the [published AFM approach data](https://doi.org/10.5281/zenodo.7318734) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See their [measurement protocol](https://doi.org/10.1007/s41871-022-00143-9). We converted stage positions to nanometres, fitted levels, replayed forecasts and plotted derived errors.

[16C manifest](figures/study16-complete.sha256) · [18N manifest](figures/study18-complete.sha256) · [19S manifest](figures/study19s-complete.sha256) · [19C manifest](figures/study19c-complete.sha256) · [20F manifest](figures/study20f-complete.sha256) · [20S manifest](figures/study20s-complete.sha256) · [Cycle audit](figures/wait-audit.json). The original hashes identify the source studies. The local manifest covers this paper and its compact evidence folder. We had no access to experimental equipment.
