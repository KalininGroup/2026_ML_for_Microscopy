**MICROSCOPY HACKATHON 3** · [Challenge 3.19](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/main/3.%20Active%20Experiment/3.19_Know%20when%20to%20stop/3.19_README.md)

# When Is One Scan Enough?

*Measuring the carbide area fraction in cast iron by SEM*<br>
Urban Mandal and Klemen Rajer

[Reproduce the results](#reproduce-the-results) · [Notebook](replay.ipynb) · [Methods](docs/method.md)

**Abstract.** One short scan sufficed to measure the area fraction of eutectic carbide at ten of twelve field centres. A second detector confirmed the other two estimates. In a replay of 48 scanning electron micrographs, our controller came within five percentage points (pp) of the expert at all twelve centres. The supplied starter met this tolerance at three and used twelve times as much beam dwell. On a further 96 windows from the same fields (set B), the controller issued 64 correct reports against the starter’s 34. Four reports missed tolerance and 28 estimates went to review.

**Motivation.** As high school students, we chose Challenge 3.19 because it required relatively little advanced physics. We wanted to see how far image analysis alone could take us. Even when the starter chose every scan, our estimator cut mean absolute error by 80% ([Fig. 2](#identical-scans-different-estimates)).

![Field 636. The controller and expert masks cover nearly the same regions. The starter marks only 11% of the field as carbide.](docs/figure1.png)

**Fig. 1.** At the centre of field 636, increasing the dwell from 0.3 to 10 µs per pixel changed Otsu’s estimate from 11.00% to 10.68%. Our controller measured 62.43% from the short scan, within 0.38 pp of the expert’s 62.05%. White marks carbide in both masks. The scale bar spans 200 pixels.

## Materials and methods

We used four fields from each of three high-chromium cast iron specimens in [HCCI v1](https://doi.org/10.5281/zenodo.21931379). Each field had short and long exposures from two detectors at 10 kV. We held out one specimen at a time and fitted classifiers on the eight centres of the other two. We read each short backscattered-electron (BSE) scan at two scales. DINOv3 classified pixels and DINOv2 estimated carbide occupancy in 16 × 16 pixel patches. Both encoders remained frozen.

**Rescan criterion.** The [controller](sem319/policy.py) normally reports the mean when the two estimates agree within 5 pp. An unstable threshold or a larger gap prompts a second analysis of the same pixels. We allow at most one further scan. Long BSE gives a new measurement if instability persists. If the estimates agree but the patch estimate has moved by more than 5 pp, a short secondary-electron (SE) scan must confirm it. Unresolved cases go to review.

**Evaluation.** The [*Know when to stop* starter](https://github.com/DL4EM/michack3-reliable-sem/tree/9521d94c5ecef9b7bf823643dae11a317b577593) applies Otsu’s threshold and rescans the two highest-risk fields in each group of four. We allow the controller 10.5 dwell units per 1,024 × 1,024 window. One unit represents 1 µs per pixel. Simulated dwell counts every scan, including those on withheld windows, and excludes computation and instrument overhead.

## Results

**Table 1.** Eutectic carbide measurements at the 12 field centres. Every method reported all 12 estimates. MAE denotes mean absolute error in percentage points.

| Method | Correct | MAE (pp) | Dwell |
|:---|---:|---:|---:|
| Training mean | 0 | 14.259 | 4.8 |
| Otsu, short BSE | 3 | 15.668 | 4.8 |
| Otsu, long BSE | 4 | 14.406 | 124.8 |
| Starter | 3 | 15.090 | 64.8 |
| DINOv3 | 12 | 1.721 | 24.8 |
| DINOv2 | 12 | 1.669 | 5.4 |
| Quick mean | 12 | 1.313 | 4.8 |
| **Controller** | **12** | **1.463** | **5.4** |

The quick mean gave the lowest error at the centres. It averages the two BSE estimates when the controller would request SE and withholds cases that require a long scan. The controller gave the closest agreement with the expert masks (mean intersection over union 0.844) and used 28 encoder passes, twice as many as either model alone.

### Sensitivity to crop position

We developed the rule on 384 windows and tested it at eight new positions per field in each of two sets. On set B, the starter requested 48 long scans. Our controller requested 12 long BSE scans and six short SE scans, reducing simulated dwell by **69%**.

**Table 2.** Selected results on sets A and B. We count correct reports among those issued and compute MAE across all 96 windows per set, including provisional estimates for withheld windows.

| Set and method | Correct / issued | MAE (pp) | Dwell |
|:---|---:|---:|---:|
| A · Controller | 70 / 73 | 2.459 | 140.7 |
| B · Starter | 34 / 96 | 13.196 | 518.4 |
| B · DINOv3 | 72 / 88 | 5.235 | 318.4 |
| B · DINOv2 | 63 / 85 | 3.824 | 43.2 |
| B · Quick mean | 62 / 66 | 2.696 | 38.4 |
| **B · Controller** | **64 / 68** | **2.541** | **160.2** |

The controller corrected 46 of the starter’s 62 misses on set B and retained 18 of its 34 successes. On the water-quenched specimen, correct reports rose from 2 to 26, accounting for 24 of the 30 additional successes.

### Identical scans, different estimates

How much of the improvement came from reading the images differently? We let the starter choose every scan for both methods on set B. Both methods used 518.4 dwell units. Our estimate came closer to the expert in 78 of 96 windows, and MAE fell by **80%**.

<p align="center">
  <img src="docs/figure2.svg" width="640" alt="Mean absolute error fell from 10.900 to 2.730 pp for as-cast iron, 19.317 to 2.569 for water-quenched iron and 9.371 to 2.708 for air-cooled iron.">
</p>

**Fig. 2.** On the same 96 short and 48 long BSE scans, pooled MAE fell from 13.196 to 2.669 pp. We scored all 96 windows, including 24 provisional estimates. [Inspect the paired readings](docs/figure2.md).

## Discussion

On set B the controller spent 121.8 more dwell units than the quick mean for two additional correct reports. Both missed four times. At equal dwell, random rescans averaged 2.667 pp and six of 24 fixed orders improved on the controller’s 2.541 pp. [Compare the methods by specimen](docs/comparison.svg).

The 588 windows overlap within the same twelve fields, with one specimen per treatment. We used all three specimens during development. The shifts measure sensitivity to crop placement. Accuracy on new specimens remains unknown. Five fields failed the alignment check, and nominal 90% intervals covered 82 of 96 annotations in set B.

## Reproduce the results

Run these commands from the repository root with Python 3.13.

### Figure 2 only

```sh
python3 -m sem319.figure2
```

This offline check uses only the standard library and the archived readings. It writes `figure2.svg`, `figure2_pairs.csv` and `figure2_summary.csv` to a new directory under `runs/`. The [pairing code](sem319/figure2.py) checks the scan choices, image hashes and dwell for each window.

### Full replay

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m sem319 --full --verify
```

On Windows, use `py -3.13 -m venv .venv` and activate with `.\.venv\Scripts\Activate.ps1` in PowerShell.

After installation, the replay runs offline on CPU using saved model outputs and packed annotations. It checks six methods against the [archived decisions](reference/decisions.csv), evaluates 26 schedules and rebuilds Figure 2. Look for **“Verified 2,088 decisions and 396 paired outlines.”** The next line gives the run directory.

<details>
<summary><strong>Check errors and withheld estimates</strong></summary>

In `metrics.csv`, filter for `method=unified` and `specimen=all`. A miss is an issued report more than 5 pp from the expert. MAE below excludes estimates held for review.

| Panel | Misses | Held | MAE (pp) |
|:---|---:|---:|---:|
| `centre` | 0 | 0 | 1.463 |
| `development` | 17 | 93 | 1.968 |
| `shift1` (A) | 3 | 23 | 2.018 |
| `shift2` (B) | 4 | 28 | 2.081 |

Across the 384 development windows, the controller issued 274 correct reports at 563.6 dwell units. Including provisional estimates brought MAE to 2.310 pp.

</details>

<details>
<summary><strong>Inspect a decision and a failure</strong></summary>

In the run directory, match `trace.csv` to `outcomes.csv` by scan, panel, window and method. The controller appears as `unified`.

- **Figure 1.** At `scan=636`, `panel=centre`, `window=0`, reprocessing moved DINOv3 from 33.27% to 62.96%. The SE check confirmed the revised DINOv2 measurement of 62.43%.
- **A premature stop.** At `scan=708`, `panel=shift2`, `window=2`, the controller reported 40.89% against 49.42% annotated. The separate `long_all` comparison gave 50.07%. Both the exposure and the estimation rule changed.

The replay writes `locked.json` and `masks.npz` before scoring. See `verified.json` for the checks, `schedules.csv` for matched costs and `intervals.csv` for coverage.

</details>

<details>
<summary><strong>Other runs and notebook setup</strong></summary>

| Goal | Command |
|:---|:---|
| Run the controller at the 12 centres | `python -m sem319` |
| Verify 72 centre decisions across six methods | `python -m sem319 --verify` |
| Compare the three controllers without follow-up scans | `python -m sem319 --full --compare --budget 0.5` |
| Save decisions before reading test annotations | `python -m sem319 --predictions-only` |
| Run the tests | `python -m unittest -v` |

Open the [notebook](replay.ipynb) in the same environment.

```sh
python -m pip install -r requirements-notebook.txt
python -m jupyterlab replay.ipynb
```

</details>

To fit the classifiers and regenerate the maps from raw images and both frozen checkpoints, follow the [pixel rebuild guide](docs/rebuild.md).

## Data and acknowledgements

We adapted images and annotations from [HCCI v1](https://doi.org/10.5281/zenodo.21931379) by Bachmann, Stiefel, Müller and Mücklich, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Codex and Claude assisted. See [sources and contributions](docs/sources.md) for individual roles, model revisions and licences.
