# Where does the electron beam bend?

[Watch on YouTube · 2:58](https://youtu.be/r6HnwkEKMVk) · [Run](#run) · [How it works](#how-it-works) · [Evidence](#evidence) · [Analysis](ANALYSIS.md) · [Two-page paper](docs/Geometry-paper.pdf) · [Optional supplement](docs/Geometry-supplement.pdf)

Our [Level 3 solver](study/solve.py) estimates **52 properties from 102 images** of a simulated 300 keV electron microscope. Four views at the end of the sequence refine the gun deflector’s position along the beam, gain and rotation. The other 49 estimates stay fixed.

**Adding spot width and recalibrating cut mean absolute position error by 23%, from 582 to 448 µm.** Both fits used the same images at 51 acquisition units per instrument. The reported intervals contained the true position on 54 of 63 practice microscopes, down from 55.

![Mean absolute position error on the same 63 simulated instruments. Displacement alone gave 582 µm, adding width without the extra deflector current gave 452 µm, and the full fit gave 448 µm.](docs/hero.png)

[Optional supplement · all 52 properties](docs/Geometry-supplement.pdf#page=2) · [Source rows (`arm=full`)](study/evidence/recovery/assessment/properties.csv) · [Gains and losses](docs/paired-changes.md)

**Try it offline.** Download the repository and open [study/RESULTS.html](study/RESULTS.html) in your browser. Change the fit and see which result improves, then check what the position interval permits. [Film transcript and subtitles](docs/film/README.md)

## Run

From the repository root, check the saved comparison with CPython 3.12 and its standard library.

```sh
python3.12 -IBS verify_results.py
```

Expect `PASS` and **134.050 µm** less mean absolute error. The [checker](verify_results.py) recomputes the difference, scores and coverage from saved tables. It reads the archived 95% interval of **79–196 µm** for the mean reduction. Repeating the [paired bootstrap](START-HERE.md#check-the-saved-comparison) requires individual errors unavailable here.

| Other ways to run | Requirements and output |
|---|---|
| [Optical example](START-HERE.md#run-the-optical-example) | The [notebook](study/geometry.ipynb) shows a manufactured case where the correction increases error. Rerun the example with [four packages](study/requirements.txt). |
| [Level 3 solver](START-HERE.md#run-the-level-3-solver) | A fresh [local simulator](study/README.md#level-3-simulator), pinned MLM3 and EDMORE versions and [solver packages](study/requirements-solver.txt) let you compute 52 estimates, uncertainties and identifiability labels. |

The launcher’s December 16, 2026 “Not metered” comment predates a [metered check on one repeated public fixture](study/SOFTWARE.md#which-software-was-checked), separate from the 63-instrument comparison. Hidden cases remain untested.

## How it works

An aperture can clip one side of the beam, narrowing the spot and shifting its center even when the central ray stays put. **Width helps estimate that shift.**

![A weak bend far from the detector and a stronger bend near it reach the same point. A finite spot supplies two readings, displacement r and root-mean-square radius R.](docs/optics.png)

In the [single-ray example](proof/README.md), both bends give the same hit. Any estimate from that hit alone must miss one bend by at least half their separation. Our four lens settings supply additional observations.

1. **Learn the bias.** Using 32 separate simulated instruments, fit one ridge regression per view. Displacement and root-mean-square spot radius predict the radial difference between modeled and observed centers.
2. **Fit the geometry.** Subtract that prediction from each radial residual. Fit position and magnetic field per unit drive, then estimate rotation from spot directions. [Equations and safeguards](study/science/METHODS.md)
3. **Check the role of width.** Refit and calibrate the displacement-only control separately. The measured gain includes recalibration.

[Trace a failed correction from spot to interval](ANALYSIS.md#trace-one-spot-through-a-failed-correction)

## Evidence

| Matched fit | Mean absolute axial error | Positions within ±2 standard deviations | Score across 52 properties |
|---|---:|---:|---:|
| Displacement alone | 582 µm | 55/63 | 0.9630 |
| Displacement and width, no extra deflector current | 452 µm | 54/63 | 0.9640 |
| Full correction | **448 µm** | 54/63 | **0.9641** |

Against displacement alone, error [fell on 42 instruments, tied on two and rose on 19](study/science/CONFIRMATION.md). The optional deflector current entered 48 full fits and 46 displacement fits. Its 4 µm benefit in the full model remains uncertain (95% interval −15 to +21 µm). Every fit used current upstream.

[All eight fits](study/evidence/recovery/assessment/summary.csv) · [Paired comparisons](study/evidence/recovery/assessment/contrasts.csv) · [Error chart](study/science/figures/paired63.png)

**Verify critical alignments independently.** Median absolute error was 181 µm, yet no position interval met an example ±200 µm requirement. Three errors exceeded 2 mm and the largest reached 4.499 mm. Only 26 of 63 instruments had all 52 properties within their intervals. Hardware accuracy and steering gains remain untested.

<details>
<summary>Why 95.3% coverage across properties left most instruments with a miss</summary>

The full fit covered 3,122 of 3,276 individual values within two reported standard deviations. A single miss counts against the whole instrument. The [stricter selection rule](study/evidence/recovery/METHODS.md#scoring-and-uncertainty) prohibited new false precision claims. Across all properties the correction removed four but introduced one, failing that rule. [Coverage audit](study/science/UNCERTAINTY.md)

Of 315 entries that the organizer’s nominal reference called unresolved, the original and corrected solvers each labeled 251 well identified. All 251 came from upstream properties. The reference used 87 settings and omitted the normalized current available to our solver. The [class counts](study/evidence/identifiability/released/ref_matrix.csv) therefore compare [different measurement designs](study/evidence/identifiability/README.md).

</details>

[Rebuild the figures](docs/FIGURES.md) · [Data and analysis](ANALYSIS.md)

## Credits and sources

**Author’s acknowledgment**

William Suan led planning and developed the theory starting Tuesday, December 15. Claude Opus 5.5 and Fable 5.2 wrote all project code, performed calculations and ran experiments as directed. Claude also contributed substantially to video production, repository preparation, and writing.

[Contributions](CONTRIBUTIONS.md) · [Software credits and licenses](study/ATTRIBUTION.md) · [Prior work](study/PRIOR-WORK.md) · [Practice studies](study/science/HISTORY.md) · [Additional comparisons](follow-up/README.md) · [Paper source](paper/main.tex) · [Supplement source](paper/supplement.tex) · [Build instructions](paper/README.md)
