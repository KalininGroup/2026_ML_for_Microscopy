# When is another hologram worth collecting?

[Watch on YouTube · 2:58](https://youtu.be/7GrlNvtOT88) · [Run](#run) · [How it works](#how-it-works) · [Evidence](#evidence) · [Analysis](ANALYSIS.md) · [Two-page paper](docs/Holography-paper.pdf) · [Optional supplement](docs/Holography-supplement.pdf)

In off-axis electron holography, each exposure pair costs one specimen frame and one vacuum reference frame. To measure the phase difference between two regions, our software can **report, collect more pairs or decline**.

On 19,200 simulated attempts, our boosted-tree forecast, Compact, used **13.46% fewer frames than a quadratic forecast** and issued 14 fewer reports. Both made two errors above 30 milliradians (mrad). Compact declined 58.3% of attempts.

![Compact used 398,944 frames for 8,002 reports, quadratic forecasting used 460,992 for 8,016, and simple power projection used 407,680 for 7,798. Costs include refusals.](docs/hero.png)

Of the 62,048 frames saved against quadratic, **61,784 came from stopping earlier on attempts both forecasts declined**. At the [generator default](#generator-default), fixed collection worked better.

**Try it offline.** Download the repository and open [study/RESULTS.html](study/RESULTS.html) in your browser. Compare the cost of reporting, collecting another pair and declining a measurement. [Film transcript and subtitles](docs/film/README.md)

## Run

Open [Replay.ipynb, sections 2–4](study/Replay.ipynb) to follow a reading, a refusal and a missed recovery. Check the saved results from the repository root with CPython 3.12 and its standard library.

```sh
python3.12 -IBS check_acquisition.py
```

Expect `Compact saved 62,048 frames (13.46%) vs quadratic.` The [checker](check_acquisition.py) reconciles [stopping records](study/science/data/matched/stops.csv), paired reports and costs without generating new trials. [Run guide](study/START-HERE.md)

### Deterministic demonstration

With the [numerical environment](study/README.md) active, run from the repository root.

```sh
python -IB study/run.py demo
```

`steady` and `recovery` share their first eight pairs. Compact declines both after **four pairs** (`W8`, eight frames). Only the full replay sees one brighten later. Waiting until pair 16 recovers that reading.

![Compact stops after four pairs. Only the policy that waits sees the late brightening in one example and reports at pair 16.](docs/decision.png)

[Trace the decision in the notebook](study/Replay.ipynb) · [What is a reading worth?](ANALYSIS.md#what-is-a-reading-worth)

## How it works

1. **Estimate contrast.** Align and [combine complex waves](study/holography/stopping/measure.py), giving clearer fringes more weight. Extract phase and subtract the left region’s mean from the right’s.
2. **Report at a measured information score of 64 or higher.** Check at 4, 8 and 16 pairs. Weak fringes in either arm can keep the score low.
3. **Forecast only below 64.** At 4 or 8 pairs, use observed counts and fringes to choose whether to continue or decline. At 16 pairs, decline if the score remains below 64. [Training, cutoffs and audit](study/science/FORECASTS.md)

The **30 mrad** tolerance grades issued reports afterward against simulated truth.

## Evidence

### Archived benchmark

Each of eight simulated conditions contributed 2,400 attempts. All four policies shared the estimator and reporting rule.

| Policy | Frames | Reports | Declines | Errors over 30 mrad |
|---|---:|---:|---:|---:|
| Compact | **398,944** | 8,002 | 11,198 | 2 |
| Power projection | 407,680 | 7,798 | 11,402 | 2 |
| Quadratic logistic | 460,992 | 8,016 | 11,184 | 2 |
| Wait for the threshold | 566,296 | 8,028 | 11,172 | 2 |

**What saved frames?** Compact saved 13.46% versus quadratic (95% interval 13.08–13.85%). Against simple power projection it saved **2.14%** (1.51–2.75%) and issued 204 more readings. Projection won on the variable-count starter subset, issuing the same 1,145 readings in 38,992 frames versus 47,264.

**What reduced errors?** At [the same 8,002 reporting stops](study/science/data/matched/comparisons.csv), averaging phase maps gave **523** errors over 30 mrad. Combining aligned, weighted waves before extracting phase gave **two**. Alignment, weighting and the order of operations changed together.

**Discard refused maps.** Across all attempts, mean phase-map RMSE rose from 40.47 mrad with quadratic to 77.18 mrad with Compact. Simulated frame savings establish no hardware time or dose saving.

[Paired intervals](study/science/data/matched/bootstrap.csv) · [All 13 methods](study/science/eight-conditions.csv) · [14.61% saving versus the adjusted starter](study/science/ACQUISITION.md#what-produced-the-gain) · [Errors, widths and coverage](study/science/ACQUISITION.md)

### Generator default

**Start with fixed 16-pair pooling here.** At 30 counts per pixel and 0.35 visibility the score never reached 64. Compact declined all 600 attempts. Fixed pooling [reported all 600 within tolerance](study/evidence/recovery/README.md) at the same cost of 19,200 frames.

### Measured reference check

![One magnetite recording gives right-minus-left contrast of +1.789 rad with separate Fourier origins, −1.358 rad with a shared origin and −1.359 rad after ramp removal.](docs/origins.png)

In [section 6](study/Replay.ipynb), shifting a Fourier origin by one bin reversed the sign on the same 30 specimen and 30 vacuum frames. Removing the phase ramp left 0.887 mrad disagreement at a 64-bin aperture and 12.844 mrad at eight bins. **The physical sign remains unknown.** Check registration, use a common origin and verify tilt independently.

[Check the arithmetic](study/science/reference/README.md) · [Inspect your own recordings](study/INPUTS.md#recorded-intensities)

The figure adapts [Alexander Clausen and Malika Khelfallah’s magnetite recordings](https://doi.org/10.5281/zenodo.21108532), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with registration, Fourier filtering, alternate origins, phase integration, false color and region outlines.

<details>
<summary>More controls, late recovery and whole maps</summary>

- The [original starter](docs/acquisition.png) spent 48.87 frames per report versus Compact’s 49.86, with 103 errors over 30 mrad versus two.
- In a [noisy brightness-jump test](study/science/data/protection/summary.csv), Compact missed 228 of 2,842 available reports.
- [Section 5 of the replay](study/Replay.ipynb) shows the uncertainty overlay. In a separate [32-frame comparison](study/science/RECONSTRUCTION.md), a correction recovered 780 of 1,600 changing maps versus 566 for linear correction. On stationary fields it recovered 786 of 800 versus 796 for weighting. The primary test failed.
- On a [different simulated camera](motion-check/EVIDENCE.md), the frozen correction [recovered 97 of 640 changing maps](motion-check/evidence/summary.csv) versus 415 for a free-amplitude fit. All [24 display procedures](study/science/REPORTING.md) withheld every map in a separate study. [Confidence limits](follow-up/README.md)

</details>

[Rebuild the figures](docs/FIGURES.md) · [Data and analysis](ANALYSIS.md)

## Credits and sources

**Author’s acknowledgment**

William Suan led planning and developed the theory starting Tuesday, December 15. Claude Opus 5.5 and Fable 5.2 wrote all project code, performed calculations and ran experiments as directed. Claude also contributed substantially to video production, repository preparation, and writing.

We had no access to experimental equipment. The measured example reuses published recordings.

[Contributions](CONTRIBUTIONS.md) · [Sources and transformations](study/ATTRIBUTION.md) · [Bashir Kazimi and contributors’ starter license](study/STARTER-LICENSE.txt) · [Verification](study/VERIFICATION.md) · [Evidence provenance](study/science/SOURCES.md) · [Paper source](paper/main.tex)
