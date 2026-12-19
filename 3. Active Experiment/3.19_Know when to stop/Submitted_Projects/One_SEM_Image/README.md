# When is one SEM image enough?

This is our solution to [**Challenge 3.19 · Know when to stop**](https://github.com/DL4EM/michack3-reliable-sem/blob/main/docs/challenge.md) at [**Microscopy Hackathon 3**](https://kaliningroup.github.io/mic_hackathon_3/).

We measure the area fraction of eutectic carbide in cast iron using scanning electron microscopy (SEM). Given one backscattered electron (BSE) image, should we **report the estimate**, **request a secondary electron (SE) image** or **withhold the result**?

![After switching detectors, the estimates nearly agree but the result is 51.7% against a reference of 45.8%. In the second field, one scan gives 18.8% against a reference of 21.6%.](figures/teaser.png)

**Figure 1. Two estimates can agree and still be wrong.** The gap is the absolute difference in predicted carbide area as a percentage of the field. *Top.* Switching from BSE to SE raised the error from 1.2% to 5.9%, beyond our 5% tolerance. *Bottom.* We reported 18.8% after one BSE scan. We used the ground-truth carbide fraction (Ref.) only for scoring and chose both examples afterwards.

*Both cases illustrate our [exploratory warning](docs/guide.md#read-the-decision-trace). The top scan used a setting outside the main test.*

## Table of contents

| Section | Links |
| --- | --- |
| Watch | [Video](video/know-when-to-stop.mp4) |
| Read | [Two-page brief](reports/brief.pdf) |
| **Supplementary Material** | [1. Full report](reports/supplementary-material-1-full-report.pdf) · [2. Resolution and detector study](reports/supplementary-material-2-resolution-and-detectors.pdf) |
| Results | [What we found](#what-we-found) · [All 12 decisions](study/follow-up/starter-trace.csv) · [Full scorecard](study/follow-up/official.csv) |
| Notebooks | [Start here](notebooks/Start_here.ipynb) · [Acquisition and training](notebooks/Challenge_3_19.ipynb) · [Resolution and uncertainty](notebooks/Scale_decision.ipynb) |
| Explore | [Try a decision](#try-a-decision) · [Interactive examples](docs/guide.md#explore-a-field) · [Run the notebooks](docs/guide.md#run-the-notebooks) |
| Reproduce | [Repository Map](#repository-map) · [Reproduction guide](docs/guide.md) · [Training code](src/fit.py) · [Training settings](configs/) · [Tests](tests/) |

## What we found

**One short scan was enough for each of the 12 challenge fields.** At 512 × 512 pixels, every estimate fell within five percentage points of the reference.

For each test specimen, we [trained the models](src/scale_fit.py) and fitted the [stopping rule](src/scale_calibration.py) on the other two. The [rule](src/stop.py) requested two extra scans, reducing the Mean Absolute Error from **1.643 to 1.552 percentage points**. The final uncertainty intervals contained 11 of 12 reference values.

**The same two rescans helped at 512 × 512 pixels and hurt at 1,024 × 1,024.** We [retrained at both resolutions](src/scale_native_fit.py) and kept the two requests fixed. The lowest mean error in the [full scorecard](study/follow-up/official.csv) came from one short BSE scan at 1,024 × 1,024 (1.127 percentage points).

<details>
<summary><strong>Compare accuracy, coverage and scan cost</strong></summary>

We compare two estimates of the same BSE image at 512 × 512 and 256 × 256 pixels. We request SE if the finer estimate falls outside the range learned from training or if the estimates disagree too much.

Following the [challenge scoring procedure](vendor/starter/docs/evaluation.md), we calculate mean absolute error in percentage points (pp) across issued reports. Errors above 5 pp count as wrong stops. We use cumulative dwell time per pixel as a proxy for scan cost.

| Method | Error (pp) ↓ | Reported | Wrong stops | Mean dwell (µs/pixel) ↓ |
| --- | ---: | ---: | ---: | ---: |
| Training mean | 14.259 | 12/12 | 12 | 0.40 |
| Otsu quality gate | 15.090 | 12/12 | 9 | 5.40 |
| Fitted-threshold quality gate | 22.349 | 12/12 | 11 | 5.40 |
| Both short scans at 256 | 2.116 | 12/12 | 0 | 0.80 |
| First BSE scan at 512 | 1.643 | 12/12 | 0 | 0.40 |
| Two SE requests at random | 1.814 | 12/12 | 0.5 on average | 0.45 |
| Trained rule at 512 | 1.552 | 12/12 | 0 | 0.45 |
| Trained rule with withholding | 2.006 | 8/12 | 0 | 0.45 |
| Long BSE on two fields per specimen at 512 | 1.266 | 12/12 | 0 | 5.40 |
| Long BSE on every field at 512 | 1.506 | 12/12 | 0 | 10.40 |
| First BSE scan at 1,024 (separate training) | 1.127 | 12/12 | 0 | 0.40 |

The random comparison averages all four ways to allocate the same two SE requests while matching specimen, detector and dwell. Withholding estimates with an uncertainty margin above 5 pp excluded four correct measurements, all from one specimen.

For the six long BSE rescans, we chose the two fields per specimen with the largest difference between the two grid estimates.

In the [separate resolution comparison](study/follow-up/readout/fields.csv), we kept the two short SE requests fixed. They reduced mean error from 1.734 to 1.635 pp at 512 and increased it from 1.127 to 1.249 pp at 1,024.

We developed the exploratory warning in Figure 1 on 121 further observations of the **same 12 fields** under 11 other microscope settings. It requested 22 scans, corrected 14 misses and introduced one. Of 120 reports, 15 fell outside tolerance. These repeated observations cannot establish reliability on new specimens.

</details>

## Try a decision

Read the [worked example](notebooks/Start_here.ipynb) without setup, or replay it on CPU from the repository root with Python 3.11 or newer.

```bash
python -m pip install -r requirements.txt
python src/scale_sentinel_live.py --case AsCast_Detail_Nital --out work/one
```

Open `work/one/report.json` to compare the first estimate (**58.86%**), the second (**59.12%**) and the reference (**62.05%**).

Replace `--out work/one` with `--budget-us 0.3 --blind` to see why the rule withholds the result on a one-scan budget.

## Repository Map

```text
├── reports/                      <- Two-page brief and both supplementary PDFs.
├── video/                        <- Presentation, cover, captions and transcript.
├── notebooks/
│   ├── Start_here.ipynb          <- Follow one scan through to the decision.
│   ├── Challenge_3_19.ipynb      <- Compare training sets and acquisition rules.
│   └── Scale_decision.ipynb      <- Test resolution, uncertainty and scan cost.
├── explore/                      <- Interactive examples that run offline.
├── docs/guide.md                 <- Setup, scoring and reproduction instructions.
├── figures/                      <- Teaser, notebook illustrations and a plotting script.
│
├── configs/                      <- Training settings and image inventory.
├── src/
│   ├── fit.py                    <- Train the segmentation models.
│   ├── scale_fit.py              <- Train at different image resolutions.
│   ├── scale_inner.py            <- Train the 512-pixel models for calibration.
│   ├── scale_calibration.py      <- Fit thresholds on the training specimens.
│   ├── stop.py                   <- Report, request a second scan or withhold.
│   ├── scale_sentinel_live.py    <- Replay a decision one scan at a time.
│   └── scale_reproduce.py        <- Rebuild the challenge scorecard.
├── study/
│   ├── data/                     <- Starter images, masks and specimen splits.
│   ├── follow-up/                <- Calibration, field decisions and scores.
│   └── tutorial/                 <- Images and masks for the worked examples.
├── runs/                         <- Saved predictions and training records.
├── tests/                        <- Checks for data leakage, scan costs and scores.
├── vendor/                       <- Challenge starter and model implementations.
└── requirements*.txt             <- Dependencies for replay, notebooks and training.
```

---

We used the [challenge starter](https://github.com/DL4EM/michack3-reliable-sem) and the [HCCI dataset by Bachmann et al.](https://doi.org/10.5281/zenodo.21931379) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We selected and cropped the images, converted the carbide labels to binary masks and made thumbnails and overlays for display.
