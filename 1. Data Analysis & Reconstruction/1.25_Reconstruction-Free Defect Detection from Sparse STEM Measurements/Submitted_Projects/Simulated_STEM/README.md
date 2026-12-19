# When can we skip reconstruction in sparse STEM?

[Watch on YouTube · 2:58](https://youtu.be/cys2e4vzr1Y) · [Run](#run) · [How it works](#how-it-works) · [Evidence](#evidence) · [Analysis](ANALYSIS.md) · [Two-page paper](docs/Sparse-STEM-paper.pdf) · [Optional supplement](docs/Sparse-STEM-supplement.pdf)

Our direct convolutional neural network (CNN) ranked possible defects from sparse measurements. We compared it with two reconstruction pipelines using the same 20% of pixels in 21 previously studied simulated WSe₂ fields. **Direct detection used 26.8% less CPU processing time** than filling gaps from nearby measurements first (52.34 versus 71.48 ms per field), with similar pooled F1 scores.

![At 20% sampling, direct detection took 52.34 ms per field, local filling took 71.48 ms and Fourier filling took 107.28 ms. Fourier gave the smallest position error among its own matches.](docs/hero.png)

**Noise changed the decision.** Direct detection reached 91.3% precision and 82.4% recall across native and noisy views. On noisy views alone it reached 89.7% and 80.7%, missing our 90% precision target. Scan time and dose savings remain untested.

**Try it offline.** Download the repository and open [study/RESULTS.html](study/RESULTS.html) in your browser. Change the sampling fraction and noise level, then compare detections, false calls and CPU time. [Film transcript and subtitles](docs/film/README.md)

## Run

Check the archived CNN results from the repository root. Only Python’s standard library is needed.

```sh
python3 -IBS check_results.py
```

Expect **19.14 ms saved per field** and `PASS`. The [checker](check_results.py) verifies [file digests](study/science/data/receipts.csv), [30 sampling rows](study/science/data/cnn/emseek.csv), timings and counts. The [notebook](study/Study.ipynb) opens with this comparison.

The [CNN methods](study/CNN-METHOD.md) give the data revision, access route, splits and scoring. The archive excludes EMSeek images and labels, fitted weights, original CNN code and the Fourier training procedure. The [physical demo](#run-the-physical-reader) generates separate predictions.

## How it works

In scanning transmission electron microscopy (STEM), a faint signal can suggest a defect. A skipped pixel carries no measurement. After centering, a measured mean and a gap both look like zero. The mask distinguishes an **observed mean** `(0, 1)` from a **gap** `(0, 0)`.

![A sparse mask and the measured intensities feed three separately fitted detectors. One reads the samples directly, one fills from neighbors, and one uses the repeating lattice. All rank candidate sites.](docs/pipelines.png)

One CNN reads the samples directly. The other two first fill gaps from neighbors or the repeating lattice. All three keep the mask and share an architecture. Each uses separately fitted weights and returns up to 150 coordinates per view. A **hit** requires a one-to-one match with an annotation within three native pixels.

## Evidence

At [20% sampling](paper/comparison.csv), each 1,024 × 1,024 field supplied 209,715 measurements. The same 3,133 annotated sites appear in the native and added-noise views, giving 6,266 appearances.

| Pipeline | Hits | False calls | Misses | F1 | Matched error | CPU time |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 5,166 | 491 | 1,100 | 0.8666 | 0.581 px | **52.34 ms** |
| Local fill | 5,149 | 516 | 1,117 | 0.8631 | 0.577 px | 71.48 ms |
| Fourier fill | 5,106 | 506 | 1,160 | 0.8597 | **0.526 px** | 107.28 ms |

- **For a shortlist**, direct detection made 17 more matches and 25 fewer false calls than local filling. The [F1 difference](study/science/data/cnn/effects.csv) from unrounded scores was +0.34 percentage points. The 95% interval from resampling whole fields (−0.04 to +0.73) includes zero and fits our ±1-point tolerance.
- **For coordinates**, Fourier filling gave the smallest mean error on its own matches at 2.05 times the direct processing time. [Warm medians](study/science/data/cnn/timing.csv) on one CPU thread include normalization, filling, inference and selection. They exclude mask creation, acquisition, transfer and review.
- **For a new setup**, test known defects and intact fields first. In a [different noisy simulation](study/science/data/transfer/summary.csv), the original direct cutoff found 2,570 of 11,920 targets and flagged **50 of 80 intact fields**. Camera, geometry and labels changed together.

Across [five tested fractions](study/CNN-METHOD.md#all-five-tested-settings), 20% was the first where both direct and local detection reached **90% precision and 75% recall** pooled. Neither passed both targets on noisy views alone. Masks and cutoffs varied, so the minimum remains unknown.

![Noise moved direct detection below at least one target at every fraction. At 20% sampling, noisy recall was 80.7% and precision was 89.7%.](docs/decision.png)

[Sampling curves](study/science/figures/sampling.png) · [Offline viewer](study/RESULTS.html) · [Separate test with candidate sites supplied](follow-up/README.md)

[Inspect a hit and a false call](ANALYSIS.md#inspect-one-hit-and-one-false-call)

## Run the physical reader

At 20% sampling on the [21 EMSeek fields](study/science/EMSEEK.md), the direct lattice reader recovered only 28.6% of targets and periodic completion recovered 19.1%. An empty list cannot rule out defects.

<details>
<summary>Generate and verify predictions on one synthetic drawing</summary>

Use the [Python 3.12 setup](study/START-HERE.md) with [pinned packages](study/requirements.txt). Start at the repository root with an unused output filename.

```sh
python3.12 -IB study/run.py packet --field-id 1 --fraction 20 --arm both \
  --input study/example/packet.csv --out my-sites.json
python3.12 -IBS study/example/verify.py my-sites.json
```

Both readers found all 97 planted sites in this [example](study/example/README.md). Direct detection added two false calls and completion added one. [Use your own samples](study/INPUTS.md) · [Verification](study/VERIFICATION.md)

</details>

[Rebuild the figures](docs/FIGURES.md) · [Data and analysis](ANALYSIS.md)

## Credits and sources

Jie Fan and Hairong Qi proposed [Challenge 1.25](study/CHALLENGE.md) for [Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/). Chen, Yuan and You supplied [EMSeek](https://doi.org/10.1126/sciadv.aed0583) images and annotations. The simulations trace to [Khan et al.](https://doi.org/10.1038/s41524-023-01042-3) and [Lee et al.](https://doi.org/10.5281/zenodo.7696721).

**Author’s acknowledgment**

William Suan led planning and developed the theory starting Tuesday, December 15. Claude Opus 5.5 and Fable 5.2 wrote all project code, performed calculations and ran experiments as directed. Claude also contributed substantially to video production, repository preparation, and writing.

[Contributions](CONTRIBUTIONS.md) · [Sources, transformations and licenses](study/ATTRIBUTION.md) · [Prior work](study/PRIOR-WORK.md) · [Paper source](paper/README.md)
