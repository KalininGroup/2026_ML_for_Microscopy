# Same Sites

**A smoothed STEM image can pass the detection test and still lose atomic spacings. Part of that loss comes from where a fixed peak cutoff lands after filtering. On repeated scans of SrTiO₃, an ensemble of denoising networks with a vote between its members measured 97.3% of the lattice spacings against 90.6% for the starter's smoothing.**

Rohitdutt Pujari · FAU Erlangen · Microscopy Hackathon 3, [challenge 1.18](https://github.com/DL4EM/michack3-trustworthy-atoms)

**Start here:** [project page](https://rdpujari.github.io/same-sites/) · [video, 2:22](https://www.youtube.com/watch?v=hXs27FC51DI) ([file](docs/Same-Sites.mp4), [captions](docs/Same-Sites.srt)) · [results notebook](Results.ipynb) ([open in Colab](https://colab.research.google.com/github/rdpujari/same-sites/blob/main/Results.ipynb)) · [report (PDF)](docs/Summary.pdf) · [findings in full](docs/Findings.md)

![Three panels. A: frame 4 raw and after the starter's smoothing, with the seven lost spacings in orange and the six that return when filtering first circled. B: measurable reference spacings against the peak cutoff for raw and smoothed images over ten frames. C: recovered against imposed displacement in simulated SrTiO3 at 3.1 nm.](docs/hero.png)

## The finding

On ten experimental images every smoothed frame passed the F1 test. Smoothing also moved the spacings closer to the fitted references: the mean absolute difference fell from 0.374 to 0.222 px on the 450 pairs measurable both ways. Yet 32 of the 482 spacings measurable on the raw images lost an endpoint. Agreement and coverage have to be read together.

Part of the loss is a cutoff effect. The starter scales the raw image and then filters it, so its 0.25 cutoff stays on the unfiltered scale. Filtering first gives the starter's detections at another cutoff that can be computed from the image alone: about 0.22 on the ten frames and 0.28 to 0.30 on three other experimental data sets. On the ten frames 19 of the 32 lost spacings return when the image is filtered first. On the Wei images none do, so filtering first is not a general remedy.

## The method

Five small networks are trained on synthetic images to return a clean column map. The starter's own finder runs on the mean of their maps, and a detection is kept only if every network shows a peak there. Agreement between the networks is the uncertainty estimate.

![One test frame under raw detection, the starter's smoothing and the ensemble. Error of measured spacings for the three. Error against coverage for three reliability scores.](studies/ensemble-118/figure.png)

The test was registered before any held-out frame was scored. On 85 single frames of SrTiO₃, scored against the mean of 20 other frames of the same field, the ensemble measured 97.3% of the lattice spacings against 90.6% for the starter's smoothing. Spacing error fell from 0.75 to 0.53 px and spurious detections from 947 to 391. A second registered rule was met as well: a reliability score built from the spread of a spacing across filter widths ranks spacings 6.9% better than the earlier evidence score, with nothing trained.

Run afterwards on the ten experimental frames, the ensemble measured 508 of 514 reference spacings against 455, with 30 extra detections against 51. Those references are fitted, and the networks were trained on synthetic images from the same record, so this is agreement and not an independent test of accuracy. On the Wei images the ensemble measured fewer spacings than the starter, so it is not a general remedy either. Most of that loss is in the 61 images whose column spacing is wider than the 8 to 14 px of the training images: 33.8% against 57.6% there, and 82.8% against 85.9% inside that range. Spacing is not the whole explanation, since the repeated-scan frames are at about 18 px, and resampling with a label-free estimate of the spacing did not repair it ([details](studies/ensemble-118/README.md)). Retrained on the same scenes resampled to a wider range of spacings, under a protocol hashed first, the ensemble measured 67.3% of the Wei spacings against 49.8% before, which met its rule. These images had been used to find the loss, so they were not an untouched test set. Against the starter's 64.5% the gain of 2.7 points has an interval that includes zero (−5.6 to 10.6), so that rule was missed, with 2,482 extra detections against 38,627 ([wide-118](studies/wide-118/README.md)).

The retrained ensemble was then tested once on the held-out repeated scans under the original three criteria, the seventh use of those blocks. It measured 99.6% of the 46,550 lattice spacings against 90.6% for the starter (9.0 points, 8.2 to 10.0) and 97.3% for the first ensemble, with 12 spurious detections against 947 and 391, and all three criteria were met in each of 17 blocks. It is not better everywhere. On 4,848 procedural scenes, where columns are 8 to 14 px apart, it measured 85.0% of spacings against 94.9% for the first ensemble and 87.4% for the starter (run afterwards, no rule). The repository keeps both sets of weights: the first for closely spaced columns, the retrained one (`--wide`) for wider spacing.

```sh
python studies/ensemble-118/detect.py image.npy columns.csv   # needs PyTorch, GPU optional; add --wide for the retrained weights
```

## Results

| Finding | Evidence | Study |
|---|---|---|
| Smoothing loses measurements that the detection score hides | 32 of 482 spacings lost on ten frames that all pass F1 | [evidence-118](studies/evidence-118/README.md), [benchmark](docs/Benchmark.md) |
| A denoising ensemble with a member vote measures more spacings than the starter's smoothing, with lower error and fewer spurious detections | On 85 held-out repeated-scan frames: 97.3% against 90.6% of 46,550 lattice spacings (6.7 points, 95% interval 5.7 to 7.8), error 0.53 against 0.75 px, spurious 391 against 947, by a criterion set in advance. Without the vote one network has 1,075 spurious detections | [ensemble-118](studies/ensemble-118/README.md) |
| A training-free score ranks the remaining spacings better | Filter-bank spread plus the evidence score: 6.9% lower error across rejection levels than the evidence score alone (registered bar 5%). The gain is in ordering real spacings by error. It does not flag false ones better. On the 306 interior spacings of the ten experimental frames it is 9.9% better than the starter's confidence (registered rule met, agreement with fitted references) | [ensemble-118](studies/ensemble-118/README.md), [score-118](studies/score-118/README.md) |
| Filtering first is the starter at another cutoff, which the image alone gives | Identical detections in 10 of 10 frames, 94 of 94 Wei images, 525 of 525 repeated-scan frames and 4,832 of 4,842 synthetic images | [rule-118](studies/rule-118/README.md), [equivalence-118](studies/equivalence-118/README.md) |
| Run at the smaller of 0.25 and that cutoff, the starter measures more spacings than as shipped | On 10,000 synthetic images not scored before: 87.5% against 86.2% of reference spacings (1.27 points, 95% interval 1.22 to 1.32), by a criterion set in advance. Extra detections rose from 3,415 to 6,416. The rule is filtering first in 9,961 of those images | [method-118](studies/method-118/README.md) |
| A Ti-only displacement is under-read in simulation. A whole-column one reads true | 0.78 at 3.1 nm and 0.61 to 0.71 beyond. The whole column reads within 1.3% | [physics-118](studies/physics-118/README.md), [convergence-118](studies/convergence-118/README.md) |
| Spurious spacings can be flagged without labels | On repeated scans, 98.4% of real spacings kept and 97.0% of spurious ones cleared at the starter's cutoff | [repeat-118](studies/repeat-118/README.md) |
| The cutoff effect can be audited on any image | An app shows the equivalent cutoff, the state of each spacing and the cutoff sweep | [app-118](studies/app-118/README.md) |

Some registered rules were missed. Among the studies above, median and Wiener filters did not beat Gaussian smoothing ([denoisers-118](studies/denoisers-118/README.md)). At a raised cutoff the evidence score cleared 64.0% of spurious spacings against a bar of 80%; the newer combined score cleared 48.5%, and a rule that also reads the networks 72.2% ([score-118](studies/score-118/README.md)). A different kind of rule then met that bar, which the three had missed at their registered thresholds: a lost spacing is kept when the retrained ensemble has a detection within 2.25 px of both of its raw peaks. On the same sealed blocks it cleared 96.5% of the 1,229 spurious losses (94.9 to 97.9) and kept 96.8% of the 5,908 real ones, 2.2 points fewer than the evidence score. Given the same retention afterwards, the best of the three rules cleared 81.9%. It is a detector used as a judge and not a score, its radius was chosen on two development blocks, at 2.0 px it would have missed, and this was the eighth use of those blocks ([judge-118](studies/judge-118/README.md)). The phonon convergence rule was missed narrowly. These and six more questions are in [Findings in full](docs/Findings.md) and the [study index](studies/README.md).

In multislice simulation of SrTiO₃ with thermal motion, a Ti-only shift of 10 pm reads 0.78 of its size at 3.1 nm, because oxygen shares the projected column. Ti and O moved together read back within 1.3%. This comes before any enhancement and applies to every detector here.

The equivalent cutoff needs only the image:

```python
import numpy as np
from scipy.ndimage import gaussian_filter

lo, hi = np.percentile(img, [1, 99])
lo2, hi2 = np.percentile(gaussian_filter(img, 1.0), [1, 99])
t_eq = (lo2 + 0.25 * (hi2 - lo2) - lo) / (hi - lo)   # the starter cutoff that matches filtering first
cutoff = min(0.25, t_eq)                             # the rule tested in studies/method-118
```

## Run it

[Results.ipynb](Results.ipynb) follows the challenge brief point by point: which methods preserve detection and position accuracy, where they fail, and whether confidence identifies the failures. It reads saved result files and checks each headline number in seconds, locally or in [Google Colab](https://colab.research.google.com/github/rdpujari/same-sites/blob/main/Results.ipynb).

For a quick offline check of the 494 archived file hashes, standard library only (about 15 seconds):

```sh
python -I -B check.py
```

With the pinned packages installed, `python verify.py --quick` runs the hash check and the app self-test in under half a minute. `python verify.py` runs all sixteen offline checks behind the numbers above in about eleven minutes, with no network, GPU or abTEM. Several compare rebuilt tables byte for byte and can fail with other NumPy or SciPy versions than the pinned ones (Python 3.14).

```sh
pip install -r requirements.txt
python verify.py --quick
python verify.py
```

The audit app loads the ten experimental frames or an uploaded image and shows the equivalent cutoff, the state of each spacing and the cutoff sweep. With PyTorch installed, a further tab runs the ensemble detector on the same image.

![The cutoff audit app on frame 4 of 10 at cutoff 0.20: 0.178 on the filtered scale, 50 of 52 raw spacings kept (+7 against cutoff 0.25), none cutoff-dependent, comparing the raw image (74 sites), the starter default at 0.25 (68 sites, seven blue cutoff-sensitive spacings) and the chosen cutoff at 0.20 (73 sites).](docs/app.jpg)

```sh
pip install -r studies/app-118/requirements.txt
streamlit run studies/app-118/app.py
```

[All checks](docs/Verify.md) · [Repeat inference and scoring](docs/Reproduce.md) · [App guide](studies/app-118/README.md)

## Limits

- Experimental results are agreement with fitted references. Only the synthetic images and the simulations have known positions.
- Ten experimental frames carry the first finding. The cutoff finding was checked on three more experimental data sets.
- The ensemble was registered on two repeated-scan series of bulk SrTiO₃. Its results on the ten frames and on unseen synthetic scenes were run afterwards, without a rule. It is trained on synthetic particle images, and on the Wei images it measures 49.8% of reference spacings against 64.5% for the starter. A version retrained over a wider range of column spacings measures 67.3% there and 99.6% on the held-out repeated scans, and loses coverage on closely spaced procedural scenes (85.0% against 94.9%). Neither set of weights is best everywhere, and no rule for choosing between them has been tested.
- The displacement result is simulation only, for one material, one zone axis and one set of optics.
- The contribution is a diagnosis, an audit tool, a cutoff rule and a detector. The rule beat the starter as shipped by 1.27 points on procedural images, with more extra detections. On the Wei images and both repeated-scan series it leaves the starter unchanged, so it is not a general remedy.
- A protocol lock is my own record of the order of work. It cannot be checked independently.

## Literature search

Three studies here trace to Valency MCP searches. A citation search returned Li et al., which led to the count-difference control in the benchmark. A search on repeated acquisitions returned Zhang et al., whose 500-frame SrTiO₃ series became the acquisition check. A search on statistical column detection returned Fatermans, Van Aert and den Dekker, whose comparison of models with different numbers of columns led to the evidence score in repeat-118. The calls and ranks are in [the search page](docs/Valency.md) and the [search record](docs/valency-searches.json).

## What is in the repository

| Path | Contents |
|---|---|
| [`Results.ipynb`](Results.ipynb) | The executed results notebook |
| [`studies/`](studies/README.md) | One folder per study, with an index of questions and outcomes |
| [`docs/`](docs/Findings.md) | The report, findings in full, the archived benchmark and reproduction notes |
| `verify.py`, `check.py`, `requirements.txt` | The offline checks and their pinned packages |
| [`NOTICE.md`](NOTICE.md), [`RELEASE.md`](RELEASE.md) | Third-party licences, and what changed for this release |

The baseline evaluation in `studies/benchmark/` began before the hackathon launch and is archived as written; the later studies followed the launch. It is summarised on [the benchmark page](docs/Benchmark.md), and the video and PDF in that folder carry earlier numbers than this page; the current video is [`docs/Same-Sites.mp4`](docs/Same-Sites.mp4). Frames are numbered from 1 here. The archived benchmark counts from 0.

## Licence, data and contributions

Original code is under the [MIT licence](LICENSE). Third-party code, data and images keep their own licences, listed in [NOTICE.md](NOTICE.md). To cite this work, use [CITATION.cff](CITATION.cff).

The [starter](studies/benchmark/evidence/atoms/upstream/LICENSE) supplies the baseline and scoring rules. The figures adapt [ParticleLocSeg](https://doi.org/10.5281/zenodo.10887716) images through rescaling, smoothing and overlays under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The first SrTiO₃ stack is from [Vasudevan and Duscher](https://zenodo.org/records/8190744) and the Sm-BFO images are from [Ghosh et al.](https://doi.org/10.5281/zenodo.4555979), both under CC BY 4.0. The 500-frame series and the repeated-scan series are from [Zhang et al.](https://doi.org/10.18126/1H93-N56I). The 94 fields in the pair, neighbour and identity studies are from [Wei et al.](https://doi.org/10.18126/E73H-3W6N). See [data, model and licence notes](studies/identity/Data.md) and [the pretrained detector study](studies/benchmark/study/README.md).

This is a solo entry. The challenge lead confirmed the direction was in scope and asked for the evidence figures and for the wording "agreement with fitted references". The work and its errors are mine.
