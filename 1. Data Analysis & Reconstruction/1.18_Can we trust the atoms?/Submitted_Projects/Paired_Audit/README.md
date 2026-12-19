# Can we trust the atoms?

**A paired audit of atomic-column measurements in STEM**  
[Francisco Angulo de Lafuente](https://orcid.org/0009-0001-1634-7063) · Agnuxo1Lab · [ML for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/) · [Challenge 1.18](https://github.com/DL4EM/michack3-trustworthy-atoms) · December 2026

**[Open the interactive viewer](https://agnuxo.github.io/Trustworthy-Atoms/)** · [Two-page report](https://agnuxo.github.io/Trustworthy-Atoms/summary.pdf) · [Watch in English](https://youtu.be/J8UPOrzKdXU) · [Ver en español](https://youtu.be/egNMDTie2NU) · [Reproduce](docs/reproduction.md)

[Offline viewer](review.html) · [PDF](docs/summary.pdf) · [Films and captions](docs/pitch.md) · [23 prediction CSVs](https://drive.google.com/file/d/1m10GRb8Lyt9I8eBCvJZ791wSiJrx86mB/view?usp=drivesdk) · [Data and licenses](NOTICE.txt)

**Which images would you keep if you could study only half?** With the detector fixed, both patch models selected **2,294** images meeting the F1 ≥ 0.80 threshold, against **1,819** for detector confidence. That is **475 more** at the same budget of 2,298 images, drawn from 4,596 held-out simulated views.

At the level of individual detections, **PixelFlow flagged 265 more unmatched peaks** than plain patches in the same simulations with a 10% review budget. In a separate experiment on 94 real images, Gaussian smoothing reduced mean position error by a third at the 25,683 reference sites matched in both conditions.

[**Follow a column through the film**](https://youtu.be/J8UPOrzKdXU) or [**try the viewer**](https://agnuxo.github.io/Trustworthy-Atoms/). Select an experimental field and toggle the Gaussian filter. Then change the share of images to keep and compare the rankings. An independent CPU replay reproduced **all 23 prediction files byte for byte**.

## What the viewer reveals

![Synthetic scene 170, view 00. The detector finds 31 columns and misses 28. Every prediction matches a reference but the image fails.](docs/figures/header.gif)

**Every prediction in this image matched. The detector missed nearly half the annotated columns.** A ranking based on the detected peaks gave the field a score of 0.9989 and placed it 118th out of 4,596. Its detection F1 was only 0.689. On a real specimen, a gap in a map like this would be a reason to check the original image before inferring a defect.

We investigated two questions. Does smoothing improve measurements on the *same* reference columns? Can a reviewer use a fixed inspection budget to find failures? The answers depend on which measurements are counted, which fields enter the batch and whether the detector produced a peak at all.

## Inspect the evidence

1. [Open the viewer](https://agnuxo.github.io/Trustworthy-Atoms/) or download [review.html](review.html) for offline use. On scene 170, switch **Missed** off and on. Hide **Reference** and **Missed**, then try **3×3 only** to show which smaller maxima the 9 × 9 window suppressed, without reading any annotation. Compare a noisy view. These sites are diagnostic overlays and never enter a score. Change the ranking rule or the fraction of images retained. The counts cover the full evaluation cohort, including failed fields.
2. Select **ParticleLocSeg · 10 experimental**, image 00000. Zoom in on reference 0 and toggle **Gaussian**. Then switch to **Wei** and inspect a different physical pixel size. The raw ranking table stays fixed while the example changes.
3. Below the table, try **Inspect a lower F1**. The first qualifying field illustrates how a better position estimate on shared references can coexist with worse detection. The page separates selected examples from whole-cohort statistics.

For a new 2D numerical field, [`tools.measure`](tools/measure.py) writes coordinates, scores and raw-to-smoothed displacements without accessing reference labels. The example below runs with the included data. No online model, GPU, API key or notebook service is needed.

```bash
python -m pip install -r requirements.txt
python -m tools.measure
python -m tools.demo
python -m tools.audit --export
```

Run `python -X utf8 -m tools.predictions` to write the 23 prediction tables in the official CSV format to one ZIP. This reconstructs the five raw rankings for each cohort and the three separate smoothing comparisons. We repeated all four raw evaluations in a separate environment. [All 23 CSVs](extra/verification/release_replay.json), including the three smoothing comparisons, matched byte for byte. A [verifier](tools/verify_lock.py) checks the source snapshots offline with Git.

Use a clean Python 3.13 environment. For a full refit, run `python -m tools.workflow --with-wei`. The [reproduction guide](docs/reproduction.md) gives offline options, runtimes, the CSV contract and an independent arithmetic check.

## 1. The columns that survive smoothing

![An experimental peak in a 56 by 56 pixel crop falls below the fixed detector threshold after Gaussian smoothing.](docs/figures/smoothing.gif)

We used the [unmodified DL4EM detector and scorer](vendor/starter/docs/evaluation.md) with a 2 px one-to-one matching radius, a 4 px minimum distance and a 0.25 threshold. The only change in this comparison was a Gaussian filter with σ = 1 px.

On the ten previously inspected experimental images, the detectors matched **649 of 702** approximate references in common. Smoothing moved 494 of those estimates closer and 155 farther from their labels. The raw detector alone matched 28 others. Smoothing alone matched two. Neither matched 23.

The all-match mean fell from 0.41029 to 0.26093 px. Even on the same IDs it fell from 0.40276 to 0.25796 px. Meanwhile, recall fell from 96.4% to 92.7%. The [reference table](results/pairs/references.csv) records the distance and displacement of each assignment. In 27 of 28 raw-only cases, the highest normalized sample within 2 px fell below threshold after smoothing. A physical vacancy cannot be inferred from that observation alone.

### The direction of the effect changed with the data

|Full coverage|Fields|Pooled F1, raw → smoothed|Mean error on shared IDs, px|Fields with lower F1 among those with lower shared error|
|---|---:|---:|---:|---:|
|[Inspected experimental](extra/experimental/enhancement/summary.json)|10|0.9436 → 0.9274|0.403 → 0.258|9 / 10|
|[Held-out synthetic](extra/test/enhancement/summary.json)|4,596|0.8280 → 0.9550|0.725 → 0.442|846 / 4,422|
|[Wei experimental](extra/wei/enhancement/summary.json)|94|0.2862 → 0.5828|0.977 → 0.654|7 / 89|

On the synthetic fields, smoothing removed many extra peaks. Unmatched predictions fell from 86,737 to 2,861, while missed references increased from 21,284 to 21,594. In Wei, both types of error fell in aggregate, yet 53 of the 94 smoothed fields still had F1 below 0.8. The broader smoothing analysis is a [separate, post-primary comparison](supplement/contrast.md). No data from it entered the ranking models or adoption decision.

![Paired F1 changes across the twelve noise indices. At index 01, smoothing costs recall. At index 11 the number of extra peaks falls from 34,377 to 1,513.](docs/figures/noise.gif)

The [breakdown by noise index](extra/test/enhancement/by_stratum.json) explains why one pooled number can be misleading. At index 01 smoothing removes 62 extra predictions but adds 554 misses. At index 11 both counts improve. Each comparison uses the same 383 scenes. The index is a setting in a procedural benchmark. It has no direct conversion to physical dose.

## 2. Which fields get through a review filter?

![Counts of failed synthetic views retained by five ranking rules at the four official coverage levels.](docs/figures/coverage.gif)

We locked the [protocol](docs/protocol.md) and [scene IDs](docs/groups.json) before fitting. The first 30 public ladder scenes were excluded. We fitted on **45 scenes**, ran a **42-scene pilot** and evaluated **383 reserved scenes**. All 12 views of a scene stayed together. The underlying data are procedural Gaussian lattices. They do not model an electron dose or replace a physical experiment.

All five rules rank the same raw coordinates. At full coverage the test set has 259,996 matched detections, 86,737 extras and 21,284 misses, giving pooled F1 0.8280 and mean matched error 0.7390 px. There are 1,261 failed fields out of 4,596. A failure is an individual image with F1 below 0.8.

### Locked test at 50% coverage · 2,298 views retained

|Rule|Failures kept ↓|Good fields set aside|Scenes represented|Pooled F1 ↑|Mean error, px ↓|Median CPU ms|
|---|---:|---:|---:|---:|---:|---:|
|Starter confidence|479|1,516|371|0.8477|0.6411|10.9|
|Stability, 8 perturbations|10|1,047|382|0.9700|0.5454|112.3|
|Fitted confidence|383|1,420|350|0.8345|0.6367|10.9|
|Plain patches|4|1,041|382|0.9757|0.5431|11.7|
|Patches + PixelFlow|4|1,041|383|0.9759|0.5423|62.6|

Each row measures a different retained subset. Time includes the detector and all required features, excluding disk I/O, labels and evaluation. The [full curves](results/test/selective.csv) include actual coverage after rounding. [Per-view records](results/test/images.csv) include every score and timing.

**The adoption rule keeps the starter as the default.** PixelFlow retained 475 fewer failures than starter confidence. The paired 95% percentile interval for PixelFlow minus starter was [−509, −434] failures across 4,000 scene resamples, conditional on the fitted model. The same four failures passed both patch models, giving a difference of 0 and an interval of [0, 0]. That interval describes these resamples. It cannot establish equivalence on new data. The [pilot](results/pilot/analysis.json) was also a tie, with zero failures for each patch model in 252 retained views. The [adoption rule](results/decision.json) required strict improvement over both controls on both sets. **Plain patches deserve the next prospective test.** They matched the primary outcome of PixelFlow at 11.7 ms per view, close to the starter’s 10.9 ms. Substituting this control as a winner after looking at the results would change the question.

**Why do 4 failures become 444?** The pooled ranking can set aside almost an entire difficult noise level. In a separate [sensitivity analysis](extra/test/diagnostics.json), retaining 192 of 383 views at *each* of the 12 indices gave 444 failures for PixelFlow, 443 for plain patches, 529 for stability and 707 for starter confidence. This changes the sampling policy and keeps 2,304 views instead of 2,298. A laboratory committed to examining every condition should look at that result before adopting a pooled ranking.

## 3. What did PixelFlow add?

![Active cells after one PixelFlow step, followed by two low-scoring patches that give a useful and a false alert.](docs/figures/patch.gif)

A weighted logistic classifier learns whether a raw detection matches a reference. The plain model uses two confidence values plus 25 measurements of intensity and threshold occupancy on five square rings. [PixelFlow](https://gitlab.com/lareliquia.angulo/pixelflow/-/tree/59b9b903f5df13ba21d2c5b44560da8f15b024b6) adds one local cellular update at each of three thresholds. The four inner rings contribute **12 extra measurements** of spatial arrangement. The outer ring is excluded after the update to prevent wrap-around from affecting the result. The image ranking uses the mean point score, which has no calibration as an image success probability.

### A separate point review budget

We held the original matching fixed and reviewed the lowest-scoring 34,673 of 346,733 detections, leaving 312,060. This supplementary question concerns **extra peaks**. No point queue can flag a reference for which there was no detection.

|Queue|Unmatched peaks flagged ↑|Flagged matches ↓|Unmatched peaks left ↓|
|---|---:|---:|---:|
|Starter confidence|22,570|12,103|64,167|
|Stability|27,212|7,461|59,525|
|Fitted confidence|24,092|10,581|62,645|
|Plain patches|33,655|1,018|53,082|
|Patches + PixelFlow|33,920|753|52,817|

Against plain patches, PixelFlow found **265 additional unmatched detections** for the same number of inspections. The gain in alert precision was 0.764 percentage points. The [supplementary scene bootstrap](extra/test/point_uncertainty.json) gave a 95% interval of 171 to 331 additional true alerts. This uncertainty analysis was added after the pilot, before reading the larger test outcome. It is exploratory, conditional on the fit and unadjusted for multiple comparisons.

**How close is that to the best possible queue?** Only 34,673 alerts fit the budget. Even if every alert found a false positive, the queue could contain at most 34,673 of 86,737 unmatched detections (39.97%). PixelFlow caught 33,920 (39.11%). That leaves 753 available slots occupied by matches, corresponding to 97.83% alert precision. None of the rankings can flag a reference for which no prediction was made.

The image-level tie also exposes a limitation of the detector. All four retained failures had *zero* extra peaks. They missed 108 references in total. The [screening audit](extra/test/screen_summary.csv) found no qualifying 9 × 9 grid maximum within 2 px of any of those 108 labels.

## 4. What transferred to experimental fields?

- **Ten inspected ParticleLocSeg fields.** All ten passed the 0.8 criterion with either detector. That provides no failed images for testing a failure filter. Among 73 point alerts, PixelFlow flagged only 13 unmatched detections and raised 60 false alerts. See [the full result](results/experimental/analysis.json).
- **Wei benchmark.** The raw detector passed on only 19 of 94 views. Any ranking keeping 47 must therefore admit at least 28 failures. Starter confidence, stability, patches and PixelFlow each reached that floor. Fitted confidence kept 42 failures. Pooled retained F1 was 0.7391 for the starter, 0.7432 for patches and 0.6787 for PixelFlow. At a fixed point budget of 14,725, PixelFlow caught 15 *fewer* unmatched detections than patches. See [image results](results/wei/analysis.json) and [point uncertainty](extra/wei/point_uncertainty.json).
- **Limits.** The reference coordinates are approximate. A disagreement can be an annotation gap. The same 2 px tolerance spans different physical distances in the [Wei calibration table](extra/wei/calibration.csv). The 64 distinct label sets can share specimen structure. We used the original raw arrays and followed the starter's ten exclusions. No experimental labels were used to fit, tune or rank.

### Practical takeaway

Review the original and smoothed fields side by side. A high score on detected peaks can coexist with a missing region. Check the discarded fields and the unmatched columns before interpreting a gap as a defect. The [measurement tool](docs/field-guide.md) reports changes between detector outputs on an unlabelled field. A human still needs to decide what those changes mean.

## Reproducibility, authorship and credit

- **Author.** [Francisco Angulo de Lafuente](https://orcid.org/0009-0001-1634-7063), Agnuxo1Lab, independent researcher. The analysis, patch integration, sensitivity tests and viewer were built during the hackathon. The [public study snapshot](docs/study.bundle) preserves the executable files from local lock `a84017a044e4102ea8fc28505a77a67c5a0a32cd`. One upstream contact field was removed. [Verify the source trees](docs/reproduction.md#verify-the-locked-study). The [methods and limitations](docs/methods.md) separate primary, secondary and post hoc results.
- **Previous work.** The [DL4EM starter](https://github.com/DL4EM/michack3-trustworthy-atoms/tree/cd3a2869c19a840492ccdd50ed6e9e414465baf3) supplies the detector, importer conventions and evaluator under MIT. PixelFlow is the author's pre-event general-purpose toolkit, frozen at `59b9b903f5df13ba21d2c5b44560da8f15b024b6` under Apache 2.0. [Upstream digests](vendor/sources.json) cover every bundled upstream file. The upstream citation file omits a contact line and its checksum was updated. No pretrained microscopy network or external training set was used.
- **Sources.** H. Eliasson, [Model Weights and Data](https://doi.org/10.5281/zenodo.10887716), 2024, and [Eliasson & Erni](https://doi.org/10.1038/s41524-024-01360-0), 2024. J. Wei, B. Blaiszik, D. Morgan & P. Voyles, [Benchmark Dataset for Locating Atoms in STEM images](https://doi.org/10.18126/E73H-3W6N), 2021, and [Wei et al.](https://doi.org/10.1093/micmic/ozac043), 2023. Data and adaptations are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The images were normalized, cropped or filtered for display and annotated with measurements.
- **AI assistance.** The author used OpenAI ChatGPT and Codex for development, analysis checks and presentation. Claude Opus 5.5 reviewed the study design, aggregate failure counts and an English draft. One request hit its output limit. Two subsequent reviews covered the paper and the documentary script. All suggestions were checked against the measurements. The videos use synthetic Kokoro narration and an original instrumental score. No generative model supplied a coordinate or a score. All science runs locally on CPU. See [NOTICE](NOTICE.txt) and [the media notes](docs/pitch.md).

All scores here are local measurements under the starter protocol. No jury decision or physical validation is implied.

<!-- author-background:start -->
## Author background

**Francisco Angulo de Lafuente**, independent AI researcher · [ORCID](https://orcid.org/0009-0001-1634-7063) · [arXiv](https://arxiv.org/a/angulodelafuente_f_1.html) · [Google Scholar](https://scholar.google.com/citations?user=6nOpJ9IAAAAJ) · [ResearchGate](https://www.researchgate.net/profile/Francisco-Angulo-Lafuente-3) · [Figshare](https://figshare.com/authors/Francisco_Angulo_de_Lafuente/22601234) · [Wikipedia](https://es.wikipedia.org/wiki/Francisco_Angulo_de_Lafuente)

Earlier research at ECOFA focused on biotechnology for clean energy and on second-generation biofuels obtained by microbiological processing of organic waste. Two Spanish patents document that work:

- **ES 2273594 B1**, *Process for obtaining fuels from organic waste*. Filed 5 September 2005, grant published 16 February 2008. [OEPM](https://www.oepm.es/pdf/ES/0000/000/02/27/35/ES-2273594_B1.pdf) · [Google Patents](https://patents.google.com/patent/ES2273594B1/en)
- **ES 2341194 B1**, *Method for obtaining paraffin by a biological process with microorganisms from organic matter, and its refining for use as fuel*. Filed 11 September 2007, grant published 26 April 2011. Also published as EP2196519 and WO2009034217. [OEPM](https://www.oepm.es/pdf/ES/0000/000/02/34/11/ES-2341194_B1.pdf) · [Google Patents](https://patents.google.com/patent/ES2341194B1/en)

These are historical publication and grant records under the inventor name Francisco Angulo Lafuente, and both have since lapsed. They are cited as evidence of a research trajectory and make no statement about current enforceability.
<!-- author-background:end -->
