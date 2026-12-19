# Finding vacancies in WSe₂ from sparse STEM scans, without reconstructing the image

**Microscopy Hackathon 3, Challenge 1.25** (Reconstruction-free defect detection from sparse STEM measurements) · Sakibul Islam Sazzad

![Detection from 20 % of the pixels on a held-out frame](figures/f3_example_frame60.png)

## Result in one paragraph

On **72 held-out HAADF frames (10,739 labelled defects)**, measuring a random **20 %** of pixels, a per-site classifier working **directly on the measured pixels** finds vacancies with **precision 0.80, recall 0.77, F1 0.785 (95 % CI 0.780–0.791)** and **11 pm** mean localisation error. Reconstructing the image first and then running the *same* classifier gives F1 0.777; the direct route is slightly better (ΔF1 +0.008, CI +0.004 to +0.011) and skips the 0.5–1.6 s/frame reconstruction. Reconstruction only pays off at the extreme low end (1.6 % of pixels: F1 0.148 vs 0.108). **Where** the pixels are matters more than the algorithm: a row-skip raster scan with the same 20 % budget reaches only F1 0.49. Physically, the labelled defects are **selenium vacancies**: blue-labelled sites sit on Se₂ columns at **0.50×** intact intensity (one of two Se atoms missing; n = 14,675), green-labelled at **≈0×** (both missing).

**Video (1:38):** [video/mic3_wse2_sparse_defects_video.mp4](video/mic3_wse2_sparse_defects_video.mp4) · narration in [video/narration_script.md](video/narration_script.md)

## Results (held-out frames 36–107)

| Measured pixels | Method | Precision | Recall | F1 [95 % CI] | Error (pm) | s/frame |
|---|---|---:|---:|---:|---:|---:|
| 20.3 % random | **Direct, learned** | **0.802** | **0.769** | **0.785** [0.780, 0.791] | 11 | 2.8 |
| 20.3 % random | Reconstruct, learned | 0.803 | 0.753 | 0.777 [0.772, 0.783] | 11 | 3.3 |
| 20.3 % random | Direct, threshold rule (earlier version) | 0.714 | 0.628 | 0.668 [0.661, 0.675] | 11 | 2.8 |
| 20.3 % random | Reconstruct, threshold rule | 0.756 | 0.621 | 0.682 [0.675, 0.690] | 11 | 3.3 |
| 9.4 % random | Direct, learned | 0.546 | 0.529 | 0.537 [0.529, 0.546] | 12 | 2.8 |
| 9.4 % random | Reconstruct, learned | 0.557 | 0.507 | 0.531 [0.523, 0.540] | 12 | 3.8 |
| 4.7 % random | Direct, learned | 0.337 | 0.332 | 0.334 [0.326, 0.343] | 14 | 2.8 |
| 4.7 % random | Reconstruct, learned | 0.305 | 0.353 | 0.328 [0.320, 0.335] | 14 | 4.4 |
| 1.6 % random | Direct, learned | 0.081 | 0.160 | 0.108 [0.103, 0.112] | 18 | 2.8 |
| 1.6 % random | Reconstruct, learned | 0.131 | 0.170 | 0.148 [0.142, 0.154] | 18 | 4.3 |
| 20.0 % row-skip | Direct, learned | 0.515 | 0.463 | 0.488 [0.479, 0.497] | 53 | 2.8 |
| 20.0 % row-skip | Reconstruct, learned | 0.534 | 0.472 | 0.501 [0.492, 0.510] | 54 | 3.1 |

Full table (every mask × method, per-class recall, train-chosen thresholds): `work/results/summary_ci.json` after running, or the notebook output. Error bars are 2,000 bootstrap resamples over held-out frames.

![Precision, recall and F1 vs measured fraction](figures/f1_metrics_vs_budget.png)

## What the defects are

![Z-contrast identification](figures/f2_defect_identity.png)

* **Pixel size 20.5 pm**, from the first-order lattice reflections (d₁₀₀ = a√3/2, a = 3.282 Å). 5 px matching tolerance = 103 pm.
* Each labelled defect is assigned to its nearest lattice column; columns split into a bright (W) and a dim (Se₂) sublattice.
* **Blue labels:** 98 % on Se₂ columns, intensity **0.50 × intact Se₂** (IQR 0.44–0.56): a **single Se vacancy (V_Se)**. **Green labels:** intensity **≈ 0**: a **double Se vacancy (V_Se₂)**.
* Intact Se₂/W intensity is 0.74 in every frame, i.e. an effective Z-exponent of 1.28 rather than the textbook 1.7 (finite probe size and detector angle). The vacancy ratio (0.50) does not depend on this exponent.
* V_Se₂ is found almost perfectly (recall 0.99 at 20 %); the faint V_Se drives all the misses (recall 0.76).
* **Label noise check:** 19 % of held-out false alarms sit on Se₂ columns that are as dark as a vacancy in the full frame (< 0.75× intact), against 1.5 % of intact columns. Many "false alarms" are probably unlabelled vacancies, so the precision above is a lower bound.

![Failures](figures/f4_failures.png)

## Method

1. **Periodic background from measured pixels only.** The six strongest lattice frequencies are found in the FFT of the zero-filled measurement; local amplitudes (Gaussian window, 24 px) give an ideal-lattice background. This is a nuisance model, not a reconstruction of the defects.
2. **Candidate sites** are maxima of that background (the lattice columns); they cover 97 % of labelled defects at 20 % sampling.
3. **Direct features** at each site: measured deficit (background − measured value), averaged with Gaussian weights at 1, 1.5, 2, 3 px and divided by its noise, plus local support and background contrast. Only measured pixels enter.
4. **Reconstruction comparator:** harmonic completion of the residual around the same background (measured values restored each iteration), then the *same* features on the completed image.
5. **Classifier:** gradient-boosted trees (scikit-learn), one per sampling mask and pipeline, trained on frames 1–35. Thresholds maximise F1 on out-of-fold training predictions (5-fold by frame) and are frozen before the test frames are scored. NMS 8 px; one-to-one Hungarian matching within 5 px.
6. **Fairness:** both pipelines see identical measured pixels, candidates, classifier settings and threshold rule. The threshold-rule rows reproduce the earlier version of this project.

## Reproduce

```bash
pip install -r requirements.txt
python run_all.py          # fetch data (pinned revision), masks, features, training, physics, figures (~1 h, 2 cores)
jupyter notebook wse2_sparse_defects.ipynb
```

Steps live in `pipeline/` as flat scripts: `s00_fetch_data` → `s01_masks` → `s02_features` → `s03_train_eval` → `s04_physics` → `s05_stats_figures`.

## Limits

* Labels come from the dataset authors and are incomplete (see above). No official sampling masks or acquisition grouping were published, so the split is by frame number. Neighbouring frames may come from the same session.
* Sparse sampling is simulated by masking full frames; real sparse scans add beam-settling and drift effects.
* Runtimes are single-run medians on a 2-core CPU, using dense arrays.
* **Work before the hackathon:** data inspection and an initial threshold detector began on Dec 14, 2026 (see `legacy/`). The held-out study, learned classifier, row-skip masks and physics analysis were done during the hackathon (Dec 15–17).
* `legacy/` keeps the earlier precision-focused study (threshold rule, frames 1–35) for traceability.

## Data and credits

EMSeek WSe₂ subset: Chen, Yuan & You, *Science Advances* 12, eaed0583 (2026); data [Zenodo 10.5281/zenodo.18340509](https://doi.org/10.5281/zenodo.18340509) (CC BY 4.0) and [Hugging Face gary23ai/EMSeek](https://huggingface.co/datasets/gary23ai/EMSeek) (rev `8f4a987`). Figures show crops of these frames with attribution. See [SOURCES.md](SOURCES.md). Code: MIT.
