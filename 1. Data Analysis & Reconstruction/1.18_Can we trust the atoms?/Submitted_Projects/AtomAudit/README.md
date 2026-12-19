# AtomAudit: sharper is not always truer. Auditing atomic-column loss in enhanced STEM

Submission for **Microscopy Hackathon 3, challenge 1.18 "Can we trust the atoms?"** It is built on the official starter, [DL4EM/michack3-trustworthy-atoms](https://github.com/DL4EM/michack3-trustworthy-atoms); the starter's own README is kept as `STARTER_README.md`.

**Team:** Atom Auditors · **Code:** https://github.com/Alif1831/AtomAudit · **Video:** [watch the 2-minute pitch](https://drive.google.com/file/d/1Csim6VhSPoYMeKUcV-MCggY-wkVsBUWo/view?usp=drive_link) · **Two-page summary:** `AtomAudit_project_summary.pdf`

![Enhancement erases columns; the audit flags them](outputs/report/figures/fig5_failure_overlay.png)

*Top: a real ParticleLocSeg image. Gaussian smoothing (middle) loses 8 columns on the nanoparticle; every one carries an AtomAudit review candidate (magenta ×). Bottom: a noisy synthetic scene, where smoothing helps and the remaining flags are mostly false alarms.*

* **Notebook (research workflow, executed):** `notebooks/02_trust_the_atoms.ipynb`
* **Single-image tool:** `python -m trustatoms.infer IMAGE` (see [Use it on an image](#use-it-on-an-image))

## Main conclusion

Under the conditions tested, **raw-evidence auditing finds enhancement-associated column omissions and improves selective image ranking. Domain and lattice-scale shift limit how far this transfers.** Agreement with approximate reference labels is not physical truth, and our scores are ranking signals, not calibrated atomic-position uncertainty.

### 1. Enhancement erases columns, and matched-only error can hide it

On the 10 ParticleLocSeg experimental images, the same fixed atom finder loses columns after smoothing. At a true nearest-neighbour spacing of 8–10 px (248 reference columns), recall is **0.968 raw, 0.895 with Gaussian σ=1 and 0.653 with σ=2**. Over the same images the matched-only position error *improves* (0.410 → 0.261 px for σ=1), a number that is potentially affected by selection bias: the columns that are hardest to locate are the ones removed, so matched-only error should never be read without recall. Pooled F1 falls from 0.944 to 0.927 (Δ −0.016, 95% CI −0.025 to −0.006). 94–100% of the experimental "extra" columns sit within 2 px of the frame, where the references leave out truncated columns; interior extras are 0–3 per method. On synthetic data, which are dominated by white noise, σ=1 instead raises F1 from 0.829 to 0.956.

### 2. The missed-column audit (central contribution)

Permissive raw-image candidates with no detection within 2 px are given a **review-candidate score** (a ranking of "possible missed column") by a model fitted on synthetic validation scenes only. We report two numbers, and they answer different questions:

* **Proximity precision**: of the flags, how many lie within 2 px of *some* reference column that the pipeline missed.
* **Distinct recovery**: flags are matched one-to-one to missed reference columns (2 px), so each missed column counts once, divided by all missed reference columns.

References are approximate, so these are **reference-supported missing columns, not verified physical atoms**. The audit only sees columns that the permissive raw read-out proposes, so it cannot recover every erased column.

| Test set | Pipeline | Flags | Near a missed column (proximity precision) | Distinct missed columns recovered | Candidate AUROC |
|---|---|---:|---:|---:|---:|
| ParticleLocSeg, 10 images | Gaussian σ=1 | 50 | 48 (96.0%) | 47 / 51 (92.2%) | 0.991 |
| ParticleLocSeg, 10 images | Gaussian σ=2 | 117 | 114 (97.4%) | 113 / 118 (95.8%) | 0.996 |
| Wei ≤ 14 px, 32 images / 24 groups* | Gaussian σ=1 | 331 | 301 (90.9%) | 299 / 2,092 (14.3%) | 0.846 |
| Wei ≤ 14 px* | Gaussian σ=2 | 395 | 388 (98.2%) | 384 / 2,776 (13.8%) | 0.939 |
| Wei, all 94 images / 64 groups | Gaussian σ=2 | 503 | 432 (85.9%) | 428 / 6,785 (6.3%) | 0.787 |
| Wei > 14 px, 62 images / 40 groups* | Gaussian σ=2 | 108 | 44 (40.7%) | 44 / 4,009 (1.1%) | 0.552 |
| Synthetic test, 4,848 images | Gaussian σ=1 | 20,749 | 9,985 (48.1%) | 9,419 / 22,454 (42.0%) | 0.941 |
| Synthetic test | Gaussian σ=2 | 55,003 | 35,123 (63.9%) | 33,222 / 48,495 (68.5%) | 0.961 |

*Subgroup defined with the **reference** spacing; this is an analysis stratum, not something available at inference (see the scale warning below).

On real images inside the training scale the flags are precise. Recovery is high on ParticleLocSeg, but on Wei most missed columns get no candidate at all, and above 14 px the audit fails (an honest negative). On very noisy synthetic images the audit also raises many false alarms. Automatically adding flags back ("audit-restore") raises ParticleLocSeg F1 (σ=1: 0.927 → 0.960) but does not consistently help on synthetic data (σ=1: 0.956 → 0.954; σ=2: 0.910 → 0.937), so it stays **exploratory**. We recommend the flags as a human review list.

### 3. Selective reliability

Image confidence is an **estimated F1**, built from the reference-trained trust ranking score per column and the audit (2Σp_true / (N + Σp_true + Σp_missed)). It is a ranking surrogate, not a calibrated probability of success.

* **Wei, all 94 images (64 label groups), Gaussian σ=2:** AURC improves from 0.437 (starter confidence) to **0.165** (oracle 0.087). At 25% coverage (24 images) the starter accepts 12 failures and 12 successes; our ranking accepts **4 failures and 20 successes** (reliable yield 12/94 → 20/94). At 50% it is 16 → 4 failures; at 75% it is 19 → 17. TV and σ=1 improve at 25–50% coverage (failures 13 → 8 and 12 → 7 at 25%) but not at 75% (σ=1: 30 → 31). The estimated-F1 MAE on Wei is 0.12–0.31; for σ=2 it is 0.212.
* **Wei ≤ 14 px subgroup (32 images):** σ=2 AURC 0.317 → 0.054 (oracle 0.048). This is a subgroup result, not full-population performance.
* **Synthetic test (404 scenes × 12 correlated variants):** AURC is within 0.002–0.011 of the oracle for every method (starter 0.075–0.249). At 75% coverage, σ=1 accepts 9 failures against 115 for the starter. Estimated-F1 MAE is 0.022–0.041.
* **ParticleLocSeg experimental:** no image fails at F1 0.8 for any method, so these images **cannot** test failure ranking.
* **Per-column trust** separates real from false columns on synthetic test (AUROC 0.93–0.97 vs 0.39–0.68 for the starter). On Wei it is only marginally better than the starter, and on ParticleLocSeg interiors it cannot be tested.

### 3b. Ablation: what each part adds (frozen models, no refitting)

`python -m trustatoms.ablation` re-scores the saved tables; nothing is refitted. **Image ranking** compares the starter confidence, a trust-only estimate (2Σp_true / (N + Σp_true), no audit term) and the full estimated F1. The AURC difference (full − trust-only) has a label-group or scene bootstrap 95% CI:

| Set | Pipeline | AURC starter | trust-only | full est. F1 | Δ full − trust-only [95% CI] | Failures accepted at 50% (starter / trust-only / full) |
|---|---|---:|---:|---:|---|---|
| Wei, 94 | Gaussian σ=2 | 0.437 | 0.374 | **0.165** | −0.210 [−0.279, −0.020] | 16 / 12 / **4** |
| Wei, 94 | TV | 0.504 | 0.397 | **0.330** | −0.067 [−0.104, −0.001] | 17 / 14 / 12 |
| Wei, 94 | Gaussian σ=1 | 0.499 | 0.435 | **0.352** | −0.083 [−0.133, +0.015] | 17 / 14 / 11 |
| Wei, 94 | raw | 0.708 | 0.655 | 0.651 | −0.004 [−0.008, 0.000] | 28 / 28 / 28 |
| Synthetic test | Gaussian σ=2 | 0.126 | 0.054 | **0.016** | −0.038 [−0.054, −0.023] | 244 / 129 / 15 |

The audit term is what makes the difference on smoothed Wei images (σ=2, TV); for σ=1 the CI includes zero, and on raw it adds nothing. On synthetic test the full score beats trust-only for all four methods (CIs exclude 0). At 75% coverage on Wei σ=2 trust-only accepts 15 failures and the full score 17, so the gain is concentrated at low and medium coverage. ParticleLocSeg has no failures and cannot test this.

**Candidate ranking.** At the **same flag budget per image** as the learned audit, flagging the candidates with the highest raw z instead gives fewer correct flags everywhere (Wei σ=2: 380 vs **428** distinct missed columns, proximity precision 0.761 vs **0.859**; synthetic σ=1: 7,309 vs **9,419**; ParticleLocSeg σ=1: 46 vs 47). But on Wei the **global** candidate AUROC is higher for raw z (0.80–0.87) than for the learned score (0.68–0.79): the learned model is better at the top of the list, where the flags are, and worse at ranking the long tail of candidates. On synthetic and ParticleLocSeg the learned score also has the higher AUROC. We report this as a mixed result: the learned audit is the better review list, not a uniformly better ranking.

### 4. A limited experiment: binary noise gate

The gate chooses raw or Gaussian σ=1 per image from the image's own noise estimate, with the threshold (σ* = 0.031) fitted on synthetic validation. It improves synthetic F1 marginally (+0.0025, paired scene-bootstrap 95% CI +0.0019 to +0.0033). It avoids the degradation on the ten ParticleLocSeg images (keeps all raw: 0.944 vs 0.927). It **does not outperform always-smooth on Wei** (0.574 vs 0.583 for σ=1, paired Δ −0.009 [−0.032, 0.000]), and Gaussian σ=2 (0.796) and TV (0.733) do better there. A wider choice of enhancement strengths and scale-aware selection remain open.

### Relation to prior work and what is new

Deep denoisers for low-SNR nanoparticle TEM have been evaluated before, for example by Vincent et al., "Developing and Evaluating Deep Neural Network-Based Denoising for Nanoparticle TEM Images with Ultra-Low Signal-to-Noise", *Microsc. Microanal.* (2021), doi:10.1017/S1431927621012678 (arXiv:2101.07770), and atom-finding benchmarks exist (Wei et al. 2023, below). Our claim is narrower: **AtomAudit detects reference-supported enhancement omissions from raw STEM evidence and prioritizes images whose column measurements warrant acceptance or human review, without requiring a new enhancement network.** It wraps any enhancer that feeds a fixed read-out; it does not propose a better denoiser.

### Scope of the comparison

Ten enhancements have detector comparisons. Eight (all except bilateral and BM3D) have trust and audit models. Conclusions apply to these methods, this fixed read-out, and these datasets, not to all enhancement algorithms or all STEM data.

## Protocol

* **One fixed atom finder** for every enhancer: the starter's local-maxima/centroid readout with its default parameters, 2-px one-to-one matching, image failure = F1 < 0.8. `tests/` checks that the detector is bit-identical to the starter for raw and Gaussian.
* **Ten enhancements**: raw, Gaussian σ 0.5/1/2, median 3×3, total variation, wavelet BayesShrink, non-local means, bilateral, BM3D. Strengths follow a robust white-noise estimate and never use references.
* **Second experimental set**: the Wei benchmark imported with the starter's audited importer (94 `/raw` images, 25 materials, 64 label groups; SHA-256 `1734e92c…312f` identical to the starter's audited copy). It is evaluation-only, CIs resample label groups, and results are split by lattice scale (≤ 14 px = inside the training range, > 14 px = outside) and by material, with calibrated nm errors.
* **Noise gate**: per image, Gaussian σ=1 if the measured white-noise σ > σ*, else raw. σ* maximises pooled F1 on synthetic validation.
* **Splits**: all 500 ParticleLocSeg noise-ladder scenes, using the starter's deterministic scene-grouped split (96 validation / 404 test scenes × 12 noise variants). Trust and audit models plus the flag threshold are fitted on validation only, then frozen. The 10 experimental images are used for evaluation only. Synthetic and experimental results are always reported separately, and CIs resample whole scenes.
* **Per-column signals**: raw-image matched-filter z, parametric bootstrap of the full enhance→detect pipeline (persistence and positional scatter, 12 replicates), agreement and shift against raw detection, starter prominence, relative nearest-neighbour spacing, and distance to the frame. A small gradient-boosted classifier per method turns them into p(real column).
* **Missed-column audit**: permissive raw candidates (σ=0.5, exclusion 2 px, threshold 0.08) with no detection within 2 px, scored for p(missed real column).
* **Image confidence** = estimated F1 = 2Σp_true / (N_detected + Σp_true + Σp_missed). It is written as `image_confidence` in the challenge CSV format, and `confidence` holds p_true per column.

## Full-coverage results (every image, frozen models)

| Pipeline | Synthetic test F1 (4,848 imgs) | ParticleLocSeg F1 (10) | Wei F1 (94) [95% CI, label groups] | Wei ≤14 px* (32) | Wei >14 px* (62) | Wei matched error (pm) |
|---|---:|---:|---:|---:|---:|---:|
| raw | 0.829 | **0.944** | 0.286 [0.227, 0.383] | 0.702 | 0.188 | 14.4 |
| Gaussian σ=1 | **0.956** | 0.927 | 0.583 [0.504, 0.680] | 0.833 | 0.483 | 11.1 |
| Gaussian σ=2 | 0.910 | 0.878 | **0.796** [0.743, 0.843] | 0.847 | **0.771** | **8.7** |
| TV | 0.936 | 0.940 | 0.733 [0.664, 0.795] | **0.855** | 0.671 | 11.9 |
| noise gate (raw / σ=1) | 0.958 | 0.944 | 0.574 [0.497, 0.672] | | | |

*Reference-defined strata. Per-noise, per-spacing, per-material, selective and fixed-coverage tables are in `outputs/report/*.csv`, and `summary.json` collects everything. Wei is hard for the frozen starter read-out (4-px exclusion, 2-px match): raw fails on 75 of 94 images, mostly with extra maxima inside wide columns.

## What this does not establish

* **Not physical accuracy.** References are approximate. ParticleLocSeg has no pixel calibration, so its errors are in px; Wei errors are in pm where calibrated.
* **Small or correlated samples.** There are 10 ParticleLocSeg images (one particle system, zero image failures) and 94 Wei images that are only 64 label groups; repeated images are not independent samples. The synthetic set is 404 test scenes × 12 correlated noise variants (96 validation scenes), and all CIs resample scenes or groups.
* **Scale-bound.** All trust signals were fitted at 8–15 px spacing and were not rescaled, to keep the protocol frozen. The ≤ 14 px Wei stratum uses reference spacing; at inference only the estimated-spacing warning is available.
* **Not calibrated.** Estimated F1 and the per-column trust ranking score are ranking scores (Wei MAE 0.12–0.31).
* **Matched-only position error is potentially affected by selection bias** whenever recall differs between pipelines; we always report it next to recall.
* **Procedural training data.** The synthetic scenes are Gaussian lattices, not dose-calibrated simulations.
* Model selection was not revisited after seeing test results. Audit-restore and the noise gate are reported as observations, not tuned choices.

## Use it on an image

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps   # Python >= 3.12; the release model was pickled with scikit-learn 1.10.0
python -m trustatoms.infer my_image.npy --out outputs/infer          # .npy/.npz/.tif/.png; --method gate|raw|gauss1|gauss2|tv|median3|wavelet|nlm|gauss0.5
```

It writes `predictions.csv` (challenge format: per-column trust in `confidence`, estimated F1 in `image_confidence`), `review_flags.csv` (possible missed columns with p_missed and raw-image z-score), `overlay.png` (original | enhanced, detections coloured by trust, review flags) and `report.json`.

`report.json` has `status`: `ok`, `review` (a scope warning was raised) or `invalid_input` (not 2-D, non-finite pixels, smaller than 16 px, or a constant image; then no detections are written). Undefined numbers are written as JSON `null`, never `NaN`.

**Scope warning (built in).** The lattice spacing is estimated from the image autocorrelation, with no references. On synthetic validation scenes the estimate is within 15% of the reference spacing for 93% of images. If it falls outside the validated 7.7–16.0 px range (1st–99th percentile on validation), or the lattice periodicity is too weak, `report.json` and the overlay carry a warning: on wider Wei images the audit AUROC fell to 0.55–0.74.

**Model artifact.** `release/atomaudit_models_v1.pkl` (SHA-256 `dda67f39…cda17a3`) is described in `release/MODEL_CARD.json`: training data, settings, thresholds and environment. `trustatoms.infer.load_models` refuses any file whose SHA-256 differs from the value pinned in the source. Never unpickle model files from untrusted sources.

**Verified:** `python -m trustatoms.reproduce_experimental` runs the release model image by image on the 10 public ParticleLocSeg images (1.33 MB, checksum-verified download). It scores the CSVs with the official starter evaluator and checks F1 and flag counts against the shipped tables: they match exactly for raw, σ=1 and σ=2.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt && pip install -e . --no-deps   # exact tested env (Python >= 3.12)
# or, unpinned: pip install -e '.[synthetic,trust,wei,dev]'
# data (checksum-verified by the starter's downloader; 1.33 MB + 1.05 GB)
# optional Wei set (234 MB): curl -LO https://data.materialsdatafacility.org/foundry/foundry_wei_atom_locating_benchmark_v1.1/wei_atom.h5
#   pip install -e '.[wei]'; python -m atoms_challenge.cli prepare-wei --source wei_atom.h5 --sha256 1734e92c976bc18369fd47bd1b2ab038ccf03c7b661d77167fa0d250d223312f --out data/prepared/wei-experimental
#   then write data/prepared/wei-experimental/materials.csv with: python -m trustatoms.wei_materials wei_atom.h5
python -m atoms_challenge.cli download
python -m atoms_challenge.cli prepare --source data/raw/experimental_test_set.pkl --out data/prepared/experimental
python -m atoms_challenge.cli download --kind ladder --allow-large
python -m atoms_challenge.cli prepare --kind ladder --allow-large --source data/raw/simulated_SSIM_test_set.pkl --out data/prepared/ladder-all
# everything (sweep -> audit -> freeze -> evaluate -> figures)
python -m trustatoms.pipeline            # full run, ~1.5 h on 4 cores -> outputs/full/report
python -m trustatoms.pipeline --quick    # 24 val + 40 test scenes, ~15–20 min -> outputs/quick/report
pytest -rs tests/                         # skips are listed with their reason, never counted as passes
python -m trustatoms.reproduce_experimental
python -m trustatoms.ablation           # needs the full-run tables; starter vs trust-only vs full, learned audit vs raw z at equal budget
# score our CSVs with the official evaluator
python -m atoms_challenge.cli evaluate --data data/prepared/experimental --predictions outputs/report/experimental_predictions/gauss1.csv --out outputs/rescored
```

The shipped `outputs/report/` was produced by the full run (Python 3.13, numpy 2.5, scipy 1.18, scikit-image 0.26, scikit-learn 1.10, bm3d 4.0.3). Large per-column synthetic tables (~600 MB) are not committed; the pipeline regenerates them.

## Code map

| File | What it does |
|---|---|
| `src/trustatoms/core.py` | starter-identical detector (same output; grid NMS and bounding-box plateau search make it ~60× faster on 1024² images), 10 enhancers, raw-evidence z, pipeline bootstrap, geometry features |
| `src/trustatoms/sweep.py` | runs all enhancers on a prepared dataset; writes per-image, per-column and per-missed-column tables |
| `src/trustatoms/audit.py` | missed-column candidates from the raw image |
| `src/trustatoms/analysis.py` | pooling, scene bootstrap, trust/audit models, estimated F1, selective curves, audit-restore rescoring |
| `src/trustatoms/evaluate.py` | fit on validation, freeze, evaluate synthetic test and experimental, write CSV predictions |
| `src/trustatoms/figures.py`, `pipeline.py` | figures and one-command reproduction |
| `src/trustatoms/infer.py`, `reproduce_experimental.py` | single-image inference with the release model; integration check through the official scorer |
| `release/` | checksummed model artifact + model card |
| `requirements-lock.txt` | exact tested environment |
| `src/trustatoms/ablation.py` | ablation on frozen outputs: image ranking (starter / trust-only / full) and candidate ranking at equal flag budget |
| `src/trustatoms/wei_materials.py` | material/orientation table for Wei strata |
| `src/trustatoms/summary_figures.py`, `report/summary.html` | key figures and the two-page summary (`AtomAudit_project_summary.pdf`) |
| `docs/DEMO_OUTLINE.md` | two-minute demo script with the numbers to show |
| `tests/test_trustatoms.py` | verification tests (plus the starter's own tests) |

## Data and licences

Wei benchmark: J. Wei, B. Blaiszik, D. Morgan, P. Voyles, Materials Data Facility, doi:10.18126/E73H-3W6N, CC BY 4.0; Wei et al., Microsc. Microanal. 29(2), 552–562 (2023). ParticleLocSeg: H. Eliasson, "Model Weights and Data", Zenodo (2024), doi:10.5281/zenodo.10887716, CC BY 4.0; Eliasson & Erni, npj Comput. Mater. (2024), doi:10.1038/s41524-024-01360-0. Data are downloaded, not redistributed. Starter code MIT (see `LICENSE`); our additions are released under the same licence.

AI assistance. Code, analysis and write-up were developed with Claude (Anthropic) as an AI assistant, directed and reviewed by the team; all results are reproducible from the code in this repository.
