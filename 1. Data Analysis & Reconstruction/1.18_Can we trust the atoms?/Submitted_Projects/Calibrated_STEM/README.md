# Can we trust the atoms? — a raw-data trust layer for enhanced STEM column measurements

**Microscopy Hackathon 3 · Challenge 1.18** · Repository: https://github.com/Jesus-OP/can-we-trust-the-atoms · (starter: [DL4EM/michack3-trustworthy-atoms](https://github.com/DL4EM/michack3-trustworthy-atoms), commit `cd3a286`)

**Team MicroSapiens:** Jorge Reig Calatayud, Miguel Baeza Sánchez, Luis Álvarez Mira, José Francisco Cánovas Cerezo, Carmen Vidal Amorós, Jesús Ortiz Perona

> A cleaner image is not a better measurement. We re-test every atomic column reported after
> enhancement **against the raw counts**, and turn that test into calibrated per-column
> probabilities, positional uncertainties, image-level confidence and explicit
> *invented* / *erased* flags.

**Executable deliverable:** [`notebooks/trustworthy_atoms.ipynb`](notebooks/trustworthy_atoms.ipynb) ·
**Two-page summary:** [`docs/summary.pdf`](docs/summary.pdf) ([source](docs/summary.md)) ·
**All numbers:** [`outputs/RESULTS.md`](outputs/RESULTS.md) ·
**Video:** [`docs/video_script.md`](docs/video_script.md), [`docs/slides.pdf`](docs/slides.pdf) (deck: [`docs/slides/deck.pptx`](docs/slides/deck.pptx))

## Headline results (official scorer, frozen method)

| Data | Method | F1 | Matched error (px) | Image failures | AURC (oracle) |
|---|---|---|---|---|---|
| Synthetic test, 4848 images | Starter, Gaussian | 0.956 | 0.461 | 126 | 0.064 (0.010) |
| | F\* (raw) | 0.980 | 0.383 | 46 | 0.0055 (0.0029) |
| | **Trust-fused** | **0.996** | **0.275** | 23 | **0.0002** (0.0001) |
| Experimental, 10 images | Starter, raw / Gaussian | 0.944 / 0.927 | 0.410 / 0.261 | 0 / 0 | — |
| | **Trust-fused** | **0.963** | **0.192** | 0 | — |
| Experimental dose ladder, 60 | Starter, Gaussian | 0.586 | 0.738 | 37 | 0.318 (0.170) |
| (post-freeze stress test) | F\* (raw) | 0.598 | 0.652 | **47** | 0.215 (0.208) |
| | **Trust-fused** | **0.784** | **0.474** | 24 | **0.089** (0.085) |
| Wei, 94 images / 64 groups | Starter, Gaussian | 0.583 | 0.762 | 53 | 0.246 (0.138) |
| (post-freeze transfer) | F\* / Trust-fused | **0.783** / 0.767 | 0.610 / 0.656 | 31 / 31 | 0.177 / **0.149** |

* Synthetic test and experimental numbers come from a single run after freezing. The dose ladder
  (binomially thinned experimental images) and Wei transfer are post-freeze stress tests; no
  parameter was tuned on them.
* All 52 experimental false positives of `fused` are columns at the image border that the
  approximate hand references leave unannotated (post-hoc border-excluded F1: 0.998 vs 0.980 for
  the raw starter and 0.961 for the Gaussian starter; secondary analysis).
* **F\* alone breaks at low dose**: on the thinned experimental images it fails 47 of 60, more
  than the starter (37); only the learned detector + trust layer stays ahead (24).
* **Invented-column detection degrades outside the synthetic domain** (AUROC; 1 = perfect,
  0.5 = chance). Off the calibration domain a flag is a hint, not a verdict:

  | | Synthetic test | Experimental | Low dose | Wei (frozen) |
  |---|---|---|---|---|
  | Trust-fused | 0.977 | 0.721 | 0.733 | 0.729 |
  | All methods (range) | 0.977–0.997 | 0.623–0.772 | 0.670–0.974 | 0.729–0.759 |

  On the 10 experimental images most "false" columns are real, unannotated edge columns.
* **Erased-column flags**: with a deliberately misspecified NLM denoiser, 91 % of flags are
  correct on the experimental images (96 % of the erased columns recovered), but only 39 % at low
  dose (12 % for our own output). The well-configured denoisers barely change the 10 experimental
  images, so the real-data erasure example is a provoked case.
* **Attribution.** Detection/localisation gains over F\* come from the learned heatmap detector
  (heatmap alone: 0.9955 / 0.276 px on synthetic test, 0.964 / 0.193 px experimental); the trust
  filter adds ~nothing to F1. The trust layer delivers the calibrated probabilities, image
  confidence (AURC), positional σ and invented/erased flags.
* Honest limits: on Wei, the frozen fused pipeline does **not** beat F\* in F1 (scale estimation fails on
  sublattice structures such as GaN dumbbells; 71 % of failures); 95 % σ-coverage drops to 0.80.
  A post-hoc nearest-column scale estimator, designed without Wei data and run once, raises
  fused to 0.802 (26 failures) but hurts some simple lattices (item 4 below).


## Post-hoc changes after an internal judge review (declared)

The frozen numbers above remain the headline. After freezing we reviewed the project as a
demanding judge would and changed three things, and later tried one targeted fix of the Wei
scale estimation (item 4); each is logged with before/after numbers.

1. **Ties in the image confidence.** The isotonic map from expected F1 to observed F1 is a step
   function: ~50 % of synthetic images shared the top value, so the official selective curve
   ordered them by file name. `scripts/posthoc_tiebreak.py` breaks ties by the mean predicted
   positional σ (`image_confidence − 1e-4·mean σ`; rule and scale chosen on validation only).
   Full-coverage metrics are unchanged by construction. Official selective matched error of
   `fused` at 25 % / 50 % coverage:

   | Data | frozen | post-hoc `fused-tb` |
   |---|---|---|
   | Synthetic validation (where the rule was chosen) | 0.209 / 0.209 px | 0.162 / 0.201 px |
   | Synthetic test | 0.209 / 0.209 px | **0.164 / 0.204 px** |
   | Experimental (no ties) | 0.186 / 0.196 px | 0.186 / 0.196 px |
   | Experimental dose ladder | 0.234 / 0.335 px | 0.227 / 0.339 px |
   | Wei | 0.579 / 0.622 px | 0.506 / 0.597 px, but accepted failures at 25 % rise 0.125 → 0.250 (3 → 6 of 24 images) |

2. **Erased-flag metric.** Flag precision depends on how many columns a method misses, so the
   audit (`scripts/evaluate.py`) now also reports *recall* (fraction of missed reference columns
   recovered by the flags) and the review burden (flags per image). Result: when an *enhancer* erases columns the flags recover
   most of them (synthetic test: misspecified NLM 89 % recall / 97 % precision, TV 54 % / 93 %,
   U-Net denoiser 25 % / 78 %; experimental: misspecified NLM 96 % / 91 %, TV 91 % / 91 %). For our
   own `fused` output the flags recover only 8 % of its (few) misses at 0.22 flags per image:
   most of what a good detector misses has no raw evidence either. The erased flag is an
   *enhancer audit*, not a way to recover recall.
3. **Attribution.** The detection gains over F\* come from the learned heatmap detector; the trust
   filter adds ~nothing to F1. README and summary now state this explicitly instead of letting
   the trust layer take credit for detector gains.

4. **Wei scale estimation (nearest-column spacing).** The frozen transfer resampled each image
   so that its *spectral unit-cell period* was 11 px; for lattices with a basis (dumbbells,
   sublattices) that period is 2–3× the column spacing, so columns merged. The post-hoc estimator
   (`scale.column_spacing_peaks`) runs the frozen F\* at native resolution (downsampling only if
   the cell period exceeds 33 px) and takes the median nearest-neighbour distance of its strong
   detections. It was developed and selected **without Wei data**, on a procedural benchmark
   of square/hexagonal/rectangular/honeycomb/perovskite/dumbbell lattices
   (`scripts/scale_benchmark.py`: correct scale in 79 % vs 61 % of images; dumbbells 80 % vs 38 %)
   and the ParticleLocSeg validation split (99 % vs 93 %), frozen (`configs/scale_nn_frozen.json`)
   and run **once** on Wei. The fix is test-informed (we knew dumbbell lattices failed), so it is
   reported only as post hoc:

   | Wei (94 images) | F1 | Matched error | Image failures | AURC | σ coverage 95 % |
   |---|---|---|---|---|---|
   | Trust-fused, frozen | 0.767 | 0.656 px | 31 | 0.149 | 0.80 |
   | Trust-fused, NN scale | **0.802** | 0.628 px | **26** | **0.118** | 0.76 |
   | F\*, frozen | 0.783 | 0.610 px | 31 | 0.177 | 0.91 |
   | F\*, NN scale | 0.747 | 0.585 px | 31 | 0.145 | 0.90 |

   Scale now consistent with the reference spacing in 78/94 images (was 65/94). Large gains on
   GaN[110] dumbbells (0.22 → 0.76), GaAs[1-10] (0.42 → 0.72), Cr₂O₃[11-20] (0.00 → 0.48),
   WS₂[0001] (0.31 → 0.49), SrTiO₃ (0.87 → 0.89); losses on Al₂O₃[1-100] (0.88 → 0.35),
   4H-SiC (0.90 → 0.74), WS₂ monolayer (0.89 → 0.81) and Ru (0.88 → 0.83), where the estimator
   now over-magnifies (detects sub-column structure or noise). The classical F\* gets worse
   overall. Not a solved problem: a robust scale estimate for arbitrary crystals remains open.

## Changes after external review (declared)

A colleague reviewed the pushed repository as a judge would. Every point was checked against
the stored results; what we changed:

1. **Notebook failed on non-Windows clones.** The freeze check hashed `configs/finder_tuned.json`
   byte for byte, and git stores it with LF endings while it was frozen as CRLF. Fixed with
   `.gitattributes` and a line-ending-independent hash of JSON artefacts (frozen hashes
   unchanged); `trustatoms.freeze` no longer imports the starter, and the notebook's live cells are
   skipped when the starter or data are missing. Verified: a clean LF clone in a fresh Python
   environment without starter or data executes the notebook with 0 errors.
2. **Trust flags off the synthetic domain** are now reported in the headline (AUROC table above;
   erased-flag precision 39 % at low dose).
3. **F\* at low dose** (47/60 failed images, more than the starter) added to the headline table.
4. **"Second alarm" removed**: lower σ coverage can only be measured with ground truth, so it is
   a diagnostic, not a deployable alarm.
5. **Ablation of the image confidence** (`scripts/ablation_simple_confidence.py`): same U-Net
   detections, image confidence = mean heatmap peak height (no trust layer). Not run on Wei.

   | AURC (lower is better) | Synthetic test | Experimental | Low dose |
   |---|---|---|---|
   | U-Net + simple confidence | 0.00043 | 0.0327 | 0.0873 |
   | U-Net + trust-layer confidence | 0.00029 | 0.0342 | 0.0893 |
   | Trust-fused | 0.00023 | 0.0294 | 0.0889 |
   | Oracle (perfect ranking) | 0.00011 | 0.0240 | 0.0820 |

   Most of the ranking gain over the starter (0.0635 → 0.0002) comes from the better detector.
   The trust-layer confidence helps on synthetic data, where it was calibrated, but not on the
   real images — consistent with item 2.
6. Summary: reliability-versus-coverage table restored (Wei, low dose, synthetic), erasure
   figure added, acronyms (AURC, NLM, BM3D, TV) spelled out, freeze wording made exact (parameters
   and model files are hashed, not code).
7. Comparisons now quote the **best starter variant per metric** (experimental F1 0.944 raw,
   error 0.26 px Gaussian; border analysis 0.980); typo "isotonic" → "isotropic"; dose-level
   headers in `RESULTS.md`; summary as a 2-page PDF with acronyms explained; slide 7 enlarged;
   "one notebook reproduces everything" reworded; use of AI declared.

## What we built

| Component | What it does | Trained / tuned on |
|---|---|---|
| **F\*** fixed finder (`src/trustatoms/finder.py`) | Local shot-noise map → matched Gaussian filter → CFAR threshold in local-noise units → lattice-scaled disk NMS → Gaussian-weighted centroid. Label-free per image. | 241-trial random search, ladder **validation** split only |
| **Enhancer zoo** (`denoisers.py`) | Gaussian, median, TV, wavelet, NLM, BM3D (Anscombe + data-estimated σ), U-Net denoiser; plus *misspecified* σ = 1 stress tests | a-priori settings, choices made on validation |
| **Direct atom model** (`unet.py`) | 3-seed U-Net ensemble → column heatmap; ensemble std = epistemic disagreement | ParticleLocSeg **training archive** (10 000 images) only |
| **Raw-data evidence** (`evidence.py`) | Joint weighted LS fit of the *raw* image, `I = B + Σ A_k·PSF(x − p_k)`, Poisson–Gaussian weights: conditional GLRT `z_k = A_k/σ(A_k)`, Cramér–Rao bound, local χ² | label-free |
| **Trust model** (`calibrate.py`, `scripts/fit_trust.py`) | Gradient boosting + isotonic → `P(true column)`. *Agnostic* version uses raw evidence + geometry only and is applied unchanged to unseen enhancers | validation, grouped 5-fold CV |
| **Image confidence** | expected F1 from calibrated column probabilities → isotonic → predicted F1 | validation (out-of-fold) |
| **Positional σ** | `σ = sqrt((a·CRLB)² + b²)` by Rayleigh maximum likelihood | validation |
| **Primary submission `fused`** | heatmap ∪ F\* ∪ permissive raw candidates, keep `P > 0.5` | — |

Why it is physics-based: the decision "is this column real?" is a likelihood-ratio test on the
measured counts with the measured noise model, *conditional on all neighbouring columns*, so a
column hallucinated between two real ones has no evidence of its own, while a column a
denoiser removed still has it. The positional uncertainty is the information-theoretic bound
of the same model, empirically recalibrated.

## Rigour and leakage control

* All tuning, model selection and calibration used **only** the ladder validation split
  (96 base scenes × 12 noise variants), the training archive, or label-free statistics.
  Variants of a scene never cross a split or a CV fold.
* **Frozen before evaluation** (`configs/frozen.json`: commit, SHA-256 of finder parameters,
  trust models and all checkpoints). `scripts/predict.py` refuses to run on held-out data if any
  artefact hash differs. Experimental and test data were run once, after freezing.
* Headline numbers use the **starter's official scorer** (2 px one-to-one matching, failure =
  image F1 < 0.8). Every image is scored; full-coverage results come first.
* CIs resample whole base scenes (synthetic) or images (experimental, n = 10: small).
* The U-Net denoiser was trained on 80 validation scenes, so it is evaluated on test only and is
  not used by the trust model. The heatmap model never saw ladder or experimental data.
* **Declared deviations** (also in `BITACORA`-style log in the notebook):
  1. Post-hoc *border analysis* on the experimental images (decided after seeing results) —
     reported separately, never replaces the official score.
  2. Post-freeze *scale normalisation* and *tiled evidence* to run the frozen models on the
     Wei benchmark (other magnifications, up to 1024 px). No parameter was tuned on Wei.
  3. The 10 experimental reference counts / NN spacings were printed once during data
     inspection (not used for any decision).
  4. Post-hoc tie-break of the image confidence, new erased-flag audit fields and a post-hoc
     Wei scale estimator (section above).
* Units are pixels: ParticleLocSeg has no per-image calibration; synthetic scenes are procedural
  Gaussian lattices, not dose-calibrated simulations.

## Reproduce

```bash
conda create -n mic118 python=3.11 && conda activate mic118
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu124   # or CPU wheel
git clone https://github.com/DL4EM/michack3-trustworthy-atoms external/starter/michack3-trustworthy-atoms
pip install -e "external/starter/michack3-trustworthy-atoms[synthetic,wei]" && pip install -e .

# data (MD5/SHA-256 verified by the starter converter)
python -m atoms_challenge.cli prepare --source data/raw/experimental_test_set.pkl --out data/prepared/experimental
python -m atoms_challenge.cli prepare --kind ladder --allow-large --source data/raw/simulated_SSIM_test_set.pkl --out data/prepared/ladder-all
python scripts/export_training_archive.py          # dataset.pkl -> npy (heatmap training)

# development (validation only)
python scripts/tune_finder.py
python scripts/train_unet.py --task heatmap --seed 0   # also seeds 1, 2
python scripts/train_unet.py --task denoise
for e in raw gaussian median nlm tv wavelet nlm_sigma1 wavelet_sigma1 bm3d_sigma1 unet_heatmap; do
  python scripts/build_features.py --dataset ladder-all --split validation --enhancer $e; done
python scripts/fit_trust.py && python scripts/freeze.py

# held-out evaluation (refuses to run if artefacts changed after freezing)
python scripts/predict.py --dataset ladder-all --split test --methods <list>
python scripts/predict.py --dataset experimental --split test --methods <list>
python scripts/evaluate.py --dataset ladder-all --split test
python scripts/evaluate.py --dataset experimental --split test
python scripts/border_analysis.py                   # post-hoc, secondary
python scripts/posthoc_tiebreak.py --dataset ladder-all --split test   # post-hoc, then evaluate --methods fused-tb
python scripts/make_figures.py && python scripts/results_tables.py
```

Submission CSVs in the official format (`image_id,x,y,confidence,image_confidence`) are in
`submission/`; `*.extras.csv` add `sigma_px` and the *unsupported* flag, `*.erased.csv` list
raw-supported columns the method did not report.

## Repository map

```
src/trustatoms/   finder, denoisers, evidence (GLRT/CRLB), trust features, calibration, U-Net, pipeline, scale
scripts/          tune_finder, train_unet, build_features, fit_trust, freeze, predict, evaluate,
                  border_analysis, make_figures, results_tables, build_notebook
configs/          finder_tuned.json, tuning_finder.csv, trust_fit_report.json, frozen.json
models/, checkpoints/   trust models, U-Net weights (heatmap seeds 0–2, denoiser)
outputs/scores/   official scorer outputs + report.json per dataset;  outputs/RESULTS.md
figures/          all figures;  docs/  summary, video script, slides;  tests/  unit tests
```

## Use of AI

Code, experiments and documents were developed with an AI coding assistant (Claude Code,
Anthropic) under the team's direction. Rigour rules (validation-only tuning, freezing before
evaluation, post-hoc labelling) and all results were reviewed by the team; an external human
review led to the changes logged in the section "Changes after external review".

## Data, licences, attribution

ParticleLocSeg (Eliasson & Erni, npj Comput. Mater. 2024; Zenodo 10.5281/zenodo.10887716, CC BY 4.0).
Wei et al. benchmark (Microsc. Microanal. 2023; MDF 10.18126/E73H-3W6N, CC BY 4.0; audited
snapshot SHA-256 `1734e92c…`, 94 raw images after the starter's exclusions). Starter code MIT.
This repository: MIT. No external pretrained models were used.
