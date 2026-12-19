# Cascade hunters: inferring simulation parameters of magic-angle graphene STM cascades

MIC Hackathon 3, task 2.3. Team: Maximal Intelligence.

**Headline, with its robustness test.** All numbers below are on simulated maps (synthetic ground truth); the hidden test score is unknown.

| Test | CNN (submitted) near-hit rate | Template fit (method B) | Source |
|---|---|---|---|
| Official dev split, 60 on-grid maps, official score | **1.000** (baseline 0.833) | 1.000 | `results/results.json` |
| Fresh on-grid maps, hard tier (control) | 1000/1000 | not run | `results/robustness.json` |
| **Removing 18 known ε classes at inference**, hard tier: maps from the grid cascades with ε = 5, 7, 9 (w0/w1 = 0.8); the correct classes are masked after training (CNN) or their templates excluded (fit); a near hit means falling back to a neighbour. Unmasked, the CNN gets 1000/1000 of these maps exactly | **0.474** (474/1000; 95 % CI 0.44–0.51) | **0.80** (120/150; 95 % CI 0.73–0.86) | same |
| Off-grid surrogate, θ between grid points (linear blend of two neighbouring spectra, not solver output), hard tier | 1000/1000 | 75/75 | same |
| Off-grid surrogate, ε between grid points (blend), hard tier | 0.941 (941/1000) | 0.96 (72/75) | same |
| On-grid, nuisances beyond the hard tier: ×3 / ×4 nominal (hard is ×2) | 0.998 / 0.906 | not run | same |

How to read this. The masking row measures fallback choices: when the correct answer is taken away, the CNN lands on a neighbouring grid point in about half the cases (0.10 for the noisy-tip profile, 0.77 for mixed) and the template fit in four of five. It is **not** a measurement of accuracy on unseen solver points: all 18 cascades were training classes, and the effect of retraining without them is unknown in either direction (not done: about 15 min). The blended surrogates are a separate, non-physical off-grid test: 1000/1000 between θ grid points and 941/1000 between ε grid points. On-grid near hits were 1000/1000 at ×2 (hard), 998/1000 at ×3 and 906/1000 at ×4 (mixed profile 174/257 at ×4); these are nominal profile scales with the generator's jitter and r_cf cap, so scales beyond training were tested with the same generator and other forward models remain untested. Performance on a genuinely new solver point was not measured. The organisers' pseudo-experiments are all on-grid, so none of this predicts the test score; it matters for real samples, which are never on the grid.

Dev score per tier (official dev split, near hits, exact two-sided 95 % Clopper–Pearson interval; `results/dev_per_tier.json`):

| Tier (weight) | n | CNN | Template fit | Baseline |
|---|---|---|---|---|
| easy (1) | 20 | 20/20, 0.83–1.00 | 20/20, 0.83–1.00 | 19/20, 0.75–1.00 |
| medium (2) | 20 | 20/20, 0.83–1.00 | 20/20, 0.83–1.00 | 15/20, 0.51–0.91 |
| hard (3) | 20 | 20/20, 0.83–1.00 | 20/20, 0.83–1.00 | 17/20, 0.62–0.97 |

Twenty items constrain the hard tier, which carries half the official weight, only to "above 0.83".

## Problem

The challenge **"Cascade Hunters: Teaching AI to Read Magic-Angle Graphene"** was set by **Andrey Ustyuzhanin (Constructor)**. Repository: <https://github.com/omniscale-ai/cascade-hunters>. Data: <https://huggingface.co/datasets/omniscale-ai/cascade-hunters>.
Each pseudo-experiment is a dI/dV(bias, gate) map simulated from one of **86 theory grid points** (twist angle θ = 1.00–1.10°, interaction ε = 4–10, w0/w1 ∈ {0.7, 0.8, 0.9}). The organisers' forward model adds noise, broadening, calibration errors and gate clipping. The task has two parts:
(a) recover (θ, ε, w0/w1) for 300 pseudo-experiments: 60 dev items with public answers and 240 test items whose answers are hidden;
(b) place real STM and compressibility samples in that parameter space, and say where the theory fails.

## Data (not included; download it)

Download the Hugging Face dataset above and set `DATA_DIR` to its folder, the one containing `pseudo/`, `theory/` and `experiment/`.

| Part | Licence / terms |
|---|---|
| `theory/ipt`, `pseudo` | CC BY 4.0 |
| `theory/qmc` | provided by L. Crippa (no open licence stated); cite G. Rai, L. Crippa et al., Phys. Rev. X 14, 031045 (2024) (and A. Datta et al., Nat. Commun. 14, 5036 (2023) for cascade_plot_1) |
| `experiment/wong2020` | CC BY 4.0. D. Wong et al., Cascade of electronic transitions in magic-angle twisted bilayer graphene, Nature 582, 198–202 (2020), doi:10.1038/s41586-020-2339-0; data Zenodo 10.5281/zenodo.3653524 |
| `experiment/oh2021` | CC BY 4.0. M. Oh et al., Evidence for unconventional superconductivity in twisted bilayer graphene, Nature 600, 240–245 (2021), doi:10.1038/s41586-021-04121-x; data Zenodo 10.5281/zenodo.5722484 |
| `experiment/choi2021natphys` | CC BY 4.0. Y. Choi et al., Interaction-driven band flattening and correlated phases in twisted bilayer graphene, Nat. Phys. 17, 1375–1381 (2021), doi:10.1038/s41567-021-01359-0; data Zenodo record 5173159 |
| `experiment/hu2025` | CC BY 4.0. Q. Hu et al., Link between cascade phenomenon and correlated Chern insulators in magic-angle twisted bilayer graphene, Nat. Commun. 16, 9516 (2025), doi:10.1038/s41467-025-64520-w; data Zenodo 10.5281/zenodo.17066806 |
| `experiment/zhang2026` | CC BY 4.0. Z. Zhang et al., Entropy plateaus, combinatorial degeneracy, local moments, and heavy-fermion mass renormalization in magic-angle graphene, Nat. Commun. 17, 9785 (2026), doi:10.1038/s41467-026-76179-y; data: Source Data of the article (MOESM3.xlsx, MOESM4.xlsx) |
| `experiment/xiao2026` | **Not openly licensed.** Shared by J. Xiao and S. Ilani (Weizmann) for the hackathon. Cite J. Xiao et al., Nature 653, 68 (2026) and U. Zondiner et al., Nature 582, 203 (2020). |
| `experiment/yu2022` | **Not openly licensed.** Shared by J. Yu and B. Feldman (Stanford) for the hackathon. Cite J. Yu et al., Nature Physics 18, 825–831 (2022), doi:10.1038/s41567-022-01589-w. |

This repository contains no source data files and no raw spectra or traces from xiao2026 or yu2022. The shipped figures contain no point, curve or label derived from them (`pinned_fraction.png`, `model_real_identifiability.png` and `model_schematic.png` were regenerated with Xiao and Yu excluded; experimental overlays use the CC BY 4.0 datasets and the CT-QMC reference is credited separately: `python -I src/make_figures.py schematic pinned identifiability`). Fitted numbers for the two datasets remain in the tables below and in the JSON and CSV files under `predictions/`; whether to publish those is flagged in `SUBMISSION.md`, and permission has not been verified by us. To regenerate the full figures locally, including the two restricted datasets, run `INCLUDE_RESTRICTED=1 python -I src/make_figures.py schematic pinned identifiability`. That overwrites the same PNG files, so do it in a separate copy of the folder and do not stage the result. `run.sh full` would write figures of their spectra (`figures/source_real.png`, `real_xiao2026_*.png`, `real_mu_curves.png`); these are listed in `.gitignore` and must not be published without the authors' consent.

Further credits requested by the dataset: the solver tbg-ipt (<https://github.com/omniscale-ai/tbg-ipt>, MIT); THF model and DMFT: G. Rai, L. Crippa et al., Phys. Rev. X 14, 031045 (2024); THF parameters: D. Călugăru et al., arXiv:2303.03429. The pseudo-experiment maps in `figures/source_pseudo.png` are renderings of the CC BY 4.0 `pseudo` data.

## Method

- **A, CNN simulation-based inference (submitted).** `src/vendor/cascade_hunters` is the organisers' public generator. We used it to simulate 120,000 training maps (plus 6,000 for validation) and trained a CNN classifier over the 86 grid cascades (`src/gen.py`, `src/nn.py`). The submitted point is the MAP class. The σ values are uncalibrated softmax spreads with floors of 0.004° (θ), 0.15 (ε) and 0.01 (w0/w1); θ and ε are centred on the selected point, w0/w1 on the posterior mean (`src/predict.py`). The official scorer checks 2σ coverage for θ and ε only.
- **B, learning-free template fit (second method, sharing the template library).** Each map is fitted against all 86 templates with physical nuisance parameters: calibration, broadening, tip gating. The best-correlated template wins (`src/fit.py`, `src/evalfit.py`). Method B is also used for the real samples (`src/real.py`).
- The organisers' baseline is reproduced with the official `score.py` (`src/baseline_run.py`).

**What the CNN is.** It inverts the organisers' public forward model over 86 templates. It has never seen a real spectrum and is not applied to real data. Method B also reaches 1.000 on dev, but it uses the same templates and the same forward model, so it is not independent evidence of physical accuracy.

## Results

Every number below is from `results/results.json` unless another file is named.

| Quantity | Value | Evaluated on |
|---|---|---|
| Official score, CNN (MAP), `predictions/submission_dev.csv` | **1.000** | synthetic ground truth: official labelled dev split (simulated maps, public answers), n = 60 |
| Illustrative one-sided 95 % binomial limit on the per-item near-hit rate, 60/60, assuming one common rate for all tiers | 0.951 | same 60 dev items (arithmetic 0.05^(1/60)) |
| Same limit for each tier separately, 20/20 (hard carries half the official weight) | 0.861 (0.815 if all three tiers must hold at once: (0.05/3)^(1/20)) | same, per tier |
| Organisers' baseline, reproduced | 0.833 | synthetic ground truth: official labelled dev split (simulated maps, public answers), n = 60 |
| Template fit (method B) | 1.000 (exact 59/60) | synthetic ground truth: official labelled dev split (simulated maps, public answers), n = 60 |
| CNN near-hit rate, 6,000 same-generator validation maps (own seed; 2,000 of them were monitored during training) | 1.000 (6000/6000) | synthetic ground truth: local validation, public generator only |
| **Test score (240 items, the one the organisers rank)** | **unknown**: answers are hidden | none |
| Unverified scenario for the test score | ≈ 0.84–1.0 *if* we are right wherever the baseline is right (organiser-reported baseline test score 0.842). This is not an interval inferred from data; without that premise there is no bound | assumption, not measurement |

**The 1.000 is a dev score on simulated maps, not a test score and not a measure of accuracy on real samples.** The binomial limits above assume independent trials and a rule fixed in advance; they are not bounds on the weighted hidden test score. The organisers themselves warn that the dev score is noisy. Its hard-tier baseline near rate (0.85) is far from their test figure (0.71). Two decisions were made with dev scores visible: MAP instead of the "expected-near" decision, and the σ floors. Both decisions give 1.000 on dev and on the synthetic set, so they do not change the scored near-hit number. They do affect the exact-hit rate (MAP: 1.00 on dev; near rule: 0.00–0.15). Observed 2σ coverage was 1.00 under both decisions. A leak check replayed the 6,940 training and 319 validation draws that share cascade, level and profile with a dev item and found no identical raw map; 8 of 12 warm-broad dev items have a training neighbour at 0.13–0.91 % relative RMS on overlapping pixels (`src/_checks/leak_check.py`, not re-run here). This is not an exhaustive no-copy proof (other draws and the stored training precision were not compared), and overlap with the test maps was not checked.

### (a) Predictions

- `predictions/submission_test.csv`: 240 rows in the organisers' format (`id,theta,eps,w0w1,theta_sigma,eps_sigma,w0w1_sigma`). **This is the file to upload to the organisers' form, together with the public repository URL** (not yet uploaded by us; see `SUBMISSION.md`).
- `predictions/submission_test_nosigma.csv`: the same rows without σ.
- `predictions/submission_dev.csv`: 60 rows.
- `predictions/predictions_all_300.csv`: dev and test combined, with a `split` column and a `level` column (dev only).
- Check (`src/quick_check.py`, output `results/quick_check.json`, re-run for this deliverable): dev has 60 rows and test has 240. The ids equal `pseudo/dev` and `pseudo/test` exactly. Every (θ, ε, w0/w1) is one of the 86 grid points.

### (b) Real samples: best match for selected panels from six of seven datasets

Evaluated on: **model output compared with measured spectra; there is no ground truth for these fits.** These are **rankings under a misspecified model, not measurements**. Three different objectives are used. Spectral maps: Pearson correlation of the best template after fitting nuisances ("corr", higher is better; on dev the same fit reaches 0.92–1.00), with a wider nuisance box than on dev. μ(ν) curves: RMS misfit in meV after removing a free offset and linear term ("score", lower is better). Yu dμ/dn: 1 − Pearson r of the shape ("score", lower is better; r = 0.26). The μ and dμ/dn fits have no bootstrap σ. For the Zhang and Xiao maps the supplied per-pixel filling is averaged per gate column, an approximation.

**Coverage: 12 of the 20 experimental panels are fitted.** Not fitted: hu2025 fig1c (optical proxy, needs its own pipeline), wong2020 fig3b, oh2021 fig1d, zhang2026 fig2b dμ/dn, xiao2026 fig3a and fig3b, yu2022 fig1d and ext_data_fig4. So "the best match for each real sample" is only partly delivered. Source: `predictions/real_fits/real_fits_summary.csv`, with top-5 lists and bootstrap results in `real_fits.json` and `*_ranking.csv`.

| Dataset | Panel | Best grid point (θ°, ε, w0/w1) | corr / score | measured θ° |
|---|---|---|---|---|
| wong2020 | fig1c low-res (STM) | 1.02, 4, 0.9 | 0.46 | 1.06 |
| wong2020 | fig1c high-res (STM) | 1.10, 6, 0.8 | 0.57 | 1.06 |
| wong2020 | fig3a (STM) | 1.08, 10, 0.7 | 0.56 | 1.05 |
| oh2021 | fig1c (STM) | 1.08, 8, 0.7 | 0.53 | 1.13 |
| choi2021natphys | fig4a (STM) | 1.08, 8, 0.7 | 0.64 | 1.06 |
| zhang2026 | fig1b (planar tunnelling) | 1.02, 4, 0.9 | 0.28 | 1.06 |
| zhang2026 | fig2c μ(ν) | 1.00, 10, 0.7 | score 3.61 | 1.06 |
| xiao2026 | fig4a (QTM) | 1.02, 10, 0.7 | 0.81 | – |
| xiao2026 | fig4b (QTM) | 1.00, 6, 0.9 | 0.10 | – |
| xiao2026 | μ(ν), 0.98° / 1.13° devices | 1.00, 10, 0.7 (both) | score 4.57 / 5.10 | 0.98 / 1.13 |
| yu2022 | fig1c dμ/dn (shape only) | 1.04, 4, 0.9 | score 0.74 | – |
| **hu2025** | – | **not fitted** | – | – |
| (reference) theory/qmc | cascade_plot_2 | 1.06, 8, 0.7 | 0.75 | – |

### Where the theory fails (condensed)

1. **No grid point is identified.** The best and second-best templates differ by 0.001–0.035 in correlation, and bootstrap shares are mostly below 0.5. Wong fig3a is an exception in stability only (it wins 94 % of bootstraps with nuisances held fixed). The fitted θ does not track the measured θ, and some measured twists (0.98°, 1.13°) lie outside the 1.00–1.10° grid. Wong low-res, Wong high-res and Oh 2021, which the challenge treats as the same device (metadata: 1.06° and 1.13°; the high-res panel covers mainly holes), have three different winning points. Under that convention the consistency test is **not passed**; this is disagreement of point estimates, not a formal statistical test.
2. **The nuisance parameters run to their box bounds.** In all five STM panels the broadening is at its maximum (10 meV) and tip gating is at −3 meV/ν. V_cnp, dE0 and c_nl sit exactly at their bounds in 3/5, 2/5 and 3/5 panels (within 1 % of the bound: 3/5, 3/5, 4/5). Our visual reading of selected panels, not a tested result, is that the data show broad persistent bands where the IPT theory has one sharp f-peak sweeping through each integer interval.
3. **Where the fit is worst.** In Wong low-res the per-column correlation is lowest and the residual largest around ν ≈ 0 and +1. In the other four STM panels the largest residuals lie near |ν| ≈ 4, where edge handling matters, so we do not claim a common location. The strongest-peak criterion gives a pinned fraction of 0.00–0.15 on the STM maps and cannot isolate the pinned branch there, so we make no claim about measured window widths.
4. **IPT vs CT-QMC.** The pinned fraction is 0.27–0.56 for IPT and 0.69 for QMC. The two are different observables (A_f vs total A), so the result is *consistent with* an IPT solver bias; it is not proof of one. Fitting the QMC map with the IPT grid gives corr 0.75 with a 0.002 gap.
5. **μ(ν) prefers the weakest-interaction corner.** All three detrended μ(ν) curves pick θ = 1.00, ε = 10, w0/w1 = 0.7, the grid edge, and the fitted model varies more than the data. Individual jump heights were not measured. Yu dμ/dn is a separate, weak shape match at 1.04/4/0.9.
6. **Winners vary across panels.** STM, QTM, planar tunnelling and compressibility panels have different winning points, but probe effects cannot be separated from device, calibration, objective and model differences.

Not done for the organisers' "Compare" task: no side-by-side table of reset positions, branch energies or window widths, and no test of which features drive each fit.

So the pseudo-experiment score is **not** evidence of accuracy on real samples.

### Second opinion on test items (agreement only)

Evaluated on: **agreement between two methods on the hidden-answer test split (n = 240); not accuracy.** Source: `results/templatefit_test.json` (script `src/templatefit_test.py`, about 2 min on the GPU; run for this deliverable from inside this folder with `DATA_DIR=... python -I src/templatefit_test.py`, after the test predictions were fixed; nothing was changed in response; a second run reproduced the same counts).

Method B (the learning-free template fit) was run on all 240 test items and compared with the submitted CNN predictions:

| | exact same grid point | within near-hit tolerance | beyond tolerance |
|---|---|---|---|
| all 240 | 229 | 10 | 1 |
| easy (80) | 77 | 3 | 0 |
| medium (80) | 76 | 3 | 1 |
| hard (80) | 76 | 4 | 0 |

- Weighted 1:2:3 like the official score, the near-agreement of B with the CNN is 0.996; of B with the organisers' baseline 0.838.
- On the 27 test items where the CNN and the baseline differ beyond tolerance, B is within tolerance of the CNN on all 27 (24 exact) and within tolerance of the baseline on 1.
- The one item where B and the CNN differ beyond tolerance (`pe_5159`, medium) is one where the CNN equals the baseline.

What this does and does not show: a fit with no training, which optimises template correlations independently, picks a grid point within tolerance of the CNN on 239/240 items (the two differ in the exact point on 11). It is **not a test score** and cannot say which picks are correct. Both methods use the same 86 templates and the same public forward model, so they would be wrong together if the hidden test set was generated differently. The test score remains unknown until the organisers score it.

## How to run

```bash
pip install -r requirements.txt   # a CUDA build of PyTorch and a GPU are required, also for quick mode
export DATA_DIR=/path/to/cascade-hunters      # folder with pseudo/, theory/, experiment/
bash run.sh quick   # ~1 min: official re-score of dev CSVs, id/grid checks, predictions_all_300.csv, CNN re-run from weights/
bash run.sh full    # original run took ~35–45 min on 4 CPU threads + 1 GPU; NOT re-run from this folder (see below)
python -I src/templatefit_test.py   # ~2 min GPU: method B on the 240 test items -> results/templatefit_test.json
python -I src/robustness_test.py 1000 150   # ~4.5 min GPU: off-grid and beyond-hard tests -> results/robustness.json
```

`weights/cnn_seed0.pt` (14 MB) holds the trained CNN, so predictions can be re-derived without retraining. `run.sh full` regenerates `cache/sim/` (allow 8 GB of disk; not included) and retrains. It was not re-run from a clean copy of this folder: the reviewer found it stopped at step 1 on a missing reference CSV, which is now fixed (the comparison is skipped when the file is absent), but the full pipeline remains untested here, and `summarize.py` writes `results.json` to the folder root rather than `results/`. `src/vendor/cascade_hunters` is the organisers' package (MIT; `LICENSE` and `CITATION.cff` are next to it).

**Re-run for this deliverable:** `bash run.sh quick` was run from inside this folder with `DATA_DIR` set. The official scorer gave 1.000 for `submission_dev.csv`, 1.000 for `templatefit_dev.csv` and 0.833 for `baseline_dev.csv`. The id and grid checks passed. The CNN was re-run from `weights/cnn_seed0.pt` on all 60 dev and 240 test items and reproduced the saved CSVs **row for row**: the same grid point in 300/300 rows and the same σ within rounding (`results/quick_check.json`). The saved `submission_test.csv` is byte-identical to the original. **Also run for this deliverable (second pass):** `src/robustness_test.py` (new simulations, `results/robustness.json`), `src/templatefit_test.py`, and the three figures `schematic pinned identifiability`. **Not re-run:** the original 126,000-map simulation, training, the synthetic validation, the template fit, real-data fits, the leak check and figure generation. These numbers come from the original run (`results/results.json`).

## Limitations

- The test score is unknown. The dev set is small (n = 60), simulated and noisy.
- Real samples: 8 of 20 panels are not fitted, and the cascade-feature comparison (reset positions, branch energies, window widths) is not delivered.
- `results/results.json` does not hold the leak-check, pinned-fraction and per-item correlation records; those are in `src/_checks/leak_check.json` and `predictions/` of the original run and were not regenerated here.
- The model can only output the 86 grid points. On off-grid truth it degrades (see the table at the top). No new solver runs were made (stretch goal): accuracy on unseen solver points is therefore unmeasured; the class-masking test covers ε only at w0/w1 = 0.8, and the blended surrogates are not physical spectra.
- There is one CNN seed. Stress tests go beyond the training scales but use the same generator; no other forward model was tested.
- The real-sample fits use a correlation objective with no noise model, and the model is misspecified. hu2025 is not fitted.

## AI-use disclosure

This solution was developed with AI coding agents (Claude and GPT models) under human direction and was reviewed by independent agent reviewers.

## Acknowledgements

We thank Andrey Ustyuzhanin (Constructor) and the cascade-hunters contributors for the challenge, the simulator and the data. We thank L. Crippa for the CT-QMC reference spectra. We thank the authors of the experimental datasets cited above, and especially the Ilani group (Weizmann) and the Feldman group (Stanford) for sharing unpublished-format data for the hackathon.
