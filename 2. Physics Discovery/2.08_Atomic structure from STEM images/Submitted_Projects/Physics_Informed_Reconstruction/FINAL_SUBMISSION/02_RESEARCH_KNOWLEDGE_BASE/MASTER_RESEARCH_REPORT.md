# PhysSTEM-Recon — Master Research Report

**Physics-Guided Atomic Structure Reconstruction from Single-Projection STEM Images: Crystallographic Constraints, Machine Learning, and Identifiability**

ML for Microscopy Hackathon 3, Task 2.8. Version for the final submission, compiled 17 Dec 2026.

> **How to read this document.** Every number names its **split**, **metric** and **denominator**. Never put numbers from different rows side by side as if they were comparable.
> - "Validation" means the internal, formula-grouped Validation split of the Training data (473 samples). It was reused during development, so it is **not** an independent test.
> - "Test" means the official 352-sample test set. It was scored **once, locally, without formal authorisation**: the organisers have not answered our question about test-answer access.
> - **ORACLE** rows pick candidates using the truth. They are diagnostic upper bounds, not achievable predictions.
> - Anything we could not confirm from the research records is marked **待补充 (to be supplemented)**.
> - Detailed sources for every claim: [`evidence_index.md`](evidence_index.md) (待补充 if not yet uploaded), [`../03_RESULTS_AND_FIGURES/`](../03_RESULTS_AND_FIGURES/) and [`physical_constraints_inventory.md`](physical_constraints_inventory.md).

---

## 3.1 Scientific problem

**Input.** Each sample has
- one simulated high-angle annular dark-field (HAADF)-like STEM image: 256 × 256 px, about 0.05 Å/px, projected along the c axis of a 2D material;
- an official question text that contains the reduced chemical formula.

**Output.** The full periodic crystal: lattice vectors a, b, c and angles, the chemical species, the number of atoms in the cell, and the fractional coordinates of every atom.

**Why it is an inverse problem.** The image is a 2D projection. It contains:
- the in-plane periodicity;
- the projected column positions;
- column intensities that grow with atomic number (roughly ΣZ^p with p ≈ 1.7).

The image does **not** directly contain:
- atomic heights z;
- the order of atoms inside a projected column;
- the material thickness;
- the vacuum (cell length c).

**What is observed and what is inferred.**

| Quantity | Status |
|---|---|
| Projected column positions, in-plane lattice | observed (measured from the image) |
| Element of each column | inferred from intensity plus the formula constraint |
| z coordinates, layer order, thickness h, vacuum v, c | inferred from crystallographic templates and learned priors; **not** observable in the official simulator (see 3.3) |

**Why a single projection is not unique.** In the organisers' simulator, intensity depends only on x, y and the element. Two structures that differ only in z, or only in the order of different atoms within a column, give **identical** images (Figure 2: maximum image difference exactly 0). So the problem has no unique solution without prior knowledge, and we use crystallographic constraints plus a learned ranking to choose among plausible structures.

## 3.2 Dataset

Statistics recomputed by us on the Training split (3155 labelled cells). Source: `_facts/dataset_facts.md`; table at [`../03_RESULTS_AND_FIGURES/dataset_statistics.csv`](../03_RESULTS_AND_FIGURES/dataset_statistics.csv).

| Item | Value |
|---|---|
| Training structures (labelled) | 3155 |
| Official test samples | 352 (no truth is published in this repository) |
| Internal split of the Training data | 2209 Training / 473 Validation / 473 Internal, grouped by formula (no formula appears in two splits) |
| Elements present | 61 |
| Atoms per cell | 2–12, mean 5.11 (16,125 atoms in total) |
| Projected columns (tolerance 0.05 Å) | 12,317. Columns holding 1/2/3/4/5 atoms: 9011 / 2923 / 302 / 43 / 38 |
| Columns that mix different elements | 1,936 columns, spread over **1,011 cells** (cells with at least one mixed column) |
| Formulas whose cells come in more than one atom count | 166 of 1,996 formulas (563 cells) |
| Cells allowing a two-column repartition that changes ΣZ^1.7 by ≤ 5 % | 311 |
| Symmetry present in the 3155 cells (spglib) | 37 layer groups, 35 space groups, 16 plane groups |

The figure 3507 (= 3155 + 352) is a sum we computed. It is not stated in any official file. Figure 4 shows the complexity distributions.

## 3.3 Forward STEM physics

We checked the organisers' simulator (`jarvis_core` `STEMConv.simulate_surface`, as called by `render_A`) by reading the code and by running it ourselves.

- **Intensity.** I(r) = conv( Σ_e Z_e^1.7 · D_e , K ). Here D_e is the bilinear deposit of the atoms of element e onto the pixel grid. The probe K is a Gaussian (σ = 0.5 Å) plus 0.5 × a Lorentzian (γ = 0.5 Å), cut at 4γ; pixel size 0.05 Å.
- **z is unused.** Changing z changes the image by exactly 0.0. So ∂I/∂z = 0 for this simulator.
- **Same-element atoms in one column are not summed.** Because of duplicate-index assignment, 3 stacked Mo atoms give the same image as 1 Mo (max 569.278 in both cases). **Different** elements do add: Mo + S = 569.28 + 110.36 = 679.64.
- There is no 0–255 normalisation inside the simulator.

**Our calibration** (Training/Validation cells, known structures): exponents p = 1.7 and 1.8 are nearly indistinguishable (images differ by about 0.5 %). A forward fit reaches Pearson r = 0.962.

**Scope.** These are properties of the **official simplified simulator**. They must not be generalised to real STEM. In real microscopes, channelling, probe defocus and depth sectioning can carry some z information, and same-element atoms in one column do add intensity.

Figure 3 illustrates the forward model. Details: `forward_STEM_physics.md` (待补充 if not yet uploaded).

## 3.4 Inverse reconstruction (image → candidate structures; the "B3" front end)

The steps below run inside the frozen model; see `Final_Competition_Frozen/inference/infer_2209.py` and `runtime/00_baseline/`.

1. **Atomic-column detection.** Gaussian + Laplacian peak finding, then sub-pixel 2D Gaussian fits.
2. **Lattice detection.**
   - Autocorrelation and Fourier peaks provide seed bases; these are reduced and scored.
   - 14 plane groups are fitted: p1, p2, pm, pg, pmm, cm, cmm, p4, p4m, p6, p6m, p3, p31m, p3m1.
   - pmg, pgg and p4g are **not** searched, although 93, 31 and 27 of the 3155 cells have them.
   - Supercells are added via Hermite normal form (determinant 1–4).
3. **Element identification.** Column weights ∝ Z^1.7 (re-ranked with collapsed Z^1.8). Element permutations are only allowed if they keep the stoichiometry of the formula. Without the formula only 5/473 element assignments are correct, so the formula is essential.
4. **Crystallographic candidates.**
   - Source: a template library built from the 2209 Training structures — 306 templates, 150 Wyckoff classes, 34 layer groups, 32 space groups, 14 plane groups.
   - Templates are matched to each lattice by Gram-matrix error and area.
   - Atom positions come only from Wyckoff orbit operations, with a local search along Wyckoff-free parameters.
   - About 173 raw candidates are produced per image.
5. **Physics score B3.**
   - B3_score = R5 + 0.2·(bond_base − bond) + 0.1·(coord_base − coord).
   - R5 is a weighted sum of 10 cost terms: image fit, periodicity, multiplicity, prototype prior, lattice metric, area, bond, coordination, complexity, scattering.
   - The weights were chosen from 216 combinations on 50 Training control structures.
   - The 10 lowest-scoring candidates form the **Top-10**.

Lattice accuracy on Validation (473; not blind, because Validation was used during development): top-1 lattice correct 75.05 % for the B0 front end and **97.25 % for B3**.

## 3.5 Physical constraints (inventory A–M)

The full table is in [`physical_constraints_inventory.md`](physical_constraints_inventory.md). In short:

| ID | Constraint | Hard/soft | In final frozen model |
|---|---|---|---|
| A | Periodicity (in-plane periodic boundary conditions, minimum image) | hard | yes |
| B | Lattice geometry (unimodular match, Gram error < 0.045, HNF supercells) | hard gate + soft terms | yes |
| C | Composition (reduced formula, integer counts, ≤ 12 atoms) | hard + soft multiplicity prior | yes (requires the formula) |
| D | STEM scattering (Z^1.7 / Z^1.8 weights, probe, 0.05 Å/px) | soft | yes |
| E | Symmetry (plane / layer / space groups) | hard in template generation | yes, via templates; no symmetry re-check on the output |
| F | Wyckoff orbits / templates | hard | partly (orbit-completion branches are generated but never reach the Top-10) |
| G | Interatomic distances (d / (r_i + r_j), bond term) | soft | yes |
| H | Coordination | soft | yes |
| I | Element roles (equal-count permutations; outer/inner-layer chemistry features) | hard + soft | yes; F2 orbit reassignment is **not** included |
| J | Out-of-plane layer order | soft (templates + learned picker) | yes |
| K | Thickness h, vacuum v, c = h + v | hard relation; regressed values | yes (H3) |
| L | Forward-image consistency (fold RMSE, rendered nRMSE, Pearson) | soft | yes (picker features) |
| M | Learned priors (55 picker features, ExtraTrees heights) | soft | yes |

Not covered: individual ablations of each of the 55 features and of each constraint on the final model are **待补充**.

## 3.6 B3 + H3 (out-of-plane model)

**H3** predicts the thickness h and vacuum v of each candidate; then c = h + v and the template z values are rescaled to h.

| Item | Detail |
|---|---|
| Model | ExtraTreesRegressor, 75 trees, min_samples_leaf 2, random_state 34; median imputation |
| Training data | 1496 Training structures (formula folds 1–2) |
| Features | 146 composition/lattice/template features (11 numeric + 135 Wyckoff-class one-hot); **no image features** |
| Validation, 473 samples | c MAE 0.615 → 0.253 Å; strict hits 130 → 200; mean Cartesian RMSD over 458 registered 0.510 → 0.435 Å |

Limitation: these heights are **priors** learned from crystal chemistry, not measurements, because the simulator image carries no z information.

## 3.7 LightGBM 2209 candidate ranking (the final selector)

The LightGBM ranker was designed and trained by teammate **chuhui** (feature design, candidate dump, labels, training: `chuhui/picker_lgbm/` on the chuhui branch). It was then independently re-implemented and audited in Phase IX.

| Item | Value |
|---|---|
| Task | choose 1 of the B3 Top-10 candidates (arg-max of the score) |
| Objective | LambdaRank, NDCG@1 |
| Trees | 400 trees × 15 leaves |
| Other settings | learning rate 0.03, min_data_in_leaf 30, feature/bagging fraction 0.8, λ_L2 1, seed 0 |
| Training rows | ≈ 22,089 (2209 Training images × Top-10); inferred from the booster's root counts |
| Relevance labels | StructureMatcher normalised RMS < 0.03 / 0.06 / 0.1 / 0.2 / 0.5 → grades 5–1; unmatched = 0 (**dimensionless**) |
| Booster | `picker_lgbm.joblib`, sha256 `be8e8826…a8ac` |

**The 55 features**, by module:
- raw B3 terms (B3_rank, B3_score, R5, fit_rmse, image_term, scatter_term, k);
- forward check (fwd_nrmse, fwd_pearson);
- composition/structure statistics (h, c, layers, outer/inner-layer Z, electronegativity, radius, …);
- Training-library layer-order priors (cnt_sig_*, p_sig_*);
- within-image differences to rank 1 (`_d1`) and to the Top-10 minimum (`_dmin`), plus rank_in.

The full dictionary with exact definitions is [`feature_dictionary_55.csv`](feature_dictionary_55.csv) (待补充 if not yet uploaded; source `_facts/feature_dictionary_55.csv`). Four features are constant in the training table: scatter_term, cnt_sig_el, p_sig_el_d1, p_sig_el_dmin.

**Top features by split-gain share:** fit_rmse_d1 0.190, B3_rank 0.115, cnt_sig_col 0.107, p_sig_col_dmin 0.095, p_sig_col 0.066 (Figure 7c).

**Why it helps.** The B3 physics score sees the in-plane fit well but is nearly blind to stacking. The ranker combines image fit with learned layer-order and height priors. On Validation it re-picks 203/473 samples.

## 3.8 GNN candidate ranking (alternative; NOT in the frozen model)

- **Architecture.** A peak-graph attention network over 48 × 48 image tiles, plus a Set-transformer ranker (chuhui branch).
- **Training.** The final neural models were trained on all 3155 Training structures, **including Validation and Internal**. Their Validation numbers are therefore not held out.
- **Comparison claim.** The chuhui README states "GNN vs LightGBM 0.0417 vs 0.0420", but no committed log supports this. It is **UNVERIFIED** and must not be cited as a result.
- **Status.** The GNN was studied but is **not** part of the final model. Details: `GNN_candidate_ranking.md` (待补充 if not yet uploaded).

## 3.9 Results

### 3.9.1 Validation ablation (internal Validation 473; local Cartesian metric; not independent)

| Method | Registered / 473 | Mean RMSD (Å, registered) | Pooled (Å) | Strict hits / 473 | In final model |
|---|---:|---:|---:|---:|---|
| B3 | 458 | 0.510 | 0.812 | 130 | component |
| B3 + H3 | 458 | 0.435 | 0.774 | 200 | component |
| F2 orbit reassignment (on B3 + H3) | 458 | 0.308 | 0.626 | 210 | **no** |
| **B3 + H3 + LightGBM 2209** | 462 | **0.185** | 0.324 | **231** | **yes** |
| F2 on top of LightGBM | 462 | 0.185 | 0.324 | 231 | no (no gain) |
| ORACLE Top-10 (uses truth) | 467 | 0.144 | — | 261 | diagnostic |
| ORACLE extended pool (uses truth) | 468 | 0.099 | — | 351 | diagnostic |

- **Paired comparison** on the 457 samples registered by both models: B3 + H3 0.436 → LightGBM 0.186 Å, a **57.3 %** reduction. 144 samples improved and 49 got worse; 37 strict hits were rescued and 6 lost.
- **Training 800 strict OOF** (different split, so do not mix with the table above): B3 top-1 305 strict hits (mean 0.450 Å); independently retrained 2209 replica 359 (0.161 Å); ORACLE Top-10 437 (0.128 Å).

Figure 6 and [`../03_RESULTS_AND_FIGURES/master_metrics.csv`](../03_RESULTS_AND_FIGURES/master_metrics.csv) contain these numbers.

### 3.9.2 Official test (352): single local evaluation, not formally authorised

**Disclosure.** The organisers have **not** replied to our question about access to the test answers, so this evaluation is **not officially authorised**.
- We ran it **once**, with a pre-registered script (`score_once.py`; hashes in `PREREGISTRATION.json`), after the model and predictions were frozen.
- The results were not used for training, model selection or threshold tuning.
- **Historical contamination is disclosed:** earlier team runs on the chuhui branch had evaluated official-test outputs. See [`../01_COMPETITION_SUBMISSION/audit/`](../01_COMPETITION_SUBMISSION/audit/).

| Metric | Value | Denominator | Unit |
|---|---:|---:|---|
| Valid predictions | 352 | 352 | count |
| Exact cell composition | 345 | 352 | count |
| Lattice MAE a / b / c | 0.186 / 0.216 / 0.244 | 352 | Å |
| Lattice MAE γ | 1.03 | 352 | degree |
| JARVIS StructureMatcher: matched | 343 (97.4 %) | 352 | count |
| JARVIS StructureMatcher: normalised RMS, mean over matched | **0.0389** | 343 | **dimensionless (not Å)** |
| Cartesian RMSD: mean / atom-pooled / median | 0.173 / 0.297 / 0.115 | 343 registered | Å |
| Cartesian in-plane xy / out-of-plane z (mean) | 0.038 / 0.153 | 343 registered | Å |
| Strict hits (Cartesian RMSD < 0.1 Å, matched) | 160 (45.5 %) | 352 | count |
| RMSD > 0.5 Å / > 1 Å | 22 / 5 | 343 registered | count |
| Not registered | 9 | 352 | count |

RMSD bins over 352: < 0.05 Å: 77; 0.05–0.1: 83; 0.1–0.2: 100; 0.2–0.5: 61; 0.5–1: 17; > 1: 5; unregistered: 9 (Figure 9).

**Correct ways to state these results:**
- 45.5 % of test structures (160/352) are reconstructed with Cartesian RMSD < 0.1 Å.
- The mean Cartesian RMSD is 0.173 Å over the 343 registered structures; it is not an error over all 352.
- The out-of-plane error (z, 0.153 Å) is about 4× the in-plane error (xy, 0.038 Å) (Figure 10).

**Public baseline.** MicroscopyGPT (team AtomGPT) reports RMSE 0.1098 on c2db_stem. Its metric definition, matched set and permission to use the formula may differ from ours, so **a like-for-like comparison is not possible** and we make no ranking claim.

### 3.9.3 Failure mechanisms and identifiability (IX-F post-test diagnostic)

**Selection.** After the frozen evaluation we analysed 31 failure cases. They are **not** a random sample: all 22 cases with RMSD > 0.5 Å and all 9 unregistered cases. We also analysed 10 successful controls. All labels are post-test **diagnostic** labels and were never used to change the model.

| Failure class | Count / 31 |
|---|---:|
| Generation: continuous parameters (h, v, z) | 12 |
| Generation: prototype or orbit roles missing | 9 |
| Generation: layer order missing | 3 |
| Generation: lattice / cell basis missing | 2 |
| Selection (a strict-hit candidate was in the Top-10 but not picked) | 2 |
| Evaluator correspondence (equivalent structure, primitive vs supercell, not registered) | 3 |

**Projection identifiability** (same 31 cases):
- **projection-degenerate**: 14 (the truth and the prediction give near-identical simulated images);
- **information present** (model limitation): 12;
- **inconclusive**: 3;
- **no image frame available**: 2.

Only **4/31** cases had a strict-hit candidate anywhere in the pool (ORACLE; all inside the Top-10).

**Strict vs approximate non-identifiability.**
- **Strict.** For the official simulator, z and the stacking of same-element atoms are *provably* invisible (∂I/∂z = 0, duplicate-index deposit). Figure 2 shows this with exact zero image difference on a Training structure.
- **Approximate.** The 14 "projection-degenerate" failures are an *empirical* classification: image differences below a noise-based threshold in a common tile. They are **not** each a mathematical proof.
- **Not all failures are unrecoverable.** 12 cases had distinguishing information in the image.

**Physical tags** (one case can carry several): thickness-only 10; column stacking 7; light-element columns 7; cell size 7; beam multiplicity 2; in-plane registry 1.

Figure 11 shows these statistics. Figure 7d shows one **internal Validation** case (no test truth images are published).

## 3.10 Scientific contributions (stated with their evidence)

1. A complete physics-guided pipeline from a single projection to a full 3D periodic crystal, which keeps crystallographic validity (lattice, Wyckoff orbits, stoichiometry) **by construction**.
2. A quantified demonstration that a learned ranker over physically generated candidates reduces mean Cartesian error by 57.3 % relative to the physics ranking alone (Validation, paired, 457 samples).
3. A verified characterisation of the official simulator's identifiability: z and same-element stacking are strictly invisible. This explains why out-of-plane errors dominate (test: z 0.153 Å vs xy 0.038 Å over registered structures).
4. A transparent integrity protocol: pre-registered single test evaluation, disclosure of historical test contamination, and frozen model hashes.

## 3.11 Limitations

- The reduced formula is taken from the question text; whether the organisers permit this is **unconfirmed**.
- Validation was reused across development, so Validation numbers are optimistic.
- The test evaluation is local, single-run and not formally authorised.
- Heights come from priors rather than image evidence.
- pmg, pgg and p4g plane groups are not searched.
- The 55-feature and per-constraint ablations are 待补充.
- The xgboost licence file is missing from the vendored dependencies of the frozen archive (noted for compliance).
- Results apply to the official simplified simulator, not to experimental STEM.

## 3.12 Timeline (summary)

| Phases | Work |
|---|---|
| I–V | data audit, forward physics, image front end, B0 → B3 |
| VI | H3 thickness model |
| VII–VIII | ML2/ML400/ML800 rankers and F2/F3 refinements (not adopted) |
| chuhui branch | LightGBM 2209 picker and GNN study |
| IX | independent reproduction and audit |
| IX-D | freeze |
| IX-E | single test evaluation |
| IX-F | failure analysis |
| X | this package |

The detailed timeline is in `research_timeline.md` (待补充 if not yet uploaded).

## Figures

Captions are in [`../03_RESULTS_AND_FIGURES/figure_captions/`](../03_RESULTS_AND_FIGURES/figure_captions/).

| Figure | File (`../03_RESULTS_AND_FIGURES/figures/`) | Topic |
|---|---|---|
| F01 | `F01_workflow` | Workflow of the frozen model (report Figure 1) |
| F02 | `F02_projection_nonuniqueness` | Different heights, identical simulated images (report Figure 2) |
| F03 | `F03_forward_STEM_physics` | Forward model of the official simulator |
| F04 | `F04_dataset_complexity` | Dataset complexity (Training 3155) |
| F05 | `F05_physical_constraints` | Physical and crystallographic constraints |
| F06 | `F06_validation_ablation` | Validation ablation per pipeline stage |
| F07 | `F07_machine_learning_enhancement` | H3 regression, LightGBM paired gains, feature importance, case #110 |
| F08 | `F08_official_test_performance` | Official test aggregate metrics |
| F09 | `F09_test_error_distribution` | Test RMSD distribution |
| F10 | `F10_inplane_vs_outofplane_error` | In-plane vs out-of-plane error |
| F11 | `F11_failure_mechanisms` | Failure mechanisms of 31 selected cases |
| F12 | `F12_training800_OOF_ranking` | Training-800 out-of-fold ranking check |
