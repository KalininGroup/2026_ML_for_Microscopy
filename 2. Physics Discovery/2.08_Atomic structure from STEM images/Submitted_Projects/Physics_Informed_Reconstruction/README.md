# Physics-Informed Machine Learning for Three-Dimensional Crystal Structure Reconstruction from STEM Images

**Team CrystalForge · PhysSTEM-Recon · ML for Microscopy Hackathon 3, Task 2.8**

Xiaoyu Zhao, Zhengliang Lin, Chenchuhui Hu, Jianxiang Zhang, Qianyi Tan, Shaoming Pan

> *Physics constrains what is possible; machine learning identifies what is most probable.*

## Final deliverables
| Item | Location |
|---|---|
| Two-page report (PDF) | [`FINAL_SUBMISSION/00_FINAL_DELIVERABLES/CrystalForge_Submission_Report.pdf`](FINAL_SUBMISSION/00_FINAL_DELIVERABLES/CrystalForge_Submission_Report.pdf) (Word version alongside) |
| Slides | [`FINAL_SUBMISSION/00_FINAL_DELIVERABLES/PhysSTEM_Recon_Slides_v4.pptx`](FINAL_SUBMISSION/00_FINAL_DELIVERABLES/PhysSTEM_Recon_Slides_v4.pptx) |
| Two-minute video (128 MB, too large for git) | [Release `physstem-recon-final-v1` → `Team_CrystalForge_Video.mov`](https://github.com/zhaoxiaoyu00001/stem-2-8-reconstruction/releases/download/physstem-recon-final-v1/Team_CrystalForge_Video.mov) |
| Frozen model (weights, template library, inference code) | [Release asset `Final_Competition_Frozen.zip`](https://github.com/zhaoxiaoyu00001/stem-2-8-reconstruction/releases/download/physstem-recon-final-v1/Final_Competition_Frozen.zip), sha256 `6170c6c7…e607` |
| Submitted predictions | [`FINAL_SUBMISSION/01_COMPETITION_SUBMISSION/predictions/`](FINAL_SUBMISSION/01_COMPETITION_SUBMISSION/predictions/) |
| Run / reproduce | [`FINAL_SUBMISSION/01_COMPETITION_SUBMISSION/README.md`](FINAL_SUBMISSION/01_COMPETITION_SUBMISSION/README.md) |
| Full research documentation | [`FINAL_SUBMISSION/START_HERE.md`](FINAL_SUBMISSION/START_HERE.md) |

## Method in one paragraph
The input is one simulated STEM image (256 × 256 px, ~0.05 Å/px, projection along [001]) and the reduced formula given in the question. The output is a complete periodic crystal (POSCAR). The frozen model has three stages.
- **B3** builds physically admissible candidates. It finds the lattice, the atomic columns and the elements (from Z-contrast under the stoichiometry), and fills whole Wyckoff orbits from 306 crystallographic templates. A physics score keeps the 10 best candidates.
- **H3** (ExtraTrees) predicts slab thickness h and vacuum v, with c = h + v.
- **LightGBM** (LambdaRank, 55 physical features) picks one of the ten.

The models never generate a crystal: they complete and rank physics candidates.

## Reproduce the submitted predictions (macOS x86_64, verified bit-identical)
```bash
PYARROW_PY=/path/to/python-with-pyarrow>=20 \
bash FINAL_SUBMISSION/01_COMPETITION_SUBMISSION/run_inference/run_inference.sh /path/to/test-00000-of-00001.parquet physstem_run
```
The script downloads the frozen Release archive, verifies its hash and all 143 file hashes, and extracts only `id`, `question` and `image`. It then runs inference and writes and validates `submission.csv.zip`. The expected inner-CSV sha256 is `7395c355…750b`.

## Figures (12 kept, numbered)
All figures are in [`FINAL_SUBMISSION/03_RESULTS_AND_FIGURES/figures/`](FINAL_SUBMISSION/03_RESULTS_AND_FIGURES/figures/) as PNG and PDF. Captions are in `figure_captions/` and the data behind each figure in `source_data/` (F07 and F12: `machine_learning/source_data/`). No figure shows official-test ground truth.

| # | Figure | What it shows | Physical meaning |
|---|---|---|---|
| F01 | [Workflow](FINAL_SUBMISSION/03_RESULTS_AND_FIGURES/figures/F01_workflow.png) | B3 → H3 → LightGBM pipeline (report Figure 1) | Physics (periodicity, Z-contrast, stoichiometry, Wyckoff symmetry) defines the admissible structures. Learning only fills in what the image cannot determine (heights) and chooses among candidates. |
| F02 | [Projection non-uniqueness](FINAL_SUBMISSION/03_RESULTS_AND_FIGURES/figures/F02_projection_nonuniqueness.png) | A Training MoSSe structure, the same structure with thickness ×1.40, and with Mo moved 1 Å along z. Cartesian RMSD between them is up to 0.53 Å, yet the simulated images are pixel-identical (report Figure 2). | The official simulator uses only projected x, y (∂I/∂z = 0). Atomic heights are therefore strictly unidentifiable from the image and must come from crystallographic and chemical priors. This is a property of the simplified simulator; real STEM can carry partial depth information. |
| F03 | [Forward STEM physics](FINAL_SUBMISSION/03_RESULTS_AND_FIGURES/figures/F03_forward_STEM_physics.png) | Structure → column weights ΣZ^1.7 → Gaussian + Lorentzian probe → simulated image | Column brightness grows roughly as Z^1.7, so heavy atoms dominate and light atoms are faint. Different elements in one column add, but same-element atoms are deposited once. This is the basis of element assignment and of its ambiguities. |
| F04 | [Dataset complexity](FINAL_SUBMISSION/03_RESULTS_AND_FIGURES/figures/F04_dataset_complexity.png) | 61 elements; 2–12 atoms per cell; 12,317 projected columns, of which 1,936 mix elements; formula non-uniqueness | Many columns hold several atoms or several elements, and one formula can map to different cells. The inverse problem is ill-posed before any modelling. |
| F05 | [Physical constraints](FINAL_SUBMISSION/03_RESULTS_AND_FIGURES/figures/F05_physical_constraints.png) | Periodicity and lattice, layer order and Wyckoff roles, slab thickness h vs vacuum v, interatomic distances vs covalent radii (Training structure) | These are the constraints that make every candidate periodic, stoichiometric and chemically reasonable by construction (inventory A–M in `02_RESEARCH_KNOWLEDGE_BASE/physical_constraints_inventory.md`). |
| F06 | [Validation ablation](FINAL_SUBMISSION/03_RESULTS_AND_FIGURES/figures/F06_validation_ablation.png) | Mean Cartesian RMSD and strict hits per stage: B3 0.510 → B3+H3 0.435 → LightGBM 0.185 Å; ORACLE bars use the truth | Each physics/learning stage removes a distinct error source. The ORACLE Top-10 (0.144 Å) shows that the remaining error lies mostly in the candidates, not in the ranking. *Internal Validation 473, reused in development.* |
| F07 | [Machine-learning enhancement](FINAL_SUBMISSION/03_RESULTS_AND_FIGURES/figures/F07_machine_learning_enhancement.png) | (a) H3: c MAE 0.615 → 0.253 Å, h 0.564 → 0.344 Å; (b) paired RMSD 0.436 → 0.186 Å (−57.3 %, N = 457; 144 better / 49 worse / 264 unchanged); (c) top-15 feature gains; (d) case #110 | Learning adds out-of-plane information that the projection lacks. Thickness and layer heights come from crystal-chemical regularities. The most-used features are image-fit residuals, the physics rank and column-stacking priors. In case #110 the gain comes from the outer Ti layer heights (±2.83 → ±2.41 Å; truth ±2.42 Å), not from element occupancy or layer order. Feature importance is not causal. |
| F08 | [Official test performance](FINAL_SUBMISSION/03_RESULTS_AND_FIGURES/figures/F08_official_test_performance.png) | Lattice MAE a/b/c 0.186/0.216/0.244 Å; coverage (352 valid, 343 matched); Cartesian RMSD 0.173 (mean) / 0.115 (median) / 0.297 Å (atom-pooled) over 343 registered | The in-plane lattice is recovered to well under 0.3 Å. The JARVIS StructureMatcher distance is 0.0389 (dimensionless) over 343 matched structures. *Single local evaluation, not formally authorised.* |
| F09 | [Test error distribution](FINAL_SUBMISSION/03_RESULTS_AND_FIGURES/figures/F09_test_error_distribution.png) | RMSD bins over all 352: 77 / 83 / 100 / 61 / 17 / 5, plus 9 unregistered | 160/352 (45.5 %) are below 0.1 Å. The tail and the unregistered structures are the cases analysed in F11. |
| F10 | [In-plane vs out-of-plane error](FINAL_SUBMISSION/03_RESULTS_AND_FIGURES/figures/F10_inplane_vs_outofplane_error.png) | xy 0.038 Å vs z 0.153 Å (mean over 343 registered) | The out-of-plane error is about 4× the in-plane error, exactly where the image carries no information (F02). This confirms the identifiability analysis. |
| F11 | [Failure mechanisms](FINAL_SUBMISSION/03_RESULTS_AND_FIGURES/figures/F11_failure_mechanisms.png) | 31 selected worst test cases: 26 generation, 2 selection, 3 evaluator failures; 14 projection-degenerate, 12 with unused image information | Most failures arise because the right structure was never generated, not because it was mis-ranked. About half are consistent with projection ambiguity. *Non-random, post-test diagnostic; not used to change the model.* |
| F12 | [Training-800 OOF ranking](FINAL_SUBMISSION/03_RESULTS_AND_FIGURES/figures/F12_training800_OOF_ranking.png) | Strict out-of-fold check on 800 Training images: mean 0.450 → 0.161 Å, strict hits 305 → 359/800 | An independent check that learned ranking generalises across formula folds. This experiment is separate from the Validation numbers. |

**Metrics.** Cartesian RMSD is our local metric in Å (frozen `cartesian.py`), averaged over *registered* structures. The JARVIS StructureMatcher distance is dimensionless. A strict hit is a matched structure with RMSD < 0.1 Å, counted over all samples.

## Data use and integrity
- Internal Validation (473, formula-grouped) was reused during development, so it is not an independent test.
- The frozen test predictions were scored **once, locally**, with a pre-registered script. The organisers have not confirmed permission to access the test answers or to use the supplied formula, so the local evaluation is **not formally authorised**.
- Earlier model selection received official-test feedback, so the test results are not an unbiased independent estimate.
- No official ranking is claimed.
- Details: [`FINAL_SUBMISSION/01_COMPETITION_SUBMISSION/audit/`](FINAL_SUBMISSION/01_COMPETITION_SUBMISSION/audit/) and [`FINAL_SUBMISSION/CLAUDE_READ_FIRST.md`](FINAL_SUBMISSION/CLAUDE_READ_FIRST.md).
- No official test truth, per-sample test errors or raw competition data are included.

## Repository layout (branch `final-submission`)
| Folder | Contents |
|---|---|
| `FINAL_SUBMISSION/00_FINAL_DELIVERABLES/` | Report (PDF, DOCX) and slides; the video is on the Release |
| `FINAL_SUBMISSION/01_COMPETITION_SUBMISSION/` | Predictions, inference and training code, environment, hashes, audits |
| `FINAL_SUBMISSION/02_RESEARCH_KNOWLEDGE_BASE/` | `MASTER_RESEARCH_REPORT.md`, constraints inventory, contributions, 55-feature dictionary |
| `FINAL_SUBMISSION/03_RESULTS_AND_FIGURES/` | Figures F01–F12, captions, source data, metric tables |
| `FINAL_SUBMISSION/04_…`, `05_…` | Writing and presentation kits used to prepare the deliverables |

The earlier B3 + H3 release (v1.0.0) remains on the `main` branch and under Release `b3-h3-v1.0.0`. It is not the final model.

## Licence
See [LICENSE](LICENSE). NIST components keep their original notice.
