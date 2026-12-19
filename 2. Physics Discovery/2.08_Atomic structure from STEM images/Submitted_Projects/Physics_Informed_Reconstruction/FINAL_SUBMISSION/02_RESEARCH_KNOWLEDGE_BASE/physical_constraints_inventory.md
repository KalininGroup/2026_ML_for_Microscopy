# Physical constraints inventory (A–M)

> Part of PhysSTEM-Recon. Each constraint says whether it is in the **final frozen model** (B3 → H3 → LightGBM 2209). The full per-constraint table (principle, expression, code path:line, hard/soft, stage, validation with denominators, limitations) is [`../03_RESULTS_AND_FIGURES/physical_constraints.csv`](../03_RESULTS_AND_FIGURES/physical_constraints.csv). Figure 5 illustrates the constraints on a Training structure. Code paths are relative to `Final_Competition_Frozen/runtime/` unless they are given in full.


Full per-constraint fields (principle, expression, implementation, code path:line, hard/soft, stage, role, validation with numbers and denominators, limitations, IN_FINAL_FROZEN_MODEL) are in `physical_constraints.csv` (13 rows). This file is the readable summary. Scope of all numbers: Validation 473 (formula-grouped; local Cartesian proxy; reduced formula known) unless stated. Final frozen model = B3 candidates + H3 ExtraTrees heights + LightGBM 2209 picker (Top-10). Paths relative to `Task_2.8/`; B = `Final_Competition_Frozen/runtime/00_baseline`.

| ID | Constraint | Hard/soft | Stage | In final frozen model | Key code |
|---|---|---|---|---|---|
| A | Periodicity (in-plane PBC, minimum image, c non-periodic) | hard | front end, generation, scoring | yes | `B/imaging.py:12,53-62`; `B/template.py:36-39`; `B/geometry.py:5-13` |
| B | Lattice geometry (unimodular match, Gram err <.045, area scaling, HNF supercells n<=4) | hard gate + soft metric/area terms (w=7, 3.15) | front end, generation, score | yes | `B/blind_solver.py:11-44`; `B/joint_candidate_generator.py:25-30,66-79`; `B/weights.json` |
| C | Composition (reduced formula, integer counts, multiplicity k<=12 atoms) | hard (stoichiometry) + soft k prior (w=.6) | input, generation | yes (requires formula) | `infer_2209.py:69-74`; `B/joint_candidate_generator.py:50-62`; `B/solver.py:5-24` |
| D | STEM scattering (Z^1.8 collapsed weights, Z^1.7 in solver, mixed probe, 0.05 A/px) | soft | front end, generation, score | yes | `B/imaging.py:10-11`; `B/scattering_model_v2.py:13-20`; `B/joint_candidate_generator.py:39-49` |
| E | Symmetry (plane/layer/space groups) | hard in template generation; soft in selection | front-end fit, template instantiation | yes (via templates; no output symmetry re-check) | `B/blind_solver.py:45-104`; `B/template.py:27-35`; `B/geometry.py:15-24` |
| F | Wyckoff orbits / templates | hard (positions only from orbit ops) | generation | partly (orbit completion and weak-column branches are generated but masked from B3 Top-10) | `B/template.py:27-35`; `B/build.py:20-31`; `B/wyckoff_orbit_completion.py:3-10`; `B/joint_candidate_ranking.py:22,32` |
| G | Interatomic distances (R=d/(r_i+r_j), bond term, overlap penalty) | soft (hard 0.2 A reject only in ML2 `pool.py:30-33`, not on frozen path) | score | yes (soft) | `B/complete_structure_generator.py:5-18`; `B/physics.py:9-17` |
| H | Coordination (CN at R<1.25, median 2.0) | soft (w=.1) | score | yes | `B/complete_structure_generator.py:5-8,14` |
| I | Element roles (equal-count permutations over role letters; outer/inner chemistry features) | hard (composition-consistent) + soft | generation, picker | yes; F2 orbit reassignment NO | `B/joint_candidate_generator.py:50-62`; `B/template.py:18-26`; `infer_2209.py:41-63` |
| J | Out-of-plane layer order | soft (template z + learned picker) | generation, picker | yes | `B/complete_structure_generator.py:9-18`; `infer_2209.py:41-63` |
| K | Thickness h, vacuum v, c=h+v | hard relation, soft regressed values | H3 | yes | `Final_Competition_Frozen/runtime/thickness.py:8-26`; `.../10_ML2_candidate_pool/pool.py:14-21`; `infer_2209.py:75-80` |
| L | Forward-image consistency (fold RMSE; JARVIS render nRMSE, Pearson) | soft | generation, picker features | yes | `B/joint_candidate_generator.py:39-49`; `.../16_learned_picker/forward_check.py:22-35` |
| M | Learned features (k/prototype/CN priors; 55 picker features; ET heights) | soft | H3, picker | yes | `.../16_learned_picker/features.json`; `infer_2209.py:36-67` |

## E. Symmetry group counts (do not mix three different counts)
1. Used by the final model library (`B/lib.json`, `B/models/f3.pkl`, 2209 Training structures): 306 templates, 150 Wyckoff-key classes, **34 layer groups, 32 space groups, 14 plane groups**, 5 lattice-metric classes.
2. Present in the full 3155 labelled export (spglib recommended settings, `04B2_crystallographic_symmetry_analysis/*_sample_labels.csv`): **37 layer groups, 35 space groups, 16 plane groups** (chemical mode; 15 anonymous). Per split train 34/32/14, validation 29/29/14, internal 30/29/15 (layer/space/plane).
3. Searched by the front end: 14 plane groups (p1,p2,pm,pg,pmm,cm,cmm,p4,p4m,p6,p6m,p3,p31m,p3m1); pmg, pgg, p4g are absent although present in the data (93, 31, 27 of 3155). Theoretical totals 80 layer groups, 17 plane groups.
Layer group stable across six tolerances for only 1197/3155; top-5/10/20 layer groups cover 59.08/84.03/96.61 % (`04B2.../checkpoint2.md:3`).

## Key validation numbers per constraint (denominators)
- Lattice Top-1 (473): B0 75.05 % -> B1 96.83 % -> B3 97.25 %; atom-count match B3 90.27 %; 2D element (global-origin) hits B0 56.9 % -> B3 84.1 % (398/473) (`Hackathon_2.8_CS_Handoff_v1/10_Experiment_Results/Phase_V_Checkpoint_3B/README.md`, `model_comparison.csv`).
- Physical-score ablation (473, same file): R0 image-only strict-under-0.1 A 14.8 % ... R4 16.5 % -> R5 (adds bond, coordination, complexity, scatter) 23.0 % (valid 3D 72.9 -> 86.3 %) -> B3 27.5 % (130/473).
- Formula-free control: 5/473 element hits (formula is essential; permission unconfirmed).
- H3: c MAE 0.615 -> 0.253 A; strict hits 130 -> 200/473.
- Learned picker: mean 0.4354 A (458 registered) -> 0.1853 A (462); strict 200 -> 231/473; >1 A cases 79 -> 12.
- Layer order: 71 of 79 B3+H3 cases >1 A have order inversions; z error 0.382 A vs xy 0.0999 A (B3+H3), 0.152 vs 0.0565 A (LightGBM).
- Rate of stacking improvements not in final model: F2 0.4354 -> 0.3083 A (458); Phase VIII-C local-environment roles: 2 of 45 improved (not robust); F3 z-residual 0.1863 vs 0.1853 A (worse).

## Caveats
- Constraint "hard/soft" classification is from code reading: nothing enforces layer-group symmetry or minimum distance on the final output structure in `infer_2209.py`.
- Per-feature ablation of the picker's 55 features and of individual constraints on the final model: UNVERIFIED / 待补充.
- Validation reused in development; no figure here is an independent test.
