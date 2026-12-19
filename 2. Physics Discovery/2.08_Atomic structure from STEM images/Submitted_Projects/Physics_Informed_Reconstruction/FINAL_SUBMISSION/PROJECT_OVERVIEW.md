# PhysSTEM-Recon — project overview (one page)

**Task.** ML for Microscopy Hackathon 3, Task 2.8: reconstruct a full periodic 3D crystal (lattice, species, atom count, fractional coordinates) from one simulated STEM image and the reduced formula in the question text.

**Key physics.** In the official simulator, intensity = Σ_e Z_e^1.7 × (atom deposit of element e), convolved with a Gaussian + Lorentzian probe.
- The intensity does **not** depend on atomic height z.
- Same-element atoms in one column are counted once.

So out-of-plane structure is not identifiable from the image (Figure 2) and must come from crystallographic priors.

**Final frozen model.** B3 → H3 → LightGBM 2209.
- **B3:** physics-guided candidates — lattice + columns + Z-weighted elements + Wyckoff templates from 2209 Training structures + physics score; Top-10 kept.
- **H3:** ExtraTrees thickness/vacuum.
- **LightGBM 2209:** LambdaRank over the Top-10 with 55 features; ranker by teammate chuhui.

Studied but not adopted: F2/F3 refinements, ML2/ML400/ML800, GNN/Set/CNN rankers.

**Results.** Never mix the rows below.

| Split | Key numbers |
|---|---|
| Internal Validation 473 (reused; not independent) | mean Cartesian RMSD 0.510 (B3) → 0.435 (B3 + H3) → **0.185 Å** (final), over the registered sets; strict hits 130 → 200 → **231**; paired −57.3 % |
| Official test 352 (single local run; **not formally authorised**) | **160/352 (45.5 %)** with RMSD < 0.1 Å; StructureMatcher 0.0389 (dimensionless, 343 matched); mean 0.173 Å over 343 registered; z 0.153 Å vs xy 0.038 Å |
| IX-F failures (31 worst cases, non-random; diagnostic) | 26 generation, 2 selection, 3 evaluator; 14 empirically projection-degenerate, 12 with unused image information |

**Where things are.**

| What | Location |
|---|---|
| Submission | `01_COMPETITION_SUBMISSION/` |
| Knowledge base | `02_RESEARCH_KNOWLEDGE_BASE/` (start with `MASTER_RESEARCH_REPORT.md`) |
| Figures and tables | `03_RESULTS_AND_FIGURES/` |
| Report kit | `04_REPORT_WRITING_KIT/` |
| Slides and video kit | `05_SLIDES_AND_VIDEO_KIT/` |
| Team | `06_TEAM_COLLABORATION/` |
| Integrity | `07_SCIENTIFIC_INTEGRITY/` |

**Weights:** Release `physstem-recon-final-v1` (`Final_Competition_Frozen.zip`, sha256 6170c6c7…e607).

**Integrity.**
- Organisers have not replied about test-answer access.
- Historical official-test feedback on the chuhui branch is disclosed.
- Permission to use the formula from the question text is unconfirmed.
- No test truth or per-sample test error is published.
