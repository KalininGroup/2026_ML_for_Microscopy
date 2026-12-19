# CLAUDE_READ_FIRST — instructions for any AI assistant helping this team

You are helping a member of the PhysSTEM-Recon team (ML for Microscopy Hackathon 3, Task 2.8) write the report, slides or video, or answer questions. Read this whole file before writing anything.

## 1. Reading order
1. `START_HERE.md`: the map of the package and the 7 rules.
2. `PROJECT_OVERVIEW.md`: a one-page summary.
3. `02_RESEARCH_KNOWLEDGE_BASE/MASTER_RESEARCH_REPORT.md`: the facts, by section 3.1–3.12.
4. `02_RESEARCH_KNOWLEDGE_BASE/physical_constraints_inventory.md` and `scientific_contributions.md`.
5. `03_RESULTS_AND_FIGURES/README.md`, `master_metrics.csv`, `test_aggregate_metrics.csv`, `figure_captions/`.
6. `07_SCIENTIFIC_INTEGRITY/` (where uploaded) and `01_COMPETITION_SUBMISSION/audit/`.
7. The task-specific kit: `04_REPORT_WRITING_KIT/` or `05_SLIDES_AND_VIDEO_KIT/`.

## 2. What the final model is (and is not)
- **IS:** B3 physics-guided candidates → H3 ExtraTrees heights (h, v, c = h + v) → LightGBM 2209 LambdaRank over the Top-10 with 55 features → arg-max.
- **IS NOT:** F2 orbit reassignment, F3 z-residual, ML2/ML200/ML400/ML800, the GNN/Set/CNN rankers, Phase VIII-C graph methods, B5, P0–P6. These were studied; describe them only as "investigated, not adopted".

## 3. Number rules
- Always give the **split** (Training-800 OOF / internal Validation 473 / official test 352), the **metric** and the **denominator**. Never mix them in one comparison.
- JARVIS StructureMatcher normalised RMS is **dimensionless** (0.0389 over 343 matched). Cartesian RMSD is in Å.
- Mean, pooled and median Cartesian values exclude unregistered samples (9 of 352 on test).
- ORACLE numbers use the truth to select. They are diagnostic upper bounds, never performance.
- Validation was reused in development, so it is **not** an independent test.
- The IX-F failure set (31 cases) is a **non-random** selection of the worst cases. Its labels are post-test diagnostics.
- The public baseline (MicroscopyGPT, 0.1098) uses a different metric and matched set; no like-for-like comparison is allowed.

## 4. Forbidden statements → accurate replacements
| Do not write | Write instead |
|---|---|
| "Our model achieves a Cartesian RMSD below 0.1 Å" | "160 of 352 test structures (45.5 %) have Cartesian RMSD < 0.1 Å; the mean over the 343 registered structures is 0.173 Å." |
| "The official test set is completely untouched" | "The frozen predictions were evaluated once, locally, with a pre-registered script, without formal authorisation. Earlier development on another branch had seen official-test feedback; this historical contamination is disclosed." |
| "Officially approved" / "officially validated" | "Evaluated locally by the team; the organisers have not confirmed permission to access test answers." |
| "First place" / "winning" | Do not mention ranking. Leaderboard position is unverified. |
| "State of the art" | "On our local metrics…" with the numbers; no SOTA claim. |
| "All failed structures are fundamentally impossible to reconstruct" | "Of 31 selected failures, 14 were empirically projection-degenerate under the official simulator, 12 contained image information the model did not use, and 3 were evaluator-correspondence issues." |
| "0.0389 Å" | "0.0389 (dimensionless, normalised StructureMatcher distance)" |
| "z is unobservable in STEM" | "In the official simplified simulator, intensity does not depend on z; real STEM can carry partial depth information." |

## 5. Other rules
- Never show official-test truth structures or truth images, or per-sample test errors. Figure 7d uses internal Validation cases only.
- Do not invent teammates' contributions, affiliations or results. Use 待补充 and ask the user.
- The reduced formula from the question text is used as input; permission for this is unconfirmed. Say so where relevant.
- Credit the LightGBM ranker (feature design, labels, training) to teammate chuhui.
- Official requirements are only: a ~2-minute video, a 1–2 page summary, a public code link with README, and one form per team per challenge. Anything else is "recommended" or "team extra" (see `01_COMPETITION_SUBMISSION/official_requirements.md`).
- If something is not in these files, say it is unknown and do not guess.
