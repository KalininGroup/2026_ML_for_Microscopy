# Scientific contributions of PhysSTEM-Recon

Each contribution is listed with the evidence for it and its limits. Use the wording below in reports and slides. Do **not** use stronger wording; see `../07_SCIENTIFIC_INTEGRITY/unsupported_claims.md`.

## C1. Physics-guided generation of valid 3D crystals from a single projection
- **What:** the image front end (column detection, lattice detection, 14 plane groups) plus the formula constraint produce candidate structures, using Wyckoff templates from a 2209-structure Training library (306 templates). Every candidate is periodic, stoichiometric and built from crystallographic orbits *by construction*.
- **Evidence:** Validation 473: top-1 lattice correct in 97.25 % (B3) vs 75.05 % (B0). The candidate pool contains a strict-hit structure (RMSD < 0.1 Å) for 351/473 (ORACLE, uses truth; diagnostic only).
- **Limits:** Validation was reused during development. pmg, pgg and p4g are not searched. The reduced formula is required, and permission to use it is unconfirmed.

## C2. Learned ranking over physically generated candidates
- **What:** LightGBM LambdaRank on 55 physical/crystallographic features chooses among the B3 Top-10. It was designed and trained by teammate chuhui and independently re-implemented and audited in Phase IX.
- **Evidence:** Validation, paired on 457 registered samples: mean Cartesian RMSD 0.436 → 0.186 Å (−57.3 %); strict hits 200 → 231 of 473. Training-800 strict OOF: the retrained replica reaches 359 strict hits vs 305 for the physics top-1.
- **Limits:** Validation is not independent. Per-feature ablation is 待补充.

## C3. Out-of-plane structure as a learned crystal-chemical prior (H3)
- **What:** an ExtraTrees model predicts thickness and vacuum from composition, lattice and template.
- **Evidence:** Validation: c MAE 0.615 → 0.253 Å; strict hits 130 → 200 of 473.
- **Limits:** the result is a prior, not a measurement.

## C4. Identifiability analysis of the reconstruction problem
- **What:** we verified the official simulator directly. z has no effect at all (image change exactly 0). Same-element atoms in one column are deposited once; different elements add. Hence z and the order within a column are **strictly** unidentifiable *for this simulator* (Figure 2).
- **Evidence (test, aggregate; single local evaluation, not formally authorised):** among the 343 registered structures, the mean out-of-plane error is 0.153 Å vs an in-plane error of 0.038 Å. IX-F failure analysis (31 non-random failures): 14 are empirically projection-degenerate, 12 had image information that the model did not use, and 26 of 31 are generation failures.
- **Limits:** these are properties of the simplified simulator, not of real STEM. The 14 degenerate cases are an empirical classification, not 14 separate proofs.

## C5. Integrity and reproducibility protocol
- **What:**
  - a frozen release with 143 hashed files;
  - bit-identical inference re-runs;
  - a pre-registered, single local test evaluation;
  - explicit disclosure of historical test-feedback contamination on the chuhui branch and of the pending authorisation question.
- **Evidence:** `../01_COMPETITION_SUBMISSION/manifest/`, `../01_COMPETITION_SUBMISSION/audit/`, `../07_SCIENTIFIC_INTEGRITY/` (待补充 if not yet uploaded).

## Headline numbers (copy exactly)
- **Test (352; single local run, not formally authorised):**
  - 160/352 (45.5 %) strict hits at Cartesian RMSD < 0.1 Å;
  - JARVIS StructureMatcher normalised RMS 0.0389 (dimensionless) over 343 matched;
  - mean Cartesian RMSD 0.173 Å over 343 registered.
- **Validation (473; internal, reused):** 0.185 Å mean over 462 registered; 231 strict hits.
