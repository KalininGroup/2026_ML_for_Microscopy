# 8 slides

**1. Title.** *PhysSTEM-Recon: Physics-guided 3D crystal reconstruction from a single STEM projection.* Team names: 待补充. Code: GitHub `final-submission` branch.

**2. The problem.** Input: one STEM image + reduced formula. Output: full periodic crystal. Figure 1.
Note: "The image shows columns, not heights."

**3. Why it is hard: the projection removes z.** Figure 2 (three different structures, identical images). Figure 3 optional.
Note: "In the official simulator intensity does not depend on z; same-element atoms in a column count once. This is a simulator property; real STEM can carry some depth information."

**4. Our pipeline.** Figure 1.
- B3 physics candidates (lattice, columns, elements, Wyckoff templates);
- H3 heights;
- LightGBM ranking of the Top-10 with 55 features.

**5. Physics constraints built in.** Figure 5.
- periodicity, stoichiometry, symmetry/Wyckoff orbits, distances/coordination, forward-image consistency.

**6. What each stage adds (internal Validation, not independent).** Figure 6.
- 0.510 → 0.435 → 0.185 Å mean RMSD;
- strict hits 130 → 200 → 231 of 473;
- −57.3 % (paired) from the learned ranker.

**7. Official test (single local run, not formally authorised).** Figure 8 or 10.
- 160/352 (45.5 %) below 0.1 Å;
- StructureMatcher 0.0389 (dimensionless, 343 matched);
- z error ≈ 4× xy error.
Put the disclosure line on the slide in small text.

**8. Where it fails and what's next.** Figure 11.
- 26/31 selected failures are in generation;
- 14 empirically projection-degenerate.
- Next: depth-sensitive signals, richer templates (pmg/pgg/p4g), generative candidates.
