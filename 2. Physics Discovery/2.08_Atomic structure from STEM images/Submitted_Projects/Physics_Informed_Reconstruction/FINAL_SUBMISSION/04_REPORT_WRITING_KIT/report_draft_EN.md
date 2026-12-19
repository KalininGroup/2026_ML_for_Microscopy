# PhysSTEM-Recon: Physics-Guided Atomic Structure Reconstruction from Single-Projection STEM Images

**Team:** 待补充 · **Challenge:** ML for Microscopy Hackathon 3, Task 2.8 · **Code:** https://github.com/zhaoxiaoyu00001/stem-2-8-reconstruction/tree/final-submission (frozen model: Release `physstem-recon-final-v1`)

## 1. Problem
Each sample provides one simulated STEM image (256 × 256 px, ~0.05 Å/px) of a 2D material and a question text that contains its reduced formula. The goal is the full periodic crystal: lattice, species, atom count and fractional coordinates. This is an inverse problem. The projection keeps the lattice, the column positions and a Z-dependent column intensity, but it discards atomic heights and the order of atoms along each column. We verified that, in the official simulator, image intensity does not depend on z at all, and that same-element atoms in one column are deposited once (Fig. 2). Out-of-plane structure therefore cannot be read from the image. It has to be inferred from crystallographic and chemical knowledge.

## 2. Method
Our frozen pipeline (Fig. 1) has three stages.

**(i) B3 — physics-guided candidates.**
- Sub-pixel column detection and lattice detection by autocorrelation and Fourier peaks, with 14 plane-group fits.
- Column weights ∝ Z^1.7 under the stoichiometry of the formula assign elements.
- Crystallographic templates from a library of the 2209 Training structures (306 templates, Wyckoff orbits) are matched to the detected lattice. This yields about 170 candidates per image, each periodic and stoichiometric by construction.
- A physics score combines image fit, lattice metric, multiplicity, prototype prior, bond-length and coordination terms. The 10 best candidates are kept.

**(ii) H3 — out-of-plane prior.** An ExtraTrees regressor predicts the thickness h and vacuum v from composition, lattice and template features. Then c = h + v.

**(iii) Learned ranking.** A LightGBM LambdaRank model (400 trees, 55 features) chooses one of the Top-10. It was trained on about 22,000 candidates from the 2209 Training images, with graded StructureMatcher labels. The features describe image fit, forward-simulation agreement, layer chemistry, library layer-order priors, and differences relative to the best-ranked candidate.

## 3. Results
**Internal Validation** (473 samples, formula-grouped, reused during development so not independent; local Cartesian metric; Fig. 6):

| Stage | Mean Cartesian RMSD | Strict hits (< 0.1 Å) |
|---|---|---|
| Physics ranking (B3) | 0.510 Å | 130/473 |
| Adding H3 | 0.435 Å | 200/473 |
| Adding the learned ranker | 0.185 Å | 231/473 |

On the 457 samples registered by both models, the learned ranker reduces the mean error by 57.3 %. Choosing the best Top-10 candidate with the truth (ORACLE, diagnostic only) would give 261 strict hits.

**Official test** (352 samples). The frozen predictions were scored once, locally, with a pre-registered script. The organisers have not yet confirmed permission to access the test answers, so this evaluation is not formally authorised. Earlier development on a teammate branch had received official-test feedback, and we disclose this historical contamination.
- All 352 predictions are valid.
- 160/352 (45.5 %) reach Cartesian RMSD < 0.1 Å.
- The normalised JARVIS StructureMatcher RMS is 0.0389 (dimensionless) over 343 matched structures.
- The mean Cartesian RMSD over 343 registered structures is 0.173 Å (median 0.115 Å).
- The out-of-plane error (0.153 Å) is about four times the in-plane error (0.038 Å) (Fig. 10), as the identifiability analysis predicts.

## 4. Failure mechanisms
We analysed the 31 worst test cases (all with RMSD > 0.5 Å or unregistered; a non-random selection) against 10 controls, after freezing.
- 26 are generation failures: wrong continuous heights (12), missing prototype or orbit roles (9), layer order (3), lattice (2).
- 2 are ranking errors.
- 3 are equivalent structures that the evaluator does not register (primitive vs supercell).
- 14 cases are empirically projection-degenerate: the truth and our prediction give near-identical simulated images.
- 12 contain image information the model did not exploit.

## 5. Limitations
- We use the reduced formula from the question text; its permitted use is unconfirmed.
- Heights are priors, not measurements.
- Three plane groups (pmg, pgg, p4g) are not searched.
- Our conclusions on identifiability concern the official simplified simulator. Real STEM may carry partial depth information.
- We make no ranking or state-of-the-art claim.

**Acknowledgements and contributions:** 待补充 (see `author_contributions_TEMPLATE.md`).
