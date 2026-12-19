# E20 (post hoc): the second error bar. How far may one field be from the whole metal? Choices fixed before any E20 number

Written 2026-12-16 at about 04:25 EST (the file time was lost to the edit below), before any E20 code ran on our crops or masks. One number corrected at 04:28:43 EST, still before the first E20 run (04:29:37 EST): P(4 or more of 23) is 0.026 (exact binomial), not 0.027. The header time first written here (04:30) was wrong and is replaced by this line.

## Question

A segmented field estimates the alloy's carbide fraction with an error that depends on the field's size and structure: the field is a sample of the metal. This sampling error is there even with a perfect mask, and the slow scan cannot reduce it. If it is larger than the reading error, the next beam is better spent on a new field than on a slow scan of the same one (a third decision next to accept and slow scan). CPU only; no model is trained or run.

## Estimator (one, from the paper, nothing tuned)

ImageRep (Dahari et al., Advanced Science 2025, arXiv:2410.19568; method, supplementary rules and limits read), as its authors implement it (`representativity/core.py`, github.com/tldr-group/ImageRep, main branch, read on 16 Dec 2026). Re-implemented in `scripts/e20_field_sampling.py`, not installed. For a binary mask of N pixels:

1. Two-point correlation (TPC), periodic, by FFT: T(r) = mean over x of B(x) B(x + r), indices wrapped; kept for |r_k| <= L = min(H, W) // 2. Phase fraction phi = T(0) (= the mask mean).
2. Cut-off r0, the paper's supplementary rule: candidate ring starts 100, 200, ... px (up to the largest distance in the TPC array); r0 = the start of the first ring [r0, r0 + 100) in which fewer than 3 % of the TPC values exceed phi^2 by more than 0.05 (phi - phi^2); if no ring passes, r0 = 100.
3. phi^2 estimate: pf2 = (mean of T over r0 - 10 <= |r| <= r0, plus phi^2) / 2.
4. Characteristic length: S = sum over |r| < r0 of prod_k (N_k - |r_k|) / N; c1 = N / (N - S); p = c1 (n_ball - S) / N, divided by 1.1 until p <= 1; coeff = c1 / (1 - p); cls^2 = coeff / (phi - pf2) x sum over |r| < r0 of (T(r) - pf2). If cls^2 <= 0, or phi is 0 or 1, the field is "not estimable".
5. Standard deviation of the field's fraction about the bulk: sigma = sqrt(phi (1 - phi) cls^2 / N).
6. Model uncertainty (2-D): r = 48.20175315 / N^0.4297919 (relative standard deviation of sigma; about 0.12 for a 1024 x 1024 crop). 95 % interval of the bulk fraction: the mixture of normals N(phi, s) with s ~ N(sigma, r sigma), on the package's grids (301 points, +-k sigma, k = min(0.9 / r, 6)); half-width h95 = phi - (2.5 % point).
7. Fields needed for a target half-width d at 95 %: the package solves for the number of cls-cells n with r fixed; this gives n = n0 (h95 / d)^2 exactly (the interval scales with sigma at fixed r), so the number of fields of this size is ceil((h95 / d)^2). Targets d = 2.5 and 5 pp.

The package's small-image adjustment applies only to images of at most 1000 x 1000 pixels; every input here is 1024 x 1024 or larger, so it is never used.

## Inputs

- **Label masks** (truth for the validation): full frames `data/processed_full/labels/<field>.npy`; the standard 1024 crop is cut from them at the position in `data/processed/index.json` and must equal `data/processed/labels/<field>.npy` exactly.
- **Predicted masks** (what a run would have, no label): the starter-only outer models' cached maps, `cache/probs/outer_<specimen>/seed{0,1,2}/<field>__bse_low.npy` and `__bse_high.npy`. Fast mask: bse_low > 0.5. Fused mask: `ours.fuse.fuse_views` of the two maps (bse_low the reference, as E12), fused map > 0.5; if the fusion falls back to "fraction_mean" (no fused map), the slow mask bse_high > 0.5 is used and the field is marked.
- **Reading error**: per field, the fast and fused seed ranges of E12 at tau = 2.5 pp (`results/e12_seed_agreement_rule/main_fields_rows.csv`); the known mean errors, fast BSE 3.09 pp (`results/e1_seeds012`, 36 rows) and always slow fused, mean of three trainings, 1.44 pp (`results/e3/heldout.csv`); both recomputed and checked against these values.
- **Beam**: slow / fast dwell from `data/processed/index.json` (33.3 on Nital fields, 20 on Vilella).

## Validation (no new data)

Truth: label fractions of other parts of the same full frame. Two kinds of test, 23 in all:
- **A (12 tests).** The standard 1024 crop against the rest of its full frame (frame minus crop).
- **B (11 tests).** Two non-overlapping 1024 crops of one full frame, vertically centred, at its left and right edges (every frame at least 2048 px wide; Q980_9h_AC_Detail_Nital, 1959 px, has no pair).

Each test compares two disjoint areas A and B of one frame. Predicted spread of the difference: in A, s_d = sigma_crop sqrt(1 + N_crop / N_rest) and half-width h95 sqrt(1 + N_crop / N_rest) (the rest's error from the crop's own cls, the structure assumed the same over the frame: only the crop is used); in B, s_d = sqrt(sigma_L^2 + sigma_R^2) and half-width sqrt(h_L^2 + h_R^2), each from its own crop. z = (phi_A - phi_B) / s_d. Covered: |phi_A - phi_B| <= the half-width. A field that is not estimable counts as a miss.

**Failure, fixed now: the estimator "does not hold up" if, over the 23 tests, 4 or more are missed (with true 95 % coverage, P(4 or more of 23) = 0.026), or the root mean square of z lies outside 0.713 to 1.287 (the central 95 % of chi-square with 23 degrees of freedom).** Below 0.713 the error bar is too wide to guide a decision, above 1.287 too narrow. If it fails, E20 stops there: no per-field table, no field count, no decision.

Reported in any case: coverage n/23, split A/B and Overview/Detail; z per test. Honest limits stated with the result: 23 tests from 12 frames of 3 specimens; the tests within a frame share area (A uses the whole frame, B half of it) and adjacent areas are positively correlated, which makes z smaller; the rest of a frame is not the bulk metal; the labels are the truth and have their own errors.

**Masks.** Also reported, not a failure rule: sigma from the predicted fast and fused masks against sigma from the label mask on the same standard crop (ratio per field and seed). If the median ratio is outside 2/3 to 3/2, the run-time use (no label) is marked "not supported" even if the validation passes.

## If it holds

Per field (12): reading error (fast and fused seed range, known mean errors 3.09 and 1.44 pp) next to sampling error (sigma and h95 from the predicted fast masks, mean and range over the three seeds; from the fused masks; from the label mask); fields of this size needed for +-2.5 and +-5 pp at 95 %; the beam of one slow scan (33.3 or 20 fast-scan units) against the beam of the extra fast fields (one unit each, stage moves ignored).

**Third decision, fixed now:** compare the expected absolute sampling error, sigma sqrt(2 / pi) (the mean absolute value of a normal error, from the mean predicted fast-mask sigma over the three seeds), with the known fast reading error, 3.09 pp. Larger: "new field" (a new field gains more than a slow scan of this one); smaller: "slow scan can still pay". This is a reading of the numbers, not a tested rule: the shared reading error (the same under-call in every field of a specimen) does not shrink with more fields, and fields of one specimen are not independent if the metal is not uniform.

Outputs: `scripts/e20_field_sampling.py`, `tests/test_e20_field_sampling.py`, `results/e20_field_sampling/summary.md` (+ CSVs) and one figure.

## What had been seen

- The research note (`04_Reference/Research_New_Test_Data_and_Shell_2026-12-16.md`, section 4.1): a rough run on the full-frame labels (own short code, range over three cut-offs): one standard deviation about 2 to 5 pp for Overviews (unstable for Q980_9h), 7 to 12 pp for Details; each Detail differs from its Overview by 0.2 to 7.9 pp; as-cast Overview full-frame labels 30.9 and 34.4 %.
- All earlier results: every per-field error, seed range and standard-crop label fraction (E1 to E17 tables), the fused fractions of E3/E12.
- Not seen: any ImageRep number on a 1024 crop or a predicted mask, the edge-crop and rest-of-frame label fractions, any z or coverage.

E20 changes no rule and no headline. It uses held-out labels, so it is listed as a look.
