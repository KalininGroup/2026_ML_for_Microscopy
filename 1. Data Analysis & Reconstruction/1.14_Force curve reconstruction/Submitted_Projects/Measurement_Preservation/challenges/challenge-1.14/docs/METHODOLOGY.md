# Methodology — measurement-preserving force-curve reconstruction

## 1. Research question
How much force-curve data can be removed while preserving reconstruction accuracy and a scientifically meaningful curve-derived measurement, and does a lightweight machine-learning model (low-rank ridge-PCA) with training-derived importance sampling outperform conventional interpolation at the same retained fraction?

## 2. Experimental design (grouped, test-leak-free)
- Each acquisition file × scan direction (`Forward`, `Backward`) is a separate **force map**.
- The map is divided into **4 contiguous horizontal row bands** (e.g., 256-row maps → 64 rows/band; 512-row maps → 128 rows/band). Bands are the evaluation groups.
- For each fold, one band is **held out entirely**. The other three bands supply:
  - 8,192 training curves sampled as deterministic evenly spaced 64-curve chunks → PCA basis U, mean, mask design (`n_train_model=8192`);
  - 1,024 internal validation curves from disjoint chunks → selection of PCA rank and ridge (`n_train_val=1024`);
  - 1,024 held-out test curves from the held-out band (`n_test_per_fold=1024`).
- Across 9 files × 2 directions × 4 folds × 1,024 test curves = **73,728 held-out test curves per method/mask/fraction** (already evaluated: 2,359,296 curve-method-mask reconstructions including all methods/masks/fractions; 100% identity shown separately).
- All PCA fitting, mask design and hyperparameter selection use **only training bands**; held-out band data are read once for testing. No normalization/scaling parameters are fitted on test curves.

## 3. Retained sampling fractions and masks
- Target fractions: **50%, 25%, 10%, 5%** of samples per curve (plus 100% identity reference). Retained count `k = round(S × fraction)`:
  - S=166: k = 83, 42, 17, 8
  - S=300: k = 150, 75, 30, 15
  - S=612: k = 306, 153, 61, 31
- **Uniform mask:** evenly spaced sample indices across the wave period including first and last sample (`np.linspace` rounded, unique).
- **Training-derived importance mask (D-optimal/QR pivoting):**
  1. fit rank-16 PCA basis `U` on training curves only;
  2. compute pivoted QR of `U^T` (column pivoting) and retain the first `k-2` pivot row indices (maximum-residual-leverage sample positions);
  3. always include endpoints 0 and S−1 so no method extrapolates outside observed support.
  - Only `(U, k)` enter the mask function; test curves cannot influence retained indices. At 5–25% this concentrates samples near the contact/adhesion region where training curve variance lives (e.g., F01 mask near samples 44–108).
  - **Known caveat (observed, not hidden):** for k larger than the PCA rank (and especially 25–50%), pure pivoted-QR fill clusters samples and can create large unsampled gaps. Local interpolators (linear/PCHIP/cubic) degrade badly on this mask at high fractions; PCA's trained prior tolerates the gaps. See Results and Fig. 6.

## 4. Reconstruction methods
All methods receive the same retained samples `y[mask]` and reconstruct all S samples:
1. **Linear interpolation** — vectorised piecewise linear; exact for linear curves.
2. **PCHIP** — shape-preserving piecewise cubic Hermite interpolation (`scipy.interpolate.PchipInterpolator`, Fritsch & Carlson 1980); preserves monotonicity and avoids overshoot.
3. **Natural cubic spline** — `scipy.interpolate.CubicSpline(..., bc_type="natural")`.
4. **Low-rank ridge-PCA** — model `y ≈ μ + U_r a`, where `μ` and `U_r` (first r PCA loading vectors) are fitted on training curves. Given retained values `y_O`:
   `a = (U_O^T U_O + λ I)^{-1} U_O^T (y_O − μ_O)`; predicted curve `ŷ = μ + U_r a`.
   - Rank candidates `{4, 8, 12, 16}` bounded by `r ≤ k−1`; ridge candidates `{1e-6, 1e-4, 1e-2, 1e-1}` (in nN² units).
   - Selected per fold × fraction × mask by minimum mean RMSE on the 1,024 internal validation curves (training bands only). Median selected rank is 16 except at 5% uniform (median 12, range 4–16). Train rank-16 explained variance median across folds ≈ 0.994 (file range ~0.986–0.997).
   - Complexity: fitting covariance `U` is O(n_train S² + S³); inference is O(k r + r² + S r) per curve (~0.012–0.03 ms/curve measured in batch on CPU).

## 5. Curve-derived physical measurements
Using the calibrated force in nN and the file's closest-approach turn index (same definition for original and reconstructed curves):
- **Peak repulsive force** `F_peak = max(y[0..turn])` (approach up to and including closest approach).
- **Adhesion magnitude** `F_adh = −min(y[turn..S−1])` (pull-off minimum on retract; reported as positive magnitude).
Errors: MAE, RMSE, bias (pred−orig), mean absolute percentage error, 95th percentile absolute error, and Pearson correlation between original and reconstructed measurement across test curves.

## 6. Evaluation metrics
- Per-curve **RMSE** (nN), **MAE** (nN), **nRMSE** (% of original curve range), **R²**, maximum absolute error.
- Physical measurement errors and correlations as above.
- **Paired win rates** on identical test curves: fraction where method A has lower RMSE than method B (no ties expected for continuous errors).
- **Data size:** raw int16 curve payload = `n_curves × S × 2 bytes × scans`; retained payload = `n_curves × k × 2 × scans` (sparse indices negligible); PCA model bytes = `(S·rank + S + k) × 4 bytes` (float32 mean+basis, int32 mask per fold model). Payload reduction `% = 100(1 − retained/raw)`. Theoretical/estimated storage accounting, not measured compression of a re-written NHF file.
- **Runtime:** wall-clock reconstruction time per batch divided by number of curves (CPU; I/O and model fit excluded from per-curve inference time; training/validation time recorded separately in `results/pca_hyperparameters.csv`).

## 7. Statistical aggregation and reproducibility
- Per-stratum means/SDs pooled across 72 strata (9 files × 2 directions × 4 folds); pooled SD includes within- and between-stratum variance; error bars in figures are stratum-level SEM (`SD of stratum means / √72`).
- Correlations pooled using Fisher-z weighting.
- Deterministic seeds/sampling; all file SHA-256, versions, counts and config recorded in `results/eval_metadata.json`. Full input files are in `results/raw/`.
- **Scope:** no instrument hardware acceleration was tested; all statements concern offline reconstruction accuracy and estimated payload reduction.
