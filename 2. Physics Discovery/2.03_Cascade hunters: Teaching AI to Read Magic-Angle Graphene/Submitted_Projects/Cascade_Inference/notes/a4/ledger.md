# Research Ledger — Assignment `a4`

## 1. Authority, Provenance, and Preflight

| Field | Value |
| --- | --- |
| Owner | Independent A4 researcher (`slug = a4`, branch `agent/a4`) |
| Worktree root | `../cascade-agents/a4` |
| Approver | User / Lead (explicit session authorization on 2026-12-17) |
| Approval UTC date | `2026-12-17T08:58:28Z` |
| Reviewed base (per `GOAL.md`) | `01f29085bd6303f2576d3a0df5baf0d7483baf83` |
| Actual starting `HEAD` | `fa18a9f236b0fe132e334d579085e25d02b9063a` (1 lead commit ahead: `"Standardize local GOAL.md handoff and per-agent approved snapshots"`, touching `.gitignore`, `AGENTS.md`, `GOAL_TEMPLATE.md`, `README.md`, `docs/protocol.md`) |
| Approved `GOAL.md` SHA-256 | `cf9d8585229084112b0e31c4a22246cad0b6ffb787e520e196172414a7494187` (archived verbatim at `notes/a4/GOAL.md`) |
| Starter revision | `8939a6f1ddae4e637b2b1c8d1a9452294f72674d` |
| Dataset revision | `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc` |
| Public `theory` aggregate SHA-256 | `a611ccb7ca0b0cb56b370b0acbe4cf49a992d55c40dee189aad5cbb87ab4865a` |
| `uv.lock` SHA-256 | `49076b577022edcd26ab0c19927475c5fa533cfce9039e9b3201ef892fd1b7c9` |
| Compute & resource budget | 45 cumulative compute minutes (6 min closeout reserve), 1 job at a time, <= 2 logical CPUs, single-thread BLAS, 6 GiB RAM, 8 GiB disk, CPU only |
| Prior exposure | Public challenge documentation, `AGENTS.md`, `README.md`, `docs/protocol.md`, `GOAL.md`, pinned `cascade_hunters` starter (`io`, `forward`, `_pseudoexp`, `_pseudo_set`, `baseline`, `score`), `results/curated/baseline/` (dev baseline reference 0.833333), and public `theory/ipt/index.csv`. Zero exposure to other approaches (`a1`–`a3`), `pseudo/dev` inputs, blind files, or experimental panels. |

## 2. Public Theory Grid Audit (`cascade_hunters.theory_index()`)

- Total entries: **86**, unique `(theta, eps, w0w1)` triples: **86** (0 duplicates). All entries have `xi_nm = 10.0` nm and `T_K = 11.6` K. Because all 86 triples are unique, we retain the full 86-class material vocabulary sorted strictly lexically by `(theta, eps, w0w1)`.
- Non-Cartesian support:
  - `w0w1 = 0.7` (20 triples): `theta in {1.00, 1.02, 1.04, 1.06, 1.08}` (`1.10` absent), `eps in {4, 6, 8, 10}`.
  - `w0w1 = 0.8` (42 triples): `theta in {1.00, 1.02, 1.04, 1.06, 1.08, 1.10}`, `eps in {4, 5, 6, 7, 8, 9, 10}`.
  - `w0w1 = 0.9` (24 triples): `theta in {1.00, 1.02, 1.04, 1.06, 1.08, 1.10}`, `eps in {4, 6, 8, 10}`.
- Latent solver extent `nu_max` varies across `{3.7, 3.8, 3.9, 4.0}` (`w0w1=0.7, theta=1.06, eps=4` has `nu_max = 3.7`). Under worst-case `hard` miscalibration (`2.6x` nominal: `|V_cnp| <= 1.3 V`, `dV_per_nu >= 8.759 V`, `|c_nl| <= 0.13 V/nu^2`), `make_pseudo` clips `gate` to `[-29.0, +29.0] V`. Therefore `|V_g| <= 30 V` can exceed map boundaries, whereas **`|V_g| <= 27.0 V`** remains strictly interior even after the maximum training perturbation (`|b| <= 0.5 V`, `|a| <= 0.03` gives `|V_g'| <= 27.5 / 0.97 = 28.351 V <= 29.0 V`), preventing extrapolation and any width/endpoint shortcut.
- Interior angle slice for H4 (`GOAL.md` rule: available interior angle nearest `1.06 deg` with bracketing angles at matched `(eps, r)`): **`theta = 1.06 deg`**, containing **15 triples** (`4` at `r=0.7`, `7` at `r=0.8`, `4` at `r=0.9`), **all 15 bracketed** by `1.04 deg` and `1.08 deg` at matched `(eps, r)` (`0` unsupported triples).

## 3. Predeclared Hypotheses & Scientific Claims

- **H1 (Primary; confirmation reserved for lead holdout)**: A locked A4 predictor trained on `cascade-v1` synthetic draws improves the official weighted near-hit rate `S = (H_easy + 2 H_medium + 3 H_hard) / 6` over `baseline/official` on fresh draws from the same simulator. Practical target: `Delta S >= +0.02` (gains `0 < Delta S < +0.02` flagged as small; `Delta S <= 0` results in no advancement).
- **H2 (Correction terms; exploratory)**: With identical paired views `(X, X')`, shared bottleneck capacity, initialization, and L-BFGS-B budget, adding auxiliary supervision of standardized incremental calibration shifts `u = (b, a, d)` (`a4/joint`, `alpha = 0.5`) improves material recovery over calibration augmentation alone (`a4/augmented`, `alpha = 0.0`).
- **H3 (Robustness; exploratory)**: Training with incremental calibration variations preserves material predictions under independent gate offset, gate stretch, bias shift, combined unfamiliar perturbations, modest resolution broadening, and narrower physical support on `[36000, 36240)`.
- **H4 (Interpolation; exploratory)**: A continuous material regressor (`a4/regression`) refitted from scratch excluding all `theta = 1.06 deg` parents transfers to unseen `theta = 1.06 deg` diagnostic maps better than a training-only constant predictor without collapsing to the grid center.

## 4. Predeclared Splits, Seeds, Representation, and Models

### Index Partitions (All Disjoint `src.synthetic.training(i)` Parents)
- Fit & nested learning curve: `[0, N)` for `N in {24 (smoke pilot), 120, 516, 1032, 2064, 4128}`.
- Internal training checks: `[12000, 12240)` (`240` draws, `80/level`; first `60` for the 24-draw smoke pilot, all `240` for every learning-curve and matched-variant check).
- Probability calibration (disjoint): `[24000, 24240)` (`240` unmodified draws, scalar temperature `T in [0.2, 5.0]` by cross-entropy; preserves top-1 `argmax`).
- Post-selection internal diagnostics: `[36000, 36240)` (`240` draws, opened strictly once after tuning selection is locked).

### Random Seeds (Deterministic SHA-256 Child Streams)
- `31`: primary model weight initialization (`direct`, `augmented`, `joint`, `regression`, `representation`).
- `73`: stochastic repeat (`repeat`).
- `4101`: training/check paired calibration perturbations `b ~ U(-0.5, 0.5) V`, `a ~ U(-0.03, 0.03)`, `d ~ U(-0.5, 0.5) mV`.
- `4102`: post-selection diagnostic perturbations.
- `4103`: label-permutation negative control.
- `4104`: paired stratified bootstrap resampling (`5,000` repetitions within level).

### Fixed Physical Representation (`D = 1,476` Features)
- Common physical interior grid: `V_b in [-60.0, +60.0] mV` (`145` fine nodes, `0.8333 mV` step), `V_g in [-27.0, +27.0] V` (`55` fine nodes, `1.0 V` step).
- Single identical resampling code path for identity `(0, 0, 0)` and perturbed `(b, a, d)`:
  1. Query `V_b' = V_b_fine - d` and `V_g' = (V_g_fine - b) / (1 + a)` on the original supported map before cropping (`verify_support=True` during training/diagnostics).
  2. Linearly interpolate along `bias` per original gate column -> clip `< 0` -> divide each original gate column by `mean_Vb(pos) + 1e-3 nS` (canceling multiplicative column jitter and single-column glitches before horizontal gate interpolation) -> antialiased Gaussian smoothing along bias (`sigma = 1.0` fine step = `0.833 mV`).
  3. Linearly interpolate along `gate` onto `V_g'` -> variance-stabilizing log compression `L = log(M_bg + 0.10)` -> trapezoidal cell average `(144, 54)`.
  4. Linear multi-scale pooling (`D = 1,476`):
     - Full 2D antialiased map (`sigma_g = 0.65` before `4x2` pooling): `36 x 27 = 972` features (`3.33 mV x 2.0 V`).
     - Fermi-level cascade strip `|V_b| <= 10.0 mV` (`rows 60:84`, `3x1` pooling): `8 x 54 = 432` features (`2.5 mV x 1.0 V`).
     - Gate-averaged fine DOS spectrum (`2x54` pooling): `72` features (`1.67 mV`).

### Shared Trainable Bottleneck Architecture & Fixed Hyperparameters
- Training-only feature standardization `(X - mu_x) / max(sd_x, 1e-3)` fitted on unmodified `[0, N)`.
- Training-only sign-deterministic truncated SVD/PCA compression `P = 112` (for `N >= 120`; `min(112, N - 1)` for `N = 24` pilot) with regularized whitening `scale_z = sqrt(s[:P]^2 + 0.02 * mean(s[:P]^2))`. Removed (`use_pca = False`) solely in diagnostic `a4/representation`.
- Shared nonlinear bottleneck encoder `h(z) = z @ W0 + SiLU(z @ W1 + b1) @ W2 + b2` with `H = 128`, `B = 64`.
- Classifier head `logits = h @ Wy + by` (`86` lexical classes; decoded by `argmax` with fixed lexical tie-breaking).
- Auxiliary head (in `a4/joint` only): `u_hat = (h(z') - h(z)) @ Bu` (`64 -> 3`) predicting standardized `u_tilde = (b / (0.5/sqrt(3)), a / (0.03/sqrt(3)), d / (0.5/sqrt(3)))` with loss weight `alpha = 0.5` on `(1 / (6 N)) ||u_hat - u_tilde||_F^2`.
- Regressor head (`a4/regression`): `pred_reg = h @ Wreg + breg` (`64 -> 2`) predicting `t_theta = (theta - 1.05) / 0.02`, `t_eps = (eps - 7.0) / 1.0` with smooth Huber loss (`delta = 1.0`) + `logits_r = h @ Wr + br` (`64 -> 3`) cross-entropy over `r in (0.7, 0.8, 0.9)`. Emits continuous clipped `theta in [1.00, 1.10]`, `eps in [4.0, 10.0]`, and argmax `r` (lexical tie order `0.7 < 0.8 < 0.9`). Both raw continuous and grid-projected errors are reported on internal splits.
- Regularization & optimizer: `lambda_w = 3e-3` on weight matrices, `lambda_b = 1e-5` on bias vectors; `scipy.optimize.minimize(..., method="L-BFGS-B", jac=True, options={"maxiter": 220, "ftol": 1e-9, "gtol": 1e-6})`.
- Uncertainties: Omitted (`BASE` columns `theta, eps, w0w1` only) in runner CSVs because discrete 86-point posteriors preclude uninflated Gaussian `2 sigma` coverage claims; full calibrated posterior probability, reliability, multimodality, and uninflated RMS coverage diagnostics are reported on `[36000, 36240)`.

### Learning-Curve Stopping Rule & 7-Look Tuning Register
- **Learning-curve stopping rule**: Evaluate fixed `direct` at `N = 120, 516, 1032, 2064, 4128` on all 240 `[12000, 12240)` check draws. Stop at `4,128` or earlier after two successive weighted gains `< 0.01` once `seen_classes == 86` (or if forecasting threatens 25% time headroom / 45-min cap). Lock the last feasible prefix under this rule, never the luckiest peak.
- **Tuning register (strict cap: 7 total `evaluation.run tune` invocations)**:
  1. `baseline/official` — mandatory unchanged comparator (once)
  2. `a4/direct` — eligible candidate, seed 31
  3. `a4/augmented` — eligible candidate, seed 31 (paired views, `alpha = 0`)
  4. `a4/joint` — eligible candidate, seed 31 (paired views, `alpha = 0.5`)
  5. `a4/regression` — eligible candidate, seed 31 (paired views, continuous `theta, eps` + discrete `r`)
  6. `a4/representation` — diagnostic only, seed 31 (uncompressed `1,476`-D encoder without PCA)
  7. `a4/repeat` — diagnostic only, seed 73 (stochastic repeat of `a4/direct`)
- **Selection rule**: Select solely among eligible Looks 2–5 by highest aggregate tuning weighted near-hit rate `S`. Break exact ties by higher `hard` near-hit rate, then earlier table order. Recommend for lead holdout confirmation only if `Delta S = S_winner - S_official > 0`, all integrity checks pass, and resources fit; flag `0 < Delta S < 0.02` as small; otherwise recommend none.

## 5. Run Index (Appended Chronologically)

| # | Run / Job ID | Type | Spec / Scope | Commit SHA | Status | Key Metric (`S`) | Wall Time (s) | Notes |
| --- | --- | --- | --- | --- | --- | ---: | ---: | --- |
| P1 | `3555e04955fc4b5e829cc1453d65b225` | Off-runner pilot | `pilot_24` (`[0,24)` -> `[12000,12060)`) | `6985be98` | `complete` | `0.3583` (chk60) | `4.16` | Replay OK; `39.9 ms/parent`; `370.6 MiB` RSS; proj 240-map pred `0.222 s` |
| L1 | `20261217T090332Z-60485401ec004768b72d8db323cea438` | Tune Look 1/7 | `baseline/official` | `ed04bfe2` | `complete` | `0.8250` (tune) | `10.16` | `inputs_sha256=569d37a6...`; E=1.00, M=1.00, H=0.65 |
| LC | `f40c23326af94f82ab01ba8a5a7c3a95` | Off-runner LC | `learning_curve_direct` (`N=120..4128`) | `dffbef57` | `complete` | `0.9938` (chk240) | `191.61` | Locked `N_locked=4128`; ridge ref `0.9521`; `608.6 MiB` RSS |
| FV | `2d1c3411335242c2a1fe6d982b3ba357` | Off-runner fit | 6 matched variants at `N=4128` | `1cb3af39` | `complete` | `0.981–1.000` (chk240) | `183.40` | Bitwise `direct` match; `joint` aux `R^2=0.969–0.982`; `enc_diff=5.96` |
| L2 | `20261217T091213Z-57ed77c0c7194bdab200a3a31ec62997` | Tune Look 2/7 | `a4/direct` (eligible, seed 31) | `6a99c728` | `complete` | `1.0000` (tune) | `5.49` | `inputs_sha256=569d37a6...`; E/M/H near=1.00, H exact=0.90; **LOCKED WINNER** |
| L3 | `20261217T091228Z-8f5e1317e3354f598cb8e13131e6e82f` | Tune Look 3/7 | `a4/augmented` (eligible, seed 31) | `6a99c728` | `complete` | `1.0000` (tune) | `5.77` | `inputs_sha256=569d37a6...`; E/M/H near=1.00, H exact=0.90 |
| L4 | `20261217T091241Z-f81f87dc20234a64a5b8bd782a881670` | Tune Look 4/7 | `a4/joint` (eligible, seed 31) | `6a99c728` | `complete` | `1.0000` (tune) | `5.12` | `inputs_sha256=569d37a6...`; E/M/H near=1.00, H exact=0.90 (identical CSV to L3) |
| L5 | `20261217T091255Z-5a564e1b64e04ee19b0c0b9cf60c3efb` | Tune Look 5/7 | `a4/regression` (eligible, seed 31) | `6a99c728` | `complete` | `1.0000` (tune) | `5.29` | `inputs_sha256=569d37a6...`; continuous `\|dtheta\|`=0.001–0.002, `\|deps\|`=0.04–0.06 |
| L6 | `20261217T091307Z-0a7e87526bff437fa3ca10ab17ee0715` | Tune Look 6/7 | `a4/representation` (diag, seed 31) | `6a99c728` | `complete` | `1.0000` (tune) | `5.18` | `inputs_sha256=569d37a6...`; no PCA, H exact=0.85, near=1.00 |
| L7 | `20261217T091521Z-c5f406ccecd84ed29d31280419617bc6` | Tune Look 7/7 | `a4/repeat` (diag, seed 73) | `6a99c728` | `complete` | `1.0000` (tune) | `5.38` | `inputs_sha256=569d37a6...`; identical CSV to L2 (`direct`), zero seed drift |
| DG | `0c198ef45b3d4da89c88a8a222848000` | Off-runner diag | Post-selection diagnostics `[36000,36240)` | `744d669` | `complete` | `1.0000` vs `0.8833` | `70.12` | Perm control OK (`0.040/0.058`); H4 `theta=1.06` near=`1.000` (`|dth|=0.0058`); `671.7 MiB` RSS |

## 6. Locked Selection Decision (Pre-Diagnostics)

- **Total tuning looks consumed**: `7 / 7` (`baseline/official` + 4 eligible A4 candidates + 2 diagnostic ablations). All 7 runs have `status = complete`, identical `dataset`, `protocol`, `lock_sha256`, `split = tune`, and `inputs_sha256 = 569d37a653917bd676c31f2b5f4895a5279fcad6bc567e3b4935370b19f44286`.
- **Selection outcome**: All four eligible candidates (Looks 2–5) tied at `S = 1.0000` (`Delta S = +0.1750` over `baseline/official = 0.8250`, exceeding the `+0.02` practical target) with identical `Hard near = 1.000`. By the predeclared tie-breaking rule (highest `S` -> highest `Hard near` -> earlier table order), **`a4/direct`** (`configs/a4/direct.json`, seed `31`, artifact `direct_s31.npz` SHA-256 `b1ba3d7943a9ee598b4965f4cbbfa0f4b3d04f107b6e195f942074ceabee8f9f`) is **locked** as the sole A4 finalist prior to opening `[36000, 36240)` diagnostics. Final recommendation remains conditional on passing the post-selection label-permutation negative control and integrity audit.
