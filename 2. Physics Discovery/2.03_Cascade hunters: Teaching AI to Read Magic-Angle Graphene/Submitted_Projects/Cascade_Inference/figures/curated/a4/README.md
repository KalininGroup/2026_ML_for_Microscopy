# Curated Figures — Assignment `a4`

All three figures are generated deterministically from committed aggregate JSON records under `results/curated/a4/` using:

```bash
source env.sh
.venv/bin/python -m approaches.a4.figures
```

No raw differential-conductance maps or row-level predictions are plotted or stored. All figures are rendered at 200 DPI in PNG format and kept strictly below 1 MiB.

## Figure Captions & Provenance

### 1. `learning_curve.png`
- **Source record**: `results/curated/a4/learning_curve.json` (off-runner run ID `f40c23326af94f82ab01ba8a5a7c3a95`, commit `dffbef57`, `seed = 31`).
- **Caption**: Nested direct learning curve across unique `cascade-v1` training parents `N in {120, 516, 1032, 2064, 4128}` evaluated on the fixed disjoint internal check partition `[12000, 12240)` (`n = 240`, `80 / level`). (A) Weighted near-hit rate `S = (H_easy + 2 H_medium + 3 H_hard) / 6` for the shared nonlinear bottleneck (`a4/direct`, solid blue) versus the closed-form linear primal ridge reference on identical 112-D PCA features (dashed gray) and Hard near-hit rate (dotted red), locking `N_locked = 4,128` (`S = 0.9938`). (B) Hard-level mean absolute error in twist angle `|dtheta|` (mdeg, left axis) and dielectric screening `|deps|` (dimensionless units, right axis) alongside seen-class coverage (`/ 86`). (C) Single-CPU cumulative simulation+feature generation time (s) and L-BFGS-B fit wall time (s); peak RSS stayed `<= 608.6 MiB`.

### 2. `tuning_comparison.png`
- **Source records**: `results/curated/a4/20261217T*.json` (canonical tuning Looks 1–7, `n = 60`, `20 / level`, identical `inputs_sha256 = 569d37a653917bd676c31f2b5f4895a5279fcad6bc567e3b4935370b19f44286`):
  - Look 1 (`baseline/official`): `20261217T090332Z-60485401ec004768b72d8db323cea438` (`S = 0.825`)
  - Look 2 (`a4/direct`, selected finalist): `20261217T091213Z-57ed77c0c7194bdab200a3a31ec62997` (`S = 1.000`)
  - Look 3 (`a4/augmented`): `20261217T091228Z-8f5e1317e3354f598cb8e13131e6e82f` (`S = 1.000`)
  - Look 4 (`a4/joint`): `20261217T091241Z-f81f87dc20234a64a5b8bd782a881670` (`S = 1.000`)
  - Look 5 (`a4/regression`): `20261217T091255Z-5a564e1b64e04ee19b0c0b9cf60c3efb` (`S = 1.000`)
  - Look 6 (`a4/representation`, diagnostic): `20261217T091307Z-0a7e87526bff437fa3ca10ab17ee0715` (`S = 1.000`)
  - Look 7 (`a4/repeat`, diagnostic seed 73): `20261217T091521Z-c5f406ccecd84ed29d31280419617bc6` (`S = 1.000`)
- **Caption**: Per-level near-hit rates (Easy, Medium, Hard; `n = 20 / level`, with Hard exact hit rate annotated inside Hard bars for discrete classifiers) and weighted overall score `S` across all 7 canonical tuning runs. Horizontal lines show `baseline/official` (`S = 0.825`) and the predeclared `+0.020` practical target (`0.845`). Uncertainty intervals on tuning/holdout contrasts are deferred to the lead because individual tuning labels are never reconstructed.

### 3. `diagnostics_panel.png`
- **Source record**: `results/curated/a4/diagnostics.json` (off-runner run ID `0c198ef45b3d4da89c88a8a222848000`, commit `744d669`, `[36000, 36240)`, `n = 240`, `80 / level`, zero support exclusions).
- **Caption**: Post-selection training-only diagnostics on `[36000, 36240)`. (A) Weighted near-hit rate `S` for `direct`, `augmented` (`alpha = 0`), and `joint` (`alpha = 0.5`) across identity, single-axis out-of-training-range shifts (`b = +0.75 V`, `a = -4.5%`, `d = +0.75 mV`), unfamiliar combined OOR shifts (`|b| in [0.35, 0.60] V, |a| in [0.02, 0.04], |d| in [0.40, 0.75] mV`), resolution blur (`+1.5 mV / +0.8 V`), narrower gate support (`|V_g| <= 21 V`), and artificial one-side masking (`V_g >= 0`, asterisk notes mirror-symmetry caveat). (B) Auxiliary distortion recovery `(h(X') - h(X)) @ B_u` from `a4/joint` on the 240 unfamiliar combined OOR pairs (normalized to OOR bounds; `R^2 = 0.977, 0.957, 0.978`). (C) 10-bin reliability diagram (marker area proportional to bin count) for temperature-calibrated top-1 confidence (`T` fitted strictly on disjoint `[24000, 24240)`). (D) Integrity and generalization checks: label-permutation negative controls (`seed = 4103`, `N = 120` and `4,128`), H4 unseen `theta = 1.06 deg` interpolation (`n = 59` slice draws; held-out continuous regressor `1.000` vs training-only constant `0.136`), profile transfer (`direct` trained without `mixed` evaluated on `n = 60` `mixed` draws, `0.925`), and full `[36000, 36240)` `baseline/official` (`0.883`) vs `a4/direct` (`1.000`).

## Citation & License Check
- Derived solely from synthetic `cascade-v1` draws generated locally via the MIT-licensed pinned starter (`omniscale-ai/cascade-hunters@8939a6f1ddae4e637b2b1c8d1a9452294f72674d`) and public mirrored IPT theory (`omniscale-ai/cascade-hunters` dataset revision `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`). No redistributed real STM experimental panels (Xiao 2026 / Yu 2022 / Wong 2020) are accessed or included.
