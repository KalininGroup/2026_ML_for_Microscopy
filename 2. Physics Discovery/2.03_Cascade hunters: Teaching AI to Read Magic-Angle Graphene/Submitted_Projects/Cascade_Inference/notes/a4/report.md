# Research Report & Lead Handoff Decision Note — Assignment `a4`

**Title**: Can a Shared-Bottleneck Learner Separate Material Properties from STM Calibration Distortions in Magic-Angle Twisted Bilayer Graphene?  
**Owner / Branch**: Independent A4 researcher (`slug = a4`, `agent/a4`)  
**Date (UTC)**: `2026-12-17`  
**Recommended Freeze Candidate**: **`a4/direct`** (`configs/a4/direct.json`, `seed = 31`, artifact `artifacts/a4/direct_s31.npz`, SHA-256 `b1ba3d7943a9ee598b4965f4cbbfa0f4b3d04f107b6e195f942074ceabee8f9f`)

---

## 1. Executive Summary & Freeze Recommendation

We designed, implemented, tested, and audited an independent, CPU-only, single-map material inference family (`a4`) built purely on NumPy and SciPy (`L-BFGS-B`) using physical multi-scale pooled log-conductance features (`D = 1,476` on strictly interior `|V_b| <= 60.0 mV`, `|V_g| <= 27.0 V`) feeding a training-only sign-deterministic SVD/PCA bottleneck (`P = 112`) and a shared nonlinear residual encoder (`112 -> 128 SiLU -> 64`) trained on `N_locked = 4,128` nested `cascade-v1` synthetic draws.

- **Primary Benchmark (H1 — provisional on synthetic `tune`, confirmation reserved for lead `holdout`)**:
  - On the fixed 60-case canonical tuning split (`n = 20 / level`, `inputs_sha256 = 569d37a6...`), all four eligible A4 variants (`a4/direct`, `a4/augmented`, `a4/joint`, `a4/regression`) achieved **`S = 1.0000`** (`60/60` near hits; `58/60` exact hits for classifiers; continuous hard MAE `0.0017 deg` / `0.060` eps for `a4/regression`), improving by **`Delta S = +0.1750`** over the matched official comparator `baseline/official` (**`S = 0.8250`**, Hard near `0.650`), well above the `+0.020` practical threshold.
  - Under the predeclared tie-breaking rule (highest `S` -> highest Hard near rate -> earlier table order among Looks 2–5), **`a4/direct`** is locked as the single A4 candidate.
  - On the disjoint post-selection diagnostic split `[36000, 36240)` (`n = 240`, `80 / level`), locked `a4/direct` scored **`S = 1.0000`** (`239/240` exact, `240/240` near) versus `baseline/official` **`S = 0.8833`** (**`Delta S = +0.1167`**, 5,000-resample stratified paired 95% CI **`[+0.0708, +0.1646]`**; 82-group template-clustered bootstrap 95% CI **`[+0.0720, +0.1666]`**).
  - Integrity verification passed cleanly: label-permutation negative controls (`seed = 4103`) collapsed to chance (`S = 0.0396` at `N = 120`, `0.0583` at `N = 4,128`, vs training-prior constant `0.0396`), ruling out leakage or array/layout shortcuts.
- **Explicit Correction Supervision (H2 — exploratory; negative / null on primary material recovery)**:
  - Adding auxiliary supervision (`a4/joint`, `alpha = 0.5`) measurably reshaped the shared bottleneck (`||theta_enc(joint) - theta_enc(aug)||_2 = 5.9631`) and predicted incremental calibration shifts `(b, a, d)` on held-back pairs with **`R^2 = 0.970–0.982`** (standard 1x scale) and **`R^2 = 0.957–0.978`** (unfamiliar out-of-training-range combined shifts).
  - **However**, this strong auxiliary distortion recovery did **not** translate into statistically supported material classification gains over paired augmentation alone (`a4/augmented`, `alpha = 0`): on `tune` both produced bitwise identical CSVs (`S = 1.0000`), on unmodified `[36000, 36240)` both scored `0.9938` (`Delta S = 0.0000`, CI `[0.0, 0.0]`), and under unfamiliar combined OOR shifts `joint - augmented = -0.0063` (CI `[-0.0188, 0.0000]`). Only under severe gate-support truncation (`|V_g| <= 21 V`) and OOR calibration NLL (`0.0571` vs `0.0650`) did `joint` show modest directional advantages (`+0.0125`, CI `[-0.0083, +0.0354]`). Under the predeclared falsification criteria of `GOAL.md`, **H2 is not supported on simulator material recovery**: the learner achieves accurate distortion readout without clearly improving material classification over augmentation alone.
- **Robustness (H3 — exploratory; supported for calibration shifts, bounded by physical support)**:
  - Across all tested single-axis and unfamiliar combined out-of-training-range calibration perturbations (`|b| <= 0.75 V`, `|a| <= 4.5%`, `|d| <= 0.75 mV`, zero support exclusions), `direct`, `augmented`, and `joint` retained **`S >= 0.9813`** (`flip rate <= 0.037`), and `>= 0.9750` under extra `+1.5 mV / +0.8 V` resolution blur (where paired augmentation cut flips from `0.050` to `0.029–0.037` and lifted `S` by `+0.0125`).
  - Withholding outer gate voltages (`|V_g| <= 21 V`) caused a clear drop (`S = 0.875–0.900`, flip `20–23%`), proving the predictor physically relies on the `21 < |V_g| <= 27 V` cascade filling region rather than trivial low-gate cues.
- **Interior Angle Interpolation (H4 — exploratory; supported within IPT family)**:
  - Refitting `a4/regression` completely from scratch with all `theta = 1.06 deg` maps excluded (`15/15` bracketed triples removed, `739` parents excluded, `3,389` remaining) achieved **`1.000` (`59/59`) near-hit rate** on unseen `theta = 1.06 deg` diagnostic maps (`mean |dtheta| = 0.0058 deg`, `mean predicted theta = 1.0577 deg` with no collapse to the `1.0450 deg` training mean, `mean |deps| = 0.093`, `r_acc = 1.000`), decisively outperforming the training-only constant baseline (`near = 0.136`, `|dtheta| = 0.0150 deg`, `|deps| = 1.948`).
- **Lead-Only Freeze Proposal**:
  We recommend advancing **`a4/direct`** alone against `baseline/official` on the lead's official `dev` diagnostic and one fresh 240-case frozen `holdout` cohort:

```json
{
  "frozen": true,
  "candidates": ["baseline/official", "a4/direct"],
  "decision": "Primary contrast Delta S = S(a4/direct) - S(baseline/official) on 240 fresh cascade-v1 holdout draws (80/level). Support H1 only if Delta S >= +0.02 and the lead's paired within-level bootstrap 95% CI excludes zero on the positive side; flag 0 < Delta S < +0.02 as small; treat CI crossing zero or Delta S <= 0 as inconclusive/negative. Prior exposure: 7 tuning looks (1 baseline + 4 eligible A4 + 2 diagnostic A4) on fixed 60-case tune split; zero dev, holdout, blind, or experimental exposure."
}
```

---

## 2. Approvals, Authority, Base Revision & Prior Exposures

- **Approver & Date**: User / Lead session authorization on `2026-12-17T08:58:28Z`.
- **Archived Goal**: Verbatim byte-for-byte copy committed at `notes/a4/GOAL.md` (`SHA-256 = cf9d8585229084112b0e31c4a22246cad0b6ffb787e520e196172414a7494187`, matching ignored root `./GOAL.md`).
- **Base Revision**: Reviewed base `01f29085bd6303f2576d3a0df5baf0d7483baf83`; actual starting `HEAD` on `agent/a4` was `fa18a9f236b0fe132e334d579085e25d02b9063a` (1 lead commit ahead: `"Standardize local GOAL.md handoff and per-agent approved snapshots"`).
- **Pins**: Starter `8939a6f1ddae4e637b2b1c8d1a9452294f72674d`; Dataset `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`; Theory digest `a611ccb7ca0b0cb56b370b0acbe4cf49a992d55c40dee189aad5cbb87ab4865a`; `uv.lock` SHA-256 `49076b577022edcd26ab0c19927475c5fa533cfce9039e9b3201ef892fd1b7c9`.
- **Prior Exposure Disclosure**: Only public challenge documentation, governance docs, pinned starter source (`cascade_hunters`), published dev baseline aggregate (`0.833333` in `results/curated/baseline/`), and public `theory/ipt` were inspected. Zero exposure to sibling agent worktrees/approaches (`a1`–`a3`), `pseudo/dev`, blind directories, or real STM experimental panels.

---

## 3. Complete Run & Commit Index

### Tuning Register (`7 / 7` Looks Used — Zero Failures, Zero Retries)
All 7 canonical tuning runs completed with `status = complete`, `split = tune`, `dataset = 1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`, `protocol = cascade-v1`, `lock_sha256 = 49076b57...`, and identical `inputs_sha256 = 569d37a653917bd676c31f2b5f4895a5279fcad6bc567e3b4935370b19f44286`.

| Look | Spec | Role | Seed | Run ID | Revision | Easy E/N | Med E/N | Hard E/N | Hard `\|dth\|` / `\|deps\|` | Weighted `S` | `Delta S` | Wall / Pred (s) |
| ---: | --- | --- | ---: | --- | --- | --- | --- | --- | --- | ---: | ---: | --- |
| 1 | `baseline/official` | Reference | 0 | `20261217T090332Z-60485401ec004768b72d8db323cea438` | `ed04bfe2` | 0.85/1.00 | 0.80/1.00 | 0.60/0.65 | 0.0170 / 0.050 | **0.8250** | 0.0000 | 10.16 / 7.41 |
| **2** | **`a4/direct`** | **Eligible (Winner)** | **31** | `20261217T091213Z-57ed77c0c7194bdab200a3a31ec62997` | `6a99c728` | **1.00/1.00** | **1.00/1.00** | **0.90/1.00** | **0.0020 / 0.000** | **1.0000** | **+0.1750** | 5.49 / 3.21 |
| 3 | `a4/augmented` | Eligible | 31 | `20261217T091228Z-8f5e1317e3354f598cb8e13131e6e82f` | `6a99c728` | 1.00/1.00 | 1.00/1.00 | 0.90/1.00 | 0.0020 / 0.000 | **1.0000** | +0.1750 | 5.77 / 3.38 |
| 4 | `a4/joint` | Eligible | 31 | `20261217T091241Z-f81f87dc20234a64a5b8bd782a881670` | `6a99c728` | 1.00/1.00 | 1.00/1.00 | 0.90/1.00 | 0.0020 / 0.000 | **1.0000** | +0.1750 | 5.12 / 3.01 |
| 5 | `a4/regression` | Eligible | 31 | `20261217T091255Z-5a564e1b64e04ee19b0c0b9cf60c3efb` | `6a99c728` | 0.00/1.00 | 0.05/1.00 | 0.05/1.00 | 0.0017 / 0.060 | **1.0000** | +0.1750 | 5.29 / 3.14 |
| 6 | `a4/representation` | Diagnostic | 31 | `20261217T091307Z-0a7e87526bff437fa3ca10ab17ee0715` | `6a99c728` | 1.00/1.00 | 1.00/1.00 | 0.85/1.00 | 0.0030 / 0.000 | **1.0000** | +0.1750 | 5.18 / 3.07 |
| 7 | `a4/repeat` | Diagnostic | 73 | `20261217T091521Z-c5f406ccecd84ed29d31280419617bc6` | `6a99c728` | 1.00/1.00 | 1.00/1.00 | 0.90/1.00 | 0.0020 / 0.000 | **1.0000** | +0.1750 | 5.38 / 3.21 |

*Note: Tuning intervals are deferred to the lead because individual tuning answers are never reconstructed. `a4/direct` (seed 31) and `a4/repeat` (seed 73) produced bitwise identical prediction CSVs (`ddb2f047...`); `a4/augmented` and `a4/joint` produced bitwise identical prediction CSVs (`a537d76e...`).*

### Off-Runner Jobs (All Pre-Registered by UUID)

| Job | UUID | Revision | Scope | Wall (s) | Peak RSS (MiB) | Key Outcome |
| --- | --- | --- | --- | ---: | ---: | --- |
| Smoke pilot | `3555e04955fc4b5e829cc1453d65b225` | `6985be98` | `[0,24)` -> `[12000,12060)` | 4.16 | 370.6 | Replay OK; `39.9 ms/parent`; proj 240-map pred `0.222 s`; `S = 0.3583` |
| Direct learning curve | `f40c23326af94f82ab01ba8a5a7c3a95` | `dffbef57` | `N=120..4128` -> `[12000,12240)` | 191.61 | 608.6 | Monotonic `0.675 -> 0.9938` (`+0.042` over ridge); locked `N = 4,128` |
| Matched variant fits | `2d1c3411335242c2a1fe6d982b3ba357` | `1cb3af39` | 6 variants at `N = 4,128` | 183.40 | 540.7 | Bitwise `direct` SHA match; `joint` aux `R^2 = 0.969–0.982`; `enc_diff = 5.96` |
| Post-selection diagnostics | `0c198ef45b3d4da89c88a8a222848000` | `744d669` | `[36000,36240)` (`n=240`) + refits | 70.12 | 671.7 | `direct 1.000` vs `base 0.883`; perm `0.040/0.058`; H4 `1.000`; transfer `0.925` |

### Local Commit History on `agent/a4` (Above `fa18a9f2`)
1. `42c74fe` — Archive approved A4 goal (`notes/a4/GOAL.md`) and predeclare experimental ledger (`notes/a4/ledger.md`).
2. `6985be9` — Implement `approaches/a4/` (`features.py`, `models.py`, `method.py`, `train.py`, `test_a4.py`).
3. `ed04bfe` — Record timed 24-draw smoke pilot (`3555e049...`).
4. `dffbef5` — Record tuning Look 1 (`baseline/official`, `S = 0.8250`).
5. `1cb3af3` — Record nested direct learning curve and lock `N = 4,128` (`results/curated/a4/learning_curve.json`).
6. `6a99c72` — Commit all 6 locked `configs/a4/*.json` configs and training provenance before Look 2.
7. `0302eb3` — Record tuning Looks 2–7 and lock `a4/direct` finalist before opening `[36000, 36240)`.
8. `744d669` — Add post-selection diagnostics script (`approaches/a4/diagnostics.py`).
9. `a379b39` — Record post-selection diagnostics (`0c198ef4...` and `results/curated/a4/diagnostics.json`).
10. *(Final commit)* — Add curated tuning records, figures (`approaches/a4/figures.py`, `figures/curated/a4/`), summary tables, and this final decision report.

---

## 4. Scientific Analysis: What Did the Model Learn?

### 4.1 Why A4 Outperforms `baseline/official` on `cascade-v1`
- **Public Grid & Interior Support Audit**: The 86 IPT cascades have 86 unique `(theta, eps, w0w1)` triples (`xi_nm = 10 nm`, `T_K = 11.6 K`), non-Cartesian coverage (`w0w1 = 0.7` omits `theta = 1.10 deg` and odd `eps`; `w0w1 = 0.9` omits odd `eps`), and solver-dependent `nu_max in {3.7, 3.8, 3.9, 4.0}`. Restricting features strictly to `|V_b| <= 60.0 mV` and `|V_g| <= 27.0 V` prevents both boundary extrapolation under hard miscalibration (`±29 V` clip at `nu_max = 3.7`) and any shortcut based on array width or endpoints.
- **Physical Preprocessing**: Per-column normalization on original gate columns *prior* to horizontal interpolation exactly cancels multiplicative column jitter and single-column tip glitches; log compression `log(M + 0.10)` equalizes upper/lower Hubbard subbands (`|V_b| ~ 10–45 mV`) relative to the sharp zero-bias flat-band spike and renders multiplicative tip transmission `tau(V)` linearly additive.
- **Nonlinear Composition**: On identical 112-D PCA features at `N = 4,128`, the shared nonlinear residual bottleneck (`h(z) = z W_0 + SiLU(z W_1 + b_1) W_2 + b_2`) beat closed-form linear primal ridge by **`+0.0417`** on `[12000, 12240)` (`0.9938` vs `0.9521`), specifically closing the error gap on `miscalibrated|hard` and `mixed|hard` where pixel shifts are nonlinear.
- **Compression Ablation (`a4/representation`)**: Removing the 112-D PCA compression (`d_in = 1,476`) took `4.2x` longer to fit (`66.65 s` vs `15.77 s`) and yielded `S = 1.0000` on `tune` with slightly lower hard exact accuracy (`0.850` vs `0.900`) and `0.9938` vs `1.0000` on `[36000, 36240)`. Thus 112-D regularized PCA compression acts as an effective denoiser and speed-up without sacrificing accuracy.

### 4.2 Aggregate Failure Modes Across Splits
- Across all three independent unmodified evaluations (`[12000, 12240)` `n=240`, `tune` `n=60`, `[36000, 36240)` `n=240` — **540 maps total**), `a4/direct` had **only 1 near miss total** (on `mixed|hard` in `[12000, 12240)`), zero `eps` errors, and zero `w0w1` errors; all remaining exact misses (`6/540`, `1.1%`) were single-grid-step `0.02 deg` twist-angle confusions concentrated exclusively in `hard` (`mixed|hard` and `miscalibrated|hard`).
- By contrast, `baseline/official` on `[36000, 36240)` had `64/240` exact errors and `20/240` near misses (`11` `w0w1` mismatches, `43` theta-only errors, `6` joint theta+eps errors), concentrated in `miscalibrated|hard` and `mixed|hard` where pixel-wise correlation against unshifted nominal templates breaks down.

### 4.3 Correction Terms (H2), Perturbation Stress (H3), Interpolation (H4) & Profile Transfer
- **H2 (Explicit Correction Supervision)**: `a4/joint` clearly linearized incremental shifts `(b, a, d)` in `h(X') - h(X)` (`R^2 = 0.957–0.982` even on out-of-training-range combined shifts) and altered shared weights substantially (`L2 = 5.96`), yet did **not** beat `a4/augmented` (`alpha = 0`) on material near-hit rate on `tune` (`1.000` vs `1.000`), unmodified `[36000, 36240)` (`0.9938` vs `0.9938`), or combined OOR shifts (`0.9813` vs `0.9875`). The plausible explanation is that `N = 4,128` draws from `cascade-v1` already span `±1.3 V` gate shifts and `±7.8%` stretches — wider than the `±0.5 V / ±3%` incremental training perturbation — leaving little headroom for auxiliary supervision to improve material invariance further, although `joint` achieved slightly better shifted probability calibration (`NLL 0.0571` vs `direct 0.0650`) and narrower-support retention (`0.9000` vs `0.8750`).
- **H3 (Robustness)**: All three classifiers maintained `S >= 0.9813` under unfamiliar combined OOR shifts (`flip <= 0.029`). Resolution blur (`+1.5 mV / +0.8 V`) favored paired training (`augmented`/`joint` `0.9875` vs `direct` `0.9750`), while masking `|V_g| > 21 V` degraded all models (`0.875–0.900`), confirming genuine physical dependence on higher-filling cascade resets (`|nu| ~ 2.2–2.8`).
- **H4 (Unseen `theta = 1.06 deg` Interpolation)**: The refitted continuous regressor predicted unseen `theta = 1.06 deg` maps with `mean |dtheta| = 0.0058 deg` (`mean pred = 1.0577 deg`), `|deps| = 0.093`, `r_acc = 1.000`, and `1.000` (`59/59`) near-hit rate vs `0.136` for the training-only constant predictor — strong evidence that within the IPT family, the shared bottleneck learns a smooth, physically ordered manifold in `(\theta, \epsilon)` rather than mere rote template lookup.
- **Profile Transfer**: Training `direct` strictly on single-family profiles (`3,096` parents, excluding all `mixed`) retained `1.000` on Easy and Medium `mixed` diagnostic maps and dropped to `0.850` on Hard `mixed` (`S = 0.9250` vs `1.0000` full, CI `[-0.150, 0.000]`), showing partial compositional transfer with a real penalty when severe broadening and miscalibration co-occur unseen.

### 4.4 Probability Calibration & Uncertainty Decision
- Disjoint temperature scaling on `[24000, 24240)` (`T = 0.4373` for `direct`) improved `[36000, 36240)` NLL nearly 4x (`0.0742 -> 0.0188`, `Brier = 0.0104`, `ECE = 0.0095`) and cut combined-OOR NLL in half (`0.1377 -> 0.0650`, `ECE = 0.0192`).
- Uninflated posterior RMS `2 sigma` widths collapse to `0.00022 deg` on Easy and `0.0036 deg` on Hard (`234/240` maps place `>99%` mass on one discrete grid point). Because discrete 86-point delta posteriors cannot express continuous off-grid or model-mismatch uncertainty without artificial inflation, **`*_sigma` columns are intentionally omitted** from canonical CSV outputs per `GOAL.md`.

---

## 5. Limitations, Solver Bias & Future Lead Validation Protocol

1. **Simulator & Solver Specificity (IPT vs CT-QMC)**: All training and validation maps here come from `cascade-v1` built on 86 real-axis IPT calculations (`T_K = 11.6 K`, `xi_nm = 10 nm`) mirrored by exact particle-hole symmetry `A(w, -nu) = A(-w, nu)` and measured on the fixed Wong 2020 low-res grid (`V_set = -75 mV`, `I_set = -0.55 nA`, `r_cf <= 0.3`). As noted in `GOAL.md`, IPT systematically narrows pinned flat-band windows and advances integer-filling resets relative to CT-QMC, and real STM maps break exact particle-hole symmetry, contain strain/heterostrain, tip-dependent remote bands, and different bias/gate ranges. **No experimental parameter claims are made from this study.**
2. **How the Lead Should Test Physical Validity Beyond `cascade-v1`**:
   - **Matched CT-QMC cross-solver stress test**: Pass the nine public CT-QMC reference cascades through `make_pseudo` (without retraining A4) and inspect signed `(\Delta\theta, \Delta\epsilon, \Delta r)` bias and residual spectra to quantify how strongly A4's IPT-trained decision boundaries shift under more accurate correlation physics.
   - **Residual & out-of-distribution audit**: Compute PCA reconstruction residual `||x_std - x_std P P^T||_2` on CT-QMC and stripped real STM maps to detect out-of-manifold inputs before trusting classifier confidence (since temperature-calibrated softmax remains overconfident under structural model misspecification).
   - **Blind experimental & same-device consistency study**: After stripping source metadata and reported twist angles from experimental panels (`Wong 2020`, etc.), run frozen `a4/direct` and `a4/regression` on overlapping panels from the *same* physical device (e.g., low-res vs high-res scans) and test whether inferred `(\theta, \epsilon, w_0/w_1)` remain invariant across scan resolutions, tip conditions, and gate sweeps before comparing against published values.
3. **Skipped Tests**: None. All 7 predeclared tuning looks, all 5 learning-curve prefixes, all 6 matched variants, and all 4 post-selection diagnostic suites (including optional profile transfer and template-grouped bootstrap) completed in full.

---

## 6. Deterministic Rebuild Recipe & Resource Budget Accounting

### Lead Deterministic Rebuild & Verification Commands
From a clean checkout on the committed `agent/a4` revision (no cached files required):
```bash
source env.sh
.venv/bin/python -m evaluation.check theory
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s approaches/a4 -v
# Regenerate all 6 pickle-free .npz artifacts deterministically (~6 min single-CPU):
.venv/bin/python -m approaches.a4.train fit-variants --n-locked 4128 --no-write-configs
sha256sum artifacts/a4/*.npz
# Verify SHA-256 matches configs/a4/*.json, especially direct_s31.npz:
#   b1ba3d7943a9ee598b4965f4cbbfa0f4b3d04f107b6e195f942074ceabee8f9f  artifacts/a4/direct_s31.npz
# Regenerate curated figures:
.venv/bin/python -m approaches.a4.figures
```

| Artifact (`artifacts/a4/`, ignored) | Bytes | SHA-256 | Config |
| --- | ---: | --- | --- |
| `direct_s31.npz` | 1,637,694 | `b1ba3d7943a9ee598b4965f4cbbfa0f4b3d04f107b6e195f942074ceabee8f9f` | `configs/a4/direct.json` |
| `augmented_s31.npz` | 1,637,694 | `bdc6fb33bb62cb0c41e09971f5e7df4bf789a834466c0e44fbe4c5fd69989895` | `configs/a4/augmented.json` |
| `joint_s31.npz` | 1,637,694 | `4dcb3356ff877e2bdf9ded2cdd84d393309f499fee8979bf771812f5c11bf55d` | `configs/a4/joint.json` |
| `regression_s31.npz` | 1,594,028 | `11254ed8a9dc19cda9e7a3512b4126f607964fa5252e032eff9f9706b8045ef4` | `configs/a4/regression.json` |
| `representation_s31.npz` | 2,410,302 | `be382cca77c3d2af5f11298ffd36a208b3b19bfdb69e4590c234773d03d6ec1b` | `configs/a4/representation.json` |
| `repeat_s73.npz` | 1,637,694 | `f6eb546476eddbe4fc5790effd8977f1be23f9e021c28fcde8031e20ef8222d4` | `configs/a4/repeat.json` |

### Resource Budget Accounting (All Strictly Within Caps)
- **Cumulative Compute Time**: `~8.7 minutes` total (`522 s` across preflight tests `12 s`, A4 unit tests `2 s`, pilot `4 s`, Look 1 baseline `10 s`, learning curve `192 s`, 6 variant fits `183 s`, Looks 2–7 `32 s`, diagnostics `70 s`, figure generation & final verification `~17 s`) — **19% of the 45-minute cap**, single-CPU / single-thread BLAS, one job at a time.
- **Peak Memory (RSS)**: **`671.7 MiB`** (`10.9%` of the 6 GiB limit).
- **Additional Local Storage**: **`~114 MiB`** (`runs/` `116 KiB`, `artifacts/a4/` `11 MiB`, `scratch/a4/` `103 MiB`; `1.4%` of the 8 GiB limit). Every Git-tracked file under `*/a4/` is `< 610 KiB` (`< 1 MiB`).
- **Projected 240-Map Holdout Build + Prediction Time (`a4/direct`)**: In Look 2 (`60` tuning maps inside Landlock worker), total worker time including Python startup, artifact load, and 60 predictions was `3.21 s`, while pure feature+forward inference measured `0.93 ms / map` (`0.222 s` per 240 maps). Projected 240-map Landlock worker build + prediction runtime is **`~3.5–4.5 seconds`** (`< 0.3%` of the 30-minute worker timeout).
