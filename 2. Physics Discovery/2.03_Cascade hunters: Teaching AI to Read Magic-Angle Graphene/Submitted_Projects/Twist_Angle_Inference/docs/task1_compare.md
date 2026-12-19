# Task 1 — Compare: cascade features, theory vs experiment

> *"Extract the cascade features (pinned windows, resets, branch energies) from experiment and
> theory, and set them side by side. Where does theory work, and where does it fail?"*

Owner: B. Every number below cites the log entry (`docs/log_b_features.md`, B-n) or file that
produced it. Draft — 2026-12-16, revised after the robustness check (B-19).

**In one sentence:** in Oh 2021 the pinned windows are clearly wider than IPT predicts, and
Wong 2020 / Choi 2021 point the same way under one map cleaning but not under another; the reset at
ν ≈ 0 agrees; for the other resets and branch energies our detection on real data is too weak to say.

## Short answer

- **Pinned windows: theory is too narrow — firmly for Oh 2021, tentatively elsewhere.** With our
  standard cleaning, every sample's windows are wider than IPT's, against the whole IPT grid and
  against each best-matching cascade, as the organisers' note that IPT narrows the windows
  predicts. A second, independent cleaning (curvature map) keeps the result only for Oh 2021; for
  Wong 2020 and Choi 2021 it disappears (B-19). So: one robust case, two cleaning-dependent ones.
- **The reset at ν ≈ 0: theory works.** Every real map shows it, at a position within ~0.4 of
  where all IPT cascades put it.
- **Other resets and branch energies: not decided.** Our detector finds too few resets on real
  maps to compare them reliably (see Limitations). One hole-side reset (Choi 2021) sits later
  than IPT predicts, consistent with "IPT moves resets earlier", but it is a single feature.

## Method

One extraction for both sides, so a difference cannot come from measuring them differently:

1. **Map → `prepare_real`** (B-11): crop to |bias| ≤ 40 mV and |ν| ≤ 3.8, subtract each row's
   median over gate, subtract a 6 mV-smoothed copy along bias, clip at 0. Applied to theory too.
2. **`features()`** (B-3 – B-8, B-12): track the band through the columns (B-4); a reset is an
   upward step > 15 mV, placed midway between where the new branch appears and the old one
   fades (B-5); a pinned window is ≥ 2 columns with the band within ±5 mV of 0 (B-6); branch
   energies are the band's energy at those onsets and fades (B-7).
3. **Theory**: all 86 IPT cascades (`theory/ipt`), rendered through the organisers' forward
   model with no distortion and no noise (B-10, B-13).
4. **Experiment**: wong2020/fig1c_low_res, oh2021/fig1c, choi2021natphys/fig4a, with ν from each
   panel's own gate calibration (B-13); plus, for the best-match comparison, all five STM panels
   with C's fitted axes and with the authors' axes (B-16, B-17).

Validation on synthetic data, where the answer is known (B-4 – B-8): mirror-symmetry error of
reset positions 0.052 in ν, of window centres 0.033; detected positions agree with the
noise-free render 0.90 (resets) / 0.95 (windows) over 480 pseudo-experiments.

## Results

### 1. Pinned windows — theory fails (too narrow)

Against the whole IPT grid (B-13, `figures/b_task1/task1_numbers.txt`):

| | median pinned-window width (Δν) |
|---|---|
| IPT, 86 cascades | **0.42** (5–95 %: 0.21–0.99, n = 634) |
| Wong 2020 fig1c | 0.69 |
| Oh 2021 fig1c | 1.02 |
| Choi 2021 fig4a | 0.64 |

Against each sample's best match (C's common ±40 mV fits, `c/inference` @ `c382b4c`; B-17,
`docs/b_fit_residuals_40mV.csv`), median width data − theory, fitted axes | authors' axes:

| panel | best match | fitted | authors |
|---|---|---|---|
| wong2020/fig1c_low_res | th1.08_w0.7_xi10_eps10 | no match | +0.47 |
| wong2020/fig1c_high_res | th1.08_w0.7_xi10_eps10 | −0.00 | +0.22 |
| wong2020/fig3a | th1.08_w0.7_xi10_eps10 | +0.23 | +0.14 |
| oh2021/fig1c | th1.08_w0.7_xi10_eps8 | no match | +0.94 |
| choi2021natphys/fig4a | th1.08_w0.7_xi10_eps10 | +0.64 | +0.46 |

Every matched case is ≥ 0: real windows are as wide or wider. On the full ±75 mV window the
sign flipped with the axis choice on two panels (B-16); on the common ±40 mV window it does not.

**Robustness check: a second, independent cleaning** (B-19, `scripts/b_window_robustness.py`).
`prepare_curvature` takes −d²/dE² of the map (2 mV smoothing) and shares nothing with
`prepare_real` except the crop. On clean IPT renders both give the same median width (0.42).
On real maps they disagree:

| | median width: prepare_real | curvature | best match, data − theory: prepare_real | curvature |
|---|---|---|---|---|
| Oh 2021 fig1c | 1.02 | **0.96** | +0.94 | **+0.17** |
| Wong 2020 fig1c_low_res | 0.69 | 2.85 (one window; unusable) | +0.48 | no match |
| Wong 2020 fig1c_high_res | — | — | +0.22 | −0.04 |
| Wong 2020 fig3a | — | — | +0.14 | −0.01 |
| Choi 2021 fig4a | 0.64 | 0.40 | +0.46 | −0.30 |

Only Oh 2021 is wider under both. Curvature amplifies noise and matches fewer windows (Choi:
1 of 6), so it is not obviously the better cleaning either; we report the dependence rather than
pick the cleaning that gives the clearer answer.

### 2. Resets — theory works at ν ≈ 0; elsewhere undecided

- ν ≈ 0: IPT puts it at −0.05…+0.05 (5–95 %, all 86 cascades); measured −0.05 (Oh), 0.24
  (Choi), 0.40 (Wong) (B-13). Wong's is visibly at ≈ 0 on the map; the detector's 0.40 is its
  error (B-11).
- Hole side: Choi's reset at −2.04 vs the IPT cluster −2.89…−2.16 (median −2.47), so later in
  experiment than in IPT (B-13). Consistent with the organisers' note that IPT moves resets
  earlier, but it is one feature in one sample.
- Against best matches: 0–3 resets matched per panel; median shifts −0.14…+0.23 ν where
  matched (B-17). Too few to conclude.

### 3. Branch energies — undecided

The extraction works on synthetic data (mirror error 1.3 mV, B-7), but on real maps the few
matched resets give branch-energy differences from −39 to +15 mV (B-17), and IPT energies pile up
at the ±40 mV crop (B-13). No claim.

### 4. A pointer to *why* theory fails

Not B's measurement, quoted from teammates: on a common ±40 mV window, 12 of 15 real fits land in
one corner of the IPT grid (θ 1.06–1.08, ε 9–10, w0/w1 0.7) (A, `a/axis-fit` logs 38–41), and in
C's table 4 of 5 STM panels share th1.08_w0.7_xi10_eps10 (B-17). A fit that piles up at the grid
edge suggests the model is missing something rather than that the samples share parameters.
C's logged strained-vs-unstrained QMC test (`docs/log_c_physics.md` Entry 7,
`docs/c_qmc_strain_j1.csv`): strained (0.15 %) QMC beats unstrained QMC inside |E| ≤ 10 meV on
Wong fig1c, Oh fig1c and Choi fig4a, but the advantage shrinks or reverses once only |E| > 22 meV
is kept; on Wong fig3a strained QMC beats the whole 86-cascade IPT library (r* 0.636 vs 0.510,
full map, refit axes) — not like-for-like: QMC and IPT templates go through different processing
and fit settings, and under other settings the same comparison gave 0.48 (see
`docs/task3_explore.md` §5). Strain does not explain the wider real windows: D's
`strain_control()` finds 0.15 % strain + relaxation (QMC #3 vs #2) *narrows* windows (−0.35 / −0.28 / −0.15 ν,
`docs/task3_explore.md`). Of the candidates checked, only IPT's own bias vs QMC (D's comparison)
goes in the widening direction.

## Limitations

- **Reset detection on real maps is weak.** 2–3 resets per map vs 5–7 on theory (B-13). Not a
  column-density effect (B-14). A multi-branch detector finds missed resets but its count ranges
  3–23 with threshold choice, and there is no ground truth to pick one (B-15). Reset and
  branch-energy statements above are therefore limited to ν ≈ 0 and single examples.
- **Preprocessing.** `prepare_real` suppresses structure broader than ~6 mV and anything present
  at all gates (B-11). It is applied identically to theory, but real-map window widths still
  change with the cleaning (B-19): the window result is robust for Oh 2021 only.
- **Axes.** Real ν is the authors' calibration (±0.5 V reading accuracy) or C's fit, whose
  `gamma_tip` sits at its bound on 3 of 5 STM panels (C; A: misspecification). Window residuals
  are robust to this on the ±40 mV fits; reset residuals are not tested for it.
- **Theory is IPT only here.** The IPT-vs-QMC comparison (the direct test of "IPT narrows windows
  / moves resets earlier") is D's.
- **Gate resolution.** Window positions and widths depend on the gate step even within one
  cooldown: Wong fig1c_low_res (1.0 V steps) merges high_res's (0.15 V) two windows into one and
  finds one at −26.5 V that high_res does not (A's log entry 46, from B-27's extraction). The Wong
  width above comes from low_res, one more reason it is not claimed. The Oh result uses a single
  panel, so it is not tested against resolution.
- **Thresholds were set on IPT renders** (15 mV jump, ±5 mV window), which may not suit real
  morphology.

## Reproduce

```bash
./.venv/bin/python scripts/b_task1_figures.py --out figures/b_task1     # figure + numbers (B-13)
./.venv/bin/python scripts/b_fit_residuals.py --matches docs/c_real_matches_40mV.csv \
    --out docs/b_fit_residuals_40mV.csv                                  # best-match residuals (B-17)
./.venv/bin/python scripts/b_window_robustness.py --matches docs/c_real_matches_40mV.csv  # second cleaning (B-19)
./.venv/bin/python scripts/b_real_first_look.py --plot /tmp/real.png      # real maps + tracked band (B-11)
```

Figures (`figures/` is gitignored; regenerate with the first command):
`figures/b_task1/features_vs_theory.png` (resets, windows, energies vs ν; IPT grey, experiments
in colour) and `figures/b_task1/maps.png` (prepared real maps with detected features).
