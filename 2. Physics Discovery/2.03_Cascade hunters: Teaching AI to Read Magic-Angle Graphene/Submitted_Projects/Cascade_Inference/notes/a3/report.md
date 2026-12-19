# A3 report: physics-based feature matching for (θ, ε, w₀/w₁) under axis distortions

Owner a3 · branch `agent/a3` · base `fa18a9f` · lock `34c28333fe0b6ae5af055f46a9315a6220116259` · tuning revision
`607b47c084a9b78bef5478908a04c9aeb357a139` · data `1f0c22f` · protocol cascade-v1 · lock digest `49076b57...c9`.
All claims below are synthetic. Training diagnostics describe fresh draws of the 86 known IPT templates. Tuning is
adaptive, with 60 cases and aggregates only. There are no dev, holdout, blind or real-data claims.

## 1. Answer and recommendation

- **Recommendation: `a3/core` for independent lead confirmation**, as written in `configs/a3/core.json`, at lock
  `34c2833`. The tuned and recorded revision is `607b47c`; the method sources and configs are byte-identical to the lock.
  It is selected by the preregistered rule: of the two eligible candidates it has the higher tuning S (0.983 against
  0.950 for `a3/alternative`), and it beats the same-runner baseline (0.825).
- **The evidence for a real gain is weaker than the tuning number suggests.** On the held-out training diagnostic
  (516 fresh draws, paired), core improves S by only +0.027 [−0.017, +0.072]. That is inconclusive against the
  proposed ΔS ≥ 0.02 with a lower bound above 0. `a3/alternative` is +0.061 [+0.019, +0.105] on the same draws, but
  lost on tuning, so the order between the two candidates is not stable. If the lead freezes more than one method,
  alternative is the natural secondary contrast. Disclose it as an extra comparison.
- **Where the gain comes from.** The extracted features are robust to gate miscalibration: miscalibrated/hard near
  is 0.84 for core against 0.47 for the baseline. They are fragile to energy broadening: warm-broad/hard near is
  0.74 against 0.98. Core also loses exact recovery at easy level (146/172 against 156/172 exact; 166 against 172
  near). The improvement is a trade between distortion families, not a uniform gain.

## 2. Feature dictionary (extractor v3, `approaches/a3/extract.py`)

Preprocessing applies to every map: support |bias| ≤ 60 mV and |gate| ≤ 28 V. The 28 V bound is the largest window
inside every map's clipped range under hard-level calibration bounds. Negative conductance is clipped, the map is
smoothed by a 1.5 meV Gaussian along bias, and each column is divided by its support mean. The dominant ridge E*(g)
is the column argmax refined to sub-bin with a parabola. Sides g > 0 and g < 0 are scanned outward (t = |g|) with
energy flipped on g < 0, and per-side values are averaged over the available sides. References are the 86 IPT
cascades rendered without distortions on a nominal 1 V gate grid at four phases and averaged over phases. Their
landmark support is |g| ≤ 34 V; summaries still use 28 V.

| Name | Variant use | Definition | Units | Reliability rule |
|---|---|---|---|---|
| R1, R2 | absolute | Reset k: an outward upward jump of E* from ≤ −8 meV to within ±10 meV of E_F, by ≥ 10 meV across one column (or two if neither inner pair qualifies). It must be confirmed by a majority in the 2 V on each side. R1 lies in t ∈ [9, 17.5) V; R2 is the first later reset in [17.5, 28] V with 6 ≤ R2−R1 ≤ 15 V. t < 6 V is excluded. | V | Missing if not confirmed. Never imputed. A reset found between R1 and R2 voids R2. |
| D1 | absolute | R2 − R1 | V | needs R1, R2 |
| W1, P1 | absolute, core | Cycle-1 pinned width: run from the first post-R1 column with \|E* − e_ref1\| ≤ 4 meV, where e_ref1 is the median E* in the 2 V after R1. P1 = W1/D1. | V, – | Missing if the run reaches R2 |
| B0, b0 | absolute, core | R1 − Q0, where Q0 is the end of the last plateau-0 run (span ≥ 1 V) in 0.5 V ≤ t < R1. b0 = B0/D1. | V, – | plateau 0 resolved |
| W0, w0 | absolute, core | Plateau-0 width Q0 − A0; w0 = W0/D1 | V, – | start resolved inside the search window |
| rr | core | R1/R2 per side. Scale-free; the offset cancels to first order only after pooling the two sides. | – | needs R1, R2 |
| J1, J2 | core | E*(first post-reset column) − E*(last pre-reset column). The bias offset cancels exactly and tip gating cancels to γ·0.1 filling. | meV | with reset |
| de55, de70, de85 | core | E* at cycle-1 fraction x = 0.55, 0.70, 0.85 (linear interpolation, no extrapolation) minus e_ref1 | meV | inside cycle-1 columns |
| dep1, dep2, epin, e55-e85 | absolute | Signed counterparts: E* at the last pre-reset column, e_ref1, and E* at the same fractions | meV | as above |
| S1, S2 | diagnostic only | Same-column gap: the upcoming-branch secondary peak in [−5, 15] meV (≥ 10% of the column maximum) minus the deep branch, in the last pre-reset column | meV | Unresolved on 13–14 templates, so excluded from all matchers (§5) |
| La, Lb | core, absolute | Mean central-weight fraction Σ_{\|E\|≤5} / Σ_{\|E\|≤60} over the first and second half of cycle 1 | – | needs cycle 1 |
| Aa, Ab | asym | Mean signed (I₊ − I₋)/(I₊ + I₋) in 5 < \|E\| ≤ 40 meV at the same gate, flipped on g < 0, by cycle-1 half | – | needs cycle 1 |
| pinfrac, medabsE, Lall, Aall | fallbacks | Whole-support (28 V) summaries: share of columns with \|E*\| ≤ 4 meV, median \|E*\|, mean central fraction, mean signed asymmetry | –, meV | always defined except for degenerate maps |

**Matching.** D_p = Σ w_j Huber₁.₅((f_j − b_j − μ_pj)/s_j)/Σ w_j, with equal total weight per family. J is the set of
query-available features finite for all 86 templates; a template is never rewarded for offering fewer comparable
measurements. A family with no usable feature falls back to its frozen summary. Missingness is never a predictor.
If no coordinate exists, the answer is the constant (1.04, 7, 0.8); this was used for 0% of training draws. Ties
resolve ascending by (θ, ε, r). b_j and s_j are the median and 1.4826·MAD of fitting residuals on [0, 1032) with
resolution floors (`results/curated/a3/fit_v3.json`). `alternative` replaces the Huber sum with a Mahalanobis form
using the fitting residual correlation shrunk 30% toward identity, with z clipped at ±4. Outputs are grid values; no
sigmas are claimed.

## 3. Feature-by-parameter evidence (training diagnostic [1032, 1548), n = 516; 86 references)

Discrimination is the share of draws whose true template is closer, under that feature alone, than each immediate
same-slice neighbour (0.5 = no information; ties or unavailable count as 0.5). B is the median matched template
step per unit (0.02°, 1, 0.1) divided by the median distortion error, floored at resolution. Sign consistency is the
share of balanced-grid matched pairs (θ 1.00–1.08, ε {4, 6, 8, 10}, all r) moving in the median direction, with that
direction shown; "flat" means the median matched change is exactly zero, i.e. the landmark is quantized.

| Feature | Discrimination θ / ε / r | B θ / ε / r | Balanced-grid sign consistency θ / ε / r | Avail. fit / diag | Scale s (bias b) |
|---|---|---|---|---|---|
| P1 | 0.64 / 0.67 / 0.72 | 1.5 / 0.94 / 2.7 | flat / 0.56+ / 0.55+ | 0.986 / 0.984 | 0.0236 (+0.00227) |
| b0 | 0.55 / 0.60 / 0.67 | 0.31 / 0.52 / 1.8 | flat / 0.93− / 0.88− | 0.984 / 0.983 | 0.0573 (-0.0705) |
| w0 | 0.61 / 0.69 / 0.80 | 1.1 / 1.5 / 2.6 | flat / 0.60+ / 0.85+ | 0.984 / 0.983 | 0.0337 (-0.00227) |
| rr | 0.59 / 0.63 / 0.66 | 0 / 0 / 1.7 | flat / flat / 0.82− | 0.986 / 0.984 | 0.0105 (-0.0158) |
| J1 | 0.72 / 0.98 / 0.89 | 1.3 / 6.9 / 5.2 | 0.54+ / 1.00− / 0.72+ | 1.000 / 1.000 | 0.563 (-0.0755) |
| J2 | 0.82 / 0.94 / 0.93 | 2.9 / 7 / 9 | 0.69+ / 0.93− / 0.53+ | 0.986 / 0.984 | 0.5 (+0.0809) |
| de55 | 0.74 / 0.83 / 0.87 | 2.1 / 2.6 / 5.7 | 0.56− / 0.93+ / 0.90+ | 0.986 / 0.984 | 0.852 (-0.0725) |
| de70 | 0.73 / 0.90 / 0.89 | 2.8 / 3.8 / 7.7 | 0.75− / 1.00+ / 0.78+ | 0.986 / 0.984 | 1.06 (+0.227) |
| de85 | 0.78 / 0.95 / 0.95 | 2.3 / 5.7 / 7.8 | 0.73− / 0.98+ / 0.65+ | 0.986 / 0.984 | 0.636 (+0.00855) |
| La | 0.60 / 0.62 / 0.65 | 0.72 / 0.3 / 1.4 | 0.58+ / 0.56− / 0.85+ | 0.986 / 0.984 | 0.0516 (-0.0235) |
| Lb | 0.62 / 0.73 / 0.79 | 0.57 / 1.2 / 2.5 | 0.54+ / 1.00+ / 0.72− | 0.986 / 0.984 | 0.0156 (-0.000199) |
| Aa | 0.65 / 0.69 / 0.68 | 0.94 / 0.88 / 1.5 | 0.56− / 0.62+ / 0.57− | 0.986 / 0.984 | 0.059 (+0.0127) |
| Ab | 0.64 / 0.72 / 0.78 | 0.94 / 1.1 / 3.3 | 0.52− / 0.51+ / 0.62− | 0.986 / 0.984 | 0.0393 (+0.0156) |
| R1 | 0.56 / 0.61 / 0.59 | 0 / 0 / 0 | flat / flat / flat | 1.000 / 1.000 | 0.3 (-0.375) |
| R2 | 0.59 / 0.59 / 0.73 | 0 / 0 / 2.9 | flat / flat / 0.68+ | 0.986 / 0.984 | 0.371 (+0.125) |
| D1 | 0.59 / 0.58 / 0.70 | 0 / 0 / 2.5 | flat / flat / 0.60+ | 0.986 / 0.984 | 0.371 (+0.5) |
| W1 | 0.61 / 0.64 / 0.74 | 0.42 / 0.42 / 1.7 | flat / 0.51+ / 0.57+ | 0.986 / 0.984 | 0.3 (+0.25) |
| B0 | 0.56 / 0.64 / 0.66 | 0 / 0.83 / 2.1 | flat / 0.96− / 0.90− | 0.997 / 0.998 | 0.371 (-0.5) |
| W0 | 0.58 / 0.66 / 0.81 | 0 / 1.2 / 3.3 | flat / 0.60+ / 0.93+ | 0.997 / 0.998 | 0.3 (+0.25) |
| dep1 | 0.68 / 0.97 / 0.89 | 1.3 / 7.7 / 5.1 | 0.79− / 1.00+ / 0.85− | 1.000 / 1.000 | 0.687 (+0.0726) |
| dep2 | 0.75 / 0.90 / 0.88 | 2.5 / 5.2 / 6.8 | 0.65− / 0.93+ / 0.55− | 0.986 / 0.984 | 1.02 (-0.0212) |
| epin | 0.72 / 0.77 / 0.72 | 0.68 / 0.85 / 0.66 | 0.85− / 0.60− / 0.53− | 1.000 / 1.000 | 0.5 (+0.095) |
| e55 | 0.73 / 0.77 / 0.87 | 1.7 / 1.8 / 4.6 | 0.62− / 0.89+ / 0.82+ | 0.986 / 0.984 | 1.18 (-0.066) |
| e70 | 0.75 / 0.87 / 0.88 | 2.5 / 2.9 / 6.5 | 0.77− / 1.00+ / 0.78+ | 0.986 / 0.984 | 1.25 (+0.274) |
| e85 | 0.72 / 0.91 / 0.90 | 1.9 / 4.8 / 7.2 | 0.77− / 1.00+ / 0.62+ | 0.986 / 0.984 | 0.854 (+0.0718) |
| S1 | n/a / n/a / n/a | 0.92 / 9.3 / 5.6 | 0.58− / 0.88− / 0.83+ | 0.834 / 0.855 | 0.5 (-0.0389) |
| S2 | n/a / n/a / n/a | 2.1 / 8.2 / 8.8 | 0.64+ / 1.00− / 0.82+ | 0.828 / 0.855 | 0.5 (-0.00976) |
| pinfrac | 0.66 / 0.69 / 0.75 | 2.7 / 1.8 / 4 | flat / 0.58+ / 0.75+ | 1.000 / 1.000 | 0.0146 (+0.0117) |
| medabsE | 0.72 / 0.81 / 0.83 | 1.7 / 2.2 / 4.3 | 0.71+ / 0.93− / 0.95− | 1.000 / 1.000 | 1.01 (-0.109) |
| Lall | 0.61 / 0.61 / 0.65 | 0.5 / 0.45 / 1.5 | 0.60− / 0.62+ / 0.95+ | 1.000 / 1.000 | 0.0258 (-0.0124) |
| Aall | 0.54 / 0.72 / 0.63 | 0.45 / 1.1 / 1.1 | 0.56− / 0.53− / 0.53− | 1.000 / 1.000 | 0.0244 (+0.00151) |

## 4. Hypotheses

**H1 (supported for energy observables; weak for geometry).** Energy observables respond strongly and consistently
to ε: J1 falls by 3.6 meV per unit ε in 100% of balanced pairs, and de70 rises in 100%. They also respond to r. θ is
the weakest axis for every feature; the best single θ discrimination is J2 at 0.82. The scaled local Jacobian of the
core set has median singular values 20.0, 8.2 and 3.1, with the weakest direction mostly along θ
(|v_θ| = 0.89). Relative geometry alone is degenerate: its median smallest singular value is 0.32, its 10th
percentile is 0, its weakest direction mixes θ and ε (0.61/0.53), and the matched change in θ is exactly zero for
P1, b0, w0, rr and R1. Theory landmarks sit on a 0.1-filling grid that small θ or ε steps rarely move. Sensitivity
vectors are not parallel across families: energy carries ε and r, while geometry and weight add only weak,
partly independent θ and r information.

**H2 (supported for energies under gate distortion; not for gate geometry; reversed without gate distortion).**
Paired truth-versus-neighbour discrimination, relative minus absolute, with whole-draw resampling within levels
(10,000 replicates, seed 3103):

| Paired relative − absolute | profile | θ | ε | r |
|---|---|---|---|---|
| core-minus-absolute | miscalibrated | +0.050 [-0.004, +0.105] | +0.058 [+0.027, +0.093] | -0.010 [-0.040, +0.020] |
| core-minus-absolute | mixed | +0.004 [-0.062, +0.070] | +0.031 [+0.008, +0.062] | +0.005 [-0.034, +0.039] |
| core-minus-absolute | noisy-tip | -0.004 [-0.031, +0.023] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| core-minus-absolute | warm-broad | -0.054 [-0.097, -0.019] | -0.012 [-0.027, +0.004] | -0.015 [-0.039, +0.000] |
| energy_relative-minus-energy_absolute | miscalibrated | +0.089 [+0.027, +0.151] | +0.078 [+0.043, +0.116] | +0.010 [-0.020, +0.040] |
| energy_relative-minus-energy_absolute | mixed | +0.101 [+0.031, +0.171] | +0.066 [+0.035, +0.101] | +0.029 [-0.019, +0.078] |
| energy_relative-minus-energy_absolute | noisy-tip | -0.008 [-0.035, +0.019] | +0.000 [+0.000, +0.000] | -0.010 [-0.029, +0.000] |
| energy_relative-minus-energy_absolute | warm-broad | -0.047 [-0.093, -0.004] | -0.016 [-0.031, -0.004] | -0.010 [-0.025, +0.000] |
| geometry_relative-minus-geometry_absolute | miscalibrated | +0.029 [-0.019, +0.076] | +0.062 [+0.016, +0.112] | -0.022 [-0.092, +0.047] |
| geometry_relative-minus-geometry_absolute | mixed | -0.002 [-0.058, +0.052] | +0.031 [-0.023, +0.085] | -0.053 [-0.141, +0.029] |
| geometry_relative-minus-geometry_absolute | noisy-tip | -0.035 [-0.062, -0.012] | -0.014 [-0.043, +0.012] | -0.039 [-0.078, -0.010] |
| geometry_relative-minus-geometry_absolute | warm-broad | -0.050 [-0.085, -0.019] | -0.027 [-0.056, +0.002] | -0.039 [-0.069, -0.015] |

Relative energies beat signed energies under miscalibration and mixed distortion for θ and ε, with intervals
excluding 0. Availability is unchanged (0.984–1.000 for both), so the gain is not from losing extraction. Relative
gate geometry helps only for ε under miscalibration. For r, and in all profiles without gate distortion (noisy-tip,
warm-broad), relative sets are equal or worse, because ratios add the quantization noise of several landmarks. Set
discrimination for all / miscalibrated / mixed draws:

| Set | θ all / miscal / mixed | ε all / miscal / mixed | r all / miscal / mixed |
|---|---|---|---|
| absolute | 0.853 / 0.872 / 0.779 | 0.964 / 0.934 / 0.938 | 0.987 / 0.980 / 0.966 |
| asym | 0.692 / 0.667 / 0.601 | 0.797 / 0.775 / 0.783 | 0.833 / 0.837 / 0.709 |
| core | 0.852 / 0.922 / 0.783 | 0.984 / 0.992 / 0.969 | 0.982 / 0.970 / 0.971 |
| energy_absolute | 0.832 / 0.814 / 0.713 | 0.963 / 0.922 / 0.934 | 0.982 / 0.980 / 0.951 |
| energy_relative | 0.866 / 0.903 / 0.814 | 0.995 / 1.000 / 1.000 | 0.987 / 0.990 / 0.981 |
| geometry_absolute | 0.696 / 0.698 / 0.641 | 0.753 / 0.740 / 0.669 | 0.908 / 0.874 / 0.816 |
| geometry_relative | 0.681 / 0.727 / 0.640 | 0.766 / 0.802 / 0.700 | 0.869 / 0.851 / 0.762 |
| weight | 0.651 / 0.736 / 0.682 | 0.716 / 0.752 / 0.678 | 0.812 / 0.802 / 0.786 |

**H3 (positive on tuning; inconclusive on paired training evidence; confirmation is the lead's).** Tuning gives core
ΔS = +0.158 in aggregate (0.983 against 0.825), with no paired interval available from the runner. The training
diagnostic gives the paired estimate +0.027 [−0.017, +0.072].

| Method | S | easy near/exact | medium near/exact | hard near/exact | mean abs dθ (e/m/h) | mean abs dε (e/m/h) | r correct | ΔS vs baseline [95% CI] |
|---|---:|---|---|---|---|---|---:|---|
| baseline/official | 0.856 | 172/156 | 156/126 | 133/101 | 0.0019 / 0.0080 / 0.0130 | 0.000 / 0.058 / 0.186 | 0.961 | - |
| a3/absolute | 0.838 | 167/150 | 163/128 | 124/89 | 0.0036 / 0.0062 / 0.0193 | 0.029 / 0.070 / 0.163 | 0.957 | -0.017 [-0.060, +0.025] |
| a3/alternative | 0.917 | 167/159 | 166/149 | 149/124 | 0.0024 / 0.0034 / 0.0092 | 0.006 / 0.006 / 0.087 | 0.971 | +0.061 [+0.019, +0.105] |
| a3/asym | 0.876 | 166/155 | 159/142 | 140/110 | 0.0036 / 0.0060 / 0.0136 | 0.017 / 0.052 / 0.093 | 0.948 | +0.020 [-0.022, +0.064] |
| a3/core | 0.883 | 166/146 | 164/138 | 139/107 | 0.0043 / 0.0055 / 0.0152 | 0.017 / 0.029 / 0.093 | 0.963 | +0.027 [-0.017, +0.072] |
| a3/energy | 0.897 | 160/148 | 158/134 | 150/116 | 0.0050 / 0.0072 / 0.0101 | 0.035 / 0.070 / 0.076 | 0.953 | +0.042 [-0.005, +0.088] |
| a3/geometry | 0.357 | 73/44 | 65/37 | 55/24 | 0.0271 / 0.0279 / 0.0297 | 1.099 / 1.134 / 1.378 | 0.698 | -0.499 [-0.552, -0.443] |
| a3/no_pin | 0.850 | 162/144 | 158/132 | 133/104 | 0.0041 / 0.0079 / 0.0159 | 0.035 / 0.058 / 0.110 | 0.948 | -0.006 [-0.053, +0.043] |

Near-hit rate by distortion profile and level on the training diagnostic (43 per cell):

| Profile / level | baseline | core | alternative | absolute |
|---|---:|---:|---:|---:|
| miscalibrated/easy | 1.000 | 0.977 | 0.977 | 0.977 |
| miscalibrated/hard | 0.465 | 0.837 | 0.884 | 0.605 |
| miscalibrated/medium | 0.837 | 0.953 | 0.977 | 0.977 |
| mixed/easy | 1.000 | 0.884 | 0.907 | 0.907 |
| mixed/hard | 0.674 | 0.698 | 0.814 | 0.535 |
| mixed/medium | 0.814 | 0.953 | 0.953 | 0.837 |
| noisy-tip/easy | 1.000 | 1.000 | 1.000 | 1.000 |
| noisy-tip/hard | 0.977 | 0.953 | 0.953 | 1.000 |
| noisy-tip/medium | 0.977 | 0.977 | 0.977 | 1.000 |
| warm-broad/easy | 1.000 | 1.000 | 1.000 | 1.000 |
| warm-broad/hard | 0.977 | 0.744 | 0.814 | 0.744 |
| warm-broad/medium | 1.000 | 0.930 | 0.953 | 0.977 |

## 5. Failure and degeneracy analysis

- **Quantized geometry.** Resets fall at theory-node midpoints (0.1 filling) and are sampled on a 1 V (about 0.105
  filling) gate grid. Most adjacent θ and ε templates share identical landmark positions (B = 0), so geometry alone
  scores S = 0.357 on the diagnostic and 0.367 on tuning.
- **θ confusion.** The closest template pairs outside near tolerance under core features are θ pairs at r = 0.7 and
  ε = 8–10, e.g. (1.00, 10, 0.7) against (1.04, 10, 0.7) at RMS 0.43 scale units. Only 0.2% of far pairs fall below
  RMS 1, and no pairs with different r do. Weight features alone leave 14.6% of different-r pairs below RMS 1, so
  the energy family is what separates r. The core r-confusion on the diagnostic is 1 case 0.7→0.8, 9 cases
  0.8→0.9 and 9 cases 0.9→0.7/0.8 (19 of 516; the baseline has 20).
- **Energy broadening.** warm-broad/hard near is 0.74, against 0.98 for the baseline. Broadening, filling smearing and
  c-weight shift the ridge and blur the reset bracket. This is the main loss and is not addressed within scope.
- **Censoring.** R2 beyond 28 V is unavailable for a query. Geometry and weight fall back on 1.6% of diagnostic draws;
  energy never falls back.
- **Pinned-width fragility.** e_ref1 uses the 2 V after the reset, so an arrival overshoot shifts it. Fig 4 shows
  ε = 6 at θ = 1.04 overshooting to +7 meV at 13 V, which halves its detected plateau. Phase averaging smooths the
  references, but the per-map widths stay noisy (P1 MAD scale 0.024).
- **Same-column gaps.** The secondary near-E_F peak is unresolved for 13–14 of 86 templates and about 15% of draws.
  The adjacent-column jump J_k replaced S_k before the lock (disclosed deviation). Where S is resolved it carries
  high B (ε 9.3), so a better secondary-peak detector could restore it.
- **Easy-level exact recovery.** Core's mean |Δθ| at easy is 0.0043, against 0.0019 for the baseline. The feature
  matcher discards pixel-level detail that the baseline exploits on undistorted maps.
- **Mirror diagnostic (separate, symmetry dependent).** The paired ratio (R1⁺ + R1⁻)/(R2⁺ + R2⁻) is available on
  96% of draws with no pairing errors (|residual| > 0.05). Its median |residual| is 0.007–0.009 under miscalibrated
  or mixed distortion, against 0.019 one-sided; a gate offset dithers the two sides' quantization. It is not used in
  inference and not claimed for real devices.
- **CT-QMC check (Q1, qualitative, after lock).** The extractor finds R1, R2 and plateaus on cascade_plot_2, but 15
  of 19 checked features lie outside the IPT reference range: P1 0.74 against ≤ 0.51, J1 18.9 against ≥ 22 meV,
  R1 11.25 against ≥ 12.9 V, and more central weight. The parameter point is not stated and the observable is total
  rather than f-projected A, so no solver attribution is made. The result does show that IPT-built references would
  be extrapolating on solver-different spectra (`results/curated/a3/qmc_check.json`).

## 6. Trials and tuning looks (all preserved; ledger in `notes/a3/ledger.md`)

| ID | Kind | Outcome |
|---|---|---|
| E1 5ff950cd… | theory exploration | resets, plateaus and depth scaling identified |
| E2 8047bf02… | visual inspection (train [0, 48)) | sawtooth survives all hard profiles |
| E3 0063c516… (v1, v2, b) | reference completeness | v1 R2 missing on 2 templates and S on 34; fixed in v2 |
| T0 65ef06ef… | timing [0, 24) | 33 ms/draw generation, 3 ms extraction |
| T1 d1863e75… | fit and in-sample check, v2 | superseded after a unit-test bug; numbers disclosed |
| T1v3 13c20594… | fit and in-sample check, v3 | fit JSON f7c25d92…; configs locked |
| D1 24ca5f55… | diagnostic [1032, 1548) | §3–§5 |
| F1 09ed1282… | figures | figures/curated/a3 |
| Q1 e2359c10… | CT-QMC qualitative | §5 |
| Tune 1–8 | runner, 8 of 8 looks (cap) | baseline 0.825 · core 0.983 · absolute 0.883 · energy 0.942 · geometry 0.367 · no_pin 0.925 · asym 0.967 · alternative 0.950; notes `notes/a3/<run-id>.md` |

Every tuning look appears above. There were no failures, rerolls or extra repetitions. The disclosed exposures are
the T1 v2/v3 in-sample scores and D1, both before any tuning look, plus the README's baseline dev aggregates.

## 7. Reproduction

```bash
source env.sh
.venv/bin/python -m evaluation.check theory
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s approaches/a3 -p 'test*.py' -v     # 15 tests
# training products (ignored scratch; only aggregates curated)
.venv/bin/python approaches/a3/featurize.py refs scratch/a3/refs_v3.npz
.venv/bin/python approaches/a3/featurize.py train 0 1032 scratch/a3/fit_feats_v3.npz --baseline
.venv/bin/python approaches/a3/fit.py scratch/a3/refs_v3.npz scratch/a3/fit_feats_v3.npz scratch/a3/fit_v3.json
#   expect sha256 f7c25d92a0e3a0de49a7d31583eb4246497fbf6a39bffcfa9b9446ad4795e120
.venv/bin/python approaches/a3/make_configs.py scratch/a3/fit_v3.json <sha256> ff0996bd5892a2e32b705a9031449ea6d78a9fb5
.venv/bin/python approaches/a3/featurize.py train 1032 1548 scratch/a3/diag_feats.npz --baseline
.venv/bin/python approaches/a3/evaluate_train.py scratch/a3/refs_v3.npz scratch/a3/diag_feats.npz scratch/a3/fit_v3.json scratch/a3/diag_eval.json --boot
.venv/bin/python approaches/a3/audit.py scratch/a3/refs_v3.npz scratch/a3/diag_feats.npz scratch/a3/fit_v3.json scratch/a3/audit_diag.json
.venv/bin/python approaches/a3/qmc_check.py scratch/a3/refs_v3.npz scratch/a3/qmc_check.json
.venv/bin/python approaches/a3/figures.py
.venv/bin/python -m evaluation.run tune a3/core       # likewise the other variants and baseline/official
```

The method uses no artifact files. References are rendered from public theory inside `build()`, and the fitted biases
and scales are committed in the config params. Everything is deterministic: no seeds are used (method seed 31 is
accepted and ignored, baseline seed 0, bootstrap seed 3103).

## 8. Runtime and resources

Worker prediction for 60 tune maps took 14.0–15.4 s, dominated by about 14 s of reference build (86 × 4 renders).
Extraction costs 3–4 ms per map. A conservative 240-map projection, scaling the whole 60-map time by 4, is under
60 s, far inside the 30-minute timeout. Peak RSS of any A3 job was 237 MiB. Cumulative compute across the session is
in `notes/a3/log.md`: 9.5 of 45 minutes. All jobs were CPU-only on mask 4,14 with single-thread BLAS.

## 9. Limits

- Synthetic only. Draws are fresh measurement realizations of the same 86 templates the references come from, so
  this is template recognition under distortion, not inference on unseen materials, solvers or devices.
- Side pooling and the reference construction assume particle–hole-mirrored spectra, as the simulator has; real
  devices would need side-specific references.
- Tuning is adaptive (8 looks, 60 cases), and the runner provides no paired interval. The paired evidence comes from
  training draws of the same generator. Dev, holdout and blind data were never seen by A3.
- No calibrated uncertainty is offered. Thresholds were chosen on theory and the fitting partition; sensitivity to
  each threshold was not swept, by budget and scope.
- Any hybrid with the baseline (e.g. switching by distortion signature) is out of scope and left to the lead.
