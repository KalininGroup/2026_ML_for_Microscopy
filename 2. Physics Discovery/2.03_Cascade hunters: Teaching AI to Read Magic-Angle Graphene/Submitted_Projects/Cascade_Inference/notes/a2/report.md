# Research Report — A2: Weighted Multi-Template Inference for Cascade Hunters

**Owner:** A2 researcher (`agent/a2`) | **Lead / Reviewer:** Nilesh Garg  
**Date:** 2026-12-17 | **Dataset:** `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc` (`theory` SHA-256 `a611ccb7ca0b0cb56b370b0acbe4cf49a992d55c40dee189aad5cbb87ab4865a`) | **Protocol:** `cascade-v1`  
**Base & Revisions:** Stated reviewed base `01f29085bd6303f2576d3a0df5baf0d7483baf83`; actual starting SHA `fa18a9f236b0fe132e334d579085e25d02b9063a` (intervening lead commit standardizing `GOAL.md` handoff, common to `main` and `agent/a2`); locked tuning revision `ae02e0cf915390ed398eed40c1a4f2312de8e6ab`.  
**Approved Goal Archive:** `notes/a2/GOAL.md` (exact copy of `./GOAL.md`, SHA-256 `a0b383614fe9957ba490ebeac647c4b3f73d55bf291f39dddffb503e28010ff6`, authorized 2026-12-17).

---

## Executive Summary

Holding the official `Baseline.scores(didv, gate)` spectral matcher strictly fixed and changing only how its 86 Pearson correlations become a parameter estimate yields four clear scientific findings across disjoint synthetic training (`0..479`, $n=480$), reserved training diagnostics (`480..719`, $n=240$), and the canonical 9-look tuning split (`tune`, $n=60$):

1. **H1 (Primary accuracy gain) is not convincingly supported as improved physical recovery, and remains statistically unconfirmed.** Although `a2/window5` achieved `+2.50 pp` on tuning (`S = 0.8500` vs `baseline/official = 0.8250`, corresponding to a single hard case, `14/20` vs `13/20`), on the larger reserved diagnostic partition (`n=240`) its paired gain was only `+1.87 pp` with a 95% stratified bootstrap CI crossing zero (`[-1.04, +5.00] pp`; triple-clustered CI `[-1.10, +5.32] pp`), and on the fit partition (`n=480`) `+0.10 pp`. Crucially, `window5` sacrificed exact recovery (`37/60` vs `45/60` on tuning; `144/240` vs `177/240` on reserved diagnostics) and worsened parameter MAE (`|Δθ|` and `|Δε|`). Mechanistic decomposition proves most of its small near-hit gain comes from **loss-aligned boundary-to-interior coverage hedging** on the irregular 86-template grid rather than superior physical identification.
2. **H2 (Mechanism) is strongly supported — both similarity gaps and decision loss independently govern performance, while literal proportional weighting fails severely.**
   - **Proportional weighting fails:** Raw $q_i \propto \max(r_i, 0)$ (`a2/proportional5`) collapses by **`-14.17 pp`** on tuning (`S = 0.6833`, `0/60` exact) and **`-18.96 pp [-25.42, -12.71]`** on reserved diagnostics (`0/240` exact), matching `a2/uniform5` identically in near-hit counts on every level. Because top-5 Pearson correlations cluster near `0.90–0.99`, raw proportionality acts almost uniformly.
   - **Similarity gaps carry strong signal:** Fitted exponential weighting (`a2/vote5`, $\hat{\beta}_{\text{lin}} = 55.7689$) rescues **`+14.17 pp`** on tuning (`S = 0.8250`) and **`+17.08 pp [+11.88, +22.50]`** on reserved diagnostics over `uniform5`. Similarly, under the joint utility rule, fitted exponential weights outperform equal top-5 weights (`uwindow5`) by **`+12.29 pp [+8.12, +16.88]`**.
   - **Decision loss matters independently:** At fixed exponential weights, discrete joint near-hit utility (`a2/window5`) beats conditional-mean voting (`a2/vote5`) by **`+2.50 pp`** on tuning and **`+3.75 pp [+1.25, +6.87]`** on reserved diagnostics, because voting averages across separated modes and off-grid coordinates (`233/240` off-grid, `7/240` exact; `1/60` exact on tuning).
3. **H3 (Uncertainty calibration) is supported on reserved diagnostics, with axis-distortion false consensus as the dominant failure mode.** Primary `window5` predicted near-hit confidence $c = \sum_i q_i^{(86)} H(a, z_i)$ beats the constant fit-set success frequency ($\bar{p}_{\text{fit}} = 435/480 = 0.90625$) in Brier score (`0.0747` vs `0.0968`, paired difference **`-0.0221 [-0.0412, -0.0043]`**), and empirical error drops monotonically across higher-confidence bins (`75.0% → 53.3% → 14.3% → 5.4%`, noting sparse bins below `0.4`). Full-86 action-centered RMS sigmas achieve `0.950` tuning and `0.925` reserved joint $2\sigma$ coverage without post-hoc inflation. However, **`10/186` (`5.4%`)** of high-confidence (`c ≥ 0.8`) predictions still miss — accounting for `38.5%` (`10/26`) of all `window5` misses — and **all 10/10 occur under axis-distortion profiles (`7` miscalibrated, `3` mixed; `0` noisy-tip, `0` warm-broad)**.
4. **Deterministic Finalist & Freeze Recommendation:** Under the predeclared deterministic selection rule on tuning (`S > baseline`, then pooled exact count, hard near count, earlier look), **`a2/window2`** is the unique selected finalist (`S = 0.8500`, `+2.50 pp`, **46/60 exact vs 45/60 baseline**, lower `|Δθ| = 0.00733°` vs `0.00800°`, equal `|Δε| = 0.0167`, `0.950` joint $2\sigma$ coverage). Mathematically, `window2` is the **only** $K > 1$ window rule that performs **zero** boundary-to-interior coverage hedges (`0/240` on reserved diagnostics), moving away from top-1 solely to bridge two non-adjacent top-2 matches separated by two grid steps. Because `a2/window2` differs from H1 (`a2/window5`), was selected adaptively from 8 A2 variants on 60 maps, and showed only `+0.62 pp [0.00, +1.88]` on 240 reserved maps (`+0.42 pp` on 480 fit maps), we recommend **`a2/window2` vs `baseline/official`** as a single, low-risk **exploratory finalist** for independent lead confirmation on a frozen 240-map holdout cohort — while candidly noting that any true near-hit accuracy gain is likely small (`< 1 pp`) and that multi-template inference's strongest verified contribution under fixed matching is **calibrated uncertainty quantification (H3)** rather than large accuracy gains.

---

## 1. Methods, Isolation, and Fitting Provenance

All variants preserve the pinned starter's `Baseline.scores(didv, gate)` bit-for-bit (`0/12`, `0/480`, and `0/240` parity mismatches against `Baseline.predict` across all training checks). Nominal axes ($\nu = V_g / 9.5$), $|V| \le 60\text{ mV}$ clipping, per-column mean normalization, `1.5 meV` Gaussian bias smoothing, starter index ordering (`ch.theory_index()`), and deterministic tie-breaking are completely unchanged. Nominal near-hit neighborhoods $H(a, z_i) = \mathbf{1}\{|a_\theta - \theta_i| \le 0.02^\circ, |a_\epsilon - \epsilon_i| \le 1, a_w = w_i\}$ are computed in exact physical lattice units (`100 * theta` integer centidegrees, preventing IEEE-754 boundary errors such as `1.06 - 1.04 = 0.020000000000000018 > 0.02` without ever exploiting the scorer's `0.021`/`1.0001` numerical slack).

Inverse temperatures were fitted exclusively on `training(0..479)` ($n = 480$, 160/level, 120/profile, all 86/86 generating triples represented; run `a64fb4df82064b1fb4b32b02b622c7fd`) by minimizing the strictly convex full 86-way generating-template negative log-likelihood over the predeclared bounded interval $\beta \in [0, 5000]$:

| Score Family & Prior | Fitted $\hat{\beta}$ | Status | Fit NLL (`0..479`) | Reserved NLL (`480..719`) | $|\nabla\mathcal{L}|$ | Approx. SE |
|---|---:|---|---:|---:|---:|---:|
| Linear $r_i$, uniform prior | `55.7688966522` | Interior | `1.1914` | `1.2059` | `1.04e-18` | `2.44` |
| Profiled $-\frac{1}{2}\log(1-\max(r_i,0)^2)$, uniform | `38.3278277764` | Interior | `0.9640` | `1.0421` | `6.07e-19` | `2.01` |
| Linear $r_i$, equal-ratio prior (train-only ctrl) | `55.8360735107` | Interior | `1.2004` | `1.2045` | `2.31e-19` | `2.46` |
| Uniform reference ($\beta = 0$) | `0.0` | Fixed | `4.4543` | `4.4543` | — | — |

The profiled Gaussian log-likelihood (Zucker 2003, with numerical protection $\delta = 10^{-12}$ near $r=1$) reduces out-of-sample 86-way NLL by **`0.164 nats`** (`1.0421` vs `1.2059`) and ratio NLL from `0.207` to `0.179` on reserved `480..719`, confirming that its steeper weighting near $r \to 1$ and gentler weighting at lower correlations better reflects correlation likelihood curvature (though correlated spectral pixels prevent interpreting raw pixel count as effective sample size; Czekala et al. 2015).

Per the predeclared uncertainty policy (`notes/a2/plan.md` §3.4), fit-set action-centered RMS sigmas $\sigma_x = \sqrt{\sum_{i=1}^{86} q_i^{(86)} (x_i - \hat{x})^2}$ were verified non-degenerate on all 6 fitted full-86 probabilistic variants (`window5`, `vote5`, `window2`, `window3`, `window86`, `profile5`), which therefore emit all three optional `*_sigma` fields consistently without inflation; heuristic top-5 rules (`uniform5`, `proportional5`) omit sigmas.

---

## 2. Evaluation of Hypotheses H1–H3

### 2.1 Oracle Headroom vs Realized Accuracy (H1)

On reserved training diagnostics (`training(480..719)`, $n=240$, 82/86 triples; run `ffc969f17432455ab24ece45750d55a1`; **Figure 1**), substantial oracle headroom exists within the top-5 matches:
- **Exact-template recall** rises from `73.8%` (`177/240`) at $K=1$ to `82.9%` ($K=2$), `86.3%` ($K=3$), `91.3%` (`219/240`, $K=5$), and `95.0%` ($K=10$).
- **Nominal near-hit recall** rises from `87.9%` (`211/240`, weighted $S = 0.8396$) at $K=1$ to `92.1%` ($K=2$), `94.6%` ($K=3$), `96.3%` (`231/240`, weighted oracle $S = 0.9437$, $K=5$), and `97.5%` ($K=10$).
- **Every single top-1 near-miss (`29/29`)** arises from axis-distortion profiles (`miscalibrated`: 16, `mixed`: 13; `noisy-tip`: 0, `warm-broad`: 0). At $K=5$, **`20/29` (`69.0%`)** of these misses contain a nominal near match (`2/2` easy, `6/6` medium, `12/21` hard; `11/16` miscalibrated, `9/13` mixed).

Yet holding the correlation scores fixed recovers only a small fraction of this `+10.4 pp` top-5 oracle headroom:

| Population & Variant | Weighted $S$ | $\Delta S$ vs Base (pp) | 95% Paired CI (pp) | Exact Count | Near Count | Pooled $|\Delta\theta|$ (deg) | Pooled $|\Delta\epsilon|$ | Joint $2\sigma$ Cov |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **Tuning (`tune`, $n=60$)** | | | *(aggregates only)* | | | | | |
| L1 `baseline/official` | `0.8250` | `0.00` | — | `45/60` | `53/60` | `0.00800` | `0.0167` | — |
| L2 `a2/window5` *(H1 primary)* | `0.8500` | `+2.50` | unavailable | `37/60` | `54/60` | `0.00933` | `0.1000` | `0.950` |
| L3 `a2/uniform5` | `0.6833` | `-14.17` | unavailable | `6/60` | `44/60` | `0.01623` | `0.3783` | — |
| L4 `a2/proportional5` | `0.6833` | `-14.17` | unavailable | `0/60` | `44/60` | `0.01613` | `0.3689` | — |
| L5 `a2/vote5` | `0.8250` | `+0.00` | unavailable | `1/60` | `53/60` | `0.00909` | `0.0926` | `0.917` |
| L6 `a2/window2` *(Finalist #1)* | **`0.8500`** | **`+2.50`** | unavailable | **`46/60`** | **`54/60`** | **`0.00733`** | **`0.0167`** | **`0.950`** |
| L7 `a2/window3` | `0.8500` | `+2.50` | unavailable | `45/60` | `54/60` | `0.00733` | `0.0167` | `0.950` |
| L8 `a2/window86` | `0.8500` | `+2.50` | unavailable | `22/60` | `54/60` | `0.01200` | `0.2333` | `0.983` |
| L9 `a2/profile5` | `0.8500` | `+2.50` | unavailable | `37/60` | `54/60` | `0.00933` | `0.1000` | `0.967` |
| **Reserved Diag (`480..719`, $n=240$)** | | | *(10k boot, seed 20261217)* | | | | | |
| `baseline` | `0.8396` | `0.00` | ref | `177/240` | `211/240` | `0.00800` | `0.1000` | — |
| `window5` *(H1 primary)* | `0.8583` | `+1.87` | `[-1.04, +5.00]` | `144/240` | `214/240` | `0.01067` | `0.1083` | `0.925` |
| `uniform5` | `0.6500` | `-18.96` | `[-25.42, -12.71]` | `20/240` | `164/240` | `0.01947` | `0.3763` | — |
| `proportional5` | `0.6500` | `-18.96` | `[-25.42, -12.71]` | `0/240` | `164/240` | `0.01936` | `0.3664` | — |
| `vote5` | `0.8208` | `-1.88` | `[-5.63, +1.87]` | `7/240` | `207/240` | `0.00993` | `0.1400` | `0.929` |
| `window2` | `0.8458` | `+0.62` | `[+0.00, +1.88]` | `172/240` | `212/240` | `0.00833` | `0.1042` | `0.925` |
| `window3` | `0.8500` | `+1.04` | `[-1.87, +3.96]` | `156/240` | `213/240` | `0.01000` | `0.1042` | `0.925` |
| `window86` | `0.8708` | `+3.12` | `[-0.00, +6.67]` | `81/240` | `216/240` | `0.01375` | `0.2083` | `0.958` |
| `profile5` | `0.8583` | `+1.87` | `[-1.04, +5.00]` | `144/240` | `214/240` | `0.01058` | `0.1042` | `0.925` |
| `uwindow5` *(train ctrl)* | `0.7354` | `-10.42` | `[-15.62, -5.42]` | `116/240` | `182/240` | `0.01733` | `0.1375` | — |
| `window5_eqratio` *(train ctrl)* | `0.8438` | `+0.42` | `[-2.08, +2.92]` | `143/240` | `212/240` | `0.01083` | `0.1125` | `0.925` |

*Conclusion on H1:* Directionally positive on tuning (`+2.50 pp`, 1 hard case) and reserved diagnostics (`+1.87 pp [-1.04, +5.00]`; cluster-triple CI `[-1.10, +5.32]`), but statistically inconclusive on $n=240$, negligible on fit (`+0.10 pp`, $n=480$), and accompanied by substantial declines in exact hits (`-8/60` tuning, `-33/240` reserved) and higher parameter MAEs. H1 is **not established** as better physical parameter recovery.

### 2.2 Mechanism Ablations, Proportional Weighting, and Grid Geometry (H2)

The ordered ablations and training-only controls cleanly separate three distinct mechanisms (**Figure 2** and **Figure 3C**):

1. **Why literal proportional weighting fails:** Across both tuning (`-14.17 pp`) and reserved diagnostics (`-18.96 pp [-25.42, -12.71]`), `proportional5` produces **identical near-hit rates** to `uniform5` (`diff = 0.00 pp [0.00, 0.00]` on `480..719`), while driving exact hits to **0%** (`0/60`, `0/240`, `240/240` off-grid). Because top-5 Pearson correlations on STM cascades are tightly compressed near `0.90–0.99`, dividing by $\sum \max(r_i, 0)$ yields weights near `[0.205, 0.202, 0.200, 0.197, 0.196]` — virtually indistinguishable from uniform `0.20`. Averaging across 5 nearly equally weighted templates drags predictions off-grid and between separated modes (`100%` of `480..719` maps have at least one non-adjacent pair among top-5, and `56.3%` span multiple $w_0/w_1$ ratios).
2. **Score gaps vs rank membership:** Replacing uniform weights with fitted exponential weights ($\hat{\beta}_{\text{lin}} = 55.77$) yields massive, decisive gains at fixed $K=5$ under **both** decision rules: `vote5 - uniform5 = +17.08 pp [+11.88, +22.50]` (`+14.17 pp` on tuning) and `window5 - uwindow5 = +12.29 pp [+8.12, +16.88]`. Median top-1-to-top-2 correlation gap is `3.8x` larger on top-1 exact hits (`0.0355` vs `0.0094`) and `4.7x` larger on top-1 near hits (`0.0291` vs `0.0062`).
3. **Decision loss and grid-geometry hedging (critical finding):**
   - At fixed fitted weights, `window5` beats `vote5` by `+3.75 pp [+1.25, +6.87]` on reserved diagnostics (`+2.50 pp` on tuning), while `vote5` never exceeds baseline (`0.00 pp` tuning, `-1.88 pp` reserved, `1/60` and `7/240` exact).
   - **Grid asymmetry drives coverage hedging:** On the 86-template IPT grid, $w_0/w_1 = 0.8$ has 42 points with $\Delta\epsilon = 1$ (neighborhood sizes `4` at corners, `6` on edges, `9` interior), whereas $w_0/w_1 = 0.7$ (20 points) and $0.9$ (24 points) have $\Delta\epsilon = 2$ (neighborhood sizes `2` at $\theta$-boundaries, `3` interior). Consequently, **38 of the 86 grid templates** (all boundary points of sizes `2`, `4`, `6`) have their nominal near-hit boxes **strictly contained** inside an interior neighbor's box (sizes `3` or `9`).
   - **Mathematical consequence for `window86`:** Under any strictly positive full 86-way posterior $q_i^{(86)} > 0$, every boundary template is **strictly dominated** by an interior neighbor under near-hit utility $U(a)$. Empirically on `480..719`, `window86` changes `145/240` actions — `101` via strictly coverage-preserving boundary hedges (`4` near wins, `0` losses, `77` exact hits sacrificed, yielding **`0/97` exact hits** across all boundary truths!) and `44` via truth-trading (`3` wins, `2` losses, `31` exact sacrificed). On tuning, `window86` sacrifices over half of exact hits (`22/60` vs `45/60`) and inflates `|Δε|` 14-fold (`0.233` vs `0.017`).
   - **Same mechanism in `window5`, amplified by unequal ratio prior:** On `480..719`, `window5` changes `56/240` actions: `27` coverage-preserving hedges (`2` near wins, `0` losses, `19` exact sacrificed) and `29` truth-trading shifts (`3` wins, `2` losses, `20` exact sacrificed) — so `2/3` of its net near-hit gain is pure coverage hedging. Equalizing ratio prior mass (`window5_eqratio`) shrinks `window5`'s reserved gain from `+1.87 pp` down to `+0.42 pp [-2.08, +2.92]` (`window5 - window5_eqratio = +1.46 pp [-0.62, +3.75]`), confirming that unequal template density (`42` in `0.8` vs `20`/`24`) contributes substantially to `window5`'s apparent lift.
   - **Why `window2` behaves qualitatively differently:** When $K = 2$, $q_1 \ge 0.5 \ge q_2$. Whenever top-2 is already a neighbor of top-1, $U(z_{(1)}) = 1.0$ achieves the global ceiling and top-1 uniquely wins the individual-mass tie-breaker. Thus **`window2` mathematically cannot perform boundary-to-interior coverage hedging (`0/240` coverage-preserving shifts)**. It moves away from top-1 *only* when top-1 and top-2 share $w_0/w_1$, are non-adjacent, and are separated by exactly 2 grid steps so a bridging midpoint covers both (`8/240` cases on reserved diagnostics: `1` near win, `0` losses, `1` exact gained, `6` exact sacrificed; on tuning: `+1` hard near hit, `+1` easy exact hit, lower `|Δθ|`).
   - **Likelihood sensitivity (`profile5` vs `window5`):** Despite `-0.164 nats` better 86-way NLL, `profile5` matches `window5` identically in weighted $S$ on both tuning (`0.8500`, `37/60` exact) and reserved diagnostics (`0.8583`, `diff = 0.00 pp [-1.87, +1.87]`, `144/240` exact), while delivering tighter median posterior widths and higher hard $2\sigma$ coverage (`1.00` vs `0.90` on tuning; `0.925` vs `0.875` on reserved).

### 2.3 Uncertainty Calibration and Shared Distortion Failures (H3)

On reserved diagnostics (`480..719`, $n=240$; **Figure 3A–B**):
- **Brier skill:** `window5` confidence $c$ achieves Brier `0.0747` vs `0.0968` for the constant fit-set reference ($\bar{p}_{\text{fit}} = 0.90625$), an improvement of **`-0.0221 [-0.0412, -0.0043]`** (strictly below zero). Finalist `window2` similarly beats both the primary reference (`0.0770` vs `0.1035`, `-0.0265 [-0.0481, -0.0065]`) and its own fit-set reference (`-0.0266 [-0.0483, -0.0064]`). `profile5` achieves Brier `0.0739` (`-0.0229 [-0.0516, +0.0058]`, wider CI due to higher variance in sparse low-confidence bins).
- **5-bin reliability (`window5`):**
  - `[0.0, 0.2)`: $n = 0$ (empty)
  - `[0.2, 0.4)`: $n = 4$ (sparse), mean $c = 0.304$, near `0.250`, error `0.750`
  - `[0.4, 0.6)`: $n = 15$, mean $c = 0.522$, near `0.467`, error `0.533`
  - `[0.6, 0.8)`: $n = 35$, mean $c = 0.736$, near `0.857`, error `0.143`
  - `[0.8, 1.0]`: $n = 186$, mean $c = 0.943$, near `0.946`, error `0.054`
- **Action-centered RMS sigmas vs posterior Std:** Because RMS is computed around the returned action $a$ ($\text{RMS}^2(a) = \text{Var}_q(z) + (\mu_q - a)^2$), it naturally widens when $a$ departs from the posterior mean (for `window5`, mean $\sigma_\theta = 0.0170^\circ$ vs mean posterior Std $0.0152^\circ$; mean $\sigma_\epsilon = 0.421$ vs Std $0.388$; mean $\pm 2\sigma$ full widths `0.0682°` and `1.684`). Empirical joint $2\sigma$ coverage for $(\theta, \epsilon)$ is **`0.925`** on reserved (`1.000` easy, `0.900` medium, `0.875` hard) and **`0.950`** on tuning (`1.00` easy, `0.95` medium, `0.90` hard) for `window2` and `window5` (no automatic 95% Gaussian interpretation is claimed, especially on discrete grids). `profile5` achieves narrower median sigmas (`0.0105°`, `0.104`) with higher hard coverage (`0.925` reserved, `1.00` tuning) because $-\frac{1}{2}\log(1-r^2)$ naturally broadens posteriors when correlations drop on hard distorted maps.
- **Categorical ratio confidence & ambiguity:** `window5` ratio accuracy is `225/240` (`93.8%`, mean predicted ratio probability `0.918`, ratio Brier `0.059`). Confusion flows asymmetrically into the denser `0.8` class (`4/63` of `0.7` and `5/71` of `0.9` misclassified as `0.8`, vs `0` misclassified as `0.9` from `0.7` or `0.8`). At fixed ratio, top-1 errors are dominated by $\theta$ (`mean |Δθ| = 0.0275°`, `mean |Δε| = 0.208`, error correlation `0.00`, mean within-ratio posterior correlation `+0.044`). Mean retained top-5 mass is `92.7%` (linear) and `89.3%` (profiled).
- **Shared distortion false consensus (caveat on H3):** Even in the highest confidence bin `[0.8, 1.0]`, `10/186` (`5.4%`) of `window5` predictions miss (`7/37` in `miscalibrated`, `3/37` in `mixed`, **`0/57` in `noisy-tip`**, **`0/55` in `warm-broad`**). Systematic gate lever-arm/offset/nonlinearity distortions shift spectral features coherently onto an adjacent wrong template, creating tight false consensus that score-only post-processing cannot detect without modeling the axis distortions themselves (Hermans et al. 2022).

---

## 3. Limitations, Generalization Boundaries, and Exposure Disclosure

- **Fixed-matcher ceiling:** Because all A2 rules consume only the 86 nominal-axis Pearson correlations, systematic axis distortions (`miscalibrated`, `mixed`) cannot be inverted; only calibration-aware alignment/warping or likelihood modeling over axis nuisance parameters can close the remaining gap.
- **Simulator & grid scope:** All results apply to `cascade-v1` synthetic realizations drawn from the **same known 86-template IPT grid** (`82/86` distinct triples in `480..719`, median multiplicity `3`, max `8`). Triple-clustered bootstrap (`[-1.10, +5.32] pp`) closely matches case-level bootstrap (`[-1.04, +5.00] pp`), showing uncertainty is governed by realization variance rather than triple clustering alone — yet these draws do **not** test unseen continuous $(\theta, \epsilon, w_0/w_1)$ values, CT-QMC physics discrepancies, or real experimental STM spectra.
- **Multiple comparisons & small tuning sample:** All `9/9` predeclared tuning looks were executed (no extra probes, no rerolls, no tuning-label inspection). On `n=60` tuning maps, one hard case moves $S$ by `2.50 pp`, and `a2/window2` was selected from 8 A2 variants via the exact-hit tie-breaker. Sixteen paired diagnostic contrasts were computed on `480..719` (disclosed without multiplicity-adjusted rejection claims).
- **Prior exposures & failed runs:** No dev, holdout, blind, real, QMC, or sibling-agent files were accessed. One early CLI import-path failure (`ad384320c8b345fe85137de27a125f2a`, before any computation) is preserved in `notes/a2/ledger.md`.

---

## 4. Reproducibility, Artifacts, and 240-Map Timing Estimate

- **Runnable entry point:** `approaches/a2/method.py` (`build(config, seed, files)`), helper `approaches/a2/inference.py`, unit tests `approaches/a2/test_a2.py` (10/10 passing + 5/5 shared `tests/test_protocol.py` passing).
- **Dependencies:** Pinned offline `.venv` only (`uv.lock` SHA-256 `49076b577022edcd26ab0c19927475c5fa533cfce9039e9b3201ef892fd1b7c9`; Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, `cascade-hunters` commit `8939a6f1ddae4e637b2b1c8d1a9452294f72674d`). No new packages installed.
- **Locked configs (`configs/a2/*.json`):** Self-contained (`"files": {}`, `"seed": 31`) embedding the exact fitted $\hat{\beta}$ scalars from `fit.py`; verified at Git SHA `ae02e0cf915390ed398eed40c1a4f2312de8e6ab`.
- **Exact regeneration commands** (from clean repo root after `source env.sh`):
  1. Preflight & tests: `.venv/bin/python -m evaluation.check theory && .venv/bin/python -m unittest discover -s tests -v && .venv/bin/python -m unittest discover -s approaches/a2 -v`
  2. Parity & fitting (`0..479`): `.venv/bin/python approaches/a2/fit.py --mode parity && .venv/bin/python approaches/a2/fit.py --mode fit` (regenerates `artifacts/a2/fit_summary.json`, SHA-256 `8e1d96943a4261a87341c8f497fa8fa52be89f3cd4a4fccb634f90e78e62d2a7`, and exact committed `beta_lin` / `beta_prof`)
  3. Reserved diagnostics (`480..719`): `.venv/bin/python approaches/a2/diagnostics.py --fit-summary artifacts/a2/fit_summary.json` (regenerates `artifacts/a2/diag_480_719_summary.json`, SHA-256 `51336c0764284bc24de2993d3b83550b2b14b27b32abf8ac138e35c29a22998d`)
  4. Canonical tuning (9 looks): `.venv/bin/python -m evaluation.run tune <spec>` in order `baseline/official`, `a2/window5`, `a2/uniform5`, `a2/proportional5`, `a2/vote5`, `a2/window2`, `a2/window3`, `a2/window86`, `a2/profile5`
  5. Curated tables & figures: `.venv/bin/python approaches/a2/export_curated.py && .venv/bin/python approaches/a2/make_figures.py`
- **240-map holdout timing estimate (derived from permitted runs only):**
  - `Baseline()` initialization: `3.60–3.87 s` (from `fit.py` runs `e50e0604`, `a64fb4df`).
  - Per-map in-process scoring: `5.83–6.36 ms/map`; canonical Landlock isolated worker for 60 maps took `6.95 s` (`baseline/official`) to `7.66 s` (`a2/window2`), implying `~3.8 s` startup/init + `~65 ms/map` serialization, scoring, and inference.
  - **Projected 240-map prediction-only time for `a2/window2`:** `~20 s` (conservative bound `15–35 s`, `< 2%` of the 30-minute timeout); full two-candidate (`baseline/official` + `a2/window2`) holdout run including 240-map synthesis (`~8.5 s`) is projected at **`~50–65 s`** with peak memory `< 450 MiB`.
- **Cumulative session compute:** `< 5 minutes` total (well inside the 45-minute budget).

---

## 5. Freeze Recommendation and Remaining Lead Actions

### Recommended Candidate
- **Finalist:** **`a2/window2`** (`configs/a2/window2.json`, tested at locked revision `ae02e0cf915390ed398eed40c1a4f2312de8e6ab`, tuning run `20261217T084538Z-0a78983506c24d929b1657690801809b`) paired with `baseline/official`.
- **Distinction from H1:** Explicitly label `a2/window2` vs `baseline/official` as an **exploratory finalist distinct from H1 (`a2/window5`)**. Do **not** conflate `window2` confirmation with H1 confirmation. If the lead wishes to test both H1 (`a2/window5`) and the deterministic finalist (`a2/window2`) in the same freeze, include explicit multiplicity control in `evaluation/freezes/<round>.json`; otherwise confirm the single contrast `a2/window2` vs `baseline/official`.
- **Confirmation criterion:** Call improvement supported **only** if the paired within-level stratified bootstrap 95% CI on the single frozen 240-map holdout cohort lies strictly above `0.0 pp` under the lead's frozen multiplicity policy, while simultaneously monitoring exact recovery and parameter MAE (to ensure any gain is not bought via exact-hit degradation). Based on our 720 training realizations (`+0.62 pp [0.00, +1.88]` on `480..719`; `+0.42 pp` on `0..479`), expect a small or null near-hit difference on holdout, with `a2/window2`'s clearest practical advantage being calibrated multi-template RMS uncertainty (`cover2s = 0.925–0.950`) at negligible risk to baseline accuracy.

### What Remains for the Lead
1. Audit diffs on `agent/a2` against `fa18a9f2` (and `01f29085`), verifying owned-path compliance, `notes/a2/GOAL.md` identity, fitting provenance (`approaches/a2/fit.py`), and untouched shared harness/evaluator code.
2. Integrate reviewed A2 paths (`approaches/a2/`, `configs/a2/`, `notes/a2/`, `results/curated/a2/`, `figures/curated/a2/`) into `main`, optionally regenerate `fit_summary.json` to verify bit-identical $\hat{\beta}$ values, and replay `tune` for `a2/window2` to confirm determinism.
3. Run `.venv/bin/python -m evaluation.run dev a2/window2` **once** as an external diagnostic (no reranking or tuning to `dev`).
4. Commit `evaluation/freezes/<round>.json` on clean `main` specifying `"candidates": ["baseline/official", "a2/window2"]` (or multi-agent joint freeze with explicit multiplicity policy) and the predeclared decision threshold.
5. Execute `.venv/bin/python -m evaluation.run holdout <round>` once at the frozen SHA and perform paired bootstrap confirmation on the 240-map cohort.
