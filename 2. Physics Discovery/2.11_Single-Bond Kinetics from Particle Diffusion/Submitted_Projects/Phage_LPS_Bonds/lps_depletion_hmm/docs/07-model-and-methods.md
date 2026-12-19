# Model and methods specification

The technical reference for everything the plan ([`04-technical-plan.md`](04-technical-plan.md))
asks to build. A session that implements a work package reads the matching section here first.
[`03-background.md`](03-background.md) explains the biology and the general idea; this file fixes
the equations, the algorithms, the module interfaces and the checks.

Every statement carries one of three labels:

- **[M] measured** — came out of code run in this repository; the probe is named.
- **[H] hypothesis** — our reading of the README or an inference that still has to be tested;
  the test is named.
- **[D] design** — a decision about how we build it; change it only with a reason written here.

Probes (planning session, 15 December 2026; scripts in `scripts/probes/`, outputs in
`results/tables/probes/`, regenerate with `scripts/py scripts/probes/<name>.py`):

| Probe | Script | What it measures |
|---|---|---|
| P1 | `p1_truth_kinetics_emission.py` | rates, c(t), gaps, displacement statistics on `examples_bonds`, using the true k |
| P2 | `p2_proto_hmm.py` | a prototype HMM fitted by plain EM on the six example movies |
| P3 | `p3_fixed_point_at_truth.py` | one E-step at the true parameters of `examples_kinetics`; ladder steepness scan |
| P4 | `p4_ladder_and_scale.py` | ladder D_anchor/(k + δ), bond accuracy with truth-derived parameters, per-particle D scale |
| P5 | `p5_movie_summaries.py` | model-free summaries of the 75 `data/` movies (noise, gaps, landings, censoring) |

All probe numbers are **in-sample** (the six example movies) and come from **prototype** code.
They size the problem; they are not results to report.

## 1. The generative model as we understand it (model M1)

The data behave like the output of a simulator of the README model (per-particle ±20 % rates,
exact `t_s = frame·dt_s`, no left censoring, clean tables). M1 is our reconstruction of it.

| # | Component | Statement | Label and evidence |
|---|---|---|---|
| 1 | Bond chain | k ∈ {0…N}; up-rate kon·u·(N − k)·c(t); down-rate (koff·v + kdig·w)·k; k = 0 absorbing (track ends) | README. [M] P1: with the true k, the down-rate per bond is flat in k and in time (8PXAOX: 0.0131–0.0141 1/s for k = 2…6) |
| 2 | Particle spread of rates | each particle has multipliers u, v, w around 1 ("about ±20 %") | README. [M] P1: the up-rate per free site rises with k (8PXAOX: 0.0157 at k = 1 → 0.0189 at k = 5), the signature of particle-to-particle spread. [M] WP2 (true path, counting-process likelihood, `bondkin.spread`): sd of the binding multiplier τ_on = 0.182 ± 0.009, of the loss multiplier τ_loss = 0.145 ± 0.009 (pooled over the bond examples, gamma prior; uniform worse by 10 and 4 log units); a simulation with τ = 0.2 recovers 0.18–0.19, so both are slightly low. τ_loss per movie 0.146, 0.206, 0.117 (8PXAOX, BWPU3Z, 9HV39E). u and v are uncorrelated with the mobility scale s; u–v uncorrelated except in 9HV39E (ρ = 0.20, p = 8e-5). [H] With independent multipliers v (koff) and w (kdig) of equal sd τ, the loss multiplier has sd τ·√((1 − f)² + f²), f = kdig/kloss: largest at f = 0 or 1. BWPU3Z (C12, the condition whose kinetics example has kdig = 0) has the largest τ_loss: a possible weak signal of f, to test on the twin (WP4, WP5) |
| 3 | Mobility ladder | **D(k) = D_anchor / (k + δ)**; δ ≈ 0.25 in the probes, 0.226 pooled in WP2, fitted per movie since v2 (median 0.24); i.e. D(1) ≈ 0.8·D_anchor and D(1)/D(k) ≈ 1 + 0.8 (k − 1) | [M] P1: 1/D(k) is linear in k in all three bond examples (largest residual 0.4–1.5 %): D(1)/D(k) = 1, 1.80–1.83, 2.56–2.67, 3.37–3.51, 4.15–4.31, 4.95–5.25; weighted fits give δ = 0.27, 0.24, 0.20 and D(1) = 0.79, 0.81, 0.84 of the fitted D_anchor. [M] P3: first-step D over **true** D_anchor = 0.79, 0.76, 0.87 in the three kinetics examples (mean 0.81). [M] P4: with D_anchor fixed at truth the likelihood peaks at δ = 0.15–0.25 (grid 0, 0.15, 0.25, 0.35) and the D update factor is 1.000–1.004 at δ = 0.25. **[M] WP2** (`scripts/fit_emission.py`, marginal likelihood over the particle scale, true k, 200-resample track bootstrap, seed 2611): k + δ fits as well as one free level per k (ΔlogL 0.3–1.9 for 4 more parameters) and beats D₁·k^−α by 16–24 (in 100 % of resamples), D₁/k by 190–317 and D₁/(1 + γ ln k) by 1,720–1,800. **δ depends on the phage**: 9NA 0.262 ± 0.009 (8PXAOX 0.259 ± 0.011, BWPU3Z 0.268 ± 0.015), P22 0.184 ± 0.010 (9HV39E); per-particle δ against one shared δ: ΔlogL = 17.4 (p = 4·10⁻⁹); per-movie against per-particle: 0.11 (p = 0.63). Gate G1: **δ per particle type**. So D(1) = 0.792·D_anchor (9NA) and 0.844·D_anchor (P22). Independent check on `examples_kinetics` (true D_anchor, no k): the first-step D predicted from the true rates and the type's δ (`generator.expected_first_step_d`) matches the measured one (z = 1.1, −0.4, 1.3); the δ implied there is 0.22 (0.18–0.26) and 0.30 (0.22–0.39) for 9NA, 0.125 (0.08–0.17) for P22. Hence D_anchor is the constant of the ladder. Physical reading: friction ξ(k) = ξ_anchor·(k + δ), δ = the capsid's own drag in units of one anchor's drag, smaller for P22. N = 18 untested (WP3 item 7). **[M] WP3, unsupervised (HMM with δ free per movie, 40 data + 6 example movies, `scripts/check_delta.py` → `results/tables/delta_free.csv`): the phage separation is not confirmed.** Inverse-variance means per condition: 9NA C01 (N = 18) 0.18, C04 0.17, C09 0.27, C12 0.26; P22 C02 0.24, C03 (N = 18) 0.27, C06 0.27, C14 0.22. The spread between movies of one condition (sd 0.06–0.25; C01 from 0.05 to 0.69) is 4–10 times the per-movie Laplace se (0.013–0.038). On the bond examples the free δ is close to the truth-based one (8PXAOX 0.289 vs 0.259, BWPU3Z 0.233 vs 0.268, 9HV39E 0.194 vs 0.184), and on the kinetics examples it improves D_anchor (log10 errors 0.014, 0.020, 0.004 with δ by type → 0.003, 0.006, 0.004). It correlates with the spread of the fitted particle scales (Spearman −0.38, p = 0.009), so it is partly confounded with τ_D. Moving from δ by type to the free δ changes D_anchor by up to 0.089 log10 (90 % of movies ≤ 0.062). Open [H]: δ varies by movie, or the free δ absorbs a misfit (scale spread, drift, depletion). To decide on the twin (WP4): spread and bias of the free δ when the truth has one δ. v1 keeps δ by type **[M] WP4 (twin, 30 movies with one true δ each): the free δ is unbiased (mean error −0.001) with sd 0.020 per movie** (its Laplace se is 1.23× too small), against a median sd of 0.118 between real movies of one condition. The between-movie variation of the free δ is therefore real: either δ differs by movie or a non-M1 effect enters it the same way. The twin of SAUJ7P with the type δ (0.262) under-predicts its one-step D by 5.5 % (z = 16); its free δ is 0.215. **Gate G1 outcome: δ per movie** (free in the fit), which also removes the need to know the phage of a test movie. [M] Final fits (`data/processed/predictions/v5/params.csv`, the 150 scored movies at their adopted N): median δ 0.24, 5–95 % 0.11–0.60 (the 75 data/ movies: 0.26, 0.09–0.57). |
| 4 | Particle spread of D | each particle has its own mobility scale s (D_i(k) = s_i·D(k)); sd(s) ≈ 0.13 | [M] P4: per-track scale from the true k has sd 0.131–0.138 after removing sampling noise; the scale of one track correlates 0.72–0.87 between its k = 2, 3, 4 segments. Not mentioned in the README. [M] WP2: τ_D = 0.133 ± 0.003 (0.132–0.134 per movie); lognormal and gamma priors equal within 1.6 log units, uniform worse by 41–63 per movie, no scale worse by 2,420–3,130; the per-track MLE of s is independent of track length and of the track's mean k (Spearman |ρ| ≤ 0.03) and correlates weakly with the landing time in two movies (ρ = 0.14–0.15, p ≈ 0.003; see item 13) |
| 5 | Within-frame mixing | positions are sampled from a continuous path; a step during which k changes has a variance between the two levels | [M] P1: steps 1→2 have variance 0.736 µm² per axis, between 0.909 (k = 1) and 0.506 (k = 2); no extra jump at bond changes |
| 6 | Displacements | Gaussian at fixed k and fixed particle; pooled kurtosis 3.03–3.10 (explained by item 4) | [M] P1 |
| 7 | Positional noise | white, per axis variance σ²; small: condition means between about 0 and 0.001 µm² in standard conditions (per-movie standard error 0.0003–0.0008 at dt = 1 s), 0.0016–0.0058 µm² per movie in C05 (`noise = high`, mean 0.0033); differs between movies of a condition | [M] P5, lag-1 covariance of displacements (C10, best resolved: 0.0002–0.00065 ± 0.00003–0.00005 µm² per movie). No sign of a slow wobble at dt = 1 s [M] P1. [M] WP2, by bond level (true k, pairs of one-frame steps at constant k, pooled over the bond examples): 0.0066 ± 0.0027 µm² at k = 1, 0.0001–0.001 (se 0.0003–0.001) at k = 2…6, no linear trend in k in any movie. More anti-correlation with a single bond (a tethered wobble?) is suggested at 2.4σ only [H]; to test at dt = 0.2 s (C10) |
| 8 | Gaps | each frame of a living track is missing independently with a per-movie probability p_gap between 0.0005 and 0.049; independent of k | [M] P1 (P(missing | k) flat in k), P5 (range over 75 movies). Steps across gaps have the variance expected for Δt = Δframe·dt [M] P1 |
| 9 | Landing | particles land during the whole movie, uniformly over the 100 µm field, at k = 1, at a rate ∝ rel_particle_conc · rel_lps_conc · c(t) | README. [M] P5: n_tracks/label_fraction ≈ 1000–1400 per movie at reference settings, ≈ 6× that in C02, C08, C13, ≈ 1/6 in C03, C07, C14, ≈ 1× in C15 (6 × 0.167). Proportionality to c(t): [H], tested by the two-clock check (§ 6) [M] WP4: in both C12 movies with known tracks (BWPU3Z, FZKVZK, the latter with true kdig = 0) the landings fall by 30 % over the hour (first 20 min 196, last 20 min 136; z = −3.3), while 8PXAOX, SAUJ7P (C09), 9HV39E, X6BIQ3 (C06) show none (|z| < 0.9). With kdig = 0 this cannot be LPS cleavage: the landing rate has another time dependence (depletion of free phages in solution as bound particles accumulate — C12 particles stay longest — is one [H]). Consequence for § 6.2: the landing clock is not a pure cleavage clock; WP5 must model or drop it. [M] WP5: the landing clock agrees with the binding clock in 19 of 20 strong-depletion movies but gives c(T) = 0.60 [0.37, 0.92] for FZKVZK (kdig = 0): reported, not used for kdig (§ 6.6) |
| 10 | LPS depletion | c(t) = 1 − (LPS digested so far by all particles, labelled or not) / L0; L0 = L_ref · rel_lps_conc | README + [H]. [M] P1: with the true k, kon·c falls from 0.0183 to 0.0154 1/s over the hour in 8PXAOX (C09) and stays flat in BWPU3Z (C12, the condition whose kinetics example has kdig = 0) and in 9HV39E (C06). [M] P5: landings in the last third over the first third are 0.68–0.73 in C01, C02, C08, C13 and 0.87–1.12 elsewhere (condition means). [M] WP5 (converged binding clock with rate spread and drift, all 156 movies, § 6.6, § 7.1): c(T) per condition (median) 0.47 (C08, 6× LPS), 0.57 (C13) and 0.67 (C02, 6× particles), 0.70 (C01, N = 18), 0.77 (C04), 0.85–0.94 at the other reference settings, 0.94–0.97 in C03, C07, C15, **1.00 in C12 and C14**; over the 81 movies with known conditions 1 − c(T) = (−0.018 ± 0.007) + kloss·A(T)/(3.0·10⁵ · rel_lps_conc / f̄): depletion grows with the bond load. L_ref = 1.72·10⁵ bonds (95 % 1.02–2.29·10⁵, `config/constants.toml [lps]`) |
| 11 | Selection | tracks with fewer than 5 observed positions are removed; a random fraction `label_fraction` of the particles is kept | [M] `02-dataset.md`. The position count is ≈ 3.3–3.9·10⁵ in every dt = 1 s movie with label_fraction < 1, which suggests label_fraction was set to cap the file size [H] [M] WP4: BWPU3Z has fewer short tracks than its twin (10 % quantile of duration 212 s against 102 ± 22 s): fewer early detachments than M1 predicts at its fitted rates. Open; candidates: a stronger first bond, rate multipliers correlated with early rebinding. |
| 12 | Movie-to-movie spread | movies of one condition share neither D_anchor nor the rates exactly | [M] P1 vs `kinetics.csv`: loss rate 0.0140 (8PXAOX) vs 0.0205 (SAUJ7P) in C09, 0.0027 vs 0.0038 in C12, 0.0107 vs 0.0106 in C06; D of the first step ranges 0.28–0.66 µm²/s over `data/` |

| 13 | Mobility drift | the mobility of a movie drifts slowly during the hour | [M] WP2: at fixed k, D·(1 + β (t − T/2)) with β = 0.076, 0.008, 0.036 per hour (ΔlogL 25.3, 0.6, 4.8) in 8PXAOX, BWPU3Z, 9HV39E. In 8PXAOX the same particles speed up (within-track trend +7.3 ± 1.4 %/h); elsewhere mostly later landers are faster at a fixed time (7–12 % per hour of landing, 1–2σ each). δ unchanged by the drift (≤ 0.003); D_anchor at t = 0 would be 0.4–3.8 % below the mid-movie value. Largest in the movie with the clearest LPS depletion (item 10): a link to digestion is a hypothesis [H] (twin, WP5). Not in the WP3 engine (G8). **[M] WP5: in the depletion clock it is required** — an 8 %/h drift reads as c(T) ≈ 0.84 on a twin without depletion; with D(t) = D·(1 + β (t − T/2)/T) re-fitted at every c_end the twins are recovered and 8PXAOX moves from c(T) = 0.69 to 0.83 (β̂ = 0.12/h; converged clock 0.81, β̂ = 0.095); β̂ over the 156 real movies is −0.14…+0.33 over the movie, median +0.025, largest in C08 and C01 (§ 6.6) |

What M1 does **not** yet contain, on purpose: motion blur, drift in the bond decoder (it is in
the depletion clock, WP5), spatially non-uniform LPS,
LPS held by bonds counted against c (an effect of ≤ 2–3 % at the L0 suggested by P4, see § 6.5).
Each is a named check in § 15.

## 2. Notation

Scored per movie: `kon`, `koff`, `kdig` (1/s), `D_anchor` (µm²/s); per position: k.
Our derived quantities: kloss = koff + kdig; f = kdig / kloss ∈ [0, 1]; κ = kdig / L0 (1 per
bond·s); A(t) = ∫₀ᵗ B_all(s) ds (bond·s), B_all = bonds held by all particles on the surface.

| Symbol | Level | Meaning | How it is obtained |
|---|---|---|---|
| δ | movie (since v2, gate G1; particle type in v1) | ladder offset, D(k) = D_anchor/(k + δ). With the true k of the bond examples (WP2): 9NA 0.262, P22 0.184, pooled 0.226 | free parameter of the per-movie fit (`fit_movie(..., free_delta=True)`, bounds −0.5…3, no prior; § 1 item 3). The WP2 values are the starting point of that fit, the v1 constants and the twins' truth |
| τ_D | global | sd of the particle mobility scale s (lognormal): 0.133 | `examples_bonds` (WP2) |
| τ_on, τ_loss | global | sd of the particle rate multipliers (gamma): 0.18, 0.145 | `examples_bonds` (WP2), twin check |
| L_ref | global | LPS inventory of the field at rel_lps_conc = 1 | calibration + population bound (§ 7) |
| D_anchor, kon, kloss, κ | movie | fitted by maximum likelihood (§ 5, § 6) | every movie |
| σ², p_gap | movie | nuisance, fitted from lag-1 covariance and missing-frame counts | every movie |
| N | movie | 6 or 18; known in `data/`, inferred in `test/` (§ 8) | |
| s_i, u_i, v_i | particle | mobility and rate multipliers | marginalised on grids (§ 4) |

Units are fixed: µm, s, µm²/s, 1/s. Δt of a step is `(frame₂ − frame₁)·dt_s` of that movie.

## 3. Exact building blocks

### 3.1 Generator with killing [D]

States 1…N (index a = k − 1). For up-rate α = kon·u·c and loss rate b = kloss·v:

    Q[k, k+1] = α (N − k)        Q[k, k−1] = b k  (k ≥ 2)        Q[k, k] = −(α (N − k) + b k)

The k = 1 → 0 transition is **killing**: its rate b stays on the diagonal and has no target, so
rows of P(Δt) = exp(Q Δt) sum to less than 1 and P[a, b] is the probability of going from a to
b **without detaching**. This is the right object because both ends of a step are observed.
Use the full matrix exponential (multi-step jumps are real: P1 finds ±2 changes in 0.5–2 % of the
changing steps at dt = 1 s). For N = 18 keep the full 18 × 18 matrix but band-limit the forward
recursion to |a − b| ≤ 4 after checking the neglected mass is < 1e-6.

### 3.2 Bridge expectations by block exponentials (Van Loan) [D]

For any N × N matrix R,

    exp( [[Q, R], [0, Q]] Δt ) = [[P, G_R], [0, P]],     G_R = ∫₀^Δt exp(Q s) R exp(Q (Δt − s)) ds

so that, given the end states a and b of a step,

| Quantity given (a, b) | R | Value |
|---|---|---|
| mean diffusivity over the step, D̄_ab | diag(D(1…N)) | G_R[a, b] / (P[a, b] Δt) |
| expected time spent with j bonds | e_j e_jᵀ | G_R[a, b] / P[a, b] |
| expected number of up-steps | upper off-diagonal of Q | G_R[a, b] / P[a, b] |
| expected number of down-steps (excluding detachment) | lower off-diagonal of Q | G_R[a, b] / P[a, b] |

One 2N × 2N exponential per (rate set, Δt) gives each. These are the **exact** sufficient
statistics of the continuous-time chain observed at discrete times; first-order counting
(`ups = b − a`) misses up-down pairs inside a frame (≈ 2–3 % of events at dt = 1 s, far more at
5 s). Test: compare with a numerical quadrature of the integral and with simulated bridges.

### 3.3 Pair-emission likelihood [D]

Emissions sit on **steps**, not positions. For a step with squared displacement
r² = Δx² + Δy² over Δt, a particle with mobility scale s:

    p(r | a, b) = exp(−r² / (2 v_ab)) / (2π v_ab),        v_ab = 2 s D̄_ab Δt + 2 σ²

D̄_ab is the bridge mean of § 3.2 (item 5 of M1). This moment-matched Gaussian is exact when
a = b and no excursion happened, and a good approximation when one transition falls in the step.

Refinement for dt = 5 s (several transitions per step; **[D] build only if the twin shows a
loss**, WP7): a two-component variance mixture per (a, b) matching the first two moments of
∫D dt, the second moment from the three-block exponential
`[[Q, R, 0], [0, Q, R], [0, 0, Q]]` (its top-right block is ∫∫_{s<t} e^{Qs} R e^{Q(t−s)} R e^{Q(Δt−t)},
half of the second moment of ∫D dt restricted to the end states).

Noise makes successive displacements anti-correlated (covariance −σ²). We ignore the
correlation and keep the variance term [D]; σ² is 0.1–3 % of the step variance except at
dt = 0.2 s with many bonds and in C05. Check on the twin (§ 15); the exact alternative is a
switching Kalman filter and is out of scope unless the check fails.

### 3.4 Start of a track [D]

A track starts at a landing (no track starts at frame 0). The particle landed with k = 1 at a
time uniform in the frame interval before its first observed position, or earlier if the first
frames were missed:

    π0 ∝ Σ_{g=0..3} p_gap^g (1 − p_gap) · mean_{u ∈ (0,1)} [ e₁ᵀ exp(Q (u + g) dt) ]

P1: 95.3 %, 99.5 % and 97.4 % of the tracks of the three bond examples start at k = 1, the
rest at k = 2. [M] P4: the g = 0 term of this formula at each movie's truth-derived rates gives
95.9 %, 98.2 % and 97.5 %.

### 3.5 End of a track [D]

- Last position at the last frame of the movie: **censored**, backward message β = 1.
- Last position earlier: the particle detached, or it is still there and every later frame was
  missed. With R = frames remaining after the last position,

      β(a) = Σ_{g=0..min(R−1, 3)} p_gap^g [ P(g·dt) · (1 − P(dt) 1) ]_a  +  p_gap^R [ P(R·dt) 1 ]_a

  The first term is detachment during the interval after g missed frames; the second matters
  only for tracks that stop within a few frames of the end. The detachment is a down-step from
  k = 1 and enters the loss-rate statistics.

### 3.6 Gaps and the 5-position rule [D]

Gaps are missing at random (M1 item 8): a gap is a longer step, nothing else.

The 5-position rule removes particles that detach early. Their weight in the loss rate is small
at dt ≤ 1 s ([M] P1: the visible tracks hold 23–520 detachments against 4,461–14,957 down-steps
per movie, so even a sizeable share of missed early detachments moves kloss by a few per cent
at most) but not necessarily at dt = 5 s or in C15 (median track 54–75 s [M] inventory). Treatment: the twin applies the same
rule, so the simulation-based bias correction of § 9.3 absorbs it; an explicit truncated
likelihood (divide each track's likelihood by P(≥ 5 positions | θ)) is the fallback if the twin
shows a bias above 5 % that the correction does not remove.

## 4. Particle heterogeneity [D]

Each track carries hidden multipliers (s for mobility; u, v for the up and loss rates).

- **Mobility scale s** matters for the bonds: a particle 13 % faster than average at k = 3 sits
  between the k = 2 and k = 3 levels of the average ladder. Marginalise s on a grid (default 11
  points, 0.65…1.45) under the prior fitted in WP2: run the forward pass per grid point, weight
  by prior × track likelihood, and mix the per-position posteriors
  γ(k) = Σ_s p(s | track) γ_s(k). Do **not** pick the maximum-likelihood s without a prior: P2
  shows it overfits (sd of the chosen s 0.18–0.23 against a true 0.13).
- **Rate multipliers** matter for the movie's rates: the pooled estimate is weighted by exposure,
  and long-lived particles are those with a high kon and a low kloss, so the pooled kloss is
  below and the pooled kon above the movie value. First choice: leave the HMM homogeneous and
  remove the bias with the twin (§ 9.3). Second choice, if the twin shows the correction is
  unstable: a 3 × 3 grid over (u, v), marginalised like s.

During fitting, each track uses its current posterior-mean ŝ (one forward pass per likelihood
evaluation); the full grid is used in the final decoding pass and whenever ŝ is refreshed.

**[M] WP3: the plug-in ŝ biases the rates; marginalise instead.** On simulated movies (tests'
simulator, 4 seeds, N = 6, kon 0.015, kloss 0.012, τ_D 0.13, σ² 5·10⁻⁴ µm², p_gap 0.02) the
θ-step with each track's plug-in x̂ = log ŝ gave kon +9.8 %, kloss +5.9 %, D_anchor +1.5 % (mean
over seeds; every seed positive). With the scales fixed at the truth the bias vanishes (−0.4 %,
−0.3 %, +0.3 %): a mis-set scale makes the steps of a track too large or too small for its
levels, and the chain absorbs the mismatch with extra transitions. Marginalising x in the
θ-step by adaptive Gauss–Hermite around x̂ (3 nodes, the Laplace sd from the x-step) brings it
to +2.5 %, +1.4 %, +0.4 % (seed-to-seed sd ≈ 5 %). This is what `bondkin.fit` does. Decoding
averages the posterior over 5 nodes per track; against the plug-in it changes the share exact
by −0.0004 to +0.003 on the bond examples.

## 5. Per-movie fit [D]

Movie parameters θ = (kon, kloss, D_anchor, κ); nuisance σ², p_gap from their direct
estimators (lag-1 covariance, missing-frame share); τ_D global; δ by particle type in v1 and a
fourth free parameter per movie since v2 (gate G1, § 1 item 3); N fixed per run.

    log L(θ) = Σ_tracks log [ π0ᵀ · Π_steps ( P(Δt; c(t)) ∘ E(r²) ) · β ]        (forward algorithm)

with c(t) = 1 − κ A(t) (§ 6) evaluated at the start of each step and quantised to 32 levels so
that transition and bridge tables are cached per (c level, Δframe).

**Optimiser.** Plain EM is too slow: after 12 iterations from kon = kloss = 0.01 the prototype
is still at kon ≈ 0.010 for a movie whose truth-based value is 0.017 [M] P2, although the
likelihood at the truth is higher by 110–600 log units than at half the rates [M] P3.
Therefore:

1. Initialise: D_anchor = (mean first-step D) / 0.81 (the mean ratio of P3; first steps are
   mostly k = 1 but a few per cent start at or reach k = 2); kloss and kon from a windowed-D
   quantised path; κ = 0.
2. Maximise log L over (log kon, log kloss, log D_anchor) with L-BFGS-B and finite-difference
   gradients (4–7 forward passes per gradient). EM steps with the exact statistics of § 3.2 may
   be used as a preconditioner or with SQUAREM acceleration; the convergence test is always on
   log L (change < 0.05) and on the parameters (relative change < 0.2 %).
3. Refresh A(t) and ŝ from the posterior, then profile κ (§ 6.3). Two or three outer rounds.
4. Uncertainty: observed information from finite differences of log L (Laplace), checked
   against the spread over twin replicas.

**As built (WP3, `bondkin.fit`).** The objective is the (h-)likelihood over θ = (log kon,
log kloss, log D_anchor) and each track's x = log s with the lognormal prior of WP2, maximised by
blocks: (a) x-step, Newton per track from three forward passes at x, x ± 0.04; (b) ridge step:
L depends on D_anchor and s only through their product, so log D_anchor + c, x − c changes only
the prior; c maximises the marginal likelihood of the shift (7 Gauss–Hermite nodes per track;
against the joint-mode shift mean(x̂) + v/2 it moves D_anchor by ≈ 0.1 %); (c) θ-step,
L-BFGS-B on the 3-node marginal likelihood with central differences. Rounds stop when θ moves
< 0.2 %, the ridge shift < 0.002 and the objective < 0.05 (3–4 rounds on the examples). D_anchor is initialised
with `generator.expected_first_step_d` at the baseline's rates, not with the constant 0.81.
Errors: finite-difference Hessian at fixed x, plus v/T for log D_anchor. [M] On the
`examples_kinetics` truth these errors are too small: D_anchor is off by 3–5σ (below); the
systematic part (δ, drift, rate spread, depletion) is not in them. Use the twin's spread.

[M] WP3 on the examples (fits unsupervised; δ and τ_D were fitted in WP2 on the bond examples):

| movie | kon | kloss = koff + kdig | D_anchor (log10 error) |
|---|---|---|---|
| SAUJ7P (C09) | −7.7 % | −10.3 % | +0.014 |
| FZKVZK (C12) | −1.3 % | +0.1 % | +0.020 |
| X6BIQ3 (C06) | −3.9 % | −5.8 % | −0.004 |

Bond examples, share exact (organisers' score.py, see `results/tables/scores_log.md`): 8PXAOX
0.507, BWPU3Z 0.590, 9HV39E 0.580. The prototype of probe P4 with truth-derived parameters gave
0.49, 0.57, 0.56. The fitted rates of BWPU3Z are 7 % (kon) and 5 % (kloss) above direct event
counting on its true path, and the two true-path estimators (counting, flux balance) differ by
12–14 % from each other there; which one is biased is a question for the twin (WP4).

**[M] WP4 recovery on the twin** (30 twins of the six examples, 5 seeds each, WP2 spreads τ_on
0.18 and τ_loss 0.145, no depletion; `results/tables/twin_examples_summary.md`): log-bias kon
−0.023 (sd 0.028), kloss −0.049 (sd 0.044; per movie +0.013 to −0.095), D_anchor −0.006 (sd
0.009). The kloss bias is the exposure weighting of § 4 (long-lived particles have low loss
multipliers). The twin predicts the real errors of the kinetics examples: kloss twin −9.5 %,
−1.4 %, −7.8 % against real −10.3 %, +0.1 %, −5.8 % (SAUJ7P, FZKVZK, X6BIQ3); kon twin −3.6 %,
−0.7 %, −3.1 % against −7.7 %, −1.3 %, −3.9 %. So the bias correction of § 9.3 is justified and
calibrated. Laplace 90 % intervals cover 77 % (kon), 33 % (kloss), 73 % (D_anchor) of the
twins: use the twin's spread and correct the bias before quoting intervals.

**Acceptance of the fitter** (WP3): on twin movies generated at the three example parameter
sets, medians over ≥ 5 seeds recover kon, kloss and D_anchor within 5 % before bias correction
and within 3 % after it; on `examples_kinetics` the truth lies within the stated uncertainty.

## 6. LPS depletion and the split of the loss rate

### 6.1 Closure [H → tested here]

    c(t) = 1 − κ A(t),     A(t) = ∫₀ᵗ B_all(s) ds,     B_all(t) = B_obs(t) / (label_fraction · (1 − p_gap))

B_obs(t) is the sum over visible tracks of the posterior mean bond count at frame t (positions
inside gaps are filled by the posterior, or by the factor 1 − p_gap as written). A(t) barely
depends on κ, so one or two refreshes suffice. Sizes [M] P1: A(3600 s) = 3.2·10⁶, 1.2·10⁷ and
2.5·10⁶ bond·s in the three bond examples.

### 6.2 Two independent clocks [D]

- **Binding clock.** The up-rate per free site is kon·c(t). This is inside the movie likelihood
  of § 5 through P(Δt; c).
- **Landing clock.** Landing times T_i are a Poisson process with rate ∝ c(t):
  ℓ_land(κ) = Σ_i log c(T_i; κ) − n log ∫₀ᵀ c(t; κ) dt, with T_i the time of the first position
  minus dt/2 and the last five frames excluded.

They share κ and use different information (transitions within tracks; arrival times of
tracks). **Model check:** in movies with strong depletion (C02, C13, C08 and their test
counterparts) the two estimates of κ must agree within their errors. If they do not, the
landing law of M1 item 9 is wrong and the landing clock is dropped (decision gate G4 of the plan).

### 6.3 Profile likelihood of κ [D]

For κ on a grid (0 and ~40 log-spaced values up to the κ at which c reaches 0.05 at the end):
re-maximise over (kon, kloss, D_anchor), store ℓ_bind(κ) and ℓ_land(κ). The movie's evidence is
ℓ_m(κ) = ℓ_bind(κ) + ℓ_land(κ) − max. Store the whole curve; everything downstream (the zero
call, kdig, its interval) uses the curve, never a point estimate alone.

### 6.4 What to expect [M, order of magnitude]

A crude version of this fit (P4: twelve time bins, ten EM iterations) gives c(3600 s) = 0.93 for
SAUJ7P (true kdig 0.0112, implying L_ref ≈ 2.4·10⁵ from that one movie), 0.92 for FZKVZK (true
kdig **0**) and 1.05 for X6BIQ3 (true kdig 0.0077). So **the prototype's error on c(T) (≈ ±0.07)
is as large as the depletion itself at reference concentrations.** The proper estimator has one
parameter instead of twelve bins and converged rates, but the conclusion stands as a planning
fact: at reference settings the split is marginal for one movie; at 6× particles it is strong;
at 1/6 particles it is invisible. The plan therefore pools evidence (§ 7) and decides under
uncertainty (§ 9).

### 6.5 Variant tested and rejected (WP5) [M]

LPS held by bonds may also be unavailable: c(t) = 1 − κ A(t) − B_all(t)/L0. At L_ref ≈ 2·10⁵
this is ≤ 3 % (B_all reaches 5.5·10³ bonds in BWPU3Z, [M] P1). Tested on the 12 movies of C12
and C08 (`run_profiles.py --held-lref 1.68e5 --out-version v2d_held`, L0 =
L_ref·rel_lps_conc; B_all/L0 reaches 1.5–3.5 % in C12 and 1.8–4.0 % in C08): with no extra
parameter, the variant lowers the maximum log-likelihood in 10 of the 12 movies (summed −2.7 in
C12, −4.3 in C08; profiles `v2d_held` against `v2d`) and moves c(T) by at most 0.03, except in
FZKVZK, the kdig = 0 control, which it pushes from 1.00 to 0.93 (towards false depletion).
**Rejected.** The test ran on the clock before the convergence fix of § 6.6 (one
x/θ alternation per grid value); both variants were run identically, and with differences of
this size it was not repeated.

### 6.6 As built and measured (WP5) [M]

`bondkin.depletion` (tests: `tests/test_depletion.py`), `scripts/run_profiles.py`,
`scripts/landing_profiles.py`, `scripts/kdig_from_profiles.py`; twin validation
`scripts/run_depletion_twin.py` → `results/tables/depletion_twin_prod_rows.csv` (24 twins:
C09_ref = SAUJ7P truth, C09_null, C12_null = FZKVZK truth, C13_strong / C13_null = v2 fit of
8UY7RY with kdig = kloss/2 / 0, C08_strong = v2 fit of BA4UGK, 6× LPS; L_ref = 2.5·10⁵; seeds
20261216–19).

- **Engine.** The HMM tables carry a level axis (`generator.build_leveled_tables`,
  `hmm.StepLevels`): every step uses the table of its time bin (24 bins of 150 s), the start
  vector the bin of the landing, the end vector the bin after the last position. One level
  reproduces WP3 exactly; leveled tracks match path enumeration to 1e-10.
- **A(t)** from the posterior mean k (gaps filled linearly, divided by label_fraction) is 1–2.5 %
  below A from the true k on the twins (no correction applied; it cancels in L_ref).
- **The per-particle rate spread must be in the likelihood.** With the true k of a C13 twin
  (c(T) = 0.74), the up-rate per free site falls over the hour to 0.905 of its start instead of
  0.764, because the particles left on the surface late are the sticky ones (high binding, low
  loss multiplier); without spread it follows c(t) (0.778 vs 0.776). An HMM clock without the
  spread found c(T) = 0.95 on that twin (truth 9.8 log units below its maximum). Integrating
  each track's binding multiplier u (3 Gauss–Hermite nodes, lognormal, τ_on = 0.18) gave 0.91;
  twins without loss spread were recovered (0.72, 0.71 vs 0.75); integrating the loss
  multiplier as well (3 × 3 nodes, τ_loss = 0.145) is the production setting. Holding the
  per-track mobility scales at their κ = 0 values was ruled out as the cause (0.912 → 0.904),
  but they are re-estimated at every grid value anyway (plug-in x̂, one Newton–θ alternation).
- **First calibration on 24 twins (one x/θ alternation per grid value; superseded below).**
  Mean c(T) estimate vs truth: C08_strong
  0.619 vs 0.617 (sd 0.006; 52–69 log units against c(T) = 1), C09_ref 0.935 vs 0.939 (sd 0.020;
  0.7–3.0 log units), C13_strong 0.810 vs 0.742 (sd 0.062; biased towards less depletion),
  nulls 0.965–0.976 (C09, C12, C13; small bias towards depletion). The profile is
  over-confident: −2·mean ℓ(truth) = 1.27 (ideal 1) and the nominal 95 % interval misses 3 of 24;
  divided by **τ = 1.5** it misses 1 of 24 and no null twin exceeds 1.92 log units against
  c(T) = 1 (2 of 12 at τ = 1). That clock used ℓ_bind / 1.5 (τ = 2 with the drift term).
- **Convergence defect, found and fixed.** The per-track scales x and the rates θ were
  alternated once per grid value. Iterating the alternation to convergence (WP5, found while
  testing § 6.5) raises ℓ at c(T) = 1 much more than at the maximum. On the stored profiles
  (`v2c` against `v2d`, first scans): ℓ at c(T) = 1 rose by a median 1.7 log units over the 146
  N = 6 movies (10–90 %: 0.2–40; median 0.8 and at most 6.2 in the 89 whose converged profile
  does not exclude c(T) = 1; up to 160 in strongly depleted movies, where c(T) = 1 is excluded
  either way) and by a median 10.5 (up to 44, XT07RS) over the 10 N = 18 movies, while the
  maximum rose by a median 0.5 and 1.6: the one-alternation clock had a **false preference for
  depletion** (median drop at c(T) = 1 overstated by 1.2 log units), which the tempering
  τ = 1.5–2 had been absorbing. Every grid value now iterates the alternation until ℓ changes by less than 0.1
  (at most 8 alternations at the first value, 6 at the others; `refit_first`, `refit_max`,
  `alt_tol`).
- **Converged calibration (24 twins, drift term on, seeds 20261216–18;
  `results/tables/depletion_twin_conv_rows.csv`).** −2·mean ℓ(truth) = **0.95** (ideal 1), the
  nominal 95 % interval misses 1 of 24 and no null twin has more than 1.92 log units against
  c(T) = 1 (0 of 12): **τ = 1, no tempering.** Mean c(T) estimate vs truth (3 seeds each):
  C08_strong 0.610 vs 0.618 (sd 0.038; 18–31 log units against c(T) = 1), C09_ref 0.907 vs
  0.939 (sd 0.069), C09_ref with drift 8 %/h 0.903, C13_strong 0.803 vs 0.743 (sd 0.088; still
  biased towards less depletion, inside the intervals), nulls (C09, C09 with drift, C12, C13)
  0.958–0.988. β̂ = 0.034–0.101 for a simulated drift of 0.08 (mean 0.067), −0.016…+0.010 on
  twins without drift. All twins are N = 6: for N = 18 the optimiser is noisier (ℓ moves by
  0.3–3 log units between alternations, so the cap of 6 is reached), and the calibration of
  N = 18 profiles is **not checked**.
- **Rates come out unbiased at the profile maximum**: log10 bias of kon −0.012…+0.029 and of
  kloss −0.010…+0.022 over the eight converged settings (first calibration: −0.03…+0.02 and
  −0.011…+0.029), against −0.10…0.00 and −0.048…+0.028 for the κ = 0 fit without multipliers
  (WP3/v2). The depletion profile is therefore also the better
  estimator of kon and kloss.
- **Examples (real, binding clock, converged, drift term).** SAUJ7P (true kdig 0.0112):
  c(T) = 0.94 [0.83, 1.00], 0.48 log units against no depletion; FZKVZK (kdig 0): 1.00
  [0.81, 1.00]; X6BIQ3 (kdig 0.0077): 0.97 [0.84, 1.00]. Re-fitted rates at the maximum: kon
  0.0162 / 0.0065 / 0.0081 (true 0.0169 / 0.0065 / 0.0082), kloss 0.0199 / 0.0039 / 0.0105
  (true 0.0205 / 0.0038 / 0.0106). The two movies with kdig > 0 are weakly depleted: neither
  excludes c(T) = 1.
- **Mobility drift confounds the clock; it is fitted with the rates.** A drift of the mobility
  during the movie (07 § 1 item 13) makes late particles move faster at fixed k, which an HMM
  without drift reads as fewer bonds, i.e. as depletion. Twins with a simulated drift of 8 %/h
  (`run_depletion_twin.py --only C09_ref_drift C09_null_drift`): without a drift term c(T) =
  0.82, 0.85 for a truth of 0.94, and 0.95, 0.84 (5.6 log units against c(T) = 1) for a truth
  of 1; with the term D(t) = D·(1 + β (t − T/2)/T) re-fitted with kon and kloss at every
  c_end (`--drift`), 0.926, 0.925 and 0.959, 0.923; β̂ = 0.084, 0.054, 0.032, 0.068 for 0.08,
  and −0.03…+0.005 on twins without drift. κ and β are separable but not fully (one null twin
  keeps 4.7 log units). On real data: 8PXAOX moves from c(T) = 0.69 [0.63, 0.76] to 0.83
  [0.72, 0.94] with β̂ = 0.12 (log-likelihood gain 5.6), matching the decline of the up-rate
  measured with its true k (0.84, probe P1) and its drift at fixed true k (WP2); SAUJ7P 0.92 →
  0.94 (β̂ 0.025), FZKVZK and X6BIQ3 unchanged (β̂ ≈ 0). Over the 8 drift-enabled twins,
  −2·mean ℓ(truth) = 2.4 with the unconverged clock (τ = 2 then); converged, τ = 1 (above).
  Converged, 8PXAOX gives 0.81 [0.71, 0.92] with β̂ = 0.095. Over all 156 movies β̂ ranges
  −0.14…+0.33 (median +0.025), largest in C08 and C01 (median 0.16, 0.15).
- **Landing clock.** Unbiased on the twins, but on real data it fails the control: FZKVZK
  (kdig = 0) gives c(T) = 0.60 [0.37, 0.92] from its landings, while its binding clock gives
  1.00. Real landings have a time dependence that M1 lacks (07 § 1 item 9). It is reported, not
  used for kdig (gate G4 below).
- **Gate G4 (two clocks).** On the 20 `data/` movies of the strong-depletion classes (C02, C08,
  C13, C15) the 95 % intervals of the two clocks overlap in 19 (O4Z2ZH, C08, does not: binding
  0.41 [0.35, 0.48], landing 0.92 [0.54, 1.00]; converged profiles, τ = 1), so G4 passes
  where depletion is strong. But the landing clock fails the kdig = 0 control (FZKVZK 0.60
  [0.37, 0.92]) and is noisy at reference settings: it is shown in the figure and the tables,
  **not used for kdig**. Figure: `scripts/plot_depletion.py --profiles v2c --temper 1.0` →
  `results/figures/wp5_depletion_clocks.png` (one movie per class: C09, C06, C12, C13, C08, C01,
  C07, C15; untempered 95 % bands).
- **Production profiles.** `run_profiles.py --fit-version v2 --out-version v2c --drift`
  (converged clock; the earlier one-alternation run `v2d` is superseded): all 156 movies, 24 time
  bins of 150 s (the plan's 32 were not needed: the bias found on the twins came from the rate
  spread and the drift, not the binning), 3 × 3 multiplier nodes (5 × 5 gave the same c(T) on
  four C13 twins: 0.894, 0.750, 0.819, 0.778). Against `v2d`, the converged profiles exclude
  c(T) = 1 in 63 of 156 movies instead of 93 (median change of c(T) −0.004, range −0.11…+0.07).
  A movie is claimed by a `.claim` file while it runs, so several runs can share one output
  folder (two pools crossing in the queue had computed nine movies twice; the copies were
  stopped and no output was affected).
- **Cost.** 178 CPU-h for the 156 movies (median 47 min per movie, 2.8 × the one-alternation
  clock; N = 18 movies 5.7–8.6 h; dt = 0.2 s movies thinned to one position per second for this
  clock, `prep.thin_steps`); ≈ 8.8 h wall on 24 workers. The scan over c(T) = 1, 0.95, … stops
  6 log units below the maximum.
- **Local optima.** Two profiles (UA9KNA and KC844L, both test) were not unimodal: the scan,
  warm-started down from c(T) = 1, jumped to a better optimum at c(T) = 0.65 (5 alternations,
  +3.2 and +3.8 log units; the drift β̂ jumped with it), leaving every value above it too low and
  a false maximum at 0.65. Rescanned up from the maximum, warm-started from its rates and drift
  (`run_profiles.py --rescan-from-peak`; the better of the two optimisations is kept at every
  c(T), the first scan as `<movie>_scan1.csv`): 7 of each profile's values improved (by up to
  2.7 and 6.1 log units at c(T) = 1); UA9KNA goes from 0.64 [0.57, 0.68] to **0.95 [0.67,
  1.00]** (no clear depletion), KC844L from 0.64 [0.61, 0.68] to **0.79 [0.68, 0.93]**. A cold
  start at 0.65 does not reach the better optimum. The other 154 profiles are unimodal; whether they sit in the best
  optimum everywhere is not checked beyond the twins, whose coverage includes this failure
  mode at the rate it occurs there.

## 7. From κ to kdig: the LPS inventory and the hierarchy [D]

kdig = κ · L_ref · rel_lps_conc. L_ref is one global number, not identifiable from tracks.

1. **Calibration.** SAUJ7P and X6BIQ3 have known kdig > 0: L_ref maximises
   ℓ_SAUJ7P(kdig_S / L_ref) + ℓ_X6BIQ3(kdig_X / L_ref). FZKVZK (kdig = 0) is the control:
   its ℓ(κ) must peak at 0.
2. **Population bound.** koff ≥ 0 means κ_m · L_ref · rel_lps_conc ≤ kloss_m for every movie.
   Movies with strong depletion bound L_ref from above, without any truth. Combined over all
   150 movies this is the second, independent constraint on L_ref.
3. **Hierarchy over movies.** Movie m belongs to a condition class g (known in `data/`,
   inferred with probabilities in `test/`, § 8).

       z_g ∈ {0, 1}                 does the class cleave at all?   prior P(z_g = 1) = π
       f_m = 0                      if z_g = 0
       logit f_m ~ Normal(μ_g, τ_f²)  if z_g = 1
       log L_ref ~ Normal(calibration, its error)

   Evidence: the stored curves ℓ_m(κ) with κ = f_m · kloss_m / (L_ref · rel_lps_conc). All
   integrals are one- or two-dimensional and done on grids (empirical Bayes for π, μ_g, τ_f; no
   MCMC). Before adopting "the zero is a property of the class", check it on C12: do all five
   `data/` movies plus the two examples prefer κ = 0? If classes turn out mixed, move the spike
   to the movie level.
4. **Output per movie:** posterior draws of (kon, kloss, f, D_anchor), including the L_ref
   uncertainty, handed to the decision layer (§ 9).

Rule 7 of CLAUDE.md holds: the class is a prior, the answer is per movie, and a movie with a
sharp ℓ_m(κ) is not moved by its class.

### 7.1 As built and measured (WP5) [M]

`scripts/kdig_from_profiles.py --profiles v2c --base v2 --out v3 --temper 1.0
--write-constants` → `results/tables/lref_calibration.md`, `results/tables/kdig_v3.csv`,
`config/constants.toml [lps]`. Profiles are the converged binding clock only (§ 6.6), untempered.
(The first version of this section, on the unconverged `v2d` profiles with τ = 2, gave
L_ref = 1.68·10⁵ and a passing G5 after tempering the bound; superseded.)

- **Calibration** (SAUJ7P and X6BIQ3, in-sample by construction): L_ref = 3.3·10⁵ bonds, 95 %
  1.2·10⁵ – unbounded above (two weakly depleted movies: c(T) = 0.94 and 0.97 with intervals
  reaching 1). Control FZKVZK: its profile peaks at c(T) = 1 (drop 0.00).
- **Depletion law across conditions.** Over the 81 movies with known conditions, the weighted
  regression 1 − c(T) = floor + slope · kloss·A(T)/rel_lps_conc gives slope 3.35·10⁻⁶ ±
  0.08·10⁻⁶, i.e. L_ref/mean f = 3.0·10⁵, and floor −0.018 ± 0.007: the decline of c grows with
  the bond load as cleavage predicts, with no decline unrelated to it (the small negative floor
  says the relation is not exactly linear across conditions). The scatter around the law is
  χ²/dof = 7.6 times the profiles' own intervals. With the clock now calibrated on twins
  (τ = 1), most of that scatter is expected physics rather than over-confident profiles: the
  slope of each movie is f/L_ref, and f = kdig/kloss differs between movies and conditions.
  With a mean f of 0.5–0.6 the law gives L_ref ≈ 1.5–1.8·10⁵.
- **Population bound.** koff ≥ 0 in each of the 75 `data/` movies, each a soft penalty from its
  profile, divided by the χ²/dof above as before: L_ref ≤ **2.1·10⁵** (95 %). The movies that
  set it are C04 (H96AER, P1RW7A: c(T) ≈ 0.76–0.77 with kloss ≈ 0.0026 1/s allow at most 1.3
  and 1.8·10⁵), M5LGSS (C06, 1.8·10⁵), KNR7QH (C02, 2.1·10⁵) and OJQYV0 (C08, 2.1·10⁵): strongly
  depleted movies, not the low-load ones of the first version (whose false depletion came from
  the convergence defect). Untempered the bound is tighter; tempering is the conservative side.
- **Gate G5** (bound's upper 95 % ≥ calibration estimate / 1.5): **narrow fail**, ratio 0.64
  against 0.67. The calibration is weak (its own 95 % interval, 1.2·10⁵ – unbounded, contains
  the whole bound-allowed range 1.2–2.1·10⁵), so the two are not in conflict; the
  pre-registered criterion compares the bound with the calibration's point estimate. The
  plan's action on a G5 failure (wide prior, let the decision hedge) is what the joint does:
  every answer is integrated over the L_ref posterior.
- **L_ref used** (calibration × tempered bound): **1.72·10⁵ bonds, 95 % 1.02·10⁵ – 2.29·10⁵**,
  consistent with the depletion law at mean f ≈ 0.55; every per-movie answer is integrated over
  it (61 values).
- **Decision per movie** (interim, until the hierarchy of § 7 item 3, WP7): prior point mass
  π0 = 0.25 at f = 0 and uniform on (0, 1]; (koff, kdig) minimise the expected score loss
  (§ 9.2); kon and kloss are posterior means over the re-fitted profile values (kon is the
  rate at c = 1). Median f* by condition (data/): C02 0.64, C06 0.62, C09 0.60, C01 0.55, C05
  0.55, C13 0.55, C04 0.55, C08 0.50, C03 0.41, C07 0.37, C14 0.33, C15 0.32, C10 0.30, C11
  0.30, **C12 0.12** (the class whose example has kdig = 0; its median P(f = 0) = 0.38, the
  highest). Test movies: f* 0–0.89, median 0.41. Weakly depleted movies are prior-dominated,
  which is what WP7 must fix: on the three kinetics examples v3 scores kdig 0.569 and koff 0.238
  (mean |log10| error) against 0.524 and 0.181 for v2's fixed f = 0.5, which happens to sit near
  their true f (0.55, 0.73, 0); FZKVZK (kdig = 0) gets kdig 0.00076, 0.88 log10 above the
  score's floor of 10⁻⁴.
- **Where kdig is measured.** 63 of the 156 profiles exclude c(T) = 1 at 95 % (28 of the 75
  test movies; 16 test movies have c(T) < 0.7). In those, kdig comes from the movie's own
  depletion and the L_ref uncertainty (−0.23/+0.12 log10 at 95 %) dominates its error; in the others
  the prior on f decides.
- **rel_lps_conc of test movies** (provisional, WP6 replaces it): kon0 = kon at c = 1 > 0.05 →
  6; kon0 < 0.0045 with kloss > 0.008 and more than 600 labelled-corrected landings → 1/6;
  otherwise 1. Right for 81 of 81 movies with known conditions; 5 test movies at 6×, 5 at 1/6,
  65 at 1, as expected from 5 movies per condition. The v2 kon (a time average at c = 1) is
  pulled down in strongly depleted movies and missed one of the five (TH628Y: 0.028 vs kon0
  0.101).

### 7.2 As built and measured (WP7) [M]

`bondkin.hierarchy`, `bondkin.decide`, `scripts/run_hierarchy.py --profiles v2c v4p18 --base v4dec
--out v5 --twins` → `results/tables/hierarchy_v5.md`, `results/tables/kinetics_v5.csv`.

- **Per-movie likelihood of f**: M_m(f) = Σ_L w(L) exp ℓ_m(1 − f·kloss_m·A_m/(L·rel_m)), the
  WP5 L_ref posterior (61 values) integrated movie by movie (conservative: L_ref is shared).
  A test movie has one M per class (rel_lps_conc follows the class). A profile at another N than
  the base fit is not used (flat M).
- **Prior**: per class z_g ∈ {0, 1} (P(z_g = 1) = π); if z_g = 1, f = 0 with probability ε and
  otherwise logit f ~ N(μ_g, τ²); μ_g ~ N(μ0, s_μ²). Logit-normal as cell masses on f = 0.005,
  …, 1. Empirical Bayes on grids over (π, μ0, s_μ, τ, ε), μ_g and z_g integrated; test movies
  enter with their WP6 class probabilities as weights. A movie's prior is the **cavity**: its
  classes' posteriors without its own profile (otherwise it would count twice); a test movie's
  class responsibilities are then updated by its own M.
- **Fit** (data/ + test/, 150 movies; final v5, `hierarchy_v5.md` of 17 Dec 10:23 UTC): π = 0.9,
  μ0 = 0.00 (f = 0.50), s_μ = 0.25, τ = 0.35, ε = 0.03. Class centres of the cleaving classes
  f = 0.45 (C10, C01) to 0.59 (C02). P(z_g = 0): C12 0.998 (log Bayes factor +8.6), C07 0.39,
  C15 0.15, C14 0.12, C03 0.006, others < 10⁻³. The narrow τ and s_μ say that in this dataset the
  share of cleavage is about one half in every cleaving condition, with movie-to-movie spread.
  The first v5 (17 Dec 00:57 UTC, before the WP8 corrections and the N = 18 test profiles) had
  μ0 = 0.10 (f = 0.52), centres 0.47–0.60, C12 0.999 (+9.1) and C07 0.41: the global centre
  stepped one grid point, which is the size of the softness described next.
  **How firm this is** (audit check with a scratch script on these functions, 17 Dec, on the
  first v5 fit; not a pipeline output, and not repeated on the final fit): the marginal
  likelihood changes by less than 1 unit for τ in 0.2–0.5, s_μ
  in 0.15–0.5 and ε in 0.01–0.05 (ε = 0: −1.2), so the hyperparameters are soft. C12's zero:
  fitted on data/ alone the log Bayes factor is +2.7 (P(z = 0) = 0.13 under that fit's
  π = 0.99); the rest of the +9.1 of that fit (+8.6 in the final one) comes from the five test
  movies the class model assigns to
  C12 (P ≥ 0.86 each). FZKVZK (truth kdig = 0) and BWPU3Z are outside the fit and agree.
- **Decisions** (§ 9): (koff, kdig) by `decide_pair` on the posterior of f; kon and kloss the
  posterior medians of log10 of the profile's re-fitted values over (L_ref, f). 13 exact kdig = 0.
- **G7** (§ 9.3): corrections only where |bias| > 2 se with one sign across twins. Corrections
  applied in WP7 (the negative of the measured bias, log10): C08 kon −0.029, kloss −0.022; C09
  kloss +0.007. § 12.1 and `hierarchy_v5.md` list the biases themselves, with the opposite
  sign (C09 kloss −0.007). Not corrected in WP7: the other classes, and D_anchor (bias
  −0.003 ± 0.001, one template of six positive). WP8 added the per-class corrections of the
  hard settings (§ 12.1).
- **Intervals (90 %)**: kon, kloss and D_anchor from
  posterior quantiles (D_anchor: the fit's Laplace se) widened in quadrature by the twins' sd
  (0.023, 0.012 and 0.0055 log10). kdig = f·kloss and koff = (1 − f)·kloss from the joint
  posterior of (f, kloss) (kloss over (L_ref, f) from the profile, or normal in log with the
  fit's se where there is no profile), non-zero bounds widened by the twins' kloss sd; a bound
  at exactly 0 stays 0. A movie answered kdig = 0 therefore has the koff interval of its kloss.
- **Checks**: synthetic recovery (`tests/test_hierarchy.py`: zero class found, ε = 0 recovered,
  f error 0.038 against 0.140 with a flat prior); depletion twins answered with the real-data
  hyperparameters (final v5): class-consistent twins kdig error 0.037, koff 0.037, 15/15
  covered; counterfactual nulls in cleaving classes 1.32, 7/9 covered (C09, weak profiles: 1.97
  on average, worse than the WP5 interim prior's 1.14; C13, strong load: 0, the profile finds
  the zero).
  Kinetics examples (left out of the
  fit): kon 0.005, koff 0.110, kdig 0.077 (FZKVZK answered 0 exactly), D_anchor 0.004; truth
  inside the 90 % interval: kdig 2/3, koff 2/3. The miss is X6BIQ3 (C06): true f = 0.73,
  answered 0.50, a 2.7 τ outlier of the fitted prior (logit distance to the C06 centre): with
  three movies no more than a warning
  that τ = 0.35 may be too narrow and the kdig/koff intervals too tight. (First v5: twins
  0.029, 0.031, 1.33 and 1.99; examples koff 0.100, kdig 0.067; X6BIQ3 answered 0.52.)
- **Risk stated**: a movie with kdig = 0 inside a class whose other movies cleave, with a
  profile too weak to show it, is answered ≈ 0.5·kloss (cost ≈ 2 log10). The data give no sign
  of such movies (ε = 0.03), but they cannot exclude them.

## 8. Test movies: N and condition class [D]

- **N.** Fit both N = 6 and N = 18 (same number of parameters) and compare the maximised
  log-likelihoods; an N = 18 movie forced to N = 6 cannot explain mobilities below D(6).
  Model-free cross-check from P5: the 2nd percentile of the 20-step windowed D over the
  first-step D is 0.10–0.13 in C01/C03 and 0.15–0.28 in the N = 6 conditions. Sanity: dt = 1 s
  only, and about 10 of the 75 test movies if the test set mirrors `data/`.
  Report the decision margin per movie.
- **Class.** Features available without truth: dt, N, label_fraction, n_tracks/label_fraction
  (∝ rel_particle_conc · rel_lps_conc), σ², share of censored tracks, fitted kon/kloss/κ.
  Train on the 75 `data/` movies (labels known), predict class probabilities for `test/`, then
  refine with a balanced assignment (five per class) as a soft constraint. Only two things are
  taken from the class: rel_lps_conc for L0 (classes C08 and C15 differ from the rest by 6× and
  1/6×) and the hierarchical prior of § 7. C04, C09 and C12 share all known settings and need
  not be told apart for L0; the prior uses the mixture.
- The scorer accepts an optional `n_binders` column scored as an exact match. [H] it is N.
  Adding the column is harmless if it is not (the scorer ignores columns absent from the
  answers); see WP6.

### 8.1 As built and measured (WP6) [M]

`bondkin.select`, `scripts/run_select.py`. Each movie is fitted with `fit.fit_movie` (δ free) at
N = 6 and at N = 18, with the same σ² and p_gap; movies with dt = 0.2 s are thinned to 1 s for
both fits. Statistic: Λ = ℓ_18 − ℓ_6, ℓ_N = Σ_i log ∫ L_i(θ̂_N, x) p(x) dx (adaptive
Gauss–Hermite, 7 nodes, checked against dense quadrature in `tests/test_select.py`). Decision:
P(N = 18) = σ(Λ + logit π), π = P(class ∈ {C01, C03}) from a Gaussian class model with pooled
diagonal variance on N-free features of the N = 6 fit (log dt, log landing rate, log kon,
log kloss, log D_anchor, log σ², censored share), clipped to [0.02, 0.98].

- Known movies (75 data/ + 6 examples): with equal odds 79/81; with the class prior 81/81
  (in-sample with respect to the clip: ZHC6P8, a true C03 movie, has prior 0.02 and Λ = +4.9,
  P = 0.73; a clip of 0.005 would lose it. The N-free prior is also 0.02–0.04 for two N = 18
  test movies, 7LXU2J and CE0VRB, that Λ ≈ +70 decides).
  True N = 6: Λ from −98.7 to +2.8; true N = 18: +4.9 to +98.7.
- **N is not identifiable from motion when particles rarely exceed two bonds** (C14, C15:
  |Λ| ≤ 3 in 7 of their 10 movies). At low k the up-rate kon·(N − k) ≈ kon·N, so the N = 18 fit
  answers kon about 3× lower and explains the data equally. In such movies N barely matters for
  the bonds; it matters for `n_binders` (if scored) and for the meaning of kon.
- The N = 6 fit of an N = 18 movie answers δ < 0 (−0.21 to −0.07 in C01-like movies): the
  ladder tries to reach mobilities below D(6). At N = 18 the same movies give δ = 0.10–0.43.
- Test: 10 movies N = 18 (Λ ≥ 12.6), 65 N = 6; the class model puts five in C01 and five in C03.
- Class model, leave-one-out on data/: 71/75 exact (C04/C09/C12 are separated by their fitted
  rates, not by settings). Test probabilities after a Sinkhorn balance (five per class in
  expectation, a soft constraint): `data/processed/test_classes.csv`, with the N margin,
  P(N = 18), the expected rel_lps_conc and P(rel_lps = 6), P(rel_lps = 1/6).

## 9. Decision layer: answers that minimise the expected score loss [D]

### 9.1 Bonds

The scorer counts exact matches, so the answer at each position is the **posterior mode** of k
(marginal over paths, particle multipliers and, where it matters, N). Also write the posterior
itself (probabilities per k) to `data/processed/` for calibration plots and for the median
variant, which is scored for comparison only.

### 9.2 Parameters

The scorer's loss per parameter is |log10((p + ε)/(t + ε))|. Under a posterior the minimiser is
the **median of log10(t + ε)**, per parameter. koff and kdig are tied by kloss, so choose the
pair jointly: over a grid of candidate f*, minimise the posterior expectation of

    |log10((f* kloss + ε)/(f kloss + ε))| + |log10(((1 − f*) kloss + ε)/((1 − f) kloss + ε))|

This reproduces the cost table of [`06-submission.md`](06-submission.md): an exact 0 is chosen
only when the posterior mass at f = 0 is large enough to pay for the risk.

### 9.3 Bias correction by the twin [D]

After fitting, simulate replicas of each condition class at the fitted parameters with the
twin (§ 11), refit them with the identical pipeline, and subtract the median log-bias per
parameter and class if it exceeds twice its standard error. This removes the exposure-weighting
bias (§ 4), the 5-position rule (§ 3.6) and any discretisation bias in one step, and gives
honest intervals.

## 10. Events [D]

The card asks to "resolve individual binding and bond-loss events". From the posterior:
Viterbi path for a single consistent k(t); per event, the posterior probability that a change of
the stated sign happened within ±w frames. Metrics on `examples_bonds` and on the twin:
precision, recall and F1 of ±1 events within a tolerance of ±3 frames, and the timing error.
Per event, cleavage versus release is **not** resolved: the only honest statement is the
movie-level probability f = kdig/kloss that a given loss was a cleavage.

## 11. The digital twin (`bondkin.simulate`) [D]

A simulator of M1 with known truth, written in the dataset's own formats (tracks Parquet with a
`bonds` column, `movies.csv`, `kinetics.csv`) so that the organisers' `score.py` scores it
unchanged.

- Inputs: N, dt, movie length, field size, kon, koff, kdig, D_anchor, δ, τ_D, τ_on, τ_off,
  τ_dig, σ², p_gap, landing rate, L0, label_fraction, minimum positions (5), seed.
- Engine: one global event queue (exact Gillespie) over all particles, because c couples them;
  landings as a thinned Poisson process with rate ∝ c(t). Numba. Size: up to ~9·10³ particles
  and ~10⁶ events per movie.
- Positions: Brownian increments with variance 2 s D(k) per segment of constant k, sampled at
  frame times; Gaussian noise σ; frames dropped with p_gap; short tracks removed; particles
  kept with probability label_fraction.
- Truth written: k at every position, the movie parameters, c(t), and per-particle multipliers.

Uses: recovery tests of every estimator; posterior predictive checks against the examples;
the Bayes ceiling (§ 12); calibration of the κ = 0 call; bias correction (§ 9.3); the
identifiability atlas (§ 12).

**Twin acceptance** (WP4): for each of the six example movies, a twin at the fitted or true
parameters reproduces within sampling error: occupancy of k (bond examples), share of censored
tracks, track-length quantiles, step-variance by k, share of ±2 steps, landing counts per
10 min, p_gap. A mismatch is a finding about M1 and goes to § 1 before anything else is built
on it.

## 12. Validation protocol [D]

| Check | Data | Passes when |
|---|---|---|
| Organisers' scores | `examples_bonds`, `examples_kinetics`, `score.py` unmodified | logged in `results/tables/scores_log.md` with commit and in-sample flag |
| Leave-one-movie-out constants | fit δ, τ_D on two bond examples, score the third | scores within 0.01 of the in-sample ones |
| Recovery | twin, ≥ 5 seeds per setting | § 5 acceptance |
| **Bayes ceiling** | twin at each example's parameters, decoded with the true parameters | the same decoder on the real example reaches the twin's share exact within 0.02; a larger gap means M1 is missing something |
| Posterior calibration | examples and twin | reliability curve of max-posterior vs hit rate within 0.03; 90 % intervals of the parameters cover 85–95 % on the twin |
| Two clocks | real movies with strong depletion | κ from binding and from landing agree (§ 6.2) |
| Zero call | twin with kdig = 0 and kdig > 0 per class | error rates reported per class; the decision layer uses them |
| Hard settings | twin at dt = 0.2 s, 5 s, N = 18, high noise, 6× and 1/6 concentrations | scores per setting in the validation table |
| Ablation | examples and twin | table: baseline → HMM with 1/k ladder → measured ladder → pair emission → mobility scale → c(t) → final |
| Identifiability atlas | twin over particle concentration, LPS concentration, dt, movie length | map of the expected error of kdig and of the bond accuracy |

Twin benchmark sets use fixed seeds, listed in `results/tables/twin_manifest.csv`.

**[M] WP4 Bayes ceiling** (organisers' score.py): twins decoded with their true parameters
0.512, 0.582, 0.581 (8PXAOX, 9HV39E, BWPU3Z; sd over seeds 0.003–0.010) against the real
examples with v1 0.507, 0.580, 0.589: gaps +0.005, +0.002, −0.008. Fitted parameters decode as
well as the true ones (0.570 against 0.569 over all 30 twins). **Gate G3 passed**: under M1
the v1 bonds are at the information limit; more bond accuracy needs a richer model, not a
better fit.

### 12.1 Hard settings on the twin (WP8) [M]

`scripts/run_hard_twins.py` (template: the median-size data/ movie of the class, its v4 fit,
no depletion; seeds 20261217 + i) and `scripts/run_depletion_twin.py --only C15_hard C05_hard
C11_hard C03_hard` (same templates with their WP7 share f and depletion; the production clock:
3 + 3 rate-spread nodes, drift; C01 and C10 added with `--only C01_hard C10_hard --seeds 5
--tag _hard2`, the C10 clock thinned to 1 s as in production). Errors in log10; "fit" = fitted parameters, "ceiling" = true
parameters with the same decoder; share exact by the organisers' score.py.

| setting | twins | share fit | ceiling | D_anchor bias (fit) | kon / kloss bias (profile) | action |
|---|---|---|---|---|---|---|
| C09 reference (control) | 3 (+12 WP5) | 0.519 | 0.517 | −0.003 (n.s.) | −0.003 / −0.007 | kloss C09 corrected (WP7) |
| C10 dt = 0.2 s | 3 (+5 profile) | 0.703 | 0.701 | −0.004 (passes) | +0.007 (n.s.) / **+0.012** (5 of 5 positive) | D_anchor, kloss corrected |
| C11 dt = 5 s | 3 | 0.375 | 0.374 | +0.000 | **+0.060 / +0.027** | kon, kloss corrected; step mixture not built |
| C01 N = 18 | 8 (+5 profile) | 0.424 | 0.424 | −0.016 (one twin +0.0004) | −0.025 (one twin +) / −0.005 (n.s.) | none |
| C03 N = 18 | 8 | 0.536 | 0.537 | −0.024 (passes) | −0.008 (n.s.) / +0.005 | D_anchor, kloss corrected |
| C05 high noise | 8 | 0.511 | 0.509 | −0.005 (n.s.) | −0.003 / +0.001 (n.s.) | none; σ² unbiased |
| C15 6× particles, 1/6 LPS | 8 | 0.828 | 0.828 | −0.014 (one twin positive) | **−0.099 / −0.044** | kon, kloss corrected |

Reading: the bond decoder is at its own ceiling everywhere, so more bond accuracy would need a
richer emission model, and the only candidate (the dt = 5 s mixture) cannot pay at ≈ 1 % of the
positions. The rate biases come from the data selection (5-position rule, short tracks in C15)
and from the clock at dt = 5 s; they are removed by the per-class twin correction of § 9.3,
calibrated at one template per class (a second-order error where a movie's rates differ from
its template's).

## 13. Modules and interfaces [D]

All under `src/bondkin/`; pure functions on NumPy arrays; I/O only in `io.py`, `prep.py`,
`submission.py`. Names are binding so that sessions can work on disjoint files.

| Module | Contents | Key functions |
|---|---|---|
| `constants.py` | global constants with provenance (δ, τ's, L_ref, grids), loaded from `config/constants.toml` (exists since WP1 with the provisional probe values; WP2 replaces them) | `load_constants()` |
| `prep.py` | tracks → per-position step arrays (track offsets, Δframe, Δt_s, dx/dy/r²_um2, censoring flag, frames after the last position = R of § 3.5, row index back to the file); no cache (reading the largest file takes 0.04 s) | `prepare_movie(set, movie_id) -> MovieSteps`, `steps_from_tracks(df, dt_s, n_frames)` |
| `ladder.py` | D(k) law and its alternatives for the model comparison (`LAWS`, `free_law`) | `ladder(D_anchor_um2_s, n_sites, delta)`, `LadderLaw.levels(...)` |
| `emission.py` | WP2: per-track step-type statistics with the true k, marginal likelihood over the mobility scale (none, lognormal, gamma, uniform priors), law fits with optional mobility drift | `type_table(steps, k, n_sites, sigma2)`, `fit_emission(tables, law, prior)`, `scale_posterior(...)` |
| `spread.py` | WP2: per-track rate exposures from a true path; τ of the rate multipliers (negative binomial / uniform mixture) | `track_rate_stats(...)`, `fit_spread(n, mu, prior)` |
| `generator.py` | Q with killing, P(Δt), Van Loan tables, start and end vectors (`generator_matrix`, `van_loan`, `landing_start_vector`, `expected_first_step_d`); WP3: per-movie tables at c = 1 | `build_tables(n_sites, kon, kloss, levels, dt_s, max_dframe, p_gap) -> MovieTables` |
| `hmm.py` | WP3: Numba scaled forward and forward–backward per track, posteriors per position, brute-force enumeration for tests. No Viterbi and no expected statistics yet (the answer is the posterior mode; rates are fitted by direct likelihood) | `track_loglik(steps, tables, s_track, sigma2)`, `accumulate_posterior(...)`, `brute_force(...)` |
| `nuisance.py` | σ² (lag-1 covariance), p_gap, first-step D | `estimate_nuisance(steps)` |
| `baseline.py` | WP1 baseline: windowed D snapped to the ladder; rates by flux balance (`balance_rates`) and by event counts (`count_rates`, diagnostic) | `baseline_bonds(...)`, `balance_rates(steps, k, n_sites)` |
| `provenance.py` | code version and UTC timestamps for manifests and the score log | `code_version()`, `now_utc()` |
| `fit.py` | WP3: per-movie maximum likelihood (x-step, ridge step, θ-step; § 5 "As built"), Laplace errors, decoding | `initial_guess(...)`, `fit_movie(steps, n_sites, delta, sigma2, p_gap, tau_D, init) -> MovieFit`, `decode_movie(steps, fit, n_nodes)`, `posterior_movie(steps, fit, n_nodes)` (the full P(k | track) per position, of which `decode_movie` is the summary) |
| `depletion.py` | A(t), c(t; κ), landing likelihood, κ profile (WP5, built) | `bond_load`, `time_bins`, `profile_binding`, `landing_loglik`, `profile_movie`, `read_profile` |
| `decide.py` | expected-loss answers under score.py | `log_err`, `median_answer`, `decide_pair`, `interval` |
| `hierarchy.py` | class hierarchy over f = kdig/kloss | `movie_f_loglik`, `fit_hyper`, `class_posteriors`, `class_prior_f`, `movie_posterior` |
| `select.py` | N by likelihood; class features and assignment | `marginal_loglik(...)`, `choose_n(...)`, `class_features(...)`, `fit_class_model(...)`, `class_logpost(...)`, `balance(...)` |
| `simulate.py` | WP4: the twin (§ 11) on a grid h = min(dt, 1 s) with exact Gillespie paths inside a step, c(t) updated per step; per-particle truth; `summary_stats` for the predictive check | `simulate_movie(TwinParams, seed) -> TwinMovie`, `summary_stats(tracks, dt_s, n_frames, n_sites)` |
| `events.py` | event lists and event metrics (§ 10; built WP9: from the per-position mode, no Viterbi path) | `change_events(track_id, frame, k)`, `match_events(true, pred, tol)`, `event_metrics(...)` |
| `submission.py` | writers, the per-version prediction store `data/processed/predictions/<version>/`, `validate()`, install and archive | `write_bonds(...)`, `write_params(...)`, `save_movie_bonds(...)`, `validate(folder, spec)`, `archive(...)` |
| `scoring.py` | runs the organisers' `score.py` as a subprocess, parses and logs | `score_examples(...)`, `score_twin(...)` |
| `viz.py` | every figure (Agg canvas, units, counts): F1–F15 from stored outputs, the one-movie plots of `01_demo.ipynb`, the animated F3. Built 17 Dec (before: functions inside `scripts/make_figures.py`, F4 in `scripts/plot_depletion.py`) | `FIGURES` (name → function returning a `Figure`), `to_png(fig)`, `show(fig)`, `clock_curves(set, movie)`, `movie_overview(steps)`, `confusion(k_true, k_mode, N)`, `track_detail(t_s, x, y, gamma, k_true)`, `ladder_check(...)`, `reliability(...)`, `animate_track(path)` |
| `explorer.py` | the interactive explorer of single tracks (path coloured by the decoded k, P(k \| track), step length, the movie's c(t) and answers; slider and play), one page from `explorer_template.html` (Plotly), written as `docs/explorer.html` or shown as a notebook output (`<iframe srcdoc>`: it runs in the browser, no kernel needed). Fits nothing: posterior recomputed from the stored fits and checked against the stored decode, or taken as an array. Built 17 Dec (before: inside `scripts/make_explorer.py`) | `show(movies, track_ids, n_tracks) -> Explorer`, `show_posterior(steps, gamma) -> Explorer`, `stored_movie(set, movie)`, `movie_payload(steps, gamma)`, `pick_tracks(steps, k_mode)`, `render(payload, offline, embed)`, `Explorer.save(path)` |

Scripts (thin, argparse, `--jobs`, `--sets`, `--movies`, `--seed`, resumable per movie):
`scripts/run_baseline.py`, `run_fit.py`, `run_decode.py`, `run_twin.py`, `run_validation.py`,
`make_submission.py`, `make_figures.py`, `make_explorer.py`, `score_examples.py`. Every method version writes its
answers to the prediction store `data/processed/predictions/<version>/` (`params.csv` for all
sets with diagnostic columns, `bonds/<set>/<movie_id>.parquet`); `make_submission.py --version`
stages, validates, installs into `submission/` and archives to `results/submissions/<version>/`. Per-movie outputs in
`data/processed/fits/<version>/<set>/<movie_id>.json` (+ `_tracks.parquet`: x̂ and its sd per
track), `data/processed/profiles/<movie_id>.parquet`,
`data/processed/posteriors/<version>/<set>/<movie_id>.parquet` (mode, its probability,
posterior mean per position). All under `bondkin.PROCESSED_DIR`, never under the dataset root.

## 14. Numerics and performance [D]

- Scaled forward–backward (normalise per step, accumulate logs); float64.
- Cost [M] P2: twelve EM iterations of the prototype (each one forward and one backward pass
  with 36 pair terms per step, plus ten forward passes for the scale grid) take 11–14 s on a
  3.5·10⁵-position movie, i.e. roughly 0.1 s per pass (≈ 0.3 µs per step). A dt = 0.2 s movie
  has 1.8·10⁶ steps; the total is 5.6·10⁷. Target for WP3: one forward pass over a dt = 1 s
  movie in ≤ 0.15 s, a full fit of all 150 movies in ≤ 2 h wall. The machine has 28 cores and ~15 GB of RAM (`nproc`, `free`): `joblib` over movies with
  20 workers, `NUMBA_NUM_THREADS=1` in each.
- Speed-ups, in this order if the target is missed: tabulate the emission per distinct
  variance level instead of per pair; band-limit N = 18; refresh ŝ only between outer rounds;
  profile κ on a coarser grid with interpolation.
- Cache tables per (c level, Δframe); never recompute an exponential inside the track loop.
- [M] WP3: one forward pass over 8PXAOX (3.5·10⁵ steps, N = 6) takes 0.057 s, one
  forward–backward 0.12 s; skipping pairs with P < 10⁻¹² of the row maximum changes nothing
  measurable at N = 6. Building the tables (Van Loan for Δframe = 1…7, start and end vectors)
  takes 3–6 ms. A full fit of a dt = 1 s movie: 35–60 s on one core (430–720 forward passes, 3–4 rounds).
- Every stochastic routine takes an explicit seed; default seeds are listed in the plan.

## 15. Approximations and where each is checked

| Approximation | Risk | Check |
|---|---|---|
| Gaussian step with the bridge-mean variance | under-uses multi-event steps at dt = 5 s | twin at dt = 5 s with and without the mixture of § 3.3 |
| Noise correlation ignored | biased ladder at dt = 0.2 s, C05 | twin at dt = 0.2 s and σ² = 0.004 µm²; compare with truth-parameter decoding |
| Homogeneous rates in the HMM | biased movie rates | bias correction § 9.3; fallback grid § 4 |
| ŝ plugged in during fitting | slightly over-confident likelihood | compare the fitted rates with a full-grid fit on two movies |
| Mean-field c(t), uniform in space | wrong if depletion is local | binding rate versus local particle density on a 6× movie (once) |
| c(t) quantised to 32 levels | negligible | refine to 128 on one movie |
| L0 ∝ rel_lps_conc | kdig off by 6× in C08/C15 classes | population bound of § 7 within those classes; plausibility of kdig ≤ kloss |
| Landing ∝ c(t) | wrong second clock | two-clock agreement § 6.2 |
| δ per particle type (v1 only), τ_D global (WP2) | δ may vary by movie (WP3 free-δ check: between-movie sd 0.06–0.25, no phage separation); test movies carry no particle label | done (WP4): on twins with a single true δ the free δ is unbiased with sd 0.020, so δ is fitted per movie from v2 on (§ 1 item 3) |
| D constant within a movie | drift of 1–8 %/h (item 13) moves D_anchor by ≤ 4 % (≤ 0.016 log10) if the truth is the t = 0 value | per-movie β in the HMM on real movies (G8); twin |
| Noise independent of k | σ² possibly larger at k = 1 (item 7, 2.4σ) | C10 movies with the HMM |
| No motion blur, no drift | biased σ², D | mean displacement per track; lag-1 covariance versus dt across C10, C04, C11 |
