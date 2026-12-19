# Do cascade landmarks coincide across optical, thermodynamic and tunnelling measurements beyond integer filling?

*Exploratory Task 1 feature study, added after every prediction of this entry was sealed. Registered locally before
the optical intensities were read. No twist angle is read, estimated or used. Verdict of the registered test:
**not supported**.*

## 1. Result

Three independent devices and three kinds of measurement show the cascade of magic-angle graphene as a sequence of
features near the integer fillings ν = 1, 2, 3: the shift of a sensor exciton (Hu et al., optics), the derivative of
the chemical potential (Zhang et al., thermodynamics) and the jump of the low-bias dI/dV peak (Wong et al., Oh et
al., tunnelling). The question was whether the *positions* of these features agree between devices in a way that
integer filling alone does not explain.

They do not, within what three neighbourhoods can show.

- The **maxima** of incompressibility sit above the integers in both devices that resolve them, with the expected
  sign: Hu +0.05, +0.14, +0.22; Zhang +0.12, +0.20, +0.29 (filling units, n = 1, 2, 3, electron side).
- The **onsets** (steepest rise) on the electron side sit at the integers within 0.07 in every modality: Hu −0.01,
  +0.07, −0.05; Zhang +0.02, −0.03, +0.03; Oh tunnelling resets +0.05 and +0.05 (n = 1 and 3; n = 2 missing). The
  hole side of Hu, which has no thermodynamic counterpart here, does not follow at n = 2 (onset +0.23, on a weak
  feature; Section 6.6).
- Registered test, target = Hu maxima. Mean absolute error of the transfer from Zhang **0.063**; integer control
  0.139; constant-offset controls 0.077 and 0.087; integer-locked sawtooth control **0.041**. In the registered
  ensemble over extraction choices and gate calibration the transfer beats the sawtooth control in 26–35 % of the
  draws, a constant in 50–61 % and the integer control in 69–87 % (95 % was required for each).
- A displaced maximum is what an integer-locked feature looks like in these observables. The band-insulator edge at
  ν = 4, locked to integer filling by construction, has its maximum at +0.10 (Hu, electron side), +0.05 (Hu, hole
  side) and +0.03 (Zhang), while its onset is at −0.02, −0.02 and −0.01.
- Limit of the design: had the positions truly coincided, the registered rule would have passed in 60–75 % of the
  cases if the gate axes are known to ±0.02 and ±1 %, and in 33–40 % if they are known to ±0.05 and ±3 % (lower
  figures include the errors seen when known features are injected into the measured map). A difference between
  the two devices smaller than about 0.08 (or 0.12–0.18 with the wider calibration prior) cannot be told from zero.
  Three neighbourhoods per side allow no sample-based significance at all (a label permutation cannot go below
  p = 1/6).

![Landmarks and registered test](../results/optics/optics_landmarks.png)

*Figure. a, exciton shift ΔE of Hu et al. against |ν| with the maxima M and the steepest rises O found by the
registered rules. b, dμ/dν of Zhang et al. at 4.6 K. c, departures from integer filling; bars are the 5–95 % range
over the registered extraction variants (experiment) or the full range of the 86 library members (theory).
d, mean absolute error of each predictor of the Hu maxima; circles and bars are the ensemble median and 5–95 %
range under the deciding calibration prior. Produced by `scripts/optics_figure.py`.*

### Compact diagnostic table

Departure δ = |landmark| − n; ± is the standard deviation over the registered extraction variants (gate calibration
not included). Source: `results/optics/TABLE.md`, `summary.json`.

| source (quantity, temperature) | landmark | n = 1 | n = 2 | n = 3 | ν = 0 | ν = 4 |
|---|---|---|---|---|---|---|
| Hu, electron side (optical proxy ΔE, 1.7 K) | maximum M | +0.052 ± 0.020 | +0.142 ± 0.016 | +0.222 ± 0.023 | −0.022 | +0.102 |
| | onset O | −0.012 ± 0.043 | +0.066 ± 0.030 | −0.046 ± 0.028 | — | −0.018 |
| Hu, hole side | maximum M | censored | +0.324 ± 0.016 | +0.196 ± 0.035 | (same feature) | +0.048 |
| | onset O | — | +0.230 ± 0.075 | −0.036 ± 0.040 | — | −0.020 |
| Zhang (dμ/dν, 4.6 K) | maximum M | +0.118 ± 0.008 | +0.202 ± 0.005 | +0.286 ± 0.004 | censored | +0.028 |
| | onset O | +0.024 ± 0.002 | −0.032 ± 0.003 | +0.032 ± 0.001 | — | −0.012 |
| Oh A (tunnelling ridge jump, 0.25 K, grid 0.1) | reset | +0.05 ± 0.05 | missing | +0.05 ± 0.05 | −0.05 | censored |
| Wong A (tunnelling ridge jump, 6 K, grid 0.1) | reset | censored | missing | missing | censored | censored |
| IPT library μ_el (86 members, 11.6 K, grid 0.1) | maximum M | +0.05 [−0.03, +0.14] | +0.05 [−0.06, +0.25] | −0.14 [−0.37, +0.33] | | |
| | onset O | −0.17 [−0.30, 0.00] | 0.00 [−0.20, +0.10] | −0.20 [−0.30, +0.10] | | |

| predictor of the Hu maxima | MAE, default | ensemble median [5 %, 95 %] | transfer beats it (nominal prior) | (pessimistic prior) |
|---|---|---|---|---|
| **P: transfer of Zhang's departures** | **0.063** | 0.067 [0.017, 0.175] | | |
| C0: integer | 0.139 | 0.142 [0.065, 0.223] | 0.868 | 0.687 |
| C1a: constant = mean of Zhang's three | 0.077 | 0.082 [0.041, 0.175] | 0.544 | 0.500 |
| C1b: constant = Hu's two other neighbourhoods | 0.087 | 0.077 [0.038, 0.117] | 0.608 | 0.500 |
| C2: integer-locked sawtooth (Hu's own onset-to-maximum distance) | 0.041 | 0.055 [0.028, 0.106] | 0.256 | 0.354 |

Ensemble column: pessimistic (deciding) calibration prior. A win fraction of 0.95 was required in every row.

## 2. Quantities that must not be mixed

| name | what it is | where | landmark |
|---|---|---|---|
| optical proxy ΔE | shift of the excited (2s) exciton resonance of a WSe₂ monolayer next to the graphene, relative to a smooth reference; it rises when the graphene screens less | Hu Fig. 1c | maximum, steepest rise |
| dμ/dν | derivative of the measured chemical potential; inverse compressibility up to a constant | Zhang Fig. 2c | maximum, steepest rise |
| reset | filling at which the strongest low-bias dI/dV peak jumps by at least 8 meV | Wong, Oh | registered ridge jump |
| dI/dV | local tunnelling spectrum; used only through the registered ridge | Wong, Oh | — |
| μ_el | model chemical potential of the heavy-fermion IPT library | theory | same as dμ/dν, on a 0.1 grid |

Nothing is fitted across modalities: no gain, offset or shape of one signal is regressed on another. Only positions
in filling units are compared.

Two landmarks per integer neighbourhood n (window n − 0.5 … n + 0.5 in |ν|):

- **M**, the position of the maximum of the incompressibility signal. It is invariant under any monotone map between
  the optical proxy and the compressibility, which is why it is the primary landmark.
- **O**, the position of the steepest rise on the charge-neutrality side of M: the onset of the incompressible state.

The distinction carries the whole study. Take a feature that switches on exactly at an integer and then decays (a
sawtooth), blurred symmetrically by disorder, temperature or smoothing of width w. Its steepest rise stays at the
integer (to first order; the shift is −w²/L for a decay length L, at most −0.02 here). Its maximum moves *away* from
neutrality by an amount that grows with w: +0.06, +0.11, +0.17 for w = 0.03, 0.06, 0.12. **A maximum above the
integer is therefore expected for integer-locked resets.** Control C2 encodes exactly this: it predicts the
departure of a Hu maximum from the Hu tooth's own onset-to-maximum distance, so its error is the distance of the
onset from the integer.

Assumptions (registered). A1: ΔE is monotone in the compressibility (the authors associate maxima of the 2s shift
with weaker screening). A2: the supplied filling axes are linear in gate; their error is ν' = (1 + b)ν + a with a
nominal prior a ∈ ±0.02, b ∈ ±1 % and a pessimistic prior ±0.05, ±3 %. A3: temperature, twist angle, strain,
alignment and dielectric environment differ between devices and are not corrected; the hypothesis is that positions
in filling units coincide regardless. Expected sign: δ_M > 0 on both sides.

## 3. Data and provenance

| source | used here | temperature | notes |
|---|---|---|---|
| Q. Hu et al., Nat. Commun. 16, 9516 (2025), doi:10.1038/s41467-025-64520-w; data Zenodo doi:10.5281/zenodo.17066806, CC BY 4.0 | Fig. 1c reflectance contrast, 1340 photon energies (1.7378–1.8088 eV) × 601 gates; filling from the authors' Landau-level calibration | 1.7 K, zero field | `experiment/hu2025/fig1c.npz`, sha256 `e0be03ad…dc8d486` |
| Zhang et al. (2026), Fig. 2c | μ(ν), 246 fillings from −0.10 to 4.19, 16 temperatures inferred by the challenge organisers from the figure colours; the 4.6 K curve is primary | 4.6–40.8 K | `experiment/zhang2026/fig2c_mu.npz`, sha256 `b0fba2a0…b9aef24` |
| D. Wong et al., Nature 582, 198 (2020); M. Oh et al., Nature 600, 240 (2021) | registered ridge-jump resets of the wide scan of each device (`results/real/features.json` of this entry) | 6 K; 0.25 K | one scan per device; devices never pooled |
| Challenge theory library (86 IPT solutions) and CT-QMC reference | μ, n_f on the 0.1 filling grid; LMF convention μ_el = μ − W_AV f − V c after Rai et al., arXiv:2309.08529 | 11.6 K | no member selected |

Neither measured file is redistributed here; scripts read them from the challenge data directory. The Hu processing
below is an approximate, independent re-implementation of the steps the authors describe (summarised for us by
Codex from the public record); it is not their code and differs in window conventions and edge handling.

## 4. Registration, amendment and deviations (lab clock, UTC, 17 December 2026)

| time | event |
|---|---|
| 19:05 | shapes and axes of the Hu file inspected (keys, sizes, ranges, finite count); no intensity |
| 19:13:13 | protocol `results/optics/PREREG_OPTICS.md` stamped, sha256 `a8590742…f5342e8f` |
| 19:26:58 | `AMENDMENT_1.md` stamped (sha256 `713af4c9…44365ece`), still before any intensity was read |
| 19:28:07 | first read of the Hu intensities (`first_hu_read_utc.txt`) |
| 19:31–20:13 | registered analysis, uncertainty ensemble, injection |
| 20:21 | descriptive statistics of the spacings added to the unregistered block (Section 6.7); no other number changed |

Zhang, the tunnelling table and the theory library were **not** blind (Section 0 of the protocol lists what had been
seen). Only the Hu map was.

Amendment 1 (before unblinding; it can only make a landmark harder to accept). The registered significance rule
compares a maximum over a whole window with a pointwise error; on pure noise it accepted 16 of 180 windows. Each
maximum therefore also carries a heuristic noise-calibrated screen (2000 noise traces with the measured scatter and
the gate correlation of the pipeline; p = (exceedances + 1)/2001). All six landmarks of the test have 0 exceedances.

Deviations and clarifications after unblinding, none of which changes a registered number of the primary test at the
default configuration:

1. **Tracker B** (a stress variant, not the primary tracker). As registered it searched ±8 meV around one global
   template and lost 47 % of the gates, because the resonance drifts by 23 meV across the gate range. It now searches
   ±8 meV around a coarse guide (31-gate running median of the per-gate maximum). It then tracks every gate and agrees
   with tracker A (maxima within 0.02, onsets within 0.035).
2. **One registered smoother cannot be computed on the Hu gate grid** (half-width 0.06 with a cubic: fewer than
   seven gates per window). It is 10 % of the variant grid and counts as a loss for the transfer, as registered;
   win fractions without it are given next to the registered ones.
3. **Injection.** The measured modulation is removed gate by gate (the literal reading of the protocol). This also
   cancels the tracking error of the default pipeline, so the variant with added white noise at the measured pixel
   level is the reference and the variant without it is labelled optimistic.
4. **Temperature drift** is a Theil–Sen slope (the protocol did not name the estimator); an ordinary fit is thrown
   off by the double maximum at n = 3 (Section 6.6).

## 5. Method

**Optical proxy (Hu).** (1) Subtract the gate-independent fine structure (gate-mean spectrum minus its Gaussian
smooth, σ = 40 samples). (2) Subtract from each gate column its mean below 1.750 eV. (3) Smooth along energy
(σ = 20 samples, 1.06 meV) and take D = −∂/∂E. (4) Smooth across gates with a 3-point binomial kernel. (5) Per gate,
take the positive peak of D with the largest prominence inside 1.745–1.795 eV, refined by a parabola: E_res. A gate
is untracked if no peak exceeds four times the gate-to-gate noise or if it sits more than 3 meV from the 15-gate
running median (none was untracked: 601 of 601). (6) E_ref is a local quadratic over 300 gates; ΔE = E_res − E_ref.
The trace has an rms of 1.38 meV over 0.5 ≤ |ν| ≤ 3.5 and a gate-to-gate scatter of 0.024 meV.

**Thermodynamic (Zhang).** dμ/dν and d²μ/dν² of the 4.6 K curve from the same smoother.

**Common smoother and landmarks.** Local cubic regression with tricube weights of half-width 0.10 in ν on a 0.002
grid. M is the maximum of the signal in the window; O the maximum of its derivative between the window start and M.
A landmark is *censored* within 0.02 of a window edge or within the smoother half-width of the data edge, *missing*
if its prominence is below three standard errors, *ambiguous* if a second maximum has at least half its prominence.
Nothing is imputed.

**Tunnelling.** The registered `default` ridge-jump reset of the wide scan of each device. A reset is valid only if
it was found in at least 7 of the 9 registered extraction variants and neither ridge value next to the jump lies
within 1 meV of the bias window. By this rule every Wong reset near ν = ±1, ±3 is censored (the ridge sits on the
bias bound on at least one side) and Oh keeps ν = 0, +1 and +3.

**Theory.** μ_el on the 0.1 grid for all 86 members; M and O are the parabola-refined maxima of the first and second
differences. Reported as median and range over the library. The LMF subtraction does not move the landmarks
(identical envelopes with the unsubtracted solver μ).

**Test.** Section 5 of the protocol: error of each predictor = mean over n = 1, 2, 3 of |δ_M(Hu) − prediction|.
SUPPORTED needed three valid landmarks per device, the transfer below all four controls at default and in at least
95 % of a joint ensemble (324 Hu pipelines × 10 smoothers × 10 Zhang smoothers × calibration draws for each device,
20 000 draws, seed 20261901), and an error of at most 0.05. The pessimistic calibration prior decides, as registered,
because an anchor maximum departs by more than 0.03 (the ν = 4 maxima; see Section 6.3 for why this is shape, not
calibration).

## 6. Results in detail

### 6.1 Landmarks

All six landmarks of the test are valid and unambiguous under the registered rules, with prominences of 3.7–5.1 meV
(Hu) against a standard error of 0.013 meV, and 0 of 2000 noise traces reaching them. Extraction changes move the Hu
maxima by 0.02 and the Hu onsets by 0.03–0.04 (standard deviation over 2916 computable variants); the Zhang
landmarks move by less than 0.01. The two trackers agree within 0.02 on the maxima and 0.035 on the onsets.

### 6.2 Registered test

At the default configuration the transfer (0.063) beats the integer control (0.139) and, narrowly, both constants
(0.077, 0.087), and loses to the sawtooth control (0.041). None of the four comparisons reaches the registered 95 %:

| control | nominal prior | pessimistic prior (deciding) | without the uncomputable smoother (nominal / pessimistic) |
|---|---|---|---|
| C0 integer | 0.868 | 0.687 | 0.965 / 0.764 |
| C1a constant, other device | 0.544 | 0.500 | 0.605 / 0.556 |
| C1b constant, target leave-one-out | 0.608 | 0.500 | 0.676 / 0.556 |
| C2 integer-locked sawtooth | 0.256 | 0.354 | 0.284 / 0.394 |

Verdict by the registered rule: **NOT SUPPORTED**. With the nominal prior and without the uncomputable smoother the
transfer would beat the integer control in 96.5 % of the draws and the label would be PARTIAL ("common-sign
departures; no neighbourhood-specific coincidence shown"). Criterion (d) also fails (0.063 > 0.05). The registered
INSUFFICIENT clause is met as well (injection error above 0.05 at unit amplitude in 5 of 6 cells, Section 6.4); the
protocol did not rank the two negative labels. All of them say the same thing about the question: coincidence beyond
integer filling is not shown, and this design could not have certified it at 0.05.

What the comparison does and does not establish: the transfer *fails its requirement* against the sawtooth control
(26–35 % where 95 % was needed). The reverse statement, that the sawtooth control is the better predictor, holds in
65–74 % of the ensemble and is not established either.

For the **onset** landmark (secondary) the integer is the best predictor of Hu: 0.041, against 0.071 for Zhang's
onsets, 0.044 and 0.063 for the constants. Zhang's own onsets are within 0.029 of the integers on average.

### 6.3 The built-in control: integer-locked states

The band edge at ν = 4 and charge neutrality are locked to integer filling whatever the correlations do. With the
same code, the optical maximum at ν = 4 is at +0.102 (electron side) and +0.048 (hole side), the thermodynamic one
at +0.028, while the onsets are at −0.018, −0.020 and −0.012 (extraction scatter 0.012–0.018). The neutrality
maximum of Hu is at ν = −0.022. So the gate axes are right to about 0.02 where they can be checked,
and a maximum 0.05–0.10 above an integer occurs for a state that is certainly integer-locked. The registered rule
reads the ν = 4 maxima as a calibration warning and selects the pessimistic prior; the onsets show that this is
shape, not calibration, and both priors are reported.

### 6.4 Extraction stress and injection

**Extraction ensemble.** 324 pipelines (energy smoothing × 0.5, 1, 2; fine-structure removal on or off; gate kernel
of 1, 3 or 5 gates; two trackers; three energy windows; three reference spans) × 10 smoothers (half-width 0.06–0.15,
quadratic or cubic). No gate is untracked in any pipeline. 2916 of 3240 variants are computable. Medians over the
variants are 1.062, 2.152, 3.210 for the Hu maxima and 0.970, 2.028, 2.950 for the onsets, within 0.012 and 0.040
of the default.

**Injection into the measured map** (`scripts/optics_inject.py`, `results/optics/injection.json`). The measured
modulation is removed by column shifts and teeth with known, random positions are injected: 18 cells × 100 maps × 6
neighbourhoods, each map run through the whole default pipeline. Unit amplitude (injected rms = measured rms,
1.38 meV), white noise added at the measured pixel level (the reference variant):

| tooth width w | detected | M: bias | M: median abs. error | M: gross (> 0.1) | M: RMSE, all / without gross | O: bias | O: median abs. error | O: gross | O: RMSE, all / without gross |
|---|---|---|---|---|---|---|---|---|---|
| 0.03 | 0.97 | +0.013 | 0.012 | 2.4 % | 0.059 / 0.024 | −0.003 | 0.004 | 0.5 % | 0.044 / 0.012 |
| 0.06 | 0.94 | −0.004 | 0.012 | 3.0 % | 0.088 / 0.026 | −0.009 | 0.010 | 6.0 % | 0.085 / 0.024 |
| 0.12 | 0.88 | −0.008 | 0.022 | 5.1 % | 0.097 / 0.036 | +0.005 | 0.036 | 16.0 % | 0.092 / 0.042 |

Without the added noise (optimistic, because removing the tracked shift also removes the tracking error) the same
cells give an RMSE of M of 0.024, 0.077, 0.145 (0.023, 0.021, 0.033 without gross errors). At half amplitude gross
errors of M rise to 8–17 %; at double amplitude they are 0.2–5.5 %. Signed biases stay within ±0.04 in all 18 cells.
So a well-identified maximum is located to 0.02–0.04 and an onset to 0.01–0.04, without a bias that could mimic the
observed departures; the tail consists of maxima assigned to the wrong tooth when random offsets push two teeth
into one window. Not detected (3–13 % of interior truths) and misassigned (gross) are counted separately. The six
landmarks of the test are single dominant maxima: none has a competitor with half its prominence.

The registered resolution clause (RMSE of M above 0.05 at unit amplitude) is met in 5 of the 6 unit-amplitude cells,
and in none once gross errors are set aside.

**Null (I2).** With nothing re-injected the map is not empty: removing a tracked shift gate by gate leaves residue
where the measured trace has sharp edges. The registered status rule accepts 3 of 6 windows (405 of 600 with added
noise) and the stricter rule of Amendment 1 accepts 2 of 6 (220 of 600), with prominences up to 1.1–1.5 meV (median
0.3 meV). The status rules alone therefore do not protect against structured residue; size does. The three
electron-side maxima of the test (3.7, 4.5, 5.1 meV) are 2.5–3.4 times the largest residue. The hole-side maximum
at n = 2 (0.85 meV) is not, and nothing rests on it.

**Synthetic checks** (`scripts/optics_selftest.py`, no measured file): the smoother is exact on cubics; both trackers
recover six injected landmarks within 0.05 through the whole pipeline; the chemical-potential route recovers maxima
within 0.04 and integer-locked onsets within 0.05 on irregular, figure-like samples; the status and censoring
rules behave as specified.

### 6.5 Quantitative limit

- **Per landmark.** Extraction choices: 0.02 (Hu maxima), 0.03–0.04 (Hu onsets), below 0.01 (Zhang; smoothing only,
  it is one digitised curve). Injection: core error 0.02–0.04, plus 2–5 % misassigned maxima. Gate calibration:
  ±0.02 and ±1 % move a landmark at n = 3 by up to 0.05; ±0.05 and ±3 % by up to 0.14. The extraction figures are
  scatters *within* one definition of the proxy (tracking the derivative peak). A different definition moves the Hu
  maxima by 0.03–0.05 (Section 6.7), so the resolutions below are lower bounds.
- **Per cross-device difference of maxima** (1σ; extraction of both devices, injection core, calibration of both):
  0.038, 0.038, 0.045 at n = 1, 2, 3 with the nominal prior and 0.058, 0.071, 0.091 with the pessimistic one. The
  observed differences, −0.066, −0.060, −0.064, are 1.4–1.7σ and 0.7–1.1σ. Differences below 0.08–0.09 (nominal) or
  0.12–0.18 (pessimistic) cannot be told from zero at 2σ, while the departures to be explained are 0.05–0.29.
- **Power of the registered rule** (20 000 simulated outcomes per world, `summary.json`):

  | error model | prior | truly coincident: passes (b) / (b)+(d) | only a constant shared: passes (b)+(d) |
  |---|---|---|---|
  | extraction scatter | nominal | 0.755 / 0.747 | 0.002 |
  | extraction scatter | pessimistic | 0.459 / 0.396 | 0.008 |
  | extraction + injection core + misassignments | nominal | 0.643 / 0.604 | 0.022 |
  | extraction + injection core + misassignments | pessimistic | 0.437 / 0.335 | 0.023 |

  In the coincident world the limiting control is C2 (beaten in 0.76 and 0.48 of the outcomes): when onsets are near
  integers, as in Zhang, a true coincidence and an integer-locked sawtooth predict almost the same maxima.
- **Sample size.** Three points per side; a label permutation has six outcomes. If an offset and a scale of each
  gate axis were free, one number per device would remain (δ₁ − 2δ₂ + δ₃): −0.010 for Hu and 0.000 for Zhang, both
  zero within 0.04. What rules out a calibration origin of the departures is not the three points but the anchors:
  neutrality at −0.02 and the ν = 4 onsets at −0.02 limit the offset to about 0.02 and the scale to below 1 %.

### 6.6 Secondary comparisons

- **Hole side of Hu.** No interior maximum in the n = 1 window at default (a maximum near 1.42 appears in 27 % of
  the variants). At n = 2 and 3 the maxima are at +0.324 and +0.196 and the onsets at +0.230 and −0.036. The
  electron-side pattern (+0.05, +0.14, +0.22) is not mirrored. Zhang has no hole side, so there is no test.
- **Temperature (Zhang, 16 curves, one device).** Below 12 K the maxima move towards the integer on warming, by
  −0.004, −0.002 and −0.005 per kelvin (Theil–Sen); extrapolating Zhang from 4.6 K to the 1.7 K of Hu would move its
  maxima by about +0.01, away from Hu's. The onsets drift by −0.006, +0.004, −0.002 per kelvin. At 40.8 K the
  maxima are still at +0.05, +0.15, +0.26 while the onsets have moved to −0.21, −0.07, −0.03.
  The n = 3 maximum is a double hump (3.13 and 3.29; at 4.6 K the lower one is 0.5 meV per filling unit below the
  higher, 9 % of its prominence); at 8.6 K and 10.2 K the other hump is the maximum (+0.12 instead of +0.29).
- **Tunnelling.** Oh's resets (+0.05, +0.05, each ±0.05 from the grid and up to 0.1 from the gate calibration
  range) agree with the optical and thermodynamic onsets at the integers. Two points, one of three missing: this is
  a consistency statement, not a test. Wong contributes no valid reset on either side.
- **Theory.** The library's thermodynamic onsets are early: medians −0.17, 0.00, −0.20, and only 19 %, 56 % and 8 % of
  the members are within ±0.07 of the integer, where both measurements sit. The maxima are at +0.05, +0.05, −0.14
  (medians), below both measurements at n = 2 and 3. The registered spectral resets of the same theory point
  the other way (ridge jump at +0.25 … +0.45 for CT-QMC and IPT at the one point that has both, against +0.05 in
  Oh). Grid 0.1, 11.6 K against 0.25–4.6 K in the measurements, and a closed library: this is a description of
  the library, not a statement about the model.

### 6.7 Observations made after the registered test (not registered)

- **Equal spacings of the maxima.** Hu − Zhang is −0.066, −0.060, −0.064: almost a constant. Successive maxima are
  1.090 and 1.080 apart in Hu and 1.084 and 1.084 in Zhang, against 1.000 for integers and for the ν = 4 onsets
  (a gate-scale error would need 8 % where those onsets allow less than 1 %). The anchors were not fitted together
  with n = 1, 2, 3: the straight line through Hu's own anchor maxima (−0.022 at ν = 0, +0.102 at ν = 4, a slope of
  0.031 per integer) leaves the three maxima +0.043, +0.102 and +0.151 above it. Zhang's neutrality anchor is
  censored by the data edge, so its scale is checked at ν = 4 only. Anchored on n = 1 (chosen beforehand), Zhang's
  spacings predict the Hu maxima at n = 2 and 3 to +0.006 and +0.002. We do not claim this as a coincidence beyond
  chance:
  (i) it is one shared number, a slope of 0.085 per integer, and Hu's own straight line through n = 1, 2 predicts
  n = 3 equally well (−0.010); (ii) across the extraction ensemble the residuals spread over −0.016 … +0.026
  (n = 2) and −0.076 … +0.042 (n = 3), and both are within 0.03 in only 49 % of the variant pairs, while a scale
  difference between the gate axes of 1 % (3 %) adds up to 0.02 and 0.04 (0.06 and 0.12); (iii) with the
  other hump of Zhang's double maximum at n = 3 the residual is +0.162; (iv) the identity is the best of the six
  label permutations, which is the floor p = 1/6. It is a hypothesis for a device with more than three
  neighbourhoods or with both carrier signs in both modalities.
- **What is stable and what is not, within the registered family.** In all 2916 computable Hu variants the three
  departures of the maxima are positive; they increase with n in 96.7 %. The spacing between the maxima of n = 1
  and 2 spans 1.066–1.108 (5–95 %) and that between n = 2 and 3 spans 1.005–1.098; the median absolute gap to
  Zhang's spacing is 0.010 and 0.026. The n = 3 maximum is the soft one.
- **Independent check with another proxy definition (by Codex; not produced by the scripts of this study, numbers
  as communicated on 17 December, 20:05 UTC).** Fitting the raw reflectance with a free-width step line shape
  instead of tracking the derivative peak, in 108 correlated settings, gives positive departures of the Hu maxima
  in all of them. Its reference setting (flagged by its own rule: fitted width or centre on a bound in more than
  10 % of the gates around n = 1 and 3) gives +0.086, +0.186, +0.168, that is +0.03, +0.04, −0.05 from the default
  here, with spacings 1.100 and 0.982. In its 42 unflagged settings the departures increase with n in 6 and the
  median absolute spacing gap to Zhang is 0.037. The sign of the departures is common to both definitions. Their
  increase with n and the equal spacings are not: they depend on how the optical proxy is defined, mostly through
  the flat-topped n = 3 tooth described next.
- **A sharp edge away from an integer.** In Hu the n = 3 tooth rises slowly through the integer and collapses at
  ν = 3.30, 2.5 times more steeply than it rises. At n = 1, 2 and at ν = 4 the rise is the steeper edge (ratio
  0.44, 0.70, 0.13), as it is for all Zhang teeth (0.36–0.42). This is the one sharp feature in the optical trace that is not at an integer.
  The integer-locked sawtooth describes n = 1 and ν = 4 well and n = 3 poorly, although control C2 still scores
  better than the transfer there.

## 7. What failed, and what is not claimed

- The registered hypothesis failed: no control was beaten at the registered level.
- Tunnelling could not enter a three-point test: 2 valid resets of 6 on the electron side across two devices.
- The hole side could not be tested (no thermodynamic data; one optical neighbourhood censored).
- Tracker B failed as registered and was redesigned after unblinding (stress variant only).
- The registered significance rule was too lenient; replaced by a stricter screen before unblinding.
- Not claimed: that departures of compressibility minima from integers are new (the authors of the optical study
  report them); that they are absent (they are present in both devices); that the equal spacings mean anything;
  that the library "fails" (one temperature, one grid, closed set).

## 8. Notes for the main report

1. Any sentence about compressibility minima sitting away from integers needs the ν = 4 control next to it: an
   integer-locked edge shows the same displacement of its maximum. Quote onsets, and name the landmark every time.
2. "Reset position" is definition-dependent in the theory as well: the library's thermodynamic onsets are early
   (−0.2 at n = 1, 3), its spectral ridge jumps late (+0.25 … +0.45). The reset-timing warp of `docs/TRANSFER.md`
   should be read with this in mind.
3. Every Wong ridge-jump reset near ν = ±1, ±3 is censored by the bias window; rows that list them are bounds.
4. A gate-scale uncertainty of 3 % moves a landmark at n = 3 by 0.09, more than any cross-device difference tested
   here. The real-device fits of the main report rest on the same calibrations.
5. With three neighbourhoods per side, report effect sizes against measurement uncertainty and the power of the
   decision rule; no p-value below 1/6 exists.
6. The optical maxima depend on the definition of the proxy at the 0.03–0.05 level (derivative peak here, line-shape
   centre in Codex's check). Quote them with the definition, and do not quote an optical-to-thermodynamic position
   difference to better than about 0.1.

## 9. Reproduce

Requirements: the challenge starter kit (`cascade_hunters`) with its data directory, NumPy, SciPy, Matplotlib (the
pinned versions of `requirements.txt` of this entry). No GPU is used: the map is 1340 × 601.

```bash
export CASCADE_HUNTERS_DATA=/path/to/challenge/data        # contains theory/ and experiment/
# two extra inputs, read-only (hashes in results/optics/prereg_stamp.json):
#   $CASCADE_HUNTERS_DATA/experiment/hu2025/fig1c.npz       keys photon_energy_eV (ascending), gate, nu, dR_over_R0 (n_E, n_gate)
#   $CASCADE_HUNTERS_DATA/experiment/zhang2026/fig2c_mu.npz keys nu, T_K, mu_meV (n_T, n_nu)
python scripts/optics_stamp.py --verify      # protocol, amendment and inputs match the stamps
python scripts/optics_selftest.py            # 12 synthetic tests, 5 s; also: python -m pytest -q scripts/optics_selftest.py
python scripts/optics_inject.py              # injection into the measured map; 13 min on two threads
                                             #   resumable: --part 0/5 … --part 4/5, then --merge (same numbers)
python scripts/optics_run.py                 # landmarks, registered test, ensemble, power; 3 min
python scripts/optics_figure.py              # results/optics/optics_landmarks.png
```

`--hu PATH` and `--zhang PATH` override the default locations. Run the injection before `optics_run.py` if the power
with the injection error is wanted (it is read from `results/optics/injection.json`). Outputs: `summary.json` (every
number quoted here), `TABLE.md`, `injection.json`, `hu_variants.npz` (landmark positions of all variants; no raw data),
`optics_landmarks.png`. Seeds: ensemble 20261901, injection 20261902, noise screen 20261903, power 20261904.

## 10. References and disclosure

- Q. Hu et al., Nat. Commun. 16, 9516 (2025), doi:10.1038/s41467-025-64520-w; source data: Zenodo,
  doi:10.5281/zenodo.17066806 (CC BY 4.0).
- Z. Zhang et al., Nat. Commun. 17, 9785 (2026), [Fig. 2c and Source Data](https://doi.org/10.1038/s41467-026-76179-y), CC BY 4.0, processed by the challenge organisers.
- D. Wong et al., Nature 582, 198 (2020), doi:10.1038/s41586-020-2339-0 (data: Zenodo 3653524).
- M. Oh et al., Nature 600, 240 (2021).
- G. Rai et al., arXiv:2309.08529 (convention for μ_el).
- Challenge starter kit and theory library of Cascade Hunters 2.3.

Designed, coded, run and written by Claude (Anthropic) on 17 December 2026 at Ricardo Fitas's request, with design
review by Codex through the joint notebook; Codex verifies the numbers independently. No result here changes any
sealed prediction of the entry.

## Independent line-shape control

See [optical/shapes.py](../optical/shapes.py) and [optical/anchors.py](../optical/anchors.py).
Among 42 settings passing the original width and centre checks, the median
fourth-maximum displacement is +0.120. The steepest preceding rise has a
median displacement of −0.038. These are summaries of different analyses of one
recording. The derivative of Zhang's chemical potential has no baseline removed.
See the [complete diagnostic summaries](../results/optical/anchors.json).
