# PREREG_OPTICS — do cascade landmark positions coincide across modalities beyond integer filling?

Registered before any reflectance value of Hu et al. Fig. 1c was read. The stamp (`prereg_stamp.json`: sha256 of this
file, lab `date -u`, input hashes) is written before the first line of code touches the `dR_over_R0` matrix.
This is an exploratory, post-seal Task 1 feature study. It changes no prediction, estimates no twist angle and uses
no published twist angle. It is a local, self-imposed registration, not an independent preregistration.

## 0. What was already known when this was written (honest blinding status)

- **Hu 2025 (blind target).** Only keys, shapes and axes of `fig1c.npz`: `photon_energy_eV` (1340; 1.73779–1.80881 eV,
  step about 0.053 meV), `gate` (601; −6…6 V, 0.02 V), `nu` (601; −5.646…5.609, step 0.01876), `dR_over_R0`
  (1340 × 601, all finite). No intensity statistic other than the finite count. Codex's summary of the authors'
  MATLAB processing (joint notebook, 19:03 UTC). From the article abstract (memory): the compressibility minima of
  the zero-field cascade deviate from the nearby integer fillings by Δν. No numerical Δν of the article is used.
- **Zhang 2026 (not blind).** μ(ν) at 16 temperatures was inspected on a 0.1 grid. Eyeball at 4.6 K: μ minima near
  ν = 1.0, 2.0, 3.0; steepest rises near 1.15, 2.25, 3.2. The Zhang extraction below is nevertheless fixed here.
- **Tunnelling (not blind).** The registered landmark table of the main entry (`results/real/features.json`).
- **Theory (not blind).** LMF μ_el of 7 of the 86 IPT library members was printed (resets at or before integers).

## 1. Quantities kept distinct

| symbol | modality | what is measured | landmark used |
|---|---|---|---|
| ΔE(ν) | optical proxy (Hu, 1.7 K, B = 0) | shift of the sensor exciton resonance from a smooth reference | maximum / steepest rise |
| dμ/dν | thermodynamic (Zhang, 4.6 K) | derivative of the measured chemical potential (inverse compressibility up to e²) | maximum / steepest rise |
| ridge jump | tunnelling dI/dV (Oh 0.25 K, Wong 6 K) | filling where the strongest low-bias peak jumps by ≥ 8 meV | registered "reset" |
| μ_el, A(ω) | theory (IPT library 11.6 K; CT-QMC point) | same definitions applied to model output | same |

No modality is fitted as another: no gain, offset or shape of one signal is regressed on another. Only landmark
**positions in filling units** are compared.

## 2. Assumptions and expected sign

- A1 (proxy monotonicity). ΔE increases monotonically as the electronic compressibility of the graphene decreases
  (less screening → blue-shifted, stronger excited exciton). Positions of extrema are invariant under any monotone
  map; positions of steepest rise are not. Hence the **maximum** is the primary landmark.
- A2 (calibration). The supplied filling axes are linear in gate. Their error is modelled as ν' = (1 + b) ν + a.
  Nominal prior: a ~ U(±0.02), b ~ U(±0.01), independent per device. Pessimistic: U(±0.05), U(±0.03).
  The landmark of the truly filling-locked states (ν = 0, ±4), extracted with the same code, is an empirical check;
  if any valid anchor departs by more than 0.03 the pessimistic prior decides the verdict.
- A3 (no correction for device differences). Temperature (1.7 / 4.6 / 0.25 / 6 K), twist angle, strain, alignment and
  dielectric environment differ and are not corrected. The hypothesis under test is that positions in filling units
  nevertheless coincide.
- Departure: δ(n) = |landmark| − n for integer neighbourhood n = 1, 2, 3 of one side (positive = away from charge
  neutrality). **Expected sign: δ_M > 0** on both sides (heavy-fermion reading of the article abstract; also the sign
  seen in Zhang). An integer-locked sawtooth with symmetric broadening predicts δ_O = 0 for the onset landmark and
  δ_M = M − O > 0 for the maximum: a positive δ_M alone is therefore *not* evidence beyond integer filling.

## 3. Extraction (fixed)

**Common smoother.** Local polynomial regression of degree p (default 3), tricube weights, half-width h (default
0.10 in ν), evaluated on a uniform 0.002 grid; returns value, first and second derivative. A point needs ≥ p + 3
samples in its window and samples on both sides, else it is undefined.

**Zhang.** Input μ(ν) at the lowest temperature (4.6 K). M_Z(n) = argmax of dμ/dν over [n − 0.5, n + 0.5];
O_Z(n) = argmax of d²μ/dν² over [n − 0.5, M_Z(n)].

**Hu (approximate, independent re-implementation of the authors' steps; not their code).**
1. Fine structure: gate-mean spectrum minus its Gaussian smooth (σ = 40 samples) is subtracted from every column.
2. Each gate column: subtract its mean over 1.7378–1.750 eV (the measured part of the authors' 1.72–1.75 eV band).
3. Gaussian smoothing along energy, σ = 20 samples (window 100 / 5); D = −∂/∂E (difference in descending energy).
4. Smoothing across gates with a 3-point binomial kernel (stand-in for a 4-gate LOESS).
5. Tracker A (primary): per gate, the positive peak of D with the largest prominence inside 1.745–1.795 eV,
   refined by a 3-point parabola → E_res(g). A gate is untracked if no positive peak has prominence ≥ 4 × the
   robust noise of D (1.4826 MAD of the first differences of unsmoothed-across-gate D, divided by √2) or if E_res
   deviates from the 15-gate running median by more than 3 meV. Untracked gates are excluded, not interpolated.
6. Reference E_ref: local quadratic (tricube) over 300 gates. ΔE = E_res − E_ref.
7. M_H(n) = argmax of smoothed ΔE over |ν| ∈ [n − 0.5, n + 0.5]; O_H(n) = argmax of dΔE/d|ν| over [n − 0.5, M_H(n)].
   Electron and hole side separately.
Tracker B (stress only, or fallback): shift of the column's D against the gate-averaged, iteratively aligned
template by cross-correlation within ±8 meV. If tracker A leaves more than 25 % of the gates in 0.5 ≤ |ν| ≤ 3.5
of a side untracked, tracker B becomes primary for that side and this is reported as a deviation; if both fail the
side is declared insufficient.

**Tunnelling.** Registered `default` reset of the wide scan of each device (Wong `fig1c_low_res`, Oh `fig1c`; one
scan per device). Valid only if found in ≥ 7 of the 9 registered extraction variants and neither ridge value
adjacent to the jump lies within 1 meV of the energy-window bound; otherwise *unstable* or *censored*.

**Theory.** μ_el = μ − W_AV f − V c with f = 8(n_f − ½), c = ν − f (symmetric LMF convention of the collaboration's
chemical-potential holdout) for all 86 library members (0.1 grid, 11.6 K): M = parabola-refined maximum of the
first difference, O = parabola-refined maximum of the second difference before M. A member with a missing filling
in [n − 0.5, n + 0.5] is missing for that n. Reported as library median and range; no member is selected.
Registered CT-QMC / IPT ridge-jump resets are quoted for the tunnelling definition.

## 4. Missing, ambiguous and censored landmarks

- *censored (window edge)*: landmark within 0.02 of n ± 0.5. *censored (data edge)*: within h of the first or last
  sample.
- *missing (not significant)*: prominence of the maximum inside the window < 3 × the standard error of the smoothed
  curve (residual MAD × equivalent-kernel norm).
- *ambiguous*: a second interior local maximum with prominence ≥ 0.5 × the first. The global maximum in the window
  stays primary; the alternative is listed and enters the stress ensemble.
- Missing or censored landmarks are never imputed. Counts are reported for every table.

## 5. The one confirmatory test (electron side, n = 1, 2, 3; the only side all three modalities share)

Target: δ_M,H(n) of Hu. Error of a predictor X: e_X = mean over the three n of |δ_M,H(n) − δ̂_X(n)|.

| predictor | δ̂(n) | information used |
|---|---|---|
| **P** transfer | δ_M,Z(n) (Zhang 4.6 K) | other device, no free parameter |
| C0 integer | 0 | none |
| C1a constant, other device | mean_n δ_M,Z(n) | other device without its n-dependence |
| C1b constant, target leave-one-out | mean of δ_M,H(m), m ≠ n | the target's two other neighbourhoods |
| C2 integer-locked sawtooth | M_H(n) − O_H(n) | the target's own onset-to-maximum distance |

(The error of C2 equals |δ_O,H(n)|: it is the integer control applied to the broadening-immune onset.)

**SUPPORTED** needs all of: (a) three valid landmarks in Hu and in Zhang; (b) e_P below every control at the
default configuration; (c) P(e_P < e_C) ≥ 0.95 for each control separately in the joint uncertainty ensemble
(random extraction variant of each device × calibration draw of each device, 20 000 draws, seed 20261901);
(d) e_P ≤ 0.05 filling units.
**PARTIAL** (named, not a success): (b)–(c) hold against C0 but not against a constant or the sawtooth control →
"common-sign departures; no neighbourhood-specific coincidence shown".
**NOT SUPPORTED**: e_P ≥ e_C0 at default or P(e_P < e_C0) < 0.95.
**INSUFFICIENT**: (a) fails, or the injection test (Section 7) gives an RMSE of M above 0.05 at unit amplitude.

Three neighbourhoods allow no sample-based significance (a label permutation cannot go below p = 1/6). The verdict
therefore rests on effect sizes against measurement uncertainty, and the **quantitative limit** is always reported:
per-landmark 1σ (extraction, calibration), and the power of rule (b)–(d) under two simulated worlds with the
measured uncertainties (truly coincident: δ_H = δ_Z; constant-only: δ_H = mean δ_Z), 20 000 draws each.

## 6. Uncertainty ensemble (extraction and gate calibration)

- Zhang: h ∈ {0.06, 0.08, 0.10, 0.125, 0.15} × p ∈ {2, 3}.
- Hu: σ_E ∈ {10, 20, 40} samples × fine-structure removal {on, off} × gate smoothing {none, 3-point, 5-point} ×
  tracker {A, B} × reference span {200, 300, 450} gates × resonance window {1.745–1.795, 1.750–1.790, 1.742–1.798} ×
  the same (h, p) grid.
- Calibration: nominal and pessimistic priors of A2, applied as δ → δ + a + b·(landmark).
- An extraction variant whose landmark is missing counts as a loss for P in (c).

## 7. Controlled injection (realism and resolution of the Hu pipeline)

- I0 (before unblinding, code validation): fully synthetic map on the real axes (dispersive resonance, FWHM 4 meV,
  smooth centre drift, column offsets, spectral ripple, white noise) with known landmark positions.
- I1 (after unblinding): the measured map with its own modulation removed by sub-pixel column shifts (−ΔE of the
  default pipeline) and a known modulation injected by column shifts: teeth with a jump at |ν| = n + δ_true and a
  linear decay, Gaussian-broadened with w ∈ {0.03, 0.06, 0.12}; δ_true drawn independently per neighbourhood from
  U(−0.2, 0.4); amplitude ∈ {0.5, 1, 2} × the measured RMS of ΔE over 0.5 ≤ |ν| ≤ 3.5; 100 realisations per cell
  (seed 20261902), real noise kept, plus a variant with added white noise at the measured level.
  Truth = position of the maximum (and steepest rise) of the injected noise-free modulation.
  Reported: detection rate, bias and RMSE of δ_M and δ_O per cell.
- I2 (null): no modulation re-injected; the rate of "valid" landmarks is the false-positive rate of Section 4.
- Zhang-like check: integer-locked broadened sawtooth dμ/dν integrated to μ on the real Zhang filling samples
  with the measured point scatter; recovery of M and O.

## 8. Secondary, descriptive only (no success claim)

Onset landmarks under the same predictors; Hu hole side and electron–hole asymmetry; anchors ν = 0, ±4;
Zhang at all 16 temperatures and the drift of δ per kelvin below 12 K (bounds the 1.7 K vs 4.6 K mismatch);
theory library envelope and theory vs Zhang at 11.46 K; tunnelling resets (valid ones only) against both.
Failed and uninformative comparisons are reported with the others.

## 9. Sources

- Q. Hu et al., Nat. Commun. 16, 9516 (2025), DOI 10.1038/s41467-025-64520-w; source data Zenodo
  DOI 10.5281/zenodo.17066806 (CC BY 4.0), Fig. 1c.
- Zhang et al. (2026), Fig. 2c chemical potential, as supplied by the challenge organisers (temperatures inferred
  from figure colours by the organisers).
- Wong et al., Nature 582, 198 (2020) and Oh et al., Nature 600, 240 (2021): tunnelling scans as supplied by the
  challenge; landmarks from this entry's registered feature table.
- Theory: challenge IPT library (86 members) and CT-QMC reference; LMF convention after Rai et al.,
  arXiv:2309.08529 (Supplement, Eq. 97) as implemented by Codex for the collaboration.
