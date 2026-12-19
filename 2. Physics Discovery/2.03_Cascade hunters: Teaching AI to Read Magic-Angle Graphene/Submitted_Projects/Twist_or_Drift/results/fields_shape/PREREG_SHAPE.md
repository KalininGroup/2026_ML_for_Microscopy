# Protocol — do orbital Hartree–Fock fields improve the *shape* of the IPT spectrum?

Registered on 17 December 2026 (UTC time of the stamp in `prereg_stamp.json`, taken with `date -u` in the lab).
Post-seal diagnostic. No prediction table is read or changed, no angle is estimated, nothing is submitted.

## 1. Question and scope

At the single parameter point (1.05°, ε = 6, w0/w1 = 0.8), which the IPT solver and the two supplied CT-QMC cascades
nominally share, Codex found that replacing the averaged Hartree field (LMF) by the orbital-dependent Hartree–Fock
field (HF) or by HF plus the nearest-neighbour Hartree shift (HF2) lowers the distance to the CT-QMC spectrum at
11.6 K by a small, processing-dependent amount (0.010 and 0.014 in total variation on 34 rows).

**Question.** Do HF or HF2 bring the spectrum closer *in shape* to the conditional CT-QMC reference, beyond what a
change of reset timing (a monotone re-labelling of the filling axis between integers) or of the energy origin (a rigid
shift) can do? The test temperature is 46.4 K; everything that is learned is learned at 11.6 K or without the reference.

**Scope.** One material point, one solver family, two temperatures, one reference per temperature. The CT-QMC tables
are a conditional reference (their own Hamiltonian, the LMF convention, analytic continuation); they are not the true
material. A verdict here says nothing about measured devices, other parameters or other observables.

## 2. What has been seen and what has not

Seen before this protocol: CT-QMC at 11.6 K and 46.4 K; LMF at 11.6 K and 46.4 K (transfer study); HF and HF2 at
11.6 K, including Codex's `conditional.json`; the controls of Section 7 (built from LMF only); the training-temperature
preview `train_preview.json` (HF, HF2 at 11.6 K, with 11.6 K data standing in for the test temperature).
Preview values at 11.6 K (32 rows): anchored gain HF +0.017, HF2 +0.014; reference-free shape part +0.009 / +0.014;
row-profiled +0.018 / +0.007; in-sample calibrated +0.016 / +0.039; signs differ between integer intervals.

**Not seen:** any file of the HF and HF2 runs at 46.4 K (and of the optional 6 K / 23.2 K orbital runs). Their folders
were first seen in a directory listing of the shared read-only area at 20:51:04Z; only the folder names were listed. `fields_collect.py`
refuses to copy them before the stamp, and no other script reads outside `results/fields_shape/inputs`.

Forecast recorded before unblinding (not a criterion): neither scheme reaches SHAPE GAIN at 46.4 K; HF2 is the more
likely to be INCONCLUSIVE because its difference from LMF is large (TV 0.25 between the schemes at 11.6 K) and
changes sign between intervals.

## 3. Processing (matched temperature, support, smoothing and resolution)

- Total spectrum A_f + κ A_c, κ = 1, on the solver's native 0.25 meV grid; Gaussian smoothing σ = 1.5 meV; window
  |ω| ≤ 40 meV; each row normalised to unit area on the window. Cost of a row = total variation (TV) to the CT-QMC
  row of the **same temperature** and filling, smoothed with the same σ on its own grid (0.5 meV at 11.6 K, 0.25 meV at
  46.4 K) and sampled linearly on the 0.25 meV window. This is Codex's "main" metric (reproduced at 11.6 K to 1.2e-3).
- CT-QMC rows are sorted together with their spectra (corrected ordering) and interpolated linearly in occupation to
  the target fillings (never across more than 0.1).
- Fillings are the solver's own occupations. Targets: ν = 0.0, 0.1, …, 3.5.
- **Row set (missingness).** A target is used only if all six runs (LMF, HF, HF2 × 11.6 K, 46.4 K) converged at it and
  both CT-QMC tables cover it. The same rows are used for every scheme, temperature and estimand. Unconverged rows are
  never filled in for a comparison; they are listed. Interpolation between converged rows (gap ≤ 0.2) is used only for
  the source of a reset-timing warp; if a warped source is not available the row falls back to its unwarped spectrum
  and is counted. Fewer than 24 common rows → INSUFFICIENT SUPPORT, no other verdict.
- **Energy shifts are exact.** A shift is an integer number of native samples; no solver spectrum is interpolated in
  energy, so no displacement can smooth a spectrum on the side.

## 4. Estimands (test temperature 46.4 K; S ∈ {HF, HF2}; costs are means over the common rows)

Displacement family D: reset-timing warp of the fractional filling, piecewise linear through (0,0), (¼,q1), (¾,q2),
(1,1), identical in every integer interval, q1 ∈ [0.05, 0.60], q2 ∈ [0.40, 0.95], q2 − q1 ≥ 0.05, on a 0.05 lattice;
plus one rigid energy shift d ∈ [−10, 10] meV on the 0.25 meV lattice. Fits are exhaustive searches of this lattice
(deterministic; ties go to the map closest to the identity).

- `anch` = c0(LMF) − c0(S): the anchored gain (Codex's comparison). Descriptive.
- **A. `cal`** = cA(LMF) − cA(S). For each scheme a map m_S ∈ D is fitted at 11.6 K (scheme at 11.6 K against CT-QMC at
  11.6 K), frozen, and applied to the scheme's 46.4 K spectra; cA is the cost against CT-QMC at 46.4 K. Each scheme gets
  the same family, refitted on training data only.
- **B. `shape`** = c0(D_S) − c0(S), where the displacement-only surrogate D_S = LMF∘m is LMF at 46.4 K moved by the map
  m ∈ D that brings it closest (same TV) to scheme S at 46.4 K. The fit never sees a CT-QMC table. Exact split:
  `anch` = `disp` + `shape`, with `disp` = c0(LMF) − c0(D_S).
- **C. `prof`** = c1(LMF) − c1(S), where c1 is the row-wise translation-profiled cost: for every row the minimum of the
  TV over rigid shifts |d| ≤ 10 meV of the scheme's spectrum. A property of the metric, identical for every scheme.

Secondary, reported, not in the rule: `prof_transfer` (row shifts learned at 11.6 K, applied at 46.4 K: no leakage);
`self` (self-centred TV: every spectrum, scheme or reference, is re-centred on its own windowed median, no
cross-optimisation; exactly translation-invariant); `shape_transfer` / `disp_transfer` (surrogate map learned at
11.6 K); `ctrl` = cA(LMF) − c0(S) (uncalibrated orbital scheme against the calibrated simple control);
`cal_oracle_leaky` (maps refitted on the 46.4 K reference; a leaky bound, labelled, never used for a verdict); all
estimands at 11.6 K (in-sample for A).

## 5. Decision rule (per scheme)

Thresholds: material G = 0.02 TV, negligible N = 0.01 TV. Reasons: the particle–hole self-inconsistency of the CT-QMC
tables under this metric is 0.013 (11.6 K) and 0.020 (46.4 K, 31 rows); 0.02 is 6 % of the LMF cost and one tenth of
the temperature change of the reference (0.196); the known-answer controls resolve 0.02.

1. **SHAPE GAIN** iff `cal`, `shape` and `prof` are all ≥ G, and each is positive in all but at most one
   integer-interval block ([0,1), [1,2), [2,3), [3,3.5]).
2. **SHAPE LOSS** iff all three are ≤ −G.
3. otherwise **NO SHAPE GAIN BEYOND DISPLACEMENT** iff `shape` < N. (`shape` is the only estimand that the controls
   show to be exactly blind to both displacements; `cal` and `prof` are reported with it and any value ≥ G is flagged.)
4. otherwise **INCONCLUSIVE**.

Answer to the question: yes for a scheme only under 1; no under 2 or 3; undetermined under 4 or INSUFFICIENT SUPPORT.
The rule is applied once, to the primary configuration. Sensitivities are reported with the same rule and the number
that agree; they cannot change the verdict.

## 6. No-leakage rule

(a) Every parameter of estimand A is fitted on 11.6 K data only. (b) The 46.4 K CT-QMC table is used only to evaluate
frozen spectra; it enters no fit and no choice of family, metric, rows or threshold (the row set depends on its
occupation grid only). (c) The surrogates of B are fitted scheme-to-scheme; the fitting function receives no reference.
(d) The translation profile of C is optimised against the tested row by construction; it is a metric applied
identically to all schemes, and its no-leak variant `prof_transfer` is reported beside it. (e) Thresholds, families,
lattices, controls and sensitivities are fixed by this file and by the stamped code.

## 7. Known-answer controls (run before the stamp; `selftest.json`)

Pseudo-schemes built from LMF at both temperatures by the same construction, analysed by the same code as HF/HF2:
NULL (LMF itself); SHIFT (+3 meV rigid shift); TIME (timing warp (0.35, 0.80)); SHIFT+TIME; MIX (15 % admixture of the
CT-QMC reference: a true shape gain of exactly 0.15 × the LMF cost); SHIFT+MIX (−3 meV); ANTIMIX (−15 %: a true loss);
BROAD (3 meV extra Gaussian broadening: a shape change without displacement); MIX06 (6 % admixture, a gain at the
threshold, recorded only).

Required: every benefit of NULL is zero; for SHIFT the profile is exact when its range moves with the spectrum, the
surrogate recovers (+3 meV, identity) with zero `shape`, `cal` and `self` are zero; for TIME and SHIFT+TIME the
surrogate recovers the planted timing with |`shape`| < 1e-4; the three displacement-only schemes get NO SHAPE GAIN
BEYOND DISPLACEMENT; MIX, SHIFT+MIX and BROAD get SHAPE GAIN; ANTIMIX gets SHAPE LOSS; MIX has zero `disp`.

History, kept on purpose. The first draft of the controls (20:45Z, 11 of 18 passed) showed four things that changed
this protocol *before* any 46.4 K orbital file was read: (i) with a fixed ±10 meV range the translation profile is
exact only for interior minima (range-limit effect up to 0.004 for a 3 meV shift at 46.4 K); (ii) a self-centred
metric started at ω = 0 is not translation-invariant — it now starts at the row maximum; (iii) `cal` and `prof` are
not blind to a pure timing change (spurious +0.012 and +0.015 for the planted warp), only `shape` is — hence rule 3;
(iv) the surrogate absorbs 35–43 % of the gain of a pure broadening, so `shape` is a conservative (lower) estimate
of a broadening-like gain and `anch` an upper one. A gain exactly at the threshold (MIX06) is not guaranteed to be
called SHAPE GAIN by the three-way rule; a clear call needs roughly 0.025 or more.

## 8. Sensitivity analyses (same rule; reported with failures)

κ = 0.5 and 2; window ±75 meV; no smoothing and σ = 3 meV; rows allowed to be interpolated across one missing solve;
families: warp only, shift only, warp + sawtooth shift (shift linear in the fractional filling), nearest-row timing
(no mixing of neighbouring rows); Wasserstein-1 instead of TV (meV; thresholds are not defined for it, signs and
ratios to the LMF cost are reported); profile range ±5 and ±20 meV. Optional, descriptive, reference-free: the
fraction of the scheme-to-scheme distance removed by the best displacement map at 6, 11.6, 23.2 and 46.4 K.

## 9. Reporting scales

Every benefit is also given as a fraction of (i) the uncalibrated LMF cost at 46.4 K ("original LMF"), (ii) the
temperature change of the CT-QMC reference between 11.6 K and 46.4 K (0.196 on 33 rows) and of LMF (0.216), computed
on the same rows, and (iii) the particle–hole self-inconsistency of the reference. For context only: the transfer
study lowered the LMF cost by 21 % with a four-parameter correction and reached 0.175 by reusing the reference.

## 10. Uncertainty

One material and strongly dependent rows: no population interval is claimed. Reported: block means (4 intervals),
the leave-one-block-out range, the number of rows with a positive difference, and a circular moving-block bootstrap
of the row mean (blocks of 5 rows, 2000 draws, seed 20262001), all descriptive.

## 11. What will not be done

No relaxation or refit of any solver; no correction optimised on the tested reference enters a verdict; no change of
thresholds, rows or families after the stamp; no statement that a CT-QMC table is the true material; no use of the
measured scans. Deviations, failed checks and interventions are logged in `docs/SHAPE.md`.
