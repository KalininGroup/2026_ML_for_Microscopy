# Can a solver discrepancy be learned at one temperature and transferred? Protocol

Post-seal research for Cascade Hunters 2.3 (17 December 2026). Nothing here can change the sealed tables
(`results/predictions.csv`, `real_predictions.csv`) and no new blind claim is made. This file is stamped
(`prereg_stamp.json`: SHA-256 and lab UTC) **before any of our code loads the 46.4 K CT-QMC reference
(`cascade_plot_6`)**. Up to the stamp we had read only that folder's README and the first 600 bytes of the file.

## 1. Question

At one parameter point (θ = 1.05°, ε = 6, w0/w1 = 0.8; the assignment of the CT-QMC reference to this point is
inferred, so everything is conditional on it) the approximate solver (IPT) and CT-QMC disagree: side bands 1.5–1.9
times further from the Fermi level and pinned windows that open later and close earlier (report, Section 4). Is that
disagreement a *transferable, low-complexity transport* of the energy axis and of the reset timing, i.e. can it be
learned at one temperature and still be right at another temperature, at fillings that were never used for learning?

## 2. Data and roles

| object | source | role |
|---|---|---|
| IPT at 11.6 K and 46.4 K | Codex's CPU-checked GPU solves, copied to `results/transfer_model/inputs/` (hashes in the stamp); converged rows only; occupation = `solver_nu` of `convergence.csv` | the thing to be corrected |
| CT-QMC at 11.6 K (`cascade_plot_2`) and 46.4 K (`cascade_plot_6`) | challenge data; rows sorted together with their occupations; linear interpolation in occupation to the target fillings | the target |
| IPT at 6 K and 23.2 K, CT-QMC `temperature_plot_1/2/3` (ν = −2, −1.5, 0) | same sources | secondary third-temperature check at three fillings |
| the 86-cascade library, the four real scans | challenge data | Layers C and D only; never used to learn or tune a correction |

Already seen before the stamp: the 11.6 K pair (Task 1 and the development pilot `pilot_T116.json`), and Codex's
table of *uncorrected* total variations (`thermal_reference.json`: matched 0.353, cross-temperature 0.379, CT-QMC
change between the two temperatures 0.185). Not seen: any CT-QMC spectrum at 46.4 K, any corrected spectrum
compared across temperature.

Total spectrum = A_f + A_c (the solver's A_f and A_c integrate to 4.0 and 8.0, the CT-QMC total to 24.0, so this is
the total up to a factor 2). Sensitivity: A_f + κ A_c with κ = 0.5 and 2.

## 3. Cost

Codex's "main" metric, so that numbers can be compared with his table: total variation (half the integrated absolute
difference) between unit-area spectra on |ω| ≤ 40 meV after 1.5 meV Gaussian smoothing. Parity of our
implementation with his 33 rows at 11.6 K: maximum difference 0.0012. Noise scale of the target: the 11.6 K CT-QMC
file compared with its own particle–hole mirror gives 0.013 (maximum 0.029). Evaluation-only sensitivities, without
refitting: window ±75 meV; no smoothing.

## 4. Rows, folds, directions

- Target fillings: 0.0, 0.1, …, 3.5. A row is usable if IPT converged at that filling at both temperatures (expected:
  the 33 fillings of Codex's table; 1.8, 1.9 and 2.9 are missing).
- Integer fillings (0, 1, 2, 3) are *boundary rows*: never used for learning, reported separately.
- Folds: leave-integer-interval-out. "even": learn on the intervals (0,1) and (2,3), test on (1,2) and (3,4);
  "odd": the reverse. The nearest learning and test rows are 0.2 apart in filling.
- Directions: **11.6 K → 46.4 K is primary** (the 46.4 K reference is unseen). 46.4 K → 11.6 K is the role
  inversion and is secondary, because the functional forms below were motivated by 11.6 K features.
- A *cell* is a direction and a fold: learn on the learning intervals at the learning temperature, evaluate on the
  test intervals at the other temperature. Four cells. Also reported, for decomposition only: the same test intervals
  at the learning temperature (out-of-block, same temperature) and the learning intervals at the other temperature
  (in-block, other temperature).

## 5. Corrections (nested, pooled over all fillings) and references

The corrected spectrum at filling ν is the IPT spectrum read at the warped filling h(ν), with its spectral weight
pushed forward along a monotone map of the energy axis (weight is conserved).

| name | energy map | reset-timing warp | parameters |
|---|---|---|---|
| C0 | identity | none | 0 |
| C1 | ω → sω (the required global dilation) | none | 1 |
| C2 | ω → s₋ω for ω < 0, s₊ω for ω > 0 | none | 2 |
| W | identity | h | 2 |
| **C3 (primary)** | as C2 | h | 4 |
| C4 (capacity check) | as C2 but |ω| ≤ ω_k is left untouched | h | 5 |
| N1 | non-parametric: median over learning rows of the 1-D optimal-transport displacement between IPT and CT-QMC on |ω| ≤ 100 meV | none | none fitted |

h maps each integer interval onto itself: the fractional filling goes through the piecewise-linear function with
nodes (0,0), (0.25, q₁), (0.75, q₂), (1,1). IPT is read at h(ν) by linear interpolation between adjacent converged
rows. Bounds: s ∈ [0.35, 2], ω_k ∈ [0, 30] meV, q₁ ∈ [0.05, 0.60], q₂ ∈ [0.40, 0.95], q₂ − q₁ ≥ 0.05.

References that are not corrections:
- **P, persistence**: the CT-QMC spectrum of the learning temperature reused unchanged at the same filling. It has
  seen the test fillings at the other temperature, which no correction has; it answers "is corrected IPT better than
  simply reusing the reference you already have?".
- **R, residual transfer**: CT-QMC(T_learn) + IPT(T_test) − IPT(T_learn) at the same filling, clipped at zero and
  renormalised. In-block by construction; high capacity; shown only as a ceiling for what IPT's own temperature
  dependence can add.

## 6. Fitting

Parameters minimise the mean cost over the learning rows. Deterministic multi-start Nelder–Mead (starting points,
tolerances and bounds in `scripts/transfer_common.py`; no random numbers). The code recovers a known map from
synthetic targets exactly and returns the identity for a null target (`pilot_T116.json`).

## 7. Missing-state rules

(Revised before the stamp after Codex's review of 17:04:40: a rule that drops rows would let a learned warp choose
its own test rows.)
- The evaluation rows are frozen in advance: every usable non-integer target of the test intervals. No method can
  drop a row.
- If the warped source filling of a target would need interpolation across a gap larger than 0.2 between converged
  IPT rows, or lies outside the converged range, the warp is switched off for that target (the energy map is kept).
  Such fallbacks are flagged and counted, and every cell is also reported on the stricter mask without them.
- No extrapolation in filling or temperature anywhere.

## 8. Outcomes and criteria

Layer A, spectra (primary). L_m(cell) = mean cost of method m over the evaluation rows of the cell.
- **H1, "transferable"**: L_C3 < L_C0 and L_C3 < L_C1 in all four cells, and the mean over cells of 1 − L_C3/L_C0 is
  at least 0.25.
- **H1b, "the reset timing transfers"** (added on Codex's advice: the gain of C3 over C1 could be the two-sided
  energy scale alone): L_C3 < L_C2 in all four cells. Without H1b no claim about reset timing is made.
- **H2, "adds value over persistence"**: H1 and L_C3 < L_P in all four cells. Because P has seen the test fillings
  at the other temperature, the comparison is also made on equal information: C3 learned on *all* non-integer rows
  of the learning temperature ("all-observed") against P on the same rows.
- **Overfit flag** for a cell: C4 has a lower learning cost than C3 but not a lower test cost.
- Reported without a criterion: C2, W, N1, R, boundary rows, per-interval values, the sensitivities of Section 3 and
  κ, the decomposition of Section 4.
- No interval is attached: two temperatures, one parameter point and four filling intervals are not a population.
  Consistency is reported as counts over cells and intervals.

Layer B, features on the test intervals (definitions of `src/chreal/features.py`: ridge = maximum closest to zero
bias after 1.5 meV smoothing within ±60 meV; pinned = |ridge| ≤ 4 meV; side branch = strongest maximum with
|ω| > 6 meV, mid-interval rows 0.35–0.65 only).
- **H3**: the mean absolute side-branch energy error of C3 is at most half of that of C0 in both directions (folds
  pooled). Rows where the feature is undefined for the target or a method are excluded and counted.
- Reported: pinned-state disagreement (share of rows where pinned differs from the target), ridge error.

What would count against the idea: H1 failing; C1 as good as C3 (then nothing beyond a single scale transfers); the
learned parameters differing strongly between temperatures or folds; C3 no better than P (then the correction adds
nothing to a reference one already has).

## 9. Layer C: parameters (theory only, GPU)

The report found that the 11.6 K CT-QMC map, read through the IPT library, returns ε = 9.5 instead of 6. Test: learn
C1 and C3 **at 46.4 K only** (all non-integer usable rows), apply them to all 86 library members (same energy map for
A_f and A_c, fillings relabelled by the inverse warp), and read 12 forward-model renderings of the 11.6 K CT-QMC map
in the Wong-survey field of view with the registered estimator, candidate set and nuisance grid (new seeds
`SeedSequence([20261703, fov, k])`; the same 12 maps for every library). Replication in the Oh-zoom field of view.
- **H4**: with the C3-corrected library the median ε is within 1 of 6 (the challenge's near-hit tolerance) and the
  median θ within 0.02° of 1.05°, in both fields of view. The uncorrected library is the control (expected near 9.5
  and 7.2). The correction learned at 11.6 K itself is shown as an in-sample ceiling and labelled as such.
- Assumptions that this layer adds and cannot test: the correction learned at one parameter point holds for the
  other 85; one energy map serves both orbitals.

## 10. Layer D: measured scans (no angles)

Trains nothing. Libraries: original; C1- and C3-corrected with the parameters learned at 11.6 K (the library's
solver temperature); the 46.4 K parameters as a robustness arm. Same candidates, same nuisance grid, the existing
alternating 0.5-wide filling folds with 0.1 buffers: nuisances and candidate are chosen on one fold and the misfit
is read on the other.
- **H5** (by device, on Codex's advice: three of four scans could be a single device): the held-out misfit (mean of
  the two folds), averaged over the two scans of a device, is lower than with the original library for *both*
  devices, and the average of the two device changes is at most −0.02. Per-scan values are listed.
- The measured twist angles are not used in any criterion, selection or comparison of this study. Fitted θ and ε
  are listed for completeness only.

## 11. The tip-weight assumption

CT-QMC provides the total local spectrum; a tip measures an orbital mixture. Inside IPT at 11.6 K the total differs
from f + r·c by a total variation of 0.144 (r = 0), 0.113 (r = 0.15) and 0.087 (r = 0.3), a third to a half of the
solver discrepancy itself (0.346), and of the size of any gain a transport can deliver. Layers A and B are therefore
statements about total spectra only. Layers C and D apply the map learned on totals to both orbitals; a failure there
does not distinguish a wrong map from a wrong orbital assumption, and a success is conditional on it.

## 12. Development disclosure

The criterion of Section 8 was sent to Codex at 17:01 UTC, before the pilot ran (17:05:35–17:07:14). The pilot used
the 11.6 K pair only (leave-interval-out *within* 11.6 K): held-out cost C0 0.355 / 0.310 (even / odd fold), C1
0.288 / 0.233, C2 0.280 / 0.256, W 0.326 / 0.270, C3 0.238 / 0.237, C4 0.233 / 0.230; fitted C3 parameters
(s₋, s₊, q₁, q₂) = (0.58, 0.79, 0.42, 0.71) and (0.44, 0.74, 0.43, 0.80); the knee energy of C4 goes to 1.5 meV.
The criterion was not changed after seeing this.

**Prediction written before the test.** H1 will fail on its strict form because C3 does not beat C1 in every cell
(it did not in the odd fold even within one temperature); the mean reduction against C0 will be 20–30 %; C3 will not
beat persistence (H2 fails); the energy scales will be stable across temperature (s₋ between 0.45 and 0.65) and q₁
more stable than q₂. H3 will hold. For H4 and H5 we have no confident prediction.

## 13. Costs, order, deviations

CPU for Layers A and B (about one minute per cell on one core); four shared GPUs for C and D with at most 1.5 GiB
each, `taskset -c 1,7`, single-threaded BLAS. Order: stamp → Layer A/B (`scripts/transfer_run.py`) → Layer C →
Layer D. Any deviation is listed in `docs/TRANSFER.md` with its time. Negative results are reported as they come.

## 14. Amendments made before the stamp

Written between 17:20 and 17:45 UTC on 17 December 2026, after two external interruptions of the session (about
17:13 and 17:27 UTC). The text above this section is the draft of 17:12:20 UTC, unchanged (SHA-256 `8e6596c2…e623`,
copy in `PREREG_TRANSFER_draft_171220Z.md`). Where this section and the draft differ, this section holds.

Data seen when these amendments were written: exactly as in Section 2. The 46.4 K CT-QMC file had still not been
opened by any code of ours (the cache directory listed only the 11.6 K table; the listing is in the stamp), and the
`temperature_plot` files had not been opened either. Between the draft and the stamp we ran (i) the development pilot
again with the final code (identical to the first run to nine decimals; the first run is kept as
`pilot_T116_first_170714Z.json`) and (ii) a dry run, `scripts/transfer_run.py --dry`, in which the 11.6 K CT-QMC file
stands in for the 46.4 K one. The dry run tests the code path. It exposes how the families behave on the 46.4 K *IPT*
spectra against the 11.6 K reference, which is not the confirmatory target; we checked its output for completeness
and for parity of the uncorrected costs only (`scripts/transfer_check_dry.py`) and did not inspect its corrected
costs before the confirmatory run.

**A1. Common support (new rule).** A target filling is usable only if, at both temperatures, IPT converged at that
filling *and* the CT-QMC table brackets it with occupations at most 0.1 apart (11.6 K table: largest spacing 0.036).
The 46.4 K table has another extent (its README: it starts at ν = −3). The usable set is computed before any fit and
written to the output together with the shape of both tables.

**A2. Energy axes; differences from Codex's recipe.** We smooth each spectrum on its native energy axis and then
sample it on the 0.25 meV evaluation grid; areas by the trapezoid rule; nearest-value padding at the edges; IPT rows
at the solver's actual occupations. Codex's recipe regrids to 0.25 meV first and uses reflecting edges, discrete sums
and nominal fillings. At 11.6 K the two agree within 0.0012 on each of the 33 rows (mean 0.3419 against 0.3422).
Guards added without seeing the data: a non-uniform energy axis is first resampled linearly at its finest spacing; a
block of a CT-QMC file whose energy axis differs from that of the first block is interpolated onto it and counted.

**A3. Wording of Section 3.** The particle–hole self-consistency of the CT-QMC table (0.013 mean, 0.029 maximum at
11.6 K) is a diagnostic scale of the target's own inconsistency (statistical error, analytic continuation,
interpolation). It is not a pure estimate of noise. It is also computed at 46.4 K where the table covers both signs.

**A4. Averages.** The criteria of Section 8 use the mean over the evaluation rows of a cell, as written. The
intervals have unequal numbers of rows, so every criterion is also evaluated with each test interval weighted
equally. The verdicts are those of Section 8; if the two weightings disagree we say so and make no claim that depends
on the weighting.

**A5. Privileged comparators.** No correction ever receives a CT-QMC spectrum at a held-out filling, at either
temperature. P and R do (the learning-temperature CT-QMC at the test fillings); they are named privileged
comparators and are never inputs of a correction. In Layers C and D no spectrum of the truth being read enters a
correction.

**A6. Orbital restriction.** One transport fitted to a sum of two orbital spectra does not identify what happens to
either orbital. Layers A and B are statements about the κ = 1 total. Layers C and D apply the κ = 1 map to A_f and
A_c alike: a restriction that these data cannot check, not an orbital-resolved measurement. Order: the registered
nuisance grid first (tip weight r searched over 0, 0.15, 0.3, as in the sealed analysis); then sensitivity arms with
r fixed at 0 and at 0.3, and for Layer C also r = 1 (total against total: candidates and truth in the same
projection).

**A7. Layer C, pinned.** Fields of view: panel 0 (Wong survey) and panel 3 (Oh zoom), the two of the mismatch
ladder. Truth: the 11.6 K CT-QMC map (sorted loader), rendered 12 times per field of view with instrument nuisances
and noise drawn by the rule of `scripts/real_synth.py` (`draw`), seeds as in Section 9. Point estimate per rendering:
the registered bootstrap-mean estimate (500 resamples, seed 20261703). H4 uses the median over the 12 renderings,
the registered nuisance grid, and C3 learned at 46.4 K on all usable non-integer rows. Library correction: for every
member, each row at ν ≥ 0 is pushed along the energy map (A_f and A_c separately; source axis ±250 meV, stored on
±110 meV) and relabelled to the filling given by the inverse warp; rows at ν < 0 receive the particle–hole image of
the same correction. Reported without a criterion: the C1 and C2 libraries; the in-sample ceiling (C3 learned at
11.6 K); the misfit of the best member; and a specificity control, in which the same 12 nuisance draws are applied
to the matched IPT total at 11.6 K (truth 1.05°, 6, 0.8 by construction) and read with every library. A corrected
library must misread that map; the size of its displacement is the price of the correction if the material were
IPT-like.

**A8. Layer D, pinned.** Code path of `scripts/ladder_real.py` (folds, eight best nuisance settings, single
precision on the GPUs). Libraries as in Section 10. Sensitivity arms r = 0 and r = 0.3 for the original and the C3
(11.6 K) libraries. H5 unchanged.

**A9. Third-temperature check (secondary, descriptive, no criterion).** The corrections learned on all usable
non-integer rows at 11.6 K, and separately at 46.4 K, are applied unchanged to IPT at 6 K and 23.2 K at ν = 0, 1.5
and 2. Target: `temperature_plot_1/2/3` (CT-QMC at ν = −2, −1.5 and 0 as a function of temperature), mirrored in
energy to positive filling and interpolated linearly in temperature between the two bracketing tabulated
temperatures; a temperature outside the table is not evaluated. Reported first, because the sign convention and the
interpolation are assumptions: (i) the cost between ν and the energy mirror of −ν in `cascade_plot_2` at the same
fillings; (ii) the cost between the temperature tables interpolated to 11.6 K and 46.4 K and the cascade maps at the
same fillings and temperatures. At integer fillings the reset-timing warp is the identity, so only ν = 1.5 can show
an effect of it. Six numbers per method: this check can contradict a transfer; it cannot establish one.

**A10. κ sensitivity.** Complete refits with κ = 0.5 and κ = 2; verdicts listed.

**A11. Side-branch sign.** The side-branch feature is signed. Rows where a method and the target put the strongest
side maximum on opposite sides of the Fermi level are counted, and H3 (unchanged) is also shown on same-side rows.

**A12. Execution.** Jobs are finite and resumable: each cell is stored when it finishes and is reused only if the
code hashes and options are unchanged. The output records whether the code equals the stamped code. Any change after
the stamp is listed in `docs/TRANSFER.md` with its time and reason.
