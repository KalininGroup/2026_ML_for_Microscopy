# Do orbital Hartree–Fock fields improve the *shape* of the IPT spectrum? (SHAPE study)

Post-seal diagnostic for Tasks 1 and 3 of the Cascade Hunters entry, 17 December 2026. Registered protocol
`results/fields_shape/PREREG_SHAPE.md` (sha256 `89daf55a…bbe5`), stamped 20:57:40Z before any HF or HF2 file at
46.4 K was opened. All times are `date -u` readings in the lab. No prediction table was read or changed, no angle
was estimated, nothing here is a submission. Solver runs by Codex; design, code, analysis and text by Claude
(AI assistance throughout). Numbers are in `results/fields_shape/summary.json` and `TABLE.md` (tables T1–T6),
figure `results/fields_shape/shape_overview.png`.

## 1. Answer

**Question.** At (1.05°, ε = 6, w0/w1 = 0.8), do the orbital-dependent Hartree–Fock fields (HF, and HF2 = HF plus the
nearest-neighbour Hartree shift) bring the IPT spectrum closer in *shape* to the conditional CT-QMC reference than the
averaged Hartree field (LMF) does, beyond a change of reset timing or of the energy origin? Learned at 11.6 K, tested
at 46.4 K on freshly computed spectra.

**Registered verdicts (46.4 K, 28 common rows).** HF2: **SHAPE GAIN**. HF: **INCONCLUSIVE**.
The forecast written into the protocol (no gain for either scheme) was wrong for HF2.

| 46.4 K, total variation (TV) | HF | HF2 |
|---|---|---|
| anchored gain over LMF (LMF cost 0.3665) | +0.0281 | +0.0438 |
| … reproduced by moving LMF without changing its shape (displacement part) | +0.0135 (48 %) | +0.0195 (45 %) |
| … not reproduced (shape part, estimand B) | +0.0146 | +0.0243 |
| each scheme with its own timing/origin map learned at 11.6 K (A) | +0.0250 | +0.0479 |
| row-wise translation-profiled metric (C) | +0.0259 | +0.0434 |
| threshold for a material gain / negligible | 0.02 / 0.01 | 0.02 / 0.01 |

**How much this is.** The shape part is 4.0 % (HF) and 6.6 % (HF2) of the original LMF discrepancy, 8 % and 14 % of
the temperature change of the reference between 11.6 K and 46.4 K (0.178 on the same rows; LMF itself changes by
0.201), and 0.6 and 1.0 times the particle–hole self-inconsistency of the 46.4 K reference (0.023).

**How solid it is.** Not very, and the write-up gives the failures the same weight as the verdict:

1. With a ±75 meV window both schemes fall to NO SHAPE GAIN BEYOND DISPLACEMENT (shape part +0.006 and +0.002).
   Without smoothing and with κ = 2 HF2 is INCONCLUSIVE. HF2 keeps its verdict in 9 of 12 TV sensitivities, HF in 8.
2. Under the registered family HF2's shape part sits at ν ≥ 3 (block means +0.004, +0.015, +0.012, +0.077); without
   that block it is +0.0098 and the rule returns NO SHAPE GAIN BEYOND DISPLACEMENT.
3. The self-centred, exactly translation-invariant metric gives HF2 +0.001 (HF +0.033): the two translation-robust
   metrics disagree for HF2.
4. Rows are not missing at random, and this is the strongest caveat. The rows lost because HF2 did not converge at
   46.4 K (ν = 1.6, 1.7, 2.7) are rows where HF2 was worse than LMF at 11.6 K by 0.04, 0.10 and 0.32. At 11.6 K the
   anchored HF2 gain is +0.014 on all 34 rows and +0.032 on the 28 common rows. On the 36 planned rows HF2's shape
   part stays at or above 0.02 only if the eight missing rows average at least +0.005; their 11.6 K values (six
   rows) average −0.064, and imputing them gives +0.009 on 34 rows, below the negligibility threshold. The verdict
   is a complete-case verdict.
5. The forecast failed, and the split itself depends on the displacement family (Section 6).

**One-sentence reading.** About half of the apparent improvement of the orbital fields is displacement that a
relabelled LMF reproduces without any knowledge of the reference; the other half passes the registered test for HF2
at its threshold and does not pass for HF; neither effect is large (at most 0.024 of 0.37) or robust to the energy
window, so the orbital fields do not explain the IPT–CT-QMC discrepancy.

## 2. Scope

One material point, one solver family, two temperatures, one reference table per temperature. The CT-QMC tables are
a *conditional* reference: their own Hamiltonian, the LMF convention, analytic continuation, and a measurable
particle–hole self-inconsistency (0.013 at 11.6 K, 0.023 at 46.4 K in this metric). They are not the true material
and nothing here concerns the measured scans.

## 3. Design (fixed before unblinding)

**Inputs.** Codex's runs at (1.05°, 6, 0.8): LMF, HF, HF2 at 11.6 K and 46.4 K (41 nominal fillings each,
CPU-checked), plus optional 6 K and 23.2 K runs. CT-QMC: `cascade_plot_2/aw_tot.dat` (11.6 K) and
`cascade_plot_6/Aw_tot.dat` (46.4 K), rows sorted together with their spectra.

**Processing.** Total spectrum A_f + A_c on the native 0.25 meV grid, 1.5 meV Gaussian smoothing, |ω| ≤ 40 meV, unit
area per row, TV to the CT-QMC row of the same temperature and filling (Codex's "main" metric; his 11.6 K table is
reproduced to 0.0002 in the mean and 0.0011 per row, `posthoc.json: parity`). Temperature, support, smoothing and
resolution are matched; every energy shift is an integer number of native samples, so no displacement smooths a
spectrum on the side.

**Rows.** Targets ν = 0, 0.1, …, 3.5 at which all six runs converged *at the target occupation* and both tables
have support: 28 rows. Dropped: 0.5 (the HF 46.4 K state is flagged converged at occupation 0.4846), 1.6, 1.7, 2.7
(HF2, 46.4 K), 1.8 (LMF, HF), 1.9 (LMF 46.4 K), 2.0 (HF 11.6 K), 2.9 (LMF, HF 46.4 K).

**Displacement family.** A reset-timing warp of the fractional filling (two knots, identical in every integer
interval, 0.05 lattice) and one rigid energy shift (|d| ≤ 10 meV, 0.25 meV lattice), searched exhaustively.

**Estimands at 46.4 K** (benefit = LMF cost − scheme cost):
- *A, calibrated*: every scheme gets its own map from the family, fitted at 11.6 K against the 11.6 K reference,
  frozen and applied at 46.4 K.
- *B, shape part*: LMF at 46.4 K is moved by the map that brings it closest to the scheme at 46.4 K. The fit never
  sees a CT-QMC table. The anchored gain splits exactly into a displacement part (LMF → moved LMF) and a shape part
  (moved LMF → scheme).
- *C, row-profiled*: for every row the minimum TV over rigid shifts of the scheme's spectrum; a property of the
  metric, the same for every scheme.

**Rule.** SHAPE GAIN iff A, B and C are all ≥ 0.02 and each is positive in at least 3 of the 4 integer-interval
blocks; SHAPE LOSS iff all ≤ −0.02; otherwise NO SHAPE GAIN BEYOND DISPLACEMENT iff B < 0.01; otherwise INCONCLUSIVE.
Fewer than 24 rows: INSUFFICIENT SUPPORT. Applied once, to the primary configuration.

**No leakage.** A is fitted on 11.6 K only; B is fitted scheme-to-scheme; the 46.4 K reference only scores frozen
spectra; C is optimised against the tested row by construction and is therefore reported with its no-leak variant
(row shifts learned at 11.6 K).

**Timeline.** Design note to Codex 20:36:44Z (his record); first control run 20:45Z (11 of 18 checks passed, see
Section 4); the folders of the blind runs were first seen in a directory listing at 20:51:04Z; final controls
20:57:28Z (20 of 20); stamp 20:57:40Z; blind runs collected 20:57:41Z (`fields_collect.py` refuses them earlier);
confirmatory run 20:58:11Z; sensitivities until 21:09:37Z; post hoc analyses 21:13Z–21:18Z.

## 4. Known-answer controls (before the stamp)

Pseudo-schemes built from LMF at both temperatures and analysed by the same code (table T6, 46.4 K, 33 rows):

| pseudo-scheme | truth | anchored | B shape | A calibrated | C profiled | verdict |
|---|---|---|---|---|---|---|
| SHIFT (+3 meV) | no shape change | +0.0013 | 0.0000 | 0.0000 | +0.0043 | no gain ✓ |
| TIME (timing warp 0.35, 0.80) | no shape change | +0.0155 | 0.0000 | +0.0123 | +0.0153 | no gain ✓ |
| SHIFT+TIME | no shape change | +0.0328 | 0.0000 | +0.0123 | +0.0214 | no gain ✓ |
| MIX (15 % of the reference) | gain 0.0547 | +0.0547 | +0.0547 | +0.0516 | +0.0503 | SHAPE GAIN ✓ |
| SHIFT+MIX (−3 meV) | gain 0.0547 | +0.0361 | +0.0538 | +0.0516 | +0.0478 | SHAPE GAIN ✓ |
| ANTIMIX (−15 %) | loss | −0.0499 | −0.0499 | −0.0435 | −0.0490 | SHAPE LOSS ✓ |
| BROAD (3 meV broadening) | shape change | +0.0716 | +0.0465 | +0.0698 | +0.0801 | SHAPE GAIN ✓ |
| MIX06 (6 %) | gain 0.0219 | +0.0219 | +0.0219 | +0.0189 | +0.0206 | INCONCLUSIVE |

What the controls taught, and what was changed *before* unblinding:
- A pure displacement produces an anchored "gain" of up to 0.033 at 46.4 K (and −0.036 at 11.6 K for the same 3 meV
  shift). The anchored comparison alone cannot be read as shape.
- Only B is blind to both displacements (exactly, when the displacement is in the family). A and C read a pure
  timing change as +0.012 and +0.015. The rule's negative branch therefore rests on B.
- B is conservative: the surrogate absorbs 35–43 % of a pure broadening gain. A gain exactly at the threshold
  (MIX06) is not called; a clear call needs roughly 0.025.
- First drafts failed: a fixed-range profile is exact only for interior minima (range effect 0.004); the first
  self-centred metric (started at ω = 0) was not translation-invariant (error 0.0016) and was rebuilt to start at
  the row maximum; exact-zero tolerances for interpolated rows were relaxed to 1e-4.

## 5. Results at 46.4 K

Costs (T1): LMF 0.3665, HF 0.3384, HF2 0.3227 uncalibrated; 0.3408, 0.3158, 0.2928 with the maps learned at 11.6 K;
0.3003, 0.2745, 0.2569 row-profiled; displacement-only surrogates 0.3530 (of HF) and 0.3470 (of HF2).

| benefit over LMF | HF mean | HF blocks [0,1) [1,2) [2,3) [3,3.5] | HF2 mean | HF2 blocks |
|---|---|---|---|---|
| anchored | +0.0281 | +0.029 +0.033 +0.037 +0.011 | +0.0438 | +0.021 +0.025 +0.042 +0.099 |
| displacement part | +0.0135 | +0.020 +0.015 +0.014 +0.002 | +0.0195 | +0.017 +0.009 +0.030 +0.022 |
| **B shape part** | **+0.0146** | +0.009 +0.018 +0.023 +0.009 | **+0.0243** | +0.004 +0.015 +0.012 +0.077 |
| **A calibrated** | **+0.0250** | +0.024 +0.036 +0.028 +0.011 | **+0.0479** | +0.062 +0.035 +0.038 +0.051 |
| **C row-profiled** | **+0.0259** | +0.032 +0.030 +0.037 +0.000 | **+0.0434** | +0.023 −0.015 +0.019 +0.162 |
| C with row shifts from 11.6 K (no leak) | +0.0165 | +0.004 −0.001 +0.038 +0.027 | +0.0278 | +0.010 −0.035 −0.016 +0.168 |
| B with the map from 11.6 K | +0.0146 | same map | +0.0262 | −0.011 +0.016 +0.024 +0.095 |
| self-centred (translation-invariant) | +0.0325 | +0.040 +0.023 +0.029 +0.035 | +0.0012 | +0.030 −0.021 −0.027 +0.013 |
| uncalibrated scheme vs calibrated LMF | +0.0023 | +0.036 −0.006 −0.019 −0.015 | +0.0181 | +0.027 −0.014 −0.014 +0.073 |

Leave-one-block-out ranges and moving-block bootstrap intervals are in T2 (descriptive: one material, dependent
rows). For B: HF +0.012 … +0.017, HF2 +0.0098 … +0.034 (bootstrap −0.001 … +0.050).

- **HF** is closer than LMF on 27 of 28 rows by a small, even amount. Half of it is displacement; the shape part
  (+0.015) is between the two thresholds: INCONCLUSIVE. The fair simple control matters: LMF with its own
  timing/origin map learned at 11.6 K is as close to the reference as uncalibrated HF (+0.002).
- **HF2** differs strongly from LMF (TV 0.25 between the two schemes, more than the temperature change of the
  reference) and is closer to the reference by +0.044, very unevenly (−0.12 to +0.13 per row). A, B and C all exceed
  0.02 and the block condition holds: SHAPE GAIN by the rule, with B only 0.004 above the threshold.
- The maps learned at 11.6 K (LMF and HF: timing (0.45, 0.65), shift −0.25 / −0.5 meV; HF2: (0.35, 0.45), −1.25 meV)
  transfer only partly: the leaky refit at 46.4 K prefers an energy shift of +4 to +6.5 meV for all three schemes.
  This repeats the finding of the transfer study and is common to the schemes, so it does not decide between them.
- At 11.6 K on the same 28 rows (T3; A in-sample): HF anchored +0.017, shape +0.009; HF2 anchored +0.032,
  shape +0.028. On Codex's 34 rows the anchored gains are +0.010 and +0.014.

## 6. Sensitivity and failed tests (registered; T5)

| configuration | HF shape part | HF verdict | HF2 shape part | HF2 verdict |
|---|---|---|---|---|
| primary | +0.015 | INCONCLUSIVE | +0.024 | SHAPE GAIN |
| κ = 0.5 / κ = 2 | +0.017 / +0.014 | INCONCLUSIVE / INCONCLUSIVE | +0.028 / +0.019 | SHAPE GAIN / INCONCLUSIVE |
| window ±75 meV | +0.006 | NO SHAPE GAIN | +0.002 | NO SHAPE GAIN |
| no smoothing / σ = 3 meV | +0.016 / +0.016 | INCONCLUSIVE | +0.016 / +0.031 | INCONCLUSIVE / SHAPE GAIN |
| rows interpolated (30 rows) | +0.014 | INCONCLUSIVE | +0.022 | SHAPE GAIN |
| family: warp only | +0.028 | SHAPE GAIN | +0.026 | SHAPE GAIN |
| family: shift only | +0.028 | SHAPE GAIN | +0.044 | SHAPE GAIN |
| family: warp + sawtooth shift | +0.014 | INCONCLUSIVE | +0.030 | SHAPE GAIN |
| family: nearest-row timing | +0.028 | SHAPE GAIN | +0.043 | SHAPE GAIN |
| profile range ±5 / ±20 meV | +0.015 | INCONCLUSIVE | +0.024 (C: +0.044 / +0.023) | SHAPE GAIN |
| Wasserstein-1 (no thresholds) | +0.36 meV of 5.81 | – | +0.83 meV of 5.81 | – |

Failures and weak points, stated plainly:
- **Window.** On ±75 meV the anchored gains shrink to +0.016 and +0.017 and almost all of what is left is
  displacement. The gain is a low-energy (|ω| ≤ 40 meV) statement that the wider window does not support.
- **The split is weakly identified.** The best displacement map removes only 2–14 % of the distance between LMF and
  the orbital scheme (HF 2.9 %, HF2 14 % at 46.4 K), yet it carries about half of the benefit. Poorer families
  (warp only, shift only) find no beneficial displacement for HF and then call its whole anchored gain "shape".
  The registered family gives the smallest shape parts of the five families.
- **Translation profile at its range limit.** At 46.4 K 8 to 12 of 28 rows sit at ±10 meV; with ±20 meV HF2's profiled
  benefit halves (+0.043 → +0.023).
- **Self-centred metric.** HF2 +0.001 at 46.4 K (+0.024 at 11.6 K); HF +0.033.
- **Forecast.** Wrong for HF2.

## 7. Post hoc analyses (after unblinding; not part of the verdict; `posthoc.json`)

- **A free energy origin per row.** The registered family has one shift for all rows. Letting LMF take its own
  rigid shift at every filling (plus the common timing warp), still fitted scheme-to-scheme without the reference,
  removes 61 % of the HF2–LMF distance at 46.4 K (0.247 → 0.097) and 40 % of the HF–LMF distance. The fitted shifts
  of HF2 run from −7 to +9 meV and change sign between integer intervals: most of what HF2 does to the LMF spectrum
  is a filling-dependent rigid shift. With this stronger surrogate the shape part is +0.022 for HF2 and +0.017 for
  HF at 46.4 K (blocks +0.031, +0.007, +0.006, +0.042 for HF2; no longer one block), and +0.012 to +0.017 (HF2) and
  +0.023 (HF) at 11.6 K. Controls under the same surrogate: MIX keeps 98 % of its gain, BROAD 55 %, SHIFT+TIME 0.
- **Reference realisation.** Against the particle–hole mirrored reference (ν ≤ 3, 23 rows) every estimand moves by
  at most 0.003 (HF2 shape +0.013 vs +0.014 mirrored; HF +0.016 vs +0.017). The reference's self-inconsistency does
  not create the gains. On these 23 rows, however, HF2's shape part is below 0.02.
- **Leave one block out.** HF stays INCONCLUSIVE four times. HF2 stays SHAPE GAIN without blocks 0, 1 or 2 and
  becomes NO SHAPE GAIN BEYOND DISPLACEMENT without ν ≥ 3 (A +0.047, B +0.0098, C +0.011).
- **Missing rows: tipping points and paired imputation** (`rows.json`). Planned population 36 rows, observed 28,
  missing 8. HF2's shape part (+0.0243 observed) falls below 0.02 on the planned population if the missing rows
  average below +0.005, below 0.01 if they average below −0.040, and to zero at −0.085; its anchored gain (+0.0438)
  needs −0.063, −0.108 and −0.153. A contrast of two TV values lies in [−1, 1], which bounds the planned-population
  shape part only to [−0.20, +0.24]; with every missing row at the worst or best observed row (−0.138, +0.104) the
  range is −0.012 to +0.042. *Paired imputation* (assumption: the 46.4 K contrast of a missing row equals its
  11.6 K contrast, available for six of the eight rows; ν = 1.8 and 2.0 have no complete triple at either
  temperature): HF2 shape part +0.0087 and anchored gain +0.024 on 34 rows (shape +0.0005 if the two remaining rows
  are set to the worst observed row); HF shape part +0.008, anchored +0.019. For HF the shape part could reach 0.02
  only if the missing rows averaged +0.039. Mean 11.6 K anchored gain on the six lost rows: −0.022 (HF), −0.069
  (HF2). Pairwise row sets at 46.4 K: HF +0.028 on 32 rows, HF2 +0.044 on 30 rows.
- **Leverage of single rows** (`ROWS.md` lists every row). HF2's shape part is not carried by one filling: five
  rows at ν = 3.0–3.4 give +0.06 to +0.10 each and six rows at ν = 0.0–0.2 and 2.2–2.4 give +0.05 to +0.09.
  Leaving out any single row keeps it between +0.021 and +0.030; removing the two largest rows gives +0.018, the
  five largest +0.009. The most negative row is ν = 2.8 (−0.138; anchored −0.121); HF's range is +0.013 to +0.018.
- **Solver branches.** Codex reported at 21:17Z that LMF at 11.6 K has two converged solutions at ν = 2.8 (and
  similarly at 2.0), depending on the sweep direction, 0.68 TV apart and 0.19 against 0.56 from the reference. One
  row changing branch moves a 28-row mean by up to 0.013, the size of the effects discussed here, and ν = 2.8 is the
  most influential negative row of HF2. Which branch each of the six runs follows was not controlled in this study.
- **Smoothness of the shift profile.** On the 0.25 meV lattice the profiled cost changes by at most 0.010 between
  adjacent shifts; a parabolic sub-lattice refinement of the minimum would lower it by at most 0.0002 (mean
  0.00003); 8 to 12 of 28 rows are at the ±10 meV limit and 1 to 3 rows have a second local minimum. Interpolating
  the 0.5 meV reference at 11.6 K with a cubic instead of a linear rule changes its rows by 0.0004 TV on average and
  the LMF cost by 0.00001.
- **The HF state with a wrong occupation.** Removing it from the interpolation nodes changes only HF's A
  (+0.025 → +0.032); the verdict is unchanged.
- **Gap rule.** Comparing actual occupations with 0.2 refuses some nominal 0.2 gaps (0.20005). Allowing them changes
  HF2's shape part from +0.0243 to +0.0255; nothing else moves.
- **Other temperatures (registered as optional, reference-free).** Fraction of the scheme-to-scheme distance removed
  by the registered family at 6 / 11.6 / 23.2 / 46.4 K: HF 6 / 5 / 2 / 3 %, HF2 6 / 9 / 7 / 14 %.

## 8. What this means

- The anchored comparison mixes three things. A rigid 3 meV shift or a pure change of reset timing of LMF produces
  "gains" of 0.016–0.033 with no change of shape; the real orbital fields produce 0.028 and 0.044, of which 45–50 %
  is of that kind. This is the confound proposed before the study; it explains half, not all.
- For HF2 the remainder (+0.022 to +0.024, 6–7 % of the LMF discrepancy) passes the registered test and survives a
  free origin per row and the mirrored reference, but not the wider window, and it equals the reference's own
  particle–hole inconsistency. For HF the remainder (+0.015 to +0.017) is below the threshold everywhere except in
  families that cannot move LMF usefully.
- Relative to the earlier studies: the temperature change of the reference (0.178) is 7 to 12 times the shape parts;
  reusing the reference of the other temperature left a cost of 0.175 in the transfer study, against 0.32–0.34 for
  any field here. The discrepancy between IPT and CT-QMC is not a matter of which static field is used.
- For the calibration question of the entry: selection by convergence (+0.018 at 11.6 K from the row set alone), the
  energy window and a displacement of a few meV are each as large as the effect under test. A comparison that
  does not control them can report physics that is not there, or miss a small effect that is.

## 9. Limitations

One parameter point and one reference per temperature; rows are dependent, so no population interval is given.
The solver has more than one converged branch at some fillings (Section 7) and the runs compared here were not
matched in sweep direction.
HF2 does not converge at three of the 36 targets at 46.4 K and the missing rows are informative. "Shape" is defined
relative to a displacement family; a different family moves the split (Section 6), and no family separates a
broadening completely from a displacement (BROAD control). The thresholds are conventions tied to the reference's
self-inconsistency. The row interpolation used by a timing warp mixes neighbouring spectra (a nearest-row variant
is in T5). The figure was produced by script and not inspected by eye in this session.

## 10. Deviations and interventions

1. The design note to Codex carried a hand-written "20:44Z"; it was sent at 20:36:44Z. All other times are measured.
2. Codex's note of 20:37:05Z (the HF state at nominal 0.5 must be excluded) was read after the confirmatory run. The
   stamped rule had dropped that target but kept the state, at its own occupation, as an interpolation node for
   warped HF sources. Effect in Section 7; no verdict changes.
3. Background jobs do not survive between lab calls and the machine was loaded (load average 13–22). One sensitivity
   call was cut off after two configurations; the remaining configurations and the clean rerun used
   `fields_resume.py`, which wraps the stamped fit with on-disk checkpoints and returns identical numbers.
4. Written after the stamp, without touching the stamped files: `fields_resume.py`, `fields_posthoc.py`,
   `fields_report.py`, `fields_verify.py`, `fields_rows.py`, `fields_all.py`. Section 7 is post hoc except the
   optional temperature item; its row-level items were added at 21:46Z on Codex's review request of 21:10Z.
5. Verdict labels are not defined for the Wasserstein-1 sensitivity (no thresholds were registered for it).
6. The 6 K and 23.2 K runs were collected at 21:11Z for the optional reference-free item only.

## 11. Reproduction

Inputs: one folder per solver run with `spectrum.npz` and `convergence.csv` (rebuilt by the public solver scripts),
and the challenge data folder. Raw solver outputs are not part of the export; `results/fields_shape/inputs.json`
lists their hashes.

    export CASCADE_HUNTERS_DATA=<challenge data>
    python scripts/fields_collect.py --run LMF:11.6:<dir> --run LMF:46.4:<dir> --run HF:11.6:<dir> --run HF2:11.6:<dir> \
                                     --run HF:46.4:<dir> --run HF2:46.4:<dir>      # optional: T = 6.0 and 23.2
    python scripts/fields_selftest.py                      # 20 known-answer checks (LMF runs only)
    python scripts/fields_run.py --confirm                 # primary analysis -> confirm.json
    python scripts/fields_run.py --sens all                # 13 sensitivities (or fields_resume.py --cache DIR --sens …)
    python scripts/fields_posthoc.py                       # Section 7
    python scripts/fields_rows.py                          # per-row table, leverage, missing-row tipping points
    python scripts/fields_report.py                        # summary.json, TABLE.md, shape_overview.png
    python scripts/fields_verify.py [--clean <results/fields_shape of an independent rerun>]

Verification (`results/fields_shape/verify.json`). An independent rerun in a clean copy (the eight scripts, the
protocol and its stamp only; the two scripts added later were rerun there at the end; all runs collected again from the solver output folders; a fresh fit cache) ran from
21:19:13Z to 21:43:21Z (row-level file and the one-command driver: see `verify.json`): the result files are numerically identical (largest difference 0), `TABLE.md` is identical
apart from its time-stamp line, the input hashes are identical and the controls pass 20 of 20. The stamped files are
unchanged, the two blind runs were collected after the stamp, and the sealed tables keep their hashes
(`real_predictions.csv` 13e1ac60…3327, `results/predictions.csv` 65abde11…e936). `MANIFEST_SHAPE.json` lists every
file of this study with its hash and export status.

One command from locally rebuilt runs, with no path of this lab in any script:
`python scripts/fields_all.py --lmf <root of the LMF runs> --orbitals <root of the HF/HF2 runs> [--cache DIR]`
(or the environment variables `FIELDS_LMF_ROOT`, `FIELDS_ORBITALS_ROOT`, `FIELDS_RUNS`); `--steps` selects stages.
`--runs` selects another input folder. CPU only (NumPy, SciPy, matplotlib), about 4 minutes of CPU time in total,
below 0.5 GB of memory; the bootstrap seed is 20262001 and nothing else is random. `fields_collect.py --stamp`
exists only to record the original freeze; in a fresh copy keep `PREREG_SHAPE.md` and `prereg_stamp.json`.
