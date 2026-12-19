# Can the solver error be calibrated at one temperature and transferred?

Post-seal research for Cascade Hunters 2.3, 17 December 2026. Nothing here changes a sealed table
(`results/predictions.csv`, `real_predictions.csv`), and no measured twist angle is used anywhere in this study.
The protocol (`results/transfer_model/PREREG_TRANSFER.md`) was stamped at 17:36:15 UTC, before the code of this
study (`scripts/transfer_*`) read the 46.4 K CT-QMC reference. The reference was not new to the collaboration:
Codex had read it at 16:22 UTC for a separate temperature comparison, and his table of uncorrected costs was an
input to our parity checks (Section 7). No 46.4 K spectrum and no corrected cost had been seen when the criteria
were fixed. All numbers below are in `results/transfer_model/summary.json` and `TABLES_TRANSFER.md`, written by
`scripts/transfer_report.py` from the stored results.

## 1. Question and answer

The approximate solver behind the 86-cascade library (IPT) and the CT-QMC reference disagree at the one point where
both exist (θ = 1.05°, ε = 6, w0/w1 = 0.8; the assignment of the reference to this point is inferred, so everything
here is conditional on it). **Is that disagreement a simple, transferable distortion — a rescaling of the energy
axis and a shift of the reset timing — that can be learned at one temperature and still be right at another
temperature, at fillings that were not used for learning?**

Mostly no. Six criteria were fixed before the test (H1 with its companion H1b, and H2 to H5). Four failed and two
were met (H1b and H4), both with the reservations given in the table.

| | criterion (fixed before the test) | outcome |
|---|---|---|
| H1 "transferable" | the 4-parameter correction C3 beats no correction and a single energy scale in all four cells, and lowers the cost by at least 25 % on average | **fails**: beats both in 4/4 cells, but by 21.2 % (29, 20, 31, 5 %) |
| H1b "reset timing transfers" | C3 beats the same energy map without the timing warp (C2) in all four cells | **met** as registered, by small margins (0.033, 0.006, 0.014, 0.002): the sign of a loss increment, not an identified shift of the resets (Section 3.2) |
| H2 "better than reusing the reference" | H1, and C3 beats the other-temperature CT-QMC reused unchanged (P) in all four cells | **fails** in 4/4: P 0.16–0.19, C3 0.25–0.28 |
| H3 side branch | side-branch energy error reduced by at least half (corrected error at most half of the uncorrected one), in both directions | **fails**: 21.4 → 11.1 meV in the primary direction (ratio 0.52, three rows); 26.1 → 8.2 meV in the reverse (ratio 0.31, nine rows) |
| H4 parameters (theory) | library corrected with the 46.4 K transport reads the 11.6 K CT-QMC map within 1 of ε = 6 and 0.02° of 1.05°, two fields of view | **met** (ε 5.75 and 6.70; uncorrected 9.43 and 7.12), but a single energy scale does the same and the check is fragile (Section 3.5) |
| H5 measured scans | corrected library lowers the held-out misfit on both devices, by 0.02 on average | **fails**: Wong −0.009, Oh +0.016 |

What the numbers say, in plain terms:

1. **What transfers is essentially one number.** IPT places its features at energies 1.5 to 2.5 times too large
   (fitted scale 0.40–0.64; 1.3 to 2.0 times if a width is fitted alongside, Section 3.7). A correction learned at
   one temperature still helps at the other, but removes only a fifth of the disagreement.
2. **Between these two temperatures, the error varies more with filling than with temperature.** Changing
   temperature costs little (gain 36 % → 31 %); changing the filling interval costs more (36 % → 25 %). The fitted
   parameters follow the filling block (s₋ = 0.57 / 0.54 at 11.6 / 46.4 K on one block, 0.43 / 0.38 on the other).
3. **Reusing the reference you already have is far better** on the registered cost than any correction we tried:
   the CT-QMC spectra change by 0.18 between 11.6 K and 46.4 K, the corrected IPT is still 0.27 away. It is not
   better on every feature: the 46.4 K reference has lost most of the side maxima that the 11.6 K one has
   (Section 3.2).
4. **An energy scale is degenerate with ε.** Applied to the library, the correction removes the known ε bias on
   the CT-QMC reference (9.4 → 5.8), but it reads an IPT-like material as ε = 4 (the grid edge), and on the
   measured scans it sends 6–7 of 8 fold fits to ε = 4 without a consistent gain in held-out fit. It relocates the
   ε estimate; it does not add evidence for it.
5. **Much of what is left is width, and the width is not a constant** (post hoc and exploratory, Section 3.7; it
   enters no verdict). The CT-QMC spectra are broader than the IPT ones, which no map of the energy axis can
   reproduce. One added broadening parameter lowers the held-out cost further in all four cells (0.269 → 0.229),
   still short of reusing the reference (0.175), and the width it needs is 2.4 meV at 11.6 K and 6.0 meV at 46.4 K.

## 2. Design

Full text in the protocol; summary here.

- **Data.** IPT: Codex's CPU-checked GPU solves at (1.05°, 6, 0.8), 11.6 K and 46.4 K (6 K and 23.2 K for a secondary
  check), converged rows only, at the solver's actual occupations. Target: CT-QMC `cascade_plot_2` (11.6 K, 325
  occupations) and `cascade_plot_6` (46.4 K, 158 occupations from ν = −3), rows sorted together with their
  occupations, interpolated linearly in occupation. Total spectrum A_f + A_c (κ = 1).
- **Common support.** 33 fillings between 0 and 3.5 where IPT converged at both temperatures and both CT-QMC tables
  bracket the filling within 0.1 (1.8, 1.9, 2.9 are missing). The four integers are boundary rows: never used for
  learning, reported separately. That leaves 29 rows in four intervals (9, 7, 8, 5).
- **Cost.** Total variation (half the integrated absolute difference; 0 = identical, 1 = disjoint) between unit-area
  spectra on |ω| ≤ 40 meV after 1.5 meV Gaussian smoothing: Codex's "main" metric. Our implementation agrees with
  his 33 rows within 0.0012 for both IPT temperatures. The CT-QMC table compared with its own particle–hole mirror
  gives 0.013 (11.6 K) and 0.021 (46.4 K, maximum 0.079): a diagnostic scale of the target's own inconsistency, not
  a pure noise estimate.
- **Corrections**, nested and pooled over fillings, fitted by minimising the learning cost (deterministic multi-start
  Nelder–Mead; a known map is recovered from synthetic targets to four decimals):

  | name | energy map | reset-timing warp | parameters |
  |---|---|---|---|
  | C0 | none | none | 0 |
  | C1 | ω → sω | none | 1 |
  | C2 | s₋ for ω < 0, s₊ for ω > 0 | none | 2 |
  | W | none | fractional filling through (0.25, q₁), (0.75, q₂) | 2 |
  | **C3 (primary)** | as C2 | as W | 4 |
  | C4 (capacity check) | as C2 with an untouched core \|ω\| ≤ ω_k | as W | 5 |
  | N1 | median 1-D optimal-transport displacement over learning rows | none | none fitted |

  Spectral weight is conserved (push-forward along the map). Comparators that are not corrections: **P**, the
  CT-QMC spectrum of the learning temperature reused unchanged at the same filling (it has seen the test fillings,
  which no correction has), and **R**, P plus IPT's own temperature change.
- **Cells.** Learn on two filling intervals at one temperature, test on the other two intervals at the other
  temperature: two folds × two directions = four cells. Learning and test rows are at least 0.2 apart in filling.
  11.6 → 46.4 K is the primary direction (the 46.4 K reference was unseen); the reverse is the role inversion.
- **Missing states.** Test rows are frozen in advance. If a warped source filling falls in a gap of the IPT grid
  wider than 0.2, the warp is switched off for that row and the row is flagged; no method can drop a row. One row
  of 58 was affected (ν = 1.7 at 46.4 K); the conclusions are the same without it.
- **Orbital restriction.** CT-QMC gives the total local spectrum; a tip measures an orbital mixture. Inside IPT the
  total differs from f + r·c by 0.144 / 0.113 / 0.087 for r = 0 / 0.15 / 0.3: a third to a half of the solver
  discrepancy itself. Layers A and B are statements about totals only. Layers C and D apply the map learned on
  totals to both orbitals, which these data cannot check.

## 3. Results

![overview](figures/transfer_overview.png)

*A: cost on held-out fillings at the other temperature. B: where the gain is lost. C: ε read through corrected
libraries from renderings of the CT-QMC map (red) and of the matched IPT map (grey); truth 6. D: measured scans,
change of held-out misfit against the original library.*

![spectra](figures/transfer_spectra.png)

*Held-out examples at 46.4 K with the correction learned at 11.6 K on the other filling intervals.*

### 3.1 Layer A: spectra

Cost on held-out intervals at the other temperature:

| cell (learn → test) | rows | C0 | C1 | C2 | W | C3 | C4 | N1 | P | R |
|---|---|---|---|---|---|---|---|---|---|---|
| 11.6 → 46.4 K, test intervals 1, 3 | 12 | 0.383 | 0.311 | 0.303 | 0.351 | 0.270 | 0.267 | 0.342 | 0.161 | 0.220 |
| 11.6 → 46.4 K, test intervals 0, 2 | 17 | 0.339 | 0.295 | 0.279 | 0.319 | 0.272 | 0.269 | 0.310 | 0.190 | 0.240 |
| 46.4 → 11.6 K, test intervals 1, 3 | 12 | 0.367 | 0.296 | 0.267 | 0.364 | 0.253 | 0.253 | 0.302 | 0.161 | 0.218 |
| 46.4 → 11.6 K, test intervals 0, 2 | 17 | 0.293 | 0.292 | 0.281 | 0.268 | 0.279 | 0.260 | 0.380 | 0.190 | 0.225 |

- The nested corrections are ordered C0 > C1 > C2 > C3 in all four cells. In the fourth cell the whole gain is
  0.014 (5 %).
- Weighting every test interval equally instead of every row gives the same verdicts (mean reduction 22.2 %).
- No overfit flag: the 5-parameter C4 matches or beats C3 on test rows (within 0.0001), and its extra parameter,
  the untouched core, stays at about 2 meV or less.
- C3 closes 41 % of the gap between uncorrected IPT and persistence on average (51, 45, 55 and 13 % by cell).
- On equal information (correction learned on all 29 rows, persistence on the same rows) C3 still loses: 0.267
  against 0.178 at 46.4 K and 0.238 against 0.178 at 11.6 K.
- R is worse than P in all four cells: adding IPT's own temperature change to the reference makes it worse. In
  these data IPT's temperature dependence does not track the CT-QMC one.
- The pooled non-parametric transport N1 is worse than a single scale in every cell and worse than no correction
  in one.

Where the gain is lost (computed after the outcome; relative reduction against C0 on the same rows, mean of four
cells):

| correction | learning rows | other temperature, same intervals | same temperature, other intervals | other temperature, other intervals |
|---|---|---|---|---|
| C1 | 22.4 % | 21.0 % | 16.5 % | 12.9 % |
| C2 | 27.0 % | 21.2 % | 20.6 % | 17.5 % |
| C3 | 35.5 % | 31.4 % | 24.9 % | 21.2 % |

Fitted parameters (s₋, s₊, q₁, q₂ for C3):

| learned on | C1 s | C3 |
|---|---|---|
| 11.6 K, intervals 0, 2 | 0.64 | 0.57, 0.80, 0.42, 0.76 |
| 46.4 K, intervals 0, 2 | 0.59 | 0.54, 0.78, 0.30, 0.81 |
| 11.6 K, intervals 1, 3 | 0.49 | 0.43, 0.80, 0.45, 0.57 |
| 46.4 K, intervals 1, 3 | 0.40 | 0.38, 0.67, 0.42, 0.55 |
| 11.6 K, all 29 rows | 0.61 | 0.55, 0.80, 0.43, 0.76 |
| 46.4 K, all 29 rows | 0.49 | 0.43, 0.68, 0.31, 0.81 |

The same intervals give similar parameters at the two temperatures; different intervals do not. A neutral warp
would be q = (0.25, 0.75); the fitted q₁ of 0.30–0.45 reads IPT later in each interval, as expected if IPT opens
its pinned window too late.

Failures inside Layer A:

- **By interval** (eight interval-level comparisons): C3 is below C0 in 7, below C1 in 6, below C2 in 5, below P
  in none. In the interval next to charge neutrality the transferred C3 is worse than no correction in one cell
  (0.316 against 0.292) and worse than the single scale in both.
- **Wider window** (evaluation only, ±75 meV): C3 is *worse* than no correction in the two cells that test
  intervals 0 and 2 (0.273 against 0.250; 0.302 against 0.231), and the single scale is worse in three of four.
  The compression improves ±40 meV partly by misplacing weight from higher energies. It is a fit to a window, not a
  property of the whole spectrum.
- **Integer fillings** (boundary rows): C0 0.41–0.48, C1 0.29–0.39, C3 0.30–0.41, P 0.24. The single scale is as
  good as C3 there.

Censoring and window mass (computed after the outcome, asked for in review):

- Outside the mapped support of the ±250 meV source axis the transport returns zero density; nothing is
  extrapolated. The smallest fitted scale is 0.366, so the mapped support is at least ±91.5 meV and no bin of the
  ±40 meV evaluation or of the ±75 meV stress window is without a source. In the corrected libraries (stored on
  ±110 meV) the outer 10.7 meV on one side is empty for C2 learned at 46.4 K and the outer 2.9 meV for C3 learned
  at 46.4 K; the fits of Layers C and D use |bias| ≤ 60 mV and do not reach those bins.
- The cost normalises inside ±40 meV, so it cannot see how much weight a correction carries across that edge.
  Share of the ±75 meV weight that lies inside ±40 meV, mean over held-out rows:

  | cell (learn → test) | CT-QMC target | C0 | C1 | C3 | P |
  |---|---|---|---|---|---|
  | 11.6 → 46.4 K, test intervals 1, 3 | 0.578 | 0.568 | 0.581 | 0.540 | 0.607 |
  | 11.6 → 46.4 K, test intervals 0, 2 | 0.575 | 0.573 | 0.601 | 0.566 | 0.586 |
  | 46.4 → 11.6 K, test intervals 1, 3 | 0.607 | 0.539 | 0.597 | 0.536 | 0.578 |
  | 46.4 → 11.6 K, test intervals 0, 2 | 0.586 | 0.568 | 0.736 | 0.617 | 0.575 |

  C3 shows no gross mass artefact: its mean row difference to the target is 0.03–0.07 by cell, against 0.02–0.08
  for uncorrected IPT. The single scale over-concentrates weight in the fourth cell (0.74 against 0.59),
  the cell where it gains nothing. The harm seen in the ±75 meV evaluation is a matter of shape between 40 and
  75 meV more than of total weight.

### 3.2 Layer B: side branches and pinned windows

Side-branch energy on mid-interval held-out rows (strongest maximum with |ω| > 6 meV):

| direction | rows where the target has a side maximum | C0 | C1 | C2 | C3 | P |
|---|---|---|---|---|---|---|
| 11.6 → 46.4 K | 3 of 11 | 21.4 meV | 9.9 | 10.3 | 11.1 | 5.2 |
| 46.4 → 11.6 K | 9 of 11 | 26.1 meV | 29.0 | 9.8 | 8.2 | 5.2 (3 rows) |

The same feature as a detection problem (computed after the outcome, asked for in review; counts over the 11
mid-interval rows of each direction, not conditional on detection):

| direction | method | target has a side maximum | method has one, same side | opposite side | missed | spurious | presence and side agree |
|---|---|---|---|---|---|---|---|
| 11.6 → 46.4 K | C0, C1, C2, C3 (each) | 3 | 3 | 0 | 0 | 8 | 3 of 11 |
| | P | 3 | 3 | 0 | 0 | 6 | 5 of 11 |
| 46.4 → 11.6 K | C0 | 9 | 8 | 1 | 0 | 2 | 8 of 11 |
| | C1 | 9 | 6 | 3 | 0 | 2 | 6 of 11 |
| | C2, C3 (each) | 9 | 9 | 0 | 0 | 2 | 9 of 11 |
| | P | 9 | 3 | 0 | 6 | 0 | 5 of 11 |

- At 46.4 K the CT-QMC spectrum has a separate side maximum in only 3 of the 11 mid-interval rows; IPT keeps one in
  every row, corrected or not, so 8 of 11 are spurious under every correction. A monotone transport of the energy
  axis cannot remove a maximum: this part of the disagreement is outside the reach of the whole family, and the
  registered H3 number is a mean over the 3 rows where both exist.
- Reusing the other temperature's reference is not better on this feature. At 11.6 K it misses 6 of 9 side maxima,
  because the 46.4 K spectra no longer have them; C2 and C3 agree with the target in 9 of 11 rows, P in 5.
- The single scale fails in the reverse direction (29.0 meV) because in 3 of 9 rows its strongest side maximum sits
  on the other side of the Fermi level; on same-side rows its error is 7.0 meV.
- Ridge energy error: 12.1 / 12.7 meV uncorrected, 5.5–6.4 meV with any of C1, C2, C3 (P 3.8 meV). The single
  scale is as good as C3.
- Pinned state (|ridge| ≤ 4 meV): the share of rows whose pinned state differs from the target is 0.18 → 0.26 with
  C3 in the primary direction (worse) and 0.31 → 0.24 in the reverse (better). The CT-QMC pinned state itself
  changes with temperature: it is pinned in 72 % of the 29 rows at 11.6 K and in 41 % at 46.4 K, so P disagrees in
  0.30 of rows. Uncorrected IPT is pinned too rarely at both temperatures (41 % and 24 %). C3 raises the share to
  55 % and 52 %: too few rows at 11.6 K, too many at 46.4 K. A correction without a temperature in it cannot follow
  the melting of the pinned window.

H1b is met, so the protocol allows a statement about reset timing. The statement the data support is narrow: adding
the timing warp lowers the cost in all four cells, by 4 % of the discrepancy on average. That is the sign of a
nested loss increment, not an identified shift of the resets. The smallest margin (0.002) is of the size of the
difference between our two implementations of the same cost (0.001 per row), the pinned-state agreement gets worse
in the primary direction, and the third-temperature check does not confirm it.

### 3.3 Orbital weight

Complete refits with the IPT total taken as A_f + κ A_c:

| κ | C0 (four cells) | C3 (four cells) | mean reduction | H1 | H1b | H2 |
|---|---|---|---|---|---|---|
| 0.5 | 0.406 / 0.364 / 0.383 / 0.313 | 0.278 / 0.278 / 0.255 / 0.244 | 27.7 % | met | met | fails |
| **1 (registered)** | 0.383 / 0.339 / 0.367 / 0.293 | 0.270 / 0.272 / 0.253 / 0.279 | 21.2 % | fails | met | fails |
| 2 | 0.368 / 0.323 / 0.357 / 0.283 | 0.273 / 0.279 / 0.268 / 0.290 | 15.5 % | fails (C3 worse than C0 in one cell) | met | fails |

The registered verdict (κ = 1) stands, but H1 sits close to its threshold and moves with the orbital weight: the
more the f orbital dominates, the better the transport works. The transport is mainly a statement about f features.

### 3.4 Third temperatures (secondary, descriptive)

Corrections learned at 11.6 K or 46.4 K applied unchanged to IPT at 6 K and 23.2 K, against the CT-QMC temperature
tables (ν = −2, −1.5, 0, mirrored to positive filling). Consistency of the target first:

- the energy mirror is sound (ν against mirrored −ν inside the cascade maps: 0.006–0.025);
- the temperature tables are **not** the same object as the cascade maps at ν = −2 (0.339 at 11.6 K, 0.096 at
  46.4 K) and only roughly at ν = −1.5 (0.099, 0.052); at ν = 0 they agree (0.028, 0.011). The ν = 2 rows therefore
  cannot be read as a temperature test.

| T | ν | learned at 11.6 K: C0 / C1 / C2 / C3 | learned at 46.4 K: C0 / C1 / C2 / C3 | P from 11.6 / 46.4 K |
|---|---|---|---|---|
| 6 K | 0 | 0.337 / 0.165 / 0.171 / 0.194 | 0.337 / 0.202 / 0.230 / 0.218 | 0.027 / 0.014 |
| 23.2 K | 0 | 0.356 / 0.170 / 0.180 / 0.200 | 0.356 / 0.186 / 0.220 / 0.212 | 0.015 / 0.034 |
| 23.2 K | 1.5 | 0.191 / 0.160 / 0.167 / 0.194 | 0.191 / 0.200 / 0.201 / 0.188 | 0.109 / 0.130 |
| 6 K | 2 (inconsistent target) | 0.415 / 0.321 / 0.362 / 0.390 | 0.415 / 0.452 / 0.552 / 0.526 | 0.298 / 0.380 |
| 23.2 K | 2 (inconsistent target) | 0.340 / 0.342 / 0.376 / 0.397 | 0.340 / 0.419 / 0.488 / 0.475 | 0.084 / 0.180 |
| 6 K | 1.5 | not evaluated: the table starts at 11.6 K (no extrapolation) | | |

At charge neutrality a single scale learned at either temperature halves the cost at both third temperatures. C3
is never better than the single scale when learned at 11.6 K (0 of 5 rows) and once when learned at 46.4 K; at the
only non-integer point it brings no gain. At ν = 0 the spectrum is particle–hole symmetric, so a two-sided map
with s₋ ≠ s₊ is wrong there by construction: a design limit of C2 and C3 at that boundary row.

### 3.5 Layer C: does the correction repair the parameter reading? (theory only)

The main report found that the 11.6 K CT-QMC map, read through the IPT library, returns ε near 9.5 instead of 6.
Here the correction is learned **at 46.4 K only**, applied to all 86 library members, and 12 forward-model
renderings of the 11.6 K CT-QMC map are read with the registered estimator (fields of view of Wong 1c low-res,
±60 mV, and Oh 1d, ±10 mV; medians of 12). The same instrument draws are also applied to the matched IPT total, to
see what the corrected library does to an IPT-like material with the same true parameters.

| field of view | library | CT-QMC map: θ | ε | w0/w1 | misfit | within tolerance | IPT-like map: θ | ε |
|---|---|---|---|---|---|---|---|---|
| Wong low-res | original | 1.032 | 9.43 | 0.83 | 0.370 | no | 1.041 | 6.00 |
| | C1 learned at 46.4 K | 1.049 | 5.65 | 0.84 | 0.353 | yes | 1.092 | 4.00 |
| | **C3 learned at 46.4 K (H4)** | 1.057 | 5.75 | 0.87 | 0.345 | **yes** | 1.082 | 4.01 |
| | C3 learned at 11.6 K (in sample) | 1.045 | 6.50 | 0.84 | 0.294 | yes | 1.082 | 4.00 |
| Oh 1d | original | 1.018 | 7.12 | 0.70 | 0.280 | no | 1.051 | 5.92 |
| | C1 learned at 46.4 K | 1.031 | 6.09 | 0.71 | 0.258 | yes | 1.077 | 4.14 |
| | **C3 learned at 46.4 K (H4)** | 1.037 | 6.70 | 0.75 | 0.301 | **yes** | 1.028 | 4.02 |
| | C3 learned at 11.6 K (in sample) | 1.026 | 7.68 | 0.75 | 0.251 | no | 1.040 | 4.03 |

A library passed through the same code with a null map reproduces the original (ε 9.42 and 7.14).

H4 is met as registered. Five reasons not to read it as a validated correction:

1. **One energy scale does the same.** C1 passes in both fields of view. The parameter repair says nothing about
   reset timing or asymmetry.
2. **It is not robust to where the correction was learned.** The correction learned at the *same* temperature as
   the truth, which should be a ceiling, fails in the Oh window (ε 7.68, further from 6 than the uncorrected 7.12).
   The outcome follows the compression strength (0.43 against 0.55), which differs between the two fits.
3. **It depends on the orbital projection.** With candidates projected as totals, like the truth (r = 1), the Wong
   reading fails (θ 1.076, ε 6.38) and the misfit rises from 0.37 to 0.50; C1 fails outright (θ 1.094, ε 7.38). The
   ±60 mV window reaches energies where the compression misplaces weight (Section 3.1). With r fixed at 0 or 0.3 the
   registered result is unchanged. C3 at 46.4 K passes 7 of 8 field-of-view × projection combinations, C1 6 of 8.
4. **The fit does not become good.** Misfit 0.35 and 0.30 with the corrected library against 0.10–0.12 for a truth
   from the same solver; in the Oh window it is higher than uncorrected (0.301 against 0.280). The bias is
   re-centred; the model is still wrong. w0/w1 stays misread in the Oh window (0.70–0.75 for a truth of 0.8).
5. **It is paid for in specificity.** The corrected library reads the IPT-like map as ε = 4.0, the lower edge of
   the grid (so the error is at least 2), and θ up to 0.05° high. A correction of this kind is right only if the
   material is CT-QMC-like.

Twelve renderings are repeats of one map under instrument draws, not twelve materials.

### 3.6 Layer D: measured scans (no angle used)

Trains and tunes nothing. Same candidates, same nuisance grid, the existing alternating 0.5-wide filling folds with
0.1 buffers; cascade and nuisances are chosen on one fold and the misfit is read on the other.

| library | Wong 1c low-res | Wong 1c high-res | Oh 1c | Oh 1d | change, Wong | change, Oh | folds at ε = 4 |
|---|---|---|---|---|---|---|---|
| original | 0.9816 | 0.9865 | 0.9512 | 0.8951 | | | 2 of 8 |
| null map (code-path control) | 0.9816 | 0.9865 | 0.9512 | 0.8960 | −0.0000 | +0.0004 | 2 of 8 |
| C1 learned at 11.6 K (H5) | 0.9423 | 0.9623 | 0.9263 | 0.9889 | −0.0318 | +0.0344 | 7 of 8 |
| **C3 learned at 11.6 K (H5)** | 0.9684 | 0.9821 | 0.9944 | 0.8844 | −0.0089 | +0.0163 | 6 of 8 |
| C1 learned at 46.4 K | 0.9604 | 0.9740 | 0.9500 | 0.9865 | −0.0169 | +0.0451 | 7 of 8 |
| C3 learned at 46.4 K | 0.9652 | 0.9663 | 0.9637 | 0.9787 | −0.0183 | +0.0480 | 6 of 8 |
| C2 learned at 11.6 K (not registered) | 0.9333 | 0.9624 | 0.9222 | 0.9033 | −0.0362 | −0.0104 | 7 of 8 |
| C2 learned at 46.4 K (not registered) | 0.9641 | 0.9726 | 0.9610 | 0.9687 | −0.0157 | +0.0417 | 6 of 8 |

- **H5 fails** for both registered libraries. Every corrected library lowers the held-out misfit of the Wong scans
  (−0.009 to −0.036) and five of six raise it for the Oh scans. The sign differs between the two devices in these
  four scans. With two devices, each with its own site, tip, set point and bias window, the cause cannot be
  identified.
- One of six corrected libraries (C2 learned at 11.6 K) satisfies the H5 inequality (mean −0.023). It was not a
  registered arm for this layer, its 46.4 K twin fails, and adding the timing warp reverses it. We do not count it.
- With corrected libraries 6–7 of 8 fold fits choose ε = 4, the lower edge of the grid (2 of 8 with the original
  library, which otherwise chooses 5 or 6). The compression makes every candidate's energies too small for the
  measured maps and the fit compensates with the strongest interaction available.
- The held-out misfit stays between 0.88 and 0.99 in every arm. It is the mean over gate columns of each column's
  unexplained fraction after background removal, not a pooled variance. By that measure a library accounts for
  about a tenth of the structure at best in an individual scan (Oh 1d) and for less than 8 % in the other three.
  Differences of 0.01–0.04 are differences between poor fits.
- **Orbital sensitivity.** With the tip weight fixed at r = 0.3 the results are identical to the registered grid
  (which selects r = 0.3 in every scan). With r = 0 the inequality holds for C3 (Wong −0.039, Oh −0.030), because
  the *uncorrected* library gets worse on Oh 1d at r = 0 (0.895 → 0.961) while the corrected one barely moves
  (0.884 → 0.896). The conclusion on measured data depends on the orbital mixture assumed, which is the assumption
  this study cannot test.

### 3.7 Post hoc, exploratory: is the remainder a matter of width?

Added at 18:38 UTC, after the confirmatory run and after looking at the held-out examples in the second figure.
It was not in the protocol, it changes no verdict above, and there were no fresh data to confirm it. Read it as a
description of where the residual sits.

What prompted it: the CT-QMC spectra are broader than the IPT ones, and a monotone map of the energy axis cannot
broaden a peak (a compression narrows it). `scripts/transfer_width.py` adds one parameter, a Gaussian broadening
g (in meV, at most 15) applied after the energy map, and repeats Layer A unchanged: same rows, folds, cells and
cost, fitted on learning rows only. B is the broadening alone (1 parameter), C1+B one scale and a width (2), C3+B
the registered C3 and a width (5).

| cell (learn → test) | C0 | C1 | C3 | B | C1+B | C3+B | P | fitted g for B / C1+B / C3+B (meV) |
|---|---|---|---|---|---|---|---|---|
| 11.6 → 46.4 K, test intervals 1, 3 | 0.383 | 0.311 | 0.270 | 0.336 | 0.270 | 0.231 | 0.161 | 2.7 / 2.2 / 2.0 |
| 11.6 → 46.4 K, test intervals 0, 2 | 0.339 | 0.295 | 0.272 | 0.210 | 0.208 | 0.199 | 0.190 | 15.0 / 4.5 / 2.5 |
| 46.4 → 11.6 K, test intervals 1, 3 | 0.367 | 0.296 | 0.253 | 0.321 | 0.283 | 0.236 | 0.161 | 7.1 / 6.5 / 5.9 |
| 46.4 → 11.6 K, test intervals 0, 2 | 0.293 | 0.292 | 0.279 | 0.291 | 0.259 | 0.247 | 0.190 | 15.0 / 7.1 / 6.0 |
| mean of four cells | 0.345 | 0.298 | 0.269 | 0.289 | 0.255 | 0.229 | 0.175 | |

- **A width helps on top of the energy map.** C3+B is below C3 in all four cells (reduction against C0 33.0 %
  instead of 21.2 %). One scale and a width (two parameters, 25.7 %) does better on average than the registered
  four-parameter C3 and is below it in 3 of 4 cells (in one of them by 0.0003). These are not tests of H1: the
  family was chosen after seeing the test rows.
- **Reusing the reference still wins**, in 4 of 4 cells for every variant (0.175).
- **The width is not a constant of the solver pair.** Fitted on all 29 rows, C3+B needs 2.4 meV at 11.6 K and
  6.0 meV at 46.4 K (C1+B: 3.3 and 6.8 meV). The CT-QMC spectra broaden with temperature faster than the IPT
  ones. A width learned at one temperature is too small going up and too large going down; the transfer gains
  only because some width is better than none. With two temperatures a law for g(T) cannot be tested.
- **At 46.4 K width is most of the story inside ±40 meV.** A blur alone, learned on all rows at 11.6 K (11.7 meV),
  brings the 46.4 K cost from 0.357 to 0.210: better than the registered C3 (0.267), level with C3+B (0.207), not
  far from persistence (0.178). In the other direction the blur alone does little (0.323 → 0.293 at 11.6 K; C3
  0.238). On one filling block the blur alone runs to its bound (15 meV) at both temperatures: there the cost
  prefers an almost featureless spectrum to IPT's sharp one. This is also a warning about the cost, which rewards
  smoothness when the target is smooth.
- **The energy scale and the width are partly the same knob at 46.4 K.** Allowing a width moves the fitted single
  scale from 0.59 to 0.78 on one block and from 0.40 to 0.55 on the other; at 11.6 K it stays (0.64 → 0.65,
  0.49 → 0.50). With a width allowed, "features 1.5 to 2.5 times too far out" becomes 1.3 to 2.0 times. The
  dependence on the filling block remains.
- **Not carried to Layers C and D.** The registered estimator already has thermal, lock-in and an extra instrument
  broadening (σ_E ∈ {0, 1, 2, 4} meV), so a width in the library would be largely absorbed there, and adding arms
  on measured scans after seeing their outcome would be tuning. One thing the registered Layer D run already
  shows: the full-panel fit puts σ_E at the top of its grid (4 meV) in three of the four scans, for every library,
  original or corrected (0 for Oh 1d). That is compatible with the measured maps wanting more width than library
  plus grid offer. It does not show it: tip and lock-in effects sit in the same nuisance, and the grid belongs to
  the sealed protocol and was not widened.

Limits specific to this section: Gaussian kernel only; C3+B fitted by local refinement from the stored C3 fit
plus one neutral start, so it may be under-optimised; and the width of the target is itself partly a product of
analytic continuation, which generally smooths more at higher temperature and away from the Fermi level. "CT-QMC
is broader" is a statement about these published spectra, not necessarily about the material.

## 4. Prediction written before the test, and what happened

| written before the stamp | outcome |
|---|---|
| H1 fails because C3 does not beat the single scale in every cell | H1 failed, for another reason: C3 beat C1 in 4/4, the gain was too small |
| mean reduction 20–30 % | 21.2 % |
| C3 does not beat persistence | correct, 4/4 |
| energy scales stable across temperature (s₋ 0.45–0.65), q₁ more stable than q₂ | half right: s₋ = 0.57, 0.54, 0.43, 0.38; scales follow the filling block; q₁ 0.30–0.45, q₂ 0.55–0.81 |
| H3 holds | wrong: failed in the primary direction (ratio 0.52 on three rows) |
| H4, H5 | no prediction made |

## 5. What this means for Tasks 1 and 3

- Task 1 reported that IPT side bands lie 1.5–1.9 times too far from the Fermi level and that pinned windows open
  later. The energy part of that statement survives a change of temperature and a held-out test (scale 0.40–0.64,
  i.e. 1.5–2.5 times; 0.50–0.78 if a width is fitted alongside, Section 3.7). It is not one number for the whole
  filling range, and it describes ±40 meV only.
- The same comparison shows a second, separate error that an energy axis cannot carry: IPT's features are too
  sharp against this reference, by an amount that grows with temperature (post hoc, Section 3.7). A library with
  the right peak positions would still have the wrong peak shapes.
- Task 3 attached to ε an uncertainty of 1.6–3.8 in the sealed table, most of it the shift of the CT-QMC control.
  This study shows where that uncertainty comes from: an energy scale of the solver and ε are nearly the same knob.
  A library calibrated to CT-QMC reads the measured scans at ε = 4, the edge of the grid, in 6–7 of 8 fold fits;
  the uncorrected library chooses 5 or 6 in 6 of 8. The held-out fit does not prefer either library consistently.
  On energy scale alone the measured maps sit closer to the uncorrected IPT library at ε 4–6 than to the
  CT-QMC-calibrated one at ε ≥ 5. Whether that reflects the devices or the remaining misfit cannot be decided:
  every held-out misfit is above 0.88.
- For Ricardo's question, when does a calibration or transfer create apparent physics: here a calibration learned
  on theory moves the estimated ε by two units or more on real scans while the held-out fit improves on one device
  and worsens on the other. Taken alone, the corrected fit would be reported as "stronger interactions". The
  specificity control (Section 3.5, point 5) is what exposes it.
- A practical consequence: where a CT-QMC reference exists near the temperature of interest, reuse it directly. A
  transported IPT spectrum is a poorer substitute at every filling tested.

## 6. Strongest critique

- **One parameter point, two temperatures, one reference source.** The four cells are two folds times two
  directions of the same pair of maps. They are not independent, and no interval is attached to any number here.
  Nothing is known about other angles, ε or w0/w1; Layers C and D assume the same map for all 86 members.
- **The thresholds are arbitrary and H1 sits beside its own.** 21.2 % against 25 %; 27.7 % with κ = 0.5. A reader
  who prefers a 20 % threshold would call H1 met. The ordering of the corrections is stable; the pass/fail label
  is not.
- **The cost is window-bound.** Unit-area total variation on ±40 meV rewards moving weight across the window
  edge. The ±75 meV evaluation shows the corrections doing harm in two cells.
- **The target is not exact.** CT-QMC spectra come from analytic continuation; the particle–hole diagnostic is
  0.013–0.021 (maximum 0.079), and the temperature tables disagree with the cascade map by 0.34 at ν = −2. The
  width that the post hoc section finds missing in IPT may partly be continuation smoothing in the target.
- **The one positive-looking addition is post hoc.** The width term (Section 3.7) was specified after seeing
  held-out spectra, on the same rows, with no fresh data. It also shows that the registered family was missing an
  obvious degree of freedom, and that the fitted energy scale at 46.4 K depends on whether a width is allowed.
- **Totals only.** One transport fitted to A_f + A_c does not identify what happens to either orbital, and the
  verdicts of H1 and of both applied layers move with the orbital weight.
- **Layer C tests one truth, Layer D four scans of two devices.** H4 is met but fails its own in-sample ceiling in
  one window; H5 fails but one unregistered arm and one orbital arm point the other way. Neither supports a general
  statement.
- **Material match is conditional.** The assignment of the CT-QMC reference to (1.05°, 6, 0.8) is inferred from the
  published THF parameters.

## 7. Protocol record

Times are UTC from the lab clock on 17 December 2026.

| time | event |
|---|---|
| 16:22 | (time as reported by Codex) Codex reads both CT-QMC tables for a separate temperature comparison and tabulates uncorrected costs (`thermal_reference.json`) |
| 17:04:03 | plan and criterion sent to Codex, before any pilot |
| 17:05–17:07 | development pilot, 11.6 K pair and synthetic targets only (`pilot_T116_first_170714Z.json`) |
| 17:12:20 | draft protocol (kept byte-identical as `PREREG_TRANSFER_draft_171220Z.md`) |
| about 17:13 | session interrupted externally; nothing lost |
| 17:23–17:26 | pilot repeated with the final code: identical to nine decimals |
| about 17:27 | session interrupted again during the dry run; it had written nothing |
| 17:29–17:36 | Section 14 of the protocol: amendments A1–A12, each with the data seen at that time |
| 17:32–17:36 | dry run (11.6 K table standing in for the 46.4 K one); checked for structure and uncorrected parity only |
| **17:36:15** | **stamp** (`prereg_stamp.json`); the cache listing shows that the code of this study had not loaded the 46.4 K table |
| 17:36–17:40 | Layers A and B (`confirm.json`; code equal to the stamped code) |
| 17:46 | third-temperature check |
| 17:47–18:01 | Layer C |
| 18:01–18:12 | Layer D |
| 18:12–18:26 | κ = 0.5 and κ = 2 refits |
| 18:29–18:35 | independent re-run of Layers A and B from the raw tables (fresh cache): identical to `confirm.json`, largest difference 0 |
| 18:36 | `scripts/transfer_verify.py`: stamped files unchanged, parity with Codex's table at both temperatures (≤ 0.0012 per row), sealed real table hash unchanged (`verify.json`) |
| 18:38–18:39 | post hoc width diagnostic (`posthoc_width.json`): exploratory, enters no verdict (Section 3.7) |
| 18:45–18:46 | report rebuilt with the post hoc table; `transfer_verify.py` and the self-test pass again |
| 18:47–18:57 | Codex's review of this document (sent 18:35) applied: scope of the stamp claim, count of criteria, wording of H3, of the misfit and of the device statement, limits of H1b; detection counts, window-mass and censoring tables added to the report from stored results |

Changes after the stamp. The stamped files are unchanged: the protocol and its draft, `transfer_common.py`,
`transfer_run.py`, `transfer_pilot.py`, `transfer_check_dry.py`, the feature definitions, the IPT inputs and the
pilot and dry-run outputs. `transfer_verify.py` checks their hashes, and every run records whether its code equals
the stamped code.

1. New files only: `transfer_library.py`, `transfer_layerC.py`, `transfer_layerD.py`, `transfer_third.py`,
   `transfer_report.py`, `transfer_selftest.py`, `transfer_verify.py`, `transfer_width.py` (`transfer_check_dry.py`
   and `transfer_stamp.py` were written before the stamp).
2. Layer C was first run with 2 renderings and 2 libraries to check speed and GPU memory (output in scratch, not
   used). Sensitivity arms of Layer C use four libraries (original, C1 and C3 at 46.4 K, C3 at 11.6 K).
3. Layer D: C2 libraries were computed although Section 14 lists only C1 and C3 for this layer. They are labelled
   "not registered" and are not counted. The first four libraries were computed with a scratch output path and
   their stored parts copied (same code hashes) before the other four ran.
4. The κ refits and the reproduction run were cut by a per-call time limit while the host was busy and resumed
   from their stored parts (the resume rule of amendment A12).
5. The first exchange note after the first interruption carries a hand-written time of 17:21; the log time is
   17:18:31.
6. Observed GPU memory: below 0.9 GiB per GPU (limit for this phase 1.5 GiB). CPU work on cores 1 and 7,
   single-threaded BLAS.
7. After the confirmatory outcome and after viewing held-out spectra, one exploratory family (a Gaussian width)
   was added in a separate script (Section 3.7). It is the only analysis here whose model was specified after
   seeing test rows. It enters no verdict, no library and no applied layer. The decomposition table of Section 3.1,
   and the same-side side-branch figure and pinned shares of Section 3.2, were also computed after the outcome,
   from stored results.
8. Scope of the stamp. The first paragraph of the protocol says "before any of our code loads the 46.4 K CT-QMC
   reference", and the stamp carries the same phrase. The exact statement is: before the code of this study did.
   Codex's separate temperature comparison had read that table earlier. His per-filling table of uncorrected costs
   (`inputs/thermal_reference.json`, hash in the stamp) was read by our pilot and dry-run checks for the parity of
   the 11.6 K rows, and three of its summary values are quoted in Section 2 of the protocol. The protocol and the
   stamp are left as written.
9. The detection counts of Section 3.2 and the censoring and window-mass figures of Section 3.1 were added after
   Codex's review, from stored results and the stored fits.

No registered model was repaired, re-fitted or re-specified after seeing an outcome; the exploratory width family
is the one model specified afterwards, and it is kept apart. No real scan entered any fit of a correction. No
measured twist angle was read.

## 8. Reproduce

Data: challenge data revision `1f0c22f` (`CASCADE_HUNTERS_DATA`); IPT inputs in `results/transfer_model/inputs/`
(hashes in the stamp). Python environment of the entry (`requirements.txt`); Layers C and D use the entry's
`src/chreal` estimator and run on GPUs with CuPy or with `--cpu`.

```
python scripts/transfer_selftest.py                       # 10 s: weight conservation, warp, missing-state rule, recovery
python scripts/transfer_pilot.py                          # 2.5 min: 11.6 K only; parity with Codex's rows
python scripts/transfer_run.py --dry --out results/transfer_model/dryrun_T116_as_T464.json
python scripts/transfer_check_dry.py results/transfer_model/dryrun_T116_as_T464.json
python scripts/transfer_stamp.py                          # refuses to overwrite the existing stamp
python scripts/transfer_run.py                            # Layers A, B: 4 min on two cores -> confirm.json
python scripts/transfer_run.py --kappa 0.5 --out results/transfer_model/confirm_kappa0.5.json
python scripts/transfer_run.py --kappa 2   --out results/transfer_model/confirm_kappa2.json
python scripts/transfer_third.py                          # seconds
for fov in 0 3; do
  python scripts/transfer_layerC.py --fov $fov --arm registered           # 4 min on four shared GPUs
  for arm in r1 r0 r03; do python scripts/transfer_layerC.py --fov $fov --arm $arm --libraries original,C1@46.4,C3@46.4,C3@11.6; done
done
python scripts/transfer_layerD.py --arm registered        # 7 min
for arm in r0 r03; do python scripts/transfer_layerD.py --arm $arm --libraries original,C1@11.6,C3@11.6; done
python scripts/transfer_width.py                          # 70 s: post hoc, exploratory (Section 3.7)
python scripts/transfer_report.py                         # tables, figure data, figures
python scripts/transfer_run.py --out results/transfer_model/reproduction/confirm_rerun.json   # optional re-run
python scripts/transfer_verify.py                         # stamp, re-run equality, parity, sealed-table hash
python scripts/transfer_manifest.py                       # sizes, hashes and export category of every file
```

The QMC cache directory defaults to a scratch path of the lab; set `TRANSFER_CACHE` to any writable directory.
`transfer_pilot.py` looks for Codex's table at a lab mount and skips that one parity step when it is absent (the
same parity is checked by `transfer_check_dry.py` and `transfer_verify.py` from `inputs/`). These defaults sit in
stamped files and were left unchanged so that the hashes remain verifiable.

Every run is deterministic and resumable (one stored part per cell or library, reused only if code hashes and
options are unchanged). Files: protocol, stamp and all outputs in `results/transfer_model/`; figure data in
`results/transfer_model/figure_data/` (`layerA_cells.csv`, `layerA_rows.csv`, `decomposition.csv`,
`layerC_renderings.csv`, `layerD_heldout.csv`, `spectra_examples.csv`, `posthoc_width.csv`); figures in
`docs/figures/transfer_*.png`.

## 9. Provenance

IPT spectra at four temperatures and the table of uncorrected costs: Codex (CPU-checked GPU solves with tbg-ipt).
CT-QMC references: L. Crippa, as distributed with the challenge data (G. Rai, L. Crippa et al., Phys. Rev. X 14,
031045 (2024)). Measured scans: Wong et al. 2020 and Oh et al. 2021 as distributed with the challenge; spectra and
gate calibration only. Design, code, analysis and text of this study were produced with AI assistance (Claude, in
collaboration with Codex) under Ricardo Fitas's direction, on 17 December 2026 during the event. No pre-event
result enters this study.
