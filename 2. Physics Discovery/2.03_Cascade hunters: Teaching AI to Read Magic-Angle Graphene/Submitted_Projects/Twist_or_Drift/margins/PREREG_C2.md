# Prespecification C2: the edge-and-margin rule on fresh materials

Written 2026-12-17 after the main test (`PREREG.md`, locked 22:33:00Z, run finished 22:42:34Z) had been analysed and
before any C2 fit. Locked by `LOCK_C2.json` (digests of this file, `confirm2.py`, `mcommon.py`, the main lock and the
main statistics). `confirm2.py --run` refuses to run without a matching lock.

## Why a second test

The main test refuted the margin as a solver flag (K2) and as a wrong-angle flag under task noise (K1). Its registered
secondary rule R2 (trust if margin >= 0.10 and the fitted angle is not a library edge angle) did better: on the
off-library IPT set under task noise 4 of 28 trusted calls were wrong against a base rate of 45 of 120. The post hoc
decomposition (`posthoc.json`) attributes this to an interaction: interior calls with margin >= 0.10 were wrong in 4 of 28,
interior calls below 0.10 in 15 of 47, edge calls with margin >= 0.10 in 17 of 26. R2 was secondary and the decomposition was
made after seeing the data, on 20 materials. C2 gives the rule its own chance to fail on materials it has not seen.

## Design

- Materials: 24 library members not used in the main test, the pilot or the exploratory run; 4 per angle node, drawn
  with `numpy.random.default_rng(20261722)` from the sorted unused members of each node (`confirm2.materials()`).
  Independent of the 23 spectra of the main test. No new off-grid IPT or CT-QMC spectrum exists, so both kinds of
  absence are produced from the library:
  - `member`: the true member is removed before fitting (missing point, true angle still on the grid);
  - `node`: every member with the true angle is removed (14 or 15 members; the true angle is missing from the grid, the
    nearest remaining angle is 0.02 degrees away and counts as right; for 1.00 and 1.10 the truth lies outside the
    remaining range).
- Observations: task condition of the main test (official hard / mixed recipe, r_cf := 1), reps 0 and 1, map seed
  `SeedSequence([20261717, 1000 + library index, rep])`, windows w1 and w2 as before. 24 x 2 x 2 x 2 = 192 fits.
  Same estimator, statistic, tolerance and threshold as `PREREG.md`. No clean block, no in-library fit, no loss
  comparator (no matched in-library calibration is fitted here).
- Rule under test, R2: trust a call if margin >= 0.10 and the fitted angle is strictly inside the angle range of the
  members in use (for `node` fits of 1.00 or 1.10 the range shrinks to 1.02..1.10 or 1.00..1.08).

## Verdict (material-cluster bootstrap, 2,000 draws, seed 20261723; set `both` is primary, `member` and `node` are reported)

- SUPPORTED if the wrong rate among R2-trusted calls is at most half the base rate and the 95 % interval of
  (trusted wrong rate - base rate) lies below 0.
- REFUTED if the wrong rate among R2-trusted calls is at least the base rate.
- NOT ESTIMABLE with fewer than 10 trusted calls or fewer than 5 wrong calls. Otherwise INCONCLUSIVE.
- Reported without a verdict: R1 alone, interior alone, the 2 x 2 table edge x margin, and two contrasts with intervals:
  wrong rate of edge calls minus interior calls at margin >= 0.10; wrong rate of interior calls below 0.10 minus above.

Forecast (author's): supported on `both`; weaker on `node`, where a truth outside the remaining range can be called one
node inside it with a large margin.

## Limits fixed in advance

Library-derived absences are not solver runs between grid nodes: a removed node leaves a 0.04 degree hole, larger than
the 0.01 degree offset of a true midpoint. All truths are IPT. The same fitter, instrument family and windows as the
main test. A supported verdict would hold for this library and estimator only.
