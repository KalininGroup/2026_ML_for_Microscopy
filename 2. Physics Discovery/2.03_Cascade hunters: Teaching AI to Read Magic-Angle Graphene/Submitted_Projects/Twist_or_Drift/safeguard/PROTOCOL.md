# Safeguard audit: can a fixed threshold control angle false calls on unseen physics?

Frozen before any new endpoint was computed. Seen beforehand: the registered
benchmark texts and the existing `summary.json` files (zero-cut and `safer`-cut
rates, AUCs). Not seen: any leave-family-out threshold, any oracle bound.
Inputs are read from paths given on the command line. Nothing is copied.
The two benchmarks (`paths`, `third`) are analysed and reported separately.
They are never pooled: grids, training exposure and detector rosters differ.

## Units and estimand

- Observation: one survey/target pair, one scalar logit of one detector.
  Column `c = a + 2e + 4h`; negative `a=0`, positive `a=1` (angle +-0.02 deg).
- Contexts (backgrounds): `stable` (e=h=0, fixed material), `epsilon`,
  `hopping`, `both`. `changed3` = equal mean of the three changed contexts.
  `stable` is always reported separately and never merged into `changed3`.
- Family = source (epsilon, ratio) as in the benchmark scripts. Every rate is
  computed inside a family, then averaged with equal family weights.
- Native renderer is primary, uniform secondary. All blocks (no support filter).
- A decision uses only the observation's own score and one fixed number.
  No labels, solver names, siblings, seeds, intervention types or other test
  scores enter a decision. Labels are used only for calibration data and scoring.

## Part 1. Independent recomputation (paths, original detector, cut 0)

False-call rate for `changed3` and for `stable`, arms UA, U0, DA; DA minus U0
with the registered family bootstrap recipe (20,000 draws, seed 912731).
Must match the stored `summary.json` to 1e-12, from independently written code.

## Part 2. Rules (fixed in advance)

Leave-one-family-out. For held-out family f the threshold is learned from the
other families only, familiar arms only, negatives only (calls are `score > t`):

- `zero`: t = 0.
- `safer`: registered frozen cut from `design.json` (paths, original detector).
- `q95`: smallest observed t with family-weighted calibration false-call rate
  <= 5% for `changed3` and for `stable`, on every familiar arm.
- `cell95`: max over calibration cells (family x 4 contexts x familiar arm) of
  the cell's own 5% cut. Conservative worst-familiar-context rule.
- `maxneg`: the largest familiar calibration negative. Most conservative cut
  that familiar data can motivate (zero calibration false calls).

Familiar and unseen arms. `paths`: familiar U0, unseen DA (UA reported as
self control). `third`: unseen HF for all detectors; familiar LMF for `frozen`,
LMF and HF2 for `mixed` and `pooled` (mean logit of the three ensembles),
HF2 for `only`.

Overlap sensitivity (`strict`): target materials of one family are source
materials of another. `strict` also drops every calibration block with any
target at the held-out family's (epsilon, ratio).

## Part 3. Endpoints, criteria, uncertainty

Per rule and arm, on held-out families: false-call rate (`changed3`, `stable`),
sensitivity (`changed3`, `stable`), worst family-by-context false-call rate.
Family bootstrap, 20,000 draws, percentile 2.5/97.5, seeds 918301 (paths),
918302 (third). Fold thresholds are held fixed inside the bootstrap.

- CONTROLLED: upper limits of `changed3` and `stable` false-call rates <= 5%.
- VIOLATED: a lower limit of either > 5%. Otherwise INDETERMINATE.
- Sensitivity floor: `changed3` sensitivity >= 0.50 on the same arm.
- REMEDY on the unseen arm = CONTROLLED and floor met. Anything else is not.
- A rule generalizes across families if it is CONTROLLED on the familiar arm
  of held-out families.

Descriptive bounds only (they use labels of the whole evaluation set and are
not deployable rules):

- `oracle_both`: smallest t meeting 5% for `changed3` and `stable` on the
  unseen arm; its sensitivity is the ceiling for every single-cut rule that
  meets the target there. `oracle_changed3` ignores `stable` (shows the role
  of fixed materials). Bootstrap re-optimises the cut inside each draw on a
  2001-point grid.
- `oracle_band`: best call region `lo < score <= hi` on a 1001-point grid
  (lets a rule also reject extreme scores). Point value only, optimistic.

If `oracle_both` sensitivity is below 0.50, no single fixed cut on that score
meets both targets on this evaluation set, whatever it was calibrated on.

## Dependence and limits

Eleven or twelve families is the effective sample size. Blocks, drifts,
renderers, replicates and the eight members of a block are not independent.
Folds share calibration families, so fold results are positively dependent and
the intervals are approximate. Arms share surveys and measurement draws
(paired). Coordinates were used in earlier development. Results concern a
simulation choice (numerical path or solver). They say nothing about which
state a real sample occupies and nothing about measured devices.
