# Duo: can two angle scores on the same observation separate a true angle change from a numerical reversal?

Frozen before any joint-score endpoint was computed (see FREEZE.txt). `paths` benchmark only.
Seen beforehand (exploratory reuse, declared): the stored `summary.json`, my scalar audit in
`safeguard/` (zero/q95/cell95/maxneg cuts, hindsight scalar ceilings on the reversed path DA).
Not seen: any statistic that uses the original and mixed logits of one observation together.

## Units, labels, families (reused from safeguard/PROTOCOL.md)
- Observation = one survey/target pair in one arm; features = (s_o, s_m), the original and mixed
  angle logits of that same observation. Column c = a + 2e + 4h; a=1 is a true +-0.02 deg change.
- Contexts: `stable` (e=h=0), `epsilon`, `hopping`, `both`; `changed3` = equal mean of the three
  changed contexts (simultaneous parameter changes). `stable` is always reported separately.
- Family = source (epsilon, ratio). Rates and AUCs are computed inside a family, then averaged with
  equal family weights. Native renderer primary, uniform secondary (each analysed within itself).
- Arms: UA (self control), U0 (familiar path), DA (reversed numerical path).

## Training / test split
Leave-one-source-family-out. For held-out family f:
- `strict` (primary): training drops every block (cube) with any of its 8 materials at f's (epsilon, ratio).
- `disjoint` (sensitivity for label exposure through overlapping targets): training also drops every
  block sharing any (epsilon, ratio) coordinate with any cube of the test family.
Training uses arms U0 and DA of the remaining blocks (path examples from other families are allowed),
all 8 columns, weights 1/(blocks of that family) so that training families count equally.
Ablation `U0only`: same, training arm U0 only (no path examples). UA is never used for training.
Inference: a rule maps (s_o, s_m) of ONE observation to one number and compares it with one fixed
fold threshold. No arm, intervention, ID, sibling or other test score enters.

## Rules (all frozen)
- Simple cuts: `original` = s_o, `mixed` = s_m. Fixed-form joints: `mean` = (s_o+s_m)/2, `min` = min(s_o,s_m).
- Smooth joint, PRIMARY `quad`: logistic regression on standardized [s_o, s_m, s_o^2, s_m^2, s_o*s_m],
  ridge 1e-3 on the coefficients, Newton/IRLS 60 steps. Secondary `lin`: same with [s_o, s_m].
- Operating points, learned per fold from training negatives only (arms as in training), calls are score > t:
  `cell95` (PRIMARY, cautious) = max over training cells (family x 4 contexts x arm) of the cell's own 5% cut;
  `q95` = smallest observed t with family-weighted false-call rate <= 5% for changed3 and for stable on every training arm.

## Endpoints (held-out families; arms UA, U0, DA)
1. Family-average AUC (midrank, positives vs negatives of the same family and context): `changed3`
   (mean of the three changed-context AUCs) and `stable`.
2. At `cell95` (and `q95`): false-call rate `stable` and `changed3`, sensitivity `changed3` and `stable`.
3. Verdict words as before: CONTROLLED = upper limits of both false-call rates <= 5%; VIOLATED = a lower
   limit > 5%; floor = changed3 sensitivity >= 0.50. They describe this evaluation set only.
PRIMARY CONTRAST: `quad` minus `original` (same training exposure, same calibration), arm DA, strict,
native: differences in AUC stable, AUC changed3, and at cell95 in sensitivity changed3, false calls
stable and changed3. Secondary: `quad` minus best fixed-form/simple rule; comparison with the stored
hindsight scalar ceiling (safeguard results, oracle_both on DA).
Uncertainty: family bootstrap, 20,000 draws, percentile 2.5/97.5, seed 918311, fold rules held fixed;
plus the count of families with a positive paired difference (11 families; two-sided sign test).

## Limits declared in advance
Eleven families; folds share training families (dependent). The two input detectors were trained
earlier and their own training coordinates/paths are not controlled by this split, so held-out
families here are held out for the joint rule and thresholds only. Thresholds are calibrated on the
data the joint rule was fitted to. Second look at an evaluation set already used for the scalar audit.
No new simulation, no claim about coverage, real devices or validity outside these simulated paths.
