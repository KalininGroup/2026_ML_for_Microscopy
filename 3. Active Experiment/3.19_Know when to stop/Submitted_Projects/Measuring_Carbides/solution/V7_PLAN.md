# v7 plan (written 2026-12-17, about 10:40 CST, before any v7 number)

Post-hoc, like v2–v6: designed after the v4, v5 and v6 results were seen. This file fixes
the candidates, the rule that picks one, and every parameter before any v7 number exists.
Every candidate's result will be reported, whichever one is picked.

## Question

v4 arm B has the sharpest BSE-low estimate (5.0 pp) but its five seeds disagree with each
other too little: on other microscopes they agreed on wrong answers (8 wrong stops in 61
accepts), and its 9 of 12 accepts at 10 pp did not reproduce on an identical rerun (7).
Does a larger B ensemble (25 seeds) fix that, alone or combined with the v5 pool?

## Runs (needs a Grace session)

Arm B, settings identical to v4 (`run_v7_seeds.slurm`): seeds 0–4 exist
(`results_v4/instrument_runs`), seeds 5–9 exist (`results_v6/fresh_runs`), seeds 10–24
are new. Seeds 25–49 are trained for the replication only (below). The other arms are
unchanged: C, D, E, F seeds 0–4.

## Notation (per region and view set)

- B5: mean and seed SD of arm B seeds 0–4 (the models in the v5 pool).
- B25: mean f_B25 and seed SD u_B25 of arm B seeds 0–24.
- O: mean f_O of the other 20 models of the pool (arms C, D, E, F).
- P: the v5 pool (B5 + O, 25 models). P45: B25 + O (45 models).
- U_MIN = 0.5 pp floors every u, as before.

## Candidates

1. **pool**: the v5 rule, unchanged (reference and default).
2. **B-25**: arm B alone with 25 seeds: estimate f_B25, uncertainty u_B25.
3. **pool-45**: the pool with all 25 B models: mean and SD over the 45 models.
4. **pool -> B25-check**: run the pool rule; if it abstains, run arm B with 25 seeds with
   u = sqrt(u_B25² + (f_B25 − f_O)²) (the v6 B-check with 25 B seeds). The estimate
   reported is the one from the rule that accepted; cost is the union of the views either
   rule bought.

References, not candidates: **v4 B** (B5 alone) and **pool -> B-check** (the v6 rule,
B5 in the check).

## Selection rule (training rows only), as in v6

Every candidate is scored by the decision layer's loss on the training rows, cross-
validated: for each outer fold and each of its two training specimens t, the error
model(s) and u-ratios are fitted on that fold's `cross_specimen` rows of the other
training specimen only, and the rule is run on t's regions. Loss = 1 per wrong stop +
0.2 per abstention, summed over 5, 7.5 and 10 pp and over all training regions of all
folds. The lowest loss is the v7 pick; a candidate must beat **pool** by more than 0.2
(one abstention), otherwise the pick is the pool unchanged. Ties between other
candidates go to the lower number above.

## Decision layer

`decision_v4.py` unchanged: S_TAU 4, A/W 0.2 (accept if P(within tolerance) ≥ 0.8),
U_MIN 0.5, exact DP over the 8 view subsets, λ = 0.01. On other microscopes, views that
were not recorded cannot be bought (`instruments_v4.dp_avail`), as before.

## Reporting

1. Training-row loss, accepted and wrong for every candidate.
2. Held-out 12 regions, every candidate and reference: stop rule at 5, 7.5, 10 pp
   (accepted, wrong, accepted MAE averaged per specimen, cost); fixed view sets.
3. Instrument test (125 acquisitions of the held-out specimen on other microscopes and
   voltages), every candidate and reference, without and with the 2–98 % plausibility
   guard; the headline is without it, as in v5 and v6.
4. **Fresh-seed replication.** Every candidate and reference is re-run with arm B seeds
   25–49 in place of 0–24 (the pool's five B models are then seeds 25–29) and arm E
   seeds 5–9 in place of 0–4, as in v6. Nothing is re-selected or changed. If these runs
   have not finished by 18:00 CST on 2026-12-17, the replication is reported as not done.

## Kill rules

- No threshold, prior, λ, weight, seed set or rule above changes after the first v7
  number.
- The v5 pool stays the recommended method unless the v7 pick, at every tolerance, makes
  no more wrong stops than the pool on the 12 held-out regions, on the instrument test
  and (if done) in the replication, and accepts more held-out regions in total over the
  three tolerances (if equal: more on the instrument test).
- A wrong stop by the pick on any test is reported as it is.
