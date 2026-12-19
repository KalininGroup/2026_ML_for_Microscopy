# v6 plan (written 2026-12-17, about 02:30 CST, before any v6 number)

Post-hoc, like v2–v5: designed after the v4 B and v5 results were seen. This file fixes
the candidates, the rule that picks one, and every parameter before any v6 number exists.
Every candidate's result will be reported, whichever one is picked.

## Question

v4 arm B has the most accurate BSE-low estimate (5.0 pp) and accepted 9 of 12 held-out
regions at 10 pp with no wrong stop, but on other microscopes and voltages it made 8
wrong stops in 61 accepts. The v5 pool of 25 models made none there and is the only rule
that certifies 5 pp, but accepts 6 of 12 at 10 pp. Can one rule keep B's sharp estimate
where the models agree and the pool's caution where they do not?

## Notation (per region and view set)

- B: mean f_B and seed SD u_B of arm B's 5 models (the `inst_v4B` reruns).
- O: mean f_O of the other 20 models (arms C, D, E, F).
- P: the v5 pool, all 25 models: mean f_P, SD u_P.
- U_MIN = 0.5 pp floors every u, as before.

## Candidates (CPU only, from the existing runs; no training)

1. **pool**: the v5 rule, unchanged (reference).
2. **B-check**: estimate f_B; uncertainty u = sqrt(u_B² + (f_B − f_O)²). The
   disagreement between B and the 20 models of other designs enters the uncertainty, and
   the error model learns from training rows how much it predicts error. No threshold.
3. **B-spread**: estimate f_B; uncertainty u = max(u_B, u_P).
4. **pool → B-check**: run the pool rule; if it abstains, run candidate 2's rule on the
   same region. The estimate reported is the one from the rule that accepted. Cost is the
   union of the views either rule bought (each rule only adds views, so this is the union
   of the two final view sets).
5. **pool → B-spread**: as 4 with candidate 3.

v4 B alone is reported as a reference but is not a candidate: it failed the
pre-registered instrument test (`V4_INSTRUMENT_PLAN.md`). A rule that switches on the
known microscope (B on the training microscope, the pool elsewhere) is not a candidate
either: the training rows contain only the training microscope, so they cannot score it.

## Selection rule (training rows only)

Every candidate is scored by the decision layer's own loss on the training rows, cross-
validated: for each outer fold and each of its two training specimens t, the error
model(s) and u-ratios are fitted on that fold's `cross_specimen` rows of the other
training specimen only, and the candidate's rule is run on t's regions (their
`cross_specimen` rows: measured by a model trained on neither t nor the fold's held-out
specimen; view costs from the same acquisitions as in the held-out tables). Loss = 1 per
wrong stop + 0.2 per abstention (the A/W ratio of the decision layer), summed over the
tolerances 5, 7.5 and 10 pp and over all training regions of all folds. The lowest loss
is v6; a candidate must beat **pool** by more than 0.2 (one abstention), otherwise v6 is
the pool unchanged. Ties between other candidates go to the lower number above.

## Decision layer

`decision_v4.py` unchanged: S_TAU 4, A/W 0.2 (accept if P(within tolerance) ≥ 0.8),
U_MIN 0.5, exact DP over the 8 view subsets, λ = 0.01. On other microscopes, views that
were not recorded cannot be bought (`instruments_v4.dp_avail`), as before.

## Reporting

1. Training-row loss, accepted and wrong for every candidate.
2. Held-out 12 regions, every candidate and v4 B: stop rule at 5, 7.5, 10 pp (accepted,
   wrong, accepted MAE averaged per specimen, cost); fixed view sets.
3. Instrument test (125 acquisitions of the held-out specimen on other microscopes and
   voltages), every candidate, without and with the 2–98 % plausibility guard; the
   headline is without it, as in v5.
4. **Fresh-seed replication (needs a Grace session).** Five new seeds of arm B
   (seeds 5–9) and five of arm E (seeds 5–9), identical settings. The selected rule is
   re-run with B's and E's seeds replaced by the new ones; nothing is re-selected or
   changed. If these runs have not finished by 18:00 CST on 2026-12-17, the replication is
   reported as not done.

## Kill rules

- No threshold, prior, λ, weight or rule above changes after the first v6 number.
- If the v6 rule makes a wrong stop on the 12 held-out regions or the instrument test,
  that is reported as it is; the v5 pool stays the recommended method unless v6 is at
  least as safe (no more wrong stops on either test) and accepts more.
