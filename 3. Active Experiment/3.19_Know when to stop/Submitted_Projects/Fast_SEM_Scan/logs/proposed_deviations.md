# Proposed deviations from PREREGISTRATION.md (not yet approved)

PREREGISTRATION.md itself is unchanged (sha256 8fa5131b6426421d420442663d35464d21ada5ae94e1df9eed084d64511adc25). Entries here are proposals. Each becomes a deviation only when Neal approves it and it is copied into the Deviations section of that file.

## P1. Second arm for the stop rule: BSE only

Written 2026-12-14 19:41 EST (2026-12-15 00:41 UTC).

- Proposal: keep the preregistered rule (`bse_low` -> `se_low` -> `bse_high` -> abstain) as the primary analysis, and report a second arm beside it: `bse_low` -> `bse_high` -> abstain, with the same tolerance, risk-model form and per-fold fitting.
- Reason: on the as-cast specimen the outer models over-call carbide in `se_low` (held-out error 7.08, 14.96 and 14.08 pp for seeds 0, 1, 2; `AsCast_Overview_Nital` +18.6, +33.5 and +34.1 pp), so the preregistered order may pay for an SE image that makes the estimate worse.
- What had been seen when this was written: E1 (seed 0) and the seed spread (seeds 0-2), both single view per row; the inner cross-fitted errors (seed 0); rank correlations on held-out results computed in a review (seed spread against error, 0.63; detector disagreement against `bse_low` error, 0.43-0.71). So this arm is post hoc with respect to the single-view results.
- What had not been seen: any fusion result (E2 had not been run on the challenge data; `results/e2` did not exist), any reliability-check fit, any stop-rule result.

## P2. Robustness check on three other microscopes (an extension, already run)

Written 2026-12-15 00:10 EST (05:10 UTC).

- What: each fold's existing outer models (seeds 0-2, no retraining) scored on the held-out specimen's 12 fields as re-imaged on a Helios G4 PFIB, a Zeiss Gemini and a VEGA3 (189 images at 10 kV, BSE, SE and InLens, fast and slow dwell). Fraction error against the dataset's shared, registered masks. Run 14 Dec, finished 20:14 EST (`results/other_sem/`, `scripts/other_sem_*.py`).
- Why it is an extension, not a change: no preregistered analysis, setting or prediction is altered; the challenge allows other views of the archive, and the file list (`results/other_sem/selection.csv`) was fixed before any file was fetched or scored.
- Limits: same specimens, fields and labels as the main test, so only the instrument is new. It is a robustness check, not an independent test. Its feature-against-error correlations were seen before the E3 choices were fixed (see the addendum in `logs/held_out_looks_review_2026-12-14.md`).
- Status: done; reporting it as a disclosed extension needs Neal's approval like P1.

### P1 status: approved

Approved by Neal on 2026-12-15 00:46 EST (2026-12-15 05:46 UTC), before E3 or E4 had been run on challenge data (`results/e3` and `results/e4` did not exist). Entered in PREREGISTRATION.md as deviation D1.

## D2. Matched-seed replication (entered directly in PREREGISTRATION.md, 2026-12-15 01:06 EST)

- Entered under Neal's instruction of that night to continue without asking, before any inner model of seed 1 or 2 was trained (training started 01:06 EST).
- Explicit approval: Neal, 2026-12-15 01:18 EST, in the team's second working session: "Yes, approve D2", after being told what D2 is (matched-seed replication, about 70 minutes of training, post hoc, reported beside the primary analysis). Recorded here at 2026-12-15 01:18 EST (2026-12-15 06:18 UTC) as relayed by that session; the approval came after training had started and before any replication result existed.

## P3. Seed ensemble for the estimate and the reliability check (an extension, not yet run)

Written 2026-12-15 01:49 EST (06:49 UTC), before any ensemble number existed and before the D2 replication was run.

- What: average the probability maps of the three training seeds of each fold, add two image-only features of seed agreement (`seed_frac_spread`, `seed_pair_dice`) to the candidates, and repeat E3 and E4 (both orders) on the ensemble, with inner ensembles for calibration. All choices are fixed in `logs/e8_choices_before_run.md`.
- Why: the fast-scan failures above 5 pp differ between training runs; three models cost computing time, not beam time.
- Status of the evidence: post hoc. The seed spread was seen to rank held-out error on 14 Dec (0.63), and which fields fail on which seed is known. Exploratory only; it changes no preregistered analysis.
- Status: started under Neal's instruction of 15 Dec 01:45 EST to keep improving the stop rule; reporting it, and entering it in the Deviations section, needs Neal's decision.
