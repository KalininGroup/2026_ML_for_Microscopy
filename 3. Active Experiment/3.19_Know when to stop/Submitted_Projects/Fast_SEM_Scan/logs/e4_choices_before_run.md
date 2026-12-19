# E4 (stop rule and controls): choices fixed before any reliability or stop-rule result

Written 2026-12-15 00:12 EST (2026-12-15 05:12 UTC). Neither `results/e3` nor `results/e4` existed: E3 had not been run on challenge data. PREREGISTRATION.md sections 6 and 8 leave these points open; they were fixed in the build brief.

- Budget levels as caps per fold of 4 regions: B0 no extra view; B1 low-dwell extras for every region, no high dwell; B25, B50, B100 low-dwell extras for every region and a high-dwell view for at most 1, 2, 4 regions.
- Regions are processed in the starter Dataset's order; a region reaching the high-dwell stage gets it while the cap is not used up, otherwise it abstains. The exact mean, min and max over all 24 orders is reported as a sensitivity line.
- The rule sees a cached probability map only for views it requested through the starter's Replay.
- Risk models are the frozen E3 models (risk_models.json), fitted on inner seed 0. Outer seed 0 is primary; outer seeds 1 and 2 are secondary with the same models.
- Controls on our segmenter: always_low, always_bse_se_low, always_high (bse_low+bse_high fused by the preregistered rule), always_all, always_se_low (that map alone), training_mean.
- Equal-cost random arm: per fold, each region gets a prefix of the view order; the set is the assignments whose fold cost equals ours, separately for the charged and the SE-free convention; seeds 0-19 plus exact mean, min, max. Answers are forced (no abstention) and compared with our forced-answer error.
- Random abstention: same number of abstentions per fold as ours, enumerated exactly.
- Forced-answer error uses the estimate at the final acquired state, also for abstained regions.
- Risk-coverage curve per state and for our final states, against the random line and the oracle and worst orderings.
- The BSE-only arm (proposal P1) is run only if approved.
