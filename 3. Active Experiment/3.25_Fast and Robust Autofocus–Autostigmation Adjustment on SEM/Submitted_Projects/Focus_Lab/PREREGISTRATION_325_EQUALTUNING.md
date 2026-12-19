# 3.25 · Equal tuning on recorded SEM windows

Local registration time is in the first line below. Preserve this document and its SHA-256 receipt alongside every run. Any change after sealing needs a dated amendment. This record supplies local ordering, without external timestamp certification.

Registered at 2026-12-16T12:53:14.6604226+01:00. Source commit eb2e00d291125627b7aa1f6a3cb9e7ad08bb4d12. Challenge 3.25 only.

## Scope, evidence already seen and hypothesis

Question: does adding two-sided focus probes and learned corrections justify its cost when both controller families know the limits and get the same search choices? The earlier Window 325 study kept the hybrid fixed while reselecting search. Both investigators proposed equal tuning, and the subsequent headroom critique recommended caution. All 40 volumes, earlier learned outcomes on other windows and a three-schedule classical feasibility check on this exact width have already been examined. Four-scale search at schedules 1, 2→1 and 3→1 gave 85.55%, 89.08% and 88.63% on this width. Half the starts cannot take a two-sided focus pair. At 2→1, the optimistic repair ceiling with unchanged fallback is +5.46 points. These are exploratory reused data. A local prespecification can constrain the new comparison but cannot create fresh specimens. No claim of independent materials, physical deployment or new benchmark leadership.

Predict the hybrid will fail at least one of the conditions below. Passing all three would change the recommendation for this window. A competing explanation is that search choices and probe cost account for earlier differences. The zero-command arm measures the cost of the same probe routine when the landing displacement is zero. It need not follow the learned path.

## Geometry and information audit

Use the SEM-FASTGym V1.0 control-study indices and all 40 cached feature grids with the original PNGs for blur-controlled scores. For each of 64 k and 64 r in {0,1,2,3}³ per volume, use inclusive physical grid limits [−k,3−k], expert zero, physical start r−k. The controller sees only relative limits [−r,3−r], acquired score history and authorized focus-pair features. No position labels, source IDs, crop indices, neighboring scores without acquisition or carry-over. Full factorial, 163,840 placements per arm over seven acquisition dates. All 56 boundary target locations per cube remain in scope. No width-five primary.

Before scoring verify grid and score inputs, rectangular support, identical visible boxes for all targets given a local start and the 1/64 single-stop probability. Reject geometry if blind final-stop success exceeds 2%. Check actual control paths on constant scores with identical dummy corrections. A blind route can visit at most 25/64 different targets at this budget. The score for visiting does not imply a correct stop.

## Frozen policies and costs

Use the existing diagnostics/Window 325/motion.py Recorded and bounded semantics, camera cap 25. Charge the initial frame, every probe, landing, repeat, invalid request and return. Reusing an acquired value is free. Final physical position must be the expert setting on focus and both stigmators. Count fixed convergence and explicit budget-guard stops at the chosen point as in the earlier protocol. Invalid moves and truncations fail. Separately report guard counts and fixed-convergence-only exact stops. No truth-based early stop. Report mean Manhattan travel in grid units and charged requests, never infer seconds or wear.

One ordered menu from tune.py. Raw gradient energy, half-scale log energy, blur-controlled energy, four-scale mean log energy. Within each, use (1), (2,1), (3,1) in this order. Arms:
1. Classical bounded coordinate search. Select over all 12.
2. Hybrid. Same search and 12 choices after up to two learned corrections. Preserve paired ±1 focus probes, nearest integer moves clipped to ±3 then to bounds, early zero stop of corrections and current behavior when no pair is legal. No retuning the regressor. Same 64-tree ExtraTrees, seed 325, fraction 0.65, minimum leaf 6, 32 paired features and equal volume weights in control-study/learn.py. Use single-thread prediction for deterministic accumulation.
3. Probe control. Same 12 choices, mode probe, zero commands for both rounds where legal. Honor the existing mode's repeat and return charges.
4. Four-scale bounded search. Constrain the score to four-scale, select among the same three schedules. This nested subset is the scale ablation. If it coincides with classical, show the tie. It has no additional tuning advantage.

## Nested selection

Hold each date out once. For the other six dates, hold each inner date out once. Fit the regressor only on the remaining five dates and score every hybrid configuration on the inner validation date. Reuse models trained on the same unordered set. Non-learned candidate trajectories are independent of fitting and may be cached by volume once. Rank each arm separately by highest unrounded mean exact-stop rate across the six validation dates, then lower unrounded mean request cost, then earlier menu index. Use exact rational averages for ties. Never feed an outer date to inner selection. Refit on six training dates for that outer test. Compare primary hybrid vs classical independently selected. Also show the probe and four-scale controls, hybrid minus its schedule-matched search and probe, probe-eligible vs other starts, and paired wins/losses. The primary represents whole policies. Do not attribute an advantage to learning alone if matched ablations fail.

## Decision and uncertainty

Weight starts and windows equally in each volume, volumes equally within date and the seven dates equally for headline estimates. Primary gain is the paired difference in percentage points at 25. Require gain ≥5.0, strictly positive on at least 6/7 dates and strictly positive on every deletion of one date from the seven paired outcomes. Any failure rejects a hybrid-win claim for this protocol. Do not change the margin or switch denominators. Give raw totals, per-date results and descriptive two-sided 95% Student t intervals with six degrees of freedom for date means and paired differences. These intervals are descriptive because dates may share specimens and training folds overlap. Report leave-one-out range and every failure. No tests treating placements as independent specimens.

## Verification and release

Before scoring, lock source code and input digests. Validate accelerated logic against the archived Python controller on artificial cases and compare final selected trajectories and receipts with that reference. Stop on mismatch. Save per-volume and per-date selection tallies, outer receipts, cohort assignments, hashes, software versions and decision flags. Verify independently with the original controller and recalculate selection, per-date means, intervals and decisions. No edits to prior runs. No contact with physical instruments. No publication or submission.

