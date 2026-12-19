# E9 (extrapolation guard; post hoc, found after D2): choices fixed before its numbers are computed

Written 2026-12-15 02:38 EST (2026-12-15 07:38 UTC). No E9 number has been computed. `results/e9_guard` did not exist.

## What had been seen (why this is post hoc)

- The D2 replication (run 02:34-02:36 EST): the BSE-only order accepted 1 and 2 fields outside 5 pp on seeds 1 and 2, all in the as-cast fold at the fast scan, two of them with a predicted error clipped at 0.00 pp.
- Then, at 02:37 EST, the `extrapolated_*` columns of `heldout.csv` for the states `bse_low` and `bse_low+bse_high`, in `results/e3`, `results/e3_seed1` and `results/e3_seed2` (the look announced in `logs/d2_choices_before_run.md`). These columns were written by the E3 code from the start; they say whether a held-out field's feature lies outside the range of that feature over the fold's 8 calibration fields. Seen in that look: all three D2 wrong accepts have a chosen-model feature outside the calibration range; so do several fields that were accepted correctly (for example Q980_9h_AC_Detail_Vilella in every run), and one of the five wrong accepts of the preregistered order was not looked at.
- So the guard below was designed knowing that it removes the three D2 wrong accepts of the BSE-only order. That part is not evidence. What is not yet known, and is the reason to compute it: what the guard costs in coverage and beam, what it does in the preregistered order, and what it does to the primary analysis.

## Fixed choices

- Guard: at every stage, a field is accepted only if the predicted error is at most 5 pp and no feature of the fold's chosen model at that state is flagged `extrapolated` in `heldout.csv`. A field blocked by the guard is treated exactly like a field with a predicted error above 5 pp: the next view of the order is requested if the budget level allows it, otherwise the field is abstained. A constant model (no feature) is never blocked.
- No other change: same chosen models, fitted numbers, orders, tolerance, budget levels and region order as E4. Nothing is refitted. Computed from `heldout.csv` and the view costs in `policy_results.csv` by `scripts/e9_extrapolation_guard.py`; with the guard switched off the script must reproduce every `ours@` row of `policy_results.csv` (final state and accepted flag) before its guarded numbers are read.
- Runs covered: the primary analysis (risk models of inner seed 0 on outer seeds 0, 1, 2) and the D2 replications (seeds 1 and 2), both orders, all budget levels; B0 and B100 are reported in the table.
- Reported per run and order: wrong accepts, coverage, forced-answer error, accepted-only error, number of slow scans, raw beam ratio, each beside the unguarded value. One computation; no second variant of the guard (no one-sided version, no version limited to clipped predictions) will be tried.
- Status: post hoc with respect to everything including D2; exploratory; reported whatever it shows; it changes no preregistered analysis and does not replace the primary analysis or D2.

## After the run (added 2026-12-15 02:40 EST)

Computed once at 02:39 EST by `scripts/e9_extrapolation_guard.py` -> `results/e9_guard/`. Without the guard the replay equals all 600 `ours@` rows of the six E4 `policy_results.csv` files. With the guard, BSE-only order, largest budget: no wrong accept in the primary analysis (seeds 0, 1, 2) or in D2 (seeds 1, 2); coverage 0.75-0.92; 4 or 5 slow scans of 12 fields (raw beam 9.33-11.42 x); forced-answer error 1.82-2.12 pp. In the preregistered order the guard does not remove the wrong accepts (2-3 remain on seeds 1 and 2; in D2 seed 1 it adds one), because the fused BSE+SE failures are not extrapolations. The guard abstains on Q980_9h_AC_Detail_Vilella in every run although it is within 0.4 pp: its features are cleaner than those of any calibration field, and the guard as fixed is two-sided. No other variant was computed.
