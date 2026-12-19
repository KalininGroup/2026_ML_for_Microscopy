# v1.1 afternoon runs, 17 Dec 2026 (scripts/afternoon_v11.sh, log not committed)

Total API spend: stage B $0.548 (cap $1.50), stage C $0.496 (cap $1.00). Dry runs ran first; they printed no cost estimate.

## A. Closed-set physics-only, 30 exact TEST cases, LJ-only — **post-hoc (v1.1)**
Same cases, 3 candidates and method as the v1.0 baseline (results/final). v1.0 recomputed = published 23/30.
LJ-only: **25/30 (65–94 %)** vs 23/30 (58–90 %): H2Pc 12/15 (11), TOAT 7/7 (7), TOAT-Cl-2Br 6/8 (5).
Two flips, both ✗→✓ (H2Pc-120, TOAT-Cl-2Br-419), none ✓→✗. CIs overlap; closed set only. -> closed_set_test_lj.md

## B. Calibration (v1.0 code, worktree at tag v1.0 + dev-calibration's dev_extra_cases.csv,
confidence_signals.py and the 2-line run_eval change that stores the top-8 ranking)
- dev_calib_v10: 13 dev cases, top-1 3/13 (23 %, CI 8–50 %); truth in pool 3/13.
- Signals on dev (night_A1_dev_v23 + dev_calib_v10, 19 cases, 5 correct), AUROC (bootstrap 95 % CI):
  (a) agent confidence 0.85 (0.5–1.0, n = 9 — only 9 cases store it); (b) physics margin 0.50 (n = 18);
  (c) height consistency 0.67 (0.5–1.0, n = 13). Best on dev: (a). Platt on logit(a): a = 0.97, b = −0.005 (≈ identity).
- Applied unchanged to night_A2_test exact answered: signal available for 18/30 cases only.
  ECE on those 18: stated (top-1 p) 0.65 -> calibrated agent confidence **0.29**; Brier 0.61 -> 0.26.
  For comparison, the v1.0 Platt (results/final) gave test ECE 0.25 on all 30. Not an improvement; the change
  is mostly swapping physics p for the agent's own confidence. Test AUROC of (a): 0.65. -> calibration_test/

## C. Agent on the 15 TOAT-family exact TEST cases, --lj-only --bridged --generator — **post-hoc AND informed**
(the bridged generator family was designed knowing TOAT)
- **top-1 0/15 (0–20 %)**, top-3 0/15. v1.0 on the same 15 cases: 0/15.
- Truth anywhere in the candidate pool: 3/15 (v1.0: 0/15), but not in the top-8 that gets ranked.
- Core Tanimoto 0.219 (v1.0 0.205). ECE 0.75 (overconfident). -> v11_toat_test/
