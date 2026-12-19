# Session: PC 3, track T: t3_doubletip evaluated, handoff before clearing

- Checkpoint: 2026-12-16T09:45:00+01:00
- Tool: Claude Code (track T session on PC 3)
- Task / plan: [track T](../plans/track-t-transformer.md); [morning report](../plans/2026-12-16-track-t-morning-report.md)
  (addendum 09:45); [morning regroup](../plans/2026-12-16-morning-regroup.md) point 4; previous snapshot
  [09:01](2026-12-16-090100-pc3-track-t-before-clear.md)

## Outcome
- Handoff steps 1 to 3 of the 09:01 snapshot done: `t3_doubletip` ended 09:20 after all 120,000 steps
  (`best.pt` = step 100,000, bounded error 2.11 nm, nominal 5.06); fair evaluation run; both overview figures redrawn
  with t3; morning report, track page, current task and log updated; committed and pushed (`4116b4c`, merge `e1432f2`).
- Step 4 (radius from the dense map) not started.

## Decisions and findings
- Double tips are not learned, also with one third more of them in the mix: 6.31 / 7.09 nm (1 / 5 nm/px) against
  6.28 / 7.11 for `t2_dense1` and 5.89 / 6.40 for the nominal tip. So the data weight is not the cause. Probable
  causes, not verified: the second apex cannot be told from the sample in one window, or the visibility proxy is loose.
- Small gains elsewhere: visible-change error 4.01 -> 3.83 nm; radius RMSE 8.06 (`tune`) / 13.19 (`tune_sparse`)
  against 9.88 / 9.47 for the constant 18 nm tip (still loses on `tune_sparse`). `t3_doubletip/best.pt` is the best
  dense model now (its class head is biased toward double tips).
- Users' code-critique decisions ([critique](../plans/2026-12-16-code-critique.md)) relayed to tracks A, B, Q only, but
  two touch track T code, proposal not acted on: H2 (drop the fixed 103-line onset) applies to
  `copilot/learned/detector.py:28`; M2 (no switching by environment variables) may apply to `detector.py`'s
  `COPILOT_TIPNET` / `COPILOT_TIPNET_EVERY`. Ask the users whether to change it.

## Evidence and validation
- `results/track_t/t2_fair_eval_t3_doubletip.json` / `.png`, `t2_radius_rmse.json` (t3 entry, step 100,000),
  `t2_results_overview.png`, `t2_training_curves.png` (viewed after redraw). Log: `<runs>/t3_doubletip/log.jsonl`.

## Working state at checkpoint
- Repo `main` at `e1432f2`, in sync with `origin`, clean before this checkpoint (this snapshot and its index/log/current-task
  lines are uncommitted until the next sync).
- No training or Python process on PC 3 (checked 09:43). Two session-only hourly `/git-sync` cron jobs existed
  (`3d06cbed`, `089192f9`; duplicates); they end with the session. Recreate one in the next session if wanted.

## Handoff
Next: radius from the dense kernel map (curvature at the apex) of `t3_doubletip/best.pt`, checked with
`results/track_t/t2_radius_rmse.py` against the constant 18 nm tip on both `tune` and `tune_sparse`; deadline 18:00
(regroup point 4): if it does not beat it on both, the network is a tip-shape picture in the demo only. Then the
official val score with the best dense model. Ask the users first about H2 / M2 in `copilot/learned/detector.py`.
