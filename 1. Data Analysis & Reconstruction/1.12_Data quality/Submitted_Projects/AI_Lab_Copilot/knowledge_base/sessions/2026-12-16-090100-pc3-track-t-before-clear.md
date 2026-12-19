# Session: PC 3, track T: night runs done, morning report, handoff before clearing

- Checkpoint: 2026-12-16T09:01:01+01:00
- Tool: Claude Code (session "track PC3" = track T on PC 3; reports flow through git; the supervisor
  session runs under another account and is reached only through the user)
- Task / plan: [track T](../plans/track-t-transformer.md); [morning report](../plans/2026-12-16-track-t-morning-report.md);
  previous snapshot [21:45](2026-12-15-214500-pc3-track-t-fair-eval-dense.md)

## Outcome
- Night: `t1_run1` (lobe model) and `t2_dense1` (dense map) finished; `t3_doubletip` (dense, double tips 25 -> 33 %
  of changed-tip windows, warm start from `t2_dense1`) started 06:12 after its options passed the self-check; it runs
  detached until 09:50 (step 105,000 at 09:01, bounded eval error 2.12 nm vs nominal 5.06).
- Fair evaluation of both night models and radius RMSE vs track A's bar: in the morning report.
- Figures: `results/track_t/t2_results_overview.png` (per class and radius), `t2_training_curves.png` (all runs over
  steps), script `t2_overview.py` (re-run after 09:50 to add t3).
- Env updated (scikit-learn, mcp by pip). Hourly `/git-sync` cron job existed in this session only; it ends with the
  session (recreate in the next session if still wanted: CronCreate "0 * * * *" with the git-sync prompt).

## Decisions and findings
- Last night's queue of `t3_doubletip` was refused at 23:40 (memory: 1.1 GB RAM free; two dense trainings with four
  loader workers each do not fit) and started at 06:12 instead, when it was safe.
- Dense model: blunting / fracture / debris errors are about a third of the nominal tip's; double tips not learned.
- Radius from the apex head beats the 18 nm bar on tune (8.5 vs 9.9) but not tune_sparse (13.6 vs 9.5).

## Evidence and validation
- `results/track_t/t2_fair_eval_t1_run1.json`, `t2_fair_eval_t2_dense1.json`, `t2_radius_rmse.json`; self-checks of
  `copilot.learned.train` (06:10) and `.infer` with a dense checkpoint (21:45) passed.

## Working state at checkpoint
- Repo `main`, pushed after this checkpoint; nothing uncommitted of track T.
- Running: `t3_doubletip` (detached; output `../HackathonNSF_ext/copilot_data/learned/runs/t3_doubletip/`). No other
  training. Snapshot of its 80,000-step model: `runs/t3_doubletip_snapshot_morning.pt`.

## Handoff
Next session (after 09:50): (1) `T2_NO_VILL=1 python results/track_t/t2_fair_eval.py <runs>/t3_doubletip/best.pt 0 _t3_doubletip`;
(2) delete the `t3_doubletip` entry from `results/track_t/t2_radius_rmse.json` if present and run
`python results/track_t/t2_overview.py` (adds t3 to both figures); (3) update the morning report and the track page
with the double-tip row; (4) next work: radius from the dense map, official val score with the best dense model.
