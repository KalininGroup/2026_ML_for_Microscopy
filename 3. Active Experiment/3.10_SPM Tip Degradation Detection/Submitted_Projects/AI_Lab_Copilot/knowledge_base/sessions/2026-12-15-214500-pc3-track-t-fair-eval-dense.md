# Session: PC 3, track T: figures, fair evaluation, dense tip model, two overnight runs

- Checkpoint: 2026-12-15T21:45:00+01:00
- Tool: Claude Code (session "track PC3" = track T on PC 3; reports flow through git)
- Task / plan: [track T](../plans/track-t-transformer.md); previous snapshot
  [18:40](2026-12-15-184016-pc3-track-t-setup-t1-t2.md)

## Outcome
- Figures in `results/track_t/` (t1_*): tip accuracy, own-error estimate, tip gallery, training data. The user judged
  the tip estimate still very inaccurate; the figures agree (blurred shapes, radius output unused).
- Fair evaluation (`results/track_t/t2_fair_eval.py`): windows where the change is visible, bounded error, against
  the nominal tip and Villarrubia. Step-40,000 lobe model: 6.87 nm vs nominal 10.21 vs Villarrubia 16.6-19.2.
- Dense tip model built (`tipnet.TipNetDense`, `train.py --model dense --union-train`); at 6,000 steps it beats the
  lobe model on the fair test (8.55 vs 9.25 nm, nominal 10.21); confounded by training on both sparse versions.
- Second overnight run `t2_dense1` started 20:37 next to `t1_run1`.
- Relays handled: call the network on every line if it helps (track A); `t1_run1` trains on older sparse data,
  which may help (orchestrator, user): next runs use both versions.
- Not done: official val score with a final model; T3 (Villarrubia per segment of track A, ColabBTR);
  `environment.yml` update (waits for the runs).

## Decisions and findings
- Measure: `union_l1` (pixels where either tip touches) replaces the target-normalised error for comparisons; the
  old one explodes for broad estimates. Dense training uses it as its loss.
- Villarrubia with our settings is a valid but very blunt outer bound; 1.5 sigma carves below the truth; full mode is
  300-500x slower. Compare with track A's `copilot/detect/segment_tip.py` before quoting a Villarrubia number.
- Both designs memorise 64 windows equally (about 1.2 nm): the blur on unseen windows is averaging, not capacity.
- Correction made in this session: the first comparison with track A used its older detector number.

## Evidence and validation
- Self-checks passing after the changes (run this session): `copilot.learned.tipnet`, `.train`, `.infer` (random
  model, `sanity2/best.pt`, `sanity_dense/best.pt`), `.data`; `.detector` passed earlier (18:30).
- Fair-eval numbers: `results/track_t/t2_fair_eval*.json`; figures `t2_fair_eval*.png`.

## Working state at checkpoint
- Repo `main`; this checkpoint and the code since `d8df871` are committed and pushed by the git-sync that follows.
- Running (detached, survive the session): `t1_run1` (stops about 02:40, budget) and `t2_dense1` (about 05:40);
  outputs in `../HackathonNSF_ext/copilot_data/learned/runs/`. Restarting the same command resumes a run.
- Data: `<data>/learned/windows/` (sparse v1), `<data>/learned/windows_v2/` (sparse v2 only).

## Handoff
Next (morning): read both runs' `log.jsonl`; `T2_NO_VILL=1 python results/track_t/t2_fair_eval.py <best.pt> 0 _<run>`
for both final models; official val score (`python -m copilot.learned.detector val <k>` with `COPILOT_TIPNET`) with the
better one, call interval tuned on tune; `conda env update` once no run is active; then T3.
