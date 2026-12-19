# Session: PC Tim, track A: A2 detector trained, diagnosed on official val, improved

- Checkpoint: 2026-12-15T17:50:00+01:00
- Tool: Claude Code (session `Tim-A-API`)
- Task / plan: [track A](../plans/track-a-tip.md), [milestone plan](../plans/2026-12-15-milestone-plan.md)

## Outcome

- Completed: A2 tip-event detector runs through the official harness and passes the replay audit; A2 self-check
  added; sparse-scene lists and generator; valley-sharpness measurement; per-class table (A5).
- Partly: detection quality. Official val: 15 of 40 damaged scans missed, latency median 110.5 lines, macro-F1
  0.627 (start of the session: 28, 268.5, 0.411; organisers' baseline: 38, 358, 0.10).
- Unresolved: one clean official scan (`scan_val_005`, bacteria / SimuScan, 1 nm/px) scores 0.98 and sets the
  threshold; 12 of the 15 misses are analytic scans below that threshold. A refit on about twice the scans was
  running at the checkpoint.
- Not started: Villarrubia per segment in `finalize`, adapter to `copilot/contracts.py`, A4 tracker.

## Decisions and findings

All numbers, scripts and plots: [track A](../plans/track-a-tip.md), section "State".
- The detector code is right: the streaming class and the training path give identical p_deg on 220 scans.
- Clean official scans built on SimuScan images read as damage, because the scenes are sparse (a few large objects
  of different softness) and the detector compares sharpness with earlier in the same scan.
- User decisions: build sparse-scene surface kinds and lists; go on with measurement work; more training scans.
- Worked: sparse scenes in the fit (val misses 28 to 19); top against valley sharpness, `asym_h` (19 to 14);
  pixel-scale texture in the sparse scenes (own sparse list: misses 321 to 204 of 480; val unchanged).
- Did not work, do not repeat without a new idea: official train scans added to the fit (no gain); burst of the
  line-to-line second or third difference at the onset (an object entering the line looks the same); smoothing
  of the score over 1 to 64 lines (no effect). Weak: sideways jump of followed object edges (15 to 33 % at the
  onset on sparse scenes; not built).
- Doubt recorded, not tested: a tip estimate over a window against the earlier estimate has the same ambiguity as
  the sharpness measures.
- With the threshold set the official way on our own data (highest of 10 clean scans), 23 % of the damaged scans
  are lost in the official mix; val loses 37 %.
- Loader bug fixed: `load("train")` also took `train_sparse_*` chunks.

## Evidence and validation

- Run in this session on PC Tim with `F:\Anaconda\envs\microhack\python.exe` (bare interpreter): self-checks of
  `copilot.official.sparse`, `copilot.official.datasets`, `copilot.features.lines`, `copilot.detect.tip_event`
  ("all checks passed" each); official val through `copilot.official.scoring.score` with the audit, several
  times, last result for commit `2355566` as above.
- Gaps: every result is one model on one sample of scans; the hidden test's clean scans are unknown; sparse
  scenes are an imitation made from six official example images.

## Working state at checkpoint

- Repository `origin` = MicroHack_3, branch `main`, HEAD `2642f65` (merge; own work in `2355566`), pushed.
- Uncommitted: `copilot/detect/tip_event.py` (self-check), `copilot/detect/train.py` (every sixth line), this
  checkpoint's KB files. `copilot/detect/model_v1.npz` will be replaced by the running refit.
- Background job on PC Tim, started about 17:35: build of `train` 2000..5999 and `clean_calib` 1000..2999, then
  refit, official val, per-scan list. It dies with the Claude session.
- Outside git in `../HackathonNSF_ext/`: `copilot_data/features/` (28 measurements; 147 chunks when the build is
  complete), `copilot_data/features_22meas/`, `copilot_data/features_sparse_v1/` (old sets), earlier models
  `copilot_data/model_v1_*.npz`, `afmlevel-data/` (levelled images, 1.6 GB, unused), `simuscan/` (cloned
  repository, unused).
- `environment.yml` gained PyTorch (track T); `conda env update` not yet run on PC Tim.

## Handoff

Next concrete action: check that `../HackathonNSF_ext/copilot_data/features/` holds 147 chunks; if the refit did
not finish, run `python -m copilot.detect.train`, then
`python -m copilot.official.scoring copilot.detect.tip_event:TipEventDetector val` and
`python results/track_a/a2_val_per_scan.py`. Compare with 15 missed / macro-F1 0.627; keep the better model
(the committed one is `copilot_data/model_v1_2355566.npz`). Then commit by path, report to `Hack_Supervisor`.
Open question for the organisers (P0.6): how tau is set on the blind test (how many clean scans, which kinds).
