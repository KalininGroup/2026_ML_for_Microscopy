# Session: PC Tim, track A: handoff before clearing the session

- Checkpoint: 2026-12-15T18:02:21+01:00
- Tool: Claude Code (session `Tim-A-API`)
- Task / plan: [track A](../plans/track-a-tip.md), [milestone plan](../plans/2026-12-15-milestone-plan.md)
- Continues: [session 2026-12-15-175000](2026-12-15-175000-pc-tim-track-a-a2-detector.md) (what worked, what failed)

## Outcome

- Completed since the last snapshot: refit of the A2 detector on 11250 scans plus clean scans; A2 self-check;
  overview figure ground truth against prediction; everything committed and pushed.
- Official val with the committed model (harness, audit passed): 13 of 40 damaged scans missed, latency median
  63 lines, macro-F1 0.642, at tau 0.977 (just above the highest clean val scan). At tau 0.915 (from our own
  clean scans): 9 missed, 2 premature, median 43, but 2 of 10 clean val scans alarm.
- Unresolved: the two clean bacteria / SimuScan val scans creep up to 0.977 without any event.

## Decisions and findings

- **User, 2026-12-15, on the proposal below: "Agreed on your proposal. Think about and test the adaptive idea if
  you think it's worth it."** The proposal was:
  1. Replace the hard "line has structure" gate in `copilot.detect.tip_event.accumulate` by a graded weight for
     how much a line can tell about the tip, for example from the Villarrubia certainty map
     (`copilot/tip/villarrubia.py::certainty_map`). The user's idea behind it: the detector's confidence should
     be low where nothing sharp is seen, and that can act as an adaptive threshold.
  2. Fix the alarm level from our own clean scans (plus the 40 official clean ones) and report val at that level
     with the false-alarm count next to it. Decide the level after 1, because 1 changes the clean scores.
- The alarm level is set by the submitter: `code/evaluation/blind_submit.py` takes `--tau` (default 0.5).
- The gate hides events: a debris pickup on a grating removes the relief, all later lines are skipped, p_deg
  stays 0. Without the gate one more val scan is found, clean scans unchanged.
- Villarrubia is tested (self-check passes on PC Tim, 0.05 s per 1024 x 1024 image in partial mode, certainty
  map included) and connected to nothing.
- Doubt to keep in mind for 1 (reasoning, not tested): a tip estimate compared between windows has the same
  ambiguity as the sharpness measures. The certainty map is used here for something else: as a measure of
  information per line, not as a tip comparison.
- Details and all numbers: [track A](../plans/track-a-tip.md), section "State".

## Evidence and validation

- Run in this session on PC Tim (bare interpreter `F:\Anaconda\envs\microhack\python.exe`):
  `python -m copilot.detect.tip_event` ("all checks passed"), `python -m copilot.tip.villarrubia` ("all checks
  passed"), official val through `copilot.official.scoring.score` with the audit, `results/track_a/a2_gate_check.py`.
- Figure to look at first: `results/track_a/state_overview.png` (script `state_overview.py`).
- Gaps: one model, one sample; hidden test unknown; sparse scenes are an imitation.

## Working state at checkpoint

- Repository `origin` = MicroHack_3, branch `main`. Track A work is in commit `5869b00`, merged and pushed as
  `edc0aeb`; this snapshot and its index entries follow in one more commit.
- No background job running. Nothing uncommitted except what the next session creates.
- Outside git, `../HackathonNSF_ext/copilot_data/`: `features/` (28 measurements, 147 chunks: train 6000,
  clean_calib 3000, tune 600, train_sparse 3000, clean_sparse 1500, tune_sparse 600), older sets
  `features_22meas/`, `features_sparse_v1/`, earlier models `model_v1_*.npz`. Also `../HackathonNSF_ext/
  afmlevel-data/` (1.6 GB, unused) and `simuscan/` (unused).
- `environment.yml` gained PyTorch from track T; `conda env update -n microhack -f environment.yml --prune` not
  yet run on PC Tim (a person's step).
- Track T trained on sparse windows from before the textured sparse scenes (their log entry of 2026-12-15).

## Handoff

Next concrete action: work package "graded information weight" (proposal 1 above).
1. Look at `results/track_a/state_overview.png` and read "State" of the track page from "Refit on 11250" down.
2. Probe before building, as in `results/track_a/a5_*_probe.py`: a per-line information measure (share of pixels
   certified by `certainty_map` on a window of recent lines, or a cheaper stand-in such as the count of edges
   steep enough to be tip-limited), then p_deg from the tree scores weighted by it. Judge on official val and on
   `tune` / `tune_sparse` at a fixed tau from our clean scans: clean alarms, missed, premature, latency.
   `results/track_a/a2_gate_check.py` and `a2_smooth_choice.py` show how to do this offline without refitting.
3. Build it only if the clean bacteria scans fall clearly while the damaged scans stay. Keep `step` causal and
   deterministic; rerun `python -m copilot.detect.tip_event` and the official val scoring with the audit.
4. Then propose the alarm level to the user (proposal 2), report the numbers to `Hack_Supervisor`.
After that, plan order: Villarrubia per segment in `finalize`, adapter to `copilot/contracts.py`, A4 tracker.
