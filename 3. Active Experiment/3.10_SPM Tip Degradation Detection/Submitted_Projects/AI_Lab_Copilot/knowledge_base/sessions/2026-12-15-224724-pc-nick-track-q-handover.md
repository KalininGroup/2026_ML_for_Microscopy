# Session: PC Nick, track Q: quality score, real structure against noise, handover

- Checkpoint: 2026-12-15T22:47:24+01:00
- Tool: Claude Code (session `Nick-Q-Quality`; successor `Nick-Q-Quality_Continue`)
- Task / plan: [track Q](../plans/track-q-quality.md), [night plan](../plans/2026-12-15-night-plan.md)

## Outcome
- Metric bench, score, loader for the Nanosurf files, tip part and segment scores built in `copilot/quality/`.
- Must-have done: report card of the 40 real files (`results/track_q/report_card.png`, `.csv`).
- Real structure separated from noise with Nanosurf's own repeat scans (`copilot/quality/repeat.py`,
  `results/track_q/repeat_figure.png`).
- Open: the night job's result, the write-up text, the graphite loader, the tip shape from track T.

## Decisions and findings
All on the [track page](../plans/track-q-quality.md). Approaches that failed or were corrected:
- The single within grade mixed noise and lag; noise and lag are separate since this evening.
- The regression for the error-signal scale reads low with noise (0.62 for a true 1); `fit_error_scale` replaces it.
- The truth of the bench was the pixel centre; it is the pixel mean now.
- Forward against backward without removing the lag makes the images look far noisier than they are.
- The tip grade with the tracker's tip was first reported too positively (withheld scans counted as fine).
- A classic noise filter cannot raise the agreement within a band of detail size; Gaussian and median filters were worse
  than the plain mean of both directions.

## Evidence and validation
- Self-checks passed when last changed (this session): `metrics`, `score`, `nhf`, `segments`, `repeat`, `line_level`,
  `placeholder` in `copilot/quality/`. Not rerun at this checkpoint.
- Rerun at this checkpoint: `repeat_pairs.py`, output identical to the stored file.
- `Hack_Supervisor` reproduced the full bench sweep on PC Tim (4215 rows).
- `repeat_bench.py`: tested with 10 pairs only, no conclusion yet.

## Working state at checkpoint
- Repo `main`; everything of track Q is committed with this checkpoint and pushed by the git-sync that follows.
- Running on PC Nick: track B's `false_alarms` (process 14688) and the detached waiter of track Q (process 44444).
- Results outside the repo on PC Nick: folders `q_bench`, `q_bench_holdout`, `q_bench_pixelmean`, `q_repeat_bench` next to the
  other external data (path in `CLAUDE.local.md`).

## Handoff
The successor reads the night job's result and reports it; steps 1 to 4 at the top of the track page's State section.
