# Track A: tip estimation and official 3.10 scoring

Status: In progress (see "State"). Updated: 2026-12-16 12:30 (starting brief written by the planning session on PC Nick).
This page is the handoff of track A. The session that runs the track keeps the "State" section current; other
sessions do not edit this page.

## Start here
Read, in this order: [protocol](../protocol.md), [current task](../current-task.md),
[milestone plan](2026-12-15-milestone-plan.md) (rules and packages A*, P0.4, P0.5),
[ADR-0003](../decisions/0003-scan-copilot-scope-and-working-mode.md),
[Auburn tip emulator](../concepts/auburn-tip-emulator.md) (especially "Spec facts"),
the critique sections "Fit to official 3.10 scoring" and "Tip estimation" in
[critique](2026-12-15-overview-critique.md), [gotchas](../gotchas.md).

## Scope
The guaranteed system for challenge 3.10: per-line measurements, a tip-event detector outside any model,
Villarrubia per segment, the tracker, and the official numbers with the replay audit. Two signals exist in the
project; this track owns the first one, "tip event" (the tip changed).

## Owns
`copilot/features/`, `copilot/detect/`, `copilot/tracker/`, `copilot/official/` (scoring wrapper, detector class,
seed lists), and the Villarrubia module once P0.1 has moved it into the package. Does not edit the simulator,
the viewer, the quality score or the shared interfaces file (changes to interfaces go through a merge session).

## Packages, in order
1. P0.4 scoring wrapper with the replay audit; baseline reproduced (38 of 40 missed, median 358 lines, macro-F1
   0.10). Does not depend on the shared interfaces: start at once.
2. P0.5 seed lists for training, tuning and clean-scan calibration, away from the official validation seeds and
   from afMLevel data.
3. A1 per-line measurements in numba. A2 tip-event detector through the official harness. A3 scan generation.
4. A4 tracker (segments, before and after tips, redo, three stripe states). A5 per-class analysis.
Done checks and times are in the milestone plan.

## Facts that save time
- The scored interface is `step(y, row_trace, row_retrace) -> (p_deg, class_probs)`; a miss or a premature trigger
  costs `n_lines - onset`; the class is read on the last line; onsets lie in lines 103-921.
- The blind-test run never calls `finalize()` and its CSV has no tip or surface columns, so reconstruction counts
  on val only. The blind-test package ships no simulator or metrics code: the detector must not import them.
- Villarrubia's running estimate only gets sharper: restart it after each event. Its threshold must be about six
  times the noise sigma.
- Official runs: deterministic, no state carried between scans. The free mode may carry tracker state.
- The transformer (track T) is built in parallel and may later become one more measurement for the detector.

## State

- **FINAL ALARM since 2026-12-16 12:20: `model_v3.npz` (candidate N1), one level 0.8743** (users' decision, relayed by
  `Hack_Supervisor`; commit `25219c5`, sha256 `97c1e08a...8963dfc`; the exact level 0.8742963088588617 is stored in the file). Other
  files by argument: `TipEventDetector(info, model="model_v2.npz")`. Track T's network fills radius and surface of the official
  table (users' decision): `copilot/detect/submission.py`. **This table replaces all earlier official tables on this page.**
  Harness, 50 val scans, causality audit passed; brackets 95 % from resampling the scans, no refit noise:

  | Alarm, level | clean alarms of 10 | missed / premature of 40 | latency median / mean | macro-F1 |
  |---|---|---|---|---|
  | **model_v3, 0.8743 (final)** | 2 [0, 5] | 5 [1, 10] / 4 [1, 8] | 22.5 [5, 115] / 135.7 [77, 202] | 0.696 [0.55, 0.81] |
  | model_v2, 0.8884 | 2 [0, 5] | 6 [2, 11] / 1 [0, 3] | 24 [6, 94] / 115.1 [64, 172] | 0.631 [0.49, 0.75] |
  | model_v1, 0.886 | 2 [0, 5] | 7 [3, 12] / 2 [0, 5] | 35 [13, 142] / 138.1 [87, 198] | 0.639 [0.49, 0.76] |
  | *Organisers' convention: level from val's clean scans* | | | | |
  | **model_v3, 0.9730** | 0 | 10 / 0 | 51 / 149.2 | 0.701 |
  | model_v2, 0.9911 | 0 | 14 / 0 | 77 / 172.4 | 0.611 |
  | model_v1, 0.9771 | 0 | 12 / 0 | 55 / 153.7 | 0.658 |
  | organisers' baseline, 0.8555 | 0 | 38 / 0 | 357.5 / 408.8 | 0.102 |

  | Tip behind the final alarm (nm, mean / median) | radius RMSE classes 1-2 (n 20) | surface RMSE (n 34) |
  |---|---|---|
  | **track T's network (official columns)** | 7.83 / 5.32 | 2.67 / 1.38 |
  | constant 18 nm | 9.65 / 8.08 | 3.18 / 1.43 |
  | Villarrubia | 9.96 / 7.79 | 3.48 / 1.80 |
  | no correction (nominal tip) | - | 4.40 / 2.48 |
  | organisers' baseline (its own alarm) | 12.07 / 9.58 | 3.64 / 2.58 |

  **State with it:** (1) model_v3 first failed one of 14 conditions fixed beforehand (false alarms on the organisers' scans, 455
  scans); a check on 3000 fresh scans, written down before it ran, cleared it (4.3 -> 4.7 %). (2) On val it alarms too early in 4
  damaged scans instead of 1, so its mean latency there is not better than model_v2's (change -20 to +74). (3) No gain shown on
  sparse scans; about half of the damage there stays unseen. (4) The radius gain of the network over the constant is clear on 102
  fresh scans (-2.5 nm [-3.2, -1.8]) but not settled on the 20 val scans (-1.8 [-4.1, +0.4]). (5) Both clean alarms on val are
  bacteria scenes made with an outside program (SimuScan); the 5 % target cannot be shown on 10 clean scans. On 3000 fresh
  clean scans of the organisers' simulator the rate is 4.7 % [4.0, 5.5].
  (6) The network looks at 128 lines: its estimate for the first block after the alarm also sees up to 127 lines from before it. A false
  alarm on a clean scan gives the network's tip for the rest of that scan, not 2 nm.
  Rerun: `conda run -n microhack python -m copilot.detect.submission` (own level, read from the model file); organisers' convention:
  `SCORE_WORKERS=5 conda run -n microhack python -m copilot.official.scoring copilot.detect.submission:SubmissionDetector val`. Logs
  `d2/official_v3.log`, `d2/official_v3_practice.log`; rows for constant and Villarrubia from `results/track_a/d16_tip_table.py`.
- **Command for the organisers (2026-12-16, supervisor's question 16):** `python -m copilot.detect.blind` with `AUBURN_ROOT` on their package;
  guide `copilot/detect/README.md`. It calls their `blind_submit.py` unchanged. That script's default level is 0.5, so `SubmissionDetector`
  (only this class, not the tracker or the demo) rescales its probability: 0.8743 becomes exactly 0.5, the order is kept. Their script
  without `--tau` gives the same CSV. Printed levels of this class therefore read 0.5 (own level) and 0.8925 (organisers' convention)
  where the table above says 0.8743 and 0.9730; all scores are unchanged. The blind CSV has no reconstruction columns and never calls `finalize`, so the network plays no
  part there. Tested from a clean clone in two freshly made environments: val table reproduced (with radius and surface through
  `copilot.detect.submission`), CSV byte-identical; also on an imitation of the blind package (val scans, random names, no scene fields,
  no scorer): same answers. `environment.yml` cannot be installed without an NVIDIA card (its PyTorch needs `__cuda`), hence
  `copilot/detect/environment-cpu.yml`. Linux and macOS: resolves, not run. For the public repository the command and the check need
  `copilot/{__init__,contracts}.py`, `copilot/{detect,features,learned,official,tip}/` and `scripts/auburn_fast.py`.
- **Second apex as evidence for the kind** (prepared 2026-12-16, waits for track T's overnight answer): `results/track_a/d18_second_apex_kind.py
  ANSWERS.csv` (scan_id, present, confidence), offline, rule fixed in its head, alarm untouched. Best case with every answer right: kind F1
  0.696 -> 0.719 (organisers' convention 0.701 -> 0.724), ONE scan better (scan_val_042, fracture called double tip). Reason: all 6 double
  tips with an alarm are already named correctly; the other 4 are missed by the alarm. Val therefore cannot show a gain.
- **How the alarm works now.** 28 measurements per line (`copilot/features/lines.py`) -> 165 inputs with memory of the scan (no line
  number) -> boosted trees, 1200 for the alarm -> probability times a warm-up 1 - exp(-(lines - 48) / 32) -> running maximum. One
  level by one rule (`tip_event.calibrate`): at most 5 % of clean scans alarm; official, mixed recorders and shown kinds (spikes, 512
  lines) count one third each. Training widened by those shown kinds (coverage; the level was not tuned on the demo seeds).
- **Evidence for the choice** (`results/track_a/d12_combined.py`, rules in its head; `d2/combined/verdict.md`): 4800 fresh scans, model_v2
  -> model_v3: missed 31.1 -> 29.6 % (p 0.001), missed or premature 32.1 -> 31.3 %, delay cost 230 -> 213, false alarms 6.4 -> 7.1 %; our loop
  8.4 -> 8.0 %. Demo scene at 512 lines, seeds 500-547: 48 of 48 found (model_v2 34), median delay 8.5 lines, no alarm without a change.
- **Double tip on the demo scene** (`d17_demo_double.py`): found 47 of 48, median delay 27 lines. The KIND the alarm names is not usable there
  (35 of 48 bluntings called a double tip): the kind must come from `copilot/doubletip/`.
- **Second change in one scan:** the tracker's detector for it still uses model_v1's trees, because its level (`REARM_LEVEL` 8.633) was
  measured on their scores. Not re-measured for model_v3 (supervisor, 2026-12-16: not now).
- **Tip estimate** (`d16_tip_table.py`, `d2/d16_model_v3.md`), 240 fresh organisers' scans, network / Villarrubia / constant 18 nm: radius RMSE mean
  7.79 / 11.99 / 10.27 nm, surface 2.07 / 2.46 / 2.34 nm (no correction 3.28), tip-shape error median 3.44 / 4.27 / 7.32 nm. On sparse scans the
  network's tip shape is worse than Villarrubia's (+1.4 nm [0.2, 2.6]); on double tips the surface gains little (-0.15 nm).
- **What the inputs are worth** (`d11_ablation.py`; mean delay cost without the family, reference 234 to 237 lines): top against valley 262,
  absolute sharpness 259, two-sided drop 254, steepest edge 252, double image 243, steps between lines 243. Line number: 239.5 WITH it, so
  dropping it costs nothing. Warm-up instead of line 103: +0.2. 80 of the inputs can go together (234.1 in small fits), but in the final
  round that short list was 1.5 % worse than the full one (limit 1 %), so it was not taken.
- **Independent check by track Q** (their scans, seeds from 40 million; numbers via `Hack_Supervisor`, not rerun here): 80 damaged scans, noticed
  69 / 70 / 71 with model_v1 / v2 / v3, median delay 26 / 16 / 10 lines, 1 false event in 20 undamaged scans with each.
- **Hand-in drafts** (users decide): `results/track_a/writeup_3_10_draft.md`, `official_figure.png` (report), `official_figure_slide.png` (video).
- **Tip break inside a line** (demo, `copilot/detect/midline.py`, fresh entries 20-59): 14 of 19 breaks with at least 20 differing pixels found, 14 of
  all 40; no flag in 40 undamaged twins; the marked pixel is a hint only. Not in the official alarm.
- **Tested and rejected, do not repeat** (details in the [history](../sessions/2026-12-16-124500-pc-tim-track-a-final-alarm.md)): line number as flat prior; own alarm level per
  scene type (v1) and on empty scans (v2: sparse missed 55.4 -> 52.7 %, false alarms 5.0 -> 6.7 %); model_v1 on empty scans; more sparse scans
  with the same trees, double weight on them; sudden-jump and scene inputs; classical double-tip check as an alarm; forward against
  backward pass on official scans (about chance); tip estimate as confirmation of an alarm; graded information weight; clean
  reference per scan. Feedback-loop signals on flat ground: outlook only, no simulator here models them. 90 degree rescan: outlook only.
- **Reserved seeds, never for training, choosing or levels:** 300-323, 400-423, 500-547; 7,000,000-7,099,999 (track B); 8,000,000-8,099,999;
  from 40,000,000 (track Q); official val. Used as final test lists: 13, 14, 16, 17.0 and 18 million.
- **Data on PC Tim, not in git:** `../HackathonNSF_ext/copilot_data/d2/` (lists, models, scores, verdicts). `c2_rows.npz` (1.4 GB) can go; needs the
  user's yes.
- **Critic's findings H1, H2, H4, M2 done** (one level, no line number, input table and named positions in `tip_event.py`, constructor arguments);
  H3: reconstruction kept, constant shown as a row. Nothing open in track A except on request. History up to 2026-12-16 12:28: [session](../sessions/2026-12-16-124500-pc-tim-track-a-final-alarm.md).
