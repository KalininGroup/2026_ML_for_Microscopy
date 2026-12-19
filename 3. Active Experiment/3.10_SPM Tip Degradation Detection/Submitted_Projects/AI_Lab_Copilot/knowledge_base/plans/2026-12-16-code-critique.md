# Code critique: overcomplicated or data-fitted parts (2026-12-16)

Status: Active (users decided per finding 2026-12-16, see the end). Condensed by the supervisor from the report of an Opus critic subagent (read-only, HEAD `616bb4c`,
nothing run). The users asked for it: the hackathon rewards good design and good ideas. Claims are the critic's
reading of code and KB; check a finding in the code before acting on it. Owners decide per finding.

## High
- **H1 Too many alarm levels (track A).** `copilot/detect/tip_event.py:31-34` (`TAU = 0.886`),
  `copilot/control/false_alarms.py:55` (`STRICT_TAU = 0.971`), `false_alarms_repeat.py:91`, seven levels in all across
  both models. 0.971 is "just above" one official SimuScan train scan; case 1 was redefined after a result.
  Suggestion: one function `calibrate(model, clean_scans, far=0.05)`, level stored in the model file, official numbers
  at that single level (optionally one row at the organisers' own rule); remove `STRICT_TAU` and the case-1 construct.
- **H2 The detector carries the generator's onset prior (track A).** `tip_event.py:30` (`FIRST_LINE = 103`), line
  index `y`, `n_info`, `info_frac` as tree inputs (`tip_event.py:41,97,173-174`), copy in `copilot/learned/detector.py:28`,
  same wait in `copilot/tracker/tracker.py:15-22`. Suggestion: drop those inputs, replace 103 by a warm-up derived from
  the detector's own windows, state the measured cost; or keep and state it plainly in the write-up.
- **H3 The radius output is mostly a constant behind Villarrubia machinery (track A).**
  `copilot/detect/segment_tip.py:41-47` (`FALLBACK_NM = 18.0`, `MAX_RADIUS_NM = 40.0`), `tracker.py:286-289`,
  `copilot/mcp/real.py:46`. The KB itself records that a constant 18 nm after the split scores better. Suggestion:
  "split at the alarm, then a stated prior radius computed in code from the training lists"; Villarrubia optional;
  show the constant as baseline row.
- **H4 Hand-built feature machine (track A).** `tip_event.py:35-174`, `copilot/features/lines.py:40-283`: 120 inputs,
  state slots addressed by bare integers, many literals without origin. Suggestion: a feature table with one rationale
  per family and the existing ablations; cut the 8 per-drop statistics to about 3 with the ablation shown; named state.

## Medium
- **M1** `copilot/official/sparse.py` reads as tuned until val looked right. Present as domain randomisation of the
  four scene kinds in the spec, freeze the version, say val only diagnosed the gap.
- **M2** Two models, switched by environment variables and monkeypatching (`false_alarms_repeat.py:26-46`).
  Suggestion: `TipEventDetector(scan_info, model=..., tau=...)`, same for the tracker.
- **M3** Experiment harnesses inside the package (`copilot/quality/bench.py`, `repeat_bench.py`,
  `copilot/control/false_alarms*.py`, `control/bench.py`; `results/track_a/d2_mixed.py`). Move to `experiments/`, keep
  `copilot/` to runtime parts.
- **M4** `copilot/quality/metrics.py:107-124` exports 32 candidates; the chosen estimator "fails by design" in its own
  bench text. Export only what `score.quality_score` uses; candidates and ranking to an appendix script.
- **M5** Track Q per-dataset branches: "Bob" split hard-coded at file 9 (`results/track_q/report_card.py:23`,
  `repeat_pairs.py:15`) although `nhf._runs` finds runs; `trusted_detail_predicted_nm` is exactly 4.583 nm (the floor
  set by hand-listed band edges, `repeat.py:35`) for 22 of 40 files. Use `_runs`, log-spaced edges from the pixel
  size, report the floor as "at most 4.6 nm (limit of the method)".
- **M6** Demo brain tuned around other parts' thresholds (`copilot/mcp/real.py:165-180`, `quality/segments.py:31`
  `MIN_CONFIDENCE = 0.11` just above the tracker's 0.1; seed 0 chosen because the chain works on it). Label seed 0 as
  a chosen example, show the 24-seed table beside it, expose a `tip_usable` flag.
- **M7** Tracker layered on the detector's private fields (`tracker.py:98-121`); module docstring holds an experiment log.
- **M8** Docstrings read as lab notebooks (dates, session names, local paths). `nhf.py:16`, `official/scoring.py:34`,
  `samples/silicon.py:3` mention `knowledge_base/`, which the publish denylist blocks: the leak scan will fail there.
- **M9** Dead and duplicate code: `copilot/quality/placeholder.py` unused; `scripts/dt_feedback.py`, `afm_loop.py`,
  `auburn_pid.py` superseded; the package imports `auburn_fast` from `scripts/`; five plane-fit helpers, four rough-field
  generators, two viewers, three oracles.
- **M10** `copilot/quality/line_level.py`: 24 module knobs; leave out of the submission or reduce to the core idea.

## Low
- **L1** Loss weights and schedule of the tip network without stated origin (`copilot/learned/train.py:12-16`).
- **L2** Speed-planner constants (`copilot/control/speed.py`); mitigated by `control/bench.py --tune`; add pointers.
- **L3** Two meanings of "fresh tip" (10 nm in `quality/score.py:55`, 2 nm in the 3.10 world).
- **L4** Undocumented probe scripts in `results/track_a` (`a4_*`), no index of about 45 scripts.
- **L5** `results/track_a/a2_smooth_choice.py` prints val outcomes beside the smoothing choice; say val did not choose.

## The five changes with the most effect (critic)
1. One model, one level, set by one written rule, passed as constructor arguments.
2. Remove or disclose the generator priors (`FIRST_LINE`, line-number inputs).
3. Radius = split at the alarm plus a stated prior radius; Villarrubia optional; constant shown as baseline.
4. Split runtime from experiments.
5. Core docstrings as design notes; feature table; merge duplicates; clears the publish leak scan.

## Already clean (critic)
`copilot/quality/metrics.py` and `repeat.py` (derived from a stated loop model, nothing fitted to a data set),
`copilot/sim/afm_sim.py`, `copilot/contracts.py`, `copilot/log`, `copilot/official/scoring.py` and `datasets.py`
(organisers' code unchanged, replay audit, disjoint seeds), `copilot/control/bench.py` (separate tune and test seeds),
and the evaluation discipline (rules fixed before results, refit and bootstrap ranges, negative probes recorded).

## Users' decisions (2026-12-16, late morning; relayed to tracks A, B, Q by the supervisor)
- H1 agreed: one level by one written rule, stored with the model, constructor arguments.
- H2 agreed: drop the line-number inputs; replace the fixed 103 lines by a soft warm-up; state what was chosen.
- H3 not as proposed: tip-shape estimation and reconstruction is a must-have and the core of track T. Keep the
  reconstruction path, show the constant as baseline, prepare for track T's estimate.
- H4 agreed.
- M2 agreed (no switching by environment variables). M3: move the test benches later, before publishing.
  M4, M5: fine to do. M6: demo is fine as it is. M8: mentioning the knowledge base is fine (adjust the publish
  denylist before publishing). Dates in code: 12 date stamps in 10 files under `copilot/` (comments and docstrings).
- M10 / levelling file: "You can use that file" (use in the project; whether it may be published is being confirmed).
- SimuScan: availability and installation are checked on PC Tim by session `Tim-SimuScan` (separate conda env,
  outside the repo).
