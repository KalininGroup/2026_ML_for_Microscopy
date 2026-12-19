# Session: PC 3, track T: radius, live tip maps, why double tips are not learned

- Checkpoint: 2026-12-16T10:44:36+01:00
- Tool: Claude Code (track T session on PC 3)
- Task / plan: [track T](../plans/track-t-transformer.md) (start prompt at its top); [messages to the supervisor](../messages/t-to-supervisor.md)

## Outcome
- Radius from the tip map: done, beats the constant 18 nm per window and per scan (true change line), with a stated fallback.
- Delivered and on origin: `copilot/learned/tip_map.py` (`LiveTipMap` for track B's viewer, `block_estimate` for track A's
  `segment_tip.reconstruct`), `copilot/learned/radius.py`, model `copilot/learned/models/t3_doubletip.pt` (36 MB, sha256
  4d93c620...0176b; the user approved committing it). `detector.py` without the 103-line onset and environment variables.
- Headline table (tip-shape error, image error after tip removal, with ranges): on the track page; figure `t3_tip_removed.png`.
- Double tips: cause found with good support, plan written and OKed by the supervisor with its marks; nothing trained yet.
- Hold-first-map option (`LiveTipMap(hold=True)`, default off): built, its check is running.

## Decisions and findings
Users, in this session: H2 and M2 as recommended; full-size model into the repo. Relayed by the supervisor:
- no more radius work for other tip kinds; the radius goes into the official table because the organisers ask for it; our own
  headline numbers are tip-shape error and image error after tip removal;
- double tips are the wished centrepiece. One overnight run with the result Thursday 07:00, only if a concrete fix shows by
  18:00; no long training before the plan has reached the supervisor. Session Tim-SimuScan builds a classical route
  in parallel. Pass mark for the demo: found in at least 20 of 24 demo runs and tip error better than the nominal tip; if
  neither passes, an illustration, named as an open problem;
- video: live view as an operator sees it, no truth during the scan, one "check against truth" frame at the end. Recording
  Thursday 08:00 to 10:00. No publishing work until the users say so;
- hold option: adopt only after a check on at least 24 scans that are not the four demo scans, gradual blunting included.
The users' closing decisions P1 to P4 are on the track page, below the plan.
Failed or rejected: radius from apex curvature (fractured tips are flat); "more double tips in the mix"; the height map
trained on double tips only (loss dead zone, so not a valid test of learnability).

## Expected by others
- Track A (PC Tim): radius with the real alarm through `block_estimate`, after its final alarm (about 13:00). It returns
  `contracts.TipMap` or None; track A cuts at `valid_depth_nm` and ignores fallback blocks if a real one exists.
- Track B (PC Nick): uses `LiveTipMap`; wants to hear whether the hold option is adopted. Known and to be stated: the error
  rises after about line 330 of the demo scan.
- The network's own error estimate (`error_nm`) ranks maps only; as a number it is 4 to 5 times too small after a change.

## Evidence and validation
Self-checks run today: `copilot.learned.radius`, `copilot.learned.tip_map` (with the hold option), `copilot.learned.detector`
(replay audit). Results: `results/track_t/t2_radius_rmse.json`, `t3_block_radius.json`, `t3_tip_removed.json`; scripts `t4_demo_scene.py`,
`t4_hold_check.py`; `scratches/t4_double_only.py`, `t4_position_head.py`. All simulation.

## Working state at checkpoint
- Detached on PC 3 since 10:43 (not tied to a Claude session), logs in `<data>/learned/runs/`:
  `t4_position.out` (position of the second apex on 1,500 unseen windows, 10,000 steps, ends about 11:05 with the line
  "finished"; weights `t4_position.pt`) and `t4_hold.out` (result also in `results/track_t/t4_hold_check.json`, uncommitted
  when it appears). Restart: run `t4_position.cmd` / `t4_hold.cmd` in the same folder.
- No other training. The hourly sync job ends with this session.

## Handoff
The start prompt is at the top of the [track page](../plans/track-t-transformer.md). Next: read the two logs, report through the
message file, then decide about the pilot by the plan's rule.
