# Session: PC Tim, supervisor, autonomous night 2026-12-15 to 2026-12-16

- Checkpoint: 2026-12-16T04:45:00+01:00
- Tool: Claude Code (session `Hack_Supervisor`)
- Task / plan: [night plan](../plans/2026-12-15-night-plan.md), [night log](../plans/2026-12-16-night-log.md)

## Outcome
The supervisor drove the project from about 22:50 to the morning without the users. All night jobs of tracks A and B
finished. Night report: `results/night_report_2026-12-16.html`. Morning briefing: [current task](../current-task.md).

## Decisions and findings
- **Retrained tip alarm not adopted; the stored alarm `copilot/detect/model_v1.npz` stays "our best"** (users' adoption
  rule: more missed damaged scans on track A's fresh loop scans, 33.9 % -> 39.5 %, p 0.001). Candidate kept as
  `copilot/detect/model_v2.npz`, commit `3ee8626`, tag `night-model-v2`.
- Track B's loop test (PC Nick, dense samples only, track's own): false alarms at steady speed 26.0 % -> 5.2 %, missed
  65 -> 69 of 500 (within chance). Raising the stored alarm's level alone (0.94185) is worse on both counts.
- Track A's split of existing scores (exploratory): the extra misses sit on sparse samples (177 -> 233 of 397); dense
  116 -> 126 of 599. The two tracks' results agree once split by sample kind.
- Rerun by the supervisor: `results/track_a/d5_adoption.py` on a copy of track A's stored per-scan scores (all numbers
  reproduced; scans not rescored); `copilot.tracker.tracker` and `copilot.e2e` self-checks after the merge on PC Tim
  ("all checks passed"); sha256 of both model files.
- Second retraining (sudden-jump and scene inputs): rejected by track A's selection rule.

## Failed or blocked
- Sync of PC Nick: blocked by the auto-mode check in `Nick-B-Sim_Continue` ("move the untracked model file aside and
  merge"). Not worked around. Track B's commit `c8f0e55` exists only on PC Nick.
- Confirmation run on sparse samples in track B's loop: not started, needs a small wrapper script (new code).
- Track T: no commit on origin since `57b9864` (about 23:00); state of `t1_run1` and `t2_dense1` unknown.
- The time headings in the night log from "01:30" on were estimated and run ahead; corrected in the log.

## Next action
Users at 08:00: allow the sync on PC Nick; decide which tip alarm is shown where (briefing, point 2); look at PC
3. Then the Wednesday priorities of the night plan.

## Files
- `results/night_report_2026-12-16.html`
- `knowledge_base/plans/2026-12-16-night-log.md`, `knowledge_base/current-task.md`
- Track A's tables outside the repo: `USER\PycharmG\HackathonNSF_ext\copilot_data\d2\` (`d5_adoption.md`,
  `d5_second_list.md`, `d6_loop_misses.md`, `summary.md`, `verdict1.md`, `verdict2.md`)
- Track B's comparison on PC Nick: `results/track_b/c1b_compare.txt` (commit `c8f0e55`, not on origin)

## Addendum 2026-12-16T07:10:00+01:00
- PC Nick synced at about 06:40 after the user approved it (`8b9e44b`); track B's results are on origin.
- Track T synced at 05:07 and 06:15: `t1_run1` and `t2_dense1` ended; it started `t3_doubletip` itself (until 09:50).
- Report and briefing updated to this state; the two 'blocked' items above about PC Nick and track T are resolved.
