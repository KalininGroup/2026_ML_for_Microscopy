# Session: PC Nick, track B handover to Nick-B-Sim_Continue

- Checkpoint: 2026-12-15T23:15:00+01:00
- Tool: Claude Code
- Task / plan: [track B](../plans/track-b-sim-control.md), [night plan](../plans/2026-12-15-night-plan.md)

## Outcome
From the starting brief to all track B packages except B4 in one session: P0.1, B1, B1w, B2, C1 with C1b, M1 with M1b,
V1. The 1000-scan false-alarm run finished. The repeat with track A's retrained detector is prepared, not started.

## Decisions and findings
Numbers and limits are on the track page, "Done". The ones that change what may be claimed:
- The speed planner saves about half the scan time at equal image error on structured samples, nothing on rough silicon
  (simulation only). With fixed line time it adds false alarms (+8 points); in target mode no increase is shown.
- The stored detector gives 26 % false alarms on our loop, 5.8 % on the same scans as official output.
- Double tips go unnoticed in the demo scene (1 of 24).

Approaches that failed, so nobody repeats them:
- Repeating the last speed profile after a tip event smears edges that have moved; constant speed is better.
- Reading the damage kind at the alarm line, or fresh on every line: wrong or flickering. It is averaged now.
- The planner in target mode in the demo: track Q's raw-data check refuses the score; the tracker rejects good lines.

## Evidence and validation
Run by this session on 2026-12-15 evening: self-checks of `copilot.e2e`, `copilot.mcp.demo` (both variants),
`copilot.viewer`, `copilot.control.false_alarms_repeat`; all passed. `copilot.sim.afm_sim`, `copilot.samples.*` and
`copilot.control.speed` passed earlier the same day and were not changed since. Not checked: the live viewer window on a
real screen; `claude mcp add`; anything on real instrument data.

## Working state at checkpoint
`main`, everything of track B committed. No process of track B runs. Track Q's `copilot.quality.repeat_bench` starts by
itself after the false-alarm run (about 45 min, limit 2 h). External results on PC Nick, in the external data folder:
`c1b_night`, `c1b_run`, `mcp_agent_runs`, `viewer_v1`.

## Handoff
Follow "Handoff: what to do next" on the [track page](../plans/track-b-sim-control.md). Session Nick-B-Sim does nothing
more after this checkpoint.
