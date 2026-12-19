# Session: PC Nick, track B: agent packages done, full run with Claude Code, judgement test

- Checkpoint: 2026-12-16T15:25:00+01:00
- Tool: Claude Code (session `Nick-B-Sim_Continue3`)
- Task / plan: [track B](../plans/track-b-sim-control.md), section "Agent packages (a) to (d)"

## Outcome
Tuning before the scan, reasons, rescan as evidence and the report are built and shown in the viewer. Three full runs with Claude Code (`p1_double`, `p2_double`, `p3_double`); the one to show is `p3_double`.
Judgement test with 36 runs: 30 of 36 right, or 36 of 36 if ghosts are left out of the heights; a fixed rule at most 24 or 30.

## Decisions and findings
- Demo scene seed 6 instead of 0, video 55 s instead of 40 s: reasons on the track page. **Both need the users' yes.**
- The goal text decides whether the agent asks for evidence: with "few tips left" it did in 2 of 2 runs.

## Evidence and validation
Run on PC Nick 2026-12-16: `copilot.mcp.demo --selfcheck`, `--selfcheck-real`, `copilot.viewer --selfcheck`, `copilot.mcp.tuning`, `copilot.mcp.report`: all checks passed. `copilot.mcp.evidence` too, with the
fix of Tim-SimuScan merged.
Tables: `results/track_b/judgement_36_runs.txt`, `judgement_page.png`.

## Next
1. Users: seed 6, 55 s, and whether `judgement_page.png` goes into the video or the report.
2. Thursday morning: final rehearsal with `agent_run2.ps1`, then the recording.
