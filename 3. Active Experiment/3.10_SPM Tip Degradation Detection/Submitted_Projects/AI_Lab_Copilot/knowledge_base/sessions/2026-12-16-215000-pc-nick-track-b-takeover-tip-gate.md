# Session: PC Nick, track B: takeover, short page changes, gate for the new tip shape

- Checkpoint: 2026-12-16T21:50:00+01:00
- Tool: Claude Code (session `Nick-B-Sim_Continue4`, successor of `Nick-B-Sim_Continue3`)
- Task / plan: [track B](../plans/track-b-sim-control.md), section "Night of 2026-12-16 to 17: start here"

## Outcome
Continue3's uncommitted work checked and committed (`6b519f2`): page changes 0.4 -> 0.17 s, changes within a page 0.27 -> 0.1 s, trial scans 3.4 -> 1.6 s; source of the tip shape on screen and in the report facts.
One self-check rounded the fade length differently from the player; fixed. Gate script and the table of the present display written.

## Decisions and findings
- Gate for the network shape of t13: see the track page; fixed before track B had seen any of its results.
- The scene must be judged at the recording's speed and gains: with the default gains the reconstruction's error is 3.1 nm instead of 2.1.
- The reconstruction shows the right side of the shoulder in the video scene (15 degrees off), but only 5.6 of 9.5 nm of its sideways offset; on `a_tilt_x` and `e_ridge` it shows almost none.

## Evidence and validation
Run on PC Nick tonight, all ended with "all checks passed": `copilot.viewer --selfcheck`, `copilot.mcp.report`, `copilot.mcp.demo --selfcheck`, `--selfcheck-real` (on the CPU; with the GPU filled by another job it timed out
once), `results/track_b/tip_gate.py`. Both videos looked at in frames every 2.5 s, not watched in full. From Continue3, not rerun: the comparison of the contact rules.

## Working state at checkpoint
`main`, own files committed. Not mine and uncommitted: `copilot/learned/free_shape.py`, `scratches/t13_*.py`, `results/track_t/t13_free_shape_smoke.json` (session ToBeAnounced). Nothing of track B is running.

## Handoff
1. Requests of `GrillMe_New` (perhaps about ten lopsided runs overnight, on the CPU path).
2. 06:30: run the gate on the new network; tell Hack_Supervisor; final recordings and rendering by 08:00.
